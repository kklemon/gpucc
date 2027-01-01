#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <sys/stat.h>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include "preprocess.hpp"
#include "host.hpp"
#define __constant__
#include "../gpu_preprocess.cuh"

namespace gpucc {
namespace {
using std::string;
using std::string_view;
using std::vector;
using std::runtime_error;
namespace fs = std::filesystem;
constexpr size_t limit = 1u << 30;

string_view trim(string_view s) {
    while (!s.empty() && is_space_ch(s.front())) s.remove_prefix(1);
    while (!s.empty() && is_space_ch(s.back())) s.remove_suffix(1);
    return s;
}

string_view word(string_view& s) {
    size_t n = 0;
    while (n < s.size() && is_ident_cont_ch(s[n])) ++n;
    auto w = s.substr(0, n);
    s = trim(s.substr(n));
    return w;
}

struct Identifier {
    uint32_t start, len;
    uint64_t hash;
};
// Parse directives once. The hot path runs these records for every TU
// that reaches the header, including repeated guarded includes.
enum class Op : uint8_t {
    Text, Define, Undef, If, Ifdef, Ifndef, Elif, Else, Endif,
    Include, IncludeNext, Pragma, Warning, Error, Line, Unknown
};
constexpr string_view directives[] = {
    "", "define", "undef", "if", "ifdef", "ifndef", "elif", "else", "endif",
    "include", "include_next", "pragma", "warning", "error", "line"
};
Op directive(string_view name) {
    for (size_t i = 1; i < std::size(directives); ++i)
        if (directives[i] == name) return Op(i);
    return Op::Unknown;
}

struct Chunk {
    uint32_t line;
    bool special = false;
    Op op = Op::Text;
    string text;
    vector<Identifier> ids{};
    vector<uint32_t> breaks{};
    int balance = 0;
    uint32_t link = 0; // next conditional arm or index into the definition pool

    void append(const Chunk& c) {
        uint32_t pos = text.size();
        breaks.resize(c.line - line, pos);
        for (auto off : c.breaks) breaks.push_back(pos + off);
        for (auto id : c.ids) {
            id.start += pos;
            ids.push_back(id);
        }
        special |= c.special;
        text += c.text;
        balance += c.balance;
    }
};

// Scan only unquoted identifiers. pp-numbers include suffixes and exponent
// signs, so a macro named U or e cannot split a numeric literal.
int scan(Chunk& c, size_t i) {
    auto& s = c.text;
    int balance = 0;
    while (i < s.size()) {
        char ch = s[i++];
        if (ch == '"' || ch == '\'') {
            while (i < s.size() && s[i] != ch) {
                if (s[i] == '\\' && i+1 < s.size()) ++i;
                ++i;
            }
            if (i < s.size()) ++i;
        } else if (ch >= '0' && ch <= '9') {
            while (i < s.size() && (is_ident_cont_ch(s[i]) || s[i] == '.' ||
                   ((s[i] == '+' || s[i] == '-') && strchr("eEpP", s[i-1])))) ++i;
        } else if (is_ident_start_ch(ch)) {
            uint32_t start = i-1;
            while (i < s.size() && is_ident_cont_ch(s[i])) ++i;
            if (pp_literal_prefix(s.data(),s.size(),start,i)) continue;
            uint32_t n = i-start;
            c.special |= pp_is_special_builtin(s.data()+start, n);
            c.ids.push_back({start, n, fnv1a_hash(s.data()+start, n)});
        } else if (ch == '(') ++balance;
        else if (ch == ')') --balance;
    }
    return balance;
}

// Immutable #define records, including parameter hashes. Offsets are
// relative to one definition until it is installed in a TU's private arena.
struct Macro {
    // A re-read definition must have a new identity even if the allocator
    // reuses its former address. Zero denotes an absent definition.
    inline static std::atomic<uint64_t> sequence{1};
    uint64_t identity = sequence.fetch_add(1, std::memory_order_relaxed);
    VfsMacroDef def{};
    vector<VfsMacroParam> params;
    string text;

    explicit Macro(string_view arg) {
        static thread_local uint32_t global[PP_GBLOOM_WORDS];
        VfsMacroParam temp[PP_MAX_PARAMS];
        uint32_t n = 0, count = 0, used = 0;
        text.resize(2*arg.size()+32);
        auto id = vfs_parse_define_shared(arg.data(), arg.size(), &def, &n, 1,
            temp, &count, PP_MAX_PARAMS, text.data(), &used, text.size(), global);
        if (id != 0 || used > text.size() || count > PP_MAX_PARAMS ||
            def.num_params + def.has_named_va > int(count)) {
            text.clear(); // Only diagnose malformed definitions if active.
            return;
        }
        params.assign(temp, temp+count);
        text.resize(used);
        string_view body(text.data()+def.body_off, def.body_len);
        if (body.find('#') != string_view::npos) def.flags |= VMD_HAS_HASH;
        if (def.num_params >= 0 || (def.flags & VMD_HAS_HASH)) return;
        if (!body.empty() && is_ident_start_ch(body[0]) &&
            std::all_of(body.begin(), body.end(), is_ident_cont_ch)) {
            def.extra_flags |= VMDX_SINGLE_IDENT;
        } else if (body.size() <= 256) {
            Chunk tokens{0, false, {}, string(body)};
            scan(tokens, 0);
            if (tokens.ids.empty()) def.flags |= VMD_SIMPLE_LIT;
        }
    }
};

// Only immutable, ordinary header chunks can be shared. Keep identifiers
// for dependencies, never pointers to definitions in other headers.
struct Expansion {
    struct Read { uint64_t hash, definition; };
    vector<Read> reads;
    string_view text;
    string path;
    uint32_t counter = 0, increments = 0;
    uint64_t generation = 0;
    Expansion* next = nullptr;
};
struct ExpansionSlot {
    std::atomic<Expansion*> value{nullptr};
    std::atomic<uint64_t> complex_id{0};
    ~ExpansionSlot() {
        auto* p = value.load(std::memory_order_relaxed);
        while (p) { auto* next = p->next; delete p; p = next; }
    }
};

struct SavedPlan {
    vector<string> options;
    PpPlan plan;
    size_t bytes;
};

struct Parsed {
    string input;
    vector<Chunk> chunks;
    vector<Macro> macros;
    mutable std::unique_ptr<ExpansionSlot[]> slots;
    // Manifest paths are unique. Only the worker compiling this main
    // source accesses its plan. Header readers only use syntax and slots.
    mutable std::unique_ptr<SavedPlan> saved;
    size_t bytes = 0;

    bool grouped;

    explicit Parsed(string raw, bool group = false) : input(std::move(raw)), grouped(group) {
        if (input.find('\0') != string::npos) throw runtime_error("embedded NUL in source");
        // Splice before recognizing comments, including split delimiters.
        string s;
        s.reserve(input.size());
        vector<size_t> splices;
        for (size_t i = 0; i < input.size(); ++i) {
            char ch = input[i];
            if (ch == '\r') {
                if (input[i+1] == '\n') ++i;
                ch = '\n';
            }
            if (ch == '\n' && !s.empty() && s.back() == '\\') {
                s.pop_back();
                splices.push_back(s.size());
            } else s += ch;
        }
        s += '\n';
        string line;
        uint32_t physical = 1, start = 1;
        size_t splice = 0;
        vector<uint32_t> breaks;
        int parens = 0;
        char quote = 0;
        bool block = false, comment = false, join = false;
        for (size_t i = 0; i < s.size(); ++i) {
            char ch = s[i];
            while (splice < splices.size() && splices[splice] <= i) {
                ++physical;
                ++splice;
                breaks.push_back(line.size());
            }
            if (ch == '\n') {
                ++physical;
                if (block) {
                    breaks.push_back(line.size());
                    continue;
                }
                comment = false;
                auto t = trim(line);
                if (quote && (t.empty() || t.front() != '#'))
                    throw runtime_error("unterminated string or character literal");
                quote = 0;
                if (!t.empty() && t.front() == '#') {
                    auto arg = trim(t.substr(1));
                    auto dir = word(arg);
                    if (!dir.empty()) {
                        auto op = directive(dir);
                        chunks.push_back({start, false, op, string(op == Op::Unknown ? dir : arg)});
                        if (op == Op::Line) chunks.back().link = physical;
                    }
                    parens = 0;
                    join = false;
                } else if (!t.empty() || join) {
                    if (!join) chunks.push_back({start, false, {}, {}, {}});
                    auto& c = chunks.back();
                    size_t pos = c.text.size();
                    if (pos) c.breaks.push_back(pos);
                    uint32_t left = t.data()-line.data();
                    for (auto off : breaks)
                        c.breaks.push_back(pos + std::clamp(off, left, uint32_t(left+t.size())) - left);
                    c.text.append(t);
                    c.text += '\n';
                    parens += scan(c, pos);
                    c.balance = parens;
                    // A function-like macro can have a newline before '('.
                    join = parens > 0 || (!t.empty() && is_ident_cont_ch(t.back()));
                    if (!join) parens = 0;
                    // Amortize header lookups over adjacent complete chunks.
                    // Keep directives and split macro calls as boundaries.
                    if (group && !join && !c.balance && chunks.size() > 1) {
                        auto& prev = chunks[chunks.size()-2];
                        if (prev.op == Op::Text && !prev.balance && prev.text.size() + c.text.size() <= 1024) {
                            prev.append(c);
                            chunks.pop_back();
                        }
                    }
                }
                breaks.clear();
                line.clear();
                start = physical;
            } else if (comment) continue;
            else if (block) {
                if (ch == '*' && s[i+1] == '/') { ++i; block = false; }
            } else if (quote) {
                line += ch;
                if (ch == quote) quote = 0;
                else if (ch == '\\' && s[i+1] != '\n') line += s[++i];
            } else if (ch == '/' && s[i+1] == '*') {
                ++i;
                block = true;
                line += ' ';
            } else if (ch == '/' && s[i+1] == '/') comment = true;
            else {
                if (ch == '"' || ch == '\'') quote = ch;
                line += ch == '\v' ? ' ' : ch;
            }
        }
        if (block) throw runtime_error("unterminated block comment");
        // Link each arm to the next #elif, #else or #endif once. This
        // also makes repeated guarded includes constant-time after lookup.
        vector<uint32_t> arms;
        chunks.shrink_to_fit();
        bytes = input.capacity() + chunks.capacity()*sizeof(Chunk);
        for (uint32_t i = 0; i < chunks.size(); ++i) {
            auto& c = chunks[i];
            bytes += c.text.capacity() + c.ids.capacity()*sizeof(Identifier) +
                     c.breaks.capacity()*sizeof(uint32_t);
            auto d = c.op;
            if (d == Op::Text) continue;
            if (d == Op::Define) {
                c.link = macros.size();
                macros.emplace_back(c.text);
                auto& m = macros.back();
                bytes += m.text.capacity() + m.params.capacity()*sizeof(VfsMacroParam);
            } else if (d == Op::If || d == Op::Ifdef || d == Op::Ifndef) arms.push_back(i);
            else if (d == Op::Elif || d == Op::Else || d == Op::Endif) {
                if (arms.empty() || (chunks[arms.back()].op == Op::Else && d != Op::Endif))
                    throw runtime_error("unexpected #" + string(directives[size_t(d)]));
                chunks[arms.back()].link = i;
                if (d == Op::Endif) arms.pop_back();
                else arms.back() = i;
            }
        }
        if (!arms.empty()) throw runtime_error("unterminated conditional");
        bytes += macros.capacity()*sizeof(Macro);
    }
};

using Source = std::shared_ptr<const Parsed>;
Source read(const string& path, const Source& cached = {}, bool group = false) {
    auto close = [](FILE* f){ fclose(f); };
    std::unique_ptr<FILE, decltype(close)> fp(fopen(path.c_str(), "rb"), close);
    if (!fp) {
        if (errno == ENOENT || errno == ENOTDIR) return {};
        throw runtime_error("cannot open " + path);
    }
    auto n = fs::file_size(path);
    if (n >= limit) throw runtime_error("input too large: " + path);
    string raw(n, 0);
    if (fread(raw.data(), 1, n, fp.get()) != n || fgetc(fp.get()) != EOF || ferror(fp.get()))
        throw runtime_error("cannot read input or size changed: " + path);
    if (cached && cached->grouped == group && raw == cached->input) return cached;
    try { return std::make_shared<Parsed>(std::move(raw), group); }
    catch (const runtime_error& e) { throw runtime_error(path + ": " + e.what()); }
}

} // namespace

// Recheck negative lookups each request and compare the full file bytes
// once per path, even on volumes with coarse modification timestamps.
struct HeaderCache::Impl {
    struct Entry {
        std::mutex mutex;
        uint64_t generation = 0;
        bool header = false;
        Source source;
    };
    struct Shard {
        std::mutex mutex;
        std::unordered_map<string, Entry> entries;
    };
    std::array<Shard, 64> shards;
    // Angle includes with the same search path are independent of the
    // including file. Give each worker its own lock-free lookup path
    // during expansion. Entries borrow immutable sources until finish().
    struct Search {
        struct Hit { const Parsed* source; string path; int dir; };
        vector<string> dirs;
        vector<size_t> frameworks;
        std::unordered_map<string, Hit> resolved;
    };
    std::mutex search_mutex;
    std::unordered_map<std::thread::id, Search> searches;
    Search& search() {
        std::lock_guard<std::mutex> lock(search_mutex);
        return searches[std::this_thread::get_id()];
    }
    std::atomic<size_t> headers{0}, hits{0};
    std::shared_ptr<char> pool;
    std::atomic<size_t> expanded_bytes{0}, text_bytes{0};
    bool check = false;
    uint64_t generation = 0;
    vector<string> dirs;
    vector<size_t> frameworks;
    vector<Macro> defines;
    string root;
    Source profile, darwin;
    const NativeTarget* dialect = nullptr;
    bool arm64 = false;
    vector<string> plan_options;
    std::weak_ptr<const Parsed> plan_profile;
    std::atomic<size_t> plan_hits{0}, plan_bytes{0};
    size_t plan_budget = 0;
    bool have_clock = false, warm = false, pending = false;

    void discard() {
        for (auto& shard : shards)
            for (auto& [path, e] : shard.entries)
                if (e.source) e.source->saved.reset();
        plan_bytes = 0;
    }

    string resolve(const string& path) const {
        return !path.empty() && path[0] == '/' ? path : root + path;
    }

    bool refresh(Entry& e, const string& path, bool group) {
        auto fresh = read(path, e.source, group);
        e.generation = generation;
        if (fresh == e.source) return true;
        if (e.source && e.source->saved) plan_bytes -= e.source->saved->bytes;
        e.source = std::move(fresh);
        return false;
    }

    Source load(const string& path, bool header = true) {
        auto& shard = shards[std::hash<string>{}(path) % shards.size()];
        std::unique_lock lock(shard.mutex);
        auto& e = shard.entries[path];
        // Rehash preserves references. Only finish() erases entries,
        // after all workers have joined. Avoid serializing unrelated I/O.
        lock.unlock();
        std::lock_guard entry_lock(e.mutex);
        if (e.generation != generation) {
            bool unchanged = refresh(e, path, header && profile);
            if (e.source && header) {
                ++headers;
                if (unchanged) ++hits;
                if (profile && !e.source->slots) e.source->slots.reset(new ExpansionSlot[e.source->chunks.size()]);
            }
            e.header = header;
        } else if (header) {
            e.header = true;
        }
        return e.source;
    }

    // Recheck the union of the previous request's include search paths,
    // including failed candidates before the selected header. This also
    // covers lookups served by the per-thread angle-include shortcut.
    bool validate(const Parallel& parallel) {
        std::atomic<bool> changed{false};
        parallel(shards.size(), [&](size_t i) {
            for (auto& [path, e] : shards[i].entries) {
                if (!e.header || e.generation != generation-1) continue;
                try {
                    if (!e.source) {
                        // Negative probes need no open or parse.
                        struct stat info;
                        if (::stat(path.c_str(), &info) == 0 || (errno != ENOENT && errno != ENOTDIR)) {
                            changed = true;
                            continue;
                        }
                    } else if (read(path, e.source, e.source->grouped) != e.source) {
                        // A .c file can also be included by another unit.
                        // Preserve its original chunking in either role.
                        changed = true;
                        continue;
                    }
                } catch (const runtime_error&) {
                    // The edited sources might no longer include this file.
                    // Let a real include diagnose it if still needed.
                    changed = true;
                    continue;
                }
                e.generation = generation;
                if (e.source) {
                    ++headers;
                    ++hits;
                }
            }
        });
        return !changed;
    }
};

HeaderCache::HeaderCache() : impl(new Impl) {}
HeaderCache::~HeaderCache() = default;
size_t HeaderCache::headers() const { return impl->headers; }
size_t HeaderCache::hits() const { return impl->hits; }
bool HeaderCache::warm() const { return impl->warm; }
size_t HeaderCache::plan_hits() const { return impl->plan_hits; }
size_t HeaderCache::plan_bytes() const { return impl->plan_bytes; }

void HeaderCache::begin(const vector<string>& options, const string& root, const string& profile,
                        bool check, size_t plan_budget, const NativeTarget* target) {
    auto& cache = *impl;
    ++cache.generation;
    cache.headers = cache.hits = 0;
    cache.check = check;
    string base = (root.empty() ? fs::current_path() : fs::canonical(root)).string() + "/";
    cache.profile.reset();
    cache.arm64 = target != nullptr;
    if (target && target != cache.dialect) {
        cache.darwin = std::make_shared<Parsed>(target->macros);
        cache.dialect = target;
    }
    if (!profile.empty()) {
        if (!cache.pool) {
            void* ptr = nullptr;
            if (posix_memalign(&ptr, 16384, PP_POOL_SIZE)) throw std::bad_alloc();
            cache.pool.reset(static_cast<char*>(ptr), free);
        }
        cache.profile = cache.load(fs::absolute(profile).string(), false);
        if (!cache.profile) throw runtime_error("cannot open target profile " + profile);
    }
    cache.plan_budget = plan_budget;
    cache.plan_hits = 0;
    if (cache.plan_bytes && (!plan_budget || cache.plan_bytes > plan_budget ||
        cache.root != base || cache.plan_options != options ||
        cache.plan_profile.lock() != cache.profile)) cache.discard();
    cache.pending = cache.plan_bytes != 0;
    cache.warm = cache.pending && !check;
    cache.root = std::move(base);
    cache.plan_options = options;
    cache.plan_profile = cache.profile;
    cache.dirs.clear();
    cache.frameworks.clear();
    cache.defines.clear();
    std::time_t now = std::time(nullptr);
    std::tm local{};
    cache.have_clock = localtime_r(&now, &local) != nullptr;
    if (cache.have_clock) {
        char macro[64];
        std::strftime(macro, sizeof(macro), "__DATE__ \"%b %e %Y\"", &local);
        cache.defines.emplace_back(macro);
        std::strftime(macro, sizeof(macro), "__TIME__ \"%H:%M:%S\"", &local);
        cache.defines.emplace_back(macro);
    }
    for (auto& arg : options) {
        if (target && arg.rfind("-F",0) == 0) {
            cache.frameworks.push_back(cache.dirs.size());
            cache.dirs.push_back(arg.substr(2));
        } else if (arg.rfind("-I", 0) == 0) {
            auto dir = arg.substr(2);
            if (std::find(cache.dirs.begin(), cache.dirs.end(), dir) == cache.dirs.end())
                cache.dirs.push_back(dir);
        } else if (arg.rfind("-D", 0) == 0) {
            string d = arg.substr(2);
            auto eq = d.find('=');
            if (eq == string::npos) d += " 1";
            else d[eq] = ' ';
            cache.defines.emplace_back(d);
        } else if (arg == "-funsigned-char") cache.defines.emplace_back("__CHAR_UNSIGNED__ 1");
        else if (arg == "-mcmodel=kernel") cache.defines.emplace_back("__code_model_kernel__ 1");
    }
    if (target) cache.dirs.insert(cache.dirs.end(),target->system_dirs.begin(),target->system_dirs.end());
}

bool HeaderCache::pending() const { return impl->pending; }

bool HeaderCache::validate(const Parallel& parallel) {
    impl->pending = false;
    if (impl->validate(parallel)) return true;
    impl->discard();
    impl->warm = false;
    impl->plan_hits = 0;
    return false;
}

void HeaderCache::finish(bool success) {
    impl->searches.clear();
    impl->profile.reset();
    // The counter conservatively includes bytes from evicted headers.
    // Clear all variants between requests when close to the 64 MiB cap.
    bool sweep = impl->expanded_bytes.load(std::memory_order_relaxed) >= (60u<<20);
    if (sweep) {
        impl->expanded_bytes = 0;
        impl->text_bytes = 0;
    }
    size_t retained = 0, saved = 0;
    bool discard = sweep || !success;
    for (auto& shard : impl->shards) {
        size_t bytes = 0;
        for (auto& row : shard.entries) {
            if (!row.second.source) continue;
            auto& plan = row.second.source->saved;
            if (plan && row.second.generation != impl->generation) plan.reset();
            if (plan) saved += plan->bytes;
            if (sweep) row.second.source->slots.reset();
            bytes += row.second.source->bytes;
            if (row.second.source->slots) bytes += row.second.source->chunks.size()*sizeof(ExpansionSlot);
        }
        if (retained + bytes > (256u<<20) || shard.entries.size() > 512) {
            discard = true;
            shard.entries.clear();
        } else {
            retained += bytes;
        }
    }
    impl->plan_bytes = saved;
    if (saved && discard) impl->discard();
}

namespace {
constexpr uint32_t buckets = 16384, maxDefs = 65534, arena = 8<<20;
struct Scratch {
    uint16_t heads[buckets];
    uint16_t remap[maxDefs];
    uint32_t bounds[buckets], bloom[PP_BLOOM_WORDS], complex[PP_BLOOM_WORDS];
    VfsMacroDef defs[maxDefs];
    VfsMacroParam params[maxDefs];
    PpMacroVer versions[maxDefs];
    uint64_t origins[maxDefs];
    PpDepLog reads;
    char text[arena], scratch[arena], expanded[arena];
};

struct Unit {
    HeaderCache::Impl& cache;
    PpPlan& plan;
    string& diagnostics;
    Scratch& w;
    PpTuState st{w.heads, buckets, w.versions, 0, maxDefs, w.bloom, nullptr, 0, 0, 0};
    PpVfsShared sh{w.defs, w.params, w.text, nullptr, 0, nullptr, nullptr};
    PpScratch scr{w.scratch, 0, arena};
    uint32_t nd = 0, np = 0, used = 0;
    size_t candidate_bytes = 0;
    bool in_headers = true;
    bool reusable = true;
    std::unordered_set<const Parsed*> once{};
    std::unordered_set<string> oncePaths{};
    std::unordered_map<string,vector<uint32_t>> saved_macros{};
    vector<Identifier> pending{};
    vector<string> dirs, enclosing{};
    HeaderCache::Impl::Search& search = cache.search();

    void define(const Macro& m, bool shared = true) {
        if (m.text.empty() || nd == maxDefs || used+m.text.size() > arena || np+m.params.size() > maxDefs)
            throw runtime_error("invalid #define or macro capacity exceeded");
        uint32_t id = nd++;
        w.origins[id] = shared ? m.identity : 0;
        auto& d = w.defs[id];
        d = m.def;
        d.name_off += used;
        d.body_off += used;
        d.param_start = np;
        for (auto param : m.params) {
            param.off += used;
            w.params[np++] = param;
        }
        memcpy(w.text+used, m.text.data(), m.text.size());
        used += m.text.size();
        if (d.flags & VMD_SIMPLE_LIT) {
            auto& bound = w.bounds[d.name_hash & (buckets-1)];
            bound = std::max(bound, d.body_len+2);
        } else bloom_set(w.complex, PP_BLOOM_MASK, d.name_hash);
        pp_install_macro_def(st, sh, id);
        if (st.err_code) throw runtime_error("macro table exhausted");
    }

    // A hash only selects a chain. A hit requires the same immutable
    // definition (or absence), even after a redefinition or #undef.
    // Reject ambiguous hashes instead of assuming names never collide.
    bool matches(const Expansion& entry) const {
        for (const auto& read : entry.reads) {
            uint64_t h = read.hash;
            bool found = false;
            if (bloom_test(w.bloom, PP_BLOOM_MASK, h)) {
                auto i = w.heads[h & (buckets-1)];
                while (i != PP_HASH_EMPTY) {
                    const auto& v = w.versions[i];
                    if (v.tag16 == uint16_t(h >> 32) && v.undef_epoch == UINT32_MAX &&
                        w.defs[v.def_id].name_hash == h) {
                        if (!read.definition || found || w.origins[v.def_id] != read.definition) return false;
                        found = true;
                    }
                    i = v.next;
                }
            }
            if (read.definition && !found) return false;
        }
        return true;
    }

    void publish(ExpansionSlot& slot, Expansion* head, string_view text, string_view path, uint32_t counter) {
        const auto& log = w.reads;
        if (log.overflow || slot.value.load(std::memory_order_relaxed) != head) return;
        for (uint32_t i = 0; i < log.cnt; ++i)
            if (log.def_id[i] != UINT32_MAX && !w.origins[log.def_id[i]]) return;
        size_t bytes = sizeof(Expansion) + text.size() + path.size() + sizeof(Expansion::Read)*log.cnt;
        size_t used = cache.expanded_bytes.load(std::memory_order_relaxed);
        do {
            if (used + bytes > PP_POOL_SIZE) return;
        } while (!cache.expanded_bytes.compare_exchange_weak(used, used+bytes, std::memory_order_relaxed));
        auto entry = std::make_unique<Expansion>();
        // Pack only the text into shared pages. The reservation above
        // covers both text and metadata, so the pool cannot overflow.
        char* dst = cache.pool.get() + cache.text_bytes.fetch_add(text.size(), std::memory_order_relaxed);
        memcpy(dst, text.data(), text.size());
        entry->text = {dst, text.size()};
        entry->path = path;
        entry->counter = counter;
        entry->generation = cache.generation;
        entry->increments = st.counter - counter;
        entry->reads.reserve(log.cnt);
        for (uint32_t i = 0; i < log.cnt; ++i) {
            auto id = log.def_id[i];
            entry->reads.push_back({log.hash[i], id == UINT32_MAX ? 0 : w.origins[id]});
        }
        entry->next = head;
        // Keep losing reservations charged until the next sweep. Other
        // workers can already have allocated past this one.
        if (slot.value.compare_exchange_strong(head, entry.get(), std::memory_order_release))
            entry.release();
    }

    string_view expand(const string& input, uint32_t line, const GpuVfs& vfs,
                       const Chunk* chunk = nullptr, ExpansionSlot* slot = nullptr,
                       uint32_t* shared = nullptr) {
        const uint32_t counter = st.counter;
        Expansion* head = nullptr;
        if (slot) {
            ++plan.expansions;
            // Kernel headers see different option sets and counter values.
            // Bound the number of variants and the lookup cost per chunk.
            head = slot->value.load(std::memory_order_acquire);
            unsigned variants = 0;
            for (auto* hit = head; hit; hit = hit->next) {
                // The slot fixes the physical source lines. Dynamic names
                // also need the same path and a compatible counter state.
                if ((!hit->increments || counter == hit->counter) &&
                    (hit->path.empty() || hit->path == vfs.d_paths) && matches(*hit)) {
                    if (cache.check && (expand(input, line, vfs, chunk) != hit->text ||
                                        st.counter != counter + hit->increments))
                        throw runtime_error("shared header expansion mismatch");
                    st.counter = counter + hit->increments;
                    ++plan.reused;
                    plan.retained += hit->generation != cache.generation;
                    plan.reused_bytes += hit->text.size();
                    if (shared) *shared = hit->text.data() - cache.pool.get();
                    return hit->text;
                }
                if (++variants == 8) slot = nullptr;
            }
        }
        PpExpCtx ctx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr,
                     0, st.epoch, false, false, nullptr, nullptr, nullptr, 9999, {}};
        if (slot) {
            w.reads.reset();
            ctx.deps = &w.reads;
        }
        ctx.gcc_locations = bool(cache.profile);
        if (chunk && !chunk->breaks.empty()) {
            ctx.origin = input.data();
            ctx.origin_len = input.size();
            ctx.first_line = line;
            ctx.breaks = &chunk->breaks;
        }
        PpOutBuf out{w.expanded, arena, 0, false};
        scr.pos = 0;
        pp_expand_buffer(ctx, line, input.data(), input.size(), out, nullptr, 0, 0);
        if (out.overflow) throw runtime_error("macro expansion exceeds 8 MiB");
        std::replace(w.expanded, w.expanded+out.len, '\v', ' ');
        if (slot) publish(*slot, head, {w.expanded, out.len}, ctx.used_dynamic_builtin ? vfs.d_paths : "", counter);
        return {w.expanded, out.len};
    }

    void literal(string_view text, uint32_t shared = UINT32_MAX) {
        if ((plan.bound += text.size()) >= limit) throw runtime_error("preprocessed input too large");
        if (text.empty()) return;
        uint32_t off = plan.bytes.size(), left = text.size(), kind = PP_LITERAL;
        if (shared != UINT32_MAX) {
            off = shared;
            kind = PP_SHARED;
        } else plan.bytes.append(text.data(), text.size());
        constexpr uint32_t width = 256;
        if (kind == PP_LITERAL && !plan.pieces.empty() && plan.pieces.back().head == PP_LITERAL) {
            auto& p = plan.pieces.back();
            uint32_t n = std::min(width-p.len, left);
            p.len += n;
            off += n;
            left -= n;
        }
        while (left) {
            uint32_t n = std::min(width, left);
            plan.pieces.push_back({off, n, kind, 0, 0});
            off += n;
            left -= n;
        }
    }

    void emit(const Chunk& c, uint32_t line, const GpuVfs& vfs, ExpansionSlot* slot = nullptr) {
        auto expanded = [&] {
            uint32_t shared = UINT32_MAX;
            auto text = expand(c.text, line, vfs, &c, slot, &shared);
            literal(text, shared);
        };
        // One complex identifier suffices for host expansion. Test the
        // previous witness against this TU's filter before scanning all ids.
        auto witness = slot ? slot->complex_id.load(std::memory_order_relaxed) : 0;
        if (c.special || (witness && bloom_test(w.complex, PP_BLOOM_MASK, witness))) {
            expanded();
            return;
        }
        pending.clear();
        for (auto id : c.ids) {
            if (bloom_test(w.complex, PP_BLOOM_MASK, id.hash)) {
                if (slot) slot->complex_id.store(id.hash, std::memory_order_relaxed);
                expanded();
                return;
            }
            if (bloom_test(w.bloom, PP_BLOOM_MASK, id.hash) &&
                w.heads[id.hash & (buckets-1)] != PP_HASH_EMPTY) pending.push_back(id);
        }
        string_view text = c.text;
        size_t prev = 0;
        for (auto id : pending) {
            literal(text.substr(prev, id.start-prev));
            auto b = id.hash & (buckets-1);
            plan.pieces.push_back({uint32_t(plan.bytes.size()), id.len, w.heads[b], st.epoch, 0});
            plan.bytes.append(text.data()+id.start, id.len);
            candidate_bytes += id.len;
            plan.bound += std::max(id.len, w.bounds[b]);
            ++plan.candidates;
            prev = id.start + id.len;
        }
        literal(text.substr(prev));
    }

    bool include(string_view arg, const string& path, int dir, bool next, unsigned depth, bool probe = false) {
        if (probe) reusable = false;
        if (arg.size() < 3 || (arg.front() != '"' && arg.front() != '<') ||
            arg.back() != (arg.front() == '"' ? '"' : '>'))
            throw runtime_error("invalid #include " + string(arg));
        const bool reuse = !probe && !next && arg.front() == '<';
        string key;
        if (reuse) {
            key = arg;
            auto it = search.resolved.find(key);
            if (it != search.resolved.end()) {
                const auto& hit = it->second;
                if (!once.count(hit.source)) process(*hit.source, hit.path, hit.dir, depth+1);
                return true;
            }
        }
        fs::path name(arg.substr(1, arg.size()-2));
        int first = next ? dir+1 : (arg.front() == '"' || name.is_absolute() ? -1 : 0);
        auto load = [&](const fs::path& file, int index, bool shared) {
            auto p = file.string();
            if (probe) return fs::is_regular_file(cache.resolve(p));
            auto h = cache.load(cache.resolve(p));
            if (!h) return false;
            if (reuse && shared) search.resolved.emplace(key, HeaderCache::Impl::Search::Hit{h.get(),p,index});
            if (!once.count(h.get())) process(*h,p,index,depth+1);
            return true;
        };
        string framework;
        if (cache.arm64 && !name.is_absolute()) {
            auto target = name.string();
            auto slash = target.find('/');
            if (slash != string::npos && slash && slash+1 < target.size())
                framework = target.substr(0,slash)+".framework/Headers/"+target.substr(slash+1);
        }
        for (int i = first; i < (int)dirs.size(); ++i) {
            auto base = i < 0 ? fs::path(path).parent_path() : fs::path(dirs[i]);
            bool root = cache.arm64 && i >= 0 &&
                (size_t(i) >= dirs.size()-cache.dialect->framework_dirs.size() ||
                 std::binary_search(cache.frameworks.begin(),cache.frameworks.end(),size_t(i)));
            if (root && framework.empty()) continue;
            if (load(root ? base/framework : base/name,i,true)) return true;
        }
        // Subframeworks are visible through their enclosing frameworks,
        // innermost first. Never cache such a hit by header name alone.
        if (!next && !framework.empty())
            for (size_t n = enclosing.size(); n; --n)
                if (load(fs::path(enclosing[n-1])/framework,dir,false)) return true;
        if (probe) return false;
        throw runtime_error("header not found: " + string(arg) + " (supply -I for headers)");
    }

    // Probe through the same search list as #include. Leave a bare
    // identifier alone so that defined(__has_include) also works.
    string probes(string expr, const string& path, int dir, uint32_t line, const GpuVfs& vfs) {
        size_t i = 0;
        while ((i = expr.find("__has_include", i)) != string::npos) {
            size_t start = i;
            i += 13;
            if (start && is_ident_cont_ch(expr[start-1])) continue;
            bool next = expr.compare(i, 5, "_next") == 0;
            if (next) i += 5;
            while (i < expr.size() && is_space_ch(expr[i])) ++i;
            if (expr[i] != '(') continue;
            auto end = expr.find(')', ++i);
            if (end == string::npos) throw runtime_error("unterminated __has_include");
            auto name = trim(string_view(expr).substr(i, end-i));
            if (!name.empty() && name.front() != '<' && name.front() != '"')
                name = trim(expand(string(name), line, vfs));
            bool found = include(name, path, dir, next, 0, true);
            expr.replace(start, end+1-start, found ? "1" : "0");
            i = start+1;
        }
        return expr;
    }

    // Save immutable definition IDs, including absence. Reinstallation
    // creates a new epoch so earlier GPU pieces still see their own version.
    bool macro_pragma(string_view arg) {
        auto op = word(arg);
        if (op != "push_macro" && op != "pop_macro") return false;
        if (arg.empty() || arg.front() != '(' || arg.back() != ')')
            throw runtime_error("invalid macro pragma");
        arg = trim(arg.substr(1,arg.size()-2));
        if (arg.size() < 3 || arg.front() != '"' || arg.back() != '"')
            throw runtime_error("expected quoted macro name");
        auto key = arg.substr(1,arg.size()-2);
        auto rest = key;
        if (!is_ident_start_ch(key.front()) || word(rest) != key)
            throw runtime_error("invalid pragma macro name");
        auto hash = fnv1a_hash(key.data(),key.size());
        auto& stack = saved_macros[string(key)];
        if (op == "push_macro") {
            auto id = pp_find_macro_epoch(st,sh,key.data(),key.size(),hash,st.epoch);
            stack.push_back(id < 0 ? UINT32_MAX : w.versions[id].def_id);
        } else if (!stack.empty()) {
            auto id = stack.back();
            stack.pop_back();
            if (id == UINT32_MAX) pp_undef_macro(st,sh,key.data(),key.size(),hash);
            else pp_install_macro_def(st,sh,id);
            if (st.err_code) throw runtime_error("macro table exhausted");
        }
        return true;
    }

    void process(const Parsed& src, const string& path, int dir, unsigned depth) {
        if (depth > 128) throw runtime_error("include nesting exceeds 128");
        size_t parents = enclosing.size();
        if (cache.arm64) {
            auto slash = path.rfind(".framework/");
            if (slash != string::npos) {
                auto nested = path.substr(0,slash+11)+"Frameworks";
                if (enclosing.empty() || enclosing.back() != nested) enclosing.push_back(std::move(nested));
            }
        }
        struct Restore {
            vector<string>& paths;
            size_t count;
            ~Restore() { paths.resize(count); }
        } restore{enclosing,parents};
        Chunk joined{};
        VfsFileEntry file{};
        GpuVfs vfs{};
        // Kbuild uses -fmacro-prefix-map=./= for reproducible __FILE__.
        if (cache.profile && path.rfind("./", 0) == 0) file.path_off = 2;
        file.path_len = path.size() - file.path_off;
        vfs.d_paths = const_cast<char*>(path.c_str());
        vfs.num_files = 1;
        vfs.d_files = &file;
        uint32_t line = 1;
        int64_t delta = 0;
        string mapped;
        bool remapped = false;
        auto location = [&](uint32_t physical) { return uint32_t(int64_t(physical)+delta); };
        try {
            for (size_t i = 0; i < src.chunks.size();) {
                const auto& c = src.chunks[i++];
                line = location(c.line);
                auto d = c.op;
                string_view arg = c.text;
                auto test = [&](const Chunk& arm) {
                    auto op = arm.op;
                    string_view expression = arm.text;
                    if (op == Op::Ifdef || op == Op::Ifndef) {
                        auto id = word(expression);
                        if (id.empty() || !is_ident_start_ch(id[0])) throw runtime_error("missing macro name");
                        auto h = fnv1a_hash(id.data(), id.size());
                        bool found = pp_find_macro_epoch(st, sh, id.data(), id.size(), h, st.epoch) >= 0 ||
                                     pp_is_special_builtin(id.data(), id.size());
                        return found != (op == Op::Ifndef);
                    }
                    if (expression.empty()) throw runtime_error("empty #" + string(directives[size_t(op)]));
                    string resolved;
                    if (expression.find("__has_include") != string_view::npos) {
                        resolved = probes(arm.text, path, dir, line, vfs);
                        expression = resolved;
                    }
                    scr.pos = 0;
                    // A small #if can expand to a large expression (e.g. libpng's chunk checks).
                    // Reuse the worker output arena without replaying __COUNTER__ expansions.
                    return pp_eval_if_expr(st, sh, vfs, 0, line, expression.data(), expression.size(),
                                           scr, w.expanded, arena) != 0;
                };
                // Links skip nested conditions. Walk the arms until one
                // succeeds. Any later arm reached by fallthrough is dead.
                if (d == Op::If || d == Op::Ifdef || d == Op::Ifndef) {
                    auto* arm = &c;
                    while (!test(*arm)) {
                        i = arm->link + 1;
                        arm = &src.chunks[i-1];
                        line = location(arm->line);
                        if (arm->op != Op::Elif) break;
                    }
                } else if (d == Op::Elif || d == Op::Else) {
                    i = c.link;
                } else if (d == Op::Endif) continue;
                else if (d == Op::Text) {
                    // Restrict declaration sharing to text preceding the
                    // first active line of C in the main file. Candidates
                    // may shrink on Metal, so count only literal bytes.
                    if (!depth && in_headers) {
                        plan.header_bytes = plan.bytes.size() + plan.reused_bytes - candidate_bytes;
                        in_headers = false;
                    }
                    // A directive can split the argument list of a macro.
                    // Join only active lines, retaining physical locations.
                    if (!joined.balance && c.balance <= 0) {
                        emit(c, line, vfs, !remapped && depth && cache.profile && src.slots ? &src.slots[i-1] : nullptr);
                    } else if (!joined.balance) {
                        joined = c;
                    } else {
                        joined.append(c);
                        if (joined.balance <= 0) {
                            emit(joined, location(joined.line), vfs);
                            joined = {};
                        }
                    }
                }
                else if (d == Op::Define) define(src.macros[c.link]);
                else if (d == Op::Undef) {
                    auto name = word(arg);
                    if (name.empty() || !is_ident_start_ch(name[0])) throw runtime_error("missing macro name");
                    pp_undef_macro(st, sh, name.data(), name.size(), fnv1a_hash(name.data(), name.size()));
                } else if (d == Op::Include || d == Op::IncludeNext) {
                    if (!arg.empty() && arg.front() != '"' && arg.front() != '<')
                        arg = trim(expand(c.text, line, vfs));
                    include(arg, path, dir, d == Op::IncludeNext, depth);
                } else if (d == Op::Line) {
                    // The next physical line takes this logical number. Keep
                    // quoted includes relative to the actual including file.
                    if (joined.balance) throw runtime_error("#line in split macro invocation");
                    arg = trim(expand(c.text,line,vfs));
                    auto number = word(arg);
                    uint64_t value = 0;
                    for (char ch : number) {
                        if (ch < '0' || ch > '9') throw runtime_error("invalid #line number");
                        value = value*10 + (ch-'0');
                        if (value > 2147483647u) throw runtime_error("invalid #line number");
                    }
                    if (!value) throw runtime_error("invalid #line number");
                    if (!arg.empty()) {
                        if (arg.size() < 2 || arg.front() != '"' || arg.back() != '"')
                            throw runtime_error("invalid #line filename");
                        arg = arg.substr(1,arg.size()-2);
                        for (size_t k = 0; k < arg.size(); ++k) {
                            if (arg[k] == '"' || (arg[k] == '\\' && ++k == arg.size()))
                                throw runtime_error("invalid #line filename");
                        }
                        mapped = arg;
                        vfs.d_paths = mapped.data();
                        file.path_off = 0;
                        file.path_len = mapped.size();
                    }
                    delta = int64_t(value)-c.link;
                    remapped = true;
                } else if (d == Op::Pragma) {
                    if (macro_pragma(arg)) continue;
                    if (arg == "once") {
                        reusable = false;
                        once.insert(&src);
                        if (!oncePaths.insert(fs::canonical(cache.resolve(path)).string()).second) return;
                    } else if (arg.substr(0,4) == "pack" || (cache.arm64 &&
                               (arg.substr(0,14) == "GCC visibility" || arg.substr(0,14) == "options align=")))
                        literal("#pragma " + c.text + "\n");
                } else if (d == Op::Warning) diagnostics += path + ":" + std::to_string(line) + ": " + c.text + "\n";
                else if (d == Op::Error) throw runtime_error("#error " + c.text);
                else throw runtime_error("unsupported #" + c.text + " (use the default Clang preprocessor)");
            }
            if (joined.balance) emit(joined, location(joined.line), vfs);
        } catch (const runtime_error& e) {
            throw runtime_error(string(vfs.d_paths) + ":" + std::to_string(line) + ": " + e.what());
        }
    }

    void run(const string& path, const vector<string>& options, Source src) {
        memset(w.heads, 0xff, sizeof(w.heads));
        memset(w.bounds, 0, sizeof(w.bounds));
        memset(w.bloom, 0, sizeof(w.bloom));
        memset(w.complex, 0, sizeof(w.complex));
        static constexpr string_view builtins =
#include "../x86_linux_predefs.inc"
            "#define __STDC__ 1\n#define __STDC_HOSTED__ 1\n#define __STDC_VERSION__ 199901L\n"
            "#define __has_include(x) 0\n#define __has_include_next(x) 0\n#define _Pragma(x)\n";
        static const Parsed defaults{string(builtins)};
        for (auto& d : (cache.arm64 ? *cache.darwin : cache.profile ? *cache.profile : defaults).macros) define(d);
        // Don't publish clock-dependent expansions to other workers. Each
        // reader must observe these lookups, including token-pasted names.
        if (cache.have_clock) st.clock_begin = nd;
        for (auto& d : cache.defines) define(d, !cache.have_clock || nd >= st.clock_begin+2);
        // The translation unit has its own include search path and macro
        // environment. All command-line definitions precede forced includes.
        dirs = cache.dirs;
        for (const auto& opt : options) {
            if (opt.rfind("-I", 0) == 0) dirs.push_back(opt.substr(2));
            else if (opt.rfind("-D", 0) == 0) {
                string d = opt.substr(2);
                auto eq = d.find('=');
                if (eq == string::npos) d += " 1";
                else d[eq] = ' ';
                define(Macro(d), false);
            } else if (opt.rfind("-U", 0) == 0) {
                auto name = string_view(opt).substr(2);
                pp_undef_macro(st, sh, name.data(), name.size(), fnv1a_hash(name.data(), name.size()));
            } else if (opt.rfind("-include=", 0) != 0) {
                throw runtime_error("unsupported per-file option: " + opt);
            }
        }
        if (cache.arm64) {
            auto& frameworks = cache.dialect->framework_dirs;
            dirs.insert(dirs.end(),frameworks.begin(),frameworks.end());
        }
        if (search.dirs != dirs || search.frameworks != cache.frameworks) {
            search.frameworks = cache.frameworks;
            search.resolved.clear();
            search.dirs = dirs;
        }
        for (const auto& opt : options) {
            if (opt.rfind("-include=", 0) == 0)
                include("\"" + opt.substr(9) + "\"", "", -1, false, 0);
        }
        if (!src) src = cache.load(cache.resolve(path), false);
        if (!src) throw runtime_error("cannot open " + path);
        process(*src, path, -1, 0);
        if (in_headers) plan.header_bytes = plan.bytes.size() + plan.reused_bytes - candidate_bytes;
        // Only ship chains referenced by a candidate. A kernel TU can
        // install tens of thousands of macros and use very few on Metal.
        // Older versions may be shared by multiple heads across #undef.
        std::fill_n(w.remap, st.num_macros, PP_HASH_EMPTY);
        for (auto& piece : plan.pieces) {
            if (piece.head >= PP_SHARED) continue;
            uint32_t id = piece.head;
            while (id != PP_HASH_EMPTY && w.remap[id] == PP_HASH_EMPTY) {
                w.remap[id] = plan.defs.size();
                const auto& m = w.versions[id];
                st.observe(m.def_id);
                const auto& d = w.defs[m.def_id];
                uint32_t off = plan.bytes.size();
                plan.bytes.append(w.text+d.name_off, d.name_len);
                plan.bytes.append(w.text+d.body_off, d.body_len);
                plan.defs.push_back({off, d.name_len, off+d.name_len, d.body_len, m.undef_epoch, m.next});
                id = m.next;
            }
            piece.head = w.remap[piece.head];
        }
        for (auto& d : plan.defs) d.next = d.next == PP_HASH_EMPTY ? PP_LITERAL : w.remap[d.next];
    }
};
} // namespace

void HeaderCache::lookup(const string& path, PpInput& input, const vector<string>& options) {
    // No insertions during this pass. Only a file's unique manifest
    // worker updates its generation. The shared validation pass checks
    // files which also appear as headers, even in another batch.
    auto key = impl->resolve(path);
    auto& entries = impl->shards[std::hash<string>{}(key) % impl->shards.size()].entries;
    auto it = entries.find(key);
    if (it == entries.end()) return;
    auto& e = it->second;
    if (!e.source || !e.source->saved || e.source->saved->options != options) return;
    if (!e.header && !impl->refresh(e, key, e.source->grouped)) return;
    input.cached = &e.source->saved->plan;
    ++impl->plan_hits;
}

void HeaderCache::plan(const string& path, PpInput& input, string& diagnostics, const vector<string>& options) {
    auto& out = input.local;
    Source src;
    if (impl->plan_budget) {
        src = impl->load(impl->resolve(path), false);
        if (!src) throw runtime_error("cannot open " + path);
    }
    // Avoid allocating/zeroing the maximum arena on every compilation.
    static thread_local std::unique_ptr<Scratch> workspace(new Scratch);
    Unit unit{*impl, out, diagnostics, *workspace};
    unit.run(path, options, src);
    if (out.reused_bytes) out.pool = impl->pool;
    if (!src) return;
    if (src->saved) {
        if (impl->check && src->saved->options == options) {
            if (src->saved->plan.render() != out.render())
                throw runtime_error("cached preprocessing plan mismatch: " + path);
            ++impl->plan_hits;
        }
        impl->plan_bytes -= src->saved->bytes;
        src->saved.reset();
    }
    if (!unit.reusable || unit.st.used_clock || !diagnostics.empty()) return;
    size_t size = sizeof(SavedPlan) + out.bytes.size() + out.pieces.size()*sizeof(PpPiece) +
                  out.defs.size()*sizeof(PpDefinition) + options.size()*sizeof(string);
    for (auto& opt : options) size += opt.size();
    size_t used = impl->plan_bytes;
    do {
        if (used + size > impl->plan_budget) return;
    } while (!impl->plan_bytes.compare_exchange_weak(used, used+size));
    src->saved.reset(new SavedPlan{options, out, size});
}

string PpPlan::render() const {
    string out;
    out.reserve(bytes.size() + reused_bytes);
    for (auto& p : pieces) {
        if (p.head == PP_SHARED) {
            out.append(pool.get() + p.off, p.len);
            continue;
        }
        uint32_t id = p.head;
        while (id != PP_LITERAL) {
            auto& d = defs[id];
            if (p.epoch < d.until && d.len == p.len &&
                !memcmp(bytes.data()+d.name, bytes.data()+p.off, p.len)) {
                out += ' ';
                out.append(bytes, d.body, d.size);
                out += ' ';
                break;
            }
            id = d.next;
        }
        if (id == PP_LITERAL) out.append(bytes, p.off, p.len);
    }
    return out;
}
} // namespace gpucc
