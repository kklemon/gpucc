#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <functional>
#include <fcntl.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <unordered_map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <sys/stat.h>
#include <unistd.h>
#include "../gnu_ar.hpp"
#include "compiler.hpp"
#include "arm64.hpp"
#include "arm64_schedule.hpp"
#include "arm64_macho.hpp"
#include "daemon.hpp"
#include "preprocess.hpp"
#include "clang_driver.hpp"

namespace {
using namespace gpucc;
using std::runtime_error;
using std::string;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr auto close_file = [](FILE* f){ fclose(f); };
using File = std::unique_ptr<FILE, decltype(close_file)>;

// Ask the installed toolchain for the ARM64 target environment once
// per language mode. The query has no source input. Subsequent native requests
// resolve includes and expand macros without spawning a process per TU.
template<bool Linux> const NativeTarget& arm_target(const string& standard) {
    auto discover = [&] {
        NativeTarget env;
        string diagnostics;
        std::vector<string> options{"-dM",standard};
#ifdef __APPLE__
        options.emplace_back(Linux ? "-nostdinc" : "-v");
#else
        // A Linux host's system headers do not implement the Darwin ABI.
        options.emplace_back("-nostdinc");
#endif
        env.macros = clang_input("/dev/null",options,diagnostics,true,false,Linux);
        if (Linux) {
            if (env.macros.find("#define __aarch64__ 1") == string::npos ||
                env.macros.find("#define __linux__ 1") == string::npos)
                throw runtime_error("expected AArch64 Linux predefined macros");
        } else if (env.macros.find("#define __arm64__ 1") == string::npos ||
            env.macros.find("#define __APPLE__ 1") == string::npos)
            throw runtime_error("expected ARM64 Darwin predefined macros");
        // Feature tests must describe this compiler's implementation.
        env.macros +=
            "#define __has_include(x) 0\n#define __has_include_next(x) 0\n"
            "#define __has_feature(x) 0\n#define __has_extension(x) 0\n"
            "#define __has_attribute(x) 0\n"
            "#define __gpucc_builtin___builtin_os_log_format ignored,1\n"
            "#define __gpucc_builtin___builtin_os_log_format_buffer_size ignored,1\n"
            "#define __gpucc_feature_pick(dummy,result,...) result\n"
            "#define __gpucc_feature(...) __gpucc_feature_pick(__VA_ARGS__,0,0)\n"
            "#define __has_builtin(x) __gpucc_feature(__gpucc_builtin_ ## x)\n"
            "#define __has_warning(x) 0\n#define __has_c_attribute(x) 0\n"
            "#define _Pragma(x)\n";
#ifdef __APPLE__
        if (Linux) return env;
        std::istringstream lines(diagnostics);
        string line;
        while (std::getline(lines,line) && line != "#include <...> search starts here:") {}
        while (std::getline(lines,line) && !line.empty() && line[0] == ' ') {
            auto marker = line.find(" (framework directory)");
            if (marker == string::npos) env.system_dirs.push_back(line.substr(1));
            else env.framework_dirs.push_back(line.substr(1,marker-1));
        }
        if (env.system_dirs.empty()) throw runtime_error("cannot discover Darwin SDK header paths");
#endif
        return env;
    };
    // Separate static storage keeps existing references stable when a
    // daemon client switches the header dialect between requests.
    if (standard == "-std=c99") {
        static const NativeTarget c99 = discover();
        return c99;
    }
    if (standard == "-std=gnu17") {
        static const NativeTarget gnu17 = discover();
        return gnu17;
    }
    if (standard == "-std=gnu11") {
        static const NativeTarget gnu11 = discover();
        return gnu11;
    }
    static const NativeTarget gnu99 = discover();
    return gnu99;
}

// Reuse compiler scratch across benchmark iterations. Jobs own disjoint TUs.
class Workers {
    std::vector<std::thread> threads;
    std::mutex mutex;
    std::condition_variable ready, done;
    size_t epoch = 0, active = 0, limit = 0, count = 0;
    std::atomic<size_t> next{0};
    bool stop = false;
    std::function<void(size_t)> job;
    std::exception_ptr error;

    void loop(size_t id, size_t seen) {
        std::unique_lock lock(mutex);
        for (;;) {
            ready.wait(lock, [&]{ return stop || (active && id < limit && seen != epoch); });
            if (stop) return;
            seen = epoch;
            lock.unlock();
            try {
                for (size_t i; (i = next++) < count;) job(i);
            } catch (...) {
                std::lock_guard guard(mutex);
                if (!error) error = std::current_exception();
            }
            lock.lock();
            if (!--active) done.notify_one();
        }
    }
public:
    void reserve(size_t n) {
        std::lock_guard lock(mutex);
        limit = n;
        while (n > 1 && threads.size() < n)
            threads.emplace_back([this, id=threads.size(), seen=epoch]{ loop(id, seen); });
    }
    ~Workers() {
        { std::lock_guard lock(mutex); stop = true; }
        ready.notify_all();
        for (auto& t : threads) t.join();
    }
    void run(size_t n, std::function<void(size_t)> fn) {
        if (limit <= 1) {
            for (size_t i = 0; i < n; ++i) fn(i);
            return;
        }
        std::unique_lock lock(mutex);
        count = n; next = 0; job = std::move(fn);
        error = nullptr; active = limit; ++epoch;
        ready.notify_all();
        done.wait(lock, [&]{ return !active; });
        job = {};
        if (error) std::rethrow_exception(error);
    }
};

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[v.size()/2] + v[(v.size()-1)/2]) * 0.5;
}

// A slot owns every Metal buffer touched by a batch. Reuse it only
// after the previous consumer has finished verification and ELF assembly.
struct Slot {
    Batch batch;
    std::vector<UnitIR> programs;
    ArmBatch arm;
    std::vector<ArmCode> scalar_leaves;
#ifdef __APPLE__
    std::unique_ptr<MetalBackend> gpu;
#endif
};

struct Session {
    bool daemon = false;
    Slot slots[2];
    HeaderCache cache;
    DeclCache declarations;
    struct Estimate {
        double ms = 0;
        uint32_t tokens = 0, ops = 0;
        uint32_t bytes = 0, pieces = 0;
        std::weak_ptr<const TokenPrefix> prefix;
    };
    // File names can refer to different source trees. A token candidate
    // is always validated against this request's expanded bytes.
    std::unordered_map<string, Estimate> hints;
    std::unordered_map<size_t, ArmSchedule> schedules;
    Workers workers;
};

double ms(Clock::time_point a, Clock::time_point z) {
    return std::chrono::duration<double, std::milli>(z-a).count();
}

struct Input {
    Slot& slot;
    size_t first;
    std::vector<string> files, sources;
    std::vector<PpInput> plans;
    std::vector<size_t> sizes, raw;
    std::vector<uint32_t> prefixes;
    std::vector<std::shared_ptr<const TokenPrefix>> replay;
    MetalStats gpu;
    bool host_only = false;
    size_t headers = 0, hits = 0, candidates = 0;
    double setup = 0, pp_ms = 0, pp_gpu = 0, front_gpu = 0, front_wall = 0;

    Input(Slot& slot, size_t first) : slot(slot), first(first) {}
};

struct RetryPlans {};

struct BuildRequest {
    Session& session;
    explicit BuildRequest(Session& session) : session(session) {}
    ~BuildRequest() { if (cache_started) session.cache.finish(false); }
    unsigned jobs = std::max(1u, std::thread::hardware_concurrency());
    unsigned copies = 1, repeat = 0, pipeline_mib = 0;
    unsigned kernel_batch = 0, arm_limit = 0;
    bool arm_auto = false;
    ArmSchedule::Mode policy = ArmSchedule::modes;
    size_t longest = 0;
    int token_mib = -1, plan_mib = -1, state_mib = -1;
    string manifest, kernel_root, profile;
    std::vector<std::vector<string>> per_file;
    bool cache_started = false;
    uint32_t flags = 0;
    bool native = false, check = false, lex_only = false, index_only = false, host_codegen = false, host_macho = false;
#ifdef __APPLE__
    bool metal = true;
#else
    bool metal = false;
#endif
    bool codegen = false, lower = false, arm64 = false, arm_linux = false;
    std::vector<string> cpp;
    string standard = "-std=gnu99";
    std::vector<Bytes> objects;
    std::vector<CompileStats> counts;
    struct {
        double setup = 0, totals = 0, lex = 0, device = 0, lowering = 0, record = 0;
        double staging = 0, lower_wall = 0, elf_prep = 0, assembly = 0, wait = 0, pp = 0, pp_gpu = 0;
        size_t bytes = 0, tokens = 0, ir_ops = 0, staged_ops = 0, selected = 0;
        size_t allocations = 0, submissions = 0, fused = 0, headers = 0, hits = 0, candidates = 0;
        size_t expansions = 0, reused = 0, reused_bytes = 0, retained = 0;
        size_t lex_hits = 0, lex_tokens = 0, arm_flow = 0;
        size_t gpu_macho_objects = 0, gpu_macho_bytes = 0;
        size_t grammar_tokens = 0, grammar_decls = 0, statements = 0, expressions = 0;
        size_t resolved = 0, confirmed = 0, indexed = 0;
        size_t arm_workers = 0, arm_cpu_units = 0, arm_ir_ops = 0, arm_ir_literals = 0, arm_scratch = 0;
        double arm_tail_ms = 0;
        size_t gpu_parsed = 0, gpu_parse_tokens = 0, definition_tokens = 0;
        size_t type_candidates = 0, tree_blocks = 0, tree_operators = 0;
        size_t list_blocks = 0, expression_blocks = 0, scattered_blocks = 0;
        size_t arm_record_bytes = 0, arm_fields = 0, parallel_blocks = 0, parallel_tokens = 0;
        size_t arm_declarations = 0, gpu_declarations = 0, gpu_declaration_tokens = 0;
        bool has_raw = false;
    } times;

    bool validate_plans() {
        return session.cache.validate([&](size_t n, std::function<void(size_t)> fn) {
            // Many concurrent opens of small files contend on APFS.
            session.workers.reserve(std::min(jobs, 4u));
            session.workers.run(n, std::move(fn));
        });
    }

    void read_kernel(std::vector<string>& files);
    void load(Input& in, string& diagnostics);
    double submit_front(Input& in, const std::function<void()>& work);
    void build(Input& in, bool prefetched);
    void run(const Request& argv, string& result, string& diagnostics);
};

void BuildRequest::read_kernel(std::vector<string>& files) {
    std::ifstream in(manifest);
    if (!in) throw runtime_error("cannot open kernel manifest " + manifest);
    string row;
    if (!std::getline(in, row) || row != "gpucc-kernel-v1")
        throw runtime_error("invalid kernel manifest version");
    auto dir = fs::absolute(manifest).parent_path();
    profile = (dir / "predefs.h").string();
    if (kernel_root.empty()) kernel_root = dir.string();
    while (std::getline(in, row)) {
        auto end = row.find('\t');
        fs::path path = row.substr(0, end);
        if (path.is_absolute() || path.extension() != ".c" || path.lexically_normal() != path ||
            path.begin()->string() == ".." || row.find('\r') != string::npos || row.find('\0') != string::npos)
            throw runtime_error("invalid kernel manifest path or row " + std::to_string(files.size()+2));
        files.push_back(path.string());
        auto& options = per_file.emplace_back();
        while (end != string::npos) {
            auto start = end+1;
            end = row.find('\t', start);
            options.push_back(row.substr(start, end-start));
        }
    }
    if (in.bad()) throw runtime_error("failed reading kernel manifest " + manifest);
    native = true;
    flags |= CF_KERNEL_MODEL | CF_NO_SSE | CF_UNSIGNED_CHAR;
    // Raw .c size is a poor predictor of the expanded kernel headers.
    if (!kernel_batch) kernel_batch = 128;
}

void BuildRequest::load(Input& in, string& diagnostics) {
    const bool metal = this->metal && !in.host_only;
    const auto start = Clock::now();
    const auto& files = in.files;
    auto& workers = session.workers;
    auto& cache = session.cache;
    auto& gpu = in.gpu;
    auto& plans = in.plans;
    auto& sources = in.sources;
    sources.resize(files.size());
    auto& sizes = in.sizes;
    const auto& raw = in.raw;
    const bool use_native = native && !raw.empty();
    auto& b = in.slot.batch;
#ifdef __APPLE__
    if (metal && !in.slot.gpu) in.slot.gpu = std::make_unique<MetalBackend>(b);
#endif
    const auto pp_start = Clock::now();
    plans.resize(use_native ? files.size() : 0);
    if (!manifest.empty()) in.replay.resize(files.size());
    if (!raw.empty()) {
        // Limit concurrent Clang processes and open descriptors. The
        // in-process path shares immutable headers among all workers.
        // Share one header snapshot across batches. Revalidate on every request.
        // Expanding many Darwin headers simultaneously can serialize
        // workers on shared include paths. Limit just this phase.
        const auto pp_limit = use_native ? (arm64 ? 16u : jobs) : 8u;
        const size_t width = std::min<size_t>({raw.size(), jobs, pp_limit});
        const size_t headers = cache_started ? cache.headers() : 0;
        const size_t hits = cache_started ? cache.hits() : 0;
        if (use_native && !cache_started) {
            cache_started = true;
            size_t budget = session.daemon && plan_mib > 0 ? size_t(plan_mib) << 20 : 0;
            cache.begin(cpp, kernel_root, profile, check, budget, arm_linux ? &arm_target<true>(standard) : arm64 ? &arm_target<false>(standard) : nullptr);
            if (!manifest.empty()) {
                size_t mib = token_mib < 0 ? 512 : token_mib;
                session.declarations.begin(session.daemon ? mib << 20 : 0,
                    session.daemon && state_mib > 0 ? size_t(state_mib) << 20 : 0);
            }
        }
        if (!manifest.empty() && cache.warm()) {
            // Bound APFS concurrency for rereads. Misses can still use
            // all workers for expansion and every batch for staging.
            workers.reserve(std::min<size_t>(width, 8));
            workers.run(raw.size(), [&](size_t k) {
                auto i = raw[k];
                cache.lookup(files[i], plans[i], per_file[in.first+i]);
            });
        }
        if (use_native && cache.pending() && (!metal || cache.plan_hits() != files.size()) &&
            !validate_plans())
            for (auto& input : plans) input.cached = nullptr;
        workers.reserve(width);
        std::vector<string> messages(raw.size());
        std::vector<std::exception_ptr> failures(raw.size());
        workers.run(raw.size(), [&](size_t k) {
            auto i = raw[k];
            try {
                if (use_native) {
                    auto& p = plans[i];
                    std::shared_ptr<const TokenPrefix> prefix;
                    if (!manifest.empty()) {
                        const auto& hints = session.hints;
                        auto hint = hints.find(files[i]);
                        if (hint != hints.end()) {
                            if (!p.cached) {
                                p.local.bytes.reserve(hint->second.bytes);
                                p.local.pieces.reserve(hint->second.pieces);
                            }
                            prefix = hint->second.prefix.lock();
                        }
                    }
                    if (!p.cached) {
                        if (per_file.empty()) cache.plan(files[i], p, messages[k]);
                        else cache.plan(files[i], p, messages[k], per_file[in.first+i]);
                    }
                    if (!metal) sources[i] = p.plan().render();
                    // Metal checks directly against pp_emit's output.
                    if (prefix && prefix->bytes.size() <= p.plan().header_bytes &&
                        (metal || sources[i].compare(0, prefix->bytes.size(), prefix->bytes) == 0)) {
                        p.replay = prefix.get();
                        in.replay[i] = std::move(prefix);
                    }
                } else sources[i] = clang_input(files[i], cpp, messages[k], arm64, false, arm_linux);
                sizes[i] = sources[i].size();
            } catch (...) {
                failures[k] = std::current_exception();
            }
        });
        if (use_native) {
            in.headers = cache.headers() - headers;
            in.hits = cache.hits() - hits;
        }
        for (size_t k = 0; k < raw.size(); ++k) {
            diagnostics.append(messages[k], 0, (4 << 20) - diagnostics.size());
            if (failures[k]) std::rethrow_exception(failures[k]);
        }
    }
    if (!manifest.empty() && plans.size() <= 4096) {
        if (session.hints.size()+plans.size() > 4096) session.hints.clear();
        for (size_t i = 0; i < plans.size(); ++i) {
            auto& hint = session.hints[files[i]];
            hint.bytes = std::min<size_t>(plans[i].plan().bytes.size(), 4u<<20);
            hint.pieces = std::min<size_t>(plans[i].plan().pieces.size(), 32768);
        }
    }
    for (auto& input : plans) {
        auto& p = input.plan();
        if (!manifest.empty()) in.prefixes.push_back(p.header_bytes);
        in.candidates += p.candidates;
        if (input.cached) continue;
        times.expansions += p.expansions;
        times.reused += p.reused;
        times.reused_bytes += p.reused_bytes;
        times.retained += p.retained;
    }
#ifdef __APPLE__
    // Mixed input needs host writes between expansion and lexing. Bench
    // mode deliberately expands once, then times repeated front ends.
    if (use_native && metal) {
        auto stage = [&](std::function<void(size_t)> fn) { workers.run(plans.size(), std::move(fn)); };
        in.pp_gpu = in.slot.gpu->preprocess(plans, sizes, copies, !repeat && raw.size() == files.size(), gpu, stage);
    }
#endif
    in.pp_ms = ms(pp_start, Clock::now());
    if (metal && !gpu.pp_fused) in.replay.clear();
    b.unicode_literals = arm64;
    b.layout(sizes, copies);
    if (!lex_only && !metal) {
        if (b.match.size() < b.ts.cap_tokens) b.match.resize(b.ts.cap_tokens);
        b.ts.d_match = b.match.data();
    }
#ifdef __APPLE__
    if (metal) gpu.allocations += in.slot.gpu->prepare(!lex_only);
#else
    if (metal) throw runtime_error("Metal requires macOS");
#endif
    if (!metal) b.host_storage();
    const size_t n = b.units.size();
    workers.reserve(std::min<size_t>(jobs, n));
    if (!gpu.pp_fused) {
        // Raw native Metal units already occupy their final input slices.
        workers.run(files.size(), [&](size_t i){
            char* dest = b.ts.d_src + b.units[i].pp_off;
            if (fs::path(files[i]).extension() == ".i") {
                // Read the whole file directly into its slice. The macOS
                // filebuf path spends most of a large batch copying input.
                File input(fopen(files[i].c_str(), "rb"), close_file);
                if (!input || fread(dest, 1, sizes[i], input.get()) != sizes[i] ||
                    fgetc(input.get()) != EOF || ferror(input.get()))
                    throw runtime_error("cannot read input or size changed: " + files[i]);
            } else if (use_native && metal) {
                if (check) {
                    auto ref = plans[i].plan().render();
                    if (sizes[i] != ref.size() || memcmp(dest, ref.data(), sizes[i]))
                        throw runtime_error("Metal preprocessor mismatch: " + files[i]);
                }
            } else memcpy(dest, sources[i].data(), sizes[i]);
            if (memchr(dest, 0, sizes[i])) throw runtime_error("embedded NUL in " + files[i]);
            dest[sizes[i]] = 0;
        });
        size_t bytes = b.ts.src_size / copies;
        for (size_t j = 1; j < copies; ++j)
            memcpy(b.ts.d_src + bytes*j, b.ts.d_src, bytes);
        memset(b.ts.d_src + b.ts.src_size, 0, 16);
    }
    in.setup = ms(start, Clock::now());
}

double BuildRequest::submit_front(Input& in, const std::function<void()>& work) {
#ifdef __APPLE__
    in.gpu.arm_declarations = arm64 && codegen && !host_codegen;
    in.gpu.grammar = in.gpu.arm_declarations && (!arm_auto || policy == ArmSchedule::wide);
    return in.slot.gpu->run(in.gpu, [&] {
        // A full first-batch hit lets Metal read its staged copy while
        // we check headers. Never consume speculative tokens or start
        // the next batch before validation. submit() drains on failure.
        if (cache_started && session.cache.pending()) {
            const auto start = Clock::now();
            if (!validate_plans()) throw RetryPlans{};
            in.pp_ms += ms(start, Clock::now());
            in.headers = session.cache.headers();
            in.hits = session.cache.hits();
            session.workers.reserve(std::min<size_t>(jobs, in.files.size()));
        }
        if (work) work();
        if (in.gpu.pp_fused && check)
            session.workers.run(in.files.size(), [&](size_t i){ in.sources[i] = in.plans[i].plan().render(); });
        in.plans.clear();
    });
#else
    throw runtime_error("Metal requires macOS");
#endif
}

void BuildRequest::build(Input& in, bool prefetched) {
    const bool metal = this->metal && !in.host_only;
    auto& workers = session.workers;
    auto& b = in.slot.batch;
    auto& gpu = in.gpu;
    const auto& files = in.files;
    const size_t n = b.units.size();
    workers.reserve(std::min<size_t>(jobs, n));
    auto& programs = in.slot.programs;
    std::vector<size_t> selected(check && lower ? n : 0);
    std::vector<double> totals, lex, device, lowering, record, staging, lower_wall, elf_prep, assembly;
    size_t ir_ops = 0, staged_ops = 0;
    // Start expensive TUs early, especially those needing an external
    // assembler. The history affects scheduling only, never input order.
    const bool schedule = codegen && !arm64 && n > jobs && jobs > 1;
    std::vector<size_t> order(schedule ? n : 0);
    std::vector<double> cost(order.size());
    for (unsigned pass = 0; pass <= repeat; ++pass) {
        const auto t0 = Clock::now();
        double gpu_ms = 0, lower_ms = 0, stage_ms = 0, prep_ms = 0;
        auto prepare_codegen = [&] {
            if (!pass && (schedule || lower)) {
                if (lower) programs.resize(n);
                if (session.hints.size() + files.size() > 4096) session.hints.clear();
                std::iota(order.begin(), order.end(), 0);
                for (size_t i = 0; i < n; ++i) {
                    auto it = session.hints.find(files[i % files.size()]);
                    Session::Estimate estimate;
                    if (it != session.hints.end()) estimate = it->second;
                    if (schedule) cost[i] = estimate.ms;
                    if (lower) {
                        programs[i].tokens = estimate.tokens;
                        programs[i].capacity = estimate.ops;
                    }
                }
            }
            if (schedule) {
                std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {
                    return cost[i] > cost[j];
                });
            }
#ifdef __APPLE__
            if (lower) in.slot.gpu->map_ir(programs);
#endif
        };
        if (prefetched) {
            gpu_ms = in.front_gpu;
            prepare_codegen();
        } else if (metal) {
            gpu_ms = submit_front(in, prepare_codegen);
        }
        auto finish = [&](size_t i) {
            if (gpu.pp_fused && check) {
                const auto& td = b.units[i];
                if (td.pp_len != in.sources[i].size() ||
                    memcmp(b.ts.d_src + td.pp_off, in.sources[i].data(), td.pp_len))
                    throw runtime_error("Metal preprocessor mismatch: " + files[i]);
            }
            if (metal) b.finish_metal(i, gpu.replay.empty() ? 0 : gpu.replay[i]);
            else if (!in.replay.empty() && in.replay[i]) {
                const auto& prefix = *in.replay[i];
                b.lex_cpu(i, prefix.bytes.size(), prefix.count);
                prefix.restore(b.ts, b.units[i]);
            } else b.lex_cpu(i);
        };
        // The pipeline can convert literals just before compiling each
        // independent unit. Keep a separate pass for front-end benchmarks.
        // The ARM parser reads literal spellings directly, so even suffixes
        // and hex constants need no host conversion on the Metal path.
        const bool direct_literals = arm64 && codegen && metal;
        if (!prefetched && !direct_literals) workers.run(n, finish);
        if (!metal && !lex_only) workers.run(n, [&](size_t i){
            b.index_tokens(i, !in.replay.empty() && in.replay[i] ? in.replay[i]->count : 0);
        });
        auto t1 = Clock::now();
        auto arm_collected = t1, arm_staged = t1, arm_emitted = t1;
        if (!metal) prepare_codegen();
        auto& arm = in.slot.arm;
        auto& leaves = arm.leaves;
        auto& flow = arm.flow;
        auto parse_flow = [&](size_t j, ArmFlowCode& code) {
            ArmFlowParser parser{b.ts.d_src, b.ts.d_kind, b.ts.d_off, b.ts.d_len, &flow[j], &code,
                                 arm.signatures.ptr, arm.refs.ptr, arm.scalar_sites.data(),
                                 arm.scalar_words.data(), arm.records.ptr, arm.fields.ptr};
            parser.compile();
        };
        auto parse_arm = [&](size_t j, ArmCode& code) {
            ArmParser parser{b.ts.d_src, b.ts.d_kind, b.ts.d_off, b.ts.d_len, &code};
            parser.compile(leaves[j]);
        };
        if (arm64 && codegen) {
            std::vector<ArmUnit> units(n);
            auto per_unit = [&](auto fn) {
                auto process = [&](size_t i) {
                    try {
                        fn(i);
                    } catch (const std::exception& e) {
                        throw runtime_error(files[i % files.size()] + ": " + e.what());
                    }
                };
                // Avoid three pool wakeups for tiny native requests.
                if (b.ts.src_size < 32768) {
                    for (size_t i = 0; i < n; ++i) process(i);
                } else workers.run(n, process);
            };
            const bool device = metal && !host_codegen;
            arm.syntax = device ? gpu.syntax : nullptr;
            arm.gpu_limit = device ? (arm_limit ? arm_limit : UINT32_MAX) : 0;
            // Short functions fill the GPU while independent workers
            // drain the long ones. A few very large files leave room
            // for longer GPU jobs before the CPU workers finish.
            if (arm_auto && device) arm.gpu_limit = policy == ArmSchedule::wide ? 384 : n <= 8 ? 96 : 48;
            if (!pass && !device) times.arm_cpu_units += n;
            per_unit([&](size_t i){
                auto& u = units[i];
                u.linux_abi = arm_linux;
                if (flags & CF_UNSIGNED_CHAR) u.plain_char = ARM_UCHAR;
                u.collect(b.ts, b.units[i], gpu.arm_shapes, check && !pass);
                for (auto& def : u.definitions) {
                    u.definition_tokens += def.tokens();
                    u.longest_definition = std::max(u.longest_definition,def.tokens());
                    if (def.flow && def.tokens() > arm.gpu_limit) {
                        ++u.host_statements;
                        u.host_tokens += def.tokens();
                    } else if (def.flow) u.longest_gpu = std::max(u.longest_gpu,def.tokens());
                }
            });
            size_t simple = 0, wide = 0, host = 0, host_tokens = 0;
            ArmPlan plan;
            // Avoid scheduling a split for a small function that already
            // finishes in the shadow of a much longer job.
            arm.split_min = 257;
            for (size_t i = 0; i < n; ++i) {
                auto& u = units[i];
                arm.split_min = std::max(arm.split_min,u.longest_gpu/4);
                u.base = plan;
                plan.append(u.plan);
                u.first = simple;
                u.flow_first = wide-host;
                u.host_first = host;
                host += u.host_statements;
                host_tokens += u.host_tokens;
                if (!pass) {
                    longest = std::max<size_t>(longest,u.longest_definition);
                    times.definition_tokens += u.definition_tokens;
                    times.arm_declarations += u.declarations;
                    if (gpu.arm_shapes) {
                        times.gpu_declarations += u.declarations;
                        times.gpu_declaration_tokens += u.declaration_tokens;
                    }
                    if (device) {
                        times.gpu_parsed += u.definitions.size()-u.host_statements;
                        times.gpu_parse_tokens += u.definition_tokens-u.host_tokens;
                    }
                }
                simple += u.leaves;
                wide += u.statements;
                counts[in.first+i].functions = u.definitions.size();
                counts[in.first+i].external = !arm_linux && !u.assembly.empty();
            }
            if (simple + wide > (1u << 20) || wide > (1u << 17))
                throw runtime_error("too many ARM64 functions in batch");
            if (!pass) times.arm_flow += wide;
            arm.gpu_flow = wide-host;
            arm_collected = Clock::now();
            // Bound individual Metal allocations and the 32-bit slice
            // indices before assigning disjoint function output ranges.
            if (plan.words > (1u<<28) || plan.targets > (1u<<24) || plan.bindings > (1u<<25) ||
                plan.records > (1u<<25) || plan.fields > (1u<<25))
                throw runtime_error("ARM64 batch storage exceeded, use a smaller --pipeline-mib");
            arm.word_count = plan.words;
            arm.site_count = plan.targets+plan.bindings+1;
            arm.leaf_count = simple;
#ifdef __APPLE__
            if (device && (arm.gpu_flow || simple))
                in.slot.gpu->map_arm(arm, plan, wide, gpu);
            else
#endif
            {
                leaves.resize(simple);
                flow.resize(wide);
                arm.signatures.resize(plan.targets);
                arm.records.resize(plan.records);
                arm.fields.resize(plan.fields);
                arm.refs.resize(plan.bindings);
            }
            arm.compact = nullptr;
            arm.extended = nullptr;
            per_unit([&](size_t i){ units[i].stage(b.ts, arm); });
            if (arm.gpu_flow && host) {
                // Flow jobs are already grouped by backend. Pack GPU
                // instructions into a prefix so CPU-only code does not
                // consume Metal buffer space or residency bandwidth.
                uint32_t offset = 0;
                for (size_t j = 0; j < wide; ++j) {
                    flow[j].first_word = offset;
                    offset += flow[j].capacity;
                    if (j+1 == arm.gpu_flow) arm.word_count = offset;
                }
            }
            arm.schedule_blocks(units);
            if (host || (wide && check && !pass)) {
                arm.scalar_sites.resize(arm.site_count);
                arm.scalar_words.resize(plan.words);
            }
            if (arm.scalar_flow.size() < host) arm.scalar_flow.resize(host);
            // Function jobs own separate output ranges, even when the
            // entire build is a single translation unit. Keep the pool
            // small for tiny requests and amortize wakeups over tokens.
            const auto unit_workers = std::min<size_t>(jobs,n);
            const auto compact_tasks = device ? 0 : (simple+63)/64;
            const auto tasks = std::max(compact_tasks,std::min(host,(host_tokens+4095)/4096));
            const auto parse_workers = std::min<size_t>(jobs,tasks);
            if (host || compact_tasks)
                times.arm_workers = std::max(times.arm_workers,
                    std::min(std::max(host,compact_tasks),std::max(unit_workers,parse_workers)));
            if (parse_workers > unit_workers) workers.reserve(parse_workers);
            arm_staged = Clock::now();
            auto host_work = [&] {
                if (!host) return;
                // Dynamic single-function scheduling keeps one long
                // definition from delaying its neighbours in a batch.
                workers.run(host, [&](size_t j){
                    parse_flow(arm.gpu_flow+j,arm.scalar_flow[j]);
                });
            };
#ifdef __APPLE__
            if (device && (arm.gpu_flow || simple))
                lower_ms = in.slot.gpu->arm_compile(arm, gpu, host_work);
            else
#endif
                host_work();
            if (simple && !arm.compact) {
                auto& scalar = in.slot.scalar_leaves;
                if (scalar.size() < simple) scalar.resize(simple);
                workers.run((simple+63)/64, [&](size_t block){
                    size_t end = std::min(simple, (block+1)*64);
                    for (size_t j = block*64; j < end; ++j) parse_arm(j, scalar[j]);
                });
                arm.compact = scalar.data();
            }
            if (parse_workers > unit_workers) workers.reserve(unit_workers);
            arm_emitted = Clock::now();
            std::vector<MachPacket> packets;
            if (device && !arm_linux && !host_macho && !arm_auto) packets.resize(n);
            per_unit([&](size_t i){
                objects[in.first+i] = units[i].object(b.ts,b.units[i],arm,
                    packets.empty() ? nullptr : &packets[i],check && !pass);
            });
#ifdef __APPLE__
            if (!packets.empty()) {
                gpu_ms += in.slot.gpu->arm_write(packets,objects.data()+in.first,check && !pass,gpu);
                if (!pass) {
                    times.gpu_macho_objects += n;
                    for (auto& packet : packets) times.gpu_macho_bytes += packet.job.length;
                }
            }
#endif
            if (!pass) {
                if (arm.syntax) {
                    times.grammar_tokens += b.ts.total_tokens;
                    times.grammar_decls += gpu.declarations;
                    times.statements += gpu.statements;
                    times.expressions += gpu.expressions;
                    times.resolved += gpu.resolved;
                    times.confirmed += arm.confirmed;
                    times.indexed += arm.indexed;
                }
                times.arm_scratch = std::max(times.arm_scratch,arm.scratch_bytes);
                times.arm_ir_ops += arm.ir_ops;
                times.arm_ir_literals += arm.ir_literals;
                times.arm_record_bytes += plan.records*sizeof(ArmRecord)+plan.fields*sizeof(ArmField);
                times.arm_fields += plan.fields;
                times.parallel_blocks += arm.parallel_blocks;
                times.parallel_tokens += arm.parallel_tokens;
                times.type_candidates += arm.type_candidates;
                times.tree_blocks += arm.tree_blocks;
                times.tree_operators += arm.tree_operators;
                times.list_blocks += arm.list_blocks;
                times.expression_blocks += arm.expression_blocks;
                times.scattered_blocks += arm.scattered_blocks;
            }
        } else if (codegen) workers.run(n, [&](size_t k){
            auto i = schedule ? order[k] : k;
            auto start_unit = schedule ? Clock::now() : t1;
            try {
                if (prefetched) finish(i);
                objects[in.first + i] = compile(b.ts, b.units[i], flags, lower ? &programs[i] : nullptr,
                    counts[in.first + i], manifest.empty() ? nullptr : &session.declarations,
                    manifest.empty() ? 0 : in.prefixes[i], session.daemon && state_mib > 0 ? &files[i] : nullptr);
                if (schedule) cost[i] = ms(start_unit, Clock::now());
            } catch (const std::exception& e) {
                throw runtime_error(files[i % files.size()] + ": " + e.what());
            }
        });
        auto recorded = Clock::now();
        auto lowered = recorded;
#ifdef __APPLE__
        if (lower) {
            auto stats = in.slot.gpu->lower(programs, gpu, [&] {
                auto begin = Clock::now();
                workers.run(n, [&](size_t i){ programs[i].prepare_elf(); });
                prep_ms = ms(begin, Clock::now());
            });
            lower_ms = stats.gpu_ms;
            stage_ms = stats.stage_ms;
            ir_ops = stats.ops;
            staged_ops = stats.staged;
            lowered = Clock::now();
            workers.run(n, [&](size_t i){
                try {
                    objects[in.first + i] = programs[i].assemble(b.ts.d_src);
                } catch (const std::exception& e) {
                    throw runtime_error(files[i % files.size()] + ": " + e.what());
                }
            });
        }
#endif
        auto t2 = Clock::now();
        if (!pass && check && direct_literals) workers.run(n, finish);
        if (!pass && check && arm64 && codegen && metal && !host_codegen) {
            workers.run(arm.leaf_count, [&](size_t j) {
                ArmCode ref;
                parse_arm(j, ref);
                auto& got = arm.compact[j];
                if (got.name != ref.name || got.count != ref.count ||
                    got.callee != ref.callee || got.arity != ref.arity ||
                    memcmp(got.words, ref.words, ref.count * 4))
                    throw runtime_error("ARM64 parser or instruction mismatch");
            });
            if (arm.gpu_flow) workers.run(arm.gpu_flow, [&](size_t j) {
                ArmFlowCode ref;
                parse_flow(j, ref);
                auto& got = arm.extended[j];
                auto site = flow[j].first_target + flow[j].first_ref;
                auto word = flow[j].first_word;
                if (got.name != ref.name || got.count != ref.count || got.calls != ref.calls ||
                    memcmp(arm.sites+site, arm.scalar_sites.data()+site, ref.calls * sizeof(ArmCall)) ||
                    memcmp(arm.words+word, arm.scalar_words.data()+word, ref.count * 4))
                    throw runtime_error("ARM64 statement, call site or instruction mismatch");
            });
        }
        if (!pass && check) workers.run(n, [&](size_t i){
            b.verify(i);
            if (gpu.syntax) arm_check_syntax(b.ts,b.units[i],gpu.syntax,uint32_t(i));
            if (lower) {
                // Count only final, submitted operations. Recording a count
                // before constant folding would include discarded expressions.
                const auto& u = programs[i];
                if (u.count) {
                    selected[i] = std::count_if(u.mapped, u.mapped + u.count, [](const IrOp& op) {
                        return op.op == IR_INT_CAST || op.op == IR_INT_BINARY || op.op == IR_INT_IMM;
                    });
                }
            }
            if (lower || counts[in.first+i].shared_tokens || counts[in.first+i].state_hit) {
                CompileStats reference;
                if (objects[in.first + i] != compile(b.ts, b.units[i], flags, nullptr, reference))
                    throw runtime_error("object differs from independent host compilation for " + files[i % files.size()]);
            }
        });
        if (!pass && repeat) continue;
        lex.push_back(in.front_wall + ms(t0, t1));
        totals.push_back(in.front_wall + ms(t0, t2));
        device.push_back(gpu_ms+lower_ms);
        lowering.push_back(lower_ms);
        record.push_back(ms(t1, arm64 ? arm_collected : recorded));
        staging.push_back(arm64 ? ms(arm_collected,arm_staged) : stage_ms);
        elf_prep.push_back(prep_ms);
        lower_wall.push_back(arm64 ? ms(arm_staged,arm_emitted) : ms(recorded,lowered));
        assembly.push_back(ms(arm64 ? arm_emitted : lowered,t2));
    }
    if ((schedule || lower || !manifest.empty()) && files.size() <= 4096) {
        for (size_t i = 0; i < files.size(); ++i) {
            auto& estimate = session.hints[files[i]];
            if (!manifest.empty()) estimate.prefix = counts[in.first+i].prefix;
            if (schedule) estimate.ms = cost[i];
            if (lower) {
                estimate.tokens = b.units[i].tok_count;
                estimate.ops = programs[i].count;
            }
        }
    }
    times.bytes += b.ts.src_size - n;
    for (auto& td : b.units) times.tokens += td.tok_count;
    times.ir_ops += ir_ops;
    times.staged_ops += staged_ops;
    for (auto count : selected) times.selected += count;
    for (size_t i = 0; i < in.replay.size(); ++i) {
        if (!in.replay[i] || (metal && (gpu.replay.empty() || !gpu.replay[i]))) continue;
        ++times.lex_hits;
        times.lex_tokens += in.replay[i]->count;
        // Full state hits skip declaration-prefix lookup. Retain the
        // validated token hint independently of the declaration pass.
        if (counts[in.first+i].state_hit) {
            in.replay[i]->replayed = true;
            session.hints[in.files[i]].prefix = in.replay[i];
        }
    }
    times.allocations += gpu.allocations;
    times.submissions += gpu.submissions;
    times.fused += gpu.pp_fused;
    times.wait += gpu.wait_ms;
    times.has_raw |= !in.raw.empty();
    times.pp += in.pp_ms;
    times.pp_gpu += in.pp_gpu;
    times.candidates += in.candidates;
    times.headers += in.headers;
    times.hits += in.hits;
    times.setup += in.setup;
    times.totals += median(totals);
    times.lex += median(lex);
    times.device += median(device);
    times.lowering += median(lowering);
    times.record += median(record);
    times.staging += median(staging);
    times.lower_wall += median(lower_wall);
    times.elf_prep += median(elf_prep);
    times.assembly += median(assembly);
    in.sources.clear();
    in.plans.clear();
}

void publish_archive(const fs::path& path, const std::vector<fs::path>& outputs,
                     const std::vector<Bytes>& objects, bool arm64) {
    std::vector<string> names;
    std::vector<const uint8_t*> data;
    std::vector<size_t> sizes;
    ArchiveSymbols symbols;
    for (size_t i = 0; i < objects.size(); ++i) {
        names.push_back(outputs[i].string());
        if (arm64) continue;
        data.push_back(objects[i].data());
        sizes.push_back(objects[i].size());
        symbols.push_back(elf_definitions(objects[i]));
    }
    // The temporary file shares the destination filesystem. Failed writes,
    // close errors and rename failures leave an existing archive intact.
    string temp = (path.parent_path() / ".gpucc-XXXXXX").string();
    int fd = mkstemp(temp.data());
    if (fd < 0) throw runtime_error("cannot create temporary archive for " + path.string());
    try {
        auto status = fs::symlink_status(path);
        if (fs::exists(status) && (!fs::is_regular_file(status) ||
            fchmod(fd, static_cast<mode_t>(status.permissions()) & 0777)))
            throw runtime_error("cannot replace archive " + path.string());
        bool ok = arm64 ? write_darwin_archive(fd,names,objects)
                        : write_gnu_ar_members(fd,names,data,sizes,false,&symbols);
        int closed = close(fd);
        fd = -1;
        if (!ok || closed || rename(temp.c_str(), path.c_str()))
            throw runtime_error("cannot write archive " + path.string());
    } catch (...) {
        if (fd >= 0) close(fd);
        unlink(temp.c_str());
        throw;
    }
}

void BuildRequest::run(const Request& argv, string& result, string& diagnostics) {
    const size_t argc = argv.size();
    const auto start = Clock::now();
    string out, archive;
    DarwinLink link;
    bool compile_only = false, explicit_link = false;
    std::vector<string> files;
    for (size_t i = 1; i < argc; ++i) {
        string arg = argv[i];
        auto value = [&]() -> string {
            if (++i == argc) throw runtime_error("missing argument to " + arg);
            return argv[i];
        };
        auto number = [&](int minimum = 1) {
            string s = value();
            size_t end;
            int n = std::stoi(s, &end);
            if (n < minimum || end != s.size()) throw runtime_error("invalid count for " + arg);
            return unsigned(n);
        };
        if (arg == "--daemon-sock") { value(); continue; }
        if (arg == "-o") {
            out = value();
            if (out.empty()) throw runtime_error("missing output name");
        } else if (arg == "--emit-archive") {
            if (!archive.empty()) throw runtime_error("duplicate --emit-archive");
            archive = value();
            if (archive.empty()) throw runtime_error("missing archive name");
        }
        else if (arg == "-c") compile_only = true;
        else if (arg == "--link") explicit_link = true;
        else if (arg == "-framework") {
            link.options.push_back(arg);
            link.options.push_back(value());
        } else if (arg.rfind("-F",0) == 0) cpp.push_back(arg == "-F" ? arg+value() : arg);
        else if (arg == "-L" || arg == "-l") link.options.push_back(arg+value());
        else if (arg.rfind("-L",0) == 0 || arg.rfind("-l",0) == 0 ||
                 arg == "-Wl,-dead_strip" || arg == "-pthread") link.options.push_back(arg);
        else if (arg == "-j") jobs = number();
        else if (arg == "--cpu") metal = false;
        else if (arg == "--metal") metal = true;
        else if (arg == "--target=arm64-darwin") { arm64 = true; arm_linux = false; }
        else if (arg == "--target=arm64-linux" || arg == "--target=aarch64-linux") arm_linux = arm64 = true;
        else if (arg == "--target=x86_64-linux") arm_linux = arm64 = false;
        else if (arg == "-std=c99" || arg == "-std=gnu99" || arg == "-std=gnu11" || arg == "-std=gnu17") standard = arg;
        else if (arg == "--arm-auto") arm_auto = true;
        else if (arg == "--arm-gpu-limit") arm_limit = number(48);
        else if (arg == "--native-pp") native = true;
        else if (arg == "--kernel-manifest") manifest = value();
        else if (arg == "--kernel-root") kernel_root = value();
        else if (arg == "--kernel-batch") kernel_batch = number();
        else if (arg == "--kernel-state-mib") state_mib = number(0);
        else if (arg == "--kernel-plan-mib") plan_mib = number(0);
        else if (arg == "--kernel-token-mib") token_mib = number(0);
        else if (arg == "--host-macho") host_macho = true;
        else if (arg == "--host-codegen") host_codegen = true;
        else if (arg == "-mcmodel=kernel") flags |= CF_KERNEL_MODEL;
        else if (arg == "-mno-sse") flags |= CF_NO_SSE;
        else if (arg == "-funsigned-char") flags |= CF_UNSIGNED_CHAR;
        else if (arg == "--check") check = true;
        else if (arg == "--lex-only") lex_only = true;
        else if (arg == "--index-only") index_only = true;
        else if (arg == "--bench") repeat = number();
        else if (arg == "--pipeline-mib") pipeline_mib = number();
        else if (arg == "--copies") copies = number();
        else if (arg == "-I" || arg == "-D") cpp.push_back(arg + value());
        else if (arg.rfind("-I", 0) == 0 || arg.rfind("-D", 0) == 0) cpp.push_back(arg);
        else if (arg == "-h" || arg == "--help") {
            result = "gpucc [--metal|--cpu] [--host-codegen] [--host-macho] [--native-pp] [-j N] [-Ipath] [-Dname] [-c] file.c|file.i ... [-o file.o]\n"
                         "      [-mcmodel=kernel] [-mno-sse] [-funsigned-char] [--emit-archive FILE.a]\n"
                         "      [--check] [--lex-only|--index-only] [--bench N [--copies N] | --pipeline-mib N]\n"
                         "gpucc --kernel-manifest FILE [--kernel-root DIR] [--kernel-batch N] [--kernel-token-mib N] [--kernel-plan-mib N] [--kernel-state-mib N] [-j N] [--check]\n"
                         "gpucc --daemon [--daemon-sock PATH]  (use gpucc-client to submit or stop)\n"
                         "Default --target=x86_64-linux (ELF). --target=arm64-linux emits freestanding AArch64 ELF. --target=arm64-darwin emits native Mach-O objects.\n"
                         "Darwin .s and .S inputs use Clang's assembler. Uppercase .S also runs its preprocessor.\n"
                         "On macOS, use -o PROGRAM or --link with arm64-darwin for an executable. -c or -o FILE.o emits objects.\n"
                         "Darwin linking accepts .o, .a, .dylib, -l, -L, -framework, -F, -pthread and -Wl,-dead_strip.\n"
                         "Darwin preprocessing accepts -std=c99, -std=gnu99 (default), -std=gnu11 or -std=gnu17.\n"
                         "--arm-auto chooses CPU, Metal front end or mixed parsing and learns from repeated daemon builds.\n"
                         "--arm-gpu-limit N sends ARM64 definitions over N tokens to CPU workers (N >= 48).\n"
                         "--bench skips object writes.\n";
            return;
        } else if (arg[0] == '-') throw runtime_error("unknown option " + arg);
        else files.push_back(arg);
    }
    if (standard != "-std=gnu99") {
        if (!arm64) throw runtime_error("this preprocessing dialect requires ARM64");
        cpp.push_back(standard);
    }
    if (arm_linux) flags |= CF_UNSIGNED_CHAR;
    if (host_macho && (arm_linux || !arm64 || lex_only || index_only)) throw runtime_error("--host-macho requires ARM64 Darwin object output");
#ifndef __APPLE__
    if (arm_auto) throw runtime_error("--arm-auto requires Metal on macOS");
#endif
    if (arm_auto && (!metal || !arm64 || arm_limit || host_codegen || lex_only || index_only))
        throw runtime_error("--arm-auto requires Metal ARM64 object output without --arm-gpu-limit or --host-codegen");
    if (arm_limit && (!arm64 || arm_limit > ARM_BODY_TOKENS || lex_only || index_only))
        throw runtime_error("--arm-gpu-limit requires ARM64 object compilation and at most " +
                            std::to_string(ARM_BODY_TOKENS) + " tokens");
    if (arm64 && (!manifest.empty() || (flags & (CF_KERNEL_MODEL | CF_NO_SSE))))
        throw runtime_error("ARM64 does not accept the x86 kernel manifest, -mcmodel=kernel or -mno-sse");
    if (!manifest.empty()) {
        if (!files.empty() || !out.empty() || repeat || lex_only || index_only || kernel_batch > 512)
            throw runtime_error("--kernel-manifest requires object build, no other inputs or -o, batch <= 512");
        read_kernel(files);
    } else if (!kernel_root.empty() || kernel_batch || token_mib >= 0 || plan_mib >= 0 || state_mib >= 0)
        throw runtime_error("--kernel-root, --kernel-batch, --kernel-token-mib, --kernel-plan-mib and --kernel-state-mib require --kernel-manifest");
    if (files.empty()) throw runtime_error("no input files (see --help)");
    if (index_only && lex_only) throw runtime_error("choose one stopping stage");
    codegen = !lex_only && !index_only;
    lower = metal && codegen && !host_codegen && !arm64;
    if (pipeline_mib && (!codegen || repeat || pipeline_mib >= 1024))
        throw runtime_error("--pipeline-mib requires object output and a target below 1024 MiB");
    bool linking = explicit_link;
#ifdef __APPLE__
    // Match gpucc's named executable convention. Keep the Metal driver's
    // existing loose-object default for a batch without an output name.
    if (arm64 && !compile_only && !out.empty() && fs::path(out).extension() != ".o") linking = true;
#endif
    for (auto& opt : cpp) {
        if (opt.rfind("-F",0) != 0) continue;
        if (arm_linux || !arm64 || opt.size() == 2) throw runtime_error("-F requires a framework path and arm64-darwin");
        if (linking) link.options.push_back(opt);
    }
    if (linking) {
        if (arm_linux || !arm64 || compile_only || !codegen || repeat || !archive.empty())
            throw runtime_error("linking requires arm64-darwin without -c, --emit-archive or a stopping stage");
        link.prepare(files,out.empty() ? "a.out" : out);
        out.clear();
    } else if (!link.options.empty()) throw runtime_error("link options require a Darwin executable build");
    if (!out.empty() && (files.size() != 1 || !codegen || repeat)) throw runtime_error("invalid -o");
    if (!archive.empty()) {
        if (!out.empty() || !codegen || repeat)
            throw runtime_error("--emit-archive requires an object build without -o");
        auto status = fs::symlink_status(archive);
        if (fs::exists(status)) {
            if (!fs::is_regular_file(status)) throw runtime_error("expected regular archive path");
            auto protect = [&](const fs::path& input) {
                if (fs::equivalent(archive, input))
                    throw runtime_error("archive would overwrite input " + input.string());
            };
            if (!manifest.empty()) { protect(manifest); protect(profile); }
            for (const auto& file : files) protect(fs::path(kernel_root) / file);
        }
    }
    if (!repeat && copies != 1) throw runtime_error("--copies requires --bench");
    if (jobs > 256) throw runtime_error("too many workers");
    std::vector<fs::path> outputs;
    bool fresh = true;
    if (codegen && !repeat && !linking) {
        std::set<fs::path> unique;
        for (const auto& file : files) {
            fs::path path = out.empty() ? fs::path(file).filename().replace_extension(".o") : fs::path(out);
            if (!manifest.empty()) {
                string flat = file;
                for (size_t i = 0; (i = flat.find('/', i)) != string::npos; i += 2)
                    flat.replace(i, 1, "__");
                path = fs::path(flat).replace_extension(".o");
            }
            if (!unique.insert(path).second) throw runtime_error("duplicate output " + path.string());
            if (archive.empty() && fs::exists(path)) {
                fresh = false;
                if (fs::equivalent(fs::path(kernel_root) / file, path))
                    throw runtime_error("output would overwrite input " + file);
            }
            outputs.push_back(path);
        }
    }
    if (flags & CF_UNSIGNED_CHAR) cpp.push_back("-funsigned-char");
    if (flags & CF_NO_SSE) cpp.push_back("-mno-sse");
    if (flags & CF_KERNEL_MODEL) cpp.push_back("-mcmodel=kernel");

    const size_t n = files.size() * copies;
    if (!arm64 || !codegen) jobs = std::min<size_t>(jobs, n);
    // Leave C indices dense so the pipeline and both retained slots see
    // only C sources. Restore command-line order before publication.
    struct AsmInput { size_t index; string name; };
    std::vector<AsmInput> assembly;
    if (arm64) {
        size_t kept = 0;
        for (size_t i = 0; i < files.size(); ++i) {
            auto ext = fs::path(files[i]).extension();
            if (ext == ".s" || ext == ".S") {
                if (!codegen || repeat) throw runtime_error("assembly inputs require an object build");
                assembly.push_back({i,std::move(files[i])});
            } else {
                if (i != kept) files[kept] = std::move(files[i]);
                ++kept;
            }
        }
        files.resize(kept);
    }
    // For small requests, a pair of Metal submissions often costs more
    // than the available work. A large individual file still benefits
    // from parallel lexing even when it is the only input.
    if (arm_auto && files.size() < 128) {
        metal = false;
        for (const auto& path : files) {
            if (fs::file_size(path) >= (512u<<10)) { metal = true; break; }
        }
    }
    ArmSchedule* schedule = nullptr;
    if (arm_auto) {
        policy = metal ? ArmSchedule::mixed : ArmSchedule::cpu;
        // Isolate compiler options, worker limits and input inventories.
        // A hash collision can only change the schedule. Each request
        // still reads, parses and compiles all files from scratch.
        if (metal && session.daemon && !repeat && !pipeline_mib && !check) {
            size_t key = jobs*2+native;
            auto mix = [&](const string& s) {
                key ^= std::hash<string>{}(s)+0x9e3779b9u+(key<<6)+(key>>2);
            };
            mix(fs::current_path().string());
            for (const auto& flag : cpp) mix(flag);
            for (const auto& path : files) mix(path);
            auto& table = session.schedules;
            if (table.size() >= 256 && !table.count(key)) table.clear();
            schedule = &table[key];
            policy = schedule->select();
            metal = policy != ArmSchedule::cpu;
            host_codegen = policy == ArmSchedule::front;
        }
    }
    // Keep each translation unit intact. The limit applies to input bytes,
    // while Batch::layout checks the expanded length of every batch.
    const size_t target = size_t(pipeline_mib) << 20;
    const size_t cap = kernel_batch ? kernel_batch : (target ? 512 : 0);
    // During Metal expansion and lexing the host pool would be idle.
    // Give it an independent suffix in the other slot. Keep explicit
    // pipelines, repeated passes and mixed .i/.c requests unchanged.
    size_t cpu_tail = 0;
    if (arm_auto && metal && !host_codegen && native && !target && !repeat && files.size() >= 256 &&
        std::none_of(files.begin(), files.end(), [](const string& f){ return fs::path(f).extension() == ".i"; }))
        cpu_tail = files.size()/8;
    std::vector<Input> batches;
    size_t bytes = 0;
    for (size_t i = 0; i < files.size(); ++i) {
        bool raw = fs::path(files[i]).extension() != ".i";
        size_t length = raw && !target ? 0 : fs::file_size(fs::path(kernel_root) / files[i]);
        if (!i || i == files.size()-cpu_tail || (target && bytes + length + 1 > target) ||
            (cap && batches.back().files.size() == cap)) {
            batches.emplace_back(session.slots[metal ? batches.size() % 2 : 0], i);
            bytes = 0;
        }
        auto& batch = batches.back();
        if (raw) batch.raw.push_back(batch.files.size());
        batch.files.push_back(std::move(files[i]));
        batch.sizes.push_back(length);
        bytes += length + 1;
    }

    auto& workers = session.workers;
    const bool pipeline = metal && batches.size() > 1 && !cpu_tail;
    const bool preload = pipeline && !manifest.empty();
    const auto begin = Clock::now();
#ifdef __APPLE__
    // Paged-out buffers can stall an entire dispatch after a long
    // idle period. Prepare retained storage during header expansion.
    if (metal && !manifest.empty()) {
        for (size_t i = 0; i < std::min<size_t>(2, batches.size()); ++i) {
            auto& in = batches[i];
            if (in.slot.gpu) in.slot.gpu->prefetch(in.gpu);
        }
    } else if (arm64 && metal && native && codegen && !repeat && !pipeline &&
               files.size() >= 128 && batches[0].raw.size() == batches[0].files.size()) {
        auto& in = batches[0];
        if (in.slot.gpu) in.slot.gpu->prefetch(in.gpu, !host_codegen);
    }
#endif
    for (size_t i = 0; i < batches.size(); ++i) {
        auto& current = batches[i];
        if (!preload || i != 1) load(current, diagnostics);
        if (!i) {
            // Validate the size and copy count before allocating per-unit results.
            objects.resize(n);
            counts.resize(n);
        }
        if (cpu_tail) {
            // The second slot owns its lexer and all host scratch.
            // submit_front drains the first slot even if this work
            // fails. No object is published until both batches pass.
            auto& tail = batches[1];
            tail.host_only = true;
            auto start = Clock::now();
            double overlap = 0;
            current.front_gpu = submit_front(current,[&]{
                auto t = Clock::now();
                load(tail,diagnostics);
                build(tail,false);
                overlap = ms(t,Clock::now());
            });
            // The suffix contributes its own setup, codegen and unit
            // counters. Charge only the exposed front-end time here.
            current.front_wall = ms(start,Clock::now())-overlap;
            times.arm_tail_ms = overlap;
            build(current,true);
            break;
        }
        if (pipeline) {
            // The previous slot is ready. Consume it while this slot's
            // GPU front end runs. Queues and buffers are independent, but
            // both stages share one worker pool and respect the -j limit.
            auto start_front = Clock::now();
            double overlap = 0;
            current.front_gpu = submit_front(current, [&] {
                // No previous batch exists on the first submission. Use
                // the idle workers to preprocess into the other slot.
                if (!i && !preload) return;
                auto start_build = Clock::now();
                if (!i) load(batches[1], diagnostics);
                else build(batches[i-1], true);
                overlap = ms(start_build, Clock::now());
            });
            // The overlapped work is already included in setup or build.
            current.front_wall = ms(start_front, Clock::now()) - overlap;
        } else {
            build(current, false);
        }
    }
    if (pipeline) build(batches.back(), true);
    if (cache_started) {
        session.cache.finish(true);
        cache_started = false;
    }
    times.setup += ms(start, begin);
    const double scheduling_ms = schedule ? ms(start,Clock::now()) : 0;
    double asm_ms = 0;
    if (!assembly.empty()) {
        auto start_asm = Clock::now();
        objects.resize(n);
        size_t pending = assembly.size(), c = files.size();
        for (size_t i = n; i && pending; --i) {
            if (assembly[pending-1].index == i-1) --pending;
            else objects[i-1] = std::move(objects[--c]);
        }
        std::vector<string> messages(assembly.size());
        std::vector<std::exception_ptr> failures(assembly.size());
        workers.reserve(std::min<size_t>({jobs, assembly.size(), 8}));
        workers.run(assembly.size(), [&](size_t j) {
            try {
                const auto& file = assembly[j];
                auto data = clang_input(file.name,cpp,messages[j],true,true,arm_linux);
                auto& object = objects[file.index];
                object.assign(data.begin(),data.end());
                MachReader reader{object};
                if (arm_linux) {
                    if (reader.word(0) != 0x464c457f || reader.word(4) != 0x00010102 ||
                        reader.word(16) != 0x00b70001)
                        throw runtime_error("expected AArch64 ELF object for " + file.name);
                } else if (reader.word(0) != 0xfeedfacf || reader.word(4) != 0x0100000c || reader.word(12) != 1)
                    throw runtime_error("expected ARM64 Mach-O object for " + file.name);
            } catch (...) {
                failures[j] = std::current_exception();
            }
        });
        for (size_t j = 0; j < assembly.size(); ++j) {
            if (diagnostics.size() < (4 << 20))
                diagnostics.append(messages[j], 0, (4 << 20) - diagnostics.size());
            if (failures[j]) std::rethrow_exception(failures[j]);
        }
        asm_ms = ms(start_asm, Clock::now());
    }
    const auto compiled = Clock::now();
    if (linking) {
        link.publish(objects,diagnostics);
    } else if (!archive.empty()) {
        publish_archive(archive, outputs, objects, arm64 && !arm_linux);
    } else if (codegen && !repeat) {
        // Only publish after all codegen and verification have succeeded.
        // Exclusive creation prevents aliases on case-insensitive volumes
        // from racing one another. Keep overwrites in input order.
        const bool parallel = fresh && n > 1 && jobs > 1;
        auto write_one = [&](size_t i) {
            const auto& path = outputs[i];
            write_object(path,objects[i],parallel);
        };
        if (parallel) {
            // Above four writers directory contention dominated on APFS.
            workers.reserve(std::min(jobs, 4u));
            workers.run(n, write_one);
        } else {
            for (size_t i = 0; i < n; ++i) write_one(i);
        }
    }
    double write_ms = ms(compiled, Clock::now()) - link.elapsed;
    size_t functions = 0, assembled = 0, external = assembly.size(), shared = 0, shared_tokens = 0, state_hits = 0;
    for (auto c : counts) {
        functions += c.functions;
        assembled += c.assembled;
        external += c.external;
        shared += c.shared_tokens != 0;
        shared_tokens += c.shared_tokens;
        state_hits += c.state_hit;
    }
    double mb = times.bytes / 1e6;
    char line[1024];
    snprintf(line, sizeof(line), "%s jobs=%u units=%zu bytes=%zu tokens=%zu samples=%zu gpu_ms=%.3f front_ms=%.3f "
           "front_MB/s=%.2f total_ms=%.3f MB/s=%.2f setup_ms=%.3f wall_ms=%.3f metal_allocs=%zu gpu_functions=%zu functions=%zu asm_functions=%zu asm_external_tus=%zu lower_ms=%.3f write_ms=%.3f%s\n",
           metal ? "metal" : "cpu", jobs, n, times.bytes, times.tokens, size_t(repeat ? repeat : 1),
           times.device, times.lex, times.lex ? 1000*mb/times.lex : 0.0,
           times.totals+asm_ms, (times.totals+asm_ms) ? 1000*mb/(times.totals+asm_ms) : 0.0,
           times.setup, ms(start,Clock::now()), times.allocations, arm64 ? times.gpu_parsed : metal && !host_codegen ? functions-assembled : size_t(0), functions, assembled, external, times.lowering, write_ms, check && !batches.empty() ? " verified" : "");
    result = line;
    if (linking) {
        snprintf(line, sizeof(line), " link_ms=%.3f link_inputs=%zu",link.elapsed,link.inputs.size()-n);
        result.insert(result.size()-1, line);
    }
    if (!assembly.empty()) {
        snprintf(line, sizeof(line), " asm_inputs=%zu asm_ms=%.3f", assembly.size(), asm_ms);
        result.insert(result.size()-1, line);
    }
    if (arm64) result.insert(result.size()-1, string(arm_linux ? " target=arm64-linux" : " target=arm64-darwin") + " gpu_parsed=" +
                             std::to_string(times.gpu_parsed) +
                             " gpu_macho_objects=" + std::to_string(times.gpu_macho_objects) +
                             " gpu_macho_bytes=" + std::to_string(times.gpu_macho_bytes) +
                             " gpu_parse_tokens=" + std::to_string(times.gpu_parse_tokens) +
                             " definition_tokens=" + std::to_string(times.definition_tokens) +
                             " arm_flow=" + std::to_string(times.arm_flow) +
                             " arm_declarations=" + std::to_string(times.arm_declarations) +
                             " gpu_declarations=" + std::to_string(times.gpu_declarations) +
                             " gpu_declaration_tokens=" + std::to_string(times.gpu_declaration_tokens));
    snprintf(line, sizeof(line), " metal_submits=%zu metal_wait_ms=%.3f pp_fused=%zu batches=%zu",
             times.submissions, times.wait, times.fused, batches.size());
    result.insert(result.size()-1, line);
    if (arm64 && codegen) {
        if (schedule) schedule->observe(policy,scheduling_ms,times.definition_tokens,functions,longest,
            std::min(jobs,std::max(1u,std::thread::hardware_concurrency())));
        snprintf(line,sizeof(line)," arm_policy=%s arm_samples=%zu arm_schedule_ms=%.3f",
                 ArmSchedule::name(policy),schedule ? schedule->rounds : size_t(0),scheduling_ms);
        result.insert(result.size()-1,line);
        snprintf(line, sizeof(line), " gpu_grammar_tokens=%zu gpu_decl_spans=%zu gpu_stmt_spans=%zu gpu_expr_spans=%zu"
                 " gpu_name_candidates=%zu gpu_name_hits=%zu gpu_index_hits=%zu",
                 times.grammar_tokens,times.grammar_decls,times.statements,times.expressions,
                 times.resolved,times.confirmed,times.indexed);
        result.insert(result.size()-1,line);
        snprintf(line, sizeof(line), " arm_workers=%zu arm_auto=%u arm_cpu_units=%zu arm_tail_ms=%.3f arm_ir_ops=%zu arm_ir_literals=%zu arm_scratch_bytes=%zu",
                 times.arm_workers, unsigned(arm_auto), times.arm_cpu_units, times.arm_tail_ms, times.arm_ir_ops, times.arm_ir_literals, times.arm_scratch);
        result.insert(result.size()-1, line);
        snprintf(line, sizeof(line), " arm_collect_ms=%.3f arm_stage_ms=%.3f arm_emit_ms=%.3f %s=%.3f arm_record_bytes=%zu arm_fields=%zu gpu_parallel_blocks=%zu gpu_parallel_tokens=%zu"
                 " gpu_statement_lists=%zu gpu_expression_parts=%zu gpu_scattered_blocks=%zu gpu_expression_trees=%zu gpu_typed_operators=%zu gpu_type_candidates=%zu",
                 times.record, times.staging, times.lower_wall, arm_linux ? "elf_ms" : "macho_ms", times.assembly, times.arm_record_bytes, times.arm_fields, times.parallel_blocks, times.parallel_tokens,
                 times.list_blocks, times.expression_blocks, times.scattered_blocks, times.tree_blocks, times.tree_operators, times.type_candidates);
        result.insert(result.size()-1, line);
    }
    if (lower) {
        snprintf(line, sizeof(line), " ir_ops=%zu staged_ops=%zu record_ms=%.3f stage_ms=%.3f lower_wall_ms=%.3f elf_prep_ms=%.3f elf_ms=%.3f",
                 times.ir_ops, times.staged_ops, times.record, times.staging, times.lower_wall, times.elf_prep, times.assembly);
        result.insert(result.size()-1, line);
    }
    if (times.has_raw) {
        snprintf(line, sizeof(line), " pp=%s pp_ms=%.3f pp_gpu_ms=%.3f pp_candidates=%zu pp_headers=%zu pp_hits=%zu"
                 " pp_expansions=%zu pp_reused=%zu pp_reused_bytes=%zu",
                 native ? "native" : "clang", times.pp, times.pp_gpu, times.candidates,
                 times.headers, times.hits, times.expansions, times.reused, times.reused_bytes);
        result.insert(result.size()-1, line);
    }
    if (!manifest.empty()) {
        result.insert(result.size()-1, " pp_retained=" + std::to_string(times.retained));
        snprintf(line, sizeof(line), " pp_plan_hits=%zu pp_plan_bytes=%zu",
                 session.cache.plan_hits(), session.cache.plan_bytes());
        result.insert(result.size()-1, line);
        snprintf(line, sizeof(line), " state_hits=%zu state_bytes=%zu", state_hits, session.declarations.state_bytes());
        result.insert(result.size()-1, line);
        snprintf(line, sizeof(line), " decl_hits=%zu decl_tokens=%zu decl_cache_bytes=%zu",
                 shared, shared_tokens, session.declarations.bytes());
        result.insert(result.size()-1, line);
        snprintf(line, sizeof(line), " lex_hits=%zu lex_tokens=%zu lex_cache_bytes=%zu",
                 times.lex_hits, times.lex_tokens, session.declarations.token_bytes());
        result.insert(result.size()-1, line);
    }
    if (check && lower)
        result.insert(result.size() - 1, " gpu_integer_ops=" + std::to_string(times.selected));
    if (batches.size() > 1) {
        snprintf(line, sizeof(line), " pipeline_ms=%.3f", ms(begin, compiled));
        result.insert(result.size() - 1, line);
    }
}

void run(Session& session, const Request& argv, string& result, string& diagnostics) {
    try {
        BuildRequest{session}.run(argv, result, diagnostics);
    } catch (const RetryPlans&) {
        // The cache has been emptied and the speculative command drained.
        // Rebuild once with the new headers, before any object is published.
        BuildRequest{session}.run(argv, result, diagnostics);
    }
}
} // namespace

int main(int argc, char** argv) {
    Session session;
    string out, err;
    try {
        Request args(argv, argv+argc);
        if (argc >= 2 && args[1] == "--daemon") {
            session.daemon = true;
            const char* env = getenv("GPUCC_DAEMON_SOCK");
            string path = env && *env ? env : "/tmp/gpucc_metal_" + std::to_string(getuid()) + ".sock";
            if (argc == 4 && args[2] == "--daemon-sock") path = args[3];
            else if (argc != 2) throw runtime_error("usage: gpucc --daemon [--daemon-sock PATH]");
            serve(path, [&](const Request& request, string& output, string& errors){
                run(session, request, output, errors);
            });
        } else {
            run(session, args, out, err);
            std::cout << out;
            std::cerr << err;
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << err << "gpucc: " << e.what() << "\n";
        return 1;
    }
}
