#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string_view>
#include "host.hpp"
#include "preprocess.hpp"
#include "../gpu_lexer.cuh"
#include "../gpu_func_codegen.cuh"
#include "elf.hpp"

namespace gpucc {
using std::runtime_error;

// Read the final symbol table, including assembler definitions, aliases
// and weak definitions. Names borrow storage from the completed object.
std::vector<std::string_view> elf_definitions(const Bytes& object) {
    auto require = [](bool valid) {
        if (!valid) throw runtime_error("invalid ELF while building archive index");
    };
    auto read = [&](size_t offset, auto& value) {
        require(offset <= object.size() && sizeof(value) <= object.size() - offset);
        memcpy(&value, object.data() + offset, sizeof(value));
    };
    Elf64_Ehdr_Dev header;
    read(0, header);
    require(header.e_shentsize == sizeof(Elf64_Shdr_Dev) && header.e_shoff <= object.size());
    auto section = [&](unsigned i) {
        require(i < header.e_shnum);
        Elf64_Shdr_Dev s;
        read(header.e_shoff + i * sizeof(s), s);
        require(s.sh_offset <= object.size() && s.sh_size <= object.size() - s.sh_offset);
        return s;
    };
    std::vector<std::string_view> result;
    for (unsigned i = 0; i < header.e_shnum; ++i) {
        Elf64_Shdr_Dev s;
        read(header.e_shoff + i * sizeof(s), s);
        if (s.sh_type != 2) continue; // SHT_SYMTAB
        const auto table = section(i);
        const auto strings = section(table.sh_link);
        require(table.sh_entsize == sizeof(Elf64_Sym_Dev) && !(table.sh_size % table.sh_entsize));
        std::string_view names(reinterpret_cast<const char*>(object.data() + strings.sh_offset), strings.sh_size);
        for (size_t j = table.sh_info; j < table.sh_size / table.sh_entsize; ++j) {
            Elf64_Sym_Dev sym;
            read(table.sh_offset + j * sizeof(sym), sym);
            if (!sym.st_shndx || !(sym.st_info >> 4) || !sym.st_name) continue;
            auto end = names.find('\0', sym.st_name);
            require(end != names.npos);
            result.push_back(names.substr(sym.st_name, end - sym.st_name));
        }
        return result;
    }
    throw runtime_error("missing ELF symbol table for archive");
}

void Batch::layout(const std::vector<size_t>& sizes, unsigned copies) {
    size_t bytes = 0;
    for (size_t n : sizes) {
        if (n >= (1u << 30) || (bytes += n + 1) >= (1u << 30) / copies)
            throw runtime_error("split inputs into batches below 1 GiB");
    }
    if (sizes.size()*copies > (1u << 20)) throw runtime_error("too many translation units");
    ts = {};
    units.clear();
    for (unsigned i = 0; i < copies; ++i) {
        for (size_t n : sizes) {
            TuDesc td{};
            td.tu_id = units.size();
            td.pp_off = ts.src_size;
            td.pp_len = n;
            units.push_back(td);
            ts.src_size += n + 1;
        }
    }
    ts.src_cap = ts.cap_tokens = ts.src_size + 16;
}

void Batch::host_storage() {
    // Scalar token ranges have gaps between units. The inliner bounds
    // token indices against this high-water mark rather than the sum.
    ts.total_tokens = ts.cap_tokens;
    // Keep the high-water size between batches. Re-growing the vectors
    // needlessly zeroes the tail that the lexer will overwrite.
    if (source.size() < ts.src_cap) source.resize(ts.src_cap);
    ts.d_src = source.data();
    if (kind.size() < ts.cap_tokens) kind.resize(ts.cap_tokens);
    if (off.size() < ts.cap_tokens) off.resize(ts.cap_tokens);
    if (len.size() < ts.cap_tokens) len.resize(ts.cap_tokens);
    if (value.size() < ts.cap_tokens) value.resize(ts.cap_tokens);
    if (flags.size() < ts.cap_tokens) flags.resize(ts.cap_tokens);
    ts.d_kind = kind.data();
    ts.d_off = off.data();
    ts.d_len = len.data();
    ts.d_val = value.data();
    ts.d_flags = flags.data();
}

void Batch::lex_cpu(size_t i, uint32_t bytes, uint32_t tokens) {
    auto& td = units[i];
    uint32_t start = td.tok_start = td.pp_off;
    uint32_t end = start + td.pp_len + 1;
    td.tok_count = tokens + tokenize_range<true>(ts.d_src, end, start+bytes, end, start+tokens,
        ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags, 0, nullptr, nullptr, unicode_literals);
    for (uint32_t j = start+tokens; j < start + td.tok_count; ++j) {
        ts.d_val[j] = 0;
        lex_classify_and_store_one(ts.d_src, j, ts.d_kind[j], ts.d_flags[j], ts.d_off[j],
            ts.d_len[j], ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
    }
}

// The GPU handles short decimals. All other literals keep the shared
// parser's FP64, suffix, base and character escape semantics.
void Batch::finish_metal(size_t index, uint32_t tokens) {
    static_assert(unsigned(TK_COUNT) <= unsigned(PENDING_LITERAL));
    auto& td = units[index];
    const uint32_t end = td.tok_start + td.tok_count;
    for (uint32_t j = td.tok_start+tokens; j < end; ++j) {
        auto p = static_cast<const uint8_t*>(memchr(ts.d_kind+j, PENDING_LITERAL, end-j));
        if (!p) break;
        j = p-ts.d_kind;
        lex_classify_and_store_one(ts.d_src, j, ts.d_val[j], ts.d_flags[j], ts.d_off[j],
            ts.d_len[j], ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
    }
}

void Batch::index_tokens(size_t i, uint32_t tokens) {
    const auto& td = units[i];
    const uint32_t end = td.tok_start + td.tok_count;
    if (!td.tok_count || ts.d_kind[end-1] != TK_EOF || ts.d_off[end-1] != td.pp_off + td.pp_len)
        throw runtime_error("missing TU terminator");
    // Chain open delimiters through d_match itself, then replace both endpoints.
    uint32_t top = UINT32_MAX;
    for (uint32_t j = td.tok_start+tokens; j < end; ++j) {
        uint8_t k = ts.d_kind[j];
        ts.d_match[j] = UINT32_MAX;
        if (k < TK_LPAREN || k > TK_RBRACE) continue;
        if ((k - TK_LPAREN) % 2 == 0) {
            ts.d_match[j] = top;
            top = j;
        } else {
            if (top == UINT32_MAX || ts.d_kind[top] + 1 != k)
                throw runtime_error("unexpected closing delimiter at byte " + std::to_string(ts.d_off[j]));
            uint32_t prev = ts.d_match[top];
            ts.d_match[top] = j;
            ts.d_match[j] = top;
            top = prev;
        }
    }
    if (top != UINT32_MAX) throw runtime_error("unclosed delimiter");
}

void Batch::verify(size_t i) const {
    auto& td = units[i];
    Batch ref;
    ref.unicode_literals = unicode_literals;
    ref.layout({td.pp_len}, 1);
    ref.host_storage();
    memcpy(ref.ts.d_src, ts.d_src + td.pp_off, td.pp_len);
    ref.lex_cpu(0);
    if (ts.d_match) {
        ref.match.resize(ref.ts.cap_tokens);
        ref.ts.d_match = ref.match.data();
        ref.index_tokens(0);
    }
    if (td.tok_count != ref.units[0].tok_count) throw runtime_error("token count mismatch");
    for (uint32_t k = 0; k < td.tok_count; ++k) {
        uint32_t j = td.tok_start + k;
        if (ts.d_match) {
            uint32_t expected = ref.match[k] == UINT32_MAX ? UINT32_MAX : ref.match[k] + td.tok_start;
            if (ts.d_match[j] != expected)
                throw runtime_error("delimiter index mismatch at token " + std::to_string(j));
        }
        uint8_t kind = ts.d_kind[j];
        if (kind != ref.kind[k] || ts.d_off[j] != td.pp_off + ref.off[k] ||
            ts.d_len[j] != ref.len[k] || ts.d_flags[j] != ref.flags[k] ||
            ((kind == TK_IDENT || kind == TK_INT || kind == TK_FLOAT || kind == TK_CHAR) &&
             ts.d_val[j] != ref.value[k]))
            throw runtime_error("token mismatch at TU " + std::to_string(i) + ", byte " +
                                std::to_string(ref.off[k]));
    }
}

// Large fixed-capacity pools live off the stack, one per worker. Only the
// allocated part of .data needs clearing between translation units.
struct Workspace {
    TypeRec types[65536];
    FieldRec fields[131072];
    FuncParamRec params[131072];
    SymRec syms[65536];
    int32_t sym_hash[TU_SYM_HASH_CAP], tag_hash[TU_SYM_HASH_CAP];
    uint8_t rodata[8<<20], data[8<<20];
    RelocRec data_relocs[65536], rel[65536];
    char synth[1<<20];
    FuncJob jobs[16384];
    FuncScratch sc;
    uint8_t code[4<<20];
    CustomSecRec custom[MAX_CUSTOM_SECS_TU];
    CustomDataItem items[4096];
    char asm_text[2<<20];
    uint32_t used, ro_used;
};

} // namespace gpucc
#include "decl_cache.hpp"
namespace gpucc {

// Keep only the data the ELF writer needs while workers advance to the
// next TU. A whole batch shares one GPU dispatch for x86 lowering.
struct ObjectData {
    ElfPlan plan;
    std::vector<SymRec> syms;
    std::vector<Alias> aliases;
    std::vector<uint32_t> sizes;
    std::vector<uint32_t> function_symbols;
    std::vector<RelocRec> relocations;
    Bytes rodata, data, assembly;
    std::vector<CustomSecRec> custom;
    std::vector<CustomDataItem> items;
    std::vector<char> names;
    uint32_t bss_size;
};

void UnitIR::reset(uint32_t token_count) {
    spill.clear();
    count = 0;
    // Avoid speculative writes for unrelated batches (e.g. kernel builds).
    if (token_count != tokens) mapped = nullptr;
    tokens = token_count;
}

void UnitIR::detach() {
    if (mapped && count) spill.assign(mapped, mapped+count);
    mapped = nullptr;
}

void UnitIR::append(const IrOp* ops, uint32_t n) {
    if (n >= (1u<<28) - count) throw runtime_error("too many IR instructions");
    if (mapped && count+n <= capacity) {
        memcpy(mapped+count, ops, n*sizeof(IrOp));
    } else {
        detach();
        spill.insert(spill.end(), ops, ops+n);
    }
    count += n;
}

void UnitIR::prepare_elf() {
    data->plan.prepare(data->syms);
}

Bytes UnitIR::assemble(const char* source) {
    auto& d = *data;
    TuEnv e{};
    e.syms = d.syms.data(); e.num_syms = d.syms.size();
    e.num_types = d.sizes.size();
    e.data_relocs = d.relocations.data(); e.num_data_relocs = d.relocations.size();
    e.rodata = d.rodata.data(); e.rodata_size = d.rodata.size();
    e.data = d.data.data(); e.data_size = d.data.size();
    e.synth_names = d.names.data();
    e.bss_size = d.bss_size;
    e.custom_secs = d.custom.data(); e.num_custom_secs = d.custom.size();
    e.cdata_items = d.items.data(); e.num_cdata_items = d.items.size();
    Sections output;
    output.custom.resize(e.num_custom_secs);
    if (!functions.empty()) {
        auto first = offset(functions.front().first);
        auto limit = offset(functions.back().first + functions.back().count);
        output.text.bytes.reserve(limit.code - first.code + 15 * functions.size());
        output.text.relocs.reserve(limit.relocs - first.relocs);
    }
    for (size_t i = 0; i < functions.size(); ++i) {
        auto& f = functions[i];
        auto begin = offset(f.first), end = offset(f.first + f.count);
        output.append(e, d.function_symbols[i], code + begin.code, end.code - begin.code,
                      relocations + begin.relocs, end.relocs - begin.relocs, begin.code);
    }
    return merge(elf(e, source, output, d.aliases, d.sizes.data(), &d.plan), d.assembly);
}

// Only emit header helpers that survive constant folding. Referencing a
// function in a dead branch must not pull it (or its externs) into the ELF.
struct KernelJobs {
    TuEnv& e;
    const TokenStreamSoA& ts;
    FuncJob* jobs;
    std::vector<int> index;
    std::vector<uint32_t> queue;
    std::vector<bool> live;

    void mark(uint32_t sid) {
        if (sid >= index.size() || index[sid] < 0) return;
        auto i = index[sid];
        if (!live[i]) { live[i] = true; queue.push_back(i); }
    }
    void named(const char* word, uint32_t n) {
        auto id = tu_find_sym(e, ts.d_src, e.sym_hash, fnv1a_hash(word, n), word, n);
        if (id >= 0) mark(id);
    }
    void assembly(const char* p, uint32_t len) {
        for (uint32_t i = 0; i < len;) {
            uint32_t start = i;
            while (i < len && lex_is_id_c(p[i])) ++i;
            if (i != start) named(p + start, i-start);
            ++i;
        }
    }
    void data(uint32_t first) {
        for (uint32_t r = first; r < e.num_data_relocs; ++r)
            if (e.data_relocs[r].target_kind == REL_SYM) mark(e.data_relocs[r].target_id);
    }
    bool constant(uint32_t start, uint32_t end, int64_t& value) {
        if (start >= end || end-start > 4096) return false;
        TokCursor c{&ts, start, end, nullptr};
        ConstEval eval{c, e, 0, nullptr};
        return eval.check_const_p_range(start, end, 0, &value);
    }
    void prepare(uint32_t count) {
        index.assign(e.num_syms, -1);
        live.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto& j = jobs[i];
            auto& sym = e.syms[j.sym_id];
            index[j.sym_id] = i;
            if (!(j.func_flags & 128) || sym.is_referenced) mark(j.sym_id);
            // Specialize functions with a boolean parameter guarding an
            // early return, but only for calls with a known argument.
            auto& type = e.types[j.type_id];
            if ((j.func_flags & 128) && !(j.func_flags & 1) && type.members_count <= 8 &&
                !type.is_variadic && !ty_is_agg(e.types[type.base]) && j.tok_len <= 1024) {
                uint32_t mask = 0;
                for (uint32_t k = 0; k < type.members_count; ++k) {
                    auto& param = e.params[type.members_start+k];
                    if (e.types[param.type_id].kind != TY_BOOL || !param.name_hash) continue;
                    for (uint32_t t = j.body_start; t+2 < j.body_end; ++t) {
                        if (ts.d_kind[t] != TK_IF || ts.d_kind[t+1] != TK_LPAREN) continue;
                        auto rp = ts.d_match[t+1];
                        auto after = rp+1;
                        if (ts.d_kind[after] == TK_LBRACE) ++after;
                        if (ts.d_kind[after] != TK_RETURN) continue;
                        for (uint32_t u = t+2; u < rp; ++u)
                            if (ts.d_kind[u] == TK_IDENT && ts.d_val[u] == param.name_hash)
                                mask |= 1u << k;
                    }
                }
                if (mask && !memchr(ts.d_kind+j.body_start, TK_STATIC, j.tok_len)) {
                    sym.is_inline_asm = 4;
                    sym.body_start = j.body_start;
                    sym.body_end = j.body_end;
                    sym.val = mask;
                }
            }
            if (!(j.func_flags & 1) || j.tok_len > 320 || !e.types[j.type_id].members_count ||
                !memchr(ts.d_kind+j.body_start, TK_ASM, j.tok_len)) continue;
            // Inline helpers with immediate constraints so their operands
            // see the call site's constants (e.g. Linux static_cpu_has).
            for (uint32_t t = j.body_start; t < j.body_end; ++t) {
                if (ts.d_kind[t] != TK_STR) continue;
                std::string_view part(ts.d_src+ts.d_off[t], ts.d_len[t]);
                if (part == "\"i\"" || part.find("%c") != part.npos || part.find("%P") != part.npos) {
                    sym.is_inline_asm = 1;
                    sym.body_start = j.body_start;
                    sym.body_end = j.body_end;
                    break;
                }
            }
        }
        for (uint32_t k = 0; k < e.num_syms; ++k) {
            auto& s = e.syms[k];
            if (s.is_alias) named(tu_str_ptr(e, ts.d_src, s.alias_off), s.alias_len);
        }
        data(0);
        for (uint32_t k = 0; k < e.num_top_asms; ++k)
            assembly(e.asm_text + e.top_asm_offs[k], e.top_asm_lens[k]);
        // Propagate the constants used as configuration guards, including
        // static helpers that call another constant-returning helper.
        // A later pass can only change the outcome through a call to a
        // newly constant helper. Track names conservatively, including
        // functions folded earlier in the current pass.
        uint64_t folded[64]{};
        auto bit = [](uint64_t hash) { return uint64_t(1) << ((hash >> 6) & 63); };
        auto may_change = [&](uint32_t first, uint32_t last) {
            for (uint32_t p = first; p+1 < last; ++p) {
                if (ts.d_kind[p] != TK_IDENT || ts.d_kind[p+1] != TK_LPAREN) continue;
                uint64_t h = ts.d_val[p];
                if (folded[h & 63] & bit(h)) return true;
            }
            return false;
        };
        for (int pass = 0; pass < 3; ++pass) {
            bool changed = false;
            for (uint32_t i = 0; i < count; ++i) {
                const auto& j = jobs[i];
                auto& s = e.syms[j.sym_id];
                if (!(j.func_flags & 128) || s.is_inline_asm || s.is_weak) continue;
                uint32_t start = j.body_start+1, end = j.body_end;
                int64_t value;
                if (ts.d_kind[start] == TK_IF && ts.d_kind[start+1] == TK_LPAREN) {
                    auto rp = ts.d_match[start+1];
                    if (rp+3 >= end || ts.d_kind[rp+1] != TK_RETURN) continue;
                    if (pass && !may_change(start+2, end)) continue;
                    if (!constant(start+2, rp, value) || !value) continue;
                    start = rp+1;
                    end = start+1;
                    while (end < j.body_end && ts.d_kind[end] != TK_SEMI) ++end;
                    ++end;
                } else if (ts.d_kind[start] != TK_RETURN || ts.d_kind[end-1] != TK_SEMI ||
                           (pass && !may_change(start+1, end-1))) continue;
                if (ts.d_kind[end-1] != TK_SEMI || !constant(start+1, end-1, value)) continue;
                folded[s.name_hash & 63] |= bit(s.name_hash);
                s.is_inline_asm = 2;
                s.body_start = uint32_t(value);
                s.body_end = uint32_t(uint64_t(value) >> 32);
                changed = true;
            }
            if (!changed) break;
        }
    }
    void visit(const IrOp* ops, uint32_t n, uint32_t first_data) {
        for (uint32_t i = 0; i < n; ++i) {
            auto& op = ops[i];
            if (op.op == IR_CALL_SYM || op.op == IR_MOV_RIP_GOT || op.op == IR_MOV_SYM_32S ||
                (op.op == IR_LEA_RIP_RELOC && op.r2 == REL_SYM)) mark(uint32_t(op.imm));
            if (op.op == IR_INLINE_ASM) assembly(e.asm_text+uint32_t(op.imm), uint32_t(op.imm >> 32));
        }
        data(first_data);
    }
    void finish() {
        for (size_t i = 0; i < live.size(); ++i) {
            if (live[i]) continue;
            auto& s = e.syms[jobs[i].sym_id];
            s.linkage = LINK_LOCAL;
            s.is_defined = 0;
        }
    }
};

// Preserve Arch A expression selection. Arch D normally enables extra IR
// peepholes, which would make byte-for-byte differential testing impossible.
struct Recorder : X64IrRec {
    bool defer_selection = false;
    // Relative indices survive concatenating all functions and TUs.
    void patch_branch(uint32_t from, uint32_t to) {
        if (from < cap) ops[from].imm = uint64_t(int64_t(to)-from);
    }
    bool try_get_single_imm(uint32_t, int64_t&) const { return false; }
    bool try_pop_rax_load(uint32_t) { return false; }
};

Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags, UnitIR* ir, CompileStats& stats,
              DeclCache* cache, uint32_t header_bytes, const std::string* state_key) {
    thread_local std::unique_ptr<Workspace> workspace;
    // A failed TU may leave dirty sections. Discard that worker's pools on
    // the next request instead of exposing a partial initializer.
    if (!workspace) workspace = std::make_unique<Workspace>();
    struct ResetOnError {
        std::unique_ptr<Workspace>& ptr;
        ~ResetOnError() { if (std::uncaught_exceptions()) ptr.reset(); }
    } reset{workspace};
    auto& w = *workspace;
    TuEnv e{};
    e.types = w.types;             e.max_types = std::size(w.types);
    e.fields = w.fields;           e.max_fields = std::size(w.fields);
    e.params = w.params;           e.max_params = std::size(w.params);
    e.syms = w.syms;               e.max_syms = std::size(w.syms);
    e.rodata = w.rodata;           e.rodata_cap = sizeof(w.rodata);
    e.data = w.data;               e.data_cap = sizeof(w.data);
    e.data_relocs = w.data_relocs; e.max_data_relocs = std::size(w.data_relocs);
    e.synth_names = w.synth;       e.synth_cap = sizeof(w.synth);
    e.custom_secs = w.custom;      e.max_custom_secs = std::size(w.custom);
    e.cdata_items = w.items;      e.max_cdata_items = std::size(w.items);
    e.asm_text = w.asm_text;      e.asm_text_cap = sizeof(w.asm_text);
    e.sym_hash = w.sym_hash;
    e.tag_hash = w.tag_hash;
    e.wave_src = ts.d_src;
    e.compile_flags = flags;
    e.single_threaded = 1;
    // Clear alignment padding too, including on a different request.
    memset(w.data, 0, w.used);
    memset(w.rodata, 0, w.ro_used);

    stats = {};
    auto& count = stats.functions;
    bool kernel = flags & CF_KERNEL_MODEL;
    KernelJobs todo{e, ts, w.jobs};
    if (state_key && cache->restore(*state_key, ts, td, w, e, count, todo.queue)) {
        stats.state_hit = true;
        todo.index.assign(e.num_syms, -1);
        todo.live.resize(count);
        for (uint32_t i = 0; i < count; ++i) todo.index[w.jobs[i].sym_id] = i;
        for (auto i : todo.queue) todo.live[i] = true;
    } else {
        memset(w.sym_hash, -1, sizeof(w.sym_hash));
        memset(w.tag_hash, -1, sizeof(w.tag_hash));
        TuDesc rest = td;
        if (cache) cache->parse(ts, rest, w, e, header_bytes, stats);
        run_tu_decl_pass_dev(ts, rest, e, w.jobs, std::size(w.jobs), count, &w.sc.dscr, count);
        if (rest.error_code || count >= std::size(w.jobs)) throw runtime_error("declaration pass failed");
        e.single_threaded = 1;
        if (e.num_syms > e.max_syms || e.num_data_relocs > e.max_data_relocs ||
            e.num_custom_secs > e.max_custom_secs) throw runtime_error("declaration capacity exceeded");
        if (kernel) todo.prepare(count);
        if (state_key) cache->save(*state_key, td, w, e, count, todo.queue);
    }
    if (ir) {
        ir->reset(td.tok_count);
        ir->functions.clear();
        if (!ir->data) ir->data = std::make_shared<ObjectData>();
        ir->data->function_symbols.clear();
    }
    Sections output;
    output.custom.resize(e.num_custom_secs);
    Assembly assembly;
    for (uint32_t i = 0; i < (kernel ? todo.queue.size() : count); ++i) {
        auto& j = w.jobs[kernel ? todo.queue[i] : i];
        uint32_t first_data = e.num_data_relocs;
        auto generate = [&](auto& fc) {
            fc.cur = {&ts, j.body_start, j.body_end + 1, &w.sc.dscr};
            fc.wave_ts = &ts;
            fc.env = &e;
            fc.sc = &w.sc;
            w.sc.dscr.field_sp = w.sc.dscr.param_sp = w.sc.if_jmp_sp = 0;
            fc.func_sym_id = j.sym_id;
            fc.func_type_id = j.type_id;
            fc.compile_function();
            if (fc.a.overflow || fc.err_code)
                throw runtime_error("function codegen failed at byte " + std::to_string(ts.d_off[j.body_start]) +
                                    " (error " + std::to_string(fc.err_code) + ")");
        };
        if (ir || kernel || memchr(ts.d_kind+j.body_start, TK_ASM, j.tok_len)) {
            constexpr uint32_t max_ops = 1u << 20;
            thread_local std::unique_ptr<IrOp[]> scratch(new IrOp[max_ops]);
            auto before = e.asm_text_used;
            FuncCompilerT<Recorder, true> fc{};
            fc.a.defer_selection = ir != nullptr;
            fc.a.ops = scratch.get();
            fc.a.cap = max_ops;
            generate(fc);
            if (e.asm_text_used > e.asm_text_cap) throw runtime_error("assembly pool full");
            if (e.num_data_relocs > e.max_data_relocs) throw runtime_error("too many data relocations");
            if (kernel) todo.visit(fc.a.ops, fc.a.pos, first_data);
            if (e.asm_text_used != before) {
                assembly.add(e, ts.d_src, j.sym_id, fc.a.ops, fc.a.pos);
                ++stats.assembled;
            } else if (ir) {
                ir->functions.push_back({ir->count, fc.a.pos});
                ir->data->function_symbols.push_back(j.sym_id);
                ir->append(fc.a.ops, fc.a.pos);
            } else {
                // Raw inline instructions can be encoded directly. Resolve
                // branches after instruction sizes are known.
                auto& a = fc.a;
                X64Asm x{w.code, 0, sizeof(w.code), w.rel, 0, uint32_t(std::size(w.rel)), false};
                thread_local std::vector<uint32_t> positions;
                positions.resize(a.pos+1);
                for (uint32_t p = 0; p < a.pos; ++p) {
                    positions[p] = x.pos;
                    auto op = a.ops[p];
                    if (op.op == IR_PROLOGUE_SUB_RSP && !op.imm) {
                        x.rex(true, 0, 0, RSP); x.emit8(0x81); x.modrm(3, 5, RSP); x.emit32(0);
                    } else emit_one_ir_op(op, {}, x);
                }
                if (x.overflow) throw runtime_error("host instruction overflow");
                positions[a.pos] = x.pos;
                for (uint32_t p = 0; p < a.pos; ++p) {
                    auto op = a.ops[p];
                    if (op.op != IR_JMP && op.op != IR_JCC) continue;
                    x.patch_branch(positions[p+1]-4, positions.at(p + uint32_t(op.imm)));
                }
                output.append(e, j.sym_id, w.code, x.pos, w.rel, x.num_relocs);
            }
            continue;
        }
        FuncCompiler fc{};
        fc.a = {w.code, 0, sizeof(w.code), w.rel, 0, uint32_t(std::size(w.rel)), false};
        generate(fc);
        output.append(e, j.sym_id, w.code, fc.a.pos, w.rel, fc.a.num_relocs);
    }
    if (e.num_types > e.max_types || e.num_fields > e.max_fields || e.num_params > e.max_params ||
        e.num_syms > e.max_syms || e.data_size > e.data_cap || e.rodata_size > e.rodata_cap ||
        e.num_data_relocs > e.max_data_relocs || e.synth_used > e.synth_cap)
        throw runtime_error("translation unit exceeds compiler capacity");
    if (e.num_custom_secs > e.max_custom_secs || e.num_cdata_items >= e.max_cdata_items ||
        e.asm_text_used > e.asm_text_cap)
        throw runtime_error("section or assembly capacity exceeded, sections=" + std::to_string(e.num_custom_secs) +
                            " data=" + std::to_string(e.num_cdata_items) + " asm=" + std::to_string(e.num_top_asms));
    if (kernel) { todo.finish(); count = todo.queue.size(); }
    auto aliases = resolve_aliases(e, ts.d_src);
    auto extra = assembly.finish(e, ts.d_src, aliases, stats.external);
    w.used = e.data_size;
    w.ro_used = e.rodata_size;
    if (ir) {
        auto& d = *ir->data;
        d.aliases = std::move(aliases);
        d.syms.assign(e.syms, e.syms + e.num_syms);
        // ELF only needs the object sizes, not the complete type graph.
        d.sizes.resize(e.num_types);
        for (uint32_t i = 0; i < e.num_types; ++i) d.sizes[i] = e.types[i].size;
        d.relocations.assign(e.data_relocs, e.data_relocs + e.num_data_relocs);
        d.rodata.assign(e.rodata, e.rodata + e.rodata_size);
        d.data.assign(e.data, e.data + e.data_size);
        d.names.assign(e.synth_names, e.synth_names + e.synth_used);
        d.bss_size = e.bss_size;
        d.custom.assign(e.custom_secs, e.custom_secs + e.num_custom_secs);
        d.items.assign(e.cdata_items, e.cdata_items + e.num_cdata_items);
        d.assembly = std::move(extra);
        return {};
    }
    output.custom.resize(e.num_custom_secs);
    return merge(elf(e, ts.d_src, output, aliases), extra);
}
} // namespace gpucc
