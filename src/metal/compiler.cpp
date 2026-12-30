#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string_view>
#include "elf.hpp"

namespace gpucc {
using std::runtime_error;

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
    source.resize(ts.src_cap);
    ts.d_src = source.data();
    kind.resize(ts.cap_tokens);
    off.resize(ts.cap_tokens);
    len.resize(ts.cap_tokens);
    value.resize(ts.cap_tokens);
    flags.resize(ts.cap_tokens);
    ts.d_kind = kind.data();
    ts.d_off = off.data();
    ts.d_len = len.data();
    ts.d_val = value.data();
    ts.d_flags = flags.data();
}

void Batch::lex_cpu(size_t i) {
    auto& td = units[i];
    uint32_t start = td.tok_start = td.pp_off;
    uint32_t end = start + td.pp_len + 1;
    td.tok_count = tokenize_range<true>(ts.d_src, end, start, end, start,
        ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
    for (uint32_t j = start; j < start + td.tok_count; ++j) {
        ts.d_val[j] = 0;
        lex_classify_and_store_one(ts.d_src, j, ts.d_kind[j], ts.d_flags[j], ts.d_off[j],
            ts.d_len[j], ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
    }
}

// Metal lacks FP64. Keep character escapes and all numeric literal semantics
// in the shared parser, including hexadecimal floats and suffix handling.
void Batch::finish_metal(size_t index) {
    auto& td = units[index];
    for (uint32_t j = td.tok_start; j < td.tok_start + td.tok_count; ++j) {
        uint8_t k = ts.d_kind[j];
        if (k == TK_INT || k == TK_CHAR)
            lex_classify_and_store_one(ts.d_src, j, k, ts.d_flags[j], ts.d_off[j],
                ts.d_len[j], ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
    }
}

void Batch::index_tokens(size_t i) {
    const auto& td = units[i];
    const uint32_t end = td.tok_start + td.tok_count;
    if (!td.tok_count || ts.d_kind[end-1] != TK_EOF || ts.d_off[end-1] != td.pp_off + td.pp_len)
        throw runtime_error("missing TU terminator");
    // Chain open delimiters through d_match itself, then replace both endpoints.
    uint32_t top = UINT32_MAX;
    for (uint32_t j = td.tok_start; j < end; ++j) {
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

void Batch::validate_codegen(size_t i) const {
    const auto& td = units[i];
    const uint32_t end = td.tok_start + td.tok_count;
    unsigned depth = 0;
    for (uint32_t j = td.tok_start; j+1 < end; ++j) {
        if (ts.d_kind[j] == TK_LBRACE) ++depth;
        if (ts.d_kind[j] == TK_RBRACE) --depth;
        if (ts.d_kind[j] == TK_ASM) {
            // GNU symbol name overrides (in libc declarations) are valid.
            bool rename = !depth && j > td.tok_start &&
                (ts.d_kind[j-1] == TK_RPAREN || ts.d_kind[j-1] == TK_IDENT);
            if (!rename) throw runtime_error("assembly requires the CUDA build");
        }
        if (ts.d_kind[j] != TK_ATTRIBUTE || ts.d_kind[j+1] != TK_LPAREN) continue;
        uint32_t stop = ts.d_match[j+1];
        for (uint32_t a = j+2; a < stop; ++a) {
            if (ts.d_kind[a] != TK_IDENT) continue;
            std::string_view name(ts.d_src + ts.d_off[a], ts.d_len[a]);
            if (name == "section" || name == "__section__" || name == "alias" || name == "__alias__")
                throw runtime_error("custom sections and aliases require the CUDA build");
        }
        j = stop;
    }
}

void Batch::verify(size_t i) const {
    auto& td = units[i];
    Batch ref;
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
    uint32_t used, ro_used;
};

// Keep only the data the ELF writer needs while workers advance to the
// next TU. A whole batch shares one GPU dispatch for x86 lowering.
struct ObjectData {
    std::vector<SymRec> syms;
    std::vector<TypeRec> types;
    std::vector<uint32_t> function_symbols;
    std::vector<RelocRec> relocations;
    Bytes rodata, data;
    std::vector<char> names;
    uint32_t bss_size;
};

Bytes UnitIR::assemble(const char* source) {
    auto& d = *data;
    TuEnv e{};
    e.syms = d.syms.data(); e.num_syms = d.syms.size();
    e.types = d.types.data(); e.num_types = d.types.size();
    e.data_relocs = d.relocations.data(); e.num_data_relocs = d.relocations.size();
    e.rodata = d.rodata.data(); e.rodata_size = d.rodata.size();
    e.data = d.data.data(); e.data_size = d.data.size();
    e.synth_names = d.names.data();
    e.bss_size = d.bss_size;
    Bytes text;
    std::vector<RelocRec> rel;
    for (size_t i = 0; i < functions.size(); ++i) {
        auto& f = functions[i];
        uint32_t begin = offsets[f.first], end = offsets[f.first + f.count];
        text.resize((text.size()+15) & ~size_t(15), 0x90);
        e.syms[d.function_symbols[i]].val = text.size();
        for (uint32_t j = records[f.first]; j < records[f.first + f.count]; ++j) {
            auto r = relocations[j];
            r.offset = r.offset - begin + text.size();
            rel.push_back(r);
        }
        text.insert(text.end(), code + begin, code + end);
    }
    return elf(e, source, text, rel);
}

// Preserve Arch A expression selection. Arch D normally enables extra IR
// peepholes, which would make byte-for-byte differential testing impossible.
struct Recorder : X64IrRec {
    // Relative indices survive concatenating all functions and TUs.
    void patch_branch(uint32_t from, uint32_t to) {
        if (from < cap) ops[from].imm = uint64_t(int64_t(to)-from);
    }
    bool try_get_single_imm(uint32_t, int64_t&) const { return false; }
    bool try_pop_rax_load(uint32_t) { return false; }
};

Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags, UnitIR* ir, uint32_t& count) {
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
    e.sym_hash = w.sym_hash;
    e.tag_hash = w.tag_hash;
    e.wave_src = ts.d_src;
    e.compile_flags = flags;
    e.single_threaded = 1;
    memset(w.sym_hash, -1, sizeof(w.sym_hash));
    memset(w.tag_hash, -1, sizeof(w.tag_hash));
    // Clear alignment padding too, including on a different request.
    memset(w.data, 0, w.used);
    memset(w.rodata, 0, w.ro_used);

    count = 0;
    run_tu_decl_pass_dev(ts, td, e, w.jobs, std::size(w.jobs), count, &w.sc.dscr);
    if (td.error_code || count >= std::size(w.jobs)) throw runtime_error("declaration pass failed");
    e.single_threaded = 1;
    if (ir) {
        ir->ops.clear();
        ir->functions.clear();
        if (!ir->data) ir->data = std::make_shared<ObjectData>();
        ir->data->function_symbols.clear();
    }
    Bytes text;
    std::vector<RelocRec> relocations;
    for (uint32_t i = 0; i < count; ++i) {
        auto& j = w.jobs[i];
        auto generate = [&](auto& fc) {
            fc.cur = {&ts, j.body_start, j.body_end + 1, &w.sc.dscr};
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
        if (ir) {
            constexpr uint32_t max_ops = 1u << 20;
            thread_local std::unique_ptr<IrOp[]> scratch(new IrOp[max_ops]);
            FuncCompilerT<Recorder> fc{};
            fc.a.ops = scratch.get();
            fc.a.cap = max_ops;
            generate(fc);
            ir->functions.push_back({uint32_t(ir->ops.size()), fc.a.pos});
            ir->data->function_symbols.push_back(j.sym_id);
            ir->ops.insert(ir->ops.end(), fc.a.ops, fc.a.ops + fc.a.pos);
            continue;
        }
        FuncCompiler fc{};
        fc.a = {w.code, 0, sizeof(w.code), w.rel, 0, uint32_t(std::size(w.rel)), false};
        generate(fc);
        text.resize((text.size() + 15) & ~size_t(15), 0x90);
        auto& sym = e.syms[j.sym_id];
        sym.val = text.size();
        for (uint32_t k = 0; k < fc.a.num_relocs; ++k) {
            auto r = w.rel[k];
            r.offset += text.size();
            relocations.push_back(r);
        }
        text.insert(text.end(), w.code, w.code + fc.a.pos);
    }
    if (e.has_real_asm || e.num_top_asms || e.num_custom_secs)
        throw runtime_error("assembly and custom sections require the CUDA build");
    if (e.num_types > e.max_types || e.num_fields > e.max_fields || e.num_params > e.max_params ||
        e.num_syms > e.max_syms || e.data_size > e.data_cap || e.rodata_size > e.rodata_cap ||
        e.num_data_relocs > e.max_data_relocs || e.synth_used > e.synth_cap)
        throw runtime_error("translation unit exceeds compiler capacity");
    w.used = e.data_size;
    w.ro_used = e.rodata_size;
    if (ir) {
        auto& d = *ir->data;
        d.syms.assign(e.syms, e.syms + e.num_syms);
        d.types.assign(e.types, e.types + e.num_types);
        d.relocations.assign(e.data_relocs, e.data_relocs + e.num_data_relocs);
        d.rodata.assign(e.rodata, e.rodata + e.rodata_size);
        d.data.assign(e.data, e.data + e.data_size);
        d.names.assign(e.synth_names, e.synth_names + e.synth_used);
        d.bss_size = e.bss_size;
        return {};
    }
    return elf(e, ts.d_src, text, relocations);
}
} // namespace gpucc
