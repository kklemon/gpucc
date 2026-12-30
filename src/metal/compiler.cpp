#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string_view>
#include "elf.hpp"

namespace gpucc {
using std::runtime_error;

void Batch::init(const std::vector<std::string>& sources) {
    size_t bytes = 0;
    for (auto& s : sources) {
        if (s.find('\0') != std::string::npos) throw runtime_error("embedded NUL in input");
        bytes += s.size() + 1;
    }
    if (bytes >= (1u << 30)) throw runtime_error("batch exceeds 30-bit source offsets");
    source.reserve(bytes + 16);
    for (const auto& s : sources) {
        TuDesc td{};
        td.tu_id = units.size();
        td.pp_off = source.size();
        td.pp_len = s.size();
        units.push_back(td);
        source.insert(source.end(), s.begin(), s.end());
        source.push_back(0);
    }
    source.resize(bytes + 16);
    ts.d_src = source.data();
    ts.src_size = bytes;
    ts.src_cap = ts.cap_tokens = source.size();
}

void Batch::host_storage() {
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
    for (uint32_t j = start; j < start + td.tok_count; ++j)
        lex_classify_and_store_one(ts.d_src, j, ts.d_kind[j], ts.d_flags[j], ts.d_off[j],
            ts.d_len[j], ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags);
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
        if (k == TK_ASM) {
            // GNU symbol name overrides (in libc declarations) are valid.
            bool rename = top == UINT32_MAX && j > td.tok_start &&
                (ts.d_kind[j-1] == TK_RPAREN || ts.d_kind[j-1] == TK_IDENT);
            if (!rename) throw runtime_error("assembly requires the CUDA build");
        }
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
    for (uint32_t j = td.tok_start; j+1 < end; ++j) {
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
    ref.init({std::string(ts.d_src + td.pp_off, td.pp_len)});
    ref.host_storage();
    ref.lex_cpu(0);
    if (td.tok_count != ref.units[0].tok_count) throw runtime_error("token count mismatch");
    for (uint32_t k = 0; k < td.tok_count; ++k) {
        uint32_t j = td.tok_start + k;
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
    uint32_t used;
};

Bytes compile(const TokenStreamSoA& ts, TuDesc td, uint32_t flags) {
    thread_local auto workspace = std::make_unique<Workspace>();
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
    memset(w.data, 0, w.used);

    uint32_t count = 0;
    run_tu_decl_pass_dev(ts, td, e, w.jobs, std::size(w.jobs), count, &w.sc.dscr);
    if (td.error_code || count >= std::size(w.jobs)) throw runtime_error("declaration pass failed");
    e.single_threaded = 1;
    Bytes text;
    std::vector<RelocRec> relocations;
    for (uint32_t i = 0; i < count; ++i) {
        auto& j = w.jobs[i];
        FuncCompiler fc{};
        fc.cur = {&ts, j.body_start, j.body_end + 1, &w.sc.dscr};
        fc.env = &e;
        fc.a = {w.code, 0, sizeof(w.code), w.rel, 0, uint32_t(std::size(w.rel)), false};
        fc.sc = &w.sc;
        w.sc.dscr.field_sp = w.sc.dscr.param_sp = w.sc.if_jmp_sp = 0;
        fc.func_sym_id = j.sym_id;
        fc.func_type_id = j.type_id;
        fc.compile_function();
        if (fc.a.overflow || fc.err_code)
            throw runtime_error("function codegen failed at byte " + std::to_string(ts.d_off[j.body_start]) +
                                " (error " + std::to_string(fc.err_code) + ")");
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
    return elf(e, ts.d_src, text, relocations);
}
} // namespace gpucc
