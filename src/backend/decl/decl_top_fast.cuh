#pragma once
#include "backend/decl/decl_warp_inits.cuh"

// ============================================================
// Phase 3 Kernel: Per-TU Top-Level Declaration Pass (skips function bodies in O(1)!)
// Fast native GPU handler for Linux 6.12 EXPORT_SYMBOL* file-scope asm(...)!
// Matches: `.section ".export_symbol","a" ; __export_symbol_<sym>: ; .asciz "<lic>" ; .asciz "<ns>" ; .balign 8 ; .quad <sym> ; .previous`
// Emits the byte-exact `.export_symbol` custom section + R_X86_64_64 relocation directly on GPU with ZERO GAS!
static __device__ __noinline__ bool try_emit_export_symbol_dev(
    TuEnv& env, const char* d_src, const char* txt, uint32_t len)
{
    uint32_t p = 0;
    auto skip_ws = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r')) p++;
    };
    auto skip_sep = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == ';')) p++;
    };
    auto match_lit = [&](const char* lit) -> bool {
        uint32_t q = p;
        for (uint32_t i = 0; lit[i]; i++) {
            if (q >= len || txt[q] != lit[i]) return false;
            q++;
        }
        p = q;
        return true;
    };
    auto parse_qstr = [&](uint32_t& out_s, uint32_t& out_l) -> bool {
        skip_ws();
        if (p >= len || txt[p] != '"') return false;
        p++;
        out_s = p;
        while (p < len && txt[p] != '"') {
            if (txt[p] == '\\') return false;
            p++;
        }
        if (p >= len) return false;
        out_l = p - out_s;
        p++;
        return true;
    };

    skip_sep();
    if (!match_lit(".section")) return false;
    skip_ws();
    if (!match_lit("\".export_symbol\"")) return false;
    skip_ws();
    if (p >= len || txt[p] != ',') return false;
    p++; skip_ws();
    if (!match_lit("\"a\"")) return false;
    skip_sep();

    uint32_t lbl_s = p;
    if (!match_lit("__export_symbol_")) return false;
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    uint32_t lbl_l = p - lbl_s;
    if (sym_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != ':') return false;
    p++;
    skip_sep();

    uint32_t lic_s = 0, lic_l = 0, ns_s = 0, ns_l = 0;
    if (!match_lit(".asciz") || !parse_qstr(lic_s, lic_l)) return false;
    skip_sep();
    if (!match_lit(".asciz") || !parse_qstr(ns_s, ns_l)) return false;
    skip_sep();
    if (!match_lit(".balign")) return false;
    skip_ws();
    if (!match_lit("8")) return false;
    skip_sep();
    if (!match_lit(".quad")) return false;
    skip_ws();
    uint32_t sym2_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym2_l = p - sym2_s;
    if (sym2_l != sym_l || !dev_streq(txt + sym_s, sym_l, txt + sym2_s, sym2_l)) return false;
    skip_sep();
    if (!match_lit(".previous")) return false;
    skip_sep();
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = tu_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, 15);
    if (sec_nm_off == UINT32_MAX) return false;
    const char* s_es = ".export_symbol";
    for (uint32_t i = 0; i < 14; i++) env.synth_names[sec_nm_off + i] = s_es[i];
    env.synth_names[sec_nm_off + 14] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, 14, false, true, false, 8);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t str_bytes = (lic_l + 1u) + (ns_l + 1u);
    uint32_t ref_off   = (str_bytes + 7u) & ~7u;
    uint32_t total_sz  = ref_off + 8u;
    uint32_t doff = tu_alloc_data(env, total_sz, 8);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0; i < total_sz; i++) env.data[doff + i] = 0;
    for (uint32_t i = 0; i < lic_l; i++) env.data[doff + i] = (uint8_t)txt[lic_s + i];
    env.data[doff + lic_l] = 0;
    for (uint32_t i = 0; i < ns_l; i++) env.data[doff + lic_l + 1u + i] = (uint8_t)txt[ns_s + i];
    env.data[doff + lic_l + 1u + ns_l] = 0;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff + ref_off, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, vsec, 0};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec es{};
    es.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    es.name_off   = 0x80000000u | l_off;
    es.name_len   = lbl_l;
    es.kind       = SYM_VAR;
    es.linkage    = LINK_STATIC;
    es.section    = vsec;
    es.is_defined = 1;
    es.type_id    = TID_U8;
    es.val        = (int64_t)doff;
    int32_t esid = tu_add_sym(env, env.sym_hash, es);
    if (esid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)esid, doff, total_sz, 8u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0, 0, 0}};
    return true;
}

// Fast native GPU handler for Linux 6.12 initcall file-scope asm(...)!
// Matches: `.section ".initcall<lvl>.init", "a" ; <lbl>: ; .long <sym> - . ; .previous`
// Emits exact 4-byte R_X86_64_PC32 entry directly on GPU with ZERO GAS!
static __device__ __noinline__ bool try_emit_initcall_dev(
    TuEnv& env, const char* d_src, const char* txt, uint32_t len)
{
    uint32_t p = 0;
    auto skip_ws = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r')) p++;
    };
    auto skip_sep = [&]() {
        while (p < len && (txt[p] == ' ' || txt[p] == '\t' || txt[p] == '\n' || txt[p] == '\r' || txt[p] == ';')) p++;
    };
    auto match_lit = [&](const char* lit) -> bool {
        uint32_t q = p;
        for (uint32_t i = 0; lit[i]; i++) {
            if (q >= len || txt[q] != lit[i]) return false;
            q++;
        }
        p = q;
        return true;
    };
    auto parse_qstr = [&](uint32_t& out_s, uint32_t& out_l) -> bool {
        skip_ws();
        if (p >= len || txt[p] != '"') return false;
        p++;
        out_s = p;
        while (p < len && txt[p] != '"') {
            if (txt[p] == '\\') return false;
            p++;
        }
        if (p >= len) return false;
        out_l = p - out_s;
        p++;
        return true;
    };

    skip_sep();
    if (!match_lit(".section")) return false;
    uint32_t sec_s = 0, sec_l = 0;
    if (!parse_qstr(sec_s, sec_l) || sec_l < 10) return false;
    // Match `.initcall*.init` (or any `"a"` single-PC32 initcall section)
    if (!dev_streq_cstr(txt + sec_s, 9, ".initcall")) return false;
    skip_ws();
    if (p >= len || txt[p] != ',') return false;
    p++; skip_ws();
    if (!match_lit("\"a\"")) return false;
    skip_sep();

    uint32_t lbl_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t lbl_l = p - lbl_s;
    if (lbl_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != ':') return false;
    p++;
    skip_sep();

    if (!match_lit(".long")) return false;
    skip_ws();
    uint32_t sym_s = p;
    while (p < len && (is_ident_cont_ch((unsigned char)txt[p]) || txt[p] == '$' || txt[p] == '.')) p++;
    uint32_t sym_l = p - sym_s;
    if (sym_l == 0) return false;
    skip_ws();
    if (p >= len || txt[p] != '-') return false;
    p++; skip_ws();
    if (p >= len || txt[p] != '.') return false;
    p++;
    skip_sep();
    if (!match_lit(".previous")) return false;
    skip_sep();
    if (p != len) return false;

    uint64_t sh = fnv1a_hash(txt + sym_s, sym_l);
    int32_t tsid = tu_find_sym(env, d_src, env.sym_hash, sh, txt + sym_s, sym_l);
    if (tsid < 0 || !env.cdata_items || env.num_cdata_items >= env.max_cdata_items) return false;
    if (env.num_data_relocs >= env.max_data_relocs) return false;

    uint32_t sec_nm_off = tu_alloc_synth(env, sec_l + 1u);
    if (sec_nm_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < sec_l; i++) env.synth_names[sec_nm_off + i] = txt[sec_s + i];
    env.synth_names[sec_nm_off + sec_l] = '\0';
    uint8_t vsec = tu_get_or_add_custom_sec(env, d_src, 0x80000000u | sec_nm_off, sec_l, false, true, false, 4);
    if (vsec < SEC_FIRST_CUSTOM) return false;

    uint32_t doff = tu_alloc_data(env, 4, 4);
    if (doff == UINT32_MAX) return false;
    for (uint32_t i = 0; i < 4; i++) env.data[doff + i] = 0;

    uint32_t ridx = env.num_data_relocs++;
    env.data_relocs[ridx] = RelocRec{doff, (uint32_t)tsid, 0, R_X86_64_PC32, REL_SYM, vsec, 0};
    env.syms[tsid].is_referenced |= 4u;

    uint32_t l_off = tu_alloc_synth(env, lbl_l + 1u);
    if (l_off == UINT32_MAX) return false;
    for (uint32_t i = 0; i < lbl_l; i++) env.synth_names[l_off + i] = txt[lbl_s + i];
    env.synth_names[l_off + lbl_l] = '\0';

    SymRec es{};
    es.name_hash  = fnv1a_hash(txt + lbl_s, lbl_l);
    es.name_off   = 0x80000000u | l_off;
    es.name_len   = lbl_l;
    es.kind       = SYM_VAR;
    es.linkage    = LINK_STATIC;
    es.section    = vsec;
    es.is_defined = 1;
    es.type_id    = TID_U32;
    es.val        = (int64_t)doff;
    int32_t esid = tu_add_sym(env, env.sym_hash, es);
    if (esid < 0) return false;

    uint32_t cd_i = env.num_cdata_items++;
    env.cdata_items[cd_i] = CustomDataItem{(uint32_t)esid, doff, 4u, 4u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0, 0, 0}};
    return true;
}


// ============================================================
// Deduplicated 32-Lane Warp-Cooperative Top-Level Scanner Helpers
// (Shared between warp_exec_scan_batch & run_giant_tu_prescan_warp)
// ============================================================

__device__ __forceinline__ uint32_t warp_skip_static_assert(
    const uint8_t* kinds, uint32_t cur_pos, uint32_t end_lim, uint32_t lane)
{
    uint32_t nxt = cur_pos + 1u;
    if (lane == 0) {
        if (nxt < end_lim && __ldg(kinds + nxt) == TK_LPAREN) {
            int pd = 1; nxt++;
            while (nxt < end_lim && pd > 0) {
                uint8_t ck = __ldg(kinds + nxt);
                if (ck == TK_LPAREN) pd++;
                else if (ck == TK_RPAREN) pd--;
                nxt++;
            }
        }
        if (nxt < end_lim && __ldg(kinds + nxt) == TK_SEMI) nxt++;
    }
    return __shfl_sync(0xFFFFFFFFu, nxt, 0);
}

__device__ __forceinline__ bool warp_struct_body_deferrable(
    const uint8_t* kinds, uint32_t lb, uint32_t rb, uint32_t lane, bool relaxed_enum = false)
{
    for (uint32_t p = lb + 1u; p < rb; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = false;
        if (pos < rb) {
            uint8_t k = __ldg(kinds + pos);
            if (k == TK_BUILTIN_OFFSETOF || k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL ||
                k == TK_HASH || k == TK_STATIC_ASSERT || k == TK_ATOMIC || k == TK_ALIGNAS) bad = true;
            else if (k == TK_ENUM) {
                uint8_t ek1 = (pos + 1u < rb) ? __ldg(kinds + pos + 1u) : TK_EOF;
                uint8_t ek2 = (pos + 2u < rb) ? __ldg(kinds + pos + 2u) : TK_EOF;
                if (relaxed_enum) {
                    // Only reject enum definitions (`enum [TAG] { ... }` or C23 `enum TAG : ...`)
                    if (ek1 != TK_IDENT || ek2 == TK_LBRACE || ek2 == TK_COLON) bad = true;
                } else {
                    if (!(ek1 == TK_IDENT && (ek2 == TK_IDENT || ek2 == TK_STAR || ek2 == TK_CONST || ek2 == TK_VOLATILE))) bad = true;
                }
            } else if ((k == TK_SIZEOF || k == TK_ALIGNOF) && !is_builtin_sizeof_at(kinds, pos, rb)) bad = true;
            else if ((k == TK_STRUCT || k == TK_UNION) && pos + 2u < rb &&
                     __ldg(kinds + pos + 1u) == TK_IDENT && __ldg(kinds + pos + 2u) == TK_LBRACE) bad = true;
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) return false;
    }
    return true;
}

struct WarpFuncScanResult {
    bool     matched;
    uint8_t  end_kind;    // 1 = proto (';'), 2 = def ('{')
    uint16_t qflags;
    uint32_t fn_name_tok;
    uint32_t end_tok;
};

__device__ __forceinline__ WarpFuncScanResult warp_scan_func_decl(
    const uint8_t* kinds, const uint64_t* tvals,
    uint32_t cur_pos, uint32_t end_lim, uint32_t lane)
{
    using namespace decl_attr_hash;
    uint32_t lim         = (cur_pos + 512u < end_lim) ? (cur_pos + 512u) : end_lim;
    int      cur_pd      = 0;
    uint32_t fn_name_tok = UINT32_MAX;
    uint32_t fn_lparen   = UINT32_MAX;
    uint32_t fn_rparen   = UINT32_MAX;
    uint16_t qflags      = 0;
    bool     saw_attr    = false;
    bool     saw_section = false;
    bool     has_type_bn = false;
    bool     ok          = true;
    uint8_t  end_kind    = 0;
    uint32_t end_tok     = 0;
    uint8_t  prev_k31    = TK_EOF;

    for (uint32_t p = cur_pos; p < lim; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < lim);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
        if (lane == 0) kp = prev_k31;
        uint8_t kn = (uint8_t)__shfl_down_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
        if (lane == 31) kn = (pos + 1u < end_lim) ? __ldg(kinds + pos + 1u) : TK_EOF;
        prev_k31 = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)k0, 31);

        int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
        int pfx = delta;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        int pd_after  = cur_pd + pfx;
        int pd_before = pd_after - delta;

        uint32_t end_mask = __ballot_sync(0xFFFFFFFFu, in_r && pd_before == 0 && (k0 == TK_SEMI || k0 == TK_LBRACE));
        uint32_t stop_lane = (end_mask != 0u) ? (uint32_t)(__ffs(end_mask) - 1) : 32u;
        bool active = in_r && (lane < stop_lane);

        bool reject = false;
        if (active) {
            if (pd_before < 0) reject = true;
            else if (pd_before == 0) {
                if (k0 == TK_TYPEDEF || k0 == TK_ASSIGN || k0 == TK_COMMA ||
                    k0 == TK_LBRACK || k0 == TK_ASM || k0 == TK_STATIC_ASSERT ||
                    k0 == TK_THREAD || k0 == TK_CONSTEXPR || k0 == TK_ALIGNAS ||
                    k0 == TK_ATOMIC || k0 == TK_TYPEOF_UNQUAL) {
                    reject = true;
                } else if (k0 == TK_LPAREN) {
                    if (kp == TK_IDENT) {
                        if (kn == TK_STAR) reject = true;
                    } else if (kp != TK_ATTRIBUTE && kp != TK_TYPEOF && kp != TK_ALIGNAS) {
                        reject = true;
                    }
                }
            } else {
                if (k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_THREAD ||
                    k0 == TK_CONSTEXPR || k0 == TK_ALIGNAS || k0 == TK_ATOMIC || k0 == TK_TYPEOF_UNQUAL) reject = true;
                else if (pd_before >= 2 && k0 == TK_IDENT) {
                    uint64_t ah = __ldg(tvals + pos);
                    if (ah == H_ALIAS || ah == H_PALIAS ||
                        ah == H_ALIGNED || ah == H_PALIGNED ||
                        ah == H_VISIBILITY || ah == H_PVISIBILITY ||
                        ah == H_MODE || ah == H_PMODE || ah == H_CLEANUP || ah == H_PCLEANUP) {
                        reject = true;
                    }
                }
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, reject) != 0u) { ok = false; break; }
        if (__ballot_sync(0xFFFFFFFFu, active && pd_before >= 2 && k0 == TK_IDENT &&
                          (__ldg(tvals + pos) == H_SECTION || __ldg(tvals + pos) == H_PSECTION)) != 0u) {
            saw_section = true;
        }

        uint32_t flp_mask = __ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_LPAREN && kp == TK_IDENT);
        if (flp_mask != 0u) {
            if (fn_lparen != UINT32_MAX || __popc(flp_mask) > 1) { ok = false; break; }
            fn_lparen   = p + (uint32_t)(__ffs(flp_mask) - 1);
            fn_name_tok = fn_lparen - 1u;
        }
        if (!has_type_bn) {
            bool is_t = active && pd_before == 0 && (fn_name_tok == UINT32_MAX || pos < fn_name_tok) &&
                        (k0 == TK_STAR || k0 == TK_VOID || k0 == TK_BOOL || k0 == TK_CHAR_KW ||
                         k0 == TK_SHORT || k0 == TK_INT_KW || k0 == TK_LONG || k0 == TK_FLOAT_KW ||
                         k0 == TK_DOUBLE || k0 == TK_FLOAT32 || k0 == TK_FLOAT64 || k0 == TK_FLOAT32X ||
                         k0 == TK_FLOAT64X || k0 == TK_SIGNED || k0 == TK_UNSIGNED || k0 == TK_STRUCT ||
                         k0 == TK_UNION || k0 == TK_ENUM || k0 == TK_TYPEOF || k0 == TK_INT128 ||
                         k0 == TK_BUILTIN_VA_LIST || (k0 == TK_IDENT && fn_name_tok != UINT32_MAX && pos < fn_name_tok));
            if (__ballot_sync(0xFFFFFFFFu, is_t) != 0u) has_type_bn = true;
        }
        if (fn_lparen != UINT32_MAX && fn_rparen == UINT32_MAX) {
            uint32_t frp_mask = __ballot_sync(0xFFFFFFFFu, active && pos > fn_lparen && pd_after == 0 && k0 == TK_RPAREN);
            if (frp_mask != 0u) fn_rparen = p + (uint32_t)(__ffs(frp_mask) - 1);
        }
        if (fn_rparen != UINT32_MAX) {
            bool bad_after = active && pos > fn_rparen && pd_before == 0 &&
                             k0 != TK_ATTRIBUTE && k0 != TK_EXTENSION && k0 != TK_NORETURN &&
                             k0 != TK_INLINE && k0 != TK_LPAREN;
            if (__ballot_sync(0xFFFFFFFFu, bad_after) != 0u) { ok = false; break; }
        }

        if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 &&
                          (k0 == TK_STATIC || k0 == TK_EXTERN || k0 == TK_INLINE || k0 == TK_ATTRIBUTE)) != 0u) {
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_STATIC) != 0u) qflags |= SF_STATIC;
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_EXTERN) != 0u) qflags |= SF_EXTERN;
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_INLINE) != 0u) qflags |= SF_INLINE;
            if (__ballot_sync(0xFFFFFFFFu, active && pd_before == 0 && k0 == TK_ATTRIBUTE) != 0u) saw_attr = true;
        }
        if (saw_attr) {
            uint64_t ah = (active && pd_before >= 2 && k0 == TK_IDENT) ? __ldg(tvals + pos) : 0ULL;
            if (__ballot_sync(0xFFFFFFFFu, ah == H_USED || ah == H_PUSED || ah == H_CTOR || ah == H_PCTOR || ah == H_DTOR || ah == H_PDTOR) != 0u)
                qflags |= SF_USED;
            if (__ballot_sync(0xFFFFFFFFu, ah == H_WEAK || ah == H_PWEAK) != 0u)
                qflags |= SF_WEAK;
            if (__ballot_sync(0xFFFFFFFFu, ah == H_NOINLINE || ah == H_PNOINLINE || ah == H_NOIPA || ah == H_PNOIPA) != 0u)
                qflags |= (1u << 14); // QF_ATTR_NOINLINE
            if (__ballot_sync(0xFFFFFFFFu, ah == H_ALWAYS_INL || ah == H_PALWAYS_INL) != 0u)
                qflags |= (1u << 15); // QF_ATTR_ALWAYS_INL
        }

        if (end_mask != 0u) {
            end_tok = p + stop_lane;
            end_kind = (__ldg(kinds + end_tok) == TK_SEMI) ? 1 : 2;
            break;
        }
        cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);
    }

    bool matched = ok && has_type_bn && end_kind != 0 && fn_name_tok != UINT32_MAX && fn_rparen != UINT32_MAX &&
                   !(end_kind == 2 && saw_section);
    return { matched, end_kind, qflags, fn_name_tok, end_tok };
}
static constexpr uint8_t  SYMF_GNU_EXT_INLINE = 1u << 2; // internal: GNU `extern inline` def
static constexpr uint16_t QF_ATTR_NOINLINE    = 1u << 14;
static constexpr uint16_t QF_ATTR_ALWAYS_INL  = 1u << 15;
// Stored in SymRec::pad_sym[0] so SymRec::sym_flags bits 6..7 stay dedicated to SYMF_NOINLINE / SYMF_INLINE!
static constexpr uint8_t  PENDF_CTOR          = 1u << 0; // internal: prototype had __attribute__((constructor))
static constexpr uint8_t  PENDF_DTOR          = 1u << 1; // internal: prototype had __attribute__((destructor))

__device__ __forceinline__ uint8_t compute_fast_func_inl_flags(
    const TokenStreamSoA& ts, uint16_t qf, uint32_t start_p, uint32_t end_p, uint32_t ntok,
    uint8_t* out_sf2 = nullptr)
{
    uint8_t sf = (qf & SF_INLINE) ? SYMF_INLINE : 0u;
    if ((qf & (QF_ATTR_NOINLINE | QF_ATTR_ALWAYS_INL)) != 0u) {
        sf |= scan_func_inline_attrs_dev(ts, start_p, start_p, end_p, ntok, out_sf2);
    }
    return sf;
}

__device__ __noinline__ void scan_ctor_dtor_attrs_dev(
    const TokenStreamSoA& ts, uint32_t start_p, uint32_t end_p,
    bool& has_ctor, bool& has_dtor, int32_t& ctor_prio, int32_t& dtor_prio)
{
    using namespace decl_attr_hash;
    has_ctor = false; has_dtor = false;
    ctor_prio = -1;   dtor_prio = -1;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    auto scan_range = [&](uint32_t as, uint32_t ae) {
        for (uint32_t i = as; i < ae; i++) {
            if (__ldg(kinds + i) != TK_IDENT) continue;
            uint64_t h = __ldg(tvals + i);
            bool is_c = (h == H_CTOR || h == H_PCTOR);
            bool is_d = (h == H_DTOR || h == H_PDTOR);
            if (!is_c && !is_d) continue;
            int32_t prio = -1;
            if (i + 3u < ae && __ldg(kinds + i + 1u) == TK_LPAREN &&
                __ldg(kinds + i + 2u) == TK_INT && __ldg(kinds + i + 3u) == TK_RPAREN) {
                uint64_t v = __ldg(tvals + i + 2u);
                if (v <= 65535ULL) prio = (int32_t)v;
            }
            if (is_c) { has_ctor = true; if (prio >= 0) ctor_prio = prio; }
            if (is_d) { has_dtor = true; if (prio >= 0) dtor_prio = prio; }
        }
    };
    for (uint32_t p = start_p; p < end_p; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ATTRIBUTE) {
            p++;
            if (p >= end_p || __ldg(kinds + p) != TK_LPAREN) continue;
            uint32_t as = p, ae = p + 1u;
            int pd = 1;
            while (ae < end_p && pd > 0) {
                uint8_t ck = __ldg(kinds + ae);
                if (ck == TK_LPAREN) pd++;
                else if (ck == TK_RPAREN) pd--;
                ae++;
            }
            scan_range(as, ae);
            p = ae - 1u;
        } else if (k == TK_LBRACK && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_LBRACK) {
            uint32_t as = p + 2u, ae = p + 1u;
            int brd = 1;
            while (ae < end_p && brd > 0) {
                uint8_t ck = __ldg(kinds + ae);
                if (ck == TK_LBRACK) brd++;
                else if (ck == TK_RBRACK) brd--;
                ae++;
            }
            if (ae < end_p && __ldg(kinds + ae) == TK_RBRACK) ae++;
            scan_range(as, ae);
            p = ae - 1u;
        }
    }
}

__device__ __noinline__ void emit_ctor_dtor_array_entry_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t fn_sid, bool is_dtor, int32_t prio)
{
    if (!env.custom_secs || env.max_custom_secs == 0 || !env.cdata_items) return;
    char sname[24];
    uint32_t slen = 0u;
    const char* base = is_dtor ? ".fini_array" : ".init_array";
    for (uint32_t k = 0u; k < 11u; k++) sname[slen++] = base[k];
    if (prio >= 0 && prio <= 65535) {
        sname[slen++] = '.';
        uint32_t pv = (uint32_t)prio;
        sname[slen + 4u] = (char)('0' + (pv % 10u)); pv /= 10u;
        sname[slen + 3u] = (char)('0' + (pv % 10u)); pv /= 10u;
        sname[slen + 2u] = (char)('0' + (pv % 10u)); pv /= 10u;
        sname[slen + 1u] = (char)('0' + (pv % 10u)); pv /= 10u;
        sname[slen + 0u] = (char)('0' + (pv % 10u));
        slen += 5u;
    }
    sname[slen] = '\0';

    uint64_t h = fnv1a_hash(sname, slen);
    uint8_t vsec = 0u;
    for (uint32_t i = 0u; i < env.num_custom_secs && i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        const char* cnm = tu_str_ptr(env, ts.d_src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == slen && dev_streq(cnm, cs.name_len, sname, slen)) {
            if (cs.align < 8u) cs.align = 8u;
            cs.is_write = 1u;
            vsec = (uint8_t)(SEC_FIRST_CUSTOM + i);
            break;
        }
    }
    if (vsec < SEC_FIRST_CUSTOM) {
        uint32_t soff = tu_alloc_synth(env, slen + 1u);
        if (soff == UINT32_MAX || env.num_custom_secs >= env.max_custom_secs) return;
        for (uint32_t k = 0u; k <= slen; k++) env.synth_names[soff + k] = sname[k];
        uint32_t idx = env.num_custom_secs++;
        CustomSecRec& cs = env.custom_secs[idx];
        cs.name_hash = h;
        cs.name_off  = 0x80000000u | soff;
        cs.name_len  = slen;
        cs.is_exec   = 0u;
        cs.is_write  = 1u;
        cs.is_nobits = 0u;
        cs.is_tls    = 0u;
        cs.align     = 8u;
        cs.size      = 0u;
        cs.reloc_cnt = 0u;
        vsec = (uint8_t)(SEC_FIRST_CUSTOM + idx);
    }

    uint32_t doff = tu_alloc_data(env, 8u, 8u);
    if (doff == UINT32_MAX || env.num_data_relocs >= env.max_data_relocs ||
        env.num_cdata_items >= env.max_cdata_items) return;
    if (doff + 8u <= env.data_cap) {
        for (uint32_t b = 0u; b < 8u; b++) env.data[doff + b] = 0u;
    }
    env.data_relocs[env.num_data_relocs++] = {doff, fn_sid, 0, R_X86_64_64, REL_SYM, vsec, 0};
    env.cdata_items[env.num_cdata_items++] = {UINT32_MAX, doff, 8u, 8u, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
    env.syms[fn_sid].is_referenced |= 1u;
}

__device__ __forceinline__ void handle_func_ctor_dtor_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t fn_sid,
    uint32_t start_p, uint32_t end_p, uint16_t flags, bool is_def, FuncJob* fj_ptr = nullptr)
{
    if (fn_sid >= env.max_syms) return;
    uint8_t pend = env.syms[fn_sid].pad_sym[0] & (PENDF_CTOR | PENDF_DTOR);
    if (!(flags & SF_USED) && !(is_def && pend)) return;
    bool has_ctor = (is_def && (pend & PENDF_CTOR) != 0u);
    bool has_dtor = (is_def && (pend & PENDF_DTOR) != 0u);
    int32_t ctor_prio = -1, dtor_prio = -1;
    if (is_def && pend != 0u) {
        if ((pend & PENDF_CTOR) != 0u && env.syms[fn_sid].body_start > 0u && env.syms[fn_sid].body_start <= 65536u) {
            ctor_prio = (int32_t)(env.syms[fn_sid].body_start - 1u);
        }
        if ((pend & PENDF_DTOR) != 0u && env.syms[fn_sid].body_end > 0u && env.syms[fn_sid].body_end <= 65536u) {
            dtor_prio = (int32_t)(env.syms[fn_sid].body_end - 1u);
        }
        env.syms[fn_sid].body_start = 0u;
        env.syms[fn_sid].body_end   = 0u;
    }
    if (flags & SF_USED) {
        bool sc = false, sd = false;
        int32_t cp = -1, dp = -1;
        scan_ctor_dtor_attrs_dev(ts, start_p, end_p, sc, sd, cp, dp);
        if (sc) { has_ctor = true; if (cp >= 0) ctor_prio = cp; }
        if (sd) { has_dtor = true; if (dp >= 0) dtor_prio = dp; }
    }
    if (!has_ctor && !has_dtor) return;
    if (!is_def) {
        if (has_ctor) {
            env.syms[fn_sid].pad_sym[0] |= PENDF_CTOR;
            if (ctor_prio >= 0 && ctor_prio <= 65535) env.syms[fn_sid].body_start = (uint32_t)(ctor_prio + 1);
        }
        if (has_dtor) {
            env.syms[fn_sid].pad_sym[0] |= PENDF_DTOR;
            if (dtor_prio >= 0 && dtor_prio <= 65535) env.syms[fn_sid].body_end = (uint32_t)(dtor_prio + 1);
        }
    } else {
        env.syms[fn_sid].pad_sym[0] &= (uint8_t)~(PENDF_CTOR | PENDF_DTOR);
        if (fj_ptr) fj_ptr->func_flags = (fj_ptr->func_flags | 32u) & ~(1u | 128u);
        if (has_ctor) emit_ctor_dtor_array_entry_dev(ts, env, fn_sid, false, ctor_prio);
        if (has_dtor) emit_ctor_dtor_array_entry_dev(ts, env, fn_sid, true,  dtor_prio);
    }
}

static __device__ __noinline__ uint32_t parse_aligned_func_def_inline(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t end_p, uint16_t prev_al,
    DeferredFuncDecl* deferred_arr, uint8_t* out_pflags = nullptr)
{
    FuncParamRec local_p[24];
    DeclScratchHdr dsh{};
    dsh.pbuf         = local_p;
    dsh.param_cap    = 24u;
    dsh.deferred_arr = deferred_arr;
    dsh.is_hdr_only  = 1u;
    TokCursor cur{&ts, start_p, end_p, &dsh};
    uint16_t flags = 0, align_ov = 0;
    DeclAttrInfo attr{};
    uint32_t base_tid = parse_type_specifiers(cur, env, flags, align_ov, 0, nullptr, &attr);
    if (prev_al > align_ov) align_ov = prev_al;
    uint32_t name_tok = UINT32_MAX;
    uint32_t decl_tid = parse_declarator(cur, env, base_tid, name_tok, false, 0, nullptr, &flags, &align_ov, &attr);
    skip_all_attrs(cur, env, flags, align_ov, &attr.asm_off, &attr.asm_len, &attr);
    if (attr.mode_bytes) decl_tid = apply_mode_bytes_attr(env, decl_tid, attr.mode_bytes);
    if (decl_tid < env.max_types && align_ov > env.types[decl_tid].align) {
        env.types[decl_tid].align = align_ov;
    }
    if (out_pflags) *out_pflags = classify_func_proto_flags(ts, env, start_p, end_p, name_tok);
    return decl_tid;
}

__device__ __forceinline__ uint8_t fast_classify_func_proto_flags(
    const TokenStreamSoA& ts, const TuEnv& env, uint32_t start_p, uint32_t end_p, uint32_t name_tok)
{
    const uint8_t* kinds = ts.d_kind;
    if (name_tok != UINT32_MAX && name_tok + 1u < end_p) {
        uint32_t p = name_tok + 1u;
        while (p < end_p && __ldg(kinds + p) == TK_RPAREN) p++;
        if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
            if (p + 1u >= end_p) return SYMF_KR_EMPTY;
            uint8_t k1 = __ldg(kinds + p + 1u);
            if (k1 == TK_RPAREN) return cf_is_c23(env.compile_flags) ? SYMF_HAS_PROTO : SYMF_KR_EMPTY;
            if (k1 == TK_VOID || k1 == TK_CONST || k1 == TK_VOLATILE || k1 == TK_RESTRICT ||
                k1 == TK_STRUCT || k1 == TK_UNION || k1 == TK_ENUM || k1 == TK_INT_KW ||
                k1 == TK_LONG || k1 == TK_UNSIGNED || k1 == TK_SIGNED || k1 == TK_CHAR_KW ||
                k1 == TK_SHORT || k1 == TK_BOOL || k1 == TK_FLOAT_KW || k1 == TK_DOUBLE ||
                k1 == TK_ELLIPSIS || k1 == TK_STATIC || k1 == TK_REGISTER || k1 == TK_ATTRIBUTE ||
                k1 == TK_ATOMIC || k1 == TK_TYPEOF || k1 == TK_TYPEOF_UNQUAL || k1 == TK_INT128 ||
                k1 == TK_BUILTIN_VA_LIST || k1 == TK_EXTENSION) {
                return SYMF_HAS_PROTO;
            }
            if (k1 == TK_IDENT && p + 2u < end_p) {
                uint8_t k2 = __ldg(kinds + p + 2u);
                if (k2 == TK_STAR || k2 == TK_IDENT || k2 == TK_CONST || k2 == TK_VOLATILE ||
                    k2 == TK_RESTRICT || k2 == TK_LPAREN || k2 == TK_ATTRIBUTE) {
                    return SYMF_HAS_PROTO;
                }
            }
        }
    }
    return classify_func_proto_flags(ts, env, start_p, end_p, name_tok);
}

__device__ inline bool check_func_redecl_compat_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t sym_id,
    uint32_t new_tid, uint8_t new_pflags, bool new_is_def,
    uint32_t name_off, uint32_t name_len, DeferredFuncDecl* deferred_arr)
{
    SymRec& os = env.syms[sym_id];
    if (os.kind != SYM_FUNC) {
        if (env.diags) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, name_off, name_len,
                               "conflicting types for '", ts.d_src + name_off, name_len, "'");
        }
        return false;
    }
    uint32_t old_tid = os.type_id;
    uint8_t  old_pf  = os.sym_flags;
    if (old_tid == UINT32_MAX && deferred_arr) {
        uint32_t old_didx = (uint32_t)os.val;
        DeferredFuncDecl& odf = deferred_arr[old_didx];
        uint8_t opf = 0u;
        old_tid = parse_aligned_func_def_inline(ts, env, odf.start_pos, odf.end_pos, 0u, deferred_arr, &opf);
        odf.skip = 1;
        os.type_id = old_tid;
        os.val = 0;
        apply_func_proto_flags(os.sym_flags, opf);
        old_pf = os.sym_flags;
    }
    if (old_tid >= env.max_types || new_tid >= env.max_types) return true;
    const TypeRec& ot = env.types[old_tid];
    const TypeRec& nt = env.types[new_tid];
    if (ot.kind != TY_FUNC || nt.kind != TY_FUNC) return true;

    bool compat = ty_c99_types_compatible(env, ot.base, nt.base);
    if (compat) {
        bool old_has_p = (old_pf & SYMF_HAS_PROTO) != 0u;
        bool new_has_p = (new_pflags & SYMF_HAS_PROTO) != 0u;
        if (old_has_p && new_has_p) {
            compat = ty_c99_types_compatible(env, old_tid, new_tid);
        } else if (old_has_p && new_is_def && nt.members_count == 0u && ot.members_count > 0u) {
            compat = false;
        }
    }
    if (!compat && env.diags) {
        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, name_off, name_len,
                           "conflicting types for '", ts.d_src + name_off, name_len, "'");
    }
    return compat;
}

__device__ inline void warp_flush_func_batch_inline(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t lane,
    bool exp_decl = false)
{
    __syncwarp();
    uint32_t n = ws.fb_n;
    if (n == 0u) return;
    bool active = (lane < n);
    uint32_t ntok = active ? ws.fb_ntok[lane] : 0u;
    uint64_t nh   = active ? __ldg(ts.d_val + ntok) : 0ULL;
    uint32_t no   = active ? __ldg(ts.d_off + ntok) : 0u;
    uint32_t nl   = active ? __ldg(ts.d_len + ntok) : 0u;
    if (active) ws.fb_nh[lane] = nh;
    // ALL 32 LANES run tu_find_sym_ro IN PARALLEL -> 32x GDDR6/L2 memory-level parallelism!
    int32_t sid = active ? tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl) : -1;
    if (active) ws.fb_sid[lane] = sid;
    __syncwarp();

    // Check for any intra-batch duplicate symbol names (rare <1% of batches!) or already-defined func redefs
    bool dup_in_batch = false;
    if (active) {
        for (uint32_t j = 0; j < lane; j++) {
            if (ws.fb_nh[j] == nh) { dup_in_batch = true; break; }
        }
    }
    uint32_t meta     = active ? ws.fb_meta[lane] : 0u;
    uint8_t  end_kind = (uint8_t)(meta >> 16);
    uint16_t qflags   = (uint16_t)(meta & 0xFFFFu);
    uint32_t start_p  = active ? ws.fb_start[lane] : 0u;
    uint32_t end_tok  = active ? ws.fb_end[lane] : 0u;
    uint32_t body_e   = active ? ws.fb_body_e[lane] : 0u;

    // Also check if any lane's pre-existing symbol is non-func, already defined def, near job-cap limit,
    // or a rare K&R empty-paren function being upgraded by a prototype.
    // Normal prototype->definition upgrades stay on the 32-lane fast path and check C99 compatibility across all 82 SMs!
    uint32_t safe_jlim = (max_jobs_per_tu > 512u) ? (max_jobs_per_tu - 512u) : 0u;
    bool near_jcap = (lane == 0) && (io_n_jobs + 32u >= safe_jlim);
    bool tricky = near_jcap || dup_in_batch || (active && sid >= 0 && (
        env.syms[sid].kind != SYM_FUNC ||
        (end_kind == 1 && env.diags != nullptr && !(env.syms[sid].sym_flags & SYMF_HAS_PROTO)) ||
        (end_kind == 2 && (env.syms[sid].is_defined || (env.syms[sid].type_id < env.max_types && env.types[env.syms[sid].type_id].align > 8)))
    ));
    if (__ballot_sync(0xFFFFFFFFu, tricky) != 0u) {
        // Rare batch with intra-batch duplicate (e.g. proto + def in same 32-func window): handle in exact order on lane 0!
        if (lane == 0) {
            for (uint32_t i = 0; i < n; i++) {
                uint32_t nt = ws.fb_ntok[i];
                uint64_t h  = ws.fb_nh[i];
                uint32_t o  = __ldg(ts.d_off + nt);
                uint32_t l  = __ldg(ts.d_len + nt);
                uint32_t m  = ws.fb_meta[i];
                uint8_t  ek = (uint8_t)(m >> 16);
                uint16_t qf = (uint16_t)(m & 0xFFFFu);
                int32_t  s  = tu_find_sym(env, ts.d_src, env.sym_hash, h, ts.d_src + o, l);
                if (ek == 1) {
                    uint8_t inl_sf2 = 0u;
                    uint8_t inl_sf = compute_fast_func_inl_flags(ts, qf, ws.fb_start[i], ws.fb_end[i] + 1u, nt, &inl_sf2);
                    if (s >= 0) {
                        if (env.diags) {
                            if (env.syms[s].kind != SYM_FUNC || !(env.syms[s].sym_flags & SYMF_HAS_PROTO)) {
                                uint8_t new_pf = 0u;
                                uint32_t new_tid = parse_aligned_func_def_inline(ts, env, ws.fb_start[i], ws.fb_end[i] + 1u, 0u, deferred_arr, &new_pf);
                                if (check_func_redecl_compat_dev(ts, env, (uint32_t)s, new_tid, new_pf, false, o, l, deferred_arr)) {
                                    if ((new_pf & SYMF_HAS_PROTO) && !(env.syms[s].sym_flags & SYMF_HAS_PROTO)) {
                                        env.syms[s].type_id = new_tid;
                                        tu_hot_update_sym(env, h, l, s, SYM_FUNC, new_tid);
                                    }
                                    apply_func_proto_flags(env.syms[s].sym_flags, new_pf);
                                }
                            } else {
                                // Defer prototype redeclaration check to 82-SM parallel k_arch_d_check_func_redecls!
                                if (io_chunk_rem == 0u) {
                                    uint32_t b = atomicAdd(deferred_count, 32u);
                                    if (b < max_deferred) { io_chunk_base = b; io_chunk_rem = (b + 32u <= max_deferred) ? 32u : (max_deferred - b); }
                                }
                                if (io_chunk_rem > 0u) {
                                    uint32_t didx = io_chunk_base++; io_chunk_rem--;
                                    uint32_t pref = encode_func_prev_ref(env.syms[s].type_id, (uint32_t)env.syms[s].val, env.syms[s].sym_flags);
                                    deferred_arr[didx] = {tu_id, ws.fb_start[i], ws.fb_end[i] + 1u, UINT32_MAX,
                                                          (uint32_t)s, UINT32_MAX, 0, 2, qf, pref};
                                }
                            }
                        }
                        if (env.syms[s].kind == SYM_FUNC && (qf & SF_WEAK)) env.syms[s].is_weak = 1;
                        if (env.syms[s].kind == SYM_FUNC) {
                            env.syms[s].sym_flags |= inl_sf;
                            env.syms[s].pad_sym[0] |= inl_sf2;
                            if (env.vis_sp > 0u) sym_vis_apply(env.syms[s].pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                            handle_func_ctor_dtor_dev(ts, env, (uint32_t)s, ws.fb_start[i], ws.fb_end[i] + 1u, qf, false);
                        }
                    } else {
                        if (io_chunk_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_count, 32u);
                            if (b < max_deferred) { io_chunk_base = b; io_chunk_rem = (b + 32u <= max_deferred) ? 32u : (max_deferred - b); }
                        }
                        if (io_chunk_rem > 0u) {
                            uint32_t didx = io_chunk_base++; io_chunk_rem--;
                            SymRec sr{};
                            sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                            sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC;
                            sr.linkage = (qf & SF_STATIC) ? LINK_STATIC : LINK_EXTERN;
                            sr.section = SEC_UNDEF; sr.is_defined = 0;
                            sr.is_weak = (qf & SF_WEAK) ? 1 : 0;
                            sr.sym_flags = (uint8_t)(fast_classify_func_proto_flags(ts, env, ws.fb_start[i], ws.fb_end[i] + 1u, nt) | inl_sf);
                            sr.pad_sym[0] = inl_sf2;
                            if (env.vis_sp > 0u) sym_vis_apply(sr.pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                            sr.val = (int64_t)didx;
                            int32_t ns = tu_add_sym(env, env.sym_hash, sr);
                            if (ns >= 0) {
                                handle_func_ctor_dtor_dev(ts, env, (uint32_t)ns, ws.fb_start[i], ws.fb_end[i] + 1u, qf, false);
                                deferred_arr[didx] = {tu_id, ws.fb_start[i], ws.fb_end[i] + 1u, UINT32_MAX,
                                                      (uint32_t)ns, UINT32_MAX, 0, 0, qf, UINT32_MAX};
                            } else {
                                deferred_arr[didx].skip = 1;
                                deferred_arr[didx].prev_ref = UINT32_MAX;
                            }
                        }
                    }
                } else {
                    uint32_t bs = ws.fb_end[i], be = ws.fb_body_e[i];
                    if (s >= 0 && env.syms[s].kind != SYM_FUNC) {
                        if (env.diags) {
                            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, o, l,
                                               "conflicting types for '", ts.d_src + o, l, "'");
                        }
                        continue;
                    }
                    if (be > bs && (s < 0 || env.syms[s].kind == SYM_FUNC)) {
                        uint8_t inl_sf2 = 0u;
                        uint8_t inl_sf = compute_fast_func_inl_flags(ts, qf, ws.fb_start[i], bs, nt, &inl_sf2);
                        bool has_inl_kw = ((qf & SF_INLINE) != 0) || ((inl_sf & SYMF_INLINE) != 0 && (qf & QF_ATTR_ALWAYS_INL) == 0);
                        bool is_gnu_ext_inl = ((qf & SF_EXTERN) != 0) && has_inl_kw;
                        uint8_t link = ((qf & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                        if (s >= 0 && env.syms[s].is_defined && env.diags &&
                            !(env.syms[s].sym_flags & SYMF_GNU_EXT_INLINE) &&
                            !env.syms[s].is_weak && !(qf & SF_WEAK)) {
                            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, o, l,
                                               "redefinition of '", ts.d_src + o, l, "'");
                            continue;
                        }
                        if (io_chunk_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_count, 32u);
                            if (b < max_deferred) { io_chunk_base = b; io_chunk_rem = (b + 32u <= max_deferred) ? 32u : (max_deferred - b); }
                        }
                        if (io_chunk_rem > 0u) {
                            uint32_t didx = io_chunk_base++; io_chunk_rem--;
                            uint16_t prev_al = 0;
                            bool resolved_now = false;
                            uint32_t resolved_tid = 0;
                            uint32_t pref = UINT32_MAX;
                            if (s < 0) {
                                SymRec sr{};
                                sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                                sr.type_id = UINT32_MAX; sr.kind = SYM_FUNC; sr.linkage = link;
                                sr.section = SEC_TEXT; sr.is_defined = 1;
                                sr.is_weak = (qf & SF_WEAK) ? 1 : 0;
                                sr.sym_flags = (uint8_t)(fast_classify_func_proto_flags(ts, env, ws.fb_start[i], bs, nt) | inl_sf);
                                sr.pad_sym[0] = inl_sf2;
                                if (env.vis_sp > 0u) sym_vis_apply(sr.pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                                if (is_gnu_ext_inl) sr.sym_flags |= SYMF_GNU_EXT_INLINE;
                                sr.val = (int64_t)didx;
                                s = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.syms[s].type_id < env.max_types) prev_al = env.types[env.syms[s].type_id].align;
                                if (env.diags && prev_al > 8) {
                                    uint8_t new_pf = 0u;
                                    resolved_tid = parse_aligned_func_def_inline(ts, env, ws.fb_start[i], bs, prev_al, deferred_arr, &new_pf);
                                    check_func_redecl_compat_dev(ts, env, (uint32_t)s, resolved_tid, new_pf, true, o, l, deferred_arr);
                                    check_func_def_params_diag_dev(env, resolved_tid, o, l);
                                    if (env.syms[s].type_id < env.max_types && env.types[env.syms[s].type_id].align > env.types[resolved_tid].align) {
                                        env.types[resolved_tid].align = env.types[env.syms[s].type_id].align;
                                    }
                                    env.syms[s].type_id = resolved_tid;
                                    env.syms[s].val = 0;
                                    apply_func_proto_flags(env.syms[s].sym_flags, new_pf);
                                    resolved_now = true;
                                } else {
                                    if (env.diags) {
                                        pref = encode_func_prev_ref(env.syms[s].type_id, (uint32_t)env.syms[s].val, env.syms[s].sym_flags);
                                    }
                                    if (env.syms[s].type_id == UINT32_MAX) deferred_arr[(uint32_t)env.syms[s].val].skip = 1;
                                    env.syms[s].type_id = UINT32_MAX;
                                    env.syms[s].val = (int64_t)didx;
                                    apply_func_proto_flags(env.syms[s].sym_flags, fast_classify_func_proto_flags(ts, env, ws.fb_start[i], bs, nt));
                                }
                                env.syms[s].linkage = link;
                                env.syms[s].section = SEC_TEXT; env.syms[s].is_defined = 1;
                                env.syms[s].sym_flags |= inl_sf;
                                env.syms[s].pad_sym[0] |= inl_sf2;
                                if (env.vis_sp > 0u) sym_vis_apply(env.syms[s].pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                                if (is_gnu_ext_inl) env.syms[s].sym_flags |= SYMF_GNU_EXT_INLINE;
                                else env.syms[s].sym_flags &= (uint8_t)~SYMF_GNU_EXT_INLINE;
                                if (qf & SF_WEAK) env.syms[s].is_weak = 1;
                                tu_hot_update_sym(env, h, l, s, SYM_FUNC, resolved_now ? resolved_tid : UINT32_MAX);
                            }
                            if (s >= 0) {
                                if (!resolved_now && prev_al > 8) {
                                    uint8_t npf = 0u;
                                    resolved_tid = parse_aligned_func_def_inline(ts, env, ws.fb_start[i], bs, prev_al, deferred_arr, &npf);
                                    env.syms[s].type_id = resolved_tid;
                                    env.syms[s].val = 0;
                                    apply_func_proto_flags(env.syms[s].sym_flags, npf);
                                    tu_hot_update_sym(env, h, l, s, SYM_FUNC, resolved_tid);
                                    resolved_now = true;
                                }
                                uint32_t tlen = be - bs + 1u;
                                bool has_noinl = (env.syms[s].sym_flags & SYMF_NOINLINE) != 0u;
                                bool is_si = !has_noinl && (((qf & SF_STATIC) || is_gnu_ext_inl) && ((qf & SF_INLINE) || (env.syms[s].sym_flags & SYMF_INLINE)) && !(qf & SF_USED));
                                bool is_sc = !has_noinl && (((qf & SF_STATIC) || is_gnu_ext_inl) && !(qf & SF_USED));
                                uint32_t jlim = (is_si && max_jobs_per_tu > 512u) ? (max_jobs_per_tu - 512u) : max_jobs_per_tu;
                                if (!(qf & SF_WEAK) && !sym_is_pic_preemptible(env.syms[s], env.compile_flags) &&
                                    tlen == 2u && __ldg(ts.d_kind + bs) == TK_LBRACE && __ldg(ts.d_kind + be) == TK_RBRACE) {
                                    env.syms[s].is_inline_asm = 3;
                                }
                                uint32_t jslot = UINT32_MAX;
                                if (io_n_jobs < jlim) {
                                    jslot = io_n_jobs++;
                                    FuncJob& fj = my_jobs[jslot];
                                    fj.tu_id = tu_id; fj.sym_id = (uint32_t)s; fj.type_id = resolved_now ? resolved_tid : 0;
                                    fj.body_start = bs; fj.body_end = be; fj.tok_len = tlen;
                                    fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                                    fj.text_sec_off = 0; fj.error_code = 0;
                                    fj.func_flags = (is_si ? 1u : 0u) | ((qf & SF_USED) ? 32u : 0u) | (is_sc ? 128u : 0u);
                                }
                                handle_func_ctor_dtor_dev(ts, env, (uint32_t)s, ws.fb_start[i], bs, qf, true,
                                                          (jslot != UINT32_MAX) ? &my_jobs[jslot] : nullptr);
                                deferred_arr[didx] = {tu_id, ws.fb_start[i], bs, be, (uint32_t)s, jslot, 1, (uint8_t)(resolved_now ? 1 : 0), qf, resolved_now ? UINT32_MAX : pref};
                            } else {
                                deferred_arr[didx].skip = 1;
                                deferred_arr[didx].prev_ref = UINT32_MAX;
                            }
                        }
                    }
                }
            }
            ws.fb_n = 0u;
        }
        __syncwarp();
        return;
    }

    // FAST PATH (99%+ of batches!): All n lanes have distinct symbol names!
    // 1. Existing prototypes: skip in O(1) when diags disabled, or enqueue check-only stub (skip=2) for 82-SM parallel redecl check!
    uint8_t my_inl_sf2 = 0u;
    uint8_t my_inl_sf = active
        ? compute_fast_func_inl_flags(ts, qflags, start_p, (end_kind == 1) ? (end_tok + 1u) : end_tok, ntok, &my_inl_sf2)
        : 0u;
    if (active && end_kind == 1 && sid >= 0) {
        if (qflags & SF_WEAK) env.syms[sid].is_weak = 1;
        env.syms[sid].sym_flags |= my_inl_sf;
        env.syms[sid].pad_sym[0] |= my_inl_sf2;
        if (env.vis_sp > 0u) sym_vis_apply(env.syms[sid].pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
    }
    uint32_t ctor_cand_mask = __ballot_sync(
        0xFFFFFFFFu,
        active && (((qflags & SF_USED) != 0) ||
                   (sid >= 0 && (env.syms[sid].pad_sym[0] & (PENDF_CTOR | PENDF_DTOR)) != 0u)));
    bool need_def  = active && ((end_kind == 1 && (sid < 0 || env.diags != nullptr)) || (end_kind == 2 && body_e > end_tok));
    bool need_nsym = need_def && (sid < 0);
    bool is_gnu_ext_inl = ((qflags & SF_EXTERN) != 0) && ((qflags & SF_INLINE) != 0);
    uint8_t prev_sf = (active && sid >= 0) ? env.syms[sid].sym_flags : 0u;
    uint8_t eff_sf  = (uint8_t)(prev_sf | my_inl_sf);
    bool has_noinl  = (eff_sf & SYMF_NOINLINE) != 0u;
    bool is_si = !has_noinl && (((qflags & SF_STATIC) || is_gnu_ext_inl) && ((qflags & SF_INLINE) || (eff_sf & SYMF_INLINE)) && !(qflags & SF_USED));
    bool is_sc = !has_noinl && (((qflags & SF_STATIC) || is_gnu_ext_inl) && !(qflags & SF_USED));

    uint32_t def_mask  = __ballot_sync(0xFFFFFFFFu, need_def);
    uint32_t below     = (1u << lane) - 1u;
    uint32_t tot_def   = __popc(def_mask);

    // Reserve deferred chunk slots & sym slots on lane 0, broadcast base offsets!
    uint32_t base_sym  = 0;
    uint32_t base_job  = 0;
    uint32_t c_base0 = 0, c_rem0 = 0, c_base1 = 0;
    if (lane == 0) {
        base_sym = env.num_syms;
        base_job = io_n_jobs;
        if (tot_def > 0u) {
            if (io_chunk_rem >= tot_def) {
                c_base0 = io_chunk_base; c_rem0 = tot_def;
                io_chunk_base += tot_def; io_chunk_rem -= tot_def;
            } else {
                c_base0 = io_chunk_base; c_rem0 = io_chunk_rem;
                uint32_t need2 = tot_def - c_rem0;
                uint32_t b = atomicAdd(deferred_count, 32u);
                if (b < max_deferred) {
                    c_base1 = b;
                    uint32_t avail = (b + 32u <= max_deferred) ? 32u : (max_deferred - b);
                    if (need2 <= avail) {
                        io_chunk_base = b + need2; io_chunk_rem = avail - need2;
                    } else {
                        io_chunk_base = b + avail; io_chunk_rem = 0u;
                    }
                } else {
                    c_base1 = max_deferred;
                    io_chunk_rem = 0u;
                }
            }
        }
    }
    base_sym = __shfl_sync(0xFFFFFFFFu, base_sym, 0);
    base_job = __shfl_sync(0xFFFFFFFFu, base_job, 0);
    c_base0  = __shfl_sync(0xFFFFFFFFu, c_base0, 0);
    c_rem0   = __shfl_sync(0xFFFFFFFFu, c_rem0, 0);
    c_base1  = __shfl_sync(0xFFFFFFFFu, c_base1, 0);

    uint32_t my_def_rank = __popc(def_mask & below);
    uint32_t didx = (my_def_rank < c_rem0) ? (c_base0 + my_def_rank) : (c_base1 + (my_def_rank - c_rem0));
    bool has_didx = need_def && (didx < max_deferred);

    uint32_t nsym_mask = __ballot_sync(0xFFFFFFFFu, has_didx && (sid < 0));
    uint32_t tot_nsym  = __popc(nsym_mask);
    uint32_t my_sid_u = (sid >= 0) ? (uint32_t)sid : (base_sym + __popc(nsym_mask & below));
    bool sym_ok = has_didx && (my_sid_u < env.max_syms);

    uint32_t jlim = (is_si && max_jobs_per_tu > 512u) ? (max_jobs_per_tu - 512u) : max_jobs_per_tu;
    bool need_job = sym_ok && (end_kind == 2);
    uint32_t job_mask = __ballot_sync(0xFFFFFFFFu, need_job);
    uint32_t my_jrank = __popc(job_mask & below);
    uint32_t my_jslot = (need_job && (base_job + my_jrank < jlim)) ? (base_job + my_jrank) : UINT32_MAX;

    // ALL 32 LANES write full SymRec (lazy-zero safe!), FuncJob, and DeferredFuncDecl IN PARALLEL!
    if (sym_ok) {
        SymRec& dst = env.syms[my_sid_u];
        if (end_kind == 1 && sid >= 0) {
            uint32_t pref = encode_func_prev_ref(dst.type_id, (uint32_t)dst.val, dst.sym_flags);
            deferred_arr[didx] = {tu_id, start_p, end_tok + 1u, UINT32_MAX, my_sid_u, UINT32_MAX, 0, 2, qflags, pref};
        } else {
            uint32_t pref = UINT32_MAX;
            if (sid < 0) {
                uint8_t link = (end_kind == 1)
                    ? ((qflags & SF_STATIC) ? LINK_STATIC : LINK_EXTERN)
                    : (((qflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL);
                SymRec sr{};
                sr.name_hash  = nh;
                sr.name_off   = no;
                sr.name_len   = nl;
                sr.type_id    = UINT32_MAX;
                sr.kind       = SYM_FUNC;
                sr.linkage    = link;
                sr.section    = (end_kind == 1) ? SEC_UNDEF : SEC_TEXT;
                sr.is_defined = (end_kind == 2) ? 1 : 0;
                sr.is_weak    = (qflags & SF_WEAK) ? 1 : 0;
                sr.pad_sym[0] = my_inl_sf2;
                if (env.vis_sp > 0u) sym_vis_apply(sr.pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                sr.sym_flags  = (uint8_t)(fast_classify_func_proto_flags(ts, env, start_p, (end_kind == 1) ? (end_tok + 1u) : end_tok, ntok) | my_inl_sf);
                if (end_kind == 2 && is_gnu_ext_inl) sr.sym_flags |= SYMF_GNU_EXT_INLINE;
                sr.val        = (int64_t)didx;
                sr.next_hash  = -1;
                dst = sr;
            } else {
                // Earlier prototype upgraded to definition!
                if (env.diags != nullptr) {
                    pref = encode_func_prev_ref(dst.type_id, (uint32_t)dst.val, dst.sym_flags);
                }
                if (dst.type_id == UINT32_MAX) deferred_arr[(uint32_t)dst.val].skip = 1;
                dst.type_id    = UINT32_MAX;
                dst.linkage    = ((qflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                dst.section    = SEC_TEXT;
                dst.is_defined = 1;
                apply_func_proto_flags(dst.sym_flags, fast_classify_func_proto_flags(ts, env, start_p, end_tok, ntok));
                dst.sym_flags |= my_inl_sf;
                dst.pad_sym[0] |= my_inl_sf2;
                if (env.vis_sp > 0u) sym_vis_apply(dst.pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
                if (is_gnu_ext_inl) dst.sym_flags |= SYMF_GNU_EXT_INLINE;
                else dst.sym_flags &= (uint8_t)~SYMF_GNU_EXT_INLINE;
                if (qflags & SF_WEAK) dst.is_weak = 1;
                dst.val        = (int64_t)didx;
            }
            if (end_kind == 2) {
                uint32_t tlen = body_e - end_tok + 1u;
                if (!(qflags & SF_WEAK) && !sym_is_pic_preemptible(dst, env.compile_flags) && tlen == 2u &&
                    __ldg(ts.d_kind + end_tok) == TK_LBRACE && __ldg(ts.d_kind + body_e) == TK_RBRACE) {
                    dst.is_inline_asm = 3;
                }
                if (my_jslot != UINT32_MAX) {
                    FuncJob& fj = my_jobs[my_jslot];
                    fj.tu_id = tu_id; fj.sym_id = my_sid_u; fj.type_id = 0;
                    fj.body_start = end_tok; fj.body_end = body_e; fj.tok_len = tlen;
                    fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                    fj.text_sec_off = 0; fj.error_code = 0;
                    fj.func_flags = (is_si ? 1u : 0u) | ((qflags & SF_USED) ? 32u : 0u) | (is_sc ? 128u : 0u);
                }
                deferred_arr[didx] = {tu_id, start_p, end_tok, body_e, my_sid_u, my_jslot, 1, 0, qflags, pref};
            } else {
                deferred_arr[didx] = {tu_id, start_p, end_tok + 1u, UINT32_MAX, my_sid_u, UINT32_MAX, 0, 0, qflags, UINT32_MAX};
            }
        }
        ws.fb_sid[lane] = (int32_t)my_sid_u;
    } else if (has_didx) {
        deferred_arr[didx].skip = 1;
        deferred_arr[didx].prev_ref = UINT32_MAX;
    }
    uint32_t valid_nsym_mask = __ballot_sync(0xFFFFFFFFu, need_nsym && sym_ok);
    uint32_t valid_job_mask  = __ballot_sync(0xFFFFFFFFu, my_jslot != UINT32_MAX);
    __syncwarp();

    // 32-Lane Parallel sym_hash[] Linking (97% of batches have zero bucket collisions -> 32x MLP!)
    bool linked_parallel = false;
    if (exp_decl && valid_nsym_mask != 0u) {
        bool is_ins = ((valid_nsym_mask >> lane) & 1u) != 0u;
        uint32_t my_slot = is_ins ? (uint32_t)(nh & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
        bool slot_col = false;
        for (uint32_t j = 0u; j < 32u; j++) {
            uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
            if (is_ins && j < lane && sj == my_slot) slot_col = true;
        }
        if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
            if (is_ins) {
                env.syms[my_sid_u].next_hash = env.sym_hash[my_slot];
                env.sym_hash[my_slot] = (int32_t)my_sid_u;
            }
            linked_parallel = true;
            __syncwarp();
        }
    }

    // Lane 0 links any colliding symbols into env.sym_hash[] & updates s_hot / counts!
    if (lane == 0) {
        DeclHotCache* hc = env.hot_cache;
        uint32_t rem = valid_nsym_mask;
        while (rem != 0u) {
            int b = __ffs(rem) - 1;
            rem &= rem - 1u;
            int32_t idx = ws.fb_sid[b];
            uint64_t h  = ws.fb_nh[b];
            if (!linked_parallel) {
                uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1u));
                env.syms[idx].next_hash = env.sym_hash[slot];
                env.sym_hash[slot] = idx;
            }
            if (hc) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
            }
        }
        // Also update s_hot for existing prototypes upgraded to defs
        uint32_t up_mask = def_mask & ~nsym_mask;
        while (up_mask != 0u) {
            int b = __ffs(up_mask) - 1;
            up_mask &= up_mask - 1u;
            int32_t idx = ws.fb_sid[b];
            if (idx >= 0 && hc) {
                uint64_t h = ws.fb_nh[b];
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
            }
        }
        if (base_sym + tot_nsym <= env.max_syms) env.num_syms = base_sym + tot_nsym;
        else env.num_syms = env.max_syms;
        uint32_t added_jobs = __popc(valid_job_mask);
        if (base_job + added_jobs > io_n_jobs) io_n_jobs = base_job + added_jobs;
        if (ctor_cand_mask != 0u) {
            uint32_t cm = ctor_cand_mask;
            while (cm != 0u) {
                int b = __ffs(cm) - 1;
                cm &= cm - 1u;
                int32_t cs_sid = ws.fb_sid[b];
                if (cs_sid >= 0 && (uint32_t)cs_sid < env.num_syms) {
                    uint32_t b_meta = ws.fb_meta[b];
                    bool     b_def  = ((b_meta >> 16) == 2u);
                    uint16_t b_qf   = (uint16_t)(b_meta & 0xFFFFu);
                    uint32_t b_end  = b_def ? ws.fb_end[b] : (ws.fb_end[b] + 1u);
                    FuncJob* fj_p   = nullptr;
                    if (b_def && ((valid_job_mask >> b) & 1u)) {
                        uint32_t jr = __popc(job_mask & ((1u << b) - 1u));
                        fj_p = &my_jobs[base_job + jr];
                    }
                    handle_func_ctor_dtor_dev(ts, env, (uint32_t)cs_sid, ws.fb_start[b], b_end, b_qf, b_def, fj_p);
                }
            }
        }
        ws.fb_n = 0u;
    }
    __syncwarp();
}

// ============================================================
// Shared Fast-Path Helpers for Phase 3A (used by BOTH Prescan-Replay AND Scan-Batch!)
// ============================================================

// Read-only matcher for Linux 6.12 `__ADDRESSABLE(sym)`:
// `static void * [const|volatile] __attribute__((...))... NAME = (void *)(uintptr_t)&TARGET;`
// Matches ONLY when all attributes are `used`/`__used__` and `section(".discard.addressable")`.
__device__ inline bool try_match_addressable_ro(
    const TokenStreamSoA& ts, uint32_t cur_pos, uint32_t lim,
    uint32_t& out_name_tok, uint32_t& out_target_tok,
    uint32_t& out_sec_str_tok, uint32_t& out_after_semi)
{
    using namespace decl_attr_hash;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    if (cur_pos + 16u >= lim) return false;
    if (__ldg(kinds + cur_pos) != TK_STATIC || __ldg(kinds + cur_pos + 1u) != TK_VOID ||
        __ldg(kinds + cur_pos + 2u) != TK_STAR) return false;
    uint32_t p = cur_pos + 3u;
    while (p < lim && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    uint32_t sec_str_tok = UINT32_MAX;
    uint32_t plim = (cur_pos + 64u < lim) ? (cur_pos + 64u) : lim;
    while (p < plim && __ldg(kinds + p) == TK_ATTRIBUTE) {
        p++;
        if (p >= plim || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t as = p, ae = p + 1u;
        int pd = 1;
        while (ae < plim && pd > 0) {
            uint8_t ck = __ldg(kinds + ae);
            if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
            ae++;
        }
        if (pd != 0) return false;
        for (uint32_t i = as; i < ae; i++) {
            if (__ldg(kinds + i) == TK_IDENT) {
                uint64_t h = __ldg(tvals + i);
                if (h == H_USED || h == H_PUSED) continue;
                if ((h == H_SECTION || h == H_PSECTION) &&
                    i + 3u < ae && __ldg(kinds + i + 1u) == TK_LPAREN &&
                    __ldg(kinds + i + 2u) == TK_STR && __ldg(kinds + i + 3u) == TK_RPAREN) {
                    uint32_t so = __ldg(ts.d_off + i + 2u), sl = __ldg(ts.d_len + i + 2u);
                    if (sl == 22u && dev_streq_cstr(ts.d_src + so + 1u, 20u, ".discard.addressable")) {
                        sec_str_tok = i + 2u;
                        i += 3u;
                        continue;
                    }
                    return false;
                }
                return false;
            }
        }
        p = ae;
    }
    if (sec_str_tok == UINT32_MAX || p + 10u >= plim) return false;
    if (__ldg(kinds + p) != TK_IDENT) return false;
    uint32_t name_tok = p++;
    if (__ldg(kinds + p) != TK_ASSIGN) return false;
    p++;
    // Match `( void * ) ( uintptr_t | unsigned long ) & TARGET ;`
    if (__ldg(kinds + p) != TK_LPAREN || __ldg(kinds + p + 1u) != TK_VOID ||
        __ldg(kinds + p + 2u) != TK_STAR || __ldg(kinds + p + 3u) != TK_RPAREN) return false;
    p += 4u;
    if (p + 5u >= plim || __ldg(kinds + p) != TK_LPAREN) return false;
    p++;
    if (__ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_RPAREN) {
        p += 2u;
    } else if (p + 2u < plim && __ldg(kinds + p) == TK_UNSIGNED && __ldg(kinds + p + 1u) == TK_LONG && __ldg(kinds + p + 2u) == TK_RPAREN) {
        p += 3u;
    } else {
        return false;
    }
    if (p + 2u >= plim || __ldg(kinds + p) != TK_AMP ||
        __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_SEMI) return false;
    out_name_tok    = name_tok;
    out_target_tok  = p + 1u;
    out_sec_str_tok = sec_str_tok;
    out_after_semi  = p + 3u;
    return true;
}

// ~300-cycle exact TuEnv emitter for Linux `__ADDRESSABLE(sym)` (ZERO O(N^2) cdata scan, cached vsec!)
__device__ inline bool try_exec_addressable_dev(
    const TokenStreamSoA& ts, TuEnv& env,
    uint32_t name_tok, uint32_t target_tok, uint32_t sec_str_tok,
    uint8_t& cached_vsec)
{
    uint64_t th = __ldg(ts.d_val + target_tok);
    uint32_t to = __ldg(ts.d_off + target_tok);
    uint32_t tl = __ldg(ts.d_len + target_tok);
    int32_t tsid = tu_find_sym(env, ts.d_src, env.sym_hash, th, ts.d_src + to, tl);
    if (tsid < 0 || (env.syms[tsid].kind != SYM_FUNC && env.syms[tsid].kind != SYM_VAR)) return false;

    uint64_t nh = __ldg(ts.d_val + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    if (tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl) >= 0) return false;

    if (cached_vsec < SEC_FIRST_CUSTOM) {
        uint32_t so = __ldg(ts.d_off + sec_str_tok), sl = __ldg(ts.d_len + sec_str_tok);
        if (sl < 2u) return false;
        cached_vsec = tu_get_or_add_custom_sec(env, ts.d_src, so + 1u, sl - 2u, false, false, false, 8u);
        if (cached_vsec < SEC_FIRST_CUSTOM) return false;
    }

    uint32_t doff = tu_alloc_data(env, 8u, 8u);
    if (doff == UINT32_MAX || env.num_data_relocs >= env.max_data_relocs) return false;
    if (doff + 8u <= env.data_cap) {
        for (uint32_t b = 0u; b < 8u; b++) env.data[doff + b] = 0u;
    }
    env.data_relocs[env.num_data_relocs++] = {doff, (uint32_t)tsid, 0, R_X86_64_64, REL_SYM, cached_vsec, 0};
    env.syms[tsid].is_referenced |= 1u;

    SymRec sr{};
    sr.name_hash  = nh; sr.name_off = no; sr.name_len = nl;
    sr.type_id    = TID_VOIDPTR; sr.kind = SYM_VAR;
    sr.linkage    = LINK_STATIC; sr.section = cached_vsec;
    sr.val        = (int64_t)doff; sr.is_defined = 1;
    int32_t sid = tu_add_sym(env, env.sym_hash, sr);
    if (sid < 0) return false;
    tu_upsert_cdata_item(env, (uint32_t)sid, doff, 8u, 8u, cached_vsec, true);
    return true;
}

// Fast single-pass top-level `asm [qualifiers] ( TK_STR+ ) ;` handler (O(1) skip when num_top_asms >= 64 & not export/initcall!)
__device__ inline void exec_top_asm_fast_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t first_str, uint32_t after_last_str)
{
    if (!env.asm_text || first_str >= after_last_str) return;
    // If we already hit the 64 top_asm cap, peek ONLY at the first 48 bytes to see if it's `.export_symbol` or `.initcall`!
    bool at_cap = (env.num_top_asms >= 64u);
    if (at_cap) {
        bool maybe_special = false;
        uint32_t lim_t = (first_str + 2u < after_last_str) ? (first_str + 2u) : after_last_str;
        for (uint32_t t = first_str; t < lim_t && !maybe_special; t++) {
            const char* s = ts.d_src + __ldg(ts.d_off + t);
            uint32_t l = __ldg(ts.d_len + t);
            uint32_t e = (l > 0u) ? (l - 1u) : 0u;
            uint32_t check_e = (e < 48u) ? e : 48u;
            for (uint32_t i = 1u; i + 8u <= check_e; i++) {
                if (s[i] == '.' && (dev_streq_cstr(s + i, 9u, ".initcall") ||
                                    (i + 14u <= check_e && dev_streq_cstr(s + i, 14u, ".export_symbol")))) {
                    maybe_special = true; break;
                }
            }
        }
        if (!maybe_special) return;
    }

    // Single-pass decode directly into scratch tail `env.asm_text + env.asm_text_used`!
    uint32_t aoff = env.asm_text_used;
    uint32_t cap  = env.asm_text_cap;
    if (aoff + 4u >= cap) return;
    uint32_t w = 0u;
    for (uint32_t t = first_str; t < after_last_str; t++) {
        const char* s = ts.d_src + __ldg(ts.d_off + t);
        uint32_t l = __ldg(ts.d_len + t);
        uint32_t i = (__ldg(ts.d_flags + t) & TF_WIDE) ? 2u : 1u;
        uint32_t e = (l > 0u) ? (l - 1u) : 0u;
        while (i < e) {
            int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
            if (aoff + w + 2u >= cap) return;
            env.asm_text[aoff + w++] = (char)ch;
        }
    }
    if (w == 0u) return;
    env.asm_text[aoff + w++] = '\n';
    env.asm_text[aoff + w]   = '\0';

    // Quick first-non-ws check: `.export_symbol` and `.initcall` ALWAYS begin with `.section`!
    const char* buf = env.asm_text + aoff;
    uint32_t p0 = 0u;
    while (p0 < w && (buf[p0] == ' ' || buf[p0] == '\t' || buf[p0] == '\n' || buf[p0] == '\r' || buf[p0] == ';')) p0++;
    if (p0 + 8u <= w && dev_streq_cstr(buf + p0, 8u, ".section")) {
        if (try_emit_export_symbol_dev(env, ts.d_src, buf, w)) return;
        if (try_emit_initcall_dev(env, ts.d_src, buf, w)) return;
    }
    if (!at_cap) {
        env.asm_text_used = aoff + w + 1u;
        uint32_t ti = env.num_top_asms++;
        env.top_asm_offs[ti] = aoff;
        env.top_asm_lens[ti] = w;
        env.has_real_asm = 1;
    }
}

// Inline fast `[__extension__] typedef <simple_type> [*] IDENT;` executor (lane 0)!
__device__ inline bool try_exec_fast_typedef_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t semi_p)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p < semi_p && __ldg(kinds + p) == TK_EXTENSION) p++;
    if (p >= semi_p || __ldg(kinds + p) != TK_TYPEDEF) return false;
    p++;
    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false, h128 = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    uint8_t base_td_cm = 0u;
    while (p < semi_p) {
        uint8_t pk = __ldg(kinds + p);
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_INT128) { h128 = true; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && __ldg(kinds + p + 1u) == TK_IDENT) {
            uint8_t k2 = (p + 2u < semi_p) ? __ldg(kinds + p + 2u) : TK_EOF;
            if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && !(pk == TK_ENUM && k2 == TK_COLON) && ctid == UINT32_MAX) {
                uint64_t th = __ldg(tvals + p + 1u);
                uint32_t to = __ldg(ts.d_off + p + 1u);
                uint32_t tl = __ldg(ts.d_len + p + 1u);
                uint32_t ttid = 0;
                if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, ttid)) {
                    TypeRec tr{};
                    tr.kind = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                    tr.is_complete = (pk == TK_ENUM) ? 1 : 0;
                    tr.align = (pk == TK_ENUM) ? 4 : 1;
                    tr.size  = (pk == TK_ENUM) ? 4 : 0;
                    ttid = tu_alloc_type(env, tr);
                    SymRec sr{};
                    sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                    sr.type_id = ttid; sr.kind = SYM_TAG; sr.is_defined = (pk == TK_ENUM) ? 1 : 0;
                    tu_add_sym(env, env.tag_hash, sr);
                }
                ctid = ttid;
                p += 2u;
                continue;
            }
            return false;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = __ldg(tvals + p);
            if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) {
                uint32_t td_tid = 0;
                if (tu_lookup_typedef_tid_cm(env, ts.d_src, ih, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid, base_td_cm)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR || pk == TK_LPAREN) break;
        return false;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) return false;
    uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                    hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                    hd ? (lc > 0 ? TID_F80 : TID_F64) :
                    h128 ? (hu ? TID_U128 : TID_I128) :
                    hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                    hs ? (hu ? TID_U16 : TID_I16) :
                    (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                    hu ? TID_U32 : TID_I32;
    while (p < semi_p && __ldg(kinds + p) == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    }
    uint32_t name_tok = UINT32_MAX;
    if (p < semi_p && __ldg(kinds + p) == TK_LPAREN) {
        uint32_t fp_p = p, fntid = 0u, fnnt = UINT32_MAX;
        if (!try_parse_fast_fnptr_field_dev(ts, env, btid, fp_p, semi_p, false, fntid, fnnt) || fp_p != semi_p) return false;
        btid = fntid;
        name_tok = fnnt;
    } else if (p + 1u == semi_p && __ldg(kinds + p) == TK_IDENT) {
        name_tok = p;
    } else {
        return false;
    }
    uint64_t nh = __ldg(tvals + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    uint8_t  td_cm = compute_decl_const_mask(kinds, start_p, name_tok, base_td_cm);
    int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
    if (ex < 0) {
        SymRec sr{};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
        sr.const_mask = td_cm;
        tu_add_sym(env, env.sym_hash, sr);
    } else {
        if (env.diags && (env.syms[ex].kind != SYM_TYPEDEF || !ty_c99_types_compatible(env, env.syms[ex].type_id, btid))) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                               "conflicting types for '", ts.d_src + no, nl, "'");
        } else {
            env.syms[ex].type_id = btid;
            env.syms[ex].const_mask = td_cm;
            tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, btid);
        }
    }
    return true;
}

// Inline fast `extern [attrs] <simple_type> [*] [attrs] IDENT [ '[' [expr] ']' ]* [attrs];` executor (lane 0)!
__device__ inline bool try_exec_fast_extern_var_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t start_p, uint32_t semi_p)
{
    using namespace decl_attr_hash;

    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t p = start_p;
    if (p >= semi_p || __ldg(kinds + p) != TK_EXTERN) return false;
    p++;

    auto skip_benign_attrs = [&](uint32_t& pos) -> bool {
        while (pos < semi_p) {
            uint8_t ak = __ldg(kinds + pos);
            if (ak == TK_EXTENSION || ak == TK_NORETURN) { pos++; continue; }
            if (ak == TK_THREAD) return false; // bail _Thread_local to decl_warp_scan.cuh so SYMF_TLS is set!
            if (ak == TK_ATTRIBUTE) {
                pos++;
                if (pos >= semi_p || __ldg(kinds + pos) != TK_LPAREN) continue;
                uint32_t as = pos, ae = pos + 1u;
                int pd = 1;
                while (ae < semi_p && pd > 0) {
                    uint8_t ck = __ldg(kinds + ae);
                    if (ck == TK_LPAREN) pd++; else if (ck == TK_RPAREN) pd--;
                    ae++;
                }
                if (pd != 0) return false;
                for (uint32_t i = as; i < ae; i++) {
                    if (__ldg(kinds + i) == TK_IDENT) {
                        uint64_t h = __ldg(tvals + i);
                        if (h == H_WEAK || h == H_PWEAK || h == H_ALIAS || h == H_PALIAS ||
                            h == H_VISIBILITY || h == H_PVISIBILITY ||
                            h == H_MODE || h == H_PMODE || h == H_CLEANUP || h == H_PCLEANUP) return false;
                    }
                }
                pos = ae;
                continue;
            }
            break;
        }
        return true;
    };

    bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
    int lc = 0;
    uint32_t ctid = UINT32_MAX;
    uint8_t base_td_cm = 0u;
    while (p < semi_p) {
        uint8_t pk = __ldg(kinds + p);
        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
        if (pk == TK_THREAD) return false;
        if (pk == TK_ATTRIBUTE) { if (!skip_benign_attrs(p)) return false; continue; }
        if (pk == TK_VOID) { hv = true; p++; continue; }
        if (pk == TK_BOOL) { hb = true; p++; continue; }
        if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
        if (pk == TK_SHORT) { hs = true; p++; continue; }
        if (pk == TK_INT_KW) { hi = true; p++; continue; }
        if (pk == TK_LONG) { lc++; p++; continue; }
        if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
        if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
        if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
        if (pk == TK_SIGNED) { hsg = true; p++; continue; }
        if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
        if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < semi_p && __ldg(kinds + p + 1u) == TK_IDENT && ctid == UINT32_MAX) {
            if (pk == TK_ENUM && p + 2u < semi_p && __ldg(kinds + p + 2u) == TK_COLON) return false;
            uint64_t th = __ldg(tvals + p + 1u);
            uint32_t to = __ldg(ts.d_off + p + 1u);
            uint32_t tl = __ldg(ts.d_len + p + 1u);
            uint32_t ttid = 0;
            if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, ttid)) {
                TypeRec tr{};
                tr.kind = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                tr.is_complete = (pk == TK_ENUM) ? 1 : 0;
                tr.align = (pk == TK_ENUM) ? 4 : 1;
                tr.size  = (pk == TK_ENUM) ? 4 : 0;
                ttid = tu_alloc_type(env, tr);
                SymRec sr{};
                sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                sr.type_id = ttid; sr.kind = SYM_TAG; sr.is_defined = (pk == TK_ENUM) ? 1 : 0;
                tu_add_sym(env, env.tag_hash, sr);
            }
            ctid = ttid;
            p += 2u;
            continue;
        }
        if (pk == TK_IDENT) {
            uint64_t ih = __ldg(tvals + p);
            if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return false;
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                uint32_t td_tid = 0;
                if (tu_lookup_typedef_tid_cm(env, ts.d_src, ih, ts.d_src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid, base_td_cm)) {
                    ctid = td_tid;
                    p++;
                    continue;
                }
            }
            break;
        }
        if (pk == TK_STAR) break;
        return false;
    }
    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
    uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                    hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                    hd ? (lc > 0 ? TID_F80 : TID_F64) :
                    hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                    hs ? (hu ? TID_U16 : TID_I16) :
                    (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                    hu ? TID_U32 : TID_I32;
    while (p < semi_p && __ldg(kinds + p) == TK_STAR) {
        btid = tu_make_ptr(env, btid);
        p++;
        while (p < semi_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
    }
    if (!skip_benign_attrs(p)) return false;
    if (p >= semi_p || __ldg(kinds + p) != TK_IDENT) return false;
    uint32_t name_tok = p++;
    uint32_t dims[2];
    uint8_t  dim_c[2];
    uint32_t ndims = 0u;
    while (p < semi_p && __ldg(kinds + p) == TK_LBRACK) {
        if (ndims >= 2u) return false;
        uint32_t lb = p + 1u, rb = lb;
        int brd = 1;
        while (rb < semi_p && brd > 0) {
            uint8_t bk = __ldg(kinds + rb);
            if (bk == TK_LBRACK) brd++; else if (bk == TK_RBRACK) brd--;
            if (brd > 0) rb++;
        }
        if (brd != 0) return false;
        if (rb == lb) {
            dims[ndims] = 0u; dim_c[ndims] = 0u;
        } else {
            int64_t av = 0;
            if (!try_eval_simple_int_expr_dev(ts, env, lb, rb, av) || av < 0 || av > 10000000LL) return false;
            if (av == 0 && tu_is_pedantic_err(env)) return false;
            dims[ndims] = (uint32_t)av; dim_c[ndims] = 1u;
        }
        ndims++;
        p = rb + 1u;
    }
    if (!skip_benign_attrs(p)) return false;
    if (p != semi_p || env.types[btid].kind == TY_FUNC) return false;
    if (env.types[btid].kind == TY_VOID && tu_is_pedantic_err(env)) return false;
    // Never create an array of an incomplete/deferred struct/union (e.g. `extern pmd_t early_dynamic_pgts[64][512];`)
    // without running `ensure_type_complete` — fall back to `parse_declarator`!
    if (ndims > 0u && (!env.types[btid].is_complete || env.types[btid].size == 0u)) return false;
    for (int d = (int)ndims - 1; d >= 0; d--) {
        btid = tu_make_array(env, btid, dims[d], dim_c[d] != 0u);
    }
    uint64_t nh = __ldg(tvals + name_tok);
    uint32_t no = __ldg(ts.d_off + name_tok);
    uint32_t nl = __ldg(ts.d_len + name_tok);
    uint8_t var_cm = compute_decl_const_mask(kinds, start_p, name_tok, base_td_cm);
    int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
    if (sid < 0) {
        SymRec sr{};
        sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
        sr.type_id = btid; sr.kind = SYM_VAR; sr.linkage = LINK_EXTERN;
        sr.const_mask = var_cm;
        if (env.vis_sp > 0u) sym_vis_apply(sr.pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
        tu_add_sym(env, env.sym_hash, sr);
    } else {
        if (env.diags && (env.syms[sid].kind != SYM_VAR || !ty_c99_types_compatible(env, env.syms[sid].type_id, btid))) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                               "conflicting types for '", ts.d_src + no, nl, "'");
        } else {
            if (env.types[btid].is_complete) {
                env.syms[sid].type_id = btid;
                tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, btid);
            }
            env.syms[sid].const_mask |= var_cm;
            if (env.vis_sp > 0u) sym_vis_apply(env.syms[sid].pad_sym[0], env.vis_stk[env.vis_sp - 1u], 1u);
        }
    }
    return true;
}

// 32-lane hash-prefetching enum emitter (handles BOTH simple literal enums AND expression enums like `1U<<N`, `A|B`, `A+1`!)
__device__ inline void exec_fast_enum_warp_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t lb, uint32_t rb, uint32_t tag_tok, bool is_expr, uint32_t lane,
    bool exp_decl = false)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t enum_tid = TID_I32;
    if (lane == 0 && tag_tok != UINT32_MAX) {
        uint64_t th = __ldg(tvals + tag_tok);
        uint32_t to = __ldg(ts.d_off + tag_tok);
        uint32_t tl = __ldg(ts.d_len + tag_tok);
        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, enum_tid)) {
            TypeRec tr{};
            tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
            enum_tid = tu_alloc_type(env, tr);
            SymRec sr{};
            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
            sr.type_id = enum_tid; sr.kind = SYM_TAG; sr.is_defined = 1;
            tu_add_sym(env, env.tag_hash, sr);
        }
    }
    enum_tid = __shfl_sync(0xFFFFFFFFu, enum_tid, 0);
    int64_t next_val = 0;
    bool has_neg = false;
    int64_t min_val = 0;
    uint64_t max_pos = 0;
    if (!is_expr) {
        uint32_t below = (1u << lane) - 1u;
        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
            uint32_t pos = p + lane;
            bool is_id = (pos < rb) && (__ldg(kinds + pos) == TK_IDENT);
            uint64_t my_h = 0ULL;
            uint32_t my_o = 0u, my_l = 0u;
            bool has_val = false;
            int64_t my_explicit = 0;
            if (is_id) {
                my_h = __ldg(tvals + pos);
                my_o = __ldg(ts.d_off + pos);
                my_l = __ldg(ts.d_len + pos);
                volatile int32_t pf = env.sym_hash[my_h & (TU_SYM_HASH_CAP - 1u)];
                (void)pf;
                if (pos + 1u < rb && __ldg(kinds + pos + 1u) == TK_ASSIGN) {
                    has_val = true;
                    uint8_t vk = __ldg(kinds + pos + 2u);
                    if (vk == TK_INT || vk == TK_CHAR) my_explicit = (int64_t)__ldg(tvals + pos + 2u);
                    else if (vk == TK_MINUS)           my_explicit = -(int64_t)__ldg(tvals + pos + 3u);
                    else                               my_explicit = (int64_t)__ldg(tvals + pos + 3u);
                }
            }
            uint32_t id_mask = __ballot_sync(0xFFFFFFFFu, is_id);
            uint32_t cnt = __popc(id_mask);
            if (cnt == 0u) continue;
            uint32_t base_sym = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
            uint32_t my_rank  = __popc(id_mask & below);
            uint32_t my_sid   = base_sym + my_rank;
            // Compute exact C enum values across this 32-token window via warp shuffles!
            // If NO explicit `= VAL` in this window (most common!), value is simply `next_val + my_rank`!
            uint32_t exp_mask = __ballot_sync(0xFFFFFFFFu, has_val);
            int64_t my_val = 0;
            if (exp_mask == 0u) {
                int64_t nv0 = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                my_val = nv0 + (int64_t)my_rank;
                if (lane == 0) {
                    int64_t last_v = nv0 + (int64_t)(cnt - 1u);
                    if (nv0 < 0) { has_neg = true; if (nv0 < min_val) min_val = nv0; }
                    if (last_v >= 0 && (uint64_t)last_v > max_pos) max_pos = (uint64_t)last_v;
                    next_val = nv0 + (int64_t)cnt;
                }
            } else {
                // Rare window with explicit `= VAL`: compute per-item values on lane 0, write SymRec in parallel!
                // Store my_val via shfl from lane 0 or compute via small scan:
                int64_t cur_v = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                uint32_t rem = id_mask;
                while (rem != 0u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    bool b_exp = ((exp_mask >> b) & 1u) != 0u;
                    int64_t b_ev = __shfl_sync(0xFFFFFFFFu, my_explicit, b);
                    if (b_exp) cur_v = b_ev;
                    if ((int)lane == b) my_val = cur_v;
                    if (lane == 0) {
                        if (cur_v < 0) { has_neg = true; if (cur_v < min_val) min_val = cur_v; }
                        else if ((uint64_t)cur_v > max_pos) max_pos = (uint64_t)cur_v;
                    }
                    cur_v++;
                }
                if (lane == 0) next_val = cur_v;
            }
            // 32-lane parallel duplicate-enumerator diagnostic check (replaces serial lane-0 sym_hash walk!)
            bool my_dup = false;
            if (is_id && env.diags != nullptr) {
                if (tu_find_sym_ro(env, ts.d_src, env.sym_hash, my_h, ts.d_src + my_o, my_l) >= 0) my_dup = true;
            }
            // ALL active lanes write full zero-init SymRec IN PARALLEL (32x MLP + lazy-zero safe!)
            if (is_id && my_sid < env.max_syms) {
                SymRec sr{};
                sr.name_hash  = my_h;
                sr.name_off   = my_o;
                sr.name_len   = my_l;
                sr.type_id    = TID_I32;
                sr.body_start = enum_tid;
                sr.kind       = SYM_ENUMVAL;
                sr.val        = my_val;
                sr.is_defined = 1;
                sr.next_hash  = -1;
                env.syms[my_sid] = sr;
            }
            uint32_t dup_mask = __ballot_sync(0xFFFFFFFFu, my_dup);
            __syncwarp();
            bool enum_par_link = false;
            if (exp_decl) {
                bool is_ins = is_id && (my_sid < env.max_syms);
                uint32_t my_slot = is_ins ? (uint32_t)(my_h & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
                bool slot_col = false;
                for (uint32_t j = 0u; j < 32u; j++) {
                    uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
                    if (is_ins && j < lane && sj == my_slot) slot_col = true;
                }
                if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
                    if (is_ins) {
                        env.syms[my_sid].next_hash = env.sym_hash[my_slot];
                        env.sym_hash[my_slot] = (int32_t)my_sid;
                    }
                    enum_par_link = true;
                    __syncwarp();
                }
            }
            if (lane == 0) {
                DeclHotCache* hc = env.hot_cache;
                uint32_t rem = id_mask;
                uint32_t rk = 0u;
                while (rem != 0u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t sid = base_sym + rk++;
                    if (sid >= env.max_syms) break;
                    uint32_t tp = p + (uint32_t)b;
                    uint64_t h = __ldg(tvals + tp);
                    if (env.diags) {
                        bool is_d = ((dup_mask >> b) & 1u) != 0u;
                        if (!is_d && rk > 1u) {
                            // Check rare intra-32-token duplicate enumerator
                            for (uint32_t ps = base_sym; ps < sid; ps++) {
                                if (env.syms[ps].name_hash == h && env.syms[ps].name_len == env.syms[sid].name_len &&
                                    dev_streq(ts.d_src + env.syms[ps].name_off, env.syms[ps].name_len,
                                              ts.d_src + env.syms[sid].name_off, env.syms[sid].name_len)) {
                                    is_d = true; break;
                                }
                            }
                        }
                        if (is_d) {
                            uint32_t o = __ldg(ts.d_off + tp);
                            uint32_t l = __ldg(ts.d_len + tp);
                            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, o, l,
                                               "redeclaration of enumerator '", ts.d_src + o, l, "'");
                        }
                    }
                    if (!enum_par_link) {
                        uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1u));
                        env.syms[sid].next_hash = env.sym_hash[slot];
                        env.sym_hash[slot] = (int32_t)sid;
                    }
                    if (hc) {
                        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                        if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
                    }
                }
                env.num_syms = (base_sym + cnt <= env.max_syms) ? (base_sym + cnt) : env.max_syms;
            }
            __syncwarp();
        }
    } else {
        // 32-Lane Warp-Parallel Expression Enum Emitter!
        // Evaluates literal/shift/BIT(n)/bitwise/auto-inc items across ALL 32 lanes with 32x MLP sym_hash lookup & SymRec write!
        // Only windows with identifier-referencing expressions (e.g. `B = A + 1`) fall back per-window to lane 0.
        auto eval_pure_lit_atom = [&](uint32_t& q, uint32_t lim, int64_t& out) -> bool {
            uint32_t op = 0u;
            while (q < lim && __ldg(kinds + q) == TK_LPAREN && op < 8u) {
                if (exp_decl && q + 2u < lim) {
                    uint8_t k1 = __ldg(kinds + q + 1u);
                    if (k1 == TK_UNSIGNED || k1 == TK_SIGNED || k1 == TK_LONG || k1 == TK_INT_KW) {
                        uint32_t cq = q + 1u;
                        while (cq < lim) {
                            uint8_t ck = __ldg(kinds + cq);
                            if (ck == TK_UNSIGNED || ck == TK_SIGNED || ck == TK_LONG || ck == TK_INT_KW) cq++;
                            else break;
                        }
                        if (cq < lim && __ldg(kinds + cq) == TK_RPAREN) {
                            q = cq + 1u;
                            continue;
                        }
                    }
                }
                q++; op++;
            }
            if (q >= lim) return false;
            uint8_t k = __ldg(kinds + q);
            bool neg = false, inv = false;
            if (k == TK_MINUS) { neg = true; q++; if (q >= lim) return false; k = __ldg(kinds + q); }
            else if (k == TK_PLUS) { q++; if (q >= lim) return false; k = __ldg(kinds + q); }
            else if (k == TK_TILDE) { inv = true; q++; if (q >= lim) return false; k = __ldg(kinds + q); }
            if (k != TK_INT && k != TK_CHAR) return false;
            int64_t v = (int64_t)__ldg(tvals + q);
            q++;
            if (neg) v = -v;
            else if (inv) v = ~v;
            while (op > 0u) {
                if (q >= lim || __ldg(kinds + q) != TK_RPAREN) return false;
                q++; op--;
            }
            out = v;
            return true;
        };
        auto eval_pure_lit_expr = [&](uint32_t es, uint32_t ee, int64_t& out) -> bool {
            while (es + 1u < ee && __ldg(kinds + es) == TK_LPAREN && __ldg(kinds + ee - 1u) == TK_RPAREN) {
                int d = 0; bool enc = true;
                for (uint32_t t = es; t < ee - 1u; t++) {
                    uint8_t tk = __ldg(kinds + t);
                    if (tk == TK_LPAREN) d++;
                    else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
                }
                if (enc) { es++; ee--; } else break;
            }
            uint32_t q = es;
            int64_t lhs = 0;
            if (!eval_pure_lit_atom(q, ee, lhs)) return false;
            if (q == ee) { out = lhs; return true; }
            uint8_t op = __ldg(kinds + q);
            q++;
            int64_t rhs = 0;
            if (!eval_pure_lit_atom(q, ee, rhs) || q != ee) return false;
            if (op == TK_SHL)      out = (int64_t)((uint64_t)lhs << ((uint64_t)rhs & 63ULL));
            else if (op == TK_SHR) out = (int64_t)((uint64_t)lhs >> ((uint64_t)rhs & 63ULL));
            else if (op == TK_PIPE)  out = lhs | rhs;
            else if (op == TK_AMP)   out = lhs & rhs;
            else if (op == TK_CARET) out = lhs ^ rhs;
            else if (op == TK_PLUS)  out = lhs + rhs;
            else if (op == TK_MINUS) out = lhs - rhs;
            else return false;
            return true;
        };

        uint32_t below = (1u << lane) - 1u;
        int cur_pd = 0;
        uint8_t prev_k31 = TK_LBRACE;
        for (uint32_t p = lb + 1u; p < rb; p += 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rb);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            uint8_t kp = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
            if (lane == 0u) kp = prev_k31;
            prev_k31 = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)k0, 31);

            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd_after  = cur_pd + pfx;
            int pd_before = pd_after - delta;
            cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);

            bool is_id = in_r && (pd_before == 0) && (k0 == TK_IDENT) && (kp == TK_LBRACE || kp == TK_COMMA);
            uint64_t my_h = 0ULL;
            uint32_t my_o = 0u, my_l = 0u;
            bool has_val = false;
            bool need_lane0 = false;
            int64_t my_explicit = 0;
            if (is_id) {
                my_h = __ldg(tvals + pos);
                my_o = __ldg(ts.d_off + pos);
                my_l = __ldg(ts.d_len + pos);
                volatile int32_t pf = env.sym_hash[my_h & (TU_SYM_HASH_CAP - 1u)];
                (void)pf;
                if (pos + 1u < rb && __ldg(kinds + pos + 1u) == TK_ASSIGN) {
                    has_val = true;
                    uint32_t es = pos + 2u, ee = es;
                    int epd = 0;
                    while (ee < rb && ee < es + 48u) {
                        uint8_t ek = __ldg(kinds + ee);
                        if (ek == TK_LPAREN) epd++;
                        else if (ek == TK_RPAREN) { if (epd > 0) epd--; }
                        else if (ek == TK_COMMA && epd == 0) break;
                        ee++;
                    }
                    if (ee >= es + 48u || epd != 0 || !eval_pure_lit_expr(es, ee, my_explicit)) {
                        need_lane0 = true;
                    }
                }
            }
            uint32_t id_mask = __ballot_sync(0xFFFFFFFFu, is_id);
            uint32_t cnt = __popc(id_mask);
            if (cnt == 0u) continue;

            if (__ballot_sync(0xFFFFFFFFu, need_lane0) == 0u) {
                // 32-LANE PARALLEL FAST PATH (handles all plain items & BIT(n)/shift/literal-expr items!)
                uint32_t base_sym = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
                uint32_t my_rank  = __popc(id_mask & below);
                uint32_t my_sid   = base_sym + my_rank;
                uint32_t exp_mask = __ballot_sync(0xFFFFFFFFu, has_val);
                int64_t my_val = 0;
                if (exp_mask == 0u) {
                    int64_t nv0 = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                    my_val = nv0 + (int64_t)my_rank;
                    if (lane == 0u) {
                        int64_t last_v = nv0 + (int64_t)(cnt - 1u);
                        if (nv0 < 0) { has_neg = true; if (nv0 < min_val) min_val = nv0; }
                        if (last_v >= 0 && (uint64_t)last_v > max_pos) max_pos = (uint64_t)last_v;
                        next_val = nv0 + (int64_t)cnt;
                    }
                } else {
                    int64_t cur_v = __shfl_sync(0xFFFFFFFFu, next_val, 0);
                    uint32_t rem = id_mask;
                    while (rem != 0u) {
                        int b = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        bool b_exp = ((exp_mask >> b) & 1u) != 0u;
                        int64_t b_ev = __shfl_sync(0xFFFFFFFFu, my_explicit, b);
                        if (b_exp) cur_v = b_ev;
                        if ((int)lane == b) my_val = cur_v;
                        if (lane == 0u) {
                            if (cur_v < 0) { has_neg = true; if (cur_v < min_val) min_val = cur_v; }
                            else if ((uint64_t)cur_v > max_pos) max_pos = (uint64_t)cur_v;
                        }
                        cur_v++;
                    }
                    if (lane == 0u) next_val = cur_v;
                }
                bool my_dup = false;
                if (is_id && env.diags != nullptr) {
                    if (tu_find_sym_ro(env, ts.d_src, env.sym_hash, my_h, ts.d_src + my_o, my_l) >= 0) my_dup = true;
                }
                if (is_id && my_sid < env.max_syms) {
                    SymRec sr{};
                    sr.name_hash  = my_h; sr.name_off = my_o; sr.name_len = my_l;
                    sr.type_id    = TID_I32; sr.body_start = enum_tid; sr.kind = SYM_ENUMVAL; sr.val = my_val;
                    sr.is_defined = 1; sr.next_hash = -1;
                    env.syms[my_sid] = sr;
                }
                uint32_t dup_mask = __ballot_sync(0xFFFFFFFFu, my_dup);
                __syncwarp();
                bool enum_par_link = false;
                if (exp_decl) {
                    bool is_ins = is_id && (my_sid < env.max_syms);
                    uint32_t my_slot = is_ins ? (uint32_t)(my_h & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
                    bool slot_col = false;
                    for (uint32_t j = 0u; j < 32u; j++) {
                        uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
                        if (is_ins && j < lane && sj == my_slot) slot_col = true;
                    }
                    if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
                        if (is_ins) {
                            env.syms[my_sid].next_hash = env.sym_hash[my_slot];
                            env.sym_hash[my_slot] = (int32_t)my_sid;
                        }
                        enum_par_link = true;
                        __syncwarp();
                    }
                }
                if (lane == 0u) {
                    DeclHotCache* hc = env.hot_cache;
                    uint32_t rem = id_mask;
                    uint32_t rk = 0u;
                    while (rem != 0u) {
                        int b = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        uint32_t sid = base_sym + rk++;
                        if (sid >= env.max_syms) break;
                        uint32_t tp = p + (uint32_t)b;
                        uint64_t h = __ldg(tvals + tp);
                        if (env.diags) {
                            bool is_d = ((dup_mask >> b) & 1u) != 0u;
                            if (!is_d && rk > 1u) {
                                for (uint32_t ps = base_sym; ps < sid; ps++) {
                                    if (env.syms[ps].name_hash == h && env.syms[ps].name_len == env.syms[sid].name_len &&
                                        dev_streq(ts.d_src + env.syms[ps].name_off, env.syms[ps].name_len,
                                                  ts.d_src + env.syms[sid].name_off, env.syms[sid].name_len)) {
                                        is_d = true; break;
                                    }
                                }
                            }
                            if (is_d) {
                                uint32_t o = __ldg(ts.d_off + tp), l = __ldg(ts.d_len + tp);
                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, o, l,
                                                   "redeclaration of enumerator '", ts.d_src + o, l, "'");
                            }
                        }
                        if (!enum_par_link) {
                            uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1u));
                            env.syms[sid].next_hash = env.sym_hash[slot];
                            env.sym_hash[slot] = (int32_t)sid;
                        }
                        if (hc) {
                            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                            if (hc->sym_h[cs] == h) hc->sym_meta[cs] = 0u;
                        }
                    }
                    env.num_syms = (base_sym + cnt <= env.max_syms) ? (base_sym + cnt) : env.max_syms;
                }
                __syncwarp();
            } else {
                // Window contains an identifier-referencing expression (e.g. `B = A + 1`): evaluate ONLY this window on lane 0!
                // First run 32-lane parallel duplicate check for all enumerators in this window.
                bool my_dup = false;
                if (is_id && env.diags != nullptr) {
                    if (tu_find_sym_ro(env, ts.d_src, env.sym_hash, my_h, ts.d_src + my_o, my_l) >= 0) my_dup = true;
                }
                uint32_t dup_mask = __ballot_sync(0xFFFFFFFFu, my_dup);
                if (lane == 0u) {
                    uint32_t win_base_sym = env.num_syms;
                    uint32_t rem = id_mask;
                    while (rem != 0u) {
                        int b = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        uint32_t tp = p + (uint32_t)b;
                        uint64_t h = __ldg(tvals + tp);
                        uint32_t o = __ldg(ts.d_off + tp);
                        uint32_t l = __ldg(ts.d_len + tp);
                        if (tp + 1u < rb && __ldg(kinds + tp + 1u) == TK_ASSIGN) {
                            uint32_t es = tp + 2u, ee = es;
                            int epd = 0;
                            while (ee < rb) {
                                uint8_t ek = __ldg(kinds + ee);
                                if (ek == TK_LPAREN) epd++;
                                else if (ek == TK_RPAREN) { if (epd > 0) epd--; }
                                else if (ek == TK_COMMA && epd == 0) break;
                                ee++;
                            }
                            int64_t v = 0;
                            if (try_eval_simple_int_expr_dev(ts, env, es, ee, v)) {
                                next_val = v;
                            } else {
                                TokCursor ec{&ts, es, ee, nullptr};
                                next_val = parse_const_expr(ec, env, 1);
                            }
                        }
                        if (next_val < 0) { has_neg = true; if (next_val < min_val) min_val = next_val; }
                        else if ((uint64_t)next_val > max_pos) max_pos = (uint64_t)next_val;
                        if (env.diags) {
                            bool is_d = ((dup_mask >> b) & 1u) != 0u;
                            if (!is_d && exp_decl) {
                                for (uint32_t ps = win_base_sym; ps < env.num_syms; ps++) {
                                    if (env.syms[ps].name_hash == h && env.syms[ps].name_len == l &&
                                        dev_streq(ts.d_src + env.syms[ps].name_off, env.syms[ps].name_len, ts.d_src + o, l)) {
                                        is_d = true; break;
                                    }
                                }
                            } else if (!is_d) {
                                if (tu_find_sym(env, ts.d_src, env.sym_hash, h, ts.d_src + o, l) >= 0) is_d = true;
                            }
                            if (is_d) {
                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, o, l,
                                                   "redeclaration of enumerator '", ts.d_src + o, l, "'");
                            }
                        }
                        SymRec es{};
                        es.name_hash = h; es.name_off = o; es.name_len = l;
                        es.type_id = TID_I32; es.body_start = enum_tid; es.kind = SYM_ENUMVAL; es.val = next_val; es.is_defined = 1;
                        tu_add_sym(env, env.sym_hash, es);
                        next_val++;
                    }
                }
                __syncwarp();
            }
        }
    }
    if (lane == 0 && enum_tid >= TID_FIRST_CUSTOM) {
        bool need_64 = (max_pos > 0xFFFFFFFFULL) || (min_val < -2147483648LL);
        if (need_64) { env.types[enum_tid].size = 8; env.types[enum_tid].align = 8; }
        env.types[enum_tid].is_unsigned = !has_neg ? 1 : 0;
    }
}

// 32-Lane Multi-Decl Warp Scanner + Inline Batch Flusher (`CMD = 5`)!
// Processes 90% of all Linux/SQLite header declarations (empty `;`, `_Static_assert`, `struct/union/enum TAG;`,
// deferrable `struct/union TAG { ... };`, AND 32-batched `FUNC_PROTO`/`FUNC_DEF`) in ONE low-register call with ZERO ABI spills!
static __device__ __noinline__ void warp_exec_scan_batch(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs,
    uint32_t* deferred_struct_cnt,
    uint32_t max_deferred_structs,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t lane)
{
    using namespace decl_attr_hash;

    uint32_t cur_pos = ws.p0;
    uint32_t end_tu  = ws.p1;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t n_decls_done = 0u;
    uint8_t  cached_addr_vsec = 0u;
    if (lane == 0) ws.fb_n = 0u;
    __syncwarp();

    while (cur_pos < end_tu) {
        uint8_t fk = __ldg(kinds + cur_pos);
        if (fk == TK_EOF) break;
        if (fk == TK_SEMI) { cur_pos++; continue; }

        // 1. _Static_assert(...); -> break to serial lane-0 state machine so it is evaluated & diagnosed!
        if (fk == TK_STATIC_ASSERT) break;

        // 2. Top-level `asm` or `#pragma pack` breaks to serial; `typedef struct/union [TAG] { ... } [attrs] NAME;` & simple `typedef <type> [*] IDENT;` handled inline!
        if (fk == TK_ASM || fk == TK_HASH) break;
        if (fk == TK_TYPEDEF) {
            uint8_t tf1 = (cur_pos + 1u < end_tu) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
            if ((tf1 == TK_STRUCT || tf1 == TK_UNION) && deferred_structs && deferred_struct_cnt) {
                uint8_t tf2 = (cur_pos + 2u < end_tu) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;
                uint8_t tf3 = (cur_pos + 3u < end_tu) ? __ldg(kinds + cur_pos + 3u) : TK_EOF;
                bool has_tag = (tf2 == TK_IDENT && tf3 == TK_LBRACE);
                bool is_anon = (tf2 == TK_LBRACE);
                if (has_tag || is_anon) {
                    uint32_t lb = has_tag ? (cur_pos + 3u) : (cur_pos + 2u);
                    uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
                    if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                        uint32_t name_p = 0u;
                        uint16_t sf = 0u, sa = 0u;
                        if (lane == 0) {
                            uint32_t ap = rb + 1u;
                            if (ap < end_tu) {
                                uint8_t ak = __ldg(kinds + ap);
                                if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS || ak == TK_EXTENSION || is_c23_attr_at(kinds, ap, end_tu)) {
                                    TokCursor ac{&ts, ap, end_tu, nullptr};
                                    skip_all_attrs(ac, env, sf, sa);
                                    ap = ac.pos;
                                }
                            }
                            if (ap + 1u < end_tu && __ldg(kinds + ap) == TK_IDENT && __ldg(kinds + ap + 1u) == TK_SEMI) {
                                name_p = ap;
                            }
                        }
                        name_p = __shfl_sync(0xFFFFFFFFu, name_p, 0);
                        if (name_p != 0u) {
                            bool defer_ok = warp_struct_body_deferrable(kinds, lb, rb, lane);
                            if (defer_ok) {
                                uint32_t did_def = 0u;
                                if (lane == 0) {
                                    uint32_t tid = 0u;
                                    if (has_tag) {
                                        uint64_t th = __ldg(tvals + cur_pos + 2u);
                                        uint32_t to = __ldg(ts.d_off + cur_pos + 2u);
                                        uint32_t tl = __ldg(ts.d_len + cur_pos + 2u);
                                        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, tid)) {
                                            TypeRec tr{};
                                            tr.kind = (tf1 == TK_UNION) ? TY_UNION : TY_STRUCT;
                                            tr.is_complete = 0; tr.align = 1; tr.size = 0;
                                            tid = tu_alloc_type(env, tr);
                                            SymRec sr{};
                                            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                                            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                                            tu_add_sym(env, env.tag_hash, sr);
                                        }
                                    } else {
                                        TypeRec tr{};
                                        tr.kind = (tf1 == TK_UNION) ? TY_UNION : TY_STRUCT;
                                        tr.is_complete = 0; tr.align = 1; tr.size = 0;
                                        tid = tu_alloc_type(env, tr);
                                    }
                                    if (!env.types[tid].is_complete && env.types[tid].base == 0) {
                                        uint32_t ds_idx = atomicAdd(deferred_struct_cnt, 1u);
                                        if (ds_idx < max_deferred_structs) {
                                            deferred_structs[ds_idx] = {
                                                tu_id, tid, lb, rb, sf, sa,
                                                (tf1 == TK_UNION) ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                                            };
                                            env.types[tid].base = ds_idx + 1u;
                                            uint64_t nh = __ldg(tvals + name_p);
                                            uint32_t no = __ldg(ts.d_off + name_p);
                                            uint32_t nl = __ldg(ts.d_len + name_p);
                                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                                            if (ex < 0) {
                                                SymRec sr{};
                                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                                sr.type_id = tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                                tu_add_sym(env, env.sym_hash, sr);
                                            } else if (env.diags && (env.syms[ex].kind != SYM_TYPEDEF || !ty_c99_types_compatible(env, env.syms[ex].type_id, tid))) {
                                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                                   "conflicting types for '", ts.d_src + no, nl, "'");
                                            } else {
                                                env.syms[ex].type_id = tid;
                                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, tid);
                                            }
                                            did_def = 1u;
                                        }
                                    }
                                }
                                if (__shfl_sync(0xFFFFFFFFu, did_def, 0)) {
                                    cur_pos = name_p + 2u;
                                    n_decls_done++;
                                    continue;
                                }
                            }
                        }
                    }
                    break;
                }
            }
            uint32_t td_next = 0u;
            if (lane == 0) {
                uint32_t sp = cur_pos + 1u;
                uint32_t plim = (cur_pos + 20u < end_tu) ? (cur_pos + 20u) : end_tu;
                while (sp < plim && __ldg(kinds + sp) != TK_SEMI) sp++;
                if (sp < plim && try_exec_fast_typedef_dev(ts, env, cur_pos, sp)) td_next = sp + 1u;
            }
            td_next = __shfl_sync(0xFFFFFFFFu, td_next, 0);
            if (td_next != 0u) {
                cur_pos = td_next;
                n_decls_done++;
                continue;
            }
            break;
        }

        uint8_t fk1 = (cur_pos + 1u < end_tu) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
        uint8_t fk2 = (cur_pos + 2u < end_tu) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;

        // 2b. Fast inline `__ADDRESSABLE(sym)` (`static void * __used __section(".discard.addressable") NAME = (void*)(uintptr_t)&TARGET;`)
        if (fk == TK_STATIC && fk1 == TK_VOID && fk2 == TK_STAR) {
            uint32_t nt = 0u, tt = 0u, st = 0u, after_s = 0u;
            uint32_t matched = 0u;
            if (lane == 0 && try_match_addressable_ro(ts, cur_pos, end_tu, nt, tt, st, after_s)) {
                matched = 1u;
            }
            if (__shfl_sync(0xFFFFFFFFu, matched, 0)) {
                __syncwarp();
                if (ws.fb_n > 0u) {
                    warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                                 deferred_arr, deferred_count, max_deferred,
                                                 io_chunk_base, io_chunk_rem, lane);
                    __syncwarp();
                }
                uint32_t ok_a = 0u;
                if (lane == 0 && try_exec_addressable_dev(ts, env, nt, tt, st, cached_addr_vsec)) ok_a = after_s;
                ok_a = __shfl_sync(0xFFFFFFFFu, ok_a, 0);
                if (ok_a != 0u) {
                    cur_pos = ok_a;
                    n_decls_done++;
                    continue;
                }
                break;
            }
        }

        // 3. 3-token forward tag decl: `struct/union/enum IDENT;` -> O(1) inline without flushing func batch!
        if ((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && fk1 == TK_IDENT && fk2 == TK_SEMI) {
            if (lane == 0) {
                uint64_t h = __ldg(tvals + cur_pos + 1u);
                uint32_t o = __ldg(ts.d_off + cur_pos + 1u);
                uint32_t l = __ldg(ts.d_len + cur_pos + 1u);
                uint32_t tid = 0;
                if (!tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid)) {
                    TypeRec tr{};
                    tr.kind = (fk == TK_ENUM) ? TY_ENUM : ((fk == TK_UNION) ? TY_UNION : TY_STRUCT);
                    tr.is_complete = (fk == TK_ENUM) ? 1 : 0;
                    tr.align = (fk == TK_ENUM) ? 4 : 1;
                    tr.size  = (fk == TK_ENUM) ? 4 : 0;
                    tid = tu_alloc_type(env, tr);
                    SymRec sr{};
                    sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                    sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = (fk == TK_ENUM) ? 1 : 0;
                    tu_add_sym(env, env.tag_hash, sr);
                }
            }
            cur_pos += 3u;
            n_decls_done++;
            continue;
        }

        // 4. Top-level `struct/union IDENT { ... } [attrs];` -> 32-lane parallel deferral eligibility scan (NO func-batch flush!)
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_IDENT && fk2 == TK_LBRACE) {
            uint32_t lb = cur_pos + 2u;
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
            if (rb == UINT32_MAX || rb <= lb || rb - lb > 16384u || !deferred_structs || !deferred_struct_cnt) break;
            uint32_t after_semi = 0u;
            uint16_t sf = 0u, sa = 0u;
            if (lane == 0) {
                uint32_t ap = rb + 1u;
                if (ap < end_tu) {
                    uint8_t ak = __ldg(kinds + ap);
                    if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS || ak == TK_EXTENSION || is_c23_attr_at(kinds, ap, end_tu)) {
                        TokCursor ac{&ts, ap, end_tu, nullptr};
                        skip_all_attrs(ac, env, sf, sa);
                        ap = ac.pos;
                    }
                }
                if (ap < end_tu && __ldg(kinds + ap) == TK_SEMI) after_semi = ap + 1u;
            }
            after_semi = __shfl_sync(0xFFFFFFFFu, after_semi, 0);
            if (after_semi == 0u) break;
            // ALL 32 LANES check `[lb + 1, rb)` in parallel!
            bool defer_ok = warp_struct_body_deferrable(kinds, lb, rb, lane);
            if (!defer_ok) break;
            uint32_t did_def = 0u;
            if (lane == 0) {
                uint64_t h = __ldg(tvals + cur_pos + 1u);
                uint32_t o = __ldg(ts.d_off + cur_pos + 1u);
                uint32_t l = __ldg(ts.d_len + cur_pos + 1u);
                uint32_t tid = 0;
                if (!tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + o, l, tid)) {
                    TypeRec tr{};
                    tr.kind = (fk == TK_UNION) ? TY_UNION : TY_STRUCT;
                    tr.is_complete = 0; tr.align = 1; tr.size = 0;
                    tid = tu_alloc_type(env, tr);
                    SymRec sr{};
                    sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                    sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                    tu_add_sym(env, env.tag_hash, sr);
                }
                if (!env.types[tid].is_complete && env.types[tid].base == 0) {
                    uint32_t ds_idx = atomicAdd(deferred_struct_cnt, 1u);
                    if (ds_idx < max_deferred_structs) {
                        deferred_structs[ds_idx] = {
                            tu_id, tid, lb, rb, sf, sa,
                            (fk == TK_UNION) ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                        };
                        env.types[tid].base = ds_idx + 1u;
                        did_def = 1u;
                    }
                }
            }
            if (!__shfl_sync(0xFFFFFFFFu, did_def, 0)) break;
            cur_pos = after_semi;
            n_decls_done++;
            continue;
        }

        // 4b. Top-level `enum [IDENT] { ... };` (both literal AND simple expr enums like `1U<<N`, `A|B`) with 32-lane prefetch!
        if (fk == TK_ENUM && (fk1 == TK_LBRACE || (fk1 == TK_IDENT && fk2 == TK_LBRACE))) {
            uint32_t lb = (fk1 == TK_LBRACE) ? (cur_pos + 1u) : (cur_pos + 2u);
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < end_tu) ? ts.d_match[lb] : UINT32_MAX;
            if (rb == UINT32_MAX || rb + 1u >= end_tu || __ldg(kinds + rb + 1u) != TK_SEMI) break;
            bool simp = true;
            bool expr_ok = true;
            for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < rb);
                bool bad_s = false, bad_e = false;
                if (in_r) {
                    uint8_t k0 = __ldg(kinds + pos);
                    uint8_t kp = (pos > lb + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE;
                    uint8_t kn = (pos + 1u < rb) ? __ldg(kinds + pos + 1u) : TK_RBRACE;
                    if (k0 == TK_IDENT) {
                        if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_COMMA || kn == TK_RBRACE || kn == TK_ASSIGN))) bad_s = true;
                    } else if (k0 == TK_ASSIGN) {
                        if (!(kp == TK_IDENT && (kn == TK_INT || kn == TK_CHAR || kn == TK_MINUS || kn == TK_PLUS))) bad_s = true;
                    } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                        if (!(kp == TK_ASSIGN && (kn == TK_INT || kn == TK_CHAR))) bad_s = true;
                    } else if (k0 == TK_INT || k0 == TK_CHAR) {
                        if (!((kp == TK_ASSIGN || kp == TK_MINUS || kp == TK_PLUS) && (kn == TK_COMMA || kn == TK_RBRACE))) bad_s = true;
                    } else if (k0 == TK_COMMA) {
                        if (!(kp == TK_IDENT || kp == TK_INT || kp == TK_CHAR)) bad_s = true;
                    } else {
                        bad_s = true;
                        if (!(k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_TILDE || k0 == TK_BANG ||
                              k0 == TK_STAR || k0 == TK_SLASH || k0 == TK_PERCENT ||
                              k0 == TK_SHL || k0 == TK_SHR || k0 == TK_AMP || k0 == TK_CARET || k0 == TK_PIPE)) {
                            bad_e = true;
                        }
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, bad_s) != 0u) simp = false;
                if (__ballot_sync(0xFFFFFFFFu, bad_e) != 0u) { expr_ok = false; break; }
            }
            if (!expr_ok) break;
            exec_fast_enum_warp_dev(ts, env, lb, rb, (fk1 == TK_IDENT) ? (cur_pos + 1u) : UINT32_MAX, !simp, lane);
            cur_pos = rb + 2u;
            n_decls_done++;
            continue;
        }

        // Skip anonymous struct/union defs -> break to serial!
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_LBRACE) {
            break;
        }

        // 4c. Simple `extern <type> [*] IDENT [ '[' [expr] ']' ];` variable/array decl inline (NO func-batch flush!)
        if (fk == TK_EXTERN) {
            uint32_t pos = cur_pos + 1u + lane;
            bool in24 = (lane < 24u) && (pos < end_tu);
            uint8_t k0 = in24 ? __ldg(kinds + pos) : TK_EOF;
            uint32_t smask = __ballot_sync(0xFFFFFFFFu, in24 && k0 == TK_SEMI);
            if (smask != 0u) {
                uint32_t slane = (uint32_t)(__ffs(smask) - 1);
                bool bad = in24 && (lane < slane) &&
                           (k0 == TK_LPAREN || k0 == TK_RPAREN ||
                            k0 == TK_ASSIGN || k0 == TK_COMMA || k0 == TK_LBRACE || k0 == TK_RBRACE ||
                            k0 == TK_ASM || k0 == TK_ATTRIBUTE || k0 == TK_ALIGNAS || k0 == TK_TYPEOF ||
                            k0 == TK_TYPEOF_UNQUAL || k0 == TK_THREAD || k0 == TK_ATOMIC ||
                            k0 == TK_CONSTEXPR || k0 == TK_COLON);
                if (__ballot_sync(0xFFFFFFFFu, bad) == 0u) {
                    uint32_t ext_next = 0u;
                    if (lane == 0) {
                        uint32_t semi_p = cur_pos + 1u + slane;
                        if (try_exec_fast_extern_var_dev(ts, env, cur_pos, semi_p)) ext_next = semi_p + 1u;
                    }
                    ext_next = __shfl_sync(0xFFFFFFFFu, ext_next, 0);
                    if (ext_next != 0u) {
                        cur_pos = ext_next;
                        n_decls_done++;
                        continue;
                    }
                }
            }
        }

        // 5. 32-lane Function Prototype / Definition Scanner (exact scan_defer!)
        WarpFuncScanResult fs = warp_scan_func_decl(kinds, tvals, cur_pos, end_tu, lane);
        if (!fs.matched) break;
        uint8_t  end_kind    = fs.end_kind;
        uint16_t qflags      = fs.qflags;
        uint32_t fn_name_tok = fs.fn_name_tok;
        uint32_t end_tok     = fs.end_tok;

        uint32_t body_e = UINT32_MAX;
        uint32_t next_p = cur_pos;
        if (end_kind == 1) {
            next_p = end_tok + 1u;
        } else {
            body_e = (ts.d_match && ts.d_match[end_tok] != UINT32_MAX && ts.d_match[end_tok] < end_tu)
                     ? ts.d_match[end_tok] : end_tok;
            if (body_e <= end_tok) break;
            next_p = body_e + 1u;
        }

        uint32_t do_flush = 0u;
        if (lane == 0) {
            uint32_t idx = ws.fb_n++;
            ws.fb_start[idx]  = cur_pos;
            ws.fb_end[idx]    = end_tok;
            ws.fb_ntok[idx]   = fn_name_tok;
            ws.fb_body_e[idx] = body_e;
            ws.fb_meta[idx]   = ((uint32_t)end_kind << 16) | (uint32_t)qflags;
            if (ws.fb_n == 32u) do_flush = 1u;
        }
        cur_pos = next_p;
        n_decls_done++;
        if (__shfl_sync(0xFFFFFFFFu, do_flush, 0) != 0u) {
            warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                         deferred_arr, deferred_count, max_deferred,
                                         io_chunk_base, io_chunk_rem, lane);
            __syncwarp();
        }
    }

    // Flush any remaining batched deferred functions before returning to serial Phase 3A!
    __syncwarp();
    if (ws.fb_n > 0u) {
        warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                     deferred_arr, deferred_count, max_deferred,
                                     io_chunk_base, io_chunk_rem, lane);
        __syncwarp();
    }
    if (lane == 0) {
        ws.out_ok     = 1u;
        ws.out_count  = cur_pos;
        ws.out_extra0 = n_decls_done;
    }
}

