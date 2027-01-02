#pragma once
#include "backend/shared/const_eval.cuh"

namespace decl_attr_hash {
static constexpr uint64_t H_NOINLINE    = fnv1a_cstr("noinline");
static constexpr uint64_t H_PNOINLINE   = fnv1a_cstr("__noinline__");
static constexpr uint64_t H_NOIPA       = fnv1a_cstr("noipa");
static constexpr uint64_t H_PNOIPA      = fnv1a_cstr("__noipa__");
static constexpr uint64_t H_ALWAYS_INL  = fnv1a_cstr("always_inline");
static constexpr uint64_t H_PALWAYS_INL = fnv1a_cstr("__always_inline__");
} // namespace decl_attr_hash

// ============================================================
// C23 / GNU `[[ ... ]]` Attribute Helpers (complements skip_gnu_attrs)
// ============================================================
__device__ __forceinline__ bool is_c23_attr_at(const uint8_t* kinds, uint32_t pos, uint32_t end) {
    return pos + 1u < end && __ldg(kinds + pos) == TK_LBRACK && __ldg(kinds + pos + 1u) == TK_LBRACK;
}

__device__ __forceinline__ bool is_c23_attr(const TokCursor& cur) {
    return cur.kind() == TK_LBRACK && cur.kind(1) == TK_LBRACK;
}

__device__ inline void skip_c23_attrs_only(
    TokCursor& cur, TuEnv& env, uint16_t& flags, uint16_t& align_ov, DeclAttrInfo* attr = nullptr)
{
    using namespace decl_attr_hash;
    while (cur.pos + 1u < cur.end && cur.kind() == TK_LBRACK && cur.kind(1) == TK_LBRACK) {
        uint32_t scan = cur.pos + 2u;
        cur.skip_balanced(TK_LBRACK, TK_RBRACK);
        uint32_t end_a = cur.pos;
        for (uint32_t i = scan; i < end_a; i++) {
            if (cur.ts->d_kind[i] == TK_IDENT) {
                uint64_t h = cur.ts->d_val[i];
                if (h == H_PACKED || h == H_PPACKED) {
                    flags |= SF_PACKED;
                } else if (h == H_USED || h == H_PUSED || h == H_CTOR || h == H_PCTOR || h == H_DTOR || h == H_PDTOR) {
                    flags |= SF_USED;
                } else if (h == H_WEAK || h == H_PWEAK) {
                    flags |= SF_WEAK;
                } else if (h == H_ALWAYS_INL || h == H_PALWAYS_INL) {
                    flags |= SF_INLINE;
                } else if (attr && (h == H_TRANSP_UNION || h == H_PTRANSP_UNION)) {
                    attr->is_transparent_union = 1;
                } else if ((h == H_ALIGNED || h == H_PALIGNED) &&
                           i + 2 < end_a && cur.ts->d_kind[i + 1] == TK_LPAREN) {
                    if (cur.ts->d_kind[i + 2] == TK_INT && i + 3 < end_a && cur.ts->d_kind[i + 3] == TK_RPAREN) {
                        uint16_t al = (uint16_t)cur.ts->d_val[i + 2];
                        if (al > align_ov) align_ov = al;
                    } else {
                        TokCursor ac{cur.ts, i + 2, end_a, cur.dscr};
                        int64_t av = parse_const_expr(ac, env, 0);
                        if (av > 0 && av <= 4096 && (uint16_t)av > align_ov) align_ov = (uint16_t)av;
                    }
                } else if ((h == H_SECTION || h == H_PSECTION) && attr &&
                           i + 2 < end_a && cur.ts->d_kind[i + 1] == TK_LPAREN && cur.ts->d_kind[i + 2] == TK_STR) {
                    uint32_t so = cur.ts->d_off[i + 2], sl = cur.ts->d_len[i + 2];
                    if (sl >= 2) { attr->sec_off = so + 1; attr->sec_len = sl - 2; }
                } else if ((h == H_VISIBILITY || h == H_PVISIBILITY) && attr &&
                           i + 2 < end_a && cur.ts->d_kind[i + 1] == TK_LPAREN && cur.ts->d_kind[i + 2] == TK_STR) {
                    uint8_t v = 0u;
                    if (parse_vis_str_dev(cur.ts->d_src + cur.ts->d_off[i + 2], cur.ts->d_len[i + 2], v)) {
                        attr->vis = v;
                        attr->has_vis = 1u;
                    }
                }
            }
        }
    }
}

__device__ inline void skip_all_attrs(
    TokCursor& cur, TuEnv& env, uint16_t& flags, uint16_t& align_ov,
    uint32_t* asm_off = nullptr, uint32_t* asm_len = nullptr, DeclAttrInfo* attr = nullptr,
    const LocalTypedefTable* ltabs = nullptr)
{
    while (cur.pos < cur.end) {
        uint32_t before = cur.pos;
        skip_gnu_attrs(cur, env, flags, align_ov, asm_off, asm_len, attr, ltabs);
        if (is_c23_attr(cur)) skip_c23_attrs_only(cur, env, flags, align_ov, attr);
        if (cur.pos == before) break;
    }
}

// ============================================================
// C11 `_Static_assert(expr, "msg")` & C23 `static_assert(expr)` Evaluator
// ============================================================
static __device__ __noinline__ void parse_and_check_static_assert(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs = nullptr)
{
    uint32_t sa_tok = cur.pos;
    if (cur.kind() != TK_STATIC_ASSERT) return;
    cur.pos++; // consume _Static_assert / static_assert

    if (!cur.match(TK_LPAREN)) {
        if (env.diags) {
            uint32_t ep = (cur.pos < cur.end) ? cur.pos : sa_tok;
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                         "expected '(' after '_Static_assert'");
        }
        return;
    }

    auto recover_static_assert = [&]() {
        int pd = 1;
        while (cur.pos < cur.end && pd > 0) {
            uint8_t rk = cur.kind();
            if (rk == TK_LPAREN) pd++;
            else if (rk == TK_RPAREN) pd--;
            cur.pos++;
        }
        cur.match(TK_SEMI);
    };

    uint32_t expr_tok = cur.pos;
    ConstEval cev{cur, env, 1, ltabs};
    int64_t val = cev.eval_cond();
    if (cev.failed || (cur.kind() != TK_COMMA && cur.kind() != TK_RPAREN)) {
        if (env.diags) {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[expr_tok], cur.lens[expr_tok],
                         "expression in static assertion is not constant");
        }
        recover_static_assert();
        return;
    }

    bool has_msg = false;
    uint32_t msg_tok_start = UINT32_MAX;
    uint32_t msg_tok_end   = UINT32_MAX;
    if (cur.match(TK_COMMA)) {
        has_msg = true;
        if (cur.kind() != TK_STR) {
            if (env.diags) {
                uint32_t ep = (cur.pos < cur.end) ? cur.pos : sa_tok;
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                             "expected string literal in static assertion");
            }
            recover_static_assert();
            return;
        }
        msg_tok_start = cur.pos;
        while (cur.pos < cur.end && cur.kind() == TK_STR) cur.pos++;
        msg_tok_end = cur.pos;
    } else if (cur.kind() == TK_RPAREN) {
        // C23 1-argument static_assert(expr)
        if (!cf_is_c23(env.compile_flags) && tu_is_pedantic_err(env) && env.diags) {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[sa_tok], cur.lens[sa_tok],
                         "'_Static_assert' with no message is a C23 extension");
        }
    }

    if (!cur.match(TK_RPAREN)) {
        if (env.diags) {
            uint32_t ep = (cur.pos < cur.end) ? cur.pos : sa_tok;
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                         "expected ')' in static assertion");
        }
        recover_static_assert();
        return;
    }
    if (!cur.match(TK_SEMI)) {
        if (env.diags) {
            uint32_t ep = (cur.pos < cur.end) ? cur.pos : sa_tok;
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                         "expected ';' after static assertion");
        }
    }

    if (val == 0 && env.diags) {
        if (has_msg && msg_tok_start != UINT32_MAX && msg_tok_start < msg_tok_end) {
            char mbuf[96];
            uint32_t mlen = 0u;
            for (uint32_t t = msg_tok_start; t < msg_tok_end && mlen < 95u; t++) {
                const char* s = cur.src + __ldg(cur.offs + t);
                uint32_t l    = __ldg(cur.lens + t);
                uint16_t fl   = cur.ts->d_flags ? __ldg(cur.ts->d_flags + t) : 0u;
                uint32_t i    = str_lit_prefix_len(s, l, fl);
                uint32_t e    = (l > 0u) ? (l - 1u) : 0u;
                while (i < e && mlen < 95u) {
                    int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                    if (ch >= 0x20 && ch < 0x7F) mbuf[mlen++] = (char)ch;
                }
            }
            mbuf[mlen] = '\0';
            if (mlen > 0u) {
                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, cur.offs[sa_tok], cur.lens[sa_tok],
                                   "static assertion failed: ", mbuf, mlen, "");
            } else {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[sa_tok], cur.lens[sa_tok],
                             "static assertion failed");
            }
        } else {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[sa_tok], cur.lens[sa_tok],
                         "static assertion failed");
        }
    }
}

// ============================================================
// Const-Mask, Prototype-Flag & Struct/Bitfield Diagnostic Helpers
// ============================================================
__device__ inline int32_t ltabs_find_cm(
    const LocalTypedefTable* ltabs, const char* src, uint64_t h, const char* nm, uint32_t len, uint8_t& out_cm)
{
    if (!ltabs || !ltabs->entries) return -1;
    for (int32_t i = (int32_t)ltabs->count - 1; i >= 0; i--) {
        const char* p = ltabs->env ? tu_str_ptr(*ltabs->env, src, ltabs->entries[i].off) : (src + ltabs->entries[i].off);
        if (ltabs->entries[i].hash == h && ltabs->entries[i].len == len &&
            dev_streq(p, ltabs->entries[i].len, nm, len)) {
            out_cm = ltabs->entries[i].const_mask;
            return (int32_t)ltabs->entries[i].type_id;
        }
    }
    return -1;
}

__device__ inline uint8_t scan_spec_base_td_cm(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t spec_s, uint32_t spec_e,
    const LocalTypedefTable* ltabs = nullptr)
{
    const uint8_t* kinds = ts.d_kind;
    int pd = 0, bd = 0, br = 0;
    for (uint32_t p = spec_s; p < spec_e; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_LPAREN) { pd++; continue; }
        if (k == TK_RPAREN) { if (pd > 0) pd--; continue; }
        if (k == TK_LBRACE) { bd++; continue; }
        if (k == TK_RBRACE) { if (bd > 0) bd--; continue; }
        if (k == TK_LBRACK) { br++; continue; }
        if (k == TK_RBRACK) { if (br > 0) br--; continue; }
        if (pd > 0 || bd > 0 || br > 0) continue;
        if (k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) { p++; continue; }
        if ((k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL) && p + 1u < spec_e && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t q = p + 2u;
            int tpd = 1;
            while (q < spec_e && tpd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LPAREN) tpd++;
                else if (qk == TK_RPAREN) tpd--;
                if (tpd > 0) q++;
            }
            if (tpd == 0) {
                TokCursor tc{&ts, p + 2u, q, nullptr};
                uint8_t to_cm = 0u;
                resolve_expr_type_id(tc, env, ltabs, 1, &to_cm);
                if (k == TK_TYPEOF_UNQUAL) to_cm &= (uint8_t)~1u;
                return to_cm;
            }
        }
        if (k == TK_IDENT) {
            uint64_t h = __ldg(ts.d_val + p);
            uint32_t o = __ldg(ts.d_off + p);
            uint32_t l = __ldg(ts.d_len + p);
            uint8_t cm = 0u;
            if (ltabs && ltabs_find_cm(ltabs, ts.d_src, h, ts.d_src + o, l, cm) >= 0) return cm;
            uint32_t td_tid = 0u;
            if (tu_lookup_typedef_tid_cm(env, ts.d_src, h, ts.d_src + o, l, td_tid, cm)) return cm;
        }
    }
    return 0u;
}

__device__ inline uint8_t classify_func_proto_flags(
    const TokenStreamSoA& ts, const TuEnv& env, uint32_t start_p, uint32_t end_p, uint32_t name_tok)
{
    const uint8_t* kinds = ts.d_kind;
    uint32_t lp = UINT32_MAX;
    if (name_tok != UINT32_MAX && name_tok + 1u < end_p) {
        uint32_t p = name_tok + 1u;
        while (p < end_p && __ldg(kinds + p) == TK_RPAREN) p++;
        if (p < end_p && __ldg(kinds + p) == TK_LPAREN) lp = p;
    }
    if (lp == UINT32_MAX) {
        int pd = 0;
        for (uint32_t p = start_p; p < end_p; p++) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LPAREN) {
                if (pd == 0 && p > start_p && __ldg(kinds + p - 1u) == TK_IDENT) { lp = p; break; }
                pd++;
            } else if (k == TK_RPAREN) {
                if (pd > 0) pd--;
            }
        }
    }
    if (lp == UINT32_MAX || lp + 1u >= end_p) return SYMF_KR_EMPTY;
    uint8_t k1 = __ldg(kinds + lp + 1u);
    if (k1 == TK_RPAREN) return cf_is_c23(env.compile_flags) ? SYMF_HAS_PROTO : SYMF_KR_EMPTY;
    if (k1 == TK_VOID && lp + 2u < end_p && __ldg(kinds + lp + 2u) == TK_RPAREN) return SYMF_HAS_PROTO;
    TokCursor probe{&ts, lp + 1u, end_p, nullptr};
    if (is_type_start(probe, env) || is_c23_attr(probe) || k1 == TK_ELLIPSIS) return SYMF_HAS_PROTO;
    return SYMF_KR_EMPTY;
}

__device__ __forceinline__ void apply_func_proto_flags(uint8_t& sym_flags, uint8_t new_pf) {
    if (new_pf & SYMF_HAS_PROTO) {
        sym_flags = (uint8_t)((sym_flags | SYMF_HAS_PROTO) & ~SYMF_KR_EMPTY);
    } else if (!(sym_flags & SYMF_HAS_PROTO)) {
        sym_flags |= SYMF_KR_EMPTY;
    }
}

// Scan leading/mid-specifier, declarator, and trailing GNU `__attribute__((...))` / C23 `[[...]]` / `inline`
// tokens on a function declaration/definition `[start_p, decl_s)` (shared specifiers) + `[decl_s, end_p)`,
// skipping inline `{...}` aggregate definitions and the function's own `(params)` list.
__device__ inline uint8_t scan_func_inline_attrs_dev(
    const TokenStreamSoA& ts, uint32_t start_p, uint32_t decl_s, uint32_t end_p, uint32_t name_tok,
    uint8_t* out_sf2 = nullptr)
{
    using namespace decl_attr_hash;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;

    // Locate the function's own parameter list `[param_lp, param_rp]` so parameter attributes are skipped
    uint32_t param_lp = UINT32_MAX;
    uint32_t param_rp = UINT32_MAX;
    if (name_tok != UINT32_MAX && name_tok + 1u < end_p) {
        uint32_t p = name_tok + 1u;
        while (p < end_p && __ldg(kinds + p) == TK_RPAREN) p++;
        if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
            param_lp = p;
            int pd = 1;
            uint32_t q = p + 1u;
            while (q < end_p && pd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) pd--;
                if (pd == 0) { param_rp = q; break; }
                q++;
            }
            if (param_rp == UINT32_MAX) param_rp = end_p;
        }
    }

    uint8_t out_sf = 0u;
    auto scan_attr_ident = [&](uint64_t h) {
        if (h == H_NOINLINE || h == H_PNOINLINE || h == H_NOIPA || h == H_PNOIPA) {
            out_sf |= SYMF_NOINLINE;
        } else if (h == H_ALWAYS_INL || h == H_PALWAYS_INL) {
            out_sf |= SYMF_INLINE;
            if (out_sf2) *out_sf2 |= SYMF2_ALWAYS_INLINE;
        }
    };

    uint32_t p = start_p;
    while (p < end_p) {
        if (p == param_lp) {
            p = (param_rp < end_p) ? (param_rp + 1u) : end_p;
            continue;
        }
        uint8_t k = __ldg(kinds + p);
        // In multi-declarator statements (`int f(void) __attribute__((noinline)), g(void);`),
        // stop scanning `[start_p, decl_s)` as soon as the first declarator's `IDENT (` / `,` / `=` begins!
        if (p < decl_s) {
            if (k == TK_COMMA || k == TK_ASSIGN ||
                (k == TK_IDENT && p + 1u < decl_s && __ldg(kinds + p + 1u) == TK_LPAREN)) {
                p = decl_s;
                continue;
            }
        }
        if (k == TK_LBRACE) {
            uint32_t rb = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < end_p)
                          ? ts.d_match[p] : UINT32_MAX;
            if (rb != UINT32_MAX) { p = rb + 1u; continue; }
            int bd = 1;
            p++;
            while (p < end_p && bd > 0) {
                uint8_t bk = __ldg(kinds + p);
                if (bk == TK_LBRACE) bd++;
                else if (bk == TK_RBRACE) bd--;
                p++;
            }
            continue;
        }
        if (k == TK_INLINE) {
            out_sf |= SYMF_INLINE;
            p++;
            continue;
        }
        if (k == TK_ATTRIBUTE) {
            p++;
            if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
                uint32_t as = p, ae = p + 1u;
                int pd = 1;
                while (ae < end_p && pd > 0) {
                    uint8_t ck = __ldg(kinds + ae);
                    if (ck == TK_LPAREN) pd++;
                    else if (ck == TK_RPAREN) pd--;
                    ae++;
                }
                for (uint32_t i = as; i < ae; i++) {
                    if (__ldg(kinds + i) == TK_IDENT) scan_attr_ident(__ldg(tvals + i));
                }
                p = ae;
                continue;
            }
            continue;
        }
        if (k == TK_LBRACK && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_LBRACK) {
            uint32_t as = p + 2u, ae = p + 1u;
            int brd = 1;
            while (ae < end_p && brd > 0) {
                uint8_t ck = __ldg(kinds + ae);
                if (ck == TK_LBRACK) brd++;
                else if (ck == TK_RBRACK) brd--;
                ae++;
            }
            if (ae < end_p && __ldg(kinds + ae) == TK_RBRACK) ae++;
            for (uint32_t i = as; i < ae; i++) {
                if (__ldg(kinds + i) == TK_IDENT) scan_attr_ident(__ldg(tvals + i));
            }
            p = ae;
            continue;
        }
        p++;
    }
    return out_sf;
}

// C99/C11/C17 §6.9.1p5 vs C23/GNU17 unnamed parameter check on function definitions
__device__ inline void check_func_def_params_diag_dev(
    const TuEnv& env, uint32_t decl_tid, uint32_t fn_off, uint32_t fn_len)
{
    if (!env.diags || cf_is_c23(env.compile_flags) ||
        !(tu_is_strict_c99(env) || tu_is_pedantic_err(env)) ||
        decl_tid >= env.max_types) return;
    const TypeRec& ft = env.types[decl_tid];
    if (ft.kind != TY_FUNC) return;
    for (uint32_t i = 0u; i < ft.members_count && ft.members_start + i < env.max_params; i++) {
        const FuncParamRec& pr = env.params[ft.members_start + i];
        if (pr.name_len == 0u) {
            uint32_t doff = (pr.name_off != 0u) ? pr.name_off : fn_off;
            uint32_t dlen = (pr.name_off != 0u) ? 1u : fn_len;
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "parameter name omitted");
            break;
        }
    }
}

__device__ inline void validate_bitfield_diag_dev(
    const TuEnv& env, const char* src, uint32_t ftid, int64_t width,
    uint32_t name_off, uint32_t name_len, uint32_t colon_off, uint32_t colon_len)
{
    if (!env.diags || ftid >= env.max_types) return;
    const TypeRec& ft = env.types[ftid];
    uint32_t doff = (name_len > 0) ? name_off : colon_off;
    uint32_t dlen = (name_len > 0) ? name_len : colon_len;
    const char* fnm = (name_len > 0) ? tu_str_ptr(env, src, name_off) : "";
    if (!ty_is_int(ft) && ft.kind != TY_I128 && ft.kind != TY_U128) {
        if (name_len > 0) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "bit-field '", fnm, name_len, "' has invalid type");
        } else {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "bit-field has invalid type");
        }
        return;
    }
    if (width < 0) {
        if (name_len > 0) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "negative width in bit-field '", fnm, name_len, "'");
        } else {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "negative width in bit-field");
        }
        return;
    }
    if (width == 0 && name_len > 0) {
        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "zero width for bit-field '", fnm, name_len, "'");
        return;
    }
    uint32_t max_bits = (ft.kind == TY_BOOL) ? 1u : (ft.size * 8u);
    if (max_bits > 0u && (uint64_t)width > (uint64_t)max_bits) {
        if (name_len > 0) {
            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "width of bit-field '", fnm, name_len, "' exceeds its type");
        } else {
            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "width of bit-field exceeds its type");
        }
    }
}

__device__ inline void bloom_add_anon_fields_dev(
    const TuEnv& env, uint32_t agg_tid, uint64_t& bloom0, uint64_t& bloom1, int depth = 0)
{
    if (depth > 8 || agg_tid >= env.max_types) return;
    const TypeRec& at = env.types[agg_tid];
    if (at.kind != TY_STRUCT && at.kind != TY_UNION) return;
    for (uint32_t k = 0u; k < at.members_count && at.members_start + k < env.max_fields; k++) {
        const FieldRec& af = env.fields[at.members_start + k];
        if (!af.is_anon && af.name_len > 0u) {
            bloom0 |= (1ULL << (af.name_hash & 63u));
            bloom1 |= (1ULL << ((af.name_hash >> 6) & 63u));
        } else if (af.is_anon && af.type_id < env.max_types) {
            uint8_t ak = env.types[af.type_id].kind;
            if (ak == TY_STRUCT || ak == TY_UNION) {
                bloom_add_anon_fields_dev(env, af.type_id, bloom0, bloom1, depth + 1);
            }
        }
    }
}

static __device__ __noinline__ void check_struct_fields_diag_dev(
    const TuEnv& env, const char* src, const FieldRec* fields, uint32_t nf,
    bool is_union, bool check_incomplete)
{
    if (!env.diags || !fields || nf == 0u) return;
    uint64_t bloom0 = 0ULL, bloom1 = 0ULL;
    for (uint32_t i = 0u; i < nf; i++) {
        const FieldRec& fi = fields[i];
        // 1. Duplicate named field check (128-bit bloom includes promoted anonymous struct/union subfields!)
        if (!fi.is_anon && fi.name_len > 0u) {
            uint64_t b0 = (1ULL << (fi.name_hash & 63u));
            uint64_t b1 = (1ULL << ((fi.name_hash >> 6) & 63u));
            if ((bloom0 & b0) && (bloom1 & b1)) {
                const char* nmi = tu_str_ptr(env, src, fi.name_off);
                bool dup = false;
                for (uint32_t j = 0u; j < i; j++) {
                    const FieldRec& fj = fields[j];
                    if (!fj.is_anon && fj.name_hash == fi.name_hash && fj.name_len == fi.name_len &&
                        dev_streq(tu_str_ptr(env, src, fj.name_off), fj.name_len, nmi, fi.name_len)) {
                        dup = true; break;
                    }
                    if (fj.is_anon && fj.type_id < env.max_types &&
                        (env.types[fj.type_id].kind == TY_STRUCT || env.types[fj.type_id].kind == TY_UNION)) {
                        FieldRec tmp_f{}; uint32_t tmp_ex = 0u;
                        if (tu_find_field(env, src, fj.type_id, fi.name_hash, nmi, fi.name_len, tmp_f, tmp_ex)) {
                            dup = true; break;
                        }
                    }
                }
                if (dup) {
                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                       "duplicate member '", nmi, fi.name_len, "'");
                }
            }
            bloom0 |= b0;
            bloom1 |= b1;
        } else if (fi.is_anon && fi.type_id < env.max_types &&
                   (env.types[fi.type_id].kind == TY_STRUCT || env.types[fi.type_id].kind == TY_UNION)) {
            const TypeRec& at = env.types[fi.type_id];
            for (uint32_t k = 0u; k < at.members_count && at.members_start + k < env.max_fields; k++) {
                const FieldRec& af = env.fields[at.members_start + k];
                if (af.is_anon || af.name_len == 0u) continue;
                uint64_t b0 = (1ULL << (af.name_hash & 63u));
                uint64_t b1 = (1ULL << ((af.name_hash >> 6) & 63u));
                if ((bloom0 & b0) && (bloom1 & b1)) {
                    const char* anm = tu_str_ptr(env, src, af.name_off);
                    bool dup = false;
                    for (uint32_t j = 0u; j < i; j++) {
                        const FieldRec& fj = fields[j];
                        if (!fj.is_anon && fj.name_hash == af.name_hash && fj.name_len == af.name_len &&
                            dev_streq(tu_str_ptr(env, src, fj.name_off), fj.name_len, anm, af.name_len)) {
                            dup = true; break;
                        }
                        if (fj.is_anon && fj.type_id < env.max_types &&
                            (env.types[fj.type_id].kind == TY_STRUCT || env.types[fj.type_id].kind == TY_UNION)) {
                            FieldRec tmp_f{}; uint32_t tmp_ex = 0u;
                            if (tu_find_field(env, src, fj.type_id, af.name_hash, anm, af.name_len, tmp_f, tmp_ex)) {
                                dup = true; break;
                            }
                        }
                    }
                    if (dup) {
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, af.name_off, af.name_len,
                                           "duplicate member '", anm, af.name_len, "'");
                    }
                }
            }
            bloom_add_anon_fields_dev(env, fi.type_id, bloom0, bloom1, 0);
        }

        // 2. Incomplete member type check (C99 §6.7.2.1)
        if (check_incomplete && fi.type_id < env.max_types) {
            const TypeRec& ft = env.types[fi.type_id];
            if (ft.kind == TY_VOID) {
                if (!fi.is_anon && fi.name_len > 0u) {
                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                       "field '", tu_str_ptr(env, src, fi.name_off), fi.name_len, "' has incomplete type 'void'");
                } else {
                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len, "field has incomplete type 'void'");
                }
            } else if (!ft.is_complete) {
                bool is_flex = (ft.kind == TY_ARRAY && ft.array_len == 0u &&
                                (!is_union || !tu_is_pedantic_err(env)) &&
                                (i + 1u == nf || !tu_is_pedantic_err(env)));
                if (is_flex) {
                    if (ft.base < env.max_types &&
                        (!env.types[ft.base].is_complete || env.types[ft.base].kind == TY_VOID)) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                     "array type has incomplete element type");
                    }
                } else {
                    if (!fi.is_anon && fi.name_len > 0u) {
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                           "field '", tu_str_ptr(env, src, fi.name_off), fi.name_len, "' has incomplete type");
                    } else {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len, "field has incomplete type");
                    }
                }
            }
        }
    }
}

// ============================================================
// Struct / Union / Enum Parser + Bitfield Layout (SysV AMD64)
// ============================================================
static __device__ __noinline__ uint32_t parse_enum_spec(TokCursor& cur, TuEnv& env, int depth) {
    const uint8_t*  kinds = cur.kinds;
    const uint64_t* tvals = cur.vals;
    uint32_t pos = cur.pos + 1; // consume 'enum'
    uint32_t end = cur.end;
    uint16_t df = 0, da = 0;
    if (pos < end) {
        uint8_t ak = __ldg(kinds + pos);
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr_at(kinds, pos, end)) {
            cur.pos = pos; skip_all_attrs(cur, env, df, da); pos = cur.pos;
        }
    }

    uint32_t enum_tid = TID_I32;
    bool existed_tag = false;
    if (pos < end && __ldg(kinds + pos) == TK_IDENT) {
        uint64_t h   = __ldg(tvals + pos);
        uint32_t off = __ldg(cur.offs + pos);
        uint32_t len = __ldg(cur.lens + pos);
        pos++;
        if (tu_lookup_tag_tid(env, cur.src, h, cur.src + off, len, enum_tid)) {
            existed_tag = true;
        } else {
            TypeRec tr{};
            tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
            enum_tid = tu_alloc_type(env, tr);
            SymRec sr{};
            sr.name_hash = h; sr.name_off = off; sr.name_len = len;
            sr.type_id = enum_tid; sr.kind = SYM_TAG; sr.is_defined = 1;
            tu_add_sym(env, env.tag_hash, sr);
        }
    }

    // C23 Fixed-Underlying-Type Enum: `enum [Tag] : <integer-type> [{ ... }]`
    bool     has_fixed_base = false;
    bool     fixed_is_bool  = false;
    bool     fixed_unsigned = false;
    uint32_t fixed_size     = 4u;
    uint16_t fixed_align    = 4u;
    if (pos + 1u < end && __ldg(kinds + pos) == TK_COLON &&
        is_type_start(TokCursor{cur.ts, pos + 1u, end, cur.dscr}, env)) {
        uint32_t col_tok = pos++;
        cur.pos = pos;
        uint16_t ufl = 0, ual = 0;
        uint32_t utid = parse_type_specifiers(cur, env, ufl, ual, depth + 1);
        // Reject pointer/array/function declarators in enum underlying type (e.g. `enum E : int *`)
        bool bad_decl = false;
        while (cur.pos < cur.end && (cur.kind() == TK_STAR || cur.kind() == TK_LBRACK)) {
            bad_decl = true;
            if (cur.kind() == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
            else cur.pos++;
        }
        pos = cur.pos;
        bool valid_base = !bad_decl && utid < env.max_types &&
                          ((env.types[utid].kind >= TY_BOOL && env.types[utid].kind <= TY_U64) ||
                           env.types[utid].kind == TY_I128 || env.types[utid].kind == TY_U128);
        if (!valid_base) {
            if (env.diags) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[col_tok], cur.lens[col_tok],
                             "invalid non-integral underlying type of enum (underlying type must be an integer type)");
            }
        } else {
            const TypeRec& ut = env.types[utid];
            has_fixed_base = true;
            fixed_is_bool  = (ut.kind == TY_BOOL);
            fixed_unsigned = (ut.is_unsigned != 0);
            fixed_size     = ut.size;
            fixed_align    = ut.align;
            if (enum_tid < TID_FIRST_CUSTOM) {
                TypeRec tr{};
                tr.kind = TY_ENUM; tr.is_complete = 1;
                tr.size = fixed_size; tr.align = fixed_align;
                tr.is_unsigned = fixed_unsigned ? 1 : 0;
                tr.has_fixed_enum_base = 1;
                enum_tid = tu_alloc_type(env, tr);
            } else {
                TypeRec& et = env.types[enum_tid];
                if (existed_tag && et.has_fixed_enum_base &&
                    (et.size != fixed_size || et.is_unsigned != (fixed_unsigned ? 1 : 0))) {
                    if (env.diags) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[col_tok], cur.lens[col_tok],
                                     "enumeration redeclared with different underlying type");
                    }
                } else {
                    et.size = fixed_size;
                    et.align = fixed_align;
                    et.is_unsigned = fixed_unsigned ? 1 : 0;
                    et.has_fixed_enum_base = 1;
                    et.is_complete = 1;
                }
            }
        }
    } else if (existed_tag && enum_tid >= TID_FIRST_CUSTOM && env.types[enum_tid].has_fixed_enum_base) {
        const TypeRec& et = env.types[enum_tid];
        has_fixed_base = true;
        fixed_unsigned = (et.is_unsigned != 0);
        fixed_size     = et.size;
        fixed_align    = et.align;
    }

    if (pos < end && __ldg(kinds + pos) == TK_LBRACE) {
        pos++;
        if (!has_fixed_base && enum_tid < TID_FIRST_CUSTOM) {
            TypeRec tr{};
            tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
            enum_tid = tu_alloc_type(env, tr);
        }
        int64_t next_val = 0;
        uint8_t next_ct  = 0;
        bool has_neg = false;
        int64_t min_val = 0;
        uint64_t max_pos = 0;
        while (pos < end && __ldg(kinds + pos) != TK_RBRACE) {
            uint32_t before = pos;
            if (__ldg(kinds + pos) == TK_IDENT) {
                uint64_t h   = __ldg(tvals + pos);
                uint32_t off = __ldg(cur.offs + pos);
                uint32_t len = __ldg(cur.lens + pos);
                pos++;
                if (pos < end) {
                    uint8_t ak = __ldg(kinds + pos);
                    if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr_at(kinds, pos, end)) {
                        uint16_t ef = 0, ea = 0;
                        cur.pos = pos; skip_all_attrs(cur, env, ef, ea); pos = cur.pos;
                    }
                }
                if (pos < end && __ldg(kinds + pos) == TK_ASSIGN) {
                    pos++;
                    // Inline 90% fast-path for `= INT` / `= -INT` (zero __noinline__ parse_const_expr call!)
                    uint8_t vk0 = (pos < end) ? __ldg(kinds + pos) : TK_EOF;
                    uint8_t vk1 = (pos + 1 < end) ? __ldg(kinds + pos + 1) : TK_EOF;
                    if (vk0 == TK_INT && (vk1 == TK_COMMA || vk1 == TK_RBRACE)) {
                        uint64_t uv = __ldg(tvals + pos);
                        next_val = (int64_t)uv;
                        next_ct  = ConstEval::ce_int_lit_ct(uv, cur.ts->d_flags ? __ldg(cur.ts->d_flags + pos) : 0u);
                        pos++;
                    } else if (vk0 == TK_MINUS && vk1 == TK_INT && pos + 2 < end &&
                               (__ldg(kinds + pos + 2) == TK_COMMA || __ldg(kinds + pos + 2) == TK_RBRACE)) {
                        next_val = -(int64_t)__ldg(tvals + pos + 1);
                        next_ct  = 2;
                        pos += 2;
                    } else {
                        cur.pos = pos;
                        ConstEval eev{cur, env, depth + 1};
                        next_val = eev.eval_cond();
                        next_ct  = eev.last_ct;
                        pos = cur.pos;
                        // Defensive recovery: skip any unconsumed tokens up to top-level ',' or '}'
                        int pd = 0, bd = 0, br = 0;
                        while (pos < end) {
                            uint8_t ek = __ldg(kinds + pos);
                            if (pd == 0 && bd == 0 && br == 0 && (ek == TK_COMMA || ek == TK_RBRACE)) break;
                            if (ek == TK_LPAREN) pd++;
                            else if (ek == TK_RPAREN) { if (pd > 0) pd--; }
                            else if (ek == TK_LBRACK) br++;
                            else if (ek == TK_RBRACK) { if (br > 0) br--; }
                            else if (ek == TK_LBRACE) bd++;
                            else if (ek == TK_RBRACE) { if (bd > 0) bd--; else break; }
                            pos++;
                        }
                    }
                }
                if (has_fixed_base && env.diags) {
                    bool out_of_range = false;
                    bool is_u64_val = (next_ct == 3u);
                    if (fixed_is_bool) {
                        out_of_range = (is_u64_val && (uint64_t)next_val > 1ULL) || (!is_u64_val && (next_val < 0 || next_val > 1));
                    } else if (fixed_unsigned) {
                        if (!is_u64_val && next_val < 0) {
                            out_of_range = true;
                        } else {
                            uint64_t uv = (uint64_t)next_val;
                            if (fixed_size == 1u && uv > 0xFFULL) out_of_range = true;
                            else if (fixed_size == 2u && uv > 0xFFFFULL) out_of_range = true;
                            else if (fixed_size == 4u && uv > 0xFFFFFFFFULL) out_of_range = true;
                        }
                    } else {
                        if (is_u64_val) {
                            uint64_t uv = (uint64_t)next_val;
                            if (fixed_size == 1u && uv > 127ULL) out_of_range = true;
                            else if (fixed_size == 2u && uv > 32767ULL) out_of_range = true;
                            else if (fixed_size == 4u && uv > 2147483647ULL) out_of_range = true;
                            else if (fixed_size == 8u && uv > 0x7FFFFFFFFFFFFFFFULL) out_of_range = true;
                        } else {
                            if (fixed_size == 1u && (next_val < -128LL || next_val > 127LL)) out_of_range = true;
                            else if (fixed_size == 2u && (next_val < -32768LL || next_val > 32767LL)) out_of_range = true;
                            else if (fixed_size == 4u && (next_val < -2147483648LL || next_val > 2147483647LL)) out_of_range = true;
                        }
                    }
                    if (out_of_range) {
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, off, len,
                                           "enumerator value for '", cur.src + off, len, "' is outside the range of underlying type");
                    }
                }
                if (next_val < 0 && next_ct != 3u) { has_neg = true; if (next_val < min_val) min_val = next_val; }
                else if ((uint64_t)next_val > max_pos) max_pos = (uint64_t)next_val;
                if (env.single_threaded && env.diags) {
                    int32_t ex = tu_find_sym(env, cur.src, env.sym_hash, h, cur.src + off, len);
                    if (ex >= 0) {
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, off, len,
                                           "redeclaration of enumerator '", cur.src + off, len, "'");
                    }
                }
                SymRec es{};
                es.name_hash = h; es.name_off = off; es.name_len = len;
                es.type_id = has_fixed_base ? enum_tid : TID_I32;
                es.body_start = enum_tid;
                es.kind = SYM_ENUMVAL; es.val = next_val; es.is_defined = 1;
                tu_add_sym(env, env.sym_hash, es);
                next_val++;
            }
            if (pos < end && __ldg(kinds + pos) == TK_COMMA) {
                pos++;
            } else {
                if (pos == before) pos++;
                break;
            }
        }
        if (pos < end && __ldg(kinds + pos) == TK_RBRACE) pos++;
        if (pos < end) {
            uint8_t ak = __ldg(kinds + pos);
            if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr_at(kinds, pos, end)) {
                cur.pos = pos; skip_all_attrs(cur, env, df, da); pos = cur.pos;
            }
        }
        if (!has_fixed_base) {
            bool is_packed = (df & SF_PACKED) != 0;
            bool need_64 = (max_pos > 0xFFFFFFFFULL) || (min_val < -2147483648LL);
            if (enum_tid < TID_FIRST_CUSTOM) {
                TypeRec tr{};
                tr.kind = TY_ENUM; tr.is_complete = 1; tr.size = 4; tr.align = 4;
                enum_tid = tu_alloc_type(env, tr);
            }
            if (enum_tid >= TID_FIRST_CUSTOM) {
                TypeRec& et = env.types[enum_tid];
                if (is_packed) {
                    if (!has_neg) {
                        et.is_unsigned = 1;
                        if (max_pos <= 0xFFULL) { et.size = 1; et.align = 1; }
                        else if (max_pos <= 0xFFFFULL) { et.size = 2; et.align = 2; }
                        else if (max_pos <= 0xFFFFFFFFULL) { et.size = 4; et.align = 4; }
                        else { et.size = 8; et.align = 8; }
                    } else {
                        et.is_unsigned = 0;
                        if (min_val >= -128 && max_pos <= 127) { et.size = 1; et.align = 1; }
                        else if (min_val >= -32768 && max_pos <= 32767) { et.size = 2; et.align = 2; }
                        else if (min_val >= -2147483648LL && max_pos <= 2147483647ULL) { et.size = 4; et.align = 4; }
                        else { et.size = 8; et.align = 8; }
                    }
                } else {
                    if (need_64) { et.size = 8; et.align = 8; }
                    et.is_unsigned = !has_neg ? 1 : 0;
                }
                if (da > et.align) et.align = da;
            }
        } else if (enum_tid >= TID_FIRST_CUSTOM && da > env.types[enum_tid].align) {
            env.types[enum_tid].align = da;
        }
    }
    cur.pos = pos;
    return enum_tid;
}

// Consume preserved `#pragma pack(...)` or `#pragma GCC visibility push(...)|pop` directive (returns true if consumed)
__device__ inline bool try_parse_pragma_pack(TokCursor& cur, TuEnv& env) {
    if (cur.kind() != TK_HASH || cur.kind(1) != TK_IDENT || cur.tok_len(1) != 6 ||
        cur.tok_val(1) != fnv1a_cstr("pragma")) return false;
    cur.pos += 2;
    if (cur.kind() == TK_IDENT && cur.tok_len() == 4 && cur.tok_val() == fnv1a_cstr("pack")) {
        cur.pos++;
        if (cur.match(TK_LPAREN)) {
            if (cur.kind() == TK_RPAREN) {
                env.pack_align = 0;
            } else if (cur.kind() == TK_INT) {
                env.pack_align = (uint8_t)cur.tok_val();
                cur.pos++;
            } else if (cur.kind() == TK_IDENT) {
                if (cur.tok_len() == 4 && cur.tok_val() == fnv1a_cstr("push")) {
                    cur.pos++;
                    if (env.pack_sp < 8) env.pack_stk[env.pack_sp++] = env.pack_align;
                    if (cur.match(TK_COMMA) && cur.kind() == TK_INT) {
                        env.pack_align = (uint8_t)cur.tok_val();
                        cur.pos++;
                    }
                } else if (cur.tok_len() == 3 && cur.tok_val() == fnv1a_cstr("pop")) {
                    cur.pos++;
                    env.pack_align = (env.pack_sp > 0) ? env.pack_stk[--env.pack_sp] : 0;
                    if (cur.match(TK_COMMA) && cur.kind() == TK_INT) {
                        env.pack_align = (uint8_t)cur.tok_val();
                        cur.pos++;
                    }
                }
            }
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) cur.pos++;
            cur.match(TK_RPAREN);
        }
    } else if (cur.kind() == TK_IDENT && cur.tok_len() == 3 && cur.tok_val() == fnv1a_cstr("GCC") &&
               cur.kind(1) == TK_IDENT && cur.tok_val(1) == decl_attr_hash::H_VISIBILITY) {
        cur.pos += 2;
        if (cur.kind() == TK_IDENT && cur.tok_len() == 4 && cur.tok_val() == fnv1a_cstr("push")) {
            cur.pos++;
            if (cur.match(TK_LPAREN)) {
                uint8_t v = 0u;
                bool ok_v = false;
                if (cur.kind() == TK_IDENT) {
                    uint64_t vh = cur.tok_val();
                    if (vh == fnv1a_cstr("default"))        { v = 0u; ok_v = true; }
                    else if (vh == fnv1a_cstr("internal"))  { v = 1u; ok_v = true; }
                    else if (vh == fnv1a_cstr("hidden"))    { v = 2u; ok_v = true; }
                    else if (vh == fnv1a_cstr("protected")) { v = 3u; ok_v = true; }
                    cur.pos++;
                } else if (cur.kind() == TK_STR) {
                    ok_v = parse_vis_str_dev(cur.tok_str(), cur.tok_len(), v);
                    cur.pos++;
                }
                if (ok_v && env.vis_sp < 8u) env.vis_stk[env.vis_sp++] = v;
                while (cur.pos < cur.end && cur.kind() != TK_RPAREN) cur.pos++;
                cur.match(TK_RPAREN);
            }
        } else if (cur.kind() == TK_IDENT && cur.tok_len() == 3 && cur.tok_val() == fnv1a_cstr("pop")) {
            cur.pos++;
            if (env.vis_sp > 0u) env.vis_sp--;
        }
    }
    return true;
}

// Shared SysV AMD64 struct/union byte & bitfield layout helper (used by Phase 3A, on-demand, AND Phase 3B-Layout!)
__device__ inline bool layout_struct_fields_dev(
    TuEnv& env, uint32_t tid, bool is_union, bool packed, uint16_t salign, bool force_complete,
    uint8_t pack_align = 0, const DeferredStructDef* d_def_structs = nullptr, uint8_t pass_tag = 0)
{
    TypeRec& st = env.types[tid];
    uint32_t fstart = st.members_start;
    uint32_t nf     = st.members_count;

    // Helper: in parallel Phase 3B-Layout (d_def_structs != nullptr, pass_tag >= 2), a deferred dependency
    // is ONLY considered ready if it completed in an EARLIER pass (1 <= done < pass_tag)!
    // Pass 0 (pass_tag == 2) starts with fresh L1D caches -> ZERO ld.global.cg needed!
    // Passes 1..31 (pass_tag >= 3) use ld.global.cg ONLY on mutable struct/union/array TypeRecs & done flags!
    const bool coop_cg = (d_def_structs != nullptr && pass_tag >= 3u);
    auto dep_ready = [&](const TypeRec& tr) -> bool {
        if (tr.kind != TY_STRUCT && tr.kind != TY_UNION) return true;
        if (d_def_structs && pass_tag >= 2u) {
            uint32_t b = coop_cg ? dev_ld_cg_u32(&tr.base) : tr.base;
            if (b == 0u) return true;
            uint8_t dd = coop_cg ? dev_ld_cg_u8(&d_def_structs[b - 1u].done) : d_def_structs[b - 1u].done;
            return (dd >= 1u && dd < pass_tag);
        }
        return tr.is_complete || tr.base == 0u;
    };

    // Pass A: Verify ALL field dependencies are ready BEFORE mutating any array sizes or field offsets!
    if (!force_complete) {
        for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
            uint32_t ftid = env.fields[fstart + i].type_id;
            if (ftid < TID_FIRST_CUSTOM || ftid >= env.max_types) continue;
            const TypeRec& ft = env.types[ftid];
            if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                if (!dep_ready(ft)) return false;
            } else if (ft.kind == TY_ARRAY) {
                uint32_t cur_t = ftid;
                int cn = 0;
                while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
                    cur_t = env.types[cur_t].base;
                    cn++;
                }
                if (cur_t >= TID_FIRST_CUSTOM && cur_t < env.max_types && !dep_ready(env.types[cur_t])) return false;
            }
        }
    }

    // Pass B: Refresh array sizes & alignments bottom-up now that all element types are guaranteed complete!
    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        uint32_t ftid = env.fields[fstart + i].type_id;
        if (ftid < TID_FIRST_CUSTOM || ftid >= env.max_types || env.types[ftid].kind != TY_ARRAY) continue;
        uint32_t chain[8];
        int cn = 0;
        uint32_t cur_t = ftid;
        while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
            chain[cn++] = cur_t;
            cur_t = env.types[cur_t].base;
        }
        if (cur_t < env.max_types) {
            bool mut_elem = coop_cg && cur_t >= TID_FIRST_CUSTOM &&
                            (env.types[cur_t].kind == TY_STRUCT || env.types[cur_t].kind == TY_UNION);
            uint32_t bsz = mut_elem ? dev_ld_cg_u32(&env.types[cur_t].size) : env.types[cur_t].size;
            uint16_t bal = mut_elem ? dev_ld_cg_u16(&env.types[cur_t].align) : env.types[cur_t].align;
            for (int c = cn - 1; c >= 0; c--) {
                TypeRec& at = env.types[chain[c]];
                at.align = bal ? bal : 1;
                if (at.is_complete) {
                    bsz = bsz * at.array_len;
                    at.size = bsz;
                } else {
                    bsz = 0u;
                }
                bal = at.align;
            }
        }
    }

    if (env.diags && nf > 0u && fstart < env.max_fields) {
        uint32_t actual_nf = (fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart);
        check_struct_fields_diag_dev(env, env.wave_src, env.fields + fstart, actual_nf, is_union, true);
    }

    uint32_t cur_off = 0;
    uint32_t cur_bit = 0;
    uint32_t max_align = (salign > 0) ? salign : 1;
    uint32_t max_size = 0;
    bool any_packed_bf = false;

    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        FieldRec& f = env.fields[fstart + i];
        uint32_t ftid = f.type_id;
        const TypeRec& ft = env.types[ftid];
        uint32_t field_align_ov = f.offset;
        bool field_packed  = packed || ((f.pad & 1) != 0);
        bool field_alignas = ((f.pad & 2) != 0);
        f.pad = 0;
        bool mut_ft = coop_cg && ftid >= TID_FIRST_CUSTOM &&
                      (ft.kind == TY_STRUCT || ft.kind == TY_UNION || ft.kind == TY_ARRAY);
        uint32_t ft_al_raw = mut_ft ? (uint32_t)dev_ld_cg_u16(&ft.align) : (uint32_t)ft.align;
        uint32_t nat_align = ft_al_raw ? ft_al_raw : 1u;
        if (field_alignas && field_align_ov > 0u && field_align_ov < nat_align && env.diags) {
            if (!f.is_anon && f.name_len > 0u) {
                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, f.name_off, f.name_len,
                                   "'_Alignas' specifiers cannot reduce alignment of '",
                                   tu_str_ptr(env, env.wave_src, f.name_off), f.name_len, "'");
            } else {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, f.name_off, f.name_len,
                             "'_Alignas' specifiers cannot reduce alignment");
            }
        }
        uint32_t fal = field_packed ? 1 : nat_align;
        if (field_align_ov > fal) fal = field_align_ov;
        if (pack_align > 0 && fal > pack_align) fal = pack_align;
        uint32_t fsz = mut_ft ? dev_ld_cg_u32(&ft.size) : ft.size;
        if (!field_is_unnamed_bitfield(env, f) && fal > max_align) max_align = fal;

        if (is_union) {
            f.offset = 0;
            f.bit_offset = 0;
            if (f.bit_width == 255) f.bit_width = 0;
            if (fsz > max_size) max_size = fsz;
        } else {
            if (f.bit_width != 0) {
                uint32_t unit_bits = (fsz > 0 ? fsz : 4) * 8;
                if (f.bit_width == 255) {
                    // Zero-width bitfield `: 0` aligns to the natural type alignment (even under packed / #pragma pack, matching GCC!)
                    if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                    uint32_t zal = (field_align_ov > nat_align) ? field_align_ov : nat_align;
                    cur_off = (cur_off + zal - 1) & ~(zal - 1);
                    f.offset = cur_off; f.bit_offset = 0; f.bit_width = 0;
                } else {
                    uint32_t bw = f.bit_width;
                    uint32_t total_bit = cur_off * 8 + cur_bit;
                    bool bf_packed = field_packed || (pack_align > 0);
                    if (!bf_packed) {
                        uint32_t unit_start_bit = (total_bit / unit_bits) * unit_bits;
                        if (total_bit + bw > unit_start_bit + unit_bits) {
                            total_bit = unit_start_bit + unit_bits;
                        }
                        uint32_t base_byte = (total_bit / unit_bits) * (unit_bits / 8);
                        f.offset = base_byte;
                        f.bit_offset = (uint8_t)(total_bit - base_byte * 8);
                    } else {
                        // Packed / #pragma pack(N): bitfields pack bit-contiguously without unit-boundary padding!
                        f.offset = total_bit / 8;
                        f.bit_offset = (uint8_t)(total_bit % 8);
                        any_packed_bf = true;
                    }
                    total_bit += bw;
                    cur_off = total_bit / 8;
                    cur_bit = total_bit % 8;
                }
            } else {
                if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                cur_off = (cur_off + fal - 1) & ~(fal - 1);
                f.offset = cur_off;
                f.bit_offset = 0;
                cur_off += fsz;
            }
        }
    }

    if (!is_union) {
        if (cur_bit > 0) cur_off += (cur_bit + 7) / 8;
        max_size = (cur_off + max_align - 1) & ~(max_align - 1);
    } else {
        max_size = (max_size + max_align - 1) & ~(max_align - 1);
    }

    // Post-sizing storage window adjustment for packed bitfields:
    // 1) If a bitfield spans more bytes than its declared type (e.g. 27-bit int at bit 7 -> 5 bytes),
    //    widen its storage unit using a TY_ENUM carrier so codegen loads/stores the full bit range
    //    while preserving exact C99 32-bit integer promotion semantics!
    // 2) Clamp f.offset so [f.offset, f.offset + w_sz) stays strictly within [0, max_size) whenever possible.
    if (any_packed_bf && !is_union) {
        uint32_t wide_enum_s8 = UINT32_MAX, wide_enum_u8 = UINT32_MAX;
        for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
            FieldRec& f = env.fields[fstart + i];
            if (f.bit_width == 0) continue;
            const TypeRec ft = env.types[f.type_id];
            uint32_t fsz = ft.size ? ft.size : 4;
            uint32_t total_bit = f.offset * 8u + f.bit_offset;
            uint32_t bw = f.bit_width;
            uint32_t last_byte = (total_bit + bw - 1u) / 8u;
            uint32_t need_bytes = last_byte - f.offset + 1u;

            if (need_bytes > fsz) {
                if (need_bytes <= 2u) {
                    f.type_id = ft.is_unsigned ? TID_U16 : TID_I16;
                } else if (need_bytes <= 4u) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 4; etr.align = ft.align ? ft.align : 1;
                    f.type_id = tu_alloc_type(env, etr);
                } else if (need_bytes <= 8u) {
                    uint32_t& slot = ft.is_unsigned ? wide_enum_u8 : wide_enum_s8;
                    if (slot == UINT32_MAX) {
                        TypeRec etr{};
                        etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                        etr.size = 8; etr.align = ft.align ? ft.align : 1;
                        slot = tu_alloc_type(env, etr);
                    }
                    f.type_id = slot;
                }
            }

            uint32_t w_sz = env.types[f.type_id].size ? env.types[f.type_id].size : 4u;
            if (f.offset + w_sz > max_size) {
                if (max_size >= w_sz) {
                    uint32_t clamped = max_size - w_sz;
                    if (total_bit >= clamped * 8u && (total_bit - clamped * 8u) + bw <= w_sz * 8u) {
                        f.offset = clamped;
                        f.bit_offset = (uint8_t)(total_bit - clamped * 8u);
                    }
                } else if (need_bytes <= 1u && w_sz > 1u && ft.kind != TY_BOOL) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 1; etr.align = 1;
                    f.type_id = tu_alloc_type(env, etr);
                } else if (need_bytes <= 2u && w_sz > 2u && max_size >= 2u) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 2; etr.align = 1;
                    f.type_id = tu_alloc_type(env, etr);
                    if (f.offset + 2u > max_size) {
                        uint32_t clamped = max_size - 2u;
                        if (total_bit >= clamped * 8u && (total_bit - clamped * 8u) + bw <= 16u) {
                            f.offset = clamped;
                            f.bit_offset = (uint8_t)(total_bit - clamped * 8u);
                        }
                    }
                }
            }
        }
    }

    st.kind        = is_union ? TY_UNION : TY_STRUCT;
    st.is_packed   = packed ? 1 : 0;
    st.align       = (uint16_t)max_align;
    st.size        = max_size;
    if (!d_def_structs) st.base = 0;
    st.is_complete = 1;
    return true;
}

// Parse fields of a deferred struct/union body `{ ... }` into env.fields[] (does NOT compute byte layout yet!)
// Exact C99-promotion zero-recursion integer constant expression evaluator for `[s, e)`:
// Uses ConstEval::ce_int_lit_ct / ce_enum_ct / ce_apply_unary / ce_apply_binary for 100% bit-exact parity!
// Handles INT, CHAR, SYM_ENUMVAL, (), unary + - ~ !, binary * / % + - << >> & ^ | (returns false on anything else).
__device__ inline bool try_eval_simple_int_expr_dev(
    const TokenStreamSoA& ts, const TuEnv& env, uint32_t s, uint32_t e, int64_t& out_val)
{
    if (s >= e || e - s > 64u) return false;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;

    // Fast path for single token `INT` / `ENUMVAL` or unary `-`/`+`/`~` `INT`
    uint8_t k0 = __ldg(kinds + s);
    if (s + 1u == e) {
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(tvals + s); return true; }
        if (k0 == TK_TRUE)  { out_val = 1; return true; }
        if (k0 == TK_FALSE) { out_val = 0; return true; }
        if (k0 == TK_IDENT) {
            int32_t sid = tu_find_sym_ro(env, src, env.sym_hash, __ldg(tvals + s),
                                         src + __ldg(ts.d_off + s), __ldg(ts.d_len + s));
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) { out_val = env.syms[sid].val; return true; }
        }
        return false;
    }
    if (s + 2u == e && (k0 == TK_MINUS || k0 == TK_PLUS || k0 == TK_TILDE)) {
        uint8_t k1 = __ldg(kinds + s + 1u);
        if (k1 == TK_INT || k1 == TK_CHAR) {
            uint64_t uv = __ldg(tvals + s + 1u);
            int64_t v = (int64_t)uv;
            uint8_t ct = (k1 == TK_INT) ? ConstEval::ce_int_lit_ct(uv, ts.d_flags ? __ldg(ts.d_flags + s + 1u) : 0u) : 0u;
            if (k0 == TK_MINUS) ConstEval::ce_apply_unary(31, v, ct);
            else if (k0 == TK_TILDE) ConstEval::ce_apply_unary(32, v, ct);
            out_val = v;
            return true;
        }
    }

    int64_t vstk[16] = {};
    uint8_t cstk[16] = {};
    uint8_t ostk[16] = {}; // op token kind; unary ops encoded with 0x80 bit!
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto prec_of = [](uint8_t op) -> int {
        if (op & 0x80u) return 7; // unary
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 6;
            case TK_PLUS: case TK_MINUS:                  return 5;
            case TK_SHL:  case TK_SHR:                    return 4;
            case TK_AMP:                                  return 3;
            case TK_CARET:                                return 2;
            case TK_PIPE:                                 return 1;
            default:                                      return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ostk[--osp];
        if (op & 0x80u) {
            if (vsp < 1) return false;
            uint8_t uop = op & 0x7Fu;
            uint8_t co = (uop == TK_MINUS) ? 31 : ((uop == TK_TILDE) ? 32 : ((uop == TK_BANG) ? 33 : 30));
            ConstEval::ce_apply_unary(co, vstk[vsp - 1], cstk[vsp - 1]);
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vstk[--vsp];
        uint8_t bct = cstk[vsp];
        uint8_t bo = 0;
        switch (op) {
            case TK_STAR:    bo = 2; break;
            case TK_SLASH:   if (b == 0) return false; bo = 3; break;
            case TK_PERCENT: if (b == 0) return false; bo = 4; break;
            case TK_PLUS:    bo = 5; break;
            case TK_MINUS:   bo = 6; break;
            case TK_SHL:     if (b < 0 || b >= 64) return false; bo = 7; break;
            case TK_SHR:     if (b < 0 || b >= 64) return false; bo = 8; break;
            case TK_AMP:     bo = 15; break;
            case TK_CARET:   bo = 16; break;
            case TK_PIPE:    bo = 17; break;
            default: return false;
        }
        ConstEval::ce_apply_binary(bo, vstk[vsp - 1], cstk[vsp - 1], b, bct);
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(kinds + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 16) return false;
                uint64_t uv = __ldg(tvals + p);
                vstk[vsp] = (int64_t)uv;
                cstk[vsp] = (k == TK_INT) ? ConstEval::ce_int_lit_ct(uv, ts.d_flags ? __ldg(ts.d_flags + p) : 0u) : 0u;
                vsp++;
                expect_val = false;
            } else if (k == TK_TRUE || k == TK_FALSE) {
                if (vsp >= 16) return false;
                vstk[vsp] = (k == TK_TRUE) ? 1 : 0;
                cstk[vsp] = 0u;
                vsp++;
                expect_val = false;
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(env, src, env.sym_hash, __ldg(tvals + p),
                                             src + __ldg(ts.d_off + p), __ldg(ts.d_len + p));
                if (sid < 0 || env.syms[sid].kind != SYM_ENUMVAL || vsp >= 16) return false;
                int64_t ev = env.syms[sid].val;
                vstk[vsp] = ev;
                cstk[vsp] = ConstEval::ce_enum_ct(ev);
                vsp++;
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 16) return false;
                ostk[osp++] = TK_LPAREN;
            } else if (k == TK_MINUS || k == TK_PLUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 16) return false;
                ostk[osp++] = (uint8_t)(k | 0x80u);
            } else {
                return false;
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ostk[osp - 1] != TK_LPAREN) {
                    if (!apply_top()) return false;
                }
                if (osp == 0) return false;
                osp--; // pop '('
            } else {
                int pr = prec_of(k);
                if (pr == 0) return false;
                while (osp > 0 && ostk[osp - 1] != TK_LPAREN && prec_of(ostk[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 16) return false;
                ostk[osp++] = k;
                expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if (ostk[osp - 1] == TK_LPAREN) return false;
        if (!apply_top()) return false;
    }
    if (vsp != 1) return false;
    out_val = vstk[0];
    return true;
}

// Out-of-line zero-recursion function-pointer struct field / typedef parser:
// Matches `(* [const|volatile|restrict] IDENT [ '[' expr ']' ]) ( [void | simple_params [, ...]] )`
// starting at `p` (`kinds[p] == TK_LPAREN`). Kept __noinline__ so `FuncParamRec fp[8]` NEVER inflates caller stack!
static __device__ __noinline__ bool try_parse_fast_fnptr_field_dev(
    const TokenStreamSoA& ts, TuEnv& env, uint32_t ret_tid,
    uint32_t& io_p, uint32_t end_p, bool ro_tags,
    uint32_t& out_ftid, uint32_t& out_nt)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p = io_p;
    if (p + 5u >= end_p || __ldg(kinds + p) != TK_LPAREN || __ldg(kinds + p + 1u) != TK_STAR) return false;
    p += 2u;
    while (p < end_p) {
        uint8_t qk = __ldg(kinds + p);
        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
        else break;
    }
    if (p >= end_p || __ldg(kinds + p) != TK_IDENT) return false;
    uint32_t nt = p++;
    uint32_t arr_dims[2];
    uint32_t ndims = 0u;
    while (p < end_p && __ldg(kinds + p) == TK_LBRACK) {
        if (ndims >= 2u) return false;
        uint32_t lb = p + 1u, rb = lb;
        int brd = 1;
        while (rb < end_p && brd > 0) {
            uint8_t bk = __ldg(kinds + rb);
            if (bk == TK_LBRACK) brd++;
            else if (bk == TK_RBRACK) brd--;
            if (brd > 0) rb++;
        }
        if (brd != 0 || rb <= lb) return false;
        int64_t av = 0;
        if (!try_eval_simple_int_expr_dev(ts, env, lb, rb, av) || av < 0 || av > 10000000LL) return false;
        if (av == 0 && tu_is_pedantic_err(env)) return false;
        arr_dims[ndims++] = (uint32_t)av;
        p = rb + 1u;
    }
    if (p + 2u >= end_p || __ldg(kinds + p) != TK_RPAREN || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
    p += 2u; // consume ')' '('

    FuncParamRec fp[8];
    uint32_t np = 0u;
    bool variadic = false;
    if (p < end_p && __ldg(kinds + p) == TK_RPAREN) {
        p++;
    } else if (p + 1u < end_p && __ldg(kinds + p) == TK_VOID && __ldg(kinds + p + 1u) == TK_RPAREN) {
        p += 2u;
    } else {
        while (p < end_p && __ldg(kinds + p) != TK_RPAREN) {
            if (__ldg(kinds + p) == TK_ELLIPSIS) {
                variadic = true; p++;
                if (p < end_p && __ldg(kinds + p) == TK_RPAREN) { p++; break; }
                return false;
            }
            if (np >= 8u) return false;
            uint32_t p_start = p;
            uint8_t p_td_cm = 0u;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER || pk == TK_EXTENSION) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_IDENT) {
                    uint8_t k2 = (p + 2u < end_p) ? __ldg(kinds + p + 2u) : TK_EOF;
                    if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || (pk == TK_ENUM && k2 == TK_COLON) || ctid != UINT32_MAX) return false;
                    uint64_t th = __ldg(tvals + p + 1u);
                    uint32_t to = __ldg(ts.d_off + p + 1u);
                    uint32_t tl = __ldg(ts.d_len + p + 1u);
                    uint32_t ttid = 0;
                    if (!tu_lookup_tag_tid(env, src, th, src + to, tl, ttid)) {
                        if (ro_tags) return false;
                        uint8_t tk_k = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                        ttid = tu_get_or_add_tag_tid(env, src, th, to, tl, tk_k);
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
                        if (tu_lookup_typedef_tid_cm(env, src, ih, src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid, p_td_cm)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_COMMA || pk == TK_RPAREN || pk == TK_LPAREN) break;
                return false;
            }
            if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
            uint32_t ptid = (ctid != UINT32_MAX) ? ctid :
                            hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                            hd ? (lc > 0 ? TID_F80 : TID_F64) :
                            hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                            hs ? (hu ? TID_U16 : TID_I16) :
                            (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                            hu ? TID_U32 : TID_I32;
            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                ptid = tu_make_ptr(env, ptid);
                p++;
                while (p < end_p) {
                    uint8_t qk = __ldg(kinds + p);
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t pnt = UINT32_MAX;
            if (p < end_p && __ldg(kinds + p) == TK_LPAREN && p + 2u < end_p && __ldg(kinds + p + 1u) == TK_STAR) {
                // Function-pointer parameter e.g. `void (*xFree)(void*)` -> decays to pointer (`TID_VOIDPTR`)!
                p += 2u;
                while (p < end_p && (__ldg(kinds + p) == TK_CONST || __ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_RESTRICT)) p++;
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) pnt = p++;
                if (p + 2u >= end_p || __ldg(kinds + p) != TK_RPAREN || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
                p += 2u;
                int fpd = 1;
                while (p < end_p && fpd > 0) {
                    uint8_t fk = __ldg(kinds + p);
                    if (fk == TK_LPAREN) fpd++; else if (fk == TK_RPAREN) fpd--;
                    p++;
                }
                if (fpd != 0) return false;
                ptid = TID_VOIDPTR;
            } else {
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) pnt = p++;
                if (p < end_p && __ldg(kinds + p) == TK_LBRACK) {
                    // Param array decay: `T x[]` or `T x[N]` -> `T *`
                    int brd = 1; p++;
                    while (p < end_p && brd > 0) {
                        uint8_t bk = __ldg(kinds + p);
                        if (bk == TK_LBRACK) brd++;
                        else if (bk == TK_RBRACK) brd--;
                        p++;
                    }
                    if (brd != 0) return false;
                    ptid = tu_make_ptr(env, ptid);
                }
            }
            uint8_t ek = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            if (ek != TK_COMMA && ek != TK_RPAREN) return false;
            uint8_t ptk = env.types[ptid].kind;
            uint8_t pcm = compute_decl_const_mask(kinds, p_start, (pnt != UINT32_MAX) ? pnt : p, p_td_cm);
            if (ptk == TY_ARRAY) { ptid = tu_make_ptr(env, env.types[ptid].base); pcm = (uint8_t)((pcm << 1) & 0x3Fu); }
            else if (ptk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
            else if (ptk == TY_VA_LIST) ptid = TID_VOIDPTR;
            FuncParamRec pr{};
            pr.type_id    = ptid;
            pr.const_mask = pcm;
            if (pnt != UINT32_MAX) {
                pr.name_hash = __ldg(tvals + pnt);
                pr.name_off  = __ldg(ts.d_off + pnt);
                pr.name_len  = __ldg(ts.d_len + pnt);
            }
            fp[np++] = pr;
            if (ek == TK_COMMA) { p++; continue; }
            p++; // consume ')'
            break;
        }
    }

    uint32_t pstart = 0u;
    if (np > 0u) {
        pstart = env.single_threaded ? (env.num_params += np, env.num_params - np)
                                     : atomicAdd(&env.num_params, np);
        for (uint32_t k = 0u; k < np; k++) {
            if (pstart + k < env.max_params) env.params[pstart + k] = fp[k];
        }
    }
    uint32_t stored_np = (np > 0u && pstart < env.max_params)
        ? ((pstart + np <= env.max_params) ? np : (env.max_params - pstart)) : 0u;
    TypeRec ftr{};
    ftr.kind = TY_FUNC; ftr.is_complete = 1; ftr.size = 8; ftr.align = 8;
    ftr.base = ret_tid;
    ftr.members_start = (stored_np > 0u) ? pstart : 0u;
    ftr.members_count = stored_np;
    ftr.is_variadic = variadic ? 1 : 0;
    uint32_t fn_tid = tu_alloc_type(env, ftr);
    uint32_t ptr_tid = tu_make_ptr(env, fn_tid);
    for (int d = (int)ndims - 1; d >= 0; d--) {
        ptr_tid = tu_make_array(env, ptr_tid, arr_dims[d], true);
    }
    io_p = p;
    out_ftid = ptr_tid;
    out_nt = nt;
    return true;
}

static __device__ __noinline__ void parse_struct_body_fields_dev(
    const TokenStreamSoA& ts, const DeferredStructDef& def, TuEnv& env, DeclScratchHdr* ds)
{
    TokCursor cur{&ts, def.lbrace + 1u, def.rbrace + 1u, ds};
    uint32_t fmark = ds ? ds->field_sp : 0;
    uint32_t fcap_tot = ds ? (ds->field_cap ? ds->field_cap : (ds->is_hdr_only ? 0u : 2048u)) : 0u;
    uint32_t fcap  = (ds && fmark < fcap_tot) ? (fcap_tot - fmark) : 0u;
    uint32_t max_lf = (fcap < 256u) ? fcap : 256u;
    FieldRec* fbase_ptr = ds ? (ds->fbuf ? ds->fbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->field_stack)) : nullptr;
    FieldRec* lfields = fbase_ptr ? (fbase_ptr + fmark) : nullptr;
    int nf = 0;
    if (ds) ds->field_sp = fmark + max_lf;

    while (cur.pos < def.rbrace && cur.kind() != TK_RBRACE) {
        uint32_t f_before = cur.pos;
        if (cur.match(TK_SEMI)) continue;
        if (try_parse_pragma_pack(cur, env)) continue;
        if (cur.kind() == TK_STATIC_ASSERT) {
            parse_and_check_static_assert(cur, env, nullptr);
            continue;
        }
        // Inline 85% fast-path for simple struct fields!
        {
            const uint8_t* kinds = cur.kinds;
            uint32_t f_s = cur.pos;
            uint32_t p = cur.pos, end_p = def.rbrace;
            uint8_t base_td_cm = 0u;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            bool ok = true;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                    uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && k2 != TK_LBRACK && !(pk == TK_ENUM && k2 == TK_COLON) && ctid == UINT32_MAX) {
                        uint64_t th = __ldg(cur.vals + p + 1);
                        uint32_t to = __ldg(cur.offs + p + 1);
                        uint32_t tl = __ldg(cur.lens + p + 1);
                        uint32_t ttid = 0;
                        if (!tu_lookup_tag_tid(env, cur.src, th, cur.src + to, tl, ttid)) {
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
                        p += 2;
                        continue;
                    }
                    ok = false; break;
                }
                if (pk == TK_IDENT) {
                    uint64_t ih = __ldg(cur.vals + p);
                    if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) { ok = false; break; }
                    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid_cm(env, cur.src, ih, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid, base_td_cm)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_LPAREN) break;
                ok = false; break;
            }
            if (ok && (ctid != UINT32_MAX || hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc > 0)) {
                uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                                hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                hs ? (hu ? TID_U16 : TID_I16) :
                                (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                hu ? TID_U32 : TID_I32;
                uint32_t qtid = btid;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t qk = __ldg(kinds + p);
                        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint32_t nt = p++;
                    uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                    if (nk == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = qtid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, nt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + nt);
                            f.name_off   = __ldg(cur.offs + nt);
                            f.name_len   = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 1;
                        continue;
                    }
                    if (nk == TK_LBRACK && p + 3 < end_p &&
                        __ldg(kinds + p + 1) == TK_INT && __ldg(kinds + p + 2) == TK_RBRACK &&
                        __ldg(kinds + p + 3) == TK_SEMI) {
                        uint32_t alen = (uint32_t)__ldg(cur.vals + p + 1);
                        if (alen == 0u && tu_is_pedantic_err(env)) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, __ldg(cur.offs + p), __ldg(cur.lens + p),
                                         "ISO C forbids zero-size array");
                        }
                        if (env.diags && qtid < env.max_types) {
                            const TypeRec& qt = env.types[qtid];
                            if (qt.kind == TY_VOID || (!qt.is_complete && !((qt.kind == TY_STRUCT || qt.kind == TY_UNION) && qt.base > 0))) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, __ldg(cur.offs + nt), __ldg(cur.lens + nt),
                                             "array type has incomplete element type");
                            }
                        }
                        uint32_t atid = tu_make_array(env, qtid, alen, true);
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = atid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, nt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + nt);
                            f.name_off   = __ldg(cur.offs + nt);
                            f.name_len   = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 4;
                        continue;
                    }
                } else if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
                    uint32_t fp_p = p;
                    uint32_t fntid = 0, fnnt = UINT32_MAX;
                    if (try_parse_fast_fnptr_field_dev(ts, env, qtid, fp_p, end_p, false, fntid, fnnt) &&
                        fp_p < end_p && __ldg(kinds + fp_p) == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = fntid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, fnnt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + fnnt);
                            f.name_off   = __ldg(cur.offs + fnnt);
                            f.name_len   = __ldg(cur.lens + fnnt);
                            lfields[nf++] = f;
                        }
                        cur.pos = fp_p + 1u;
                        continue;
                    }
                }
            }
        }
        uint16_t ff = 0, fa = 0;
        uint32_t spec_s = cur.pos;
        uint32_t base_tid = parse_type_specifiers(cur, env, ff, fa, 2);
        uint8_t spec_cm = (uint8_t)(scan_spec_base_td_cm(ts, env, spec_s, cur.pos) | ((ff & SF_CONST) ? 1u : 0u));
        if (cur.match(TK_SEMI)) {
            if ((env.types[base_tid].kind == TY_STRUCT || env.types[base_tid].kind == TY_UNION) && (uint32_t)nf < max_lf && lfields) {
                FieldRec f{}; f.type_id = base_tid; f.is_anon = 1;
                f.const_mask = spec_cm;
                f.offset = fa; f.pad = (ff & SF_PACKED) ? 1 : 0;
                lfields[nf++] = f;
            }
            continue;
        }
        while (cur.pos < def.rbrace && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
            uint32_t d_before = cur.pos;
            uint32_t name_tok = UINT32_MAX;
            uint16_t dff = ff, dfa = fa;
            uint32_t ftid = base_tid;
            if (cur.kind() != TK_COLON) {
                ftid = parse_declarator(cur, env, base_tid, name_tok, true, 2, nullptr, &dff, &dfa);
            }
            uint8_t fcm = compute_decl_const_mask(cur.kinds, d_before, (name_tok != UINT32_MAX) ? name_tok : cur.pos, spec_cm);
            uint8_t bw = 0;
            bool is_bf = false;
            if (cur.kind() == TK_COLON) {
                uint32_t col_tok = cur.pos++;
                is_bf = true;
                int64_t w = parse_const_expr(cur, env, 2);
                uint32_t noff = (name_tok != UINT32_MAX) ? __ldg(cur.offs + name_tok) : 0u;
                uint32_t nlen = (name_tok != UINT32_MAX) ? __ldg(cur.lens + name_tok) : 0u;
                validate_bitfield_diag_dev(env, cur.src, ftid, w, noff, nlen, __ldg(cur.offs + col_tok), __ldg(cur.lens + col_tok));
                if (env.diags) {
                    uint32_t doff = (nlen > 0u) ? noff : __ldg(cur.offs + col_tok);
                    uint32_t dlen = (nlen > 0u) ? nlen : __ldg(cur.lens + col_tok);
                    if (dff & SF_ALIGNAS) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "alignment specified for bit-field");
                    }
                    if (ftid < env.max_types && env.types[ftid].is_atomic) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "bit-field has atomic type");
                    }
                }
                if (w < 0) w = 0;
                if (w > 64) w = 64;
                bw = (uint8_t)w;
            }
            uint8_t ak = cur.kind();
            if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr(cur)) {
                skip_all_attrs(cur, env, dff, dfa);
            }
            if ((uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = ftid;
                f.const_mask = fcm;
                f.bit_width = is_bf ? (bw == 0 ? 255 : bw) : 0;
                f.offset = dfa; f.pad = (uint8_t)(((dff & SF_PACKED) ? 1u : 0u) | ((dff & SF_ALIGNAS) ? 2u : 0u));
                if (name_tok != UINT32_MAX) {
                    f.name_hash = __ldg(cur.vals + name_tok);
                    f.name_off  = __ldg(cur.offs + name_tok);
                    f.name_len  = __ldg(cur.lens + name_tok);
                } else if (is_bf || env.types[ftid].kind == TY_STRUCT || env.types[ftid].kind == TY_UNION) {
                    f.is_anon = 1;
                }
                lfields[nf++] = f;
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == d_before) break;
        }
        cur.match(TK_SEMI);
        if (cur.pos == f_before) cur.pos++;
    }

    if (nf == 0 && tu_is_pedantic_err(env)) {
        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, __ldg(ts.d_off + def.lbrace), __ldg(ts.d_len + def.lbrace),
                     def.is_union ? "union has no members (empty union is a GNU extension)"
                                  : "struct has no members (empty struct is a GNU extension)");
    }

    uint32_t fstart = env.single_threaded ? (env.num_fields += (uint32_t)nf, env.num_fields - (uint32_t)nf)
                                          : atomicAdd(&env.num_fields, (uint32_t)nf);
    for (int i = 0; i < nf; i++) {
        if (fstart + (uint32_t)i < env.max_fields) env.fields[fstart + (uint32_t)i] = lfields[i];
    }
    uint32_t stored_nf = (fstart < env.max_fields) ? ((fstart + (uint32_t)nf <= env.max_fields) ? (uint32_t)nf : (env.max_fields - fstart)) : 0;
    TypeRec& st = env.types[def.tid];
    st.members_start = (stored_nf > 0) ? fstart : 0;
    st.members_count = stored_nf;
    if (ds) ds->field_sp = fmark;
}

static __device__ __noinline__ void ensure_type_complete(
    TuEnv& env, const TokenStreamSoA* ts, uint32_t tid, void* dscr, int depth)
{
    if (depth > 16 || tid >= env.max_types) return;
    TypeRec& t = env.types[tid];
    if (t.is_atomic && !t.is_complete && t.kind != TY_ARRAY &&
        t.array_len < env.max_types && t.array_len != tid) {
        uint32_t orig_tid = t.array_len;
        ensure_type_complete(env, ts, orig_tid, dscr, depth + 1);
        const TypeRec& ot = env.types[orig_tid];
        if (ot.is_complete) {
            t.size          = ot.size;
            t.align         = ot.align;
            t.members_start = ot.members_start;
            t.members_count = ot.members_count;
            t.is_complete   = 1;
            t.is_packed     = ot.is_packed;
            t.base          = 0;
            if ((t.size == 1u || t.size == 2u || t.size == 4u || t.size == 8u || t.size == 16u) && t.align < t.size) {
                t.align = (uint16_t)t.size;
            }
        }
        return;
    }
    if (t.kind == TY_ARRAY) {
        ensure_type_complete(env, ts, t.base, dscr, depth + 1);
        const TypeRec& et = env.types[t.base];
        uint16_t eal = et.align ? et.align : 1;
        if (eal > t.align) t.align = eal;
        if (t.is_complete) t.size = et.size * t.array_len;
        return;
    }
    if ((t.kind == TY_STRUCT || t.kind == TY_UNION) && !t.is_complete && t.base > 0 && dscr && ts) {
        DeclScratchHdr* ds = (DeclScratchHdr*)dscr;
        if (!ds->deferred_structs) return;
        DeferredStructDef& def = ds->deferred_structs[t.base - 1u];
        if (def.done) return;
        uint32_t target_tid = (def.tid < env.max_types) ? def.tid : tid;
        TypeRec& dt = env.types[target_tid];
        def.done = 1;
        def.parsed = 1;
        dt.base = 0;
        t.base = 0;
        parse_struct_body_fields_dev(*ts, def, env, ds);
        for (uint32_t i = 0; i < dt.members_count && dt.members_start + i < env.max_fields; i++) {
            uint32_t ftid = env.fields[dt.members_start + i].type_id;
            if (ftid < env.max_types) {
                uint8_t fk = env.types[ftid].kind;
                if (fk == TY_STRUCT || fk == TY_UNION || fk == TY_ARRAY) {
                    ensure_type_complete(env, ts, ftid, dscr, depth + 1);
                }
            }
        }
        layout_struct_fields_dev(env, target_tid, def.is_union != 0, (def.sflags & SF_PACKED) != 0, def.salign, true, def.pack_align);
    }
}

__device__ __forceinline__ bool is_builtin_sizeof_at(const uint8_t* kinds, uint32_t p, uint32_t lim) {
    if (p + 3u >= lim || __ldg(kinds + p + 1u) != TK_LPAREN) return false;
    bool has_b = false;
    uint32_t qlim = (p + 12u < lim) ? (p + 12u) : lim;
    for (uint32_t q = p + 2u; q < qlim; q++) {
        uint8_t k = __ldg(kinds + q);
        if (k == TK_RPAREN) return has_b;
        if (k == TK_VOID || k == TK_BOOL || k == TK_CHAR_KW || k == TK_SHORT || k == TK_INT_KW ||
            k == TK_LONG || k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_INT128 || k == TK_SIGNED || k == TK_UNSIGNED) {
            has_b = true; continue;
        }
        if (k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT || k == TK_STAR) continue;
        return false;
    }
    return false;
}

static __device__ __noinline__ uint32_t parse_struct_or_union(
    TokCursor& cur, TuEnv& env, bool is_union, uint16_t outer_flags, int depth,
    const LocalTypedefTable* ltabs = nullptr) {
    cur.pos++; // consume 'struct' or 'union'
    uint16_t sflags = outer_flags, salign = 0;
    DeclAttrInfo sattr{};
    {
        uint8_t ak = cur.kind();
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr(cur)) {
            skip_all_attrs(cur, env, sflags, salign, nullptr, nullptr, &sattr);
        }
    }

    uint32_t pch_tag = (cur.src == env.pch_src && env.pch_src != env.wave_src) ? 0x40000000u : 0u;
    uint32_t tid = 0;
    if (cur.kind() == TK_IDENT) {
        uint64_t h = cur.tok_val();
        uint32_t off = cur.tok_off(), len = cur.tok_len();
        cur.pos++;
        tid = tu_get_or_add_tag_tid(env, cur.src, h, off, len, is_union ? TY_UNION : TY_STRUCT);
    } else {
        TypeRec tr{};
        tr.kind = is_union ? TY_UNION : TY_STRUCT;
        tr.is_complete = 0; tr.align = 1; tr.size = 0;
        tid = tu_alloc_type(env, tr);
    }

    if (cur.kind() != TK_LBRACE) return tid;

    // Defer top-level struct/union definitions (including anonymous nested structs/unions & builtin sizeof!) to parallel Phase 3B-Struct!
    DeclScratchHdr* ds = (DeclScratchHdr*)cur.dscr;
    if (depth <= 1 && !sattr.is_transparent_union && env.single_threaded && ds && ds->deferred_structs && ds->deferred_struct_cnt &&
        !env.types[tid].is_complete && env.types[tid].base == 0) {
        uint32_t lb = cur.pos;
        uint32_t rb = (cur.ts->d_match && cur.ts->d_match[lb] != UINT32_MAX && cur.ts->d_match[lb] < cur.end)
                      ? cur.ts->d_match[lb] : UINT32_MAX;
        if (rb != UINT32_MAX && rb > lb + 4u && rb - lb <= 16384u) {
            bool defer_ok = true;
            const uint8_t* kinds = cur.kinds;
            for (uint32_t p = lb + 1u; p < rb; p++) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_BUILTIN_OFFSETOF || k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL ||
                    k == TK_HASH || k == TK_STATIC_ASSERT || k == TK_ATOMIC || k == TK_ALIGNAS) {
                    defer_ok = false; break;
                }
                if (k == TK_ENUM) {
                    uint8_t k1 = (p + 1u < rb) ? __ldg(kinds + p + 1u) : TK_EOF;
                    uint8_t k2 = (p + 2u < rb) ? __ldg(kinds + p + 2u) : TK_EOF;
                    if (!(k1 == TK_IDENT && (k2 == TK_IDENT || k2 == TK_STAR || k2 == TK_CONST || k2 == TK_VOLATILE))) {
                        defer_ok = false; break;
                    }
                }
                if ((k == TK_SIZEOF || k == TK_ALIGNOF) && !is_builtin_sizeof_at(kinds, p, rb)) {
                    defer_ok = false; break;
                }
                if ((k == TK_STRUCT || k == TK_UNION) && p + 2u < rb &&
                    __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_LBRACE) {
                    defer_ok = false; break; // named inner struct defines a file-scope tag
                }
            }
            if (defer_ok) {
                uint32_t ds_idx = atomicAdd(ds->deferred_struct_cnt, 1u);
                if (ds_idx < ds->max_deferred_structs) {
                    cur.pos = rb + 1u;
                    uint8_t ak = cur.kind();
                    if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr(cur)) {
                        skip_all_attrs(cur, env, sflags, salign, nullptr, nullptr, &sattr);
                    }
                    if (is_union && sattr.is_transparent_union) env.types[tid].is_variadic = 1;
                    ds->deferred_structs[ds_idx] = {
                        ds->cur_tu_id, tid, lb, rb, sflags, salign,
                        is_union ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                    };
                    env.types[tid].base = ds_idx + 1u;
                    return tid;
                }
            }
        }
    }

    uint32_t lbrace_tok = cur.pos;
    cur.pos++; // consume '{'

    // Collect fields in per-worker VRAM scratchpad (zero 8KB stack array!)
    // Adaptive slice sizes support 25+ nested anonymous structs/unions (e.g. Linux `struct slab`) while keeping 256 top-level fields!
    uint32_t fmark = ds ? ds->field_sp : 0;
    uint32_t fcap_tot = ds ? (ds->field_cap ? ds->field_cap : (ds->is_hdr_only ? 0u : 2048u)) : 0u;
    uint32_t fcap  = (ds && fmark < fcap_tot) ? (fcap_tot - fmark) : 0u;
    uint32_t want  = (depth <= 1) ? 256u : ((depth <= 3) ? 128u : 64u);
    uint32_t max_lf = (fcap < want) ? fcap : want;
    FieldRec* fbase_ptr = ds ? (ds->fbuf ? ds->fbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->field_stack)) : nullptr;
    FieldRec* lfields = fbase_ptr ? (fbase_ptr + fmark) : nullptr;
    int nf = 0;
    if (ds) ds->field_sp = fmark + max_lf; // reserve slice across nested struct parses!

    while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
        uint32_t f_before = cur.pos;
        if (cur.match(TK_SEMI)) continue;
        if (try_parse_pragma_pack(cur, env)) continue;
        if (cur.kind() == TK_STATIC_ASSERT) {
            parse_and_check_static_assert(cur, env, nullptr);
            continue;
        }
        // Inline 85% fast-path for simple struct fields (`[const|volatile] <builtin|typedef|struct tag> [*] IDENT ([INT])? ;`)
        // Eliminates BOTH __noinline__ parse_type_specifiers AND __noinline__ parse_declarator on 85% of all struct fields!
        {
            const uint8_t* kinds = cur.kinds;
            uint32_t f_s = cur.pos;
            uint32_t p = cur.pos, end_p = cur.end;
            uint8_t base_td_cm = 0u;
            bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
            int lc = 0;
            uint32_t ctid = UINT32_MAX;
            bool ok = true;
            while (p < end_p) {
                uint8_t pk = __ldg(kinds + p);
                if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) { p++; continue; }
                if (pk == TK_VOID) { hv = true; p++; continue; }
                if (pk == TK_BOOL) { hb = true; p++; continue; }
                if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
                if (pk == TK_SHORT) { hs = true; p++; continue; }
                if (pk == TK_INT_KW) { hi = true; p++; continue; }
                if (pk == TK_LONG) { lc++; p++; continue; }
                if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
                if (pk == TK_DOUBLE) { hd = true; p++; continue; }
                if (pk == TK_SIGNED) { hsg = true; p++; continue; }
                if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
                if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                    uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && k2 != TK_LBRACK && !(pk == TK_ENUM && k2 == TK_COLON) && ctid == UINT32_MAX) {
                        uint64_t th = __ldg(cur.vals + p + 1);
                        uint32_t to = __ldg(cur.offs + p + 1);
                        uint32_t tl = __ldg(cur.lens + p + 1);
                        uint32_t ttid = 0;
                        if (!tu_lookup_tag_tid(env, cur.src, th, cur.src + to, tl, ttid)) {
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
                        p += 2;
                        continue;
                    }
                    ok = false; break;
                }
                if (pk == TK_IDENT) {
                    uint64_t ih = __ldg(cur.vals + p);
                    if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) { ok = false; break; }
                    if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid_cm(env, cur.src, ih, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid, base_td_cm)) {
                            ctid = td_tid;
                            p++;
                            continue;
                        }
                    }
                    break;
                }
                if (pk == TK_STAR || pk == TK_LPAREN) break;
                ok = false; break;
            }
            if (ok && (ctid != UINT32_MAX || hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc > 0)) {
                uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                                hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                hs ? (hu ? TID_U16 : TID_I16) :
                                (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                hu ? TID_U32 : TID_I32;
                uint32_t qtid = btid;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t qk = __ldg(kinds + p);
                        if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint32_t nt = p++;
                    uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                    if (nk == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = qtid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, nt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + nt);
                            f.name_off   = __ldg(cur.offs + nt);
                            f.name_len   = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 1;
                        continue;
                    }
                    if (nk == TK_LBRACK && p + 3 < end_p &&
                        __ldg(kinds + p + 1) == TK_INT && __ldg(kinds + p + 2) == TK_RBRACK &&
                        __ldg(kinds + p + 3) == TK_SEMI) {
                        uint32_t alen = (uint32_t)__ldg(cur.vals + p + 1);
                        if (alen == 0u && tu_is_pedantic_err(env)) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, __ldg(cur.offs + p), __ldg(cur.lens + p),
                                         "ISO C forbids zero-size array");
                        }
                        if (env.diags && qtid < env.max_types) {
                            const TypeRec& qt = env.types[qtid];
                            if (qt.kind == TY_VOID || (!qt.is_complete && !((qt.kind == TY_STRUCT || qt.kind == TY_UNION) && qt.base > 0))) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, __ldg(cur.offs + nt), __ldg(cur.lens + nt),
                                             "array type has incomplete element type");
                            }
                        }
                        uint32_t atid = tu_make_array(env, qtid, alen, true);
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = atid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, nt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + nt);
                            f.name_off   = __ldg(cur.offs + nt);
                            f.name_len   = __ldg(cur.lens + nt);
                            lfields[nf++] = f;
                        }
                        cur.pos = p + 4;
                        continue;
                    }
                } else if (p < end_p && __ldg(kinds + p) == TK_LPAREN) {
                    uint32_t fp_p = p;
                    uint32_t fntid = 0, fnnt = UINT32_MAX;
                    if (try_parse_fast_fnptr_field_dev(*cur.ts, env, qtid, fp_p, end_p, false, fntid, fnnt) &&
                        fp_p < end_p && __ldg(kinds + fp_p) == TK_SEMI) {
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = fntid;
                            f.const_mask = compute_decl_const_mask(kinds, f_s, fnnt, base_td_cm);
                            f.name_hash  = __ldg(cur.vals + fnnt);
                            f.name_off   = __ldg(cur.offs + fnnt);
                            f.name_len   = __ldg(cur.lens + fnnt);
                            lfields[nf++] = f;
                        }
                        cur.pos = fp_p + 1u;
                        continue;
                    }
                }
            }
        }
        uint16_t ff = 0, fa = 0;
        uint32_t spec_s = cur.pos;
        uint32_t base_tid = parse_type_specifiers(cur, env, ff, fa, depth + 1, ltabs);
        uint8_t spec_cm = (uint8_t)(scan_spec_base_td_cm(*cur.ts, env, spec_s, cur.pos) | ((ff & SF_CONST) ? 1u : 0u));
        if (cur.match(TK_SEMI)) {
            // Anonymous struct/union member!
            if ((env.types[base_tid].kind == TY_STRUCT || env.types[base_tid].kind == TY_UNION) && (uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = base_tid; f.is_anon = 1;
                f.const_mask = spec_cm;
                f.offset = fa; f.pad = (ff & SF_PACKED) ? 1 : 0; // stash per-field align/packed until layout!
                lfields[nf++] = f;
            }
            continue;
        }
        while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE) {
            uint32_t d_before = cur.pos;
            uint32_t name_tok = UINT32_MAX;
            uint16_t dff = ff, dfa = fa;
            uint32_t ftid = base_tid;
            // Inline fast-path for simple struct fields (`[*] IDENT ;` or `[*] IDENT ,`) — skips __noinline__ parse_declarator!
            {
                uint32_t p = cur.pos, end_p = cur.end;
                const uint8_t* kinds = cur.kinds;
                uint32_t qtid = base_tid;
                bool fast_ok = false;
                while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                    qtid = tu_make_ptr(env, qtid);
                    p++;
                    while (p < end_p) {
                        uint8_t pk = __ldg(kinds + p);
                        if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) p++;
                        else break;
                    }
                }
                if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                    uint8_t nk = (p + 1 < end_p) ? __ldg(kinds + p + 1) : TK_EOF;
                    if (nk == TK_SEMI || nk == TK_COMMA) {
                        ftid = qtid;
                        name_tok = p;
                        cur.pos = p + 1;
                        fast_ok = true;
                        if ((uint32_t)nf < max_lf && lfields) {
                            FieldRec f{};
                            f.type_id    = ftid;
                            f.const_mask = compute_decl_const_mask(kinds, d_before, name_tok, spec_cm);
                            f.offset     = dfa; f.pad = (uint8_t)(((dff & SF_PACKED) ? 1u : 0u) | ((dff & SF_ALIGNAS) ? 2u : 0u));
                            f.name_hash  = __ldg(cur.vals + name_tok);
                            f.name_off   = __ldg(cur.offs + name_tok);
                            f.name_len   = __ldg(cur.lens + name_tok);
                            lfields[nf++] = f;
                        }
                        if (nk == TK_COMMA) { cur.pos++; continue; }
                        break;
                    }
                }
                if (fast_ok) break;
            }
            if (cur.kind() != TK_COLON) {
                ftid = parse_declarator(cur, env, base_tid, name_tok, true, depth + 1, ltabs, &dff, &dfa);
            }
            uint8_t fcm = compute_decl_const_mask(cur.kinds, d_before, (name_tok != UINT32_MAX) ? name_tok : cur.pos, spec_cm);
            uint8_t bw = 0;
            bool is_bf = false;
            if (cur.kind() == TK_COLON) {
                uint32_t col_tok = cur.pos++;
                is_bf = true;
                int64_t w = eval_const_expr_lt(cur, env, ltabs, depth + 1);
                uint32_t noff = (name_tok != UINT32_MAX) ? cur.ts->d_off[name_tok] : 0u;
                uint32_t nlen = (name_tok != UINT32_MAX) ? cur.ts->d_len[name_tok] : 0u;
                validate_bitfield_diag_dev(env, cur.src, ftid, w, noff, nlen, cur.ts->d_off[col_tok], cur.ts->d_len[col_tok]);
                if (env.diags) {
                    uint32_t doff = (nlen > 0u) ? noff : cur.ts->d_off[col_tok];
                    uint32_t dlen = (nlen > 0u) ? nlen : cur.ts->d_len[col_tok];
                    if (dff & SF_ALIGNAS) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "alignment specified for bit-field");
                    }
                    if (ftid < env.max_types && env.types[ftid].is_atomic) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, doff, dlen, "bit-field has atomic type");
                    }
                }
                if (w < 0) w = 0;
                if (w > 64) w = 64;
                bw = (uint8_t)w;
            }
            skip_all_attrs(cur, env, dff, dfa);
            if ((uint32_t)nf < max_lf && lfields) {
                FieldRec f{};
                f.type_id = ftid;
                f.const_mask = fcm;
                f.bit_width = is_bf ? (bw == 0 ? 255 : bw) : 0; // 255 marks zero-width bitfield :0!
                f.offset = dfa; f.pad = (uint8_t)(((dff & SF_PACKED) ? 1u : 0u) | ((dff & SF_ALIGNAS) ? 2u : 0u)); // stash per-field align/packed/alignas until layout!
                if (name_tok != UINT32_MAX) {
                    f.name_hash = cur.ts->d_val[name_tok];
                    f.name_off  = cur.ts->d_off[name_tok];
                    f.name_len  = cur.ts->d_len[name_tok];
                } else if (is_bf || env.types[ftid].kind == TY_STRUCT || env.types[ftid].kind == TY_UNION) {
                    f.is_anon = 1;
                }
                lfields[nf++] = f;
            }
            if (!cur.match(TK_COMMA)) break;
            if (cur.pos == d_before) break;
        }
        cur.match(TK_SEMI);
        if (cur.pos == f_before) cur.pos++; // progress guarantee!
    }
    cur.match(TK_RBRACE);
    if (nf == 0 && tu_is_pedantic_err(env)) {
        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[lbrace_tok], cur.lens[lbrace_tok],
                     is_union ? "union has no members (empty union is a GNU extension)"
                              : "struct has no members (empty struct is a GNU extension)");
    }
    {
        uint8_t ak = cur.kind();
        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr(cur)) {
            skip_all_attrs(cur, env, sflags, salign, nullptr, nullptr, &sattr);
        }
    }

    bool packed = (sflags & SF_PACKED) != 0;

    // Layout struct/union fields per System V AMD64 ABI (including bitfields!)
    uint32_t fstart = env.single_threaded ? (env.num_fields += (uint32_t)nf, env.num_fields - (uint32_t)nf)
                                          : atomicAdd(&env.num_fields, (uint32_t)nf);
    for (int i = 0; i < nf; i++) {
        if (env.single_threaded) {
            uint32_t ftid = lfields[i].type_id;
            if (ftid < env.max_types) {
                const TypeRec& ft0 = env.types[ftid];
                if ((!ft0.is_complete && (ft0.kind == TY_STRUCT || ft0.kind == TY_UNION) && ft0.base > 0) ||
                    ft0.kind == TY_ARRAY) {
                    ensure_type_complete(env, cur.ts, ftid, cur.dscr, 0);
                }
            }
        }
        if (pch_tag != 0u && lfields[i].name_len > 0u && !(lfields[i].name_off & 0x80000000u)) {
            lfields[i].name_off |= pch_tag;
        }
        if (fstart + (uint32_t)i < env.max_fields) env.fields[fstart + (uint32_t)i] = lfields[i];
    }
    uint32_t stored_nf = (fstart < env.max_fields) ? ((fstart + (uint32_t)nf <= env.max_fields) ? (uint32_t)nf : (env.max_fields - fstart)) : 0;
    TypeRec& st = env.types[tid];
    st.members_start = (stored_nf > 0) ? fstart : 0;
    st.members_count = stored_nf;
    if (is_union && sattr.is_transparent_union) st.is_variadic = 1;
    if (env.single_threaded) {
        layout_struct_fields_dev(env, tid, is_union, packed, salign, true, env.pack_align);
    } else {
        if (!layout_struct_fields_dev(env, tid, is_union, packed, salign, false, env.pack_align)) {
            if (ds && ds->deferred_structs && ds->deferred_struct_cnt) {
                uint32_t ds_idx = atomicAdd(ds->deferred_struct_cnt, 1u);
                if (ds_idx < ds->max_deferred_structs) {
                    ds->deferred_structs[ds_idx] = {
                        ds->cur_tu_id, tid, 0, 0, sflags, salign,
                        is_union ? (uint8_t)1 : (uint8_t)0, 0, 1, env.pack_align
                    };
                    st.base = ds_idx + 1u;
                } else {
                    layout_struct_fields_dev(env, tid, is_union, packed, salign, true, env.pack_align);
                }
            } else {
                layout_struct_fields_dev(env, tid, is_union, packed, salign, true, env.pack_align);
            }
        }
    }
    if (ds) ds->field_sp = fmark;
    return tid;
}

// ============================================================
// Declaration Specifiers Parser
// ============================================================
static __device__ __noinline__ uint32_t parse_type_specifiers(
    TokCursor& cur, TuEnv& env, uint16_t& out_flags, uint16_t& out_align, int depth,
    const LocalTypedefTable* ltabs, DeclAttrInfo* attr)
{
    uint16_t fl = 0, al = 0;
    bool has_void = false, has_bool = false, has_char = false, has_short = false;
    bool has_int = false, has_float = false, has_double = false;
    bool has_signed = false, has_unsigned = false, has_int128 = false;
    int  long_cnt = 0;
    uint32_t custom_tid = UINT32_MAX;

    const uint8_t* kinds = cur.kinds;
    uint32_t pos = cur.pos;
    uint32_t end = cur.end;

    while (pos < end) {
        uint8_t k = __ldg(kinds + pos);
        switch (k) {
            case TK_EXTENSION: case TK_NORETURN:
                pos++; continue;
            case TK_THREAD:
                fl |= SF_THREAD; pos++; continue;
            case TK_CONSTEXPR:
                fl |= SF_CONSTEXPR | SF_CONST; pos++; continue;
            case TK_ATOMIC: {
                // Disambiguate Form 1 `_Atomic ( type-name )` vs Form 2 `_Atomic` type-qualifier!
                if (pos + 1u < end && __ldg(kinds + pos + 1u) == TK_LPAREN) {
                    TokCursor probe{cur.ts, pos + 2u, end, cur.dscr};
                    if (is_type_start(probe, env, ltabs)) {
                        uint32_t at_tok = pos;
                        cur.pos = pos + 2u;
                        uint32_t inner_s = cur.pos;
                        uint16_t ifl = 0, ial = 0;
                        uint32_t ibase = parse_type_specifiers(cur, env, ifl, ial, depth + 1, ltabs);
                        uint32_t dummy_nt = UINT32_MAX;
                        uint32_t inner_tid = parse_declarator(cur, env, ibase, dummy_nt, true, depth + 1, ltabs);
                        uint32_t inner_e = cur.pos;
                        cur.match(TK_RPAREN);
                        if (env.diags && inner_tid < env.max_types) {
                            const TypeRec& it = env.types[inner_tid];
                            uint8_t top_q = scan_type_top_quals(cur, inner_s, inner_e);
                            uint8_t td_cm = scan_spec_base_td_cm(*cur.ts, env, inner_s, inner_e, ltabs);
                            uint8_t full_cm = compute_decl_const_mask(cur.kinds, inner_s, inner_e, td_cm);
                            if (it.kind == TY_ARRAY) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[at_tok], cur.lens[at_tok],
                                             "'_Atomic'-qualified array type");
                            } else if (it.kind == TY_FUNC) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[at_tok], cur.lens[at_tok],
                                             "'_Atomic'-qualified function type");
                            } else if (it.kind == TY_VOID) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[at_tok], cur.lens[at_tok],
                                             "'_Atomic' cannot be applied to incomplete type 'void'");
                            } else if (it.is_atomic || (top_q != 0u) || ((full_cm & 1u) != 0u)) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[at_tok], cur.lens[at_tok],
                                             "'_Atomic' applied to a qualified or atomic type");
                            }
                        }
                        if (inner_tid < env.max_types && !env.types[inner_tid].is_complete &&
                            (env.types[inner_tid].kind == TY_STRUCT || env.types[inner_tid].kind == TY_UNION)) {
                            ensure_type_complete(env, cur.ts, inner_tid, cur.dscr, 0);
                        }
                        custom_tid = tu_make_atomic(env, inner_tid);
                        pos = cur.pos;
                        continue;
                    }
                }
                fl |= SF_ATOMIC;
                pos++;
                continue;
            }
            case TK_ATTRIBUTE: case TK_ALIGNAS: case TK_ASM:
                cur.pos = pos;
                skip_all_attrs(cur, env, fl, al, nullptr, nullptr, attr, ltabs);
                pos = cur.pos;
                continue;
            case TK_LBRACK:
                if (is_c23_attr_at(kinds, pos, end)) {
                    cur.pos = pos;
                    skip_all_attrs(cur, env, fl, al, nullptr, nullptr, attr, ltabs);
                    pos = cur.pos;
                    continue;
                }
                goto done_specs;
            case TK_TYPEDEF:  fl |= SF_TYPEDEF; pos++; continue;
            case TK_EXTERN:   fl |= SF_EXTERN;  pos++; continue;
            case TK_STATIC:   fl |= SF_STATIC;  pos++; continue;
            case TK_INLINE:   fl |= SF_INLINE;  pos++; continue;
            case TK_REGISTER: fl |= SF_REGISTER; pos++; continue;
            case TK_CONST:    fl |= SF_CONST;   pos++; continue;
            case TK_VOLATILE: fl |= SF_VOLATILE; pos++; continue;
            case TK_AUTO: case TK_AUTO_TYPE: case TK_RESTRICT: case TK_COMPLEX:
                pos++; continue;
            case TK_VOID:     has_void = true; pos++; continue;
            case TK_BOOL:     has_bool = true; pos++; continue;
            case TK_CHAR_KW:  has_char = true; pos++; continue;
            case TK_SHORT:    has_short = true; pos++; continue;
            case TK_INT_KW:   has_int = true; pos++; continue;
            case TK_LONG:     long_cnt++; pos++; continue;
            case TK_FLOAT_KW: case TK_FLOAT32: has_float = true; pos++; continue;
            case TK_DOUBLE: case TK_FLOAT64: case TK_FLOAT32X: has_double = true; pos++; continue;
            case TK_FLOAT64X: has_double = true; long_cnt = 1; pos++; continue;
            case TK_SIGNED:   has_signed = true; pos++; continue;
            case TK_UNSIGNED: has_unsigned = true; pos++; continue;
            case TK_INT128:   has_int128 = true; pos++; continue;
            case TK_BUILTIN_VA_LIST: custom_tid = TID_VA_LIST; pos++; continue;
            case TK_STRUCT:
            case TK_UNION: {
                // Inline 95% fast-path for forward `struct/union IDENT` (zero __noinline__ call, zero GDDR6 on SMEM hit!)
                if (pos + 1 < end && __ldg(kinds + pos + 1) == TK_IDENT) {
                    uint8_t k2 = (pos + 2 < end) ? __ldg(kinds + pos + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && k2 != TK_LBRACK) {
                        uint64_t h   = __ldg(cur.vals + pos + 1);
                        uint32_t off = __ldg(cur.offs + pos + 1);
                        uint32_t len = __ldg(cur.lens + pos + 1);
                        custom_tid = tu_get_or_add_tag_tid(env, cur.src, h, off, len, (k == TK_UNION) ? TY_UNION : TY_STRUCT);
                        pos += 2;
                        continue;
                    }
                }
                cur.pos = pos;
                custom_tid = parse_struct_or_union(cur, env, k == TK_UNION, fl, depth, ltabs);
                pos = cur.pos;
                continue;
            }
            case TK_ENUM: {
                if (pos + 1 < end && __ldg(kinds + pos + 1) == TK_IDENT) {
                    uint8_t k2 = (pos + 2 < end) ? __ldg(kinds + pos + 2) : TK_EOF;
                    if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && k2 != TK_LBRACK && k2 != TK_COLON) {
                        uint64_t h   = __ldg(cur.vals + pos + 1);
                        uint32_t off = __ldg(cur.offs + pos + 1);
                        uint32_t len = __ldg(cur.lens + pos + 1);
                        custom_tid = tu_get_or_add_tag_tid(env, cur.src, h, off, len, TY_ENUM);
                        pos += 2;
                        continue;
                    }
                }
                cur.pos = pos;
                custom_tid = parse_enum_spec(cur, env, depth + 1);
                pos = cur.pos;
                continue;
            }
            case TK_TYPEOF:
            case TK_TYPEOF_UNQUAL: {
                bool is_unqual = (k == TK_TYPEOF_UNQUAL);
                cur.pos = pos + 1;
                if (cur.kind() == TK_LPAREN) {
                    uint32_t save = cur.pos;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t end_p = (cur.pos > save) ? (cur.pos - 1) : save;
                    TokCursor tc{cur.ts, save + 1, end_p, cur.dscr};
                    uint8_t to_cm = 0u;
                    uint32_t rtid = resolve_expr_type_id(tc, env, ltabs, depth + 1, &to_cm);
                    if (rtid == UINT32_MAX) rtid = TID_I64;
                    if (is_unqual) {
                        rtid = tu_strip_atomic(env, rtid);
                    } else {
                        if (to_cm & 1u) fl |= SF_CONST;
                    }
                    custom_tid = rtid;
                }
                pos = cur.pos;
                continue;
            }
            case TK_IDENT: {
                uint64_t h = __ldg(cur.vals + pos);
                if (h == fnv1a_cstr("__seg_gs")) { fl |= SF_SEG_GS; pos++; continue; }
                if (h == fnv1a_cstr("__seg_fs")) { fl |= SF_SEG_FS; pos++; continue; }
                // Only treat as typedef name if we haven't already seen a type specifier!
                if (custom_tid == UINT32_MAX && !has_void && !has_bool && !has_char &&
                    !has_short && !has_int && !has_float && !has_double && !has_signed &&
                    !has_unsigned && long_cnt == 0 && !has_int128) {
                    uint32_t off = __ldg(cur.offs + pos);
                    uint32_t len = __ldg(cur.lens + pos);
                    if (ltabs) {
                        int32_t ltid = ltabs->find(cur.src, h, cur.src + off, len);
                        if (ltid >= 0) {
                            custom_tid = (uint32_t)ltid;
                            pos++;
                            continue;
                        }
                    }
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid(env, cur.src, h, cur.src + off, len, td_tid)) {
                        custom_tid = td_tid;
                        pos++;
                        continue;
                    }
                }
                goto done_specs;
            }
            default:
                goto done_specs;
        }
    }
done_specs:
    cur.pos = pos;
    out_flags = fl;
    out_align = al;
    uint32_t res_tid = TID_I32;
    if (attr && attr->mode_bytes > 0) {
        if (attr->mode_bytes == 1) res_tid = has_unsigned ? TID_U8 : TID_I8;
        else if (attr->mode_bytes == 2) res_tid = has_unsigned ? TID_U16 : TID_I16;
        else if (attr->mode_bytes == 4) res_tid = has_unsigned ? TID_U32 : TID_I32;
        else if (attr->mode_bytes == 8) res_tid = has_unsigned ? TID_U64 : TID_I64;
        else if (attr->mode_bytes == 16) res_tid = has_unsigned ? TID_U128 : TID_I128;
    } else if (custom_tid != UINT32_MAX) {
        res_tid = custom_tid;
    } else if (has_void)   res_tid = TID_VOID;
    else if (has_bool)   res_tid = TID_BOOL;
    else if (has_float)  res_tid = TID_F32;
    else if (has_double) res_tid = (long_cnt > 0) ? TID_F80 : TID_F64;
    else if (has_char)   res_tid = (has_unsigned || (!has_signed && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8;
    else if (has_short)  res_tid = has_unsigned ? TID_U16 : TID_I16;
    else if (has_int128) res_tid = has_unsigned ? TID_U128 : TID_I128;
    else if (long_cnt >= 1) res_tid = has_unsigned ? TID_U64 : TID_I64;
    else if (has_unsigned) res_tid = TID_U32;
    if (fl & (SF_SEG_GS | SF_SEG_FS)) {
        if (res_tid < env.max_types && !env.types[res_tid].is_complete &&
            (env.types[res_tid].kind == TY_STRUCT || env.types[res_tid].kind == TY_UNION)) {
            ensure_type_complete(env, cur.ts, res_tid, cur.dscr, 0);
        }
        res_tid = tu_make_addr_space(env, res_tid, (fl & SF_SEG_GS) ? 1 : 2);
    }
    if (fl & SF_ATOMIC) {
        if (env.diags && res_tid < env.max_types) {
            uint8_t rk = env.types[res_tid].kind;
            uint32_t ep = (pos > 0u) ? (pos - 1u) : 0u;
            if (rk == TY_ARRAY) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep], "'_Atomic'-qualified array type");
            } else if (rk == TY_FUNC) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep], "'_Atomic'-qualified function type");
            }
        }
        if (res_tid < env.max_types && !env.types[res_tid].is_complete &&
            (env.types[res_tid].kind == TY_STRUCT || env.types[res_tid].kind == TY_UNION)) {
            ensure_type_complete(env, cur.ts, res_tid, cur.dscr, 0);
        }
        res_tid = tu_make_atomic(env, res_tid);
    }
    return res_tid;
}

// ============================================================
// C99 Declarator Parser (pointers, arrays, function prototypes, grouped (*p)(...))
// ============================================================
// Uses a clean 2-step wrapper stack so `int (*fp[4])(int, char*)` builds the exact type bottom-up!
// Compact 8-byte DeclSuffix (3x smaller CUDA local stack frame on every recursive declarator!)
struct DeclSuffix {
    uint8_t  kind;   // 1 = array, 2 = func
    uint8_t  flags;  // bit 0 = array_complete / variadic
    uint16_t pcnt;   // for func: param count
    uint32_t data;   // for array: array_len; for func: pstart
};

static __device__ __noinline__ uint32_t parse_declarator(
    TokCursor& cur, TuEnv& env, uint32_t base_tid, uint32_t& out_name_tok, bool allow_abstract, int depth,
    const LocalTypedefTable* ltabs,
    uint16_t* io_flags, uint16_t* io_align, DeclAttrInfo* io_attr)
{
    if (depth > 20) return base_tid;
    uint16_t df = 0, da = 0;
    uint16_t& rf = io_flags ? *io_flags : df;
    uint16_t& ra = io_align ? *io_align : da;
    uint8_t k0 = cur.kind();
    if (k0 == TK_ATTRIBUTE || k0 == TK_EXTENSION || k0 == TK_NORETURN || k0 == TK_THREAD || k0 == TK_ALIGNAS || k0 == TK_ASM || is_c23_attr(cur)) {
        skip_all_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
    }

    // 1. Leading pointer stars `* [const|volatile|restrict|_Atomic|__attribute__(...)]*`
    uint32_t cur_tid = base_tid;
    while (cur.match(TK_STAR)) {
        cur_tid = tu_make_ptr(env, cur_tid);
        while (true) {
            uint8_t pk = cur.kind();
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT) cur.pos++;
            else if (pk == TK_ATOMIC) { cur_tid = tu_make_atomic(env, cur_tid); cur.pos++; }
            else if (pk == TK_ATTRIBUTE || pk == TK_EXTENSION || pk == TK_NORETURN || pk == TK_ALIGNAS || is_c23_attr(cur)) {
                skip_all_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr, ltabs);
            }
            else break;
        }
    }

    // 2. Direct declarator core: either `( nested_declarator )` or `IDENT` or empty (abstract)
    bool has_grouped = false;
    uint32_t group_start = 0, group_end = 0;

    uint8_t ck = cur.kind();
    if (ck == TK_IDENT) {
        out_name_tok = cur.pos++;
        // Zero-stack fast-path: simple scalar/pointer var or param (e.g. `int x`, `struct foo *p`)!
        uint8_t nk = cur.kind();
        if (nk != TK_LBRACK && nk != TK_LPAREN) return cur_tid;
    } else if (ck == TK_LPAREN) {
        // Disambiguate `(int a, ...)` (function params on abstract declarator) vs `(*fp)(...)` (grouped declarator)
        uint32_t next_pos = cur.pos + 1;
        bool is_func_params = false;
        if (allow_abstract) {
            if (next_pos < cur.end && cur.kinds[next_pos] == TK_RPAREN) {
                is_func_params = true;
            } else {
                TokCursor probe{cur.ts, next_pos, cur.end};
                if (is_type_start(probe, env) || is_c23_attr(probe) || probe.kind() == TK_ELLIPSIS) is_func_params = true;
            }
        }
        if (!is_func_params) {
            has_grouped = true;
            group_start = cur.pos + 1;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            group_end = cur.pos - 1;
        }
    } else if (ck != TK_LBRACK) {
        // Abstract scalar/pointer with no suffixes -> return immediately!
        return cur_tid;
    }

    // 3. Suffixes: `[N]` arrays and `(params...)` functions (and trailing C23 `[[...]]` attributes!)
    DeclSuffix sufs[12];
    int nsuf = 0;

    while (cur.pos < cur.end && nsuf < 12) {
        if (is_c23_attr(cur)) {
            skip_all_attrs(cur, env, rf, ra, io_attr ? &io_attr->asm_off : nullptr, io_attr ? &io_attr->asm_len : nullptr, io_attr);
            continue;
        }
        if (cur.kind() == TK_LBRACK) {
            uint32_t lb_tok = cur.pos;
            cur.pos++;
            while (cur.kind() == TK_STATIC || cur.kind() == TK_CONST || cur.kind() == TK_RESTRICT || cur.kind() == TK_VOLATILE) cur.pos++;
            DeclSuffix sf{};
            sf.kind = 1;
            if (cur.kind() == TK_RBRACK) {
                sf.flags = 0; sf.data = 0;
                cur.pos++;
            } else if (cur.kind() == TK_STAR && cur.kind(1) == TK_RBRACK) {
                sf.flags = 0; sf.data = 0;
                cur.pos += 2;
            } else {
                ConstEval aev{cur, env, depth + 1, ltabs};
                int64_t len = aev.eval_cond();
                bool is_const_len = (!aev.failed && cur.kind() == TK_RBRACK);
                if (is_const_len) {
                    if (len < 0) {
                        if (out_name_tok != UINT32_MAX) {
                            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, cur.offs[out_name_tok], cur.lens[out_name_tok],
                                               "size of array '", cur.src + cur.offs[out_name_tok], cur.lens[out_name_tok], "' is negative");
                        } else {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[lb_tok], cur.lens[lb_tok], "size of array is negative");
                        }
                    } else if (len == 0 && tu_is_pedantic_err(env)) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[lb_tok], cur.lens[lb_tok],
                                     "ISO C forbids zero-size array");
                    }
                }
                if (len < 0) len = 0;
                sf.flags = 1;
                sf.data = (uint32_t)len;
                // Skip any remaining non-constant VLA bound tokens (e.g. `int b[a++]`) up to matching `]`!
                if (cur.kind() != TK_RBRACK) {
                    int brd = 1;
                    while (cur.pos < cur.end && brd > 0) {
                        uint8_t bk = cur.kind();
                        if (bk == TK_LBRACK) brd++;
                        else if (bk == TK_RBRACK) brd--;
                        cur.pos++;
                    }
                } else {
                    cur.pos++;
                }
            }
            sufs[nsuf++] = sf;
        } else if (cur.kind() == TK_LPAREN) {
            cur.pos++;
            DeclSuffix sf{};
            sf.kind = 2;
            DeclScratchHdr* ds = (DeclScratchHdr*)cur.dscr;
            uint32_t pmark = ds ? ds->param_sp : 0;
            uint32_t pcap_tot = ds ? (ds->param_cap ? ds->param_cap : (ds->is_hdr_only ? 0u : 256u)) : 0u;
            uint32_t pcap  = (ds && pmark < pcap_tot) ? (pcap_tot - pmark) : 0u;
            uint32_t max_lp = (pcap < 32u) ? pcap : 32u;
            FuncParamRec* pbase_ptr = ds ? (ds->pbuf ? ds->pbuf : (ds->is_hdr_only ? nullptr : ((DeclScratch*)ds)->param_stack)) : nullptr;
            FuncParamRec* lp = pbase_ptr ? (pbase_ptr + pmark) : nullptr;
            int np = 0;
            bool variadic = false;

            if (cur.kind() == TK_VOID && cur.kind(1) == TK_RPAREN) {
                cur.pos += 2; // (void) -> 0 params
            } else if (cur.kind() == TK_RPAREN) {
                cur.pos++; // () -> unspecified/0 params
            } else {
                const uint8_t* kinds = cur.kinds;
                uint32_t end_p = cur.end;
                while (cur.pos < end_p && __ldg(kinds + cur.pos) != TK_RPAREN) {
                    if (cur.match(TK_ELLIPSIS)) { variadic = true; break; }
                    // Inline 85% fast-path for simple parameters (`[const|volatile] <builtin|typedef|struct tag> [*] [IDENT] [,|)]`)
                    // Eliminates 2 __noinline__ recursive calls per parameter!
                    uint32_t p_start = cur.pos;
                    uint32_t p = cur.pos;
                    uint32_t ptid = UINT32_MAX;
                    uint32_t pntok = UINT32_MAX;
                    uint8_t  pcm = 0u;
                    bool fast_param = false;
                    {
                        uint8_t p_td_cm = 0u;
                        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
                        int lc = 0;
                        uint32_t ctid = UINT32_MAX;
                        bool ok = true;
                        while (p < end_p) {
                            uint8_t pk = __ldg(kinds + p);
                            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER) { p++; continue; }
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
                            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1 < end_p && __ldg(kinds + p + 1) == TK_IDENT) {
                                uint8_t k2 = (p + 2 < end_p) ? __ldg(kinds + p + 2) : TK_EOF;
                                if (k2 != TK_LBRACE && k2 != TK_ATTRIBUTE && k2 != TK_LBRACK && !(pk == TK_ENUM && k2 == TK_COLON) && ctid == UINT32_MAX) {
                                    uint64_t th = __ldg(cur.vals + p + 1);
                                    uint32_t to = __ldg(cur.offs + p + 1);
                                    uint32_t tl = __ldg(cur.lens + p + 1);
                                    uint32_t tid = 0;
                                    if (!tu_lookup_tag_tid(env, cur.src, th, cur.src + to, tl, tid)) {
                                        TypeRec tr{};
                                        tr.kind = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                                        tr.is_complete = (pk == TK_ENUM) ? 1 : 0;
                                        tr.align = (pk == TK_ENUM) ? 4 : 1;
                                        tr.size  = (pk == TK_ENUM) ? 4 : 0;
                                        tid = tu_alloc_type(env, tr);
                                        SymRec sr{};
                                        sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                                        sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = (pk == TK_ENUM) ? 1 : 0;
                                        tu_add_sym(env, env.tag_hash, sr);
                                    }
                                    ctid = tid;
                                    p += 2;
                                    continue;
                                }
                                ok = false; break;
                            }
                            if (pk == TK_IDENT && ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                                uint32_t td_tid = 0;
                                if (tu_lookup_typedef_tid_cm(env, cur.src, __ldg(cur.vals + p), cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p), td_tid, p_td_cm)) {
                                    ctid = td_tid;
                                    p++;
                                    continue;
                                }
                                break;
                            }
                            if (pk == TK_STAR || pk == TK_IDENT || pk == TK_COMMA || pk == TK_RPAREN) break;
                            ok = false; break;
                        }
                        if (ok) {
                            uint32_t pbase = (ctid != UINT32_MAX) ? ctid :
                                             hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                             hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                             hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                             hs ? (hu ? TID_U16 : TID_I16) :
                                             (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                             hu ? TID_U32 : TID_I32;
                            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                                pbase = tu_make_ptr(env, pbase);
                                p++;
                                while (p < end_p) {
                                    uint8_t qk = __ldg(kinds + p);
                                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                                    else break;
                                }
                            }
                            if (p < end_p && __ldg(kinds + p) == TK_IDENT) {
                                pntok = p++;
                            }
                            uint8_t endk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                            if (endk == TK_COMMA || endk == TK_RPAREN) {
                                ptid = pbase;
                                pcm = compute_decl_const_mask(kinds, p_start, (pntok != UINT32_MAX) ? pntok : p, p_td_cm);
                                cur.pos = p;
                                fast_param = true;
                            }
                        }
                    }
                    if (!fast_param) {
                        if (ds) ds->param_sp = pmark + (uint32_t)np;
                        uint16_t pf = 0, pa = 0;
                        uint32_t pbase = parse_type_specifiers(cur, env, pf, pa, depth + 1, ltabs);
                        uint8_t p_spec_cm = (uint8_t)(scan_spec_base_td_cm(*cur.ts, env, p_start, cur.pos, ltabs) | ((pf & SF_CONST) ? 1u : 0u));
                        uint32_t pdecl_s = cur.pos;
                        pntok = UINT32_MAX;
                        ptid = parse_declarator(cur, env, pbase, pntok, true, depth + 1, ltabs, &pf, &pa);
                        pcm = compute_decl_const_mask(kinds, pdecl_s, (pntok != UINT32_MAX) ? pntok : cur.pos, p_spec_cm);
                        uint8_t ak = cur.kind();
                        if (ak == TK_ATTRIBUTE || ak == TK_EXTENSION || ak == TK_NORETURN || ak == TK_THREAD || ak == TK_ALIGNAS || ak == TK_ASM || is_c23_attr(cur)) {
                            skip_all_attrs(cur, env, pf, pa, nullptr, nullptr, nullptr, ltabs);
                        }
                        if (env.diags) {
                            uint32_t ep = (pntok != UINT32_MAX) ? pntok : p_start;
                            if (pf & SF_THREAD) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                             "'_Thread_local' storage class is not permitted on function or parameter");
                            }
                            if (pf & SF_ALIGNAS) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                             "alignment specified for parameter");
                            }
                            if (pf & SF_CONSTEXPR) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                             "'constexpr' not permitted on parameter");
                            }
                        }
                        if (ds) ds->param_sp = pmark;
                    }
                    // Parameter array/function decay (C99 §6.7.5.3)
                    uint8_t pk = env.types[ptid].kind;
                    if (pk == TY_ARRAY) { ptid = tu_make_ptr(env, env.types[ptid].base); pcm = (uint8_t)((pcm << 1) & 0x3Fu); }
                    else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                    else if (pk == TY_VA_LIST) ptid = TID_VOIDPTR;
                    if ((uint32_t)np < max_lp && lp) {
                        FuncParamRec pr{};
                        pr.type_id    = ptid;
                        pr.const_mask = pcm;
                        if (pntok != UINT32_MAX) {
                            pr.name_hash = __ldg(cur.vals + pntok);
                            pr.name_off  = __ldg(cur.offs + pntok);
                            pr.name_len  = __ldg(cur.lens + pntok);
                        } else if (p_start < end_p) {
                            pr.name_off  = __ldg(cur.offs + p_start);
                        }
                        lp[np++] = pr;
                    }
                    if (!cur.match(TK_COMMA)) break;
                }
                if (!cur.match(TK_RPAREN)) {
                    uint32_t ep = (cur.pos < cur.end) ? cur.pos : (cur.end > 0u ? cur.end - 1u : 0u);
                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                 "expected ';', ',' or ')' in parameter list");
                }
            }
            uint32_t pstart = env.single_threaded ? (env.num_params += (uint32_t)np, env.num_params - (uint32_t)np)
                                                  : atomicAdd(&env.num_params, (uint32_t)np);
            for (int k = 0; k < np; k++) {
                if (pstart + (uint32_t)k < env.max_params) env.params[pstart + (uint32_t)k] = lp[k];
            }
            if (ds) ds->param_sp = pmark;
            uint32_t stored_np = (pstart < env.max_params) ? ((pstart + (uint32_t)np <= env.max_params) ? (uint32_t)np : (env.max_params - pstart)) : 0;
            sf.data = (stored_np > 0) ? pstart : 0;
            sf.pcnt = (uint16_t)stored_np;
            sf.flags = variadic ? 1 : 0;
            sufs[nsuf++] = sf;
        } else {
            break;
        }
    }

    // Apply suffixes RIGHT-TO-LEFT so `int a[4][8]` becomes array(4, array(8, int))!
    uint32_t wrapped = cur_tid;
    for (int i = nsuf - 1; i >= 0; i--) {
        if (sufs[i].kind == 1) {
            if (env.single_threaded && wrapped < env.max_types) {
                uint8_t wk = env.types[wrapped].kind;
                if ((wk == TY_STRUCT || wk == TY_UNION) && !env.types[wrapped].is_complete && env.types[wrapped].base > 0) {
                    ensure_type_complete(env, cur.ts, wrapped, (DeclScratchHdr*)cur.dscr, 0);
                }
            }
            if (env.diags && wrapped < env.max_types) {
                const TypeRec& wt = env.types[wrapped];
                bool bad_elem = (wt.kind == TY_VOID) ||
                                (!wt.is_complete && !((wt.kind == TY_STRUCT || wt.kind == TY_UNION) && wt.base > 0));
                if (bad_elem) {
                    uint32_t ep = (out_name_tok != UINT32_MAX) ? out_name_tok : (cur.pos > 0u ? cur.pos - 1u : 0u);
                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                 "array type has incomplete element type");
                }
            }
            wrapped = tu_make_array(env, wrapped, sufs[i].data, (sufs[i].flags & 1) != 0);
        } else if (sufs[i].kind == 2) {
            TypeRec ft{};
            ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8;
            ft.base = wrapped;
            ft.members_start = sufs[i].data;
            ft.members_count = sufs[i].pcnt;
            ft.is_variadic = (sufs[i].flags & 1) ? 1 : 0;
            wrapped = tu_alloc_type(env, ft);
        }
    }

    if (has_grouped) {
        TokCursor gcur{cur.ts, group_start, group_end, cur.dscr};
        wrapped = parse_declarator(gcur, env, wrapped, out_name_tok, allow_abstract, depth + 1, ltabs, io_flags, io_align, io_attr);
    }
    return wrapped;
}

static __device__ __noinline__ uint32_t parse_type_name(TokCursor& cur, TuEnv& env, int depth,
    const LocalTypedefTable* ltabs) {
    uint16_t fl = 0, al = 0;
    uint32_t base = parse_type_specifiers(cur, env, fl, al, depth + 1, ltabs);
    uint32_t dummy = UINT32_MAX;
    return parse_declarator(cur, env, base, dummy, true, depth + 1, ltabs);
}

