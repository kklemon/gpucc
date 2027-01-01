#pragma once
#include "frontend/preprocess/pp_if_bc.cuh"
#include "frontend/preprocess/pp_expand_rec.cuh"

struct PpIfParser {
    const char*        s;
    uint32_t           n;
    uint32_t           p;
    const PpTuState*   st;   // non-null => direct zero-alloc macro-aware eval!
    const PpVfsShared* sh;
    bool               need_expand;
    bool               syntax_err = false;

    __device__ void skip_ws() { while (p < n && is_space_ch((unsigned char)s[p])) p++; }

    __device__ bool match(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > n) return false;
        for (uint32_t i = 0; i < olen; i++) if (s[p + i] != op[i]) return false;
        if (olen == 1) {
            char c = op[0], nx = (p + 1 < n) ? s[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ PpIfVal parse_expr(bool active = true) { return parse_ternary(active); }

    __device__ PpIfVal parse_primary(bool active) {
        skip_ws();
        if (need_expand) return {0, false};
        if (p >= n) { syntax_err = true; return {0, false}; }
        if (s[p] == '(') {
            p++; PpIfVal v = parse_expr(active); skip_ws();
            if (p < n && s[p] == ')') p++;
            else syntax_err = true;
            return v;
        }
        {
            PpIfVal cv_lit{0, false};
            if (pp_parse_char_lit(s, p, n, cv_lit)) return cv_lit;
        }
        if (is_digit_ch((unsigned char)s[p])) {
            uint64_t v = 0; bool is_u = false;
            if (s[p] == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                p += 2;
                while (p < n) {
                    if (s[p] == '\'' && p + 1 < n && is_xdigit_ch((unsigned char)s[p + 1])) { p++; continue; }
                    if (!is_xdigit_ch((unsigned char)s[p])) break;
                    char c = s[p++];
                    uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (s[p] == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                p += 2;
                while (p < n) {
                    if (s[p] == '\'' && p + 1 < n && (s[p + 1] == '0' || s[p + 1] == '1')) { p++; continue; }
                    if (s[p] != '0' && s[p] != '1') break;
                    v = (v << 1) | (s[p++] - '0');
                }
            } else if (s[p] == '0') {
                p++;
                while (p < n) {
                    if (s[p] == '\'' && p + 1 < n && s[p + 1] >= '0' && s[p + 1] <= '7') { p++; continue; }
                    if (s[p] < '0' || s[p] > '7') break;
                    v = (v << 3) | (s[p++] - '0');
                }
            } else {
                while (p < n) {
                    if (s[p] == '\'' && p + 1 < n && is_digit_ch((unsigned char)s[p + 1])) { p++; continue; }
                    if (!is_digit_ch((unsigned char)s[p])) break;
                    v = v * 10ULL + (s[p++] - '0');
                }
            }
            while (p < n) {
                if (s[p] == 'u' || s[p] == 'U') { is_u = true; p++; }
                else if (s[p] == 'l' || s[p] == 'L') { p++; }
                else if (p + 1 < n && ((s[p] == 'w' && s[p + 1] == 'b') || (s[p] == 'W' && s[p + 1] == 'B'))) { p += 2; }
                else break;
            }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            return {(int64_t)v, is_u};
        }
        if (is_ident_start_ch((unsigned char)s[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
            }
            uint32_t nl = p - ns;
            if (!st) {
                skip_ws();
                if (nl == 17 && s[ns] == '_' && dev_streq_cstr(s + ns, 17, "__has_c_attribute") && p < n && s[p] == '(') {
                    uint32_t as = ++p;
                    int d = 1;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                    if (d != 0) { syntax_err = true; return {0, false}; }
                    return {active ? pp_eval_has_c_attribute(s + as, (p - 1u) - as) : 0, false};
                }
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                if (sh && cf_is_c23(sh->compile_flags) && nl == 4 && dev_streq_cstr(s + ns, 4, "true")) {
                    return {1, false};
                }
                return {0, false};
            }
            if (nl == 7 && s[ns] == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                skip_ws();
                bool par = false;
                if (p < n && s[p] == '(') { par = true; p++; skip_ws(); }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p < n && s[p] == ')') p++; }
                if (!active) return {0, false};
                bool is_def = false;
                if (ml > 0) {
                    is_def = (bloom_test(st->bloom, PP_BLOOM_MASK, mh) &&
                              pp_find_macro_epoch(*st, *sh, s + ms, ml, mh, st->epoch) >= 0) ||
                             (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__"))) ||
                             (ml == 17 && dev_streq_cstr(s + ms, 17, "__has_c_attribute"));
                }
                return {is_def ? 1 : 0, false};
            }
            if (!active) {
                // Dead branch of short-circuited `0 && ...` or `1 || ...`: skip balanced call args without expanding!
                skip_ws();
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                }
                return {0, false};
            }
            if (nl == 17 && s[ns] == '_' && dev_streq_cstr(s + ns, 17, "__has_c_attribute")) {
                need_expand = true;
                return {0, false};
            }
            if (s[ns] == '_' && s[ns + 1] == '_' &&
                ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                 (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")))) {
                need_expand = true;
                return {0, false};
            }
            if (bloom_test(st->bloom, PP_BLOOM_MASK, h)) {
                int32_t mid = pp_find_macro_epoch(*st, *sh, s + ns, nl, h, st->epoch);
                if (mid >= 0) {
                    const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                    if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                        PpIfParser sub{sh->text + m.body_off, m.body_len, 0, nullptr, nullptr, false};
                        return sub.parse_expr(true);
                    }
                    if (m.num_params >= 0) {
                        skip_ws();
                        if (p < n && s[p] == '(') { need_expand = true; return {0, false}; }
                        return {0, false};
                    }
                    need_expand = true;
                    return {0, false};
                }
            }
            skip_ws();
            if (p < n && s[p] == '(') {
                int d = 1; p++;
                while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
            }
            return {0, false};
        }
        syntax_err = true;
        return {0, false};
    }

    __device__ PpIfVal parse_unary(bool active) {
        skip_ws();
        if (p < n) {
            if (s[p] == '+') { p++; return parse_unary(active); }
            if (s[p] == '-') { p++; PpIfVal v = parse_unary(active); return {-v.val, v.is_u}; }
            if (s[p] == '~') { p++; PpIfVal v = parse_unary(active); return {~v.val, v.is_u}; }
            if (s[p] == '!' && (p + 1 >= n || s[p + 1] != '=')) { p++; PpIfVal v = parse_unary(active); return {v.val == 0 ? 1 : 0, false}; }
        }
        return parse_primary(active);
    }
    __device__ PpIfVal parse_mul(bool active) {
        PpIfVal l = parse_unary(active);
        while (true) {
            if (match("*", 1)) { PpIfVal r = parse_unary(active); bool u = l.is_u || r.is_u; l = {u ? (int64_t)((uint64_t)l.val * (uint64_t)r.val) : (l.val * r.val), u}; }
            else if (match("/", 1)) { PpIfVal r = parse_unary(active); if (active && r.val == 0) syntax_err = true; bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val / (uint64_t)r.val) : (l.val / r.val)), u}; }
            else if (match("%", 1)) { PpIfVal r = parse_unary(active); if (active && r.val == 0) syntax_err = true; bool u = l.is_u || r.is_u; l = {(r.val == 0) ? 0 : (u ? (int64_t)((uint64_t)l.val % (uint64_t)r.val) : (l.val % r.val)), u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_add(bool active) {
        PpIfVal l = parse_mul(active);
        while (true) {
            if (match("+", 1)) { PpIfVal r = parse_mul(active); l = {l.val + r.val, l.is_u || r.is_u}; }
            else if (match("-", 1)) { PpIfVal r = parse_mul(active); l = {l.val - r.val, l.is_u || r.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_shift(bool active) {
        PpIfVal l = parse_add(active);
        while (true) {
            if (match("<<", 2)) { PpIfVal r = parse_add(active); l = {(int64_t)((uint64_t)l.val << (r.val & 63)), l.is_u}; }
            else if (match(">>", 2)) { PpIfVal r = parse_add(active); l = {l.is_u ? (int64_t)((uint64_t)l.val >> (r.val & 63)) : (l.val >> (r.val & 63)), l.is_u}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_rel(bool active) {
        PpIfVal l = parse_shift(active);
        while (true) {
            if (match("<=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val <= (uint64_t)r.val) : (l.val <= r.val), false}; }
            else if (match(">=", 2)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val >= (uint64_t)r.val) : (l.val >= r.val), false}; }
            else if (match("<", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val < (uint64_t)r.val) : (l.val < r.val), false}; }
            else if (match(">", 1)) { PpIfVal r = parse_shift(active); bool u = l.is_u || r.is_u; l = {u ? ((uint64_t)l.val > (uint64_t)r.val) : (l.val > r.val), false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_eq(bool active) {
        PpIfVal l = parse_rel(active);
        while (true) {
            if (match("==", 2)) { PpIfVal r = parse_rel(active); l = {(l.val == r.val) ? 1 : 0, false}; }
            else if (match("!=", 2)) { PpIfVal r = parse_rel(active); l = {(l.val != r.val) ? 1 : 0, false}; }
            else break;
        }
        return l;
    }
    __device__ PpIfVal parse_bitand(bool active) { PpIfVal l = parse_eq(active); while (match("&", 1)) { PpIfVal r = parse_eq(active); l = {l.val & r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitxor(bool active) { PpIfVal l = parse_bitand(active); while (match("^", 1)) { PpIfVal r = parse_bitand(active); l = {l.val ^ r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_bitor(bool active)  { PpIfVal l = parse_bitxor(active); while (match("|", 1)) { PpIfVal r = parse_bitxor(active); l = {l.val | r.val, l.is_u || r.is_u}; } return l; }
    __device__ PpIfVal parse_land(bool active)   { PpIfVal l = parse_bitor(active); while (match("&&", 2)) { PpIfVal r = parse_bitor(active && l.val != 0); l = {(l.val != 0 && r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_lor(bool active)    { PpIfVal l = parse_land(active); while (match("||", 2)) { PpIfVal r = parse_land(active && l.val == 0); l = {(l.val != 0 || r.val != 0) ? 1 : 0, false}; } return l; }
    __device__ PpIfVal parse_ternary(bool active) {
        PpIfVal c = parse_lor(active);
        if (match("?", 1)) {
            PpIfVal t = parse_expr(active && c.val != 0);
            if (!match(":", 1)) syntax_err = true;
            PpIfVal f = parse_ternary(active && c.val == 0);
            return c.val ? t : f;
        }
        return c;
    }
};

__device__ __forceinline__ uint8_t pp_if_op_prec(uint8_t op) {
    static constexpr uint8_t PREC[25] = {
        0, 1, 1, 2, 3, 4, 5, 6, 7, 7, 8, 8, 8, 8, 9, 9, 10, 10, 11, 11, 11, 12, 12, 12, 12
    };
    return (op < 25u) ? PREC[op] : 12u;
}

inline __device__ __noinline__ bool pp_if_reduce_top(
    int64_t* vals, uint32_t& is_u_mask, uint8_t* ops,
    int& vsp, int& osp, int& dead_depth)
{
    uint8_t raw = ops[--osp];
    if (raw & 0x80u) dead_depth--;
    uint8_t op = raw & 0x7Fu;
    if (op == IOP_TERN_Q) return false;
    if (op == IOP_TERN_C) {
        if (vsp < 3) return false;
        int fi = --vsp, ti = --vsp, ci = vsp - 1;
        int64_t f = vals[fi], t = vals[ti], c = vals[ci];
        bool u = (((is_u_mask >> ti) | (is_u_mask >> fi)) & 1u) != 0u;
        vals[ci] = c ? t : f;
        if (u) is_u_mask |= (1u << ci); else is_u_mask &= ~(1u << ci);
        return true;
    }
    if (op >= IOP_UPLUS) {
        if (vsp < 1) return false;
        int idx = vsp - 1;
        if (op == IOP_UMINUS) vals[idx] = -vals[idx];
        else if (op == IOP_UBNOT) vals[idx] = ~vals[idx];
        else if (op == IOP_ULNOT) { vals[idx] = (vals[idx] == 0) ? 1 : 0; is_u_mask &= ~(1u << idx); }
        return true;
    }
    if (vsp < 2) return false;
    int ri = --vsp, li = vsp - 1;
    int64_t r = vals[ri], l = vals[li];
    bool lu = ((is_u_mask >> li) & 1u) != 0u;
    bool ru = ((is_u_mask >> ri) & 1u) != 0u;
    bool u = lu || ru;
    int64_t rv = 0;
    bool res_u = false;
    switch (op) {
        case IOP_LOR:  rv = (l != 0 || r != 0) ? 1 : 0; break;
        case IOP_LAND: rv = (l != 0 && r != 0) ? 1 : 0; break;
        case IOP_BOR:  rv = l | r; res_u = u; break;
        case IOP_BXOR: rv = l ^ r; res_u = u; break;
        case IOP_BAND: rv = l & r; res_u = u; break;
        case IOP_EQ:   rv = (l == r) ? 1 : 0; break;
        case IOP_NE:   rv = (l != r) ? 1 : 0; break;
        case IOP_LT:   rv = u ? ((uint64_t)l < (uint64_t)r) : (l < r); break;
        case IOP_LE:   rv = u ? ((uint64_t)l <= (uint64_t)r) : (l <= r); break;
        case IOP_GT:   rv = u ? ((uint64_t)l > (uint64_t)r) : (l > r); break;
        case IOP_GE:   rv = u ? ((uint64_t)l >= (uint64_t)r) : (l >= r); break;
        case IOP_SHL:  rv = (int64_t)((uint64_t)l << (r & 63)); res_u = lu; break;
        case IOP_SHR:  rv = lu ? (int64_t)((uint64_t)l >> (r & 63)) : (l >> (r & 63)); res_u = lu; break;
        case IOP_ADD:  rv = l + r; res_u = u; break;
        case IOP_SUB:  rv = l - r; res_u = u; break;
        case IOP_MUL:  rv = u ? (int64_t)((uint64_t)l * (uint64_t)r) : (l * r); res_u = u; break;
        case IOP_DIV:  if (dead_depth == 0 && r == 0) return false; rv = pp_if_divmod(l, r, u, false); res_u = u; break;
        case IOP_MOD:  if (dead_depth == 0 && r == 0) return false; rv = pp_if_divmod(l, r, u, true);  res_u = u; break;
        default: return false;
    }
    vals[li] = rv;
    if (res_u) is_u_mask |= (1u << li); else is_u_mask &= ~(1u << li);
    return true;
}

// Cold helper for special function-like #if macros (IS_ENABLED/IS_BUILTIN/IS_MODULE/IS_REACHABLE/__GNUC_PREREQ/__GLIBC_USE/VMD_FUNC_CONST)
// Returns: 1 = produced integer value in out_val, 2 = push macro body (out_push_mid), 0 = fallback
inline __device__ __noinline__ int pp_if_eval_special_func(
    const PpTuState* st, const PpVfsShared* sh, const VfsMacroDef& m,
    const char* cs, uint32_t arg_s, uint32_t arg_e,
    PpIfVal& out_val, int32_t& out_push_mid)
{
    if (m.flags & VMD_FUNC_CONST) {
        if (m.body_len > 0 && pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, out_val)) {
            return 1;
        }
        return 0;
    }
    uint8_t ifk = m.if_kind;
    if (ifk >= IFK_IS_ENABLED && ifk <= IFK_IS_REACHABLE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        if (al == 0 || al > 112u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        auto kcfg_def1 = [&](const char* nm, uint32_t nlen, int& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            if (dm.num_params >= 0 || (dm.flags & VMD_EMPTY)) { ov = 0; return true; }
            if (dm.flags & VMD_SIMPLE_LIT) {
                const char* db = sh->text + dm.body_off;
                uint32_t bs = 0, be = dm.body_len;
                while (bs < be && is_space_ch((unsigned char)db[bs])) bs++;
                while (be > bs && is_space_ch((unsigned char)db[be - 1])) be--;
                ov = (be - bs == 1u && db[bs] == '1') ? 1 : 0;
                return true;
            }
            return false;
        };
        int res = 0;
        if (ifk == IFK_IS_BUILTIN) {
            if (!kcfg_def1(cs + as, al, res)) return 0;
        } else {
            int bval = 0, mval = 0;
            if (ifk != IFK_IS_MODULE && !kcfg_def1(cs + as, al, bval)) return 0;
            if (bval) {
                res = 1;
            } else {
                char mbuf[128];
                for (uint32_t q = 0; q < al; q++) mbuf[q] = cs[as + q];
                const char sfx[7] = {'_','M','O','D','U','L','E'};
                for (int q = 0; q < 7; q++) mbuf[al + q] = sfx[q];
                if (!kcfg_def1(mbuf, al + 7u, mval)) return 0;
                if (ifk == IFK_IS_REACHABLE && mval) {
                    int modv = 0;
                    if (!kcfg_def1("MODULE", 6u, modv)) return 0;
                    res = modv ? 1 : 0;
                } else {
                    res = mval;
                }
            }
        }
        out_val = {res, false};
        return 1;
    }
    if (ifk == IFK_GNUC_PREREQ || ifk == IFK_GLIBC_PREREQ) {
        uint32_t comma = arg_e;
        for (uint32_t q = arg_s; q < arg_e; q++) if (cs[q] == ',') { comma = q; break; }
        if (comma >= arg_e) return 0;
        PpIfVal majv, minv;
        if (!pp_parse_simple_int_lit(cs + arg_s, comma - arg_s, majv) ||
            !pp_parse_simple_int_lit(cs + comma + 1u, arg_e - (comma + 1u), minv)) return 0;
        auto get_int_macro = [&](const char* nm, uint32_t nlen, int64_t& ov) -> bool {
            int32_t kmid = pp_if_lookup_active(st, sh, nm, nlen, fnv1a_hash(nm, nlen));
            if (kmid < 0) { ov = 0; return true; }
            const VfsMacroDef& dm = sh->defs[st->macros[kmid].def_id];
            PpIfVal tv;
            if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
                pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, tv)) {
                ov = tv.val; return true;
            }
            return false;
        };
        int64_t maj_v = 0, min_v = 0;
        if (ifk == IFK_GNUC_PREREQ) {
            if (!get_int_macro("__GNUC__", 8u, maj_v) || !get_int_macro("__GNUC_MINOR__", 14u, min_v)) return 0;
        } else {
            if (!get_int_macro("__GLIBC__", 9u, maj_v) || !get_int_macro("__GLIBC_MINOR__", 15u, min_v)) return 0;
        }
        out_val = {(((maj_v << 16) + min_v) >= ((majv.val << 16) + minv.val)) ? 1 : 0, false};
        return 1;
    }
    if (ifk == IFK_PREFIX_PASTE) {
        uint32_t as = arg_s, ae = arg_e;
        while (as < ae && is_space_ch((unsigned char)cs[as])) as++;
        while (ae > as && is_space_ch((unsigned char)cs[ae - 1])) ae--;
        uint32_t al = ae - as;
        uint32_t pl = m.paste_sfx_len;
        if (al == 0 || pl + al > 120u || !is_ident_start_ch((unsigned char)cs[as])) return 0;
        for (uint32_t q = as + 1; q < ae; q++) if (!is_ident_cont_ch((unsigned char)cs[q])) return 0;
        char pbuf[128];
        const char* pfx = sh->text + m.body_off + m.paste_sfx_off;
        for (uint32_t q = 0; q < pl; q++) pbuf[q] = pfx[q];
        for (uint32_t q = 0; q < al; q++) pbuf[pl + q] = cs[as + q];
        int32_t pmid = pp_if_lookup_active(st, sh, pbuf, pl + al, fnv1a_hash(pbuf, pl + al));
        if (pmid < 0) { out_val = {0, false}; return 1; }
        const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
        if (dm.num_params < 0 && (dm.flags & VMD_SIMPLE_INT) &&
            pp_parse_simple_int_lit(sh->text + dm.body_off, dm.body_len, out_val)) {
            return 1;
        }
        if (dm.num_params < 0 && !(dm.flags & VMD_HAS_HASH)) {
            out_push_mid = pmid;
            return 2;
        }
        return 0;
    }
    return 0;
}

// Compact, L0 I-cache-resident (<4KB SASS!), register-cursor shunting-yard C99 #if evaluator!
inline __device__ __noinline__ bool pp_eval_if_iterative(
    const PpTuState* st, const PpVfsShared* sh,
    const char* expr, uint32_t expr_len, int64_t& out_val)
{
    int64_t  vals[24];
    uint32_t is_u_mask = 0u;
    uint8_t  ops[32]; // bit 7 = dead flag, bits 0..6 = PpIfOp
    int vsp = 0, osp = 0, dead_depth = 0;

    struct IfCur { const char* s; uint32_t n; uint32_t p; int32_t mid; };
    IfCur cstk[3];
    int csp = 0;
    const char* s = expr;
    uint32_t    n = expr_len;
    uint32_t    p = 0;
    int32_t     cur_mid = -1;

    auto push_val = [&](int64_t v, bool u) -> bool {
        if (vsp >= 24) return false;
        vals[vsp] = v;
        if (u) is_u_mask |= (1u << vsp); else is_u_mask &= ~(1u << vsp);
        vsp++;
        return true;
    };

    bool expect_val = true;
    while (true) {
        while (true) {
            while (p < n && is_space_ch((unsigned char)s[p])) p++;
            if (p < n || csp == 0) break;
            csp--;
            s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
        }
        if (p >= n) break;

        unsigned char c = (unsigned char)s[p];
        if (expect_val) {
            if (c == '(') {
                if (osp >= 32) return false;
                ops[osp++] = IOP_LPAREN;
                p++; continue;
            }
            if (c == '+' || c == '-' || c == '~' || (c == '!' && (p + 1 >= n || s[p + 1] != '='))) {
                if (osp >= 32) return false;
                ops[osp++] = (c == '+') ? IOP_UPLUS : (c == '-') ? IOP_UMINUS : (c == '~') ? IOP_UBNOT : IOP_ULNOT;
                p++; continue;
            }
            if (is_digit_ch(c)) {
                uint64_t v = 0; bool is_u = false;
                if (c == '0' && p + 1 < n && (s[p+1] == 'x' || s[p+1] == 'X')) {
                    p += 2;
                    while (p < n) {
                        if (s[p] == '\'' && p + 1 < n && is_xdigit_ch((unsigned char)s[p + 1])) { p++; continue; }
                        if (!is_xdigit_ch((unsigned char)s[p])) break;
                        char ch = s[p++];
                        uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                        v = (v << 4) | d;
                    }
                } else if (c == '0' && p + 1 < n && (s[p+1] == 'b' || s[p+1] == 'B')) {
                    p += 2;
                    while (p < n) {
                        if (s[p] == '\'' && p + 1 < n && (s[p + 1] == '0' || s[p + 1] == '1')) { p++; continue; }
                        if (s[p] != '0' && s[p] != '1') break;
                        v = (v << 1) | (s[p++] - '0');
                    }
                } else if (c == '0') {
                    p++;
                    while (p < n) {
                        if (s[p] == '\'' && p + 1 < n && s[p + 1] >= '0' && s[p + 1] <= '7') { p++; continue; }
                        if (s[p] < '0' || s[p] > '7') break;
                        v = (v << 3) | (s[p++] - '0');
                    }
                } else {
                    while (p < n) {
                        if (s[p] == '\'' && p + 1 < n && is_digit_ch((unsigned char)s[p + 1])) { p++; continue; }
                        if (!is_digit_ch((unsigned char)s[p])) break;
                        v = v * 10ULL + (s[p++] - '0');
                    }
                }
                while (p < n) {
                    if (s[p] == 'u' || s[p] == 'U') { is_u = true; p++; }
                    else if (s[p] == 'l' || s[p] == 'L') { p++; }
                    else if (p + 1 < n && ((s[p] == 'w' && s[p + 1] == 'b') || (s[p] == 'W' && s[p + 1] == 'B'))) { p += 2; }
                    else break;
                }
                if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
                if (!push_val((int64_t)v, is_u)) return false;
                expect_val = false;
                continue;
            }
            {
                PpIfVal cv_lit{0, false};
                if (pp_parse_char_lit(s, p, n, cv_lit)) {
                    if (!push_val(cv_lit.val, cv_lit.is_u)) return false;
                    expect_val = false;
                    continue;
                }
            }
            if (is_ident_start_ch(c)) {
                uint32_t ns = p;
                uint64_t h = 14695981039346656037ULL;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                uint32_t nl = p - ns;
                if (st && nl == 7 && c == 'd' && dev_streq_cstr(s + ns, 7, "defined")) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    bool par = false;
                    if (p < n && s[p] == '(') { par = true; p++; while (p < n && is_space_ch((unsigned char)s[p])) p++; }
                    uint32_t ms = p;
                    uint64_t mh = 14695981039346656037ULL;
                    while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                        mh ^= (unsigned char)s[p++]; mh *= 1099511628211ULL;
                    }
                    uint32_t ml = p - ms;
                    if (par) { while (p < n && is_space_ch((unsigned char)s[p])) p++; if (p < n && s[p] == ')') p++; }
                    bool is_def = false;
                    if (dead_depth == 0 && ml > 0) {
                        is_def = (pp_if_lookup_active(st, sh, s + ms, ml, mh) >= 0) ||
                                 (ml == 8 && (dev_streq_cstr(s + ms, 8, "__LINE__") || dev_streq_cstr(s + ms, 8, "__FILE__"))) ||
                                 (ml == 17 && dev_streq_cstr(s + ms, 17, "__has_c_attribute"));
                    }
                    if (!push_val(is_def ? 1 : 0, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (!st || dead_depth > 0) {
                    while (p < n && is_space_ch((unsigned char)s[p])) p++;
                    if (dead_depth == 0 && nl == 17 && c == '_' && dev_streq_cstr(s + ns, 17, "__has_c_attribute") &&
                        p < n && s[p] == '(') {
                        uint32_t as = ++p;
                        int d = 1;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                        if (d > 0) return false;
                        if (!push_val(pp_eval_has_c_attribute(s + as, (p - 1u) - as), false)) return false;
                        expect_val = false;
                        continue;
                    }
                    if (p < n && s[p] == '(') {
                        int d = 1; p++;
                        while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                        if (d > 0) return false;
                    }
                    int64_t uv = (dead_depth == 0 && sh && cf_is_c23(sh->compile_flags) &&
                                  nl == 4 && dev_streq_cstr(s + ns, 4, "true")) ? 1 : 0;
                    if (!push_val(uv, false)) return false;
                    expect_val = false;
                    continue;
                }
                if (c == '_' && nl >= 8 && s[ns + 1] == '_' &&
                    ((nl == 8 && (dev_streq_cstr(s + ns, 8, "__LINE__") || dev_streq_cstr(s + ns, 8, "__FILE__"))) ||
                     (nl == 11 && dev_streq_cstr(s + ns, 11, "__COUNTER__")) ||
                     (nl == 17 && dev_streq_cstr(s + ns, 17, "__has_c_attribute")))) {
                    return false;
                }
                int32_t mid = pp_if_lookup_active(st, sh, s + ns, nl, h);
                if (mid >= 0) {
                    bool hidden = (cur_mid == mid);
                    for (int k = 1; !hidden && k < csp; k++) if (cstk[k].mid == mid) hidden = true;
                    if (!hidden) {
                        const VfsMacroDef& m = sh->defs[st->macros[mid].def_id];
                        if (m.num_params < 0) {
                            if (m.flags & VMD_EMPTY) continue;
                            if (m.flags & VMD_SIMPLE_INT) {
                                PpIfVal sv;
                                if (pp_parse_simple_int_lit(sh->text + m.body_off, m.body_len, sv)) {
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                            }
                            if (!(m.flags & VMD_HAS_HASH) && csp < 3) {
                                cstk[csp++] = {s, n, p, cur_mid};
                                s = sh->text + m.body_off; n = m.body_len; p = 0; cur_mid = mid;
                                continue;
                            }
                            return false;
                        } else {
                            while (true) {
                                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                                if (p < n || csp == 0) break;
                                csp--;
                                s = cstk[csp].s; n = cstk[csp].n; p = cstk[csp].p; cur_mid = cstk[csp].mid;
                            }
                            if (p < n && s[p] == '(') {
                                uint32_t arg_s = p + 1u;
                                uint32_t cp = arg_s;
                                int pd = 1;
                                while (cp < n && pd > 0) {
                                    if (s[cp] == '(') pd++;
                                    else if (s[cp] == ')') pd--;
                                    cp++;
                                }
                                if (pd != 0) return false;
                                PpIfVal sv{0, false};
                                int32_t pmid = -1;
                                int sp_rc = pp_if_eval_special_func(st, sh, m, s, arg_s, cp - 1u, sv, pmid);
                                if (sp_rc == 1) {
                                    p = cp;
                                    if (!push_val(sv.val, sv.is_u)) return false;
                                    expect_val = false;
                                    continue;
                                }
                                if (sp_rc == 2 && csp < 3) {
                                    p = cp;
                                    const VfsMacroDef& dm = sh->defs[st->macros[pmid].def_id];
                                    cstk[csp++] = {s, n, p, cur_mid};
                                    s = sh->text + dm.body_off; n = dm.body_len; p = 0; cur_mid = pmid;
                                    continue;
                                }
                                return false;
                            }
                            if (!push_val(0, false)) return false;
                            expect_val = false;
                            continue;
                        }
                    }
                }
                while (p < n && is_space_ch((unsigned char)s[p])) p++;
                if (p < n && s[p] == '(') {
                    int d = 1; p++;
                    while (p < n && d > 0) { if (s[p] == '(') d++; else if (s[p] == ')') d--; p++; }
                    if (d > 0) return false;
                }
                int64_t uv = (sh && cf_is_c23(sh->compile_flags) && nl == 4 && dev_streq_cstr(s + ns, 4, "true")) ? 1 : 0;
                if (!push_val(uv, false)) return false;
                expect_val = false;
                continue;
            }
            return false;
        } else {
            if (c == ')') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0) return false;
                osp--;
                continue;
            }
            if (c == '?') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) > 1u) {
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (vsp < 1 || osp >= 32) return false;
                uint8_t dflag = (vals[vsp - 1] == 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_Q | dflag;
                expect_val = true;
                continue;
            }
            if (c == ':') {
                p++;
                while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_TERN_Q) {
                    if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
                    if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
                }
                if (osp == 0 || vsp < 2) return false;
                if (ops[--osp] & 0x80u) dead_depth--;
                uint8_t dflag = (vals[vsp - 2] != 0) ? 0x80u : 0u;
                if (dflag) dead_depth++;
                ops[osp++] = IOP_TERN_C | dflag;
                expect_val = true;
                continue;
            }
            uint8_t bop = 0;
            uint32_t adv = 1;
            char nx = (p + 1 < n) ? s[p + 1] : 0;
            if (c == '|' && nx == '|')      { bop = IOP_LOR;  adv = 2; }
            else if (c == '&' && nx == '&') { bop = IOP_LAND; adv = 2; }
            else if (c == '|')              { bop = IOP_BOR;  adv = 1; }
            else if (c == '^')              { bop = IOP_BXOR; adv = 1; }
            else if (c == '&')              { bop = IOP_BAND; adv = 1; }
            else if (c == '=' && nx == '=') { bop = IOP_EQ;   adv = 2; }
            else if (c == '!' && nx == '=') { bop = IOP_NE;   adv = 2; }
            else if (c == '<' && nx == '<') { bop = IOP_SHL;  adv = 2; }
            else if (c == '>' && nx == '>') { bop = IOP_SHR;  adv = 2; }
            else if (c == '<' && nx == '=') { bop = IOP_LE;   adv = 2; }
            else if (c == '>' && nx == '=') { bop = IOP_GE;   adv = 2; }
            else if (c == '<')              { bop = IOP_LT;   adv = 1; }
            else if (c == '>')              { bop = IOP_GT;   adv = 1; }
            else if (c == '+')              { bop = IOP_ADD;  adv = 1; }
            else if (c == '-')              { bop = IOP_SUB;  adv = 1; }
            else if (c == '*')              { bop = IOP_MUL;  adv = 1; }
            else if (c == '/')              { bop = IOP_DIV;  adv = 1; }
            else if (c == '%')              { bop = IOP_MOD;  adv = 1; }
            else return false;

            p += adv;
            uint8_t bp = pp_if_op_prec(bop);
            while (osp > 0 && (ops[osp - 1] & 0x7Fu) != IOP_LPAREN && pp_if_op_prec(ops[osp - 1] & 0x7Fu) >= bp) {
                if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
            }
            if (osp >= 32) return false;
            uint8_t dflag = 0u;
            if (vsp > 0 && ((bop == IOP_LAND && vals[vsp - 1] == 0) ||
                            (bop == IOP_LOR  && vals[vsp - 1] != 0))) {
                dflag = 0x80u; dead_depth++;
            }
            ops[osp++] = bop | dflag;
            expect_val = true;
        }
    }
    if (expect_val) return false;
    while (osp > 0) {
        if ((ops[osp - 1] & 0x7Fu) == IOP_LPAREN) return false;
        if (!pp_if_reduce_top(vals, is_u_mask, ops, vsp, osp, dead_depth)) return false;
    }
    if (vsp != 1) return false;
    out_val = vals[0];
    return true;
}


inline __device__ __noinline__ int64_t pp_eval_if_expr(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    uint32_t* p_dir_cnt = nullptr, uint32_t* p_fb_cnt = nullptr, uint64_t* p_fb_clk = nullptr,
    bool* out_syntax_err = nullptr)
{
    if (out_syntax_err) *out_syntax_err = false;
    // Zero-stack 0-alloc ultra-fast path for `#if IDENT` / `#if !IDENT` (~35% of #ifs in SQLite/FFmpeg/zlib!)
    {
        uint32_t p = 0, e = expr_len;
        while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        while (e > p && is_space_ch((unsigned char)expr[e - 1])) e--;
        bool neg = false;
        if (p < e && expr[p] == '!') {
            neg = true; p++;
            while (p < e && is_space_ch((unsigned char)expr[p])) p++;
        }
        if (p < e && is_ident_start_ch((unsigned char)expr[p])) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < e && is_ident_cont_ch((unsigned char)expr[p])) {
                h ^= (unsigned char)expr[p++]; h *= 1099511628211ULL;
            }
            if (p == e) {
                uint32_t nl = p - ns;
                int32_t mid = -1;
                if (bloom_test(st.bloom, PP_BLOOM_MASK, h) &&
                    st.hash_head[(uint32_t)(h & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                    mid = pp_find_macro_epoch(st, sh, expr + ns, nl, h, st.epoch);
                }
                if (mid < 0) {
                    if (p_dir_cnt) (*p_dir_cnt)++;
                    bool is_c23_true = cf_is_c23(sh.compile_flags) && nl == 4u && dev_streq_cstr(expr + ns, 4u, "true");
                    int64_t v = is_c23_true ? 1 : 0;
                    return neg ? (v == 0 ? 1 : 0) : v;
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0 && (m.flags & VMD_SIMPLE_INT)) {
                    PpIfVal sv;
                    if (pp_parse_simple_int_lit(sh.text + m.body_off, m.body_len, sv)) {
                        if (p_dir_cnt) (*p_dir_cnt)++;
                        return neg ? (sv.val == 0 ? 1 : 0) : sv.val;
                    }
                }
            }
        }
    }
    // Direct non-recursive, zero-alloc macro-aware evaluation (handles 99%+ of #if/#elif with ZERO recursion!)
    int64_t fast_val = 0;
    if (pp_eval_if_iterative(&st, &sh, expr, expr_len, fast_val)) {
        if (p_dir_cnt) (*p_dir_cnt)++;
        return fast_val;
    }
    uint64_t tf0 = p_fb_clk ? clock64() : 0ULL;
    if (p_fb_cnt) (*p_fb_cnt)++;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<false>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
    int64_t res = 0;
    if (!pp_eval_if_iterative(nullptr, &sh, exp_buf, actual, res)) {
        PpIfParser p{exp_buf, actual, 0, nullptr, &sh, false, false};
        res = p.parse_expr().val;
        p.skip_ws();
        if (out_syntax_err && (p.syntax_err || p.p < p.n)) *out_syntax_err = true;
    }
    scr.restore(smark);
    if (p_fb_clk) *p_fb_clk += clock64() - tf0;
    return res;
}

inline __device__ __noinline__ int64_t pp_eval_if_expr_track_mut(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    const uint32_t* gbloom, const uint32_t* mut_bloom, bool& hit_mut)
{
    hit_mut = false;
    uint32_t smark = scr.mark();
    uint32_t cap = 0;
    char* exp_buf = scr.alloc(4096, cap);
    PpOutBuf out{exp_buf, (cap > 0) ? (cap - 1) : 0, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, gbloom, mut_bloom, &hit_mut, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<true>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    if (out.overflow) hit_mut = true;
    int64_t res = 0;
    if (!hit_mut) {
        uint32_t actual = (out.len < cap) ? out.len : ((cap > 0) ? (cap - 1) : 0);
        PpIfParser p{exp_buf, actual, 0, nullptr, nullptr, false, false};
        res = p.parse_expr().val;
        p.skip_ws();
        if (p.syntax_err || p.p < p.n) hit_mut = true;
    }
    scr.restore(smark);
    return res;
}

