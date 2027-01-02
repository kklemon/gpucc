#pragma once
#include "backend/shared/tok_cursor.cuh"

// Is the operator at token `p` the start of a cast operand, as in `(T *)&x`, and not binary, as in `(a) & x`?
__device__ __noinline__ static bool follows_cast(const TokCursor& cur, const TuEnv& env, const LocalTypedefTable* ltabs, uint32_t s, uint32_t p) {
    if (p <= s || cur.kinds[p - 1] != TK_RPAREN) return false;
    uint32_t o = p - 1;
    int depth = 1;
    while (o > s && depth > 0) {
        o--;
        if (cur.kinds[o] == TK_RPAREN) depth++;
        else if (cur.kinds[o] == TK_LPAREN) depth--;
    }
    if (depth != 0 || (o > s && (cur.kinds[o - 1] == TK_SIZEOF || cur.kinds[o - 1] == TK_ALIGNOF))) return false;
    TokCursor type{cur.ts, o + 1, p - 1, cur.dscr};
    return is_type_start(type, env, ltabs);
}

// Read a compile-time constant scalar value from env.rodata (used for C23 constexpr objects, struct members & array elements!)
__device__ inline bool read_constexpr_rodata_val(
    const TuEnv& env, uint32_t ro_off, uint32_t tid,
    uint8_t bit_off, uint8_t bit_w,
    int64_t& out_ival, double& out_fval, bool& out_is_float, uint8_t& out_ct)
{
    out_ival = 0; out_fval = 0.0; out_is_float = false; out_ct = 0;
    if (!env.rodata || tid >= env.max_types) return false;
    const TypeRec& tr = env.types[tid];
    uint32_t sz = tr.size;
    if (sz == 0u || ro_off + sz > env.rodata_cap) return false;
    if (bit_w > 0u) {
        uint64_t raw = 0ULL;
        uint32_t byte_off = ro_off + (uint32_t)(bit_off / 8u);
        uint32_t bit_in   = (uint32_t)(bit_off % 8u);
        uint32_t rem      = bit_w;
        uint32_t sh       = 0u;
        while (rem > 0u && byte_off < env.rodata_cap) {
            uint32_t take = 8u - bit_in;
            if (take > rem) take = rem;
            uint8_t mask = (take >= 8u) ? 0xFFu : (uint8_t)((1u << take) - 1u);
            uint64_t bits = (uint64_t)((env.rodata[byte_off] >> bit_in) & mask);
            raw |= (bits << sh);
            sh += take; rem -= take; bit_in = 0u; byte_off++;
        }
        if (!tr.is_unsigned && bit_w < 64u && (raw & (1ULL << (bit_w - 1u)))) {
            raw |= (~0ULL << bit_w);
        }
        out_ival = (int64_t)raw;
        out_ct   = (sz >= 8u) ? (tr.is_unsigned ? 3u : 2u) : (tr.is_unsigned && bit_w >= 32u ? 1u : 0u);
        return true;
    }
    switch (tr.kind) {
        case TY_BOOL: out_ival = (env.rodata[ro_off] != 0u) ? 1 : 0; out_ct = 0; return true;
        case TY_I8:   out_ival = (int8_t)env.rodata[ro_off]; out_ct = 0; return true;
        case TY_U8:   out_ival = (uint8_t)env.rodata[ro_off]; out_ct = 0; return true;
        case TY_I16:  { int16_t v; memcpy(&v, env.rodata + ro_off, 2); out_ival = v; out_ct = 0; return true; }
        case TY_U16:  { uint16_t v; memcpy(&v, env.rodata + ro_off, 2); out_ival = v; out_ct = 0; return true; }
        case TY_I32:  { int32_t v; memcpy(&v, env.rodata + ro_off, 4); out_ival = v; out_ct = 0; return true; }
        case TY_U32:  { uint32_t v; memcpy(&v, env.rodata + ro_off, 4); out_ival = v; out_ct = 1; return true; }
        case TY_I64:  { int64_t v; memcpy(&v, env.rodata + ro_off, 8); out_ival = v; out_ct = 2; return true; }
        case TY_U64:
        case TY_PTR:
        case TY_NULLPTR: { uint64_t v; memcpy(&v, env.rodata + ro_off, 8); out_ival = (int64_t)v; out_ct = 3; return true; }
        case TY_ENUM: {
            if (sz == 1u) { out_ival = tr.is_unsigned ? (int64_t)(uint8_t)env.rodata[ro_off] : (int64_t)(int8_t)env.rodata[ro_off]; out_ct = 0; return true; }
            if (sz == 2u) { uint16_t v; memcpy(&v, env.rodata + ro_off, 2); out_ival = tr.is_unsigned ? (int64_t)v : (int64_t)(int16_t)v; out_ct = 0; return true; }
            if (sz == 8u) { uint64_t v; memcpy(&v, env.rodata + ro_off, 8); out_ival = (int64_t)v; out_ct = tr.is_unsigned ? 3 : 2; return true; }
            uint32_t v; memcpy(&v, env.rodata + ro_off, 4); out_ival = tr.is_unsigned ? (int64_t)v : (int64_t)(int32_t)v; out_ct = tr.is_unsigned ? 1 : 0; return true;
        }
        case TY_F32: {
            float fv; memcpy(&fv, env.rodata + ro_off, 4);
            out_is_float = true; out_fval = (double)fv; out_ival = (int64_t)fv; out_ct = 2; return true;
        }
        case TY_F64:
        case TY_F80: {
            double dv; memcpy(&dv, env.rodata + ro_off, 8);
            out_is_float = true; out_fval = dv; out_ival = (int64_t)dv; out_ct = 2; return true;
        }
        default: return false;
    }
}

// ============================================================
// Constant Integer Expression Evaluator (for enums, array sizes, bitfields, case labels)
// ============================================================
struct ConstEval {
    TokCursor& cur;
    TuEnv&     env;
    int        depth;
    const LocalTypedefTable* ltabs = nullptr;
    bool       failed = false;
    uint8_t    last_ct = 0; // 0=I32, 1=U32, 2=I64, 3=U64

    __device__ static __forceinline__ uint8_t ce_int_lit_ct(uint64_t uv, uint16_t fl) {
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) return is_u ? 3 : 2;
        if (is_u) return (uv > 0xFFFFFFFFULL) ? 3 : 1;
        if (uv > 0x7FFFFFFFULL) {
            if (uv > 0xFFFFFFFFULL || !(fl & TF_HEX)) return (uv > 0x7FFFFFFFFFFFFFFFULL) ? 3 : 2;
            return 1;
        }
        return 0;
    }

    __device__ static __forceinline__ uint8_t ce_enum_ct(int64_t ev) {
        if (ev >= -2147483648LL && ev <= 2147483647LL) return 0;
        if (ev > 2147483647LL && ev <= 0xFFFFFFFFLL) return 1;
        return 2;
    }

    __device__ static __forceinline__ void ce_apply_unary(uint8_t o, int64_t& v, uint8_t& ct) {
        switch (o) {
            case 30: break;
            case 31:
                if (ct == 0) v = (int64_t)(int32_t)(-(uint32_t)v);
                else if (ct == 1) v = (int64_t)(uint32_t)(-(uint32_t)v);
                else v = (int64_t)(-(uint64_t)v);
                break;
            case 32:
                if (ct == 0) v = (int64_t)(int32_t)(~(uint32_t)v);
                else if (ct == 1) v = (int64_t)(uint32_t)(~(uint32_t)v);
                else v = ~v;
                break;
            case 33: v = (v == 0) ? 1 : 0; ct = 0; break;
            case 34: v = (v != 0) ? 1 : 0; ct = 0; break;
            case 35: v = (int8_t)v;  ct = 0; break;
            case 36: v = (uint8_t)v; ct = 0; break;
            case 37: v = (int16_t)v; ct = 0; break;
            case 38: v = (uint16_t)v; ct = 0; break;
            case 39: v = (int32_t)v; ct = 0; break;
            case 40: v = (uint32_t)v; ct = 1; break;
            case 41: ct = 2; break;
            case 42: ct = 3; break;
        }
    }

    __device__ static __forceinline__ void ce_apply_binary(uint8_t o, int64_t& lhs, uint8_t& lct, int64_t rhs, uint8_t rct) {
        if (o == 7) { // <<
            if (lct == 0) lhs = (int64_t)(int32_t)((uint32_t)lhs << (rhs & 31));
            else if (lct == 1) lhs = (int64_t)(uint32_t)((uint32_t)lhs << (rhs & 31));
            else lhs = (int64_t)((uint64_t)lhs << (rhs & 63));
            return;
        }
        if (o == 8) { // >>
            if (lct == 0) lhs = (int64_t)((int32_t)lhs >> (rhs & 31));
            else if (lct == 1) lhs = (int64_t)((uint32_t)lhs >> (rhs & 31));
            else if (lct == 2) lhs = lhs >> (rhs & 63);
            else lhs = (int64_t)((uint64_t)lhs >> (rhs & 63));
            return;
        }
        if (o == 18) { lhs = (lhs && rhs) ? 1 : 0; lct = 0; return; }
        if (o == 19) { lhs = (lhs || rhs) ? 1 : 0; lct = 0; return; }
        uint8_t ct = (lct > rct) ? lct : rct;
        if (o == 2 || o == 5 || o == 6 || o == 15 || o == 16 || o == 17) {
            uint64_t ul = (uint64_t)lhs, ur = (uint64_t)rhs, r = 0;
            switch (o) {
                case 2:  r = ul * ur; break;
                case 5:  r = ul + ur; break;
                case 6:  r = ul - ur; break;
                case 15: r = ul & ur; break;
                case 16: r = ul ^ ur; break;
                case 17: r = ul | ur; break;
            }
            if (ct == 0) lhs = (int64_t)(int32_t)r;
            else if (ct == 1) lhs = (int64_t)(uint32_t)r;
            else lhs = (int64_t)r;
            lct = ct;
            return;
        }
        if (o == 3 || o == 4) { // / %
            bool is_div = (o == 3);
            if (ct == 0) {
                int32_t l = (int32_t)lhs, r = (int32_t)rhs;
                if (!r) lhs = 0;
                else if (l == (-2147483647 - 1) && r == -1) lhs = is_div ? (-2147483647LL - 1LL) : 0;
                else lhs = is_div ? (int64_t)(l / r) : (int64_t)(l % r);
            } else if (ct == 1) {
                uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
                lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
            } else if (ct == 2) {
                int64_t l = lhs, r = rhs;
                if (!r) lhs = 0;
                else if (l == (-9223372036854775807LL - 1LL) && r == -1) lhs = is_div ? (-9223372036854775807LL - 1LL) : 0;
                else lhs = is_div ? (l / r) : (l % r);
            } else {
                uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
                lhs = r ? (int64_t)(is_div ? (l / r) : (l % r)) : 0;
            }
            lct = ct;
            return;
        }
        // Comparisons 9..14: < <= > >= == !=
        bool res = false;
        if (ct == 0) {
            int32_t l = (int32_t)lhs, r = (int32_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else if (ct == 1) {
            uint32_t l = (uint32_t)lhs, r = (uint32_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else if (ct == 2) {
            int64_t l = lhs, r = rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        } else {
            uint64_t l = (uint64_t)lhs, r = (uint64_t)rhs;
            switch (o) { case 9: res=l<r; break; case 10: res=l<=r; break; case 11: res=l>r; break; case 12: res=l>=r; break; case 13: res=l==r; break; case 14: res=l!=r; break; }
        }
        lhs = res ? 1 : 0;
        lct = 0;
    }

    __device__ __noinline__ bool check_const_p_range(uint32_t arg_s, uint32_t arg_e, int cdep, int64_t* out_val = nullptr) {
        if (cdep > 48 || arg_s >= arg_e || arg_e - arg_s > 16384) return false;
        while (arg_s + 1 < arg_e && cur.kinds[arg_s] == TK_LPAREN && cur.kinds[arg_e - 1] == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = arg_s; p < arg_e - 1; p++) {
                if (cur.kinds[p] == TK_LPAREN) d++;
                else if (cur.kinds[p] == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { arg_s++; arg_e--; } else break;
        }
        // Single fused scan for top-level `?:`, `||`, `&&`
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = arg_s; p < arg_e; p++) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                }
            }
        }
        // Top-level ternary `C ? T : F`: evaluate C if constant and inspect ONLY the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!check_const_p_range(arg_s, qpos, cdep + 1, &cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { if (out_val) *out_val = cv; return true; }
                return check_const_p_range(qpos + 1, cpos, cdep + 1, out_val);
            }
            return check_const_p_range(cpos + 1, arg_e, cdep + 1, out_val);
        }
        // Top-level short-circuit `||` / `&&` (ITERATIVE O(N) over all segments — avoids O(K^2) on 24-way cpu_feature_enabled!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = arg_s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (check_const_p_range(seg_s, p, cdep + 1, &sv)) {
                    if (want == TK_LOR && sv != 0 && all_pure) { if (out_val) *out_val = 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { if (out_val) *out_val = 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = cur.kinds[q];
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && cur.kinds[q + 1] == TK_LPAREN)) { all_pure = false; break; }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= arg_e) {
                    if (!all_const) return false;
                    if (out_val) *out_val = (want == TK_LOR) ? 0 : 1;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < arg_e) {
                    uint8_t tk = cur.kinds[p];
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
        // Top-level bitwise `& 0` (e.g. `inode->i_flags & S_DAX` when S_DAX == 0 -> 0!)
        {
            int pd = 0, bd = 0, sd = 0;
            for (uint32_t p = arg_s; p < arg_e; p++) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > arg_s) {
                    uint8_t pk = cur.kinds[p - 1];
                    if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                        pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                    if (follows_cast(cur, env, ltabs, arg_s, p)) continue;
                    int64_t rv = 0;
                    if (check_const_p_range(p + 1, arg_e, cdep + 1, &rv) && rv == 0) {
                        bool lhs_pure = true;
                        for (uint32_t q = arg_s; q < p; q++) {
                            uint8_t qk = cur.kinds[q];
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && cur.kinds[q + 1] == TK_LPAREN)) { lhs_pure = false; break; }
                        }
                        if (lhs_pure) { if (out_val) *out_val = 0; return true; }
                    }
                }
            }
        }
        if (arg_s + 1 < arg_e && cur.kinds[arg_s] == TK_BANG) {
            int64_t iv = 0;
            if (check_const_p_range(arg_s + 1, arg_e, cdep + 1, &iv)) {
                if (out_val) *out_val = (iv == 0) ? 1 : 0;
                return true;
            }
            return false;
        }
        for (uint32_t p = arg_s; p < arg_e; p++) {
            uint8_t tk = cur.kinds[p];
            if (tk == TK_IDENT) {
                if (ltabs) {
                    int32_t li = ltabs->find_local_var(cur.src, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                    if (li >= 0) {
                        if (ltabs->locals[li].kind == 3 || ltabs->locals[li].kind == 2 ||
                            (ltabs->locals[li].kind == 0 && ltabs->locals[li].known_kind == 1)) continue;
                        return false;
                    }
                }
                int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
                if (sid >= 0 && (env.syms[sid].kind == SYM_ENUMVAL || env.syms[sid].kind == SYM_TYPEDEF ||
                                 (env.syms[sid].kind == SYM_VAR && (env.syms[sid].sym_flags & SYMF_CONSTEXPR)))) continue;
                if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2 &&
                    p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    int d = 1; p += 2;
                    while (p < arg_e && d > 0) { if (cur.kinds[p] == TK_LPAREN) d++; else if (cur.kinds[p] == TK_RPAREN) d--; p++; }
                    p--; continue;
                }
                if (p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    uint64_t bh = cur.vals[p];
                    if (bh == fnv1a_cstr("__builtin_bswap16") ||
                        bh == fnv1a_cstr("__builtin_bswap32") ||
                        bh == fnv1a_cstr("__builtin_bswap64") ||
                        bh == fnv1a_cstr("__builtin_expect")  ||
                        bh == fnv1a_cstr("__builtin_clz")     ||
                        bh == fnv1a_cstr("__builtin_clzl")    ||
                        bh == fnv1a_cstr("__builtin_clzll")   ||
                        bh == fnv1a_cstr("__builtin_ctz")     ||
                        bh == fnv1a_cstr("__builtin_ctzl")    ||
                        bh == fnv1a_cstr("__builtin_ctzll")   ||
                        bh == fnv1a_cstr("__builtin_popcount") ||
                        bh == fnv1a_cstr("__builtin_popcountl") ||
                        bh == fnv1a_cstr("__builtin_popcountll") ||
                        bh == fnv1a_cstr("__builtin_parity")  ||
                        bh == fnv1a_cstr("__builtin_parityl") ||
                        bh == fnv1a_cstr("__builtin_parityll") ||
                        bh == fnv1a_cstr("__builtin_clrsb")   ||
                        bh == fnv1a_cstr("__builtin_clrsbl")  ||
                        bh == fnv1a_cstr("__builtin_clrsbll") ||
                        bh == fnv1a_cstr("__builtin_abs")     ||
                        bh == fnv1a_cstr("__builtin_labs")    ||
                        bh == fnv1a_cstr("__builtin_llabs")   ||
                        bh == fnv1a_cstr("__builtin_signbit") ||
                        bh == fnv1a_cstr("__builtin_signbitf") ||
                        bh == fnv1a_cstr("__builtin_signbitl")) {
                        continue;
                    }
                    if (bh == fnv1a_cstr("__builtin_classify_type")) {
                        int d = 1; p += 2;
                        while (p < arg_e && d > 0) {
                            if (cur.kinds[p] == TK_LPAREN) d++;
                            else if (cur.kinds[p] == TK_RPAREN) d--;
                            p++;
                        }
                        p--;
                        continue;
                    }
                }
                return false;
            } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                       tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
                if (p + 1 < arg_e && cur.kinds[p + 1] == TK_LPAREN) {
                    int d = 1; p += 2;
                    while (p < arg_e && d > 0) {
                        if (cur.kinds[p] == TK_LPAREN) d++;
                        else if (cur.kinds[p] == TK_RPAREN) d--;
                        p++;
                    }
                    p--;
                }
            } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                       tk == TK_LBRACK || tk == TK_LBRACE || (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
                return false;
            }
        }
        if (out_val) {
            TokCursor ec{cur.ts, arg_s, arg_e, cur.dscr};
            ConstEval cev{ec, env, depth + 1, ltabs};
            *out_val = cev.eval_cond();
            if (ec.pos != arg_e || cev.failed) return false;
        }
        return true;
    }

    __device__ int64_t eval_primary() {
        if (depth > 32) { last_ct = 0; return 0; }
        uint8_t k = cur.kind();
        if (k == TK_TRUE) {
            cur.pos++;
            last_ct = 0;
            return 1;
        }
        if (k == TK_FALSE) {
            cur.pos++;
            last_ct = 0;
            return 0;
        }
        if (k == TK_NULLPTR) {
            cur.pos++;
            last_ct = 3;
            return 0;
        }
        if (k == TK_GENERIC) {
            uint32_t bs = UINT32_MAX, be = UINT32_MAX;
            if (resolve_generic_branch(cur, env, ltabs, depth + 1, bs, be) && bs < be) {
                TokCursor bc{cur.ts, bs, be, cur.dscr};
                ConstEval gev{bc, env, depth + 1, ltabs};
                int64_t gv = gev.eval_cond();
                last_ct = gev.last_ct;
                if (gev.failed) failed = true;
                return gv;
            }
            failed = true;
            last_ct = 0;
            return 0;
        }
        if (k == TK_INT) {
            uint64_t uv = cur.tok_val();
            uint16_t fl = cur.tok_flags();
            cur.pos++;
            last_ct = ce_int_lit_ct(uv, fl);
            return (int64_t)uv;
        }
        if (k == TK_CHAR) {
            int64_t v = (int64_t)cur.tok_val();
            cur.pos++;
            last_ct = 0;
            return v;
        }
        if (k == TK_FLOAT) {
            double dv = 0; uint64_t bits = cur.tok_val();
            memcpy(&dv, &bits, 8);
            cur.pos++;
            last_ct = 2;
            return (int64_t)dv;
        }
        if (k == TK_IDENT) {
            if (ltabs) {
                int32_t li = ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && (ltabs->locals[li].kind == 3 ||
                    (ltabs->locals[li].kind == 0 && ltabs->locals[li].known_kind == 1))) {
                    cur.pos++;
                    int64_t ev = ltabs->locals[li].enum_val;
                    last_ct = ce_enum_ct(ev);
                    return ev;
                }
            }
            uint64_t ih = cur.tok_val();
            if (cur.kind(1) == TK_LPAREN) {
                if (ih == fnv1a_cstr("__builtin_classify_type")) {
                    cur.pos++;
                    uint32_t save_p = cur.pos;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t end_p = (cur.pos > save_p) ? (cur.pos - 1) : save_p;
                    TokCursor tc{cur.ts, save_p + 1, end_p, cur.dscr};
                    uint32_t tid = resolve_expr_type_id(tc, env, ltabs, depth + 1);
                    last_ct = 0;
                    if (tid == UINT32_MAX) {
                        uint32_t fp = save_p + 1;
                        while (fp < end_p && (cur.kinds[fp] == TK_LPAREN || cur.kinds[fp] == TK_PLUS || cur.kinds[fp] == TK_MINUS)) fp++;
                        if (fp < end_p && cur.kinds[fp] == TK_FLOAT) return 8;
                        return 1;
                    }
                    uint8_t tk = env.types[tid].kind;
                    if (tk == TY_VOID) return 0;
                    if (tk == TY_PTR || tk == TY_ARRAY || tk == TY_FUNC || tk == TY_VA_LIST) return 5;
                    if (tk == TY_F32 || tk == TY_F64 || tk == TY_F80) return 8;
                    if (tk == TY_STRUCT) return 12;
                    if (tk == TY_UNION)  return 13;
                    return 1; // int/char/bool/enum/int128
                }
                if (ih == fnv1a_cstr("__builtin_parity") || ih == fnv1a_cstr("__builtin_parityl") || ih == fnv1a_cstr("__builtin_parityll") ||
                    ih == fnv1a_cstr("__builtin_clrsb")  || ih == fnv1a_cstr("__builtin_clrsbl")  || ih == fnv1a_cstr("__builtin_clrsbll")  ||
                    ih == fnv1a_cstr("__builtin_abs")    || ih == fnv1a_cstr("__builtin_labs")    || ih == fnv1a_cstr("__builtin_llabs")) {
                    cur.pos += 2; // consume ident and '('
                    int64_t av = eval_cond();
                    cur.match(TK_RPAREN);
                    last_ct = 0;
                    if (ih == fnv1a_cstr("__builtin_parity"))   return (int64_t)(__popc((unsigned int)(uint32_t)av) & 1);
                    if (ih == fnv1a_cstr("__builtin_parityl") || ih == fnv1a_cstr("__builtin_parityll"))
                        return (int64_t)(__popcll((unsigned long long)(uint64_t)av) & 1);
                    if (ih == fnv1a_cstr("__builtin_clrsb")) {
                        int32_t v = (int32_t)av;
                        uint32_t u = (v < 0) ? ~(uint32_t)v : (uint32_t)v;
                        return u ? (int64_t)(__clz((int)u) - 1) : 31;
                    }
                    if (ih == fnv1a_cstr("__builtin_clrsbl") || ih == fnv1a_cstr("__builtin_clrsbll")) {
                        uint64_t u = (av < 0) ? ~(uint64_t)av : (uint64_t)av;
                        return u ? (int64_t)(__clzll((long long)u) - 1) : 63;
                    }
                    if (ih == fnv1a_cstr("__builtin_abs")) {
                        int32_t v = (int32_t)av;
                        return (v < 0) ? (int64_t)(int32_t)(-(uint32_t)v) : (int64_t)v;
                    }
                    last_ct = 2;
                    return (av < 0) ? (int64_t)(-(uint64_t)av) : av;
                }
                if (ih == fnv1a_cstr("__builtin_signbit") || ih == fnv1a_cstr("__builtin_signbitf") || ih == fnv1a_cstr("__builtin_signbitl")) {
                    cur.pos++;
                    uint32_t save_p = cur.pos;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t end_p = (cur.pos > save_p) ? (cur.pos - 1) : save_p;
                    uint32_t fp = save_p + 1;
                    bool neg = false;
                    while (fp < end_p) {
                        uint8_t fk = cur.kinds[fp];
                        if (fk == TK_LPAREN) { fp++; continue; }
                        if (fk == TK_MINUS) { neg = !neg; fp++; continue; }
                        if (fk == TK_PLUS) { fp++; continue; }
                        break;
                    }
                    last_ct = 0;
                    if (fp < end_p && cur.kinds[fp] == TK_FLOAT) {
                        uint64_t fbits = cur.vals[fp];
                        uint64_t sbit = (fbits >> 63) ^ (neg ? 1ULL : 0ULL);
                        return (int64_t)sbit;
                    }
                    TokCursor fc{cur.ts, save_p + 1, end_p, cur.dscr};
                    ConstEval fev{fc, env, depth + 1, ltabs};
                    int64_t iv = fev.eval_cond();
                    return (iv < 0) ? 1 : 0;
                }
            }
            int32_t sid = tu_find_sym(env, cur.ts->d_src, env.sym_hash, ih, cur.tok_str(), cur.tok_len());
            cur.pos++;
            if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                int64_t ev = env.syms[sid].val;
                last_ct = ce_enum_ct(ev);
                return ev;
            }
            if (sid >= 0 && env.syms[sid].kind == SYM_VAR &&
                (env.syms[sid].sym_flags & SYMF_CONSTEXPR) && env.syms[sid].is_defined &&
                env.syms[sid].section == SEC_RODATA) {
                uint32_t ro_off = (uint32_t)env.syms[sid].val;
                uint32_t ctid   = env.syms[sid].type_id;
                uint8_t  bo = 0u, bw = 0u;
                bool ok_path = true;
                while (cur.pos < cur.end && (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK)) {
                    if (cur.match(TK_DOT)) {
                        if (cur.kind() != TK_IDENT) { ok_path = false; break; }
                        ensure_type_complete(env, cur.ts, ctid, cur.dscr, 0);
                        FieldRec f{}; uint32_t ex = 0u;
                        if (!tu_find_field(env, cur.src, ctid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                            ok_path = false; break;
                        }
                        ro_off += f.offset + ex;
                        ctid = f.type_id;
                        bo = f.bit_offset; bw = f.bit_width;
                        cur.pos++;
                    } else if (cur.match(TK_LBRACK)) {
                        int64_t idx = eval_cond();
                        cur.match(TK_RBRACK);
                        if (ctid >= env.max_types || env.types[ctid].kind != TY_ARRAY || idx < 0 ||
                            (env.types[ctid].is_complete && (uint64_t)idx >= (uint64_t)env.types[ctid].array_len)) {
                            ok_path = false; break;
                        }
                        ctid = env.types[ctid].base;
                        ensure_type_complete(env, cur.ts, ctid, cur.dscr, 0);
                        ro_off += (uint32_t)idx * env.types[ctid].size;
                        bo = 0u; bw = 0u;
                    }
                }
                int64_t cv = 0; double cfv = 0.0; bool cis_f = false; uint8_t cct = 0;
                if (ok_path && read_constexpr_rodata_val(env, ro_off, ctid, bo, bw, cv, cfv, cis_f, cct)) {
                    last_ct = cct;
                    return cv;
                }
                failed = true;
                last_ct = 0;
                return 0;
            }
            if (sid >= 0 && env.syms[sid].kind == SYM_FUNC && env.syms[sid].is_inline_asm == 2 && cur.kind() == TK_LPAREN) {
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                last_ct = 2;
                return (int64_t)((uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32));
            }
            // Consume call args on dead-branch calls (e.g. `__builtin_constant_p(1) ? ... : __fswab16(1)`)!
            if (cur.kind() == TK_LPAREN) {
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            }
            failed = true;
            last_ct = 0;
            return 0;
        }
        if (k == TK_LPAREN) {
            cur.pos++;
            if (is_type_start(cur, env, ltabs)) {
                uint32_t cast_tid = parse_type_name(cur, env, depth + 1, ltabs);
                cur.match(TK_RPAREN);
                int64_t v = eval_unary();
                const TypeRec& t = env.types[cast_tid];
                if (t.kind == TY_BOOL)      { last_ct = 0; return v != 0 ? 1 : 0; }
                if (t.kind == TY_I8)        { last_ct = 0; return (int8_t)v; }
                if (t.kind == TY_U8)        { last_ct = 0; return (uint8_t)v; }
                if (t.kind == TY_I16)       { last_ct = 0; return (int16_t)v; }
                if (t.kind == TY_U16)       { last_ct = 0; return (uint16_t)v; }
                if (t.kind == TY_I32)       { last_ct = 0; return (int32_t)v; }
                if (t.kind == TY_U32)       { last_ct = 1; return (uint32_t)v; }
                if (t.kind == TY_I64)       { last_ct = 2; return v; }
                if (t.kind == TY_U64 || t.kind == TY_PTR) { last_ct = 3; return v; }
                if (t.kind == TY_ENUM)      { last_ct = (t.size >= 8) ? 2 : 0; return (t.size >= 8) ? v : (int32_t)v; }
                last_ct = 2;
                return v;
            }
            int64_t v = eval_cond();
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_SIZEOF || k == TK_ALIGNOF) {
            bool is_al = (k == TK_ALIGNOF);
            uint32_t op_tok = cur.pos;
            bool is_iso_alignof = false;
            if (is_al) {
                const char* as = cur.tok_str();
                uint32_t al_l  = cur.tok_len();
                // Distinguish ISO `_Alignof` / `alignof` from GNU `__alignof` / `__alignof__`
                is_iso_alignof = !(al_l >= 9u && as[0] == '_' && as[1] == '_');
            }
            cur.pos++;
            last_ct = 3; // size_t = unsigned long
            if (cur.kind() == TK_LPAREN) {
                uint32_t save = cur.pos;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t end_p = (cur.pos > save) ? (cur.pos - 1) : save;
                // O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `sizeof(struct { int : (-!!(e)); })` == 0!
                if (!is_al && save + 7 < end_p &&
                    cur.kinds[save + 1] == TK_STRUCT && cur.kinds[save + 2] == TK_LBRACE &&
                    cur.kinds[save + 3] == TK_INT_KW && cur.kinds[save + 4] == TK_COLON &&
                    cur.kinds[save + 5] == TK_LPAREN && cur.kinds[save + 6] == TK_MINUS &&
                    cur.kinds[end_p - 1] == TK_RBRACE) {
                    return 0;
                }
                TokCursor tc{cur.ts, save + 1, end_p, cur.dscr};
                bool arg_is_type = false;
                if (is_iso_alignof && tu_is_pedantic_err(env) && is_type_start(tc, env, ltabs)) {
                    TokCursor tp = tc;
                    parse_type_name(tp, env, depth + 1, ltabs);
                    if (tp.pos == end_p) arg_is_type = true;
                }
                if (is_iso_alignof && !arg_is_type && tu_is_pedantic_err(env) && env.diags) {
                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[op_tok], cur.lens[op_tok],
                                 "ISO C forbids '_Alignof' applied to an expression");
                }
                uint32_t tid = resolve_expr_type_id(tc, env, ltabs, depth + 1);
                if (tid != UINT32_MAX) {
                    ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
                    return is_al ? env.types[tid].align : env.types[tid].size;
                }
                return 8;
            }
            if (is_iso_alignof && tu_is_pedantic_err(env) && env.diags) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[op_tok], cur.lens[op_tok],
                             "ISO C forbids '_Alignof' applied to an expression");
            }
            if (cur.kind() == TK_IDENT) {
                if (ltabs) {
                    int32_t li = ltabs->find_local_var(cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (li >= 0) {
                        uint32_t tid = ltabs->locals[li].type_id;
                        cur.pos++;
                        ensure_type_complete(env, cur.ts, tid, cur.dscr, 0);
                        return is_al ? env.types[tid].align : env.types[tid].size;
                    }
                }
                int32_t sid = tu_find_sym(env, cur.ts->d_src, env.sym_hash, cur.tok_val(), cur.tok_str(), cur.tok_len());
                cur.pos++;
                if (sid >= 0) {
                    uint32_t stid = env.syms[sid].type_id;
                    ensure_type_complete(env, cur.ts, stid, cur.dscr, 0);
                    return is_al ? env.types[stid].align : env.types[stid].size;
                }
            } else if (cur.kind() == TK_STR) {
                // String literal sizeof = decoded code-unit length + 1 (times element size for L/u/U"...")
                uint32_t save_p = cur.pos;
                bool is_w = false, is_u16 = false, is_u32 = false;
                while (cur.kind() == TK_STR) {
                    uint16_t sf = cur.tok_flags();
                    if (sf & TF_CHAR32) is_u32 = true;
                    else if (sf & TF_WIDE) is_w = true;
                    else if (sf & TF_CHAR16) is_u16 = true;
                    cur.pos++;
                }
                cur.pos = save_p;
                uint32_t sz = 1;
                while (cur.kind() == TK_STR) {
                    const char* s = cur.tok_str();
                    uint32_t l = cur.tok_len();
                    uint32_t i = str_lit_prefix_len(s, l, cur.tok_flags());
                    uint32_t end = (l > 0) ? (l - 1) : 0;
                    while (i < end) {
                        if (is_u16) {
                            uint32_t cp = (uint32_t)decode_utf8_or_escape(s, i, end, true);
                            sz += (cp > 0xFFFFu) ? 2u : 1u;
                        } else if (is_w || is_u32) {
                            decode_utf8_or_escape(s, i, end, true);
                            sz++;
                        } else {
                            if (s[i] == '\\') {
                                i++;
                                if (i < end && (s[i] == 'u' || s[i] == 'U')) {
                                    uint32_t cp = (uint32_t)decode_escape_char(s, i, end);
                                    sz += (cp <= 0x7Fu) ? 1u : ((cp <= 0x7FFu) ? 2u : ((cp <= 0xFFFFu) ? 3u : 4u));
                                } else {
                                    decode_escape_char(s, i, end);
                                    sz++;
                                }
                            } else {
                                i++;
                                sz++;
                            }
                        }
                    }
                    cur.pos++;
                }
                uint32_t esz = (is_w || is_u32) ? 4u : (is_u16 ? 2u : 1u);
                return (int64_t)(sz * esz);
            } else {
                cur.pos++;
            }
            return 4;
        }
        if (k == TK_BUILTIN_OFFSETOF) {
            cur.pos++;
            cur.match(TK_LPAREN);
            // Inline fast-path for `__builtin_offsetof(TYPEDEF_IDENT, FIELD_IDENT [ [INT] ])` (avoids parse_type_name!)
            uint32_t tid = 0;
            if (cur.kind() == TK_IDENT && cur.kind(1) == TK_COMMA &&
                tu_lookup_typedef_tid(env, cur.src, cur.tok_val(), cur.tok_str(), cur.tok_len(), tid)) {
                cur.pos += 2u;
            } else if ((cur.kind() == TK_STRUCT || cur.kind() == TK_UNION) &&
                       cur.kind(1) == TK_IDENT && cur.kind(2) == TK_COMMA &&
                       tu_lookup_tag_tid(env, cur.src, cur.tok_val(1), cur.tok_str(1), cur.tok_len(1), tid)) {
                cur.pos += 3u;
            } else {
                tid = parse_type_name(cur, env, depth + 1, ltabs);
                cur.match(TK_COMMA);
            }
            uint32_t total_off = 0;
            uint32_t cur_tid = tid;
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
                if (cur.kind() == TK_DOT) cur.pos++;
                if (cur.kind() == TK_IDENT) {
                    if (!env.types[cur_tid].is_complete) ensure_type_complete(env, cur.ts, cur_tid, cur.dscr, 0);
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                        total_off += f.offset + ex;
                        cur_tid = f.type_id;
                    }
                    cur.pos++;
                } else if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    int64_t idx = eval_cond();
                    cur.match(TK_RBRACK);
                    if (env.types[cur_tid].kind == TY_ARRAY) {
                        cur_tid = env.types[cur_tid].base;
                        if (!env.types[cur_tid].is_complete) ensure_type_complete(env, cur.ts, cur_tid, cur.dscr, 0);
                        total_off += (uint32_t)(idx * env.types[cur_tid].size);
                    }
                } else break;
            }
            cur.match(TK_RPAREN);
            last_ct = 3; // size_t
            return (int64_t)total_off;
        }
        if (k == TK_BUILTIN_CONSTANT_P) {
            cur.pos++;
            int64_t is_c = 1;
            if (cur.kind() == TK_LPAREN) {
                uint32_t arg_s = cur.pos + 1;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
                is_c = check_const_p_range(arg_s, arg_e, 0) ? 1 : 0;
            }
            last_ct = 0;
            return is_c;
        }
        if (k == TK_BUILTIN_TYPES_COMPAT) {
            cur.pos++; cur.match(TK_LPAREN);
            uint32_t ts1 = cur.pos;
            uint32_t t1 = parse_type_name(cur, env, depth + 1, ltabs);
            uint32_t te1 = cur.pos;
            cur.match(TK_COMMA);
            uint32_t ts2 = cur.pos;
            uint32_t t2 = parse_type_name(cur, env, depth + 1, ltabs);
            uint32_t te2 = cur.pos;
            cur.match(TK_RPAREN);
            last_ct = 0;
            bool compat = ty_are_compatible(env, t1, t2) &&
                          (scan_type_ptr_quals(cur, ts1, te1) == scan_type_ptr_quals(cur, ts2, te2));
            return compat ? 1 : 0;
        }
        if (k == TK_BUILTIN_CHOOSE_EXPR) {
            cur.pos++; cur.match(TK_LPAREN);
            int64_t cond = eval_cond();
            cur.match(TK_COMMA);
            auto skip_arg = [&]() {
                int pd = 0, bd = 0, sd = 0;
                while (cur.pos < cur.end) {
                    uint8_t ak = cur.kind();
                    if (ak == TK_LPAREN) pd++;
                    else if (ak == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (ak == TK_LBRACE) bd++;
                    else if (ak == TK_RBRACE) { if (bd > 0) bd--; }
                    else if (ak == TK_LBRACK) sd++;
                    else if (ak == TK_RBRACK) { if (sd > 0) sd--; }
                    else if (ak == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                    cur.pos++;
                }
            };
            int64_t res_v = 0;
            uint8_t res_ct = 0;
            if (cond) {
                res_v = eval_cond(); res_ct = last_ct;
                if (cur.match(TK_COMMA)) skip_arg();
            } else {
                skip_arg();
                if (cur.match(TK_COMMA)) { res_v = eval_cond(); res_ct = last_ct; }
            }
            cur.match(TK_RPAREN);
            last_ct = res_ct;
            return res_v;
        }
        if (k == TK_BUILTIN_EXPECT) {
            cur.pos++;
            cur.match(TK_LPAREN);
            int64_t v = eval_cond();
            uint8_t vct = last_ct;
            if (cur.match(TK_COMMA)) eval_cond();
            cur.match(TK_RPAREN);
            last_ct = vct;
            return v;
        }
        if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64 ||
            k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL ||
            k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL ||
            k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL ||
            k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            cur.pos++;
            cur.match(TK_LPAREN);
            int64_t av = eval_cond();
            cur.match(TK_RPAREN);
            if (k == TK_BUILTIN_BSWAP16) {
                uint16_t u = (uint16_t)av;
                last_ct = 0;
                return (int64_t)(uint16_t)((u >> 8) | (u << 8));
            }
            if (k == TK_BUILTIN_BSWAP32) {
                uint32_t u = (uint32_t)av;
                last_ct = 1;
                return (int64_t)(uint32_t)(((u >> 24) & 0xFFu) | ((u >> 8) & 0xFF00u) |
                                           ((u << 8) & 0xFF0000u) | ((u << 24) & 0xFF000000u));
            }
            if (k == TK_BUILTIN_BSWAP64) {
                uint64_t u = (uint64_t)av;
                uint64_t r = ((u & 0x00000000000000FFULL) << 56) | ((u & 0x000000000000FF00ULL) << 40) |
                             ((u & 0x0000000000FF0000ULL) << 24) | ((u & 0x00000000FF000000ULL) << 8)  |
                             ((u & 0x000000FF00000000ULL) >> 8)  | ((u & 0x0000FF0000000000ULL) >> 24) |
                             ((u & 0x00FF000000000000ULL) >> 40) | ((u & 0xFF00000000000000ULL) >> 56);
                last_ct = 3;
                return (int64_t)r;
            }
            last_ct = 0;
            uint32_t u32 = (uint32_t)av;
            if (k == TK_BUILTIN_CLZ)        return u32 ? __clz((int)u32) : 32;
            if (k == TK_BUILTIN_CLZLL)      return av ? __clzll((long long)(uint64_t)av) : 64;
            if (k == TK_BUILTIN_CTZ)        return u32 ? (__ffs((int)u32) - 1) : 32;
            if (k == TK_BUILTIN_CTZLL)      return av ? (__ffsll((long long)(uint64_t)av) - 1) : 64;
            if (k == TK_BUILTIN_POPCOUNT)   return __popc((unsigned int)u32);
            if (k == TK_BUILTIN_POPCOUNTLL) return __popcll((unsigned long long)(uint64_t)av);
            if (k == TK_BUILTIN_FFS)        return __ffs((int)u32);
            if (k == TK_BUILTIN_FFSLL)      return __ffsll((long long)(uint64_t)av);
        }
        failed = true;
        last_ct = 0;
        return 0;
    }

    __device__ int64_t eval_unary() {
        uint8_t k = cur.kind();
        if (k == TK_PLUS)  { cur.pos++; return eval_unary(); }
        if (k == TK_MINUS) { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(31, v, last_ct); return v; }
        if (k == TK_TILDE) { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(32, v, last_ct); return v; }
        if (k == TK_BANG)  { cur.pos++; int64_t v = eval_unary(); ce_apply_unary(33, v, last_ct); return v; }
        if (k == TK_EXTENSION) { cur.pos++; return eval_unary(); }
        return eval_primary();
    }

    __device__ int64_t eval_prec(int min_prec) {
        int64_t lhs = eval_unary();
        uint8_t lct = last_ct;
        while (cur.pos < cur.end) {
            uint8_t op = cur.kind();
            int prec = 0;
            uint8_t bop = 0;
            switch (op) {
                case TK_STAR:    prec = 10; bop = 2;  break;
                case TK_SLASH:   prec = 10; bop = 3;  break;
                case TK_PERCENT: prec = 10; bop = 4;  break;
                case TK_PLUS:    prec = 9;  bop = 5;  break;
                case TK_MINUS:   prec = 9;  bop = 6;  break;
                case TK_SHL:     prec = 8;  bop = 7;  break;
                case TK_SHR:     prec = 8;  bop = 8;  break;
                case TK_LT:      prec = 7;  bop = 9;  break;
                case TK_LE:      prec = 7;  bop = 10; break;
                case TK_GT:      prec = 7;  bop = 11; break;
                case TK_GE:      prec = 7;  bop = 12; break;
                case TK_EQ:      prec = 6;  bop = 13; break;
                case TK_NE:      prec = 6;  bop = 14; break;
                case TK_AMP:     prec = 5;  bop = 15; break;
                case TK_CARET:   prec = 4;  bop = 16; break;
                case TK_PIPE:    prec = 3;  bop = 17; break;
                case TK_LAND:    prec = 2;  bop = 18; break;
                case TK_LOR:     prec = 1;  bop = 19; break;
                default: prec = 0; break;
            }
            if (prec == 0 || prec < min_prec) break;
            cur.pos++;
            int64_t rhs = eval_prec(prec + 1);
            uint8_t rct = last_ct;
            ce_apply_binary(bop, lhs, lct, rhs, rct);
        }
        last_ct = lct;
        return lhs;
    }

    // Zero-stack inline wrapper for 95% of integer constants (`0`, `-1`, `ENUM`, `A|B`, `1U<<k`, `128*1000`)!
    // Calls __noinline__ try_fast_eval_int_const_full ONLY for complex multi-op/paren expressions!
    __device__ __forceinline__ bool try_fast_eval_int_const(int64_t& out_val, bool allow_smem = true) {
        const uint8_t*  kinds = cur.kinds;
        const uint64_t* tvals = cur.vals;
        uint32_t pos = cur.pos;
        uint32_t end = cur.end;
        if (pos >= end) return false;
        auto is_term = [](uint8_t kt) -> bool {
            return kt == TK_COMMA || kt == TK_RBRACE || kt == TK_SEMI || kt == TK_RBRACK ||
                   kt == TK_RPAREN || kt == TK_COLON || kt == TK_EOF;
        };
        auto eval_atom = [&](uint32_t p, int64_t& v, uint8_t& ct) -> bool {
            uint8_t ak = __ldg(kinds + p);
            if (ak == TK_INT) {
                uint64_t uv = __ldg(tvals + p);
                v = (int64_t)uv;
                ct = ce_int_lit_ct(uv, __ldg(cur.ts->d_flags + p));
                return true;
            }
            if (ak == TK_CHAR) { v = (int64_t)__ldg(tvals + p); ct = 0; return true; }
            if (ak == TK_TRUE) { v = 1; ct = 0; return true; }
            if (ak == TK_FALSE) { v = 0; ct = 0; return true; }
            if (ak == TK_NULLPTR) { v = 0; ct = 3; return true; }
            if (ak == TK_IDENT) {
                int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, __ldg(tvals + p),
                                          cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    v = env.syms[sid].val;
                    ct = ce_enum_ct(v);
                    return true;
                }
            }
            return false;
        };
        uint8_t k0 = __ldg(kinds + pos);
        // 1-token or simple 3-token `A op B` (or chained `A | B | C`!)
        if (k0 == TK_INT || k0 == TK_CHAR || k0 == TK_TRUE || k0 == TK_FALSE || k0 == TK_NULLPTR || k0 == TK_IDENT) {
            uint8_t k1 = (pos + 1u < end) ? __ldg(kinds + pos + 1u) : TK_EOF;
            int64_t v0 = 0; uint8_t ct0 = 0;
            if (is_term(k1)) {
                if (eval_atom(pos, v0, ct0)) { out_val = v0; last_ct = ct0; cur.pos = pos + 1u; return true; }
            } else if ((k1 == TK_PIPE || k1 == TK_AMP || k1 == TK_CARET || k1 == TK_SHL || k1 == TK_SHR ||
                        k1 == TK_PLUS || k1 == TK_MINUS || k1 == TK_STAR || k1 == TK_SLASH) &&
                       pos + 2u < end && is_term((pos + 3u < end) ? __ldg(kinds + pos + 3u) : TK_EOF)) {
                int64_t v1 = 0; uint8_t ct1 = 0;
                if (eval_atom(pos, v0, ct0) && eval_atom(pos + 2u, v1, ct1)) {
                    uint8_t bop = (k1 == TK_STAR) ? 2 : (k1 == TK_SLASH) ? 3 :
                                  (k1 == TK_PLUS) ? 5 : (k1 == TK_MINUS) ? 6 :
                                  (k1 == TK_SHL)  ? 7 : (k1 == TK_SHR)   ? 8 :
                                  (k1 == TK_AMP)  ? 15 : (k1 == TK_CARET) ? 16 : 17;
                    ce_apply_binary(bop, v0, ct0, v1, ct1);
                    out_val = v0; last_ct = ct0;
                    cur.pos = pos + 3u;
                    return true;
                }
            } else if (k1 == TK_PIPE && pos + 2u < end) {
                // Fast chained bitwise OR: `A | B | C | ...` (FFmpeg AV_OPT_FLAG_* / AV_CODEC_PROP_*!)
                if (eval_atom(pos, v0, ct0)) {
                    uint32_t q = pos + 1u;
                    int64_t acc = v0; uint8_t act = ct0;
                    bool ok_or = true;
                    while (q < end && __ldg(kinds + q) == TK_PIPE) {
                        int64_t vn = 0; uint8_t ctn = 0;
                        if (q + 1u >= end || !eval_atom(q + 1u, vn, ctn)) { ok_or = false; break; }
                        ce_apply_binary(17, acc, act, vn, ctn);
                        q += 2u;
                    }
                    if (ok_or && is_term((q < end) ? __ldg(kinds + q) : TK_EOF)) {
                        out_val = acc; last_ct = act; cur.pos = q; return true;
                    }
                }
            }
        } else if ((k0 == TK_MINUS || k0 == TK_TILDE || k0 == TK_BANG) && pos + 1u < end) {
            uint8_t k2 = (pos + 2u < end) ? __ldg(kinds + pos + 2u) : TK_EOF;
            int64_t v0 = 0; uint8_t ct0 = 0;
            if (is_term(k2) && eval_atom(pos + 1u, v0, ct0)) {
                uint8_t uop = (k0 == TK_MINUS) ? 31 : ((k0 == TK_TILDE) ? 32 : 33);
                ce_apply_unary(uop, v0, ct0);
                out_val = v0; last_ct = ct0;
                cur.pos = pos + 2u;
                return true;
            }
        }
        return try_fast_eval_int_const_full(out_val, allow_smem);
    }

    // Zero-recursion iterative fast-path for complex integer constant expressions (e.g. Linux HWEIGHT64/bitmasks)!
    __device__ __noinline__ bool try_fast_eval_int_const_full(int64_t& out_val, bool allow_smem = true) {
        const uint8_t*  kinds = cur.kinds;
        const uint64_t* tvals = cur.vals;
        uint32_t pos = cur.pos;
        uint32_t end = cur.end;
        uint32_t save_pos = pos;

        int64_t  vals_loc[64];
        uint8_t  ops_loc[64];
        uint8_t  vct_loc[64];
        bool     use_smem = allow_smem && env.single_threaded && (env.hot_cache != nullptr);
        int64_t* vals = use_smem ? env.hot_cache->ce_vals : vals_loc;
        uint8_t* ops  = use_smem ? env.hot_cache->ce_ops  : ops_loc;
        uint8_t* vct  = use_smem ? env.hot_cache->ce_vct  : vct_loc;
        int      vsp = 0, osp = 0;
        int      pdepth = 0;
        bool     expect_val = true;
        uint64_t last_td_h = 0, last_ev_h = 0;
        uint8_t  last_td_op = 0;
        int64_t  last_ev_val = 0;

        // Op codes in ops[]:
        //   1 = '('
        //   2..19 = binary ops
        //   30..42 = unary ops (prec 11, right-assoc):
        //     30=U+, 31=U-, 32=U~, 33=U!, 34=BOOL, 35=I8, 36=U8, 37=I16, 38=U16, 39=I32, 40=U32, 41=I64, 42=U64
        auto op_prec = [](uint8_t o) -> int {
            if (o >= 30) return 11;
            switch (o) {
                case 2: case 3: case 4: return 10; // * / %
                case 5: case 6:         return 9;  // + -
                case 7: case 8:         return 8;  // << >>
                case 9: case 10: case 11: case 12: return 7; // < <= > >=
                case 13: case 14:       return 6;  // == !=
                case 15:                return 5;  // &
                case 16:                return 4;  // ^
                case 17:                return 3;  // |
                case 18:                return 2;  // &&
                case 19:                return 1;  // ||
                default:                return 0;
            }
        };
        auto apply_top = [&]() -> bool {
            uint8_t o = ops[--osp];
            if (o >= 30) {
                if (vsp < 1) return false;
                ce_apply_unary(o, vals[vsp - 1], vct[vsp - 1]);
                return true;
            }
            if (vsp < 2) return false;
            int64_t rhs = vals[--vsp];
            uint8_t rct = vct[vsp];
            ce_apply_binary(o, vals[vsp - 1], vct[vsp - 1], rhs, rct);
            return true;
        };

        while (pos < end) {
            uint8_t k = __ldg(kinds + pos);
            if (expect_val) {
                if (k == TK_FLOAT) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    double dv = 0; uint64_t bits = __ldg(tvals + pos);
                    memcpy(&dv, &bits, 8);
                    vals[vsp] = (int64_t)dv;
                    vct[vsp]  = 2;
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_INT) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    uint64_t uv = __ldg(tvals + pos);
                    vals[vsp] = (int64_t)uv;
                    vct[vsp]  = ce_int_lit_ct(uv, __ldg(cur.ts->d_flags + pos));
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_CHAR) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    vals[vsp] = (int64_t)__ldg(tvals + pos);
                    vct[vsp]  = 0;
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_TRUE || k == TK_FALSE || k == TK_NULLPTR) {
                    if (vsp >= 62) { cur.pos = save_pos; return false; }
                    vals[vsp] = (k == TK_TRUE) ? 1 : 0;
                    vct[vsp]  = (k == TK_NULLPTR) ? 3 : 0;
                    vsp++;
                    pos++;
                    expect_val = false;
                    continue;
                }
                if (k == TK_IDENT && (pos + 1 >= end || __ldg(kinds + pos + 1) != TK_LPAREN)) {
                    uint64_t eh = __ldg(tvals + pos);
                    if (eh == last_ev_h && last_ev_h != 0) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        vals[vsp] = last_ev_val;
                        vct[vsp]  = ce_enum_ct(last_ev_val);
                        vsp++;
                        pos++;
                        expect_val = false;
                        continue;
                    }
                    int32_t sid = tu_find_sym(env, cur.src, env.sym_hash, eh, cur.src + __ldg(cur.offs + pos), __ldg(cur.lens + pos));
                    if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        last_ev_h = eh;
                        last_ev_val = env.syms[sid].val;
                        vals[vsp] = last_ev_val;
                        vct[vsp]  = ce_enum_ct(last_ev_val);
                        vsp++;
                        pos++;
                        expect_val = false;
                        continue;
                    }
                    cur.pos = save_pos;
                    return false;
                }
                if (k == TK_SIZEOF && pos + 7 < end &&
                    __ldg(kinds + pos + 1) == TK_LPAREN &&
                    __ldg(kinds + pos + 2) == TK_STRUCT && __ldg(kinds + pos + 3) == TK_LBRACE &&
                    __ldg(kinds + pos + 4) == TK_INT_KW && __ldg(kinds + pos + 5) == TK_COLON &&
                    __ldg(kinds + pos + 6) == TK_LPAREN && __ldg(kinds + pos + 7) == TK_MINUS) {
                    // O(1) BUILD_BUG_ON_ZERO fast-path inside integer constant expressions (e.g. Linux HWEIGHT)!
                    uint32_t rb = cur.ts->d_match ? __ldg(cur.ts->d_match + pos + 3) : UINT32_MAX;
                    if (rb != UINT32_MAX && rb + 1 < end && __ldg(kinds + rb + 1) == TK_RPAREN) {
                        if (vsp >= 62) { cur.pos = save_pos; return false; }
                        vals[vsp] = 0;
                        vct[vsp]  = 3; // size_t
                        vsp++;
                        pos = rb + 2;
                        expect_val = false;
                        continue;
                    }
                }
                if (k == TK_LPAREN) {
                    // O(1) exact __const_hweight64(W) recognizer -> __popcll(W) (crushes Linux core.c 188ms -> 0.3ms!)
                    if (pos + 24 < end &&
                        __ldg(kinds + pos + 1) == TK_LPAREN && __ldg(kinds + pos + 2) == TK_LPAREN &&
                        __ldg(kinds + pos + 3) == TK_LPAREN && __ldg(kinds + pos + 4) == TK_LPAREN &&
                        __ldg(kinds + pos + 5) == TK_UNSIGNED && __ldg(kinds + pos + 6) == TK_INT_KW &&
                        __ldg(kinds + pos + 7) == TK_RPAREN && __ldg(kinds + pos + 8) == TK_LPAREN &&
                        __ldg(kinds + pos + 9) == TK_LPAREN && __ldg(kinds + pos + 10) == TK_BANG &&
                        __ldg(kinds + pos + 11) == TK_BANG && __ldg(kinds + pos + 12) == TK_LPAREN &&
                        __ldg(kinds + pos + 13) == TK_LPAREN) {
                        uint32_t ws = pos + 14;
                        uint32_t q = ws;
                        int pd = 1;
                        while (q < end && q - ws < 256u && pd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN) pd++;
                            else if (qk == TK_RPAREN) pd--;
                            q++;
                        }
                        if (pd == 0 && q > ws + 1) {
                            uint32_t we = q - 1;
                            uint32_t wlen = we - ws;
                            uint32_t hw_end = pos + 64u * wlen + 1421u;
                            if (we + 9 < end && hw_end <= end &&
                                __ldg(kinds + we + 1) == TK_AMP && __ldg(kinds + we + 2) == TK_LPAREN &&
                                __ldg(kinds + we + 3) == TK_INT && __ldg(tvals + we + 3) == 1ULL &&
                                __ldg(kinds + we + 4) == TK_SHL && __ldg(kinds + we + 5) == TK_INT &&
                                __ldg(tvals + we + 5) == 0ULL && __ldg(kinds + we + 6) == TK_RPAREN &&
                                __ldg(kinds + we + 7) == TK_RPAREN && __ldg(kinds + we + 8) == TK_RPAREN &&
                                __ldg(kinds + we + 9) == TK_PLUS &&
                                __ldg(kinds + hw_end - 23) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 22) == TK_SHR && __ldg(kinds + hw_end - 21) == TK_INT && __ldg(tvals + hw_end - 21) == 32ULL &&
                                __ldg(kinds + hw_end - 20) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 19) == TK_SHR && __ldg(kinds + hw_end - 18) == TK_INT && __ldg(tvals + hw_end - 18) == 16ULL &&
                                __ldg(kinds + hw_end - 17) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 16) == TK_SHR && __ldg(kinds + hw_end - 15) == TK_INT && __ldg(tvals + hw_end - 15) == 8ULL &&
                                __ldg(kinds + hw_end - 14) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 13) == TK_AMP && __ldg(kinds + hw_end - 12) == TK_LPAREN &&
                                __ldg(kinds + hw_end - 11) == TK_INT && __ldg(tvals + hw_end - 11) == 1ULL &&
                                __ldg(kinds + hw_end - 10) == TK_SHL && __ldg(kinds + hw_end - 9) == TK_INT && __ldg(tvals + hw_end - 9) == 7ULL &&
                                __ldg(kinds + hw_end - 8) == TK_RPAREN && __ldg(kinds + hw_end - 7) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 6) == TK_RPAREN && __ldg(kinds + hw_end - 5) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 4) == TK_RPAREN && __ldg(kinds + hw_end - 3) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 2) == TK_RPAREN && __ldg(kinds + hw_end - 1) == TK_RPAREN &&
                                __ldg(kinds + hw_end - 23 - wlen) == __ldg(kinds + ws) &&
                                __ldg(kinds + hw_end - 24) == __ldg(kinds + we - 1)) {
                                TokCursor wc{cur.ts, ws, we, cur.dscr};
                                ConstEval wev{wc, env, depth + 1, ltabs};
                                int64_t wv = 0;
                                if (!wev.try_fast_eval_int_const(wv, false)) {
                                    wc.pos = ws;
                                    wv = wev.eval_prec(1);
                                }
                                if (wc.pos == we && vsp < 62) {
                                    vals[vsp] = (int64_t)__popcll((unsigned long long)wv);
                                    vct[vsp]  = 1;
                                    vsp++;
                                    pos = hw_end;
                                    expect_val = false;
                                    continue;
                                }
                            }
                        }
                    }

                    uint8_t nk = (pos + 1 < end) ? __ldg(kinds + pos + 1) : TK_EOF;
                    if (nk == TK_IDENT && pos + 2 < end && __ldg(kinds + pos + 2) == TK_RPAREN) {
                        uint64_t th = __ldg(tvals + pos + 1);
                        if (th == last_td_h && last_td_op != 0) {
                            if (osp >= 62) { cur.pos = save_pos; return false; }
                            ops[osp++] = last_td_op;
                            pos += 3;
                            continue;
                        }
                        uint32_t td_tid = 0;
                        if (tu_lookup_typedef_tid(env, cur.src, th, cur.src + __ldg(cur.offs + pos + 1), __ldg(cur.lens + pos + 1), td_tid)) {
                            const TypeRec& ct = env.types[td_tid];
                            if (ty_is_int(ct)) {
                                uint8_t cop = (ct.kind == TY_BOOL) ? 34 :
                                              (ct.kind == TY_I8)   ? 35 :
                                              (ct.kind == TY_U8)   ? 36 :
                                              (ct.kind == TY_I16)  ? 37 :
                                              (ct.kind == TY_U16)  ? 38 :
                                              (ct.kind == TY_I32)  ? 39 :
                                              (ct.kind == TY_U32)  ? 40 :
                                              (ct.kind == TY_U64)  ? 42 : 41;
                                if (osp >= 62) { cur.pos = save_pos; return false; }
                                last_td_h = th;
                                last_td_op = cop;
                                ops[osp++] = cop;
                                pos += 3;
                                continue;
                            }
                        }
                    }
                    if (nk == TK_UNSIGNED || nk == TK_SIGNED || nk == TK_INT_KW || nk == TK_LONG ||
                        nk == TK_SHORT || nk == TK_CHAR_KW || nk == TK_BOOL || nk == TK_CONST || nk == TK_VOLATILE) {
                        uint32_t q = pos + 1;
                        bool is_u = false, is_sig = false, is_b = false, is_c = false, is_s = false, is_l = false, ok_c = true;
                        while (q < end) {
                            uint8_t ck = __ldg(kinds + q);
                            if (ck == TK_RPAREN) break;
                            if (ck == TK_UNSIGNED) is_u = true;
                            else if (ck == TK_SIGNED) is_sig = true;
                            else if (ck == TK_INT_KW || ck == TK_CONST || ck == TK_VOLATILE) {}
                            else if (ck == TK_BOOL) is_b = true;
                            else if (ck == TK_CHAR_KW) is_c = true;
                            else if (ck == TK_SHORT) is_s = true;
                            else if (ck == TK_LONG) is_l = true;
                            else { ok_c = false; break; }
                            q++;
                        }
                        if (!ok_c || q >= end || __ldg(kinds + q) != TK_RPAREN) {
                            cur.pos = save_pos; return false;
                        }
                        uint8_t cop = is_b ? 34 : (is_c ? ((is_u || (!is_sig && (env.compile_flags & CF_UNSIGNED_CHAR))) ? 36 : 35) : (is_s ? (is_u ? 38 : 37) : (is_l ? (is_u ? 42 : 41) : (is_u ? 40 : 39))));
                        if (osp >= 62) { cur.pos = save_pos; return false; }
                        ops[osp++] = cop;
                        pos = q + 1;
                        continue;
                    }
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = 1;
                    pdepth++;
                    pos++;
                    continue;
                }
                if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = (k == TK_PLUS) ? 30 : ((k == TK_MINUS) ? 31 : ((k == TK_TILDE) ? 32 : 33));
                    pos++;
                    continue;
                }
                if (k == TK_EXTENSION) { pos++; continue; }
                // Any non-pure-int primary (non-enum ident, sizeof, builtin, float, etc.) -> fallback cleanly
                cur.pos = save_pos;
                return false;
            } else {
                if (k == TK_RPAREN) {
                    if (pdepth == 0) break;
                    while (osp > 0 && ops[osp - 1] != 1) {
                        if (!apply_top()) { cur.pos = save_pos; return false; }
                    }
                    if (osp == 0 || ops[osp - 1] != 1) { cur.pos = save_pos; return false; }
                    osp--;
                    pdepth--;
                    pos++;
                    continue;
                }
                uint8_t bop = 0;
                switch (k) {
                    case TK_STAR:    bop = 2;  break;
                    case TK_SLASH:   bop = 3;  break;
                    case TK_PERCENT: bop = 4;  break;
                    case TK_PLUS:    bop = 5;  break;
                    case TK_MINUS:   bop = 6;  break;
                    case TK_SHL:     bop = 7;  break;
                    case TK_SHR:     bop = 8;  break;
                    case TK_LT:      bop = 9;  break;
                    case TK_LE:      bop = 10; break;
                    case TK_GT:      bop = 11; break;
                    case TK_GE:      bop = 12; break;
                    case TK_EQ:      bop = 13; break;
                    case TK_NE:      bop = 14; break;
                    case TK_AMP:     bop = 15; break;
                    case TK_CARET:   bop = 16; break;
                    case TK_PIPE:    bop = 17; break;
                    case TK_LAND:    bop = 18; break;
                    case TK_LOR:     bop = 19; break;
                    default:         bop = 0;  break;
                }
                if (bop != 0) {
                    int pr = op_prec(bop);
                    while (osp > 0 && ops[osp - 1] != 1 && op_prec(ops[osp - 1]) >= pr) {
                        if (!apply_top()) { cur.pos = save_pos; return false; }
                    }
                    if (osp >= 62) { cur.pos = save_pos; return false; }
                    ops[osp++] = bop;
                    pos++;
                    expect_val = true;
                    continue;
                }
                if (pdepth > 0) { cur.pos = save_pos; return false; }
                break;
            }
        }
        if (expect_val || pdepth != 0) { cur.pos = save_pos; return false; }
        while (osp > 0) {
            if (ops[osp - 1] == 1 || !apply_top()) { cur.pos = save_pos; return false; }
        }
        if (vsp != 1) { cur.pos = save_pos; return false; }
        cur.pos = pos;
        out_val = vals[0];
        last_ct = vct[0];
        return true;
    }

    __device__ __forceinline__ void skip_ternary_tokens(bool stop_at_colon) {
        const uint8_t* kinds = cur.kinds;
        uint32_t p = cur.pos, end = cur.end;
        int pd = 0, qd = 0;
        while (p < end) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) { pd++; p++; continue; }
            if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) {
                if (pd == 0) break;
                pd--; p++; continue;
            }
            if (pd == 0) {
                if (k == TK_QUEST) { qd++; p++; continue; }
                if (k == TK_COLON) {
                    if (qd == 0) break;
                    qd--; p++; continue;
                }
                if (!stop_at_colon && (k == TK_COMMA || k == TK_SEMI || k == TK_EOF)) break;
            }
            p++;
        }
        cur.pos = p;
    }

    __device__ int64_t eval_cond() {
        // O(1) fast-path for Linux `const_ilog2(n)`:
        // `(n) < 2 ? 0 : (n) & (1ULL << 63) ? 63 : ... : 1` -> evaluates `n` ONCE + __clzll (~750x faster!)
        {
            const uint8_t*  kinds = cur.kinds;
            const uint64_t* tvals = cur.vals;
            uint32_t p0 = cur.pos, end = cur.end;
            uint32_t slim = (p0 + 48u < end) ? (p0 + 48u) : end;
            int pd = 0;
            uint32_t p_lt = 0u;
            for (uint32_t p = p0; p < slim; p++) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) pd++;
                else if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) { if (pd == 0) break; pd--; }
                else if (pd == 0 && k == TK_LT) { p_lt = p; break; }
                else if (pd == 0 && (k == TK_QUEST || k == TK_COLON || k == TK_COMMA || k == TK_SEMI)) break;
            }
            if (p_lt > p0 && p_lt + 5u < end &&
                __ldg(kinds + p_lt + 1u) == TK_INT && __ldg(tvals + p_lt + 1u) == 2ULL &&
                __ldg(kinds + p_lt + 2u) == TK_QUEST &&
                __ldg(kinds + p_lt + 3u) == TK_INT && __ldg(tvals + p_lt + 3u) == 0ULL &&
                __ldg(kinds + p_lt + 4u) == TK_COLON) {
                uint32_t nlen = p_lt - p0;
                uint32_t p2 = p_lt + 5u;
                if (p2 + nlen + 9u < end &&
                    __ldg(kinds + p2 + nlen + 0u) == TK_AMP &&
                    __ldg(kinds + p2 + nlen + 1u) == TK_LPAREN &&
                    __ldg(kinds + p2 + nlen + 2u) == TK_INT && __ldg(tvals + p2 + nlen + 2u) == 1ULL &&
                    __ldg(kinds + p2 + nlen + 3u) == TK_SHL &&
                    __ldg(kinds + p2 + nlen + 4u) == TK_INT && __ldg(tvals + p2 + nlen + 4u) == 63ULL &&
                    __ldg(kinds + p2 + nlen + 5u) == TK_RPAREN &&
                    __ldg(kinds + p2 + nlen + 6u) == TK_QUEST &&
                    __ldg(kinds + p2 + nlen + 7u) == TK_INT && __ldg(tvals + p2 + nlen + 7u) == 63ULL &&
                    __ldg(kinds + p2 + nlen + 8u) == TK_COLON) {
                    bool same = true;
                    for (uint32_t j = 0; j < nlen; j++) {
                        uint8_t kj = __ldg(kinds + p0 + j);
                        if (kj != __ldg(kinds + p2 + j)) { same = false; break; }
                        if ((kj == TK_IDENT || kj == TK_INT || kj == TK_CHAR) &&
                            __ldg(tvals + p0 + j) != __ldg(tvals + p2 + j)) {
                            same = false; break;
                        }
                    }
                    if (same) {
                        TokCursor ncur{cur.ts, p0, p_lt, cur.dscr};
                        ConstEval nev{ncur, env, depth + 1, ltabs};
                        int64_t nv = nev.eval_cond();
                        uint64_t uv = (uint64_t)nv;
                        int64_t ans = (uv < 2ULL) ? 0LL : (int64_t)(63 - __clzll(uv));
                        cur.pos = p2 + nlen + 9u;
                        skip_ternary_tokens(false);
                        last_ct = 0;
                        return ans;
                    }
                }
            }
        }

        int64_t chosen = 0;
        uint8_t chosen_ct = 0;
        bool has_chosen = false;
        for (int iter = 0; iter < 256; iter++) {
            int64_t c = 0;
            if (!try_fast_eval_int_const(c)) c = eval_prec(1);
            uint8_t cct = last_ct;
            if (!cur.match(TK_QUEST)) {
                last_ct = has_chosen ? chosen_ct : cct;
                return has_chosen ? chosen : c;
            }
            if (c) {
                int64_t t = c;
                uint8_t tct = cct;
                if (cur.kind() != TK_COLON) {
                    depth++;
                    t = (depth <= 40) ? eval_cond() : 0;
                    tct = last_ct;
                    depth--;
                }
                if (!has_chosen) { chosen = t; chosen_ct = tct; has_chosen = true; }
                if (!cur.match(TK_COLON)) {
                    last_ct = chosen_ct;
                    return chosen;
                }
                // Short-circuit: answer is already chosen -> skip remaining dead else/ternary tail in O(1)!
                skip_ternary_tokens(false);
                last_ct = chosen_ct;
                return chosen;
            } else {
                // Condition is FALSE -> skip untaken `then` branch without recursive eval!
                if (cur.kind() != TK_COLON) skip_ternary_tokens(true);
                if (!cur.match(TK_COLON)) {
                    last_ct = 0;
                    return 0;
                }
            }
        }
        last_ct = chosen_ct;
        return chosen;
    }
};

static __device__ __noinline__ int64_t eval_const_expr_lt(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth) {
    ConstEval ev{cur, env, depth + 1, ltabs};
    return ev.eval_cond();
}

static __device__ __noinline__ int64_t parse_const_expr(TokCursor& cur, TuEnv& env, int depth) {
    ConstEval ev{cur, env, depth + 1};
    return ev.eval_cond();
}

static __device__ __noinline__ int64_t parse_const_expr_checked(
    TokCursor& cur, TuEnv& env, int depth, bool& out_failed, const LocalTypedefTable* ltabs)
{
    ConstEval ev{cur, env, depth + 1, ltabs};
    int64_t v = ev.eval_cond();
    out_failed = ev.failed;
    return v;
}

// ============================================================
// Constant Floating-Point / Mixed Expression Evaluator
// (for global float/double initializers and integer casts of float exprs)
// ============================================================
struct ConstFloatVal {
    int64_t ival;
    double  fval;
    uint8_t ict;      // 0=I32, 1=U32, 2=I64, 3=U64
    bool    is_float;
};

struct ConstFloatEval {
    TokCursor& cur;
    TuEnv&     env;
    int        depth;
    const LocalTypedefTable* ltabs = nullptr;
    bool       failed = false;

    __device__ static __forceinline__ double to_double(const ConstFloatVal& v) {
        if (v.is_float) return v.fval;
        if (v.ict == 1 || v.ict == 3) return (double)(uint64_t)v.ival;
        return (double)v.ival;
    }

    __device__ static __forceinline__ bool to_bool(const ConstFloatVal& v) {
        return v.is_float ? (v.fval != 0.0) : (v.ival != 0);
    }

    __device__ static __forceinline__ int64_t to_int64(const ConstFloatVal& v, bool is_unsigned) {
        if (!v.is_float) return v.ival;
        return is_unsigned ? (int64_t)(uint64_t)v.fval : (int64_t)v.fval;
    }

    __device__ __forceinline__ void skip_ternary_tokens(bool stop_at_colon) {
        const uint8_t* kinds = cur.kinds;
        uint32_t p = cur.pos, end = cur.end;
        int pd = 0, qd = 0;
        while (p < end) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) { pd++; p++; continue; }
            if (k == TK_RPAREN || k == TK_RBRACK || k == TK_RBRACE) {
                if (pd == 0) break;
                pd--; p++; continue;
            }
            if (pd == 0) {
                if (k == TK_QUEST) { qd++; p++; continue; }
                if (k == TK_COLON) {
                    if (qd == 0) break;
                    qd--; p++; continue;
                }
                if (!stop_at_colon && (k == TK_COMMA || k == TK_SEMI || k == TK_EOF)) break;
            }
            p++;
        }
        cur.pos = p;
    }

    __device__ ConstFloatVal eval_primary() {
        ConstFloatVal r{0, 0.0, 0, false};
        if (depth > 32) return r;
        uint8_t k = cur.kind();
        if (k == TK_FLOAT) {
            uint64_t bits = cur.tok_val();
            double dv = 0.0;
            memcpy(&dv, &bits, 8);
            cur.pos++;
            r.is_float = true;
            r.fval = dv;
            r.ival = (int64_t)dv;
            return r;
        }
        if (k == TK_INT) {
            uint64_t uv = cur.tok_val();
            uint16_t fl = cur.tok_flags();
            cur.pos++;
            r.ival = (int64_t)uv;
            r.ict  = ConstEval::ce_int_lit_ct(uv, fl);
            return r;
        }
        if (k == TK_CHAR) {
            r.ival = (int64_t)cur.tok_val();
            cur.pos++;
            return r;
        }
        if (k == TK_TRUE)    { r.ival = 1; cur.pos++; return r; }
        if (k == TK_FALSE)   { r.ival = 0; cur.pos++; return r; }
        if (k == TK_NULLPTR) { r.ival = 0; r.ict = 3; cur.pos++; return r; }
        if (k == TK_GENERIC) {
            uint32_t bs = UINT32_MAX, be = UINT32_MAX;
            if (resolve_generic_branch(cur, env, ltabs, depth + 1, bs, be) && bs < be) {
                TokCursor bc{cur.ts, bs, be, cur.dscr};
                ConstFloatEval gfev{bc, env, depth + 1, ltabs};
                ConstFloatVal gr = gfev.eval_cond();
                if (gfev.failed) failed = true;
                return gr;
            }
            failed = true;
            return r;
        }
        if (k == TK_BUILTIN_INF) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            r.is_float = true;
            r.fval = __longlong_as_double(0x7FF0000000000000LL);
            return r;
        }
        if (k == TK_BUILTIN_NAN) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            r.is_float = true;
            r.fval = __longlong_as_double(0x7FF8000000000000LL);
            return r;
        }
        if (k == TK_IDENT) {
            uint64_t ih = cur.tok_val();
            if (cur.kind(1) == TK_LPAREN) {
                // Floating-point compiler builtins: inf, huge_val, nan, fabs, copysign
                if (ih == fnv1a_cstr("__builtin_inf") || ih == fnv1a_cstr("__builtin_inff") ||
                    ih == fnv1a_cstr("__builtin_infl") || ih == fnv1a_cstr("__builtin_huge_val") ||
                    ih == fnv1a_cstr("__builtin_huge_valf") || ih == fnv1a_cstr("__builtin_huge_vall")) {
                    cur.pos++;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    r.is_float = true;
                    r.fval = __longlong_as_double(0x7FF0000000000000LL);
                    return r;
                }
                if (ih == fnv1a_cstr("__builtin_nan") || ih == fnv1a_cstr("__builtin_nanf") ||
                    ih == fnv1a_cstr("__builtin_nanl") || ih == fnv1a_cstr("__builtin_nans") ||
                    ih == fnv1a_cstr("__builtin_nansf") || ih == fnv1a_cstr("__builtin_nansl")) {
                    cur.pos++;
                    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                    r.is_float = true;
                    r.fval = __longlong_as_double(0x7FF8000000000000LL);
                    return r;
                }
                if (ih == fnv1a_cstr("__builtin_fabs") || ih == fnv1a_cstr("__builtin_fabsf") ||
                    ih == fnv1a_cstr("__builtin_fabsl")) {
                    bool is_f32 = (ih == fnv1a_cstr("__builtin_fabsf"));
                    cur.pos += 2; // ident + '('
                    ConstFloatVal av = eval_cond();
                    cur.match(TK_RPAREN);
                    double dv = to_double(av);
                    uint64_t b = (uint64_t)__double_as_longlong(dv) & 0x7FFFFFFFFFFFFFFFULL;
                    dv = __longlong_as_double((long long)b);
                    if (is_f32) dv = (double)(float)dv;
                    r.is_float = true;
                    r.fval = dv;
                    r.ival = (int64_t)dv;
                    return r;
                }
                if (ih == fnv1a_cstr("__builtin_copysign") || ih == fnv1a_cstr("__builtin_copysignf") ||
                    ih == fnv1a_cstr("__builtin_copysignl")) {
                    bool is_f32 = (ih == fnv1a_cstr("__builtin_copysignf"));
                    cur.pos += 2; // ident + '('
                    ConstFloatVal xv = eval_cond();
                    cur.match(TK_COMMA);
                    ConstFloatVal yv = eval_cond();
                    cur.match(TK_RPAREN);
                    uint64_t xb = (uint64_t)__double_as_longlong(to_double(xv)) & 0x7FFFFFFFFFFFFFFFULL;
                    uint64_t yb = (uint64_t)__double_as_longlong(to_double(yv)) & 0x8000000000000000ULL;
                    double dv = __longlong_as_double((long long)(xb | yb));
                    if (is_f32) dv = (double)(float)dv;
                    r.is_float = true;
                    r.fval = dv;
                    r.ival = (int64_t)dv;
                    return r;
                }
            }
            // Check C23 constexpr float/int objects in env.rodata before integer fallback
            {
                int32_t csid = tu_find_sym(env, cur.src, env.sym_hash, ih, cur.tok_str(), cur.tok_len());
                if (csid >= 0 && env.syms[csid].kind == SYM_VAR &&
                    (env.syms[csid].sym_flags & SYMF_CONSTEXPR) && env.syms[csid].is_defined &&
                    env.syms[csid].section == SEC_RODATA) {
                    cur.pos++;
                    uint32_t ro_off = (uint32_t)env.syms[csid].val;
                    uint32_t ctid   = env.syms[csid].type_id;
                    uint8_t  bo = 0u, bw = 0u;
                    bool ok_path = true;
                    while (cur.pos < cur.end && (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK)) {
                        if (cur.match(TK_DOT)) {
                            if (cur.kind() != TK_IDENT) { ok_path = false; break; }
                            ensure_type_complete(env, cur.ts, ctid, cur.dscr, 0);
                            FieldRec f{}; uint32_t ex = 0u;
                            if (!tu_find_field(env, cur.src, ctid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                                ok_path = false; break;
                            }
                            ro_off += f.offset + ex; ctid = f.type_id; bo = f.bit_offset; bw = f.bit_width;
                            cur.pos++;
                        } else if (cur.match(TK_LBRACK)) {
                            int64_t idx = parse_const_expr(cur, env, depth + 1);
                            cur.match(TK_RBRACK);
                            if (ctid >= env.max_types || env.types[ctid].kind != TY_ARRAY || idx < 0 ||
                                (env.types[ctid].is_complete && (uint64_t)idx >= (uint64_t)env.types[ctid].array_len)) {
                                ok_path = false; break;
                            }
                            ctid = env.types[ctid].base;
                            ensure_type_complete(env, cur.ts, ctid, cur.dscr, 0);
                            ro_off += (uint32_t)idx * env.types[ctid].size;
                            bo = 0u; bw = 0u;
                        }
                    }
                    if (ok_path && read_constexpr_rodata_val(env, ro_off, ctid, bo, bw, r.ival, r.fval, r.is_float, r.ict)) {
                        return r;
                    }
                    failed = true;
                    return r;
                }
            }
            // Fall back to integer ConstEval for enum values and integer builtins
            ConstEval cev{cur, env, depth + 1, ltabs};
            r.ival = cev.eval_primary();
            r.ict  = cev.last_ct;
            if (cev.failed) failed = true;
            return r;
        }
        if (k == TK_LPAREN) {
            cur.pos++;
            if (is_type_start(cur, env, ltabs)) {
                uint32_t cast_tid = parse_type_name(cur, env, depth + 1, ltabs);
                cur.match(TK_RPAREN);
                ConstFloatVal v = eval_unary();
                const TypeRec& t = env.types[cast_tid];
                if (t.kind == TY_F32) {
                    double dv = (double)(float)to_double(v);
                    r.is_float = true; r.fval = dv; r.ival = (int64_t)dv;
                    return r;
                }
                if (t.kind == TY_F64 || t.kind == TY_F80) {
                    double dv = to_double(v);
                    r.is_float = true; r.fval = dv; r.ival = (int64_t)dv;
                    return r;
                }
                int64_t iv = to_int64(v, t.is_unsigned != 0 || t.kind == TY_PTR);
                r.is_float = false;
                if (t.kind == TY_BOOL)      { r.ival = to_bool(v) ? 1 : 0; r.ict = 0; }
                else if (t.kind == TY_I8)   { r.ival = (int8_t)iv;   r.ict = 0; }
                else if (t.kind == TY_U8)   { r.ival = (uint8_t)iv;  r.ict = 0; }
                else if (t.kind == TY_I16)  { r.ival = (int16_t)iv;  r.ict = 0; }
                else if (t.kind == TY_U16)  { r.ival = (uint16_t)iv; r.ict = 0; }
                else if (t.kind == TY_I32)  { r.ival = (int32_t)iv;  r.ict = 0; }
                else if (t.kind == TY_U32)  { r.ival = (uint32_t)iv; r.ict = 1; }
                else if (t.kind == TY_I64)  { r.ival = iv;           r.ict = 2; }
                else if (t.kind == TY_U64 || t.kind == TY_PTR) { r.ival = iv; r.ict = 3; }
                else if (t.kind == TY_ENUM) { r.ival = (t.size >= 8) ? iv : (int32_t)iv; r.ict = (t.size >= 8) ? 2 : 0; }
                else                        { r.ival = iv;           r.ict = 2; }
                return r;
            }
            ConstFloatVal v = eval_cond();
            cur.match(TK_RPAREN);
            return v;
        }
        if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
            k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_TYPES_COMPAT ||
            k == TK_BUILTIN_CHOOSE_EXPR || k == TK_BUILTIN_EXPECT ||
            k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64 ||
            k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL ||
            k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL ||
            k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL ||
            k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
            ConstEval cev{cur, env, depth + 1, ltabs};
            r.ival = cev.eval_primary();
            r.ict  = cev.last_ct;
            if (cev.failed) failed = true;
            return r;
        }
        failed = true;
        return r;
    }

    __device__ ConstFloatVal eval_unary() {
        uint8_t k = cur.kind();
        if (k == TK_PLUS)      { cur.pos++; return eval_unary(); }
        if (k == TK_EXTENSION) { cur.pos++; return eval_unary(); }
        if (k == TK_MINUS) {
            cur.pos++;
            ConstFloatVal v = eval_unary();
            if (v.is_float) {
                uint64_t b = (uint64_t)__double_as_longlong(v.fval) ^ 0x8000000000000000ULL;
                v.fval = __longlong_as_double((long long)b);
                v.ival = (int64_t)v.fval;
            } else {
                ConstEval::ce_apply_unary(31, v.ival, v.ict);
            }
            return v;
        }
        if (k == TK_TILDE) {
            cur.pos++;
            ConstFloatVal v = eval_unary();
            if (v.is_float) { v.ival = (int64_t)v.fval; v.is_float = false; v.ict = 2; }
            ConstEval::ce_apply_unary(32, v.ival, v.ict);
            return v;
        }
        if (k == TK_BANG) {
            cur.pos++;
            ConstFloatVal v = eval_unary();
            return { to_bool(v) ? 0 : 1, 0.0, 0, false };
        }
        return eval_primary();
    }

    __device__ ConstFloatVal eval_prec(int min_prec) {
        ConstFloatVal lhs = eval_unary();
        while (cur.pos < cur.end) {
            uint8_t op = cur.kind();
            int prec = 0;
            uint8_t bop = 0;
            switch (op) {
                case TK_STAR:    prec = 10; bop = 2;  break;
                case TK_SLASH:   prec = 10; bop = 3;  break;
                case TK_PERCENT: prec = 10; bop = 4;  break;
                case TK_PLUS:    prec = 9;  bop = 5;  break;
                case TK_MINUS:   prec = 9;  bop = 6;  break;
                case TK_SHL:     prec = 8;  bop = 7;  break;
                case TK_SHR:     prec = 8;  bop = 8;  break;
                case TK_LT:      prec = 7;  bop = 9;  break;
                case TK_LE:      prec = 7;  bop = 10; break;
                case TK_GT:      prec = 7;  bop = 11; break;
                case TK_GE:      prec = 7;  bop = 12; break;
                case TK_EQ:      prec = 6;  bop = 13; break;
                case TK_NE:      prec = 6;  bop = 14; break;
                case TK_AMP:     prec = 5;  bop = 15; break;
                case TK_CARET:   prec = 4;  bop = 16; break;
                case TK_PIPE:    prec = 3;  bop = 17; break;
                case TK_LAND:    prec = 2;  bop = 18; break;
                case TK_LOR:     prec = 1;  bop = 19; break;
                default: prec = 0; break;
            }
            if (prec == 0 || prec < min_prec) break;
            cur.pos++;
            ConstFloatVal rhs = eval_prec(prec + 1);
            if (bop == 18) { // &&
                lhs = { (to_bool(lhs) && to_bool(rhs)) ? 1 : 0, 0.0, 0, false };
                continue;
            }
            if (bop == 19) { // ||
                lhs = { (to_bool(lhs) || to_bool(rhs)) ? 1 : 0, 0.0, 0, false };
                continue;
            }
            if ((lhs.is_float || rhs.is_float) &&
                (bop == 2 || bop == 3 || bop == 5 || bop == 6 || (bop >= 9 && bop <= 14))) {
                double dl = to_double(lhs);
                double dr = to_double(rhs);
                if (bop >= 9 && bop <= 14) {
                    bool cmp = false;
                    switch (bop) {
                        case 9:  cmp = (dl <  dr); break;
                        case 10: cmp = (dl <= dr); break;
                        case 11: cmp = (dl >  dr); break;
                        case 12: cmp = (dl >= dr); break;
                        case 13: cmp = (dl == dr); break;
                        case 14: cmp = (dl != dr); break;
                    }
                    lhs = { cmp ? 1 : 0, 0.0, 0, false };
                } else {
                    double drs = 0.0;
                    switch (bop) {
                        case 2: drs = dl * dr; break;
                        case 3: drs = dl / dr; break;
                        case 5: drs = dl + dr; break;
                        case 6: drs = dl - dr; break;
                    }
                    lhs = { (int64_t)drs, drs, 2, true };
                }
            } else {
                if (lhs.is_float) { lhs.ival = (int64_t)lhs.fval; lhs.is_float = false; lhs.ict = 2; }
                if (rhs.is_float) { rhs.ival = (int64_t)rhs.fval; rhs.is_float = false; rhs.ict = 2; }
                ConstEval::ce_apply_binary(bop, lhs.ival, lhs.ict, rhs.ival, rhs.ict);
            }
        }
        return lhs;
    }

    __device__ ConstFloatVal eval_cond() {
        ConstFloatVal c = eval_prec(1);
        if (!cur.match(TK_QUEST)) return c;
        if (to_bool(c)) {
            ConstFloatVal t = c;
            if (cur.kind() != TK_COLON) {
                depth++;
                t = (depth <= 40) ? eval_cond() : ConstFloatVal{0, 0.0, 0, false};
                depth--;
            }
            if (cur.match(TK_COLON)) skip_ternary_tokens(false);
            return t;
        } else {
            if (cur.kind() != TK_COLON) skip_ternary_tokens(true);
            if (!cur.match(TK_COLON)) return {0, 0.0, 0, false};
            depth++;
            ConstFloatVal f = (depth <= 40) ? eval_cond() : ConstFloatVal{0, 0.0, 0, false};
            depth--;
            return f;
        }
    }
};

static __device__ __noinline__ ConstFloatVal eval_const_float_expr(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth)
{
    ConstFloatEval ev{cur, env, depth + 1, ltabs};
    return ev.eval_cond();
}

