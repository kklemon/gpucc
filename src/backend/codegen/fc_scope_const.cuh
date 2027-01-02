#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::is_kernel_model() const {
    if constexpr (!KERNEL_MODEL) return false;
    return (env->compile_flags & CF_KERNEL_MODEL) != 0;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint8_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::decay_const_mask(uint32_t orig_tid, uint8_t cm) const {
    if (orig_tid < env->max_types && env->types[orig_tid].kind == TY_ARRAY) {
        return (uint8_t)((cm << 1) & 0x3Fu);
    }
    return (uint8_t)(cm & 0x3Fu);
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_err_at(uint32_t tok_pos, const char* msg) {
    if (diag_suppress > 0u) return;
    if (tok_pos >= cur.end) tok_pos = (cur.end > 0u) ? (cur.end - 1u) : 0u;
    uint32_t off = tag_cur_off(__ldg(cur.offs + tok_pos));
    uint32_t len = __ldg(cur.lens + tok_pos);
    tu_emit_diag(*env, DIAG_ERROR, DSTG_CODEGEN, off, len, msg);
    err_code = 1;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_err_slice_at(
    uint32_t tok_pos, const char* pre, const char* s, uint32_t len, const char* suf)
{
    if (diag_suppress > 0u) return;
    if (tok_pos >= cur.end) tok_pos = (cur.end > 0u) ? (cur.end - 1u) : 0u;
    uint32_t off  = tag_cur_off(__ldg(cur.offs + tok_pos));
    uint32_t tlen = __ldg(cur.lens + tok_pos);
    tu_emit_diag_slice(*env, DIAG_ERROR, DSTG_CODEGEN, off, tlen, pre, s, len, suf);
    err_code = 1;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_err_slice_at_off(
    uint32_t pp_off, uint32_t tok_len, const char* pre, const char* s, uint32_t len, const char* suf)
{
    if (diag_suppress > 0u) return;
    tu_emit_diag_slice(*env, DIAG_ERROR, DSTG_CODEGEN, pp_off, tok_len, pre, s, len, suf);
    err_code = 1;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::expect_tok(uint8_t want, const char* msg) {
    if (cur.match(want)) return true;
    emit_err_at(cur.pos, msg);
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::ty_has_const_member(uint32_t tid, int depth) const {
    if (depth > 8 || tid >= env->max_types) return false;
    const TypeRec& t = env->types[tid];
    if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
    for (uint32_t i = 0; i < t.members_count && t.members_start + i < env->max_fields; i++) {
        const FieldRec& f = env->fields[t.members_start + i];
        if ((f.const_mask & 1u) != 0u) return true;
        if (f.type_id < env->max_types) {
            uint8_t fk = env->types[f.type_id].kind;
            if ((fk == TY_STRUCT || fk == TY_UNION) && ty_has_const_member(f.type_id, depth + 1)) return true;
        }
    }
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_readonly_lval(const ExprVal& lv, uint32_t op_tok) {
    bool ro = ((lv.const_mask & 1u) != 0u);
    if (!ro && lv.type_id < env->max_types &&
        (env->types[lv.type_id].kind == TY_STRUCT || env->types[lv.type_id].kind == TY_UNION)) {
        ro = ty_has_const_member(lv.type_id, 0);
    }
    if (!ro) return;
    if ((lv.lval_flags & LVF_MEMBER) && last_member_tok < cur.end) {
        emit_err_slice_at(op_tok, "assignment of member '",
                          cur.src + __ldg(cur.offs + last_member_tok),
                          __ldg(cur.lens + last_member_tok), "' in read-only object");
    } else if (lv.lval_flags & LVF_PARAM) {
        emit_err_at(op_tok, "assignment of read-only parameter");
    } else if (lv.lval_flags & LVF_DEREF) {
        emit_err_at(op_tok, "assignment of read-only location");
    } else {
        emit_err_at(op_tok, "assignment of read-only variable");
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_scalar_cond(uint32_t tid, uint32_t err_tok) {
    if (tid >= env->max_types) return;
    const TypeRec& t = env->types[tid];
    if (ty_is_scalar(t) || t.kind == TY_I128 || t.kind == TY_U128) return;
    if (t.kind == TY_VOID) {
        emit_err_at(err_tok, "void value not ignored: statement requires expression of scalar type");
    } else {
        emit_err_at(err_tok, "used struct type value where scalar is required");
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_ptr_arith_pointee(uint32_t ptr_tid, uint32_t op_tok) {
    if (ptr_tid >= env->max_types || env->types[ptr_tid].kind != TY_PTR) return true;
    uint32_t btid = env->types[ptr_tid].base;
    if (btid >= env->max_types) return true;
    const TypeRec& bt = env->types[btid];
    if (bt.kind == TY_VOID || bt.kind == TY_FUNC) {
        if (tu_is_pedantic_err(*env)) {
            emit_err_at(op_tok, "pointer of type 'void *' used in arithmetic");
            return false;
        }
        return true;
    }
    if (!bt.is_complete) {
        emit_err_at(op_tok, "arithmetic on a pointer to an incomplete type");
        return false;
    }
    return true;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_assign_compat(
    uint32_t ltid, uint8_t lcm, const ExprVal& rhs, uint32_t err_tok, bool is_return, bool is_param_arg)
{
    uint32_t rtid = ty_decay(*env, rhs.type_id);
    if (ltid >= env->max_types || rtid >= env->max_types) return true;
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];
    if (rt.kind == TY_VOID) {
        if (lt.kind == TY_VOID) return true;
        emit_err_at(err_tok, "void value not ignored as it ought to be");
        return false;
    }
    if (lt.kind == TY_STRUCT || lt.kind == TY_UNION || rt.kind == TY_STRUCT || rt.kind == TY_UNION) {
        if (lt.kind == rt.kind &&
            (ty_c99_types_compatible(*env, ltid, rtid) ||
             (lt.is_atomic != rt.is_atomic && lt.members_start == rt.members_start &&
              lt.members_count == rt.members_count && lt.size == rt.size))) return true;
        if (is_param_arg && lt.kind == TY_UNION && lt.is_variadic != 0u) {
            for (uint32_t fi = 0u; fi < lt.members_count && lt.members_start + fi < env->max_fields; fi++) {
                uint32_t mtid = env->fields[lt.members_start + fi].type_id;
                if (mtid < env->max_types) {
                    const TypeRec& mt = env->types[mtid];
                    if (mt.kind == TY_PTR && (rt.kind == TY_PTR || (rhs.lval_flags & LVF_NULL_CONST) != 0u)) return true;
                    if (ty_is_arith(mt) && ty_is_arith(rt)) return true;
                    if (ty_c99_types_compatible(*env, mtid, rtid)) return true;
                }
            }
        }
        emit_err_at(err_tok, is_return ? "incompatible types when returning" : "incompatible types when assigning");
        return false;
    }
    if (rt.kind == TY_NULLPTR) {
        if (lt.kind == TY_PTR || lt.kind == TY_BOOL || lt.kind == TY_NULLPTR) return true;
        emit_err_at(err_tok, "incompatible types: cannot convert 'nullptr_t' to integer/arithmetic type");
        return false;
    }
    if (lt.kind == TY_NULLPTR) {
        if (rt.kind == TY_NULLPTR || (rhs.lval_flags & LVF_NULL_CONST) != 0u) return true;
        emit_err_at(err_tok, is_return ? "incompatible types when returning" : "incompatible types when assigning");
        return false;
    }
    bool larith = ty_is_arith(lt) || lt.kind == TY_I128 || lt.kind == TY_U128;
    bool rarith = ty_is_arith(rt) || rt.kind == TY_I128 || rt.kind == TY_U128;
    if (larith && rarith) return true;
    if (lt.kind == TY_BOOL && rt.kind == TY_PTR) return true;
    if (lt.kind == TY_PTR) {
        if ((rhs.lval_flags & LVF_NULL_CONST) != 0u) return true;
        if (rt.kind == TY_PTR) {
            uint32_t lb = lt.base, rb = rt.base;
            if (lb < env->max_types && rb < env->max_types) {
                uint8_t lbk = env->types[lb].kind, rbk = env->types[rb].kind;
                // Object pointer <-> void* (C99 §6.5.16.1p1)
                if ((lbk == TY_VOID && rbk != TY_FUNC) || (rbk == TY_VOID && lbk != TY_FUNC)) {
                    return true;
                }
                if (ty_c99_types_compatible(*env, lb, rb)) {
                    (void)lcm;
                    return true;
                }
            }
            if (tu_is_pedantic_err(*env)) {
                emit_err_at(err_tok, is_return ? "incompatible pointer types when returning" : "incompatible pointer types in assignment");
                return false;
            }
            return true;
        }
        if (tu_is_pedantic_err(*env)) {
            emit_err_at(err_tok, is_return ? "incompatible pointer types when returning" : "incompatible pointer types in assignment");
            return false;
        }
        return true;
    }
    if (rt.kind == TY_PTR && tu_is_pedantic_err(*env)) {
        emit_err_at(err_tok, is_return ? "incompatible types when returning" : "incompatible types when assigning");
        return false;
    }
    return true;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_binop_types(
    uint8_t op, uint32_t ltid, uint32_t rtid, uint32_t op_tok, uint8_t l_lfl, uint8_t r_lfl)
{
    if (ltid >= env->max_types || rtid >= env->max_types) return true;
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];
    if (lt.kind == TY_NULLPTR || rt.kind == TY_NULLPTR) {
        if (op == TK_EQ || op == TK_NE) {
            if (lt.kind == TY_NULLPTR && rt.kind == TY_NULLPTR) return true;
            if (lt.kind == TY_NULLPTR && (rt.kind == TY_PTR || (r_lfl & LVF_NULL_CONST) != 0u)) return true;
            if (rt.kind == TY_NULLPTR && (lt.kind == TY_PTR || (l_lfl & LVF_NULL_CONST) != 0u)) return true;
        }
        emit_err_at(op_tok, "invalid operands to binary expression");
        return false;
    }
    if (lt.kind == TY_VOID || rt.kind == TY_VOID ||
        lt.kind == TY_STRUCT || rt.kind == TY_STRUCT ||
        lt.kind == TY_UNION || rt.kind == TY_UNION) {
        emit_err_at(op_tok, "invalid operands to binary expression");
        return false;
    }
    bool lp = (lt.kind == TY_PTR), rp = (rt.kind == TY_PTR);
    bool lf = ty_is_float(lt), rf = ty_is_float(rt);
    if (op == TK_PLUS) {
        if (lp && rp) {
            emit_err_at(op_tok, "invalid operands to binary + (have two pointers)");
            return false;
        }
        if (lp) {
            if (rf) { emit_err_at(op_tok, "invalid operands to binary +"); return false; }
            return check_ptr_arith_pointee(ltid, op_tok);
        }
        if (rp) {
            if (lf) { emit_err_at(op_tok, "invalid operands to binary +"); return false; }
            return check_ptr_arith_pointee(rtid, op_tok);
        }
        return true;
    }
    if (op == TK_MINUS) {
        if (lp && rp) {
            if (!ty_c99_types_compatible(*env, lt.base, rt.base)) {
                emit_err_at(op_tok, "invalid operands to binary - (not pointers to compatible types)");
                return false;
            }
            return check_ptr_arith_pointee(ltid, op_tok);
        }
        if (rp && !lp) {
            emit_err_at(op_tok, "invalid operands to binary -");
            return false;
        }
        if (lp) {
            if (rf) { emit_err_at(op_tok, "invalid operands to binary -"); return false; }
            return check_ptr_arith_pointee(ltid, op_tok);
        }
        return true;
    }
    if (op == TK_PERCENT || op == TK_AMP || op == TK_PIPE || op == TK_CARET || op == TK_SHL || op == TK_SHR) {
        if (lp || rp || lf || rf) {
            emit_err_at(op_tok, (op == TK_PERCENT) ? "invalid operands to binary %" :
                                (op == TK_AMP)     ? "invalid operands to binary &" :
                                                     "invalid operands to binary expression");
            return false;
        }
        return true;
    }
    if (op == TK_STAR || op == TK_SLASH) {
        if (lp || rp) {
            emit_err_at(op_tok, "invalid operands to binary expression");
            return false;
        }
        return true;
    }
    if (op >= TK_LT && op <= TK_NE) {
        if ((lp && rf) || (rp && lf)) {
            emit_err_at(op_tok, "invalid operands to binary expression");
            return false;
        }
    }
    return true;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint8_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_typedef_const_mask(uint32_t ts, uint32_t te) const {
    int pd = 0, bd = 0, sd = 0;
    for (uint32_t p = ts; p < te; p++) {
        uint8_t k = __ldg(cur.kinds + p);
        if (k == TK_LPAREN) { pd++; continue; }
        if (k == TK_RPAREN) { if (pd > 0) pd--; continue; }
        if (k == TK_LBRACE) { bd++; continue; }
        if (k == TK_RBRACE) { if (bd > 0) bd--; continue; }
        if (k == TK_LBRACK) { sd++; continue; }
        if (k == TK_RBRACK) { if (sd > 0) sd--; continue; }
        if (pd > 0 || bd > 0 || sd > 0) continue;
        if (k == TK_STAR) break;
        if (k == TK_STRUCT || k == TK_UNION || k == TK_ENUM) { p++; continue; }
        if (k == TK_IDENT) {
            uint64_t h = __ldg(cur.vals + p);
            const char* nm = cur.src + __ldg(cur.offs + p);
            uint32_t nl = __ldg(cur.lens + p);
            for (int32_t i = (int32_t)num_ltypedefs - 1; i >= 0; i--) {
                const LocalTypedefEntry& lt = sc->ltypedefs[i];
                if (lt.hash == h && lt.len == nl &&
                    dev_streq(tu_str_ptr(*env, cur.src, lt.off), lt.len, nm, nl)) {
                    return lt.const_mask & 0x3Fu;
                }
            }
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (sid >= 0 && env->syms[sid].kind == SYM_TYPEDEF) {
                return env->syms[sid].const_mask & 0x3Fu;
            }
        }
    }
    return 0u;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::check_dup_local(uint32_t name_tok, bool is_extern) {
    if (name_tok >= cur.end) return false;
    uint32_t scope_min = (scope_depth > 1u) ? sc->scope_base[scope_depth - 1u] : fn_local_base;
    uint64_t nh = __ldg(cur.vals + name_tok);
    uint32_t no = __ldg(cur.offs + name_tok);
    uint32_t nl = __ldg(cur.lens + name_tok);
    int32_t existing = find_local(nh, cur.src + no, nl);
    if (existing >= 0 && (uint32_t)existing >= scope_min) {
        if (is_extern && sc->locals[existing].kind == 1) return false;
        emit_err_slice_at(name_tok, "redefinition of '", cur.src + no, nl, "'");
        return true;
    }
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::read_constexpr_scalar_from_bytes(
    uint32_t tid, const uint8_t* base, uint32_t cap, uint32_t off, int64_t& out_val) const
{
    if (!base || tid >= env->max_types) return false;
    const TypeRec& t = env->types[tid];
    uint32_t sz = t.size;
    if (sz == 0u || sz > 8u || off + sz > cap) return false;
    if (t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80) return false;
    uint64_t raw = 0ULL;
    for (uint32_t b = 0; b < sz; b++) raw |= ((uint64_t)base[off + b]) << (b * 8u);
    if (t.kind == TY_BOOL) out_val = (raw != 0ULL) ? 1LL : 0LL;
    else if (t.is_unsigned || t.kind == TY_PTR || t.kind == TY_NULLPTR) out_val = (int64_t)raw;
    else if (sz == 1u) out_val = (int64_t)(int8_t)raw;
    else if (sz == 2u) out_val = (int64_t)(int16_t)raw;
    else if (sz == 4u) out_val = (int64_t)(int32_t)raw;
    else out_val = (int64_t)raw;
    return true;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::eval_c23_const_expr(
    uint32_t s, uint32_t e, int64_t& out_val, int depth)
{
    if (depth > 32 || s >= e) return false;
    peel_outer_parens(s, e);
    if (s >= e) return false;
    const uint32_t* dm = cur.ts->d_match;

    // 1. Scan for lowest-precedence top-level operator (?:, ||, &&, |, ^, &, ==/!=, rel, shift, +-, */%)
    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t best_pos = UINT32_MAX;
    int      best_prec = 999;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                continue;
            }
            if (k == TK_RPAREN) { pd--; continue; }
            if (k == TK_RBRACE) { bd--; continue; }
            if (k == TK_RBRACK) { sd--; continue; }
            if (pd != 0 || bd != 0 || sd != 0) continue;
            if (k == TK_COMMA) return false;
            if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; continue; }
            if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; continue; }
            if (qd > 0) continue;
            int pr = binop_prec_of(k);
            if (pr > 0 && p > s) {
                uint8_t pk = __ldg(cur.kinds + p - 1u);
                bool prev_is_val = (pk == TK_INT || pk == TK_CHAR || pk == TK_TRUE || pk == TK_FALSE ||
                                    pk == TK_NULLPTR || pk == TK_IDENT || pk == TK_RPAREN || pk == TK_RBRACK);
                if (prev_is_val && pr <= best_prec) {
                    best_prec = pr;
                    best_pos = p;
                }
            }
        }
    }
    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        int64_t cv = 0;
        if (!eval_c23_const_expr(s, qpos, cv, depth + 1)) return false;
        if (cv != 0) {
            if (qpos + 1u == cpos) { out_val = cv; return true; }
            return eval_c23_const_expr(qpos + 1u, cpos, out_val, depth + 1);
        }
        return eval_c23_const_expr(cpos + 1u, e, out_val, depth + 1);
    }
    if (best_pos != UINT32_MAX) {
        uint8_t op = __ldg(cur.kinds + best_pos);
        int64_t lv = 0, rv = 0;
        if (!eval_c23_const_expr(s, best_pos, lv, depth + 1)) return false;
        if (op == TK_LAND) {
            if (lv == 0) { out_val = 0; return true; }
            if (!eval_c23_const_expr(best_pos + 1u, e, rv, depth + 1)) return false;
            out_val = (rv != 0) ? 1 : 0; return true;
        }
        if (op == TK_LOR) {
            if (lv != 0) { out_val = 1; return true; }
            if (!eval_c23_const_expr(best_pos + 1u, e, rv, depth + 1)) return false;
            out_val = (rv != 0) ? 1 : 0; return true;
        }
        if (!eval_c23_const_expr(best_pos + 1u, e, rv, depth + 1)) return false;
        switch (op) {
            case TK_PLUS:    out_val = lv + rv; return true;
            case TK_MINUS:   out_val = lv - rv; return true;
            case TK_STAR:    out_val = lv * rv; return true;
            case TK_SLASH:   if (rv == 0) return false; out_val = lv / rv; return true;
            case TK_PERCENT: if (rv == 0) return false; out_val = lv % rv; return true;
            case TK_SHL:     out_val = (int64_t)((uint64_t)lv << ((uint64_t)rv & 63u)); return true;
            case TK_SHR:     out_val = lv >> ((uint64_t)rv & 63u); return true;
            case TK_AMP:     out_val = lv & rv; return true;
            case TK_CARET:   out_val = lv ^ rv; return true;
            case TK_PIPE:    out_val = lv | rv; return true;
            case TK_EQ:      out_val = (lv == rv) ? 1 : 0; return true;
            case TK_NE:      out_val = (lv != rv) ? 1 : 0; return true;
            case TK_LT:      out_val = (lv <  rv) ? 1 : 0; return true;
            case TK_LE:      out_val = (lv <= rv) ? 1 : 0; return true;
            case TK_GT:      out_val = (lv >  rv) ? 1 : 0; return true;
            case TK_GE:      out_val = (lv >= rv) ? 1 : 0; return true;
            default: return false;
        }
    }

    // 2. Unary operators & casts
    uint8_t k0 = __ldg(cur.kinds + s);
    if (k0 == TK_PLUS || k0 == TK_MINUS || k0 == TK_TILDE || k0 == TK_BANG) {
        int64_t iv = 0;
        if (!eval_c23_const_expr(s + 1u, e, iv, depth + 1)) return false;
        if (k0 == TK_PLUS) out_val = iv;
        else if (k0 == TK_MINUS) out_val = -iv;
        else if (k0 == TK_TILDE) out_val = ~iv;
        else out_val = (iv == 0) ? 1 : 0;
        return true;
    }
    if (k0 == TK_LPAREN) {
        uint32_t rp = (dm && __ldg(dm + s) != UINT32_MAX && __ldg(dm + s) < e) ? __ldg(dm + s) : UINT32_MAX;
        if (rp != UINT32_MAX && rp + 1u < e) {
            TokCursor tc{cur.ts, s + 1u, rp, cur.dscr};
            LocalTypedefTable lt = get_ltabs();
            uint32_t ctid = parse_local_type_name(tc, 0, &lt);
            if (tc.pos == rp) {
                int64_t iv = 0;
                if (!eval_c23_const_expr(rp + 1u, e, iv, depth + 1)) return false;
                const TypeRec& ct = env->types[ctid];
                if (ct.kind == TY_BOOL) out_val = (iv != 0) ? 1 : 0;
                else if (ct.kind == TY_I8) out_val = (int8_t)iv;
                else if (ct.kind == TY_U8) out_val = (uint8_t)iv;
                else if (ct.kind == TY_I16) out_val = (int16_t)iv;
                else if (ct.kind == TY_U16) out_val = (uint16_t)iv;
                else if (ct.kind == TY_I32) out_val = (int32_t)iv;
                else if (ct.kind == TY_U32) out_val = (uint32_t)iv;
                else out_val = iv;
                return true;
            }
        }
    }

    // 3. Primaries: literals, sizeof/alignof/offsetof, __atomic_always_lock_free, constexpr locals/globals (+ .field / [idx])
    if (s + 1u == e) {
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
        if (k0 == TK_TRUE)  { out_val = 1; return true; }
        if (k0 == TK_FALSE || k0 == TK_NULLPTR) { out_val = 0; return true; }
    }
    if (k0 == TK_GENERIC) {
        TokCursor saved_c = cur;
        cur.pos = s;
        cur.end = e;
        uint32_t ws = UINT32_MAX, we = UINT32_MAX, after = UINT32_MAX;
        diag_suppress++;
        bool ok = resolve_generic_selection(depth + 1, ws, we, after);
        diag_suppress--;
        cur = saved_c;
        if (ok && after == e && ws < we) {
            return eval_c23_const_expr(ws, we, out_val, depth + 1);
        }
        return false;
    }
    if (k0 == TK_SIZEOF || k0 == TK_ALIGNOF || k0 == TK_BUILTIN_OFFSETOF ||
        k0 == TK_BUILTIN_CHOOSE_EXPR || k0 == TK_BUILTIN_TYPES_COMPAT || k0 == TK_BUILTIN_CONSTANT_P) {
        TokCursor ec{cur.ts, s, e, cur.dscr};
        LocalTypedefTable lt = get_ltabs();
        ConstEval ev{ec, *env, 0, &lt};
        out_val = ev.eval_cond();
        return (ec.pos == e && !ev.failed);
    }
    if (k0 == TK_IDENT) {
        uint64_t h = __ldg(cur.vals + s);
        const char* nm = cur.src + __ldg(cur.offs + s);
        uint32_t nl = __ldg(cur.lens + s);
        // __atomic_always_lock_free(size, ptr)
        if (nl == 25u && s + 3u < e && __ldg(cur.kinds + s + 1u) == TK_LPAREN &&
            dev_streq_cstr(nm, 25u, "__atomic_always_lock_free")) {
            uint32_t rp = (dm && __ldg(dm + s + 1u) != UINT32_MAX) ? __ldg(dm + s + 1u) : (e - 1u);
            if (rp == e - 1u) {
                uint32_t comma = UINT32_MAX;
                int pd = 0;
                for (uint32_t p = s + 2u; p < rp; p++) {
                    uint8_t pk = __ldg(cur.kinds + p);
                    if (pk == TK_LPAREN) pd++;
                    else if (pk == TK_RPAREN) pd--;
                    else if (pk == TK_COMMA && pd == 0) { comma = p; break; }
                }
                int64_t szv = 0;
                uint32_t sz_e = (comma != UINT32_MAX) ? comma : rp;
                if (eval_c23_const_expr(s + 2u, sz_e, szv, depth + 1)) {
                    out_val = (szv == 1 || szv == 2 || szv == 4 || szv == 8) ? 1 : 0;
                    return true;
                }
            }
            return false;
        }
        // Local enumval or LVF_CONSTEXPR local (scalar or aggregate/array in .rodata!)
        int32_t li = find_local(h, nm, nl);
        if (li >= 0) {
            const LocalVar& lv = sc->locals[li];
            if (s + 1u == e) {
                if (lv.kind == 3) { out_val = lv.enum_val; return true; }
                if ((sc->local_flags[li] & LVF_CONSTEXPR) != 0u && lv.known_kind == 1) {
                    out_val = lv.enum_val; return true;
                }
                return false;
            }
            if ((sc->local_flags[li] & LVF_CONSTEXPR) != 0u && lv.known_kind == 7 && lv.known_sym_id >= 0) {
                uint32_t cur_tid = lv.type_id;
                uint32_t cur_off = (uint32_t)lv.known_sym_id;
                uint32_t p = s + 1u;
                while (p < e) {
                    uint8_t pk = __ldg(cur.kinds + p);
                    if (pk == TK_DOT && p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_IDENT) {
                        FieldRec f{}; uint32_t ex = 0;
                        if (!tu_find_field(*env, cur.src, cur_tid, __ldg(cur.vals + p + 1u),
                                           cur.src + __ldg(cur.offs + p + 1u), __ldg(cur.lens + p + 1u), f, ex)) return false;
                        cur_off += f.offset + ex;
                        cur_tid = f.type_id;
                        p += 2u;
                    } else if (pk == TK_LBRACK) {
                        uint32_t rb = (dm && __ldg(dm + p) != UINT32_MAX && __ldg(dm + p) < e) ? __ldg(dm + p) : UINT32_MAX;
                        if (rb == UINT32_MAX) return false;
                        int64_t idx = 0;
                        if (!eval_c23_const_expr(p + 1u, rb, idx, depth + 1) || idx < 0) return false;
                        if (cur_tid >= env->max_types || env->types[cur_tid].kind != TY_ARRAY) return false;
                        cur_tid = env->types[cur_tid].base;
                        cur_off += (uint32_t)idx * env->types[cur_tid].size;
                        p = rb + 1u;
                    } else return false;
                }
                return read_constexpr_scalar_from_bytes(cur_tid, env->rodata, env->rodata_cap, cur_off, out_val);
            }
            return false;
        }
        // Global enumval or SYMF_CONSTEXPR global
        int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
        if (sid >= 0) {
            const SymRec& sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL && s + 1u == e) { out_val = sr.val; return true; }
            if (sr.kind == SYM_VAR && (sr.sym_flags & SYMF_CONSTEXPR) != 0u) {
                const uint8_t* sec_buf = (sr.section == SEC_RODATA) ? env->rodata :
                                         (sr.section == SEC_DATA) ? env->data : nullptr;
                uint32_t sec_cap = (sr.section == SEC_RODATA) ? env->rodata_cap :
                                   (sr.section == SEC_DATA) ? env->data_cap : 0u;
                uint32_t cur_tid = sr.type_id;
                uint32_t cur_off = (uint32_t)sr.val;
                uint32_t p = s + 1u;
                while (p < e) {
                    uint8_t pk = __ldg(cur.kinds + p);
                    if (pk == TK_DOT && p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_IDENT) {
                        FieldRec f{}; uint32_t ex = 0;
                        if (!tu_find_field(*env, cur.src, cur_tid, __ldg(cur.vals + p + 1u),
                                           cur.src + __ldg(cur.offs + p + 1u), __ldg(cur.lens + p + 1u), f, ex)) return false;
                        cur_off += f.offset + ex;
                        cur_tid = f.type_id;
                        p += 2u;
                    } else if (pk == TK_LBRACK) {
                        uint32_t rb = (dm && __ldg(dm + p) != UINT32_MAX && __ldg(dm + p) < e) ? __ldg(dm + p) : UINT32_MAX;
                        if (rb == UINT32_MAX) return false;
                        int64_t idx = 0;
                        if (!eval_c23_const_expr(p + 1u, rb, idx, depth + 1) || idx < 0) return false;
                        if (cur_tid >= env->max_types || env->types[cur_tid].kind != TY_ARRAY) return false;
                        cur_tid = env->types[cur_tid].base;
                        cur_off += (uint32_t)idx * env->types[cur_tid].size;
                        p = rb + 1u;
                    } else return false;
                }
                if (sec_buf) return read_constexpr_scalar_from_bytes(cur_tid, sec_buf, sec_cap, cur_off, out_val);
                if (sr.section == SEC_BSS) { out_val = 0; return true; }
            }
        }
    }
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::resolve_typeof_type(
    TokCursor& c, bool strip_quals, int depth, uint8_t* out_cm)
{
    uint64_t pt_to0 = prof ? clock64() : 0ULL;
    uint8_t cm = 0u;
    uint32_t res_tid = TID_I32;
    bool unqual_scalar_only = false;
    if (c.kind() != TK_LPAREN) {
        if (out_cm) *out_cm = 0u;
        return res_tid;
    }
    uint32_t lp = c.pos;
    c.skip_balanced(TK_LPAREN, TK_RPAREN);
    uint32_t in_s = lp + 1u;
    uint32_t in_e = (c.pos > in_s) ? (c.pos - 1u) : in_s;
    if (in_s < in_e) {
        const uint32_t* dm = c.ts->d_match;
        uint32_t ps = in_s, pe = in_e;
        // Peel outer wrapping parens in O(1) via d_match
        while (ps + 1u < pe && __ldg(c.kinds + ps) == TK_LPAREN && __ldg(c.kinds + pe - 1u) == TK_RPAREN) {
            if (dm && __ldg(dm + ps) == pe - 1u) { ps++; pe--; }
            else break;
        }
        bool parsed_ty = false;
        uint8_t pk0 = (ps < pe) ? __ldg(c.kinds + ps) : TK_EOF;
        // O(1) Fast-path 0 (`GPUCC_EXPERIMENTS=parse`): Linux 6.12 `__unqual_scalar_typeof(x)`
        // Exact verification of the 103-token `_Generic((x), char:(char)0, ..., signed long long:(signed long long)0, default:(x))`
        // pattern unwraps straight to `(x)` so Fast-paths 1..5 run in O(1) instead of 11 type-parses + 55 compat checks!
        if ((exp_flags & 1u) && pk0 == TK_GENERIC && ps + 107u < pe &&
            __ldg(c.kinds + ps + 1u) == TK_LPAREN && dm && __ldg(dm + ps + 1u) == pe - 1u) {
            uint32_t c1 = UINT32_MAX;
            for (uint32_t q = ps + 2u; q < pe - 1u; q++) {
                uint8_t qk = __ldg(c.kinds + q);
                if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + q);
                    if (m != UINT32_MAX && m < pe - 1u) { q = m; continue; }
                    break;
                }
                if (qk == TK_COMMA) { c1 = q; break; }
            }
            if (c1 != UINT32_MAX && c1 > ps + 2u) {
                uint32_t elen = c1 - (ps + 2u);
                uint32_t def_s = c1 + 1u + 103u;
                if (def_s + elen == pe - 1u) {
                    static constexpr uint8_t kUnqualPat[103] = {
                        TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_CHAR_KW, TK_COLON, TK_LPAREN, TK_SIGNED,   TK_CHAR_KW, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_SHORT,   TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_SHORT,   TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_SHORT,   TK_COLON, TK_LPAREN, TK_SIGNED,   TK_SHORT,   TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_INT_KW,  TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_INT_KW,  TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_INT_KW,  TK_COLON, TK_LPAREN, TK_SIGNED,   TK_INT_KW,  TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_LONG,    TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_LONG,    TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_LONG,    TK_COLON, TK_LPAREN, TK_SIGNED,   TK_LONG,    TK_RPAREN, TK_INT, TK_COMMA,
                        TK_UNSIGNED, TK_LONG, TK_LONG, TK_COLON, TK_LPAREN, TK_UNSIGNED, TK_LONG, TK_LONG, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_SIGNED,   TK_LONG, TK_LONG, TK_COLON, TK_LPAREN, TK_SIGNED,   TK_LONG, TK_LONG, TK_RPAREN, TK_INT, TK_COMMA,
                        TK_DEFAULT, TK_COLON
                    };
                    bool match_ust = true;
                    for (uint32_t i = 0u; i < 103u; i++) {
                        if (__ldg(c.kinds + c1 + 1u + i) != kUnqualPat[i]) { match_ust = false; break; }
                    }
                    if (match_ust) {
                        for (uint32_t i = 0u; i < elen; i++) {
                            if (__ldg(c.kinds + ps + 2u + i) != __ldg(c.kinds + def_s + i) ||
                                __ldg(c.vals  + ps + 2u + i) != __ldg(c.vals  + def_s + i) ||
                                __ldg(c.lens  + ps + 2u + i) != __ldg(c.lens  + def_s + i)) {
                                match_ust = false; break;
                            }
                        }
                    }
                    if (match_ust) {
                        unqual_scalar_only = true;
                        in_s = ps + 2u; in_e = c1;
                        ps = in_s; pe = in_e;
                        while (ps + 1u < pe && __ldg(c.kinds + ps) == TK_LPAREN && __ldg(c.kinds + pe - 1u) == TK_RPAREN) {
                            if (__ldg(dm + ps) == pe - 1u) { ps++; pe--; }
                            else break;
                        }
                        pk0 = (ps < pe) ? __ldg(c.kinds + ps) : TK_EOF;
                    }
                }
            }
        }
        // O(1) Fast-path 1: `typeof(ident)` (local or global variable/func/enum)
        if (ps + 1u == pe && pk0 == TK_IDENT) {
            uint64_t h = __ldg(c.vals + ps);
            const char* nm = c.src + __ldg(c.offs + ps);
            uint32_t nl = __ldg(c.lens + ps);
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                const LocalVar& lv = sc->locals[li];
                if (lv.kind == 0 || lv.kind == 1 || lv.kind == 4) {
                    res_tid = lv.type_id;
                    cm = sc->local_const_mask[li] & 0x3Fu;
                    parsed_ty = true;
                } else if (lv.kind == 3) {
                    res_tid = lv.type_id ? lv.type_id : TID_I32;
                    cm = 0u;
                    parsed_ty = true;
                }
            } else {
                int32_t sid = find_global_sym_cached(h, nm, nl);
                if (sid >= 0) {
                    const SymRec& sr = env->syms[sid];
                    if (sr.kind == SYM_VAR || sr.kind == SYM_FUNC) {
                        res_tid = sr.type_id;
                        cm = sr.const_mask & 0x3Fu;
                        if (cm == 0u && sr.kind == SYM_VAR && sr.section == SEC_RODATA) cm = 1u;
                        parsed_ty = true;
                    } else if (sr.kind == SYM_ENUMVAL) {
                        res_tid = TID_I32; cm = 0u; parsed_ty = true;
                    }
                }
            }
        }
        // O(1) Fast-path 2: `typeof(*ident)` or `typeof(*(ident))` (Linux `container_of` / `READ_ONCE` / `WRITE_ONCE`!)
        if (!parsed_ty && ps + 1u < pe && pk0 == TK_STAR) {
            uint32_t ds = ps + 1u, de = pe;
            while (ds + 1u < de && __ldg(c.kinds + ds) == TK_LPAREN && __ldg(c.kinds + de - 1u) == TK_RPAREN) {
                if (dm && __ldg(dm + ds) == de - 1u) { ds++; de--; }
                else break;
            }
            if (ds + 1u == de && __ldg(c.kinds + ds) == TK_IDENT) {
                uint64_t h = __ldg(c.vals + ds);
                const char* nm = c.src + __ldg(c.offs + ds);
                uint32_t nl = __ldg(c.lens + ds);
                uint32_t ptid = UINT32_MAX;
                uint8_t pcm = 0u;
                int32_t li = find_local(h, nm, nl);
                if (li >= 0 && (sc->locals[li].kind == 0 || sc->locals[li].kind == 1 || sc->locals[li].kind == 4)) {
                    ptid = sc->locals[li].type_id;
                    pcm = sc->local_const_mask[li] & 0x3Fu;
                } else if (li < 0) {
                    int32_t sid = find_global_sym_cached(h, nm, nl);
                    if (sid >= 0 && env->syms[sid].kind == SYM_VAR) {
                        ptid = env->syms[sid].type_id;
                        pcm = env->syms[sid].const_mask & 0x3Fu;
                        if (pcm == 0u && env->syms[sid].section == SEC_RODATA) pcm = 1u;
                    }
                }
                if (ptid < env->max_types) {
                    const TypeRec& pt = env->types[ptid];
                    if (pt.kind == TY_PTR || pt.kind == TY_ARRAY) {
                        res_tid = pt.base;
                        cm = (pt.kind == TY_ARRAY) ? (pcm & 0x3Fu) : (uint8_t)((pcm >> 1) & 0x3Fu);
                        parsed_ty = true;
                    }
                }
            }
        }
        // O(1) Fast-path 3: `typeof(fn(args...))` (Linux `alloc_hooks`: kmalloc_noprof/kzalloc_noprof -> ZERO arg/inline dry-run!)
        if (!parsed_ty && ps + 2u < pe && pk0 == TK_IDENT && __ldg(c.kinds + ps + 1u) == TK_LPAREN &&
            dm && __ldg(dm + ps + 1u) == pe - 1u) {
            uint64_t h = __ldg(c.vals + ps);
            const char* nm = c.src + __ldg(c.offs + ps);
            uint32_t nl = __ldg(c.lens + ps);
            bool maybe_builtin = (nl == 6u && h == fnv1a_cstr("alloca")) ||
                                 (nl > 7u && nm[0] == '_' && nm[1] == '_' &&
                                  (nm[2] == 'b' || nm[2] == 'a' || nm[2] == 'c' || nm[2] == 's'));
            if (!maybe_builtin) {
                uint32_t ftid = UINT32_MAX;
                int32_t li = find_local(h, nm, nl);
                if (li >= 0 && (sc->locals[li].kind == 0 || sc->locals[li].kind == 1)) {
                    uint32_t lt = sc->locals[li].type_id;
                    if (lt < env->max_types && env->types[lt].kind == TY_PTR) lt = env->types[lt].base;
                    if (lt < env->max_types && env->types[lt].kind == TY_FUNC) ftid = lt;
                } else if (li < 0) {
                    int32_t sid = find_global_sym_cached(h, nm, nl);
                    if (sid >= 0) {
                        const SymRec& sr = env->syms[sid];
                        if (sr.kind == SYM_FUNC && sr.type_id < env->max_types && env->types[sr.type_id].kind == TY_FUNC) {
                            ftid = sr.type_id;
                        } else if (sr.kind == SYM_VAR && sr.type_id < env->max_types) {
                            uint32_t vt = sr.type_id;
                            if (env->types[vt].kind == TY_PTR) vt = env->types[vt].base;
                            if (vt < env->max_types && env->types[vt].kind == TY_FUNC) ftid = vt;
                        }
                    }
                }
                if (ftid != UINT32_MAX) {
                    res_tid = env->types[ftid].base;
                    cm = 0u;
                    parsed_ty = true;
                }
            }
        }
        // O(1) Fast-path 4: `typeof(ident->field)` / `typeof(ident.field)`
        if (!parsed_ty && ps + 3u == pe && pk0 == TK_IDENT &&
            (__ldg(c.kinds + ps + 1u) == TK_ARROW || __ldg(c.kinds + ps + 1u) == TK_DOT) &&
            __ldg(c.kinds + ps + 2u) == TK_IDENT) {
            bool is_arr = (__ldg(c.kinds + ps + 1u) == TK_ARROW);
            uint64_t h = __ldg(c.vals + ps);
            const char* nm = c.src + __ldg(c.offs + ps);
            uint32_t nl = __ldg(c.lens + ps);
            uint32_t btid = UINT32_MAX;
            uint8_t bcm = 0u;
            int32_t li = find_local(h, nm, nl);
            if (li >= 0 && (sc->locals[li].kind == 0 || sc->locals[li].kind == 1 || sc->locals[li].kind == 4)) {
                btid = sc->locals[li].type_id;
                bcm = sc->local_const_mask[li] & 0x3Fu;
            } else if (li < 0) {
                int32_t sid = find_global_sym_cached(h, nm, nl);
                if (sid >= 0 && env->syms[sid].kind == SYM_VAR) {
                    btid = env->syms[sid].type_id;
                    bcm = env->syms[sid].const_mask & 0x3Fu;
                    if (bcm == 0u && env->syms[sid].section == SEC_RODATA) bcm = 1u;
                }
            }
            if (btid < env->max_types) {
                uint32_t agg_tid = btid;
                uint8_t obj_c = bcm & 1u;
                if (is_arr) {
                    if (env->types[agg_tid].kind == TY_PTR || env->types[agg_tid].kind == TY_ARRAY) {
                        obj_c = (env->types[agg_tid].kind == TY_ARRAY) ? (bcm & 1u) : ((bcm >> 1) & 1u);
                        agg_tid = env->types[agg_tid].base;
                    } else agg_tid = UINT32_MAX;
                }
                if (agg_tid < env->max_types && (env->types[agg_tid].kind == TY_STRUCT || env->types[agg_tid].kind == TY_UNION)) {
                    FieldRec f{}; uint32_t ex = 0u;
                    if (find_field_cached(agg_tid, __ldg(c.vals + ps + 2u),
                                          c.src + __ldg(c.offs + ps + 2u), __ldg(c.lens + ps + 2u), f, ex) &&
                        f.bit_width == 0) {
                        res_tid = f.type_id;
                        cm = (uint8_t)(obj_c | (f.const_mask & 0x3Fu));
                        parsed_ty = true;
                    }
                }
            }
        }
        // O(1) Fast-path 5: `typeof(((struct T *)0)->field)` (Linux `container_of` `_Static_assert` RHS!)
        if (!parsed_ty && pe >= ps + 7u && __ldg(c.kinds + pe - 2u) == TK_ARROW && __ldg(c.kinds + pe - 1u) == TK_IDENT) {
            uint32_t bs = ps, be = pe - 2u;
            while (bs + 1u < be && __ldg(c.kinds + bs) == TK_LPAREN && __ldg(c.kinds + be - 1u) == TK_RPAREN) {
                if (dm && __ldg(dm + bs) == be - 1u) { bs++; be--; }
                else break;
            }
            if (bs + 6u == be && __ldg(c.kinds + bs) == TK_LPAREN &&
                (__ldg(c.kinds + bs + 1u) == TK_STRUCT || __ldg(c.kinds + bs + 1u) == TK_UNION) &&
                __ldg(c.kinds + bs + 2u) == TK_IDENT && __ldg(c.kinds + bs + 3u) == TK_STAR &&
                __ldg(c.kinds + bs + 4u) == TK_RPAREN && __ldg(c.kinds + bs + 5u) == TK_INT) {
                uint64_t th = __ldg(c.vals + bs + 2u);
                const char* tnm = c.src + __ldg(c.offs + bs + 2u);
                uint32_t tnl = __ldg(c.lens + bs + 2u);
                uint32_t tag_tid = UINT32_MAX;
                int32_t lti = find_local_tag(th, tnm, tnl);
                if (lti >= 0) tag_tid = sc->ltags[lti].type_id;
                else {
                    int32_t tsid = find_global_tag_cached(th, tnm, tnl);
                    if (tsid >= 0) tag_tid = env->syms[tsid].type_id;
                }
                if (tag_tid < env->max_types && env->types[tag_tid].is_complete) {
                    FieldRec f{}; uint32_t ex = 0u;
                    if (find_field_cached(tag_tid, __ldg(c.vals + pe - 1u),
                                          c.src + __ldg(c.offs + pe - 1u), __ldg(c.lens + pe - 1u), f, ex) &&
                        f.bit_width == 0) {
                        res_tid = f.type_id;
                        cm = f.const_mask & 0x3Fu;
                        parsed_ty = true;
                    }
                }
            }
        }
        if (!parsed_ty) {
            TokCursor tc{c.ts, in_s, in_e, c.dscr};
            LocalTypedefTable lt = get_ltabs();
            uint8_t k0 = tc.kind();
            bool starts_ty = (k0 == TK_ATOMIC || k0 == TK_TYPEOF_UNQUAL || is_type_start(tc, *env, &lt));
            if (starts_ty) {
                uint8_t tcm = 0u;
                uint32_t tid = parse_local_type_name(tc, depth + 1, &lt, &tcm);
                if (tc.pos == in_e) {
                    res_tid = tid;
                    cm = tcm;
                    parsed_ty = true;
                }
            }
        }
        if (!parsed_ty) {
            // Dry-run expression evaluation under diag_suppress + rewind to get exact ExprVal type & const_mask!
            TokCursor saved_cur = cur;
            uint32_t save_a = a.pos, save_r = a.num_relocs;
            bool save_ov = a.overflow;
            cur.pos = in_s;
            cur.end = in_e;
            diag_suppress++;
            ExprVal ev = gen_expr(depth + 1);
            diag_suppress--;
            a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
            cur = saved_cur;
            res_tid = ev.type_id;
            cm = ev.const_mask & 0x3Fu;
        }
    }
    if (strip_quals) {
        res_tid = tu_strip_atomic(*env, res_tid);
        cm &= ~1u;
    } else if (unqual_scalar_only && res_tid < env->max_types) {
        uint32_t base_tid = tu_strip_atomic(*env, res_tid);
        uint8_t rtk = env->types[base_tid].kind;
        if (rtk >= TY_I8 && rtk <= TY_U64) {
            res_tid = base_tid;
            cm &= ~1u;
        } else if (rtk == TY_ENUM) {
            res_tid = env->types[base_tid].is_unsigned ? TID_U32 : TID_I32;
            cm &= ~1u;
        }
    }
    if (out_cm) *out_cm = cm;
    if (prof) { prof->clk_typeof += (clock64() - pt_to0); prof->cnt_typeof++; }
    return res_tid;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::parse_local_type_name(
    TokCursor& c, int depth, LocalTypedefTable* lt, uint8_t* out_cm)
{
    if (depth > 16) { if (out_cm) *out_cm = 0u; return TID_I32; }
    uint32_t ts = c.pos;
    uint16_t fl = 0, al = 0;
    bool make_atom = false;
    uint32_t base_tid = UINT32_MAX;
    uint8_t typeof_cm = 0u;
    // Handle leading qualifiers / _Atomic(T) / _Atomic T / typeof_unqual(...)
    while (c.pos < c.end) {
        uint8_t k = c.kind();
        if (k == TK_CONST) { fl |= SF_CONST; c.pos++; continue; }
        if (k == TK_VOLATILE) { fl |= SF_VOLATILE; c.pos++; continue; }
        if (k == TK_RESTRICT || k == TK_EXTENSION) { c.pos++; continue; }
        if (k == TK_ATTRIBUTE || is_c23_attr(c)) {
            skip_all_attrs(c, *env, fl, al, nullptr, nullptr, nullptr, lt);
            continue;
        }
        if (k == TK_IDENT) {
            uint64_t ih = c.tok_val();
            if (ih == decl_attr_hash::H_SEG_GS) { fl |= SF_SEG_GS; c.pos++; continue; }
            if (ih == decl_attr_hash::H_SEG_FS) { fl |= SF_SEG_FS; c.pos++; continue; }
        }
        if (k == TK_ATOMIC) {
            c.pos++;
            if (c.kind() == TK_LPAREN) {
                c.pos++;
                uint32_t inner = parse_local_type_name(c, depth + 1, lt, &typeof_cm);
                c.match(TK_RPAREN);
                base_tid = tu_make_atomic(*env, inner);
                continue;
            }
            make_atom = true;
            continue;
        }
        if (k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL) {
            c.pos++;
            base_tid = resolve_typeof_type(c, k == TK_TYPEOF_UNQUAL, depth + 1, &typeof_cm);
            continue;
        }
        break;
    }
    if (base_tid == UINT32_MAX) {
        uint8_t bk = c.kind();
        if ((bk == TK_STRUCT || bk == TK_UNION) && c.kind(1) == TK_IDENT && c.kind(2) != TK_LBRACE) {
            uint64_t th = __ldg(c.vals + c.pos + 1u);
            const char* tnm = c.src + __ldg(c.offs + c.pos + 1u);
            uint32_t tnl = __ldg(c.lens + c.pos + 1u);
            uint32_t cand_tid = UINT32_MAX;
            int32_t lti = find_local_tag(th, tnm, tnl);
            if (lti >= 0) cand_tid = sc->ltags[lti].type_id;
            else {
                int32_t tsid = find_global_tag_cached(th, tnm, tnl);
                if (tsid >= 0) cand_tid = env->syms[tsid].type_id;
            }
            if (cand_tid < env->max_types && env->types[cand_tid].is_complete) {
                base_tid = cand_tid;
                c.pos += 2u;
            }
        }
        if (base_tid == UINT32_MAX) {
            uint16_t p_fl = 0;
            base_tid = parse_type_specifiers(c, *env, p_fl, al, depth + 1, lt);
            fl |= p_fl;
        }
        // Trailing _Atomic qualifier (`int _Atomic`)
        while (c.pos < c.end && (c.kind() == TK_ATOMIC || c.kind() == TK_CONST || c.kind() == TK_VOLATILE || c.kind() == TK_RESTRICT)) {
            if (c.kind() == TK_ATOMIC) make_atom = true;
            else if (c.kind() == TK_CONST) fl |= SF_CONST;
            c.pos++;
        }
    }
    if (base_tid != UINT32_MAX && (fl & (SF_SEG_GS | SF_SEG_FS))) {
        if (base_tid < env->max_types && !env->types[base_tid].is_complete &&
            (env->types[base_tid].kind == TY_STRUCT || env->types[base_tid].kind == TY_UNION)) {
            ensure_type_complete(*env, c.ts, base_tid, c.dscr, 0);
        }
        base_tid = tu_make_addr_space(*env, base_tid, (fl & SF_SEG_GS) ? 1 : 2);
    }
    if (make_atom) base_tid = tu_make_atomic(*env, base_tid);
    uint32_t dummy = UINT32_MAX;
    uint32_t res = parse_declarator(c, *env, base_tid, dummy, true, depth + 1, lt);
    if (out_cm) {
        uint8_t btd = (uint8_t)(find_typedef_const_mask(ts, c.pos) | typeof_cm);
        *out_cm = compute_decl_const_mask(c.kinds, ts, c.pos, btd);
        if (fl & SF_CONST) {
            // If no stars, bit 0 is const
            if (res < env->max_types && env->types[res].kind != TY_PTR) *out_cm |= 1u;
        }
    }
    return res;
}

// Fast SMEM-cached short-circuit evaluator for `__builtin_types_compatible_p(...)` (`||`/`&&`)
// Crushes Linux `container_of` `_Static_assert` from 1.65M clocks -> ~2K clocks with 100% exact C semantics!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_eval_types_compat_fast(
    uint32_t s, uint32_t e, int64_t& out_val)
{
    peel_outer_parens(s, e);
    if (s >= e || __ldg(cur.kinds + s) != TK_BUILTIN_TYPES_COMPAT) return false;
    const uint32_t* dm = cur.ts->d_match;
    LocalTypedefTable lt = get_ltabs();

    auto eval_one_compat = [&](uint32_t cs, uint32_t ce, int64_t& res) -> bool {
        peel_outer_parens(cs, ce);
        if (cs + 3u >= ce || __ldg(cur.kinds + cs) != TK_BUILTIN_TYPES_COMPAT ||
            __ldg(cur.kinds + cs + 1u) != TK_LPAREN) return false;
        uint32_t rp = (dm && __ldg(dm + cs + 1u) != UINT32_MAX) ? __ldg(dm + cs + 1u) : UINT32_MAX;
        if (rp != ce - 1u) return false;
        // Find top-level comma separating T1 and T2
        uint32_t comma = UINT32_MAX;
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = cs + 2u; p < rp; p++) {
            uint8_t pk = __ldg(cur.kinds + p);
            if (pk == TK_LPAREN || pk == TK_LBRACE || pk == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < rp) { p = m; continue; } }
                if (pk == TK_LPAREN) pd++; else if (pk == TK_LBRACE) bd++; else sd++;
            } else if (pk == TK_RPAREN) pd--;
            else if (pk == TK_RBRACE) bd--;
            else if (pk == TK_RBRACK) sd--;
            else if (pk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) { comma = p; break; }
        }
        if (comma == UINT32_MAX || comma <= cs + 2u || comma + 1u >= rp) return false;
        TokCursor c1{cur.ts, cs + 2u, comma, cur.dscr};
        uint32_t t1 = parse_local_type_name(c1, 0, &lt);
        if (c1.pos != comma) return false;
        TokCursor c2{cur.ts, comma + 1u, rp, cur.dscr};
        uint32_t t2 = parse_local_type_name(c2, 0, &lt);
        if (c2.pos != rp) return false;
        bool compat = ty_are_compatible(*env, t1, t2) &&
                      (scan_type_ptr_quals(cur, cs + 2u, comma) == scan_type_ptr_quals(cur, comma + 1u, rp));
        res = compat ? 1LL : 0LL;
        return true;
    };

    // Check for top-level `||` or `&&` chain of `__builtin_types_compatible_p` clauses
    uint32_t p = s;
    uint8_t chain_op = 0u;
    int pd = 0, bd = 0, sd = 0;
    uint32_t seg_s = s;
    while (p <= e) {
        bool at_end = (p == e);
        uint8_t k = at_end ? TK_EOF : __ldg(cur.kinds + p);
        if (!at_end) {
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1u; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                p++; continue;
            }
            if (k == TK_RPAREN) { pd--; p++; continue; }
            if (k == TK_RBRACE) { bd--; p++; continue; }
            if (k == TK_RBRACK) { sd--; p++; continue; }
            if (pd != 0 || bd != 0 || sd != 0) { p++; continue; }
        }
        if (at_end || k == TK_LOR || k == TK_LAND) {
            if (!at_end) {
                if (chain_op == 0u) chain_op = k;
                else if (chain_op != k) return false; // mixed || and && -> fallback
            }
            int64_t cv = 0;
            if (!eval_one_compat(seg_s, p, cv)) return false;
            if (at_end) { out_val = cv; return true; }
            if (chain_op == TK_LOR && cv != 0) { out_val = 1LL; return true; } // short-circuit!
            if (chain_op == TK_LAND && cv == 0) { out_val = 0LL; return true; }
            seg_s = p + 1u;
            p++;
            continue;
        }
        p++;
    }
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::eval_strict_int_const_expr(
    uint32_t s, uint32_t e, int64_t& out_val)
{
    if (s >= e) return false;
    if (try_eval_types_compat_fast(s, e, out_val)) return true;
    const uint32_t* dm = cur.ts->d_match;
    bool needs_c23_eval = false;
    bool has_quest = false;
    bool has_suspect_ident = false;
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cur.kinds + p);
        if (k == TK_QUEST) { has_quest = true; continue; }
        if (k == TK_TRUE || k == TK_FALSE || k == TK_NULLPTR) { needs_c23_eval = true; continue; }
        if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
            (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_COMMA ||
            k == TK_LBRACE || k == TK_RBRACE || k == TK_ARROW || k == TK_ASM) {
            return false;
        }
        if (k == TK_DOT || k == TK_LBRACK || k == TK_RBRACK) {
            // Only valid inside a strict ICE when indexing/accessing a constexpr object!
            if (needs_c23_eval) continue;
            return false;
        }
        if (k == TK_GENERIC || k == TK_BUILTIN_CHOOSE_EXPR ||
            k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
            k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P) {
            if (k == TK_GENERIC || k == TK_BUILTIN_CHOOSE_EXPR) needs_c23_eval = true;
            if (p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_LPAREN) {
                uint32_t m = UINT32_MAX;
                if (dm) m = __ldg(dm + p + 1u);
                if (m == UINT32_MAX || m >= e) {
                    int d = 1; uint32_t q = p + 2u;
                    while (q < e && d > 0) {
                        uint8_t tk = __ldg(cur.kinds + q);
                        if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) d--;
                        q++;
                    }
                    m = q - 1u;
                }
                if (k == TK_SIZEOF) {
                    for (uint32_t q = p + 2u; q < m; q++) {
                        if (__ldg(cur.kinds + q) == TK_IDENT) {
                            int32_t vli = find_local(__ldg(cur.vals + q), cur.src + __ldg(cur.offs + q), __ldg(cur.lens + q));
                            if (vli >= 0 && (sc->locals[vli].kind == 4 || (sc->locals[vli].kind == 2 && sc->locals[vli].rbp_off != 0))) return false;
                        }
                    }
                }
                p = m;
                continue;
            }
            // `sizeof ident` (unparenthesized)
            if (p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_IDENT) {
                if (k == TK_SIZEOF) {
                    int32_t vli = find_local(__ldg(cur.vals + p + 1u), cur.src + __ldg(cur.offs + p + 1u), __ldg(cur.lens + p + 1u));
                    if (vli >= 0 && (sc->locals[vli].kind == 4 || (sc->locals[vli].kind == 2 && sc->locals[vli].rbp_off != 0))) return false;
                }
                p++; continue;
            }
            return false;
        }
        if (k == TK_IDENT) {
            // Allow tag name after struct/union/enum (e.g. `(unsigned long)((struct kernel_siginfo *)0)`)
            // and field name after '.' on constexpr object
            if (p > s) {
                uint8_t pk = __ldg(cur.kinds + p - 1u);
                if (pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) continue;
                if (pk == TK_DOT && needs_c23_eval) continue;
            }
            uint64_t h = __ldg(cur.vals + p);
            const char* nm = cur.src + __ldg(cur.offs + p);
            uint32_t nl = __ldg(cur.lens + p);
            if (nl == 25u && p + 1u < e && __ldg(cur.kinds + p + 1u) == TK_LPAREN &&
                dev_streq_cstr(nm, 25u, "__atomic_always_lock_free")) {
                needs_c23_eval = true;
                if (dm) {
                    uint32_t m = __ldg(dm + p + 1u);
                    if (m != UINT32_MAX && m < e) { p = m; continue; }
                }
                continue;
            }
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                if (sc->locals[li].kind == 3 || sc->locals[li].kind == 2) continue;
                if ((sc->local_flags[li] & LVF_CONSTEXPR) != 0u) { needs_c23_eval = true; continue; }
                has_suspect_ident = true;
                continue;
            }
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (sid >= 0 && (env->syms[sid].kind == SYM_ENUMVAL || env->syms[sid].kind == SYM_TYPEDEF)) continue;
            if (sid >= 0 && env->syms[sid].kind == SYM_VAR && (env->syms[sid].sym_flags & SYMF_CONSTEXPR) != 0u) {
                needs_c23_eval = true;
                continue;
            }
            has_suspect_ident = true;
            continue;
        }
    }
    if (has_suspect_ident && !has_quest) return false;
    if (needs_c23_eval && !has_suspect_ident) {
        return eval_c23_const_expr(s, e, out_val, 0);
    }
    TokCursor ec{cur.ts, s, e, cur.dscr};
    LocalTypedefTable lt = get_ltabs();
    ConstEval ev{ec, *env, 0, &lt};
    out_val = ev.eval_cond();
    return (ec.pos == e && !ev.failed);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::memo_idx(uint32_t s, uint32_t e) const {
    return ((s * 2654435761u) ^ (e * 40503u)) & 255u;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::bump_const_memo() {
    const_memo_epoch++;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::register_const_local(uint32_t idx) {
    has_any_const_local = true;
    const_local_gen++;
    const_memo_epoch++;
    const_local_bloom |= (1ULL << (sc->locals[idx].name_hash & 63u));
    if (num_const_locals < 64u) sc->const_local_list[num_const_locals++] = (uint16_t)idx;
    else num_const_locals = 65u; // overflow sentinel -> scan locals[]
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::invalidate_mutated_locals(uint32_t s, uint32_t e) {
    if (!has_any_const_local || num_locals == 0 || s >= e) return;
    uint64_t pt0 = prof ? clock64() : 0ULL;
    // Fast O(k) invalidation in non-kernel C99 builds (C99 doesn't rely on cross-loop mutable local const folding!)
    // Preserve immutable C23 constexpr locals (LVF_CONSTEXPR)!
    if (!is_kernel_model()) {
        uint32_t w = 0;
        uint64_t keep_bloom = 0ULL;
        bool any_kept = false;
        if (num_const_locals <= 64u) {
            for (uint32_t i = 0; i < num_const_locals; i++) {
                uint32_t li = sc->const_local_list[i];
                if (li < num_locals && sc->locals[li].known_kind == 1) {
                    if ((sc->local_flags[li] & LVF_CONSTEXPR) != 0u) {
                        sc->const_local_list[w++] = (uint16_t)li;
                        keep_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
                        any_kept = true;
                    } else {
                        sc->locals[li].known_kind = 0;
                    }
                }
            }
            num_const_locals = w;
        } else {
            for (uint32_t i = 0; i < num_locals; i++) {
                if (sc->locals[i].known_kind == 1) {
                    if ((sc->local_flags[i] & LVF_CONSTEXPR) != 0u) {
                        keep_bloom |= (1ULL << (sc->locals[i].name_hash & 63u));
                        any_kept = true;
                    } else {
                        sc->locals[i].known_kind = 0;
                    }
                }
            }
            if (!any_kept) num_const_locals = 0;
        }
        has_any_const_local = any_kept;
        const_local_bloom = keep_bloom;
        const_memo_epoch++;
        if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
        return;
    }
    if constexpr (KERNEL_MODEL) {
    // Kernel mode: verify at least one known_kind==1 local is still live + build 64-bit hash bloom filter & exact live signature!
    bool any_k1 = false;
    uint64_t cl_bloom = 0ULL;
    uint32_t live_k1_sig = 0x811c9dc5u;
    if (num_const_locals <= 64u) {
        uint32_t w = 0;
        for (uint32_t i = 0; i < num_const_locals; i++) {
            uint32_t li = sc->const_local_list[i];
            if (li < num_locals && sc->locals[li].known_kind == 1) {
                sc->const_local_list[w++] = (uint16_t)li;
                cl_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
                live_k1_sig = (live_k1_sig ^ (li + 1u)) * 16777619u;
                any_k1 = true;
            }
        }
        num_const_locals = w;
    } else {
        for (uint32_t i = 0; i < num_locals; i++) {
            if (sc->locals[i].known_kind == 1) {
                cl_bloom |= (1ULL << (sc->locals[i].name_hash & 63u));
                live_k1_sig = (live_k1_sig ^ (i + 1u)) * 16777619u;
                any_k1 = true;
            }
        }
    }
    if (!any_k1) {
        has_any_const_local = false;
        if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
        return;
    }
    // Amortized O(N) scan: skip tokens already scanned for this exact live known_kind==1 set (survives push/pop_scope)!
    uint32_t lim = (e - s > 4096u) ? (s + 4096u) : e;
    uint32_t scan_s = s;
    if (last_inval_gen == live_k1_sig && last_inval_end > s) {
        if (last_inval_end >= lim) {
            if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
            return;
        }
        scan_s = last_inval_end;
    }
    last_inval_gen = live_k1_sig;
    last_inval_end = lim;
    if (prof) prof->toks_inval += (lim - scan_s);
    bool any_cleared = false;
    for (uint32_t p = scan_s; p < lim; p++) {
        if (__ldg(cur.kinds + p) == TK_IDENT) {
            uint8_t pk = (p > s) ? __ldg(cur.kinds + p - 1) : 0;
            uint8_t nk = (p + 1 < lim) ? __ldg(cur.kinds + p + 1) : 0;
            bool mut = (pk == TK_AMP || pk == TK_INC || pk == TK_DEC) ||
                       (nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN));
            if (mut) {
                uint64_t vh = __ldg(cur.vals + p);
                if (((cl_bloom >> (vh & 63u)) & 1ULL) == 0ULL) continue;
                int32_t li = find_local(vh, cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                if (li >= 0 && sc->locals[li].known_kind == 1 && (sc->local_flags[li] & LVF_CONSTEXPR) == 0u) {
                    sc->locals[li].known_kind = 0;
                    any_cleared = true;
                }
            }
        }
    }
    if (any_cleared) const_memo_epoch++;
    if (prof) { prof->clk_inval += (clock64() - pt0); prof->cnt_inval++; }
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::alloc_stack(uint32_t size, uint32_t align) {
    if (align < 8) align = 8;
    if (align > 16u && par_in_chunk) par_chunk_abort = true;
    if (align > max_frame_align && align <= 4096u && (align & (align - 1u)) == 0u) max_frame_align = align;
    if (size == 0) size = 8;
    frame_used = (int32_t)(((uint32_t)frame_used + size + align - 1u) & ~(align - 1u));
    if (frame_used > max_frame_used) max_frame_used = frame_used;
    return -frame_used;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::alloc_stack_escaped(uint32_t size, uint32_t align) {
    if constexpr (!KERNEL_MODEL) {
        if (cf_opt_level(env->compile_flags) >= 2u && max_frame_used < 24576) {
            if (frame_used < max_frame_used) frame_used = max_frame_used;
            int32_t s = alloc_stack(size, align);
            if (max_frame_used > escaped_frame_hwm && max_frame_used < 24576) escaped_frame_hwm = max_frame_used;
            return s;
        }
    }
    return alloc_stack(size, align);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::local_addr_taken_ahead(
    uint32_t start_p, uint64_t nh, uint32_t nl) const
{
    if constexpr (KERNEL_MODEL) {
        (void)start_p; (void)nh; (void)nl;
        return false;
    }
    if (cf_opt_level(env->compile_flags) < 2u || scope_depth < 2u ||
        frame_used >= max_frame_used || max_frame_used >= 24576) {
        return false;
    }
    uint32_t scan_lim = start_p + 128u;
    if (scan_lim > cur.end) scan_lim = cur.end;
    int bdep = 0;
    for (uint32_t sp = start_p; sp < scan_lim; sp++) {
        uint8_t sk = __ldg(cur.kinds + sp);
        if (sk == TK_LBRACE) { bdep++; continue; }
        if (sk == TK_RBRACE) { if (bdep == 0) break; bdep--; continue; }
        if (sk == TK_AMP) {
            uint32_t np = sp + 1u;
            while (np < scan_lim && __ldg(cur.kinds + np) == TK_LPAREN) np++;
            if (np < scan_lim && __ldg(cur.kinds + np) == TK_IDENT &&
                __ldg(cur.vals + np) == nh && __ldg(cur.lens + np) == nl) {
                uint32_t ap = np + 1u;
                while (ap < scan_lim && __ldg(cur.kinds + ap) == TK_RPAREN) ap++;
                uint8_t ak = (ap < scan_lim) ? __ldg(cur.kinds + ap) : TK_EOF;
                if (ak != TK_ARROW && ak != TK_LBRACK) return true;
            }
        }
    }
    return false;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::tag_cur_off(uint32_t off) const {
    if (pch_ts && cur.ts == pch_ts && !(off & 0xC0000000u)) return off | 0x40000000u;
    return off;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::add_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval, uint8_t known_kind, int32_t known_sym_id) {
    if (num_locals < FC_MAX_LOCALS) {
        uint32_t idx = num_locals++;
        uint32_t b = (uint32_t)(nh & 255u);
        LocalVar& lv = sc->locals[idx];
        lv.name_hash    = nh;
        lv.name_off     = tag_cur_off(no);
        lv.name_len     = nl;
        lv.type_id      = tid;
        lv.rbp_off      = rbp_off;
        lv.kind         = kind;
        lv.known_kind   = known_kind;
        if (known_kind == 1) register_const_local(idx);
        if (kind == 0 && known_kind == 4 && known_sym_id >= 0) has_any_cleanup = true;
        lv.prev_local   = local_hash_ptr[b];
        lv.known_sym_id = known_sym_id;
        lv.enum_val     = eval;
        sc->local_const_mask[idx] = 0u;
        sc->local_vol_mask[idx]   = 0u;
        sc->local_flags[idx]      = 0u;
        local_hash_ptr[b] = (int16_t)idx;
        if (cf_has_full_debug(env->compile_flags) && inline_depth == 0u && nl > 0u && (kind == 0u || kind == 1u)) {
            const char* nm_p = tu_str_ptr(*env, cur.ts->d_src, lv.name_off);
            bool is_synth = (nl >= 2u && nm_p && nm_p[0] == '_' && nm_p[1] == '_');
            if (!is_synth && sc->num_dbg_vars < FuncScratch::FC_MAX_DBG_VARS) {
                DbgLocalVar& dv = sc->dbg_vars[sc->num_dbg_vars++];
                dv.name_off    = lv.name_off;
                dv.name_len    = nl;
                dv.type_id     = tid;
                dv.rbp_off     = rbp_off;
                dv.decl_loc    = (lv.name_off & 0x80000000u)
                    ? ((cur.pos < cur.end) ? tag_cur_off(__ldg(cur.offs + cur.pos)) : 0u)
                    : lv.name_off;
                dv.kind        = (kind == 1u) ? (uint8_t)DBG_VAR_STATIC_SYM : (uint8_t)DBG_VAR_STACK_LOCAL;
                dv.reg_dwarf   = 0xFFu;
                dv.const_mask  = 0u;
                dv.scope_depth = (uint8_t)(scope_depth > 255u ? 255u : (scope_depth > 0u ? scope_depth : 1u));
                dv.const_val   = (known_kind == 1u) ? eval : 0LL;
            }
        }
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::has_cleanup_in(uint32_t target) const {
    if (!has_any_cleanup) return false;
    for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
        if (sc->locals[i].kind == 0 && sc->locals[i].known_kind == 4 && sc->locals[i].known_sym_id >= 0) return true;
    }
    return false;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_cleanups_down_to(uint32_t target) {
    for (int32_t i = (int32_t)num_locals - 1; i >= (int32_t)target; i--) {
        const LocalVar& lv = sc->locals[i];
        if (lv.kind == 0 && lv.known_kind == 4 && lv.known_sym_id >= 0) {
            uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
            a.lea(RAX, RBP, lv.rbp_off, lsz);
            int32_t tmp = alloc_stack(8, 8);
            a.mov_mr64(RBP, tmp, RAX);
            a.mov_rr64(R11, RSP);
            a.sub_ri64(RSP, 16);
            a.and_ri64(RSP, -16);
            a.mov_mr64(RSP, 0, R11);
            a.mov_rm64(RDI, RBP, tmp);
            a.call_sym((uint32_t)lv.known_sym_id);
            a.mov_rm64(RSP, RSP, 0);
        }
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_vla_restore_down_to_scope(uint32_t target_scope) {
    if (num_vla_sp == 0) return;
    int32_t restore_slot = 0;
    for (int32_t i = (int32_t)num_vla_sp - 1; i >= 0; i--) {
        if (sc->vla_scope[i] > target_scope) restore_slot = sc->vla_sp_slots[i];
        else break;
    }
    if (restore_slot != 0) a.mov_rm64(RSP, RBP, restore_slot);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::push_scope() {
    if (scope_depth < FC_MAX_SCOPES) {
        sc->scope_base[scope_depth] = num_locals;
        sc->ltypedef_base[scope_depth] = num_ltypedefs;
        sc->ltag_base[scope_depth] = num_ltags;
        sc->scope_frame_base[scope_depth] = frame_used;
        sc->scope_label_base[scope_depth] = num_labels;
        scope_depth++;
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::pop_scope(bool run_cleanups, bool reclaim_frame) {
    if (scope_depth > 0) {
        scope_depth--;
        uint32_t target = sc->scope_base[scope_depth];
        if (run_cleanups && !stmt_terminated && has_cleanup_in(target)) {
            emit_cleanups_down_to(target);
        }
        if (num_vla_sp > 0 && sc->vla_scope[num_vla_sp - 1] > scope_depth) {
            if (run_cleanups && !stmt_terminated) emit_vla_restore_down_to_scope(scope_depth);
            while (num_vla_sp > 0 && sc->vla_scope[num_vla_sp - 1] > scope_depth) num_vla_sp--;
        }
        bool popped_const = false;
        while (num_locals > target) {
            num_locals--;
            if (sc->locals[num_locals].known_kind == 1) popped_const = true;
            uint32_t b = (uint32_t)(sc->locals[num_locals].name_hash & 255u);
            local_hash_ptr[b] = sc->locals[num_locals].prev_local;
        }
        if (popped_const) const_memo_epoch++;
        num_ltypedefs = sc->ltypedef_base[scope_depth];
        num_ltags = sc->ltag_base[scope_depth];
        while (num_local_labels > 0u && sc->local_labels[num_local_labels - 1u].scope_depth > scope_depth) {
            num_local_labels--;
        }
        if (reclaim_frame && scope_depth >= 1u &&
            num_labels == sc->scope_label_base[scope_depth]) {
            int32_t target_frame = sc->scope_frame_base[scope_depth];
            if constexpr (!KERNEL_MODEL) {
                if (cf_opt_level(env->compile_flags) >= 2u &&
                    escaped_frame_hwm > target_frame && escaped_frame_hwm < 24576) {
                    target_frame = escaped_frame_hwm;
                }
            }
            if (frame_used > target_frame) {
                frame_used = target_frame;
                if constexpr (!KERNEL_MODEL) {
                    for (int d = 0; d < 4; d++) {
                        if (lv_addr_slots[d] < -frame_used) lv_addr_slots[d] = 0;
                    }
                }
            }
        }
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::declare_local_label(
    uint64_t h, uint32_t off, uint32_t len)
{
    if (num_local_labels < FC_MAX_LOCAL_LABELS) {
        uint32_t lid = 0x80000000u | (++next_local_lbl_id);
        sc->local_labels[num_local_labels++] = {h, tag_cur_off(off), len, scope_depth, lid};
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::resolve_label_scope_id(
    uint64_t h, const char* nm, uint32_t len) const
{
    for (int32_t i = (int32_t)num_local_labels - 1; i >= 0; i--) {
        const LocalLabelRec& llr = sc->local_labels[i];
        if (llr.hash == h && llr.len == len &&
            dev_streq(tu_str_ptr(*env, cur.src, llr.off), llr.len, nm, len)) {
            return llr.label_id;
        }
    }
    return cur_inline_id;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline LocalTypedefTable FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::get_ltabs() const {
    return {sc->ltypedefs, num_ltypedefs, sc->locals, local_hash_ptr, env};
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_local_tag(uint64_t h, const char* nm, uint32_t len) const {
    for (int32_t i = (int32_t)num_ltags - 1; i >= 0; i--) {
        const LocalTagEntry& lt = sc->ltags[i];
        if (lt.hash == h && lt.len == len &&
            dev_streq(tu_str_ptr(*env, cur.src, lt.off), lt.len, nm, len)) {
            return i;
        }
    }
    return -1;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::add_local_tag(uint64_t h, uint32_t off, uint32_t len, uint32_t tid, uint8_t kind) {
    if (num_ltags < FC_MAX_LTAGS) {
        sc->ltags[num_ltags++] = {h, tag_cur_off(off), len, tid, kind, {0, 0, 0}};
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_local(uint64_t h, const char* /*nm*/, uint32_t len) const {
    int32_t i = (int32_t)local_hash_ptr[(uint32_t)(h & 255u)];
    while (i >= 0) {
        const LocalVar& lv = sc->locals[i];
        if (lv.name_hash == h && lv.name_len == len) {
            return i;
        }
        i = (int32_t)lv.prev_local;
    }
    return -1;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_global_sym_cached(uint64_t h, const char* nm, uint32_t nl) const {
    SymCacheEntry& ce = sym_cache_ptr[(uint32_t)h & sym_cache_mask];
    if (ce.epoch == cache_epoch && ce.sid >= 0 && ce.name_hash == h && ce.name_len == nl) return ce.sid;
    int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, h, nm, nl);
    if (sid >= 0) { ce.name_hash = h; ce.name_len = nl; ce.sid = sid; ce.epoch = cache_epoch; }
    return sid;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_global_tag_cached(uint64_t h, const char* nm, uint32_t nl) const {
    uint64_t th = h ^ 0x9E3779B97F4A7C15ULL;
    uint32_t tlen = nl | 0x80000000u;
    SymCacheEntry& ce = sym_cache_ptr[(uint32_t)th & sym_cache_mask];
    if (ce.epoch == cache_epoch && ce.sid >= 0 && ce.name_hash == th && ce.name_len == tlen) return ce.sid;
    int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->tag_hash, h, nm, nl);
    if (sid >= 0) { ce.name_hash = th; ce.name_len = tlen; ce.sid = sid; ce.epoch = cache_epoch; }
    return sid;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_field_cached(uint32_t agg_tid, uint64_t h, const char* nm, uint32_t nl,
                                                  FieldRec& out_f, uint32_t& out_ex) const {
    FieldCacheEntry& fe = field_cache_ptr[(((agg_tid * 2654435761u) ^ (uint32_t)h) & field_cache_mask)];
    if (fe.pad == cache_epoch && fe.agg_tid == agg_tid && fe.name_hash == h && fe.name_len == nl) {
        out_f = fe.field; out_ex = fe.extra_off; return true;
    }
    if (tu_find_field(*env, cur.ts->d_src, agg_tid, h, nm, nl, out_f, out_ex)) {
        fe.agg_tid = agg_tid; fe.name_len = nl; fe.extra_off = out_ex; fe.pad = cache_epoch; fe.name_hash = h; fe.field = out_f;
        return true;
    }
    return false;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ inline bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::is_local_or_global_type_start() const {
    uint8_t k0 = cur.kind();
    // O(1) fast-reject for statements that can NEVER start a local declaration!
    if (k0 == TK_IF || k0 == TK_WHILE || k0 == TK_FOR || k0 == TK_DO || k0 == TK_SWITCH ||
        k0 == TK_CASE || k0 == TK_DEFAULT || k0 == TK_RETURN || k0 == TK_GOTO || k0 == TK_BREAK ||
        k0 == TK_CONTINUE || k0 == TK_LBRACE || k0 == TK_SEMI || k0 == TK_ASM || k0 == TK_LPAREN ||
        k0 == TK_STAR || k0 == TK_INC || k0 == TK_DEC) return false;
    if (k0 == TK_IDENT) {
        uint8_t k1 = cur.kind(1);
        if (k1 == TK_ARROW || k1 == TK_DOT || k1 == TK_LBRACK || k1 == TK_COLON ||
            k1 == TK_INC || k1 == TK_DEC || (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN)) return false;
        if (k1 == TK_LPAREN) {
            uint8_t k2 = cur.kind(2);
            if (k2 != TK_STAR && k2 != TK_LPAREN && k2 != TK_ATTRIBUTE &&
                !(k2 == TK_IDENT && cur.kind(3) == TK_RPAREN)) return false;
        }
    }
    if (k0 == TK_EXTENSION) {
        TokCursor pc = cur;
        while (pc.pos < pc.end && pc.kind() == TK_EXTENSION) pc.pos++;
        if (pc.pos >= pc.end || pc.kind() == TK_LPAREN) return false;
        uint8_t pk = pc.kind();
        if (pk == TK_AUTO_TYPE || pk == TK_ATOMIC || pk == TK_CONSTEXPR || pk == TK_TYPEOF_UNQUAL) return true;
        if (pk == TK_IDENT) {
            int32_t li = find_local(pc.tok_val(), pc.tok_str(), pc.tok_len());
            if (li >= 0) return (sc->locals[li].kind == 2);
        }
        return is_type_start(pc, *env);
    }
    if (k0 == TK_LBRACK && cur.kind(1) == TK_LBRACK) {
        // C23 `[[...]]` attribute: peek past all `[[...]]` groups to see if a declaration follows!
        TokCursor pc = cur;
        while (pc.pos < pc.end && pc.kind() == TK_LBRACK && pc.kind(1) == TK_LBRACK) {
            pc.skip_balanced(TK_LBRACK, TK_RBRACK);
        }
        if (pc.pos >= pc.end) return false;
        uint8_t pk = pc.kind();
        if (pk == TK_AUTO_TYPE || pk == TK_ATOMIC || pk == TK_CONSTEXPR || pk == TK_TYPEOF_UNQUAL) return true;
        if (pk == TK_IDENT) {
            int32_t li = find_local(pc.tok_val(), pc.tok_str(), pc.tok_len());
            if (li >= 0) return (sc->locals[li].kind == 2);
        }
        return is_type_start(pc, *env);
    }
    uint64_t pt0 = prof ? clock64() : 0ULL;
    bool res;
    if (k0 == TK_AUTO_TYPE || k0 == TK_ATOMIC || k0 == TK_CONSTEXPR || k0 == TK_TYPEOF_UNQUAL) res = true;
    else if (k0 == TK_IDENT) {
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0) res = (sc->locals[li].kind == 2); // local typedef (shadows global!)
        else res = is_type_start(cur, *env);
    } else {
        res = is_type_start(cur, *env);
    }
    if (prof) { prof->clk_type_probe += (clock64() - pt0); prof->cnt_type_probe++; }
    return res;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::peel_outer_parens(uint32_t& s, uint32_t& e) const {
    const uint32_t* dm = cur.ts->d_match;
    while (s + 1 < e && __ldg(cur.kinds + s) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
        if (dm) {
            uint32_t m = __ldg(dm + s);
            if (m != UINT32_MAX) {
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
        }
        int d = 0; bool encloses = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN) d++;
            else if (k == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
        }
        if (encloses) { s++; e--; } else break;
    }
}


// Zero-ABI-call iterative Shunting-Yard integer constant evaluator for pure arithmetic ranges!
// Returns: 1 = evaluated cleanly (out_val set), 0 = definitely impure (runtime var/call), -1 = needs ConstEval fallback.
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ int FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_eval_fast_const(uint32_t s, uint32_t e, int64_t& out_val) const {
    int64_t vst[24];
    uint8_t ust[24];
    uint8_t ost[24];
    vst[0] = 0; ust[0] = 0; ost[0] = 0;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto op_prec = [](uint8_t op) -> int {
        if (op >= 200u) return 11;
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
            else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
            return true;
        }
        if (vsp < 2) return false;
        int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
        int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
        uint8_t cu = lu | ru;
        int64_t res = 0; uint8_t res_u = cu;
        switch (op) {
            case TK_PLUS:    res = l + r; break;
            case TK_MINUS:   res = l - r; break;
            case TK_STAR:    res = l * r; break;
            case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
            case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
            case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_AMP:     res = l & r; break;
            case TK_CARET:   res = l ^ r; break;
            case TK_PIPE:    res = l | r; break;
            case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
            case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
            case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
            case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
            case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
            case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
            case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
            case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
            default: return false;
        }
        vst[vsp - 1] = res;
        ust[vsp - 1] = res_u;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cur.kinds + p);
        if (expect_val) {
            if (k == TK_INT) {
                if (vsp >= 24) return -1;
                vst[vsp] = (int64_t)__ldg(cur.vals + p);
                ust[vsp] = (__ldg(cur.ts->d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                vsp++; expect_val = false;
            } else if (k == TK_CHAR) {
                if (vsp >= 24) return -1;
                vst[vsp] = (int64_t)__ldg(cur.vals + p);
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_TRUE || k == TK_FALSE || k == TK_NULLPTR) {
                if (vsp >= 24) return -1;
                vst[vsp] = (k == TK_TRUE) ? 1LL : 0LL;
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 24) return -1;
                ost[osp++] = 0u; // OP_LPAREN
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 24) return -1;
                ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
            } else if (k == TK_IDENT) {
                uint64_t h = __ldg(cur.vals + p);
                const char* nm = cur.src + __ldg(cur.offs + p);
                uint32_t nl = __ldg(cur.lens + p);
                int32_t li = find_local(h, nm, nl);
                if (li >= 0) {
                    const LocalVar& lv = sc->locals[li];
                    if (lv.kind == 0 && lv.known_kind == 1) {
                        if (vsp >= 24) return -1;
                        vst[vsp] = lv.enum_val;
                        ust[vsp] = env->types[lv.type_id].is_unsigned ? 1u : 0u;
                        vsp++; expect_val = false;
                    } else if (lv.kind == 3) {
                        if (vsp >= 24) return -1;
                        vst[vsp] = lv.enum_val; ust[vsp] = 0u;
                        vsp++; expect_val = false;
                    } else if (lv.kind == 2) {
                        return -1; // local typedef (possible cast)
                    } else {
                        return 0;  // runtime local variable!
                    }
                } else {
                    int32_t sid = find_global_sym_cached(h, nm, nl);
                    if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) {
                        if (vsp >= 24) return -1;
                        vst[vsp] = env->syms[sid].val; ust[vsp] = 0u;
                        vsp++; expect_val = false;
                    } else if (sid >= 0 && (env->syms[sid].kind == SYM_TYPEDEF ||
                                            (env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2))) {
                        return -1; // typedef cast or const-return helper -> ConstEval fallback
                    } else {
                        return 0;  // runtime global / func / unknown!
                    }
                }
            } else if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
                       k == TK_LBRACE || k == TK_ASM || k == TK_GENERIC || k == TK_STAR || k == TK_AMP) {
                return 0;
            } else {
                return -1; // sizeof, cast keyword, __builtin_*, etc. -> ConstEval fallback
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                if (osp == 0) return -1;
                osp--; // pop OP_LPAREN
            } else {
                int pr = op_prec(k);
                if (pr > 0) {
                    while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return -1;
                    }
                    if (osp >= 24) return -1;
                    ost[osp++] = k;
                    expect_val = true;
                } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                           k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                           (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    return 0;
                } else {
                    return -1;
                }
            }
        }
    }
    if (expect_val) return -1;
    while (osp > 0) {
        if (ost[osp - 1] == 0u) return -1;
        if (!apply_top()) return -1;
    }
    if (vsp != 1) return -1;
    out_val = vst[0];
    return 1;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::is_range_pure_const(uint32_t s, uint32_t e, int64_t& out_val, int pdep) {
    ConstProfGuard _pg(prof);
    if (pdep > 48 || s >= e || e - s > 16384) return false;
    uint32_t orig_s = s, orig_e = e;
    if (orig_e - orig_s >= 6u) {
        const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
        if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
            if (me.status == 1u) { out_val = me.val; return true; }
            if (me.status == 2u || me.status == 5u) return false;
        }
    }
    // O(1) fast path for 1-token expressions
    if (e - s == 1) {
        uint8_t k0 = __ldg(cur.kinds + s);
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
        if (k0 == TK_TRUE)  { out_val = 1; return true; }
        if (k0 == TK_FALSE || k0 == TK_NULLPTR) { out_val = 0; return true; }
        if (k0 == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                return false;
            }
            int32_t sid = find_global_sym_cached(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
            return false;
        }
        return false;
    }
    // O(1) peel outer wrapping parentheses `(...)` using d_match!
    peel_outer_parens(s, e);
    if (e - s == 1) {
        uint8_t k0 = __ldg(cur.kinds + s);
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
        if (k0 == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                return false;
            }
            int32_t sid = find_global_sym_cached(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
            return false;
        }
        return false;
    }
    auto memo_store = [&](bool ok, int64_t v, uint8_t is_b) -> bool {
        if (orig_e - orig_s >= 6u) {
            sc->const_memo[memo_idx(orig_s, orig_e)] = {orig_s, orig_e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
        }
        if (s != orig_s || e != orig_e) {
            if (e - s >= 6u) {
                sc->const_memo[memo_idx(s, e)] = {s, e, const_memo_epoch, ok ? (uint8_t)1u : (uint8_t)2u, is_b, 0u, v};
            }
        }
        return ok;
    };
    const uint32_t* dm = cur.ts->d_match;
    // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `static_cpu_has` / `cpu_feature_enabled`!)
    if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
        __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
        int64_t dummy = 0;
        out_val = is_range_pure_const(s + 2, e - 1, dummy, pdep + 1) ? 1 : 0;
        return memo_store(true, out_val, 1);
    }
    // O(1) Fast-path for `__builtin_classify_type(arg)`!
    if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_IDENT &&
        __ldg(cur.lens + s) == 23u && __ldg(cur.vals + s) == fnv1a_cstr("__builtin_classify_type") &&
        __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
        TokCursor tc{cur.ts, s + 2u, e - 1u, cur.dscr};
        LocalTypedefTable lt = get_ltabs();
        uint32_t rtid = resolve_expr_type_id(tc, *env, &lt, 0);
        if (rtid != UINT32_MAX && rtid < env->max_types) {
            out_val = classify_type_gcc(rtid);
            return memo_store(true, out_val, 0);
        }
    }
    // O(1) Fast-path for Linux `BUILD_BUG_ON_ZERO(e)` = `(int)(sizeof(struct { int : (-!!(e)); }))` -> always 0!
    if (dm && e - s >= 9u) {
        uint32_t ps = s, pe = e;
        if (__ldg(cur.kinds + ps) == TK_LPAREN && __ldg(cur.kinds + ps + 1) == TK_INT_KW &&
            __ldg(cur.kinds + ps + 2) == TK_RPAREN) {
            ps += 3;
            peel_outer_parens(ps, pe);
        }
        if (pe - ps >= 8u && __ldg(cur.kinds + ps) == TK_SIZEOF &&
            __ldg(cur.kinds + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
            __ldg(cur.kinds + ps + 2) == TK_STRUCT && __ldg(cur.kinds + ps + 3) == TK_LBRACE) {
            uint32_t rb = __ldg(dm + ps + 3);
            if (rb == pe - 2 && __ldg(cur.kinds + ps + 4) == TK_INT_KW &&
                __ldg(cur.kinds + ps + 5) == TK_COLON && __ldg(cur.kinds + rb - 1) == TK_SEMI) {
                // Verify single unnamed bitfield (no other ';' inside `{ ... }`)
                bool single_bf = true;
                for (uint32_t q = ps + 6; q + 1 < rb; q++) {
                    uint8_t qk = __ldg(cur.kinds + q);
                    if (qk == TK_LPAREN || qk == TK_LBRACE) {
                        uint32_t m = __ldg(dm + q);
                        if (m != UINT32_MAX && m < rb) { q = m; continue; }
                    }
                    if (qk == TK_SEMI) { single_bf = false; break; }
                }
                if (single_bf) { out_val = 0; return memo_store(true, 0, 0); }
            }
        }
    }
    // Single O(top-level tokens) scan for `?:`, `||`, `&&` using O(1) d_match jumps!
    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < e) { p = m; continue; }
                }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
            } else if (k == TK_RPAREN) pd--;
            else if (k == TK_RBRACE) bd--;
            else if (k == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (k == TK_COMMA) return memo_store(false, 0, 0);
                if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
            }
        }
    }
    // 1. Top-level ternary `C ? T : F` (ITERATIVE loop + try_eval_fast_const avoids 24-deep ABI recursion on Linux REQUIRED_MASK_BIT_SET!)
    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        uint32_t ts = s, te = e, tq = qpos, tc = cpos;
        for (int t_iter = 0; t_iter < 48; t_iter++) {
            int64_t cv = 0;
            int fr = try_eval_fast_const(ts, tq, cv);
            if (fr == 0) return memo_store(false, 0, 0);
            if (fr < 0 && !is_range_pure_const(ts, tq, cv, pdep + 1)) return memo_store(false, 0, 0);
            if (cv != 0) {
                if (tq + 1 == tc) { out_val = cv; return memo_store(true, out_val, 0); }
                ts = tq + 1; te = tc;
            } else {
                ts = tc + 1;
            }
            peel_outer_parens(ts, te);
            tq = UINT32_MAX; tc = UINT32_MAX;
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = ts; p < te; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < te) { p = m; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_QUEST) { if (qd == 0 && tq == UINT32_MAX) tq = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && tc == UINT32_MAX) tc = p; }
                }
            }
            if (tq == UINT32_MAX || tc == UINT32_MAX) {
                int fr2 = try_eval_fast_const(ts, te, out_val);
                if (fr2 == 1) return memo_store(true, out_val, 0);
                if (fr2 == 0) return memo_store(false, 0, 0);
                bool ok = is_range_pure_const(ts, te, out_val, pdep + 1);
                return memo_store(ok, out_val, 0);
            }
        }
        return memo_store(false, 0, 0);
    }
    // 2. Top-level `||` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
    if (first_lor != UINT32_MAX) {
        uint32_t seg_s = s;
        uint32_t p = first_lor;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            int64_t sv = 0;
            bool ok_seg = ((exp_flags & 1u) && try_eval_fast_const(seg_s, p, sv) == 1)
                          || is_range_pure_const(seg_s, p, sv, pdep + 1);
            if (!ok_seg) return memo_store(false, 0, 0);
            if (sv != 0) { out_val = 1; return memo_store(true, 1, 1); }
            if (p >= e) { out_val = 0; return memo_store(true, 0, 1); }
            seg_s = p + 1;
            p = seg_s;
            while (p < e) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                p++;
            }
        }
    }
    // 3. Top-level `&&` short-circuit (ITERATIVE O(N) with O(1) d_match jumps!)
    if (first_land != UINT32_MAX) {
        uint32_t seg_s = s;
        uint32_t p = first_land;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            int64_t sv = 0;
            bool ok_seg = ((exp_flags & 1u) && try_eval_fast_const(seg_s, p, sv) == 1)
                          || is_range_pure_const(seg_s, p, sv, pdep + 1);
            if (!ok_seg) return memo_store(false, 0, 0);
            if (sv == 0) { out_val = 0; return memo_store(true, 0, 1); }
            if (p >= e) { out_val = 1; return memo_store(true, 1, 1); }
            seg_s = p + 1;
            p = seg_s;
            while (p < e) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                p++;
            }
        }
    }
    // Fast zero-ABI-call iterative Shunting-Yard evaluator (handles >95% of pure integer clauses in ~120 cycles!)
    {
        int fr = try_eval_fast_const(s, e, out_val);
        if (fr == 1) return memo_store(true, out_val, 0);
        if (fr == 0) return memo_store(false, 0, 0);
    }
    // Quick purity scan across [s, e) (fallback for sizeof / casts / __builtin_* / const-return helpers)
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cur.kinds + p);
        if (k == TK_STR || k == TK_FLOAT || k == TK_INC || k == TK_DEC ||
            (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_COMMA ||
            k == TK_LBRACE || k == TK_RBRACE || k == TK_ARROW || k == TK_DOT ||
            k == TK_LBRACK || k == TK_RBRACK || k == TK_GENERIC || k == TK_ASM) {
            return memo_store(false, 0, 0);
        }
        if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
            k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && __ldg(cur.kinds + p + 1) == TK_LPAREN) {
                uint32_t m = UINT32_MAX;
                if (dm) m = __ldg(dm + p + 1);
                if (m == UINT32_MAX || m >= e) {
                    int d = 1; uint32_t q = p + 2;
                    while (q < e && d > 0) {
                        if (cur.kinds[q] == TK_LPAREN) d++;
                        else if (cur.kinds[q] == TK_RPAREN) d--;
                        q++;
                    }
                    m = q - 1;
                }
                if (k == TK_SIZEOF) {
                    for (uint32_t q = p + 2; q < m; q++) {
                        if (__ldg(cur.kinds + q) == TK_IDENT) {
                            int32_t vli = find_local(__ldg(cur.vals + q), cur.src + __ldg(cur.offs + q), __ldg(cur.lens + q));
                            if (vli >= 0 && (sc->locals[vli].kind == 4 || (sc->locals[vli].kind == 2 && sc->locals[vli].rbp_off != 0))) {
                                return memo_store(false, 0, 0);
                            }
                        }
                    }
                }
                p = m;
                continue;
            }
            return memo_store(false, 0, 0);
        }
        if (k == TK_BUILTIN_EXPECT && p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
            // Allow `__builtin_expect(const_expr, 0/1)` by scanning its balanced args (allowing top-level comma inside)!
            int d = 1; uint32_t q = p + 2;
            uint32_t comma_at = UINT32_MAX;
            while (q < e && d > 0) {
                if (cur.kinds[q] == TK_LPAREN) d++;
                else if (cur.kinds[q] == TK_RPAREN) d--;
                else if (cur.kinds[q] == TK_COMMA && d == 1 && comma_at == UINT32_MAX) comma_at = q;
                q++;
            }
            if (d == 0 && comma_at != UINT32_MAX) {
                int64_t tmp1 = 0, tmp2 = 0;
                if (is_range_pure_const(p + 2, comma_at, tmp1) && is_range_pure_const(comma_at + 1, q - 1, tmp2)) {
                    p = q - 1;
                    continue;
                }
            }
            return false;
        }
        if (k == TK_IDENT) {
            uint64_t h = cur.vals[p];
            const char* nm = cur.src + cur.offs[p];
            uint32_t nl = cur.lens[p];
            int32_t li = find_local(h, nm, nl);
            if (li >= 0) {
                if (sc->locals[li].kind == 3 || sc->locals[li].kind == 2 ||
                    (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1)) continue; // local enumval/typedef/known const
                return false; // local variable!
            }
            int32_t sid = find_global_sym_cached(h, nm, nl);
            if (sid >= 0 && (env->syms[sid].kind == SYM_ENUMVAL || env->syms[sid].kind == SYM_TYPEDEF)) continue;
            if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].is_inline_asm == 2 &&
                p + 1 < e && cur.kinds[p + 1] == TK_LPAREN) {
                // Constant-return `static inline` helper (e.g. `pgtable_l5_enabled()`, `folio_test_hugetlb(f)`)!
                // Verify args have no side effects (`=`, `++`, `--`, calls)!
                int d = 1; uint32_t q = p + 2; bool safe = true;
                while (q < e && d > 0) {
                    uint8_t ak = cur.kinds[q];
                    if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                        (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { safe = false; break; }
                    if (ak == TK_IDENT && q + 1 < e && cur.kinds[q + 1] == TK_LPAREN) {
                        int32_t asid = find_global_sym_cached(cur.vals[q], cur.src + cur.offs[q], cur.lens[q]);
                        if (asid < 0 || env->syms[asid].is_inline_asm != 2) { safe = false; break; }
                    }
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    q++;
                }
                if (safe && d == 0) { p = q - 1; continue; }
            }
            return false; // global variable, function, or unknown!
        }
        if (k == TK_LPAREN && p + 1 < e) {
            // Allow casts `(type)` and parenthesized expressions; disallow function calls `)(`
            if (p > s && (cur.kinds[p - 1] == TK_RPAREN)) return false;
        }
        if ((k == TK_STAR || k == TK_AMP) && amp_follows_cast(s, p)) return false;  // `(T *)&x`, `(T)*x`
        // Disallow unary deref `*x` or address-of `&x` (heuristic: `*` after unary/open, `&` after unary/open)
        if ((k == TK_STAR || k == TK_AMP) && (p == s || cur.kinds[p - 1] == TK_LPAREN ||
            cur.kinds[p - 1] == TK_QUEST || cur.kinds[p - 1] == TK_COLON)) {
            // Could be pointer cast `(int*)` -> check if followed by `)` or `*`
            if (k == TK_STAR && p + 1 < e && (cur.kinds[p + 1] == TK_RPAREN || cur.kinds[p + 1] == TK_STAR ||
                cur.kinds[p + 1] == TK_CONST || cur.kinds[p + 1] == TK_VOLATILE || cur.kinds[p + 1] == TK_RESTRICT)) {
                continue;
            }
            return false;
        }
    }
    // Evaluate using ConstEval on [s, e) with local variable visibility for sizeof(*(ptr))!
    TokCursor ec{cur.ts, s, e, cur.dscr};
    LocalTypedefTable lt = get_ltabs();
    ConstEval ev{ec, *env, 0, &lt};
    out_val = ev.eval_cond();
    bool ok = (ec.pos == e && !ev.failed);
    return memo_store(ok, out_val, 0);
}


// Helper: check if token range [a, b) may have runtime side effects
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::range_may_have_se(uint32_t a, uint32_t b) {
    for (uint32_t p = a; p < b; p++) {
        uint8_t k = cur.kinds[p];
        if (k == TK_INC || k == TK_DEC || k == TK_ASM || k == TK_LBRACE ||
            (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) return true;
        if (k == TK_IDENT && p + 1 < b && cur.kinds[p + 1] == TK_LPAREN) {
            int32_t sid = find_global_sym_cached(cur.vals[p], cur.src + cur.offs[p], cur.lens[p]);
            if (sid < 0 || (env->syms[sid].is_inline_asm != 2 && env->syms[sid].is_inline_asm != 3)) return true;
        }
    }
    return false;
}


// Short-circuit constant-boolean evaluator for `if (cond)` dead-branch elimination:
// Handles `0 && runtime()`, `runtime() && 0`, `1 || runtime()`, `runtime() || 1`,
// `likely(0 && ...)`, `flags & 0`, `!1`, and constant-return `static inline`!
// If `out_has_se` is non-null, sets `*out_has_se = true` when a runtime operand must still
// be evaluated for side effects before taking the known constant branch!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::is_range_const_bool(uint32_t s, uint32_t e, int64_t& out_val, int bdep, bool* out_has_se) {
    ConstProfGuard _pg(prof);
    if (bdep > 48 || s >= e || e - s > 16384) return false;
    uint32_t orig_s = s, orig_e = e;
    if (orig_e - orig_s >= 6u) {
        const ConstMemoEntry& me = sc->const_memo[memo_idx(orig_s, orig_e)];
        if (me.epoch == const_memo_epoch && me.s == orig_s && me.e == orig_e) {
            if (me.status == 1u || me.status == 3u) { out_val = me.val; return true; }
            if (me.status == 4u) {
                if (out_has_se) { *out_has_se = true; out_val = me.val; return true; }
                return false;
            }
            if (me.status == 5u) return false;
            if (me.status == 6u && !out_has_se) return false;
        }
    }
    // O(1) fast path / fast reject for 1-token expressions
    if (e - s == 1) {
        uint8_t k0 = __ldg(cur.kinds + s);
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
        if (k0 == TK_TRUE)  { out_val = 1; return true; }
        if (k0 == TK_FALSE || k0 == TK_NULLPTR) { out_val = 0; return true; }
        if (k0 == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                return false;
            }
            int32_t sid = find_global_sym_cached(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
            return false;
        }
        return false;
    }
    // O(1) peel wrapping parentheses `( ... )` using d_match!
    peel_outer_parens(s, e);
    if (e - s == 1) {
        uint8_t k0 = __ldg(cur.kinds + s);
        if (k0 == TK_INT || k0 == TK_CHAR) { out_val = (int64_t)__ldg(cur.vals + s); return true; }
        if (k0 == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (li >= 0) {
                if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1) { out_val = sc->locals[li].enum_val; return true; }
                if (sc->locals[li].kind == 3) { out_val = sc->locals[li].enum_val; return true; }
                return false;
            }
            int32_t sid = find_global_sym_cached(__ldg(cur.vals + s), cur.src + __ldg(cur.offs + s), __ldg(cur.lens + s));
            if (sid >= 0 && env->syms[sid].kind == SYM_ENUMVAL) { out_val = env->syms[sid].val; return true; }
            return false;
        }
        return false;
    }
    auto memo_bstore = [&](bool ok, int64_t v, bool has_se_flag, bool pure_bool) -> bool {
        if (orig_e - orig_s >= 6u) {
            uint32_t mi = memo_idx(orig_s, orig_e);
            const ConstMemoEntry& cur_m = sc->const_memo[mi];
            // Never downgrade an existing pure_true entry for the same range!
            if (!(cur_m.epoch == const_memo_epoch && cur_m.s == orig_s && cur_m.e == orig_e && cur_m.status == 1u)) {
                uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                if (st != 0u) sc->const_memo[mi] = {orig_s, orig_e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
            }
        }
        if ((s != orig_s || e != orig_e) && e - s >= 6u) {
            uint32_t mi = memo_idx(s, e);
            const ConstMemoEntry& cur_m = sc->const_memo[mi];
            if (!(cur_m.epoch == const_memo_epoch && cur_m.s == s && cur_m.e == e && cur_m.status == 1u)) {
                uint8_t st = ok ? (has_se_flag ? 4u : (pure_bool ? 1u : 3u)) : (out_has_se ? 5u : 6u);
                if (st != 0u) sc->const_memo[mi] = {s, e, const_memo_epoch, st, pure_bool ? (uint8_t)1u : (uint8_t)0u, 0u, v};
            }
        }
        return ok;
    };
    const uint32_t* dm = cur.ts->d_match;
    // O(1) Fast-path for `__builtin_constant_p(arg)` (avoids full ConstEval on Linux `cpu_feature_enabled` / `static_cpu_has`!)
    if (dm && s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_CONSTANT_P &&
        __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
        int64_t dummy = 0;
        out_val = is_range_pure_const(s + 2, e - 1, dummy, bdep + 1) ? 1 : 0;
        return memo_bstore(true, out_val, false, true);
    }
    // Unwrap `__builtin_expect(inner, expected)` using O(1) d_match jumps!
    if (s + 3 < e && __ldg(cur.kinds + s) == TK_BUILTIN_EXPECT && __ldg(cur.kinds + s + 1) == TK_LPAREN && __ldg(cur.kinds + e - 1) == TK_RPAREN) {
        if (!dm || __ldg(dm + s + 1) == e - 1) {
            uint32_t comma_at = UINT32_MAX;
            int d = 0;
            for (uint32_t p = s + 2; p < e - 1; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e - 1) { p = m; continue; } }
                    d++;
                } else if (k == TK_RPAREN || k == TK_RBRACE || k == TK_RBRACK) d--;
                else if (k == TK_COMMA && d == 0) { comma_at = p; break; }
            }
            if (comma_at != UINT32_MAX) {
                bool se = false;
                bool ok = is_range_const_bool(s + 2, comma_at, out_val, bdep + 1, out_has_se ? &se : nullptr);
                if (ok && out_has_se && se) *out_has_se = true;
                return memo_bstore(ok, out_val, se, false);
            }
        }
    }
    // SINGLE O(top-level tokens) scan using O(1) d_match jumps over `(...)`, `{...}`, `[...]`!
    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX, first_amp = UINT32_MAX;
    bool has_or_xor = false, has_bin_after_s = false, has_impure = false, has_meta_kw = false;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (k != TK_LPAREN && pd == 0) has_impure = true;
                if (dm) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < e) { p = m; continue; }
                }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                continue;
            }
            if (k == TK_RPAREN) { pd--; continue; }
            if (k == TK_RBRACE) { bd--; continue; }
            if (k == TK_RBRACK) { sd--; continue; }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_OFFSETOF ||
                k == TK_BUILTIN_TYPES_COMPAT || k == TK_BUILTIN_CONSTANT_P || k == TK_BUILTIN_EXPECT) {
                has_meta_kw = true;
            } else if (k == TK_INC || k == TK_DEC || (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_ASM) {
                has_impure = true;
            } else if (pd == 0 && (k == TK_ARROW || k == TK_DOT || k == TK_STR || k == TK_GENERIC)) {
                has_impure = true;
            }
            if (pd == 0 && bd == 0 && sd == 0) {
                if (k == TK_COMMA) return memo_bstore(false, 0, false, false);
                if (k == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (k == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (k == TK_LAND && first_land == UINT32_MAX) first_land = p;
                else if (k == TK_PIPE || k == TK_CARET) { has_or_xor = true; if (p > s) has_bin_after_s = true; }
                else if (k == TK_AMP && p > s) {
                    uint8_t pk = __ldg(cur.kinds + p - 1);
                    if ((pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                         pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) && !amp_follows_cast(s, p)) {
                        if (first_amp == UINT32_MAX) first_amp = p;
                        has_bin_after_s = true;
                    }
                } else if (p > s && (k == TK_EQ || k == TK_NE || k == TK_LT || k == TK_LE || k == TK_GT || k == TK_GE ||
                                     k == TK_SHL || k == TK_SHR || k == TK_PLUS || k == TK_MINUS ||
                                     k == TK_STAR || k == TK_SLASH || k == TK_PERCENT ||
                                     (k >= TK_ASSIGN && k <= TK_OR_ASSIGN))) {
                    has_bin_after_s = true;
                }
            }
        }
    }
    // 1. Ternary `C ? T : F` (ITERATIVE loop + try_eval_fast_const avoids 24-deep ABI recursion on Linux REQUIRED_MASK_BIT_SET!)
    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        uint32_t ts = s, te = e, tq = qpos, tc = cpos;
        bool acc_se = false;
        for (int t_iter = 0; t_iter < 48; t_iter++) {
            int64_t cv = 0; bool cse = false;
            int fr = try_eval_fast_const(ts, tq, cv);
            if (fr < 0 || fr == 0) {
                if (!is_range_const_bool(ts, tq, cv, bdep + 1, out_has_se ? &cse : nullptr)) {
                    return memo_bstore(false, 0, false, false);
                }
            }
            if (cse) acc_se = true;
            if (cv != 0) {
                if (tq + 1 == tc) {
                    if (out_has_se && acc_se) *out_has_se = true;
                    out_val = 1;
                    return memo_bstore(true, 1, acc_se, !acc_se);
                }
                ts = tq + 1; te = tc;
            } else {
                ts = tc + 1;
            }
            peel_outer_parens(ts, te);
            tq = UINT32_MAX; tc = UINT32_MAX;
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = ts; p < te; p++) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < te) { p = m; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (k == TK_QUEST) { if (qd == 0 && tq == UINT32_MAX) tq = p; qd++; }
                    else if (k == TK_COLON && qd > 0) { qd--; if (qd == 0 && tc == UINT32_MAX) tc = p; }
                }
            }
            if (tq == UINT32_MAX || tc == UINT32_MAX) {
                int fr2 = try_eval_fast_const(ts, te, out_val);
                if (fr2 == 1) {
                    if (out_has_se && acc_se) *out_has_se = true;
                    return memo_bstore(true, out_val, acc_se, !acc_se);
                }
                bool bse = false;
                if (is_range_const_bool(ts, te, out_val, bdep + 1, out_has_se ? &bse : nullptr)) {
                    if (bse) acc_se = true;
                    if (out_has_se && acc_se) *out_has_se = true;
                    return memo_bstore(true, out_val, acc_se, false);
                }
                return memo_bstore(false, 0, false, false);
            }
        }
        return memo_bstore(false, 0, false, false);
    }
    // 2. Logical OR `||` (ITERATIVE O(N) with O(1) d_match jumps!)
    if (first_lor != UINT32_MAX) {
        uint32_t seg_s = s, p = first_lor;
        bool all_const = true, any_se = false;
        bool is_kern = is_kernel_model();
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            int64_t sv = 0; bool sse = false;
            bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
            bool seg_ok = false;
            if (try_seg) {
                if ((exp_flags & 1u) && try_eval_fast_const(seg_s, p, sv) == 1) {
                    seg_ok = true;
                } else {
                    seg_ok = is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr);
                }
            }
            if (seg_ok) {
                if (sse) any_se = true;
                if (sv != 0) {
                    if (all_const || out_has_se || !any_se) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 1;
                        return memo_bstore(true, 1, any_se, all_const && !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
            } else {
                all_const = false;
                if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
            }
            if (p >= e) {
                if (all_const) {
                    if (out_has_se && any_se) *out_has_se = true;
                    out_val = 0;
                    return memo_bstore(true, 0, any_se, !any_se);
                }
                return memo_bstore(false, 0, false, false);
            }
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LOR) break;
                p++;
            }
        }
    }
    // 3. Logical AND `&&` (ITERATIVE O(N) with O(1) d_match jumps!)
    if (first_land != UINT32_MAX) {
        uint32_t seg_s = s, p = first_land;
        bool all_const = true, any_se = false;
        bool is_kern = is_kernel_model();
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            int64_t sv = 0; bool sse = false;
            bool try_seg = all_const || is_kern || (p - seg_s <= 4u);
            bool seg_ok = false;
            if (try_seg) {
                if ((exp_flags & 1u) && try_eval_fast_const(seg_s, p, sv) == 1) {
                    seg_ok = true;
                } else {
                    seg_ok = is_range_const_bool(seg_s, p, sv, bdep + 1, out_has_se ? &sse : nullptr);
                }
            }
            if (seg_ok) {
                if (sse) any_se = true;
                if (sv == 0) {
                    if (all_const || out_has_se || !any_se) {
                        if (out_has_se && any_se) *out_has_se = true;
                        out_val = 0;
                        return memo_bstore(true, 0, any_se, all_const && !any_se);
                    }
                    return memo_bstore(false, 0, false, false);
                }
            } else {
                all_const = false;
                if (!any_se && range_may_have_se(seg_s, p)) any_se = true;
                if (any_se && !out_has_se) return memo_bstore(false, 0, false, false);
            }
            if (p >= e) {
                if (all_const) {
                    if (out_has_se && any_se) *out_has_se = true;
                    out_val = 1;
                    return memo_bstore(true, 1, any_se, !any_se);
                }
                return memo_bstore(false, 0, false, false);
            }
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t k = __ldg(cur.kinds + p);
                if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                    if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                    if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
                } else if (k == TK_RPAREN) pd--;
                else if (k == TK_RBRACE) bd--;
                else if (k == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && k == TK_LAND) break;
                p++;
            }
        }
    }
    // 4. Bitwise `& 0` (only when no lower-precedence `|` or `^`)
    if (first_amp != UINT32_MAX && !has_or_xor) {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = first_amp; p < e; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m; continue; } }
                if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
            } else if (k == TK_RPAREN) pd--;
            else if (k == TK_RBRACE) bd--;
            else if (k == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0 && k == TK_AMP && p > s) {
                uint8_t pk = __ldg(cur.kinds + p - 1);
                if (pk != TK_IDENT && pk != TK_INT && pk != TK_CHAR && pk != TK_RPAREN &&
                    pk != TK_RBRACK && pk != TK_RBRACE && pk != TK_INC && pk != TK_DEC) continue;
                if (amp_follows_cast(s, p)) continue;
                int64_t v = 0;
                if (is_range_pure_const(p + 1, e, v) && v == 0) {
                    bool lhs_se = range_may_have_se(s, p);
                    if (!lhs_se || out_has_se) { if (out_has_se && lhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, lhs_se, false); }
                }
                if (is_range_pure_const(s, p, v) && v == 0) {
                    bool rhs_se = range_may_have_se(p + 1, e);
                    if (!rhs_se || out_has_se) { if (out_has_se && rhs_se) *out_has_se = true; out_val = 0; return memo_bstore(true, 0, rhs_se, false); }
                }
            }
        }
    }
    // 5. Unary `!expr` (only when NO top-level binary operator splits the expression)
    if (s + 1 < e && __ldg(cur.kinds + s) == TK_BANG && !has_bin_after_s) {
        int64_t iv = 0; bool ise = false;
        if (is_range_const_bool(s + 1, e, iv, bdep + 1, out_has_se ? &ise : nullptr)) {
            if (out_has_se && ise) *out_has_se = true;
            out_val = (iv == 0) ? 1 : 0;
            return memo_bstore(true, out_val, ise, false);
        }
    }
    // Fast reject: if an impure token (`->`, `.`, `[`, `{`, `=`, `++`, etc.) was seen at top level and no `sizeof`/`__builtin_*` wraps it!
    if (has_impure && !has_meta_kw) return memo_bstore(false, 0, false, false);
    if (!has_impure && !has_meta_kw) {
        int fr = try_eval_fast_const(s, e, out_val);
        if (fr == 1) return memo_bstore(true, out_val, false, true);
        if (fr == 0) return memo_bstore(false, 0, false, false);
    }
    bool ok = is_range_pure_const(s, e, out_val);
    if (!ok) return memo_bstore(false, 0, false, false);
    return true;
}


// Check if a dead-branch token range contains a C statement label (`ident:`) that a `goto` might target
// (e.g. Linux 6.12 `scoped_guard`: `if (0) { __UNIQUE_ID_label: break; } else { ... }`)!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::range_has_label(uint32_t s, uint32_t e) const {
    int pd = 0;
    for (uint32_t p = s; p + 1 < e; p++) {
        uint8_t k = cur.kinds[p];
        if (k == TK_LPAREN) pd++;
        else if (k == TK_RPAREN) { if (pd > 0) pd--; }
        else if (pd == 0 && switch_depth > 0 && (k == TK_CASE || k == TK_DEFAULT)) {
            return true;
        }
        else if (pd == 0 && k == TK_IDENT && cur.kinds[p + 1] == TK_COLON) {
            if (p == s) return true;
            uint8_t prev = cur.kinds[p - 1];
            if (prev == TK_LBRACE || prev == TK_SEMI || prev == TK_RBRACE ||
                prev == TK_COLON || prev == TK_RPAREN || prev == TK_ELSE) {
                return true;
            }
        }
    }
    return false;
}


// Skip one balanced C statement (for dead-branch elimination on constant `if (0)` / `if (1)`)!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::skip_dead_stmt(int depth) {
    if (depth > 128 || cur.pos >= cur.end) return;
    uint8_t k = cur.kind();
    if (k == TK_SEMI) { cur.pos++; return; }
    if (k == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); return; }
    if (k == TK_IF) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        skip_dead_stmt(depth + 1);
        if (cur.match(TK_ELSE)) skip_dead_stmt(depth + 1);
        return;
    }
    if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        skip_dead_stmt(depth + 1);
        return;
    }
    if (k == TK_DO) {
        cur.pos++; skip_dead_stmt(depth + 1);
        if (cur.match(TK_WHILE)) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        cur.match(TK_SEMI);
        return;
    }
    if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_DEFAULT) {
        cur.pos += (k == TK_DEFAULT) ? 1 : 2;
        if (k == TK_DEFAULT) cur.match(TK_COLON);
        skip_dead_stmt(depth + 1);
        return;
    }
    if (k == TK_CASE) {
        cur.pos++;
        while (cur.pos < cur.end && cur.kind() != TK_COLON) {
            if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            else cur.pos++;
        }
        cur.match(TK_COLON);
        skip_dead_stmt(depth + 1);
        return;
    }
    // Simple statement: scan to matching ';' at paren/brace/bracket depth 0
    while (cur.pos < cur.end) {
        uint8_t tk = cur.kind();
        if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
        else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
        else if (tk == TK_SEMI) { cur.pos++; break; }
        else if (tk == TK_RBRACE) break;
        else cur.pos++;
    }
}


// Skip one balanced expression up to stop token (`,` or `)` or `:`) at depth 0
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::skip_dead_expr(uint8_t stop1, uint8_t stop2) {
    while (cur.pos < cur.end) {
        uint8_t tk = cur.kind();
        if (tk == stop1 || tk == stop2) break;
        if (tk == TK_RPAREN || tk == TK_RBRACE || tk == TK_RBRACK || tk == TK_SEMI) break;
        if (tk == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        else if (tk == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
        else if (tk == TK_LBRACK) cur.skip_balanced(TK_LBRACK, TK_RBRACK);
        else if (tk == TK_QUEST && stop1 == TK_COLON) {
            // Skip nested ternary `? ... :`
            cur.pos++;
            skip_dead_expr(TK_COLON, TK_EOF);
            cur.match(TK_COLON);
        } else cur.pos++;
    }
}

