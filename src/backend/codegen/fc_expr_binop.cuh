#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)
#include "backend/codegen/fc_opt_arith.cuh"


// Binary operator helper (LHS in RCX/XMM1, RHS in RAX/XMM0 -> result in RAX/XMM0)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid) {
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];

    // Full 128-bit integer binary operations (arith, shifts, bitwise, comparisons, div/mod!)
    bool l128 = (lt.kind == TY_I128 || lt.kind == TY_U128);
    bool r128 = (rt.kind == TY_I128 || rt.kind == TY_U128);
    if (l128 || r128) {
        uint32_t res128 = (lt.kind == TY_U128 || rt.kind == TY_U128) ? TID_U128 : TID_I128;
        // Normalize LHS into R10 = &lhs_128
        if (l128) {
            a.mov_rr64(R10, RCX);
        } else {
            a.push(RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(ltid, res128);
            a.mov_rr64(R10, RAX);
            a.pop(RAX);
        }
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t sh_tid = l128 ? (lt.kind == TY_U128 ? TID_U128 : TID_I128) : res128;
            bool is_signed = (sh_tid == TID_I128);
            if (r128) a.mov_rm64(RAX, RAX, 0);
            a.mov_rr64(RCX, RAX); // RCX = shift amount
            a.cmp_ri64(RCX, 64);
            uint32_t j_ge64 = a.jcc_rel32(CC_AE);
            if (op == TK_SHL) {
                // < 64: lo = lo << c, hi = (hi << c) | (c ? (lo >> (64 - c)) : 0)
                a.mov_rm64(R8, R10, 0);
                a.shl_cl64(R8);
                a.mov_rm64(R9, R10, 8);
                a.shl_cl64(R9);
                a.test_rr64(RCX, RCX);
                uint32_t j_z = a.jcc_rel32(CC_E);
                a.mov_ri64(R11, 64);
                a.sub_rr64(R11, RCX);
                a.mov_rr64(RCX, R11);
                a.mov_rm64(R11, R10, 0);
                a.shr_cl64(R11);
                a.or_rr64(R9, R11);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_ge64, a.pos);
                a.sub_ri64(RCX, 64);
                a.mov_rm64(R9, R10, 0);
                a.shl_cl64(R9);
                a.xor_rr32(R8, R8);
                a.patch_branch(j_z, a.pos);
                a.patch_branch(j_done, a.pos);
            } else {
                // < 64: lo = (lo >> c) | (c ? (hi << (64 - c)) : 0), hi = hi >> c (arith if signed)
                a.mov_rm64(R8, R10, 0);
                a.shr_cl64(R8);
                a.mov_rm64(R9, R10, 8);
                if (is_signed) a.sar_cl64(R9); else a.shr_cl64(R9);
                a.test_rr64(RCX, RCX);
                uint32_t j_z = a.jcc_rel32(CC_E);
                a.mov_ri64(R11, 64);
                a.sub_rr64(R11, RCX);
                a.mov_rr64(RCX, R11);
                a.mov_rm64(R11, R10, 8);
                a.shl_cl64(R11);
                a.or_rr64(R8, R11);
                uint32_t j_done = a.jmp_rel32();
                a.patch_branch(j_ge64, a.pos);
                a.sub_ri64(RCX, 64);
                a.mov_rm64(R8, R10, 8);
                if (is_signed) {
                    a.sar_cl64(R8);
                    a.mov_rm64(R9, R10, 8);
                    a.sar_i64(R9, 63);
                } else {
                    a.shr_cl64(R8);
                    a.xor_rr32(R9, R9);
                }
                a.patch_branch(j_z, a.pos);
                a.patch_branch(j_done, a.pos);
            }
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, R8);
            a.mov_mr64(RBP, s + 8, R9);
            a.lea(RAX, RBP, s, 16);
            return sh_tid;
        }
        // Fast-path: 128-bit +/- unsigned <=64-bit integer (ZERO 16B stack temp, ZERO PUSH/POP!)
        if (l128 && !r128 && (op == TK_PLUS || op == TK_MINUS) &&
            (rt.is_unsigned || rt.kind == TY_BOOL || rt.kind == TY_PTR)) {
            emit_cast(rtid, TID_U64);
            a.mov_rm64(R8, R10, 0);
            a.mov_rm64(R9, R10, 8);
            if (op == TK_PLUS) {
                a.add_rr64(R8, RAX);
                a.setcc(CC_B, RCX);
                a.add_rr64(R9, RCX);
            } else {
                a.sub_rr64(R8, RAX);
                a.setcc(CC_B, RCX);
                a.sub_rr64(R9, RCX);
            }
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, R8);
            a.mov_mr64(RBP, s + 8, R9);
            a.lea(RAX, RBP, s, 16);
            return res128;
        }
        // Normalize RHS into R11 = &rhs_128
        if (r128) {
            a.mov_rr64(R11, RAX);
        } else {
            a.push(R10);
            emit_cast(rtid, res128);
            a.mov_rr64(R11, RAX);
            a.pop(R10);
        }
        a.mov_rm64(R8,  R10, 0);
        a.mov_rm64(R9,  R10, 8);
        a.mov_rm64(RAX, R11, 0);
        a.mov_rm64(RDX, R11, 8);

        if (op == TK_EQ || op == TK_NE) {
            a.xor_rr64(R8, RAX);
            a.xor_rr64(R9, RDX);
            a.or_rr64(R8, R9);
            a.test_rr64(R8, R8);
            a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
            return TID_I32;
        }
        if (op == TK_LT || op == TK_LE || op == TK_GT || op == TK_GE) {
            bool is_u = (res128 == TID_U128);
            uint8_t hi_cc = (op == TK_LT) ? (is_u ? CC_B : CC_L) :
                            (op == TK_LE) ? (is_u ? CC_B : CC_L) :
                            (op == TK_GT) ? (is_u ? CC_A : CC_G) : (is_u ? CC_A : CC_G);
            uint8_t lo_cc = (op == TK_LT) ? CC_B : (op == TK_LE) ? CC_BE :
                            (op == TK_GT) ? CC_A : CC_AE;
            a.cmp_rr64(R9, RDX);
            uint32_t j_ne = a.jcc_rel32(CC_NE);
            a.cmp_rr64(R8, RAX);
            a.setcc(lo_cc, RAX);
            uint32_t j_done = a.jmp_rel32();
            a.patch_branch(j_ne, a.pos);
            a.setcc(hi_cc, RAX);
            a.patch_branch(j_done, a.pos);
            return TID_I32;
        }
        if (op == TK_SLASH || op == TK_PERCENT) {
            bool is_u = (res128 == TID_U128);
            const char* fn = (op == TK_SLASH) ? (is_u ? "__udivti3" : "__divti3")
                                              : (is_u ? "__umodti3" : "__modti3");
            uint32_t flen = is_u ? 9u : 8u;
            int32_t sid = find_or_add_extern_func(fn, flen, res128);
            a.mov_rr64(R11, RSP);
            a.sub_ri64(RSP, 16);
            a.and_ri64(RSP, -16);
            a.mov_mr64(RSP, 0, R11);
            a.mov_rr64(RCX, RDX); // arg3 = rhs_hi
            a.mov_rr64(RDX, RAX); // arg2 = rhs_lo
            a.mov_rr64(RDI, R8);  // arg0 = lhs_lo
            a.mov_rr64(RSI, R9);  // arg1 = lhs_hi
            if (sid >= 0) a.call_sym((uint32_t)sid);
            a.mov_rm64(RSP, RSP, 0);
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, RAX);
            a.mov_mr64(RBP, s + 8, RDX);
            a.lea(RAX, RBP, s, 16);
            return res128;
        }
        if (op == TK_PLUS) {
            a.add_rr64(R8, RAX);
            a.setcc(CC_B, RCX);
            a.add_rr64(R9, RDX);
            a.add_rr64(R9, RCX);
        } else if (op == TK_MINUS) {
            a.sub_rr64(R8, RAX);
            a.setcc(CC_B, RCX);
            a.sub_rr64(R9, RDX);
            a.sub_rr64(R9, RCX);
        } else if (op == TK_STAR) {
            a.mov_rr64(RCX, RAX); // rhs_lo
            a.imul_rr64(R9, RCX); // lhs_hi * rhs_lo
            a.imul_rr64(RDX, R8); // rhs_hi * lhs_lo
            a.add_rr64(R9, RDX);
            a.mov_rr64(RAX, R8);
            a.mul64(RCX);         // RDX:RAX = lhs_lo * rhs_lo
            a.add_rr64(RDX, R9);
            a.mov_rr64(R8, RAX);
            a.mov_rr64(R9, RDX);
        } else if (op == TK_AMP) {
            a.and_rr64(R8, RAX);
            a.and_rr64(R9, RDX);
        } else if (op == TK_PIPE) {
            a.or_rr64(R8, RAX);
            a.or_rr64(R9, RDX);
        } else if (op == TK_CARET) {
            a.xor_rr64(R8, RAX);
            a.xor_rr64(R9, RDX);
        }
        int32_t s = alloc_stack(16, 16);
        a.mov_mr64(RBP, s, R8);
        a.mov_mr64(RBP, s + 8, R9);
        a.lea(RAX, RBP, s, 16);
        return res128;
    }

    // Pointer arithmetic!
    if (op == TK_PLUS && (lt.kind == TY_PTR || rt.kind == TY_PTR)) {
        if (lt.kind == TY_PTR) {
            uint32_t esz = env->types[lt.base].size;
            if (esz > 1) {
                if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                    a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                else
                    a.imul_rri64(RAX, RAX, (int32_t)esz);
            }
            a.add_rr64(RAX, RCX);
            return tu_strip_atomic(*env, ltid);
        } else {
            uint32_t esz = env->types[rt.base].size;
            if (esz > 1) {
                if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                    a.shl_i64(RCX, (uint8_t)(__ffs((int)esz) - 1));
                else
                    a.imul_rri64(RCX, RCX, (int32_t)esz);
            }
            a.add_rr64(RAX, RCX);
            return tu_strip_atomic(*env, rtid);
        }
    }
    if (op == TK_MINUS && lt.kind == TY_PTR) {
        if (rt.kind == TY_PTR) {
            // ptr - ptr -> ptrdiff_t (signed 64-bit) divided by sizeof(*ptr)
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
            uint32_t esz = env->types[lt.base].size;
            if (esz > 1) {
                TypeRec i64_tr{}; i64_tr.size = 8; i64_tr.is_unsigned = 0;
                if (!(cf_opt_level(env->compile_flags) >= 2u &&
                      fc_opt_arith::emit_opt_const_divmod(a, TK_SLASH, i64_tr, true, false, (uint64_t)esz, (int64_t)esz))) {
                    a.mov_ri64(RCX, esz);
                    a.cqo();
                    a.idiv64(RCX);
                }
            }
            return TID_I64;
        } else {
            uint32_t esz = env->types[lt.base].size;
            if (esz > 1) {
                if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                    a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                else
                    a.imul_rri64(RAX, RAX, (int32_t)esz);
            }
            a.sub_rr64(RCX, RAX);
            a.mov_rr64(RAX, RCX);
            return tu_strip_atomic(*env, ltid);
        }
    }
    // C23 nullptr_t equality comparisons (== / !=)
    if (lt.kind == TY_NULLPTR || rt.kind == TY_NULLPTR) {
        a.cmp_rr64(RCX, RAX);
        a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
        return TID_I32;
    }

    // Floating-point arithmetic & comparisons
    if (ty_is_float(lt) || ty_is_float(rt)) {
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is_f32 = (env->types[ctid].kind == TY_F32);
        // Convert LHS (currently in RCX/XMM1) and RHS (RAX/XMM0) into XMM1 (LHS) and XMM0 (RHS)
        if (!ty_is_float(rt)) {
            a.movsd_rr(XMM2, XMM1); // preserve LHS
            emit_cast(rtid, ctid);  // RHS -> XMM0
            a.movsd_rr(XMM1, XMM2);
        } else if (rtid != ctid) {
            emit_cast(rtid, ctid);
        }
        if (!ty_is_float(lt)) {
            a.movsd_rr(XMM2, XMM0); // preserve RHS
            a.mov_rr64(RAX, RCX);
            emit_cast(ltid, ctid);  // LHS -> XMM0
            a.movsd_rr(XMM1, XMM0);
            a.movsd_rr(XMM0, XMM2);
        } else if (ltid != ctid) {
            a.movsd_rr(XMM2, XMM0);
            a.movsd_rr(XMM0, XMM1);
            emit_cast(ltid, ctid);
            a.movsd_rr(XMM1, XMM0);
            a.movsd_rr(XMM0, XMM2);
        }
        // Now XMM1 = LHS, XMM0 = RHS!
        switch (op) {
            case TK_PLUS:  if (is_f32) { a.addss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.addsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
            case TK_MINUS: if (is_f32) { a.subss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.subsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
            case TK_STAR:  if (is_f32) { a.mulss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.mulsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
            case TK_SLASH: if (is_f32) { a.divss(XMM1, XMM0); a.movss_rr(XMM0, XMM1); } else { a.divsd(XMM1, XMM0); a.movsd_rr(XMM0, XMM1); } return ctid;
            case TK_EQ:
                if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                a.setcc(CC_E, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); return TID_I32;
            case TK_NE:
                if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                a.setcc(CC_NE, RAX); a.setcc(CC_P, RCX); a.or_rr64(RAX, RCX); return TID_I32;
            case TK_LT:
                if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1); // RHS > LHS (false on NaN!)
                a.setcc(CC_A, RAX); return TID_I32;
            case TK_LE:
                if (is_f32) a.ucomiss(XMM0, XMM1); else a.ucomisd(XMM0, XMM1);
                a.setcc(CC_AE, RAX); return TID_I32;
            case TK_GT:
                if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                a.setcc(CC_A, RAX); return TID_I32;
            case TK_GE:
                if (is_f32) a.ucomiss(XMM1, XMM0); else a.ucomisd(XMM1, XMM0);
                a.setcc(CC_AE, RAX); return TID_I32;
            default: return ctid;
        }
    }

    // Shifts: result type is promoted LHS type (C99 §6.5.7)!
    if (op == TK_SHL || op == TK_SHR) {
        uint32_t pt = tu_strip_atomic(*env, ty_int_promote(*env, ltid));
        a.mov_rr64(RDX, RAX); // shift count -> RDX
        a.mov_rr64(RAX, RCX); // LHS -> RAX
        emit_cast(ltid, pt);
        a.mov_rr64(RCX, RDX); // shift count -> CL
        bool is64 = (env->types[pt].size == 8);
        bool is_u = env->types[pt].is_unsigned != 0;
        if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
        else {
            if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
            else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
        }
        if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
        return pt;
    }

    // Integer / Pointer binary ops: usual arithmetic conversions (or 64-bit unsigned if ptrs)
    uint32_t ctid = (lt.kind == TY_PTR || rt.kind == TY_PTR) ? TID_U64 : ty_usual_arith(*env, ltid, rtid);
    bool is64 = (env->types[ctid].size == 8);
    bool is_u = env->types[ctid].is_unsigned != 0;

    // Ensure both operands properly extended to ctid
    if (is64) {
        if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
        if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
    }

    // LHS = RCX, RHS = RAX!
    switch (op) {
        case TK_PLUS:
            if (is64) a.add_rr64(RAX, RCX);
            else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_MINUS:
            if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
            else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_STAR:
            if (is64) a.imul_rr64(RAX, RCX);
            else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_SLASH:
        case TK_PERCENT:
            a.mov_rr64(R10, RAX); // divisor -> R10
            a.mov_rr64(RAX, RCX); // dividend -> RAX
            if (is64) {
                if (is_u) { a.xor_rr32(RDX, RDX); a.div64(R10); }
                else { a.cqo(); a.idiv64(R10); }
                if (op == TK_PERCENT) a.mov_rr64(RAX, RDX);
            } else {
                if (is_u) { a.xor_rr32(RDX, RDX); a.div32(R10); }
                else { a.cdq(); a.idiv32(R10); }
                if (op == TK_PERCENT) a.mov_rr32(RAX, RDX);
                if (!is_u) a.movsxd_rr(RAX, RAX);
            }
            return ctid;
        case TK_AMP:
            if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_CARET:
            if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_PIPE:
            if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
            return ctid;
        case TK_EQ: case TK_NE: case TK_LT: case TK_LE: case TK_GT: case TK_GE: {
            if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
            uint8_t cc = CC_E;
            if (op == TK_EQ) cc = CC_E;
            else if (op == TK_NE) cc = CC_NE;
            else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
            else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
            else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
            else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
            a.setcc(cc, RAX);
            return TID_I32;
        }
        default: return ctid;
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ int FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::binop_prec_of(uint8_t op) const {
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
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::int_lit_type(uint64_t val, uint16_t fl) const {
    bool is_u = (fl & TF_UNSIGNED) != 0;
    bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
    if (is_l) return (is_u || val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
    if (is_u) return (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
    if (val > 0x7FFFFFFFULL) return (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
    return TID_I32;
}


// Peek pure integer constant leaf (literal, char, local enum, or parenthesized `((14))`) WITHOUT emitting IR!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_peek_imm_leaf_slow(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
    uint8_t k = cur.kind();
    if (k == TK_CHAR) {
        if (cur.kind(1) == TK_LBRACK) return false;
        out_val = (int64_t)cur.tok_val();
        out_tid = char_lit_type(cur.tok_flags());
        out_next = cur.pos + 1u;
        return true;
    }
    if (k == TK_TRUE || k == TK_FALSE) {
        if (cur.kind(1) == TK_LBRACK) return false;
        out_val = (k == TK_TRUE) ? 1LL : 0LL;
        out_tid = TID_BOOL;
        out_next = cur.pos + 1u;
        return true;
    }
    if (k == TK_LPAREN) {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm) return false;
        uint32_t outer_rp = __ldg(dm + cur.pos);
        if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
        uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
        if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
        uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
            in_s++; in_e--;
        }
        if (in_e != in_s + 1u) return false;
        uint8_t ik = __ldg(cur.kinds + in_s);
        if (ik == TK_INT) {
            uint64_t val = __ldg(cur.vals + in_s);
            out_val = (int64_t)val;
            out_tid = int_lit_type(val, __ldg(cur.ts->d_flags + in_s));
            out_next = outer_rp + 1u;
            return true;
        }
        if (ik == TK_CHAR) {
            out_val = (int64_t)__ldg(cur.vals + in_s);
            out_tid = char_lit_type(__ldg(cur.ts->d_flags + in_s));
            out_next = outer_rp + 1u;
            return true;
        }
        if (ik == TK_TRUE || ik == TK_FALSE) {
            out_val = (ik == TK_TRUE) ? 1LL : 0LL;
            out_tid = TID_BOOL;
            out_next = outer_rp + 1u;
            return true;
        }
        if (ik == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + in_s), cur.src + __ldg(cur.offs + in_s), __ldg(cur.lens + in_s));
            if (li >= 0 && sc->locals[li].kind == 3) {
                out_val = sc->locals[li].enum_val;
                out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                out_next = outer_rp + 1u;
                return true;
            }
        }
        return false;
    }
    if (k == TK_IDENT) {
        uint8_t k1 = cur.kind(1);
        if (k1 != TK_LBRACK && k1 != TK_DOT && k1 != TK_ARROW && k1 != TK_LPAREN && k1 != TK_INC && k1 != TK_DEC) {
            int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
            if (li >= 0 && sc->locals[li].kind == 3) {
                out_val = sc->locals[li].enum_val;
                out_tid = sc->locals[li].type_id ? sc->locals[li].type_id : TID_I32;
                out_next = cur.pos + 1u;
                return true;
            }
        }
    }
    return false;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_peek_imm_leaf(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const {
    uint8_t k = cur.kind();
    if (k == TK_INT) {
        if (cur.kind(1) == TK_LBRACK) return false;
        uint64_t val = cur.tok_val();
        out_val = (int64_t)val;
        out_tid = int_lit_type(val, cur.tok_flags());
        out_next = cur.pos + 1u;
        return true;
    }
    if (k == TK_LPAREN || k == TK_IDENT || k == TK_CHAR || k == TK_TRUE || k == TK_FALSE) return try_peek_imm_leaf_slow(out_next, out_val, out_tid);
    return false;
}


// Peek non-float local scalar variable leaf (`x` or `((x))`) WITHOUT emitting IR!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_peek_local_scalar_leaf_slow(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid, int32_t* out_li) const {
    uint8_t k = cur.kind();
    uint32_t id_pos = UINT32_MAX, next_p = 0;
    if (k == TK_IDENT) {
        uint8_t k1 = cur.kind(1);
        if (k1 == TK_LBRACK || k1 == TK_DOT || k1 == TK_ARROW || k1 == TK_LPAREN || k1 == TK_INC || k1 == TK_DEC) return false;
        id_pos = cur.pos; next_p = cur.pos + 1u;
    } else if (k == TK_LPAREN) {
        const uint32_t* dm = cur.ts->d_match;
        if (!dm) return false;
        uint32_t outer_rp = __ldg(dm + cur.pos);
        if (outer_rp == UINT32_MAX || outer_rp >= cur.end || outer_rp <= cur.pos + 1u) return false;
        uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
        if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC || ka == TK_LBRACE) return false;
        uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
            in_s++; in_e--;
        }
        if (in_e != in_s + 1u || __ldg(cur.kinds + in_s) != TK_IDENT) return false;
        id_pos = in_s; next_p = outer_rp + 1u;
    } else {
        return false;
    }
    int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
    if (li < 0 || sc->locals[li].kind != 0) return false;
    uint32_t tid = sc->locals[li].type_id;
    const TypeRec& lt = env->types[tid];
    if (lt.kind == TY_ARRAY || ty_is_agg(lt) || lt.kind == TY_VA_LIST || ty_is_float(lt) ||
        lt.kind == TY_I128 || lt.kind == TY_U128 || lt.kind == TY_VOID || lt.kind == TY_FUNC) return false;
    out_slot = sc->locals[li].rbp_off;
    out_tid  = tid;
    out_next = next_p;
    if (out_li) *out_li = li;
    return true;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_peek_local_scalar_leaf(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid, int32_t* out_li) const {
    uint8_t k = cur.kind();
    if (k != TK_IDENT && k != TK_LPAREN) return false;
    return try_peek_local_scalar_leaf_slow(out_next, out_slot, out_tid, out_li);
}


// Compile-time pure integer binary constant folder (e.g., `64 - (14)` -> `50`!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_fold_int_const(uint8_t op, uint32_t ltid, int64_t lv, uint32_t rtid, int64_t rv,
                                                int64_t& out_v, uint32_t& out_tid) const {
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];
    if (!ty_is_int(lt) || !ty_is_int(rt) || lt.size < 4 || rt.size < 4) return false;
    if (op == TK_SHL || op == TK_SHR) {
        uint32_t pt = ty_int_promote(*env, ltid);
        bool is64 = (env->types[pt].size == 8);
        bool is_u = (env->types[pt].is_unsigned != 0);
        if (rv < 0 || rv >= (is64 ? 64 : 32)) return false;
        if (is64) {
            out_v = (op == TK_SHL) ? (int64_t)((uint64_t)lv << rv)
                                   : (is_u ? (int64_t)((uint64_t)lv >> rv) : (lv >> rv));
        } else {
            uint32_t lu = (uint32_t)lv;
            if (op == TK_SHL) { uint32_t r = lu << rv; out_v = is_u ? (int64_t)r : (int64_t)(int32_t)r; }
            else out_v = is_u ? (int64_t)(lu >> rv) : (int64_t)((int32_t)lv >> rv);
        }
        out_tid = pt;
        return true;
    }
    bool is_divmod_fold = (cf_opt_level(env->compile_flags) >= 2u && (op == TK_SLASH || op == TK_PERCENT));
    if (!is_divmod_fold && op != TK_PLUS && op != TK_MINUS && op != TK_STAR &&
        op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
        (op < TK_LT || op > TK_NE)) return false;
    uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
    bool is64 = (env->types[ctid].size == 8);
    bool is_u = (env->types[ctid].is_unsigned != 0);
    uint64_t a64 = (lt.size < 8) ? (lt.is_unsigned ? (uint64_t)(uint32_t)lv : (uint64_t)(int64_t)(int32_t)lv) : (uint64_t)lv;
    uint64_t b64 = (rt.size < 8) ? (rt.is_unsigned ? (uint64_t)(uint32_t)rv : (uint64_t)(int64_t)(int32_t)rv) : (uint64_t)rv;
    if (is_divmod_fold) {
        if (is64) {
            if (is_u) {
                if (b64 == 0ULL) return false;
                out_v = (int64_t)((op == TK_SLASH) ? (a64 / b64) : (a64 % b64));
            } else {
                int64_t sa = (int64_t)a64, sb = (int64_t)b64;
                if (sb == 0LL || ((uint64_t)sa == 0x8000000000000000ULL && sb == -1LL)) return false;
                out_v = (op == TK_SLASH) ? (sa / sb) : (sa % sb);
            }
        } else {
            if (is_u) {
                uint32_t ua = (uint32_t)a64, ub = (uint32_t)b64;
                if (ub == 0u) return false;
                out_v = (int64_t)(uint64_t)((op == TK_SLASH) ? (ua / ub) : (ua % ub));
            } else {
                int32_t sa = (int32_t)a64, sb = (int32_t)b64;
                if (sb == 0 || ((uint32_t)sa == 0x80000000u && sb == -1)) return false;
                out_v = (int64_t)((op == TK_SLASH) ? (sa / sb) : (sa % sb));
            }
        }
        out_tid = ctid;
        return true;
    }
    if (op >= TK_LT && op <= TK_NE) {
        bool c = false;
        if (is64) {
            if (is_u) c = (op==TK_EQ)?(a64==b64):(op==TK_NE)?(a64!=b64):(op==TK_LT)?(a64<b64):(op==TK_LE)?(a64<=b64):(op==TK_GT)?(a64>b64):(a64>=b64);
            else { int64_t sa=(int64_t)a64, sb=(int64_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
        } else {
            if (is_u) { uint32_t ua=(uint32_t)a64, ub=(uint32_t)b64; c = (op==TK_EQ)?(ua==ub):(op==TK_NE)?(ua!=ub):(op==TK_LT)?(ua<ub):(op==TK_LE)?(ua<=ub):(op==TK_GT)?(ua>ub):(ua>=ub); }
            else { int32_t sa=(int32_t)a64, sb=(int32_t)b64; c = (op==TK_EQ)?(sa==sb):(op==TK_NE)?(sa!=sb):(op==TK_LT)?(sa<sb):(op==TK_LE)?(sa<=sb):(op==TK_GT)?(sa>sb):(sa>=sb); }
        }
        out_v = c ? 1 : 0; out_tid = TID_I32; return true;
    }
    uint64_t res = 0;
    if (op == TK_PLUS) res = a64 + b64;
    else if (op == TK_MINUS) res = a64 - b64;
    else if (op == TK_STAR) res = a64 * b64;
    else if (op == TK_AMP) res = a64 & b64;
    else if (op == TK_PIPE) res = a64 | b64;
    else res = a64 ^ b64;
    if (!is64) res = is_u ? (uint64_t)(uint32_t)res : (uint64_t)(int64_t)(int32_t)res;
    out_v = (int64_t)res;
    out_tid = ctid;
    return true;
}


// Direct immediate-RHS binary op emission (RAX = LHS, rval = imm RHS -> RAX; ZERO PUSH/POP/MOV!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_emit_binary_op_imm(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];
    if (!ty_is_int(rt)) return false;
    // Pointer +/- imm or ptr ==/!= 0 or nullptr ==/!= 0
    if (lt.kind == TY_NULLPTR) {
        if ((op == TK_EQ || op == TK_NE) && rval == 0) {
            a.cmp_ri64(RAX, 0);
            a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
            out_tid = TID_I32;
            return true;
        }
        return false;
    }
    if (lt.kind == TY_PTR) {
        if ((op == TK_PLUS || op == TK_MINUS) && rval >= -100000000LL && rval <= 100000000LL) {
            uint32_t esz = env->types[lt.base].size;
            int64_t scale = (esz > 1) ? (int64_t)esz : 1LL;
            if (scale <= 1048576LL) {
                int64_t delta = rval * scale;
                if (delta >= -2147483648LL && delta <= 2147483647LL) {
                    if (delta != 0) {
                        if (op == TK_PLUS) a.add_ri64(RAX, (int32_t)delta);
                        else a.sub_ri64(RAX, (int32_t)delta);
                    }
                    out_tid = tu_strip_atomic(*env, ltid);
                    return true;
                }
            }
        } else if ((op == TK_EQ || op == TK_NE) && rval == 0) {
            a.cmp_ri64(RAX, 0);
            a.setcc(op == TK_EQ ? CC_E : CC_NE, RAX);
            out_tid = TID_I32;
            return true;
        }
        return false;
    }
    // Fast constant-shift path for 128-bit integers (`x128 >> 64`, `x128 << 64`, any 0..127 -> branchless!)
    if ((lt.kind == TY_I128 || lt.kind == TY_U128) && (op == TK_SHL || op == TK_SHR) &&
        rval >= 0 && rval < 128) {
        if (rval == 0) {
            out_tid = (lt.kind == TY_U128) ? TID_U128 : TID_I128;
            return true;
        }
        bool is_signed = (lt.kind == TY_I128);
        uint8_t sh = (uint8_t)rval;
        if (op == TK_SHR) {
            if (sh == 64u) {
                a.mov_rm64(R8, RAX, 8);
                if (is_signed) { a.mov_rr64(R9, R8); a.sar_i64(R9, 63); }
                else { a.xor_rr32(R9, R9); }
            } else if (sh > 64u) {
                uint8_t c = (uint8_t)(sh - 64u);
                a.mov_rm64(R8, RAX, 8);
                if (is_signed) { a.mov_rr64(R9, R8); a.sar_i64(R8, c); a.sar_i64(R9, 63); }
                else { a.shr_i64(R8, c); a.xor_rr32(R9, R9); }
            } else {
                a.mov_rm64(R8, RAX, 0);
                a.mov_rm64(R9, RAX, 8);
                a.shr_i64(R8, sh);
                a.mov_rr64(RCX, R9);
                a.shl_i64(RCX, (uint8_t)(64u - sh));
                a.or_rr64(R8, RCX);
                if (is_signed) a.sar_i64(R9, sh); else a.shr_i64(R9, sh);
            }
        } else {
            if (sh == 64u) {
                a.mov_rm64(R9, RAX, 0);
                a.xor_rr32(R8, R8);
            } else if (sh > 64u) {
                a.mov_rm64(R9, RAX, 0);
                a.shl_i64(R9, (uint8_t)(sh - 64u));
                a.xor_rr32(R8, R8);
            } else {
                a.mov_rm64(R8, RAX, 0);
                a.mov_rm64(R9, RAX, 8);
                a.shl_i64(R9, sh);
                a.mov_rr64(RCX, R8);
                a.shr_i64(RCX, (uint8_t)(64u - sh));
                a.or_rr64(R9, RCX);
                a.shl_i64(R8, sh);
            }
        }
        int32_t s = alloc_stack(16, 16);
        a.mov_mr64(RBP, s, R8);
        a.mov_mr64(RBP, s + 8, R9);
        a.lea(RAX, RBP, s, 16);
        out_tid = is_signed ? TID_I128 : TID_U128;
        return true;
    }
    if (!ty_is_int(lt)) return false;
    if (op == TK_SHL || op == TK_SHR) {
        uint32_t pt = tu_strip_atomic(*env, ty_int_promote(*env, ltid));
        bool is64 = (env->types[pt].size == 8);
        bool is_u = (env->types[pt].is_unsigned != 0);
        if (rval < 0 || rval >= (is64 ? 64 : 32)) return false;
        emit_cast(ltid, pt);
        if (rval != 0) {
            if (is64) {
                if (op == TK_SHL) a.shl_i64(RAX, (uint8_t)rval);
                else if (is_u) a.shr_i64(RAX, (uint8_t)rval);
                else a.sar_i64(RAX, (uint8_t)rval);
            } else {
                if (op == TK_SHL) {
                    if (is_u && cf_opt_level(env->compile_flags) >= 2u) {
                        a.shl_i32(RAX, (uint8_t)rval);
                    } else {
                        a.shl_i64(RAX, (uint8_t)rval);
                        if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX);
                    }
                } else if (is_u) {
                    if (cf_opt_level(env->compile_flags) >= 2u) {
                        a.shr_i32(RAX, (uint8_t)rval);
                    } else {
                        a.mov_rr32(RAX, RAX);
                        a.shr_i64(RAX, (uint8_t)rval);
                    }
                } else {
                    if (!(cf_opt_level(env->compile_flags) >= 2u && lt.size == 4u && !lt.is_unsigned)) {
                        a.movsxd_rr(RAX, RAX);
                    }
                    a.sar_i64(RAX, (uint8_t)rval);
                }
            }
        }
        out_tid = pt;
        return true;
    }
    if (cf_opt_level(env->compile_flags) >= 2u && (op == TK_STAR || op == TK_SLASH || op == TK_PERCENT)) {
        uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        uint64_t urhs = fc_opt_arith::norm_int_val(rval, rt);
        uint64_t uval = is64 ? urhs : (uint64_t)(uint32_t)urhs;
        int64_t  sval = is64 ? (int64_t)uval : (int64_t)(int32_t)(uint32_t)uval;
        if (op == TK_STAR) {
            if (fc_opt_arith::emit_opt_const_mul(a, lt, is64, is_u, uval, sval)) {
                out_tid = ctid;
                return true;
            }
        } else {
            if (fc_opt_arith::emit_opt_const_divmod(a, op, lt, is64, is_u, uval, sval)) {
                out_tid = ctid;
                return true;
            }
            return false;
        }
    }
    if (op != TK_PLUS && op != TK_MINUS && op != TK_STAR && op != TK_AMP && op != TK_PIPE && op != TK_CARET &&
        (op < TK_LT || op > TK_NE)) return false;
    uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
    bool is64 = (env->types[ctid].size == 8);
    bool is_u = (env->types[ctid].is_unsigned != 0);
    int64_t imm64 = (rt.size < 8) ? (rt.is_unsigned ? (int64_t)(uint64_t)(uint32_t)rval : (int64_t)(int32_t)rval) : rval;
    if (is64 && (imm64 < -2147483648LL || imm64 > 2147483647LL)) return false;
    if (is64 && !lt.is_unsigned && lt.size < 8) a.movsxd_rr(RAX, RAX);
    int32_t imm32 = (int32_t)imm64;
    if (op == TK_PLUS) {
        if (is64) a.add_ri64(RAX, imm32); else { a.add_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (op == TK_MINUS) {
        if (is64) a.sub_ri64(RAX, imm32); else { a.sub_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (op == TK_STAR) {
        a.imul_rri64(RAX, RAX, imm32);
        if (!is64) { if (is_u) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (op == TK_AMP) {
        if (is64) a.and_ri64(RAX, imm32); else { a.and_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (op == TK_PIPE) {
        if (is64) a.or_ri64(RAX, imm32); else { a.or_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (op == TK_CARET) {
        if (is64) a.xor_ri64(RAX, imm32); else { a.xor_ri32(RAX, imm32); if (!is_u) a.movsxd_rr(RAX, RAX); }
        out_tid = ctid; return true;
    }
    if (is64) a.cmp_ri64(RAX, imm32); else a.cmp_ri32(RAX, imm32);
    uint8_t cc = CC_E;
    if (op == TK_EQ) cc = CC_E;
    else if (op == TK_NE) cc = CC_NE;
    else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
    else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
    else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
    else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
    a.setcc(cc, RAX);
    out_tid = TID_I32;
    return true;
}


// Shared compact integer binary op emitter (+, -, *, <<, >>, &, |, ^, ==, !=, <, <=, >, >=)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_binary_op_fast(uint8_t op, uint32_t ltid, uint32_t rtid) {
    const TypeRec& lt = env->types[ltid];
    const TypeRec& rt = env->types[rtid];
    if (ty_is_int(lt) && ty_is_int(rt)) {
        if (op == TK_SHL || op == TK_SHR) {
            uint32_t pt = tu_strip_atomic(*env, ty_int_promote(*env, ltid));
            a.mov_rr64(RDX, RAX);
            a.mov_rr64(RAX, RCX);
            emit_cast(ltid, pt);
            a.mov_rr64(RCX, RDX);
            bool is64 = (env->types[pt].size == 8);
            bool is_u = env->types[pt].is_unsigned != 0;
            if (op == TK_SHL) { if (is64) a.shl_cl64(RAX); else a.shl_cl32(RAX); }
            else {
                if (is64) { if (is_u) a.shr_cl64(RAX); else a.sar_cl64(RAX); }
                else { if (is_u) a.shr_cl32(RAX); else a.sar_cl32(RAX); }
            }
            if (!is64 && !is_u) a.movsxd_rr(RAX, RAX);
            return pt;
        }
        if (op == TK_PLUS || op == TK_MINUS || op == TK_STAR || op == TK_AMP || op == TK_CARET || op == TK_PIPE ||
            (op >= TK_LT && op <= TK_NE)) {
            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
            bool is64 = (env->types[ctid].size == 8);
            bool is_u = env->types[ctid].is_unsigned != 0;
            if (is64) {
                if (!lt.is_unsigned && lt.size < 8) a.movsxd_rr(RCX, RCX);
                if (!rt.is_unsigned && rt.size < 8) a.movsxd_rr(RAX, RAX);
            }
            if (op == TK_PLUS) {
                if (is64) a.add_rr64(RAX, RCX); else { a.add_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (op == TK_MINUS) {
                if (is64) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (op == TK_STAR) {
                if (is64) a.imul_rr64(RAX, RCX); else { a.imul_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (op == TK_AMP) {
                if (is64) a.and_rr64(RAX, RCX); else { a.and_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (op == TK_CARET) {
                if (is64) a.xor_rr64(RAX, RCX); else { a.xor_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (op == TK_PIPE) {
                if (is64) a.or_rr64(RAX, RCX); else { a.or_rr32(RAX, RCX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                return ctid;
            }
            if (is64) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
            uint8_t cc = CC_E;
            if (op == TK_EQ) cc = CC_E;
            else if (op == TK_NE) cc = CC_NE;
            else if (op == TK_LT) cc = is_u ? CC_B  : CC_L;
            else if (op == TK_LE) cc = is_u ? CC_BE : CC_LE;
            else if (op == TK_GT) cc = is_u ? CC_A  : CC_G;
            else if (op == TK_GE) cc = is_u ? CC_AE : CC_GE;
            a.setcc(cc, RAX);
            return TID_I32;
        }
    }
    return emit_binary_op(op, ltid, rtid);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_emit_binary_op_imm_ni(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid) {
    return try_emit_binary_op_imm(op, ltid, rval, rtid, out_tid);
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_binary_op_fast_ni(uint8_t op, uint32_t ltid, uint32_t rtid) {
    return emit_binary_op_fast(op, ltid, rtid);
}


// Outlined Fast-Path C helper for `arr_or_ptr[imm | local | local +/- imm]` (keeps gen_binop compact in L1I!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_gen_binop_arr_leaf(ExprVal& out_lhs) {
    uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 1u);
    if (rb == UINT32_MAX || rb >= cur.end || (rb != cur.pos + 3u && rb != cur.pos + 5u)) return false;
    uint8_t ka = (rb + 1u < cur.end) ? __ldg(cur.kinds + rb + 1u) : TK_EOF;
    if (ka == TK_LBRACK || ka == TK_DOT || ka == TK_ARROW || ka == TK_LPAREN || ka == TK_INC || ka == TK_DEC) return false;
    uint8_t base_kind = 0; // 1=local_arr, 2=local_ptr, 3=global_arr
    int32_t base_slot = 0;
    uint32_t base_sid = 0, base_tid = 0;
    int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
    if (li >= 0) {
        if (sc->locals[li].kind == 0) {
            base_tid = sc->locals[li].type_id;
            uint8_t bk = env->types[base_tid].kind;
            if (bk == TY_ARRAY) { base_kind = 1; base_slot = sc->locals[li].rbp_off; }
            else if (bk == TY_PTR) { base_kind = 2; base_slot = sc->locals[li].rbp_off; }
        }
    } else {
        int32_t sid = find_global_sym_cached(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (sid >= 0 && env->syms[sid].kind == SYM_VAR && env->types[env->syms[sid].type_id].kind == TY_ARRAY) {
            base_kind = 3; base_sid = (uint32_t)sid; base_tid = env->syms[sid].type_id;
        }
    }
    if (base_kind == 0) return false;
    uint32_t elem_tid = env->types[base_tid].base;
    const TypeRec& et = env->types[elem_tid];
    if (ty_is_agg(et) || et.kind == TY_ARRAY || et.kind == TY_VA_LIST ||
        et.kind == TY_FUNC || et.kind == TY_VOID || et.size == 0) return false;
    uint32_t esz = et.size;
    uint8_t new_as = (base_kind == 2) ? et.addr_space : (env->types[base_tid].addr_space ? env->types[base_tid].addr_space : et.addr_space);
    uint32_t p_i = cur.pos + 2u;
    uint8_t k_i = __ldg(cur.kinds + p_i);
    bool handled_arr = false;
    if (rb == cur.pos + 3u && k_i == TK_INT) {
        uint64_t ic = __ldg(cur.vals + p_i);
        if (ic <= 0x100000ULL) {
            int64_t boff = (int64_t)ic * (int64_t)esz;
            if (boff <= 0x7FFFFFFFLL) {
                if (base_kind == 1 && !new_as && (ka < TK_ASSIGN || ka > TK_OR_ASSIGN)) {
                    emit_load(elem_tid, RBP, base_slot + (int32_t)boff);
                } else {
                    if (base_kind == 1) a.lea(RAX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                    else if (base_kind == 2) a.mov_rm64(RAX, RBP, base_slot);
                    else emit_sym_addr(RAX, base_sid);
                    if (boff != 0) a.add_ri64(RAX, (int32_t)boff);
                    emit_load(elem_tid, RAX, 0, new_as);
                }
                handled_arr = true;
            }
        }
    } else if (k_i == TK_IDENT) {
        bool ok_idx = (rb == cur.pos + 3u);
        uint8_t op_i = 0; uint64_t dval = 0;
        if (!ok_idx && rb == cur.pos + 5u) {
            op_i = __ldg(cur.kinds + p_i + 1u);
            if ((op_i == TK_PLUS || op_i == TK_MINUS) && __ldg(cur.kinds + p_i + 2u) == TK_INT) {
                dval = __ldg(cur.vals + p_i + 2u);
                if (dval <= 0x7FFFFFFFULL) ok_idx = true;
            }
        }
        if (ok_idx) {
            int32_t ili = find_local(__ldg(cur.vals + p_i), cur.src + __ldg(cur.offs + p_i), __ldg(cur.lens + p_i));
            if (ili >= 0 && sc->locals[ili].kind == 0) {
                uint32_t itid = sc->locals[ili].type_id;
                const TypeRec& it = env->types[itid];
                if (ty_is_int(it) && (op_i == 0 || !it.is_unsigned || it.size == 8)) {
                    emit_load(itid, RBP, sc->locals[ili].rbp_off);
                    int64_t scaled_d = (op_i != 0 && dval != 0)
                        ? (((op_i == TK_PLUS) ? (int64_t)dval : -(int64_t)dval) * (int64_t)esz) : 0LL;
                    bool fold_sib = (cf_opt_level(env->compile_flags) >= 2u) &&
                                    (esz == 1u || esz == 2u || esz == 4u || esz == 8u) &&
                                    (scaled_d >= -2147483648LL && scaled_d <= 2147483647LL);
                    if (fold_sib) {
                        if (base_kind == 1) a.lea(RCX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RCX, RBP, base_slot);
                        else emit_sym_addr(RCX, base_sid);
                        uint8_t sc_sh = (esz == 8u) ? 3u : ((esz == 4u) ? 2u : ((esz == 2u) ? 1u : 0u));
                        a.lea_sib(RAX, RCX, RAX, sc_sh, (int32_t)scaled_d);
                        emit_load(elem_tid, RAX, 0, new_as);
                    } else {
                        if (op_i != 0 && dval != 0) {
                            if (op_i == TK_PLUS) a.add_ri64(RAX, (int32_t)dval);
                            else a.sub_ri64(RAX, (int32_t)dval);
                        }
                        if (esz == 8u) a.shl_i64(RAX, 3);
                        else if (esz == 4u) a.shl_i64(RAX, 2);
                        else if (esz == 2u) a.shl_i64(RAX, 1);
                        else if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
                        if (base_kind == 1) a.lea(RCX, RBP, base_slot, env->types[base_tid].size ? env->types[base_tid].size : 8u);
                        else if (base_kind == 2) a.mov_rm64(RCX, RBP, base_slot);
                        else emit_sym_addr(RCX, base_sid);
                        a.add_rr64(RAX, RCX);
                        emit_load(elem_tid, RAX, 0, new_as);
                    }
                    handled_arr = true;
                }
            }
        }
    }
    if (handled_arr) {
        uint8_t base_cm = 0u;
        if (base_kind == 1) base_cm = decay_const_mask(base_tid, sc->local_const_mask[li] & 0x3Fu);
        else if (base_kind == 2) base_cm = sc->local_const_mask[li] & 0x3Fu;
        else {
            uint8_t gcm = env->syms[base_sid].const_mask & 0x3Fu;
            if (gcm == 0u && env->syms[base_sid].section == SEC_RODATA) gcm = 1u;
            base_cm = decay_const_mask(base_tid, gcm);
        }
        uint32_t lb_tok = cur.pos + 1u;
        cur.pos = rb + 1u;
        out_lhs = {elem_tid, true, 0, 0, new_as, 0, (uint8_t)((base_cm >> 1) & 0x3Fu), LVF_DEREF, lb_tok};
        return true;
    }
    return false;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::skip_logical_rhs(uint8_t stop_op) {
    // Skip tokens of an unevaluated `0 && rhs` or `1 || rhs` operand using O(1) d_match jumps!
    const uint32_t* dm = cur.ts->d_match;
    int pd = 0, bd = 0, sd = 0;
    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
            if (dm) { uint32_t m = __ldg(dm + cur.pos); if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1; continue; } }
            if (k == TK_LPAREN) pd++; else if (k == TK_LBRACE) bd++; else sd++;
            cur.pos++; continue;
        }
        if (k == TK_RPAREN) { if (pd == 0) break; pd--; cur.pos++; continue; }
        if (k == TK_RBRACE) { if (bd == 0) break; bd--; cur.pos++; continue; }
        if (k == TK_RBRACK) { if (sd == 0) break; sd--; cur.pos++; continue; }
        if (pd == 0 && bd == 0 && sd == 0) {
            if (k == TK_COMMA || k == TK_SEMI || k == TK_COLON || k == TK_QUEST ||
                (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) || k == TK_LOR ||
                (stop_op == TK_LAND && k == TK_LAND)) {
                break;
            }
        }
        cur.pos++;
    }
}


// Iterative non-recursive binary + parenthesized expression parser with direct imm/leaf emission & const folding!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_binop(int min_prec, int depth) {
    uint32_t sp_base = sc->bin_sp;
    BinFrame* stk = sc->bin_stk + sp_base;
    int sp = 0;
    int sp_lim = (sp_base + 1u < FC_MAX_BIN_FRAMES) ? (int)(FC_MAX_BIN_FRAMES - sp_base - 1u) : 0;
    if (sp_lim > 63) sp_lim = 63;
    uint32_t lhs_tok_s = cur.pos;
    uint32_t clause_tok_s = cur.pos;
    uint32_t lhs_ir_s  = a.pos;
    uint32_t cur_lhs_ir_s = a.pos;
    uint32_t lhs_rel_s = a.num_relocs;
    bool     lhs_ovf_s = a.overflow;
    int8_t   lhs_known_bool = -1;
    bool     has_runtime_lhs = false;
    bool     need_bool_norm  = false;

    ExprVal  lhs{TID_I32, false, 0, 0};
    bool     cur_is_imm = false;
    int64_t  cur_imm    = 0;
    uint32_t cur_imm_ir = 0;
    int32_t  lhs_loc_slot   = 0;
    int32_t  lhs_loc_li     = -1;
    uint32_t lhs_loc_ir_end = 0;

    // Shared -O2+ per-BB fused constant div/mod helper (preserves R9; caches `q = v / C` when `%` follows in BB!)
    auto try_emit_cached_const_divmod = [&](uint8_t dop, uint32_t d_ltid, int32_t v_slot, int32_t v_li,
                                            int64_t d_rval, uint32_t d_rtid, uint32_t after_tok, uint32_t& d_out_tid) -> bool {
        if (cf_opt_level(env->compile_flags) < 2u || a.overflow || v_slot >= 0 ||
            (dop != TK_SLASH && dop != TK_PERCENT)) return false;
        if (v_li >= 0 && (sc->local_vol_mask[v_li] & 1u) != 0u) return false;
        const TypeRec& d_lt = env->types[d_ltid];
        const TypeRec& d_rt = env->types[d_rtid];
        if (!ty_is_int(d_lt) || !ty_is_int(d_rt)) return false;
        uint32_t ctid = ty_usual_arith(*env, d_ltid, d_rtid);
        bool is64 = (env->types[ctid].size == 8);
        bool is_u = (env->types[ctid].is_unsigned != 0);
        uint64_t urhs = fc_opt_arith::norm_int_val(d_rval, d_rt);
        uint64_t uval = is64 ? urhs : (uint64_t)(uint32_t)urhs;
        int64_t  sval = is64 ? (int64_t)uval : (int64_t)(int32_t)(uint32_t)uval;
        if (uval == 0ULL) return false;
        if (!is_u && sval == -1LL) return false;
        uint64_t ad = is_u ? uval : ((sval < 0) ? (0ULL - (uint64_t)sval) : (uint64_t)sval);
        // Only cache non-power-of-2 divisors >= 3 (pow2 div/mod is already 1 shift/mask)
        if (ad < 3ULL || (ad & (ad - 1ULL)) == 0ULL) return false;
        if (a.pos < 4u) return false;
        uint32_t load_pos = a.pos - 1u;
        uint32_t div_s    = a.pos;
        if (!fc_opt_arith::emit_opt_const_divmod(a, TK_SLASH, d_lt, is64, is_u, uval, sval)) {
            a.pos = div_s;
            return false;
        }
        uint32_t div_e = a.pos;
        int32_t  q_slot = 0;
        int32_t  v_sz = d_lt.size ? (int32_t)d_lt.size : 4;
        if (fc_opt_arith::find_bb_cached_div_quotient(
                a, load_pos, div_s, div_e, v_slot, v_sz,
                sc->cases, num_cases, sc->switches, switch_depth, sc->labels, num_labels, q_slot)) {
            if (dop == TK_SLASH) {
                a.pos = load_pos;
                a.mov_rm64(RAX, RBP, q_slot);
            } else {
                a.pos = div_s;
                fc_opt_arith::emit_rem_from_cached_q(a, d_lt, is64, is_u, uval, sval, q_slot);
            }
            d_out_tid = ctid;
            return true;
        }
        // For even non-pow2 `ad = d_odd * 2^k` (e.g. 10 = 5*2, 12 = 3*4), check if `v / d_odd` is ALREADY cached!
        if ((ad & 1ULL) == 0ULL) {
            uint8_t k_sh = (uint8_t)(__ffsll((long long)ad) - 1);
            uint64_t d_odd = ad >> k_sh;
            if (d_odd >= 3ULL && k_sh >= 1u && k_sh <= 62u) {
                a.pos = div_s;
                if (fc_opt_arith::emit_opt_const_divmod(a, TK_SLASH, d_lt, is64, is_u, d_odd, (int64_t)d_odd)) {
                    uint32_t odd_e = a.pos;
                    int32_t  q_odd_slot = 0;
                    if (fc_opt_arith::find_bb_cached_div_quotient(
                            a, load_pos, div_s, odd_e, v_slot, v_sz,
                            sc->cases, num_cases, sc->switches, switch_depth, sc->labels, num_labels, q_odd_slot)) {
                        a.pos = (dop == TK_SLASH) ? load_pos : div_s;
                        fc_opt_arith::emit_divmod_from_odd_q(
                            a, dop == TK_PERCENT, d_lt, is64, is_u, ad, sval, k_sh, q_odd_slot);
                        d_out_tid = ctid;
                        return true;
                    }
                }
                a.pos = div_s;
                if (dop == TK_SLASH) {
                    fc_opt_arith::emit_opt_const_divmod(a, TK_SLASH, d_lt, is64, is_u, uval, sval);
                }
            }
        }
        if (dop == TK_SLASH) {
            // Scan past parenthesized subexpression `cur.end` using `cur.ts->total_tokens` so `(v / 3) + ...` sees `%` / `/` ahead!
            bool has_reuse_ahead = false;
            bool is_odd_d = ((ad & 1ULL) != 0ULL);
            uint32_t max_tok = cur.ts ? cur.ts->total_tokens : cur.end;
            uint32_t lim = (after_tok + 160u < max_tok) ? (after_tok + 160u) : max_tok;
            for (uint32_t p = after_tok; p < lim; p++) {
                uint8_t pk = __ldg(cur.kinds + p);
                if (pk == TK_PERCENT || (is_odd_d && pk == TK_SLASH)) { has_reuse_ahead = true; break; }
                if (pk == TK_RBRACE || pk == TK_EOF) break;
            }
            if (has_reuse_ahead && !a.overflow) {
                int32_t new_qs = alloc_stack(8, 8);
                a.mov_mr64(RBP, new_qs, RAX);
            }
            d_out_tid = ctid;
            return true;
        }
        // dop == TK_PERCENT with no prior cached quotient: rewind & emit normal const modulo
        a.pos = div_s;
        return false;
    };

fetch_operand:
    cur_lhs_ir_s = a.pos;
    lhs_loc_slot = 0; lhs_loc_li = -1; lhs_loc_ir_end = 0;
    while (true) {
        uint32_t next_p = 0, tid_f = 0;
        int64_t  iv_f = 0;
        int32_t  slot_f = 0, li_f = -1;
        if (try_peek_imm_leaf(next_p, iv_f, tid_f)) {
            cur_imm_ir = a.pos;
            a.mov_ri64(RAX, (uint64_t)iv_f);
            cur.pos = next_p;
            lhs = {tid_f, false, 0, 0, 0, 0, 0, (iv_f == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
            cur_is_imm = true;
            cur_imm = iv_f;
            break;
        }
        if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f, &li_f)) {
            uint32_t loc_tok = cur.pos;
            emit_load(tid_f, RBP, slot_f);
            cur.pos = next_p;
            uint8_t lcm = (li_f >= 0) ? (sc->local_const_mask[li_f] & 0x3Fu) : 0u;
            uint8_t lfl = (li_f >= 0) ? sc->local_flags[li_f] : 0u;
            lhs = {tid_f, true, 0, 0, 0, 0, lcm, lfl, loc_tok};
            cur_is_imm = false;
            has_runtime_lhs = true;
            lhs_loc_slot   = slot_f;
            lhs_loc_li     = li_f;
            lhs_loc_ir_end = a.pos;
            break;
        }
        // Fast-Path A: Unary `~`, `!`, `-`, `+` on immediate or local scalar leaf (e.g. `~(e)`, `-1`, `!x`!)
        {
            uint8_t uk = cur.kind();
            if (uk == TK_TILDE || uk == TK_BANG || uk == TK_MINUS || uk == TK_PLUS) {
                uint32_t save_up = cur.pos;
                cur.pos++;
                if (try_peek_imm_leaf(next_p, iv_f, tid_f) && ty_is_int(env->types[tid_f])) {
                    uint32_t pt = ty_int_promote(*env, tid_f);
                    bool is64 = (env->types[pt].size == 8);
                    bool is_u = (env->types[pt].is_unsigned != 0);
                    int64_t rv = iv_f;
                    uint32_t rt_u = pt;
                    if (uk == TK_MINUS) {
                        rv = is64 ? (int64_t)(0ULL - (uint64_t)iv_f)
                                  : (is_u ? (int64_t)(uint32_t)(0u - (uint32_t)iv_f) : (int64_t)(int32_t)(0u - (uint32_t)iv_f));
                    } else if (uk == TK_TILDE) {
                        rv = is64 ? ~iv_f
                                  : (is_u ? (int64_t)(uint32_t)(~(uint32_t)iv_f) : (int64_t)(int32_t)(~(uint32_t)iv_f));
                    } else if (uk == TK_BANG) {
                        rv = (iv_f == 0) ? 1 : 0; rt_u = TID_I32;
                    }
                    cur_imm_ir = a.pos;
                    a.mov_ri64(RAX, (uint64_t)rv);
                    cur.pos = next_p;
                    lhs = {rt_u, false, 0, 0, 0, 0, 0, (rv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                    cur_is_imm = true;
                    cur_imm = rv;
                    break;
                }
                if (try_peek_local_scalar_leaf(next_p, slot_f, tid_f) &&
                    (ty_is_int(env->types[tid_f]) || (uk == TK_BANG && env->types[tid_f].kind == TY_PTR))) {
                    emit_load(tid_f, RBP, slot_f);
                    cur.pos = next_p;
                    if (uk == TK_BANG) {
                        a.test_rr64(RAX, RAX); a.setcc(CC_E, RAX);
                        lhs = {TID_I32, false, 0, 0};
                    } else {
                        uint32_t pt = ty_int_promote(*env, tid_f);
                        emit_cast(tid_f, pt);
                        bool is64 = (env->types[pt].size == 8);
                        bool is_u = (env->types[pt].is_unsigned != 0);
                        if (uk == TK_MINUS) { if (is64) a.neg64(RAX); else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                        else if (uk == TK_TILDE) { if (is64) a.not64(RAX); else { a.not32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); } }
                        lhs = {pt, false, 0, 0};
                    }
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
                cur.pos = save_up;
            }
        }
        // Fast-Path B: `local_ptr->field` & `local_struct.field` (0 ABI calls, zero-rewind compatible on `->`!)
        if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_ARROW || cur.kind(1) == TK_DOT) && cur.kind(2) == TK_IDENT) {
            bool is_arr = (cur.kind(1) == TK_ARROW);
            uint8_t k3 = cur.kind(3);
            if (k3 != TK_LBRACK && k3 != TK_DOT && k3 != TK_ARROW && k3 != TK_LPAREN && k3 != TK_INC && k3 != TK_DEC &&
                (is_arr || k3 < TK_ASSIGN || k3 > TK_OR_ASSIGN)) {
                int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0 && sc->locals[li].kind == 0) {
                    uint32_t btid = sc->locals[li].type_id;
                    uint32_t stid = UINT32_MAX;
                    if (is_arr && env->types[btid].kind == TY_PTR) stid = env->types[btid].base;
                    else if (!is_arr && ty_is_agg(env->types[btid])) stid = btid;
                    if (stid != UINT32_MAX) {
                        FieldRec f{}; uint32_t ex = 0;
                        if (find_field_cached(stid, cur.tok_val(2), cur.tok_str(2), cur.tok_len(2), f, ex) &&
                            f.bit_width == 0 && f.type_id < env->max_types) {
                            const TypeRec& ft = env->types[f.type_id];
                            if (!ty_is_agg(ft) && ft.kind != TY_ARRAY && ft.kind != TY_VA_LIST &&
                                ft.kind != TY_FUNC && ft.kind != TY_VOID) {
                                uint32_t field_tok = cur.pos + 2u;
                                uint32_t off = f.offset + ex;
                                uint8_t new_as = is_arr ? env->types[stid].addr_space : 0;
                                if (!new_as) new_as = ft.addr_space;
                                if (is_arr) {
                                    a.mov_rm64(RAX, RBP, sc->locals[li].rbp_off);
                                    if (!new_as && (k3 < TK_ASSIGN || k3 > TK_OR_ASSIGN) && off <= 0x7FFFFFFFu) {
                                        emit_load(f.type_id, RAX, (int32_t)off, 0);
                                        const TypeRec& st_tr = env->types[stid];
                                        uint32_t fl_sz = (ft.kind == TY_PTR) ? 8u : ft.size;
                                        if (st_tr.kind == TY_STRUCT && st_tr.size > 0u && st_tr.size <= 64u &&
                                            fl_sz > 0u && off + fl_sz <= st_tr.size &&
                                            !a.overflow && a.pos > 0u && a.pos <= a.cap) {
                                            a.ops[a.pos - 1u].aux = st_tr.size;
                                        }
                                    } else {
                                        if (off > 0) a.add_ri64(RAX, (int32_t)off);
                                        emit_load(f.type_id, RAX, 0, new_as);
                                    }
                                } else {
                                    emit_load(f.type_id, RBP, sc->locals[li].rbp_off + (int32_t)off);
                                }
                                uint8_t base_cm = sc->local_const_mask[li] & 0x3Fu;
                                uint8_t obj_c = is_arr ? ((base_cm >> 1) & 1u) : (base_cm & 1u);
                                uint8_t res_cm = (uint8_t)(obj_c | (f.const_mask & 0x3Fu));
                                cur.pos += 3u;
                                last_member_tok = field_tok;
                                lhs = {f.type_id, true, 0, 0, new_as, 0, res_cm, LVF_MEMBER, field_tok};
                                cur_is_imm = false;
                                has_runtime_lhs = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        // Fast-Path C (outlined): `arr_or_ptr[imm | local | local +/- imm]` (-O2+ register-direct array leaf)
        if constexpr (!KERNEL_MODEL) {
            if (cf_opt_level(env->compile_flags) >= 2u &&
                cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.ts->d_match) {
                if (try_gen_binop_arr_leaf(lhs)) {
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    break;
                }
            }
        }
        // Fast-Path D: Direct global function call `foo(...)` from gen_binop (skips gen_unary + gen_postfix + gen_primary!)
        if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LPAREN && cur.ts->d_match) {
            uint32_t rp = __ldg(cur.ts->d_match + cur.pos + 1u);
            if (rp != UINT32_MAX && rp < cur.end) {
                uint8_t ka = (rp + 1u < cur.end) ? __ldg(cur.kinds + rp + 1u) : TK_EOF;
                if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN && ka != TK_INC && ka != TK_DEC) {
                    uint64_t fh = cur.tok_val();
                    const char* fnm = cur.tok_str();
                    uint32_t fnl = cur.tok_len();
                    bool is_named_bi = (fnl == 6u && fh == fnv1a_cstr("alloca")) ||
                                       (fnl > 10u && fnm[0] == '_' && fnm[1] == '_' && fnm[2] == 'b') ||
                                       (fnl > 9u  && fnm[0] == '_' && fnm[1] == '_' && fnm[2] == 'a') ||
                                       (fnl > 7u  && fnm[0] == '_' && fnm[1] == '_' && fnm[2] == 's');
                    if (!is_named_bi && find_local(fh, fnm, fnl) < 0) {
                        int32_t fsid = find_global_sym_cached(fh, fnm, fnl);
                        if (fsid >= 0 && env->syms[fsid].kind == SYM_FUNC) {
                            uint32_t call_tok = cur.pos;
                            cur.pos++;
                            sc->bin_sp = sp_base + (uint32_t)sp;
                            lhs = gen_call(env->syms[fsid].type_id, fsid, depth + 1, call_tok);
                            sc->bin_sp = sp_base + (uint32_t)sp;
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            break;
                        }
                    }
                }
            }
        }
        if (cur.kind() == TK_LPAREN && cur.ts->d_match && sp < sp_lim) {
            const uint32_t* dm = cur.ts->d_match;
            uint32_t outer_rp = __ldg(dm + cur.pos);
            if (outer_rp != UINT32_MAX && outer_rp < cur.end && outer_rp > cur.pos + 1u) {
                uint8_t ka = (outer_rp + 1u < cur.end) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
                if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN &&
                    ka != TK_INC && ka != TK_DEC && ka != TK_LBRACE) {
                    // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions!
                    if (outer_rp > cur.pos + 16u) {
                        const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, outer_rp + 1u)];
                        if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == outer_rp + 1u &&
                            m1.status == 1u && m1.is_bool_expr == 1u) {
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, (uint32_t)m1.val);
                            cur.pos = outer_rp + 1u;
                            lhs = {TID_I32, false, 0, 0};
                            cur_is_imm = true;
                            cur_imm = m1.val;
                            break;
                        }
                        const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, outer_rp)];
                        if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == outer_rp &&
                            m2.status == 1u && m2.is_bool_expr == 1u) {
                            cur_imm_ir = a.pos;
                            a.mov_ri32(RAX, (uint32_t)m2.val);
                            cur.pos = outer_rp + 1u;
                            lhs = {TID_I32, false, 0, 0};
                            cur_is_imm = true;
                            cur_imm = m2.val;
                            break;
                        }
                    }
                    uint32_t in_s = cur.pos + 1u, in_e = outer_rp;
                    while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN && __ldg(dm + in_s) == in_e - 1u) {
                        in_s++; in_e--;
                    }
                    uint8_t ik = __ldg(cur.kinds + in_s);
                    uint8_t ik1 = (in_s + 1u < in_e) ? __ldg(cur.kinds + in_s + 1u) : TK_EOF;
                    bool is_simple_assign = (ik == TK_IDENT && ik1 >= TK_ASSIGN && ik1 <= TK_OR_ASSIGN);
                    bool def_expr = !is_simple_assign &&
                                    (ik == TK_LPAREN || ik == TK_INT || ik == TK_CHAR || ik == TK_MINUS ||
                                     ik == TK_PLUS || ik == TK_TILDE || ik == TK_BANG || ik == TK_STAR || ik == TK_AMP);
                    if (!def_expr && !is_simple_assign && ik == TK_IDENT) {
                        uint64_t ih = __ldg(cur.vals + in_s);
                        const char* inm = cur.src + __ldg(cur.offs + in_s);
                        uint32_t inl = __ldg(cur.lens + in_s);
                        int32_t li = find_local(ih, inm, inl);
                        if (li >= 0 && sc->locals[li].kind != 2) {
                            def_expr = true;
                        } else if (li < 0) {
                            bool is_ltd = false;
                            for (uint32_t ti = 0; ti < num_ltypedefs; ti++) {
                                if (sc->ltypedefs[ti].hash == ih && sc->ltypedefs[ti].len == inl) { is_ltd = true; break; }
                            }
                            if (!is_ltd) {
                                int32_t gsid = find_global_sym_cached(ih, inm, inl);
                                if (gsid >= 0 && env->syms[gsid].kind != SYM_TYPEDEF) def_expr = true;
                            }
                        }
                    }
                    if (def_expr) {
                        uint32_t save_la = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                        int64_t packed = (int64_t)(((uint64_t)save_la << 32) | (uint64_t)a.num_relocs);
                        stk[sp++] = {1, 0, 0, a.overflow ? (uint8_t)1u : (uint8_t)0u,
                                     cur.end, outer_rp, in_s, a.pos, cur.pos, 0u, {0, 0, 0}, packed};
                        sc->bin_sp = sp_base + (uint32_t)sp;
                        cur.pos = in_s;
                        cur.end = in_e;
                        continue;
                    }
                }
            }
        }
        uint32_t un_ir_s  = a.pos;
        uint32_t un_rel_s = a.num_relocs;
        uint32_t un_nl_s  = num_labels;
        uint32_t un_as_s  = asm_seq;
        sc->bin_sp = sp_base + (uint32_t)sp;
        lhs = gen_unary(depth);
        int64_t folded_un = 0;
        if (cf_opt_level(env->compile_flags) >= 2u &&
            num_labels == un_nl_s && asm_seq == un_as_s &&
            ty_is_int(env->types[lhs.type_id]) &&
            fc_opt_arith::try_fold_rax_imm_seq(a, un_ir_s, un_rel_s, folded_un)) {
            a.pos = un_ir_s;
            cur_imm_ir = a.pos;
            a.mov_ri64(RAX, (uint64_t)folded_un);
            cur_is_imm = true;
            cur_imm = folded_un;
            break;
        }
        cur_is_imm = false;
        has_runtime_lhs = true;
        break;
    }

    while (true) {
        uint8_t op = (cur.pos < cur.end) ? cur.kind() : TK_EOF;
        int prec = binop_prec_of(op);

        // Step 2A: Reduce pending binary ops with precedence >= prec (or all if prec < 3)
        while (sp > 0 && stk[sp - 1].kind == 0 && (prec < 3 || stk[sp - 1].prec >= prec)) {
            const BinFrame& f = stk[--sp];
            uint32_t rtid = ty_decay(*env, lhs.type_id);
            uint8_t rcm = decay_const_mask(lhs.type_id, lhs.const_mask);
            check_binop_types(f.op, f.u0, rtid, f.op_tok, f.pad_bf[0], (uint8_t)lhs.lval_flags);
            bool lhs_in_imm = (f.flags & 2u) != 0;
            bool lfloat     = (f.flags & 1u) != 0;
            if (lhs_in_imm) {
                int64_t fv = 0; uint32_t ftid = 0;
                if (cur_is_imm && try_fold_int_const(f.op, f.u0, f.imm, rtid, cur_imm, fv, ftid)) {
                    a.pos = cur_imm_ir;
                    a.mov_ri64(RAX, (uint64_t)fv);
                    lhs = {ftid, false, 0, 0, 0, 0, 0, (fv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                    cur_imm = fv;
                    continue;
                }
                uint32_t imm_res_tid = 0;
                if (cf_opt_level(env->compile_flags) >= 2u &&
                    ty_is_int(env->types[f.u0]) && ty_is_int(env->types[rtid])) {
                    // `0 - x` -> single `NEG` instruction! (e.g. `avail & (0u - avail)` in bitboard code!)
                    if (f.op == TK_MINUS && f.imm == 0) {
                        uint32_t ctid = ty_usual_arith(*env, f.u0, rtid);
                        bool is64 = (env->types[ctid].size == 8);
                        bool is_u = (env->types[ctid].is_unsigned != 0);
                        const TypeRec& rt_n = env->types[rtid];
                        if (is64 && !rt_n.is_unsigned && rt_n.size < 8) a.movsxd_rr(RAX, RAX);
                        if (is64) a.neg64(RAX);
                        else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                        lhs = {ctid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        lhs_loc_slot = 0;
                        continue;
                    }
                    uint8_t flip_op = 0u;
                    if (f.op == TK_STAR || f.op == TK_PLUS || f.op == TK_AMP ||
                        f.op == TK_PIPE || f.op == TK_CARET || f.op == TK_EQ || f.op == TK_NE) flip_op = f.op;
                    else if (f.op == TK_LT) flip_op = TK_GT;
                    else if (f.op == TK_LE) flip_op = TK_GE;
                    else if (f.op == TK_GT) flip_op = TK_LT;
                    else if (f.op == TK_GE) flip_op = TK_LE;
                    if (flip_op != 0u && try_emit_binary_op_imm_ni(flip_op, rtid, f.imm, f.u0, imm_res_tid)) {
                        lhs = {imm_res_tid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        lhs_loc_slot = 0;
                        continue;
                    }
                }
                a.mov_ri64(RCX, (uint64_t)f.imm);
            } else {
                // 1-instruction hardware 64x64->128 multiply (`IR_MUL64` / `IR_IMUL64`) when operands are <=64-bit casts or ints!
                if (cf_opt_level(env->compile_flags) >= 2u && !lfloat && f.op == TK_STAR) {
                    const TypeRec& flt = env->types[f.u0];
                    const TypeRec& frt = env->types[rtid];
                    bool fl128 = (flt.kind == TY_I128 || flt.kind == TY_U128);
                    bool fr128 = (frt.kind == TY_I128 || frt.kind == TY_U128);
                    if (fl128 || fr128) {
                        uint8_t lw = f.pad_bf[1]; // 1=unboxed u64 on stack, 2=unboxed s64 on stack, 0=normal
                        if (lw == 0u && !fl128 && ty_is_int(flt)) {
                            lw = (flt.is_unsigned || flt.kind == TY_BOOL) ? 1u : 2u;
                        }
                        uint8_t rw = 0u;
                        if (fr128) {
                            fc_opt_arith::try_unbox_i128_cast(a, f.u2, rw);
                        } else if (ty_is_int(frt)) {
                            rw = (frt.is_unsigned || frt.kind == TY_BOOL) ? 1u : 2u;
                        }
                        uint32_t res128 = (flt.kind == TY_U128 || frt.kind == TY_U128) ? TID_U128 : TID_I128;
                        if (lw != 0u && rw != 0u) {
                            if (!fr128 && frt.size < 8) emit_cast(rtid, (rw == 1u) ? TID_U64 : TID_I64);
                            a.pop(RCX);
                            if (f.pad_bf[1] == 0u && !fl128 && flt.size < 8) {
                                if (lw == 2u) a.movsxd_rr(RCX, RCX);
                                else if (flt.size == 4) a.mov_rr32(RCX, RCX);
                                else if (flt.size == 2) a.movzx_rr16(RCX, RCX);
                                else if (flt.size == 1) a.movzx_rr8(RCX, RCX);
                            }
                            if (lw == 1u && rw == 1u) {
                                a.mul64(RCX);
                            } else if (lw == 2u && rw == 2u) {
                                a.imul64(RCX);
                            } else {
                                if (lw == 2u) { a.mov_rr64(R8, RCX); a.mov_rr64(R9, RAX); }
                                else          { a.mov_rr64(R8, RAX); a.mov_rr64(R9, RCX); }
                                a.mul64(RCX);
                                a.sar_i64(R8, 63);
                                a.and_rr64(R8, R9);
                                a.sub_rr64(RDX, R8);
                            }
                            int32_t s = alloc_stack(16, 16);
                            a.mov_mr64(RBP, s, RAX);
                            a.mov_mr64(RBP, s + 8, RDX);
                            a.lea(RAX, RBP, s, 16);
                            lhs = {res128, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                        if (lw != 0u && rw == 0u && fr128) {
                            a.pop(RCX);
                            if (f.pad_bf[1] == 0u && !fl128 && flt.size < 8) {
                                if (lw == 2u) a.movsxd_rr(RCX, RCX);
                                else if (flt.size == 4) a.mov_rr32(RCX, RCX);
                            }
                            a.mov_rm64(R8, RAX, 0);
                            a.mov_rm64(R9, RAX, 8);
                            a.imul_rr64(R9, RCX);
                            if (lw == 2u) {
                                a.mov_rr64(R10, RCX);
                                a.sar_i64(R10, 63);
                                a.and_rr64(R10, R8);
                                a.sub_rr64(R9, R10);
                            }
                            a.mov_rr64(RAX, R8);
                            a.mul64(RCX);
                            a.add_rr64(RDX, R9);
                            int32_t s = alloc_stack(16, 16);
                            a.mov_mr64(RBP, s, RAX);
                            a.mov_mr64(RBP, s + 8, RDX);
                            a.lea(RAX, RBP, s, 16);
                            lhs = {res128, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                        if (lw == 0u && rw != 0u && fl128) {
                            if (!fr128 && frt.size < 8) emit_cast(rtid, (rw == 1u) ? TID_U64 : TID_I64);
                            a.mov_rr64(RCX, RAX);
                            a.pop(R10);
                            a.mov_rm64(R8, R10, 0);
                            a.mov_rm64(R9, R10, 8);
                            a.imul_rr64(R9, RCX);
                            if (rw == 2u) {
                                a.mov_rr64(R11, RCX);
                                a.sar_i64(R11, 63);
                                a.and_rr64(R11, R8);
                                a.sub_rr64(R9, R11);
                            }
                            a.mov_rr64(RAX, R8);
                            a.mul64(RCX);
                            a.add_rr64(RDX, R9);
                            int32_t s = alloc_stack(16, 16);
                            a.mov_mr64(RBP, s, RAX);
                            a.mov_mr64(RBP, s + 8, RDX);
                            a.lea(RAX, RBP, s, 16);
                            lhs = {res128, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                    }
                }
                uint32_t imm_res_tid = 0;
                if (!lfloat && cur_is_imm && cur_imm_ir == f.u2 && a.num_relocs == f.u3 && !a.overflow) {
                    uint32_t save_p = a.pos;
                    a.pos = f.u1;
                    if (try_emit_binary_op_imm_ni(f.op, f.u0, cur_imm, rtid, imm_res_tid)) {
                        uint8_t res_cm = (env->types[imm_res_tid].kind == TY_PTR) ? (uint8_t)(f.lhs_cm & ~1u) : 0u;
                        lhs = {imm_res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                        cur_is_imm = false;
                        has_runtime_lhs = true;
                        lhs_loc_slot = 0;
                        cur_lhs_ir_s = (uint32_t)f.imm;
                        continue;
                    }
                    a.pos = save_p;
                }
                if constexpr (!KERNEL_MODEL) {
                    if (cf_opt_level(env->compile_flags) >= 2u && !lfloat && !func_has_volatile &&
                        !a.overflow && a.num_relocs == f.u3 &&
                        (f.op == TK_PIPE || f.op == TK_CARET || f.op == TK_PLUS) &&
                        ty_is_int(env->types[f.u0]) && ty_is_int(env->types[rtid])) {
                        uint32_t rot_ctid = ty_usual_arith(*env, f.u0, rtid);
                        uint32_t rot_sz   = env->types[rot_ctid].size;
                        if ((rot_sz == 4u || rot_sz == 8u) &&
                            fc_opt_arith::try_fuse_ir_rotate_binop(
                                a, (uint32_t)f.imm, f.u1, f.u2, rot_sz == 8u, env->types[rot_ctid].is_unsigned != 0)) {
                            lhs = {rot_ctid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            cur_lhs_ir_s = (uint32_t)f.imm;
                            continue;
                        }
                    }
                }
                if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
                else a.pop(RCX);
            }
            uint32_t res_tid = emit_binary_op_fast_ni(f.op, f.u0, rtid);
            uint8_t res_cm = 0u;
            if (env->types[res_tid].kind == TY_PTR) {
                if (env->types[f.u0].kind == TY_PTR) res_cm = (uint8_t)(f.lhs_cm & ~1u);
                else if (env->types[rtid].kind == TY_PTR) res_cm = (uint8_t)(rcm & ~1u);
            }
            lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
            cur_is_imm = false;
            has_runtime_lhs = true;
            lhs_loc_slot = 0;
            if (!lhs_in_imm) cur_lhs_ir_s = (uint32_t)f.imm;
        }

        // Step 2B: Close opened parenthesized frame `kind == 1`
        if (sp > 0 && stk[sp - 1].kind == 1) {
            if (cur.pos >= cur.end) {
                const BinFrame f = stk[--sp];
                sc->bin_sp = sp_base + (uint32_t)sp;
                cur.end = f.u0;
                cur.pos = f.u1 + 1u;
                cur_lhs_ir_s = f.u3;
                continue;
            }
            if (prec < 3) {
                const BinFrame f = stk[--sp];
                sc->bin_sp = sp_base + (uint32_t)sp;
                uint32_t saved_end = f.u0;
                uint32_t outer_rp  = f.u1;
                uint32_t in_s      = f.u2;
                uint32_t ir_s      = f.u3;
                uint32_t rel_s     = (uint32_t)((uint64_t)f.imm & 0xFFFFFFFFULL);
                uint32_t save_la   = (uint32_t)((uint64_t)f.imm >> 32);
                uint32_t cur_la    = ((num_labels & 0xFFFFu) << 16) ^ (asm_seq & 0xFFFFu);
                if (op == TK_QUEST) {
                    lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                    while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                } else if (op == TK_COMMA) {
                    while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                } else if (cur_la == save_la) {
                    a.pos = ir_s; a.num_relocs = rel_s; a.overflow = (f.flags != 0);
                    cur.pos = in_s;
                    lhs = gen_expr(depth + 1);
                } else {
                    while (cur.pos < cur.end && (cur.kind() == TK_LAND || cur.kind() == TK_LOR)) {
                        bool is_and = (cur.kind() == TK_LAND);
                        cur.pos++;
                        uint32_t j_sc = emit_branch_cond(ty_decay(*env, lhs.type_id), is_and);
                        ExprVal rv = gen_binop(is_and ? 3 : 2, depth + 1);
                        uint32_t j_sc2 = emit_branch_cond(ty_decay(*env, rv.type_id), is_and);
                        a.mov_ri32(RAX, is_and ? 1 : 0);
                        uint32_t j_end = a.jmp_rel32();
                        a.patch_branch(j_sc, a.pos); a.patch_branch(j_sc2, a.pos);
                        a.mov_ri32(RAX, is_and ? 0 : 1);
                        a.patch_branch(j_end, a.pos);
                        lhs = {TID_I32, false, 0, 0};
                    }
                    if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, in_s, ir_s, rel_s, f.flags != 0, depth);
                    while (cur.match(TK_COMMA)) lhs = gen_assign(depth + 1);
                }
                cur.end = saved_end;
                cur.pos = outer_rp + 1u;
                cur_is_imm = false;
                has_runtime_lhs = true;
                continue;
            }
        }

        // Step 2C: Top-level exit or `&&` / `||`
        if (sp == 0) {
            if (prec == 0 || prec < min_prec) break;
            if (op == TK_LAND) {
                uint32_t lhs_tok_e = cur.pos;
                uint32_t op_tok = cur.pos;
                cur.pos++;
                uint32_t ltid = ty_decay(*env, lhs.type_id);
                check_scalar_cond(ltid, op_tok);
                int64_t lcv = 0;
                bool lknown = (lhs_known_bool >= 0);
                if (lknown) lcv = lhs_known_bool;
                else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                         if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                         is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                if (lknown && lcv == 0) {
                    if (!has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        cur_imm_ir = a.pos;
                        a.mov_ri32(RAX, 0);
                        cur_is_imm = true; cur_imm = 0;
                    } else {
                        a.mov_ri32(RAX, 0);
                        cur_is_imm = false;
                    }
                    skip_logical_rhs(TK_LAND);
                    lhs = {TID_I32, false, 0, 0};
                    lhs_known_bool = 0;
                    need_bool_norm = false;
                    clause_tok_s = cur.pos;
                    continue;
                }
                if (lknown && lcv != 0 && !has_runtime_lhs) {
                    a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                    lhs_tok_s = cur.pos;
                    clause_tok_s = cur.pos;
                    lhs = gen_binop(prec + 1, depth + 1);
                    check_scalar_cond(ty_decay(*env, lhs.type_id), op_tok);
                    lhs_known_bool = -1;
                    cur_is_imm = false;
                    need_bool_norm = true;
                    continue;
                }
                lhs_known_bool = -1;
                need_bool_norm = false;
                uint32_t j_false = emit_branch_cond(ltid, true);
                clause_tok_s = cur.pos;
                ExprVal rhs = gen_binop(prec + 1, depth + 1);
                check_scalar_cond(ty_decay(*env, rhs.type_id), op_tok);
                uint32_t j_false2 = emit_branch_cond(ty_decay(*env, rhs.type_id), true);
                a.mov_ri32(RAX, 1);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_false, a.pos);
                a.patch_branch(j_false2, a.pos);
                a.mov_ri32(RAX, 0);
                a.patch_branch(j_end, a.pos);
                lhs = {TID_I32, false, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
                continue;
            }
            if (op == TK_LOR) {
                uint32_t lhs_tok_e = cur.pos;
                uint32_t op_tok = cur.pos;
                cur.pos++;
                uint32_t ltid = ty_decay(*env, lhs.type_id);
                check_scalar_cond(ltid, op_tok);
                int64_t lcv = 0;
                bool lknown = (lhs_known_bool >= 0);
                if (lknown) lcv = lhs_known_bool;
                else if (!has_runtime_lhs && cur_is_imm) { lcv = cur_imm; lknown = true; }
                else if (!has_runtime_lhs && a.try_get_single_imm(lhs_ir_s, lcv)) lknown = true;
                else if ((!has_runtime_lhs || is_kernel_model() || (lhs_tok_e - clause_tok_s <= 4u)) &&
                         if_cond_maybe_const(clause_tok_s, lhs_tok_e) &&
                         is_range_const_bool(clause_tok_s, lhs_tok_e, lcv)) lknown = true;
                if (lknown && lcv != 0) {
                    if (!has_runtime_lhs) {
                        a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                        cur_imm_ir = a.pos;
                        a.mov_ri32(RAX, 1);
                        cur_is_imm = true; cur_imm = 1;
                    } else {
                        a.mov_ri32(RAX, 1);
                        cur_is_imm = false;
                    }
                    skip_logical_rhs(TK_LOR);
                    lhs = {TID_I32, false, 0, 0};
                    lhs_known_bool = 1;
                    need_bool_norm = false;
                    clause_tok_s = cur.pos;
                    continue;
                }
                if (lknown && lcv == 0 && !has_runtime_lhs) {
                    a.pos = lhs_ir_s; a.num_relocs = lhs_rel_s; a.overflow = lhs_ovf_s;
                    lhs_tok_s = cur.pos;
                    clause_tok_s = cur.pos;
                    lhs = gen_binop(prec + 1, depth + 1);
                    check_scalar_cond(ty_decay(*env, lhs.type_id), op_tok);
                    lhs_known_bool = -1;
                    cur_is_imm = false;
                    need_bool_norm = true;
                    continue;
                }
                lhs_known_bool = -1;
                need_bool_norm = false;
                uint32_t j_true = emit_branch_cond(ltid, false);
                clause_tok_s = cur.pos;
                ExprVal rhs = gen_binop(prec + 1, depth + 1);
                check_scalar_cond(ty_decay(*env, rhs.type_id), op_tok);
                uint32_t j_true2 = emit_branch_cond(ty_decay(*env, rhs.type_id), false);
                a.mov_ri32(RAX, 0);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_true, a.pos);
                a.patch_branch(j_true2, a.pos);
                a.mov_ri32(RAX, 1);
                a.patch_branch(j_end, a.pos);
                lhs = {TID_I32, false, 0, 0};
                cur_is_imm = false;
                has_runtime_lhs = true;
                continue;
            }
            lhs_known_bool = -1;
            need_bool_norm = false;
        }

        // Binary operator with prec >= 3
        uint32_t op_tok = cur.pos;
        cur.pos++;
        uint32_t ltid = ty_decay(*env, lhs.type_id);
        uint8_t lcm = decay_const_mask(lhs.type_id, lhs.const_mask);

        // Fast-Path 1: Direct Immediate-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
        {
            uint32_t imm_next = 0, rtid = 0; int64_t rval = 0;
            if (try_peek_imm_leaf(imm_next, rval, rtid)) {
                uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                if (binop_prec_of(nk) <= prec) {
                    int64_t fv = 0; uint32_t ftid = 0;
                    if (cur_is_imm && try_fold_int_const(op, ltid, cur_imm, rtid, rval, fv, ftid)) {
                        a.pos = cur_imm_ir;
                        a.mov_ri64(RAX, (uint64_t)fv);
                        cur.pos = imm_next;
                        lhs = {ftid, false, 0, 0, 0, 0, 0, (fv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                        cur_imm = fv;
                        continue;
                    }
                    if (check_binop_types(op, ltid, rtid, op_tok, (uint8_t)lhs.lval_flags, (rval == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u)) {
                        if ((op == TK_SLASH || op == TK_PERCENT) && lhs_loc_slot < 0 && a.pos == lhs_loc_ir_end &&
                            try_emit_cached_const_divmod(op, ltid, lhs_loc_slot, lhs_loc_li, rval, rtid, imm_next, ftid)) {
                            cur.pos = imm_next;
                            lhs = {ftid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                        if (try_emit_binary_op_imm_ni(op, ltid, rval, rtid, ftid)) {
                            cur.pos = imm_next;
                            uint8_t res_cm = (env->types[ftid].kind == TY_PTR) ? (uint8_t)(lcm & ~1u) : 0u;
                            lhs = {ftid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                    }
                }
            }
        }

        // Fast-Path 2: Direct Local-Scalar-RHS leaf with next_prec <= prec (ZERO PUSH/POP!)
        if (!ty_is_float(env->types[ltid]) && env->types[ltid].kind != TY_I128 && env->types[ltid].kind != TY_U128) {
            uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0, loc_li = -1;
            if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid, &loc_li)) {
                uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                if (binop_prec_of(nk) <= prec) {
                    uint32_t rtid = ty_decay(*env, loc_tid);
                    check_binop_types(op, ltid, rtid, op_tok, (uint8_t)lhs.lval_flags, 0u);
                    uint32_t imm_res_tid = 0;
                    if (cf_opt_level(env->compile_flags) >= 2u &&
                        cur_is_imm && !a.overflow &&
                        ty_is_int(env->types[ltid]) && ty_is_int(env->types[rtid])) {
                        // `0 - local` -> single `NEG` instruction! (e.g. `0u - avail` in bitboard code!)
                        if (op == TK_MINUS && cur_imm == 0) {
                            a.pos = cur_imm_ir;
                            emit_load(loc_tid, RBP, loc_slot);
                            uint32_t ctid = ty_usual_arith(*env, ltid, rtid);
                            bool is64 = (env->types[ctid].size == 8);
                            bool is_u = (env->types[ctid].is_unsigned != 0);
                            const TypeRec& rt_n = env->types[rtid];
                            if (is64 && !rt_n.is_unsigned && rt_n.size < 8) a.movsxd_rr(RAX, RAX);
                            if (is64) a.neg64(RAX);
                            else { a.neg32(RAX); if (!is_u) a.movsxd_rr(RAX, RAX); }
                            cur.pos = loc_next;
                            lhs = {ctid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                        uint8_t flip_op = 0u;
                        if (op == TK_STAR || op == TK_PLUS || op == TK_AMP ||
                            op == TK_PIPE || op == TK_CARET || op == TK_EQ || op == TK_NE) flip_op = op;
                        else if (op == TK_LT) flip_op = TK_GT;
                        else if (op == TK_LE) flip_op = TK_GE;
                        else if (op == TK_GT) flip_op = TK_LT;
                        else if (op == TK_GE) flip_op = TK_LE;
                        if (flip_op != 0u) {
                            a.pos = cur_imm_ir;
                            emit_load(loc_tid, RBP, loc_slot);
                            if (try_emit_binary_op_imm_ni(flip_op, rtid, cur_imm, ltid, imm_res_tid)) {
                                cur.pos = loc_next;
                                lhs = {imm_res_tid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                                cur_is_imm = false;
                                has_runtime_lhs = true;
                                lhs_loc_slot = 0;
                                continue;
                            }
                            a.pos = cur_imm_ir;
                            a.mov_ri64(RAX, (uint64_t)cur_imm);
                        }
                    }
                    a.mov_rr64(RCX, RAX);
                    emit_load(loc_tid, RBP, loc_slot);
                    cur.pos = loc_next;
                    uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rtid);
                    uint8_t res_cm = 0u;
                    if (env->types[res_tid].kind == TY_PTR) {
                        if (env->types[ltid].kind == TY_PTR) res_cm = (uint8_t)(lcm & ~1u);
                        else if (loc_li >= 0) res_cm = (uint8_t)(sc->local_const_mask[loc_li] & 0x3Eu);
                    }
                    lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    lhs_loc_slot = 0;
                    continue;
                }
            }
        }

        // Fast-Path 2B (-O2+): `LHS op arr[imm|local]` or `LHS op p->field` or `LHS op s.field` (ZERO PUSH/POP via R9!)
        if (cf_opt_level(env->compile_flags) >= 2u && !a.overflow &&
            !ty_is_float(env->types[ltid]) && env->types[ltid].kind != TY_I128 && env->types[ltid].kind != TY_U128 &&
            cur.kind() == TK_IDENT) {
            uint8_t rk1 = cur.kind(1);
            if (rk1 == TK_LBRACK && cur.ts->d_match) {
                uint32_t rb = __ldg(cur.ts->d_match + cur.pos + 1u);
                if (rb != UINT32_MAX && rb < cur.end) {
                    uint8_t nk = (rb + 1u < cur.end) ? __ldg(cur.kinds + rb + 1u) : TK_EOF;
                    if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN &&
                        nk != TK_INC && nk != TK_DEC && (nk < TK_ASSIGN || nk > TK_OR_ASSIGN) &&
                        binop_prec_of(nk) <= prec) {
                        uint32_t save_ir2b = a.pos, save_rel2b = a.num_relocs, save_p2b = cur.pos;
                        a.mov_rr64(R9, RAX);
                        ExprVal r_arr{};
                        if (try_gen_binop_arr_leaf(r_arr) && !ty_is_float(env->types[r_arr.type_id]) &&
                            env->types[r_arr.type_id].kind != TY_I128 && env->types[r_arr.type_id].kind != TY_U128) {
                            uint32_t rtid = ty_decay(*env, r_arr.type_id);
                            check_binop_types(op, ltid, rtid, op_tok, (uint8_t)lhs.lval_flags, 0u);
                            a.mov_rr64(RCX, R9);
                            uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rtid);
                            uint8_t res_cm = (env->types[res_tid].kind == TY_PTR && env->types[ltid].kind == TY_PTR)
                                             ? (uint8_t)(lcm & ~1u) : 0u;
                            lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            continue;
                        }
                        a.pos = save_ir2b; a.num_relocs = save_rel2b; cur.pos = save_p2b;
                    }
                }
            } else if ((rk1 == TK_ARROW || rk1 == TK_DOT) && cur.kind(2) == TK_IDENT) {
                uint8_t nk = cur.kind(3);
                if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN &&
                    nk != TK_INC && nk != TK_DEC && (nk < TK_ASSIGN || nk > TK_OR_ASSIGN) &&
                    binop_prec_of(nk) <= prec) {
                    int32_t mli = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                    if (mli >= 0 && sc->locals[mli].kind == 0) {
                        bool is_ar = (rk1 == TK_ARROW);
                        uint32_t btid = sc->locals[mli].type_id;
                        uint32_t stid = (is_ar && env->types[btid].kind == TY_PTR) ? env->types[btid].base
                                      : ((!is_ar && ty_is_agg(env->types[btid])) ? btid : UINT32_MAX);
                        if (stid != UINT32_MAX) {
                            FieldRec f{}; uint32_t ex = 0;
                            if (find_field_cached(stid, cur.tok_val(2), cur.tok_str(2), cur.tok_len(2), f, ex) &&
                                f.bit_width == 0 && f.type_id < env->max_types) {
                                const TypeRec& ft = env->types[f.type_id];
                                if (!ty_is_agg(ft) && !ty_is_float(ft) && ft.kind != TY_ARRAY &&
                                    ft.kind != TY_VA_LIST && ft.kind != TY_FUNC && ft.kind != TY_VOID &&
                                    ft.kind != TY_I128 && ft.kind != TY_U128) {
                                    uint32_t off = f.offset + ex;
                                    uint8_t new_as = is_ar ? env->types[stid].addr_space : 0;
                                    if (!new_as) new_as = ft.addr_space;
                                    a.mov_rr64(RCX, RAX);
                                    if (is_ar) {
                                        a.mov_rm64(RAX, RBP, sc->locals[mli].rbp_off);
                                        if (!new_as && off <= 0x7FFFFFFFu) {
                                            emit_load(f.type_id, RAX, (int32_t)off, 0);
                                            const TypeRec& st_tr = env->types[stid];
                                            uint32_t fl_sz = (ft.kind == TY_PTR) ? 8u : ft.size;
                                            if (st_tr.kind == TY_STRUCT && st_tr.size > 0u && st_tr.size <= 64u &&
                                                fl_sz > 0u && off + fl_sz <= st_tr.size &&
                                                !a.overflow && a.pos > 0u && a.pos <= a.cap) {
                                                a.ops[a.pos - 1u].aux = st_tr.size;
                                            }
                                        } else {
                                            if (off > 0) a.add_ri64(RAX, (int32_t)off);
                                            emit_load(f.type_id, RAX, 0, new_as);
                                        }
                                    } else {
                                        emit_load(f.type_id, RBP, sc->locals[mli].rbp_off + (int32_t)off);
                                    }
                                    cur.pos += 3u;
                                    uint32_t rtid = ty_decay(*env, f.type_id);
                                    check_binop_types(op, ltid, rtid, op_tok, (uint8_t)lhs.lval_flags, 0u);
                                    uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rtid);
                                    uint8_t res_cm = (env->types[res_tid].kind == TY_PTR && env->types[ltid].kind == TY_PTR)
                                                     ? (uint8_t)(lcm & ~1u) : 0u;
                                    lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                                    cur_is_imm = false;
                                    has_runtime_lhs = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Fast-Path 3 (-O2+): `LHS op (local_scalar op2 imm|local)` or `LHS op local_scalar op2 imm|local`
        // Preserves outer LHS in scratch R9 (untouched by emit_load + try_emit_binary_op_imm_ni + emit_binary_op_fast_ni) -> ZERO PUSH/POP!
        if (cf_opt_level(env->compile_flags) >= 2u && !a.overflow &&
            !ty_is_float(env->types[ltid]) && env->types[ltid].kind != TY_I128 && env->types[ltid].kind != TY_U128) {
            uint32_t save_cp = cur.pos, save_ce = cur.end;
            bool     matched_fp3 = false;
            bool     fp3_rhs_is_loc = false;
            int32_t  fp3_slot = 0, fp3_rslot2 = 0, fp3_li = -1;
            uint32_t fp3_loc_tid = 0, fp3_rtid2 = 0, fp3_op2_tok = 0, fp3_end_pos = 0;
            uint8_t  fp3_op2 = 0;
            int64_t  fp3_rval2 = 0;

            if (cur.kind() == TK_LPAREN && cur.ts->d_match) {
                uint32_t outer_rp = __ldg(cur.ts->d_match + cur.pos);
                if (outer_rp != UINT32_MAX && outer_rp < save_ce && outer_rp > save_cp + 3u) {
                    uint8_t ka = (outer_rp + 1u < save_ce) ? __ldg(cur.kinds + outer_rp + 1u) : TK_EOF;
                    if (ka != TK_LBRACK && ka != TK_DOT && ka != TK_ARROW && ka != TK_LPAREN &&
                        ka != TK_INC && ka != TK_DEC && ka != TK_LBRACE &&
                        (ka < TK_ASSIGN || ka > TK_OR_ASSIGN) && binop_prec_of(ka) <= prec) {
                        uint32_t in_s = save_cp + 1u, in_e = outer_rp;
                        while (in_s + 1u < in_e && __ldg(cur.kinds + in_s) == TK_LPAREN &&
                               __ldg(cur.ts->d_match + in_s) == in_e - 1u) {
                            in_s++; in_e--;
                        }
                        cur.pos = in_s; cur.end = in_e;
                        uint32_t ln2 = 0, inm2 = 0;
                        if (try_peek_local_scalar_leaf(ln2, fp3_slot, fp3_loc_tid, &fp3_li) && ln2 + 1u < in_e) {
                            uint8_t cand_op2 = __ldg(cur.kinds + ln2);
                            if (binop_prec_of(cand_op2) >= 3) {
                                cur.pos = ln2 + 1u;
                                if (try_peek_imm_leaf(inm2, fp3_rval2, fp3_rtid2) && inm2 == in_e) {
                                    matched_fp3 = true;
                                    fp3_op2     = cand_op2;
                                    fp3_op2_tok = ln2;
                                    fp3_end_pos = outer_rp + 1u;
                                } else if (try_peek_local_scalar_leaf(inm2, fp3_rslot2, fp3_rtid2) && inm2 == in_e) {
                                    matched_fp3    = true;
                                    fp3_rhs_is_loc = true;
                                    fp3_op2        = cand_op2;
                                    fp3_op2_tok    = ln2;
                                    fp3_end_pos    = outer_rp + 1u;
                                }
                            }
                        }
                        cur.pos = save_cp; cur.end = save_ce;
                    }
                }
            } else {
                uint32_t ln2 = 0, inm2 = 0;
                if (try_peek_local_scalar_leaf(ln2, fp3_slot, fp3_loc_tid, &fp3_li) && ln2 + 1u < save_ce) {
                    uint8_t cand_op2 = __ldg(cur.kinds + ln2);
                    if (binop_prec_of(cand_op2) > prec) {
                        cur.pos = ln2 + 1u;
                        if (try_peek_imm_leaf(inm2, fp3_rval2, fp3_rtid2)) {
                            uint8_t ka = (inm2 < save_ce) ? __ldg(cur.kinds + inm2) : TK_EOF;
                            if ((ka < TK_ASSIGN || ka > TK_OR_ASSIGN) && binop_prec_of(ka) <= prec) {
                                matched_fp3 = true;
                                fp3_op2     = cand_op2;
                                fp3_op2_tok = ln2;
                                fp3_end_pos = inm2;
                            }
                        } else if (try_peek_local_scalar_leaf(inm2, fp3_rslot2, fp3_rtid2)) {
                            uint8_t ka = (inm2 < save_ce) ? __ldg(cur.kinds + inm2) : TK_EOF;
                            if ((ka < TK_ASSIGN || ka > TK_OR_ASSIGN) && binop_prec_of(ka) <= prec) {
                                matched_fp3    = true;
                                fp3_rhs_is_loc = true;
                                fp3_op2        = cand_op2;
                                fp3_op2_tok    = ln2;
                                fp3_end_pos    = inm2;
                            }
                        }
                        cur.pos = save_cp;
                    }
                }
            }

            if (matched_fp3 && ty_is_int(env->types[fp3_loc_tid]) && ty_is_int(env->types[fp3_rtid2])) {
                uint32_t r_ltid = ty_decay(*env, fp3_loc_tid);
                uint32_t r_rtid = ty_decay(*env, fp3_rtid2);
                if (fp3_rhs_is_loc) {
                    check_binop_types(fp3_op2, r_ltid, r_rtid, fp3_op2_tok, 0u, 0u);
                    a.mov_rr64(R9, RAX);
                    emit_load(fp3_loc_tid, RBP, fp3_slot);
                    a.mov_rr64(RCX, RAX);
                    emit_load(fp3_rtid2, RBP, fp3_rslot2);
                    uint32_t rhs_res_tid = emit_binary_op_fast_ni(fp3_op2, r_ltid, r_rtid);
                    check_binop_types(op, ltid, rhs_res_tid, op_tok, (uint8_t)lhs.lval_flags, 0u);
                    a.mov_rr64(RCX, R9);
                    uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rhs_res_tid);
                    cur.pos = fp3_end_pos;
                    uint8_t res_cm = (env->types[res_tid].kind == TY_PTR && env->types[ltid].kind == TY_PTR)
                                     ? (uint8_t)(lcm & ~1u) : 0u;
                    lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    continue;
                }
                if constexpr (!KERNEL_MODEL) {
                    if (cf_opt_level(env->compile_flags) >= 2u &&
                        (op == TK_PIPE || op == TK_CARET || op == TK_PLUS) &&
                        (fp3_op2 == TK_SHL || fp3_op2 == TK_SHR) && !func_has_volatile &&
                        (fp3_li < 0 || (sc->local_vol_mask[fp3_li] & 1u) == 0u)) {
                        uint32_t r_pt = tu_strip_atomic(*env, ty_int_promote(*env, r_ltid));
                        uint32_t rot_ctid = ty_usual_arith(*env, ltid, r_pt);
                        uint32_t rot_sz = env->types[rot_ctid].size;
                        bool r_u = (env->types[r_pt].is_unsigned != 0);
                        if ((rot_sz == 4u || rot_sz == 8u) && (fp3_op2 == TK_SHL || r_u) &&
                            env->types[r_pt].size == rot_sz &&
                            fc_opt_arith::try_fuse_ir_rotate_local_fp3(
                                a, cur_lhs_ir_s, fp3_slot, fp3_op2, fp3_rval2,
                                rot_sz == 8u, env->types[rot_ctid].is_unsigned != 0)) {
                            check_binop_types(fp3_op2, r_ltid, r_rtid, fp3_op2_tok, 0u,
                                              (fp3_rval2 == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u);
                            check_binop_types(op, ltid, r_pt, op_tok, (uint8_t)lhs.lval_flags, 0u);
                            cur.pos = fp3_end_pos;
                            lhs = {rot_ctid, false, 0, 0, 0, 0, 0u, 0, UINT32_MAX};
                            cur_is_imm = false;
                            has_runtime_lhs = true;
                            lhs_loc_slot = 0;
                            continue;
                        }
                    }
                }
                uint32_t save_ir3 = a.pos, save_rel3 = a.num_relocs;
                a.mov_rr64(R9, RAX);
                emit_load(fp3_loc_tid, RBP, fp3_slot);
                uint32_t rhs_res_tid = 0;
                bool fp3_ok = ((fp3_op2 == TK_SLASH || fp3_op2 == TK_PERCENT) &&
                               try_emit_cached_const_divmod(fp3_op2, r_ltid, fp3_slot, fp3_li, fp3_rval2, r_rtid, fp3_end_pos, rhs_res_tid)) ||
                              try_emit_binary_op_imm_ni(fp3_op2, r_ltid, fp3_rval2, r_rtid, rhs_res_tid);
                if (fp3_ok &&
                    !ty_is_float(env->types[rhs_res_tid]) &&
                    env->types[rhs_res_tid].kind != TY_I128 && env->types[rhs_res_tid].kind != TY_U128) {
                    check_binop_types(fp3_op2, r_ltid, r_rtid, fp3_op2_tok, 0u,
                                      (fp3_rval2 == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u);
                    check_binop_types(op, ltid, rhs_res_tid, op_tok, (uint8_t)lhs.lval_flags, 0u);
                    a.mov_rr64(RCX, R9);
                    uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rhs_res_tid);
                    cur.pos = fp3_end_pos;
                    uint8_t res_cm = (env->types[res_tid].kind == TY_PTR && env->types[ltid].kind == TY_PTR)
                                     ? (uint8_t)(lcm & ~1u) : 0u;
                    lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
                    cur_is_imm = false;
                    has_runtime_lhs = true;
                    lhs_loc_slot = 0;
                    continue;
                }
                a.pos = save_ir3;
                a.num_relocs = save_rel3;
            }
        }

        // General Path: push pending binary op onto iterative stack (or recurse if stack full)
        bool lfloat = ty_is_float(env->types[ltid]);
        if (sp < sp_lim) {
            if (!lfloat && cur_is_imm && ty_is_int(env->types[ltid]) && env->types[ltid].size >= 4 && !a.overflow) {
                a.pos = cur_imm_ir;
                stk[sp++] = {0, op, (uint8_t)prec, 2u, ltid, 0, 0, 0, op_tok, lcm, {(uint8_t)lhs.lval_flags, 0, 0}, cur_imm};
            } else {
                uint8_t lhs_widen = 0u;
                if (cf_opt_level(env->compile_flags) >= 2u && !lfloat && op == TK_STAR &&
                    (env->types[ltid].kind == TY_I128 || env->types[ltid].kind == TY_U128)) {
                    fc_opt_arith::try_unbox_i128_cast(a, lhs_ir_s, lhs_widen);
                }
                uint32_t push_ir = a.pos;
                uint32_t push_rel = a.num_relocs;
                if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                else a.push(RAX);
                uint32_t after_push = a.pos;
                stk[sp++] = {0, op, (uint8_t)prec, lfloat ? (uint8_t)1u : (uint8_t)0u, ltid, push_ir, after_push, push_rel, op_tok, lcm, {(uint8_t)lhs.lval_flags, lhs_widen, 0}, (int64_t)cur_lhs_ir_s};
                has_runtime_lhs = true;
            }
            sc->bin_sp = sp_base + (uint32_t)sp;
            goto fetch_operand;
        }
        sc->bin_sp = sp_base + (uint32_t)sp;
        if (lfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
        else a.push(RAX);
        ExprVal rhs = gen_binop(prec + 1, depth + 1);
        uint32_t rtid = ty_decay(*env, rhs.type_id);
        check_binop_types(op, ltid, rtid, op_tok, (uint8_t)lhs.lval_flags, (uint8_t)rhs.lval_flags);
        if (lfloat) { a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8); }
        else a.pop(RCX);
        uint32_t res_tid = emit_binary_op_fast_ni(op, ltid, rtid);
        uint8_t res_cm = 0u;
        if (env->types[res_tid].kind == TY_PTR) {
            if (env->types[ltid].kind == TY_PTR) res_cm = (uint8_t)(lcm & ~1u);
            else if (env->types[rtid].kind == TY_PTR) res_cm = (uint8_t)(decay_const_mask(rhs.type_id, rhs.const_mask) & ~1u);
        }
        lhs = {res_tid, false, 0, 0, 0, 0, res_cm, 0, UINT32_MAX};
        cur_is_imm = false;
        has_runtime_lhs = true;
    }

    sc->bin_sp = sp_base;
    if (need_bool_norm) {
        uint32_t j_zero = emit_branch_cond(ty_decay(*env, lhs.type_id), true);
        a.mov_ri32(RAX, 1);
        uint32_t j_end = a.jmp_rel32();
        a.patch_branch(j_zero, a.pos);
        a.mov_ri32(RAX, 0);
        a.patch_branch(j_end, a.pos);
        lhs = {TID_I32, false, 0, 0};
    }
    return lhs;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_cond_tail(ExprVal c, uint32_t cond_s, uint32_t ir_s, uint32_t rel_s, bool ovf_s, int depth) {
    uint32_t qpos = cur.pos;
    check_scalar_cond(ty_decay(*env, c.type_id), qpos);
    cur.pos++; // consume '?'
    {
        int64_t cv = 0;
        bool is_const_c = a.try_get_single_imm(ir_s, cv) ||
                          ((is_kernel_model() || (qpos - cond_s <= 8u)) && is_range_pure_const(cond_s, qpos, cv));
        if (is_const_c) {
            a.pos = ir_s; a.num_relocs = rel_s; a.overflow = ovf_s;
            if (cv != 0) {
                ExprVal tv;
                if (cur.kind() == TK_COLON) { a.mov_ri64(RAX, (uint64_t)cv); tv = {TID_I64, false, 0, 0}; }
                else tv = gen_expr(depth + 1);
                cur.match(TK_COLON);
                skip_dead_expr(TK_COMMA, TK_RPAREN);
                return tv;
            } else {
                skip_dead_expr(TK_COLON, TK_EOF);
                cur.match(TK_COLON);
                return gen_cond(depth + 1);
            }
        }
    }

    uint32_t j_false = emit_branch_cond(ty_decay(*env, c.type_id), true);
    ExprVal tv;
    if (cur.kind() == TK_COLON) {
        tv = c;
    } else {
        tv = gen_expr(depth + 1);
    }
    uint32_t ttid = ty_decay(*env, tv.type_id);
    expect_tok(TK_COLON, "expected ':' in conditional expression");

    uint32_t j_end = a.jmp_rel32();
    a.patch_branch(j_false, a.pos);
    ExprVal fv = gen_cond(depth + 1);
    uint32_t ftid = ty_decay(*env, fv.type_id);

    uint32_t res_tid = ttid;
    if (env->types[ttid].kind == TY_VOID || env->types[ftid].kind == TY_VOID) {
        res_tid = TID_VOID;
    } else if (ty_is_arith(env->types[ttid]) && ty_is_arith(env->types[ftid]) && ttid != ftid) {
        res_tid = ty_usual_arith(*env, ttid, ftid);
        if (ftid != res_tid) emit_cast(ftid, res_tid);
        if (ttid != res_tid) {
            uint32_t j_skip_fix = a.jmp_rel32();
            a.patch_branch(j_end, a.pos);
            emit_cast(ttid, res_tid);
            a.patch_branch(j_skip_fix, a.pos);
            return {res_tid, false, 0, 0};
        }
    } else if (env->types[ttid].kind == TY_PTR && env->types[ftid].kind != TY_PTR) {
        res_tid = ttid;
    } else if (env->types[ftid].kind == TY_PTR && env->types[ttid].kind != TY_PTR) {
        res_tid = ftid;
    }
    a.patch_branch(j_end, a.pos);
    return {res_tid, false, 0, 0};
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_cond(int depth) {
    uint32_t cond_s = cur.pos;
    uint32_t ir_s = a.pos, rel_s = a.num_relocs; bool ovf_s = a.overflow;
    ExprVal c = gen_binop(1, depth);
    if (cur.kind() != TK_QUEST) return c;
    return gen_cond_tail(c, cond_s, ir_s, rel_s, ovf_s, depth);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_assign(int depth) {
    // Arch E Fast-Path: direct stack-local scalar assignment `x = rhs` / `(x) = rhs` / `x op= rhs` / `(x) op= rhs`!
    // Zero rewind, zero IR_LEA [RBP+slot], zero outer PUSH/POP -> unlocks RegAlloc for EVERY local!
    {
        uint32_t id_pos = UINT32_MAX, op_pos = UINT32_MAX;
        uint8_t k0 = cur.kind();
        if (k0 == TK_IDENT) {
            uint8_t k1 = cur.kind(1);
            if (k1 >= TK_ASSIGN && k1 <= TK_OR_ASSIGN) { id_pos = cur.pos; op_pos = cur.pos + 1u; }
        } else if (k0 == TK_LPAREN && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
            uint8_t k3 = cur.kind(3);
            if (k3 >= TK_ASSIGN && k3 <= TK_OR_ASSIGN) { id_pos = cur.pos + 1u; op_pos = cur.pos + 3u; }
        }
        if (id_pos != UINT32_MAX) {
            uint8_t op = __ldg(cur.kinds + op_pos);
            int32_t li = find_local(__ldg(cur.vals + id_pos), cur.src + __ldg(cur.offs + id_pos), __ldg(cur.lens + id_pos));
            if (li >= 0 && sc->locals[li].kind == 0) {
                uint32_t ltid = sc->locals[li].type_id;
                const TypeRec& lt = env->types[ltid];
                if (!lt.is_atomic && !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                    lt.kind != TY_FUNC && lt.kind != TY_VOID) {
                    if ((sc->local_const_mask[li] & 1u) != 0u) {
                        ExprVal ro_lv{ltid, true, 0, 0, 0, 0, (uint8_t)(sc->local_const_mask[li] & 0x3Fu), sc->local_flags[li], id_pos};
                        check_readonly_lval(ro_lv, op_pos);
                    }
                    if ((sc->local_flags[li] & LVF_CONSTEXPR) == 0u) {
                        if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                        if (sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) sc->locals[li].known_kind = 0;
                    }
                    int32_t slot = sc->locals[li].rbp_off;
                    cur.pos = op_pos + 1u; // consume ident (and optional parens) + assign op
                    if (op == TK_ASSIGN) {
                        uint32_t rs = cur.pos;
                        ExprVal rhs{TID_I32, false, 0, 0};
                        bool fast_imm = false, fast_loc = false;
                        int64_t r_iv = 0; uint32_t r_next = 0, r_tid = 0; int32_t r_slot = 0, r_li = -1;
                        if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                            uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                a.mov_ri64(RAX, (uint64_t)r_iv);
                                cur.pos = r_next;
                                rhs = {r_tid, false, 0, 0, 0, 0, 0, (r_iv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                                fast_imm = true;
                            }
                        }
                        if (!fast_imm && try_peek_local_scalar_leaf(r_next, r_slot, r_tid, &r_li)) {
                            uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                emit_load(r_tid, RBP, r_slot);
                                cur.pos = r_next;
                                uint8_t rcm = (r_li >= 0) ? (sc->local_const_mask[r_li] & 0x3Fu) : 0u;
                                rhs = {r_tid, true, 0, 0, 0, 0, rcm, 0, rs};
                                fast_loc = true;
                            }
                        }
                        uint32_t rhs_ir_s = a.pos;
                        if (!fast_imm && !fast_loc) {
                            rhs = gen_assign(depth + 1);
                        }
                        check_assign_compat(ltid, sc->local_const_mask[li] & 0x3Fu, rhs, op_pos, false);
                        uint32_t re = cur.pos;
                        if (branch_depth == 0 && !ty_is_float(lt)) {
                            int64_t rcv = 0;
                            if (fast_imm) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = r_iv;
                                register_const_local((uint32_t)li);
                            } else if (!fast_loc && a.try_get_single_imm(rhs_ir_s, rcv)) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = rcv;
                                register_const_local((uint32_t)li);
                            } else if (!fast_loc && (re - rs <= 48u) && is_kernel_model() && is_range_const_bool(rs, re, rcv)) {
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = rcv;
                                register_const_local((uint32_t)li);
                            }
                        }
                        uint32_t rtid = ty_decay(*env, rhs.type_id);
                        const TypeRec& rt_a = env->types[rtid];
                        if constexpr (!KERNEL_MODEL) {
                            if (cf_opt_level(env->compile_flags) >= 2u &&
                                (rt_a.kind == TY_I128 || rt_a.kind == TY_U128) && ty_is_int(lt) && lt.kind != TY_BOOL &&
                                (fc_opt_arith::try_fold_i128_shr_to_scalar(a, rhs_ir_s, rt_a.kind == TY_U128) ||
                                 fc_opt_arith::try_fold_i128_lea_load(a, rhs_ir_s, 0))) {
                                emit_cast((rt_a.kind == TY_U128) ? TID_U64 : TID_I64, ltid);
                            } else {
                                emit_cast(rtid, ltid);
                            }
                        } else {
                            emit_cast(rtid, ltid);
                        }
                        if (lt.kind == TY_I128 || lt.kind == TY_U128) {
                            // Direct 2x64-bit move into local slot (NO REP MOVSB, NO LEA -> unlocks SROA & RegAlloc!)
                            int32_t src_d = 0;
                            if constexpr (!KERNEL_MODEL) {
                                if (cf_opt_level(env->compile_flags) >= 2u && cur.kind() == TK_SEMI &&
                                    fc_opt_arith::try_fold_i128_lea_assign(a, rhs_ir_s, src_d)) {
                                    a.mov_rm64(R8, RBP, src_d);
                                    a.mov_rm64(R9, RBP, src_d + 8);
                                    a.mov_mr64(RBP, slot, R8);
                                    a.mov_mr64(RBP, slot + 8, R9);
                                } else {
                                    a.mov_rm64(R8, RAX, 0);
                                    a.mov_rm64(R9, RAX, 8);
                                    a.mov_mr64(RBP, slot, R8);
                                    a.mov_mr64(RBP, slot + 8, R9);
                                }
                            } else {
                                a.mov_rm64(R8, RAX, 0);
                                a.mov_rm64(R9, RAX, 8);
                                a.mov_mr64(RBP, slot, R8);
                                a.mov_mr64(RBP, slot + 8, R9);
                            }
                        } else {
                            emit_store(ltid, RBP, slot);
                        }
                        return {ltid, false, 0, 0};
                    }
                    // Compound assignment `x op= rhs` directly on [RBP + slot]!
                    bool lfloat = ty_is_float(lt);
                    uint8_t binop = TK_PLUS;
                    switch (op) {
                        case TK_MUL_ASSIGN: binop = TK_STAR; break;
                        case TK_DIV_ASSIGN: binop = TK_SLASH; break;
                        case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
                        case TK_ADD_ASSIGN: binop = TK_PLUS; break;
                        case TK_SUB_ASSIGN: binop = TK_MINUS; break;
                        case TK_SHL_ASSIGN: binop = TK_SHL; break;
                        case TK_SHR_ASSIGN: binop = TK_SHR; break;
                        case TK_AND_ASSIGN: binop = TK_AMP; break;
                        case TK_XOR_ASSIGN: binop = TK_CARET; break;
                        case TK_OR_ASSIGN:  binop = TK_PIPE; break;
                    }
                    if (!lfloat && lt.kind != TY_I128 && lt.kind != TY_U128) {
                        uint32_t imm_next = 0, rtid_f = 0, res_tid_f = 0; int64_t rval_f = 0;
                        if (try_peek_imm_leaf(imm_next, rval_f, rtid_f)) {
                            uint8_t nk = (imm_next < cur.end) ? __ldg(cur.kinds + imm_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                check_binop_types(binop, ltid, rtid_f, op_pos);
                                emit_load(ltid, RBP, slot);
                                if (try_emit_binary_op_imm_ni(binop, ltid, rval_f, rtid_f, res_tid_f)) {
                                    cur.pos = imm_next;
                                    if (op == TK_AND_ASSIGN && branch_depth == 0 && rval_f == 0) {
                                        sc->locals[li].known_kind = 1;
                                        sc->locals[li].enum_val   = 0;
                                        register_const_local((uint32_t)li);
                                    }
                                    emit_cast(res_tid_f, ltid);
                                    emit_store(ltid, RBP, slot);
                                    return {ltid, false, 0, 0};
                                }
                            }
                        }
                        uint32_t loc_next = 0, loc_tid = 0; int32_t loc_slot = 0;
                        if (try_peek_local_scalar_leaf(loc_next, loc_slot, loc_tid)) {
                            uint8_t nk = (loc_next < cur.end) ? __ldg(cur.kinds + loc_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA || nk == TK_RPAREN) {
                                uint32_t rtid_l = ty_decay(*env, loc_tid);
                                check_binop_types(binop, ltid, rtid_l, op_pos);
                                emit_load(ltid, RBP, slot);
                                a.mov_rr64(RCX, RAX);
                                emit_load(loc_tid, RBP, loc_slot);
                                cur.pos = loc_next;
                                uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, rtid_l);
                                emit_cast(res_tid, ltid);
                                emit_store(ltid, RBP, slot);
                                return {ltid, false, 0, 0};
                            }
                        }
                    }
                    // Evaluate RHS FIRST, then load current [RBP + slot] so side effects in RHS that modify `x` via pointer are preserved!
                    uint32_t rs = cur.pos;
                    uint32_t rhs_ir_s = a.pos, rhs_rel_s = a.num_relocs, rhs_nl_s = num_labels, rhs_as_s = asm_seq;
                    ExprVal rhs = gen_assign(depth + 1);
                    uint32_t re = cur.pos;
                    if (op == TK_AND_ASSIGN && branch_depth == 0 && !lfloat && is_kernel_model()) {
                        int64_t rcv = 0;
                        if (is_range_const_bool(rs, re, rcv) && rcv == 0) {
                            sc->locals[li].known_kind = 1;
                            sc->locals[li].enum_val   = 0;
                            register_const_local((uint32_t)li);
                        }
                    }
                    uint32_t rtid = ty_decay(*env, rhs.type_id);
                    check_binop_types(binop, ltid, rtid, op_pos);
                    bool rfloat = ty_is_float(env->types[rtid]);
                    if (cf_opt_level(env->compile_flags) >= 2u && !lfloat && !rfloat &&
                        lt.kind != TY_I128 && lt.kind != TY_U128 &&
                        num_labels == rhs_nl_s && asm_seq == rhs_as_s && ty_is_int(env->types[rtid])) {
                        int64_t rcv_imm = 0;
                        if (fc_opt_arith::try_fold_rax_imm_seq(a, rhs_ir_s, rhs_rel_s, rcv_imm)) {
                            a.pos = rhs_ir_s;
                            emit_load(ltid, RBP, slot);
                            uint32_t res_tid_imm = 0;
                            if (try_emit_binary_op_imm_ni(binop, ltid, rcv_imm, rtid, res_tid_imm)) {
                                emit_cast(res_tid_imm, ltid);
                                emit_store(ltid, RBP, slot);
                                return {ltid, false, 0, 0};
                            }
                            a.pos = rhs_ir_s;
                            a.mov_ri64(RAX, (uint64_t)rcv_imm);
                        }
                    }
                    // Fast direct 128-bit compound assignment on stack local (`x += rhs`, `x -= rhs`, `x &= rhs`, `x |= rhs`, `x ^= rhs`)
                    // Avoids LEA [RBP+slot] and REP MOVSB -> keeps 128-bit local promotable to registers!
                    if ((lt.kind == TY_I128 || lt.kind == TY_U128) &&
                        (binop == TK_PLUS || binop == TK_MINUS || binop == TK_AMP || binop == TK_PIPE || binop == TK_CARET)) {
                        const TypeRec& rt_c = env->types[rtid];
                        bool rhs_is_128 = (rt_c.kind == TY_I128 || rt_c.kind == TY_U128);
                        if (rhs_is_128) {
                            a.mov_rm64(R10, RAX, 0);
                            a.mov_rm64(RDX, RAX, 8);
                            a.mov_rr64(RAX, R10);
                        } else {
                            bool ru = (rt_c.is_unsigned != 0 || rt_c.kind == TY_BOOL || rt_c.kind == TY_PTR);
                            emit_cast(rtid, ru ? TID_U64 : TID_I64);
                            if (ru) a.xor_rr32(RDX, RDX);
                            else a.cqo();
                        }
                        a.mov_rm64(R8, RBP, slot);
                        a.mov_rm64(R9, RBP, slot + 8);
                        if (binop == TK_PLUS) {
                            a.add_rr64(R8, RAX);
                            a.setcc(CC_B, RCX);
                            a.add_rr64(R9, RDX);
                            a.add_rr64(R9, RCX);
                        } else if (binop == TK_MINUS) {
                            a.sub_rr64(R8, RAX);
                            a.setcc(CC_B, RCX);
                            a.sub_rr64(R9, RDX);
                            a.sub_rr64(R9, RCX);
                        } else if (binop == TK_AMP) {
                            a.and_rr64(R8, RAX);
                            a.and_rr64(R9, RDX);
                        } else if (binop == TK_PIPE) {
                            a.or_rr64(R8, RAX);
                            a.or_rr64(R9, RDX);
                        } else {
                            a.xor_rr64(R8, RAX);
                            a.xor_rr64(R9, RDX);
                        }
                        a.mov_mr64(RBP, slot, R8);
                        a.mov_mr64(RBP, slot + 8, R9);
                        if (cur.kind() != TK_SEMI) a.lea(RAX, RBP, slot, 16);
                        return {ltid, false, 0, 0};
                    }
                    if (!lfloat && !rfloat && lt.kind != TY_I128 && lt.kind != TY_U128 &&
                        env->types[rtid].kind != TY_I128 && env->types[rtid].kind != TY_U128) {
                        a.mov_rr64(R11, RAX);
                        emit_load(ltid, RBP, slot);
                        a.mov_rr64(RCX, RAX);
                        a.mov_rr64(RAX, R11);
                    } else if (lfloat && rfloat) {
                        a.movsd_rr(XMM2, XMM0);
                        emit_load(ltid, RBP, slot);
                        a.movsd_rr(XMM1, XMM0);
                        a.movsd_rr(XMM0, XMM2);
                    } else {
                        if (rfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
                        else a.push(RAX);
                        emit_load(ltid, RBP, slot);
                        if (lfloat) a.movsd_rr(XMM1, XMM0);
                        else a.mov_rr64(RCX, RAX);
                        if (rfloat) { a.movsd_xm(XMM0, RSP, 0); a.add_ri64(RSP, 8); }
                        else a.pop(RAX);
                    }

                    uint32_t res_tid = emit_binary_op_fast_ni(binop, ltid, rtid);
                    emit_cast(res_tid, ltid);
                    emit_store(ltid, RBP, slot);
                    return {ltid, false, 0, 0};
                }
            }
        }
    }

    uint32_t save_pos  = cur.pos;
    uint32_t save_code = a.pos;
    uint32_t save_rel  = a.num_relocs;
    bool     save_ovf  = a.overflow;

    ExprVal lhs = gen_binop(1, depth);
    if (cur.kind() == TK_QUEST) lhs = gen_cond_tail(lhs, save_pos, save_code, save_rel, save_ovf, depth);
    uint8_t op = cur.kind();
    if (op < TK_ASSIGN || op > TK_OR_ASSIGN) return lhs;
    uint32_t op_tok = cur.pos;

    // Zero-rewind Arch D fast-path: pop trailing load `[RAX+0]` (or keep agg addr in RAX) -> 0 double-parsing!
    ExprVal lv = lhs;
    const TypeRec& lht = env->types[lhs.type_id];
    if (!lhs.is_lval) {
        emit_err_at(op_tok, "lvalue required as left operand of assignment");
        cur.pos++;
        gen_assign(depth + 1);
        return {lhs.type_id, false, 0, 0};
    }
    if (lht.kind == TY_ARRAY) {
        emit_err_at(op_tok, "assignment to expression with array type");
        cur.pos++;
        gen_assign(depth + 1);
        return {lhs.type_id, false, 0, 0};
    }
    if (lht.kind == TY_FUNC) {
        emit_err_at(op_tok, "lvalue required as left operand of assignment");
        cur.pos++;
        gen_assign(depth + 1);
        return {lhs.type_id, false, 0, 0};
    }
    check_readonly_lval(lhs, op_tok);

    bool zero_rw = false;
    if (lhs.is_lval && lhs.bit_width == 0 && !a.overflow) {
        if (ty_is_agg(lht)) {
            zero_rw = true; // aggregate lvalue already leaves address in RAX!
        } else if (lht.kind != TY_ARRAY && lht.kind != TY_VA_LIST && lht.kind != TY_FUNC &&
                   a.try_pop_rax_load(save_code)) {
            zero_rw = true;
        }
    }
    if (!zero_rw) {
        // Fallback (bitfields, Arch C, or parenthesized local): rewind and compute lvalue address cleanly!
        uint64_t pt_rw0 = prof ? clock64() : 0ULL;
        cur.pos = save_pos;
        a.pos = save_code;
        a.num_relocs = save_rel;
        diag_suppress++;
        lv = gen_addr(depth + 1);
        diag_suppress--;
        if (prof) { prof->clk_assign_rw += (clock64() - pt_rw0); prof->cnt_assign_rw++; }
    }
    cur.pos++; // consume assignment operator
    if (op == TK_ASSIGN && !env->types[lv.type_id].is_atomic && lv.bit_width == 0 && lv.addr_space == 0 &&
        !ty_is_agg(env->types[lv.type_id]) && env->types[lv.type_id].kind != TY_ARRAY &&
        !a.overflow && a.pos == save_code + 1u && a.pos <= a.cap &&
        a.ops[save_code].op == IR_LEA && a.ops[save_code].r1 == RAX &&
        a.ops[save_code].r2 == RBP && (a.ops[save_code].flags & 0x31u) == 0u &&
        (int32_t)(int64_t)a.ops[save_code].imm < 0 &&
        env->types[lv.type_id].size > 0u && env->types[lv.type_id].size == a.ops[save_code].aux) {
        int32_t direct_slot = (int32_t)(int64_t)a.ops[save_code].imm;
        a.pos = save_code;
        ExprVal rhs = gen_assign(depth + 1);
        uint32_t lv_unqual = tu_strip_atomic(*env, lv.type_id);
        check_assign_compat(lv.type_id, lv.const_mask, rhs, op_tok, false);
        uint32_t rtid = ty_decay(*env, rhs.type_id);
        emit_cast(rtid, lv_unqual);
        emit_store(lv.type_id, RBP, direct_slot);
        return {lv_unqual, false, 0, 0};
    }
    uint32_t push_pos = a.pos;
    a.push(RAX); // save lvalue address on stack

    if (op == TK_ASSIGN) {
        uint8_t cur_lv_d = lv_addr_depth;
        if (lv_addr_depth < 255u) lv_addr_depth++;
        ExprVal rhs = gen_assign(depth + 1);
        lv_addr_depth = cur_lv_d;
        uint32_t lv_unqual = tu_strip_atomic(*env, lv.type_id);
        check_assign_compat(lv.type_id, lv.const_mask, rhs, op_tok, false);
        uint32_t rtid = ty_decay(*env, rhs.type_id);
        if (!ty_is_agg(env->types[lv_unqual]) || env->types[lv_unqual].kind == TY_I128 || env->types[lv_unqual].kind == TY_U128) emit_cast(rtid, lv_unqual);
        if constexpr (!KERNEL_MODEL) {
            uint32_t post_rhs_pos = a.pos;
            int32_t opt_lv_slot = 0;
            int opt_lv_kind = (cf_opt_level(env->compile_flags) >= 1u)
                ? fc_opt_arith::try_optimize_assign_lval_push(a, save_code, push_pos, post_rhs_pos, func_has_volatile, opt_lv_slot)
                : 0;
            if (opt_lv_kind == 1) {
                a.mov_rm64(RCX, RBP, opt_lv_slot);
            } else if (opt_lv_kind == 2 && cur_lv_d < 4u) {
                if (lv_addr_slots[cur_lv_d] == 0) {
                    if (frame_used < max_frame_used) frame_used = max_frame_used;
                    lv_addr_slots[cur_lv_d] = alloc_stack(8, 8);
                }
                fc_opt_arith::patch_assign_push_to_slot(a, push_pos, lv_addr_slots[cur_lv_d]);
                a.mov_rm64(RCX, RBP, lv_addr_slots[cur_lv_d]);
            } else {
                a.pop(RCX); // lvalue addr
            }
        } else {
            a.pop(RCX); // lvalue addr
        }
        if (env->types[lv.type_id].is_atomic && lv.bit_width == 0) {
            emit_atomic_store_val(lv.type_id, RCX, lv.addr_space);
            if (ty_is_agg(env->types[lv_unqual])) a.mov_rr64(RAX, RCX);
            return {lv_unqual, false, 0, 0};
        }
        if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
        else emit_store(lv.type_id, RCX, 0, lv.addr_space);
        if (ty_is_agg(env->types[lv.type_id])) a.mov_rr64(RAX, RCX);
        return {lv_unqual, false, 0, 0};
    }

    // Compound assignment: += -= *= /= %= <<= >>= &= ^= |=
    uint8_t binop = TK_PLUS;
    switch (op) {
        case TK_MUL_ASSIGN: binop = TK_STAR; break;
        case TK_DIV_ASSIGN: binop = TK_SLASH; break;
        case TK_MOD_ASSIGN: binop = TK_PERCENT; break;
        case TK_ADD_ASSIGN: binop = TK_PLUS; break;
        case TK_SUB_ASSIGN: binop = TK_MINUS; break;
        case TK_SHL_ASSIGN: binop = TK_SHL; break;
        case TK_SHR_ASSIGN: binop = TK_SHR; break;
        case TK_AND_ASSIGN: binop = TK_AMP; break;
        case TK_XOR_ASSIGN: binop = TK_CARET; break;
        case TK_OR_ASSIGN:  binop = TK_PIPE; break;
    }
    if (env->types[lv.type_id].is_atomic && lv.bit_width == 0) {
        ExprVal rhs = gen_assign(depth + 1);
        uint32_t rtid = ty_decay(*env, rhs.type_id);
        uint32_t lv_unqual = tu_strip_atomic(*env, lv.type_id);
        check_binop_types(binop, lv_unqual, rtid, op_tok);
        a.pop(RCX);
        uint32_t res_t = emit_atomic_rmw(binop, lv.type_id, rtid, false, 0);
        return {res_t, false, 0, 0};
    }

    // Evaluate RHS FIRST (while LHS address is preserved at [RSP]), THEN load *(&E1) so RHS side effects on *(&E1) are visible!
    uint32_t rhs_ir_s = a.pos, rhs_rel_s = a.num_relocs, rhs_nl_s = num_labels, rhs_as_s = asm_seq;
    ExprVal rhs = gen_assign(depth + 1);
    uint32_t rtid = ty_decay(*env, rhs.type_id);
    bool lfloat = ty_is_float(env->types[lv.type_id]);
    bool rfloat = ty_is_float(env->types[rtid]);
    if (cf_opt_level(env->compile_flags) >= 2u && !lfloat && !rfloat &&
        env->types[lv.type_id].kind != TY_I128 && env->types[lv.type_id].kind != TY_U128 &&
        num_labels == rhs_nl_s && asm_seq == rhs_as_s && ty_is_int(env->types[rtid])) {
        int64_t rcv_imm = 0;
        if (fc_opt_arith::try_fold_rax_imm_seq(a, rhs_ir_s, rhs_rel_s, rcv_imm)) {
            a.pos = rhs_ir_s;
            a.mov_rm64(RAX, RSP, 0);
            uint32_t lhs_op_tid_imm = lv.type_id;
            if (lv.bit_width > 0) {
                emit_bitfield_load_mem(lv.type_id, RAX, 0, lv.bit_off, lv.bit_width, lv.addr_space);
                lhs_op_tid_imm = bitfield_promoted_tid(lv.type_id, lv.bit_width);
            } else {
                emit_load(lv.type_id, RAX, 0, lv.addr_space);
            }
            uint32_t res_tid_imm = 0;
            if (try_emit_binary_op_imm_ni(binop, lhs_op_tid_imm, rcv_imm, rtid, res_tid_imm)) {
                check_binop_types(binop, lhs_op_tid_imm, rtid, op_tok);
                emit_cast(res_tid_imm, lv.type_id);
                a.pop(RCX);
                if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_store(lv.type_id, RCX, 0, lv.addr_space);
                return {lv.bit_width > 0 ? lhs_op_tid_imm : lv.type_id, false, 0, 0};
            }
            a.pos = rhs_ir_s;
            a.mov_ri64(RAX, (uint64_t)rcv_imm);
        }
    }
    if (rfloat) { a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0); }
    else a.push(RAX);

    // Load current LHS value from [RSP + 8] (lvalue addr pushed before RHS!)
    a.mov_rm64(RAX, RSP, 8);
    uint32_t lhs_op_tid = lv.type_id;
    if (lv.bit_width > 0) {
        emit_bitfield_load_mem(lv.type_id, RAX, 0, lv.bit_off, lv.bit_width, lv.addr_space);
        lhs_op_tid = bitfield_promoted_tid(lv.type_id, lv.bit_width);
    } else {
        emit_load(lv.type_id, RAX, 0, lv.addr_space);
    }

    if (lfloat) a.movsd_rr(XMM1, XMM0);
    else a.mov_rr64(RCX, RAX);
    if (rfloat) { a.movsd_xm(XMM0, RSP, 0); a.add_ri64(RSP, 8); }
    else a.pop(RAX);

    check_binop_types(binop, lhs_op_tid, rtid, op_tok);
    uint32_t res_tid = emit_binary_op(binop, lhs_op_tid, rtid);
    emit_cast(res_tid, lv.type_id);
    a.pop(RCX); // lvalue addr
    if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
    else emit_store(lv.type_id, RCX, 0, lv.addr_space);
    return {lv.bit_width > 0 ? lhs_op_tid : lv.type_id, false, 0, 0};
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_expr(int depth) {
    ExprVal v = gen_assign(depth);
    while (cur.match(TK_COMMA)) v = gen_assign(depth);
    return v;
}

