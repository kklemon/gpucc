#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)

// Overloaded low-level Atomic & TLS emitters supporting both X64IrRec and X64Asm without modifying src/backend/shared/
__device__ __forceinline__ void fc_asm_mfence(X64IrRec& a) { a.emit_ir(IR_MFENCE); }
template <typename AsmT>
__device__ __forceinline__ void fc_asm_mfence(AsmT& a) { a.mfence(); }

__device__ __forceinline__ void fc_asm_xchg_mr(X64IrRec& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.emit_ir(IR_XCHG_MR, reg, base, (uint64_t)(int64_t)disp, (uint32_t)w);
}
template <typename AsmT>
__device__ __forceinline__ void fc_asm_xchg_mr(AsmT& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.xchg_mr(w, base, disp, reg);
}

__device__ __forceinline__ void fc_asm_lock_xadd_mr(X64IrRec& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.emit_ir(IR_LOCK_XADD_MR, reg, base, (uint64_t)(int64_t)disp, (uint32_t)w);
}
template <typename AsmT>
__device__ __forceinline__ void fc_asm_lock_xadd_mr(AsmT& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.lock_xadd_mr(w, base, disp, reg);
}

__device__ __forceinline__ void fc_asm_lock_cmpxchg_mr(X64IrRec& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.emit_ir(IR_LOCK_CMPXCHG_MR, reg, base, (uint64_t)(int64_t)disp, (uint32_t)w);
}
template <typename AsmT>
__device__ __forceinline__ void fc_asm_lock_cmpxchg_mr(AsmT& a, uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    a.lock_cmpxchg_mr(w, base, disp, reg);
}

__device__ __forceinline__ void fc_asm_lea_tls(X64IrRec& a, uint8_t dst_reg, uint8_t is_ie, uint32_t sym_id, int32_t addend) {
    a.emit_ir(IR_LEA_TLS, dst_reg, is_ie, (uint64_t)sym_id, (uint32_t)addend);
}
template <typename AsmT>
__device__ __forceinline__ void fc_asm_lea_tls(AsmT& a, uint8_t dst_reg, uint8_t is_ie, uint32_t sym_id, int32_t addend) {
    if (is_ie == 0u) {
        static const uint8_t mov_fs0_rax[9] = {0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00};
        a.raw_bytes(mov_fs0_rax, 9);
        a.emit8(0x48); a.emit8(0x05);
        a.add_reloc(a.pos, sym_id, addend, R_X86_64_TPOFF32, REL_SYM);
        a.emit32(0);
        if (dst_reg != RAX) a.mov_rr64(dst_reg, RAX);
    } else {
        a.emit8(0x48); a.emit8(0x8B); a.emit8(0x05);
        a.add_reloc(a.pos, sym_id, -4, R_X86_64_GOTTPOFF, REL_SYM);
        a.emit32(0);
        static const uint8_t add_fs0_rax[9] = {0x64, 0x48, 0x03, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00};
        a.raw_bytes(add_fs0_rax, 9);
        if (addend != 0) a.add_ri64(RAX, addend);
        if (dst_reg != RAX) a.mov_rr64(dst_reg, RAX);
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_mfence() {
    fc_asm_mfence(a);
}
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_xchg_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    fc_asm_xchg_mr(a, w, base, disp, reg);
}
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_lock_xadd_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    fc_asm_lock_xadd_mr(a, w, base, disp, reg);
}
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_lock_cmpxchg_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg) {
    fc_asm_lock_cmpxchg_mr(a, w, base, disp, reg);
}
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_lea_tls(uint8_t dst_reg, uint8_t is_ie, uint32_t sym_id, int32_t addend) {
    fc_asm_lea_tls(a, dst_reg, is_ie, sym_id, addend);
}

// Atomic seq_cst store of value in RAX/XMM0 into [base_reg + 0], preserving stored value in RAX/XMM0!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_atomic_store_val(
    uint32_t lv_tid, uint8_t base_reg, uint8_t seg)
{
    uint32_t utid = tu_strip_atomic(*env, lv_tid);
    const TypeRec& ut = env->types[utid];
    uint32_t sz = ut.size;
    if (seg == 0 && ty_is_scalar(ut) && (sz == 1u || sz == 2u || sz == 4u || sz == 8u)) {
        if (ut.kind == TY_F32) {
            a.movd_rx(RDX, XMM0);
            emit_xchg_mr(4u, base_reg, 0, RDX);
        } else if (ut.kind == TY_F64) {
            a.movq_rx(RDX, XMM0);
            emit_xchg_mr(8u, base_reg, 0, RDX);
        } else {
            if (ut.kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); }
            a.mov_rr64(RDX, RAX);
            emit_xchg_mr((uint8_t)sz, base_reg, 0, RDX);
        }
        return;
    }
    if (seg == 0 && ty_is_agg(ut) && (sz == 1u || sz == 2u || sz == 4u || sz == 8u)) {
        emit_load_raw_nbytes(RDX, RAX, 0, sz, 0, R10);
        emit_xchg_mr((uint8_t)sz, base_reg, 0, RDX);
        return;
    }
    emit_store(utid, base_reg, 0, seg);
    emit_mfence();
}

// Atomic RMW on lvalue address in RCX (for _Atomic ++, --, +=, -=, &=, |=, ^=, *=, /=, etc.)
// If inc_dec_step != 0: performs ++/-- with step `inc_dec_step` (+step or -step); RHS register unused!
// Otherwise: RHS value is in RAX (or XMM0 if float) of type `rhs_tid`.
// Returns non-atomic result type; leaves OLD value (if is_post_inc_dec) or NEW value in RAX/XMM0.
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_atomic_rmw(
    uint8_t binop, uint32_t lv_tid, uint32_t rhs_tid, bool is_post_inc_dec, int64_t inc_dec_step)
{
    uint32_t utid = tu_strip_atomic(*env, lv_tid);
    const TypeRec& ut = env->types[utid];
    uint8_t sz = (uint8_t)ut.size;
    bool is_fp = ty_is_float(ut);

    // Fast path: hardware LOCK XADD for 1/2/4/8-byte non-bool integer/pointer ++, --, +=, -=
    if (!is_fp && ut.kind != TY_BOOL && (sz == 1u || sz == 2u || sz == 4u || sz == 8u) &&
        (binop == TK_PLUS || binop == TK_MINUS)) {
        if (inc_dec_step != 0) {
            a.mov_ri64(RAX, (uint64_t)inc_dec_step);
        } else {
            if (ty_is_float(env->types[rhs_tid])) emit_cast(rhs_tid, TID_I64);
            if (ut.kind == TY_PTR) {
                uint32_t esz = env->types[ut.base].size;
                if (esz > 1u) a.imul_rri64(RAX, RAX, (int32_t)esz);
            }
            if (binop == TK_MINUS) a.neg64(RAX);
        }
        a.mov_rr64(RDX, RAX); // save signed delta
        emit_lock_xadd_mr(sz, RCX, 0, RAX); // RAX = old value (low sz bytes)
        if (!is_post_inc_dec) a.add_rr64(RAX, RDX);
        if (sz < 8u) {
            if (ut.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (ut.kind == TY_U8) a.movzx_rr8(RAX, RAX);
            else if (ut.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (ut.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (ut.kind == TY_U32 || (ut.kind == TY_ENUM && ut.is_unsigned)) a.mov_rr32(RAX, RAX);
            else a.movsxd_rr(RAX, RAX);
        }
        return utid;
    }

    // General path: LOCK CMPXCHG retry loop (handles &=, |=, ^=, *=, /=, %=, <<=, >>=, float, _Bool)
    int32_t ptr_slot = alloc_stack(8, 8);
    int32_t rhs_slot = alloc_stack(8, 8);
    int32_t old_slot = alloc_stack(8, 8);
    int32_t new_slot = alloc_stack(8, 8);
    a.mov_mr64(RBP, ptr_slot, RCX);
    if (inc_dec_step != 0) {
        if (is_fp) {
            emit_float_imm(0x3FF0000000000000ULL, ut.kind == TY_F32);
            if (ut.kind == TY_F32) a.movss_mx(RBP, rhs_slot, XMM0);
            else a.movsd_mx(RBP, rhs_slot, XMM0);
            rhs_tid = utid;
            binop = (inc_dec_step > 0) ? TK_PLUS : TK_MINUS;
        } else {
            a.mov_ri64(R10, (uint64_t)(inc_dec_step > 0 ? inc_dec_step : -inc_dec_step));
            a.mov_mr64(RBP, rhs_slot, R10);
            rhs_tid = TID_I64;
            binop = (inc_dec_step > 0) ? TK_PLUS : TK_MINUS;
        }
    } else {
        if (ty_is_float(env->types[rhs_tid])) {
            if (env->types[rhs_tid].kind == TY_F32) a.movss_mx(RBP, rhs_slot, XMM0);
            else a.movsd_mx(RBP, rhs_slot, XMM0);
        } else {
            a.mov_mr64(RBP, rhs_slot, RAX);
        }
    }

    uint32_t retry_pos = a.pos;
    a.mov_rm64(RCX, RBP, ptr_slot);
    emit_load(utid, RCX, 0);
    if (is_fp) {
        if (ut.kind == TY_F32) a.movd_rx(RDX, XMM0);
        else a.movq_rx(RDX, XMM0);
        a.mov_mr64(RBP, old_slot, RDX);
        a.movsd_rr(XMM1, XMM0);
    } else {
        a.mov_mr64(RBP, old_slot, RAX);
        a.mov_rr64(RCX, RAX);
    }
    if (ty_is_float(env->types[rhs_tid])) {
        if (env->types[rhs_tid].kind == TY_F32) a.movss_xm(XMM0, RBP, rhs_slot);
        else a.movsd_xm(XMM0, RBP, rhs_slot);
    } else {
        a.mov_rm64(RAX, RBP, rhs_slot);
    }
    uint32_t res_tid = emit_binary_op(binop, utid, rhs_tid);
    emit_cast(res_tid, utid);
    if (is_fp) {
        if (ut.kind == TY_F32) a.movd_rx(RDX, XMM0);
        else a.movq_rx(RDX, XMM0);
    } else {
        a.mov_rr64(RDX, RAX);
    }
    a.mov_mr64(RBP, new_slot, RDX);
    a.mov_rm64(RAX, RBP, old_slot);
    a.mov_rm64(RCX, RBP, ptr_slot);
    emit_lock_cmpxchg_mr((sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? sz : 8u, RCX, 0, RDX);
    uint32_t j_retry = a.jcc_rel32(CC_NE);
    a.patch_branch(j_retry, retry_pos);

    int32_t ret_slot = is_post_inc_dec ? old_slot : new_slot;
    if (is_fp) {
        if (ut.kind == TY_F32) a.movss_xm(XMM0, RBP, ret_slot);
        else a.movsd_xm(XMM0, RBP, ret_slot);
    } else {
        a.mov_rm64(RAX, RBP, ret_slot);
        if (sz < 8u) {
            if (ut.kind == TY_I8) a.movsx_rr8(RAX, RAX);
            else if (ut.kind == TY_U8 || ut.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
            else if (ut.kind == TY_I16) a.movsx_rr16(RAX, RAX);
            else if (ut.kind == TY_U16) a.movzx_rr16(RAX, RAX);
            else if (ut.kind == TY_U32 || (ut.kind == TY_ENUM && ut.is_unsigned)) a.mov_rr32(RAX, RAX);
            else a.movsxd_rr(RAX, RAX);
        }
    }
    return utid;
}


// Find or synthesize an extern function symbol by C-string name (for __builtin_memcpy etc.)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ int32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::find_or_add_extern_func(const char* cname, uint32_t clen, uint32_t ret_t, bool is_var) {
    uint64_t h = fnv1a_hash(cname, clen);
    int32_t sid = tu_find_sym(*env, cur.src, env->sym_hash, h, cname, clen);
    if (sid >= 0) {
        if (env->syms[sid].type_id >= env->max_types) {
            TypeRec ft{};
            ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
            ft.is_variadic = is_var ? 1 : 0;
            uint32_t ftid = tu_alloc_type(*env, ft);
            atomicCAS(&env->syms[sid].type_id, UINT32_MAX, ftid);
        }
        return sid;
    }
    uint32_t soff = atomicAdd(&env->synth_used, clen + 1);
    if (soff + clen < env->synth_cap) {
        for (uint32_t i = 0; i < clen; i++) env->synth_names[soff + i] = cname[i];
        env->synth_names[soff + clen] = '\0';
    }
    TypeRec ft{};
    ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8; ft.base = ret_t;
    ft.is_variadic = is_var ? 1 : 0;
    uint32_t ftid = tu_alloc_type(*env, ft);
    SymRec sr{};
    sr.name_hash = h; sr.name_off = soff | 0x80000000u; sr.name_len = clen;
    sr.type_id = ftid; sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
    return tu_add_sym(*env, env->sym_hash, sr);
}


// ---- Load / Store helpers ----
// Load scalar of type `tid` from address in `base_reg + disp` into RAX (int/ptr) or XMM0 (float/double)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_load_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg) {
    const TypeRec& t = env->types[tid];
    switch (t.kind) {
        case TY_BOOL:
        case TY_U8:   if (seg) a.set_next_seg(seg); a.movzx_rm8(RAX, base_reg, disp); break;
        case TY_I8:   if (seg) a.set_next_seg(seg); a.movsx_rm8(RAX, base_reg, disp); break;
        case TY_U16:  if (seg) a.set_next_seg(seg); a.movzx_rm16(RAX, base_reg, disp); break;
        case TY_I16:  if (seg) a.set_next_seg(seg); a.movsx_rm16(RAX, base_reg, disp); break;
        case TY_ENUM:
            if (seg) a.set_next_seg(seg);
            if (t.size == 1) { if (t.is_unsigned) a.movzx_rm8(RAX, base_reg, disp); else a.movsx_rm8(RAX, base_reg, disp); }
            else if (t.size == 2) { if (t.is_unsigned) a.movzx_rm16(RAX, base_reg, disp); else a.movsx_rm16(RAX, base_reg, disp); }
            else if (t.size == 8) { a.mov_rm64(RAX, base_reg, disp); }
            else { if (t.is_unsigned) a.mov_rm32(RAX, base_reg, disp); else a.movsxd_rm(RAX, base_reg, disp); }
            break;
        case TY_F32:  a.movss_xm(XMM0, base_reg, disp); break;
        case TY_F64:
        case TY_F80:  a.movsd_xm(XMM0, base_reg, disp); break;
        default:
            // Aggregate / array: leave address in RAX!
            if (base_reg != RAX || disp != 0) a.lea(RAX, base_reg, disp, t.size ? t.size : 8);
            break;
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg) {
    uint8_t tk = env->types[tid].kind;
    if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR || tk == TY_NULLPTR) { if (seg) a.set_next_seg(seg); a.mov_rm64(RAX, base_reg, disp); return; }
    if (tk == TY_I32) { if (seg) a.set_next_seg(seg); a.movsxd_rm(RAX, base_reg, disp); return; }
    if (tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_rm32(RAX, base_reg, disp); return; }
    emit_load_slow(tid, base_reg, disp, seg);
}


// Store RAX (or XMM0) of type `tid` into [base_reg + disp]
// For aggregates: RAX holds src address -> memcpy `t.size` bytes to [base_reg + disp]!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_store_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg) {
    const TypeRec& t = env->types[tid];
    switch (t.kind) {
        case TY_BOOL:
            a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX);
            if (seg) a.set_next_seg(seg);
            a.mov_mr8(base_reg, disp, RAX); break;
        case TY_I8: case TY_U8:   if (seg) a.set_next_seg(seg); a.mov_mr8(base_reg, disp, RAX); break;
        case TY_I16: case TY_U16: if (seg) a.set_next_seg(seg); a.mov_mr16(base_reg, disp, RAX); break;
        case TY_ENUM:
            if (seg) a.set_next_seg(seg);
            if (t.size == 1) a.mov_mr8(base_reg, disp, RAX);
            else if (t.size == 2) a.mov_mr16(base_reg, disp, RAX);
            else if (t.size == 8) a.mov_mr64(base_reg, disp, RAX);
            else a.mov_mr32(base_reg, disp, RAX);
            break;
        case TY_F32: a.movss_mx(base_reg, disp, XMM0); break;
        case TY_F64: case TY_F80: a.movsd_mx(base_reg, disp, XMM0); break;
        case TY_STRUCT: case TY_UNION: case TY_I128: case TY_U128:
            if (t.size > 0) {
                uint32_t max_direct = (t.kind == TY_I128 || t.kind == TY_U128) ? 16u : 0u;
                if constexpr (!KERNEL_MODEL) {
                    uint32_t opt_lv = cf_opt_level(env->compile_flags);
                    if (opt_lv >= 1u) {
                        max_direct = cf_is_opt_size(env->compile_flags) ? 16u : 64u;
                    }
                }
                if (t.size <= max_direct && seg == 0u &&
                    base_reg != RDX && base_reg != R8 && base_reg != R9 && base_reg != R11) {
                    if (t.size <= 16u) {
                        // Load all chunks before storing -> 100% overlap & self-assignment safe, zero push/pop/rep movsb/LEA!
                        const uint8_t regs[4] = {RDX, R8, R9, R11};
                        uint8_t  ch_w[4];
                        int32_t  ch_o[4];
                        int nc = 0;
                        uint32_t off = 0u;
                        while (off < t.size && nc < 4) {
                            uint32_t rem = t.size - off;
                            uint8_t w = (rem >= 8u) ? 8u : ((rem >= 4u) ? 4u : ((rem >= 2u) ? 2u : 1u));
                            ch_w[nc] = w;
                            ch_o[nc] = (int32_t)off;
                            if (w == 8u) a.mov_rm64(regs[nc], RAX, (int32_t)off);
                            else if (w == 4u) a.mov_rm32(regs[nc], RAX, (int32_t)off);
                            else if (w == 2u) a.movzx_rm16(regs[nc], RAX, (int32_t)off);
                            else a.movzx_rm8(regs[nc], RAX, (int32_t)off);
                            off += w;
                            nc++;
                        }
                        for (int k = 0; k < nc; k++) {
                            if (ch_w[k] == 8u) a.mov_mr64(base_reg, disp + ch_o[k], regs[k]);
                            else if (ch_w[k] == 4u) a.mov_mr32(base_reg, disp + ch_o[k], regs[k]);
                            else if (ch_w[k] == 2u) a.mov_mr16(base_reg, disp + ch_o[k], regs[k]);
                            else a.mov_mr8(base_reg, disp + ch_o[k], regs[k]);
                        }
                    } else if constexpr (!KERNEL_MODEL) {
                        // Direct 8B/4B/2B/1B copy for 17..64B structs (C99 §6.5.16.1p3: non-overlapping or exact self-assign)
                        uint32_t off = 0u;
                        while (off + 8u <= t.size) {
                            a.mov_rm64(RDX, RAX, (int32_t)off);
                            a.mov_mr64(base_reg, disp + (int32_t)off, RDX);
                            off += 8u;
                        }
                        if (off + 4u <= t.size) {
                            a.mov_rm32(RDX, RAX, (int32_t)off);
                            a.mov_mr32(base_reg, disp + (int32_t)off, RDX);
                            off += 4u;
                        }
                        if (off + 2u <= t.size) {
                            a.movzx_rm16(RDX, RAX, (int32_t)off);
                            a.mov_mr16(base_reg, disp + (int32_t)off, RDX);
                            off += 2u;
                        }
                        if (off + 1u <= t.size) {
                            a.movzx_rm8(RDX, RAX, (int32_t)off);
                            a.mov_mr8(base_reg, disp + (int32_t)off, RDX);
                        }
                    }
                    break;
                }
                a.push(RDI); a.push(RSI); a.push(RCX);
                a.mov_rr64(RSI, RAX);
                a.lea(RDI, base_reg, disp, t.size ? t.size : 8);
                a.mov_ri64(RCX, t.size);
                a.rep_movsb();
                a.pop(RCX); a.pop(RSI); a.pop(RDI);
            }
            break;
        default: break;
    }
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg) {
    uint8_t tk = env->types[tid].kind;
    if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR || tk == TY_NULLPTR) { if (seg) a.set_next_seg(seg); a.mov_mr64(base_reg, disp, RAX); return; }
    if (tk == TY_I32 || tk == TY_U32) { if (seg) a.set_next_seg(seg); a.mov_mr32(base_reg, disp, RAX); return; }
    emit_store_slow(tid, base_reg, disp, seg);
}


// C99 §6.3.1.1p2 bitfield integer promotion:
// width < 32 -> signed int (even if declared unsigned/long!); width == 32 -> int/unsigned int; width > 32 -> i64/u64.
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::bitfield_promoted_tid(uint32_t tid, uint8_t bw) const {
    if (bw == 0) return tid;
    if (env->types[tid].kind == TY_BOOL) return TID_I32;
    if (bw < 32u) return TID_I32;
    if (bw == 32u) return env->types[tid].is_unsigned ? TID_U32 : TID_I32;
    return env->types[tid].is_unsigned ? TID_U64 : TID_I64;
}


// Load exact `nbytes` (1..8) little-endian bytes from [breg + disp] zero-extended into `dst` (clobbers `tmp`).
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_load_raw_nbytes(
    uint8_t dst, uint8_t breg, int32_t disp, uint32_t nbytes, uint8_t seg, uint8_t tmp)
{
    switch (nbytes) {
        case 1:
            if (seg) a.set_next_seg(seg);
            a.movzx_rm8(dst, breg, disp);
            break;
        case 2:
            if (seg) a.set_next_seg(seg);
            a.movzx_rm16(dst, breg, disp);
            break;
        case 3:
            if (seg) a.set_next_seg(seg);
            a.movzx_rm16(dst, breg, disp);
            if (seg) a.set_next_seg(seg);
            a.movzx_rm8(tmp, breg, disp + 2);
            a.shl_i64(tmp, 16);
            a.or_rr64(dst, tmp);
            break;
        case 4:
            if (seg) a.set_next_seg(seg);
            a.mov_rm32(dst, breg, disp);
            break;
        case 5:
            if (seg) a.set_next_seg(seg);
            a.mov_rm32(dst, breg, disp);
            if (seg) a.set_next_seg(seg);
            a.movzx_rm8(tmp, breg, disp + 4);
            a.shl_i64(tmp, 32);
            a.or_rr64(dst, tmp);
            break;
        case 6:
            if (seg) a.set_next_seg(seg);
            a.mov_rm32(dst, breg, disp);
            if (seg) a.set_next_seg(seg);
            a.movzx_rm16(tmp, breg, disp + 4);
            a.shl_i64(tmp, 32);
            a.or_rr64(dst, tmp);
            break;
        case 7:
            if (seg) a.set_next_seg(seg);
            a.mov_rm32(dst, breg, disp);
            if (seg) a.set_next_seg(seg);
            a.movzx_rm16(tmp, breg, disp + 4);
            a.shl_i64(tmp, 32);
            a.or_rr64(dst, tmp);
            if (seg) a.set_next_seg(seg);
            a.movzx_rm8(tmp, breg, disp + 6);
            a.shl_i64(tmp, 48);
            a.or_rr64(dst, tmp);
            break;
        default:
            if (seg) a.set_next_seg(seg);
            a.mov_rm64(dst, breg, disp);
            break;
    }
}


// Store exact `nbytes` (1..8) little-endian bytes from `src` to [breg + disp] (clobbers `tmp`).
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_store_raw_nbytes(
    uint8_t src, uint8_t breg, int32_t disp, uint32_t nbytes, uint8_t seg, uint8_t tmp)
{
    switch (nbytes) {
        case 1:
            if (seg) a.set_next_seg(seg);
            a.mov_mr8(breg, disp, src);
            break;
        case 2:
            if (seg) a.set_next_seg(seg);
            a.mov_mr16(breg, disp, src);
            break;
        case 3:
            if (seg) a.set_next_seg(seg);
            a.mov_mr16(breg, disp, src);
            a.mov_rr64(tmp, src);
            a.shr_i64(tmp, 16);
            if (seg) a.set_next_seg(seg);
            a.mov_mr8(breg, disp + 2, tmp);
            break;
        case 4:
            if (seg) a.set_next_seg(seg);
            a.mov_mr32(breg, disp, src);
            break;
        case 5:
            if (seg) a.set_next_seg(seg);
            a.mov_mr32(breg, disp, src);
            a.mov_rr64(tmp, src);
            a.shr_i64(tmp, 32);
            if (seg) a.set_next_seg(seg);
            a.mov_mr8(breg, disp + 4, tmp);
            break;
        case 6:
            if (seg) a.set_next_seg(seg);
            a.mov_mr32(breg, disp, src);
            a.mov_rr64(tmp, src);
            a.shr_i64(tmp, 32);
            if (seg) a.set_next_seg(seg);
            a.mov_mr16(breg, disp + 4, tmp);
            break;
        case 7:
            if (seg) a.set_next_seg(seg);
            a.mov_mr32(breg, disp, src);
            a.mov_rr64(tmp, src);
            a.shr_i64(tmp, 32);
            if (seg) a.set_next_seg(seg);
            a.mov_mr16(breg, disp + 4, tmp);
            a.shr_i64(tmp, 16);
            if (seg) a.set_next_seg(seg);
            a.mov_mr8(breg, disp + 6, tmp);
            break;
        default:
            if (seg) a.set_next_seg(seg);
            a.mov_mr64(breg, disp, src);
            break;
    }
}


// Extract bitfield after loading storage unit into RAX (requires bit_off + bit_width <= 64)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width) {
    if (bit_width == 0 || bit_width >= 64) return;
    const TypeRec& t = env->types[tid];
    if (t.is_unsigned || t.kind == TY_BOOL) {
        if (bit_off > 0) a.shr_i64(RAX, bit_off);
        uint64_t mask = (1ULL << bit_width) - 1ULL;
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);
    } else {
        uint8_t shl_amt = (uint8_t)(64 - (bit_off + bit_width));
        uint8_t shr_amt = (uint8_t)(64 - bit_width);
        if (shl_amt > 0) a.shl_i64(RAX, shl_amt);
        if (shr_amt > 0) a.sar_i64(RAX, shr_amt);
    }
}


// Load & extract bitfield directly from [base_reg + disp] into RAX (handles packed/straddling 1..9 byte bitfields!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_bitfield_load_mem(
    uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t bit_off, uint8_t bit_width, uint8_t seg)
{
    if (bit_width == 0) { emit_load(tid, base_reg, disp, seg); return; }
    uint8_t breg = base_reg;
    if (breg == RAX || breg == RCX) {
        a.mov_rr64(R11, breg);
        breg = R11;
    }
    int32_t  eff_disp   = disp + (int32_t)(bit_off >> 3);
    uint8_t  rem_bit    = bit_off & 7u;
    uint32_t need_bits  = (uint32_t)rem_bit + (uint32_t)bit_width;
    uint32_t need_bytes = (need_bits + 7u) >> 3;
    if (need_bytes <= 8u) {
        emit_load_raw_nbytes(RAX, breg, eff_disp, need_bytes, seg, RCX);
        emit_bitfield_extract(tid, rem_bit, bit_width);
    } else {
        // 9-byte straddle: rem_bit in 1..7, rem_bit + bit_width in 65..71
        if (seg) a.set_next_seg(seg);
        a.mov_rm64(RAX, breg, eff_disp);
        a.shr_i64(RAX, rem_bit);
        if (seg) a.set_next_seg(seg);
        a.movzx_rm8(RCX, breg, eff_disp + 8);
        a.shl_i64(RCX, (uint8_t)(64u - rem_bit));
        a.or_rr64(RAX, RCX);
        emit_bitfield_extract(tid, 0, bit_width);
    }
}


// Store RAX into bitfield at [dst_reg] (handles packed/straddling 1..9 byte bitfields; clobbers RCX, RDX, R10, R11)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg) {
    a.mov_rr64(R11, dst_reg);     // preserve dst address in R11!
    if (env->types[tid].kind == TY_BOOL) {
        a.test_rr64(RAX, RAX);
        a.setcc(CC_NE, RAX);
    }
    uint64_t mask = (bit_width >= 64) ? ~0ULL : ((1ULL << bit_width) - 1ULL);
    if (bit_width < 64) {
        a.mov_ri64(RCX, mask);
        a.and_rr64(RAX, RCX);     // val & mask
    }
    int32_t  eff_disp   = (int32_t)(bit_off >> 3);
    uint8_t  rem_bit    = bit_off & 7u;
    uint32_t need_bits  = (uint32_t)rem_bit + (uint32_t)bit_width;
    uint32_t need_bytes = (need_bits + 7u) >> 3;

    if (need_bytes <= 8u) {
        a.mov_rr64(R10, RAX);
        if (rem_bit > 0) a.shl_i64(R10, rem_bit);
        emit_load_raw_nbytes(RDX, R11, eff_disp, need_bytes, seg, RCX);
        uint64_t clear_mask = ~(mask << rem_bit);
        a.mov_ri64(RCX, clear_mask);
        a.and_rr64(RDX, RCX);
        a.or_rr64(RDX, R10);
        emit_store_raw_nbytes(RDX, R11, eff_disp, need_bytes, seg, RCX);
    } else {
        // 9-byte straddle: rem_bit in 1..7, need_bits in 65..71
        a.mov_rr64(R10, RAX);
        a.shl_i64(R10, rem_bit);
        if (seg) a.set_next_seg(seg);
        a.mov_rm64(RDX, R11, eff_disp);
        a.mov_ri64(RCX, (1ULL << rem_bit) - 1ULL);
        a.and_rr64(RDX, RCX);
        a.or_rr64(RDX, R10);
        if (seg) a.set_next_seg(seg);
        a.mov_mr64(R11, eff_disp, RDX);

        uint32_t hi_bits = need_bits - 64u;
        a.mov_rr64(R10, RAX);
        a.shr_i64(R10, (uint8_t)(64u - rem_bit));
        if (seg) a.set_next_seg(seg);
        a.movzx_rm8(RDX, R11, eff_disp + 8);
        a.and_ri64(RDX, (int32_t)(~((1u << hi_bits) - 1u)));
        a.or_rr64(RDX, R10);
        if (seg) a.set_next_seg(seg);
        a.mov_mr8(R11, eff_disp + 8, RDX);
    }
    // Sign-extend return value if signed bitfield
    if (!env->types[tid].is_unsigned && env->types[tid].kind != TY_BOOL && bit_width < 64) {
        uint8_t sh = (uint8_t)(64 - bit_width);
        a.shl_i64(RAX, sh);
        a.sar_i64(RAX, sh);
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::char_lit_type(uint16_t fl) const {
    if (fl & TF_CHAR16) return TID_U16;
    if (fl & TF_CHAR32) return TID_U32;
    if (fl & TF_WIDE)   return TID_I32;
    if (fl & TF_UTF8)   return TID_U8;
    return TID_I32;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint16_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::scan_str_concat_kind(uint32_t start_pos) const {
    uint16_t fl = 0u;
    uint32_t p = start_pos;
    while (p < cur.end && __ldg(cur.kinds + p) == TK_STR) {
        fl |= (__ldg(cur.ts->d_flags + p) & (TF_WIDE | TF_UTF8 | TF_CHAR16 | TF_CHAR32));
        p++;
    }
    return fl;
}

// Emit concatenated UTF-16 string literal(s) (`u"..."`) into .rodata as 16-bit char16_t array (with surrogate pairs!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_utf16_str_rodata(uint32_t& out_len) {
    uint32_t save = cur.pos;
    uint32_t total = 0;
    auto decode_cp = [](const char* s, uint32_t& i, uint32_t end) -> uint32_t {
        if (s[i] == '\\' && i + 1 < end) {
            i++;
            if ((s[i] == 'u' || s[i] == 'U') && i + 1 < end) {
                uint32_t nhex = (s[i] == 'u') ? 4u : 8u;
                i++;
                uint32_t cp = 0;
                for (uint32_t h = 0; h < nhex && i < end; h++, i++) {
                    char c = s[i];
                    uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0') :
                                 (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10) :
                                 (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 0u;
                    cp = (cp << 4) | d;
                }
                return cp;
            }
            return (uint32_t)(uint8_t)decode_escape_char(s, i, end);
        }
        uint8_t b0 = (uint8_t)s[i++];
        if (b0 < 0x80u) return b0;
        if ((b0 & 0xE0u) == 0xC0u && i < end) {
            uint8_t b1 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        }
        if ((b0 & 0xF0u) == 0xE0u && i + 1u < end) {
            uint8_t b1 = (uint8_t)s[i++], b2 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        }
        if ((b0 & 0xF8u) == 0xF0u && i + 2u < end) {
            uint8_t b1 = (uint8_t)s[i++], b2 = (uint8_t)s[i++], b3 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                   ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        }
        return b0;
    };
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) {
            uint32_t cp = decode_cp(s, i, end_s);
            total += (cp > 0xFFFFu) ? 2u : 1u;
        }
        cur.pos++;
    }
    uint32_t roff = tu_alloc_rodata(*env, (total + 1u) * 2u, 2u);
    cur.pos = save;
    uint32_t w = 0;
    auto put16 = [&](uint16_t u) {
        if (roff + (w + 1u) * 2u <= env->rodata_cap) {
            env->rodata[roff + w * 2u + 0] = (uint8_t)(u & 0xFFu);
            env->rodata[roff + w * 2u + 1] = (uint8_t)((u >> 8) & 0xFFu);
        }
        w++;
    };
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) {
            uint32_t cp = decode_cp(s, i, end_s);
            if (cp > 0xFFFFu && cp <= 0x10FFFFu) {
                uint32_t v = cp - 0x10000u;
                put16((uint16_t)(0xD800u + (v >> 10)));
                put16((uint16_t)(0xDC00u + (v & 0x3FFu)));
            } else {
                put16((uint16_t)(cp & 0xFFFFu));
            }
        }
        cur.pos++;
    }
    put16(0u);
    out_len = total + 1u;
    return roff;
}

// Emit concatenated UTF-8 string literal(s) (`u8"..."`) into .rodata (encodes \uXXXX / \UXXXXXXXX as UTF-8 bytes)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_utf8_str_rodata(uint32_t& out_len) {
    uint32_t save = cur.pos;
    uint32_t total = 0;
    auto parse_ucn = [](const char* s, uint32_t& i, uint32_t end, uint32_t nhex) -> uint32_t {
        uint32_t cp = 0;
        for (uint32_t h = 0; h < nhex && i < end; h++, i++) {
            char c = s[i];
            uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0') :
                         (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10) :
                         (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 0u;
            cp = (cp << 4) | d;
        }
        return cp;
    };
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) {
            if (s[i] == '\\' && i + 1 < end_s) {
                i++;
                if ((s[i] == 'u' || s[i] == 'U') && i + 1 < end_s) {
                    uint32_t nhex = (s[i] == 'u') ? 4u : 8u;
                    i++;
                    uint32_t cp = parse_ucn(s, i, end_s, nhex);
                    if (cp < 0x80u) total += 1u;
                    else if (cp < 0x800u) total += 2u;
                    else if (cp < 0x10000u) total += 3u;
                    else total += 4u;
                } else {
                    (void)decode_escape_char(s, i, end_s);
                    total += 1u;
                }
            } else {
                i++;
                total += 1u;
            }
        }
        cur.pos++;
    }
    uint32_t roff = tu_alloc_rodata(*env, total + 1u, 1u);
    cur.pos = save;
    uint32_t w = 0;
    auto put8 = [&](uint8_t b) {
        if (roff + w < env->rodata_cap) env->rodata[roff + w] = b;
        w++;
    };
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) {
            if (s[i] == '\\' && i + 1 < end_s) {
                i++;
                if ((s[i] == 'u' || s[i] == 'U') && i + 1 < end_s) {
                    uint32_t nhex = (s[i] == 'u') ? 4u : 8u;
                    i++;
                    uint32_t cp = parse_ucn(s, i, end_s, nhex);
                    if (cp < 0x80u) put8((uint8_t)cp);
                    else if (cp < 0x800u) {
                        put8((uint8_t)(0xC0u | (cp >> 6)));
                        put8((uint8_t)(0x80u | (cp & 0x3Fu)));
                    } else if (cp < 0x10000u) {
                        put8((uint8_t)(0xE0u | (cp >> 12)));
                        put8((uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)));
                        put8((uint8_t)(0x80u | (cp & 0x3Fu)));
                    } else {
                        put8((uint8_t)(0xF0u | (cp >> 18)));
                        put8((uint8_t)(0x80u | ((cp >> 12) & 0x3Fu)));
                        put8((uint8_t)(0x80u | ((cp >> 6) & 0x3Fu)));
                        put8((uint8_t)(0x80u | (cp & 0x3Fu)));
                    }
                } else {
                    put8((uint8_t)decode_escape_char(s, i, end_s));
                }
            } else {
                put8((uint8_t)s[i++]);
            }
        }
        cur.pos++;
    }
    put8(0u);
    out_len = total + 1u;
    return roff;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_str_lit_expr() {
    uint16_t sfl = scan_str_concat_kind(cur.pos);
    if (sfl & TF_CHAR32) {
        uint32_t wlen = 0;
        uint32_t roff = emit_wide_str_rodata(wlen);
        a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
        return {tu_make_array(*env, TID_U32, wlen, true), true, 0, 0};
    }
    if (sfl & TF_WIDE) {
        uint32_t wlen = 0;
        uint32_t roff = emit_wide_str_rodata(wlen);
        a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
        return {tu_make_array(*env, TID_I32, wlen, true), true, 0, 0};
    }
    if (sfl & TF_CHAR16) {
        uint32_t ulen = 0;
        uint32_t roff = emit_utf16_str_rodata(ulen);
        a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
        return {tu_make_array(*env, TID_U16, ulen, true), true, 0, 0};
    }
    if (sfl & TF_UTF8) {
        uint32_t slen = 0;
        uint32_t roff = emit_utf8_str_rodata(slen);
        a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
        uint32_t elem_t = cf_is_c23(env->compile_flags) ? TID_U8 : ((env->compile_flags & CF_UNSIGNED_CHAR) ? TID_U8 : TID_I8);
        return {tu_make_array(*env, elem_t, slen, true), true, 0, 0};
    }
    uint32_t slen = 0;
    uint32_t roff = emit_string_to_rodata(cur, *env, slen);
    a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
    uint32_t elem_t = (env->compile_flags & CF_UNSIGNED_CHAR) ? TID_U8 : TID_I8;
    return {tu_make_array(*env, elem_t, slen, true), true, 0, 0};
}


// Emit concatenated wide string literal(s) (`L"..."`) into .rodata as 32-bit wchar_t array (returns rodata offset & wchar count incl NUL)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_wide_str_rodata(uint32_t& out_len) {
    uint32_t save = cur.pos;
    uint32_t total = 0;
    auto decode_cp = [](const char* s, uint32_t& i, uint32_t end) -> uint32_t {
        if (s[i] == '\\' && i + 1 < end) {
            i++;
            if ((s[i] == 'u' || s[i] == 'U') && i + 1 < end) {
                uint32_t nhex = (s[i] == 'u') ? 4u : 8u;
                i++;
                uint32_t cp = 0;
                for (uint32_t h = 0; h < nhex && i < end; h++, i++) {
                    char c = s[i];
                    uint32_t d = (c >= '0' && c <= '9') ? (uint32_t)(c - '0') :
                                 (c >= 'a' && c <= 'f') ? (uint32_t)(c - 'a' + 10) :
                                 (c >= 'A' && c <= 'F') ? (uint32_t)(c - 'A' + 10) : 0u;
                    cp = (cp << 4) | d;
                }
                return cp;
            }
            return (uint32_t)(uint8_t)decode_escape_char(s, i, end);
        }
        uint8_t b0 = (uint8_t)s[i++];
        if (b0 < 0x80u) return b0;
        if ((b0 & 0xE0u) == 0xC0u && i < end) {
            uint8_t b1 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
        }
        if ((b0 & 0xF0u) == 0xE0u && i + 1u < end) {
            uint8_t b1 = (uint8_t)s[i++], b2 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
        }
        if ((b0 & 0xF8u) == 0xF0u && i + 2u < end) {
            uint8_t b1 = (uint8_t)s[i++], b2 = (uint8_t)s[i++], b3 = (uint8_t)s[i++];
            return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                   ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
        }
        return b0;
    };
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) { decode_cp(s, i, end_s); total++; }
        cur.pos++;
    }
    uint32_t roff = tu_alloc_rodata(*env, (total + 1u) * 4u, 4u);
    cur.pos = save;
    uint32_t w = 0;
    while (cur.kind() == TK_STR) {
        const char* s = cur.tok_str();
        uint32_t l = cur.tok_len();
        uint32_t i = 0;
        while (i < l && s[i] != '"') i++;
        if (i < l) i++;
        uint32_t end_s = (l > 0) ? (l - 1u) : 0u;
        while (i < end_s) {
            uint32_t cp = decode_cp(s, i, end_s);
            if (roff + (w + 1u) * 4u <= env->rodata_cap) {
                env->rodata[roff + w * 4u + 0] = (uint8_t)(cp & 0xFFu);
                env->rodata[roff + w * 4u + 1] = (uint8_t)((cp >> 8) & 0xFFu);
                env->rodata[roff + w * 4u + 2] = (uint8_t)((cp >> 16) & 0xFFu);
                env->rodata[roff + w * 4u + 3] = (uint8_t)((cp >> 24) & 0xFFu);
            }
            w++;
        }
        cur.pos++;
    }
    if (roff + (w + 1u) * 4u <= env->rodata_cap) {
        env->rodata[roff + w * 4u + 0] = 0; env->rodata[roff + w * 4u + 1] = 0;
        env->rodata[roff + w * 4u + 2] = 0; env->rodata[roff + w * 4u + 3] = 0;
    }
    out_len = total + 1u;
    return roff;
}


// Type conversion: convert value currently in RAX / XMM0 from `from_tid` to `to_tid`
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_cast(uint32_t from_tid, uint32_t to_tid) {
    if (from_tid == to_tid) return;
    uint8_t tk = env->types[to_tid].kind;
    if (tk == TY_VOID) return;
    if (tk == TY_I64 || tk == TY_U64 || tk == TY_PTR || tk == TY_NULLPTR) {
        uint8_t fk = env->types[from_tid].kind;
        if ((fk >= TY_BOOL && fk <= TY_U64) || fk == TY_PTR || fk == TY_ENUM || fk == TY_NULLPTR) return;
    }
    emit_cast_slow(from_tid, to_tid);
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_cast_slow(uint32_t from_tid, uint32_t to_tid) {
    if (from_tid == to_tid) return;
    const TypeRec& f = env->types[from_tid];
    const TypeRec& t = env->types[to_tid];
    if (t.kind == TY_VOID) return;
    if (t.kind == TY_NULLPTR) { a.xor_rr32(RAX, RAX); return; }
    if (f.kind == TY_NULLPTR) {
        if (t.kind == TY_BOOL || t.kind == TY_PTR) { a.xor_rr32(RAX, RAX); return; }
        return;
    }
    bool f128 = (f.kind == TY_I128 || f.kind == TY_U128);
    bool t128 = (t.kind == TY_I128 || t.kind == TY_U128);
    if (f128 && t128) return;
    if (t128 && !f128) {
        bool src_unsigned = (f.is_unsigned != 0 || f.kind == TY_BOOL || f.kind == TY_PTR);
        emit_cast(from_tid, src_unsigned ? TID_U64 : TID_I64);
        int32_t s = alloc_stack(16, 16);
        a.mov_mr64(RBP, s, RAX);
        if (src_unsigned) { a.xor_rr32(RCX, RCX); a.mov_mr64(RBP, s + 8, RCX); }
        else { a.cqo(); a.mov_mr64(RBP, s + 8, RDX); }
        a.lea(RAX, RBP, s, 16);
        return;
    }
    if (f128 && !t128) {
        if (t.kind == TY_BOOL) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
            a.test_rr64(RAX, RAX);
            a.setcc(CC_NE, RAX);
            return;
        }
        a.mov_rm64(RAX, RAX, 0);
        emit_cast((f.kind == TY_I128) ? TID_I64 : TID_U64, to_tid);
        return;
    }
    if (ty_is_agg(t) || t.kind == TY_ARRAY) return;

    bool ff = ty_is_float(f);
    bool tf = ty_is_float(t);

    if (t.kind == TY_BOOL) {
        if (ff) {
            a.pxor_xx(XMM1, XMM1);
            if (f.kind == TY_F32) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            a.setcc(CC_NE, RAX);
            // NaN is truthy (PF=1)
            a.setcc(CC_P, RCX);
            a.or_rr64(RAX, RCX);
        } else {
            a.test_rr64(RAX, RAX);
            a.setcc(CC_NE, RAX);
        }
        return;
    }

    if (!ff && !tf) {
        // Integer/Ptr -> Integer/Ptr
        switch (t.kind) {
            case TY_I8:  a.movsx_rr8(RAX, RAX); break;
            case TY_U8:  a.movzx_rr8(RAX, RAX); break;
            case TY_I16: a.movsx_rr16(RAX, RAX); break;
            case TY_U16: a.movzx_rr16(RAX, RAX); break;
            case TY_I32:
                if (t.is_unsigned) a.mov_rr32(RAX, RAX);
                else a.movsxd_rr(RAX, RAX);
                break;
            case TY_ENUM:
                if (t.size == 1) { if (t.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
                else if (t.size == 2) { if (t.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
                else if (t.size == 8) { /* already 64-bit */ }
                else { if (t.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
                break;
            case TY_U32: a.mov_rr32(RAX, RAX); break;
            case TY_I64: case TY_U64: case TY_PTR:
                // Values in RAX are already properly sign/zero extended when loaded/computed!
                break;
            default: break;
        }
        return;
    }

    if (!ff && tf) {
        // Integer -> Float/Double
        if (f.kind == TY_U64) {
            // Unsigned 64-bit -> double/float (handle high bit >= 2^63!)
            a.test_rr64(RAX, RAX);
            uint32_t j_neg = a.jcc_rel32(CC_S);
            if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
            else a.cvtsi2sd64(XMM0, RAX);
            uint32_t j_done = a.jmp_rel32();
            a.patch_branch(j_neg, a.pos);
            a.mov_rr64(RCX, RAX);
            a.shr_i64(RAX, 1);
            a.and_ri64(RCX, 1);
            a.or_rr64(RAX, RCX);
            if (t.kind == TY_F32) { a.cvtsi2ss64(XMM0, RAX); a.addss(XMM0, XMM0); }
            else { a.cvtsi2sd64(XMM0, RAX); a.addsd(XMM0, XMM0); }
            a.patch_branch(j_done, a.pos);
        } else {
            if (t.kind == TY_F32) a.cvtsi2ss64(XMM0, RAX);
            else a.cvtsi2sd64(XMM0, RAX);
        }
        return;
    }

    if (ff && !tf) {
        // Float/Double -> Integer
        if (t.kind == TY_U64) {
            // Handle values >= 2^63 cleanly
            if (f.kind == TY_F32) { a.cvtss2sd(XMM0, XMM0); }
            // 2^63 as double = 0x43E0000000000000ULL
            a.mov_ri64(RCX, 0x43E0000000000000ULL);
            a.movq_xr(XMM1, RCX);
            a.ucomisd(XMM0, XMM1);
            uint32_t j_big = a.jcc_rel32(CC_AE);
            a.cvttsd2si64(RAX, XMM0);
            uint32_t j_end = a.jmp_rel32();
            a.patch_branch(j_big, a.pos);
            a.subsd(XMM0, XMM1);
            a.cvttsd2si64(RAX, XMM0);
            a.mov_ri64(RCX, 0x8000000000000000ULL);
            a.xor_rr64(RAX, RCX);
            a.patch_branch(j_end, a.pos);
        } else {
            if (f.kind == TY_F32) a.cvttss2si64(RAX, XMM0);
            else a.cvttsd2si64(RAX, XMM0);
            emit_cast(TID_I64, to_tid);
        }
        return;
    }

    // Float <-> Double
    if (f.kind == TY_F32 && (t.kind == TY_F64 || t.kind == TY_F80)) a.cvtss2sd(XMM0, XMM0);
    else if ((f.kind == TY_F64 || f.kind == TY_F80) && t.kind == TY_F32) a.cvtsd2ss(XMM0, XMM0);
}


// Emit test against 0 and jump if zero (or non-zero)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_branch_cond_slow(uint32_t tid, bool jump_if_zero) {
    if (ty_is_float(env->types[tid])) {
        a.pxor_xx(XMM1, XMM1);
        if (env->types[tid].kind == TY_F32) a.ucomiss(XMM0, XMM1);
        else a.ucomisd(XMM0, XMM1);
        // Note: NaN sets PF=1, ZF=1! For C99, NaN is truthy (non-zero).
        if (jump_if_zero) {
            uint32_t j_nan = a.jcc_rel32(CC_P); // NaN -> do NOT jump (fall through to true!)
            uint32_t j_z   = a.jcc_rel32(CC_E);
            a.patch_branch(j_nan, a.pos);
            return j_z;
        } else {
            // jump if non-zero (NE or P)
            a.setcc(CC_NE, RAX);
            a.setcc(CC_P, RCX);
            a.or_rr64(RAX, RCX);
            a.test_rr64(RAX, RAX);
            return a.jcc_rel32(CC_NE);
        }
    }
    if (env->types[tid].kind == TY_I128 || env->types[tid].kind == TY_U128) {
        a.mov_rm64(RCX, RAX, 8);
        a.mov_rm64(RAX, RAX, 0);
        a.or_rr64(RAX, RCX);
    }
    a.test_rr64(RAX, RAX);
    return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ uint32_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_branch_cond(uint32_t tid, bool jump_if_zero) {
    const TypeRec& t = env->types[tid];
    if (!ty_is_float(t) && t.kind != TY_I128 && t.kind != TY_U128) {
        a.test_rr64(RAX, RAX);
        return a.jcc_rel32(jump_if_zero ? CC_E : CC_NE);
    }
    return emit_branch_cond_slow(tid, jump_if_zero);
}


// Emit symbol address into `dst_reg` (PIE/PIC-safe GOTPCREL for preemptible/external globals, direct PC32 for local/non-preemptible, LE/IE TLS for SYMF_TLS!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_sym_addr(uint8_t dst_reg, uint32_t sid) {
    const SymRec& s = env->syms[sid];
    if ((s.sym_flags & SYMF_TLS) != 0u) {
        bool is_ie = cf_is_shared_pic(env->compile_flags) ||
                     !(s.is_defined && (s.linkage == LINK_STATIC || s.linkage == LINK_LOCAL || is_kernel_model()));
        if (dst_reg != RAX) {
            a.push(RAX);
            emit_lea_tls(dst_reg, is_ie ? 1u : 0u, sid, 0);
            a.pop(RAX);
        } else {
            emit_lea_tls(RAX, is_ie ? 1u : 0u, sid, 0);
        }
        return;
    }
    if (is_kernel_model()) {
        // -mcmodel=kernel: sign-extended 32-bit absolute virtual address (`movq $sym, %dst`, R_X86_64_32S)!
        // Required by early boot (.head.text __startup_64) where RIP is physical while _text/_end are virtual!
        a.mov_sym_32s(dst_reg, sid);
    } else if (!sym_is_pic_preemptible(s, env->compile_flags) &&
               (s.linkage == LINK_STATIC || (s.is_defined && s.section != SEC_UNDEF))) {
        // Local or non-preemptible defined symbol in this TU -> direct RIP-relative LEA (R_X86_64_PC32)!
        a.lea_rip_reloc(dst_reg, sid, 0, REL_SYM);
    } else {
        // External or -fPIC interposable STV_DEFAULT symbol -> PIC-safe GOT load (R_X86_64_GOTPCREL)!
        a.mov_rip_got(dst_reg, sid);
    }
}


// Emit double/float constant into XMM0 via immediate register transfer (zero .rodata bloat!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_float_imm(uint64_t dbl_bits, bool is_f32) {
    if (is_f32) {
        double dv; memcpy(&dv, &dbl_bits, 8);
        float fv = (float)dv;
        uint32_t fb; memcpy(&fb, &fv, 4);
        a.mov_ri32(RAX, fb);
        a.movd_xr(XMM0, RAX);
    } else {
        a.mov_ri64(RAX, dbl_bits);
        a.movq_xr(XMM0, RAX);
    }
}


// Helper: detect if [es, ee) is a direct global symbol reference (+ optional struct fields / array index / const offset!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_extract_global_sym_expr(
    uint32_t es, uint32_t ee, bool allow_deref, uint32_t& out_sid, int64_t& out_add) {
    uint32_t p = es, e = ee;
    out_add = 0;
    if (p >= e) return false;

    // Peel trailing `[const_idx]` or `+ const` / `- const` BEFORE peeling outer parens/casts!
    // Handles `&((const char *)boot_cpu_data.x86_capability)[bit >> 3]` cleanly!
    bool had_outer_amp = false;
    while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
        int d = 0; bool encloses = true;
        for (uint32_t k = p; k < e - 1; k++) {
            if (cur.kinds[k] == TK_LPAREN) d++;
            else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
        }
        if (encloses) { p++; e--; } else break;
    }
    if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; }

    // Check trailing `[const_expr]` at end of [p, e)
    int64_t trail_brack_idx = 0;
    bool has_trail_brack = false;
    if (had_outer_amp && e > p + 2 && cur.kinds[e - 1] == TK_RBRACK) {
        int bd = 1;
        uint32_t lb = e - 2;
        while (lb > p && bd > 0) {
            if (cur.kinds[lb] == TK_RBRACK) bd++;
            else if (cur.kinds[lb] == TK_LBRACK) { bd--; if (bd == 0) break; }
            lb--;
        }
        if (bd == 0 && cur.kinds[lb] == TK_LBRACK && is_range_pure_const(lb + 1, e - 1, trail_brack_idx)) {
            has_trail_brack = true;
            e = lb;
        }
    }

    // Peel leading parens, `*`, `&`, and type casts `(const char *)`
    uint32_t cast_elem_sz = 0;
    bool stripped = true;
    while (stripped && p < e) {
        stripped = false;
        while (p < e && cur.kinds[p] == TK_LPAREN && e > p + 1 && cur.kinds[e - 1] == TK_RPAREN) {
            int d = 0; bool encloses = true;
            for (uint32_t k = p; k < e - 1; k++) {
                if (cur.kinds[k] == TK_LPAREN) d++;
                else if (cur.kinds[k] == TK_RPAREN) { d--; if (d == 0) { encloses = false; break; } }
            }
            if (encloses) { p++; e--; stripped = true; } else break;
        }
        if ((allow_deref || had_outer_amp) && p < e && cur.kinds[p] == TK_STAR) { p++; stripped = true; continue; }
        if (p < e && cur.kinds[p] == TK_AMP) { had_outer_amp = true; p++; stripped = true; continue; }
        if (p < e && cur.kinds[p] == TK_LPAREN) {
            TokCursor pr{cur.ts, p + 1, e, cur.dscr};
            LocalTypedefTable lt = get_ltabs();
            if (is_type_start(pr, *env, &lt)) {
                uint32_t ctid = parse_type_name(pr, *env, 0, &lt);
                if (pr.match(TK_RPAREN) && pr.pos < e) {
                    if (cast_elem_sz == 0 && env->types[ctid].kind == TY_PTR) {
                        cast_elem_sz = env->types[env->types[ctid].base].size;
                        if (cast_elem_sz == 0) cast_elem_sz = 1;
                    }
                    p = pr.pos;
                    stripped = true;
                    continue;
                }
            }
        }
    }

    if (p < e && cur.kinds[p] == TK_IDENT) {
        uint64_t h = cur.vals[p];
        const char* nm = cur.src + cur.offs[p];
        uint32_t nl = cur.lens[p];
        int32_t li = find_local(h, nm, nl);
        int32_t sid = -1;
        bool from_known_ptr = false;
        if (li >= 0) {
            if (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 2) {
                // Known compile-time global symbol + offset (e.g. inlined param or local ptr init)!
                sid = sc->locals[li].known_sym_id;
                out_add += sc->locals[li].enum_val;
                from_known_ptr = true;
            } else if (sc->locals[li].kind == 1) {
                sid = sc->locals[li].rbp_off;
            } else {
                return false;
            }
        } else {
            sid = tu_find_sym(*env, cur.src, env->sym_hash, h, nm, nl);
        }
        if (sid >= 0 && (env->syms[sid].kind == SYM_VAR || env->syms[sid].kind == SYM_FUNC)) {
            uint32_t ctid = env->syms[sid].type_id;
            p++;
            // Follow `.field` and `[const_idx]`!
            while (p < e) {
                if (cur.kinds[p] == TK_DOT && p + 1 < e && cur.kinds[p + 1] == TK_IDENT) {
                    FieldRec f{}; uint32_t ex = 0;
                    if (tu_find_field(*env, cur.src, ctid, cur.vals[p + 1], cur.src + cur.offs[p + 1], cur.lens[p + 1], f, ex)) {
                        out_add += (int64_t)(f.offset + ex);
                        ctid = f.type_id;
                    }
                    p += 2;
                } else if (cur.kinds[p] == TK_LBRACK) {
                    uint32_t rb = p + 1; int bd = 1;
                    while (rb < e && bd > 0) { if (cur.kinds[rb] == TK_LBRACK) bd++; else if (cur.kinds[rb] == TK_RBRACK) bd--; rb++; }
                    int64_t bidx = 0;
                    if (bd == 0 && is_range_pure_const(p + 1, rb - 1, bidx)) {
                        uint32_t esz = (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1;
                        if (env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ctid = env->types[ctid].base;
                        out_add += bidx * (int64_t)(esz ? esz : 1);
                        p = rb;
                    } else return false;
                } else break;
            }
            if (has_trail_brack) {
                uint32_t esz = cast_elem_sz ? cast_elem_sz :
                               ((env->types[ctid].kind == TY_ARRAY || env->types[ctid].kind == TY_PTR) ? env->types[env->types[ctid].base].size : 1);
                out_add += trail_brack_idx * (int64_t)(esz ? esz : 1);
            }
            bool ok_addr = allow_deref || had_outer_amp || from_known_ptr ||
                           env->syms[sid].kind == SYM_FUNC ||
                           (ctid < env->max_types && env->types[ctid].kind == TY_ARRAY);
            if (!ok_addr) return false;
            if (p == e) { out_sid = (uint32_t)sid; return true; }
            if (p + 1 < e && (cur.kinds[p] == TK_PLUS || cur.kinds[p] == TK_MINUS)) {
                int64_t delta = 0;
                if (is_range_pure_const(p + 1, e, delta)) {
                    out_sid = (uint32_t)sid;
                    out_add += (cur.kinds[p] == TK_MINUS) ? -delta : delta;
                    return true;
                }
            }
        }
    }
    return false;
}


// Outlined cold inliner for `is_inline_asm == 1` & `is_inline_asm == 4` (keeps gen_call tiny & low-stack!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_gen_call_inline(int32_t direct_sym, int depth, ExprVal& out_val) {
    if constexpr (ENABLE_INLINE_ASM) {
        uint32_t hbs_raw = env->syms[direct_sym].body_start & 0x7FFFFFFFu;
        const TokenStreamSoA* hts = (env->syms[direct_sym].body_start & 0x80000000u)
                                    ? pch_ts : (wave_ts ? wave_ts : cur.ts);
        if (env->syms[direct_sym].type_id < env->max_types &&
            hts && hbs_raw < env->syms[direct_sym].body_end &&
            env->syms[direct_sym].body_end < hts->total_tokens) {
            const SymRec& hs = env->syms[direct_sym];
            const TypeRec& hft = env->types[hs.type_id];
            uint32_t nparams = (hft.kind == TY_FUNC) ? hft.members_count : 0;
            uint32_t arg_s[16], arg_e[16];
            int nargs = 0;
            uint32_t save_call_pos = cur.pos;
            cur.match(TK_LPAREN);
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                uint32_t as = cur.pos;
                int pd = 0, bd = 0;
                while (cur.pos < cur.end) {
                    uint8_t tk = cur.kind();
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (tk == TK_LBRACE) bd++;
                    else if (tk == TK_RBRACE) { if (bd > 0) bd--; }
                    else if (tk == TK_COMMA && pd == 0 && bd == 0) break;
                    cur.pos++;
                }
                if (nargs < 16) { arg_s[nargs] = as; arg_e[nargs] = cur.pos; nargs++; }
                if (!cur.match(TK_COMMA)) break;
            }
            cur.match(TK_RPAREN);

            // For `is_inline_asm == 4`, ONLY inline at depth 0 if an argument ACTUALLY tested in `if(...)`
            // (`if_param_mask` stored in `hs.val`) is a known compile-time constant!
            bool do_inline = (hs.is_inline_asm == 1);
            bool callee_in_pch = (hs.body_start & 0x80000000u) != 0;
            uint32_t bs_raw = hs.body_start & 0x7FFFFFFFu;
            uint32_t callee_toks = (hs.body_end > bs_raw) ? (hs.body_end - bs_raw) : 0u;
            uint32_t need_ir = callee_toks * 6u + 384u;
            if (!do_inline && hs.is_inline_asm == 4 && inline_depth == 0 && nargs <= 16 &&
                a.pos + need_ir < a.cap) {
                uint32_t pmask = (hs.val != 0) ? (uint32_t)hs.val : 0xFFu;
                for (uint32_t i = 0; i < nparams && (int)i < nargs && i < 16; i++) {
                    if (i < 8u && !(pmask & (1u << i))) continue;
                    int64_t dummy_cv = 0;
                    if (arg_s[i] < arg_e[i] && is_range_const_bool(arg_s[i], arg_e[i], dummy_cv)) {
                        do_inline = true;
                        break;
                    }
                }
            }
            if (!do_inline) {
                cur.pos = save_call_pos;
                return false;
            }
            uint64_t pt_inl0 = (prof && inline_depth == 0) ? clock64() : 0ULL;
            if (prof) {
                if (hs.is_inline_asm == 1) prof->cnt_inl1++;
                else prof->cnt_inl4++;
                prof->toks_inl += callee_toks;
            }
            uint8_t  pknown[16];
            int32_t  pksym[16];
            int64_t  pcval[16];
            int32_t  pslot[16];
            uint32_t ptids[16];
            TokCursor saved_caller = cur;
            for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                const FuncParamRec& pr = env->params[hft.members_start + i];
                ptids[i] = pr.type_id;
                const TypeRec& pt = env->types[pr.type_id];
                pslot[i] = alloc_stack(pt.size ? pt.size : 8, pt.align ? pt.align : 8);
                pknown[i] = 0; pksym[i] = -1; pcval[i] = 0;
                if ((int)i < nargs && arg_s[i] < arg_e[i]) {
                    int64_t cv = 0;
                    uint32_t gsid = 0; int64_t gadd = 0;
                    if (!ty_is_agg(pt) && is_range_const_bool(arg_s[i], arg_e[i], cv)) {
                        a.mov_ri64(RAX, (uint64_t)cv);
                        emit_store(pr.type_id, RBP, pslot[i]);
                        pknown[i] = 1;
                        pcval[i] = cv;
                    } else if (!ty_is_agg(pt) && try_extract_global_sym_expr(arg_s[i], arg_e[i], false, gsid, gadd)) {
                        emit_sym_addr(RAX, gsid);
                        if (gadd != 0) a.add_ri64(RAX, (int32_t)gadd);
                        emit_store(pr.type_id, RBP, pslot[i]);
                        pknown[i] = 2;
                        pksym[i] = (int32_t)gsid;
                        pcval[i] = gadd;
                    } else {
                        cur.pos = arg_s[i]; cur.end = arg_e[i];
                        ExprVal av = gen_assign(depth + 1);
                        uint32_t dt = ty_decay(*env, av.type_id);
                        if (!ty_is_agg(pt)) emit_cast(dt, pr.type_id);
                        emit_store(pr.type_id, RBP, pslot[i]);
                    }
                }
            }

            push_scope();
            for (uint32_t i = 0; i < nparams && i < 16 && (hft.members_start + i) < env->max_params; i++) {
                const FuncParamRec& pr = env->params[hft.members_start + i];
                if (pr.name_len > 0) {
                    add_local(pr.name_hash, pr.name_off, pr.name_len, ptids[i], pslot[i], 0, pcval[i], pknown[i], pksym[i]);
                }
            }
            uint32_t saved_ret_tid = ret_tid;
            uint32_t saved_ret_base = num_rets;
            uint32_t saved_fn_lbase = fn_local_base;
            uint32_t saved_inline_id = cur_inline_id;
            int32_t  saved_sret = sret_rbp_off;
            bool     saved_term = stmt_terminated;
            uint32_t saved_dbg_loc = a.cur_loc;
            ret_tid = hft.base;
            fn_local_base = num_locals;
            cur_inline_id = ++inline_seq;
            sret_rbp_off = 0;
            const TypeRec& inl_rt = env->types[hft.base];
            bool inl_is_agg = (ty_is_agg(inl_rt) && inl_rt.size > 0);
            int32_t inl_ret_slot = 0;
            SysvClass inl_rc{};
            if (inl_is_agg) {
                inl_ret_slot = alloc_stack_escaped(inl_rt.size, inl_rt.align);
                inl_rc = classify_sysv_agg(*env, hft.base);
                if (inl_rc.n_eightbytes == 0) {
                    int32_t sret_ptr_slot = alloc_stack(8, 8);
                    a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
                    a.mov_mr64(RBP, sret_ptr_slot, RAX);
                    sret_rbp_off = sret_ptr_slot;
                }
            }
            inline_depth++;

            if (callee_in_pch && pch_ts) {
                cur = TokCursor{pch_ts, bs_raw, hs.body_end + 1, cur.dscr};
            } else if (!callee_in_pch && wave_ts) {
                cur = TokCursor{wave_ts, bs_raw, hs.body_end + 1, cur.dscr};
            } else {
                cur.pos = bs_raw;
                cur.end = hs.body_end + 1;
            }
            const_memo_epoch++;
            const_local_gen++;
            gen_stmt(depth + 1);
            const_memo_epoch++;
            const_local_gen++;

            inline_depth--;
            uint32_t inline_end = a.pos;
            for (uint32_t ri = saved_ret_base; ri < num_rets; ri++) {
                a.patch_branch(sc->ret_patches[ri], inline_end);
            }
            if (inl_is_agg) {
                if (inl_rc.n_eightbytes > 0) {
                    int gp_r = 0, fp_r = 0;
                    if (inl_rc.lo == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
                    else if (inl_rc.lo == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot, (uint8_t)fp_r++); }
                    if (inl_rc.n_eightbytes == 2) {
                        if (inl_rc.hi == SYSV_INT) { a.mov_mr64(RBP, inl_ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                        else if (inl_rc.hi == SYSV_SSE) { a.movsd_mx(RBP, inl_ret_slot + 8, (uint8_t)fp_r++); }
                    }
                }
                a.lea(RAX, RBP, inl_ret_slot, inl_rt.size);
            }
            num_rets = saved_ret_base;
            ret_tid = saved_ret_tid;
            fn_local_base = saved_fn_lbase;
            cur_inline_id = saved_inline_id;
            sret_rbp_off = saved_sret;
            stmt_terminated = saved_term;
            pop_scope(false, !inl_is_agg);
            cur = saved_caller;
            a.cur_loc = saved_dbg_loc;
            if (prof && inline_depth == 0) {
                uint64_t dt_inl = clock64() - pt_inl0;
                prof->clk_inline += dt_inl;
                if (d_trace_ptr) {
                    uint64_t hnh = hs.name_hash;
                    if (hnh == 0ULL) hnh = 1ULL;
                    uint32_t slot = (uint32_t)(hnh & (PARSE_INL_HT_CAP - 1u));
                    for (uint32_t pr = 0u; pr < 16u; pr++) {
                        ParseInlHot& e = d_trace_ptr->inl_ht[(slot + pr) & (PARSE_INL_HT_CAP - 1u)];
                        unsigned long long cur_h = (unsigned long long)e.name_hash;
                        if (cur_h == (unsigned long long)hnh ||
                            (cur_h == 0ULL && atomicCAS((unsigned long long*)&e.name_hash, 0ULL, (unsigned long long)hnh) == 0ULL)) {
                            if (cur_h == 0ULL) { e.tu_id = tu_id; e.sym_id = (uint32_t)direct_sym; }
                            atomicAdd(&e.calls, 1u);
                            atomicAdd(&e.toks, callee_toks);
                            atomicAdd((unsigned long long*)&e.kclk, (unsigned long long)(dt_inl >> 10));
                            break;
                        }
                    }
                }
            }
            out_val = {hft.base, false, 0, 0};
            return true;
        }
    }
    return false;
}

