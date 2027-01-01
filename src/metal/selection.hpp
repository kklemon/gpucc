#pragma once

// Dispatch directly on the source scalar type. The host no longer selects
// an x86 width, sign-extension opcode or integer/SSE register for these ops.
#ifdef GPUCC_METAL_SHADER
inline void scalar_memory(IrOp op, thread X64Asm& a) {
#else
inline void scalar_memory(IrOp op, X64IrRec& a) {
#endif
    uint8_t k = op.r1, base = op.r2;
    int disp = int(op.imm);
    if (op.aux && (k < TY_F32 || k == TY_PTR)) a.set_next_seg(uint8_t(op.aux));
    if (op.op == IR_SCALAR_LOAD) {
        switch (k) {
            case TY_BOOL: case TY_U8: a.movzx_rm8(RAX, base, disp); break;
            case TY_I8: a.movsx_rm8(RAX, base, disp); break;
            case TY_U16: a.movzx_rm16(RAX, base, disp); break;
            case TY_I16: a.movsx_rm16(RAX, base, disp); break;
            case TY_U32: a.mov_rm32(RAX, base, disp); break;
            case TY_I32: a.movsxd_rm(RAX, base, disp); break;
            case TY_I64: case TY_U64: case TY_PTR: a.mov_rm64(RAX, base, disp); break;
            case TY_F32: a.movss_xm(XMM0, base, disp); break;
            case TY_F64: case TY_F80: a.movsd_xm(XMM0, base, disp); break;
            default: a.overflow = true;
        }
    } else {
        switch (k) {
            case TY_I8: case TY_U8: a.mov_mr8(base, disp, RAX); break;
            case TY_I16: case TY_U16: a.mov_mr16(base, disp, RAX); break;
            case TY_I32: case TY_U32: a.mov_mr32(base, disp, RAX); break;
            case TY_I64: case TY_U64: case TY_PTR: a.mov_mr64(base, disp, RAX); break;
            case TY_F32: a.movss_mx(base, disp, XMM0); break;
            case TY_F64: case TY_F80: a.movsd_mx(base, disp, XMM0); break;
            default: a.overflow = true;
        }
    }
}

// Integer operations work on the promoted type. Register pairs arrive
// as lhs in RCX and rhs in RAX, except shifts (value in RAX, count in CL).
// The immediate form has its lhs in RAX. Each sequence fits in 16 bytes
// and expands to at most three instructions in the text assembler.
#ifdef GPUCC_METAL_SHADER
inline void select_integer(IrOp op, thread X64Asm& a) {
#else
inline void select_integer(IrOp op, X64IrRec& a) {
#endif
    if (op.op == IR_INT_CAST) {
        switch (op.r1) {
            case TY_BOOL: a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); break;
            case TY_I8: a.movsx_rr8(RAX, RAX); break;
            case TY_U8: a.movzx_rr8(RAX, RAX); break;
            case TY_I16: a.movsx_rr16(RAX, RAX); break;
            case TY_U16: a.movzx_rr16(RAX, RAX); break;
            case TY_I32: a.movsxd_rr(RAX, RAX); break;
            case TY_U32: a.mov_rr32(RAX, RAX); break;
            default: a.overflow = true;
        }
        return;
    }
    bool wide = op.r2 == TY_I64 || op.r2 == TY_U64;
    bool uns = op.r2 == TY_U32 || op.r2 == TY_U64;
    bool immediate = op.op == IR_INT_IMM;
    int value = int(op.imm);
    if (op.r1 >= TK_LT && op.r1 <= TK_NE) {
        if (immediate) {
            if (wide) a.cmp_ri64(RAX, value); else a.cmp_ri32(RAX, value);
        } else {
            if (wide) a.cmp_rr64(RCX, RAX); else a.cmp_rr32(RCX, RAX);
        }
        uint8_t cc = CC_E;
        switch (op.r1) {
            case TK_NE: cc = CC_NE; break;
            case TK_LT: cc = uns ? CC_B  : CC_L; break;
            case TK_GT: cc = uns ? CC_A  : CC_G; break;
            case TK_LE: cc = uns ? CC_BE : CC_LE; break;
            case TK_GE: cc = uns ? CC_AE : CC_GE; break;
        }
        a.setcc(cc, RAX);
        return;
    }
    if (immediate) {
        switch (op.r1) {
            case TK_PLUS:  if (wide) a.add_ri64(RAX, value); else a.add_ri32(RAX, value); break;
            case TK_MINUS: if (wide) a.sub_ri64(RAX, value); else a.sub_ri32(RAX, value); break;
            case TK_AMP:   if (wide) a.and_ri64(RAX, value); else a.and_ri32(RAX, value); break;
            case TK_PIPE:  if (wide) a.or_ri64(RAX, value); else a.or_ri32(RAX, value); break;
            case TK_CARET: if (wide) a.xor_ri64(RAX, value); else a.xor_ri32(RAX, value); break;
            case TK_STAR:
                a.imul_rri64(RAX, RAX, value);
                if (!wide && uns) a.mov_rr32(RAX, RAX);
                break;
            default: a.overflow = true;
        }
    } else {
        switch (op.r1) {
            case TK_PLUS:  if (wide) a.add_rr64(RAX, RCX); else a.add_rr32(RAX, RCX); break;
            case TK_STAR:  if (wide) a.imul_rr64(RAX, RCX); else a.imul_rr32(RAX, RCX); break;
            case TK_AMP:   if (wide) a.and_rr64(RAX, RCX); else a.and_rr32(RAX, RCX); break;
            case TK_PIPE:  if (wide) a.or_rr64(RAX, RCX); else a.or_rr32(RAX, RCX); break;
            case TK_CARET: if (wide) a.xor_rr64(RAX, RCX); else a.xor_rr32(RAX, RCX); break;
            case TK_SHL:   if (wide) a.shl_cl64(RAX); else a.shl_cl32(RAX); break;
            case TK_SHR:
                if (uns) { if (wide) a.shr_cl64(RAX); else a.shr_cl32(RAX); }
                else { if (wide) a.sar_cl64(RAX); else a.sar_cl32(RAX); }
                break;
            case TK_MINUS:
                if (wide) { a.sub_rr64(RCX, RAX); a.mov_rr64(RAX, RCX); }
                else { a.sub_rr32(RCX, RAX); a.mov_rr32(RAX, RCX); }
                break;
            default: a.overflow = true;
        }
    }
    if (!wide && !uns) a.movsxd_rr(RAX, RAX);
}
