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
