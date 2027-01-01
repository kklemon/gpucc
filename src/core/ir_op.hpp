#pragma once
#include <stdint.h>

// ============================================================
// Compact Typed Micro-Op IR (16 bytes/op) POD Definitions
// Shared between GPU IR pipeline and Host Mini-GAS assembler
// ============================================================

enum IrOpcode : uint8_t {
    IR_NOP = 0,
    IR_UD2,
    IR_RET,
    IR_LEAVE,
    IR_PUSH,
    IR_POP,
    IR_MOV_RR64,
    IR_MOV_RR32,
    IR_MOV_RI64,
    IR_MOV_RI32,
    IR_MOV_RM64,
    IR_MOV_RM32,
    IR_MOVSXD_RM,
    IR_MOVSX_RM8,
    IR_MOVZX_RM8,
    IR_MOVSX_RM16,
    IR_MOVZX_RM16,
    IR_MOV_MR64,
    IR_MOV_MR32,
    IR_MOV_MR16,
    IR_MOV_MR8,
    IR_MOVSX_RR8,
    IR_MOVZX_RR8,
    IR_MOVSX_RR16,
    IR_MOVZX_RR16,
    IR_MOVSXD_RR,
    IR_LEA,
    IR_LEA_RIP_RELOC,
    IR_MOV_RIP_GOT,
    IR_MOV_SYM_32S,
    IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_XOR_RR64, IR_CMP_RR64, IR_TEST_RR64,
    IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_XOR_RR32, IR_CMP_RR32, IR_TEST_RR32,
    IR_ADD_RI64, IR_OR_RI64,  IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64, IR_CMP_RI64,
    IR_ADD_RI32, IR_OR_RI32,  IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32, IR_CMP_RI32,
    IR_IMUL_RR64, IR_IMUL_RR32, IR_IMUL_RRI64,
    IR_CQO, IR_CDQ, IR_IDIV64, IR_DIV64, IR_MUL64, IR_IDIV32, IR_DIV32,
    IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32,
    IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64,
    IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
    IR_SHL_I64,  IR_SHR_I64,  IR_SAR_I64,
    IR_SETCC,
    IR_JMP,          // target_ir_idx in imm
    IR_JCC,          // r1 = cc, target_ir_idx in imm
    IR_CALL_SYM,     // imm = sym_id
    IR_CALL_R64,     // r1 = reg
    IR_REP_MOVSB,
    IR_REP_STOSB,
    IR_BSWAP32, IR_BSWAP64, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64, IR_POPCNT32, IR_POPCNT64,
    // SSE2 scalar FP
    IR_MOVSD_RR, IR_MOVSS_RR,
    IR_MOVSD_XM, IR_MOVSD_MX, IR_MOVSS_XM, IR_MOVSS_MX,
    IR_MOVQ_XR,  IR_MOVQ_RX,  IR_MOVD_XR,  IR_MOVD_RX,
    IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD,
    IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS,
    IR_UCOMISD, IR_UCOMISS, IR_PXOR_XX,
    IR_CVTSS2SD, IR_CVTSD2SS,
    IR_CVTSI2SD64, IR_CVTSI2SS64, IR_CVTTSD2SI64, IR_CVTTSS2SI64,
    // Frame placeholder (patched with aligned frame size!)
    IR_PROLOGUE_SUB_RSP,
    // Inline assembly & symbolic C labels for asm goto
    IR_ASM_BARRIER,
    IR_INLINE_ASM,   // imm = ((uint64_t)len << 32) | off in env.asm_text
    IR_CLABEL,       // imm = ((uint64_t)len << 32) | off in ts.d_src
    IR_RAW_BYTES,    // r1 = len (1..8), imm = packed LE machine bytes (Tier-1 GPU inline asm!)
    // C11 Atomics & Thread-Local Storage
    IR_MFENCE,
    IR_XCHG_MR,         // r1 = reg, r2 = base, aux = width (1/2/4/8), imm = disp32
    IR_LOCK_XADD_MR,    // r1 = reg, r2 = base, aux = width (1/2/4/8), imm = disp32
    IR_LOCK_CMPXCHG_MR, // r1 = src_reg, r2 = base, aux = width (1/2/4/8), imm = disp32 (RAX = expected)
    IR_LEA_TLS,         // r1 = dst_reg (RAX), r2 = is_ie (0=LE TPOFF32, 1=IE GOTTPOFF), aux = addend, imm = sym_id
    // Extended -O2/-O3 x86-64 ISA (128-bit signed mul, 32-bit imm mul/shifts, rotates, cmovcc, SIB LEA)
    IR_IMUL64,          // r1 = src_reg (<16); RDX:RAX = signed RAX * reg[r1]
    IR_IMUL_RRI32,      // r1 = dst (<16), r2 = src (<16), imm = (int64_t)(int32_t)imm32
    IR_SHL_I32, IR_SHR_I32, IR_SAR_I32, // r1 = dst (<16), r2 = imm (<32)
    IR_ROL_I64, IR_ROR_I64,             // r1 = dst (<16), r2 = imm (<64)
    IR_ROL_I32, IR_ROR_I32,             // r1 = dst (<16), r2 = imm (<32)
    IR_ROL_CL64, IR_ROR_CL64,           // r1 = dst (<16)
    IR_ROL_CL32, IR_ROR_CL32,           // r1 = dst (<16)
    IR_CMOVCC64, IR_CMOVCC32,           // r1 = dst (<16), r2 = src (<16), aux = cc (<16)
    IR_LEA_SIB,         // r1 = dst (<16), r2 = base (<16 or 255=none), aux = (scale_shift << 8) | idx, imm = (int64_t)(int32_t)disp32
    // 256-bit AVX2 + FMA3 + VEX Scalar ISA
    // Mem aux: bit15=has_sib (idx=aux&0xFF, scale=(aux>>8)&3), bit16=is_128 (0=YMM 256b, 1=XMM 128b)
    // 3-reg aux: (aux&0xFF)=src2 (<16), bit8=is_128 (0=YMM, 1=XMM)
    // 2-reg / imm-shift aux: bit8=is_128 (0=YMM, 1=XMM)
    IR_VZEROUPPER,
    IR_VMOVUPD_YM,      // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32
    IR_VMOVUPD_MY,      // r1 = base (or 255), r2 = src_vreg, aux = mem_aux, imm = disp32
    IR_VMOVUPS_YM,
    IR_VMOVUPS_MY,
    IR_VMOVDQU_YM,
    IR_VMOVDQU_MY,
    IR_VMOVSD_XM,       // VEX scalar fp64 load with optional SIB (always XMM, aux bit16=0)
    IR_VMOVSD_MX,       // VEX scalar fp64 store with optional SIB (always XMM, aux bit16=0)
    IR_VMOVAPD_RR,      // r1 = dst_vreg, r2 = src_vreg, aux = is_128<<8
    IR_VBROADCASTSD_YR, // r1 = dst_ymm, r2 = src_xmm (256b only, aux=0)
    IR_VBROADCASTSD_YM, // r1 = dst_ymm, r2 = base (or 255), aux = mem_aux (bit16=0), imm = disp32
    IR_VBROADCASTSS_YR, // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VBROADCASTSS_YM, // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32
    IR_VPBROADCASTD_YR, // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VPBROADCASTD_YM, // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32
    IR_VPBROADCASTQ_YR, // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VPBROADCASTQ_YM, // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32
    IR_VADDPD, IR_VSUBPD, IR_VMULPD, IR_VDIVPD,
    IR_VADDPS, IR_VSUBPS, IR_VMULPS, IR_VDIVPS,
    IR_VSQRTPD, IR_VSQRTPS,
    IR_VFMADD231PD, IR_VFMADD213PD, IR_VFMSUB231PD, IR_VFNMADD231PD,
    IR_VFMADD231PS, IR_VFMADD213PS,
    IR_VFMADD231SD, IR_VFMADD231SS,
    IR_VPADDD, IR_VPSUBD, IR_VPMULLD,
    IR_VPADDQ, IR_VPSUBQ, IR_VPMULUDQ,
    IR_VPADDB, IR_VPADDW,
    IR_VPAND, IR_VPOR, IR_VPXOR,
    IR_VPSLLD_I, IR_VPSRLD_I, IR_VPSRAD_I,
    IR_VPSLLQ_I, IR_VPSRLQ_I, IR_VPSRLDQ_I,
    IR_VEXTRACTF128,    // r1 = dst_xmm, r2 = src_ymm, imm = imm8 (0 or 1)
    IR_VEXTRACTI128,    // r1 = dst_xmm, r2 = src_ymm, imm = imm8 (0 or 1)
    IR_VHADDPD, IR_VPHADDD,
    IR_VPERMPD_I,       // r1 = dst_ymm, r2 = src_ymm, imm = imm8
    IR_VPUNPCKLQDQ, IR_VPUNPCKHQDQ,
    IR_VCVTDQ2PD,       // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VCVTTPD2DQ,      // r1 = dst_xmm, r2 = src_vreg, aux = is_128<<8
    // Post-RA AVX2 Widening / Clamping / Packing / Byte-Word / Pure-VEX Scalar ISA
    IR_VMOVD_XR,        // r1 = dst_xmm, r2 = src_gp32 (VEX 128b, zero AVX-SSE stall)
    IR_VMOVQ_XR,        // r1 = dst_xmm, r2 = src_gp64 (VEX 128b)
    IR_VMOVD_RX,        // r1 = dst_gp32, r2 = src_xmm (VEX 128b)
    IR_VMOVQ_RX,        // r1 = dst_gp64, r2 = src_xmm (VEX 128b)
    IR_VMOVQ_MX,        // r1 = base (or 255), r2 = src_xmm, aux = mem_aux (bit16=0), imm = disp32 (8-byte store)
    IR_VMOVD_MX,        // r1 = base (or 255), r2 = src_xmm, aux = mem_aux (bit16=0), imm = disp32 (4-byte store)
    IR_VPMOVZXBD_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (8x u8 -> 8x i32 / 4x for 128b)
    IR_VPMOVSXBD_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (8x i8 -> 8x i32 / 4x for 128b)
    IR_VPMOVZXWD_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (8x u16 -> 8x i32 / 4x for 128b)
    IR_VPMOVSXWD_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (8x i16 -> 8x i32 / 4x for 128b)
    IR_VPMOVZXBW_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (16x u8 -> 16x u16 / 8x for 128b)
    IR_VPMOVSXBW_YM,    // r1 = dst_vreg, r2 = base (or 255), aux = mem_aux, imm = disp32 (16x i8 -> 16x i16 / 8x for 128b)
    IR_VPACKUSDW,       // r1 = dst, r2 = src1, aux = (src2&15)|(is_128<<8)
    IR_VPACKSSDW,       // r1 = dst, r2 = src1, aux = (src2&15)|(is_128<<8)
    IR_VPACKUSWB,       // r1 = dst, r2 = src1, aux = (src2&15)|(is_128<<8)
    IR_VPMAXSD, IR_VPMINSD, IR_VPMAXUD, IR_VPMINUD,
    IR_VPABSD,          // r1 = dst_vreg, r2 = src_vreg, aux = is_128<<8
    IR_VPSUBB, IR_VPSUBW, IR_VPSUBUSW, IR_VPANDN, IR_VPMADDWD,
    IR_VPBROADCASTB_YR, // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VPBROADCASTW_YR, // r1 = dst_vreg, r2 = src_xmm, aux = is_128<<8
    IR_VPSHUFB,         // r1 = dst, r2 = src1, aux = (src2&15)|(is_128<<8)
    IR_VPSHUFD_I,       // r1 = dst_vreg, r2 = src_vreg, aux = is_128<<8, imm = imm8
    IR_VPERMQ_I,        // r1 = dst_ymm, r2 = src_ymm, imm = imm8
    IR_VADDSD,          // r1 = dst_xmm, r2 = src1_xmm, aux = src2_xmm (VEX scalar fp64)
    IR_VMULSD,          // r1 = dst_xmm, r2 = src1_xmm, aux = src2_xmm (VEX scalar fp64)
    // In-.text PIC-safe O(1) Jump-Table ISA (zero ELF relocations!)
    IR_JTABLE_JMP,      // r1 = base_reg (<16), r2 = idx_reg (<16, !=RSP, !=r1), aux = num_entries (>=1), imm = table_ir_idx
    IR_JTABLE_TARGET    // aux = table_ir_idx, imm = target_ir_idx (emits int32_t rel = tgt_byte - table_byte)
};

struct alignas(16) IrOp {
    uint8_t  op;
    uint8_t  r1;      // dst / base / cc / tkind
    uint8_t  r2;      // src / aux
    uint8_t  flags;   // bit 0 = is_branch_target
    uint32_t aux;     // addend or secondary field
    uint64_t imm;     // imm64, disp32, target IR idx, or sym_id
};
static_assert(sizeof(IrOp) == 16, "IrOp must remain exactly 16 bytes");

struct IrFuncMeta {
    uint32_t ir_off;
    uint32_t ir_len;
    uint8_t  used_callee_mask; // bit 0=RBX, 1=R12, 2=R13, 3=R14, 4=R15
    int32_t  callee_save_base; // negative rbp offset where callee-saved regs are stored
};
