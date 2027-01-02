#include "backend/ir/ir_passes.hpp"
#include "core/dev_utils.cuh"
#include "backend/shared/x86_enc_dev.cuh"
#include <mutex>

namespace {

// Kernel D3: 32-Lane Warp-Cooperative x86-64 Machine Code Lowering
__device__ __forceinline__ void emit_one_ir_op(const IrOp& o, const IrFuncMeta& fm, X64Asm& a) {
    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_INLINE_ASM:
        case IR_CLABEL: break;
        case IR_RAW_BYTES:
            for (uint8_t k = 0; k < o.r1; k++) a.emit8((uint8_t)(o.imm >> (k * 8)));
            break;
        case IR_UD2: a.ud2(); break;
        case IR_RET: a.ret(); break;
        case IR_LEAVE:
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 5; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mov_rm64(CALLEE_REGS[r], RBP, fm.callee_save_base - slot * 8);
                        slot++;
                    }
                }
            }
            if (o.aux > 16u) {
                a.mov_rm64(RSP, RBP, 0);
                a.pop(RBP);
            } else {
                a.leave();
            }
            break;
        case IR_PROLOGUE_SUB_RSP:
            if (o.aux > 16u) {
                a.mov_rr64(R11, RBP);
                a.sub_ri64(RSP, 8);
                a.and_ri64(RSP, -(int32_t)o.aux);
                a.mov_mr64(RSP, 0, R11);
                a.mov_rr64(RBP, RSP);
            } else if (o.r2 != 0u) {
                a.mov_rr64(R11, RBP);
            }
            if (o.imm != 0) {
                a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); a.emit32((uint32_t)o.imm);
            }
            if (fm.used_callee_mask) {
                int slot = 0;
                for (int r = 0; r < 5; r++) {
                    if (fm.used_callee_mask & (1u << r)) {
                        a.mov_mr64(RBP, fm.callee_save_base - slot * 8, CALLEE_REGS[r]);
                        slot++;
                    }
                }
            }
            break;
        case IR_PUSH: a.push(o.r1); break;
        case IR_POP:  a.pop(o.r1); break;
        case IR_MOV_RR64: a.mov_rr64(o.r1, o.r2); break;
        case IR_MOV_RR32: a.mov_rr32(o.r1, o.r2); break;
        case IR_MOV_RI64: a.mov_ri64(o.r1, o.imm); break;
        case IR_MOV_RI32: a.mov_ri32(o.r1, (uint32_t)o.imm); break;
        case IR_MOV_RM64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOV_RM32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_rm32(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOVSXD_RM:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsxd_rm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOVSX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOVZX_RM8:  { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm8(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOVSX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movsx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOVZX_RM16: { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.movzx_rm16(o.r1, o.r2, (int32_t)(int64_t)o.imm); break; }
        case IR_MOV_MR64:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr64(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
        case IR_MOV_MR32:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr32(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
        case IR_MOV_MR16:   { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr16(o.r1, (int32_t)(int64_t)o.imm, o.r2); break; }
        case IR_MOV_MR8:    { uint8_t sg = (o.flags >> 4) & 3u; if (sg) a.set_next_seg(sg); a.mov_mr8(o.r1,  (int32_t)(int64_t)o.imm, o.r2); break; }
        case IR_MOVSX_RR8:  a.movsx_rr8(o.r1, o.r2); break;
        case IR_MOVZX_RR8:  a.movzx_rr8(o.r1, o.r2); break;
        case IR_MOVSX_RR16: a.movsx_rr16(o.r1, o.r2); break;
        case IR_MOVZX_RR16: a.movzx_rr16(o.r1, o.r2); break;
        case IR_MOVSXD_RR:  a.movsxd_rr(o.r1, o.r2); break;
        case IR_LEA:
            if (o.r2 == 255u) {
                // RIP-relative label address (`&&label` computed goto): 7-byte `lea dst, [rip + disp32]`
                a.rex(true, o.r1, 0, 0); a.emit8(0x8D); a.modrm(0, o.r1, 5); a.emit32(0);
            } else {
                a.lea(o.r1, o.r2, (int32_t)(int64_t)o.imm);
            }
            break;
        case IR_LEA_RIP_RELOC: a.lea_rip_reloc(o.r1, (uint32_t)o.imm, (int32_t)o.aux, o.r2); break;
        case IR_MOV_RIP_GOT:   a.mov_rip_got(o.r1, (uint32_t)o.imm); break;
        case IR_MOV_SYM_32S:   a.mov_sym_32s(o.r1, (uint32_t)o.imm); break;
        case IR_ADD_RR64: a.add_rr64(o.r1, o.r2); break;
        case IR_SUB_RR64: a.sub_rr64(o.r1, o.r2); break;
        case IR_AND_RR64: a.and_rr64(o.r1, o.r2); break;
        case IR_OR_RR64:  a.or_rr64(o.r1, o.r2); break;
        case IR_XOR_RR64: a.xor_rr64(o.r1, o.r2); break;
        case IR_CMP_RR64: a.cmp_rr64(o.r1, o.r2); break;
        case IR_TEST_RR64: a.test_rr64(o.r1, o.r2); break;
        case IR_ADD_RR32: a.add_rr32(o.r1, o.r2); break;
        case IR_SUB_RR32: a.sub_rr32(o.r1, o.r2); break;
        case IR_AND_RR32: a.and_rr32(o.r1, o.r2); break;
        case IR_OR_RR32:  a.or_rr32(o.r1, o.r2); break;
        case IR_XOR_RR32: a.xor_rr32(o.r1, o.r2); break;
        case IR_CMP_RR32: a.cmp_rr32(o.r1, o.r2); break;
        case IR_TEST_RR32: a.test_rr32(o.r1, o.r2); break;
        case IR_ADD_RI64: a.add_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_OR_RI64:  a.or_ri64(o.r1,  (int32_t)(int64_t)o.imm); break;
        case IR_AND_RI64: a.and_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_SUB_RI64: a.sub_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_XOR_RI64: a.xor_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_CMP_RI64: a.cmp_ri64(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_ADD_RI32: a.add_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_OR_RI32:  a.or_ri32(o.r1,  (int32_t)(int64_t)o.imm); break;
        case IR_AND_RI32: a.and_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_SUB_RI32: a.sub_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_XOR_RI32: a.xor_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_CMP_RI32: a.cmp_ri32(o.r1, (int32_t)(int64_t)o.imm); break;
        case IR_IMUL_RR64: a.imul_rr64(o.r1, o.r2); break;
        case IR_IMUL_RR32: a.imul_rr32(o.r1, o.r2); break;
        case IR_IMUL_RRI64: a.imul_rri64(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
        case IR_CQO: a.cqo(); break;
        case IR_CDQ: a.cdq(); break;
        case IR_IDIV64: a.idiv64(o.r1); break;
        case IR_DIV64:  a.div64(o.r1); break;
        case IR_MUL64:  a.mul64(o.r1); break;
        case IR_IDIV32: a.idiv32(o.r1); break;
        case IR_DIV32:  a.div32(o.r1); break;
        case IR_NEG64:  a.neg64(o.r1); break;
        case IR_NOT64:  a.not64(o.r1); break;
        case IR_NEG32:  a.neg32(o.r1); break;
        case IR_NOT32:  a.not32(o.r1); break;
        case IR_SHL_CL64: a.shl_cl64(o.r1); break;
        case IR_SHR_CL64: a.shr_cl64(o.r1); break;
        case IR_SAR_CL64: a.sar_cl64(o.r1); break;
        case IR_SHL_CL32: a.shl_cl32(o.r1); break;
        case IR_SHR_CL32: a.shr_cl32(o.r1); break;
        case IR_SAR_CL32: a.sar_cl32(o.r1); break;
        case IR_SHL_I64:  a.shl_i64(o.r1, o.r2); break;
        case IR_SHR_I64:  a.shr_i64(o.r1, o.r2); break;
        case IR_SAR_I64:  a.sar_i64(o.r1, o.r2); break;
        case IR_SETCC:    a.setcc(o.r1, o.r2); break;
        case IR_JMP:      a.jmp_rel32(0); break;
        case IR_JCC:      a.jcc_rel32(o.r1, 0); break;
        case IR_CALL_SYM: a.call_sym((uint32_t)o.imm); break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                // Indirect jump (`goto *expr;` computed goto): `jmp *%r64`
                if (o.r1 >= 8) a.emit8(0x41);
                a.emit8(0xFF);
                a.modrm(3, 4, o.r1);
            } else {
                a.call_r64(o.r1);
            }
            break;
        case IR_REP_MOVSB: a.rep_movsb(); break;
        case IR_REP_STOSB: a.rep_stosb(); break;
        case IR_BSWAP32:  a.bswap32(o.r1); break;
        case IR_BSWAP64:  a.bswap64(o.r1); break;
        case IR_BSR32:    a.bsr32(o.r1, o.r2); break;
        case IR_BSR64:    a.bsr64(o.r1, o.r2); break;
        case IR_BSF32:    a.bsf32(o.r1, o.r2); break;
        case IR_BSF64:    a.bsf64(o.r1, o.r2); break;
        case IR_POPCNT32: a.popcnt32(o.r1, o.r2); break;
        case IR_POPCNT64: a.popcnt64(o.r1, o.r2); break;
        case IR_MOVSD_RR: a.movsd_rr(o.r1, o.r2); break;
        case IR_MOVSS_RR: a.movss_rr(o.r1, o.r2); break;
        case IR_MOVSD_XM: a.movsd_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
        case IR_MOVSD_MX: a.movsd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
        case IR_MOVSS_XM: a.movss_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
        case IR_MOVSS_MX: a.movss_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2); break;
        case IR_MOVQ_XR:  a.movq_xr(o.r1, o.r2); break;
        case IR_MOVQ_RX:  a.movq_rx(o.r1, o.r2); break;
        case IR_MOVD_XR:  a.movd_xr(o.r1, o.r2); break;
        case IR_MOVD_RX:  a.movd_rx(o.r1, o.r2); break;
        case IR_ADDSD:    a.addsd(o.r1, o.r2); break;
        case IR_SUBSD:    a.subsd(o.r1, o.r2); break;
        case IR_MULSD:    a.mulsd(o.r1, o.r2); break;
        case IR_DIVSD:    a.divsd(o.r1, o.r2); break;
        case IR_ADDSS:    a.addss(o.r1, o.r2); break;
        case IR_SUBSS:    a.subss(o.r1, o.r2); break;
        case IR_MULSS:    a.mulss(o.r1, o.r2); break;
        case IR_DIVSS:    a.divss(o.r1, o.r2); break;
        case IR_UCOMISD:  a.ucomisd(o.r1, o.r2); break;
        case IR_UCOMISS:  a.ucomiss(o.r1, o.r2); break;
        case IR_PXOR_XX:  a.pxor_xx(o.r1, o.r2); break;
        case IR_CVTSS2SD: a.cvtss2sd(o.r1, o.r2); break;
        case IR_CVTSD2SS: a.cvtsd2ss(o.r1, o.r2); break;
        case IR_CVTSI2SD64: a.cvtsi2sd64(o.r1, o.r2); break;
        case IR_CVTSI2SS64: a.cvtsi2ss64(o.r1, o.r2); break;
        case IR_CVTTSD2SI64: a.cvttsd2si64(o.r1, o.r2); break;
        case IR_CVTTSS2SI64: a.cvttss2si64(o.r1, o.r2); break;
        // C11 Hardware Atomics & x86-64 Thread-Local Storage
        case IR_MFENCE:
            a.mfence();
            break;
        case IR_XCHG_MR:
            a.xchg_mr((uint8_t)o.aux, o.r2, (int32_t)(int64_t)o.imm, o.r1);
            break;
        case IR_LOCK_XADD_MR:
            a.lock_xadd_mr((uint8_t)o.aux, o.r2, (int32_t)(int64_t)o.imm, o.r1);
            break;
        case IR_LOCK_CMPXCHG_MR:
            a.lock_cmpxchg_mr((uint8_t)o.aux, o.r2, (int32_t)(int64_t)o.imm, o.r1);
            break;
        case IR_LEA_TLS: {
            if (o.r2 == 0u) {
                // Local-Exec TLS: mov %fs:0x0, %rax; add $tpoff32, %rax
                static const uint8_t mov_fs0_rax[9] = {
                    0x64, 0x48, 0x8B, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00
                };
                a.raw_bytes(mov_fs0_rax, 9);
                a.emit8(0x48);
                a.emit8(0x05);
                a.add_reloc(a.pos, (uint32_t)o.imm, (int32_t)o.aux, R_X86_64_TPOFF32, REL_SYM);
                a.emit32(0);
                if (o.r1 != RAX) a.mov_rr64(o.r1, RAX);
            } else {
                // Initial-Exec TLS: mov sym@GOTTPOFF(%rip), %rax; add %fs:0x0, %rax
                // Exact 48 8B 05 opcode + R_X86_64_GOTTPOFF (addend -4) required for GNU ld TLS relaxation!
                a.emit8(0x48);
                a.emit8(0x8B);
                a.emit8(0x05);
                a.add_reloc(a.pos, (uint32_t)o.imm, -4, R_X86_64_GOTTPOFF, REL_SYM);
                a.emit32(0);
                static const uint8_t add_fs0_rax[9] = {
                    0x64, 0x48, 0x03, 0x04, 0x25, 0x00, 0x00, 0x00, 0x00
                };
                a.raw_bytes(add_fs0_rax, 9);
                if ((int32_t)o.aux != 0) a.add_ri64(RAX, (int32_t)o.aux);
                if (o.r1 != RAX) a.mov_rr64(o.r1, RAX);
            }
            break;
        }
        // Extended -O2/-O3 x86-64 ISA
        case IR_IMUL64:     a.imul64(o.r1); break;
        case IR_IMUL_RRI32: a.imul_rri32(o.r1, o.r2, (int32_t)(int64_t)o.imm); break;
        case IR_SHL_I32:    a.shl_i32(o.r1, o.r2); break;
        case IR_SHR_I32:    a.shr_i32(o.r1, o.r2); break;
        case IR_SAR_I32:    a.sar_i32(o.r1, o.r2); break;
        case IR_ROL_I64:    a.rol_i64(o.r1, o.r2); break;
        case IR_ROR_I64:    a.ror_i64(o.r1, o.r2); break;
        case IR_ROL_I32:    a.rol_i32(o.r1, o.r2); break;
        case IR_ROR_I32:    a.ror_i32(o.r1, o.r2); break;
        case IR_ROL_CL64:   a.rol_cl64(o.r1); break;
        case IR_ROR_CL64:   a.ror_cl64(o.r1); break;
        case IR_ROL_CL32:   a.rol_cl32(o.r1); break;
        case IR_ROR_CL32:   a.ror_cl32(o.r1); break;
        case IR_CMOVCC64:   a.cmovcc64((uint8_t)o.aux, o.r1, o.r2); break;
        case IR_CMOVCC32:   a.cmovcc32((uint8_t)o.aux, o.r1, o.r2); break;
        case IR_LEA_SIB:
            a.lea_sib(o.r1, o.r2, (uint8_t)(o.aux & 0xFFu), (uint8_t)((o.aux >> 8) & 0xFFu), (int32_t)(int64_t)o.imm);
            break;
        // 256-bit AVX2 + FMA3 + VEX Scalar ISA
        case IR_VZEROUPPER:     a.vzeroupper(); break;
        case IR_VMOVUPD_YM:     a.vmovupd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VMOVUPD_MY:     a.vmovupd_my(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VMOVUPS_YM:     a.vmovups_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VMOVUPS_MY:     a.vmovups_my(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VMOVDQU_YM:     a.vmovdqu_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VMOVDQU_MY:     a.vmovdqu_my(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VMOVSD_XM:      a.vmovsd_xm(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VMOVSD_MX:      a.vmovsd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VMOVAPD_RR:     a.vmovapd_rr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VBROADCASTSD_YR:a.vbroadcastsd_yr(o.r1, o.r2); break;
        case IR_VBROADCASTSD_YM:a.vbroadcastsd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VBROADCASTSS_YR:a.vbroadcastss_yr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VBROADCASTSS_YM:a.vbroadcastss_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPBROADCASTD_YR:a.vpbroadcastd_yr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VPBROADCASTD_YM:a.vpbroadcastd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPBROADCASTQ_YR:a.vpbroadcastq_yr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VPBROADCASTQ_YM:a.vpbroadcastq_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VADDPD:         a.vaddpd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VSUBPD:         a.vsubpd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VMULPD:         a.vmulpd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VDIVPD:         a.vdivpd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VADDPS:         a.vaddps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VSUBPS:         a.vsubps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VMULPS:         a.vmulps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VDIVPS:         a.vdivps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VSQRTPD:        a.vsqrtpd(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VSQRTPS:        a.vsqrtps(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VFMADD231PD:    a.vfmadd231pd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFMADD213PD:    a.vfmadd213pd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFMSUB231PD:    a.vfmsub231pd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFNMADD231PD:   a.vfnmadd231pd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFMADD231PS:    a.vfmadd231ps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFMADD213PS:    a.vfmadd213ps(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VFMADD231SD:    a.vfmadd231sd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu)); break;
        case IR_VFMADD231SS:    a.vfmadd231ss(o.r1, o.r2, (uint8_t)(o.aux & 0xFu)); break;
        case IR_VPADDD:         a.vpaddd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSUBD:         a.vpsubd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMULLD:        a.vpmulld(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPADDQ:         a.vpaddq(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSUBQ:         a.vpsubq(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMULUDQ:       a.vpmuludq(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPADDB:         a.vpaddb(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPADDW:         a.vpaddw(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPAND:          a.vpand(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPOR:           a.vpor(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPXOR:          a.vpxor(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSLLD_I:       a.vpslld_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPSRLD_I:       a.vpsrld_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPSRAD_I:       a.vpsrad_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPSLLQ_I:       a.vpsllq_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPSRLQ_I:       a.vpsrlq_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPSRLDQ_I:      a.vpsrldq_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VEXTRACTF128:   a.vextractf128(o.r1, o.r2, (uint8_t)o.imm); break;
        case IR_VEXTRACTI128:   a.vextracti128(o.r1, o.r2, (uint8_t)o.imm); break;
        case IR_VHADDPD:        a.vhaddpd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPHADDD:        a.vphaddd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPERMPD_I:      a.vpermpd_i(o.r1, o.r2, (uint8_t)o.imm); break;
        case IR_VPUNPCKLQDQ:    a.vpunpcklqdq(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPUNPCKHQDQ:    a.vpunpckhqdq(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VCVTDQ2PD:      a.vcvtdq2pd(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VCVTTPD2DQ:     a.vcvttpd2dq(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        // Post-RA AVX2 Widening / Clamping / Packing / Byte-Word / Pure-VEX Scalar
        case IR_VMOVD_XR:       a.vmovd_xr(o.r1, o.r2); break;
        case IR_VMOVQ_XR:       a.vmovq_xr(o.r1, o.r2); break;
        case IR_VMOVD_RX:       a.vmovd_rx(o.r1, o.r2); break;
        case IR_VMOVQ_RX:       a.vmovq_rx(o.r1, o.r2); break;
        case IR_VMOVQ_MX:       a.vmovq_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VMOVD_MX:       a.vmovd_mx(o.r1, (int32_t)(int64_t)o.imm, o.r2, o.aux); break;
        case IR_VPMOVZXBD_YM:   a.vpmovzxbd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPMOVSXBD_YM:   a.vpmovsxbd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPMOVZXWD_YM:   a.vpmovzxwd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPMOVSXWD_YM:   a.vpmovsxwd_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPMOVZXBW_YM:   a.vpmovzxbw_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPMOVSXBW_YM:   a.vpmovsxbw_ym(o.r1, o.r2, (int32_t)(int64_t)o.imm, o.aux); break;
        case IR_VPACKUSDW:      a.vpackusdw(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPACKSSDW:      a.vpackssdw(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPACKUSWB:      a.vpackuswb(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMAXSD:        a.vpmaxsd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMINSD:        a.vpminsd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMAXUD:        a.vpmaxud(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMINUD:        a.vpminud(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPABSD:         a.vpabsd(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VPSUBB:         a.vpsubb(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSUBW:         a.vpsubw(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSUBUSW:       a.vpsubusw(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPANDN:         a.vpandn(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPMADDWD:       a.vpmaddwd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPBROADCASTB_YR:a.vpbroadcastb_yr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VPBROADCASTW_YR:a.vpbroadcastw_yr(o.r1, o.r2, (o.aux & 0x100u) == 0u); break;
        case IR_VPSHUFB:        a.vpshufb(o.r1, o.r2, (uint8_t)(o.aux & 0xFu), (o.aux & 0x100u) == 0u); break;
        case IR_VPSHUFD_I:      a.vpshufd_i(o.r1, o.r2, (uint8_t)o.imm, (o.aux & 0x100u) == 0u); break;
        case IR_VPERMQ_I:       a.vpermq_i(o.r1, o.r2, (uint8_t)o.imm); break;
        case IR_VADDSD:         a.vaddsd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu)); break;
        case IR_VMULSD:         a.vmulsd(o.r1, o.r2, (uint8_t)(o.aux & 0xFu)); break;
        // In-.text PIC-safe Jump-Table ISA
        case IR_JTABLE_JMP:     a.jtable_jmp(o.r1, o.r2); break;
        case IR_JTABLE_TARGET:  a.emit32(0u); break;
    }
}

__device__ __forceinline__ bool ir_op_needs_patch(const IrOp& o) {
    uint8_t op = o.op;
    return op == IR_JMP || op == IR_JCC || (op == IR_LEA && o.r2 == 255u) ||
           op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET;
}

__device__ inline void lower_x86_warp(
    uint32_t jid,
    uint32_t lane,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    bool record_ir_to_byte)
{
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 512u) return; // FJ_ICF_DUP: receives code/reloc from canonical in k_icf_scatter_code
    if (((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) || (fj.func_flags & 64u)) {
        if (lane == 0u) { fj.code_len = 0; fj.reloc_count = 0; }
        return;
    }
    const IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    const IrOp* ops = d_ir_arena + fm.ir_off;

    // Exact balanced 32-lane partition (eliminates tail lane skew for non-multiples of 32)
    uint32_t* ir_pos = d_ir_to_byte + fm.ir_off;
    uint32_t q = n >> 5;
    uint32_t r = n & 31u;
    uint32_t c_s = lane * q + ((lane < r) ? lane : r);
    uint32_t c_e = c_s + q + ((lane < r) ? 1u : 0u);

    // Pass 1A: Zero-write exact sizing per chunk + branch detection
    X64Asm sizer{nullptr, 0, 0, nullptr, 0, 0, false};
    uint32_t my_br = 0u;
    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        emit_one_ir_op(o, fm, sizer);
        if (ir_op_needs_patch(o)) my_br = 1u;
    }
    uint32_t my_cb = sizer.pos;
    uint32_t my_rc = sizer.num_relocs;
    bool has_br = (__any_sync(0xFFFFFFFFu, my_br != 0u) != 0);

    uint32_t inc_cb = my_cb, inc_rc = my_rc;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t ncb = __shfl_up_sync(0xFFFFFFFFu, inc_cb, off);
        uint32_t nrc = __shfl_up_sync(0xFFFFFFFFu, inc_rc, off);
        if (lane >= (uint32_t)off) { inc_cb += ncb; inc_rc += nrc; }
    }
    uint32_t my_code_off = inc_cb - my_cb;
    uint32_t my_rel_off  = inc_rc - my_rc;
    uint32_t tot_code    = __shfl_sync(0xFFFFFFFFu, inc_cb, 31);
    uint32_t tot_rel     = __shfl_sync(0xFFFFFFFFu, inc_rc, 31);

    uint32_t code_off = 0u, rel_off = 0u;
    if (lane == 0u) {
        code_off = atomicAdd(d_code_bump, (tot_code + 15u) & ~15u);
        if (tot_rel > 0u) rel_off = atomicAdd(d_reloc_bump, tot_rel);
    }
    code_off = __shfl_sync(0xFFFFFFFFu, code_off, 0);
    rel_off  = __shfl_sync(0xFFFFFFFFu, rel_off, 0);
    if (code_off + tot_code > code_arena_cap || rel_off + tot_rel > reloc_arena_cap) {
        if (lane == 0u) fj.error_code = -99;
        return;
    }

    // Pass 1B: Parallel emit into exact disjoint slices (skip d_ir_to_byte writes when branch-free!)
    X64Asm a{d_code_arena + code_off, my_code_off, tot_code, d_reloc_arena + rel_off, my_rel_off, tot_rel, false};
    if (has_br) {
        for (uint32_t i = c_s; i < c_e; i++) {
            ir_pos[i] = a.pos;
            emit_one_ir_op(ops[i], fm, a);
        }
        __syncwarp();

        // Pass 2: Parallel JMP / JCC / RIP-relative label-LEA / jump-table patching
        X64Asm pa{d_code_arena + code_off, tot_code, tot_code, nullptr, 0, 0, false};
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t tgt_ir = (uint32_t)ops[i].imm;
                uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
                uint32_t disp_at = ir_pos[i] + ((op == IR_JMP) ? 1u : 2u);
                pa.patch_branch(disp_at, tgt_byte);
            } else if (op == IR_LEA && ops[i].r2 == 255u) {
                uint32_t tgt_ir = (uint32_t)ops[i].imm;
                uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
                uint32_t disp_at = ir_pos[i] + 3u;
                pa.patch_branch(disp_at, tgt_byte);
            } else if (op == IR_JTABLE_JMP) {
                uint32_t tbl_ir = (uint32_t)ops[i].imm;
                uint32_t tbl_byte = (tbl_ir < n) ? ir_pos[tbl_ir] : tot_code;
                uint32_t disp_at = ir_pos[i] + 3u;
                pa.patch_branch(disp_at, tbl_byte);
            } else if (op == IR_JTABLE_TARGET) {
                uint32_t tgt_ir = (uint32_t)ops[i].imm;
                uint32_t tbl_ir = ops[i].aux;
                uint32_t tgt_byte = (tgt_ir < n) ? ir_pos[tgt_ir] : tot_code;
                uint32_t tbl_byte = (tbl_ir < n) ? ir_pos[tbl_ir] : tot_code;
                pa.patch32(ir_pos[i], (uint32_t)((int32_t)tgt_byte - (int32_t)tbl_byte));
            }
        }
        __syncwarp();
    } else if (record_ir_to_byte) {
        for (uint32_t i = c_s; i < c_e; i++) {
            ir_pos[i] = a.pos;
            emit_one_ir_op(ops[i], fm, a);
        }
        __syncwarp();
    } else {
        for (uint32_t i = c_s; i < c_e; i++) {
            emit_one_ir_op(ops[i], fm, a);
        }
        __syncwarp();
    }

    if (lane == 0u) {
        fj.code_off    = code_off;
        fj.code_len    = tot_code;
        fj.reloc_off   = rel_off;
        fj.reloc_count = tot_rel;
        fj.error_code  = 0;
    }
}

__global__ void k_arch_d_lower_x86(
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_to_byte,
    uint8_t* __restrict__ d_code_arena,
    uint32_t* __restrict__ d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* __restrict__ d_reloc_arena,
    uint32_t* __restrict__ d_reloc_bump,
    uint32_t reloc_arena_cap,
    bool record_ir_to_byte)
{
    uint32_t lane = threadIdx.x & 31u;
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        lower_x86_warp(jid, lane, d_jobs, d_ir_arena, d_meta, d_ir_to_byte,
                       d_code_arena, d_code_bump, code_arena_cap,
                       d_reloc_arena, d_reloc_bump, reloc_arena_cap,
                       record_ir_to_byte);
        __syncwarp();
    }
}

__global__ void k_compact_func_line_samples(
    uint32_t num_jobs,
    const FuncJob* __restrict__ d_jobs,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_ir_loc,
    const uint32_t* __restrict__ d_ir_to_byte,
    const uint8_t* __restrict__ d_code_arena,
    DbgFuncMetaGPU* __restrict__ d_dbg_func_meta,
    GpuLineSample* __restrict__ d_line_samples,
    uint32_t* __restrict__ d_line_bump,
    uint32_t line_cap)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;

    const FuncJob& fj = d_jobs[jid];
    const IrFuncMeta& fm = d_meta[jid];
    DbgFuncMetaGPU& dm = d_dbg_func_meta[jid];
    dm.line_start    = 0u;
    dm.line_count    = 0u;
    dm.has_frame_ptr = 0u;

    if ((fj.func_flags & (16u | 64u)) != 0u || fj.code_len == 0u || fm.ir_len == 0u) return;

    const uint8_t* code = d_code_arena + fj.code_off;
    dm.has_frame_ptr = (fj.code_len >= 4u &&
                        code[0] == 0x55u && code[1] == 0x48u &&
                        code[2] == 0x89u && code[3] == 0xE5u) ? 1u : 0u;

    const uint32_t* loc = d_ir_loc + fm.ir_off;
    const uint32_t* i2b = d_ir_to_byte + fm.ir_off;
    uint32_t n = fm.ir_len;

    // Pass 1: count deduplicated line samples
    uint32_t cnt = 0u;
    uint32_t prev_base = 0u;
    uint32_t pend_pe = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t lv = loc[i];
        if (lv & DBG_LOC_PROLOGUE_END) pend_pe = DBG_LOC_PROLOGUE_END;
        uint32_t b0 = i2b[i];
        uint32_t b1 = (i + 1u < n) ? i2b[i + 1u] : fj.code_len;
        if (b0 >= b1 || b0 >= fj.code_len) continue;
        uint32_t base_loc = lv & ~DBG_LOC_PROLOGUE_END;
        if (base_loc == 0u) continue;
        if (base_loc != prev_base || pend_pe != 0u) {
            cnt++;
            prev_base = base_loc;
            pend_pe = 0u;
        }
    }
    if (cnt == 0u) return;

    uint32_t ls_off = atomicAdd(d_line_bump, cnt);
    if (ls_off > line_cap || cnt > line_cap - ls_off) return;

    // Pass 2: emit compacted line samples
    uint32_t w = 0u;
    prev_base = 0u;
    pend_pe = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t lv = loc[i];
        if (lv & DBG_LOC_PROLOGUE_END) pend_pe = DBG_LOC_PROLOGUE_END;
        uint32_t b0 = i2b[i];
        uint32_t b1 = (i + 1u < n) ? i2b[i + 1u] : fj.code_len;
        if (b0 >= b1 || b0 >= fj.code_len) continue;
        uint32_t base_loc = lv & ~DBG_LOC_PROLOGUE_END;
        if (base_loc == 0u) continue;
        if (base_loc != prev_base || pend_pe != 0u) {
            d_line_samples[ls_off + w] = GpuLineSample{b0, base_loc | pend_pe};
            w++;
            prev_base = base_loc;
            pend_pe = 0u;
        }
    }
    dm.line_start = ls_off;
    dm.line_count = w;
}

} // namespace

namespace arch_d {

void launch_lower_x86(
    uint32_t warp_blocks,
    FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* d_next_job,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t* d_ir_to_byte,
    uint8_t* d_code_arena,
    uint32_t* d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* d_reloc_arena,
    uint32_t* d_reloc_bump,
    uint32_t reloc_arena_cap,
    bool record_ir_to_byte)
{
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        gpu_prefer_max_l1(k_arch_d_lower_x86);
    });
    k_arch_d_lower_x86<<<warp_blocks, 128>>>(
        d_jobs, d_sorted_job_idx, num_jobs, d_next_job, d_ir_arena, d_meta, d_ir_to_byte,
        d_code_arena, d_code_bump, code_arena_cap,
        d_reloc_arena, d_reloc_bump, reloc_arena_cap, record_ir_to_byte);
}

void launch_compact_func_line_samples(
    uint32_t num_jobs,
    const FuncJob* d_jobs,
    const IrFuncMeta* d_meta,
    const uint32_t* d_ir_loc,
    const uint32_t* d_ir_to_byte,
    const uint8_t* d_code_arena,
    DbgFuncMetaGPU* d_dbg_func_meta,
    GpuLineSample* d_line_samples,
    uint32_t* d_line_bump,
    uint32_t line_cap)
{
    if (num_jobs == 0u) return;
    uint32_t blocks = (num_jobs + 127u) / 128u;
    k_compact_func_line_samples<<<blocks, 128>>>(
        num_jobs, d_jobs, d_meta, d_ir_loc, d_ir_to_byte, d_code_arena,
        d_dbg_func_meta, d_line_samples, d_line_bump, line_cap);
}

} // namespace arch_d
