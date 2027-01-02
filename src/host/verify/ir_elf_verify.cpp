#include "host/verify/ir_elf_verify.hpp"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstring>

const char* ir_opcode_name(uint8_t op) {
    switch (op) {
        case IR_NOP:               return "IR_NOP";
        case IR_UD2:               return "IR_UD2";
        case IR_RET:               return "IR_RET";
        case IR_LEAVE:             return "IR_LEAVE";
        case IR_PUSH:              return "IR_PUSH";
        case IR_POP:               return "IR_POP";
        case IR_MOV_RR64:          return "IR_MOV_RR64";
        case IR_MOV_RR32:          return "IR_MOV_RR32";
        case IR_MOV_RI64:          return "IR_MOV_RI64";
        case IR_MOV_RI32:          return "IR_MOV_RI32";
        case IR_MOV_RM64:          return "IR_MOV_RM64";
        case IR_MOV_RM32:          return "IR_MOV_RM32";
        case IR_MOVSXD_RM:         return "IR_MOVSXD_RM";
        case IR_MOVSX_RM8:         return "IR_MOVSX_RM8";
        case IR_MOVZX_RM8:         return "IR_MOVZX_RM8";
        case IR_MOVSX_RM16:        return "IR_MOVSX_RM16";
        case IR_MOVZX_RM16:        return "IR_MOVZX_RM16";
        case IR_MOV_MR64:          return "IR_MOV_MR64";
        case IR_MOV_MR32:          return "IR_MOV_MR32";
        case IR_MOV_MR16:          return "IR_MOV_MR16";
        case IR_MOV_MR8:           return "IR_MOV_MR8";
        case IR_MOVSX_RR8:         return "IR_MOVSX_RR8";
        case IR_MOVZX_RR8:         return "IR_MOVZX_RR8";
        case IR_MOVSX_RR16:        return "IR_MOVSX_RR16";
        case IR_MOVZX_RR16:        return "IR_MOVZX_RR16";
        case IR_MOVSXD_RR:         return "IR_MOVSXD_RR";
        case IR_LEA:               return "IR_LEA";
        case IR_LEA_RIP_RELOC:     return "IR_LEA_RIP_RELOC";
        case IR_MOV_RIP_GOT:       return "IR_MOV_RIP_GOT";
        case IR_MOV_SYM_32S:       return "IR_MOV_SYM_32S";
        case IR_ADD_RR64:          return "IR_ADD_RR64";
        case IR_SUB_RR64:          return "IR_SUB_RR64";
        case IR_AND_RR64:          return "IR_AND_RR64";
        case IR_OR_RR64:           return "IR_OR_RR64";
        case IR_XOR_RR64:          return "IR_XOR_RR64";
        case IR_CMP_RR64:          return "IR_CMP_RR64";
        case IR_TEST_RR64:         return "IR_TEST_RR64";
        case IR_ADD_RR32:          return "IR_ADD_RR32";
        case IR_SUB_RR32:          return "IR_SUB_RR32";
        case IR_AND_RR32:          return "IR_AND_RR32";
        case IR_OR_RR32:           return "IR_OR_RR32";
        case IR_XOR_RR32:          return "IR_XOR_RR32";
        case IR_CMP_RR32:          return "IR_CMP_RR32";
        case IR_TEST_RR32:         return "IR_TEST_RR32";
        case IR_ADD_RI64:          return "IR_ADD_RI64";
        case IR_OR_RI64:           return "IR_OR_RI64";
        case IR_AND_RI64:          return "IR_AND_RI64";
        case IR_SUB_RI64:          return "IR_SUB_RI64";
        case IR_XOR_RI64:          return "IR_XOR_RI64";
        case IR_CMP_RI64:          return "IR_CMP_RI64";
        case IR_ADD_RI32:          return "IR_ADD_RI32";
        case IR_OR_RI32:           return "IR_OR_RI32";
        case IR_AND_RI32:          return "IR_AND_RI32";
        case IR_SUB_RI32:          return "IR_SUB_RI32";
        case IR_XOR_RI32:          return "IR_XOR_RI32";
        case IR_CMP_RI32:          return "IR_CMP_RI32";
        case IR_IMUL_RR64:         return "IR_IMUL_RR64";
        case IR_IMUL_RR32:         return "IR_IMUL_RR32";
        case IR_IMUL_RRI64:        return "IR_IMUL_RRI64";
        case IR_CQO:               return "IR_CQO";
        case IR_CDQ:               return "IR_CDQ";
        case IR_IDIV64:            return "IR_IDIV64";
        case IR_DIV64:             return "IR_DIV64";
        case IR_MUL64:             return "IR_MUL64";
        case IR_IDIV32:            return "IR_IDIV32";
        case IR_DIV32:             return "IR_DIV32";
        case IR_NEG64:             return "IR_NEG64";
        case IR_NOT64:             return "IR_NOT64";
        case IR_NEG32:             return "IR_NEG32";
        case IR_NOT32:             return "IR_NOT32";
        case IR_SHL_CL64:          return "IR_SHL_CL64";
        case IR_SHR_CL64:          return "IR_SHR_CL64";
        case IR_SAR_CL64:          return "IR_SAR_CL64";
        case IR_SHL_CL32:          return "IR_SHL_CL32";
        case IR_SHR_CL32:          return "IR_SHR_CL32";
        case IR_SAR_CL32:          return "IR_SAR_CL32";
        case IR_SHL_I64:           return "IR_SHL_I64";
        case IR_SHR_I64:           return "IR_SHR_I64";
        case IR_SAR_I64:           return "IR_SAR_I64";
        case IR_SETCC:             return "IR_SETCC";
        case IR_JMP:               return "IR_JMP";
        case IR_JCC:               return "IR_JCC";
        case IR_CALL_SYM:          return "IR_CALL_SYM";
        case IR_CALL_R64:          return "IR_CALL_R64";
        case IR_REP_MOVSB:         return "IR_REP_MOVSB";
        case IR_REP_STOSB:         return "IR_REP_STOSB";
        case IR_BSWAP32:           return "IR_BSWAP32";
        case IR_BSWAP64:           return "IR_BSWAP64";
        case IR_BSR32:             return "IR_BSR32";
        case IR_BSR64:             return "IR_BSR64";
        case IR_BSF32:             return "IR_BSF32";
        case IR_BSF64:             return "IR_BSF64";
        case IR_POPCNT32:          return "IR_POPCNT32";
        case IR_POPCNT64:          return "IR_POPCNT64";
        case IR_MOVSD_RR:          return "IR_MOVSD_RR";
        case IR_MOVSS_RR:          return "IR_MOVSS_RR";
        case IR_MOVSD_XM:          return "IR_MOVSD_XM";
        case IR_MOVSD_MX:          return "IR_MOVSD_MX";
        case IR_MOVSS_XM:          return "IR_MOVSS_XM";
        case IR_MOVSS_MX:          return "IR_MOVSS_MX";
        case IR_MOVQ_XR:           return "IR_MOVQ_XR";
        case IR_MOVQ_RX:           return "IR_MOVQ_RX";
        case IR_MOVD_XR:           return "IR_MOVD_XR";
        case IR_MOVD_RX:           return "IR_MOVD_RX";
        case IR_ADDSD:             return "IR_ADDSD";
        case IR_SUBSD:             return "IR_SUBSD";
        case IR_MULSD:             return "IR_MULSD";
        case IR_DIVSD:             return "IR_DIVSD";
        case IR_ADDSS:             return "IR_ADDSS";
        case IR_SUBSS:             return "IR_SUBSS";
        case IR_MULSS:             return "IR_MULSS";
        case IR_DIVSS:             return "IR_DIVSS";
        case IR_UCOMISD:           return "IR_UCOMISD";
        case IR_UCOMISS:           return "IR_UCOMISS";
        case IR_PXOR_XX:           return "IR_PXOR_XX";
        case IR_CVTSS2SD:          return "IR_CVTSS2SD";
        case IR_CVTSD2SS:          return "IR_CVTSD2SS";
        case IR_CVTSI2SD64:        return "IR_CVTSI2SD64";
        case IR_CVTSI2SS64:        return "IR_CVTSI2SS64";
        case IR_CVTTSD2SI64:       return "IR_CVTTSD2SI64";
        case IR_CVTTSS2SI64:       return "IR_CVTTSS2SI64";
        case IR_PROLOGUE_SUB_RSP:  return "IR_PROLOGUE_SUB_RSP";
        case IR_ASM_BARRIER:       return "IR_ASM_BARRIER";
        case IR_INLINE_ASM:        return "IR_INLINE_ASM";
        case IR_CLABEL:            return "IR_CLABEL";
        case IR_RAW_BYTES:         return "IR_RAW_BYTES";
        case IR_MFENCE:            return "IR_MFENCE";
        case IR_XCHG_MR:           return "IR_XCHG_MR";
        case IR_LOCK_XADD_MR:      return "IR_LOCK_XADD_MR";
        case IR_LOCK_CMPXCHG_MR:   return "IR_LOCK_CMPXCHG_MR";
        case IR_LEA_TLS:           return "IR_LEA_TLS";
        case IR_IMUL64:            return "IR_IMUL64";
        case IR_IMUL_RRI32:        return "IR_IMUL_RRI32";
        case IR_SHL_I32:           return "IR_SHL_I32";
        case IR_SHR_I32:           return "IR_SHR_I32";
        case IR_SAR_I32:           return "IR_SAR_I32";
        case IR_ROL_I64:           return "IR_ROL_I64";
        case IR_ROR_I64:           return "IR_ROR_I64";
        case IR_ROL_I32:           return "IR_ROL_I32";
        case IR_ROR_I32:           return "IR_ROR_I32";
        case IR_ROL_CL64:          return "IR_ROL_CL64";
        case IR_ROR_CL64:          return "IR_ROR_CL64";
        case IR_ROL_CL32:          return "IR_ROL_CL32";
        case IR_ROR_CL32:          return "IR_ROR_CL32";
        case IR_CMOVCC64:          return "IR_CMOVCC64";
        case IR_CMOVCC32:          return "IR_CMOVCC32";
        case IR_LEA_SIB:           return "IR_LEA_SIB";
        case IR_VZEROUPPER:        return "IR_VZEROUPPER";
        case IR_VMOVUPD_YM:        return "IR_VMOVUPD_YM";
        case IR_VMOVUPD_MY:        return "IR_VMOVUPD_MY";
        case IR_VMOVUPS_YM:        return "IR_VMOVUPS_YM";
        case IR_VMOVUPS_MY:        return "IR_VMOVUPS_MY";
        case IR_VMOVDQU_YM:        return "IR_VMOVDQU_YM";
        case IR_VMOVDQU_MY:        return "IR_VMOVDQU_MY";
        case IR_VMOVSD_XM:         return "IR_VMOVSD_XM";
        case IR_VMOVSD_MX:         return "IR_VMOVSD_MX";
        case IR_VMOVAPD_RR:        return "IR_VMOVAPD_RR";
        case IR_VBROADCASTSD_YR:   return "IR_VBROADCASTSD_YR";
        case IR_VBROADCASTSD_YM:   return "IR_VBROADCASTSD_YM";
        case IR_VBROADCASTSS_YR:   return "IR_VBROADCASTSS_YR";
        case IR_VBROADCASTSS_YM:   return "IR_VBROADCASTSS_YM";
        case IR_VPBROADCASTD_YR:   return "IR_VPBROADCASTD_YR";
        case IR_VPBROADCASTD_YM:   return "IR_VPBROADCASTD_YM";
        case IR_VPBROADCASTQ_YR:   return "IR_VPBROADCASTQ_YR";
        case IR_VPBROADCASTQ_YM:   return "IR_VPBROADCASTQ_YM";
        case IR_VADDPD:            return "IR_VADDPD";
        case IR_VSUBPD:            return "IR_VSUBPD";
        case IR_VMULPD:            return "IR_VMULPD";
        case IR_VDIVPD:            return "IR_VDIVPD";
        case IR_VADDPS:            return "IR_VADDPS";
        case IR_VSUBPS:            return "IR_VSUBPS";
        case IR_VMULPS:            return "IR_VMULPS";
        case IR_VDIVPS:            return "IR_VDIVPS";
        case IR_VSQRTPD:           return "IR_VSQRTPD";
        case IR_VSQRTPS:           return "IR_VSQRTPS";
        case IR_VFMADD231PD:       return "IR_VFMADD231PD";
        case IR_VFMADD213PD:       return "IR_VFMADD213PD";
        case IR_VFMSUB231PD:       return "IR_VFMSUB231PD";
        case IR_VFNMADD231PD:      return "IR_VFNMADD231PD";
        case IR_VFMADD231PS:       return "IR_VFMADD231PS";
        case IR_VFMADD213PS:       return "IR_VFMADD213PS";
        case IR_VFMADD231SD:       return "IR_VFMADD231SD";
        case IR_VFMADD231SS:       return "IR_VFMADD231SS";
        case IR_VPADDD:            return "IR_VPADDD";
        case IR_VPSUBD:            return "IR_VPSUBD";
        case IR_VPMULLD:           return "IR_VPMULLD";
        case IR_VPADDQ:            return "IR_VPADDQ";
        case IR_VPSUBQ:            return "IR_VPSUBQ";
        case IR_VPMULUDQ:          return "IR_VPMULUDQ";
        case IR_VPADDB:            return "IR_VPADDB";
        case IR_VPADDW:            return "IR_VPADDW";
        case IR_VPAND:             return "IR_VPAND";
        case IR_VPOR:              return "IR_VPOR";
        case IR_VPXOR:             return "IR_VPXOR";
        case IR_VPSLLD_I:          return "IR_VPSLLD_I";
        case IR_VPSRLD_I:          return "IR_VPSRLD_I";
        case IR_VPSRAD_I:          return "IR_VPSRAD_I";
        case IR_VPSLLQ_I:          return "IR_VPSLLQ_I";
        case IR_VPSRLQ_I:          return "IR_VPSRLQ_I";
        case IR_VPSRLDQ_I:         return "IR_VPSRLDQ_I";
        case IR_VEXTRACTF128:      return "IR_VEXTRACTF128";
        case IR_VEXTRACTI128:      return "IR_VEXTRACTI128";
        case IR_VHADDPD:           return "IR_VHADDPD";
        case IR_VPHADDD:           return "IR_VPHADDD";
        case IR_VPERMPD_I:         return "IR_VPERMPD_I";
        case IR_VPUNPCKLQDQ:       return "IR_VPUNPCKLQDQ";
        case IR_VPUNPCKHQDQ:       return "IR_VPUNPCKHQDQ";
        case IR_VCVTDQ2PD:         return "IR_VCVTDQ2PD";
        case IR_VCVTTPD2DQ:        return "IR_VCVTTPD2DQ";
        case IR_VMOVD_XR:          return "IR_VMOVD_XR";
        case IR_VMOVQ_XR:          return "IR_VMOVQ_XR";
        case IR_VMOVD_RX:          return "IR_VMOVD_RX";
        case IR_VMOVQ_RX:          return "IR_VMOVQ_RX";
        case IR_VMOVQ_MX:          return "IR_VMOVQ_MX";
        case IR_VMOVD_MX:          return "IR_VMOVD_MX";
        case IR_VPMOVZXBD_YM:      return "IR_VPMOVZXBD_YM";
        case IR_VPMOVSXBD_YM:      return "IR_VPMOVSXBD_YM";
        case IR_VPMOVZXWD_YM:      return "IR_VPMOVZXWD_YM";
        case IR_VPMOVSXWD_YM:      return "IR_VPMOVSXWD_YM";
        case IR_VPMOVZXBW_YM:      return "IR_VPMOVZXBW_YM";
        case IR_VPMOVSXBW_YM:      return "IR_VPMOVSXBW_YM";
        case IR_VPACKUSDW:         return "IR_VPACKUSDW";
        case IR_VPACKSSDW:         return "IR_VPACKSSDW";
        case IR_VPACKUSWB:         return "IR_VPACKUSWB";
        case IR_VPMAXSD:           return "IR_VPMAXSD";
        case IR_VPMINSD:           return "IR_VPMINSD";
        case IR_VPMAXUD:           return "IR_VPMAXUD";
        case IR_VPMINUD:           return "IR_VPMINUD";
        case IR_VPABSD:            return "IR_VPABSD";
        case IR_VPSUBB:            return "IR_VPSUBB";
        case IR_VPSUBW:            return "IR_VPSUBW";
        case IR_VPSUBUSW:          return "IR_VPSUBUSW";
        case IR_VPANDN:            return "IR_VPANDN";
        case IR_VPMADDWD:          return "IR_VPMADDWD";
        case IR_VPBROADCASTB_YR:   return "IR_VPBROADCASTB_YR";
        case IR_VPBROADCASTW_YR:   return "IR_VPBROADCASTW_YR";
        case IR_VPSHUFB:           return "IR_VPSHUFB";
        case IR_VPSHUFD_I:         return "IR_VPSHUFD_I";
        case IR_VPERMQ_I:          return "IR_VPERMQ_I";
        case IR_VADDSD:            return "IR_VADDSD";
        case IR_VMULSD:            return "IR_VMULSD";
        case IR_JTABLE_JMP:        return "IR_JTABLE_JMP";
        case IR_JTABLE_TARGET:     return "IR_JTABLE_TARGET";
        default:                   return "IR_UNKNOWN";
    }
}

namespace {

inline uint8_t callee_saved_reg_bit(uint8_t r) {
    switch (r) {
        case RBX: return 1u << 0;
        case R12: return 1u << 1;
        case R13: return 1u << 2;
        case R14: return 1u << 3;
        case R15: return 1u << 4;
        default:  return 0u;
    }
}

} // namespace

bool verify_ir_function(
    const char* func_name,
    const IrFuncMeta& meta,
    uint32_t arena_cap,
    const IrOp* ops,
    std::string& err_out)
{
    const char* fn = (func_name && func_name[0]) ? func_name : "<unknown>";
    char buf[256];

    if (meta.ir_off > arena_cap || meta.ir_len > arena_cap - meta.ir_off) {
        snprintf(buf, sizeof(buf),
                 "IR func '%s': arena bounds out of range (ir_off=%u ir_len=%u arena_cap=%u)",
                 fn, meta.ir_off, meta.ir_len, arena_cap);
        err_out = buf;
        return false;
    }

    if (meta.ir_len > 0 && ops == nullptr) {
        snprintf(buf, sizeof(buf),
                 "IR func '%s': null ops pointer with ir_len=%u",
                 fn, meta.ir_len);
        err_out = buf;
        return false;
    }

    if ((meta.used_callee_mask & ~0x1Fu) != 0u) {
        snprintf(buf, sizeof(buf),
                 "IR func '%s': invalid used_callee_mask 0x%x (upper bits outside 0x1F set)",
                 fn, (unsigned)meta.used_callee_mask);
        err_out = buf;
        return false;
    }

    if (meta.used_callee_mask != 0u && meta.callee_save_base > -8) {
        snprintf(buf, sizeof(buf),
                 "IR func '%s': invalid callee_save_base %d with used_callee_mask=0x%x (expected <= -8)",
                 fn, meta.callee_save_base, (unsigned)meta.used_callee_mask);
        err_out = buf;
        return false;
    }

    bool has_inline_asm = false;
    for (uint32_t k = 0; k < meta.ir_len; k++) {
        if (ops[k].op == IR_INLINE_ASM || ops[k].op == IR_RAW_BYTES) {
            has_inline_asm = true;
            break;
        }
    }

    for (uint32_t k = 0; k < meta.ir_len; k++) {
        const IrOp& op = ops[k];
        if (op.op > IR_JTABLE_TARGET) {
            snprintf(buf, sizeof(buf),
                     "IR func '%s' op[%u]: invalid opcode %u (max=%u)",
                     fn, k, (unsigned)op.op, (unsigned)IR_JTABLE_TARGET);
            err_out = buf;
            return false;
        }

        auto fail_gp = [&](uint8_t r, const char* role) -> bool {
            snprintf(buf, sizeof(buf),
                     "IR func '%s' op[%u]: %s invalid GP reg %s=%u (expected < 16)",
                     fn, k, ir_opcode_name(op.op), role, (unsigned)r);
            err_out = buf;
            return false;
        };
        auto fail_xmm = [&](uint8_t r, const char* role) -> bool {
            snprintf(buf, sizeof(buf),
                     "IR func '%s' op[%u]: %s invalid XMM reg %s=%u (expected < 16)",
                     fn, k, ir_opcode_name(op.op), role, (unsigned)r);
            err_out = buf;
            return false;
        };
        auto fail_cc = [&](uint8_t cc, const char* role) -> bool {
            snprintf(buf, sizeof(buf),
                     "IR func '%s' op[%u]: %s invalid condition code %s=%u (expected < 16)",
                     fn, k, ir_opcode_name(op.op), role, (unsigned)cc);
            err_out = buf;
            return false;
        };
        auto check_gp_write = [&](uint8_t dst, const char* role) -> bool {
            if (dst >= 16u) return fail_gp(dst, role);
            if (!has_inline_asm) {
                uint8_t cbit = callee_saved_reg_bit(dst);
                if (cbit != 0u && (meta.used_callee_mask & cbit) == 0u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s writes callee-saved GP reg %u without used_callee_mask bit (mask=0x%x)",
                             fn, k, ir_opcode_name(op.op), (unsigned)dst, (unsigned)meta.used_callee_mask);
                    err_out = buf;
                    return false;
                }
            }
            return true;
        };
        auto check_jmp_tgt = [&](uint64_t imm) -> bool {
            uint32_t tgt = (uint32_t)imm;
            if ((imm >> 32) != 0ULL || tgt >= meta.ir_len) {
                snprintf(buf, sizeof(buf),
                         "IR func '%s' op[%u]: %s target 0x%llx out of bounds (ir_len=%u)",
                         fn, k, ir_opcode_name(op.op),
                         (unsigned long long)imm, meta.ir_len);
                err_out = buf;
                return false;
            }
            return true;
        };

        switch (op.op) {
            case IR_NOP:
            case IR_UD2:
            case IR_RET:
            case IR_LEAVE:
            case IR_CQO:
            case IR_CDQ:
            case IR_REP_MOVSB:
            case IR_REP_STOSB:
            case IR_ASM_BARRIER:
            case IR_INLINE_ASM:
            case IR_CLABEL:
            case IR_MFENCE:
            case IR_CALL_SYM:
                break;

            case IR_PROLOGUE_SUB_RSP:
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                if (op.r2 > 1u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_PROLOGUE_SUB_RSP invalid stack-params flag r2=%u (expected 0/1)",
                             fn, k, (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                if ((op.imm >> 32) != 0ULL || (op.imm & 15ULL) != 0ULL) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_PROLOGUE_SUB_RSP frame size 0x%llx is not 16-byte aligned",
                             fn, k, (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_RAW_BYTES:
                if (op.r1 < 1u || op.r1 > 8u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_RAW_BYTES invalid byte length r1=%u (expected 1..8)",
                             fn, k, (unsigned)op.r1);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_JMP:
                if (!check_jmp_tgt(op.imm)) return false;
                break;

            case IR_JCC:
                if (op.r1 >= 16u) return fail_cc(op.r1, "r1");
                if (!check_jmp_tgt(op.imm)) return false;
                break;

            case IR_SETCC:
                if (op.r1 >= 16u) return fail_cc(op.r1, "r1");
                if (!check_gp_write(op.r2, "r2")) return false;
                break;

            case IR_CALL_R64:
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                if (op.r2 > 1u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_CALL_R64 invalid mode r2=%u (expected 0=call or 1=jmp)",
                             fn, k, (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_LEA:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 == 255u) {
                    if (!check_jmp_tgt(op.imm)) return false;
                } else if (op.r2 >= 16u) {
                    return fail_gp(op.r2, "r2");
                }
                break;

            case IR_LEA_RIP_RELOC:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 > REL_BSS) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_LEA_RIP_RELOC invalid reloc target kind r2=%u (expected <= %u)",
                             fn, k, (unsigned)op.r2, (unsigned)REL_BSS);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_LEA_TLS:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 > 1u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_LEA_TLS invalid model r2=%u (expected 0=LE or 1=IE)",
                             fn, k, (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_LEA_SIB: {
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u && op.r2 != 255u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_LEA_SIB invalid base reg r2=%u (expected < 16 or 255)",
                             fn, k, (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                uint32_t idx = op.aux & 0xFFu;
                uint32_t scale_shift = (op.aux >> 8) & 0xFFu;
                if ((op.aux >> 16) != 0u || idx >= 16u || idx == RSP || scale_shift > 3u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_LEA_SIB invalid SIB aux=0x%x (idx=%u scale_shift=%u)",
                             fn, k, (unsigned)op.aux, (unsigned)idx, (unsigned)scale_shift);
                    err_out = buf;
                    return false;
                }
                break;
            }

            // Single GP read-only
            case IR_PUSH:
            case IR_CMP_RI64:
            case IR_CMP_RI32:
            case IR_IDIV64:
            case IR_DIV64:
            case IR_MUL64:
            case IR_IMUL64:
            case IR_IDIV32:
            case IR_DIV32:
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                break;

            // Single GP write
            case IR_POP:
            case IR_MOV_RI64:
            case IR_MOV_RI32:
            case IR_MOV_RIP_GOT:
            case IR_MOV_SYM_32S:
            case IR_ADD_RI64:
            case IR_OR_RI64:
            case IR_AND_RI64:
            case IR_SUB_RI64:
            case IR_XOR_RI64:
            case IR_ADD_RI32:
            case IR_OR_RI32:
            case IR_AND_RI32:
            case IR_SUB_RI32:
            case IR_XOR_RI32:
            case IR_NEG64:
            case IR_NOT64:
            case IR_NEG32:
            case IR_NOT32:
            case IR_SHL_CL64:
            case IR_SHR_CL64:
            case IR_SAR_CL64:
            case IR_SHL_CL32:
            case IR_SHR_CL32:
            case IR_SAR_CL32:
            case IR_ROL_CL64:
            case IR_ROR_CL64:
            case IR_ROL_CL32:
            case IR_ROR_CL32:
            case IR_BSWAP32:
            case IR_BSWAP64:
                if (!check_gp_write(op.r1, "r1")) return false;
                break;

            // 64-bit immediate shifts & rotates: r1 = GP dst (written), r2 = immediate (< 64)
            case IR_SHL_I64:
            case IR_SHR_I64:
            case IR_SAR_I64:
            case IR_ROL_I64:
            case IR_ROR_I64:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 64u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid shift/rotate amount r2=%u (expected < 64)",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                break;

            // 32-bit immediate shifts & rotates: r1 = GP dst (written), r2 = immediate (< 32)
            case IR_SHL_I32:
            case IR_SHR_I32:
            case IR_SAR_I32:
            case IR_ROL_I32:
            case IR_ROR_I32:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 32u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid shift/rotate amount r2=%u (expected < 32)",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_IMUL_RRI32:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                if ((int64_t)op.imm < (int64_t)INT32_MIN || (int64_t)op.imm > (int64_t)INT32_MAX) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_IMUL_RRI32 immediate %lld out of int32_t range",
                             fn, k, (long long)(int64_t)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_CMOVCC64:
            case IR_CMOVCC32:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                if (op.aux >= 16u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid condition code aux=%u (expected < 16)",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                break;

            // Two GP read-only (memory stores / compare / test)
            case IR_MOV_MR64:
            case IR_MOV_MR32:
            case IR_MOV_MR16:
            case IR_MOV_MR8:
            case IR_CMP_RR64:
            case IR_TEST_RR64:
            case IR_CMP_RR32:
            case IR_TEST_RR32:
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                break;

            // Two GP: r1 = dst (written), r2 = src/base (read)
            case IR_MOV_RR64:
            case IR_MOV_RR32:
            case IR_MOV_RM64:
            case IR_MOV_RM32:
            case IR_MOVSXD_RM:
            case IR_MOVSX_RM8:
            case IR_MOVZX_RM8:
            case IR_MOVSX_RM16:
            case IR_MOVZX_RM16:
            case IR_MOVSX_RR8:
            case IR_MOVZX_RR8:
            case IR_MOVSX_RR16:
            case IR_MOVZX_RR16:
            case IR_MOVSXD_RR:
            case IR_ADD_RR64:
            case IR_SUB_RR64:
            case IR_AND_RR64:
            case IR_OR_RR64:
            case IR_XOR_RR64:
            case IR_ADD_RR32:
            case IR_SUB_RR32:
            case IR_AND_RR32:
            case IR_OR_RR32:
            case IR_XOR_RR32:
            case IR_IMUL_RR64:
            case IR_IMUL_RR32:
            case IR_IMUL_RRI64:
            case IR_BSR32:
            case IR_BSR64:
            case IR_BSF32:
            case IR_BSF64:
            case IR_POPCNT32:
            case IR_POPCNT64:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                break;

            // C11 Atomics
            case IR_XCHG_MR:
            case IR_LOCK_XADD_MR:
                if (op.aux != 1u && op.aux != 2u && op.aux != 4u && op.aux != 8u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid atomic width %u (expected 1/2/4/8)",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                break;

            case IR_LOCK_CMPXCHG_MR:
                if (op.aux != 1u && op.aux != 2u && op.aux != 4u && op.aux != 8u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid atomic width %u (expected 1/2/4/8)",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                break;

            // SSE2 XMM, XMM
            case IR_MOVSD_RR:
            case IR_MOVSS_RR:
            case IR_ADDSD:
            case IR_SUBSD:
            case IR_MULSD:
            case IR_DIVSD:
            case IR_ADDSS:
            case IR_SUBSS:
            case IR_MULSS:
            case IR_DIVSS:
            case IR_UCOMISD:
            case IR_UCOMISS:
            case IR_PXOR_XX:
            case IR_CVTSS2SD:
            case IR_CVTSD2SS:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                break;

            // SSE2 XMM dst, GP src/base
            case IR_MOVSD_XM:
            case IR_MOVSS_XM:
            case IR_MOVQ_XR:
            case IR_MOVD_XR:
            case IR_VMOVQ_XR:
            case IR_VMOVD_XR:
            case IR_CVTSI2SD64:
            case IR_CVTSI2SS64:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                break;

            // SSE2 GP base, XMM src
            case IR_MOVSD_MX:
            case IR_MOVSS_MX:
                if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                break;

            // SSE2 GP dst (written), XMM src
            case IR_MOVQ_RX:
            case IR_MOVD_RX:
            case IR_VMOVQ_RX:
            case IR_VMOVD_RX:
            case IR_CVTTSD2SI64:
            case IR_CVTTSS2SI64:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                break;

            // 256-bit AVX2 + FMA3 + VEX Scalar ISA
            case IR_VZEROUPPER:
                break;

            case IR_VMOVUPD_YM:
            case IR_VMOVUPS_YM:
            case IR_VMOVDQU_YM:
            case IR_VMOVSD_XM:
            case IR_VBROADCASTSD_YM:
            case IR_VBROADCASTSS_YM:
            case IR_VPBROADCASTD_YM:
            case IR_VPBROADCASTQ_YM:
            case IR_VPMOVZXBD_YM:
            case IR_VPMOVSXBD_YM:
            case IR_VPMOVZXWD_YM:
            case IR_VPMOVSXWD_YM:
            case IR_VPMOVZXBW_YM:
            case IR_VPMOVSXBW_YM: {
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                bool forbid_128 = (op.op == IR_VMOVSD_XM || op.op == IR_VBROADCASTSD_YM);
                uint32_t valid_mask = forbid_128 ? 0x83FFu : 0x183FFu;
                if ((op.aux & ~valid_mask) != 0u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid mem aux=0x%x",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                if (op.aux & 0x8000u) {
                    uint32_t idx = op.aux & 0xFFu;
                    uint32_t sc  = (op.aux >> 8) & 3u;
                    if (op.r2 >= 16u && op.r2 != 255u) return fail_gp(op.r2, "r2");
                    if (idx >= 16u || idx == RSP || sc > 3u) {
                        snprintf(buf, sizeof(buf),
                                 "IR func '%s' op[%u]: %s invalid SIB idx=%u sc=%u",
                                 fn, k, ir_opcode_name(op.op), (unsigned)idx, (unsigned)sc);
                        err_out = buf;
                        return false;
                    }
                } else {
                    if ((op.aux & 0x7FFFu) != 0u) {
                        snprintf(buf, sizeof(buf),
                                 "IR func '%s' op[%u]: %s non-zero non-SIB aux=0x%x",
                                 fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                        err_out = buf;
                        return false;
                    }
                    if (op.r2 >= 16u) return fail_gp(op.r2, "r2");
                }
                break;
            }

            case IR_VMOVUPD_MY:
            case IR_VMOVUPS_MY:
            case IR_VMOVDQU_MY:
            case IR_VMOVSD_MX:
            case IR_VMOVQ_MX:
            case IR_VMOVD_MX: {
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                bool forbid_128 = (op.op == IR_VMOVSD_MX || op.op == IR_VMOVQ_MX || op.op == IR_VMOVD_MX);
                uint32_t valid_mask = forbid_128 ? 0x83FFu : 0x183FFu;
                if ((op.aux & ~valid_mask) != 0u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid mem aux=0x%x",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                if (op.aux & 0x8000u) {
                    uint32_t idx = op.aux & 0xFFu;
                    uint32_t sc  = (op.aux >> 8) & 3u;
                    if (op.r1 >= 16u && op.r1 != 255u) return fail_gp(op.r1, "r1");
                    if (idx >= 16u || idx == RSP || sc > 3u) {
                        snprintf(buf, sizeof(buf),
                                 "IR func '%s' op[%u]: %s invalid SIB idx=%u sc=%u",
                                 fn, k, ir_opcode_name(op.op), (unsigned)idx, (unsigned)sc);
                        err_out = buf;
                        return false;
                    }
                } else {
                    if ((op.aux & 0x7FFFu) != 0u) {
                        snprintf(buf, sizeof(buf),
                                 "IR func '%s' op[%u]: %s non-zero non-SIB aux=0x%x",
                                 fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                        err_out = buf;
                        return false;
                    }
                    if (op.r1 >= 16u) return fail_gp(op.r1, "r1");
                }
                break;
            }

            case IR_VMOVAPD_RR:
            case IR_VSQRTPD:
            case IR_VSQRTPS:
            case IR_VBROADCASTSD_YR:
            case IR_VBROADCASTSS_YR:
            case IR_VPBROADCASTD_YR:
            case IR_VPBROADCASTQ_YR:
            case IR_VPBROADCASTB_YR:
            case IR_VPBROADCASTW_YR:
            case IR_VPABSD:
            case IR_VCVTDQ2PD:
            case IR_VCVTTPD2DQ:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                if (op.op == IR_VBROADCASTSD_YR ? (op.aux != 0u) : ((op.aux & ~0x100u) != 0u)) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid aux=0x%x",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_VADDPD: case IR_VSUBPD: case IR_VMULPD: case IR_VDIVPD:
            case IR_VADDPS: case IR_VSUBPS: case IR_VMULPS: case IR_VDIVPS:
            case IR_VFMADD231PD: case IR_VFMADD213PD: case IR_VFMSUB231PD: case IR_VFNMADD231PD:
            case IR_VFMADD231PS: case IR_VFMADD213PS:
            case IR_VFMADD231SD: case IR_VFMADD231SS:
            case IR_VPADDD: case IR_VPSUBD: case IR_VPMULLD:
            case IR_VPADDQ: case IR_VPSUBQ: case IR_VPMULUDQ:
            case IR_VPADDB: case IR_VPADDW:
            case IR_VPAND: case IR_VPOR: case IR_VPXOR:
            case IR_VHADDPD: case IR_VPHADDD:
            case IR_VPUNPCKLQDQ: case IR_VPUNPCKHQDQ:
            case IR_VPACKUSDW: case IR_VPACKSSDW: case IR_VPACKUSWB:
            case IR_VPMAXSD: case IR_VPMINSD: case IR_VPMAXUD: case IR_VPMINUD:
            case IR_VPSUBB: case IR_VPSUBW: case IR_VPSUBUSW: case IR_VPANDN: case IR_VPMADDWD:
            case IR_VPSHUFB:
            case IR_VADDSD: case IR_VMULSD:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                if ((op.aux & ~((op.op == IR_VFMADD231SD || op.op == IR_VFMADD231SS || op.op == IR_VADDSD || op.op == IR_VMULSD) ? 0xFu : 0x10Fu)) != 0u) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid aux=0x%x",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_VPSLLD_I: case IR_VPSRLD_I: case IR_VPSRAD_I:
            case IR_VPSLLQ_I: case IR_VPSRLQ_I: case IR_VPSRLDQ_I:
            case IR_VPSHUFD_I:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                if ((op.aux & ~0x100u) != 0u || op.imm > 255ULL) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid aux=0x%x or imm=0x%llx",
                             fn, k, ir_opcode_name(op.op), (unsigned)op.aux, (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_VEXTRACTF128:
            case IR_VEXTRACTI128:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                if (op.imm > 1ULL) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid imm8=%llu (expected 0 or 1)",
                             fn, k, ir_opcode_name(op.op), (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_VPERMPD_I:
            case IR_VPERMQ_I:
                if (op.r1 >= 16u) return fail_xmm(op.r1, "r1");
                if (op.r2 >= 16u) return fail_xmm(op.r2, "r2");
                if (op.imm > 255ULL) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: %s invalid imm8=%llu",
                             fn, k, ir_opcode_name(op.op), (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            // In-.text PIC-safe Jump-Table ISA
            case IR_JTABLE_JMP:
                if (!check_gp_write(op.r1, "r1")) return false;
                if (!check_gp_write(op.r2, "r2")) return false;
                if (op.r2 == RSP || op.r1 == op.r2) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_JTABLE_JMP invalid regs base=%u idx=%u",
                             fn, k, (unsigned)op.r1, (unsigned)op.r2);
                    err_out = buf;
                    return false;
                }
                if (op.aux == 0u || !check_jmp_tgt(op.imm)) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_JTABLE_JMP invalid aux=%u or table_ir=0x%llx",
                             fn, k, (unsigned)op.aux, (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            case IR_JTABLE_TARGET:
                if (op.aux >= meta.ir_len || !check_jmp_tgt(op.imm)) {
                    snprintf(buf, sizeof(buf),
                             "IR func '%s' op[%u]: IR_JTABLE_TARGET invalid table_ir=%u or target_ir=0x%llx",
                             fn, k, (unsigned)op.aux, (unsigned long long)op.imm);
                    err_out = buf;
                    return false;
                }
                break;

            default:
                snprintf(buf, sizeof(buf),
                         "IR func '%s' op[%u]: unhandled opcode %u",
                         fn, k, (unsigned)op.op);
                err_out = buf;
                return false;
        }
    }
    return true;
}

bool verify_elf64_obj(
    const uint8_t* buf,
    size_t size,
    std::string& err_out)
{
    char msg[256];
    if (!buf || size < sizeof(elf64::Ehdr)) {
        snprintf(msg, sizeof(msg), "ELF64 buffer too small (%zu bytes)", size);
        err_out = msg;
        return false;
    }

    const auto* eh = reinterpret_cast<const elf64::Ehdr*>(buf);
    if (eh->e_ident[0] != 0x7f || eh->e_ident[1] != 'E' ||
        eh->e_ident[2] != 'L'  || eh->e_ident[3] != 'F') {
        err_out = "ELF64 invalid magic bytes";
        return false;
    }
    if (eh->e_ident[4] != 2) {
        snprintf(msg, sizeof(msg), "ELF64 invalid class %u (expected ELFCLASS64=2)", (unsigned)eh->e_ident[4]);
        err_out = msg;
        return false;
    }
    if (eh->e_ident[5] != 1) {
        snprintf(msg, sizeof(msg), "ELF64 invalid endianness %u (expected ELFDATA2LSB=1)", (unsigned)eh->e_ident[5]);
        err_out = msg;
        return false;
    }
    if (eh->e_type != elf64::ET_REL) {
        snprintf(msg, sizeof(msg), "ELF64 invalid e_type %u (expected ET_REL=1)", (unsigned)eh->e_type);
        err_out = msg;
        return false;
    }
    if (eh->e_machine != elf64::EM_X86_64) {
        snprintf(msg, sizeof(msg), "ELF64 invalid e_machine %u (expected EM_X86_64=62)", (unsigned)eh->e_machine);
        err_out = msg;
        return false;
    }
    if (eh->e_shnum == 0) {
        err_out = "ELF64 has e_shnum == 0";
        return false;
    }
    if (eh->e_shentsize != sizeof(elf64::Shdr)) {
        snprintf(msg, sizeof(msg), "ELF64 invalid e_shentsize %u (expected %zu)",
                 (unsigned)eh->e_shentsize, sizeof(elf64::Shdr));
        err_out = msg;
        return false;
    }

    size_t sht_bytes = (size_t)eh->e_shnum * sizeof(elf64::Shdr);
    if (eh->e_shoff > size || sht_bytes > size - eh->e_shoff) {
        snprintf(msg, sizeof(msg),
                 "ELF64 section header table out of bounds (e_shoff=%llu shnum=%u size=%zu)",
                 (unsigned long long)eh->e_shoff, (unsigned)eh->e_shnum, size);
        err_out = msg;
        return false;
    }

    const auto* sh = reinterpret_cast<const elf64::Shdr*>(buf + eh->e_shoff);
    if (eh->e_shstrndx >= eh->e_shnum) {
        snprintf(msg, sizeof(msg), "ELF64 e_shstrndx %u >= e_shnum %u",
                 (unsigned)eh->e_shstrndx, (unsigned)eh->e_shnum);
        err_out = msg;
        return false;
    }

    const elf64::Shdr& shstr = sh[eh->e_shstrndx];
    if (shstr.sh_type != elf64::SHT_STRTAB) {
        snprintf(msg, sizeof(msg), "ELF64 shstrtab section %u has type %u (expected SHT_STRTAB)",
                 (unsigned)eh->e_shstrndx, shstr.sh_type);
        err_out = msg;
        return false;
    }
    if (shstr.sh_offset > size || shstr.sh_size > size - shstr.sh_offset) {
        snprintf(msg, sizeof(msg), "ELF64 shstrtab out of bounds (off=%llu sz=%llu file=%zu)",
                 (unsigned long long)shstr.sh_offset, (unsigned long long)shstr.sh_size, size);
        err_out = msg;
        return false;
    }

    // Pass 1: Validate every section's file bounds and sh_name
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (shstr.sh_size > 0 && sh[i].sh_name >= shstr.sh_size) {
            snprintf(msg, sizeof(msg), "ELF64 section %u sh_name %u >= shstrtab size %llu",
                     (unsigned)i, sh[i].sh_name, (unsigned long long)shstr.sh_size);
            err_out = msg;
            return false;
        }
        if (sh[i].sh_type != elf64::SHT_NOBITS && sh[i].sh_type != elf64::SHT_NULL) {
            if (sh[i].sh_offset > size || sh[i].sh_size > size - sh[i].sh_offset) {
                snprintf(msg, sizeof(msg),
                         "ELF64 section %u out of bounds (off=%llu sz=%llu file=%zu)",
                         (unsigned)i, (unsigned long long)sh[i].sh_offset,
                         (unsigned long long)sh[i].sh_size, size);
                err_out = msg;
                return false;
            }
        }
    }

    // Pass 2: Validate SHT_SYMTAB and SHT_RELA sections
    for (uint16_t i = 0; i < eh->e_shnum; i++) {
        if (sh[i].sh_type == elf64::SHT_SYMTAB) {
            if (sh[i].sh_entsize != sizeof(elf64::Sym)) {
                snprintf(msg, sizeof(msg), "ELF64 symtab %u invalid sh_entsize %llu (expected %zu)",
                         (unsigned)i, (unsigned long long)sh[i].sh_entsize, sizeof(elf64::Sym));
                err_out = msg;
                return false;
            }
            if (sh[i].sh_size % sizeof(elf64::Sym) != 0) {
                snprintf(msg, sizeof(msg), "ELF64 symtab %u size %llu not multiple of %zu",
                         (unsigned)i, (unsigned long long)sh[i].sh_size, sizeof(elf64::Sym));
                err_out = msg;
                return false;
            }
            if (sh[i].sh_link >= eh->e_shnum || sh[sh[i].sh_link].sh_type != elf64::SHT_STRTAB) {
                snprintf(msg, sizeof(msg), "ELF64 symtab %u invalid sh_link %u",
                         (unsigned)i, sh[i].sh_link);
                err_out = msg;
                return false;
            }
            uint64_t strtab_sz = sh[sh[i].sh_link].sh_size;
            const auto* syms = reinterpret_cast<const elf64::Sym*>(buf + sh[i].sh_offset);
            size_t num_syms = (size_t)(sh[i].sh_size / sizeof(elf64::Sym));
            for (size_t s = 0; s < num_syms; s++) {
                if (syms[s].st_name >= strtab_sz) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 symtab %u sym[%zu] st_name %u >= strtab size %llu",
                             (unsigned)i, s, syms[s].st_name, (unsigned long long)strtab_sz);
                    err_out = msg;
                    return false;
                }
                uint16_t shndx = syms[s].st_shndx;
                if ((syms[s].st_other & ~0x03u) != 0u) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 symtab %u sym[%zu] invalid st_other 0x%x (reserved upper bits set)",
                             (unsigned)i, s, (unsigned)syms[s].st_other);
                    err_out = msg;
                    return false;
                }
                if (shndx != elf64::SHN_UNDEF && shndx < elf64::SHN_LORESERVE && shndx >= eh->e_shnum) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 symtab %u sym[%zu] st_shndx %u >= e_shnum %u",
                             (unsigned)i, s, (unsigned)shndx, (unsigned)eh->e_shnum);
                    err_out = msg;
                    return false;
                }
                uint8_t st_type = syms[s].st_info & 0x0Fu;
                if (st_type == elf64::STT_TLS && shndx != elf64::SHN_UNDEF &&
                    shndx < elf64::SHN_LORESERVE && (sh[shndx].sh_flags & elf64::SHF_TLS) == 0u) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 symtab %u sym[%zu] STT_TLS symbol in non-SHF_TLS section %u",
                             (unsigned)i, s, (unsigned)shndx);
                    err_out = msg;
                    return false;
                }
            }
        } else if (sh[i].sh_type == elf64::SHT_RELA) {
            if (sh[i].sh_entsize != sizeof(elf64::Rela)) {
                snprintf(msg, sizeof(msg), "ELF64 rela %u invalid sh_entsize %llu (expected %zu)",
                         (unsigned)i, (unsigned long long)sh[i].sh_entsize, sizeof(elf64::Rela));
                err_out = msg;
                return false;
            }
            if (sh[i].sh_size % sizeof(elf64::Rela) != 0) {
                snprintf(msg, sizeof(msg), "ELF64 rela %u size %llu not multiple of %zu",
                         (unsigned)i, (unsigned long long)sh[i].sh_size, sizeof(elf64::Rela));
                err_out = msg;
                return false;
            }
            if (sh[i].sh_link >= eh->e_shnum || sh[sh[i].sh_link].sh_type != elf64::SHT_SYMTAB) {
                snprintf(msg, sizeof(msg), "ELF64 rela %u invalid sh_link %u",
                         (unsigned)i, sh[i].sh_link);
                err_out = msg;
                return false;
            }
            if (sh[i].sh_info >= eh->e_shnum) {
                snprintf(msg, sizeof(msg), "ELF64 rela %u invalid sh_info %u >= e_shnum %u",
                         (unsigned)i, sh[i].sh_info, (unsigned)eh->e_shnum);
                err_out = msg;
                return false;
            }
            const elf64::Shdr& sym_sh = sh[sh[i].sh_link];
            const elf64::Shdr& tgt_sh = sh[sh[i].sh_info];
            size_t num_syms = (size_t)(sym_sh.sh_size / sizeof(elf64::Sym));
            size_t num_relas = (size_t)(sh[i].sh_size / sizeof(elf64::Rela));
            const auto* relas = reinterpret_cast<const elf64::Rela*>(buf + sh[i].sh_offset);
            for (size_t r = 0; r < num_relas; r++) {
                uint64_t sym_idx = relas[r].r_info >> 32;
                if (sym_idx >= num_syms) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 rela %u entry[%zu] sym index %llu >= num_syms %zu",
                             (unsigned)i, r, (unsigned long long)sym_idx, num_syms);
                    err_out = msg;
                    return false;
                }
                if (relas[r].r_offset >= tgt_sh.sh_size) {
                    snprintf(msg, sizeof(msg),
                             "ELF64 rela %u entry[%zu] r_offset %llu >= target section %u size %llu",
                             (unsigned)i, r, (unsigned long long)relas[r].r_offset,
                             sh[i].sh_info, (unsigned long long)tgt_sh.sh_size);
                    err_out = msg;
                    return false;
                }
                uint32_t rtype = (uint32_t)(relas[r].r_info & 0xFFFFFFFFULL);
                if (rtype == R_X86_64_64) {
                    if (relas[r].r_offset + 8u > tgt_sh.sh_size) {
                        snprintf(msg, sizeof(msg),
                                 "ELF64 rela %u entry[%zu] R_X86_64_64 extends past section %u end (off=%llu sz=%llu)",
                                 (unsigned)i, r, sh[i].sh_info,
                                 (unsigned long long)relas[r].r_offset,
                                 (unsigned long long)tgt_sh.sh_size);
                        err_out = msg;
                        return false;
                    }
                } else if (rtype == R_X86_64_32 || rtype == R_X86_64_32S ||
                           rtype == R_X86_64_PC32 || rtype == R_X86_64_PLT32 ||
                           rtype == R_X86_64_GOTPCREL || rtype == R_X86_64_REX_GOTPCRELX ||
                           rtype == R_X86_64_GOTTPOFF || rtype == R_X86_64_TPOFF32) {
                    if (relas[r].r_offset + 4u > tgt_sh.sh_size) {
                        snprintf(msg, sizeof(msg),
                                 "ELF64 rela %u entry[%zu] 32-bit reloc %u extends past section %u end (off=%llu sz=%llu)",
                                 (unsigned)i, r, rtype, sh[i].sh_info,
                                 (unsigned long long)relas[r].r_offset,
                                 (unsigned long long)tgt_sh.sh_size);
                        err_out = msg;
                        return false;
                    }
                }
            }
        }
    }

    return true;
}
