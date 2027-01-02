#include "backend/ir/ir_opt_simd.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t MAX_SIMD_IR_OPS  = 12288u;
static constexpr uint32_t MAX_SIMD_BBS     = 512u;
static constexpr uint32_t MAX_DAG_NODES    = 256u;
static constexpr uint32_t MAX_PTR_GROUPS   = 12u;
static constexpr uint32_t MAX_VEC_STORES   = 8u;
static constexpr uint32_t MAX_VEC_LOOPS    = 16u;
static constexpr uint32_t WARPS_PER_BLOCK  = 4u;
static constexpr uint32_t BLOCK_THREADS    = WARPS_PER_BLOCK * 32u;

static constexpr uint16_t INVALID_NODE     = 0xFFFFu;
static constexpr uint8_t  NO_REG           = 255u;

__device__ __forceinline__ bool job_is_dead_or_dup(const FuncJob& fj) {
    if (fj.func_flags & 512u) return true; // FJ_ICF_DUP
    if (fj.func_flags & 64u)  return true; // Mini-GAS inline-asm path
    if ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) return true;
    return false;
}

__host__ __device__ __forceinline__ bool env_wants_simd(uint32_t cfl) {
    return cf_opt_level(cfl) >= 3u &&
           (cfl & CF_NO_SSE) == 0u &&
           (cfl & CF_NO_VECTORIZE) == 0u &&
           !cf_is_opt_size(cfl) &&
           (cfl & CF_SYNTAX_ONLY) == 0u;
}

__host__ __device__ __forceinline__ bool env_wants_jtable(uint32_t cfl) {
    return cf_opt_level(cfl) >= 2u &&
           !cf_is_opt_size(cfl) &&
           (cfl & CF_SYNTAX_ONLY) == 0u;
}

__device__ __forceinline__ uint8_t callee_saved_bit(uint8_t r) {
    switch (r) {
        case RBX: return 1u << 0;
        case R12: return 1u << 1;
        case R13: return 1u << 2;
        case R14: return 1u << 3;
        case R15: return 1u << 4;
        default:  return 0u;
    }
}

__device__ __forceinline__ bool can_write_gp(uint8_t r, uint8_t used_callee_mask) {
    if (r >= 16u || r == RSP || r == RBP) return false;
    uint8_t cb = callee_saved_bit(r);
    return (cb == 0u) || ((used_callee_mask & cb) != 0u);
}

// ============================================================
// Compact Register Use-Def Analyzer (handles scalar + AVX2 + JTABLE)
// ============================================================
struct SimdOpEff {
    uint16_t gu;
    uint16_t gd;
    uint16_t xu;
    uint16_t xd;
};

// Constant-memory 256-entry branchless LUT for SimdOpEff (100% bit-exact with simd_op_effects_ref)
__device__ __constant__ uint32_t c_simd_eff_lut[256];

namespace simd_lut_bits {
static constexpr uint32_t GU_R1      = 1u << 0;
static constexpr uint32_t GU_R2      = 1u << 1;
static constexpr uint32_t GD_R1      = 1u << 2;
static constexpr uint32_t GD_R2      = 1u << 3;
static constexpr uint32_t XU_R1      = 1u << 4;
static constexpr uint32_t XU_R2      = 1u << 5;
static constexpr uint32_t XD_R1      = 1u << 6;
static constexpr uint32_t XU_AUX4    = 1u << 7;  // aux & 0xFu
static constexpr uint32_t GU_AUX8    = 1u << 8;  // aux & 0xFFu (IR_LEA_SIB)
static constexpr uint32_t GU_SIB_AVX = 1u << 9;  // (aux & 0x8000u) ? (aux & 0xFFu) : none
static constexpr uint32_t GU_RSP     = 1u << 10;
static constexpr uint32_t GD_RSP     = 1u << 11;
static constexpr uint32_t GU_RCX     = 1u << 12;
static constexpr uint32_t GU_RAX     = 1u << 13;
static constexpr uint32_t GU_RDX     = 1u << 14;
static constexpr uint32_t GD_RAX     = 1u << 15;
static constexpr uint32_t GD_RDX     = 1u << 16;
static constexpr uint32_t GU_RBP     = 1u << 17;
static constexpr uint32_t GD_RBP     = 1u << 18;
static constexpr uint32_t XU_RET     = 1u << 19; // XMM0 | XMM1
static constexpr uint32_t SPEC_SHIFT = 24u;
static constexpr uint32_t SPEC_PROLOGUE  = 1u << SPEC_SHIFT;
static constexpr uint32_t SPEC_XOR_GP    = 2u << SPEC_SHIFT;
static constexpr uint32_t SPEC_CALL_SYM  = 3u << SPEC_SHIFT;
static constexpr uint32_t SPEC_CALL_R64  = 4u << SPEC_SHIFT;
static constexpr uint32_t SPEC_REP_MOVSB = 5u << SPEC_SHIFT;
static constexpr uint32_t SPEC_REP_STOSB = 6u << SPEC_SHIFT;
static constexpr uint32_t SPEC_PXOR_XX   = 7u << SPEC_SHIFT;
static constexpr uint32_t SPEC_VPXOR     = 8u << SPEC_SHIFT;
static constexpr uint32_t SPEC_DEFAULT   = 15u << SPEC_SHIFT;
} // namespace simd_lut_bits

static void build_simd_eff_lut(uint32_t lut[256]) {
    using namespace simd_lut_bits;
    for (int i = 0; i < 256; i++) lut[i] = SPEC_DEFAULT;
    auto set = [&](uint8_t op, uint32_t v) { lut[op] = v; };

    set(IR_NOP, 0u); set(IR_ASM_BARRIER, 0u); set(IR_CLABEL, 0u); set(IR_MFENCE, 0u);
    set(IR_UD2, 0u); set(IR_JMP, 0u); set(IR_JCC, 0u); set(IR_VZEROUPPER, 0u); set(IR_JTABLE_TARGET, 0u);

    set(IR_RET, GU_RAX | GU_RDX | GU_RSP | XU_RET);
    set(IR_LEAVE, GU_RBP | GU_RAX | GU_RDX | GD_RSP | GD_RBP | XU_RET);
    set(IR_PROLOGUE_SUB_RSP, GU_RSP | GU_RBP | GD_RSP | SPEC_PROLOGUE);
    set(IR_PUSH, GU_R1 | GU_RSP | GD_RSP);
    set(IR_POP,  GU_RSP | GD_R1 | GD_RSP);

    const uint8_t r2_to_r1[] = {
        IR_MOV_RR64, IR_MOV_RR32, IR_MOVSX_RR8, IR_MOVZX_RR8, IR_MOVSX_RR16, IR_MOVZX_RR16, IR_MOVSXD_RR,
        IR_MOV_RM64, IR_MOV_RM32, IR_MOVSXD_RM, IR_MOVSX_RM8, IR_MOVZX_RM8, IR_MOVSX_RM16, IR_MOVZX_RM16,
        IR_IMUL_RRI64, IR_IMUL_RRI32, IR_POPCNT32, IR_POPCNT64, IR_LEA
    };
    for (uint8_t op : r2_to_r1) set(op, GU_R2 | GD_R1);

    const uint8_t gd_r1_only[] = { IR_MOV_RI64, IR_MOV_RI32, IR_LEA_RIP_RELOC, IR_MOV_RIP_GOT, IR_MOV_SYM_32S };
    for (uint8_t op : gd_r1_only) set(op, GD_R1);

    const uint8_t gu_r1_r2[] = {
        IR_MOV_MR64, IR_MOV_MR32, IR_MOV_MR16, IR_MOV_MR8,
        IR_CMP_RR64, IR_TEST_RR64, IR_CMP_RR32, IR_TEST_RR32
    };
    for (uint8_t op : gu_r1_r2) set(op, GU_R1 | GU_R2);

    set(IR_LEA_SIB, GU_R2 | GU_AUX8 | GD_R1);

    const uint8_t rmw_r1_r2[] = {
        IR_ADD_RR64, IR_SUB_RR64, IR_AND_RR64, IR_OR_RR64, IR_IMUL_RR64,
        IR_ADD_RR32, IR_SUB_RR32, IR_AND_RR32, IR_OR_RR32, IR_IMUL_RR32,
        IR_CMOVCC64, IR_CMOVCC32, IR_BSR32, IR_BSR64, IR_BSF32, IR_BSF64,
        IR_XCHG_MR, IR_LOCK_XADD_MR
    };
    for (uint8_t op : rmw_r1_r2) set(op, GU_R1 | GU_R2 | GD_R1);

    set(IR_XOR_RR64, GU_R1 | GU_R2 | GD_R1 | SPEC_XOR_GP);
    set(IR_XOR_RR32, GU_R1 | GU_R2 | GD_R1 | SPEC_XOR_GP);

    const uint8_t rmw_r1[] = {
        IR_ADD_RI64, IR_OR_RI64, IR_AND_RI64, IR_SUB_RI64, IR_XOR_RI64,
        IR_ADD_RI32, IR_OR_RI32, IR_AND_RI32, IR_SUB_RI32, IR_XOR_RI32,
        IR_NEG64, IR_NOT64, IR_NEG32, IR_NOT32, IR_BSWAP32, IR_BSWAP64,
        IR_SHL_I64, IR_SHR_I64, IR_SAR_I64, IR_SHL_I32, IR_SHR_I32, IR_SAR_I32,
        IR_ROL_I64, IR_ROR_I64, IR_ROL_I32, IR_ROR_I32
    };
    for (uint8_t op : rmw_r1) set(op, GU_R1 | GD_R1);

    set(IR_CMP_RI64, GU_R1);
    set(IR_CMP_RI32, GU_R1);

    const uint8_t sh_cl[] = {
        IR_SHL_CL64, IR_SHR_CL64, IR_SAR_CL64, IR_SHL_CL32, IR_SHR_CL32, IR_SAR_CL32,
        IR_ROL_CL64, IR_ROR_CL64, IR_ROL_CL32, IR_ROR_CL32
    };
    for (uint8_t op : sh_cl) set(op, GU_R1 | GU_RCX | GD_R1);

    set(IR_CQO, GU_RAX | GD_RDX);
    set(IR_CDQ, GU_RAX | GD_RDX);
    set(IR_IDIV64, GU_RAX | GU_RDX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_DIV64,  GU_RAX | GU_RDX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_IDIV32, GU_RAX | GU_RDX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_DIV32,  GU_RAX | GU_RDX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_MUL64,  GU_RAX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_IMUL64, GU_RAX | GU_R1 | GD_RAX | GD_RDX);
    set(IR_SETCC,  GD_R2);
    set(IR_CALL_SYM, SPEC_CALL_SYM);
    set(IR_CALL_R64, SPEC_CALL_R64);
    set(IR_REP_MOVSB, SPEC_REP_MOVSB);
    set(IR_REP_STOSB, SPEC_REP_STOSB);

    const uint8_t xmm_r2_to_r1[] = {
        IR_MOVSD_RR, IR_MOVSS_RR, IR_CVTSS2SD, IR_CVTSD2SS,
        IR_VMOVAPD_RR, IR_VSQRTPD, IR_VSQRTPS,
        IR_VBROADCASTSD_YR, IR_VBROADCASTSS_YR, IR_VPBROADCASTD_YR, IR_VPBROADCASTQ_YR,
        IR_VPBROADCASTB_YR, IR_VPBROADCASTW_YR, IR_VPABSD,
        IR_VPSLLD_I, IR_VPSRLD_I, IR_VPSRAD_I, IR_VPSLLQ_I, IR_VPSRLQ_I, IR_VPSRLDQ_I,
        IR_VEXTRACTF128, IR_VEXTRACTI128, IR_VPERMPD_I, IR_VPERMQ_I, IR_VPSHUFD_I,
        IR_VCVTDQ2PD, IR_VCVTTPD2DQ
    };
    for (uint8_t op : xmm_r2_to_r1) set(op, XU_R2 | XD_R1);

    const uint8_t gp_r2_to_x1[] = {
        IR_MOVSD_XM, IR_MOVSS_XM, IR_MOVQ_XR, IR_MOVD_XR,
        IR_CVTSI2SD64, IR_CVTSI2SS64, IR_VMOVQ_XR, IR_VMOVD_XR
    };
    for (uint8_t op : gp_r2_to_x1) set(op, GU_R2 | XD_R1);

    set(IR_MOVSD_MX, GU_R1 | XU_R2);
    set(IR_MOVSS_MX, GU_R1 | XU_R2);

    const uint8_t x2_to_gp1[] = {
        IR_MOVQ_RX, IR_MOVD_RX, IR_CVTTSD2SI64, IR_CVTTSS2SI64, IR_VMOVQ_RX, IR_VMOVD_RX
    };
    for (uint8_t op : x2_to_gp1) set(op, XU_R2 | GD_R1);

    const uint8_t sse_rmw[] = {
        IR_ADDSD, IR_SUBSD, IR_MULSD, IR_DIVSD, IR_ADDSS, IR_SUBSS, IR_MULSS, IR_DIVSS
    };
    for (uint8_t op : sse_rmw) set(op, XU_R1 | XU_R2 | XD_R1);

    set(IR_UCOMISD, XU_R1 | XU_R2);
    set(IR_UCOMISS, XU_R1 | XU_R2);
    set(IR_PXOR_XX, XU_R1 | XU_R2 | XD_R1 | SPEC_PXOR_XX);
    set(IR_LOCK_CMPXCHG_MR, GU_RAX | GU_R1 | GU_R2 | GD_RAX);
    set(IR_LEA_TLS, GD_RAX | GD_R1);

    const uint8_t avx_load[] = {
        IR_VMOVUPD_YM, IR_VMOVUPS_YM, IR_VMOVDQU_YM, IR_VMOVSD_XM,
        IR_VBROADCASTSD_YM, IR_VBROADCASTSS_YM, IR_VPBROADCASTD_YM, IR_VPBROADCASTQ_YM,
        IR_VPMOVZXBD_YM, IR_VPMOVSXBD_YM, IR_VPMOVZXWD_YM, IR_VPMOVSXWD_YM,
        IR_VPMOVZXBW_YM, IR_VPMOVSXBW_YM
    };
    for (uint8_t op : avx_load) set(op, GU_R2 | GU_SIB_AVX | XD_R1);

    const uint8_t avx_store[] = {
        IR_VMOVUPD_MY, IR_VMOVUPS_MY, IR_VMOVDQU_MY, IR_VMOVSD_MX, IR_VMOVQ_MX, IR_VMOVD_MX
    };
    for (uint8_t op : avx_store) set(op, GU_R1 | GU_SIB_AVX | XU_R2);

    const uint8_t avx_3reg[] = {
        IR_VADDPD, IR_VSUBPD, IR_VMULPD, IR_VDIVPD,
        IR_VADDPS, IR_VSUBPS, IR_VMULPS, IR_VDIVPS,
        IR_VPADDD, IR_VPSUBD, IR_VPMULLD, IR_VPADDQ, IR_VPSUBQ, IR_VPMULUDQ,
        IR_VPADDB, IR_VPADDW, IR_VPSUBB, IR_VPSUBW, IR_VPSUBUSW,
        IR_VPAND, IR_VPOR, IR_VPANDN, IR_VPMADDWD, IR_VHADDPD, IR_VPHADDD,
        IR_VPUNPCKLQDQ, IR_VPUNPCKHQDQ, IR_VPACKUSDW, IR_VPACKSSDW, IR_VPACKUSWB,
        IR_VPMAXSD, IR_VPMINSD, IR_VPMAXUD, IR_VPMINUD, IR_VPSHUFB, IR_VADDSD, IR_VMULSD
    };
    for (uint8_t op : avx_3reg) set(op, XU_R2 | XU_AUX4 | XD_R1);

    set(IR_VPXOR, XU_R2 | XU_AUX4 | XD_R1 | SPEC_VPXOR);

    const uint8_t avx_fma[] = {
        IR_VFMADD231PD, IR_VFMADD213PD, IR_VFMSUB231PD, IR_VFNMADD231PD,
        IR_VFMADD231PS, IR_VFMADD213PS, IR_VFMADD231SD, IR_VFMADD231SS
    };
    for (uint8_t op : avx_fma) set(op, XU_R1 | XU_R2 | XU_AUX4 | XD_R1);

    set(IR_JTABLE_JMP, GU_R1 | GU_R2 | GD_R1 | GD_R2);
}

__device__ __forceinline__ SimdOpEff simd_op_effects_lut(const IrOp& o) {
    using namespace simd_lut_bits;
    uint32_t m = c_simd_eff_lut[o.op];
    uint32_t spec = m >> SPEC_SHIFT;
    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };

    uint16_t b1 = gbit(o.r1);
    uint16_t b2 = gbit(o.r2);
    uint16_t gu = (uint16_t)(
        ((m & GU_R1)  ? b1 : 0u) |
        ((m & GU_R2)  ? b2 : 0u) |
        ((m & GU_RSP) ? (1u << RSP) : 0u) |
        ((m & GU_RCX) ? (1u << RCX) : 0u) |
        ((m & GU_RAX) ? (1u << RAX) : 0u) |
        ((m & GU_RDX) ? (1u << RDX) : 0u) |
        ((m & GU_RBP) ? (1u << RBP) : 0u));
    if (m & (GU_AUX8 | GU_SIB_AVX)) {
        if ((m & GU_AUX8) || (o.aux & 0x8000u)) {
            gu |= gbit((uint8_t)(o.aux & 0xFFu));
        }
    }
    uint16_t gd = (uint16_t)(
        ((m & GD_R1)  ? b1 : 0u) |
        ((m & GD_R2)  ? b2 : 0u) |
        ((m & GD_RSP) ? (1u << RSP) : 0u) |
        ((m & GD_RAX) ? (1u << RAX) : 0u) |
        ((m & GD_RDX) ? (1u << RDX) : 0u) |
        ((m & GD_RBP) ? (1u << RBP) : 0u));
    uint16_t xu = (uint16_t)(
        ((m & XU_R1)   ? b1 : 0u) |
        ((m & XU_R2)   ? b2 : 0u) |
        ((m & XU_AUX4) ? (uint16_t)(1u << (o.aux & 0xFu)) : 0u) |
        ((m & XU_RET)  ? ((1u << XMM0) | (1u << XMM1)) : 0u));
    uint16_t xd = (m & XD_R1) ? b1 : 0u;

    if (__builtin_expect(spec != 0u, 0)) {
        if (spec == (SPEC_XOR_GP >> SPEC_SHIFT)) {
            if (o.r1 == o.r2) gu = 0u;
        } else if (spec == (SPEC_PROLOGUE >> SPEC_SHIFT)) {
            if (o.r2 != 0u || o.aux > 16u) gd |= (uint16_t)(1u << R11);
        } else if (spec == (SPEC_CALL_SYM >> SPEC_SHIFT)) {
            gu = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) |
                            (1u << RCX) | (1u << R8)  | (1u << R9)  | (1u << RSP));
            gd = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) |
                            (1u << RDI) | (1u << R8)  | (1u << R9)  | (1u << R10) | (1u << R11));
            xu = 0x00FFu; xd = 0xFFFFu;
        } else if (spec == (SPEC_CALL_R64 >> SPEC_SHIFT)) {
            if (o.r2 == 1u) {
                gu = 0xFFFFu; xu = 0xFFFFu;
            } else {
                gu = (uint16_t)(b1 | (1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) |
                                (1u << RCX) | (1u << R8)  | (1u << R9)  | (1u << RSP));
                gd = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) |
                                (1u << RDI) | (1u << R8)  | (1u << R9)  | (1u << R10) | (1u << R11));
                xu = 0x00FFu; xd = 0xFFFFu;
            }
        } else if (spec == (SPEC_REP_MOVSB >> SPEC_SHIFT)) {
            gu = (uint16_t)((1u << RDI) | (1u << RSI) | (1u << RCX));
            gd = gu;
        } else if (spec == (SPEC_REP_STOSB >> SPEC_SHIFT)) {
            gu = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RCX));
            gd = (uint16_t)((1u << RDI) | (1u << RCX));
        } else if (spec == (SPEC_PXOR_XX >> SPEC_SHIFT)) {
            if (o.r1 == o.r2) xu = 0u;
        } else if (spec == (SPEC_VPXOR >> SPEC_SHIFT)) {
            if (o.r2 == (uint8_t)(o.aux & 0xFu)) xu = 0u;
        } else {
            gu = 0xFFFFu; gd = 0xFFFFu; xu = 0xFFFFu; xd = 0xFFFFu;
        }
    }
    return SimdOpEff{gu, gd, xu, xd};
}

__device__ __noinline__ SimdOpEff simd_op_effects_ref(const IrOp& o) {
    SimdOpEff e{0u, 0u, 0u, 0u};
    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto xbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };

    switch (o.op) {
        case IR_NOP: case IR_ASM_BARRIER: case IR_CLABEL: case IR_MFENCE:
        case IR_UD2: case IR_JMP: case IR_JCC: case IR_VZEROUPPER: case IR_JTABLE_TARGET:
            break;
        case IR_RET:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(RSP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_LEAVE:
            e.gu = gbit(RBP) | gbit(RAX) | gbit(RDX);
            e.gd = gbit(RSP) | gbit(RBP);
            e.xu = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_PROLOGUE_SUB_RSP:
            e.gu = gbit(RSP) | gbit(RBP);
            e.gd = gbit(RSP) | ((o.r2 != 0u || o.aux > 16u) ? gbit(R11) : 0u);
            break;
        case IR_PUSH: e.gu = gbit(o.r1) | gbit(RSP); e.gd = gbit(RSP); break;
        case IR_POP:  e.gu = gbit(RSP); e.gd = gbit(o.r1) | gbit(RSP); break;
        case IR_MOV_RR64: case IR_MOV_RR32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
        case IR_IMUL_RRI64: case IR_IMUL_RRI32:
        case IR_POPCNT32: case IR_POPCNT64:
            e.gu = gbit(o.r2); e.gd = gbit(o.r1); break;
        case IR_MOV_RI64: case IR_MOV_RI32:
        case IR_LEA_RIP_RELOC: case IR_MOV_RIP_GOT: case IR_MOV_SYM_32S:
            e.gd = gbit(o.r1); break;
        case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
        case IR_CMP_RR64: case IR_TEST_RR64: case IR_CMP_RR32: case IR_TEST_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2); break;
        case IR_LEA:
            if (o.r2 != 255u) e.gu = gbit(o.r2);
            e.gd = gbit(o.r1); break;
        case IR_LEA_SIB:
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | gbit((uint8_t)(o.aux & 0xFFu));
            e.gd = gbit(o.r1); break;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32:
        case IR_CMOVCC64: case IR_CMOVCC32:
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            e.gu = gbit(o.r1) | gbit(o.r2); e.gd = gbit(o.r1); break;
        case IR_XOR_RR64: case IR_XOR_RR32:
            e.gu = (o.r1 == o.r2) ? 0u : (uint16_t)(gbit(o.r1) | gbit(o.r2));
            e.gd = gbit(o.r1); break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            e.gu = gbit(o.r1); e.gd = gbit(o.r1); break;
        case IR_CMP_RI64: case IR_CMP_RI32:
            e.gu = gbit(o.r1); break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
            e.gu = gbit(o.r1) | gbit(RCX); e.gd = gbit(o.r1); break;
        case IR_CQO: case IR_CDQ:
            e.gu = gbit(RAX); e.gd = gbit(RDX); break;
        case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(o.r1); e.gd = gbit(RAX) | gbit(RDX); break;
        case IR_MUL64: case IR_IMUL64:
            e.gu = gbit(RAX) | gbit(o.r1); e.gd = gbit(RAX) | gbit(RDX); break;
        case IR_SETCC: e.gd = gbit(o.r2); break;
        case IR_CALL_SYM:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
            e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
            e.xu = 0x00FFu; e.xd = 0xFFFFu; break;
        case IR_CALL_R64:
            if (o.r2 == 1u) { e.gu = 0xFFFFu; e.xu = 0xFFFFu; }
            else {
                e.gu = gbit(o.r1) | gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
                e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
                e.xu = 0x00FFu; e.xd = 0xFFFFu;
            }
            break;
        case IR_REP_MOVSB: e.gu = gbit(RDI) | gbit(RSI) | gbit(RCX); e.gd = e.gu; break;
        case IR_REP_STOSB: e.gu = gbit(RAX) | gbit(RDI) | gbit(RCX); e.gd = gbit(RDI) | gbit(RCX); break;
        case IR_MOVSD_RR: case IR_MOVSS_RR: case IR_CVTSS2SD: case IR_CVTSD2SS:
            e.xu = xbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
        case IR_MOVQ_XR: case IR_MOVD_XR: case IR_CVTSI2SD64: case IR_CVTSI2SS64:
        case IR_VMOVQ_XR: case IR_VMOVD_XR:
            e.gu = gbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_MOVSD_MX: case IR_MOVSS_MX:
            e.gu = gbit(o.r1); e.xu = xbit(o.r2); break;
        case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
        case IR_VMOVQ_RX: case IR_VMOVD_RX:
            e.xu = xbit(o.r2); e.gd = gbit(o.r1); break;
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
            e.xu = xbit(o.r1) | xbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_UCOMISD: case IR_UCOMISS:
            e.xu = xbit(o.r1) | xbit(o.r2); break;
        case IR_PXOR_XX:
            e.xu = (o.r1 == o.r2) ? 0u : (uint16_t)(xbit(o.r1) | xbit(o.r2));
            e.xd = xbit(o.r1); break;
        case IR_XCHG_MR: case IR_LOCK_XADD_MR:
            e.gu = gbit(o.r1) | gbit(o.r2); e.gd = gbit(o.r1); break;
        case IR_LOCK_CMPXCHG_MR:
            e.gu = gbit(RAX) | gbit(o.r1) | gbit(o.r2); e.gd = gbit(RAX); break;
        case IR_LEA_TLS:
            e.gd = gbit(RAX) | gbit(o.r1); break;
        // AVX2 / FMA3 / VEX scalar
        case IR_VMOVUPD_YM: case IR_VMOVUPS_YM: case IR_VMOVDQU_YM: case IR_VMOVSD_XM:
        case IR_VBROADCASTSD_YM: case IR_VBROADCASTSS_YM: case IR_VPBROADCASTD_YM: case IR_VPBROADCASTQ_YM:
        case IR_VPMOVZXBD_YM: case IR_VPMOVSXBD_YM: case IR_VPMOVZXWD_YM: case IR_VPMOVSXWD_YM:
        case IR_VPMOVZXBW_YM: case IR_VPMOVSXBW_YM:
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | ((o.aux & 0x8000u) ? gbit((uint8_t)(o.aux & 0xFFu)) : 0u);
            e.xd = xbit(o.r1); break;
        case IR_VMOVUPD_MY: case IR_VMOVUPS_MY: case IR_VMOVDQU_MY: case IR_VMOVSD_MX:
        case IR_VMOVQ_MX: case IR_VMOVD_MX:
            e.gu = ((o.r1 < 16u) ? gbit(o.r1) : 0u) | ((o.aux & 0x8000u) ? gbit((uint8_t)(o.aux & 0xFFu)) : 0u);
            e.xu = xbit(o.r2); break;
        case IR_VMOVAPD_RR: case IR_VSQRTPD: case IR_VSQRTPS:
        case IR_VBROADCASTSD_YR: case IR_VBROADCASTSS_YR: case IR_VPBROADCASTD_YR: case IR_VPBROADCASTQ_YR:
        case IR_VPBROADCASTB_YR: case IR_VPBROADCASTW_YR: case IR_VPABSD:
        case IR_VPSLLD_I: case IR_VPSRLD_I: case IR_VPSRAD_I:
        case IR_VPSLLQ_I: case IR_VPSRLQ_I: case IR_VPSRLDQ_I:
        case IR_VEXTRACTF128: case IR_VEXTRACTI128: case IR_VPERMPD_I: case IR_VPERMQ_I: case IR_VPSHUFD_I:
        case IR_VCVTDQ2PD: case IR_VCVTTPD2DQ:
            e.xu = xbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_VADDPD: case IR_VSUBPD: case IR_VMULPD: case IR_VDIVPD:
        case IR_VADDPS: case IR_VSUBPS: case IR_VMULPS: case IR_VDIVPS:
        case IR_VPADDD: case IR_VPSUBD: case IR_VPMULLD:
        case IR_VPADDQ: case IR_VPSUBQ: case IR_VPMULUDQ:
        case IR_VPADDB: case IR_VPADDW: case IR_VPSUBB: case IR_VPSUBW: case IR_VPSUBUSW:
        case IR_VPAND: case IR_VPOR: case IR_VPANDN: case IR_VPMADDWD:
        case IR_VHADDPD: case IR_VPHADDD:
        case IR_VPUNPCKLQDQ: case IR_VPUNPCKHQDQ:
        case IR_VPACKUSDW: case IR_VPACKSSDW: case IR_VPACKUSWB:
        case IR_VPMAXSD: case IR_VPMINSD: case IR_VPMAXUD: case IR_VPMINUD:
        case IR_VPSHUFB: case IR_VADDSD: case IR_VMULSD:
            e.xu = xbit(o.r2) | xbit((uint8_t)(o.aux & 0xFu));
            e.xd = xbit(o.r1); break;
        case IR_VPXOR: {
            uint8_t s2 = (uint8_t)(o.aux & 0xFu);
            e.xu = (o.r2 == s2) ? 0u : (uint16_t)(xbit(o.r2) | xbit(s2));
            e.xd = xbit(o.r1); break;
        }
        case IR_VFMADD231PD: case IR_VFMADD213PD: case IR_VFMSUB231PD: case IR_VFNMADD231PD:
        case IR_VFMADD231PS: case IR_VFMADD213PS: case IR_VFMADD231SD: case IR_VFMADD231SS:
            e.xu = xbit(o.r1) | xbit(o.r2) | xbit((uint8_t)(o.aux & 0xFu));
            e.xd = xbit(o.r1); break;
        case IR_JTABLE_JMP:
            e.gu = gbit(o.r1) | gbit(o.r2); e.gd = gbit(o.r1) | gbit(o.r2); break;
        default:
            e.gu = 0xFFFFu; e.gd = 0xFFFFu; e.xu = 0xFFFFu; e.xd = 0xFFFFu; break;
    }
    return e;
}

__device__ __forceinline__ SimdOpEff simd_op_effects(const IrOp& o) {
    return simd_op_effects_lut(o);
}

__device__ __noinline__ void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= 0x30u;
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u) || op == IR_JTABLE_JMP) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
            }
        } else if (op == IR_JTABLE_TARGET) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
            }
        }
    }
    __syncwarp();
}

// ============================================================
// Symbolic Vectorization DAG Data Structures (Global Scratch)
// ============================================================
enum ElemType : uint8_t {
    ET_NONE = 0,
    ET_I32  = 1,
    ET_F32  = 2,
    ET_I64  = 3,
    ET_F64  = 4
};

__device__ __forceinline__ uint8_t elem_size_bytes(uint8_t et) {
    return (et == ET_I64 || et == ET_F64) ? 8u : ((et == ET_I32 || et == ET_F32) ? 4u : 0u);
}

enum DagKind : uint8_t {
    DK_UNK = 0,
    DK_INV_GP,       // r1 = gp_reg
    DK_INV_XMM,      // r1 = xmm_reg (scalar fp64/fp32)
    DK_INV_XMM_GP64, // r1 = xmm_reg (64-bit GP pointer/scalar spilled to XMM via MOVQ_RX)
    DK_INV_XMM_GP32, // r1 = xmm_reg (32-bit GP scalar spilled to XMM via MOVD_RX)
    DK_INV_RBP_64,   // imm = disp (pointer or i64 loaded from [rbp+disp])
    DK_INV_RBP_32,   // imm = disp (i32 loaded from [rbp+disp])
    DK_INV_RBP_F64,  // imm = disp (double loaded from [rbp+disp])
    DK_INV_RBP_F32,  // imm = disp (float loaded from [rbp+disp])
    DK_INV_RBP_ZX8,  // imm = disp (u8 loaded from [rbp+disp])
    DK_INV_RBP_SX8,  // imm = disp (i8 loaded from [rbp+disp])
    DK_INV_RBP_ZX16, // imm = disp (u16 loaded from [rbp+disp])
    DK_INV_RBP_SX16, // imm = disp (i16 loaded from [rbp+disp])
    DK_INV_LEA_RBP,  // imm = disp (&[rbp+disp] stack array base)
    DK_CONST,        // imm = uint64_t integer constant
    DK_CONST_FP,     // imm = uint64_t bit-pattern, et = ET_F64 or ET_F32
    DK_IV,           // induction variable iv
    DK_SCALED_IV,    // (iv << r1) + disp (r1 in 1..3)
    DK_AFFINE_IDX,   // r1 = inv_gp_reg (or NO_REG), disp = const_off (iv + inv_gp + const_off)
    DK_BOUND_OFF,    // disp = const_off (bound_reg + const_off, e.g. w - 1)
    DK_ADDR,         // r1 = ptr_group_idx, disp = byte_disp, imm = scale_shift (0..3)
    DK_VEC_LOAD,     // r1 = ptr_group_idx, disp = byte_disp, imm = LoadKind (0..6), et = elem type
    DK_VEC_OP,       // r1 = vop_kind, lhs = node1, rhs = node2 (or INVALID_NODE), disp = imm_shift/const, et = elem type
    DK_VEC_SDIV_POW2,// lhs = i32_node, disp = shift_k (1..30), et = ET_I32
    DK_RED_IN        // r1 = gp_reg (initial reduction accumulator)
};

enum LoadKind : uint8_t {
    LD_NORM      = 0,
    LD_ZX8       = 1,
    LD_SX8       = 2,
    LD_ZX16      = 3,
    LD_SX16      = 4,
    LD_PAIR32_LO = 5,
    LD_PAIR32_HI = 6
};

enum VecOpKind : uint8_t {
    VOP_ADD = 1,
    VOP_SUB,
    VOP_MUL,
    VOP_DIV,
    VOP_AND,
    VOP_OR,
    VOP_XOR,
    VOP_ANDN,    // (~lhs) & rhs
    VOP_SHL_I,
    VOP_SHR_I,
    VOP_SAR_I,
    VOP_MIN_S32,
    VOP_MAX_S32,
    VOP_MIN_U32,
    VOP_MAX_U32,
    VOP_ABS_S32,
    VOP_FMADD    // dst = a * b + c (only under CF_FAST_MATH!)
};

enum BaseKind : uint8_t {
    PB_GP      = 0,  // GP register holding pointer
    PB_RBP_MEM = 1,  // [rbp + base_disp] holding pointer
    PB_RBP_LEA = 2,  // &[rbp + base_disp] (stack array)
    PB_XMM_PTR = 3   // XMM register holding spilled 64-bit pointer (hoisted via VMOVQ_RX)
};

struct PtrGroup {
    uint8_t  base_kind;
    uint8_t  base_reg;     // when PB_GP
    int32_t  base_disp;    // when PB_RBP_MEM / PB_RBP_LEA
    uint8_t  inv_idx_reg;  // NO_REG or GP reg (<16)
    uint8_t  scale_shift;  // 2 or 3
    int32_t  min_disp;
    int32_t  max_disp;
    int32_t  first_store_disp;
    uint8_t  has_load;
    uint8_t  has_store;
    uint8_t  multi_disp;   // 1 if loads/stores in this group have different displacements
    uint8_t  hoist_gp;     // assigned GP reg for hoisted base+inv_idx*scale
};

struct DagNode {
    uint8_t  kind;
    uint8_t  et;
    uint8_t  r1;
    uint8_t  vreg;       // assigned YMM/XMM reg (0..15 or NO_REG)
    uint8_t  vreg2;      // second disjoint YMM reg for 2x-unrolled AVX2 loop
    uint16_t lhs;
    uint16_t rhs;
    uint16_t third;      // for FMA
    uint16_t use_cnt;
    uint16_t last_use;
    int32_t  disp;
    uint64_t imm;
    uint8_t  hoisted;    // 1 if computed once before loop
    uint8_t  is_needed;  // 1 if reachable from a store or reduction
};

struct VecStoreRec {
    uint8_t  ptr_group;
    uint8_t  et;
    uint8_t  store_w; // 1, 2, 4, or 8 bytes
    int32_t  disp;
    uint16_t val_node;
};

struct LoopDesc {
    uint32_t H;            // 1x loop header
    uint32_t body_start;   // first body op
    uint32_t step_start;   // first step op
    uint32_t B;            // backward IR_JMP H
    uint32_t exit_tgt;     // B + 1
    uint32_t replace_start;// U_hdr (Case B) or H (Case A)
    uint32_t replace_end;  // H (Case B) or H (Case A)
    uint8_t  is_case_b;    // 1 if replacing preceding unrolled loop [U_hdr..H-1]
    uint8_t  iv_reg;
    uint8_t  step_tmp_reg; // NO_REG or scratch GP written by step sequence
    uint8_t  is_32bit;     // 1 if 32-bit CMP
    uint8_t  is_unsigned;  // 1 if CC_AE / CC_A / CC_E
    uint8_t  is_inclusive; // 1 if CC_G / CC_A (bound_excl = bound + 1)
    uint8_t  bound_kind;   // 0=imm, 1=gp_reg, 2=rbp32, 3=rbp64
    uint8_t  bound_reg;
    int32_t  bound_off;    // constant offset added to bound (e.g. -1 for `x < w - 1`)
    int64_t  bound_imm;    // immediate bound OR rbp disp
};

struct alignas(16) SimdWorkerScratch {
    IrOp        work[MAX_SIMD_IR_OPS];
    IrOp        out_buf[MAX_SIMD_IR_OPS];
    uint16_t    old_to_new[MAX_SIMD_IR_OPS + 1u];
    uint16_t    bb_start[MAX_SIMD_BBS + 1u];
    uint16_t    bb_of[MAX_SIMD_IR_OPS];
    uint16_t    bb_use_gp[MAX_SIMD_BBS];
    uint16_t    bb_def_gp[MAX_SIMD_BBS];
    uint16_t    bb_in_gp[MAX_SIMD_BBS];
    uint16_t    bb_out_gp[MAX_SIMD_BBS];
    uint16_t    bb_use_xmm[MAX_SIMD_BBS];
    uint16_t    bb_def_xmm[MAX_SIMD_BBS];
    uint16_t    bb_in_xmm[MAX_SIMD_BBS];
    uint16_t    bb_out_xmm[MAX_SIMD_BBS];
    uint16_t    bb_succ0[MAX_SIMD_BBS];
    uint16_t    bb_succ1[MAX_SIMD_BBS];
    DagNode     dag[MAX_DAG_NODES];
    PtrGroup    pgs[MAX_PTR_GROUPS];
    VecStoreRec stores[MAX_VEC_STORES];
    uint32_t    tail_patches[32];
    LoopDesc    cur_ld;
    uint8_t     pad_va[64]; // storage for VecAnalysis (placed below)
};

// ============================================================
// BB Liveness Analysis (lane 0 on compact BB graph, <= 256 BBs)
// ============================================================
__device__ __noinline__ void simd_call_arg_masks(
    const TuEnv& env, uint32_t sym_id, uint16_t& out_gu, uint16_t& out_xu)
{
    static constexpr uint8_t GP_ARG_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
    static constexpr uint16_t FULL_GU = (uint16_t)(
        (1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) |
        (1u << RCX) | (1u << R8)  | (1u << R9)  | (1u << RSP));
    out_gu = FULL_GU;
    out_xu = 0x00FFu;
    if (sym_id >= env.num_syms) return;
    if ((env.syms[sym_id].sym_flags & SYMF_KR_EMPTY) != 0u) return;
    uint32_t ftid = env.syms[sym_id].type_id;
    if (ftid >= env.num_types) return;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC || ft.is_variadic) return;
    if (ft.members_count > 0u && (env.params == nullptr || ft.members_start + ft.members_count > env.num_params)) return;

    bool has_sret = false;
    if (ft.base < env.num_types) {
        const TypeRec& rt = env.types[ft.base];
        if ((rt.kind == TY_STRUCT || rt.kind == TY_UNION) && rt.size > 16u) has_sret = true;
    }
    uint32_t ngp = has_sret ? 1u : 0u;
    uint32_t nxmm = 0u;
    for (uint32_t p = 0u; p < ft.members_count; p++) {
        uint32_t ptid = env.params[ft.members_start + p].type_id;
        if (ptid >= env.num_types) return;
        uint8_t pk = env.types[ptid].kind;
        if (pk == TY_VOID) continue;
        if (pk == TY_F32 || pk == TY_F64) {
            nxmm++;
        } else if (pk == TY_STRUCT || pk == TY_UNION || pk == TY_VA_LIST || pk == TY_F80) {
            ngp += 2u; nxmm += 2u;
        } else if (pk == TY_I128 || pk == TY_U128) {
            ngp += 2u;
        } else {
            ngp++;
        }
        if (ngp >= 6u && nxmm >= 8u) break;
    }
    if (ngp > 6u) ngp = 6u;
    if (nxmm > 8u) nxmm = 8u;
    uint16_t gm = (uint16_t)(1u << RSP);
    for (uint32_t k = 0u; k < ngp; k++) gm |= (uint16_t)(1u << GP_ARG_REGS[k]);
    out_gu = gm;
    out_xu = (nxmm >= 8u) ? 0x00FFu : (uint16_t)((1u << nxmm) - 1u);
}

__device__ __noinline__ bool compute_bb_liveness_warp(
    const IrOp* ops, uint32_t n, const TuEnv& env,
    uint16_t ret_gp, uint16_t ret_xmm,
    SimdWorkerScratch& sc, uint32_t& out_num_bbs, uint32_t lane)
{
    // Phase 1: 32-lane parallel BB header mark + warp-ballot prefix sum
    for (uint32_t i = lane; i < n; i += 32u) {
        bool is_hdr = (i == 0u) || ((ops[i].flags & 1u) != 0u);
        if (!is_hdr) {
            uint8_t pop = ops[i - 1u].op;
            if (pop == IR_JMP || pop == IR_JCC || pop == IR_RET || pop == IR_UD2 || pop == IR_JTABLE_JMP) {
                is_hdr = true;
            }
        }
        sc.bb_of[i] = is_hdr ? 1u : 0u;
    }
    __syncwarp();

    uint32_t nb = 0u;
    uint32_t inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool hdr = (i < n) && (sc.bb_of[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, hdr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (nb + cnt > MAX_SIMD_BBS) return false;
        uint32_t bid = nb + (uint32_t)__popc(m & inc_mask) - 1u;
        if (hdr) sc.bb_start[bid] = (uint16_t)i;
        if (i < n) sc.bb_of[i] = (uint16_t)bid;
        nb += cnt;
    }
    if (lane == 0u) sc.bb_start[nb] = (uint16_t)n;
    __syncwarp();
    out_num_bbs = nb;

    // Phase 2: 32-lane parallel BB summaries (small BBs per-lane, giant BBs warp-tree!)
    uint32_t my_giant = 0u;
    for (uint32_t b = lane; b < nb; b += 32u) {
        uint32_t s = sc.bb_start[b], e = sc.bb_start[b + 1u];
        uint16_t s0 = 0xFFFFu, s1 = 0xFFFFu;
        if (e > s) {
            const IrOp last = ops[e - 1u];
            if (last.op == IR_JMP) {
                uint32_t t = (uint32_t)last.imm;
                if (t < n) s0 = sc.bb_of[t];
            } else if (last.op == IR_JCC) {
                uint32_t t = (uint32_t)last.imm;
                if (t < n) s0 = sc.bb_of[t];
                if (b + 1u < nb) s1 = (uint16_t)(b + 1u);
            } else if (last.op != IR_RET && last.op != IR_UD2 && last.op != IR_JTABLE_JMP) {
                if (b + 1u < nb) s0 = (uint16_t)(b + 1u);
            }
        }
        sc.bb_succ0[b] = s0;
        sc.bb_succ1[b] = s1;
        if (e - s > 128u) { my_giant = 1u; continue; }
        uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
        for (uint32_t i = s; i < e; i++) {
            const IrOp oi = ops[i];
            SimdOpEff ef = simd_op_effects_lut(oi);
            if (oi.op == IR_RET) {
                ef.gu = (uint16_t)(ret_gp | (1u << RSP));
                ef.xu = ret_xmm;
            } else if (oi.op == IR_LEAVE) {
                ef.gu = (uint16_t)(ret_gp | (1u << RBP));
                ef.xu = ret_xmm;
            } else if (oi.op == IR_CALL_SYM) {
                simd_call_arg_masks(env, (uint32_t)oi.imm, ef.gu, ef.xu);
            }
            ug |= (uint16_t)(ef.gu & ~dg);
            dg |= ef.gd;
            ux |= (uint16_t)(ef.xu & ~dx);
            dx |= ef.xd;
        }
        sc.bb_use_gp[b]  = ug; sc.bb_def_gp[b]  = dg;
        sc.bb_in_gp[b]   = ug; sc.bb_out_gp[b]  = 0u;
        sc.bb_use_xmm[b] = ux; sc.bb_def_xmm[b] = dx;
        sc.bb_in_xmm[b]  = ux; sc.bb_out_xmm[b] = 0u;
    }
    bool has_giant = (__any_sync(0xFFFFFFFFu, my_giant != 0u) != 0);
    __syncwarp();
    if (has_giant) {
    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t s = sc.bb_start[b], e = sc.bb_start[b + 1u];
        if (e - s <= 128u) continue;
        uint32_t len = e - s;
        uint32_t chunk = (len + 31u) >> 5;
        uint32_t cs = s + lane * chunk;
        uint32_t ce = cs + chunk;
        if (cs > e) cs = e;
        if (ce > e) ce = e;
        uint32_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
        for (uint32_t i = cs; i < ce; i++) {
            const IrOp oi = ops[i];
            SimdOpEff ef = simd_op_effects_lut(oi);
            if (oi.op == IR_RET) {
                ef.gu = (uint16_t)(ret_gp | (1u << RSP));
                ef.xu = ret_xmm;
            } else if (oi.op == IR_LEAVE) {
                ef.gu = (uint16_t)(ret_gp | (1u << RBP));
                ef.xu = ret_xmm;
            } else if (oi.op == IR_CALL_SYM) {
                simd_call_arg_masks(env, (uint32_t)oi.imm, ef.gu, ef.xu);
            }
            ug |= ((uint32_t)ef.gu & ~dg);
            dg |= (uint32_t)ef.gd;
            ux |= ((uint32_t)ef.xu & ~dx);
            dx |= (uint32_t)ef.xd;
        }
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t ug2 = __shfl_down_sync(0xFFFFFFFFu, ug, off);
            uint32_t dg2 = __shfl_down_sync(0xFFFFFFFFu, dg, off);
            uint32_t ux2 = __shfl_down_sync(0xFFFFFFFFu, ux, off);
            uint32_t dx2 = __shfl_down_sync(0xFFFFFFFFu, dx, off);
            if (lane + (uint32_t)off < 32u) {
                ug |= (ug2 & ~dg); dg |= dg2;
                ux |= (ux2 & ~dx); dx |= dx2;
            }
        }
        if (lane == 0u) {
            sc.bb_use_gp[b]  = (uint16_t)ug; sc.bb_def_gp[b]  = (uint16_t)dg;
            sc.bb_in_gp[b]   = (uint16_t)ug; sc.bb_out_gp[b]  = 0u;
            sc.bb_use_xmm[b] = (uint16_t)ux; sc.bb_def_xmm[b] = (uint16_t)dx;
            sc.bb_in_xmm[b]  = (uint16_t)ux; sc.bb_out_xmm[b] = 0u;
        }
    }
    __syncwarp();
    }

    // Phase 3: 32-lane reverse-chunk fixpoint
    if (nb > 1u) {
        const int32_t b_last = (((int32_t)nb - 1) & ~31);
        for (int iter = 0; iter < 32; iter++) {
            uint32_t my_chg = 0u;
            for (int32_t base = b_last; base >= 0; base -= 32) {
                uint32_t b = (uint32_t)base + lane;
                uint16_t og = 0u, ox = 0u, ig = 0u, ix = 0u;
                bool active = (b < nb);
                bool chg = false;
                if (active) {
                    uint16_t s0 = sc.bb_succ0[b], s1 = sc.bb_succ1[b];
                    if (s0 < nb) { og |= sc.bb_in_gp[s0]; ox |= sc.bb_in_xmm[s0]; }
                    if (s1 < nb) { og |= sc.bb_in_gp[s1]; ox |= sc.bb_in_xmm[s1]; }
                    ig = (uint16_t)(sc.bb_use_gp[b]  | (og & ~sc.bb_def_gp[b]));
                    ix = (uint16_t)(sc.bb_use_xmm[b] | (ox & ~sc.bb_def_xmm[b]));
                    if (og != sc.bb_out_gp[b] || ig != sc.bb_in_gp[b] ||
                        ox != sc.bb_out_xmm[b] || ix != sc.bb_in_xmm[b]) {
                        chg = true; my_chg = 1u;
                    }
                }
                __syncwarp();
                if (active && chg) {
                    sc.bb_out_gp[b]  = og;
                    sc.bb_in_gp[b]   = ig;
                    sc.bb_out_xmm[b] = ox;
                    sc.bb_in_xmm[b]  = ix;
                }
                __syncwarp();
            }
            if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) break;
        }
    }
    return true;
}

__device__ __noinline__ bool compute_bb_liveness(
    const IrOp* ops, uint32_t n, const TuEnv& env,
    uint16_t ret_gp, uint16_t ret_xmm,
    SimdWorkerScratch& sc, uint32_t& out_num_bbs, bool use_fast = true)
{
    uint32_t nb = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        bool is_hdr = (i == 0u) || ((ops[i].flags & 1u) != 0u);
        if (!is_hdr && i > 0u) {
            uint8_t pop = ops[i - 1u].op;
            if (pop == IR_JMP || pop == IR_JCC || pop == IR_RET || pop == IR_UD2 || pop == IR_JTABLE_JMP) {
                is_hdr = true;
            }
        }
        if (is_hdr) {
            if (nb >= MAX_SIMD_BBS) return false;
            sc.bb_start[nb++] = (uint16_t)i;
        }
        sc.bb_of[i] = (uint16_t)(nb - 1u);
    }
    sc.bb_start[nb] = (uint16_t)n;
    out_num_bbs = nb;

    for (uint32_t b = 0u; b < nb; b++) {
        uint32_t s = sc.bb_start[b], e = sc.bb_start[b + 1u];
        uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
        for (uint32_t i = s; i < e; i++) {
            SimdOpEff ef = use_fast ? simd_op_effects_lut(ops[i]) : simd_op_effects_ref(ops[i]);
            if (ops[i].op == IR_RET) {
                ef.gu = (uint16_t)(ret_gp | (1u << RSP));
                ef.xu = ret_xmm;
            } else if (ops[i].op == IR_LEAVE) {
                ef.gu = (uint16_t)(ret_gp | (1u << RBP));
                ef.xu = ret_xmm;
            } else if (ops[i].op == IR_CALL_SYM) {
                simd_call_arg_masks(env, (uint32_t)ops[i].imm, ef.gu, ef.xu);
            }
            ug |= (uint16_t)(ef.gu & ~dg);
            dg |= ef.gd;
            ux |= (uint16_t)(ef.xu & ~dx);
            dx |= ef.xd;
        }
        sc.bb_use_gp[b]  = ug;
        sc.bb_def_gp[b]  = dg;
        sc.bb_use_xmm[b] = ux;
        sc.bb_def_xmm[b] = dx;
        sc.bb_in_gp[b]   = ug;
        sc.bb_out_gp[b]  = 0u;
        sc.bb_in_xmm[b]  = ux;
        sc.bb_out_xmm[b] = 0u;

        uint16_t s0 = 0xFFFFu, s1 = 0xFFFFu;
        if (e > s) {
            const IrOp& last = ops[e - 1u];
            if (last.op == IR_JMP) {
                uint32_t t = (uint32_t)last.imm;
                if (t < n) s0 = sc.bb_of[t];
            } else if (last.op == IR_JCC) {
                uint32_t t = (uint32_t)last.imm;
                if (t < n) s0 = sc.bb_of[t];
                if (b + 1u < nb) s1 = (uint16_t)(b + 1u);
            } else if (last.op != IR_RET && last.op != IR_UD2 && last.op != IR_JTABLE_JMP) {
                if (b + 1u < nb) s0 = (uint16_t)(b + 1u);
            }
        }
        sc.bb_succ0[b] = s0;
        sc.bb_succ1[b] = s1;
    }

    for (int iter = 0; iter < 32; iter++) {
        bool chg = false;
        for (int b = (int)nb - 1; b >= 0; b--) {
            uint16_t og = 0u, ox = 0u;
            uint16_t s0 = sc.bb_succ0[b], s1 = sc.bb_succ1[b];
            if (s0 < nb) { og |= sc.bb_in_gp[s0]; ox |= sc.bb_in_xmm[s0]; }
            if (s1 < nb) { og |= sc.bb_in_gp[s1]; ox |= sc.bb_in_xmm[s1]; }
            uint16_t ig = (uint16_t)(sc.bb_use_gp[b]  | (og & ~sc.bb_def_gp[b]));
            uint16_t ix = (uint16_t)(sc.bb_use_xmm[b] | (ox & ~sc.bb_def_xmm[b]));
            if (og != sc.bb_out_gp[b] || ig != sc.bb_in_gp[b] ||
                ox != sc.bb_out_xmm[b] || ix != sc.bb_in_xmm[b]) {
                sc.bb_out_gp[b]  = og;
                sc.bb_in_gp[b]   = ig;
                sc.bb_out_xmm[b] = ox;
                sc.bb_in_xmm[b]  = ix;
                chg = true;
            }
        }
        if (!chg) break;
    }
    return true;
}

// ============================================================
// Helper: Check if an instruction is forbidden inside a vectorizable loop
// ============================================================
__device__ __forceinline__ bool op_forbidden_in_vec_body(const IrOp& o) {
    if ((o.flags & 0x30u) != 0u) return true; // %gs / %fs segment override
    switch (o.op) {
        case IR_JMP: case IR_JCC: case IR_CALL_SYM: case IR_CALL_R64:
        case IR_RET: case IR_LEAVE: case IR_UD2: case IR_PROLOGUE_SUB_RSP:
        case IR_INLINE_ASM: case IR_ASM_BARRIER: case IR_RAW_BYTES:
        case IR_MFENCE: case IR_XCHG_MR: case IR_LOCK_XADD_MR: case IR_LOCK_CMPXCHG_MR:
        case IR_REP_MOVSB: case IR_REP_STOSB:
        case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
        case IR_JTABLE_JMP: case IR_JTABLE_TARGET:
            return true;
        default:
            if (o.op >= IR_VZEROUPPER) return true; // already vectorized!
            return false;
    }
}

// ============================================================
// Step 1: Recognize 1x Counted Inner Loop [H .. B] + Optional Case-B Unrolled Loop
// ============================================================
__device__ __noinline__ bool match_1x_counted_loop(
    const IrOp* ops, uint32_t n, uint32_t B, LoopDesc& ld)
{
    if (ops[B].op != IR_JMP) return false;
    uint32_t H = (uint32_t)ops[B].imm;
    if (H >= B || B - H < 6u || B - H > 440u || B + 1u >= n) return false;
    // Prevent re-vectorizing a scalar tail already preceded by AVX2/VEX ops (with or without VZEROUPPER)
    for (int32_t k = (int32_t)H - 1; k >= 0 && k >= (int32_t)H - 16; k--) {
        if (ops[k].op >= IR_VZEROUPPER) return false;
        if (ops[k].op == IR_JCC && (uint32_t)ops[k].imm < (uint32_t)k) {
            uint32_t uh = (uint32_t)ops[k].imm;
            for (uint32_t u = uh; u < (uint32_t)k; u++) {
                if (ops[u].op >= IR_VZEROUPPER) return false;
            }
            break;
        }
        if ((ops[k].flags & 1u) != 0u) break;
    }

    // 1. Find the single loop-exit JCC near H (H .. H+5) targeting B+1
    uint32_t jcc_idx = UINT32_MAX;
    uint32_t exit_tgt = B + 1u;
    for (uint32_t k = H; k < B && k <= H + 5u; k++) {
        if (ops[k].op == IR_JCC) {
            if ((uint32_t)ops[k].imm == exit_tgt) { jcc_idx = k; break; }
            return false;
        }
        if (op_forbidden_in_vec_body(ops[k])) return false;
    }
    if (jcc_idx == UINT32_MAX || jcc_idx <= H) return false;

    // Verify no forbidden ops in body (jcc_idx+1 .. B-1), and no internal branch targets in (H .. B]
    for (uint32_t k = H + 1u; k <= B; k++) {
        if ((ops[k].flags & 1u) != 0u) return false;
    }
    for (uint32_t k = jcc_idx + 1u; k < B; k++) {
        if (op_forbidden_in_vec_body(ops[k])) return false;
    }

    // 2. Match +1 step on iv_reg immediately before B (including post-R2-C IR_MOV_RR32 & trailing copy!)
    auto is_gp_mv = [](uint8_t op) -> bool {
        return op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR;
    };
    uint8_t iv_reg = NO_REG;
    uint8_t step_tmp_reg = NO_REG;
    bool step_used_mov32 = false;
    uint32_t step_start = B;
    if (B >= jcc_idx + 4u &&
        ops[B - 3u].op == IR_LEA && ops[B - 3u].imm == 1ULL &&
        (ops[B - 2u].op == IR_MOVSXD_RR || ops[B - 2u].op == IR_MOV_RR32) &&
        ops[B - 2u].r1 == ops[B - 3u].r1 && ops[B - 2u].r2 == ops[B - 3u].r1 &&
        is_gp_mv(ops[B - 1u].op) &&
        ops[B - 1u].r1 == ops[B - 3u].r2 && ops[B - 1u].r2 == ops[B - 3u].r1) {
        iv_reg = ops[B - 3u].r2;
        step_tmp_reg = (ops[B - 3u].r1 != iv_reg) ? ops[B - 3u].r1 : NO_REG;
        step_used_mov32 = (ops[B - 2u].op == IR_MOV_RR32 || ops[B - 1u].op == IR_MOV_RR32);
        step_start = B - 3u;
    } else if (B >= jcc_idx + 4u &&
               is_gp_mv(ops[B - 3u].op) && ops[B - 3u].r1 < 16u && ops[B - 3u].r2 < 16u &&
               (ops[B - 2u].op == IR_ADD_RI64 || ops[B - 2u].op == IR_ADD_RI32) &&
               ops[B - 2u].r1 == ops[B - 3u].r1 && ops[B - 2u].imm == 1ULL &&
               is_gp_mv(ops[B - 1u].op) &&
               ops[B - 1u].r1 == ops[B - 3u].r2 && ops[B - 1u].r2 == ops[B - 3u].r1) {
        // Post-R2-C canonical 3-op step: MOV_RR32 tmp, iv; ADD_RI64 tmp, 1; MOV_RR32 iv, tmp
        iv_reg = ops[B - 3u].r2;
        step_tmp_reg = (ops[B - 3u].r1 != iv_reg) ? ops[B - 3u].r1 : NO_REG;
        step_used_mov32 = (ops[B - 3u].op == IR_MOV_RR32 || ops[B - 1u].op == IR_MOV_RR32);
        step_start = B - 3u;
    } else if (B >= jcc_idx + 3u &&
               ops[B - 2u].op == IR_LEA && ops[B - 2u].imm == 1ULL &&
               is_gp_mv(ops[B - 1u].op) &&
               ops[B - 1u].r1 == ops[B - 2u].r2 && ops[B - 1u].r2 == ops[B - 2u].r1) {
        iv_reg = ops[B - 2u].r2;
        step_tmp_reg = (ops[B - 2u].r1 != iv_reg) ? ops[B - 2u].r1 : NO_REG;
        step_used_mov32 = (ops[B - 1u].op == IR_MOV_RR32);
        step_start = B - 2u;
    } else if (B >= jcc_idx + 3u &&
               (ops[B - 2u].op == IR_ADD_RI32 || ops[B - 2u].op == IR_ADD_RI64) && ops[B - 2u].imm == 1ULL &&
               is_gp_mv(ops[B - 1u].op) && ops[B - 1u].r2 == ops[B - 2u].r1) {
        // Handles both `ADD iv, 1; MOVSXD/MOV32 iv, iv` AND `ADD iv, 1; MOV tmp, iv` (e.g. XXH3_accumulate_scalar!)
        iv_reg = ops[B - 2u].r1;
        step_tmp_reg = (ops[B - 1u].r1 != iv_reg) ? ops[B - 1u].r1 : NO_REG;
        step_used_mov32 = (ops[B - 1u].op == IR_MOV_RR32 && ops[B - 1u].r1 == iv_reg);
        step_start = B - 2u;
    } else if (B >= jcc_idx + 2u &&
               (ops[B - 1u].op == IR_ADD_RI64 || ops[B - 1u].op == IR_ADD_RI32) && ops[B - 1u].imm == 1ULL) {
        iv_reg = ops[B - 1u].r1;
        step_start = B - 1u;
    } else if (B >= jcc_idx + 2u &&
               ops[B - 1u].op == IR_LEA && ops[B - 1u].r1 == ops[B - 1u].r2 && ops[B - 1u].imm == 1ULL) {
        iv_reg = ops[B - 1u].r1;
        step_start = B - 1u;
    } else if (B >= jcc_idx + 5u &&
               is_gp_mv(ops[B - 4u].op) &&
               (ops[B - 3u].op == IR_ADD_RI64 || ops[B - 3u].op == IR_ADD_RI32) &&
               ops[B - 3u].r1 == ops[B - 4u].r1 && ops[B - 3u].imm == 1ULL &&
               (ops[B - 2u].op == IR_MOVSXD_RR || ops[B - 2u].op == IR_MOV_RR32) &&
               ops[B - 2u].r1 == ops[B - 4u].r1 && ops[B - 2u].r2 == ops[B - 4u].r1 &&
               is_gp_mv(ops[B - 1u].op) && ops[B - 1u].r1 == ops[B - 4u].r2 && ops[B - 1u].r2 == ops[B - 4u].r1) {
        iv_reg = ops[B - 4u].r2;
        step_tmp_reg = (ops[B - 4u].r1 != iv_reg) ? ops[B - 4u].r1 : NO_REG;
        step_used_mov32 = (ops[B - 4u].op == IR_MOV_RR32 || ops[B - 2u].op == IR_MOV_RR32 || ops[B - 1u].op == IR_MOV_RR32);
        step_start = B - 4u;
    }
    if (iv_reg >= 16u || iv_reg == RSP || iv_reg == RBP) return false;
    if (step_start <= jcc_idx + 1u) return false;

    // 3. Parse header compare at ops[jcc_idx - 1]
    const IrOp& cmp_op = ops[jcc_idx - 1u];
    uint8_t cc = ops[jcc_idx].r1;
    uint8_t is_32bit = 0u, is_unsigned = 0u, is_inclusive = 0u;
    if (cc == CC_GE)      { is_unsigned = 0u; is_inclusive = 0u; }
    else if (cc == CC_AE) { is_unsigned = 1u; is_inclusive = 0u; }
    else if (cc == CC_G)  { is_unsigned = 0u; is_inclusive = 1u; }
    else if (cc == CC_A)  { is_unsigned = 1u; is_inclusive = 1u; }
    else return false;

    // Track copies & constant offsets inside [H .. jcc_idx - 2] (e.g. `x < w - 1`)
    uint8_t copy_of[16];
    int32_t rbp_src[16];
    uint8_t rbp_w[16];
    int32_t reg_off[16];
    for (uint8_t r = 0u; r < 16u; r++) { copy_of[r] = r; rbp_src[r] = 0; rbp_w[r] = 0u; reg_off[r] = 0; }
    for (uint32_t k = H; k + 1u < jcc_idx; k++) {
        const IrOp& o = ops[k];
        if (o.op == IR_NOP) continue;
        if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) && o.r1 < 16u && o.r2 < 16u) {
            copy_of[o.r1] = copy_of[o.r2];
            rbp_w[o.r1]   = rbp_w[o.r2];
            rbp_src[o.r1] = rbp_src[o.r2];
            reg_off[o.r1] = reg_off[o.r2];
        } else if ((o.op == IR_MOVSXD_RM || o.op == IR_MOV_RM32) && o.r2 == RBP && o.r1 < 16u) {
            copy_of[o.r1] = NO_REG;
            rbp_w[o.r1]   = 4u;
            rbp_src[o.r1] = (int32_t)(int64_t)o.imm;
            reg_off[o.r1] = 0;
        } else if (o.op == IR_MOV_RM64 && o.r2 == RBP && o.r1 < 16u) {
            copy_of[o.r1] = NO_REG;
            rbp_w[o.r1]   = 8u;
            rbp_src[o.r1] = (int32_t)(int64_t)o.imm;
            reg_off[o.r1] = 0;
        } else if ((o.op == IR_ADD_RI32 || o.op == IR_SUB_RI32 || o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64) &&
                   o.r1 < 16u && o.r1 != iv_reg && copy_of[o.r1] != iv_reg) {
            int64_t d = (int64_t)(int32_t)(int64_t)o.imm;
            if (o.op == IR_SUB_RI32 || o.op == IR_SUB_RI64) d = -d;
            int64_t no = (int64_t)reg_off[o.r1] + d;
            if (no < -64LL || no > 64LL) return false;
            reg_off[o.r1] = (int32_t)no;
        } else if (o.op == IR_LEA && o.r1 < 16u && o.r2 < 16u && o.r2 != RBP && copy_of[o.r2] != iv_reg) {
            int64_t no = (int64_t)reg_off[o.r2] + (int64_t)(int32_t)(int64_t)o.imm;
            if (no < -64LL || no > 64LL) return false;
            copy_of[o.r1] = copy_of[o.r2];
            rbp_w[o.r1]   = rbp_w[o.r2];
            rbp_src[o.r1] = rbp_src[o.r2];
            reg_off[o.r1] = (int32_t)no;
        } else {
            return false;
        }
    }

    uint8_t bound_kind = 0u, bound_reg = NO_REG;
    int32_t bound_off = 0;
    int64_t bound_imm = 0;
    if (cmp_op.op == IR_CMP_RI32 || cmp_op.op == IR_CMP_RI64) {
        is_32bit = (cmp_op.op == IR_CMP_RI32) ? 1u : 0u;
        if (cmp_op.r1 >= 16u || copy_of[cmp_op.r1] != iv_reg || reg_off[cmp_op.r1] != 0) return false;
        bound_kind = 0u;
        bound_imm  = (int64_t)(int32_t)(int64_t)cmp_op.imm;
    } else if (cmp_op.op == IR_CMP_RR32 || cmp_op.op == IR_CMP_RR64) {
        is_32bit = (cmp_op.op == IR_CMP_RR32) ? 1u : 0u;
        if (cmp_op.r1 >= 16u || cmp_op.r2 >= 16u) return false;
        if (copy_of[cmp_op.r1] != iv_reg || reg_off[cmp_op.r1] != 0) return false;
        if (reg_off[cmp_op.r2] != 0 && is_unsigned) return false;
        bound_off = reg_off[cmp_op.r2];
        if (copy_of[cmp_op.r2] < 16u && copy_of[cmp_op.r2] != iv_reg &&
            copy_of[cmp_op.r2] != RSP && copy_of[cmp_op.r2] != RBP) {
            bound_kind = 1u;
            bound_reg  = copy_of[cmp_op.r2];
        } else if (rbp_w[cmp_op.r2] == 4u) {
            bound_kind = 2u;
            bound_imm  = rbp_src[cmp_op.r2];
        } else if (rbp_w[cmp_op.r2] == 8u) {
            bound_kind = 3u;
            bound_imm  = rbp_src[cmp_op.r2];
        } else {
            return false;
        }
    } else {
        return false;
    }
    if (step_used_mov32 && !is_32bit) return false;
    if (bound_kind == 1u && step_tmp_reg == bound_reg) return false;

    // Verify iv_reg and bound_reg are NOT modified inside body [jcc_idx+1 .. step_start-1]
    uint16_t iv_bit  = (uint16_t)(1u << iv_reg);
    uint16_t bnd_bit = (bound_kind == 1u) ? (uint16_t)(1u << bound_reg) : 0u;
    for (uint32_t k = jcc_idx + 1u; k < step_start; k++) {
        SimdOpEff ef = simd_op_effects(ops[k]);
        if ((ef.gd & (iv_bit | bnd_bit)) != 0u) return false;
        if ((bound_kind == 2u || bound_kind == 3u) &&
            (ops[k].op == IR_MOV_MR64 || ops[k].op == IR_MOV_MR32 || ops[k].op == IR_MOV_MR16 || ops[k].op == IR_MOV_MR8) &&
            ops[k].r1 == RBP && (int64_t)(int32_t)(int64_t)ops[k].imm == bound_imm) {
            return false;
        }
    }

    ld.H             = H;
    ld.body_start    = jcc_idx + 1u;
    ld.step_start    = step_start;
    ld.B             = B;
    ld.exit_tgt      = exit_tgt;
    ld.replace_start = H;
    ld.replace_end   = H;
    ld.is_case_b     = 0u;
    ld.iv_reg        = iv_reg;
    ld.step_tmp_reg  = step_tmp_reg;
    ld.is_32bit      = is_32bit;
    ld.is_unsigned   = is_unsigned;
    ld.is_inclusive  = is_inclusive;
    ld.bound_kind    = bound_kind;
    ld.bound_reg     = bound_reg;
    ld.bound_off     = bound_off;
    ld.bound_imm     = bound_imm;

    // 4. Optional Case B: check if ops[jcc_u] (H-1 or skipping a <=5-op multi-acc merge!) is an unrolled main loop (stride 2 or 4)
    uint32_t jcc_u = UINT32_MAX;
    if (H >= 6u) {
        if (ops[H - 1u].op == IR_JCC) {
            jcc_u = H - 1u;
        } else {
            for (uint32_t back = 1u; back <= 5u && H > back + 5u; back++) {
                const IrOp& mo = ops[H - back];
                if ((mo.flags & 1u) != 0u) break;
                uint8_t mop = mo.op;
                if (mop == IR_JCC) { jcc_u = H - back; break; }
                if (mop != IR_MOV_RR64 && mop != IR_MOV_RR32 && mop != IR_MOVSXD_RR &&
                    mop != IR_ADD_RR32 && mop != IR_ADD_RR64 &&
                    mop != IR_XOR_RR32 && mop != IR_XOR_RR64 &&
                    mop != IR_OR_RR32  && mop != IR_OR_RR64  &&
                    mop != IR_AND_RR32 && mop != IR_AND_RR64 && mop != IR_NOP) {
                    break;
                }
            }
        }
    }
    if (jcc_u != UINT32_MAX) {
        uint8_t ucc = ops[jcc_u].r1;
        uint32_t uhdr = (uint32_t)ops[jcc_u].imm;
        bool cc_ok = is_unsigned ? (ucc == CC_BE || ucc == CC_B) : (ucc == CC_LE || ucc == CC_L);
        if (cc_ok && uhdr < jcc_u - 4u && (H - uhdr) <= 420u) {
            bool ok = true;
            for (uint32_t k = uhdr + 1u; k < H; k++) {
                if ((ops[k].flags & 1u) != 0u) { ok = false; break; }
            }
            for (uint32_t k = uhdr; k < jcc_u && ok; k++) {
                if (op_forbidden_in_vec_body(ops[k])) ok = false;
            }
            // Find stride increment on iv_reg near end of unrolled loop (jcc_u-5 .. jcc_u-1)
            uint32_t stride = 0u;
            if (ok) {
                for (uint32_t k = (jcc_u > uhdr + 5u ? jcc_u - 5u : uhdr); k < jcc_u; k++) {
                    const IrOp& o = ops[k];
                    if ((o.op == IR_ADD_RI32 || o.op == IR_ADD_RI64) && o.r1 == iv_reg &&
                        (o.imm == 2ULL || o.imm == 4ULL)) {
                        stride = (uint32_t)o.imm;
                        break;
                    }
                    if (o.op == IR_LEA && o.r1 == iv_reg && o.r2 == iv_reg &&
                        (o.imm == 2ULL || o.imm == 4ULL)) {
                        stride = (uint32_t)o.imm;
                        break;
                    }
                }
            }
            if (ok && (stride == 2u || stride == 4u)) {
                // Verify non-RBP store counts match stride * tail_store_count (ignore local [RBP-d] spills in 4x body!)
                uint32_t tail_st[6] = {}, unr_st[6] = {};
                auto st_bucket = [](const IrOp& o) -> int {
                    if (o.r1 == RBP) return -1;
                    if (o.op == IR_MOVSD_MX) return 0;
                    if (o.op == IR_MOVSS_MX) return 1;
                    if (o.op == IR_MOV_MR32) return 2;
                    if (o.op == IR_MOV_MR64) return 3;
                    if (o.op == IR_MOV_MR16) return 4;
                    if (o.op == IR_MOV_MR8)  return 5;
                    return -1;
                };
                uint32_t tail_tot_st = 0u, unr_tot_st = 0u;
                uint32_t tail_mulsd = 0u, tail_addsd = 0u, unr_mulsd = 0u, unr_addsd = 0u;
                uint32_t tail_imul = 0u, unr_imul = 0u;
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    int b = st_bucket(ops[k]);
                    if (b >= 0) { tail_st[b]++; tail_tot_st++; }
                    if (ops[k].op == IR_MULSD) tail_mulsd++;
                    if (ops[k].op == IR_ADDSD) tail_addsd++;
                    if (ops[k].op == IR_IMUL_RR32 || ops[k].op == IR_IMUL_RR64) tail_imul++;
                }
                for (uint32_t k = uhdr; k < jcc_u; k++) {
                    int b = st_bucket(ops[k]);
                    if (b >= 0) { unr_st[b]++; unr_tot_st++; }
                    if (ops[k].op == IR_MULSD) unr_mulsd++;
                    if (ops[k].op == IR_ADDSD) unr_addsd++;
                    if (ops[k].op == IR_IMUL_RR32 || ops[k].op == IR_IMUL_RR64) unr_imul++;
                }
                bool match = false;
                if (tail_tot_st > 0u && jcc_u == H - 1u) {
                    match = true;
                    for (int b = 0; b < 6; b++) {
                        if (unr_st[b] != tail_st[b] * stride) match = false;
                    }
                } else if (unr_tot_st == 0u && tail_mulsd > 0u && tail_addsd > 0u &&
                           unr_mulsd == tail_mulsd * stride && unr_addsd == tail_addsd * stride &&
                           jcc_u == H - 1u) {
                    match = true;
                } else if (unr_tot_st == 0u && tail_tot_st == 0u && tail_imul > 0u &&
                           unr_imul == tail_imul * stride) {
                    match = true;
                }
                if (match) {
                    ld.replace_start = uhdr;
                    ld.replace_end   = H;
                    ld.is_case_b     = 1u;
                }
            }
        }
    }
    return true;
}

// ============================================================
// Step 2: Symbolic Abstract-Interpretation DAG Builder
// ============================================================
struct VecAnalysis {
    uint16_t n_nodes;
    uint8_t  n_pgs;
    uint8_t  n_stores;
    uint8_t  vf;           // 4, 8, or 32
    uint8_t  has_red;
    uint8_t  red_reg;
    uint8_t  red_op;       // VOP_ADD or VOP_XOR
    uint8_t  red_et;       // ET_I32 or ET_I64
    uint8_t  is_pure_u8;   // 1 if pure 32-byte/iter uint8 bitwise/add/sub loop
    uint8_t  has_narrow_u8;  // 1 if any store has store_w == 1 (when !is_pure_u8)
    uint8_t  has_narrow_u16; // 1 if any store has store_w == 2
    uint8_t  clamp_lo;       // minimum iv for interior clamped-index vectorization (e.g. 2 for x-2)
    uint8_t  clamp_hi;       // margin before bound_excl for interior clamped-index vectorization (e.g. 2 for x+2)
    uint8_t  has_pair32_load;// 1 if any stride-8 u32 pair load (LD_PAIR32_LO / LD_PAIR32_HI)
    uint16_t red_val_node;
    uint16_t body_gp_def;
    uint16_t body_xmm_def;
    uint16_t body_xmm_in;  // XMM regs read before write in body (ro live-ins!)
    uint16_t body_gp_in;   // GP regs read before write in body
};
static_assert(sizeof(VecAnalysis) <= 64u, "VecAnalysis must fit in SimdWorkerScratch::pad_va");

__device__ __noinline__ bool build_vec_dag(
    const IrOp* ops, uint32_t cur_n, const LoopDesc& ld, uint32_t cfl,
    SimdWorkerScratch& sc, VecAnalysis& va)
{
    va = {};
    const bool wrapv = (cfl & CF_WRAPV) != 0u;

    // 1. Scan body for modified GP/XMM regs and modified [rbp+disp] slots
    uint16_t body_gd = 0u, body_xd = 0u;
    int32_t  mod_rbp[16];
    uint32_t n_mod_rbp = 0u;
    bool     spills_private = true;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        if ((o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
             o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) && o.r1 == RBP) {
            int32_t d = (int32_t)(int64_t)o.imm;
            if (o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 || d > -8 || (d & 3) != 0) {
                spills_private = false;
            }
            bool dup = false;
            for (uint32_t s = 0u; s < n_mod_rbp; s++) {
                if (mod_rbp[s] == d) { dup = true; break; }
            }
            if (!dup) {
                if (n_mod_rbp < 16u) mod_rbp[n_mod_rbp++] = d;
                else return false;
            }
        }
    }
    va.body_gp_def  = body_gd;
    va.body_xmm_def = body_xd;

    auto is_rbp_mod = [&](int32_t disp) -> bool {
        for (uint32_t i = 0u; i < n_mod_rbp; i++) {
            int32_t d = mod_rbp[i];
            if (disp >= d - 7 && disp <= d + 7) return true;
        }
        return false;
    };

    // Check if modified [rbp+disp] slots are strictly iteration-private SSA temporaries:
    // - pairwise non-overlapping (>= 8 bytes apart),
    // - zero address-taken RBP (`IR_LEA`/`IR_LEA_SIB`/`IR_MOV_RR64` from RBP) anywhere in the function,
    // - zero accesses to [d-7..d+7] anywhere outside [ld.replace_start .. ld.B] or in header/step.
    if (n_mod_rbp > 0u && spills_private) {
        for (uint32_t i = 0u; i < n_mod_rbp && spills_private; i++) {
            for (uint32_t j = i + 1u; j < n_mod_rbp; j++) {
                int32_t diff = mod_rbp[i] - mod_rbp[j];
                if (diff > -8 && diff < 8) { spills_private = false; break; }
            }
        }
        for (uint32_t k = 0u; k < cur_n && spills_private; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP || o.op == IR_LEAVE) continue;
            if (k <= 2u && o.op == IR_MOV_RR64 && o.r1 == RBP && o.r2 == RSP) continue;
            if (o.op == IR_LEA && o.r2 == RBP) {
                if (o.aux == 0u) {
                    spills_private = false;
                    break;
                }
                int32_t lea_d = (int32_t)(int64_t)o.imm;
                int32_t lea_sz = (int32_t)o.aux;
                for (uint32_t s = 0u; s < n_mod_rbp; s++) {
                    if (mod_rbp[s] < lea_d + lea_sz && lea_d < mod_rbp[s] + 8) {
                        spills_private = false;
                        break;
                    }
                }
                if (!spills_private) break;
            } else if ((o.op == IR_LEA_SIB && (o.r2 == RBP || (o.aux & 0xFFu) == RBP)) ||
                       (o.op == IR_MOV_RR64 && o.r2 == RBP)) {
                spills_private = false;
                break;
            }
            bool in_replaced_loop = (k >= ld.replace_start && k < ld.H) ||
                                    (k >= ld.body_start && k < ld.step_start);
            if (!in_replaced_loop) {
                if (o.r1 == RBP || o.r2 == RBP) {
                    int32_t disp = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(disp)) { spills_private = false; break; }
                }
            }
        }
    }

    uint16_t rbp_spill_node[16];
    uint8_t  rbp_spill_et[16];
    for (uint32_t s = 0u; s < 16u; s++) {
        rbp_spill_node[s] = INVALID_NODE;
        rbp_spill_et[s]   = ET_NONE;
    }
    auto find_spill_slot = [&](int32_t d) -> int {
        for (uint32_t s = 0u; s < n_mod_rbp; s++) {
            if (mod_rbp[s] == d) return (int)s;
        }
        return -1;
    };

    auto add_node = [&](uint8_t kind, uint8_t et = ET_NONE, uint8_t r1 = 0u,
                        uint16_t lhs = INVALID_NODE, uint16_t rhs = INVALID_NODE,
                        int32_t disp = 0, uint64_t imm = 0ULL) -> uint16_t {
        // Simple CSE for constants, invariant loads, and store-free vector loads
        if (kind == DK_CONST || kind == DK_CONST_FP ||
            kind == DK_INV_GP || kind == DK_INV_XMM ||
            kind == DK_INV_XMM_GP64 || kind == DK_INV_XMM_GP32 ||
            kind == DK_INV_RBP_64 || kind == DK_INV_RBP_32 ||
            kind == DK_INV_RBP_F64 || kind == DK_INV_RBP_F32 ||
            kind == DK_INV_RBP_ZX8 || kind == DK_INV_RBP_SX8 ||
            kind == DK_INV_RBP_ZX16 || kind == DK_INV_RBP_SX16 ||
            kind == DK_INV_LEA_RBP || kind == DK_IV || kind == DK_SCALED_IV ||
            kind == DK_AFFINE_IDX || kind == DK_BOUND_OFF ||
            (kind == DK_VEC_LOAD && r1 < va.n_pgs && sc.pgs[r1].has_store == 0u)) {
            for (uint16_t i = 0u; i < va.n_nodes; i++) {
                const DagNode& d = sc.dag[i];
                if (d.kind == kind && d.et == et && d.r1 == r1 && d.disp == disp && d.imm == imm) return i;
            }
        }
        if (va.n_nodes >= MAX_DAG_NODES) return INVALID_NODE;
        uint16_t id = va.n_nodes++;
        DagNode& d = sc.dag[id];
        d.kind      = kind;
        d.et        = et;
        d.r1        = r1;
        d.vreg      = NO_REG;
        d.vreg2     = NO_REG;
        d.lhs       = lhs;
        d.rhs       = rhs;
        d.third     = INVALID_NODE;
        d.use_cnt   = 0u;
        d.last_use  = 0u;
        d.disp      = disp;
        d.imm       = imm;
        d.hoisted   = 0u;
        d.is_needed = 0u;
        return id;
    };

    auto get_or_add_pg = [&](uint8_t bk, uint8_t breg, int32_t bdisp, uint8_t inv_idx, uint8_t sc_sh) -> uint8_t {
        for (uint8_t i = 0u; i < va.n_pgs; i++) {
            const PtrGroup& p = sc.pgs[i];
            if (p.base_kind == bk && p.base_reg == breg && p.base_disp == bdisp &&
                p.inv_idx_reg == inv_idx && p.scale_shift == sc_sh) {
                return i;
            }
        }
        if (va.n_pgs >= MAX_PTR_GROUPS) return NO_REG;
        uint8_t id = va.n_pgs++;
        PtrGroup& p = sc.pgs[id];
        p.base_kind        = bk;
        p.base_reg         = breg;
        p.base_disp        = bdisp;
        p.inv_idx_reg      = inv_idx;
        p.scale_shift      = sc_sh;
        p.min_disp         = 0x7FFFFFFF;
        p.max_disp         = -0x7FFFFFFF;
        p.first_store_disp = 0;
        p.has_load         = 0u;
        p.has_store        = 0u;
        p.multi_disp       = 0u;
        p.hoist_gp         = NO_REG;
        return id;
    };

    // Initialize symbolic register states
    uint16_t gp[16], xm[16];
    uint16_t stk[8];
    uint32_t sp_depth = 0u;
    uint16_t iv_node = add_node(DK_IV, ld.is_32bit ? ET_I32 : ET_I64, ld.iv_reg);
    for (uint8_t r = 0u; r < 16u; r++) {
        if (r == ld.iv_reg) {
            gp[r] = iv_node;
        } else if ((body_gd & (1u << r)) == 0u) {
            gp[r] = add_node(DK_INV_GP, ET_NONE, r);
        } else {
            // Potentially an associative reduction accumulator (read-modify-write)
            gp[r] = add_node(DK_RED_IN, ET_NONE, r);
        }
        if ((body_xd & (1u << r)) == 0u) {
            xm[r] = add_node(DK_INV_XMM, ET_NONE, r);
        } else {
            xm[r] = INVALID_NODE;
        }
    }
    // Propagate header copies of `iv_reg` (e.g. `MOV r_tmp, iv; CMP r_tmp, bound; JCC`
    // where the loop body immediately reuses `r_tmp` as `iv` before overwriting it!)
    for (uint32_t k = ld.H; k + 1u < ld.body_start; k++) {
        const IrOp& ho = ops[k];
        if ((ho.op == IR_MOV_RR64 || ho.op == IR_MOV_RR32 || ho.op == IR_MOVSXD_RR) &&
            ho.r1 < 16u && ho.r2 < 16u && ho.r1 != ld.iv_reg) {
            if (gp[ho.r2] == iv_node) {
                gp[ho.r1] = iv_node;
                body_gd |= (uint16_t)(1u << ho.r1);
            } else {
                gp[ho.r1] = INVALID_NODE;
            }
        } else {
            SimdOpEff hef = simd_op_effects(ho);
            uint16_t hgd = hef.gd;
            while (hgd) {
                uint8_t hr = (uint8_t)(__ffs((int)hgd) - 1);
                hgd &= (uint16_t)(hgd - 1u);
                if (hr != ld.iv_reg) gp[hr] = INVALID_NODE;
            }
        }
    }
    va.body_gp_def = body_gd;

    auto is_vec_or_scalar_ok = [&](uint16_t nid, uint8_t req_et) -> bool {
        if (nid == INVALID_NODE) return false;
        const DagNode& d = sc.dag[nid];
        if (d.kind == DK_VEC_LOAD || d.kind == DK_VEC_OP || d.kind == DK_VEC_SDIV_POW2) {
            return d.et == req_et;
        }
        if (req_et == ET_F64) {
            return d.kind == DK_INV_XMM || d.kind == DK_INV_RBP_F64 || (d.kind == DK_CONST_FP && d.et == ET_F64);
        }
        if (req_et == ET_F32) {
            return d.kind == DK_INV_XMM || d.kind == DK_INV_RBP_F32 || (d.kind == DK_CONST_FP && d.et == ET_F32);
        }
        if (req_et == ET_I32) {
            return d.kind == DK_INV_GP || d.kind == DK_INV_XMM_GP32 || d.kind == DK_INV_XMM_GP64 ||
                   d.kind == DK_INV_RBP_32 ||
                   d.kind == DK_INV_RBP_ZX8 || d.kind == DK_INV_RBP_SX8 ||
                   d.kind == DK_INV_RBP_ZX16 || d.kind == DK_INV_RBP_SX16 ||
                   d.kind == DK_CONST;
        }
        if (req_et == ET_I64) {
            return d.kind == DK_INV_GP || d.kind == DK_INV_XMM_GP64 || d.kind == DK_INV_RBP_64 || d.kind == DK_CONST;
        }
        return false;
    };

    auto is_vector_node = [&](uint16_t nid) -> bool {
        if (nid == INVALID_NODE) return false;
        uint8_t k = sc.dag[nid].kind;
        return k == DK_VEC_LOAD || k == DK_VEC_OP || k == DK_VEC_SDIV_POW2;
    };

    auto make_addr = [&](uint16_t base_n, uint16_t idx_n, uint8_t sc_sh, int32_t disp) -> uint16_t {
        if (base_n == INVALID_NODE || idx_n == INVALID_NODE) return INVALID_NODE;
        if (sc_sh > 3u) return INVALID_NODE;
        const DagNode& bn = sc.dag[base_n];
        uint8_t bk = 0u, breg = NO_REG;
        int32_t bdisp = 0;
        if (bn.kind == DK_INV_GP)             { bk = PB_GP;      breg = bn.r1; }
        else if (bn.kind == DK_INV_XMM_GP64)  { bk = PB_XMM_PTR; breg = bn.r1; }
        else if (bn.kind == DK_INV_RBP_64)    { bk = PB_RBP_MEM; bdisp = (int32_t)bn.imm; }
        else if (bn.kind == DK_INV_LEA_RBP)   { bk = PB_RBP_LEA; bdisp = (int32_t)bn.imm; }
        else return INVALID_NODE;

        const DagNode& in = sc.dag[idx_n];
        uint8_t eff_sc = sc_sh;
        uint8_t inv_idx = NO_REG;
        int32_t elem_off = 0;
        int32_t extra_byte_off = 0;
        if (in.kind == DK_IV) {
            inv_idx = NO_REG; elem_off = 0;
        } else if (in.kind == DK_SCALED_IV) {
            if (sc_sh != 0u || in.r1 < 1u || in.r1 > 3u) return INVALID_NODE;
            eff_sc = in.r1;
            inv_idx = NO_REG; elem_off = 0; extra_byte_off = in.disp;
        } else if (in.kind == DK_AFFINE_IDX) {
            if (in.r1 != NO_REG && wrapv && ld.is_32bit) return INVALID_NODE;
            inv_idx = in.r1; elem_off = in.disp;
        } else {
            return INVALID_NODE;
        }
        int64_t tot_disp = (int64_t)disp + (int64_t)extra_byte_off + ((int64_t)elem_off << eff_sc);
        if (tot_disp < -32768LL || tot_disp > 32767LL) return INVALID_NODE;
        uint8_t pg = get_or_add_pg(bk, breg, bdisp, inv_idx, eff_sc);
        if (pg == NO_REG) return INVALID_NODE;
        return add_node(DK_ADDR, ET_NONE, pg, INVALID_NODE, INVALID_NODE, (int32_t)tot_disp, eff_sc);
    };

    // Detect signed-div-by-pow2 pattern: `r_tmp = x; sar64 r_tmp, 63; shr64 r_tmp, 64-k; add64 x, r_tmp; sar64 x, k`
    uint16_t sdiv_src[16];
    uint8_t  sdiv_k[16];
    for (int r = 0; r < 16; r++) { sdiv_src[r] = INVALID_NODE; sdiv_k[r] = 0u; }

    // Track last 32-bit compare for CMOV -> VPMINSD/VPMAXSD/VPMINUD/VPMAXUD/VPABSD vectorization
    bool     cmp_valid = false;
    uint16_t cmp_lhs   = INVALID_NODE;
    uint16_t cmp_rhs   = INVALID_NODE;

    auto mark_read_gp = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) va.body_gp_in |= (uint16_t)(1u << r);
    };
    auto mark_read_xmm = [&](uint8_t r) {
        if (r < 16u && (body_xd & (1u << r)) == 0u) va.body_xmm_in |= (uint16_t)(1u << r);
    };

    // Symbolic execution of [body_start .. step_start - 1]
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        // Clear tracked compare flags on any op that clobbers EFLAGS (note: MOV_RI 0 encodes as XOR!)
        {
            uint8_t op = o.op;
            bool preserves_fl =
                op == IR_NOP || op == IR_PUSH || op == IR_POP ||
                op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 || op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16 ||
                ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.imm != 0ULL) ||
                op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16 ||
                op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                op == IR_MOVQ_RX || op == IR_MOVD_RX || op == IR_MOVQ_XR || op == IR_MOVD_XR ||
                op == IR_VMOVQ_RX || op == IR_VMOVD_RX || op == IR_VMOVQ_XR || op == IR_VMOVD_XR ||
                op == IR_LEA || op == IR_LEA_SIB || op == IR_NOT32 || op == IR_NOT64 ||
                op == IR_CMOVCC32 || op == IR_CMOVCC64 ||
                op == IR_CMP_RI32 || op == IR_CMP_RR32;
            if (!preserves_fl) cmp_valid = false;
        }
        switch (o.op) {
            case IR_NOP: break;
            case IR_PUSH: {
                if (sp_depth >= 8u || o.r1 >= 16u) return false;
                mark_read_gp(o.r1);
                stk[sp_depth++] = gp[o.r1];
                break;
            }
            case IR_POP: {
                if (sp_depth == 0u || o.r1 >= 16u) return false;
                gp[o.r1] = stk[--sp_depth];
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOV_RR64:
            case IR_MOV_RR32:
            case IR_MOVSXD_RR: {
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (o.op == IR_MOV_RR32 && sn != INVALID_NODE && is_vector_node(sn) && sc.dag[sn].et == ET_I64) {
                    return false; // 32-bit move truncates 64-bit vector lane!
                }
                gp[o.r1] = sn;
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOVZX_RR8:
            case IR_MOVZX_RR16:
            case IR_MOVSX_RR8:
            case IR_MOVSX_RR16: {
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (sn == INVALID_NODE) return false;
                if (sc.dag[sn].kind == DK_CONST) {
                    uint64_t v = sc.dag[sn].imm;
                    if (o.op == IR_MOVZX_RR8)       v = (uint64_t)(uint8_t)v;
                    else if (o.op == IR_MOVZX_RR16) v = (uint64_t)(uint16_t)v;
                    else if (o.op == IR_MOVSX_RR8)  v = (uint64_t)(int64_t)(int8_t)v;
                    else                            v = (uint64_t)(int64_t)(int16_t)v;
                    gp[o.r1] = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, v);
                } else if (is_vector_node(sn) && sc.dag[sn].et == ET_I32) {
                    if (o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16) {
                        uint64_t m = (o.op == IR_MOVZX_RR8) ? 0xFFULL : 0xFFFFULL;
                        uint16_t cn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, m);
                        gp[o.r1] = add_node(DK_VEC_OP, ET_I32, VOP_AND, sn, cn);
                    } else {
                        int32_t sh = (o.op == IR_MOVSX_RR8) ? 24 : 16;
                        uint16_t s1 = add_node(DK_VEC_OP, ET_I32, VOP_SHL_I, sn, INVALID_NODE, sh);
                        gp[o.r1] = add_node(DK_VEC_OP, ET_I32, VOP_SAR_I, s1, INVALID_NODE, sh);
                    }
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOVZX_RM8:
            case IR_MOVSX_RM8:
            case IR_MOVZX_RM16:
            case IR_MOVSX_RM16: {
                bool is8 = (o.op == IR_MOVZX_RM8 || o.op == IR_MOVSX_RM8);
                bool is_sx = (o.op == IR_MOVSX_RM8 || o.op == IR_MOVSX_RM16);
                uint64_t req_sc = is8 ? 0ULL : 1ULL;
                if (o.r2 == RBP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(d)) return false;
                    uint8_t dk = is8 ? (is_sx ? DK_INV_RBP_SX8 : DK_INV_RBP_ZX8)
                                     : (is_sx ? DK_INV_RBP_SX16 : DK_INV_RBP_ZX16);
                    gp[o.r1] = add_node(dk, ET_I32, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
                } else {
                    mark_read_gp(o.r2);
                    uint16_t an = gp[o.r2];
                    if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR) return false;
                    int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                    uint8_t pg = sc.dag[an].r1;
                    PtrGroup& p = sc.pgs[pg];
                    if (sc.dag[an].imm == req_sc) {
                        if (p.has_load && tot_d != p.min_disp) p.multi_disp = 1u;
                        if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                        p.has_load = 1u;
                        if (tot_d < p.min_disp) p.min_disp = tot_d;
                        if (tot_d > p.max_disp) p.max_disp = tot_d;
                        uint64_t lk = is8 ? (is_sx ? (uint64_t)LD_SX8 : (uint64_t)LD_ZX8)
                                          : (is_sx ? (uint64_t)LD_SX16 : (uint64_t)LD_ZX16);
                        gp[o.r1] = add_node(DK_VEC_LOAD, ET_I32, pg, INVALID_NODE, INVALID_NODE, tot_d, lk);
                    } else if (o.op == IR_MOVZX_RM8 && sc.dag[an].imm == 2ULL) {
                        // Stride-4 RGBA byte-channel load: load 8x u32 pixels and extract byte lane (tot_d & 3)!
                        int32_t ch = tot_d & 3;
                        int32_t pix_d = tot_d - ch;
                        if (p.has_load && pix_d != p.min_disp) p.multi_disp = 1u;
                        if (p.has_store && pix_d != p.first_store_disp) p.multi_disp = 1u;
                        p.has_load = 1u;
                        if (pix_d < p.min_disp) p.min_disp = pix_d;
                        if (pix_d > p.max_disp) p.max_disp = pix_d;
                        uint16_t px = add_node(DK_VEC_LOAD, ET_I32, pg, INVALID_NODE, INVALID_NODE, pix_d, (uint64_t)LD_NORM);
                        if (px == INVALID_NODE) return false;
                        uint16_t res = px;
                        if (ch > 0) res = add_node(DK_VEC_OP, ET_I32, VOP_SHR_I, res, INVALID_NODE, ch * 8);
                        if (ch < 3) {
                            uint16_t m255 = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, 0xFFULL);
                            res = add_node(DK_VEC_OP, ET_I32, VOP_AND, res, m255);
                        }
                        if (res == INVALID_NODE) return false;
                        gp[o.r1] = res;
                    } else {
                        return false;
                    }
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOV_RI64:
            case IR_MOV_RI32: {
                uint64_t val = (o.op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                gp[o.r1] = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, val);
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOV_RM64: {
                if (o.r2 == RSP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (d < 0 || (d & 7) != 0) return false;
                    uint32_t depth = (uint32_t)(d >> 3);
                    if (depth >= sp_depth) return false;
                    gp[o.r1] = stk[sp_depth - 1u - depth];
                } else if (o.r2 == RBP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(d)) {
                        if (!spills_private) return false;
                        int s = find_spill_slot(d);
                        if (s < 0 || rbp_spill_node[s] == INVALID_NODE || rbp_spill_et[s] != ET_I64) return false;
                        gp[o.r1] = rbp_spill_node[s];
                    } else {
                        gp[o.r1] = add_node(DK_INV_RBP_64, ET_I64, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
                    }
                } else {
                    mark_read_gp(o.r2);
                    uint16_t an = gp[o.r2];
                    if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || sc.dag[an].imm != 3ULL) return false;
                    int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                    uint8_t pg = sc.dag[an].r1;
                    PtrGroup& p = sc.pgs[pg];
                    if (p.has_load && tot_d != p.min_disp) p.multi_disp = 1u;
                    if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                    p.has_load = 1u;
                    if (tot_d < p.min_disp) p.min_disp = tot_d;
                    if (tot_d > p.max_disp) p.max_disp = tot_d;
                    gp[o.r1] = add_node(DK_VEC_LOAD, ET_I64, pg, INVALID_NODE, INVALID_NODE, tot_d);
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOV_RM32:
            case IR_MOVSXD_RM: {
                if (o.r2 == RBP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(d)) {
                        if (!spills_private) return false;
                        int s = find_spill_slot(d);
                        if (s < 0 || rbp_spill_node[s] == INVALID_NODE || rbp_spill_et[s] != ET_I32) return false;
                        gp[o.r1] = rbp_spill_node[s];
                    } else {
                        gp[o.r1] = add_node(DK_INV_RBP_32, ET_I32, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
                    }
                } else {
                    mark_read_gp(o.r2);
                    uint16_t an = gp[o.r2];
                    if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR) return false;
                    int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                    uint8_t pg = sc.dag[an].r1;
                    PtrGroup& p = sc.pgs[pg];
                    if (sc.dag[an].imm == 2ULL) {
                        if (p.has_load && tot_d != p.min_disp) p.multi_disp = 1u;
                        if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                        p.has_load = 1u;
                        if (tot_d < p.min_disp) p.min_disp = tot_d;
                        if (tot_d > p.max_disp) p.max_disp = tot_d;
                        gp[o.r1] = add_node(DK_VEC_LOAD, ET_I32, pg, INVALID_NODE, INVALID_NODE, tot_d);
                    } else if (sc.dag[an].imm == 3ULL && (tot_d & 3) == 0) {
                        // Stride-8 u32 pair load (e.g. FFmpeg rgb32ToUV_half_c: src[2*i] & src[2*i+1])!
                        uint64_t lk = ((tot_d & 7) == 0) ? (uint64_t)LD_PAIR32_LO : (uint64_t)LD_PAIR32_HI;
                        int32_t base_d = tot_d - (tot_d & 7);
                        if (p.has_load && base_d != p.min_disp) p.multi_disp = 1u;
                        if (p.has_store && base_d != p.first_store_disp) p.multi_disp = 1u;
                        p.has_load = 1u;
                        if (base_d < p.min_disp) p.min_disp = base_d;
                        if (base_d > p.max_disp) p.max_disp = base_d;
                        va.has_pair32_load = 1u;
                        gp[o.r1] = add_node(DK_VEC_LOAD, ET_I32, pg, INVALID_NODE, INVALID_NODE, base_d, lk);
                    } else {
                        return false;
                    }
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_LEA: {
                if (o.r2 == RBP) {
                    gp[o.r1] = add_node(DK_INV_LEA_RBP, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, o.imm);
                } else if (o.r2 < 16u) {
                    mark_read_gp(o.r2);
                    uint16_t sn = gp[o.r2];
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (sn != INVALID_NODE && sc.dag[sn].kind == DK_ADDR) {
                        gp[o.r1] = add_node(DK_ADDR, ET_NONE, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                            sc.dag[sn].disp + d, sc.dag[sn].imm);
                    } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_IV) {
                        gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[sn].et, NO_REG, INVALID_NODE, INVALID_NODE, d);
                    } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_AFFINE_IDX) {
                        gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[sn].et, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                            sc.dag[sn].disp + d);
                    } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_SCALED_IV) {
                        gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                            sc.dag[sn].disp + d);
                    } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_INV_GP &&
                               ld.bound_kind == 1u && sc.dag[sn].r1 == ld.bound_reg) {
                        gp[o.r1] = add_node(DK_BOUND_OFF, ET_I32, 0u, INVALID_NODE, INVALID_NODE, d);
                    } else {
                        return false;
                    }
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_LEA_SIB: {
                uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                if (o.r2 >= 16u || idx_r >= 16u) return false;
                mark_read_gp(o.r2);
                mark_read_gp(idx_r);
                int32_t disp = (int32_t)(int64_t)o.imm;
                uint16_t an = make_addr(gp[o.r2], gp[idx_r], sc_sh, disp);
                if (an != INVALID_NODE) {
                    gp[o.r1] = an;
                    sdiv_src[o.r1] = INVALID_NODE;
                    break;
                }
                // Arithmetic LEA_SIB: e.g. `lea (%rax,%rax,2), %rax` (`x * 3`) or `x + (y << sc) + disp`
                uint16_t nb = gp[o.r2], ni = gp[idx_r];
                if (nb == INVALID_NODE || ni == INVALID_NODE) return false;
                if (!is_vector_node(nb) && !is_vector_node(ni)) return false;
                uint8_t et = is_vector_node(nb) ? sc.dag[nb].et : sc.dag[ni].et;
                if (et != ET_I32 && et != ET_I64) return false;
                if (!is_vec_or_scalar_ok(nb, et) || !is_vec_or_scalar_ok(ni, et)) return false;
                uint16_t res = INVALID_NODE;
                if (o.r2 == idx_r && sc_sh == 0u) {
                    res = add_node(DK_VEC_OP, et, VOP_SHL_I, nb, INVALID_NODE, 1);
                } else {
                    uint16_t rhs = (sc_sh == 0u) ? ni
                        : add_node(DK_VEC_OP, et, VOP_SHL_I, ni, INVALID_NODE, (int32_t)sc_sh);
                    if (rhs == INVALID_NODE) return false;
                    res = add_node(DK_VEC_OP, et, VOP_ADD, nb, rhs);
                }
                if (res != INVALID_NODE && disp != 0) {
                    uint16_t cn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)disp);
                    res = add_node(DK_VEC_OP, et, VOP_ADD, res, cn);
                }
                if (res == INVALID_NODE) return false;
                gp[o.r1] = res;
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_NEG32:
            case IR_NEG64: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                if (sn == INVALID_NODE) return false;
                uint8_t et = (o.op == IR_NEG64) ? ET_I64 : ET_I32;
                if (sc.dag[sn].kind == DK_CONST) {
                    uint64_t v = (et == ET_I64) ? (uint64_t)(-(int64_t)sc.dag[sn].imm)
                                                : (uint64_t)(uint32_t)(-(int32_t)(uint32_t)sc.dag[sn].imm);
                    gp[o.r1] = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, v);
                } else if (is_vec_or_scalar_ok(sn, et)) {
                    uint16_t zn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, 0ULL);
                    gp[o.r1] = add_node(DK_VEC_OP, et, VOP_SUB, zn, sn);
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_NOT32:
            case IR_NOT64: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                if (sn == INVALID_NODE) return false;
                uint8_t et = (o.op == IR_NOT64) ? ET_I64 : ET_I32;
                if (sc.dag[sn].kind == DK_CONST) {
                    uint64_t v = (et == ET_I64) ? ~sc.dag[sn].imm : (uint64_t)(uint32_t)(~sc.dag[sn].imm);
                    gp[o.r1] = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, v);
                } else if (is_vec_or_scalar_ok(sn, et)) {
                    uint16_t mn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, ~0ULL);
                    gp[o.r1] = add_node(DK_VEC_OP, et, VOP_XOR, sn, mn);
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_CMP_RI32: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                if (sn != INVALID_NODE &&
                    (is_vec_or_scalar_ok(sn, ET_I32) || (sc.dag[sn].kind == DK_AFFINE_IDX && sc.dag[sn].r1 == NO_REG))) {
                    cmp_valid = true;
                    cmp_lhs   = sn;
                    cmp_rhs   = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0,
                                         (uint64_t)(int64_t)(int32_t)(int64_t)o.imm);
                } else {
                    cmp_valid = false;
                }
                break;
            }
            case IR_CMP_RR32: {
                mark_read_gp(o.r1);
                mark_read_gp(o.r2);
                uint16_t n1 = gp[o.r1], n2 = gp[o.r2];
                if (n1 != INVALID_NODE && n2 != INVALID_NODE &&
                    ((is_vec_or_scalar_ok(n1, ET_I32) && is_vec_or_scalar_ok(n2, ET_I32)) ||
                     (sc.dag[n1].kind == DK_AFFINE_IDX && sc.dag[n1].r1 == NO_REG &&
                      (sc.dag[n2].kind == DK_CONST || sc.dag[n2].kind == DK_INV_GP || sc.dag[n2].kind == DK_BOUND_OFF)))) {
                    cmp_valid = true;
                    cmp_lhs   = n1;
                    cmp_rhs   = n2;
                } else {
                    cmp_valid = false;
                }
                break;
            }
            case IR_CMOVCC32:
            case IR_CMOVCC64: {
                if (!cmp_valid || cmp_lhs == INVALID_NODE || cmp_rhs == INVALID_NODE) return false;
                mark_read_gp(o.r1);
                mark_read_gp(o.r2);
                uint16_t dn = gp[o.r1], sn = gp[o.r2];
                uint8_t cc = (uint8_t)o.aux;
                if (dn == INVALID_NODE || sn == INVALID_NODE) return false;
                uint16_t res = INVALID_NODE;
                // Pattern 0: Clamped IV index for interior horizontal stencil vectorization!
                //   Lower clamp: `max(0, iv + d)` (d < 0) -> valid for iv >= -d
                //   Upper clamp: `min(bound - 1, iv + d)` (d > 0) -> valid for iv < bound - d
                if (!ld.is_case_b && !ld.is_unsigned && !ld.is_inclusive &&
                    sc.dag[cmp_lhs].kind == DK_AFFINE_IDX && sc.dag[cmp_lhs].r1 == NO_REG) {
                    int32_t d = sc.dag[cmp_lhs].disp;
                    if (d < 0 && d >= -8 && sc.dag[cmp_rhs].kind == DK_CONST && sc.dag[cmp_rhs].imm == 0ULL) {
                        if ((dn == cmp_rhs && sn == cmp_lhs && (cc == CC_GE || cc == CC_G)) ||
                            (dn == cmp_lhs && sn == cmp_rhs && (cc == CC_L || cc == CC_LE))) {
                            if ((uint8_t)(-d) > va.clamp_lo) va.clamp_lo = (uint8_t)(-d);
                            res = cmp_lhs;
                        }
                    } else if (d > 0 && d <= 8 && ld.bound_off == 0) {
                        bool rhs_is_bnd =
                            (ld.bound_kind == 1u && sc.dag[cmp_rhs].kind == DK_INV_GP && sc.dag[cmp_rhs].r1 == ld.bound_reg) ||
                            (ld.bound_kind == 0u && sc.dag[cmp_rhs].kind == DK_CONST && (int64_t)(int32_t)sc.dag[cmp_rhs].imm == ld.bound_imm);
                        if (rhs_is_bnd) {
                            bool dn_bm1 = (sc.dag[dn].kind == DK_BOUND_OFF && sc.dag[dn].disp == -1) ||
                                          (ld.bound_kind == 0u && sc.dag[dn].kind == DK_CONST && (int64_t)(int32_t)sc.dag[dn].imm == ld.bound_imm - 1LL);
                            bool sn_bm1 = (sc.dag[sn].kind == DK_BOUND_OFF && sc.dag[sn].disp == -1) ||
                                          (ld.bound_kind == 0u && sc.dag[sn].kind == DK_CONST && (int64_t)(int32_t)sc.dag[sn].imm == ld.bound_imm - 1LL);
                            if ((dn_bm1 && sn == cmp_lhs && (cc == CC_L || cc == CC_LE)) ||
                                (sn_bm1 && dn == cmp_lhs && (cc == CC_GE || cc == CC_G))) {
                                if ((uint8_t)d > va.clamp_hi) va.clamp_hi = (uint8_t)d;
                                res = cmp_lhs;
                            }
                        }
                    }
                }
                // Pattern 1: min/max of {cmp_lhs, cmp_rhs}
                if (res == INVALID_NODE && is_vec_or_scalar_ok(cmp_lhs, ET_I32) && is_vec_or_scalar_ok(cmp_rhs, ET_I32)) {
                    if (dn == cmp_lhs && sn == cmp_rhs) {
                        if (cc == CC_G || cc == CC_GE)      res = add_node(DK_VEC_OP, ET_I32, VOP_MIN_S32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_L || cc == CC_LE) res = add_node(DK_VEC_OP, ET_I32, VOP_MAX_S32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_A || cc == CC_AE) res = add_node(DK_VEC_OP, ET_I32, VOP_MIN_U32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_B || cc == CC_BE) res = add_node(DK_VEC_OP, ET_I32, VOP_MAX_U32, cmp_lhs, cmp_rhs);
                    } else if (dn == cmp_rhs && sn == cmp_lhs) {
                        if (cc == CC_L || cc == CC_LE)      res = add_node(DK_VEC_OP, ET_I32, VOP_MIN_S32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_G || cc == CC_GE) res = add_node(DK_VEC_OP, ET_I32, VOP_MAX_S32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_B || cc == CC_BE) res = add_node(DK_VEC_OP, ET_I32, VOP_MIN_U32, cmp_lhs, cmp_rhs);
                        else if (cc == CC_A || cc == CC_AE) res = add_node(DK_VEC_OP, ET_I32, VOP_MAX_U32, cmp_lhs, cmp_rhs);
                    }
                }
                // Pattern 2: abs(x): cmp x, 0; (d=x, s=0-x, CC_L/LE) or (d=0-x, s=x, CC_G/GE)
                if (res == INVALID_NODE && sc.dag[cmp_rhs].kind == DK_CONST && sc.dag[cmp_rhs].imm == 0ULL &&
                    is_vector_node(cmp_lhs) && sc.dag[cmp_lhs].et == ET_I32) {
                    auto is_neg_of = [&](uint16_t nid, uint16_t x) -> bool {
                        if (nid >= va.n_nodes) return false;
                        const DagNode& nd = sc.dag[nid];
                        return nd.kind == DK_VEC_OP && nd.r1 == VOP_SUB &&
                               nd.lhs < va.n_nodes && sc.dag[nd.lhs].kind == DK_CONST && sc.dag[nd.lhs].imm == 0ULL &&
                               nd.rhs == x;
                    };
                    if ((dn == cmp_lhs && is_neg_of(sn, cmp_lhs) && (cc == CC_L || cc == CC_LE)) ||
                        (sn == cmp_lhs && is_neg_of(dn, cmp_lhs) && (cc == CC_G || cc == CC_GE))) {
                        res = add_node(DK_VEC_OP, ET_I32, VOP_ABS_S32, cmp_lhs, INVALID_NODE);
                    }
                }
                if (res == INVALID_NODE) return false;
                gp[o.r1] = res;
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_ADD_RI32:
            case IR_SUB_RI32:
            case IR_ADD_RI64:
            case IR_SUB_RI64: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                int32_t d = (int32_t)(int64_t)o.imm;
                if (o.op == IR_SUB_RI32 || o.op == IR_SUB_RI64) d = -d;
                if (sn != INVALID_NODE && sc.dag[sn].kind == DK_IV) {
                    gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[sn].et, NO_REG, INVALID_NODE, INVALID_NODE, d);
                } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_AFFINE_IDX) {
                    gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[sn].et, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                        sc.dag[sn].disp + d);
                } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_SCALED_IV) {
                    gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                        sc.dag[sn].disp + d);
                } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_INV_GP &&
                           ld.bound_kind == 1u && sc.dag[sn].r1 == ld.bound_reg) {
                    gp[o.r1] = add_node(DK_BOUND_OFF, ET_I32, 0u, INVALID_NODE, INVALID_NODE, d);
                } else if (sn != INVALID_NODE && sc.dag[sn].kind == DK_ADDR) {
                    gp[o.r1] = add_node(DK_ADDR, ET_NONE, sc.dag[sn].r1, INVALID_NODE, INVALID_NODE,
                                        sc.dag[sn].disp + d, sc.dag[sn].imm);
                } else if (is_vector_node(sn)) {
                    uint8_t et = (o.op == IR_ADD_RI64 || o.op == IR_SUB_RI64) ? ET_I64 : ET_I32;
                    if (sc.dag[sn].et != et) return false;
                    uint16_t cn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0,
                                           (uint64_t)(int64_t)(int32_t)(int64_t)o.imm);
                    uint8_t vop = (o.op == IR_SUB_RI32 || o.op == IR_SUB_RI64) ? VOP_SUB : VOP_ADD;
                    gp[o.r1] = add_node(DK_VEC_OP, et, vop, sn, cn);
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
            case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                if (!is_vector_node(sn)) {
                    // Scaled IV: `iv << sh`, `(iv + d) << sh`, or `((iv << sh0) + d0) << sh1`
                    if ((o.op == IR_SHL_I32 || o.op == IR_SHL_I64) && o.r2 >= 1u && o.r2 <= 3u) {
                        if (sc.dag[sn].kind == DK_IV) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, o.r2, INVALID_NODE, INVALID_NODE, 0);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                        if (sc.dag[sn].kind == DK_AFFINE_IDX && sc.dag[sn].r1 == NO_REG) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, o.r2, INVALID_NODE, INVALID_NODE,
                                                sc.dag[sn].disp << o.r2);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                        if (sc.dag[sn].kind == DK_SCALED_IV && (uint32_t)sc.dag[sn].r1 + (uint32_t)o.r2 <= 3u) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, (uint8_t)(sc.dag[sn].r1 + o.r2),
                                                INVALID_NODE, INVALID_NODE, sc.dag[sn].disp << o.r2);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                    }
                    return false;
                }
                uint8_t et = (o.op == IR_AND_RI64 || o.op == IR_OR_RI64 || o.op == IR_XOR_RI64) ? ET_I64 : ET_I32;
                if (sc.dag[sn].et != et) return false;
                uint16_t cn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0,
                                       (uint64_t)(int64_t)(int32_t)(int64_t)o.imm);
                uint8_t vop = (o.op == IR_AND_RI32 || o.op == IR_AND_RI64) ? VOP_AND :
                              ((o.op == IR_OR_RI32 || o.op == IR_OR_RI64) ? VOP_OR : VOP_XOR);
                gp[o.r1] = add_node(DK_VEC_OP, et, vop, sn, cn);
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_ADD_RR32: case IR_SUB_RR32: case IR_IMUL_RR32:
            case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
            case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: {
                if ((o.op == IR_XOR_RR32 || o.op == IR_XOR_RR64) && o.r1 == o.r2) {
                    gp[o.r1] = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, 0ULL);
                    sdiv_src[o.r1] = INVALID_NODE;
                    break;
                }
                mark_read_gp(o.r1);
                mark_read_gp(o.r2);
                uint16_t n1 = gp[o.r1], n2 = gp[o.r2];
                if (n1 == INVALID_NODE || n2 == INVALID_NODE) return false;

                // Check signed-div-pow2 bias addition: `add64 x, tmp` where `tmp = (x >> 63) >>> (64-k)`
                if (o.op == IR_ADD_RR64 && sdiv_src[o.r2] == n1 && sdiv_k[o.r2] > 0u) {
                    sdiv_src[o.r1] = n1;
                    sdiv_k[o.r1]   = sdiv_k[o.r2];
                    break; // hold until `sar64 r1, k`!
                }

                // Pointer + IV / SCALED_IV address formation (`add ptr, iv` or `add ptr, iv<<sh`)
                if (o.op == IR_ADD_RR64) {
                    uint16_t an = make_addr(n1, n2, 0u, 0);
                    if (an == INVALID_NODE) an = make_addr(n2, n1, 0u, 0);
                    if (an != INVALID_NODE) {
                        gp[o.r1] = an;
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                }

                // Affine / Scaled index addition: `(iv + const) + inv_gp` or `(iv<<sh + d) + const`
                if (o.op == IR_ADD_RR32 || o.op == IR_ADD_RR64) {
                    if (sc.dag[n1].kind == DK_SCALED_IV && sc.dag[n2].kind == DK_CONST) {
                        gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[n1].et, sc.dag[n1].r1, INVALID_NODE, INVALID_NODE,
                                            sc.dag[n1].disp + (int32_t)sc.dag[n2].imm);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                    if (sc.dag[n2].kind == DK_SCALED_IV && sc.dag[n1].kind == DK_CONST) {
                        gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[n2].et, sc.dag[n2].r1, INVALID_NODE, INVALID_NODE,
                                            sc.dag[n2].disp + (int32_t)sc.dag[n1].imm);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                    if ((sc.dag[n1].kind == DK_IV || (sc.dag[n1].kind == DK_AFFINE_IDX && sc.dag[n1].r1 == NO_REG)) &&
                        sc.dag[n2].kind == DK_INV_GP) {
                        int32_t off = (sc.dag[n1].kind == DK_AFFINE_IDX) ? sc.dag[n1].disp : 0;
                        gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[n1].et, sc.dag[n2].r1, INVALID_NODE, INVALID_NODE, off);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                    if ((sc.dag[n2].kind == DK_IV || (sc.dag[n2].kind == DK_AFFINE_IDX && sc.dag[n2].r1 == NO_REG)) &&
                        sc.dag[n1].kind == DK_INV_GP) {
                        int32_t off = (sc.dag[n2].kind == DK_AFFINE_IDX) ? sc.dag[n2].disp : 0;
                        gp[o.r1] = add_node(DK_AFFINE_IDX, sc.dag[n2].et, sc.dag[n1].r1, INVALID_NODE, INVALID_NODE, off);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                }

                uint8_t et = (o.op == IR_ADD_RR64 || o.op == IR_SUB_RR64 || o.op == IR_AND_RR64 ||
                              o.op == IR_OR_RR64 || o.op == IR_XOR_RR64) ? ET_I64 : ET_I32;
                uint8_t vop = VOP_ADD;
                if (o.op == IR_SUB_RR32 || o.op == IR_SUB_RR64) vop = VOP_SUB;
                else if (o.op == IR_IMUL_RR32)                  vop = VOP_MUL;
                else if (o.op == IR_AND_RR32 || o.op == IR_AND_RR64) vop = VOP_AND;
                else if (o.op == IR_OR_RR32  || o.op == IR_OR_RR64)  vop = VOP_OR;
                else if (o.op == IR_XOR_RR32 || o.op == IR_XOR_RR64) vop = VOP_XOR;

                // Associative integer reduction: `red = red + vec_expr` or `red = red ^ vec_expr`
                if ((vop == VOP_ADD || vop == VOP_XOR) && !va.has_red) {
                    if (sc.dag[n1].kind == DK_RED_IN && is_vector_node(n2) && sc.dag[n2].et == et) {
                        va.has_red      = 1u;
                        va.red_reg      = sc.dag[n1].r1;
                        va.red_op       = vop;
                        va.red_et       = et;
                        va.red_val_node = n2;
                        gp[o.r1]        = n1;
                        sdiv_src[o.r1]  = INVALID_NODE;
                        break;
                    }
                    if (sc.dag[n2].kind == DK_RED_IN && is_vector_node(n1) && sc.dag[n1].et == et) {
                        va.has_red      = 1u;
                        va.red_reg      = sc.dag[n2].r1;
                        va.red_op       = vop;
                        va.red_et       = et;
                        va.red_val_node = n1;
                        gp[o.r1]        = n2;
                        sdiv_src[o.r1]  = INVALID_NODE;
                        break;
                    }
                }

                if ((!is_vector_node(n1) && !is_vector_node(n2)) ||
                    !is_vec_or_scalar_ok(n1, et) || !is_vec_or_scalar_ok(n2, et)) return false;
                // Fold `a & (~b)` / `(~b) & a` into single-instruction `VOP_ANDN(b, a)`!
                if (vop == VOP_AND) {
                    auto is_bitnot = [&](uint16_t nid) -> bool {
                        if (nid >= va.n_nodes) return false;
                        const DagNode& nd = sc.dag[nid];
                        return nd.kind == DK_VEC_OP && nd.r1 == VOP_XOR &&
                               nd.rhs < va.n_nodes && sc.dag[nd.rhs].kind == DK_CONST && sc.dag[nd.rhs].imm == ~0ULL;
                    };
                    if (is_bitnot(n1)) {
                        gp[o.r1] = add_node(DK_VEC_OP, et, VOP_ANDN, sc.dag[n1].lhs, n2);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                    if (is_bitnot(n2)) {
                        gp[o.r1] = add_node(DK_VEC_OP, et, VOP_ANDN, sc.dag[n2].lhs, n1);
                        sdiv_src[o.r1] = INVALID_NODE;
                        break;
                    }
                }
                gp[o.r1] = add_node(DK_VEC_OP, et, vop, n1, n2);
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_IMUL_RRI32: {
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (!is_vector_node(sn) || sc.dag[sn].et != ET_I32) return false;
                uint16_t cn = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0,
                                       (uint64_t)(uint32_t)(int32_t)(int64_t)o.imm);
                gp[o.r1] = add_node(DK_VEC_OP, ET_I32, VOP_MUL, sn, cn);
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
            case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64: {
                mark_read_gp(o.r1);
                uint16_t sn = gp[o.r1];
                if (sn == INVALID_NODE) return false;
                // Detect signed-div-by-pow2 step 1: `sar64 r, 63` on an ET_I32 vector node
                if (o.op == IR_SAR_I64 && o.r2 == 63u && is_vector_node(sn) && sc.dag[sn].et == ET_I32) {
                    sdiv_src[o.r1] = sn;
                    sdiv_k[o.r1]   = 63u;
                    break;
                }
                // Detect signed-div-by-pow2 step 2: `shr64 r, 64 - k`
                if (o.op == IR_SHR_I64 && sdiv_src[o.r1] != INVALID_NODE && sdiv_k[o.r1] == 63u &&
                    o.r2 >= 34u && o.r2 <= 63u) {
                    sdiv_k[o.r1] = (uint8_t)(64u - o.r2);
                    break;
                }
                // Detect signed-div-by-pow2 step 3: `sar64 r, k`
                if (o.op == IR_SAR_I64 && sdiv_src[o.r1] != INVALID_NODE &&
                    sdiv_k[o.r1] > 0u && sdiv_k[o.r1] <= 30u && o.r2 == sdiv_k[o.r1]) {
                    gp[o.r1] = add_node(DK_VEC_SDIV_POW2, ET_I32, 0u, sdiv_src[o.r1], INVALID_NODE, (int32_t)o.r2);
                    sdiv_src[o.r1] = INVALID_NODE;
                    break;
                }
                if (!is_vector_node(sn)) {
                    // Scaled IV: `iv << sh`, `(iv + d) << sh`, or `((iv << sh0) + d0) << sh1`
                    if ((o.op == IR_SHL_I32 || o.op == IR_SHL_I64) && o.r2 >= 1u && o.r2 <= 3u) {
                        if (sc.dag[sn].kind == DK_IV) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, o.r2, INVALID_NODE, INVALID_NODE, 0);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                        if (sc.dag[sn].kind == DK_AFFINE_IDX && sc.dag[sn].r1 == NO_REG) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, o.r2, INVALID_NODE, INVALID_NODE,
                                                sc.dag[sn].disp << o.r2);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                        if (sc.dag[sn].kind == DK_SCALED_IV && (uint32_t)sc.dag[sn].r1 + (uint32_t)o.r2 <= 3u) {
                            gp[o.r1] = add_node(DK_SCALED_IV, sc.dag[sn].et, (uint8_t)(sc.dag[sn].r1 + o.r2),
                                                INVALID_NODE, INVALID_NODE, sc.dag[sn].disp << o.r2);
                            sdiv_src[o.r1] = INVALID_NODE;
                            break;
                        }
                    }
                    return false;
                }
                uint8_t et = sc.dag[sn].et;
                if (et == ET_I32 && o.r2 < 32u) {
                    uint8_t vop = (o.op == IR_SHL_I32 || o.op == IR_SHL_I64) ? VOP_SHL_I :
                                  ((o.op == IR_SHR_I32) ? VOP_SHR_I :
                                   ((o.op == IR_SAR_I32 || o.op == IR_SAR_I64) ? VOP_SAR_I : 0u));
                    if (vop == 0u) return false;
                    gp[o.r1] = add_node(DK_VEC_OP, ET_I32, vop, sn, INVALID_NODE, (int32_t)o.r2);
                } else if (et == ET_I64 && (o.op == IR_SHL_I64 || o.op == IR_SHR_I64)) {
                    uint8_t vop = (o.op == IR_SHL_I64) ? VOP_SHL_I : VOP_SHR_I;
                    gp[o.r1] = add_node(DK_VEC_OP, ET_I64, vop, sn, INVALID_NODE, (int32_t)o.r2);
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            // SSE2 Scalar FP64 / FP32
            case IR_MOVSD_RR:
            case IR_MOVSS_RR: {
                mark_read_xmm(o.r2);
                xm[o.r1] = xm[o.r2];
                break;
            }
            case IR_PXOR_XX: {
                if (o.r1 == o.r2) {
                    xm[o.r1] = add_node(DK_CONST_FP, ET_F64, 0u, INVALID_NODE, INVALID_NODE, 0, 0ULL);
                } else return false;
                break;
            }
            case IR_MOVQ_XR:
            case IR_VMOVQ_XR: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (sn == INVALID_NODE) return false;
                if (sc.dag[sn].kind == DK_CONST) {
                    xm[o.r1] = add_node(DK_CONST_FP, ET_F64, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[sn].imm);
                } else if (sc.dag[sn].et != ET_F64 && sc.dag[sn].et != ET_F32) {
                    xm[o.r1] = sn;
                } else {
                    return false;
                }
                break;
            }
            case IR_MOVD_XR:
            case IR_VMOVD_XR: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (sn == INVALID_NODE) return false;
                if (sc.dag[sn].kind == DK_CONST) {
                    xm[o.r1] = add_node(DK_CONST_FP, ET_F32, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[sn].imm & 0xFFFFFFFFULL);
                } else if (is_vector_node(sn)) {
                    if (sc.dag[sn].et != ET_I32) return false;
                    xm[o.r1] = sn;
                } else if (sc.dag[sn].et != ET_F64 && sc.dag[sn].et != ET_F32 && sc.dag[sn].et != ET_I64) {
                    xm[o.r1] = sn;
                } else {
                    return false;
                }
                break;
            }
            case IR_MOVQ_RX:
            case IR_VMOVQ_RX: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                mark_read_xmm(o.r2);
                uint16_t xn = xm[o.r2];
                if (xn == INVALID_NODE) return false;
                if (sc.dag[xn].kind == DK_INV_XMM) {
                    gp[o.r1] = add_node(DK_INV_XMM_GP64, ET_I64, o.r2);
                } else if (sc.dag[xn].kind == DK_CONST_FP && sc.dag[xn].et == ET_F64) {
                    gp[o.r1] = add_node(DK_CONST, ET_I64, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[xn].imm);
                } else if (sc.dag[xn].et != ET_F64 && sc.dag[xn].et != ET_F32) {
                    gp[o.r1] = xn;
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOVD_RX:
            case IR_VMOVD_RX: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                mark_read_xmm(o.r2);
                uint16_t xn = xm[o.r2];
                if (xn == INVALID_NODE) return false;
                if (sc.dag[xn].kind == DK_INV_XMM) {
                    gp[o.r1] = add_node(DK_INV_XMM_GP32, ET_I32, o.r2);
                } else if (sc.dag[xn].kind == DK_CONST_FP) {
                    gp[o.r1] = add_node(DK_CONST, ET_I32, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[xn].imm & 0xFFFFFFFFULL);
                } else if (is_vector_node(xn)) {
                    if (sc.dag[xn].et != ET_I32) return false;
                    gp[o.r1] = xn;
                } else if (sc.dag[xn].et != ET_F64 && sc.dag[xn].et != ET_F32 && sc.dag[xn].et != ET_I64) {
                    gp[o.r1] = xn;
                } else {
                    return false;
                }
                sdiv_src[o.r1] = INVALID_NODE;
                break;
            }
            case IR_MOVSD_XM:
            case IR_MOVSS_XM: {
                uint8_t et = (o.op == IR_MOVSD_XM) ? ET_F64 : ET_F32;
                uint64_t req_sc = (et == ET_F64) ? 3ULL : 2ULL;
                if (o.r2 == RBP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(d)) {
                        if (!spills_private) return false;
                        int s = find_spill_slot(d);
                        if (s < 0 || rbp_spill_node[s] == INVALID_NODE || rbp_spill_et[s] != et) return false;
                        xm[o.r1] = rbp_spill_node[s];
                    } else {
                        xm[o.r1] = add_node((et == ET_F64) ? DK_INV_RBP_F64 : DK_INV_RBP_F32, et, 0u,
                                            INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
                    }
                } else {
                    mark_read_gp(o.r2);
                    uint16_t an = gp[o.r2];
                    if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || sc.dag[an].imm != req_sc) return false;
                    int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                    uint8_t pg = sc.dag[an].r1;
                    PtrGroup& p = sc.pgs[pg];
                    if (p.has_load && tot_d != p.min_disp) p.multi_disp = 1u;
                    if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                    p.has_load = 1u;
                    if (tot_d < p.min_disp) p.min_disp = tot_d;
                    if (tot_d > p.max_disp) p.max_disp = tot_d;
                    xm[o.r1] = add_node(DK_VEC_LOAD, et, pg, INVALID_NODE, INVALID_NODE, tot_d);
                }
                break;
            }
            case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
            case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: {
                mark_read_xmm(o.r1);
                mark_read_xmm(o.r2);
                uint8_t et = (o.op == IR_ADDSD || o.op == IR_SUBSD || o.op == IR_MULSD || o.op == IR_DIVSD) ? ET_F64 : ET_F32;
                uint16_t n1 = xm[o.r1], n2 = xm[o.r2];
                if (!is_vec_or_scalar_ok(n1, et) || !is_vec_or_scalar_ok(n2, et)) return false;
                uint8_t vop = (o.op == IR_ADDSD || o.op == IR_ADDSS) ? VOP_ADD :
                              ((o.op == IR_SUBSD || o.op == IR_SUBSS) ? VOP_SUB :
                               ((o.op == IR_MULSD || o.op == IR_MULSS) ? VOP_MUL : VOP_DIV));
                if (sc.dag[n1].kind == DK_INV_XMM) sc.dag[n1].et = et;
                if (sc.dag[n2].kind == DK_INV_XMM) sc.dag[n2].et = et;
                xm[o.r1] = add_node(DK_VEC_OP, et, vop, n1, n2);
                break;
            }
            // Stores
            case IR_MOVSD_MX:
            case IR_MOVSS_MX: {
                uint8_t et = (o.op == IR_MOVSD_MX) ? ET_F64 : ET_F32;
                if (o.r1 == RBP) {
                    if (!spills_private) return false;
                    int s = find_spill_slot((int32_t)(int64_t)o.imm);
                    if (s < 0) return false;
                    mark_read_xmm(o.r2);
                    uint16_t vn = xm[o.r2];
                    if (!is_vec_or_scalar_ok(vn, et)) return false;
                    if (sc.dag[vn].kind == DK_INV_XMM) sc.dag[vn].et = et;
                    rbp_spill_node[s] = vn;
                    rbp_spill_et[s]   = et;
                    break;
                }
                mark_read_gp(o.r1);
                mark_read_xmm(o.r2);
                uint64_t req_sc = (et == ET_F64) ? 3ULL : 2ULL;
                uint16_t an = gp[o.r1], vn = xm[o.r2];
                if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || sc.dag[an].imm != req_sc) return false;
                if (!is_vec_or_scalar_ok(vn, et)) return false;
                if (sc.dag[vn].kind == DK_INV_XMM) sc.dag[vn].et = et;
                if (va.n_stores >= MAX_VEC_STORES) return false;
                int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                uint8_t pg = sc.dag[an].r1;
                PtrGroup& p = sc.pgs[pg];
                if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                if (p.has_load && (tot_d != p.min_disp || tot_d != p.max_disp)) p.multi_disp = 1u;
                if (!p.has_store) p.first_store_disp = tot_d;
                p.has_store = 1u;
                if (tot_d < p.min_disp) p.min_disp = tot_d;
                if (tot_d > p.max_disp) p.max_disp = tot_d;
                sc.stores[va.n_stores++] = VecStoreRec{pg, et, (uint8_t)((et == ET_F64) ? 8u : 4u), tot_d, vn};
                break;
            }
            case IR_MOV_MR8:
            case IR_MOV_MR16:
            case IR_MOV_MR32:
            case IR_MOV_MR64: {
                uint8_t st_w = (o.op == IR_MOV_MR64) ? 8u : ((o.op == IR_MOV_MR32) ? 4u : ((o.op == IR_MOV_MR16) ? 2u : 1u));
                uint8_t et   = (st_w == 8u) ? ET_I64 : ET_I32;
                if (o.r1 == RBP) {
                    if (!spills_private || st_w < 4u) return false;
                    int s = find_spill_slot((int32_t)(int64_t)o.imm);
                    if (s < 0) return false;
                    mark_read_gp(o.r2);
                    uint16_t vn = gp[o.r2];
                    if (!is_vec_or_scalar_ok(vn, et)) return false;
                    rbp_spill_node[s] = vn;
                    rbp_spill_et[s]   = et;
                    break;
                }
                mark_read_gp(o.r1);
                mark_read_gp(o.r2);
                uint64_t req_sc = (st_w == 8u) ? 3ULL : ((st_w == 4u) ? 2ULL : ((st_w == 2u) ? 1ULL : 0ULL));
                uint16_t an = gp[o.r1], vn = gp[o.r2];
                bool is_rgba_ch_st = (st_w == 1u && an != INVALID_NODE && sc.dag[an].kind == DK_ADDR && sc.dag[an].imm == 2ULL);
                if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || (!is_rgba_ch_st && sc.dag[an].imm != req_sc)) return false;
                if (!is_vec_or_scalar_ok(vn, et)) return false;
                // Unwrap redundant narrow sign/zero extension right before a narrow 8/16-bit store!
                if (st_w == 1u && vn < va.n_nodes && sc.dag[vn].kind == DK_VEC_OP) {
                    const DagNode& nd = sc.dag[vn];
                    if (nd.r1 == VOP_AND && nd.rhs < va.n_nodes &&
                        sc.dag[nd.rhs].kind == DK_CONST && sc.dag[nd.rhs].imm == 0xFFULL &&
                        nd.lhs < va.n_nodes && is_vec_or_scalar_ok(nd.lhs, ET_I32)) {
                        vn = nd.lhs;
                    } else if (nd.r1 == VOP_SAR_I && nd.disp == 24 && nd.lhs < va.n_nodes &&
                               sc.dag[nd.lhs].kind == DK_VEC_OP && sc.dag[nd.lhs].r1 == VOP_SHL_I &&
                               sc.dag[nd.lhs].disp == 24 && sc.dag[nd.lhs].lhs < va.n_nodes) {
                        vn = sc.dag[nd.lhs].lhs;
                    }
                } else if (st_w == 2u && vn < va.n_nodes && sc.dag[vn].kind == DK_VEC_OP) {
                    const DagNode& nd = sc.dag[vn];
                    if (nd.r1 == VOP_AND && nd.rhs < va.n_nodes &&
                        sc.dag[nd.rhs].kind == DK_CONST && sc.dag[nd.rhs].imm == 0xFFFFULL &&
                        nd.lhs < va.n_nodes && is_vec_or_scalar_ok(nd.lhs, ET_I32)) {
                        vn = nd.lhs;
                    } else if (nd.r1 == VOP_SAR_I && nd.disp == 16 && nd.lhs < va.n_nodes &&
                               sc.dag[nd.lhs].kind == DK_VEC_OP && sc.dag[nd.lhs].r1 == VOP_SHL_I &&
                               sc.dag[nd.lhs].disp == 16 && sc.dag[nd.lhs].lhs < va.n_nodes) {
                        vn = sc.dag[nd.lhs].lhs;
                    }
                }
                if (va.n_stores >= MAX_VEC_STORES) return false;
                int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                int32_t eff_d = is_rgba_ch_st ? (tot_d - (tot_d & 3)) : tot_d;
                uint8_t pg = sc.dag[an].r1;
                PtrGroup& p = sc.pgs[pg];
                if (p.has_store && eff_d != p.first_store_disp) p.multi_disp = 1u;
                if (p.has_load && (eff_d != p.min_disp || eff_d != p.max_disp)) p.multi_disp = 1u;
                if (!p.has_store) p.first_store_disp = eff_d;
                p.has_store = 1u;
                if (eff_d < p.min_disp) p.min_disp = eff_d;
                if (eff_d > p.max_disp) p.max_disp = eff_d;
                sc.stores[va.n_stores++] = VecStoreRec{pg, et, st_w, tot_d, vn};
                break;
            }
            default:
                return false;
        }
    }

    if (sp_depth != 0u) return false;
    if (va.n_stores == 0u && !va.has_red) return false;

    // Coalesce stride-4 4-channel RGBA byte stores `(base+0, base+1, base+2, base+3)` into a single 32-bit RGBA store!
    {
        bool has_s4_byte_st = false;
        for (uint8_t s = 0u; s < va.n_stores; s++) {
            if (sc.stores[s].store_w == 1u && sc.pgs[sc.stores[s].ptr_group].scale_shift == 2u) {
                has_s4_byte_st = true; break;
            }
        }
        if (has_s4_byte_st) {
            uint8_t used_st = 0u;
            VecStoreRec coalesced[MAX_VEC_STORES];
            uint8_t nc = 0u;
            for (uint8_t s = 0u; s < va.n_stores; s++) {
                if ((used_st & (1u << s)) != 0u) continue;
                const VecStoreRec& sr = sc.stores[s];
                if (sr.store_w == 1u && sc.pgs[sr.ptr_group].scale_shift == 2u) {
                    int32_t base = sr.disp - (sr.disp & 3);
                    uint16_t ch_v[4] = {INVALID_NODE, INVALID_NODE, INVALID_NODE, INVALID_NODE};
                    for (uint8_t q = s; q < va.n_stores; q++) {
                        if ((used_st & (1u << q)) != 0u) continue;
                        const VecStoreRec& qr = sc.stores[q];
                        if (qr.ptr_group == sr.ptr_group && qr.store_w == 1u &&
                            qr.disp >= base && qr.disp < base + 4) {
                            int32_t c = qr.disp - base;
                            ch_v[c] = qr.val_node;
                            used_st |= (uint8_t)(1u << q);
                        }
                    }
                    if (ch_v[0] == INVALID_NODE || ch_v[1] == INVALID_NODE ||
                        ch_v[2] == INVALID_NODE || ch_v[3] == INVALID_NODE) {
                        return false;
                    }
                    uint16_t m255 = add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, 0xFFULL);
                    auto pack_ch = [&](uint16_t vn, int sh) -> uint16_t {
                        if (sc.dag[vn].kind == DK_CONST) {
                            uint64_t val = (sc.dag[vn].imm & 0xFFULL) << sh;
                            return add_node(DK_CONST, ET_NONE, 0u, INVALID_NODE, INVALID_NODE, 0, val);
                        }
                        uint16_t cur = vn;
                        if (sh < 24) cur = add_node(DK_VEC_OP, ET_I32, VOP_AND, cur, m255);
                        if (cur == INVALID_NODE) return INVALID_NODE;
                        if (sh > 0) cur = add_node(DK_VEC_OP, ET_I32, VOP_SHL_I, cur, INVALID_NODE, sh);
                        return cur;
                    };
                    uint16_t c0 = pack_ch(ch_v[0], 0);
                    uint16_t c1 = pack_ch(ch_v[1], 8);
                    uint16_t c2 = pack_ch(ch_v[2], 16);
                    uint16_t c3 = pack_ch(ch_v[3], 24);
                    if (c0 == INVALID_NODE || c1 == INVALID_NODE || c2 == INVALID_NODE || c3 == INVALID_NODE) return false;
                    uint16_t p01 = add_node(DK_VEC_OP, ET_I32, VOP_OR, c0, c1);
                    uint16_t p23 = add_node(DK_VEC_OP, ET_I32, VOP_OR, c2, c3);
                    uint16_t pck = add_node(DK_VEC_OP, ET_I32, VOP_OR, p01, p23);
                    if (pck == INVALID_NODE) return false;
                    coalesced[nc++] = VecStoreRec{sr.ptr_group, ET_I32, 4u, base, pck};
                } else {
                    used_st |= (uint8_t)(1u << s);
                    coalesced[nc++] = sr;
                }
            }
            for (uint8_t s = 0u; s < nc; s++) sc.stores[s] = coalesced[s];
            va.n_stores = nc;
        }
    }

    // Simplify redundant 32-bit little-endian byte-extract-and-repack identity trees:
    //   `(x & 0xff) | (((x >> 8) & 0xff) << 8) | (((x >> 16) & 0xff) << 16) | (((x >> 24) [& 0xff]) << 24)  ==>  x`
    {
        auto is_const_eq = [&](uint16_t nid, uint64_t val) -> bool {
            return nid < va.n_nodes && sc.dag[nid].kind == DK_CONST && sc.dag[nid].imm == val;
        };
        auto match_byte_lane = [&](uint16_t nid, uint8_t& out_b, uint16_t& out_x) -> bool {
            if (nid >= va.n_nodes || sc.dag[nid].kind != DK_VEC_OP || sc.dag[nid].et != ET_I32) return false;
            const DagNode& d = sc.dag[nid];
            if (d.r1 == VOP_AND) {
                uint16_t x = INVALID_NODE;
                if (is_const_eq(d.rhs, 0xFFULL)) x = d.lhs;
                else if (is_const_eq(d.lhs, 0xFFULL)) x = d.rhs;
                if (x < va.n_nodes) { out_b = 0u; out_x = x; return true; }
                return false;
            }
            if (d.r1 == VOP_SHL_I && (d.disp == 8 || d.disp == 16 || d.disp == 24) && d.lhs < va.n_nodes) {
                uint8_t b = (uint8_t)(d.disp >> 3);
                uint16_t cur = d.lhs;
                if (sc.dag[cur].kind == DK_VEC_OP && sc.dag[cur].r1 == VOP_AND) {
                    if (is_const_eq(sc.dag[cur].rhs, 0xFFULL)) cur = sc.dag[cur].lhs;
                    else if (is_const_eq(sc.dag[cur].lhs, 0xFFULL)) cur = sc.dag[cur].rhs;
                    else return false;
                }
                if (cur < va.n_nodes && sc.dag[cur].kind == DK_VEC_OP && sc.dag[cur].r1 == VOP_SHR_I &&
                    sc.dag[cur].disp == d.disp && sc.dag[cur].lhs < va.n_nodes) {
                    out_b = b;
                    out_x = sc.dag[cur].lhs;
                    return true;
                }
            }
            return false;
        };
        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            const DagNode& d = sc.dag[i];
            if (d.kind != DK_VEC_OP || d.r1 != VOP_OR || d.et != ET_I32) continue;
            uint16_t leaves[4];
            uint8_t n_leaves = 0u;
            uint16_t work[4];
            uint8_t sp_w = 0u;
            work[sp_w++] = i;
            bool ok_flat = true;
            while (sp_w > 0u) {
                uint16_t cur = work[--sp_w];
                if (cur < va.n_nodes && sc.dag[cur].kind == DK_VEC_OP &&
                    sc.dag[cur].r1 == VOP_OR && sc.dag[cur].et == ET_I32) {
                    if (sp_w + 2u > 4u || n_leaves + sp_w + 2u > 4u) { ok_flat = false; break; }
                    work[sp_w++] = sc.dag[cur].lhs;
                    work[sp_w++] = sc.dag[cur].rhs;
                } else {
                    if (n_leaves >= 4u) { ok_flat = false; break; }
                    leaves[n_leaves++] = cur;
                }
            }
            if (!ok_flat || n_leaves != 4u) continue;
            uint8_t bmask = 0u;
            uint16_t src_x = INVALID_NODE;
            bool all_ok = true;
            for (uint8_t k = 0u; k < 4u; k++) {
                uint8_t b = 0u;
                uint16_t x = INVALID_NODE;
                if (!match_byte_lane(leaves[k], b, x)) { all_ok = false; break; }
                if (src_x == INVALID_NODE) src_x = x;
                else if (src_x != x) { all_ok = false; break; }
                bmask |= (uint8_t)(1u << b);
            }
            if (all_ok && bmask == 0x0Fu && src_x < i) {
                for (uint16_t j = i + 1u; j < va.n_nodes; j++) {
                    if (sc.dag[j].lhs == i) sc.dag[j].lhs = src_x;
                    if (sc.dag[j].rhs == i) sc.dag[j].rhs = src_x;
                    if (sc.dag[j].third == i) sc.dag[j].third = src_x;
                }
                for (uint8_t s = 0u; s < va.n_stores; s++) {
                    if (sc.stores[s].val_node == i) sc.stores[s].val_node = src_x;
                }
                if (va.has_red && va.red_val_node == i) va.red_val_node = src_x;
            }
        }
    }

    // Verify if a reduction exists, that it wasn't clobbered or used elsewhere, and no other modified reg is live-in
    if (va.has_red) {
        if (gp[va.red_reg] == INVALID_NODE || sc.dag[gp[va.red_reg]].kind != DK_RED_IN ||
            sc.dag[gp[va.red_reg]].r1 != va.red_reg) {
            return false;
        }
    }

    // Reject same-PtrGroup cross-lane loop-carried dependences (store + load/store with different displacements!)
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        if (sc.pgs[i].has_store && sc.pgs[i].multi_disp) return false;
    }

    // Mark reachable DAG nodes from stores & reduction, and determine VF (4 if any 8-byte elem, else 8)
    uint8_t has_8b = 0u;
    auto mark_needed = [&](uint16_t root) {
        if (root < va.n_nodes) sc.dag[root].is_needed = 1u;
    };
    for (uint8_t s = 0u; s < va.n_stores; s++) {
        mark_needed(sc.stores[s].val_node);
        if (elem_size_bytes(sc.stores[s].et) == 8u) has_8b = 1u;
    }
    if (va.has_red) {
        mark_needed(va.red_val_node);
        if (elem_size_bytes(va.red_et) == 8u) has_8b = 1u;
    }
    // Reverse topological sweep (DAG nodes only reference earlier nodes!)
    for (int i = (int)va.n_nodes - 1; i >= 0; i--) {
        DagNode& d = sc.dag[i];
        if (!d.is_needed) continue;
        if (elem_size_bytes(d.et) == 8u) has_8b = 1u;
        if (d.lhs < va.n_nodes) {
            sc.dag[d.lhs].is_needed = 1u;
            sc.dag[d.lhs].use_cnt++;
            if (sc.dag[d.lhs].last_use < (uint16_t)i) sc.dag[d.lhs].last_use = (uint16_t)i;
        }
        if (d.rhs < va.n_nodes) {
            sc.dag[d.rhs].is_needed = 1u;
            sc.dag[d.rhs].use_cnt++;
            if (sc.dag[d.rhs].last_use < (uint16_t)i) sc.dag[d.rhs].last_use = (uint16_t)i;
        }
        if (d.third < va.n_nodes) {
            sc.dag[d.third].is_needed = 1u;
            sc.dag[d.third].use_cnt++;
            if (sc.dag[d.third].last_use < (uint16_t)i) sc.dag[d.third].last_use = (uint16_t)i;
        }
    }
    // Stores / reduction also count as uses at index va.n_nodes
    for (uint8_t s = 0u; s < va.n_stores; s++) {
        uint16_t vn = sc.stores[s].val_node;
        if (vn < va.n_nodes) {
            sc.dag[vn].use_cnt++;
            sc.dag[vn].last_use = va.n_nodes;
        }
    }
    if (va.has_red && va.red_val_node < va.n_nodes) {
        sc.dag[va.red_val_node].use_cnt++;
        sc.dag[va.red_val_node].last_use = va.n_nodes;
    }

    // Optional -Ofast FMA contraction inside the DAG: `ADD(MUL(a, b), c)` -> `VOP_FMADD(a, b, c)`
    if ((cfl & CF_FAST_MATH) != 0u) {
        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            DagNode& d = sc.dag[i];
            if (!d.is_needed || d.kind != DK_VEC_OP || d.r1 != VOP_ADD) continue;
            if (d.et != ET_F64 && d.et != ET_F32) continue;
            if (d.lhs < va.n_nodes && sc.dag[d.lhs].kind == DK_VEC_OP &&
                sc.dag[d.lhs].r1 == VOP_MUL && sc.dag[d.lhs].use_cnt == 1u) {
                DagNode& m = sc.dag[d.lhs];
                m.is_needed = 0u;
                d.r1    = VOP_FMADD;
                d.third = d.rhs;
                d.lhs   = m.lhs;
                d.rhs   = m.rhs;
            } else if (d.rhs < va.n_nodes && sc.dag[d.rhs].kind == DK_VEC_OP &&
                       sc.dag[d.rhs].r1 == VOP_MUL && sc.dag[d.rhs].use_cnt == 1u) {
                DagNode& m = sc.dag[d.rhs];
                m.is_needed = 0u;
                d.r1    = VOP_FMADD;
                d.third = d.lhs;
                d.lhs   = m.lhs;
                d.rhs   = m.rhs;
            }
        }
        // Recompute last_use accurately after FMA folding
        for (uint16_t i = 0u; i < va.n_nodes; i++) { sc.dag[i].use_cnt = 0u; sc.dag[i].last_use = 0u; }
        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            const DagNode& d = sc.dag[i];
            if (!d.is_needed) continue;
            if (d.lhs < va.n_nodes)   { sc.dag[d.lhs].use_cnt++;   sc.dag[d.lhs].last_use = i; }
            if (d.rhs < va.n_nodes)   { sc.dag[d.rhs].use_cnt++;   sc.dag[d.rhs].last_use = i; }
            if (d.third < va.n_nodes) { sc.dag[d.third].use_cnt++; sc.dag[d.third].last_use = i; }
        }
        for (uint8_t s = 0u; s < va.n_stores; s++) {
            uint16_t vn = sc.stores[s].val_node;
            if (vn < va.n_nodes) { sc.dag[vn].use_cnt++; sc.dag[vn].last_use = va.n_nodes; }
        }
    }

    // Detect pure 32-byte/iter uint8 bitwise/add/sub loop (VF=32!)
    bool pure_u8_ok = (!has_8b && !va.has_red && va.n_stores > 0u);
    if (pure_u8_ok) {
        for (uint8_t s = 0u; s < va.n_stores; s++) {
            if (sc.stores[s].store_w != 1u) { pure_u8_ok = false; break; }
        }
    }
    if (pure_u8_ok) {
        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            const DagNode& d = sc.dag[i];
            if (!d.is_needed) continue;
            if (d.kind == DK_VEC_LOAD && d.imm != (uint64_t)LD_ZX8 && d.imm != (uint64_t)LD_SX8) {
                pure_u8_ok = false; break;
            }
            if (d.kind == DK_VEC_SDIV_POW2) { pure_u8_ok = false; break; }
            if (d.kind == DK_VEC_OP &&
                d.r1 != VOP_ADD && d.r1 != VOP_SUB &&
                d.r1 != VOP_AND && d.r1 != VOP_OR && d.r1 != VOP_XOR && d.r1 != VOP_ANDN) {
                pure_u8_ok = false; break;
            }
        }
    }
    if (pure_u8_ok) {
        va.is_pure_u8 = 1u;
        va.vf = 32u;
    } else {
        va.vf = has_8b ? 4u : 8u;
        for (uint8_t s = 0u; s < va.n_stores; s++) {
            if (sc.stores[s].store_w == 1u) va.has_narrow_u8  = 1u;
            if (sc.stores[s].store_w == 2u) va.has_narrow_u16 = 1u;
        }
    }
    return true;
}

// ============================================================
// Step 3: Emit AVX2 Vector Loop + Runtime Alias Guard + VZEROUPPER
// ============================================================
__device__ __noinline__ bool emit_vectorized_loop(
    const LoopDesc& ld, const VecAnalysis& va,
    uint8_t used_callee_mask,
    uint16_t exit_live_gp, uint16_t exit_live_xmm,
    bool emit_loop_vzeroupper,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t tail_patch_list[32], uint32_t& n_tail_patches)
{
    n_tail_patches = 0u;
    auto emit = [&](uint8_t op, uint8_t r1 = 0u, uint8_t r2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, r1, r2, 0u, aux, imm};
        return p;
    };
    auto emit_jcc_tail = [&](uint8_t cc) -> bool {
        if (n_tail_patches >= 32u) return false;
        uint32_t idx = emit(IR_JCC, cc, 0u, 0ULL);
        if (idx == UINT32_MAX) return false;
        tail_patch_list[n_tail_patches++] = idx;
        return true;
    };

    // 1. Check live-out safety: no modified GP/XMM reg (other than iv_reg, red_reg, and balanced RSP) may be live at exit_tgt!
    if (ld.step_tmp_reg < 16u && (exit_live_gp & (1u << ld.step_tmp_reg)) != 0u) return false;
    uint16_t allow_mod_gp = (uint16_t)((1u << ld.iv_reg) | (1u << RSP) | (va.has_red ? (1u << va.red_reg) : 0u));
    if ((va.body_gp_def & ~allow_mod_gp & exit_live_gp) != 0u) return false;
    if ((va.body_xmm_def & exit_live_xmm) != 0u) return false;

    // 2. Collect free GP registers (not live at exit, not live-in to body, not iv/bound/red, writable!)
    uint16_t busy_gp = exit_live_gp | va.body_gp_in | (uint16_t)(1u << ld.iv_reg) |
                       (uint16_t)(1u << RSP) | (uint16_t)(1u << RBP);
    if (ld.bound_kind == 1u) busy_gp |= (uint16_t)(1u << ld.bound_reg);
    if (va.has_red)          busy_gp |= (uint16_t)(1u << va.red_reg);
    // Also preserve any GP reg used by PtrGroups
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        if (sc.pgs[i].base_kind == PB_GP) busy_gp |= (uint16_t)(1u << sc.pgs[i].base_reg);
        if (sc.pgs[i].inv_idx_reg < 16u)  busy_gp |= (uint16_t)(1u << sc.pgs[i].inv_idx_reg);
    }

    uint8_t free_gps[16];
    uint8_t n_free_gp = 0u;
    // Prefer caller-saved regs first, then already-saved callee-saved regs
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    for (int i = 0; i < 14; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) {
            free_gps[n_free_gp++] = r;
        }
    }

    // Count how many PtrGroups need a hoisted GP register
    uint8_t need_ptr_regs = 0u;
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        PtrGroup& p = sc.pgs[i];
        if (p.base_kind == PB_GP && p.inv_idx_reg == NO_REG) {
            p.hoist_gp = p.base_reg;
        } else {
            need_ptr_regs++;
        }
    }
    // We need need_ptr_regs + 2 scratch regs (t0, t1; after alias checks t1 becomes lim_reg if runtime bound!)
    if (n_free_gp < need_ptr_regs + 2u) return false;
    uint8_t t0 = free_gps[0];
    uint8_t t1 = free_gps[1];
    uint8_t gp_cursor = 2u;
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        if (sc.pgs[i].hoist_gp == NO_REG) {
            sc.pgs[i].hoist_gp = free_gps[gp_cursor++];
        }
    }

    // 3. Allocate YMM registers for hoisted constants/live-ins and DAG temporaries
    // Any XMM reg live at exit that is NOT read in the body is strictly reserved!
    uint16_t ro_xmm_mask = va.body_xmm_in & ~va.body_xmm_def;
    uint16_t resv_xmm    = (exit_live_xmm & ~va.body_xmm_def) | ro_xmm_mask;
    uint16_t avail_ymm   = (uint16_t)(0xFFFFu & ~resv_xmm);

    // Pin ro_livein_xmm nodes to their exact XMM register (in-place broadcast preserves lane 0!)
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        DagNode& d = sc.dag[i];
        if (d.is_needed && d.kind == DK_INV_XMM) {
            d.vreg    = d.r1;
            d.hoisted = 1u;
        }
    }

    // Reserve 1 YMM for reduction accumulator if needed
    uint8_t red_ymm = NO_REG;
    if (va.has_red) {
        if (avail_ymm == 0u) return false;
        red_ymm = (uint8_t)(__ffs((int)avail_ymm) - 1);
        avail_ymm &= (uint16_t)~(1u << red_ymm);
    }

    // Reserve 1 scratch YMM for on-the-fly non-hoisted constants / sdiv_pow2 / narrow pack,
    // plus 2nd scratch YMM and mask YMMs for bit-exact 8/16-bit narrowing stores!
    auto alloc_ymm = [&](uint16_t& mask) -> uint8_t {
        if (mask == 0u) return NO_REG;
        uint8_t r = (uint8_t)(__ffs((int)mask) - 1);
        mask &= (uint16_t)~(1u << r);
        return r;
    };

    uint8_t scratch_ymm  = alloc_ymm(avail_ymm);
    if (scratch_ymm == NO_REG) return false;
    uint8_t scratch_ymm2 = NO_REG;
    uint8_t mask8_ymm    = NO_REG;
    uint8_t mask16_ymm   = NO_REG;
    if (va.has_narrow_u8 || va.has_narrow_u16) {
        scratch_ymm2 = alloc_ymm(avail_ymm);
        if (scratch_ymm2 == NO_REG) return false;
    }
    if (va.has_narrow_u8) {
        mask8_ymm = alloc_ymm(avail_ymm);
        if (mask8_ymm == NO_REG) return false;
    }
    if (va.has_narrow_u16) {
        mask16_ymm = alloc_ymm(avail_ymm);
        if (mask16_ymm == NO_REG) return false;
    }

    uint32_t n_avail_init = (uint32_t)__popc((uint32_t)avail_ymm);
    if (n_avail_init < 2u) return false;

    // Pass A: hoist invariant scalars used in vector ops (DK_INV_GP, DK_INV_XMM_GP*, DK_INV_RBP_*)
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        DagNode& d = sc.dag[i];
        if (!d.is_needed) continue;
        if (d.kind == DK_INV_GP || d.kind == DK_INV_XMM_GP64 || d.kind == DK_INV_XMM_GP32 ||
            d.kind == DK_INV_RBP_32 || d.kind == DK_INV_RBP_64 ||
            d.kind == DK_INV_RBP_ZX8 || d.kind == DK_INV_RBP_SX8 ||
            d.kind == DK_INV_RBP_ZX16 || d.kind == DK_INV_RBP_SX16) {
            uint8_t r = alloc_ymm(avail_ymm);
            if (r == NO_REG) return false;
            d.vreg    = r;
            d.hoisted = 1u;
        }
    }
    // Pass B: hoist FP/int constants & invariant RBP floats while keeping ample YMMs for body!
    for (int min_uses = 2; min_uses >= 1; min_uses--) {
        int keep_free = (min_uses >= 2) ? 5 : 7;
        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            DagNode& d = sc.dag[i];
            if (!d.is_needed || d.hoisted) continue;
            if ((d.kind == DK_CONST_FP || d.kind == DK_CONST ||
                 d.kind == DK_INV_RBP_F64 || d.kind == DK_INV_RBP_F32) &&
                d.use_cnt >= (uint16_t)min_uses &&
                __popc((uint32_t)avail_ymm) > keep_free) {
                uint8_t r = alloc_ymm(avail_ymm);
                if (r != NO_REG) {
                    d.vreg    = r;
                    d.hoisted = 1u;
                }
            }
        }
    }

    // Linear-scan allocate YMMs for all body-computed vector nodes (DK_VEC_LOAD, DK_VEC_OP, DK_VEC_SDIV_POW2)
    uint16_t dyn_mask = avail_ymm;
    uint16_t used_dyn_ymms = 0u;
    uint16_t n_dyn_nodes = 0u;
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        DagNode& d = sc.dag[i];
        if (!d.is_needed || d.hoisted) { d.vreg2 = d.vreg; continue; }
        if (d.kind == DK_VEC_LOAD || d.kind == DK_VEC_OP || d.kind == DK_VEC_SDIV_POW2) {
            n_dyn_nodes++;
            uint8_t dst_r = NO_REG;
            if (d.kind == DK_VEC_OP && d.r1 == VOP_FMADD) {
                if (d.third < va.n_nodes && !sc.dag[d.third].hoisted && sc.dag[d.third].last_use == i) {
                    dst_r = sc.dag[d.third].vreg;
                }
            }
            if (dst_r == NO_REG) {
                if (d.lhs < va.n_nodes && !sc.dag[d.lhs].hoisted && sc.dag[d.lhs].last_use == i &&
                    sc.dag[d.lhs].vreg != NO_REG) {
                    dst_r = sc.dag[d.lhs].vreg;
                } else if (d.rhs < va.n_nodes && !sc.dag[d.rhs].hoisted && sc.dag[d.rhs].last_use == i &&
                           sc.dag[d.rhs].vreg != NO_REG) {
                    dst_r = sc.dag[d.rhs].vreg;
                } else {
                    dst_r = alloc_ymm(dyn_mask);
                }
            }
            if (dst_r == NO_REG) return false;
            d.vreg = dst_r;
            used_dyn_ymms |= (uint16_t)(1u << dst_r);

            auto maybe_free = [&](uint16_t opnd) {
                if (opnd < va.n_nodes && !sc.dag[opnd].hoisted && sc.dag[opnd].last_use == i) {
                    uint8_t r = sc.dag[opnd].vreg;
                    if (r != NO_REG && r != dst_r) dyn_mask |= (uint16_t)(1u << r);
                }
            };
            maybe_free(d.lhs);
            maybe_free(d.rhs);
            maybe_free(d.third);
        }
    }

    // Try allocating a second disjoint YMM register set for 2x-unrolled AVX2 main loop (2*VF/iter -> 2x ILP!)
    bool do_unroll2 = false;
    if (!va.has_red && !va.has_pair32_load && va.clamp_lo == 0u && va.clamp_hi == 0u &&
        va.n_stores <= 2u && n_dyn_nodes >= 1u && n_dyn_nodes <= 10u) {
        uint16_t dyn_mask2 = (uint16_t)(avail_ymm & ~used_dyn_ymms);
        bool ok2 = (dyn_mask2 != 0u);
        for (uint16_t i = 0u; i < va.n_nodes && ok2; i++) {
            DagNode& d = sc.dag[i];
            if (!d.is_needed || d.hoisted) { d.vreg2 = d.vreg; continue; }
            if (d.kind == DK_VEC_LOAD || d.kind == DK_VEC_OP || d.kind == DK_VEC_SDIV_POW2) {
                uint8_t dst_r = NO_REG;
                if (d.kind == DK_VEC_OP && d.r1 == VOP_FMADD) {
                    if (d.third < va.n_nodes && !sc.dag[d.third].hoisted && sc.dag[d.third].last_use == i) {
                        dst_r = sc.dag[d.third].vreg2;
                    }
                }
                if (dst_r == NO_REG) {
                    if (d.lhs < va.n_nodes && !sc.dag[d.lhs].hoisted && sc.dag[d.lhs].last_use == i &&
                        sc.dag[d.lhs].vreg2 != NO_REG) {
                        dst_r = sc.dag[d.lhs].vreg2;
                    } else if (d.rhs < va.n_nodes && !sc.dag[d.rhs].hoisted && sc.dag[d.rhs].last_use == i &&
                               sc.dag[d.rhs].vreg2 != NO_REG) {
                        dst_r = sc.dag[d.rhs].vreg2;
                    } else {
                        dst_r = alloc_ymm(dyn_mask2);
                    }
                }
                if (dst_r == NO_REG) { ok2 = false; break; }
                d.vreg2 = dst_r;

                auto maybe_free2 = [&](uint16_t opnd) {
                    if (opnd < va.n_nodes && !sc.dag[opnd].hoisted && sc.dag[opnd].last_use == i) {
                        uint8_t r = sc.dag[opnd].vreg2;
                        if (r != NO_REG && r != dst_r) dyn_mask2 |= (uint16_t)(1u << r);
                    }
                };
                maybe_free2(d.lhs);
                maybe_free2(d.rhs);
                maybe_free2(d.third);
            }
        }
        if (ok2) do_unroll2 = true;
    }

    // --------------------------------------------------------
    // Emit Preheader:
    //   A. Load exclusive bound into t0 (64-bit properly extended)
    //   B. Check remaining = bound_excl - iv >= VF (and < 2^40) -> else jump to H_tail
    // --------------------------------------------------------
    auto emit_load_excl_bound = [&](uint8_t dst) -> bool {
        int64_t adj = (ld.is_inclusive ? 1LL : 0LL) + (int64_t)ld.bound_off - (int64_t)va.clamp_hi;
        if (ld.bound_kind == 0u) {
            int64_t b = ld.bound_imm + adj;
            if (emit(IR_MOV_RI64, dst, 0u, (uint64_t)b) == UINT32_MAX) return false;
        } else if (ld.bound_kind == 1u) {
            if (ld.is_32bit) {
                if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, dst, ld.bound_reg) == UINT32_MAX) return false;
            } else {
                if (emit(IR_MOV_RR64, dst, ld.bound_reg) == UINT32_MAX) return false;
            }
            if (adj > 0) {
                if (emit(IR_ADD_RI64, dst, 0u, (uint64_t)adj) == UINT32_MAX) return false;
            } else if (adj < 0) {
                if (emit(IR_SUB_RI64, dst, 0u, (uint64_t)(-adj)) == UINT32_MAX) return false;
            }
        } else if (ld.bound_kind == 2u) {
            if (emit(ld.is_unsigned ? IR_MOV_RM32 : IR_MOVSXD_RM, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (adj > 0) {
                if (emit(IR_ADD_RI64, dst, 0u, (uint64_t)adj) == UINT32_MAX) return false;
            } else if (adj < 0) {
                if (emit(IR_SUB_RI64, dst, 0u, (uint64_t)(-adj)) == UINT32_MAX) return false;
            }
        } else {
            if (emit(IR_MOV_RM64, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (adj > 0) {
                if (emit(IR_ADD_RI64, dst, 0u, (uint64_t)adj) == UINT32_MAX) return false;
            } else if (adj < 0) {
                if (emit(IR_SUB_RI64, dst, 0u, (uint64_t)(-adj)) == UINT32_MAX) return false;
            }
        }
        return true;
    };

    // Enable 4-wide 128-bit XMM reduction fallback (handles 4..7-tap filters & 4-element tails in hScale8/16!)
    bool do_red4_tail = (va.has_red && va.red_et == ET_I32 && va.vf == 8u &&
                         !va.is_pure_u8 && !va.has_pair32_load &&
                         va.clamp_lo == 0u && va.clamp_hi == 0u && va.n_stores == 0u);
    uint8_t min_vec_rem = do_red4_tail ? 4u : va.vf;

    // Properly extend iv into t1 (don't modify iv yet until all guards pass!)
    if (ld.is_32bit) {
        if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, t1, ld.iv_reg) == UINT32_MAX) return false;
    } else {
        if (emit(IR_MOV_RR64, t1, ld.iv_reg) == UINT32_MAX) return false;
    }
    if (va.clamp_lo > 0u) {
        if (emit(IR_CMP_RI64, t1, 0u, (uint64_t)va.clamp_lo) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_L)) return false;
    }
    if (!emit_load_excl_bound(t0)) return false;

    if (ld.is_32bit && !ld.is_unsigned) {
        // 32-bit signed values in 64-bit: (bound_excl - iv) cannot overflow 64-bit and is <= 2^32!
        if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)min_vec_rem) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_L)) return false;
    } else {
        // If (signed/unsigned) bound_excl <= iv -> goto H_tail
        if (emit(IR_CMP_RR64, t0, t1) == UINT32_MAX) return false;
        if (!emit_jcc_tail(ld.is_unsigned ? CC_BE : CC_LE)) return false;
        if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)min_vec_rem) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_B)) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 0x10000000ULL) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
    }

    // --------------------------------------------------------
    //   C. Materialize all hoisted PtrGroup row pointers!
    // --------------------------------------------------------
    bool t0_has_rem = true;
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        const PtrGroup& p = sc.pgs[i];
        if (p.base_kind == PB_GP && p.inv_idx_reg == NO_REG) continue;
        if (p.base_kind == PB_GP) {
            if (emit(IR_MOV_RR64, p.hoist_gp, p.base_reg) == UINT32_MAX) return false;
        } else if (p.base_kind == PB_XMM_PTR) {
            if (emit(IR_VMOVQ_RX, p.hoist_gp, p.base_reg) == UINT32_MAX) return false;
        } else if (p.base_kind == PB_RBP_MEM) {
            if (emit(IR_MOV_RM64, p.hoist_gp, RBP, (uint64_t)(int64_t)p.base_disp) == UINT32_MAX) return false;
        } else {
            if (emit(IR_LEA, p.hoist_gp, RBP, (uint64_t)(int64_t)p.base_disp) == UINT32_MAX) return false;
        }
        if (p.inv_idx_reg != NO_REG) {
            t0_has_rem = false;
            if (emit(IR_MOVSXD_RR, t0, p.inv_idx_reg) == UINT32_MAX) return false;
            if (emit(IR_LEA_SIB, p.hoist_gp, p.hoist_gp, 0ULL,
                     ((uint32_t)p.scale_shift << 8) | (uint32_t)t0) == UINT32_MAX) return false;
        }
    }

    // --------------------------------------------------------
    //   D. Runtime Non-Overlap Alias Guards for every (store_pg, other_pg) pair!
    //      Reuse t0 (rem) for single pair, or cache D = rem<<scale in t2 across multi-pair same-scale checks!
    // --------------------------------------------------------
    uint32_t n_alias_pairs = 0u;
    for (uint8_t a = 0u; a < va.n_pgs; a++) {
        if (!sc.pgs[a].has_store) continue;
        for (uint8_t b = 0u; b < va.n_pgs; b++) {
            if (b == a) continue;
            if (b < a && sc.pgs[b].has_store) continue;
            n_alias_pairs++;
        }
    }
    if (n_alias_pairs > 14u) return false;

    if (n_alias_pairs > 0u) {
        uint8_t t2 = (n_alias_pairs > 1u && gp_cursor < n_free_gp) ? free_gps[gp_cursor++] : NO_REG;
        uint8_t cached_scale = 255u;
        for (uint8_t a = 0u; a < va.n_pgs; a++) {
            if (!sc.pgs[a].has_store) continue;
            const PtrGroup& pa = sc.pgs[a];
            for (uint8_t b = 0u; b < va.n_pgs; b++) {
                if (b == a) continue;
                if (b < a && sc.pgs[b].has_store) continue;
                const PtrGroup& pb = sc.pgs[b];

                if (pa.scale_shift == pb.scale_shift) {
                    int64_t d_a  = (int64_t)pa.max_disp - (int64_t)pb.min_disp;
                    int64_t d_ab = ((int64_t)pa.max_disp - (int64_t)pa.min_disp) +
                                   ((int64_t)pb.max_disp - (int64_t)pb.min_disp);
                    uint8_t d_reg = t0;
                    if (t2 != NO_REG) {
                        if (cached_scale != pa.scale_shift) {
                            if (t0_has_rem) {
                                if (emit(IR_MOV_RR64, t2, t0) == UINT32_MAX) return false;
                                if (pa.scale_shift > 0u && emit(IR_SHL_I64, t2, pa.scale_shift) == UINT32_MAX) return false;
                                t0_has_rem = false;
                            } else {
                                if (!emit_load_excl_bound(t2)) return false;
                                if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64,
                                         t1, ld.iv_reg) == UINT32_MAX) return false;
                                if (emit(IR_SUB_RR64, t2, t1) == UINT32_MAX) return false;
                                if (pa.scale_shift > 0u && emit(IR_SHL_I64, t2, pa.scale_shift) == UINT32_MAX) return false;
                            }
                            cached_scale = pa.scale_shift;
                        }
                        d_reg = t2;
                    } else {
                        if (t0_has_rem) {
                            if (pa.scale_shift > 0u && emit(IR_SHL_I64, t0, pa.scale_shift) == UINT32_MAX) return false;
                            t0_has_rem = false;
                        } else {
                            if (!emit_load_excl_bound(t0)) return false;
                            if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64,
                                     t1, ld.iv_reg) == UINT32_MAX) return false;
                            if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
                            if (pa.scale_shift > 0u && emit(IR_SHL_I64, t0, pa.scale_shift) == UINT32_MAX) return false;
                        }
                    }
                    // t1 = (pa - pb) + D + (d_a - 1)
                    if (emit(IR_MOV_RR64, t1, pa.hoist_gp) == UINT32_MAX) return false;
                    if (emit(IR_SUB_RR64, t1, pb.hoist_gp) == UINT32_MAX) return false;
                    if (emit(IR_LEA_SIB, t1, t1, (uint64_t)(int64_t)(d_a - 1LL),
                             (uint32_t)d_reg) == UINT32_MAX) return false;
                    // t0 = 2*D + d_ab - 1
                    if (emit(IR_LEA_SIB, t0, d_reg, (uint64_t)(int64_t)(d_ab - 1LL),
                             (uint32_t)d_reg) == UINT32_MAX) return false;
                    if (emit(IR_CMP_RR64, t1, t0) == UINT32_MAX) return false;
                    if (!emit_jcc_tail(CC_B)) return false;
                } else {
                    t0_has_rem = false;
                    // Mixed-scale exact 2-branch range check
                    if (!emit_load_excl_bound(t0)) return false;
                    if (emit(IR_LEA_SIB, t0, pa.hoist_gp, (uint64_t)(int64_t)pa.max_disp,
                             ((uint32_t)pa.scale_shift << 8) | (uint32_t)t0) == UINT32_MAX) return false;
                    if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64,
                             t1, ld.iv_reg) == UINT32_MAX) return false;
                    if (emit(IR_LEA_SIB, t1, pb.hoist_gp, (uint64_t)(int64_t)pb.min_disp,
                             ((uint32_t)pb.scale_shift << 8) | (uint32_t)t1) == UINT32_MAX) return false;
                    if (emit(IR_CMP_RR64, t0, t1) == UINT32_MAX) return false;
                    uint32_t j_ok = emit(IR_JCC, CC_BE, 0u, 0ULL);
                    if (j_ok == UINT32_MAX) return false;

                    if (!emit_load_excl_bound(t0)) return false;
                    if (emit(IR_LEA_SIB, t0, pb.hoist_gp, (uint64_t)(int64_t)pb.max_disp,
                             ((uint32_t)pb.scale_shift << 8) | (uint32_t)t0) == UINT32_MAX) return false;
                    if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64,
                             t1, ld.iv_reg) == UINT32_MAX) return false;
                    if (emit(IR_LEA_SIB, t1, pa.hoist_gp, (uint64_t)(int64_t)pa.min_disp,
                             ((uint32_t)pa.scale_shift << 8) | (uint32_t)t1) == UINT32_MAX) return false;
                    if (emit(IR_CMP_RR64, t0, t1) == UINT32_MAX) return false;
                    if (!emit_jcc_tail(CC_A)) return false;

                    sc.out_buf[j_ok].imm = (uint64_t)out_pos;
                }
            }
        }
    }

    // --------------------------------------------------------
    //   E. Pre-Loop Hoisted Broadcasts & Loop Limit Setup
    // --------------------------------------------------------
    auto emit_materialize_scalar_to_ymm = [&](const DagNode& d, uint8_t dst_vreg, uint8_t req_et) -> bool {
        uint8_t et = (d.et != ET_NONE) ? d.et : req_et;
        bool is_128 = (va.vf == 4u && elem_size_bytes(et) == 4u);
        uint32_t aux128 = is_128 ? 0x100u : 0u;
        uint32_t mem128 = is_128 ? 0x10000u : 0u;
        if (va.is_pure_u8) {
            if (d.kind == DK_CONST) {
                if ((d.imm & 0xFFULL) == 0ULL) {
                    return emit(IR_VPXOR, dst_vreg, dst_vreg, 0ULL, (uint32_t)dst_vreg) != UINT32_MAX;
                }
                if (emit(IR_MOV_RI32, t0, 0u, d.imm & 0xFFULL) == UINT32_MAX) return false;
                if (emit(IR_VMOVD_XR, dst_vreg, t0) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTB_YR, dst_vreg, dst_vreg, 0ULL, 0u) != UINT32_MAX;
            }
            if (d.kind == DK_INV_GP) {
                if (emit(IR_VMOVD_XR, dst_vreg, d.r1) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTB_YR, dst_vreg, dst_vreg, 0ULL, 0u) != UINT32_MAX;
            }
            if (d.kind == DK_INV_XMM_GP32 || d.kind == DK_INV_XMM_GP64) {
                return emit(IR_VPBROADCASTB_YR, dst_vreg, d.r1, 0ULL, 0u) != UINT32_MAX;
            }
            if (d.kind == DK_INV_RBP_32 || d.kind == DK_INV_RBP_ZX8 || d.kind == DK_INV_RBP_SX8) {
                uint8_t lop = (d.kind == DK_INV_RBP_32) ? IR_MOV_RM32 : IR_MOVZX_RM8;
                if (emit(lop, t0, RBP, d.imm) == UINT32_MAX) return false;
                if (emit(IR_VMOVD_XR, dst_vreg, t0) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTB_YR, dst_vreg, dst_vreg, 0ULL, 0u) != UINT32_MAX;
            }
            return false;
        }
        if (d.kind == DK_INV_XMM) {
            if (et == ET_F64) return emit(IR_VBROADCASTSD_YR, dst_vreg, d.r1) != UINT32_MAX;
            return emit(IR_VBROADCASTSS_YR, dst_vreg, d.r1, 0ULL, aux128) != UINT32_MAX;
        }
        if (d.kind == DK_INV_RBP_F64) {
            return emit(IR_VBROADCASTSD_YM, dst_vreg, RBP, d.imm, 0u) != UINT32_MAX;
        }
        if (d.kind == DK_INV_RBP_F32) {
            return emit(IR_VBROADCASTSS_YM, dst_vreg, RBP, d.imm, mem128) != UINT32_MAX;
        }
        if (d.kind == DK_INV_RBP_32) {
            return emit(IR_VPBROADCASTD_YM, dst_vreg, RBP, d.imm, mem128) != UINT32_MAX;
        }
        if (d.kind == DK_INV_RBP_64) {
            return emit(IR_VPBROADCASTQ_YM, dst_vreg, RBP, d.imm, 0u) != UINT32_MAX;
        }
        if (d.kind == DK_INV_RBP_ZX8 || d.kind == DK_INV_RBP_SX8 ||
            d.kind == DK_INV_RBP_ZX16 || d.kind == DK_INV_RBP_SX16) {
            uint8_t lop = (d.kind == DK_INV_RBP_ZX8) ? IR_MOVZX_RM8 :
                          ((d.kind == DK_INV_RBP_SX8) ? IR_MOVSX_RM8 :
                           ((d.kind == DK_INV_RBP_ZX16) ? IR_MOVZX_RM16 : IR_MOVSX_RM16));
            if (emit(lop, t0, RBP, d.imm) == UINT32_MAX) return false;
            if (emit(IR_VMOVD_XR, dst_vreg, t0) == UINT32_MAX) return false;
            return emit(IR_VPBROADCASTD_YR, dst_vreg, dst_vreg, 0ULL, aux128) != UINT32_MAX;
        }
        if (d.kind == DK_INV_GP) {
            if (et == ET_I64) {
                if (emit(IR_VMOVQ_XR, dst_vreg, d.r1) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTQ_YR, dst_vreg, dst_vreg, 0ULL, 0u) != UINT32_MAX;
            } else {
                if (emit(IR_VMOVD_XR, dst_vreg, d.r1) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTD_YR, dst_vreg, dst_vreg, 0ULL, aux128) != UINT32_MAX;
            }
        }
        if (d.kind == DK_INV_XMM_GP32 || d.kind == DK_INV_XMM_GP64) {
            if (et == ET_I64) {
                return emit(IR_VPBROADCASTQ_YR, dst_vreg, d.r1, 0ULL, 0u) != UINT32_MAX;
            } else {
                return emit(IR_VPBROADCASTD_YR, dst_vreg, d.r1, 0ULL, aux128) != UINT32_MAX;
            }
        }
        if (d.kind == DK_CONST || d.kind == DK_CONST_FP) {
            if (d.imm == 0ULL) {
                return emit(IR_VPXOR, dst_vreg, dst_vreg, 0ULL, (uint32_t)dst_vreg | aux128) != UINT32_MAX;
            }
            if (et == ET_F64 || et == ET_I64) {
                if (emit(IR_MOV_RI64, t0, 0u, d.imm) == UINT32_MAX) return false;
                if (emit(IR_VMOVQ_XR, dst_vreg, t0) == UINT32_MAX) return false;
                return emit((et == ET_F64) ? IR_VBROADCASTSD_YR : IR_VPBROADCASTQ_YR, dst_vreg, dst_vreg) != UINT32_MAX;
            } else {
                if (emit(IR_MOV_RI32, t0, 0u, d.imm & 0xFFFFFFFFULL) == UINT32_MAX) return false;
                if (emit(IR_VMOVD_XR, dst_vreg, t0) == UINT32_MAX) return false;
                return emit((et == ET_F32) ? IR_VBROADCASTSS_YR : IR_VPBROADCASTD_YR,
                            dst_vreg, dst_vreg, 0ULL, aux128) != UINT32_MAX;
            }
        }
        return false;
    };

    // Infer element types for DK_INV_GP / DK_CONST nodes from their consumers
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        const DagNode& d = sc.dag[i];
        if (!d.is_needed || d.et == ET_NONE) continue;
        if (d.lhs < va.n_nodes && sc.dag[d.lhs].et == ET_NONE) sc.dag[d.lhs].et = d.et;
        if (d.rhs < va.n_nodes && sc.dag[d.rhs].et == ET_NONE) sc.dag[d.rhs].et = d.et;
        if (d.third < va.n_nodes && sc.dag[d.third].et == ET_NONE) sc.dag[d.third].et = d.et;
    }
    for (uint8_t s = 0u; s < va.n_stores; s++) {
        uint16_t vn = sc.stores[s].val_node;
        if (vn < va.n_nodes && sc.dag[vn].et == ET_NONE) sc.dag[vn].et = sc.stores[s].et;
    }

    // Emit hoisted broadcasts
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        const DagNode& d = sc.dag[i];
        if (!d.is_needed || !d.hoisted) continue;
        if (!emit_materialize_scalar_to_ymm(d, d.vreg, d.et)) return false;
    }
    if (mask8_ymm != NO_REG) {
        uint32_t m128 = (va.vf == 4u) ? 0x100u : 0u;
        if (emit(IR_MOV_RI32, t0, 0u, 0xFFULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVD_XR, mask8_ymm, t0) == UINT32_MAX) return false;
        if (emit(IR_VPBROADCASTD_YR, mask8_ymm, mask8_ymm, 0ULL, m128) == UINT32_MAX) return false;
    }
    if (mask16_ymm != NO_REG) {
        uint32_t m128 = (va.vf == 4u) ? 0x100u : 0u;
        if (emit(IR_MOV_RI32, t0, 0u, 0xFFFFULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVD_XR, mask16_ymm, t0) == UINT32_MAX) return false;
        if (emit(IR_VPBROADCASTD_YR, mask16_ymm, mask16_ymm, 0ULL, m128) == UINT32_MAX) return false;
    }

    // Zero reduction accumulator if needed
    if (va.has_red) {
        uint32_t aux128 = (va.vf == 4u && va.red_et == ET_I32) ? 0x100u : 0u;
        if (emit(IR_VPXOR, red_ymm, red_ymm, 0ULL, (uint32_t)red_ymm | aux128) == UINT32_MAX) return false;
    }

    // Extend iv_reg once to 64-bit before entering vector loop, and compute lim into t1 if runtime bound!
    if (ld.is_32bit) {
        if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, ld.iv_reg, ld.iv_reg) == UINT32_MAX) return false;
    }
    bool lim_is_imm = (ld.bound_kind == 0u);
    int64_t lim_imm_val = 0;
    int64_t lim2_imm_val = 0;
    int64_t lim4_imm_val = 0;
    if (lim_is_imm) {
        int64_t bexcl = ld.bound_imm + (ld.is_inclusive ? 1LL : 0LL) + (int64_t)ld.bound_off - (int64_t)va.clamp_hi;
        lim_imm_val  = bexcl - (int64_t)va.vf;
        lim2_imm_val = bexcl - (int64_t)(2u * va.vf);
        lim4_imm_val = bexcl - 4LL;
        if (lim_imm_val < INT32_MIN || lim_imm_val > INT32_MAX) lim_is_imm = false;
        if (do_red4_tail && (lim4_imm_val < INT32_MIN || lim4_imm_val > INT32_MAX || (ld.is_unsigned && bexcl < 8LL))) {
            lim_is_imm = false;
        }
        if (do_unroll2 && (lim2_imm_val < INT32_MIN || lim2_imm_val > INT32_MAX ||
                           (ld.is_unsigned && bexcl < (int64_t)(2u * va.vf)))) {
            do_unroll2 = false;
        }
    }
    if (!lim_is_imm) {
        if (!emit_load_excl_bound(t1)) return false;
        if (emit(IR_SUB_RI64, t1, 0u, (uint64_t)(do_red4_tail ? 4u : va.vf)) == UINT32_MAX) return false;
    }

    // --------------------------------------------------------
    //   F. Emit AVX2 Vector Loop Body (Optional 2x-Unrolled L_vec2 + 1x-VF L_vec1 + Optional 4-wide XMM Red Tail)
    // --------------------------------------------------------
    auto emit_dag_pass = [&](bool sec, bool force_128 = false) -> bool {
        auto node_vreg = [&](const DagNode& d) -> uint8_t { return sec ? d.vreg2 : d.vreg; };
        auto resolve_opnd = [&](uint16_t nid, uint8_t req_et, uint8_t& out_vreg) -> bool {
            const DagNode& d = sc.dag[nid];
            uint8_t vr = node_vreg(d);
            if (vr != NO_REG) { out_vreg = vr; return true; }
            if (!emit_materialize_scalar_to_ymm(d, scratch_ymm, req_et)) return false;
            out_vreg = scratch_ymm;
            return true;
        };

        for (uint16_t i = 0u; i < va.n_nodes; i++) {
            const DagNode& d = sc.dag[i];
            if (!d.is_needed || d.hoisted) continue;
            bool is_128 = force_128 || (va.vf == 4u && elem_size_bytes(d.et) == 4u);
            uint32_t aux128 = is_128 ? 0x100u : 0u;
            uint32_t mem128 = is_128 ? 0x10000u : 0u;
            uint8_t dv = node_vreg(d);

            if (d.kind == DK_VEC_LOAD) {
                const PtrGroup& p = sc.pgs[d.r1];
                int32_t off = d.disp + (sec ? (int32_t)((uint32_t)va.vf << p.scale_shift) : 0);
                uint32_t maux = 0x8000u | mem128 | ((uint32_t)p.scale_shift << 8) | (uint32_t)ld.iv_reg;
                if (d.imm == (uint64_t)LD_PAIR32_LO || d.imm == (uint64_t)LD_PAIR32_HI) {
                    uint8_t shuf = (d.imm == (uint64_t)LD_PAIR32_LO) ? 0x88u : 0xDDu;
                    uint32_t m256 = 0x8000u | ((uint32_t)p.scale_shift << 8) | (uint32_t)ld.iv_reg;
                    if (va.vf == 8u) {
                        if (emit(IR_VMOVDQU_YM, dv, p.hoist_gp, (uint64_t)(int64_t)off, m256) == UINT32_MAX) return false;
                        if (emit(IR_VMOVDQU_YM, scratch_ymm, p.hoist_gp, (uint64_t)(int64_t)(off + 32), m256) == UINT32_MAX) return false;
                        if (emit(IR_VPSHUFD_I, dv, dv, (uint64_t)shuf, 0u) == UINT32_MAX) return false;
                        if (emit(IR_VPSHUFD_I, scratch_ymm, scratch_ymm, (uint64_t)shuf, 0u) == UINT32_MAX) return false;
                        if (emit(IR_VPUNPCKLQDQ, dv, dv, 0ULL, (uint32_t)scratch_ymm) == UINT32_MAX) return false;
                        if (emit(IR_VPERMQ_I, dv, dv, 0xD8ULL, 0u) == UINT32_MAX) return false;
                    } else {
                        if (emit(IR_VMOVDQU_YM, dv, p.hoist_gp, (uint64_t)(int64_t)off, m256) == UINT32_MAX) return false;
                        if (emit(IR_VPSHUFD_I, dv, dv, (uint64_t)shuf, 0u) == UINT32_MAX) return false;
                        if (emit(IR_VPERMQ_I, dv, dv, 0x08ULL, 0u) == UINT32_MAX) return false;
                    }
                } else {
                    uint8_t lop = IR_VMOVDQU_YM;
                    if (va.is_pure_u8) {
                        lop = IR_VMOVDQU_YM;
                    } else if (d.imm == (uint64_t)LD_ZX8) {
                        lop = IR_VPMOVZXBD_YM;
                    } else if (d.imm == (uint64_t)LD_SX8) {
                        lop = IR_VPMOVSXBD_YM;
                    } else if (d.imm == (uint64_t)LD_ZX16) {
                        lop = IR_VPMOVZXWD_YM;
                    } else if (d.imm == (uint64_t)LD_SX16) {
                        lop = IR_VPMOVSXWD_YM;
                    } else {
                        lop = (d.et == ET_F64) ? IR_VMOVUPD_YM :
                              ((d.et == ET_F32) ? IR_VMOVUPS_YM : IR_VMOVDQU_YM);
                    }
                    if (emit(lop, dv, p.hoist_gp, (uint64_t)(int64_t)off, maux) == UINT32_MAX) return false;
                }
            } else if (d.kind == DK_VEC_SDIV_POW2) {
                uint8_t s1 = NO_REG;
                if (!resolve_opnd(d.lhs, ET_I32, s1)) return false;
                if (emit(IR_VPSRAD_I, scratch_ymm, s1, 31ULL, aux128) == UINT32_MAX) return false;
                if (emit(IR_VPSRLD_I, scratch_ymm, scratch_ymm, (uint64_t)(32 - d.disp), aux128) == UINT32_MAX) return false;
                if (emit(IR_VPADDD, dv, s1, 0ULL, (uint32_t)scratch_ymm | aux128) == UINT32_MAX) return false;
                if (emit(IR_VPSRAD_I, dv, dv, (uint64_t)d.disp, aux128) == UINT32_MAX) return false;
            } else if (d.kind == DK_VEC_OP) {
                if (d.r1 == VOP_ABS_S32) {
                    uint8_t s1 = NO_REG;
                    if (!resolve_opnd(d.lhs, ET_I32, s1)) return false;
                    if (emit(IR_VPABSD, dv, s1, 0ULL, aux128) == UINT32_MAX) return false;
                } else if (d.r1 == VOP_SHL_I || d.r1 == VOP_SHR_I || d.r1 == VOP_SAR_I) {
                    uint8_t s1 = NO_REG;
                    if (!resolve_opnd(d.lhs, d.et, s1)) return false;
                    uint8_t sop = IR_VPSLLD_I;
                    if (d.et == ET_I32) {
                        sop = (d.r1 == VOP_SHL_I) ? IR_VPSLLD_I : ((d.r1 == VOP_SHR_I) ? IR_VPSRLD_I : IR_VPSRAD_I);
                    } else {
                        sop = (d.r1 == VOP_SHL_I) ? IR_VPSLLQ_I : IR_VPSRLQ_I;
                    }
                    if (emit(sop, dv, s1, (uint64_t)(uint8_t)d.disp, aux128) == UINT32_MAX) return false;
                } else if (d.r1 == VOP_FMADD) {
                    uint8_t sa = NO_REG, sb = NO_REG, sc_r = NO_REG;
                    int unhoisted = (node_vreg(sc.dag[d.lhs]) == NO_REG ? 1 : 0) +
                                    (node_vreg(sc.dag[d.rhs]) == NO_REG ? 1 : 0) +
                                    (node_vreg(sc.dag[d.third]) == NO_REG ? 1 : 0);
                    if (unhoisted > 1) return false;
                    if (!resolve_opnd(d.lhs, d.et, sa)) return false;
                    if (!resolve_opnd(d.rhs, d.et, sb)) return false;
                    if (!resolve_opnd(d.third, d.et, sc_r)) return false;
                    if (dv != sc_r) {
                        if (emit(IR_VMOVAPD_RR, dv, sc_r, 0ULL, aux128) == UINT32_MAX) return false;
                    }
                    uint8_t fop = (d.et == ET_F64) ? IR_VFMADD231PD : IR_VFMADD231PS;
                    if (emit(fop, dv, sa, 0ULL, (uint32_t)sb | aux128) == UINT32_MAX) return false;
                } else {
                    if (node_vreg(sc.dag[d.lhs]) == NO_REG && node_vreg(sc.dag[d.rhs]) == NO_REG) return false;
                    uint8_t s1 = NO_REG, s2 = NO_REG;
                    if (!resolve_opnd(d.lhs, d.et, s1)) return false;
                    if (!resolve_opnd(d.rhs, d.et, s2)) return false;
                    uint8_t vop_ir = IR_NOP;
                    if (va.is_pure_u8) {
                        if (d.r1 == VOP_ADD)       vop_ir = IR_VPADDB;
                        else if (d.r1 == VOP_SUB)  vop_ir = IR_VPSUBB;
                        else if (d.r1 == VOP_AND)  vop_ir = IR_VPAND;
                        else if (d.r1 == VOP_OR)   vop_ir = IR_VPOR;
                        else if (d.r1 == VOP_XOR)  vop_ir = IR_VPXOR;
                        else if (d.r1 == VOP_ANDN) vop_ir = IR_VPANDN;
                    } else if (d.et == ET_F64) {
                        if (d.r1 == VOP_ADD) vop_ir = IR_VADDPD;
                        else if (d.r1 == VOP_SUB) vop_ir = IR_VSUBPD;
                        else if (d.r1 == VOP_MUL) vop_ir = IR_VMULPD;
                        else if (d.r1 == VOP_DIV) vop_ir = IR_VDIVPD;
                    } else if (d.et == ET_F32) {
                        if (d.r1 == VOP_ADD) vop_ir = IR_VADDPS;
                        else if (d.r1 == VOP_SUB) vop_ir = IR_VSUBPS;
                        else if (d.r1 == VOP_MUL) vop_ir = IR_VMULPS;
                        else if (d.r1 == VOP_DIV) vop_ir = IR_VDIVPS;
                    } else if (d.et == ET_I32) {
                        if (d.r1 == VOP_ADD)          vop_ir = IR_VPADDD;
                        else if (d.r1 == VOP_SUB)     vop_ir = IR_VPSUBD;
                        else if (d.r1 == VOP_MUL)     vop_ir = IR_VPMULLD;
                        else if (d.r1 == VOP_AND)     vop_ir = IR_VPAND;
                        else if (d.r1 == VOP_OR)      vop_ir = IR_VPOR;
                        else if (d.r1 == VOP_XOR)     vop_ir = IR_VPXOR;
                        else if (d.r1 == VOP_ANDN)    vop_ir = IR_VPANDN;
                        else if (d.r1 == VOP_MIN_S32) vop_ir = IR_VPMINSD;
                        else if (d.r1 == VOP_MAX_S32) vop_ir = IR_VPMAXSD;
                        else if (d.r1 == VOP_MIN_U32) vop_ir = IR_VPMINUD;
                        else if (d.r1 == VOP_MAX_U32) vop_ir = IR_VPMAXUD;
                    } else if (d.et == ET_I64) {
                        if (d.r1 == VOP_ADD)       vop_ir = IR_VPADDQ;
                        else if (d.r1 == VOP_SUB)  vop_ir = IR_VPSUBQ;
                        else if (d.r1 == VOP_AND)  vop_ir = IR_VPAND;
                        else if (d.r1 == VOP_OR)   vop_ir = IR_VPOR;
                        else if (d.r1 == VOP_XOR)  vop_ir = IR_VPXOR;
                        else if (d.r1 == VOP_ANDN) vop_ir = IR_VPANDN;
                    }
                    if (vop_ir == IR_NOP) return false;
                    if (emit(vop_ir, dv, s1, 0ULL, (uint32_t)s2 | aux128) == UINT32_MAX) return false;
                }
            }
        }
        return true;
    };

    auto emit_stores_pass = [&](bool sec) -> bool {
        for (uint8_t s = 0u; s < va.n_stores; s++) {
            const VecStoreRec& sr = sc.stores[s];
            const PtrGroup& p = sc.pgs[sr.ptr_group];
            bool is_128 = (va.vf == 4u && elem_size_bytes(sr.et) == 4u);
            uint32_t aux128 = is_128 ? 0x100u : 0u;
            uint32_t mem128 = is_128 ? 0x10000u : 0u;
            const DagNode& vd = sc.dag[sr.val_node];
            uint8_t sv = sec ? vd.vreg2 : vd.vreg;
            if (sv == NO_REG) {
                if (!emit_materialize_scalar_to_ymm(vd, scratch_ymm, sr.et)) return false;
                sv = scratch_ymm;
            }
            int32_t off = sr.disp + (sec ? (int32_t)((uint32_t)va.vf << p.scale_shift) : 0);
            uint32_t sib_aux = 0x8000u | ((uint32_t)p.scale_shift << 8) | (uint32_t)ld.iv_reg;
            if (va.is_pure_u8) {
                if (emit(IR_VMOVDQU_MY, p.hoist_gp, sv, (uint64_t)(int64_t)off, sib_aux) == UINT32_MAX) return false;
            } else if (sr.store_w == 1u) {
                // Exact modular C `(uint8_t)val32` narrowing pack (linear order [0..7] or [0..3])!
                if (emit(IR_VPAND, scratch_ymm, sv, 0ULL, (uint32_t)mask8_ymm | aux128) == UINT32_MAX) return false;
                if (va.vf == 8u) {
                    if (emit(IR_VEXTRACTI128, scratch_ymm2, scratch_ymm, 1ULL) == UINT32_MAX) return false;
                    if (emit(IR_VPACKUSDW, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm2 | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VPACKUSWB, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm  | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VMOVQ_MX, p.hoist_gp, scratch_ymm, (uint64_t)(int64_t)off, sib_aux) == UINT32_MAX) return false;
                } else {
                    if (emit(IR_VPACKUSDW, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VPACKUSWB, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VMOVD_MX, p.hoist_gp, scratch_ymm, (uint64_t)(int64_t)off, sib_aux) == UINT32_MAX) return false;
                }
            } else if (sr.store_w == 2u) {
                // Exact modular C `(uint16_t)val32` narrowing pack (linear order [0..7] or [0..3])!
                if (emit(IR_VPAND, scratch_ymm, sv, 0ULL, (uint32_t)mask16_ymm | aux128) == UINT32_MAX) return false;
                if (va.vf == 8u) {
                    if (emit(IR_VEXTRACTI128, scratch_ymm2, scratch_ymm, 1ULL) == UINT32_MAX) return false;
                    if (emit(IR_VPACKUSDW, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm2 | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VMOVDQU_MY, p.hoist_gp, scratch_ymm, (uint64_t)(int64_t)off, sib_aux | 0x10000u) == UINT32_MAX) return false;
                } else {
                    if (emit(IR_VPACKUSDW, scratch_ymm, scratch_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
                    if (emit(IR_VMOVQ_MX, p.hoist_gp, scratch_ymm, (uint64_t)(int64_t)off, sib_aux) == UINT32_MAX) return false;
                }
            } else {
                uint32_t maux = sib_aux | mem128;
                uint8_t sop = (sr.et == ET_F64) ? IR_VMOVUPD_MY :
                              ((sr.et == ET_F32) ? IR_VMOVUPS_MY : IR_VMOVDQU_MY);
                if (emit(sop, p.hoist_gp, sv, (uint64_t)(int64_t)off, maux) == UINT32_MAX) return false;
            }
        }
        return true;
    };

    if (do_unroll2) {
        // Check (lim1 - iv) >= VF  <==>  rem >= 2*VF (zero overflow/underflow for both signed & unsigned!)
        if (lim_is_imm) {
            if (emit(IR_MOV_RI64, t0, 0u, (uint64_t)lim_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_MOV_RR64, t0, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_SUB_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        uint32_t j_to_vec1 = emit(IR_JCC, CC_B, 0u, 0ULL);
        if (j_to_vec1 == UINT32_MAX) return false;

        if (!lim_is_imm) {
            if (emit(IR_SUB_RI64, t1, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        }
        uint32_t L_vec2 = out_pos;
        if (!emit_dag_pass(false)) return false;
        if (!emit_dag_pass(true))  return false;
        if (!emit_stores_pass(false)) return false;
        if (!emit_stores_pass(true))  return false;
        if (emit(IR_ADD_RI64, ld.iv_reg, 0u, (uint64_t)(2u * va.vf)) == UINT32_MAX) return false;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim2_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_JCC, ld.is_unsigned ? CC_BE : CC_LE, 0u, (uint64_t)L_vec2) == UINT32_MAX) return false;

        if (!lim_is_imm) {
            if (emit(IR_ADD_RI64, t1, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim_imm_val) == UINT32_MAX) return false;
        }
        uint32_t j_to_done = emit(IR_JCC, ld.is_unsigned ? CC_A : CC_G, 0u, 0ULL);
        if (j_to_done == UINT32_MAX) return false;

        uint32_t L_vec1 = out_pos;
        sc.out_buf[j_to_vec1].imm = (uint64_t)L_vec1;
        if (!emit_dag_pass(false)) return false;
        if (!emit_stores_pass(false)) return false;
        if (emit(IR_ADD_RI64, ld.iv_reg, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_JCC, ld.is_unsigned ? CC_BE : CC_LE, 0u, (uint64_t)L_vec1) == UINT32_MAX) return false;

        sc.out_buf[j_to_done].imm = (uint64_t)out_pos;
    } else if (do_red4_tail) {
        // Hybrid 8-wide YMM loop + 4-wide 128-bit XMM remainder step (handles 4..7-tap filters & 4-elem tails!)
        if (lim_is_imm) {
            if (emit(IR_MOV_RI64, t0, 0u, (uint64_t)lim4_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_MOV_RR64, t0, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_SUB_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 4ULL) == UINT32_MAX) return false;
        uint32_t j_skip8 = emit(IR_JCC, CC_B, 0u, 0ULL);
        if (j_skip8 == UINT32_MAX) return false;

        if (!lim_is_imm) {
            if (emit(IR_SUB_RI64, t1, 0u, 4ULL) == UINT32_MAX) return false;
        }
        uint32_t L_vec8 = out_pos;
        if (!emit_dag_pass(false, false)) return false;
        {
            const DagNode& rd = sc.dag[va.red_val_node];
            uint8_t rv = rd.vreg;
            if (rv == NO_REG) {
                if (!emit_materialize_scalar_to_ymm(rd, scratch_ymm, va.red_et)) return false;
                rv = scratch_ymm;
            }
            uint8_t rop = (va.red_op == VOP_XOR) ? IR_VPXOR : IR_VPADDD;
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)rv) == UINT32_MAX) return false;
        }
        if (emit(IR_ADD_RI64, ld.iv_reg, 0u, 8ULL) == UINT32_MAX) return false;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_JCC, ld.is_unsigned ? CC_BE : CC_LE, 0u, (uint64_t)L_vec8) == UINT32_MAX) return false;

        {
            uint8_t rop = (va.red_op == VOP_XOR) ? IR_VPXOR : IR_VPADDD;
            if (emit(IR_VEXTRACTI128, scratch_ymm, red_ymm, 1ULL) == UINT32_MAX) return false;
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
        }
        if (!lim_is_imm) {
            if (emit(IR_ADD_RI64, t1, 0u, 4ULL) == UINT32_MAX) return false;
        }

        sc.out_buf[j_skip8].imm = (uint64_t)out_pos;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim4_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        uint32_t j_skip4 = emit(IR_JCC, ld.is_unsigned ? CC_A : CC_G, 0u, 0ULL);
        if (j_skip4 == UINT32_MAX) return false;

        if (!emit_dag_pass(false, true)) return false;
        {
            const DagNode& rd = sc.dag[va.red_val_node];
            uint8_t rv = rd.vreg;
            if (rv == NO_REG) {
                if (!emit_materialize_scalar_to_ymm(rd, scratch_ymm, va.red_et)) return false;
                rv = scratch_ymm;
            }
            uint8_t rop = (va.red_op == VOP_XOR) ? IR_VPXOR : IR_VPADDD;
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)rv | 0x100u) == UINT32_MAX) return false;
        }
        if (emit(IR_ADD_RI64, ld.iv_reg, 0u, 4ULL) == UINT32_MAX) return false;
        sc.out_buf[j_skip4].imm = (uint64_t)out_pos;
    } else {
        uint32_t L_vec = out_pos;
        if (!emit_dag_pass(false)) return false;
        if (!emit_stores_pass(false)) return false;

        // Emit reduction accumulate
        if (va.has_red) {
            const DagNode& rd = sc.dag[va.red_val_node];
            uint8_t rv = rd.vreg;
            if (rv == NO_REG) {
                if (!emit_materialize_scalar_to_ymm(rd, scratch_ymm, va.red_et)) return false;
                rv = scratch_ymm;
            }
            bool is_128 = (va.vf == 4u && va.red_et == ET_I32);
            uint32_t aux128 = is_128 ? 0x100u : 0u;
            uint8_t rop = (va.red_op == VOP_XOR) ? IR_VPXOR : ((va.red_et == ET_I64) ? IR_VPADDQ : IR_VPADDD);
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)rv | aux128) == UINT32_MAX) return false;
        }

        // Step iv += VF and loop back while iv <= lim
        if (emit(IR_ADD_RI64, ld.iv_reg, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)lim_imm_val) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_JCC, ld.is_unsigned ? CC_BE : CC_LE, 0u, (uint64_t)L_vec) == UINT32_MAX) return false;
    }

    // --------------------------------------------------------
    //   G. Post-Loop Horizontal Reduction (if integer reduction) + VZEROUPPER!
    // --------------------------------------------------------
    if (va.has_red) {
        bool is_128 = do_red4_tail || (va.vf == 4u && va.red_et == ET_I32);
        uint8_t rop = (va.red_op == VOP_XOR) ? IR_VPXOR : ((va.red_et == ET_I64) ? IR_VPADDQ : IR_VPADDD);
        if (!is_128) {
            if (emit(IR_VEXTRACTI128, scratch_ymm, red_ymm, 1ULL) == UINT32_MAX) return false;
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
        }
        // Now 128-bit in red_ymm: fold hi64 into lo64
        if (emit(IR_VPSRLDQ_I, scratch_ymm, red_ymm, 8ULL, 0x100u) == UINT32_MAX) return false;
        if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
        if (va.red_et == ET_I32) {
            if (emit(IR_VPSRLDQ_I, scratch_ymm, red_ymm, 4ULL, 0x100u) == UINT32_MAX) return false;
            if (emit(rop, red_ymm, red_ymm, 0ULL, (uint32_t)scratch_ymm | 0x100u) == UINT32_MAX) return false;
            if (emit(IR_VMOVD_RX, t0, red_ymm) == UINT32_MAX) return false;
            if (emit((va.red_op == VOP_XOR) ? IR_XOR_RR32 : IR_ADD_RR32, va.red_reg, t0) == UINT32_MAX) return false;
        } else {
            if (emit(IR_VMOVQ_RX, t0, red_ymm) == UINT32_MAX) return false;
            if (emit((va.red_op == VOP_XOR) ? IR_XOR_RR64 : IR_ADD_RR64, va.red_reg, t0) == UINT32_MAX) return false;
        }
    }

    if (emit_loop_vzeroupper) {
        if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
    }
    return true;
}

// ============================================================
// Step 3B: Pure-VEX 2-Wide + Straight-Line 1-Elem Cleanup CSR SpMV Optimizer
//   Replaces [ld.replace_start .. ld.B] completely with pure 128-bit VEX (zero legacy SSE,
//   zero tail loop, zero VZEROUPPER, zero movsd acc copies, exact left-to-right IEEE-754 order!).
// ============================================================
__device__ __noinline__ bool try_vectorize_csr_spmv(
    const IrOp* ops, const LoopDesc& ld,
    uint8_t used_callee_mask,
    uint16_t exit_live_gp, uint16_t exit_live_xmm,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t& exit_patch_pos, uint32_t& exit_patch_pos2)
{
    exit_patch_pos  = UINT32_MAX;
    exit_patch_pos2 = UINT32_MAX;
    if (ld.bound_off != 0) return false;
    if (ld.step_tmp_reg < 16u && (exit_live_gp & (1u << ld.step_tmp_reg)) != 0u) return false;

    uint16_t body_gd = 0u, body_xd = 0u;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        // Reject ANY store in CSR SpMV dot-product body!
        if (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
            o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) return false;
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
    }

    enum CsKind : uint8_t {
        CS_UNK = 0, CS_IV, CS_INV_GP, CS_INV_RBP64,
        CS_ADDR_I32, CS_ADDR_F64, CS_GATHER_IDX, CS_GATHER_ADDR,
        CS_VAL_F64, CS_X_F64, CS_PROD_F64, CS_RED_IN, CS_RED_OUT
    };
    struct CsVal {
        uint8_t kind;
        uint8_t bk;     // PB_GP or PB_RBP_MEM
        uint8_t breg;
        uint8_t extra;  // is_signed for gather_idx, or xmm reg for red
        int32_t bdisp;
        int32_t disp;
    };
    CsVal gp[16], xm[16];
    for (uint8_t r = 0u; r < 16u; r++) {
        if (r == ld.iv_reg) {
            gp[r] = CsVal{CS_IV, 0u, r, 0u, 0, 0};
        } else if ((body_gd & (1u << r)) == 0u) {
            gp[r] = CsVal{CS_INV_GP, PB_GP, r, 0u, 0, 0};
        } else {
            gp[r] = CsVal{CS_UNK, 0u, NO_REG, 0u, 0, 0};
        }
        if ((body_xd & (1u << r)) != 0u) {
            xm[r] = CsVal{CS_RED_IN, 0u, r, r, 0, 0};
        } else {
            xm[r] = CsVal{CS_UNK, 0u, NO_REG, 0u, 0, 0};
        }
    }

    // Track single CSR gather pattern
    uint8_t  has_val = 0u, has_col = 0u, has_x = 0u, has_mul = 0u, has_add = 0u;
    uint8_t  val_bk = 0u, val_br = NO_REG; int32_t val_bd = 0, val_d = 0;
    uint8_t  col_bk = 0u, col_br = NO_REG, col_signed = 0u; int32_t col_bd = 0, col_d = 0;
    uint8_t  x_bk   = 0u, x_br   = NO_REG; int32_t x_bd   = 0, x_d   = 0;
    uint8_t  sum_x  = NO_REG;
    uint16_t body_gp_in = 0u;

    auto mark_rg = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) body_gp_in |= (uint16_t)(1u << r);
    };

    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        switch (o.op) {
            case IR_NOP: break;
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR:
                mark_rg(o.r2);
                gp[o.r1] = gp[o.r2];
                break;
            case IR_MOV_RM64:
                if (o.r2 == RBP) {
                    gp[o.r1] = CsVal{CS_INV_RBP64, PB_RBP_MEM, NO_REG, 0u, (int32_t)(int64_t)o.imm, 0};
                } else return false;
                break;
            case IR_LEA_SIB: {
                uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                if (o.r2 >= 16u || idx_r >= 16u) return false;
                mark_rg(o.r2); mark_rg(idx_r);
                const CsVal& bv = gp[o.r2];
                const CsVal& iv = gp[idx_r];
                if (bv.kind != CS_INV_GP && bv.kind != CS_INV_RBP64) return false;
                int32_t d = (int32_t)(int64_t)o.imm;
                if (iv.kind == CS_IV && (sc_sh == 2u || sc_sh == 3u)) {
                    gp[o.r1] = CsVal{(sc_sh == 2u) ? CS_ADDR_I32 : CS_ADDR_F64, bv.bk, bv.breg, 0u, bv.bdisp, d};
                } else if (iv.kind == CS_GATHER_IDX && sc_sh == 3u) {
                    gp[o.r1] = CsVal{CS_GATHER_ADDR, bv.bk, bv.breg, 0u, bv.bdisp, d};
                } else return false;
                break;
            }
            case IR_MOVSXD_RM:
            case IR_MOV_RM32: {
                mark_rg(o.r2);
                const CsVal& av = gp[o.r2];
                if (av.kind != CS_ADDR_I32 || has_col) return false;
                int32_t td = av.disp + (int32_t)(int64_t)o.imm;
                if (td < -32768 || td > 32767) return false;
                has_col = 1u; col_bk = av.bk; col_br = av.breg; col_bd = av.bdisp; col_d = td;
                col_signed = (o.op == IR_MOVSXD_RM) ? 1u : 0u;
                gp[o.r1] = CsVal{CS_GATHER_IDX, av.bk, av.breg, col_signed, av.bdisp, td};
                break;
            }
            case IR_MOVSD_XM: {
                mark_rg(o.r2);
                const CsVal& av = gp[o.r2];
                int32_t td = av.disp + (int32_t)(int64_t)o.imm;
                if (td < -32768 || td > 32767) return false;
                if (av.kind == CS_ADDR_F64 && !has_val) {
                    has_val = 1u; val_bk = av.bk; val_br = av.breg; val_bd = av.bdisp; val_d = td;
                    xm[o.r1] = CsVal{CS_VAL_F64, 0u, NO_REG, 0u, 0, 0};
                } else if (av.kind == CS_GATHER_ADDR && !has_x) {
                    has_x = 1u; x_bk = av.bk; x_br = av.breg; x_bd = av.bdisp; x_d = td;
                    xm[o.r1] = CsVal{CS_X_F64, 0u, NO_REG, 0u, 0, 0};
                } else return false;
                break;
            }
            case IR_MOVSD_RR:
                xm[o.r1] = xm[o.r2];
                break;
            case IR_MULSD: {
                if (has_mul) return false;
                uint8_t k1 = xm[o.r1].kind, k2 = xm[o.r2].kind;
                if ((k1 == CS_VAL_F64 && k2 == CS_X_F64) || (k1 == CS_X_F64 && k2 == CS_VAL_F64)) {
                    has_mul = 1u;
                    xm[o.r1] = CsVal{CS_PROD_F64, 0u, NO_REG, 0u, 0, 0};
                } else return false;
                break;
            }
            case IR_ADDSD: {
                if (has_add) return false;
                if (xm[o.r1].kind == CS_RED_IN && xm[o.r2].kind == CS_PROD_F64) {
                    has_add = 1u;
                    sum_x = xm[o.r1].extra;
                    xm[o.r1] = CsVal{CS_RED_OUT, 0u, sum_x, sum_x, 0, 0};
                } else if (xm[o.r2].kind == CS_RED_IN && xm[o.r1].kind == CS_PROD_F64) {
                    has_add = 1u;
                    sum_x = xm[o.r2].extra;
                    xm[o.r1] = CsVal{CS_RED_OUT, 0u, sum_x, sum_x, 0, 0};
                } else return false;
                break;
            }
            default:
                return false;
        }
    }

    if (!has_val || !has_col || !has_x || !has_mul || !has_add || sum_x >= 16u) return false;
    if (xm[sum_x].kind != CS_RED_OUT || xm[sum_x].extra != sum_x) return false;

    // Live-out safety check
    uint16_t allow_gp = (uint16_t)((1u << ld.iv_reg) | (1u << RSP));
    if ((body_gd & ~allow_gp & exit_live_gp) != 0u) return false;
    uint16_t allow_xm = (uint16_t)(1u << sum_x);
    if ((body_xd & ~allow_xm & exit_live_xmm) != 0u) return false;

    // Allocate free GPs
    uint16_t busy_gp = exit_live_gp | body_gp_in | (uint16_t)(1u << ld.iv_reg) |
                       (uint16_t)(1u << RSP) | (uint16_t)(1u << RBP);
    if (ld.bound_kind == 1u) busy_gp |= (uint16_t)(1u << ld.bound_reg);
    if (val_bk == PB_GP) busy_gp |= (uint16_t)(1u << val_br);
    if (col_bk == PB_GP) busy_gp |= (uint16_t)(1u << col_br);
    if (x_bk   == PB_GP) busy_gp |= (uint16_t)(1u << x_br);

    uint8_t free_gps[16];
    uint8_t n_free_gp = 0u;
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    for (int i = 0; i < 14; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) free_gps[n_free_gp++] = r;
    }

    uint8_t need_bases = (val_bk != PB_GP ? 1u : 0u) + (col_bk != PB_GP ? 1u : 0u) + (x_bk != PB_GP ? 1u : 0u);
    if (n_free_gp < need_bases + 3u) return false;
    uint8_t t1 = free_gps[0]; // lim_reg / scratch
    uint8_t g0 = free_gps[1];
    uint8_t g1 = free_gps[2];
    uint8_t g_cur = 3u;
    uint8_t p_val = (val_bk == PB_GP) ? val_br : free_gps[g_cur++];
    uint8_t p_col = (col_bk == PB_GP) ? col_br : free_gps[g_cur++];
    uint8_t p_x   = (x_bk   == PB_GP) ? x_br   : free_gps[g_cur++];

    // Allocate 4 free XMMs (disjoint from sum_x and exit_live_xmm)
    uint16_t avail_xm = (uint16_t)(0xFFFFu & ~(exit_live_xmm | (1u << sum_x)));
    if (__popc((uint32_t)avail_xm) < 4) return false;
    uint8_t xms[4];
    for (int i = 0; i < 4; i++) {
        uint8_t r = (uint8_t)(__ffs((int)avail_xm) - 1);
        avail_xm &= (uint16_t)~(1u << r);
        xms[i] = r;
    }

    auto emit = [&](uint8_t op, uint8_t r1 = 0u, uint8_t r2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, r1, r2, 0u, aux, imm};
        return p;
    };
    auto emit_load_excl_bound = [&](uint8_t dst) -> bool {
        if (ld.bound_kind == 0u) {
            int64_t b = ld.bound_imm + (ld.is_inclusive ? 1LL : 0LL);
            if (emit(IR_MOV_RI64, dst, 0u, (uint64_t)b) == UINT32_MAX) return false;
        } else if (ld.bound_kind == 1u) {
            if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64, dst, ld.bound_reg) == UINT32_MAX) return false;
            if (ld.is_inclusive && emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
        } else if (ld.bound_kind == 2u) {
            if (emit(ld.is_unsigned ? IR_MOV_RM32 : IR_MOVSXD_RM, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (ld.is_inclusive && emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
        } else {
            if (emit(IR_MOV_RM64, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (ld.is_inclusive && emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
        }
        return true;
    };

    if (ld.is_inclusive && !ld.is_32bit) return false;

    // 1. Single 0-trip entry check: if (iv >= bound_excl) goto exit (B + 1)!
    if (ld.is_32bit) {
        if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, ld.iv_reg, ld.iv_reg) == UINT32_MAX) return false;
    }
    if (!emit_load_excl_bound(t1)) return false;
    if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
    exit_patch_pos = emit(IR_JCC, ld.is_unsigned ? CC_AE : CC_GE, 0u, 0ULL);
    if (exit_patch_pos == UINT32_MAX) return false;

    // 2. Hoist any RBP-resident base pointers once
    if (val_bk != PB_GP && emit(IR_MOV_RM64, p_val, RBP, (uint64_t)(int64_t)val_bd) == UINT32_MAX) return false;
    if (col_bk != PB_GP && emit(IR_MOV_RM64, p_col, RBP, (uint64_t)(int64_t)col_bd) == UINT32_MAX) return false;
    if (x_bk   != PB_GP && emit(IR_MOV_RM64, p_x,   RBP, (uint64_t)(int64_t)x_bd)   == UINT32_MAX) return false;

    // 3. Fast 2-wide interleaved pure-VEX loop (t1 = bound_excl - 1 -> loop while iv < t1!)
    uint8_t idx_ld_op = col_signed ? IR_MOVSXD_RM : IR_MOV_RM32;
    uint32_t vaux = 0x8000u | (3u << 8) | (uint32_t)ld.iv_reg;
    if (emit(IR_SUB_RI64, t1, 0u, 1ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
    uint32_t p_skip2 = emit(IR_JCC, ld.is_unsigned ? CC_AE : CC_GE, 0u, 0ULL);
    if (p_skip2 == UINT32_MAX) return false;

    uint32_t L_spmv2 = out_pos;
    if (emit(IR_LEA_SIB, g0, p_col, (uint64_t)(int64_t)col_d, (2u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
    if (emit(idx_ld_op, g1, g0, 0ULL) == UINT32_MAX) return false;
    if (emit(idx_ld_op, g0, g0, 4ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[0], p_x,   (uint64_t)(int64_t)x_d,         0x8000u | (3u << 8) | (uint32_t)g1) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[1], p_x,   (uint64_t)(int64_t)x_d,         0x8000u | (3u << 8) | (uint32_t)g0) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[2], p_val, (uint64_t)(int64_t)(val_d + 0), vaux) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[3], p_val, (uint64_t)(int64_t)(val_d + 8), vaux) == UINT32_MAX) return false;
    if (emit(IR_VMULSD, xms[0], xms[0], 0ULL, (uint32_t)xms[2]) == UINT32_MAX) return false;
    if (emit(IR_VMULSD, xms[1], xms[1], 0ULL, (uint32_t)xms[3]) == UINT32_MAX) return false;
    if (emit(IR_VADDSD, sum_x, sum_x, 0ULL, (uint32_t)xms[0]) == UINT32_MAX) return false;
    if (emit(IR_VADDSD, sum_x, sum_x, 0ULL, (uint32_t)xms[1]) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64, ld.iv_reg, 0u, 2ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
    if (emit(IR_JCC, ld.is_unsigned ? CC_B : CC_L, 0u, (uint64_t)L_spmv2) == UINT32_MAX) return false;

    // 4. Straight-line 0-or-1-element pure-VEX cleanup (if iv == bound_excl - 1 -> 1 elem, else exit!)
    uint32_t L_rem1 = out_pos;
    sc.out_buf[p_skip2].imm = (uint64_t)L_rem1;
    if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
    exit_patch_pos2 = emit(IR_JCC, CC_NE, 0u, 0ULL);
    if (exit_patch_pos2 == UINT32_MAX) return false;
    if (emit(IR_LEA_SIB, g0, p_col, (uint64_t)(int64_t)col_d, (2u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
    if (emit(idx_ld_op, g1, g0, 0ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[0], p_x,   (uint64_t)(int64_t)x_d,   0x8000u | (3u << 8) | (uint32_t)g1) == UINT32_MAX) return false;
    if (emit(IR_VMOVSD_XM, xms[2], p_val, (uint64_t)(int64_t)val_d, vaux) == UINT32_MAX) return false;
    if (emit(IR_VMULSD, xms[0], xms[0], 0ULL, (uint32_t)xms[2]) == UINT32_MAX) return false;
    if (emit(IR_VADDSD, sum_x, sum_x, 0ULL, (uint32_t)xms[0]) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64, ld.iv_reg, 0u, 1ULL) == UINT32_MAX) return false;
    return true;
}

// ============================================================
// Step 3C: Bit-Exact 256-bit AVX2 Vectorizer for XXH3 64-bit Stripe Loops
//   Mode 8: `XXH3_accumulate_scalar` (8 unrolled lanes/stripe, hoisted acc[0..7] in YMM0/YMM1!)
//   Mode 1: `XXH3_accumulate_512_scalar` (8-iter loop with `acc[i^1] += d; acc[i] += mul32x32(d^s)`)
// ============================================================
__device__ __noinline__ bool try_vectorize_xxh3_stripe(
    const IrOp* ops, const LoopDesc& ld,
    uint8_t used_callee_mask,
    uint16_t exit_live_gp, uint16_t exit_live_xmm,
    bool emit_loop_vzeroupper,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t tail_patch_list[32], uint32_t& n_tail_patches)
{
    n_tail_patches = 0u;
    if (ld.is_32bit || !ld.is_unsigned || ld.is_inclusive) return false;
    if (ld.step_tmp_reg < 16u && (exit_live_gp & (1u << ld.step_tmp_reg)) != 0u) return false;

    uint16_t body_gd = 0u, body_xd = 0u;
    int32_t  mod_rbp[8];
    uint32_t n_mod_rbp = 0u;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        if ((o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8) && o.r1 == RBP) {
            if (n_mod_rbp < 8u) mod_rbp[n_mod_rbp++] = (int32_t)(int64_t)o.imm;
            else return false;
        }
    }
    if (body_xd != 0u) return false;
    uint16_t allow_gp = (uint16_t)((1u << ld.iv_reg) | (1u << RSP));
    if ((body_gd & ~allow_gp & exit_live_gp) != 0u) return false;

    auto is_rbp_mod = [&](int32_t disp) -> bool {
        for (uint32_t i = 0u; i < n_mod_rbp; i++) {
            if (disp >= mod_rbp[i] - 8 && disp <= mod_rbp[i] + 8) return true;
        }
        return false;
    };

    struct XxhPtr {
        uint8_t valid;
        uint8_t bk;    // PB_GP or PB_RBP_MEM
        uint8_t breg;
        int32_t bdisp;
    };
    auto ptr_eq = [](const XxhPtr& a, const XxhPtr& b) -> bool {
        return a.valid && b.valid && a.bk == b.bk &&
               ((a.bk == PB_GP) ? (a.breg == b.breg) : (a.bdisp == b.bdisp));
    };

    // Detect Mode 8 (unrolled 8 lanes per stripe) vs Mode 1 (single lane with iv ^ 1)
    bool has_xor1 = false;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        if (ops[k].op == IR_XOR_RI64 && ops[k].imm == 1ULL) { has_xor1 = true; break; }
    }

    uint8_t mode = 0u; // 8 or 1
    XxhPtr acc_p{0u, 0u, NO_REG, 0}, in_p{0u, 0u, NO_REG, 0}, sec_p{0u, 0u, NO_REG, 0};
    uint16_t body_gp_in = 0u;
    auto mark_rg = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) body_gp_in |= (uint16_t)(1u << r);
    };

    if (!has_xor1) {
        // ---- Mode 8 Symbolic Verifier (XXH3_accumulate_scalar) ----
        enum Xk : uint8_t {
            XK_UNK = 0, XK_IV, XK_IV_SHL, XK_INV_PTR, XK_BASE_PTR,
            XK_DATA, XK_SEC, XK_KEY, XK_LO32, XK_HI32, XK_PROD, XK_ACC
        };
        struct Xv {
            uint8_t kind;
            uint8_t pid;    // for XK_BASE_PTR: 0=acc,1=in,2=sec; for XK_INV_PTR: bk; for XK_IV_SHL: shift
            uint8_t lane;   // 0..7 or breg
            uint8_t flags;  // for XK_ACC: bit0=init, bit1=swap_add, bit2=mul_add
            int32_t disp;   // byte disp or rbp disp
        };
        Xv gp[16];
        for (uint8_t r = 0u; r < 16u; r++) {
            if (r == ld.iv_reg) gp[r] = Xv{XK_IV, 0u, r, 0u, 0};
            else if ((body_gd & (1u << r)) == 0u) gp[r] = Xv{XK_INV_PTR, PB_GP, r, 0u, 0};
            else gp[r] = Xv{XK_UNK, 0u, 0u, 0u, 0};
        }
        uint8_t acc_flags[8];
        for (int j = 0; j < 8; j++) acc_flags[j] = 1u; // init

        auto bind_ptr = [&](XxhPtr& slot, const Xv& iv_ptr) -> bool {
            if (iv_ptr.kind != XK_INV_PTR) return false;
            XxhPtr cand{1u, iv_ptr.pid, iv_ptr.lane, iv_ptr.disp};
            if (!slot.valid) { slot = cand; return true; }
            return ptr_eq(slot, cand);
        };

        bool ok = true;
        for (uint32_t k = ld.body_start; k < ld.step_start && ok; k++) {
            const IrOp& o = ops[k];
            switch (o.op) {
                case IR_NOP: case IR_CMP_RI64: case IR_CMP_RI32: case IR_CMP_RR64: case IR_CMP_RR32:
                case IR_TEST_RR64: case IR_TEST_RR32:
                    break;
                case IR_SETCC:
                    gp[o.r2] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    break;
                case IR_AND_RI64: case IR_AND_RI32:
                    gp[o.r1] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    break;
                case IR_MOV_RR64:
                    mark_rg(o.r2);
                    gp[o.r1] = gp[o.r2];
                    break;
                case IR_MOV_RR32:
                    mark_rg(o.r2);
                    if (gp[o.r2].kind == XK_KEY) {
                        gp[o.r1] = Xv{XK_LO32, 0u, gp[o.r2].lane, 0u, 0};
                    } else if (gp[o.r2].kind == XK_HI32) {
                        gp[o.r1] = gp[o.r2];
                    } else {
                        gp[o.r1] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    }
                    break;
                case IR_SHL_I64:
                    mark_rg(o.r1);
                    if (gp[o.r1].kind == XK_IV && (o.r2 == 3u || o.r2 == 6u)) {
                        gp[o.r1] = Xv{XK_IV_SHL, o.r2, 0u, 0u, 0};
                    } else {
                        gp[o.r1] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    }
                    break;
                case IR_SHR_I64:
                    mark_rg(o.r1);
                    if (gp[o.r1].kind == XK_KEY && o.r2 == 32u) {
                        gp[o.r1] = Xv{XK_HI32, 0u, gp[o.r1].lane, 0u, 0};
                    } else {
                        gp[o.r1] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    }
                    break;
                case IR_LEA: {
                    if (o.r2 >= 16u || o.r2 == RBP) { ok = false; break; }
                    mark_rg(o.r2);
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (gp[o.r2].kind == XK_INV_PTR) {
                        if (!bind_ptr(acc_p, gp[o.r2])) { ok = false; break; }
                        gp[o.r1] = Xv{XK_BASE_PTR, 0u, 0u, 0u, d};
                    } else if (gp[o.r2].kind == XK_BASE_PTR) {
                        gp[o.r1] = Xv{XK_BASE_PTR, gp[o.r2].pid, 0u, 0u, gp[o.r2].disp + d};
                    } else {
                        gp[o.r1] = Xv{XK_UNK, 0u, 0u, 0u, 0};
                    }
                    break;
                }
                case IR_LEA_SIB: {
                    uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                    uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                    if (o.r2 >= 16u || idx_r >= 16u) { ok = false; break; }
                    mark_rg(o.r2); mark_rg(idx_r);
                    if (gp[o.r2].kind == XK_INV_PTR && gp[idx_r].kind == XK_IV && sc_sh == 3u) {
                        if (!bind_ptr(sec_p, gp[o.r2])) { ok = false; break; }
                        gp[o.r1] = Xv{XK_BASE_PTR, 2u, 0u, 0u, (int32_t)(int64_t)o.imm};
                    } else { ok = false; }
                    break;
                }
                case IR_MOV_RM64: {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (o.r2 == RBP) {
                        if (is_rbp_mod(d)) { ok = false; break; }
                        gp[o.r1] = Xv{XK_INV_PTR, PB_RBP_MEM, NO_REG, 0u, d};
                    } else {
                        mark_rg(o.r2);
                        Xv av = gp[o.r2];
                        if (av.kind == XK_INV_PTR) {
                            if (!bind_ptr(acc_p, av)) { ok = false; break; }
                            av = Xv{XK_BASE_PTR, 0u, 0u, 0u, 0};
                        }
                        if (av.kind != XK_BASE_PTR) { ok = false; break; }
                        int32_t td = av.disp + d;
                        if (td < 0 || td > 56 || (td & 7) != 0) { ok = false; break; }
                        uint8_t ln = (uint8_t)(td >> 3);
                        if (av.pid == 0u) gp[o.r1] = Xv{XK_ACC, 0u, ln, acc_flags[ln], 0};
                        else if (av.pid == 1u) gp[o.r1] = Xv{XK_DATA, 0u, ln, 0u, 0};
                        else if (av.pid == 2u) gp[o.r1] = Xv{XK_SEC, 0u, ln, 0u, 0};
                        else ok = false;
                    }
                    break;
                }
                case IR_ADD_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    Xv a = gp[o.r1], b = gp[o.r2];
                    if (a.kind == XK_IV_SHL && b.kind == XK_INV_PTR) { Xv t = a; a = b; b = t; }
                    if (a.kind == XK_INV_PTR && b.kind == XK_IV_SHL) {
                        if (b.pid == 6u) {
                            if (!bind_ptr(in_p, a)) { ok = false; break; }
                            gp[o.r1] = Xv{XK_BASE_PTR, 1u, 0u, 0u, 0};
                        } else if (b.pid == 3u) {
                            if (!bind_ptr(sec_p, a)) { ok = false; break; }
                            gp[o.r1] = Xv{XK_BASE_PTR, 2u, 0u, 0u, 0};
                        } else ok = false;
                        break;
                    }
                    if (b.kind == XK_ACC && a.kind != XK_ACC) { Xv t = a; a = b; b = t; }
                    if (a.kind == XK_ACC && b.kind == XK_DATA && b.lane == (a.lane ^ 1u) && (a.flags & 2u) == 0u) {
                        gp[o.r1] = Xv{XK_ACC, 0u, a.lane, (uint8_t)(a.flags | 2u), 0};
                    } else if (a.kind == XK_ACC && b.kind == XK_PROD && b.lane == a.lane && (a.flags & 4u) == 0u) {
                        gp[o.r1] = Xv{XK_ACC, 0u, a.lane, (uint8_t)(a.flags | 4u), 0};
                    } else ok = false;
                    break;
                }
                case IR_XOR_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    Xv a = gp[o.r1], b = gp[o.r2];
                    if ((a.kind == XK_DATA && b.kind == XK_SEC && a.lane == b.lane) ||
                        (a.kind == XK_SEC && b.kind == XK_DATA && a.lane == b.lane)) {
                        gp[o.r1] = Xv{XK_KEY, 0u, a.lane, 0u, 0};
                    } else ok = false;
                    break;
                }
                case IR_IMUL_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    Xv a = gp[o.r1], b = gp[o.r2];
                    if ((a.kind == XK_LO32 && b.kind == XK_HI32 && a.lane == b.lane) ||
                        (a.kind == XK_HI32 && b.kind == XK_LO32 && a.lane == b.lane)) {
                        gp[o.r1] = Xv{XK_PROD, 0u, a.lane, 0u, 0};
                    } else ok = false;
                    break;
                }
                case IR_MOV_MR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    Xv av = gp[o.r1];
                    if (av.kind == XK_INV_PTR) {
                        if (!bind_ptr(acc_p, av)) { ok = false; break; }
                        av = Xv{XK_BASE_PTR, 0u, 0u, 0u, 0};
                    }
                    if (av.kind != XK_BASE_PTR || av.pid != 0u) { ok = false; break; }
                    int32_t td = av.disp + (int32_t)(int64_t)o.imm;
                    if (td < 0 || td > 56 || (td & 7) != 0) { ok = false; break; }
                    uint8_t ln = (uint8_t)(td >> 3);
                    if (gp[o.r2].kind != XK_ACC || gp[o.r2].lane != ln) { ok = false; break; }
                    acc_flags[ln] = gp[o.r2].flags;
                    break;
                }
                default:
                    ok = false;
                    break;
            }
        }
        if (ok && acc_p.valid && in_p.valid && sec_p.valid) {
            bool all7 = true;
            for (int j = 0; j < 8; j++) if (acc_flags[j] != 7u) all7 = false;
            if (all7) mode = 8u;
        }
    } else {
        // ---- Mode 1 Symbolic Verifier (XXH3_accumulate_512_scalar: 1 lane/iter with iv ^ 1) ----
        enum X1k : uint8_t {
            X1_UNK = 0, X1_IV, X1_IV_XOR1, X1_INV_PTR,
            X1_ADDR_IV, X1_ADDR_XOR1, X1_LOAD_IV, X1_LOAD_XOR1,
            X1_KEY, X1_LO32, X1_HI32, X1_PROD, X1_SWAP_SUM, X1_PROD_SUM
        };
        struct X1v {
            uint8_t kind;
            uint8_t bk;
            uint8_t breg;
            uint8_t id;   // 0..2 ptr slot
            int32_t bdisp;
        };
        X1v gp[16];
        for (uint8_t r = 0u; r < 16u; r++) {
            if (r == ld.iv_reg) gp[r] = X1v{X1_IV, 0u, r, 0u, 0};
            else if ((body_gd & (1u << r)) == 0u) gp[r] = X1v{X1_INV_PTR, PB_GP, r, 0u, 0};
            else gp[r] = X1v{X1_UNK, 0u, 0u, 0u, 0};
        }
        XxhPtr ptrs[4] = {};
        uint8_t n_ptrs = 0u;
        auto get_ptr_id = [&](const X1v& pv) -> uint8_t {
            if (pv.kind != X1_INV_PTR) return NO_REG;
            XxhPtr c{1u, pv.bk, pv.breg, pv.bdisp};
            for (uint8_t i = 0u; i < n_ptrs; i++) if (ptr_eq(ptrs[i], c)) return i;
            if (n_ptrs >= 4u) return NO_REG;
            ptrs[n_ptrs] = c;
            return n_ptrs++;
        };
        uint8_t st_swap_done = 0u, st_prod_done = 0u;
        uint8_t acc_id = NO_REG, in_id = NO_REG, sec_id = NO_REG;
        uint8_t key_a = NO_REG, key_b = NO_REG;

        bool ok = true;
        for (uint32_t k = ld.body_start; k < ld.step_start && ok; k++) {
            const IrOp& o = ops[k];
            switch (o.op) {
                case IR_NOP: case IR_CMP_RI64: case IR_CMP_RI32: case IR_CMP_RR64: case IR_CMP_RR32:
                case IR_TEST_RR64: case IR_TEST_RR32:
                    break;
                case IR_SETCC: gp[o.r2] = X1v{X1_UNK, 0u, 0u, 0u, 0}; break;
                case IR_AND_RI64: case IR_AND_RI32: gp[o.r1] = X1v{X1_UNK, 0u, 0u, 0u, 0}; break;
                case IR_MOV_RR64:
                    mark_rg(o.r2);
                    gp[o.r1] = gp[o.r2];
                    break;
                case IR_MOV_RR32:
                    mark_rg(o.r2);
                    if (gp[o.r2].kind == X1_KEY) gp[o.r1] = X1v{X1_LO32, 0u, 0u, 0u, 0};
                    else if (gp[o.r2].kind == X1_HI32) gp[o.r1] = gp[o.r2];
                    else gp[o.r1] = X1v{X1_UNK, 0u, 0u, 0u, 0};
                    break;
                case IR_XOR_RI64:
                    mark_rg(o.r1);
                    if (gp[o.r1].kind == X1_IV && o.imm == 1ULL) gp[o.r1] = X1v{X1_IV_XOR1, 0u, 0u, 0u, 0};
                    else ok = false;
                    break;
                case IR_SHR_I64:
                    mark_rg(o.r1);
                    if (gp[o.r1].kind == X1_KEY && o.r2 == 32u) gp[o.r1] = X1v{X1_HI32, 0u, 0u, 0u, 0};
                    else ok = false;
                    break;
                case IR_LEA_SIB: {
                    uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                    uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                    if (o.r2 >= 16u || idx_r >= 16u || sc_sh != 3u || o.imm != 0ULL) { ok = false; break; }
                    mark_rg(o.r2); mark_rg(idx_r);
                    uint8_t pid = get_ptr_id(gp[o.r2]);
                    if (pid == NO_REG) { ok = false; break; }
                    if (gp[idx_r].kind == X1_IV) gp[o.r1] = X1v{X1_ADDR_IV, 0u, 0u, pid, 0};
                    else if (gp[idx_r].kind == X1_IV_XOR1) gp[o.r1] = X1v{X1_ADDR_XOR1, 0u, 0u, pid, 0};
                    else ok = false;
                    break;
                }
                case IR_MOV_RM64: {
                    if (o.r2 == RBP) {
                        int32_t d = (int32_t)(int64_t)o.imm;
                        if (is_rbp_mod(d)) { ok = false; break; }
                        gp[o.r1] = X1v{X1_INV_PTR, PB_RBP_MEM, NO_REG, 0u, d};
                    } else {
                        mark_rg(o.r2);
                        if (o.imm != 0ULL) { ok = false; break; }
                        if (gp[o.r2].kind == X1_ADDR_IV) gp[o.r1] = X1v{X1_LOAD_IV, 0u, 0u, gp[o.r2].id, 0};
                        else if (gp[o.r2].kind == X1_ADDR_XOR1) gp[o.r1] = X1v{X1_LOAD_XOR1, 0u, 0u, gp[o.r2].id, 0};
                        else ok = false;
                    }
                    break;
                }
                case IR_XOR_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    if (gp[o.r1].kind == X1_LOAD_IV && gp[o.r2].kind == X1_LOAD_IV && gp[o.r1].id != gp[o.r2].id) {
                        key_a = gp[o.r1].id; key_b = gp[o.r2].id;
                        gp[o.r1] = X1v{X1_KEY, 0u, 0u, 0u, 0};
                    } else ok = false;
                    break;
                }
                case IR_IMUL_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    if ((gp[o.r1].kind == X1_LO32 && gp[o.r2].kind == X1_HI32) ||
                        (gp[o.r1].kind == X1_HI32 && gp[o.r2].kind == X1_LO32)) {
                        gp[o.r1] = X1v{X1_PROD, 0u, 0u, 0u, 0};
                    } else ok = false;
                    break;
                }
                case IR_ADD_RR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    X1v a = gp[o.r1], b = gp[o.r2];
                    if (b.kind == X1_LOAD_XOR1 && a.kind == X1_LOAD_IV) { X1v t = a; a = b; b = t; }
                    if (a.kind == X1_LOAD_XOR1 && b.kind == X1_LOAD_IV && a.id != b.id) {
                        acc_id = a.id; in_id = b.id;
                        gp[o.r1] = X1v{X1_SWAP_SUM, 0u, 0u, acc_id, 0};
                        break;
                    }
                    if (b.kind == X1_LOAD_IV && a.kind == X1_PROD) { X1v t = a; a = b; b = t; }
                    if (a.kind == X1_LOAD_IV && b.kind == X1_PROD) {
                        gp[o.r1] = X1v{X1_PROD_SUM, 0u, 0u, a.id, 0};
                        break;
                    }
                    ok = false;
                    break;
                }
                case IR_MOV_MR64: {
                    mark_rg(o.r1); mark_rg(o.r2);
                    if (o.imm != 0ULL) { ok = false; break; }
                    if (gp[o.r1].kind == X1_ADDR_XOR1 && gp[o.r2].kind == X1_SWAP_SUM &&
                        gp[o.r1].id == gp[o.r2].id && !st_swap_done) {
                        st_swap_done = 1u;
                    } else if (gp[o.r1].kind == X1_ADDR_IV && gp[o.r2].kind == X1_PROD_SUM &&
                               gp[o.r1].id == gp[o.r2].id && gp[o.r1].id == acc_id && !st_prod_done) {
                        st_prod_done = 1u;
                    } else ok = false;
                    break;
                }
                default: ok = false; break;
            }
        }
        if (ok && st_swap_done && st_prod_done && acc_id < n_ptrs && in_id < n_ptrs &&
            key_a < n_ptrs && key_b < n_ptrs) {
            if (key_a == in_id) sec_id = key_b;
            else if (key_b == in_id) sec_id = key_a;
            if (sec_id < n_ptrs && sec_id != acc_id && in_id != acc_id) {
                acc_p = ptrs[acc_id];
                in_p  = ptrs[in_id];
                sec_p = ptrs[sec_id];
                mode  = 1u;
            }
        }
    }

    if (mode == 0u) return false;

    // Allocate free GP and YMM registers
    uint16_t busy_gp = exit_live_gp | body_gp_in | (uint16_t)(1u << ld.iv_reg) |
                       (uint16_t)(1u << RSP) | (uint16_t)(1u << RBP);
    if (ld.bound_kind == 1u) busy_gp |= (uint16_t)(1u << ld.bound_reg);
    if (acc_p.bk == PB_GP) busy_gp |= (uint16_t)(1u << acc_p.breg);
    if (in_p.bk  == PB_GP) busy_gp |= (uint16_t)(1u << in_p.breg);
    if (sec_p.bk == PB_GP) busy_gp |= (uint16_t)(1u << sec_p.breg);

    uint8_t free_gps[16];
    uint8_t n_free_gp = 0u;
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    for (int i = 0; i < 14; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) free_gps[n_free_gp++] = r;
    }

    uint16_t avail_ymm = (uint16_t)(0xFFFFu & ~exit_live_xmm);
    uint32_t need_ymms = (mode == 8u) ? 6u : 4u;
    if ((uint32_t)__popc((uint32_t)avail_ymm) < need_ymms) return false;
    uint8_t ym[6];
    for (uint32_t i = 0u; i < need_ymms; i++) {
        uint8_t r = (uint8_t)(__ffs((int)avail_ymm) - 1);
        avail_ymm &= (uint16_t)~(1u << r);
        ym[i] = r;
    }

    auto emit = [&](uint8_t op, uint8_t r1 = 0u, uint8_t r2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, r1, r2, 0u, aux, imm};
        return p;
    };
    auto emit_jcc_tail = [&](uint8_t cc) -> bool {
        if (n_tail_patches >= 32u) return false;
        uint32_t idx = emit(IR_JCC, cc, 0u, 0ULL);
        if (idx == UINT32_MAX) return false;
        tail_patch_list[n_tail_patches++] = idx;
        return true;
    };
    auto emit_load_bound = [&](uint8_t dst) -> bool {
        if (ld.bound_kind == 0u) return emit(IR_MOV_RI64, dst, 0u, (uint64_t)ld.bound_imm) != UINT32_MAX;
        if (ld.bound_kind == 1u) return emit(IR_MOV_RR64, dst, ld.bound_reg) != UINT32_MAX;
        return emit(IR_MOV_RM64, dst, RBP, (uint64_t)ld.bound_imm) != UINT32_MAX;
    };
    auto emit_load_ptr = [&](uint8_t dst, const XxhPtr& p) -> bool {
        if (p.bk == PB_GP) return (dst == p.breg) || (emit(IR_MOV_RR64, dst, p.breg) != UINT32_MAX);
        return emit(IR_MOV_RM64, dst, RBP, (uint64_t)(int64_t)p.bdisp) != UINT32_MAX;
    };

    if (mode == 8u) {
        // Need 5 free GPs: t0, t1, p_in (mutable), p_sec (mutable), plus p_acc (if PB_RBP_MEM)
        uint8_t need_gp = (acc_p.bk == PB_GP) ? 4u : 5u;
        if (n_free_gp < need_gp) return false;
        uint8_t t0    = free_gps[0];
        uint8_t t1    = free_gps[1];
        uint8_t p_in  = free_gps[2];
        uint8_t p_sec = free_gps[3];
        uint8_t p_acc = (acc_p.bk == PB_GP) ? acc_p.breg : free_gps[4];

        // 1. Check iv < bound and rem = bound - iv < 0x10000000
        if (!emit_load_bound(t0)) return false;
        if (emit(IR_CMP_RR64, ld.iv_reg, t0) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_AE)) return false;
        if (emit(IR_SUB_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 0x10000000ULL) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
        // t0 = rem (> 0, < 2^28)

        // 2. Materialize p_acc, p_in = in + iv*64, p_sec = sec + iv*8
        if (!emit_load_ptr(p_acc, acc_p)) return false;
        if (!emit_load_ptr(p_in,  in_p))  return false;
        if (emit(IR_MOV_RR64, t1, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_SHL_I64, t1, 6u) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR64, p_in, t1) == UINT32_MAX) return false;
        if (!emit_load_ptr(p_sec, sec_p)) return false;
        if (emit(IR_LEA_SIB, p_sec, p_sec, 0ULL, (3u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;

        // 3. Alias guard 1: [p_acc, p_acc+64) vs [p_in, p_in + rem*64)
        if (emit(IR_LEA, t1, p_acc, 64ULL) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, p_in) == UINT32_MAX) return false;
        uint32_t j_ok1 = emit(IR_JCC, CC_BE, 0u, 0ULL);
        if (j_ok1 == UINT32_MAX) return false;
        if (emit(IR_MOV_RR64, t1, t0) == UINT32_MAX) return false;
        if (emit(IR_SHL_I64, t1, 6u) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR64, t1, p_in) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, p_acc) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
        sc.out_buf[j_ok1].imm = (uint64_t)out_pos;

        // 4. Alias guard 2: [p_acc, p_acc+64) vs [p_sec, p_sec + rem*8 + 56)
        if (emit(IR_LEA, t1, p_acc, 64ULL) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, p_sec) == UINT32_MAX) return false;
        uint32_t j_ok2 = emit(IR_JCC, CC_BE, 0u, 0ULL);
        if (j_ok2 == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t1, p_sec, 56ULL, (3u << 8) | (uint32_t)t0) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, p_acc) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
        sc.out_buf[j_ok2].imm = (uint64_t)out_pos;

        // Load bound into t1 if not already in a GP reg
        uint8_t bnd_r = (ld.bound_kind == 1u) ? ld.bound_reg : t1;
        if (ld.bound_kind != 1u && !emit_load_bound(bnd_r)) return false;

        // 5. Hoisted load acc[0..7] into ym[0], ym[1]
        if (emit(IR_VMOVDQU_YM, ym[0], p_acc, 0ULL,  0u) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[1], p_acc, 32ULL, 0u) == UINT32_MAX) return false;

        // 6. Hot 256-bit AVX2 stripe loop!
        uint32_t L_xxh = out_pos;
        if (emit(IR_VMOVDQU_YM, ym[2], p_in,  0ULL,  0u) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[3], p_in,  32ULL, 0u) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[4], p_sec, 0ULL,  0u) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[5], p_sec, 32ULL, 0u) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,      ym[4], ym[2], 0ULL,  (uint32_t)ym[4]) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,      ym[5], ym[3], 0ULL,  (uint32_t)ym[5]) == UINT32_MAX) return false;
        if (emit(IR_VPERMPD_I,  ym[2], ym[2], 0xB1ULL) == UINT32_MAX) return false;
        if (emit(IR_VPERMPD_I,  ym[3], ym[3], 0xB1ULL) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[0], ym[0], 0ULL,  (uint32_t)ym[2]) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[1], ym[1], 0ULL,  (uint32_t)ym[3]) == UINT32_MAX) return false;
        if (emit(IR_VPSRLQ_I,   ym[2], ym[4], 32ULL, 0u) == UINT32_MAX) return false;
        if (emit(IR_VPSRLQ_I,   ym[3], ym[5], 32ULL, 0u) == UINT32_MAX) return false;
        if (emit(IR_VPMULUDQ,   ym[4], ym[4], 0ULL,  (uint32_t)ym[2]) == UINT32_MAX) return false;
        if (emit(IR_VPMULUDQ,   ym[5], ym[5], 0ULL,  (uint32_t)ym[3]) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[0], ym[0], 0ULL,  (uint32_t)ym[4]) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[1], ym[1], 0ULL,  (uint32_t)ym[5]) == UINT32_MAX) return false;
        if (emit(IR_ADD_RI64,   p_in,  0u,    64ULL) == UINT32_MAX) return false;
        if (emit(IR_ADD_RI64,   p_sec, 0u,    8ULL)  == UINT32_MAX) return false;
        if (emit(IR_ADD_RI64,   ld.iv_reg, 0u, 1ULL) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64,   ld.iv_reg, bnd_r)    == UINT32_MAX) return false;
        if (emit(IR_JCC,        CC_B,  0u, (uint64_t)L_xxh) == UINT32_MAX) return false;

        // 7. Hoisted store acc[0..7] back
        if (emit(IR_VMOVDQU_MY, p_acc, ym[0], 0ULL,  0u) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_MY, p_acc, ym[1], 32ULL, 0u) == UINT32_MAX) return false;
        if (emit_loop_vzeroupper) {
            if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
        }
        return true;
    } else {
        // Mode 1: 4-wide AVX2 loop for `XXH3_accumulate_512_scalar` (i = 0..7, step +4)
        uint8_t need_gp = 2u + (acc_p.bk != PB_GP ? 1u : 0u) + (in_p.bk != PB_GP ? 1u : 0u) + (sec_p.bk != PB_GP ? 1u : 0u);
        if (n_free_gp < need_gp) return false;
        uint8_t t0 = free_gps[0], t1 = free_gps[1], gc = 2u;
        uint8_t p_acc = (acc_p.bk == PB_GP) ? acc_p.breg : free_gps[gc++];
        uint8_t p_in  = (in_p.bk  == PB_GP) ? in_p.breg  : free_gps[gc++];
        uint8_t p_sec = (sec_p.bk == PB_GP) ? sec_p.breg : free_gps[gc++];

        // Require (iv & 1) == 0 && bound - iv >= 4 && bound - iv < 0x10000000
        if (emit(IR_MOV_RR64, t1, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_AND_RI64, t1, 0u, 1ULL) == UINT32_MAX) return false;
        if (emit(IR_TEST_RR64, t1, t1) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_NE)) return false;
        if (!emit_load_bound(t0)) return false;
        if (emit(IR_CMP_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_BE)) return false;
        if (emit(IR_SUB_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 4ULL) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_B)) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 0x10000000ULL) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;

        if (!emit_load_ptr(p_acc, acc_p)) return false;
        if (!emit_load_ptr(p_in,  in_p))  return false;
        if (!emit_load_ptr(p_sec, sec_p)) return false;

        // Same-scale non-overlap alias checks: acc vs in, acc vs sec (t0 = rem -> D = rem << 3)
        if (emit(IR_SHL_I64, t0, 3u) == UINT32_MAX) return false;
        // Pair 1: acc vs in (t0 = D)
        if (emit(IR_MOV_RR64, t1, p_acc) == UINT32_MAX) return false;
        if (emit(IR_SUB_RR64, t1, p_in) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t1, t1, (uint64_t)(int64_t)(-1LL), (uint32_t)t0) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, t0, (uint64_t)(int64_t)(-1LL), (uint32_t)t0) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, t0) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_B)) return false;
        // Pair 2: acc vs sec (reload D into t0)
        if (!emit_load_bound(t0)) return false;
        if (emit(IR_SUB_RR64, t0, ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_SHL_I64, t0, 3u) == UINT32_MAX) return false;
        if (emit(IR_MOV_RR64, t1, p_acc) == UINT32_MAX) return false;
        if (emit(IR_SUB_RR64, t1, p_sec) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t1, t1, (uint64_t)(int64_t)(-1LL), (uint32_t)t0) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, t0, (uint64_t)(int64_t)(-1LL), (uint32_t)t0) == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, t1, t0) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_B)) return false;

        bool lim_is_imm = (ld.bound_kind == 0u && ld.bound_imm >= 4LL && ld.bound_imm - 4LL <= INT32_MAX);
        if (!lim_is_imm) {
            if (!emit_load_bound(t1)) return false;
            if (emit(IR_SUB_RI64, t1, 0u, 4ULL) == UINT32_MAX) return false;
        }
        uint32_t maux = 0x8000u | (3u << 8) | (uint32_t)ld.iv_reg;
        uint32_t L_xxh1 = out_pos;
        if (emit(IR_VMOVDQU_YM, ym[0], p_acc, 0ULL, maux) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[1], p_in,  0ULL, maux) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_YM, ym[2], p_sec, 0ULL, maux) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,      ym[2], ym[1], 0ULL, (uint32_t)ym[2]) == UINT32_MAX) return false;
        if (emit(IR_VPERMPD_I,  ym[1], ym[1], 0xB1ULL) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[0], ym[0], 0ULL, (uint32_t)ym[1]) == UINT32_MAX) return false;
        if (emit(IR_VPSRLQ_I,   ym[3], ym[2], 32ULL, 0u) == UINT32_MAX) return false;
        if (emit(IR_VPMULUDQ,   ym[2], ym[2], 0ULL, (uint32_t)ym[3]) == UINT32_MAX) return false;
        if (emit(IR_VPADDQ,     ym[0], ym[0], 0ULL, (uint32_t)ym[2]) == UINT32_MAX) return false;
        if (emit(IR_VMOVDQU_MY, p_acc, ym[0], 0ULL, maux) == UINT32_MAX) return false;
        if (emit(IR_ADD_RI64,   ld.iv_reg, 0u, 4ULL) == UINT32_MAX) return false;
        if (lim_is_imm) {
            if (emit(IR_CMP_RI64, ld.iv_reg, 0u, (uint64_t)(ld.bound_imm - 4LL)) == UINT32_MAX) return false;
        } else {
            if (emit(IR_CMP_RR64, ld.iv_reg, t1) == UINT32_MAX) return false;
        }
        if (emit(IR_JCC, CC_BE, 0u, (uint64_t)L_xxh1) == UINT32_MAX) return false;
        if (emit_loop_vzeroupper) {
            if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
        }
        return true;
    }
}

// ============================================================
// Scalar FP64 VEX-SIB Load Folding + ADDSD/MOVSD Copy Folding (+ -Ofast FMA!)
// ============================================================
__device__ __noinline__ bool run_scalar_fp_peephole_warp(
    IrOp* ops, uint32_t n, uint32_t cfl, uint32_t lane)
{
    uint32_t changed = 0u;
    bool fast_m = ((cfl & CF_FAST_MATH) != 0u);

    auto is_reg_dead_next_bb = [&](uint8_t r, bool is_xmm, uint32_t start) -> bool {
        uint16_t rbit = (uint16_t)(1u << r);
        for (uint32_t k = start; k < n && k < start + 16u; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) continue;
            if ((o.flags & 1u) != 0u) return false;
            if (o.op == IR_JMP || o.op == IR_JCC || o.op == IR_RET || o.op == IR_LEAVE ||
                o.op == IR_CALL_SYM || o.op == IR_CALL_R64 || o.op == IR_JTABLE_JMP) return false;
            SimdOpEff ef = simd_op_effects_lut(o);
            if (is_xmm) {
                if ((ef.xu & rbit) != 0u) return false;
                if ((ef.xd & rbit) != 0u) return true;
            } else {
                if ((ef.gu & rbit) != 0u) return false;
                if ((ef.gd & rbit) != 0u) return true;
            }
        }
        return false;
    };

    for (uint32_t base = 0u; base + 1u < n; base += 32u) {
        uint32_t idx = base + lane;
        bool cand = false;
        if (idx + 1u < n) {
            const IrOp o0 = ops[idx];
            uint8_t op0 = o0.op;
            if (op0 == IR_LEA_SIB || op0 == IR_ADDSD || op0 == IR_MULSD || op0 == IR_MOVSD_RR) {
                const IrOp o1 = ops[idx + 1u];
                uint8_t op1 = o1.op;
                if (op1 == IR_NOP) {
                    cand = true;
                } else if ((o1.flags & 1u) == 0u) {
                    if ((op0 == IR_LEA_SIB && op1 == IR_MOVSD_XM && o1.r2 == o0.r1) ||
                        ((op0 == IR_ADDSD || op0 == IR_MULSD) && op1 == IR_MOVSD_RR && o1.r1 == o0.r2 && o1.r2 == o0.r1) ||
                        (op0 == IR_MOVSD_RR && (op1 == IR_ADDSD || op1 == IR_SUBSD || op1 == IR_MULSD) && (o1.r2 == o0.r1 || o1.r1 == o0.r1)) ||
                        (fast_m && op0 == IR_MULSD && op1 == IR_ADDSD && o1.r2 == o0.r1)) {
                        cand = true;
                    }
                }
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int bit = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t i = base + (uint32_t)bit;
                IrOp& o0 = ops[i];
                if (o0.op == IR_NOP) continue;
                uint32_t j = i + 1u;
                while (j < n && ops[j].op == IR_NOP) j++;
                if (j >= n || (ops[j].flags & 1u) != 0u) continue;
                IrOp& o1 = ops[j];

                if (o0.op == IR_LEA_SIB && o1.op == IR_MOVSD_XM && o1.r2 == o0.r1 &&
                    o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP && (o1.flags & 0x30u) == 0u &&
                    is_reg_dead_next_bb(o0.r1, false, j + 1u)) {
                    int64_t tot_d = (int64_t)(int32_t)(int64_t)o0.imm + (int64_t)(int32_t)(int64_t)o1.imm;
                    if (tot_d >= INT32_MIN && tot_d <= INT32_MAX) {
                        o1.op  = IR_VMOVSD_XM;
                        o1.r2  = o0.r2;
                        o1.aux = 0x8000u | (o0.aux & 0x3FFu);
                        o1.imm = (uint64_t)tot_d;
                        o0.op  = IR_NOP;
                        changed = 1u;
                        continue;
                    }
                }
                if ((o0.op == IR_ADDSD || o0.op == IR_MULSD) && o1.op == IR_MOVSD_RR &&
                    o1.r1 == o0.r2 && o1.r2 == o0.r1 && o0.r1 != o0.r2 &&
                    is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
                    uint8_t old_r1 = o0.r1;
                    o0.r1 = o0.r2;
                    o0.r2 = old_r1;
                    o1.op = IR_NOP;
                    changed = 1u;
                    continue;
                }
                if (o0.op == IR_MOVSD_RR && (o1.op == IR_ADDSD || o1.op == IR_MULSD) &&
                    o1.r2 == o0.r1 && o1.r1 != o0.r1 && o0.r1 != o0.r2 &&
                    is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
                    o1.r2 = o0.r2;
                    o0.op = IR_NOP;
                    changed = 1u;
                    continue;
                }
                if (o0.op == IR_MOVSD_RR &&
                    (o1.op == IR_ADDSD || o1.op == IR_SUBSD || o1.op == IR_MULSD) &&
                    o1.r1 == o0.r1 && o1.r2 != o0.r1 && o0.r1 != o0.r2) {
                    uint32_t k2 = j + 1u;
                    while (k2 < n && ops[k2].op == IR_NOP) k2++;
                    if (k2 < n && (ops[k2].flags & 1u) == 0u &&
                        ops[k2].op == IR_MOVSD_RR && ops[k2].r1 == o0.r2 && ops[k2].r2 == o0.r1 &&
                        is_reg_dead_next_bb(o0.r1, true, k2 + 1u)) {
                        o1.r1 = o0.r2;
                        o0.op = IR_NOP;
                        ops[k2].op = IR_NOP;
                        changed = 1u;
                        continue;
                    }
                }
                if (fast_m && o0.op == IR_MULSD && o1.op == IR_ADDSD &&
                    o1.r2 == o0.r1 && o1.r1 != o0.r1 && o1.r1 != o0.r2 &&
                    is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
                    o1.op  = IR_VFMADD231SD;
                    o1.r2  = o0.r1;
                    o1.aux = (uint32_t)o0.r2;
                    o0.op  = IR_NOP;
                    changed = 1u;
                    continue;
                }
            }
        }
        __syncwarp();
    }
    return (__shfl_sync(0xFFFFFFFFu, changed, 0) != 0u);
}

__device__ __noinline__ bool run_scalar_fp_peephole(
    IrOp* ops, uint32_t n, uint32_t cfl)
{
    bool changed = false;
    auto is_reg_dead_next_bb = [&](uint8_t r, bool is_xmm, uint32_t start) -> bool {
        uint16_t rbit = (uint16_t)(1u << r);
        for (uint32_t k = start; k < n && k < start + 16u; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) continue;
            if ((o.flags & 1u) != 0u) return false;
            if (o.op == IR_JMP || o.op == IR_JCC || o.op == IR_RET || o.op == IR_LEAVE ||
                o.op == IR_CALL_SYM || o.op == IR_CALL_R64 || o.op == IR_JTABLE_JMP) return false;
            SimdOpEff ef = simd_op_effects(o);
            if (is_xmm) {
                if ((ef.xu & rbit) != 0u) return false;
                if ((ef.xd & rbit) != 0u) return true;
            } else {
                if ((ef.gu & rbit) != 0u) return false;
                if ((ef.gd & rbit) != 0u) return true;
            }
        }
        return false;
    };

    for (uint32_t i = 0u; i + 1u < n; i++) {
        IrOp& o0 = ops[i];
        if (o0.op == IR_NOP) continue;
        // Find next live op in same BB
        uint32_t j = i + 1u;
        while (j < n && ops[j].op == IR_NOP) j++;
        if (j >= n || (ops[j].flags & 1u) != 0u) continue;
        IrOp& o1 = ops[j];

        // 1. Fold `IR_LEA_SIB rt, base, idx*sc + disp; IR_MOVSD_XM xd, [rt + d2]` -> `IR_VMOVSD_XM xd, [base + idx*sc + disp+d2]`
        if (o0.op == IR_LEA_SIB && o1.op == IR_MOVSD_XM && o1.r2 == o0.r1 &&
            o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP && (o1.flags & 0x30u) == 0u &&
            is_reg_dead_next_bb(o0.r1, false, j + 1u)) {
            int64_t tot_d = (int64_t)(int32_t)(int64_t)o0.imm + (int64_t)(int32_t)(int64_t)o1.imm;
            if (tot_d >= INT32_MIN && tot_d <= INT32_MAX) {
                o1.op  = IR_VMOVSD_XM;
                o1.r2  = o0.r2;
                o1.aux = 0x8000u | (o0.aux & 0x3FFu);
                o1.imm = (uint64_t)tot_d;
                o0.op  = IR_NOP;
                changed = true;
                continue;
            }
        }

        // 2. Fold `IR_ADDSD/MULSD x1, x2; IR_MOVSD_RR x2, x1` (x1 dead!) -> `IR_ADDSD/MULSD x2, x1`
        if ((o0.op == IR_ADDSD || o0.op == IR_MULSD) && o1.op == IR_MOVSD_RR &&
            o1.r1 == o0.r2 && o1.r2 == o0.r1 && o0.r1 != o0.r2 &&
            is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
            uint8_t old_r1 = o0.r1;
            o0.r1 = o0.r2;
            o0.r2 = old_r1;
            o1.op = IR_NOP;
            changed = true;
            continue;
        }

        // 3. Fold `IR_MOVSD_RR xt, xs; IR_ADDSD/MULSD xd, xt` (xt dead!) -> `IR_ADDSD/MULSD xd, xs`
        if (o0.op == IR_MOVSD_RR && (o1.op == IR_ADDSD || o1.op == IR_MULSD) &&
            o1.r2 == o0.r1 && o1.r1 != o0.r1 && o0.r1 != o0.r2 &&
            is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
            o1.r2 = o0.r2;
            o0.op = IR_NOP;
            changed = true;
            continue;
        }

        // 3b. Fold `IR_MOVSD_RR xt, xacc; IR_ADDSD/SUBSD/MULSD xt, xval; IR_MOVSD_RR xacc, xt` (xt dead!) -> `op xacc, xval`
        if (o0.op == IR_MOVSD_RR &&
            (o1.op == IR_ADDSD || o1.op == IR_SUBSD || o1.op == IR_MULSD) &&
            o1.r1 == o0.r1 && o1.r2 != o0.r1 && o0.r1 != o0.r2) {
            uint32_t k2 = j + 1u;
            while (k2 < n && ops[k2].op == IR_NOP) k2++;
            if (k2 < n && (ops[k2].flags & 1u) == 0u &&
                ops[k2].op == IR_MOVSD_RR && ops[k2].r1 == o0.r2 && ops[k2].r2 == o0.r1 &&
                is_reg_dead_next_bb(o0.r1, true, k2 + 1u)) {
                o1.r1 = o0.r2;
                o0.op = IR_NOP;
                ops[k2].op = IR_NOP;
                changed = true;
                continue;
            }
        }

        // 4. Under -Ofast: fold `IR_MULSD x1, x2; IR_ADDSD x3, x1` (x1 dead!) -> `IR_VFMADD231SD x3, x1, x2`
        if ((cfl & CF_FAST_MATH) != 0u && o0.op == IR_MULSD && o1.op == IR_ADDSD &&
            o1.r2 == o0.r1 && o1.r1 != o0.r1 && o1.r1 != o0.r2 &&
            is_reg_dead_next_bb(o0.r1, true, j + 1u)) {
            o1.op  = IR_VFMADD231SD;
            o1.r2  = o0.r1;
            o1.aux = (uint32_t)o0.r2;
            o0.op  = IR_NOP;
            changed = true;
            continue;
        }
    }
    return changed;
}

// ============================================================
// Constant-Branch Folder & Dead-Block Compactor for SIMD Loops
//   Folds `mov r, C; test r, r / cmp r, K; je/jne tgt` (e.g. FFmpeg swscale input_pixel
//   compile-time flags) and compacts unreachable dead blocks so straight-line loops vectorize.
// ============================================================
__device__ __noinline__ bool fold_const_branches_for_simd_warp(
    IrOp* ops, uint32_t& cur_n, uint32_t lane, SimdWorkerScratch& sc)
{
    uint32_t n = cur_n;
    if (n < 8u || n > MAX_SIMD_IR_OPS) return false;
    auto reads_flags = [](uint8_t op) -> bool {
        return op == IR_JCC || op == IR_SETCC || op == IR_CMOVCC32 || op == IR_CMOVCC64;
    };

    // Step 1: 32-lane parallel constant-branch folding (matches are strictly disjoint since op0 != TEST/CMP/JCC!)
    uint32_t my_folded = 0u;
    for (uint32_t i = lane; i + 2u < n; i += 32u) {
        const IrOp o0 = ops[i];
        uint8_t op0 = o0.op;
        uint8_t r = NO_REG;
        uint64_t val64 = 0ULL;
        if (op0 == IR_MOV_RI32) {
            r = o0.r1; val64 = (uint64_t)(uint32_t)o0.imm;
        } else if (op0 == IR_MOV_RI64) {
            r = o0.r1; val64 = o0.imm;
        } else if ((op0 == IR_XOR_RR32 || op0 == IR_XOR_RR64) && o0.r1 == o0.r2) {
            r = o0.r1; val64 = 0ULL;
        } else {
            continue;
        }
        if (r >= 16u) continue;
        const IrOp o1 = ops[i + 1u];
        const IrOp o2 = ops[i + 2u];
        if ((o1.flags & 1u) != 0u || (o2.flags & 1u) != 0u) continue;
        if (o2.op != IR_JCC || (o2.r1 != CC_E && o2.r1 != CC_NE)) continue;

        bool eq = false;
        if ((o1.op == IR_TEST_RR32 || o1.op == IR_TEST_RR64) && o1.r1 == r && o1.r2 == r) {
            eq = (o1.op == IR_TEST_RR32) ? ((uint32_t)val64 == 0u) : (val64 == 0ULL);
        } else if ((o1.op == IR_CMP_RI32 || o1.op == IR_CMP_RI64) && o1.r1 == r) {
            eq = (o1.op == IR_CMP_RI32)
                 ? ((uint32_t)val64 == (uint32_t)o1.imm)
                 : (val64 == (uint64_t)(int64_t)(int32_t)(int64_t)o1.imm);
        } else {
            continue;
        }
        bool taken = (o2.r1 == CC_E) ? eq : !eq;
        uint32_t tgt = (uint32_t)o2.imm;
        bool next_reads_fl = (i + 3u < n && (ops[i + 3u].flags & 1u) == 0u && reads_flags(ops[i + 3u].op));
        bool tgt_reads_fl  = (tgt < n && reads_flags(ops[tgt].op));
        if (!next_reads_fl && !tgt_reads_fl) ops[i + 1u].op = IR_NOP;
        if (taken) {
            ops[i + 2u].op = IR_JMP;
            ops[i + 2u].r1 = 0u;
        } else {
            ops[i + 2u].op = IR_NOP;
        }
        my_folded = 1u;
    }
    if (!__any_sync(0xFFFFFFFFu, my_folded != 0u)) return false;

    // Step 2: 32-lane parallel zero sc.bb_of[0..n)
    for (uint32_t i = lane; i < n; i += 32u) sc.bb_of[i] = 0u;
    __syncwarp();

    // Step 3: Reachability from pc = 0 (lane 0)
    if (lane == 0u) {
        uint32_t wl_sz = 0u;
        sc.old_to_new[wl_sz++] = 0u;
        while (wl_sz > 0u) {
            uint32_t pc = sc.old_to_new[--wl_sz];
            while (pc < n && sc.bb_of[pc] == 0u) {
                sc.bb_of[pc] = 1u;
                uint8_t op = ops[pc].op;
                if (op == IR_JMP) {
                    uint32_t t = (uint32_t)ops[pc].imm;
                    if (t < n && sc.bb_of[t] == 0u && wl_sz < MAX_SIMD_IR_OPS) {
                        sc.old_to_new[wl_sz++] = (uint16_t)t;
                    }
                    break;
                }
                if (op == IR_JCC) {
                    uint32_t t = (uint32_t)ops[pc].imm;
                    if (t < n && sc.bb_of[t] == 0u && wl_sz < MAX_SIMD_IR_OPS) {
                        sc.old_to_new[wl_sz++] = (uint16_t)t;
                    }
                    pc++;
                    continue;
                }
                if (op == IR_RET || op == IR_UD2) break;
                pc++;
            }
        }
    }
    __syncwarp();

    // Step 4: 32-lane parallel mark unreachable -> IR_NOP
    for (uint32_t i = lane; i < n; i += 32u) {
        if (sc.bb_of[i] == 0u) ops[i].op = IR_NOP;
    }
    __syncwarp();

    // Step 5: 32-lane parallel reverse pass eliminating fallthrough IR_JMPs!
    {
        uint32_t next_live = n;
        int32_t base_last = ((int32_t)n - 1) & ~31;
        for (int32_t base = base_last; base >= 0; base -= 32) {
            uint32_t i = (uint32_t)base + lane;
            uint8_t op = (i < n) ? ops[i].op : IR_NOP;
            uint32_t live_m = __ballot_sync(0xFFFFFFFFu, op != IR_NOP);
            if (live_m == 0u) continue;
            uint32_t jmp_m = __ballot_sync(0xFFFFFFFFu, op == IR_JMP);
            if (jmp_m == 0u) {
                next_live = (uint32_t)base + (uint32_t)(__ffs((int)live_m) - 1);
            } else {
                uint32_t nl = next_live;
                if (lane == 0u) {
                    uint32_t top = ((uint32_t)base + 32u < n) ? 31u : (n - 1u - (uint32_t)base);
                    for (int32_t k = (int32_t)top; k >= 0; k--) {
                        if (((live_m >> k) & 1u) == 0u) continue;
                        uint32_t pc = (uint32_t)base + (uint32_t)k;
                        if (((jmp_m >> k) & 1u) != 0u && (uint32_t)ops[pc].imm == nl) {
                            ops[pc].op = IR_NOP;
                        } else {
                            nl = pc;
                        }
                    }
                }
                next_live = __shfl_sync(0xFFFFFFFFu, nl, 0);
            }
        }
    }
    __syncwarp();

    // Step 6: 32-lane parallel warp-ballot NOP compaction + target remap!
    uint32_t out_p = 0u;
    uint32_t exc_mask = (1u << lane) - 1u;
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        IrOp lo{};
        bool live = false;
        if (i < n) {
            lo = ops[i];
            live = (lo.op != IR_NOP);
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
        uint32_t pos = out_p + (uint32_t)__popc(m & exc_mask);
        if (i < n) {
            sc.old_to_new[i] = (uint16_t)pos;
            if (live) sc.out_buf[pos] = lo;
        }
        out_p += (uint32_t)__popc(m);
    }
    if (lane == 0u) sc.old_to_new[n] = (uint16_t)out_p;
    __syncwarp();

    if (out_p >= 4u && out_p < n) {
        for (uint32_t k = lane; k < out_p; k += 32u) {
            IrOp o = sc.out_buf[k];
            if (o.op == IR_JMP || o.op == IR_JCC) {
                uint32_t ot = (uint32_t)o.imm;
                uint32_t nt = (ot <= n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                if (nt >= out_p) nt = out_p - 1u;
                o.imm = (uint64_t)nt;
            }
            ops[k] = o;
        }
        __syncwarp();
        cur_n = out_p;
    }
    return true;
}

__device__ __noinline__ bool fold_const_branches_for_simd(
    IrOp* ops, uint32_t& cur_n, SimdWorkerScratch& sc)
{
    if (cur_n < 8u || cur_n > MAX_SIMD_IR_OPS) return false;
    auto reads_flags = [](uint8_t op) -> bool {
        return op == IR_JCC || op == IR_SETCC || op == IR_CMOVCC32 || op == IR_CMOVCC64;
    };

    bool folded = false;
    for (uint32_t i = 0u; i + 2u < cur_n; i++) {
        uint8_t op0 = ops[i].op;
        uint8_t r = NO_REG;
        uint64_t val64 = 0ULL;
        if (op0 == IR_MOV_RI32) {
            r = ops[i].r1;
            val64 = (uint64_t)(uint32_t)ops[i].imm;
        } else if (op0 == IR_MOV_RI64) {
            r = ops[i].r1;
            val64 = ops[i].imm;
        } else if ((op0 == IR_XOR_RR32 || op0 == IR_XOR_RR64) && ops[i].r1 == ops[i].r2) {
            r = ops[i].r1;
            val64 = 0ULL;
        } else {
            continue;
        }
        if (r >= 16u) continue;
        if ((ops[i + 1u].flags & 1u) != 0u || (ops[i + 2u].flags & 1u) != 0u) continue;

        uint8_t op1 = ops[i + 1u].op;
        uint8_t op2 = ops[i + 2u].op;
        if (op2 != IR_JCC || (ops[i + 2u].r1 != CC_E && ops[i + 2u].r1 != CC_NE)) continue;

        bool eq = false;
        if ((op1 == IR_TEST_RR32 || op1 == IR_TEST_RR64) &&
            ops[i + 1u].r1 == r && ops[i + 1u].r2 == r) {
            eq = (op1 == IR_TEST_RR32) ? ((uint32_t)val64 == 0u) : (val64 == 0ULL);
        } else if ((op1 == IR_CMP_RI32 || op1 == IR_CMP_RI64) && ops[i + 1u].r1 == r) {
            eq = (op1 == IR_CMP_RI32)
                 ? ((uint32_t)val64 == (uint32_t)ops[i + 1u].imm)
                 : (val64 == (uint64_t)(int64_t)(int32_t)(int64_t)ops[i + 1u].imm);
        } else {
            continue;
        }

        bool taken = (ops[i + 2u].r1 == CC_E) ? eq : !eq;
        uint32_t tgt = (uint32_t)ops[i + 2u].imm;
        bool next_reads_fl = (i + 3u < cur_n && (ops[i + 3u].flags & 1u) == 0u && reads_flags(ops[i + 3u].op));
        bool tgt_reads_fl  = (tgt < cur_n && reads_flags(ops[tgt].op));
        if (!next_reads_fl && !tgt_reads_fl) {
            ops[i + 1u].op = IR_NOP;
        }
        if (taken) {
            ops[i + 2u].op = IR_JMP;
            ops[i + 2u].r1 = 0u;
        } else {
            ops[i + 2u].op = IR_NOP;
        }
        folded = true;
    }
    if (!folded) return false;

    // CFG reachability from pc = 0 (safe because function has no indirect jumps/inline asm)
    for (uint32_t i = 0u; i < cur_n; i++) sc.bb_of[i] = 0u;
    uint32_t wl_sz = 0u;
    sc.old_to_new[wl_sz++] = 0u;
    while (wl_sz > 0u) {
        uint32_t pc = sc.old_to_new[--wl_sz];
        while (pc < cur_n && sc.bb_of[pc] == 0u) {
            sc.bb_of[pc] = 1u;
            uint8_t op = ops[pc].op;
            if (op == IR_JMP) {
                uint32_t t = (uint32_t)ops[pc].imm;
                if (t < cur_n && sc.bb_of[t] == 0u && wl_sz < MAX_SIMD_IR_OPS) {
                    sc.old_to_new[wl_sz++] = (uint16_t)t;
                }
                break;
            }
            if (op == IR_JCC) {
                uint32_t t = (uint32_t)ops[pc].imm;
                if (t < cur_n && sc.bb_of[t] == 0u && wl_sz < MAX_SIMD_IR_OPS) {
                    sc.old_to_new[wl_sz++] = (uint16_t)t;
                }
                pc++;
                continue;
            }
            if (op == IR_RET || op == IR_UD2) break;
            pc++;
        }
    }

    for (uint32_t i = 0u; i < cur_n; i++) {
        if (sc.bb_of[i] == 0u) ops[i].op = IR_NOP;
    }
    // Remove trivial fallthrough jumps across NOPs (reverse scan handles chains)
    for (int32_t i = (int32_t)cur_n - 1; i >= 0; i--) {
        if (ops[i].op == IR_JMP) {
            uint32_t nxt = (uint32_t)i + 1u;
            while (nxt < cur_n && ops[nxt].op == IR_NOP) nxt++;
            if ((uint32_t)ops[i].imm == nxt) ops[i].op = IR_NOP;
        }
    }

    uint32_t w = 0u;
    for (uint32_t i = 0u; i < cur_n; i++) {
        sc.old_to_new[i] = (uint16_t)w;
        if (ops[i].op != IR_NOP) w++;
    }
    sc.old_to_new[cur_n] = (uint16_t)w;
    if (w < 4u || w >= cur_n) return true;

    uint32_t wp = 0u;
    for (uint32_t i = 0u; i < cur_n; i++) {
        if (ops[i].op != IR_NOP) {
            IrOp o = ops[i];
            if (o.op == IR_JMP || o.op == IR_JCC) {
                uint32_t ot = (uint32_t)o.imm;
                uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (w - 1u);
                if (nt >= w) nt = w - 1u;
                o.imm = (uint64_t)nt;
            }
            ops[wp++] = o;
        }
    }
    cur_n = wp;
    return true;
}

// ============================================================
// Dedicated AVX2 16-Wide/32-Wide VPSUBUSW Vectorizer for Backward u16 Saturating Subtract
//   Matches zlib slide_hash pattern:
//     do { m = *--p; *p = (uint16_t)(m >= wsize ? m - wsize : 0); } while (--n);
// ============================================================
__device__ __noinline__ bool try_vectorize_u16_sat_sub(
    const IrOp* ops, uint32_t cur_n, uint32_t B,
    uint8_t used_callee_mask, uint16_t exit_lg, uint16_t exit_lx,
    bool emit_vzu,
    SimdWorkerScratch& sc,
    uint32_t& out_p, uint32_t max_emit,
    uint32_t* tail_patches, uint32_t& n_tail_p,
    uint32_t& exit_patch_pos)
{
    exit_patch_pos = UINT32_MAX;
    if (B < 12u || B + 1u >= cur_n) return false;
    if (ops[B].op != IR_JCC || ops[B].r1 != CC_NE) return false;
    uint32_t H = (uint32_t)ops[B].imm;
    if (H >= B || B - H < 10u || B - H > 96u) return false;

    // Prevent re-vectorizing a scalar tail already preceded by AVX2 ops
    for (int32_t k = (int32_t)H - 1; k >= 0 && k >= (int32_t)H - 24; k--) {
        uint8_t kop = ops[k].op;
        if ((kop == IR_JMP || kop == IR_JCC) && (uint32_t)ops[k].imm < (uint32_t)k) break;
        if (kop >= IR_VZEROUPPER) return false;
    }

    // Check CFG isolation: no external jumps into (H..B], internal jumps stay strictly inside (H..B)
    for (uint32_t i = 0u; i < cur_n; i++) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t t = (uint32_t)ops[i].imm;
            if (i < H || i > B) {
                if (t > H && t <= B) return false;
            } else if (i < B) {
                if (t <= H || t >= B) return false;
            }
        }
    }

    auto skip_nops = [&](uint32_t& p, uint32_t lim) {
        while (p < lim && ops[p].op == IR_NOP) p++;
    };

    // Step 1: ptr -= 2 at H (skipping any IR_NOPs left by regalloc!)
    uint32_t pc = H;
    skip_nops(pc, B);
    if (pc >= B) return false;
    uint8_t r_ptr = NO_REG, r_ptmp = NO_REG;
    if (ops[pc].op == IR_LEA && (int64_t)ops[pc].imm == -2 &&
        ops[pc].r2 < 16u && ops[pc].r2 != RSP && ops[pc].r2 != RBP) {
        uint32_t pc2 = pc + 1u;
        skip_nops(pc2, B);
        if (pc2 < B && ops[pc2].op == IR_MOV_RR64 &&
            ops[pc2].r1 == ops[pc].r2 && ops[pc2].r2 == ops[pc].r1) {
            r_ptr  = ops[pc].r2;
            r_ptmp = ops[pc].r1;
            pc = pc2 + 1u;
        } else {
            return false;
        }
    } else if ((ops[pc].op == IR_ADD_RI64 && (int64_t)ops[pc].imm == -2) ||
               (ops[pc].op == IR_SUB_RI64 && (int64_t)ops[pc].imm == 2)) {
        r_ptr  = ops[pc].r1;
        r_ptmp = r_ptr;
        if (r_ptr >= 16u || r_ptr == RSP || r_ptr == RBP) return false;
        pc += 1u;
    } else {
        return false;
    }

    // Step 2: m = *p (u16 zero-extending load, disp == 0)
    skip_nops(pc, B);
    if (pc >= B || ops[pc].op != IR_MOVZX_RM16 || (int64_t)ops[pc].imm != 0) return false;
    if (ops[pc].r2 != r_ptmp && ops[pc].r2 != r_ptr) return false;
    uint8_t r_m = ops[pc].r1;
    if (r_m >= 16u || r_m == r_ptr || r_m == RSP || r_m == RBP) return false;
    pc++;

    // Symbolic register aliases: 0..15 = original GP reg, 16 = VAL_M, 17 = VAL_DIFF, 18 = VAL_ZERO, 255 = unknown
    static constexpr uint8_t VAL_M    = 16u;
    static constexpr uint8_t VAL_DIFF = 17u;
    static constexpr uint8_t VAL_ZERO = 18u;
    uint8_t alias[16];
    for (uint8_t r = 0u; r < 16u; r++) alias[r] = r;
    if (r_ptmp != r_ptr) alias[r_ptmp] = r_ptr;
    alias[r_m] = VAL_M;

    // Step 3: optional push of r_ptr + register copies / pre-cmp sub/zero up to IR_CMP_RR32
    bool pushed_ptr = false;
    uint8_t pre_sub_w = NO_REG;
    while (pc < B && ops[pc].op != IR_CMP_RR32) {
        const IrOp& o = ops[pc];
        if (o.op == IR_NOP) {
            pc++;
        } else if (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) {
            if (o.r1 >= 16u || o.r2 >= 16u || o.r1 == r_ptr || o.r1 == RSP || o.r1 == RBP) return false;
            alias[o.r1] = alias[o.r2];
            pc++;
        } else if (o.op == IR_PUSH && !pushed_ptr && o.r1 < 16u && alias[o.r1] == r_ptr) {
            pushed_ptr = true;
            pc++;
        } else if (o.op == IR_SUB_RR32 && o.r1 < 16u && o.r2 < 16u &&
                   alias[o.r1] == VAL_M && alias[o.r2] < 16u &&
                   o.r1 != r_ptr && o.r1 != RSP && o.r1 != RBP) {
            pre_sub_w = alias[o.r2];
            alias[o.r1] = VAL_DIFF;
            pc++;
        } else if (((o.op == IR_XOR_RR32 || o.op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u) ||
                   ((o.op == IR_MOV_RI32 || o.op == IR_MOV_RI64) && o.imm == 0ULL && o.r1 < 16u)) {
            if (o.r1 == r_ptr || o.r1 == RSP || o.r1 == RBP) return false;
            alias[o.r1] = VAL_ZERO;
            pc++;
        } else {
            return false;
        }
    }

    // Step 4: cmp m, wsize -> either branchy `jb zero_pc; ... m - wsize; jmp merge_pc; zero_pc: 0; merge_pc:`
    //         OR branchless `cmovb/cmovae` selecting between `VAL_DIFF` and `VAL_ZERO`!
    if (pc + 2u >= B || ops[pc].op != IR_CMP_RR32) return false;
    uint8_t ca = ops[pc].r1, cb = ops[pc].r2;
    if (ca >= 16u || cb >= 16u) return false;
    bool cmp_rev = false;
    uint8_t r_wsize = NO_REG;
    if (alias[ca] == VAL_M && alias[cb] < 16u) {
        r_wsize = alias[cb];
    } else if (alias[cb] == VAL_M && alias[ca] < 16u) {
        r_wsize = alias[ca];
        cmp_rev = true;
    } else {
        return false;
    }
    if (r_wsize == r_ptr || r_wsize == RSP || r_wsize == RBP) return false;
    if (pre_sub_w != NO_REG && pre_sub_w != r_wsize) return false;
    pc++;
    skip_nops(pc, B);
    if (pc >= B) return false;

    uint8_t r_res = NO_REG;
    if (!cmp_rev && ops[pc].op == IR_JCC && ops[pc].r1 == CC_B) {
        uint32_t zero_pc = (uint32_t)ops[pc].imm;
        if (zero_pc <= pc + 1u || zero_pc >= B) return false;
        pc++;

        // True branch: [pc .. zero_pc - 1]
        bool saw_sub = (pre_sub_w == r_wsize);
        uint32_t merge_pc = UINT32_MAX;
        while (pc < zero_pc) {
            const IrOp& o = ops[pc];
            if (o.op == IR_NOP) {
                pc++;
            } else if (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) {
                if (o.r1 >= 16u || o.r2 >= 16u || o.r1 == r_ptr || o.r1 == r_wsize || o.r1 == RSP || o.r1 == RBP) return false;
                alias[o.r1] = alias[o.r2];
                pc++;
            } else if (o.op == IR_SUB_RR32 && !saw_sub && o.r1 < 16u && o.r2 < 16u &&
                       alias[o.r1] == VAL_M && alias[o.r2] == r_wsize &&
                       o.r1 != r_ptr && o.r1 != r_wsize && o.r1 != RSP && o.r1 != RBP) {
                alias[o.r1] = VAL_DIFF;
                saw_sub = true;
                pc++;
            } else if (o.op == IR_JMP) {
                uint32_t nxt = pc + 1u;
                skip_nops(nxt, zero_pc);
                if (nxt != zero_pc) return false;
                merge_pc = (uint32_t)o.imm;
                pc = zero_pc;
            } else {
                return false;
            }
        }
        if (!saw_sub || merge_pc <= zero_pc || merge_pc >= B) return false;

        // False branch: [zero_pc .. merge_pc - 1], must zero r_res where alias[r_res] == VAL_DIFF
        for (uint32_t k = zero_pc; k < merge_pc; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) continue;
            if ((o.op == IR_XOR_RR32 || o.op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u) {
                r_res = o.r1;
            } else if ((o.op == IR_MOV_RI32 || o.op == IR_MOV_RI64) && o.imm == 0ULL && o.r1 < 16u) {
                r_res = o.r1;
            } else {
                return false;
            }
        }
        if (r_res >= 16u || alias[r_res] != VAL_DIFF || r_res == r_ptr || r_res == r_wsize) return false;
        pc = merge_pc;
    } else {
        // Branchless CMOV form: optional MOV/NOP, then IR_CMOVCC32/64!
        while (pc < B) {
            const IrOp& o = ops[pc];
            if (o.op == IR_NOP) {
                pc++;
            } else if (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) {
                if (o.r1 >= 16u || o.r2 >= 16u || o.r1 == r_ptr || o.r1 == r_wsize || o.r1 == RSP || o.r1 == RBP) return false;
                alias[o.r1] = alias[o.r2];
                pc++;
            } else if (o.op == IR_CMOVCC32 || o.op == IR_CMOVCC64) {
                if (o.r1 >= 16u || o.r2 >= 16u || o.r1 == r_ptr || o.r1 == r_wsize || o.r1 == RSP || o.r1 == RBP) return false;
                uint8_t cc = (uint8_t)o.aux;
                uint8_t a1 = alias[o.r1], a2 = alias[o.r2];
                bool ok_cmov = (!cmp_rev && ((a1 == VAL_DIFF && a2 == VAL_ZERO && cc == CC_B) ||
                                             (a1 == VAL_ZERO && a2 == VAL_DIFF && cc == CC_AE))) ||
                               (cmp_rev  && ((a1 == VAL_DIFF && a2 == VAL_ZERO && cc == CC_A) ||
                                             (a1 == VAL_ZERO && a2 == VAL_DIFF && cc == CC_BE)));
                if (!ok_cmov) return false;
                r_res = o.r1;
                pc++;
                break;
            } else {
                return false;
            }
        }
        if (r_res >= 16u) return false;
    }

    // Step 5: merge_pc -> optional movzwl + optional pop / ptr copy / res copy + mov16 [p], res
    skip_nops(pc, B);
    if (pc < B && ops[pc].op == IR_MOVZX_RR16 && ops[pc].r2 == r_res &&
        ops[pc].r1 < 16u && ops[pc].r1 != r_ptr && ops[pc].r1 != r_wsize) {
        r_res = ops[pc].r1;
        pc++;
        skip_nops(pc, B);
    }
    uint8_t r_st = r_ptr;
    if (pushed_ptr) {
        if (pc >= B || ops[pc].op != IR_POP || ops[pc].r1 >= 16u ||
            ops[pc].r1 == r_res || ops[pc].r1 == r_wsize || ops[pc].r1 == RSP || ops[pc].r1 == RBP) {
            return false;
        }
        r_st = ops[pc].r1;
        pc++;
    } else {
        while (pc < B) {
            const IrOp& o = ops[pc];
            if (o.op == IR_NOP) {
                pc++;
            } else if (o.op == IR_MOV_RR64 && o.r2 == r_ptr &&
                       o.r1 < 16u && o.r1 != r_res && o.r1 != r_wsize && o.r1 != RSP && o.r1 != RBP) {
                r_st = o.r1;
                pc++;
            } else if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32) && o.r2 == r_res &&
                       o.r1 < 16u && o.r1 != r_ptr && o.r1 != r_st && o.r1 != r_wsize && o.r1 != RSP && o.r1 != RBP) {
                r_res = o.r1;
                pc++;
            } else {
                break;
            }
        }
    }
    skip_nops(pc, B);
    if (pc >= B || ops[pc].op != IR_MOV_MR16 || (int64_t)ops[pc].imm != 0) return false;
    if (ops[pc].r1 != r_st || ops[pc].r2 != r_res) return false;
    pc++;

    // Step 6: 32-bit countdown (--n != 0) in [pc .. B - 1]
    uint8_t r_cnt = NO_REG, r_ct = NO_REG;
    bool did_dec = false, did_test = false;
    while (pc < B) {
        const IrOp& o = ops[pc];
        if (o.op == IR_NOP) {
            pc++;
        } else if (!did_dec && r_cnt == NO_REG && (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) &&
            o.r1 < 16u && o.r2 < 16u && o.r2 != r_ptr && o.r2 != r_wsize && o.r2 != RSP && o.r2 != RBP) {
            r_cnt = o.r2;
            r_ct  = o.r1;
            pc++;
        } else if (!did_dec &&
                   ((o.op == IR_ADD_RI64 || o.op == IR_ADD_RI32) && (int64_t)o.imm == -1 ||
                    (o.op == IR_SUB_RI64 || o.op == IR_SUB_RI32) && (int64_t)o.imm == 1) &&
                   o.r1 < 16u && o.r1 != r_ptr && o.r1 != r_wsize && o.r1 != RSP && o.r1 != RBP) {
            if (r_cnt == NO_REG) { r_cnt = o.r1; r_ct = o.r1; }
            else if (o.r1 != r_ct) return false;
            did_dec = true;
            pc++;
        } else if (did_dec && !did_test && o.op == IR_MOV_RR32 && o.r1 == r_ct && o.r2 == r_ct) {
            pc++;
        } else if (did_dec && !did_test && (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) &&
                   o.r1 == r_cnt && o.r2 == r_ct) {
            pc++;
        } else if (did_dec && !did_test &&
                   ((o.op == IR_TEST_RR64 || o.op == IR_TEST_RR32) && o.r1 == o.r2 && (o.r1 == r_ct || o.r1 == r_cnt) ||
                    (o.op == IR_CMP_RI64 || o.op == IR_CMP_RI32) && o.imm == 0ULL && (o.r1 == r_ct || o.r1 == r_cnt))) {
            did_test = true;
            pc++;
        } else {
            return false;
        }
    }
    if (!did_dec || r_cnt >= 16u) return false;
    if (r_cnt == r_ptr || r_cnt == r_wsize) return false;
    if (r_ct != r_cnt && !did_test) return false;

    // Verify r_wsize is never modified in [H..B], and r_cnt is never modified before the store
    uint16_t body_clob_gp = 0u;
    for (uint32_t k = H; k < B; k++) {
        SimdOpEff ef = simd_op_effects(ops[k]);
        if ((ef.gd & (1u << r_wsize)) != 0u) return false;
        body_clob_gp |= ef.gd;
    }
    body_clob_gp &= (uint16_t)~((1u << r_ptr) | (1u << r_cnt) | (1u << RSP));
    if (!can_write_gp(r_ptr, used_callee_mask) || !can_write_gp(r_cnt, used_callee_mask)) return false;

    // Pick 3 free XMM/YMM regs not live at exit
    uint8_t y_w = NO_REG, y_v0 = NO_REG, y_v1 = NO_REG;
    for (uint8_t x = 0u; x < 16u; x++) {
        if ((exit_lx & (1u << x)) != 0u) continue;
        if (y_w == NO_REG) y_w = x;
        else if (y_v0 == NO_REG) y_v0 = x;
        else if (y_v1 == NO_REG) { y_v1 = x; break; }
    }
    if (y_v1 == NO_REG) return false;

    uint32_t min_rem = ((exit_lg & body_clob_gp) == 0u) ? 0u : 1u;

    auto emit = [&](uint8_t op, uint8_t r1 = 0u, uint8_t r2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_p >= max_emit) return UINT32_MAX;
        uint32_t pos = out_p++;
        sc.out_buf[pos] = IrOp{op, r1, r2, 0u, aux, imm};
        return pos;
    };

    // Guard: wsize <= 0xFFFF and n >= 16 + min_rem (note: n == 0 wraparound also fails < 16 -> scalar tail!)
    if (emit(IR_CMP_RI32, r_wsize, 0u, 0xFFFFULL) == UINT32_MAX) return false;
    uint32_t p_wgt = emit(IR_JCC, CC_A, 0u, 0ULL);
    if (p_wgt == UINT32_MAX) return false;
    tail_patches[n_tail_p++] = p_wgt;

    if (emit(IR_CMP_RI32, r_cnt, 0u, (uint64_t)(16u + min_rem)) == UINT32_MAX) return false;
    uint32_t p_nlt = emit(IR_JCC, CC_B, 0u, 0ULL);
    if (p_nlt == UINT32_MAX) return false;
    tail_patches[n_tail_p++] = p_nlt;

    // Broadcast (uint16_t)wsize across all 16 lanes of y_w
    if (emit(IR_VMOVD_XR, y_w, r_wsize) == UINT32_MAX) return false;
    if (emit(IR_VPBROADCASTW_YR, y_w, y_w) == UINT32_MAX) return false;

    // 2x unrolled 32-u16 (64-byte cache line) main loop
    if (emit(IR_CMP_RI32, r_cnt, 0u, (uint64_t)(32u + min_rem)) == UINT32_MAX) return false;
    uint32_t p_skip32 = emit(IR_JCC, CC_B, 0u, 0ULL);
    if (p_skip32 == UINT32_MAX) return false;

    uint32_t L_vec32 = out_p;
    if (emit(IR_SUB_RI64, r_ptr, 0u, 64ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, y_v0, r_ptr, 32ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, y_v1, r_ptr,  0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VPSUBUSW, y_v0, y_v0, 0ULL, (uint32_t)y_w) == UINT32_MAX) return false;
    if (emit(IR_VPSUBUSW, y_v1, y_v1, 0ULL, (uint32_t)y_w) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, r_ptr, y_v0, 32ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, r_ptr, y_v1,  0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_SUB_RI32, r_cnt, 0u, 32ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RI32, r_cnt, 0u, (uint64_t)(32u + min_rem)) == UINT32_MAX) return false;
    if (emit(IR_JCC, CC_AE, 0u, (uint64_t)L_vec32) == UINT32_MAX) return false;

    // Optional single 16-u16 (32-byte) cleanup
    uint32_t L_vec16 = out_p;
    sc.out_buf[p_skip32].imm = (uint64_t)L_vec16;
    if (emit(IR_CMP_RI32, r_cnt, 0u, (uint64_t)(16u + min_rem)) == UINT32_MAX) return false;
    uint32_t p_skip16 = emit(IR_JCC, CC_B, 0u, 0ULL);
    if (p_skip16 == UINT32_MAX) return false;
    if (emit(IR_SUB_RI64, r_ptr, 0u, 32ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, y_v0, r_ptr, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VPSUBUSW, y_v0, y_v0, 0ULL, (uint32_t)y_w) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, r_ptr, y_v0, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_SUB_RI32, r_cnt, 0u, 16ULL) == UINT32_MAX) return false;

    uint32_t L_done = out_p;
    sc.out_buf[p_skip16].imm = (uint64_t)L_done;
    if (emit_vzu) {
        if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
    }
    if (min_rem == 0u) {
        if (emit(IR_TEST_RR32, r_cnt, r_cnt) == UINT32_MAX) return false;
        exit_patch_pos = emit(IR_JCC, CC_E, 0u, 0ULL);
        if (exit_patch_pos == UINT32_MAX) return false;
    }
    return true;
}

// ============================================================
// Helper: Trim Dead Preceding `ir_opt_unroll` Precheck on Case-B Vectorization
//   Removes dead `sub; cmp $4; jb H; lim = bound-4; [xor acc2]` before replaced unrolled loop!
// ============================================================
__device__ __noinline__ void trim_dead_unroll_precheck(
    const IrOp* ops, uint32_t n, LoopDesc& ld, const SimdWorkerScratch& sc,
    uint16_t exit_lg, uint16_t exit_lx)
{
    if (!ld.is_case_b || ld.replace_start < 4u) return;
    uint32_t uhdr = ld.replace_start;
    uint16_t bb_h = sc.bb_of[ld.H];
    uint16_t live_g = sc.bb_in_gp[bb_h] | exit_lg | (uint16_t)(1u << ld.iv_reg) |
                      (uint16_t)((1u << RSP) | (1u << RBP)) |
                      ((ld.bound_kind == 1u) ? (uint16_t)(1u << ld.bound_reg) : 0u);
    uint16_t live_x = sc.bb_in_xmm[bb_h] | exit_lx;

    uint32_t j_rem = UINT32_MAX;
    for (uint32_t k = uhdr; k > 0u && k + 10u >= uhdr; ) {
        k--;
        const IrOp& o = ops[k];
        if (o.op == IR_JCC && (uint32_t)o.imm == ld.H &&
            (o.r1 == CC_B || o.r1 == CC_BE || o.r1 == CC_L || o.r1 == CC_LE)) {
            j_rem = k;
            break;
        }
        if (o.op == IR_JMP || o.op == IR_JCC || o.op == IR_CALL_SYM || o.op == IR_CALL_R64 ||
            o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
            o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX || o.op == IR_PUSH || o.op == IR_POP) {
            return;
        }
        SimdOpEff ef = simd_op_effects(o);
        if ((ef.gd & live_g) != 0u || (ef.xd & live_x) != 0u) return;
        if ((o.flags & 1u) != 0u) return;
    }
    if (j_rem == UINT32_MAX || j_rem < 2u) return;

    uint32_t new_start = j_rem;
    if ((ops[j_rem].flags & 1u) == 0u &&
        (ops[j_rem - 1u].op == IR_CMP_RI64 || ops[j_rem - 1u].op == IR_CMP_RI32) &&
        (ops[j_rem - 1u].imm == 2ULL || ops[j_rem - 1u].imm == 4ULL || ops[j_rem - 1u].imm == 8ULL)) {
        new_start = j_rem - 1u;
        if (new_start >= 1u && (ops[new_start].flags & 1u) == 0u &&
            (ops[new_start - 1u].op == IR_SUB_RR64 || ops[new_start - 1u].op == IR_SUB_RR32)) {
            SimdOpEff ef = simd_op_effects(ops[new_start - 1u]);
            if ((ef.gd & live_g) == 0u) {
                new_start = new_start - 1u;
            }
        }
    }
    if (new_start >= uhdr) return;

    for (uint32_t i = 0u; i < n; i++) {
        if (i >= new_start && i < ld.H) continue;
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t t = (uint32_t)ops[i].imm;
            if (t > new_start && t < ld.H) return;
        }
    }
    ld.replace_start = new_start;
}

// ============================================================
// Step 3E: ChaCha20 4-Lane 128-bit XMM Vectorizer
//   Recognizes 8-QR ChaCha20 double-round loops (4 column + 4 diagonal QRs) on 16 scalar
//   32-bit state words in GP and/or XMM-spill registers (both 05_chacha20_stream & mbedtls)!
//   Emits pure 128-bit VEX (VPSHUFB rot16/rot8 + VPSHUFD diagonals) -> 0 VZEROUPPER needed!
// ============================================================
__device__ __noinline__ bool try_vectorize_chacha20(
    const IrOp* ops, uint32_t n, uint32_t B,
    uint8_t used_callee_mask,
    uint16_t exit_lg, uint16_t exit_lx,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t& out_H, uint32_t& exit_patch_pos)
{
    exit_patch_pos = UINT32_MAX;
    if (ops[B].op != IR_JMP) return false;
    uint32_t H = (uint32_t)ops[B].imm;
    if (H >= B || B - H < 80u || B - H > 480u || B + 1u >= n) return false;

    for (uint32_t k = H + 1u; k <= B; k++) {
        if ((ops[k].flags & 1u) != 0u) return false;
    }

    uint32_t jcc_idx = UINT32_MAX;
    for (uint32_t k = H; k < B && k <= H + 4u; k++) {
        if (ops[k].op == IR_JCC) {
            if ((uint32_t)ops[k].imm == B + 1u) { jcc_idx = k; break; }
            return false;
        }
        if (op_forbidden_in_vec_body(ops[k])) return false;
    }
    if (jcc_idx == UINT32_MAX || jcc_idx <= H) return false;
    uint8_t cc = ops[jcc_idx].r1;
    bool iv_unsigned = false;
    if (cc == CC_GE) iv_unsigned = false;
    else if (cc == CC_AE) iv_unsigned = true;
    else return false;

    const IrOp& cmp_op = ops[jcc_idx - 1u];
    if (cmp_op.op != IR_CMP_RI32 && cmp_op.op != IR_CMP_RI64) return false;
    int64_t bound_imm = (int64_t)(int32_t)(int64_t)cmp_op.imm;
    if (bound_imm < 1LL || bound_imm > 100LL) return false;
    bool iv_is32 = (cmp_op.op == IR_CMP_RI32);
    uint8_t cmp_r = cmp_op.r1;
    if (cmp_r >= 16u) return false;

    uint8_t iv_cell = cmp_r;
    bool iv_is_xmm_q = false;
    uint16_t hdr_clob_gp = 0u;
    for (uint32_t k = H; k + 1u < jcc_idx; k++) {
        const IrOp& o = ops[k];
        if (o.op == IR_NOP) continue;
        if ((o.op == IR_MOVD_RX || o.op == IR_MOVQ_RX || o.op == IR_VMOVD_RX || o.op == IR_VMOVQ_RX) &&
            o.r1 == cmp_r && o.r2 < 16u) {
            iv_cell = (uint8_t)(16u + o.r2);
            iv_is_xmm_q = (o.op == IR_MOVQ_RX || o.op == IR_VMOVQ_RX);
            hdr_clob_gp |= (uint16_t)(1u << o.r1);
        } else if ((o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64 || o.op == IR_MOVSXD_RR) &&
                   o.r1 == cmp_r && o.r2 < 16u) {
            iv_cell = o.r2;
            hdr_clob_gp |= (uint16_t)(1u << o.r1);
        } else {
            return false;
        }
    }
    if (iv_cell == RSP || iv_cell == RBP) return false;

    uint32_t step_start = B;
    uint16_t step_clob_gp = 0u;
    if (iv_cell >= 16u) {
        uint8_t ix = (uint8_t)(iv_cell - 16u);
        if (B < jcc_idx + 4u) return false;
        const IrOp& s0 = ops[B - 3u];
        const IrOp& s1 = ops[B - 2u];
        const IrOp& s2 = ops[B - 1u];
        bool ok_ld = (s0.op == IR_MOVD_RX || s0.op == IR_MOVQ_RX || s0.op == IR_VMOVD_RX || s0.op == IR_VMOVQ_RX) &&
                     s0.r2 == ix && s0.r1 < 16u;
        bool ok_ad = (s1.op == IR_ADD_RI64 || s1.op == IR_ADD_RI32) && s1.r1 == s0.r1 && s1.imm == 1ULL;
        bool ok_st = (s2.op == IR_MOVD_XR || s2.op == IR_MOVQ_XR || s2.op == IR_VMOVD_XR || s2.op == IR_VMOVQ_XR) &&
                     s2.r1 == ix && s2.r2 == s0.r1;
        if (!ok_ld || !ok_ad || !ok_st) return false;
        step_start = B - 3u;
        step_clob_gp = (uint16_t)(1u << s0.r1);
    } else {
        if (B >= jcc_idx + 2u && (ops[B - 1u].op == IR_ADD_RI64 || ops[B - 1u].op == IR_ADD_RI32) &&
            ops[B - 1u].r1 == iv_cell && ops[B - 1u].imm == 1ULL) {
            step_start = B - 1u;
        } else if (B >= jcc_idx + 4u &&
                   (ops[B - 3u].op == IR_MOV_RR32 || ops[B - 3u].op == IR_MOV_RR64) && ops[B - 3u].r2 == iv_cell &&
                   (ops[B - 2u].op == IR_ADD_RI64 || ops[B - 2u].op == IR_ADD_RI32) &&
                   ops[B - 2u].r1 == ops[B - 3u].r1 && ops[B - 2u].imm == 1ULL &&
                   (ops[B - 1u].op == IR_MOV_RR32 || ops[B - 1u].op == IR_MOV_RR64) &&
                   ops[B - 1u].r1 == iv_cell && ops[B - 1u].r2 == ops[B - 3u].r1) {
            step_start = B - 3u;
            step_clob_gp = (uint16_t)(1u << ops[B - 3u].r1);
        } else {
            return false;
        }
    }
    uint32_t body_start = jcc_idx + 1u;
    if (step_start <= body_start + 60u) return false;

    // Symbolic ChaCha20 8-QR Verifier on 32 cells (uses sc.dag storage -> 0 local stack spill!)
    struct ChVal { uint8_t kind, c0, c1, rot; };
    enum : uint8_t { CV_DEAD = 0u, CV_CELL = 1u, CV_ADD = 2u, CV_XOR = 3u, CV_ROT = 4u };
    ChVal* vals = reinterpret_cast<ChVal*>(sc.dag);
    for (uint8_t c = 0u; c < 32u; c++) vals[c] = ChVal{CV_CELL, c, 0u, 0u};

    uint8_t qrs[8][4];
    uint8_t n_qrs = 0u;
    uint8_t qstep = 0u;
    uint8_t qa = 255u, qb = 255u, qc = 255u, qd = 255u;

    uint16_t body_gd = hdr_clob_gp | step_clob_gp;
    uint16_t body_xd = 0u;

    auto invalidate_cell_aliases = [&](uint8_t cell, uint8_t keep0, uint8_t keep1) {
        for (uint8_t r = 0u; r < 32u; r++) {
            if (r == keep0 || r == keep1) continue;
            if (vals[r].kind == CV_CELL && vals[r].c0 == cell) vals[r] = ChVal{CV_DEAD, 0u, 0u, 0u};
        }
    };
    auto try_commit = [&](uint8_t dst, uint8_t src_keep) -> bool {
        ChVal v = vals[dst];
        if (v.kind == CV_ADD) {
            if (v.c0 == v.c1) return false;
            if (qstep == 0u) {
                if (dst == v.c0)      { qa = v.c0; qb = v.c1; }
                else if (dst == v.c1) { qa = v.c1; qb = v.c0; }
                else return true;
                qstep = 1u;
                invalidate_cell_aliases(qa, dst, src_keep);
                vals[dst] = ChVal{CV_CELL, qa, 0u, 0u};
                if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qa, 0u, 0u};
            } else if (qstep == 2u) {
                if (dst == v.c0 && v.c1 == qd && dst != qa && dst != qb && dst != qd) qc = dst;
                else if (dst == v.c1 && v.c0 == qd && dst != qa && dst != qb && dst != qd) qc = dst;
                else return true;
                qstep = 3u;
                invalidate_cell_aliases(qc, dst, src_keep);
                vals[dst] = ChVal{CV_CELL, qc, 0u, 0u};
                if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qc, 0u, 0u};
            } else if (qstep == 4u) {
                if (dst == qa && ((v.c0 == qa && v.c1 == qb) || (v.c0 == qb && v.c1 == qa))) {
                    qstep = 5u;
                    invalidate_cell_aliases(qa, dst, src_keep);
                    vals[dst] = ChVal{CV_CELL, qa, 0u, 0u};
                    if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qa, 0u, 0u};
                }
            } else if (qstep == 6u) {
                if (dst == qc && ((v.c0 == qc && v.c1 == qd) || (v.c0 == qd && v.c1 == qc))) {
                    qstep = 7u;
                    invalidate_cell_aliases(qc, dst, src_keep);
                    vals[dst] = ChVal{CV_CELL, qc, 0u, 0u};
                    if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qc, 0u, 0u};
                }
            }
        } else if (v.kind == CV_ROT) {
            if (qstep == 1u && v.rot == 16u) {
                if (dst == v.c0 && v.c1 == qa && dst != qa && dst != qb) qd = dst;
                else if (dst == v.c1 && v.c0 == qa && dst != qa && dst != qb) qd = dst;
                else return true;
                qstep = 2u;
                invalidate_cell_aliases(qd, dst, src_keep);
                vals[dst] = ChVal{CV_CELL, qd, 0u, 0u};
                if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qd, 0u, 0u};
            } else if (qstep == 3u && v.rot == 12u) {
                if (dst == qb && ((v.c0 == qb && v.c1 == qc) || (v.c0 == qc && v.c1 == qb))) {
                    qstep = 4u;
                    invalidate_cell_aliases(qb, dst, src_keep);
                    vals[dst] = ChVal{CV_CELL, qb, 0u, 0u};
                    if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qb, 0u, 0u};
                }
            } else if (qstep == 5u && v.rot == 8u) {
                if (dst == qd && ((v.c0 == qd && v.c1 == qa) || (v.c0 == qa && v.c1 == qd))) {
                    qstep = 6u;
                    invalidate_cell_aliases(qd, dst, src_keep);
                    vals[dst] = ChVal{CV_CELL, qd, 0u, 0u};
                    if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qd, 0u, 0u};
                }
            } else if (qstep == 7u && v.rot == 7u) {
                if (dst == qb && ((v.c0 == qb && v.c1 == qc) || (v.c0 == qc && v.c1 == qb))) {
                    if (n_qrs >= 8u) return false;
                    qrs[n_qrs][0] = qa; qrs[n_qrs][1] = qb; qrs[n_qrs][2] = qc; qrs[n_qrs][3] = qd;
                    n_qrs++;
                    qstep = 0u;
                    invalidate_cell_aliases(qb, dst, src_keep);
                    vals[dst] = ChVal{CV_CELL, qb, 0u, 0u};
                    if (src_keep < 32u) vals[src_keep] = ChVal{CV_CELL, qb, 0u, 0u};
                }
            }
        }
        return true;
    };

    for (uint32_t k = body_start; k < step_start; k++) {
        const IrOp& o = ops[k];
        if (op_forbidden_in_vec_body(o)) return false;
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        if (iv_cell < 16u && (ef.gd & (1u << iv_cell)) != 0u) return false;
        if (iv_cell >= 16u && (ef.xd & (1u << (iv_cell - 16u))) != 0u) return false;

        switch (o.op) {
            case IR_NOP: break;
            case IR_MOV_RR32: case IR_MOV_RR64: case IR_MOVSXD_RR:
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                vals[o.r1] = vals[o.r2];
                if (!try_commit(o.r1, o.r2)) return false;
                break;
            case IR_MOVD_RX: case IR_VMOVD_RX:
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                vals[o.r1] = vals[16u + o.r2];
                if (!try_commit(o.r1, (uint8_t)(16u + o.r2))) return false;
                break;
            case IR_MOVD_XR: case IR_VMOVD_XR:
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                vals[16u + o.r1] = vals[o.r2];
                if (!try_commit((uint8_t)(16u + o.r1), o.r2)) return false;
                break;
            case IR_ADD_RR32: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                ChVal v1 = vals[o.r1], v2 = vals[o.r2];
                if (v1.kind == CV_CELL && v2.kind == CV_CELL && v1.c0 != v2.c0) {
                    vals[o.r1] = ChVal{CV_ADD, v1.c0, v2.c0, 0u};
                    if (!try_commit(o.r1, 255u)) return false;
                } else {
                    vals[o.r1] = ChVal{CV_DEAD, 0u, 0u, 0u};
                }
                break;
            }
            case IR_XOR_RR32: {
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                ChVal v1 = vals[o.r1], v2 = vals[o.r2];
                if (v1.kind == CV_CELL && v2.kind == CV_CELL && v1.c0 != v2.c0) {
                    vals[o.r1] = ChVal{CV_XOR, v1.c0, v2.c0, 0u};
                } else {
                    vals[o.r1] = ChVal{CV_DEAD, 0u, 0u, 0u};
                }
                break;
            }
            case IR_ROL_I32: case IR_ROR_I32: {
                if (o.r1 >= 16u) return false;
                uint8_t rotl = (o.op == IR_ROL_I32) ? (uint8_t)(o.r2 & 31u) : (uint8_t)((32u - (o.r2 & 31u)) & 31u);
                ChVal v1 = vals[o.r1];
                if (v1.kind == CV_XOR && (rotl == 16u || rotl == 12u || rotl == 8u || rotl == 7u)) {
                    vals[o.r1] = ChVal{CV_ROT, v1.c0, v1.c1, rotl};
                    if (!try_commit(o.r1, 255u)) return false;
                } else {
                    vals[o.r1] = ChVal{CV_DEAD, 0u, 0u, 0u};
                }
                break;
            }
            case IR_MOV_RI32: case IR_MOV_RI64:
            case IR_SHL_I32: case IR_SHR_I32: case IR_SHL_I64: case IR_SHR_I64:
                if (o.r1 >= 16u) return false;
                vals[o.r1] = ChVal{CV_DEAD, 0u, 0u, 0u};
                break;
            default:
                return false;
        }
    }

    if (n_qrs != 8u || qstep != 0u) return false;

    uint8_t S[16];
    uint32_t seen_cells = 0u;
    uint16_t state_gp_mask = 0u, state_xm_mask = 0u;
    for (uint8_t c = 0u; c < 4u; c++) {
        for (uint8_t r = 0u; r < 4u; r++) {
            uint8_t cell = qrs[c][r];
            if (cell >= 32u || cell == RSP || cell == RBP || cell == iv_cell) return false;
            if ((seen_cells & (1u << cell)) != 0u) return false;
            if (vals[cell].kind != CV_CELL || vals[cell].c0 != cell) return false;
            seen_cells |= (1u << cell);
            S[r * 4u + c] = cell;
            if (cell < 16u) state_gp_mask |= (uint16_t)(1u << cell);
            else            state_xm_mask |= (uint16_t)(1u << (cell - 16u));
        }
    }
    uint8_t diag_matched = 0u;
    for (uint8_t d = 0u; d < 4u; d++) {
        uint8_t e0 = S[0u * 4u + d];
        uint8_t e1 = S[1u * 4u + ((d + 1u) & 3u)];
        uint8_t e2 = S[2u * 4u + ((d + 2u) & 3u)];
        uint8_t e3 = S[3u * 4u + ((d + 3u) & 3u)];
        for (uint8_t q = 4u; q < 8u; q++) {
            if (qrs[q][0] == e0 && qrs[q][1] == e1 && qrs[q][2] == e2 && qrs[q][3] == e3) {
                diag_matched |= (uint8_t)(1u << d);
                break;
            }
        }
    }
    if (diag_matched != 0x0Fu) return false;

    uint16_t iv_gbit = (iv_cell < 16u) ? (uint16_t)(1u << iv_cell) : 0u;
    uint16_t iv_xbit = (iv_cell >= 16u) ? (uint16_t)(1u << (iv_cell - 16u)) : 0u;
    if ((body_gd & ~(state_gp_mask | iv_gbit) & exit_lg) != 0u) return false;
    if ((body_xd & ~(state_xm_mask | iv_xbit) & exit_lx) != 0u) return false;

    uint16_t busy_gp = exit_lg | state_gp_mask | iv_gbit | (uint16_t)((1u << RSP) | (1u << RBP));
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    uint8_t g_cnt = NO_REG, g_tmp = NO_REG;
    for (int i = 0; i < 14; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) {
            if (g_cnt == NO_REG) g_cnt = r;
            else { g_tmp = r; break; }
        }
    }
    if (g_tmp == NO_REG) return false;

    uint16_t busy_xm = (uint16_t)((exit_lx & ~state_xm_mask) | iv_xbit);
    uint16_t avail_xm = (uint16_t)(0xFFFFu & ~busy_xm);
    uint32_t n_avail_xm = (uint32_t)__popc((uint32_t)avail_xm);
    if (n_avail_xm < 5u) return false;
    uint8_t xm[7] = {NO_REG, NO_REG, NO_REG, NO_REG, NO_REG, NO_REG, NO_REG};
    uint32_t n_take = (n_avail_xm >= 7u) ? 7u : 5u;
    for (uint32_t i = 0u; i < n_take; i++) {
        uint8_t r = (uint8_t)(__ffs((int)avail_xm) - 1);
        avail_xm &= (uint16_t)~(1u << r);
        xm[i] = r;
    }
    uint8_t r0 = xm[0], r1 = xm[1], r2 = xm[2], r3 = xm[3], xt = xm[4];
    bool use_pshufb = (n_take == 7u);
    uint8_t m16 = xm[5], m8 = xm[6];

    auto emit = [&](uint8_t op, uint8_t a1 = 0u, uint8_t a2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, a1, a2, 0u, aux, imm};
        return p;
    };

    // 0-trip guard on iv_cell vs bound_imm
    if (iv_cell >= 16u) {
        if (emit(iv_is_xmm_q ? IR_VMOVQ_RX : IR_VMOVD_RX, g_cnt, (uint8_t)(iv_cell - 16u)) == UINT32_MAX) return false;
    } else {
        if (emit(iv_is32 ? IR_MOV_RR32 : IR_MOV_RR64, g_cnt, iv_cell) == UINT32_MAX) return false;
    }
    if (emit(iv_is32 ? IR_CMP_RI32 : IR_CMP_RI64, g_cnt, 0u, (uint64_t)bound_imm) == UINT32_MAX) return false;
    exit_patch_pos = emit(IR_JCC, cc, 0u, 0ULL);
    if (exit_patch_pos == UINT32_MAX) return false;

    // Pack S[0..15] -> 64-byte stack scratch -> 4x 128-bit XMM
    if (emit(IR_SUB_RI64, RSP, 0u, 64ULL) == UINT32_MAX) return false;
    for (uint8_t k = 0u; k < 16u; k++) {
        uint8_t cell = S[k];
        if (cell < 16u) {
            if (emit(IR_MOV_MR32, RSP, cell, (uint64_t)(k * 4u)) == UINT32_MAX) return false;
        } else {
            if (emit(IR_VMOVD_RX, g_tmp, (uint8_t)(cell - 16u)) == UINT32_MAX) return false;
            if (emit(IR_MOV_MR32, RSP, g_tmp, (uint64_t)(k * 4u)) == UINT32_MAX) return false;
        }
    }
    if (emit(IR_VMOVDQU_YM, r0, RSP, 0ULL,  0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, r1, RSP, 16ULL, 0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, r2, RSP, 32ULL, 0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, r3, RSP, 48ULL, 0x10000u) == UINT32_MAX) return false;

    if (use_pshufb) {
        if (emit(IR_MOV_RI64, g_tmp, 0u, 0x0504070601000302ULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVQ_XR, m16, g_tmp) == UINT32_MAX) return false;
        if (emit(IR_MOV_RI64, g_tmp, 0u, 0x0D0C0F0E09080B0AULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVQ_XR, xt, g_tmp) == UINT32_MAX) return false;
        if (emit(IR_VPUNPCKLQDQ, m16, m16, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;

        if (emit(IR_MOV_RI64, g_tmp, 0u, 0x0605040702010003ULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVQ_XR, m8, g_tmp) == UINT32_MAX) return false;
        if (emit(IR_MOV_RI64, g_tmp, 0u, 0x0E0D0C0F0A09080BULL) == UINT32_MAX) return false;
        if (emit(IR_VMOVQ_XR, xt, g_tmp) == UINT32_MAX) return false;
        if (emit(IR_VPUNPCKLQDQ, m8, m8, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;
    }

    auto emit_qr_4lane = [&]() -> bool {
        if (emit(IR_VPADDD, r0, r0, 0ULL, (uint32_t)r1 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,  r3, r3, 0ULL, (uint32_t)r0 | 0x100u) == UINT32_MAX) return false;
        if (use_pshufb) {
            if (emit(IR_VPSHUFB, r3, r3, 0ULL, (uint32_t)m16 | 0x100u) == UINT32_MAX) return false;
        } else {
            if (emit(IR_VPSLLD_I, xt, r3, 16ULL, 0x100u) == UINT32_MAX) return false;
            if (emit(IR_VPSRLD_I, r3, r3, 16ULL, 0x100u) == UINT32_MAX) return false;
            if (emit(IR_VPOR,     r3, r3, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;
        }
        if (emit(IR_VPADDD,   r2, r2, 0ULL, (uint32_t)r3 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,    r1, r1, 0ULL, (uint32_t)r2 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPSLLD_I, xt, r1, 12ULL, 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPSRLD_I, r1, r1, 20ULL, 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPOR,     r1, r1, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPADDD, r0, r0, 0ULL, (uint32_t)r1 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,  r3, r3, 0ULL, (uint32_t)r0 | 0x100u) == UINT32_MAX) return false;
        if (use_pshufb) {
            if (emit(IR_VPSHUFB, r3, r3, 0ULL, (uint32_t)m8 | 0x100u) == UINT32_MAX) return false;
        } else {
            if (emit(IR_VPSLLD_I, xt, r3, 8ULL, 0x100u) == UINT32_MAX) return false;
            if (emit(IR_VPSRLD_I, r3, r3, 24ULL, 0x100u) == UINT32_MAX) return false;
            if (emit(IR_VPOR,     r3, r3, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;
        }
        if (emit(IR_VPADDD,   r2, r2, 0ULL, (uint32_t)r3 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPXOR,    r1, r1, 0ULL, (uint32_t)r2 | 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPSLLD_I, xt, r1, 7ULL, 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPSRLD_I, r1, r1, 25ULL, 0x100u) == UINT32_MAX) return false;
        if (emit(IR_VPOR,     r1, r1, 0ULL, (uint32_t)xt | 0x100u) == UINT32_MAX) return false;
        return true;
    };

    uint32_t L_chacha = out_pos;
    if (!emit_qr_4lane()) return false;
    if (emit(IR_VPSHUFD_I, r1, r1, 0x39ULL, 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VPSHUFD_I, r2, r2, 0x4EULL, 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VPSHUFD_I, r3, r3, 0x93ULL, 0x100u) == UINT32_MAX) return false;
    if (!emit_qr_4lane()) return false;
    if (emit(IR_VPSHUFD_I, r1, r1, 0x93ULL, 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VPSHUFD_I, r2, r2, 0x4EULL, 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VPSHUFD_I, r3, r3, 0x39ULL, 0x100u) == UINT32_MAX) return false;
    if (emit(iv_is32 ? IR_ADD_RI32 : IR_ADD_RI64, g_cnt, 0u, 1ULL) == UINT32_MAX) return false;
    if (emit(iv_is32 ? IR_CMP_RI32 : IR_CMP_RI64, g_cnt, 0u, (uint64_t)bound_imm) == UINT32_MAX) return false;
    if (emit(IR_JCC, iv_unsigned ? CC_B : CC_L, 0u, (uint64_t)L_chacha) == UINT32_MAX) return false;

    if (emit(IR_VMOVDQU_MY, RSP, r0, 0ULL,  0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, RSP, r1, 16ULL, 0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, RSP, r2, 32ULL, 0x10000u) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, RSP, r3, 48ULL, 0x10000u) == UINT32_MAX) return false;
    for (uint8_t k = 0u; k < 16u; k++) {
        uint8_t cell = S[k];
        if (cell < 16u) {
            if (emit(IR_MOV_RM32, cell, RSP, (uint64_t)(k * 4u)) == UINT32_MAX) return false;
        } else {
            if (emit(IR_MOV_RM32, g_tmp, RSP, (uint64_t)(k * 4u)) == UINT32_MAX) return false;
            if (emit(IR_VMOVD_XR, (uint8_t)(cell - 16u), g_tmp) == UINT32_MAX) return false;
        }
    }
    if (emit(IR_ADD_RI64, RSP, 0u, 64ULL) == UINT32_MAX) return false;
    if (iv_cell >= 16u) {
        if (emit(iv_is_xmm_q ? IR_VMOVQ_XR : IR_VMOVD_XR, (uint8_t)(iv_cell - 16u), g_cnt) == UINT32_MAX) return false;
    } else {
        if (emit(iv_is32 ? IR_MOV_RR32 : IR_MOV_RR64, iv_cell, g_cnt) == UINT32_MAX) return false;
    }

    out_H = H;
    return true;
}

// ============================================================
// Step 3F: Stride-8 64-byte Byte-XOR AVX2 Vectorizer (`mbedtls_chacha20_update`!)
// ============================================================
__device__ __noinline__ bool try_vectorize_stride8_u8_xor(
    const IrOp* ops, uint32_t n, uint32_t B,
    uint8_t used_callee_mask,
    uint16_t exit_lg, uint16_t exit_lx,
    bool emit_loop_vzeroupper,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t tail_patch_list[32], uint32_t& n_tail_patches,
    uint32_t& out_H)
{
    n_tail_patches = 0u;
    if (ops[B].op != IR_JMP) return false;
    uint32_t H = (uint32_t)ops[B].imm;
    if (H >= B || B - H < 32u || B - H > 260u || B + 1u >= n) return false;
    for (int32_t k = (int32_t)H - 1; k >= 0 && k >= (int32_t)H - 12; k--) {
        if (ops[k].op >= IR_VZEROUPPER) return false;
        if ((ops[k].flags & 1u) != 0u) break;
    }
    for (uint32_t k = H + 1u; k <= B; k++) {
        if ((ops[k].flags & 1u) != 0u) return false;
    }
    if (H + 2u >= B) return false;
    const IrOp& cmp_op = ops[H];
    const IrOp& jcc_op = ops[H + 1u];
    if ((cmp_op.op != IR_CMP_RI64 && cmp_op.op != IR_CMP_RI32) || jcc_op.op != IR_JCC) return false;
    if ((uint32_t)jcc_op.imm != B + 1u) return false;
    if (jcc_op.r1 != CC_AE && jcc_op.r1 != CC_GE) return false;
    int64_t bound = (int64_t)(int32_t)(int64_t)cmp_op.imm;
    if (bound < 32LL || bound > 4096LL || (bound & 31LL) != 0LL) return false;
    uint8_t iv = cmp_op.r1;
    if (iv >= 16u || iv == RSP || iv == RBP) return false;
    bool is_u = (jcc_op.r1 == CC_AE);

    if (B < H + 4u) return false;
    const IrOp& st_op = ops[B - 1u];
    if ((st_op.op != IR_ADD_RI64 && st_op.op != IR_ADD_RI32) || st_op.r1 != iv || st_op.imm != 8ULL) return false;

    uint32_t body_start = H + 2u;
    uint32_t step_start = B - 1u;
    uint16_t body_gd = 0u, body_xd = 0u;
    for (uint32_t k = body_start; k < step_start; k++) {
        if (op_forbidden_in_vec_body(ops[k])) return false;
        SimdOpEff ef = simd_op_effects(ops[k]);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        if ((ef.gd & (1u << iv)) != 0u) return false;
    }
    if (body_xd != 0u) return false;
    if ((body_gd & ~(uint16_t)(1u << iv) & exit_lg) != 0u) return false;

    enum Sk : uint8_t { SK_UNK = 0u, SK_INV, SK_IV_OFF, SK_PTR, SK_ADDR, SK_LOAD, SK_XOR };
    struct Sv { uint8_t kind, r_base, r_inv, lid1, lid2; int32_t disp; };
    struct PtrSpec { uint8_t valid, r_base, r_inv; int32_t disp; };
    auto ptr_eq = [](const PtrSpec& a, const PtrSpec& b) -> bool {
        return a.valid && b.valid && a.r_base == b.r_base && a.r_inv == b.r_inv && a.disp == b.disp;
    };

    Sv* gp = reinterpret_cast<Sv*>(sc.dag);
    for (uint8_t r = 0u; r < 16u; r++) {
        if (r == iv) gp[r] = Sv{SK_IV_OFF, NO_REG, NO_REG, 0u, 0u, 0};
        else if ((body_gd & (1u << r)) == 0u) gp[r] = Sv{SK_INV, r, NO_REG, 0u, 0u, 0};
        else gp[r] = Sv{SK_UNK, NO_REG, NO_REG, 0u, 0u, 0};
    }

    PtrSpec p_dst{0u, NO_REG, NO_REG, 0}, p_a{0u, NO_REG, NO_REG, 0}, p_b{0u, NO_REG, NO_REG, 0};
    PtrSpec* load_ptrs = reinterpret_cast<PtrSpec*>(sc.dag + 16);
    uint8_t n_loads = 0u;
    uint8_t done_mask = 0u;
    uint16_t body_gp_in = 0u;
    auto mark_rg = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) body_gp_in |= (uint16_t)(1u << r);
    };

    for (uint32_t k = body_start; k < step_start; k++) {
        const IrOp& o = ops[k];
        switch (o.op) {
            case IR_NOP: break;
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVZX_RR8:
                mark_rg(o.r2);
                gp[o.r1] = gp[o.r2];
                break;
            case IR_ADD_RI64: case IR_ADD_RI32:
                mark_rg(o.r1);
                if (gp[o.r1].kind == SK_IV_OFF || gp[o.r1].kind == SK_PTR || gp[o.r1].kind == SK_ADDR) {
                    gp[o.r1].disp += (int32_t)(int64_t)o.imm;
                } else return false;
                break;
            case IR_LEA:
                if (o.r2 >= 16u || o.r2 == RBP) return false;
                mark_rg(o.r2);
                if (gp[o.r2].kind == SK_INV) {
                    gp[o.r1] = Sv{SK_PTR, gp[o.r2].r_base, NO_REG, 0u, 0u, (int32_t)(int64_t)o.imm};
                } else if (gp[o.r2].kind == SK_IV_OFF || gp[o.r2].kind == SK_PTR || gp[o.r2].kind == SK_ADDR) {
                    gp[o.r1] = gp[o.r2];
                    gp[o.r1].disp += (int32_t)(int64_t)o.imm;
                } else return false;
                break;
            case IR_ADD_RR64: {
                mark_rg(o.r1); mark_rg(o.r2);
                Sv a = gp[o.r1], b = gp[o.r2];
                if (a.kind == SK_IV_OFF && a.r_inv == NO_REG && b.kind == SK_INV) {
                    gp[o.r1] = Sv{SK_IV_OFF, NO_REG, b.r_base, 0u, 0u, a.disp};
                } else if (b.kind == SK_IV_OFF && b.r_inv == NO_REG && a.kind == SK_INV) {
                    gp[o.r1] = Sv{SK_IV_OFF, NO_REG, a.r_base, 0u, 0u, b.disp};
                } else return false;
                break;
            }
            case IR_LEA_SIB: {
                uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                if (o.r2 >= 16u || idx_r >= 16u || sc_sh != 0u) return false;
                mark_rg(o.r2); mark_rg(idx_r);
                Sv bv = gp[o.r2], ivv = gp[idx_r];
                if ((bv.kind == SK_INV || bv.kind == SK_PTR) && ivv.kind == SK_IV_OFF) {
                    gp[o.r1] = Sv{SK_ADDR, bv.r_base, ivv.r_inv, 0u, 0u,
                                  bv.disp + ivv.disp + (int32_t)(int64_t)o.imm};
                } else return false;
                break;
            }
            case IR_MOVZX_RM8: {
                mark_rg(o.r2);
                Sv av = gp[o.r2];
                if (av.kind != SK_ADDR || n_loads >= 16u) return false;
                int32_t tot_d = av.disp + (int32_t)(int64_t)o.imm;
                uint8_t lid = n_loads++;
                load_ptrs[lid] = PtrSpec{1u, av.r_base, av.r_inv, tot_d};
                gp[o.r1] = Sv{SK_LOAD, NO_REG, NO_REG, lid, 0u, 0};
                break;
            }
            case IR_XOR_RR32: case IR_XOR_RR64: {
                mark_rg(o.r1); mark_rg(o.r2);
                if (gp[o.r1].kind == SK_LOAD && gp[o.r2].kind == SK_LOAD) {
                    gp[o.r1] = Sv{SK_XOR, NO_REG, NO_REG, gp[o.r1].lid1, gp[o.r2].lid1, 0};
                } else return false;
                break;
            }
            case IR_MOV_MR8: {
                mark_rg(o.r1); mark_rg(o.r2);
                Sv av = gp[o.r1], vv = gp[o.r2];
                if (av.kind != SK_ADDR || vv.kind != SK_XOR) return false;
                int32_t dd = av.disp + (int32_t)(int64_t)o.imm;
                PtrSpec la = load_ptrs[vv.lid1], lb = load_ptrs[vv.lid2];
                if (!p_dst.valid) {
                    p_dst = PtrSpec{1u, av.r_base, av.r_inv, dd};
                    p_a   = la;
                    p_b   = lb;
                    done_mask |= 1u;
                } else {
                    int32_t lane_off = dd - p_dst.disp;
                    if (lane_off < 0 || lane_off > 7) return false;
                    if (av.r_base != p_dst.r_base || av.r_inv != p_dst.r_inv) return false;
                    PtrSpec ea{1u, p_a.r_base, p_a.r_inv, p_a.disp + lane_off};
                    PtrSpec eb{1u, p_b.r_base, p_b.r_inv, p_b.disp + lane_off};
                    if (!((ptr_eq(la, ea) && ptr_eq(lb, eb)) || (ptr_eq(la, eb) && ptr_eq(lb, ea)))) return false;
                    done_mask |= (uint8_t)(1u << lane_off);
                }
                break;
            }
            default: return false;
        }
    }
    if (done_mask != 0xFFu || !p_dst.valid || !p_a.valid || !p_b.valid) return false;

    uint16_t busy_gp = exit_lg | body_gp_in | (uint16_t)((1u << iv) | (1u << RSP) | (1u << RBP));
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    uint8_t fg[6]; uint8_t nfg = 0u;
    for (int i = 0; i < 14 && nfg < 6u; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) fg[nfg++] = r;
    }
    if (nfg < 4u) return false;
    uint8_t t0 = fg[0], pd = fg[1], pa = fg[2], pb = fg[3];

    uint16_t avail_y = (uint16_t)(0xFFFFu & ~exit_lx);
    if (__popc((uint32_t)avail_y) < 2) return false;
    uint8_t y0 = (uint8_t)(__ffs((int)avail_y) - 1);
    avail_y &= (uint16_t)~(1u << y0);
    uint8_t y1 = (uint8_t)(__ffs((int)avail_y) - 1);

    auto emit = [&](uint8_t op, uint8_t a1 = 0u, uint8_t a2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, a1, a2, 0u, aux, imm};
        return p;
    };
    auto emit_jcc_tail = [&](uint8_t cc_t) -> bool {
        if (n_tail_patches >= 32u) return false;
        uint32_t idx = emit(IR_JCC, cc_t, 0u, 0ULL);
        if (idx == UINT32_MAX) return false;
        tail_patch_list[n_tail_patches++] = idx;
        return true;
    };
    auto emit_mat_ptr = [&](uint8_t dst, const PtrSpec& ps) -> bool {
        if (ps.r_inv != NO_REG) {
            return emit(IR_LEA_SIB, dst, ps.r_base, (uint64_t)(int64_t)ps.disp, (uint32_t)ps.r_inv) != UINT32_MAX;
        }
        if (ps.disp != 0) return emit(IR_LEA, dst, ps.r_base, (uint64_t)(int64_t)ps.disp) != UINT32_MAX;
        return emit(IR_MOV_RR64, dst, ps.r_base) != UINT32_MAX;
    };

    if (emit(IR_CMP_RI64, iv, 0u, 0ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_NE)) return false;

    if (!emit_mat_ptr(pd, p_dst)) return false;
    if (!emit_mat_ptr(pa, p_a))   return false;
    if (!emit_mat_ptr(pb, p_b))   return false;

    auto emit_no_overlap = [&](uint8_t other) -> bool {
        if (emit(IR_MOV_RR64, t0, pd) == UINT32_MAX) return false;
        if (emit(IR_SUB_RR64, t0, other) == UINT32_MAX) return false;
        if (emit(IR_ADD_RI64, t0, 0u, (uint64_t)(bound - 1LL)) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)(2LL * bound - 1LL)) == UINT32_MAX) return false;
        return emit_jcc_tail(CC_B);
    };
    if (!emit_no_overlap(pa)) return false;
    if (!emit_no_overlap(pb)) return false;

    uint32_t L_xor = out_pos;
    uint32_t sib = 0x8000u | (uint32_t)iv;
    if (emit(IR_VMOVDQU_YM, y0, pa, 0ULL, sib) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_YM, y1, pb, 0ULL, sib) == UINT32_MAX) return false;
    if (emit(IR_VPXOR,      y0, y0, 0ULL, (uint32_t)y1) == UINT32_MAX) return false;
    if (emit(IR_VMOVDQU_MY, pd, y0, 0ULL, sib) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64,   iv, 0u, 32ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RI64,   iv, 0u, (uint64_t)bound) == UINT32_MAX) return false;
    if (emit(IR_JCC, is_u ? CC_B : CC_L, 0u, (uint64_t)L_xor) == UINT32_MAX) return false;
    if (emit_loop_vzeroupper) {
        if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
    }
    out_H = H;
    return true;
}

// ============================================================
// Step 3G: Dual-Accumulator Vertical Filter Optimizer (`yuv2rgbx32_X_c` Luma & Chroma!)
// ============================================================
__device__ __noinline__ bool try_optimize_dual_vfilter_loop(
    const IrOp* ops, const LoopDesc& ld,
    uint8_t used_callee_mask,
    uint16_t exit_lg, uint16_t exit_lx,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t& exit_patch_pos)
{
    exit_patch_pos = UINT32_MAX;
    if (!ld.is_32bit || ld.is_unsigned || ld.is_inclusive || ld.bound_off != 0) return false;
    if (ld.step_tmp_reg < 16u && (exit_lg & (1u << ld.step_tmp_reg)) != 0u) return false;

    uint16_t body_gd = 0u, body_xd = 0u;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        if (o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
            o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) return false;
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
    }
    if (body_xd != 0u) return false;

    enum Vk : uint8_t {
        VK_UNK = 0u, VK_IV, VK_INV_GP, VK_INV_XMM_PTR, VK_INV_RBP64,
        VK_PTR_ARR_ADDR, VK_ROW_PTR, VK_PIX_IDX, VK_PIX_ADDR, VK_PIX_VAL,
        VK_FLT_ADDR, VK_FLT_VAL, VK_PROD, VK_ACC_IN, VK_ACC_OUT
    };
    struct Vv { uint8_t kind, bk, breg, extra; int32_t bdisp, disp; };
    struct VPtr { uint8_t valid, bk, breg; int32_t bdisp; };
    auto vptr_eq = [](const VPtr& a, const VPtr& b) -> bool {
        return a.valid && b.valid && a.bk == b.bk && ((a.bk == PB_RBP_MEM) ? (a.bdisp == b.bdisp) : (a.breg == b.breg));
    };

    Vv* gp = reinterpret_cast<Vv*>(sc.dag);
    for (uint8_t r = 0u; r < 16u; r++) {
        if (r == ld.iv_reg) gp[r] = Vv{VK_IV, 0u, r, 0u, 0, 0};
        else if ((body_gd & (1u << r)) == 0u) gp[r] = Vv{VK_INV_GP, PB_GP, r, 0u, 0, 0};
        else gp[r] = Vv{VK_ACC_IN, 0u, r, r, 0, 0};
    }

    VPtr flt_p{0u, 0u, NO_REG, 0};
    VPtr src_p[2] = {{0u, 0u, NO_REG, 0}, {0u, 0u, NO_REG, 0}};
    uint8_t acc_r[2] = {NO_REG, NO_REG};
    uint8_t idx_reg = NO_REG, idx_sh = 0u, n_terms = 0u;
    int32_t pix_disp[2] = {0, 0};
    uint16_t body_gp_in = 0u;
    auto mark_rg = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) body_gp_in |= (uint16_t)(1u << r);
    };

    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        switch (o.op) {
            case IR_NOP: break;
            case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOVSXD_RR:
                mark_rg(o.r2);
                gp[o.r1] = gp[o.r2];
                break;
            case IR_MOVQ_RX: case IR_VMOVQ_RX:
                if (o.r1 >= 16u || o.r2 >= 16u) return false;
                gp[o.r1] = Vv{VK_INV_XMM_PTR, PB_XMM_PTR, o.r2, 0u, 0, 0};
                break;
            case IR_MOV_RM64:
                if (o.r2 == RBP) {
                    gp[o.r1] = Vv{VK_INV_RBP64, PB_RBP_MEM, NO_REG, 0u, (int32_t)(int64_t)o.imm, 0};
                } else {
                    mark_rg(o.r2);
                    if (gp[o.r2].kind != VK_PTR_ARR_ADDR || (int32_t)(int64_t)o.imm != 0) return false;
                    gp[o.r1] = Vv{VK_ROW_PTR, gp[o.r2].bk, gp[o.r2].breg, 0u, gp[o.r2].bdisp, 0};
                }
                break;
            case IR_SHL_I64: case IR_SHL_I32:
                mark_rg(o.r1);
                if (gp[o.r1].kind == VK_INV_GP && o.r2 == 1u) {
                    gp[o.r1] = Vv{VK_PIX_IDX, PB_GP, gp[o.r1].breg, 1u, 0, 0};
                } else return false;
                break;
            case IR_ADD_RI32: case IR_ADD_RI64:
                mark_rg(o.r1);
                if (gp[o.r1].kind == VK_PIX_IDX && (int32_t)(int64_t)o.imm == 1) {
                    gp[o.r1].disp += 1;
                } else return false;
                break;
            case IR_LEA_SIB: {
                uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc_sh = (uint8_t)((o.aux >> 8) & 3u);
                if (o.r2 >= 16u || idx_r >= 16u) return false;
                mark_rg(o.r2); mark_rg(idx_r);
                Vv bv = gp[o.r2], ivv = gp[idx_r];
                int32_t d = (int32_t)(int64_t)o.imm;
                if ((bv.kind == VK_INV_GP || bv.kind == VK_INV_XMM_PTR || bv.kind == VK_INV_RBP64) &&
                    ivv.kind == VK_IV && sc_sh == 3u && d == 0) {
                    gp[o.r1] = Vv{VK_PTR_ARR_ADDR, bv.bk, bv.breg, 0u, bv.bdisp, 0};
                } else if ((bv.kind == VK_INV_GP || bv.kind == VK_INV_XMM_PTR || bv.kind == VK_INV_RBP64) &&
                           ivv.kind == VK_IV && sc_sh == 1u && d == 0) {
                    gp[o.r1] = Vv{VK_FLT_ADDR, bv.bk, bv.breg, 0u, bv.bdisp, 0};
                } else if (bv.kind == VK_ROW_PTR && sc_sh == 1u && d == 0 &&
                           (ivv.kind == VK_INV_GP || ivv.kind == VK_PIX_IDX)) {
                    uint8_t sh = (ivv.kind == VK_PIX_IDX) ? ivv.extra : 0u;
                    int32_t boff = (ivv.kind == VK_PIX_IDX) ? (ivv.disp * 2) : 0;
                    if (idx_reg == NO_REG) { idx_reg = ivv.breg; idx_sh = sh; }
                    else if (idx_reg != ivv.breg || idx_sh != sh) return false;
                    gp[o.r1] = Vv{VK_PIX_ADDR, bv.bk, bv.breg, 0u, bv.bdisp, boff};
                } else return false;
                break;
            }
            case IR_MOVSX_RM16: {
                mark_rg(o.r2);
                Vv av = gp[o.r2];
                if ((int32_t)(int64_t)o.imm != 0) return false;
                if (av.kind == VK_PIX_ADDR) {
                    gp[o.r1] = Vv{VK_PIX_VAL, av.bk, av.breg, 0u, av.bdisp, av.disp};
                } else if (av.kind == VK_FLT_ADDR) {
                    VPtr fp{1u, av.bk, av.breg, av.bdisp};
                    if (!flt_p.valid) flt_p = fp;
                    else if (!vptr_eq(flt_p, fp)) return false;
                    gp[o.r1] = Vv{VK_FLT_VAL, 0u, NO_REG, 0u, 0, 0};
                } else return false;
                break;
            }
            case IR_IMUL_RR32: {
                mark_rg(o.r1); mark_rg(o.r2);
                Vv a = gp[o.r1], b = gp[o.r2];
                if (a.kind == VK_FLT_VAL && b.kind == VK_PIX_VAL) { Vv t = a; a = b; b = t; }
                if (a.kind == VK_PIX_VAL && b.kind == VK_FLT_VAL) {
                    gp[o.r1] = Vv{VK_PROD, a.bk, a.breg, 0u, a.bdisp, a.disp};
                } else return false;
                break;
            }
            case IR_ADD_RR32: {
                mark_rg(o.r1); mark_rg(o.r2);
                Vv a = gp[o.r1], b = gp[o.r2];
                if (a.kind == VK_PROD && b.kind == VK_ACC_IN) { Vv t = a; a = b; b = t; }
                if (a.kind == VK_ACC_IN && b.kind == VK_PROD && n_terms < 2u) {
                    src_p[n_terms]    = VPtr{1u, b.bk, b.breg, b.bdisp};
                    pix_disp[n_terms] = b.disp;
                    acc_r[n_terms]    = a.extra;
                    gp[o.r1] = Vv{VK_ACC_OUT, 0u, a.extra, a.extra, 0, 0};
                    n_terms++;
                } else return false;
                break;
            }
            default: return false;
        }
    }

    if (n_terms != 2u || !flt_p.valid || idx_reg >= 16u) return false;
    if (acc_r[0] >= 16u || acc_r[1] >= 16u || acc_r[0] == acc_r[1]) return false;
    if (gp[acc_r[0]].kind != VK_ACC_OUT || gp[acc_r[0]].extra != acc_r[0]) return false;
    if (gp[acc_r[1]].kind != VK_ACC_OUT || gp[acc_r[1]].extra != acc_r[1]) return false;

    bool same_src = vptr_eq(src_p[0], src_p[1]);
    uint16_t allow_gp = (uint16_t)((1u << ld.iv_reg) | (1u << acc_r[0]) | (1u << acc_r[1]) | (1u << RSP));
    if ((body_gd & ~allow_gp & exit_lg) != 0u) return false;

    uint16_t busy_gp = exit_lg | body_gp_in | (uint16_t)((1u << ld.iv_reg) | (1u << acc_r[0]) | (1u << acc_r[1]) |
                       (1u << idx_reg) | (1u << RSP) | (1u << RBP));
    if (ld.bound_kind == 1u) busy_gp |= (uint16_t)(1u << ld.bound_reg);
    if (flt_p.bk == PB_GP)    busy_gp |= (uint16_t)(1u << flt_p.breg);
    if (src_p[0].bk == PB_GP) busy_gp |= (uint16_t)(1u << src_p[0].breg);
    if (src_p[1].bk == PB_GP) busy_gp |= (uint16_t)(1u << src_p[1].breg);

    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    uint8_t fg[10]; uint8_t nfg = 0u;
    for (int i = 0; i < 14 && nfg < 10u; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) fg[nfg++] = r;
    }

    uint8_t need_hoist = (flt_p.bk != PB_GP ? 1u : 0u) +
                         (src_p[0].bk != PB_GP ? 1u : 0u) +
                         ((!same_src && src_p[1].bk != PB_GP) ? 1u : 0u);
    uint8_t need_bnd = (ld.bound_kind != 1u) ? 1u : 0u;
    if (nfg < 4u + need_hoist + need_bnd) return false;

    uint8_t gcur = 0u;
    uint8_t r_idxb = fg[gcur++];
    uint8_t t0     = fg[gcur++];
    uint8_t t1     = fg[gcur++];
    uint8_t t2     = fg[gcur++];
    uint8_t r_bnd  = (ld.bound_kind == 1u) ? ld.bound_reg : fg[gcur++];
    uint8_t r_flt  = (flt_p.bk == PB_GP)    ? flt_p.breg    : fg[gcur++];
    uint8_t r_src0 = (src_p[0].bk == PB_GP) ? src_p[0].breg : fg[gcur++];
    uint8_t r_src1 = same_src ? r_src0 : ((src_p[1].bk == PB_GP) ? src_p[1].breg : fg[gcur++]);

    auto emit = [&](uint8_t op, uint8_t a1 = 0u, uint8_t a2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t p = out_pos++;
        sc.out_buf[p] = IrOp{op, a1, a2, 0u, aux, imm};
        return p;
    };
    auto emit_load_vptr = [&](uint8_t dst, const VPtr& vp) -> bool {
        if (vp.bk == PB_GP) return true;
        if (vp.bk == PB_XMM_PTR) return emit(IR_MOVQ_RX, dst, vp.breg) != UINT32_MAX;
        return emit(IR_MOV_RM64, dst, RBP, (uint64_t)(int64_t)vp.bdisp) != UINT32_MAX;
    };

    if (ld.bound_kind == 0u) {
        if (emit(IR_MOV_RI64, r_bnd, 0u, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
    } else if (ld.bound_kind == 2u) {
        if (emit(IR_MOVSXD_RM, r_bnd, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
    } else if (ld.bound_kind == 3u) {
        if (emit(IR_MOV_RM64, r_bnd, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
    }
    if (emit(IR_MOVSXD_RR, ld.iv_reg, ld.iv_reg) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR32, ld.iv_reg, r_bnd) == UINT32_MAX) return false;
    exit_patch_pos = emit(IR_JCC, CC_GE, 0u, 0ULL);
    if (exit_patch_pos == UINT32_MAX) return false;

    if (!emit_load_vptr(r_flt,  flt_p))    return false;
    if (!emit_load_vptr(r_src0, src_p[0])) return false;
    if (!same_src && !emit_load_vptr(r_src1, src_p[1])) return false;
    if (emit(IR_MOVSXD_RR, r_idxb, idx_reg) == UINT32_MAX) return false;
    if (emit(IR_SHL_I64, r_idxb, (uint8_t)(idx_sh + 1u)) == UINT32_MAX) return false;

    // Emit tight CSE'd inner loop (11 insns/tap Luma, 14 insns/tap Chroma vs 34-36 scalar!)
    uint32_t L_vf = out_pos;
    if (same_src) {
        if (emit(IR_LEA_SIB, t0, r_src0, 0ULL, (3u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_MOV_RM64, t0, t0, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t1, r_flt, 0ULL, (1u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t1, t1, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, t0, 0ULL, (uint32_t)r_idxb) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t2, t0, (uint64_t)(int64_t)pix_disp[0]) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t0, t0, (uint64_t)(int64_t)pix_disp[1]) == UINT32_MAX) return false;
        if (emit(IR_IMUL_RR32, t2, t1) == UINT32_MAX) return false;
        if (emit(IR_IMUL_RR32, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR32, acc_r[0], t2) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR32, acc_r[1], t0) == UINT32_MAX) return false;
    } else {
        if (emit(IR_LEA_SIB, t1, r_flt, 0ULL, (1u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t1, t1, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, r_src0, 0ULL, (3u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_MOV_RM64, t0, t0, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, t0, (uint64_t)(int64_t)pix_disp[0], (uint32_t)r_idxb) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t2, t0, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_IMUL_RR32, t2, t1) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR32, acc_r[0], t2) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, r_src1, 0ULL, (3u << 8) | (uint32_t)ld.iv_reg) == UINT32_MAX) return false;
        if (emit(IR_MOV_RM64, t0, t0, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t0, t0, (uint64_t)(int64_t)pix_disp[1], (uint32_t)r_idxb) == UINT32_MAX) return false;
        if (emit(IR_MOVSX_RM16, t0, t0, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_IMUL_RR32, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_ADD_RR32, acc_r[1], t0) == UINT32_MAX) return false;
    }
    if (emit(IR_ADD_RI64, ld.iv_reg, 0u, 1ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR32, ld.iv_reg, r_bnd) == UINT32_MAX) return false;
    if (emit(IR_JCC, CC_L, 0u, (uint64_t)L_vf) == UINT32_MAX) return false;
    if (emit(IR_MOVSXD_RR, acc_r[0], acc_r[0]) == UINT32_MAX) return false;
    if (emit(IR_MOVSXD_RR, acc_r[1], acc_r[1]) == UINT32_MAX) return false;
    (void)exit_lx;
    return true;
}

// ============================================================
// Step 3H: 8-Wide Outer-Loop AVX2 Vectorizer for `yuv2planeX_8_c`!
// ============================================================
__device__ __noinline__ bool try_vectorize_yuv2planeX(
    const IrOp* ops, uint32_t n, uint32_t B,
    uint8_t used_callee_mask,
    uint16_t exit_lg, uint16_t exit_lx,
    bool emit_loop_vzeroupper,
    SimdWorkerScratch& sc,
    uint32_t& out_pos, uint32_t out_cap,
    uint32_t tail_patch_list[32], uint32_t& n_tail_patches,
    uint32_t& out_H)
{
    n_tail_patches = 0u;
    if (ops[B].op != IR_JMP) return false;
    uint32_t H = (uint32_t)ops[B].imm;
    if (H >= B || B - H < 36u || B - H > 260u || B + 1u >= n) return false;
    for (int32_t k = (int32_t)H - 1; k >= 0 && k >= (int32_t)H - 12; k--) {
        if (ops[k].op >= IR_VZEROUPPER) return false;
        if ((ops[k].flags & 1u) != 0u) break;
    }

    // 1. Parse outer header [H .. jcc_o]
    uint32_t jcc_o = UINT32_MAX;
    uint8_t r_i = NO_REG, r_dstw = NO_REG;
    int32_t dstw_disp = 0;
    if (H + 2u < B && (ops[H].op == IR_MOVSXD_RM || ops[H].op == IR_MOV_RM32) && ops[H].r2 == RBP &&
        ops[H + 1u].op == IR_CMP_RR32 && ops[H + 1u].r2 == ops[H].r1 &&
        ops[H + 2u].op == IR_JCC && ops[H + 2u].r1 == CC_GE && (uint32_t)ops[H + 2u].imm == B + 1u) {
        r_i = ops[H + 1u].r1;
        dstw_disp = (int32_t)(int64_t)ops[H].imm;
        jcc_o = H + 2u;
    } else if (H + 1u < B && ops[H].op == IR_CMP_RR32 &&
               ops[H + 1u].op == IR_JCC && ops[H + 1u].r1 == CC_GE && (uint32_t)ops[H + 1u].imm == B + 1u) {
        r_i = ops[H].r1;
        r_dstw = ops[H].r2;
        jcc_o = H + 1u;
    } else return false;
    if (r_i >= 16u || r_i == RSP || r_i == RBP) return false;

    // 2. Verify outer +1 step on r_i immediately before B
    uint32_t ostep_start = B;
    if (B >= jcc_o + 5u &&
        (ops[B - 3u].op == IR_MOV_RR32 || ops[B - 3u].op == IR_MOV_RR64) && ops[B - 3u].r2 == r_i &&
        (ops[B - 2u].op == IR_ADD_RI64 || ops[B - 2u].op == IR_ADD_RI32) &&
        ops[B - 2u].r1 == ops[B - 3u].r1 && ops[B - 2u].imm == 1ULL &&
        (ops[B - 1u].op == IR_MOV_RR32 || ops[B - 1u].op == IR_MOV_RR64) &&
        ops[B - 1u].r1 == r_i && ops[B - 1u].r2 == ops[B - 3u].r1) {
        ostep_start = B - 3u;
    } else if (B >= jcc_o + 3u && (ops[B - 1u].op == IR_ADD_RI64 || ops[B - 1u].op == IR_ADD_RI32) &&
               ops[B - 1u].r1 == r_i && ops[B - 1u].imm == 1ULL) {
        ostep_start = B - 1u;
    } else return false;

    // 3. Parse dither init right after jcc_o (supports GP, XMM-spilled, and RBP-stack `offset` & `dither`!)
    uint32_t p = jcc_o + 1u;
    uint8_t dith_bk = 0u, dith_reg = NO_REG; int32_t dith_disp = 0; // 0=GP, 1=XMM, 2=RBP
    uint8_t off_bk  = 0u, off_reg  = NO_REG; int32_t off_disp  = 0; // 0=GP, 1=XMM, 2=RBP
    uint8_t r_val = NO_REG, r_acc = NO_REG;
    bool has_off = false, has_and7 = false, has_lea_dith = false, has_ld_dith = false, has_shl12 = false;
    {
        uint8_t rk[16], rsrc[16];
        int32_t rdisp[16];
        for (uint8_t r = 0u; r < 16u; r++) { rk[r] = 0u; rsrc[r] = r; rdisp[r] = 0; }
        while (p < ostep_start && p < jcc_o + 16u) {
            const IrOp& o = ops[p];
            if (o.op == IR_NOP) { p++; continue; }
            if ((o.op == IR_MOVQ_RX || o.op == IR_VMOVQ_RX || o.op == IR_MOVD_RX || o.op == IR_VMOVD_RX) &&
                !has_shl12 && o.r1 < 16u && o.r2 < 16u) {
                rk[o.r1] = 1u; rsrc[o.r1] = o.r2; rdisp[o.r1] = 0; p++;
            } else if ((o.op == IR_MOVSXD_RM || o.op == IR_MOV_RM32 || o.op == IR_MOV_RM64) &&
                       !has_shl12 && o.r2 == RBP && o.r1 < 16u) {
                rk[o.r1] = 2u; rsrc[o.r1] = NO_REG; rdisp[o.r1] = (int32_t)(int64_t)o.imm; p++;
            } else if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
                       !has_shl12 && o.r1 < 16u && o.r2 < 16u) {
                rk[o.r1] = rk[o.r2]; rsrc[o.r1] = rsrc[o.r2]; rdisp[o.r1] = rdisp[o.r2]; p++;
            } else if (o.op == IR_ADD_RR32 && !has_off && (o.r1 == r_i || o.r2 == r_i) && o.r1 != o.r2) {
                uint8_t ro = (o.r2 == r_i) ? o.r1 : o.r2;
                if (ro >= 16u || o.r1 == r_i) break;
                off_bk = rk[ro]; off_reg = rsrc[ro]; off_disp = rdisp[ro];
                r_acc = o.r1; has_off = true; p++;
            } else if (o.op == IR_AND_RI32 && has_off && !has_and7 && o.r1 == r_acc && o.imm == 7ULL) {
                has_and7 = true; p++;
            } else if (o.op == IR_LEA_SIB && has_and7 && !has_lea_dith &&
                       ((o.aux >> 8) & 3u) == 0u && (uint8_t)(o.aux & 0xFFu) == r_acc &&
                       o.imm == 0ULL && o.r2 < 16u && o.r2 != RSP && o.r2 != RBP) {
                dith_bk = rk[o.r2]; dith_reg = rsrc[o.r2]; dith_disp = rdisp[o.r2];
                r_acc = o.r1; has_lea_dith = true; p++;
            } else if (o.op == IR_MOVZX_RM8 && has_lea_dith && !has_ld_dith && o.r2 == r_acc && o.imm == 0ULL) {
                r_acc = o.r1; has_ld_dith = true; p++;
            } else if ((o.op == IR_SHL_I64 || o.op == IR_SHL_I32) && has_ld_dith && !has_shl12 &&
                       o.r1 == r_acc && o.r2 == 12u) {
                r_val = o.r1; has_shl12 = true; p++;
            } else if ((o.op == IR_MOVSXD_RR || o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) &&
                       has_shl12 && o.r2 == r_val) {
                r_val = o.r1; p++; break;
            } else break;
        }
    }
    if (!has_off || !has_and7 || !has_lea_dith || !has_ld_dith || !has_shl12 || r_val >= 16u) return false;
    if ((dith_bk != 2u && dith_reg >= 16u) || (off_bk != 2u && off_reg >= 16u)) return false;

    // 4. Find inner 1x j loop inside [p .. ostep_start)
    uint32_t j_back = UINT32_MAX;
    for (uint32_t k = p; k < ostep_start; k++) {
        if (ops[k].op == IR_JMP && (uint32_t)ops[k].imm >= p && (uint32_t)ops[k].imm < k) {
            j_back = k;
            break;
        }
    }
    if (j_back == UINT32_MAX || j_back + 17u >= ostep_start) return false;
    LoopDesc j_ld;
    if (!match_1x_counted_loop(ops, n, j_back, j_ld)) return false;
    if (!j_ld.is_32bit || j_ld.is_unsigned || j_ld.is_inclusive || j_ld.bound_kind != 1u || j_ld.bound_off != 0) return false;
    uint8_t r_j = j_ld.iv_reg, r_fsize = j_ld.bound_reg;
    bool j_zero_ok = (ops[p].op == IR_XOR_RR32 && ops[p].r1 == r_j && ops[p].r2 == r_j) ||
                     ((ops[p].op == IR_MOV_RI32 || ops[p].op == IR_MOV_RI64) && ops[p].r1 == r_j && ops[p].imm == 0ULL);
    if (!j_zero_ok) return false;

    // Verify inner 1x j loop computes `r_val += src[j][r_i] * filter[j]`
    uint8_t r_src = NO_REG, r_flt = NO_REG;
    {
        enum Jk : uint8_t { JK_UNK = 0u, JK_J, JK_I, JK_INV, JK_SRC_A, JK_ROW, JK_PIX_A, JK_PIX, JK_FLT_A, JK_FLT, JK_PROD, JK_VAL };
        uint8_t jk[16], jb[16];
        for (uint8_t r = 0u; r < 16u; r++) {
            if (r == r_j)        { jk[r] = JK_J;   jb[r] = r; }
            else if (r == r_i)   { jk[r] = JK_I;   jb[r] = r; }
            else if (r == r_val) { jk[r] = JK_VAL; jb[r] = r; }
            else                 { jk[r] = JK_INV; jb[r] = r; }
        }
        bool added_val = false;
        for (uint32_t k = j_ld.body_start; k < j_ld.step_start; k++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) continue;
            if (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64 || o.op == IR_MOVSXD_RR) {
                jk[o.r1] = jk[o.r2]; jb[o.r1] = jb[o.r2];
            } else if (o.op == IR_LEA_SIB) {
                uint8_t ir = (uint8_t)(o.aux & 0xFFu), sh = (uint8_t)((o.aux >> 8) & 3u);
                if (o.imm != 0ULL) return false;
                if (jk[o.r2] == JK_INV && jk[ir] == JK_J && sh == 3u) {
                    r_src = jb[o.r2]; jk[o.r1] = JK_SRC_A;
                } else if (jk[o.r2] == JK_ROW && jk[ir] == JK_I && sh == 1u) {
                    jk[o.r1] = JK_PIX_A;
                } else if (jk[o.r2] == JK_INV && jk[ir] == JK_J && sh == 1u) {
                    r_flt = jb[o.r2]; jk[o.r1] = JK_FLT_A;
                } else return false;
            } else if (o.op == IR_MOV_RM64 && o.imm == 0ULL && jk[o.r2] == JK_SRC_A) {
                jk[o.r1] = JK_ROW;
            } else if (o.op == IR_MOVSX_RM16 && o.imm == 0ULL && jk[o.r2] == JK_PIX_A) {
                jk[o.r1] = JK_PIX;
            } else if (o.op == IR_MOVSX_RM16 && o.imm == 0ULL && jk[o.r2] == JK_FLT_A) {
                jk[o.r1] = JK_FLT;
            } else if (o.op == IR_IMUL_RR32 &&
                       ((jk[o.r1] == JK_PIX && jk[o.r2] == JK_FLT) || (jk[o.r1] == JK_FLT && jk[o.r2] == JK_PIX))) {
                jk[o.r1] = JK_PROD;
            } else if (o.op == IR_ADD_RR32 && !added_val &&
                       ((jk[o.r1] == JK_PROD && jk[o.r2] == JK_VAL) || (jk[o.r1] == JK_VAL && jk[o.r2] == JK_PROD))) {
                jk[o.r1] = JK_VAL; added_val = true;
            } else return false;
        }
        if (!added_val || jk[r_val] != JK_VAL || r_src >= 16u || r_flt >= 16u) return false;
    }

    // 5. Verify post-j clip_u8(val >> 19) + byte store `dest[r_i]` in [j_back + 1 .. ostep_start)
    uint32_t c = j_back + 1u;
    if (c + 20u != ostep_start) return false;
    uint8_t r_dest = NO_REG;
    if ((ops[c].op == IR_MOV_RR32 || ops[c].op == IR_MOV_RR64) && ops[c].r2 == r_i &&
        ops[c + 1u].op == IR_LEA_SIB && ((ops[c + 1u].aux >> 8) & 3u) == 0u &&
        (uint8_t)(ops[c + 1u].aux & 0xFFu) == ops[c].r1 && ops[c + 1u].imm == 0ULL &&
        ops[c + 2u].op == IR_PUSH && ops[c + 2u].r1 == ops[c + 1u].r1) {
        r_dest = ops[c + 1u].r2;
        c += 3u;
    } else return false;
    auto is_mv_or_sxd = [](uint8_t op) -> bool {
        return op == IR_MOVSXD_RR || op == IR_MOV_RR32 || op == IR_MOV_RR64;
    };
    uint8_t ra = ops[c].r1;
    if (!is_mv_or_sxd(ops[c].op) || ops[c].r2 != r_val) return false;
    if (ops[c + 1u].op != IR_SAR_I64 || ops[c + 1u].r1 != ra || ops[c + 1u].r2 != 19u) return false;
    uint8_t rt = ops[c + 2u].r1;
    if (!is_mv_or_sxd(ops[c + 2u].op) || ops[c + 2u].r2 != ra) return false;
    if (ops[c + 3u].op != IR_AND_RI32 || ops[c + 3u].r1 != ra || (int32_t)ops[c + 3u].imm != -256) return false;
    if (!is_mv_or_sxd(ops[c + 4u].op) || ops[c + 4u].r1 != ra || ops[c + 4u].r2 != ra) return false;
    if (ops[c + 5u].op != IR_TEST_RR64 || ops[c + 5u].r1 != ra || ops[c + 5u].r2 != ra) return false;
    if (ops[c + 6u].op != IR_JCC || ops[c + 6u].r1 != CC_E || (uint32_t)ops[c + 6u].imm != c + 13u) return false;
    if (!is_mv_or_sxd(ops[c + 7u].op) || ops[c + 7u].r1 != ra || ops[c + 7u].r2 != rt) return false;
    if (ops[c + 8u].op != IR_NOT32 || ops[c + 8u].r1 != ra) return false;
    if (!is_mv_or_sxd(ops[c + 9u].op) || ops[c + 9u].r1 != ra || ops[c + 9u].r2 != ra) return false;
    if (ops[c + 10u].op != IR_SAR_I64 || ops[c + 10u].r1 != ra || ops[c + 10u].r2 != 31u) return false;
    if (ops[c + 11u].op != IR_MOVZX_RR8 || ops[c + 11u].r1 != ra || ops[c + 11u].r2 != ra) return false;
    if (ops[c + 12u].op != IR_JMP || (uint32_t)ops[c + 12u].imm != c + 14u) return false;
    if (ops[c + 13u].op != IR_MOVZX_RR8 || ops[c + 13u].r1 != ra || ops[c + 13u].r2 != rt) return false;
    if (ops[c + 14u].op != IR_MOVZX_RR8 || ops[c + 14u].r1 != ra || ops[c + 14u].r2 != ra) return false;
    uint8_t rd_pop = ops[c + 15u].r1;
    if (ops[c + 15u].op != IR_POP || rd_pop >= 16u) return false;
    if (ops[c + 16u].op != IR_MOV_MR8 || ops[c + 16u].r1 != rd_pop || ops[c + 16u].r2 != ra || ops[c + 16u].imm != 0ULL) return false;

    // Verify none of the invariant regs are modified inside [H .. B] and no side-effect/external jumps exist
    uint16_t inv_mask = (uint16_t)((1u << r_src) | (1u << r_flt) | (1u << r_fsize) | (1u << r_dest) |
                                   ((r_dstw < 16u) ? (1u << r_dstw) : 0u) |
                                   ((dith_bk == 0u) ? (1u << dith_reg) : 0u) |
                                   ((off_bk == 0u) ? (1u << off_reg) : 0u));
    uint16_t body_gd = 0u, body_xd = 0u, body_xu = 0u;
    for (uint32_t k = H; k < B; k++) {
        const IrOp& o = ops[k];
        if (o.op == IR_CALL_SYM || o.op == IR_CALL_R64 || o.op == IR_INLINE_ASM || o.op == IR_ASM_BARRIER ||
            o.op == IR_RAW_BYTES || o.op == IR_RET || o.op == IR_LEAVE || o.op >= IR_VZEROUPPER) return false;
        if ((o.op == IR_JMP || o.op == IR_JCC) && k != jcc_o) {
            uint32_t t = (uint32_t)o.imm;
            if (t <= H || t > B) return false;
        }
        SimdOpEff ef = simd_op_effects(o);
        if ((ef.gd & inv_mask) != 0u) return false;
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        body_xu |= ef.xu;
    }
    if (body_xd != 0u) return false;
    if ((body_gd & ~(uint16_t)((1u << r_i) | (1u << RSP)) & exit_lg) != 0u) return false;

    // Allocate 6 free GPs (t0, t1, t2, t3, t4, r_lim) and 6 free YMMs (preserving any XMM read in scalar tail!)
    uint16_t busy_gp = exit_lg | inv_mask | (uint16_t)((1u << r_i) | (1u << RSP) | (1u << RBP));
    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
    uint8_t fg[8]; uint8_t nfg = 0u;
    for (int i = 0; i < 14 && nfg < 8u; i++) {
        uint8_t r = GP_ORDER[i];
        if ((busy_gp & (1u << r)) == 0u && can_write_gp(r, used_callee_mask)) fg[nfg++] = r;
    }
    if (nfg < 6u) return false;
    uint8_t t0 = fg[0], t1 = fg[1], t2 = fg[2], t3 = fg[3], t4 = fg[4], r_lim = fg[5];

    uint16_t avail_y = (uint16_t)(0xFFFFu & ~exit_lx & ~body_xu);
    if (__popc((uint32_t)avail_y) < 6) return false;
    uint8_t ym[6];
    for (int i = 0; i < 6; i++) {
        uint8_t r = (uint8_t)(__ffs((int)avail_y) - 1);
        avail_y &= (uint16_t)~(1u << r);
        ym[i] = r;
    }
    uint8_t y_val = ym[0], y_dith = ym[1], y_zero = ym[2], y_255 = ym[3], y_px = ym[4], y_flt = ym[5];

    auto emit = [&](uint8_t op, uint8_t a1 = 0u, uint8_t a2 = 0u, uint64_t imm = 0ULL, uint32_t aux = 0u) -> uint32_t {
        if (out_pos >= out_cap) return UINT32_MAX;
        uint32_t pos = out_pos++;
        sc.out_buf[pos] = IrOp{op, a1, a2, 0u, aux, imm};
        return pos;
    };
    auto emit_jcc_tail = [&](uint8_t cc_t) -> bool {
        if (n_tail_patches >= 32u) return false;
        uint32_t idx = emit(IR_JCC, cc_t, 0u, 0ULL);
        if (idx == UINT32_MAX) return false;
        tail_patch_list[n_tail_patches++] = idx;
        return true;
    };

    // 6. Preheader: check i >= 0, dstW - i in [8, 0x1000000], filterSize in [1, 1024]
    if (emit(IR_MOVSXD_RR, t0, r_i) == UINT32_MAX) return false;
    if (emit(IR_CMP_RI64, t0, 0u, 0ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_L)) return false;
    if (r_dstw < 16u) {
        if (emit(IR_MOVSXD_RR, r_lim, r_dstw) == UINT32_MAX) return false;
    } else {
        if (emit(IR_MOVSXD_RM, r_lim, RBP, (uint64_t)(int64_t)dstw_disp) == UINT32_MAX) return false;
    }
    if (emit(IR_MOV_RR64, t1, r_lim) == UINT32_MAX) return false;
    if (emit(IR_SUB_RR64, t1, t0) == UINT32_MAX) return false;
    if (emit(IR_CMP_RI64, t1, 0u, 8ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_L)) return false;
    if (emit(IR_CMP_RI64, t1, 0u, 0x1000000ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_G)) return false;
    if (emit(IR_MOVSXD_RR, t1, r_fsize) == UINT32_MAX) return false;
    if (emit(IR_CMP_RI64, t1, 0u, 1ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_L)) return false;
    if (emit(IR_CMP_RI64, t1, 0u, 1024ULL) == UINT32_MAX) return false;
    if (!emit_jcc_tail(CC_G)) return false;

    // 7. 100%-sound runtime alias check: [dest+i, dest+dstW) disjoint from dither, filter, src, and every src[j][i..dstW)!
    //    t2 = dest_lo = r_dest + t0 (i), t3 = dest_hi = r_dest + r_lim (dstW)
    if (emit(IR_LEA_SIB, t2, r_dest, 0ULL, (uint32_t)t0) == UINT32_MAX) return false;
    if (emit(IR_LEA_SIB, t3, r_dest, 0ULL, (uint32_t)r_lim) == UINT32_MAX) return false;
    auto emit_check_range_no_ov = [&](uint8_t ptr_lo, uint8_t ptr_hi) -> bool {
        if (emit(IR_CMP_RR64, t3, ptr_lo) == UINT32_MAX) return false;
        uint32_t j_ok = emit(IR_JCC, CC_BE, 0u, 0ULL);
        if (j_ok == UINT32_MAX) return false;
        if (emit(IR_CMP_RR64, ptr_hi, t2) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
        sc.out_buf[j_ok].imm = (uint64_t)out_pos;
        return true;
    };
    // dither[0..8) (t0 is free here after computing dest_lo = t2!)
    uint8_t r_dchk = dith_reg;
    if (dith_bk == 1u) {
        if (emit(IR_VMOVQ_RX, t0, dith_reg) == UINT32_MAX) return false;
        r_dchk = t0;
    } else if (dith_bk == 2u) {
        if (emit(IR_MOV_RM64, t0, RBP, (uint64_t)(int64_t)dith_disp) == UINT32_MAX) return false;
        r_dchk = t0;
    }
    if (emit(IR_LEA, t4, r_dchk, 8ULL) == UINT32_MAX) return false;
    if (!emit_check_range_no_ov(r_dchk, t4)) return false;
    // filter[0..filterSize*2)
    if (emit(IR_LEA_SIB, t4, r_flt, 0ULL, (1u << 8) | (uint32_t)t1) == UINT32_MAX) return false;
    if (!emit_check_range_no_ov(r_flt, t4)) return false;
    // src[0..filterSize*8)
    if (emit(IR_LEA_SIB, t4, r_src, 0ULL, (3u << 8) | (uint32_t)t1) == UINT32_MAX) return false;
    if (!emit_check_range_no_ov(r_src, t4)) return false;
    // For each j = 0 .. filterSize-1: check [src[j] + i*2, src[j] + dstW*2)
    if (emit(IR_XOR_RR32, t4, t4) == UINT32_MAX) return false;
    uint32_t L_chk = out_pos;
    if (emit(IR_LEA_SIB, t1, r_src, 0ULL, (3u << 8) | (uint32_t)t4) == UINT32_MAX) return false;
    if (emit(IR_MOV_RM64, t1, t1, 0ULL) == UINT32_MAX) return false;
    if (emit(IR_LEA_SIB, t0, t1, 0ULL, (1u << 8) | (uint32_t)r_i) == UINT32_MAX) return false;
    if (emit(IR_LEA_SIB, t1, t1, 0ULL, (1u << 8) | (uint32_t)r_lim) == UINT32_MAX) return false;
    if (!emit_check_range_no_ov(t0, t1)) return false;
    if (emit(IR_ADD_RI64, t4, 0u, 1ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR32, t4, r_fsize) == UINT32_MAX) return false;
    if (emit(IR_JCC, CC_L, 0u, (uint64_t)L_chk) == UINT32_MAX) return false;

    // 8. Precompute invariant 8-lane y_dith = dither[(i + off + 0..7) & 7] << 12 ONCE! (t3 is free after Step 7!)
    if (emit(IR_MOVSXD_RR, r_i, r_i) == UINT32_MAX) return false;
    if (emit(IR_SUB_RI64, RSP, 0u, 16ULL) == UINT32_MAX) return false;
    if (off_bk == 0u) {
        if (emit(IR_MOVSXD_RR, t0, off_reg) == UINT32_MAX) return false;
    } else if (off_bk == 1u) {
        if (emit(IR_VMOVQ_RX, t0, off_reg) == UINT32_MAX) return false;
        if (emit(IR_MOVSXD_RR, t0, t0) == UINT32_MAX) return false;
    } else {
        if (emit(IR_MOVSXD_RM, t0, RBP, (uint64_t)(int64_t)off_disp) == UINT32_MAX) return false;
    }
    uint8_t r_dptr = dith_reg;
    if (dith_bk == 1u) {
        if (emit(IR_VMOVQ_RX, t3, dith_reg) == UINT32_MAX) return false;
        r_dptr = t3;
    } else if (dith_bk == 2u) {
        if (emit(IR_MOV_RM64, t3, RBP, (uint64_t)(int64_t)dith_disp) == UINT32_MAX) return false;
        r_dptr = t3;
    }
    if (emit(IR_ADD_RR32, t0, r_i) == UINT32_MAX) return false;
    for (uint32_t k = 0u; k < 8u; k++) {
        if (emit(IR_MOV_RR32, t1, t0) == UINT32_MAX) return false;
        if (k > 0u && emit(IR_ADD_RI32, t1, 0u, (uint64_t)k) == UINT32_MAX) return false;
        if (emit(IR_AND_RI32, t1, 0u, 7ULL) == UINT32_MAX) return false;
        if (emit(IR_LEA_SIB, t2, r_dptr, 0ULL, (uint32_t)t1) == UINT32_MAX) return false;
        if (emit(IR_MOVZX_RM8, t2, t2, 0ULL) == UINT32_MAX) return false;
        if (emit(IR_MOV_MR8, RSP, t2, (uint64_t)k) == UINT32_MAX) return false;
    }
    if (emit(IR_VPMOVZXBD_YM, y_dith, RSP, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VPSLLD_I, y_dith, y_dith, 12ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64, RSP, 0u, 16ULL) == UINT32_MAX) return false;

    // Precompute y_zero = 0, y_255 = 255, r_lim = dstW - 8
    if (emit(IR_VPXOR, y_zero, y_zero, 0ULL, (uint32_t)y_zero) == UINT32_MAX) return false;
    if (emit(IR_MOV_RI32, t0, 0u, 255ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVD_XR, y_255, t0) == UINT32_MAX) return false;
    if (emit(IR_VPBROADCASTD_YR, y_255, y_255, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_SUB_RI64, r_lim, 0u, 8ULL) == UINT32_MAX) return false;

    // 9. Hot 8-Wide Outer-Loop AVX2 Vertical Filter!
    uint32_t L_outer = out_pos;
    if (emit(IR_VMOVAPD_RR, y_val, y_dith, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_XOR_RR32, t4, t4) == UINT32_MAX) return false;
    uint32_t L_inner = out_pos;
    if (emit(IR_LEA_SIB, t0, r_src, 0ULL, (3u << 8) | (uint32_t)t4) == UINT32_MAX) return false;
    if (emit(IR_MOV_RM64, t0, t0, 0ULL) == UINT32_MAX) return false;
    if (emit(IR_VPMOVSXWD_YM, y_px, t0, 0ULL, 0x8000u | (1u << 8) | (uint32_t)r_i) == UINT32_MAX) return false;
    if (emit(IR_LEA_SIB, t1, r_flt, 0ULL, (1u << 8) | (uint32_t)t4) == UINT32_MAX) return false;
    if (emit(IR_MOVSX_RM16, t1, t1, 0ULL) == UINT32_MAX) return false;
    if (emit(IR_VMOVD_XR, y_flt, t1) == UINT32_MAX) return false;
    if (emit(IR_VPBROADCASTD_YR, y_flt, y_flt, 0ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VPMULLD, y_px, y_px, 0ULL, (uint32_t)y_flt) == UINT32_MAX) return false;
    if (emit(IR_VPADDD, y_val, y_val, 0ULL, (uint32_t)y_px) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64, t4, 0u, 1ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR32, t4, r_fsize) == UINT32_MAX) return false;
    if (emit(IR_JCC, CC_L, 0u, (uint64_t)L_inner) == UINT32_MAX) return false;

    if (emit(IR_VPSRAD_I, y_val, y_val, 19ULL, 0u) == UINT32_MAX) return false;
    if (emit(IR_VPMAXSD, y_val, y_val, 0ULL, (uint32_t)y_zero) == UINT32_MAX) return false;
    if (emit(IR_VPMINSD, y_val, y_val, 0ULL, (uint32_t)y_255) == UINT32_MAX) return false;
    if (emit(IR_VEXTRACTI128, y_px, y_val, 1ULL) == UINT32_MAX) return false;
    if (emit(IR_VPACKUSDW, y_val, y_val, 0ULL, (uint32_t)y_px | 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VPACKUSWB, y_val, y_val, 0ULL, (uint32_t)y_val | 0x100u) == UINT32_MAX) return false;
    if (emit(IR_VMOVQ_MX, r_dest, y_val, 0ULL, 0x8000u | (uint32_t)r_i) == UINT32_MAX) return false;
    if (emit(IR_ADD_RI64, r_i, 0u, 8ULL) == UINT32_MAX) return false;
    if (emit(IR_CMP_RR64, r_i, r_lim) == UINT32_MAX) return false;
    if (emit(IR_JCC, CC_LE, 0u, (uint64_t)L_outer) == UINT32_MAX) return false;

    if (emit_loop_vzeroupper) {
        if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
    }
    out_H = H;
    return true;
}

// ============================================================
// Post-RA O(1) PIC-Safe Switch Jump-Table Tree Collapser
//   Runs LAST (right before ir_lower_x86.cu) at -O2+ on functions of ANY size (up to 65000 IR ops)!
//   Collapses ParseIR balanced O(log K) `CMP_RI + JCC` (+ range `MOV/SUB/CMP/JBE`) dispatch trees
//   into in-place 4-5 op `IR_JTABLE_JMP` + appended `IR_JTABLE_TARGET[0..span-1]` (zero relocation)!
// ============================================================
static constexpr uint32_t MAX_JT_SPAN   = 1024u;
static constexpr uint32_t MAX_JT_TREES  = 15u;
static constexpr uint32_t MAX_JT_CANDS  = 1024u;

struct JtPlan {
    uint32_t tree_start;
    uint32_t tree_end;
    uint32_t def_tgt;
    uint32_t span;
    int64_t  min_v;
    uint8_t  r_key;
    uint8_t  r_idx;
    uint8_t  r_base;
    uint8_t  is_32bit;
    uint32_t targets[MAX_JT_SPAN];
};

// Overlaid onto SimdWorkerScratch::work (64 KB) during post-SIMD run_jt so k_ir_opt_simd uses 0 stack lmem!
struct JtWarpScratch {
    uint32_t cand_roots[MAX_JT_CANDS];
    int64_t  c_vals[MAX_JT_SPAN];
    uint32_t c_tgts[MAX_JT_SPAN];
    uint32_t wl[1024];
    uint32_t vis[1024];
    uint32_t cur_uniq[MAX_JT_SPAN + 1u];
    uint16_t seen_tmp_mask[MAX_JT_TREES];
    uint16_t ht_gen;
    // O(1) generation-tagged open-addressed hash tables (zero clearing cost per candidate!)
    uint16_t case_ht_idx[2048];
    uint16_t case_ht_gen[2048];
    uint16_t vis_ht_idx[2048];
    uint16_t vis_ht_gen[2048];
    uint16_t uniq_ht_idx[2048];
    uint16_t uniq_ht_gen[2048];
    // Transposed [slot][32] layout -> 100% 128B-coalesced across all 32 warp lanes!
    uint32_t dfs_pc[32][32];
    uint16_t dfs_kill[32][32];
    uint32_t vis_pc[64][32];
    uint16_t vis_kill[64][32];
};
static_assert(sizeof(JtWarpScratch) <= MAX_SIMD_IR_OPS * sizeof(IrOp), "JtWarpScratch must fit in sc.work");
static_assert(sizeof(JtPlan) * MAX_JT_TREES <= MAX_SIMD_IR_OPS * sizeof(IrOp), "JtPlan array must fit in sc.out_buf");

// Bit-parallel 16-GP liveness walk from start_pc (1 walk checks all candidate GP regs simultaneously!)
__device__ __noinline__ uint16_t live_gp_mask_at_target(
    const IrOp* ops, uint32_t n, uint32_t start_pc, uint16_t cand_mask, uint16_t ret_gp,
    uint32_t known_dead_pc, uint32_t known_dead_pc2, uint32_t max_steps, JtWarpScratch& jts, uint32_t lane, bool use_fast = true)
{
    if (cand_mask == 0u) return 0u;
    if (start_pc == known_dead_pc || start_pc == known_dead_pc2) return 0u;
    if (start_pc >= n) return cand_mask;

    uint32_t wl_sz = 0u, vis_sz = 0u, steps = 0u;
    uint16_t live = 0u;

    jts.dfs_pc[0][lane]   = start_pc; jts.dfs_kill[0][lane] = 0u; wl_sz = 1u;
    jts.vis_pc[0][lane]   = start_pc; jts.vis_kill[0][lane] = 0u; vis_sz = 1u;

    auto push_pc = [&](uint32_t pc, uint16_t killed) {
        uint16_t rem = (uint16_t)(cand_mask & ~killed & ~live);
        if (rem == 0u || pc == known_dead_pc || pc == known_dead_pc2) return;
        if (pc >= n) { live |= rem; return; }
        for (uint32_t v = 0u; v < vis_sz; v++) {
            if (jts.vis_pc[v][lane] == pc) {
                uint16_t vk = jts.vis_kill[v][lane];
                if ((vk & ~killed) == 0u) return;
                uint16_t merged_kill = (uint16_t)(vk & killed);
                jts.vis_kill[v][lane] = merged_kill;
                if (wl_sz >= 32u) { live |= rem; return; }
                jts.dfs_pc[wl_sz][lane] = pc;
                jts.dfs_kill[wl_sz][lane] = merged_kill;
                wl_sz++;
                return;
            }
        }
        if (vis_sz >= 64u || wl_sz >= 32u) { live |= rem; return; }
        jts.vis_pc[vis_sz][lane] = pc; jts.vis_kill[vis_sz][lane] = killed; vis_sz++;
        jts.dfs_pc[wl_sz][lane]  = pc; jts.dfs_kill[wl_sz][lane]  = killed; wl_sz++;
    };

    while (wl_sz > 0u && (cand_mask & ~live) != 0u) {
        --wl_sz;
        uint32_t pc     = jts.dfs_pc[wl_sz][lane];
        uint16_t killed = jts.dfs_kill[wl_sz][lane];
        while (true) {
            uint16_t rem = (uint16_t)(cand_mask & ~killed & ~live);
            if (rem == 0u || pc == known_dead_pc || pc == known_dead_pc2) break;
            if (pc >= n || ++steps > max_steps) { live |= rem; break; }
            const IrOp& o = ops[pc];
            if (o.op == IR_NOP) { pc++; continue; }
            if (o.op == IR_RET || o.op == IR_LEAVE) {
                live |= (uint16_t)(rem & ret_gp);
                break;
            }
            if (o.op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (use_fast) {
                    if (tgt == known_dead_pc || tgt == known_dead_pc2) break;
                    if (tgt >= n) { live |= rem; break; }
                    bool seen = false;
                    for (uint32_t v = 0u; v < vis_sz; v++) {
                        if (jts.vis_pc[v][lane] == tgt) {
                            uint16_t vk = jts.vis_kill[v][lane];
                            if ((vk & ~killed) == 0u) { seen = true; break; }
                            uint16_t merged_kill = (uint16_t)(vk & killed);
                            jts.vis_kill[v][lane] = merged_kill;
                            killed = merged_kill;
                            pc = tgt;
                            seen = true;
                            goto continue_jmp;
                        }
                    }
                    if (seen) break;
                    if (vis_sz >= 64u) { live |= rem; break; }
                    jts.vis_pc[vis_sz][lane] = tgt; jts.vis_kill[vis_sz][lane] = killed; vis_sz++;
                    pc = tgt;
                continue_jmp:
                    continue;
                }
                push_pc(tgt, killed);
                break;
            }
            if (o.op == IR_JCC) {
                push_pc((uint32_t)o.imm, killed);
                pc++;
                continue;
            }
            if (o.op == IR_UD2 || o.op == IR_JTABLE_JMP || o.op == IR_JTABLE_TARGET ||
                o.op == IR_INLINE_ASM || o.op == IR_ASM_BARRIER || o.op == IR_RAW_BYTES) {
                live |= rem;
                break;
            }
            SimdOpEff ef = use_fast ? simd_op_effects_lut(o) : simd_op_effects_ref(o);
            live |= (uint16_t)(rem & ef.gu);
            if (o.op == IR_CALL_R64 && o.r2 == 1u) {
                live |= (uint16_t)(cand_mask & ~killed & ~live);
                break;
            }
            killed |= ef.gd;
            pc++;
        }
    }
    return live;
}

__device__ __noinline__ bool try_parse_switch_tree_structure(
    const IrOp* ops, uint32_t n, uint32_t root,
    JtWarpScratch& jts, uint32_t plan_idx, JtPlan& plan, bool use_fast = true)
{
    if (root + 6u >= n) return false;
    uint8_t cmp_op = ops[root].op;
    if (cmp_op != IR_CMP_RI32 && cmp_op != IR_CMP_RI64) return false;
    uint8_t is_32bit = (cmp_op == IR_CMP_RI32) ? 1u : 0u;
    uint8_t r_key = ops[root].r1;
    if (r_key >= 16u || r_key == RSP || r_key == RBP) return false;
    bool is_unsigned = false;
    if (ops[root + 1u].op == IR_JCC && ops[root + 1u].r1 == CC_E &&
        ops[root + 2u].op == IR_JCC && (ops[root + 2u].r1 == CC_G || ops[root + 2u].r1 == CC_A)) {
        is_unsigned = (ops[root + 2u].r1 == CC_A);
    } else if (ops[root + 1u].op == IR_JCC && (ops[root + 1u].r1 == CC_L || ops[root + 1u].r1 == CC_B) &&
               ops[root + 2u].op == cmp_op && ops[root + 2u].r1 == r_key &&
               ops[root + 3u].op == IR_JCC &&
               ops[root + 3u].r1 == (ops[root + 1u].r1 == CC_B ? CC_BE : CC_LE)) {
        is_unsigned = (ops[root + 1u].r1 == CC_B);
    } else {
        return false;
    }
    uint8_t split_cc = is_unsigned ? CC_A  : CC_G;
    uint8_t lt_cc    = is_unsigned ? CC_B  : CC_L;
    uint8_t le_cc    = is_unsigned ? CC_BE : CC_LE;

    uint8_t mov_op = is_32bit ? IR_MOV_RR32 : IR_MOV_RR64;
    uint8_t sub_op = is_32bit ? IR_SUB_RI32 : IR_SUB_RI64;

    int64_t*  c_vals = jts.c_vals;
    uint32_t* c_tgts = jts.c_tgts;
    uint32_t* wl     = jts.wl;
    uint32_t* vis    = jts.vis;
    uint32_t n_cases = 0u;
    uint32_t def_tgt = UINT32_MAX;
    uint32_t tree_end = root;
    uint32_t covered_ops = 0u;
    uint16_t seen_tmp_mask = 0u;

    uint32_t wl_sz = 0u, vis_sz = 0u;
    wl[wl_sz++] = root;
    vis[vis_sz++] = root;

    uint16_t cur_gen = 0u;
    if (use_fast) {
        cur_gen = ++jts.ht_gen;
        if (cur_gen == 0u) {
            for (uint32_t i = 0u; i < 2048u; i++) { jts.case_ht_gen[i] = 0u; jts.vis_ht_gen[i] = 0u; }
            cur_gen = jts.ht_gen = 1u;
        }
        uint32_t rh = (root * 2654435761u) >> 21;
        jts.vis_ht_gen[rh] = cur_gen;
        jts.vis_ht_idx[rh] = 0u;
    }

    auto push_blk = [&](uint32_t pc) -> bool {
        if (pc <= root || pc >= n || pc > root + 8192u) return false;
        if (use_fast) {
            uint32_t h = (pc * 2654435761u) >> 21;
            while (jts.vis_ht_gen[h] == cur_gen) {
                if (vis[jts.vis_ht_idx[h]] == pc) return true;
                h = (h + 1u) & 2047u;
            }
            if (vis_sz >= 1024u || wl_sz >= 1024u) return false;
            jts.vis_ht_gen[h] = cur_gen;
            jts.vis_ht_idx[h] = (uint16_t)vis_sz;
            vis[vis_sz++] = pc;
            wl[wl_sz++] = pc;
            return true;
        }
        for (uint32_t i = 0u; i < vis_sz; i++) if (vis[i] == pc) return true;
        if (vis_sz >= 1024u || wl_sz >= 1024u) return false;
        vis[vis_sz++] = pc;
        wl[wl_sz++] = pc;
        return true;
    };
    auto add_case = [&](int64_t v, uint32_t tgt) -> bool {
        if (tgt >= n || n_cases >= MAX_JT_SPAN) return false;
        if (use_fast) {
            uint32_t h = (uint32_t)(((uint64_t)v * 0x9E3779B97F4A7C15ULL) >> 53) & 2047u;
            while (jts.case_ht_gen[h] == cur_gen) {
                if (c_vals[jts.case_ht_idx[h]] == v) return false;
                h = (h + 1u) & 2047u;
            }
            jts.case_ht_gen[h] = cur_gen;
            jts.case_ht_idx[h] = (uint16_t)n_cases;
            c_vals[n_cases] = v;
            c_tgts[n_cases] = tgt;
            n_cases++;
            return true;
        }
        for (uint32_t i = 0u; i < n_cases; i++) {
            if (c_vals[i] == v) return false;
        }
        c_vals[n_cases] = v;
        c_tgts[n_cases] = tgt;
        n_cases++;
        return true;
    };
    auto decode_imm = [&](uint64_t imm) -> int64_t {
        if (is_32bit) {
            return is_unsigned ? (int64_t)(uint32_t)imm : (int64_t)(int32_t)(uint32_t)imm;
        }
        return (int64_t)(int32_t)(int64_t)imm;
    };

    while (wl_sz > 0u) {
        uint32_t cur = wl[--wl_sz];
        while (true) {
            if (cur >= n || cur > root + 8192u) return false;
            if (cur + 2u < n &&
                ops[cur].op == cmp_op && ops[cur].r1 == r_key &&
                ops[cur + 1u].op == IR_JCC && ops[cur + 1u].r1 == CC_E &&
                ops[cur + 2u].op == IR_JCC && ops[cur + 2u].r1 == split_cc) {
                if (!add_case(decode_imm(ops[cur].imm), (uint32_t)ops[cur + 1u].imm)) return false;
                uint32_t rp = (uint32_t)ops[cur + 2u].imm;
                if (rp <= cur + 2u || !push_blk(rp)) return false;
                if (cur + 2u > tree_end) tree_end = cur + 2u;
                covered_ops += 3u;
                cur += 3u;
                continue;
            }
            if (cur + 3u < n &&
                ops[cur].op == cmp_op && ops[cur].r1 == r_key &&
                ops[cur + 1u].op == IR_JCC && ops[cur + 1u].r1 == lt_cc &&
                ops[cur + 2u].op == cmp_op && ops[cur + 2u].r1 == r_key &&
                ops[cur + 3u].op == IR_JCC && ops[cur + 3u].r1 == le_cc) {
                int64_t lo = decode_imm(ops[cur].imm);
                int64_t hi = decode_imm(ops[cur + 2u].imm);
                if (is_unsigned) {
                    if ((uint64_t)hi < (uint64_t)lo || (uint64_t)hi - (uint64_t)lo > 128ULL) return false;
                } else {
                    if (hi < lo || (uint64_t)(hi - lo) > 128ULL) return false;
                }
                uint32_t lp  = (uint32_t)ops[cur + 1u].imm;
                uint32_t tgt = (uint32_t)ops[cur + 3u].imm;
                if (lp <= cur + 3u || !push_blk(lp)) return false;
                uint64_t cnt = (uint64_t)hi - (uint64_t)lo;
                for (uint64_t d = 0ULL; d <= cnt; d++) {
                    if (!add_case(lo + (int64_t)d, tgt)) return false;
                }
                if (cur + 3u > tree_end) tree_end = cur + 3u;
                covered_ops += 4u;
                cur += 4u;
                continue;
            }
            if (cur + 3u < n &&
                (ops[cur].op == mov_op || ops[cur].op == IR_MOV_RR64) &&
                ops[cur].r2 == r_key && ops[cur].r1 < 16u && ops[cur].r1 != r_key &&
                ops[cur + 1u].op == sub_op && ops[cur + 1u].r1 == ops[cur].r1 &&
                ops[cur + 2u].op == cmp_op && ops[cur + 2u].r1 == ops[cur].r1 &&
                ops[cur + 3u].op == IR_JCC && ops[cur + 3u].r1 == CC_BE) {
                int64_t lo = decode_imm(ops[cur + 1u].imm);
                uint64_t len = (uint32_t)ops[cur + 2u].imm;
                if (len > 128ULL) return false;
                uint32_t tgt = (uint32_t)ops[cur + 3u].imm;
                for (uint64_t d = 0ULL; d <= len; d++) {
                    if (!add_case(lo + (int64_t)d, tgt)) return false;
                }
                seen_tmp_mask |= (uint16_t)(1u << ops[cur].r1);
                if (cur + 3u > tree_end) tree_end = cur + 3u;
                covered_ops += 4u;
                cur += 4u;
                if (cur < n && (ops[cur].flags & 1u) != 0u) {
                    if (def_tgt == UINT32_MAX) def_tgt = cur;
                    else if (def_tgt != cur) return false;
                    break;
                }
                continue;
            }
            if (cur + 1u < n &&
                ops[cur].op == cmp_op && ops[cur].r1 == r_key &&
                ops[cur + 1u].op == IR_JCC && ops[cur + 1u].r1 == CC_E) {
                if (!add_case(decode_imm(ops[cur].imm), (uint32_t)ops[cur + 1u].imm)) return false;
                if (cur + 1u > tree_end) tree_end = cur + 1u;
                covered_ops += 2u;
                cur += 2u;
                if (cur < n && (ops[cur].flags & 1u) != 0u) {
                    if (def_tgt == UINT32_MAX) def_tgt = cur;
                    else if (def_tgt != cur) return false;
                    break;
                }
                continue;
            }
            if (ops[cur].op == IR_JMP) {
                uint32_t dt = (uint32_t)ops[cur].imm;
                if (dt >= n) return false;
                if (def_tgt == UINT32_MAX) def_tgt = dt;
                else if (def_tgt != dt) return false;
                if (cur > tree_end) tree_end = cur;
                covered_ops += 1u;
                break;
            }
            return false;
        }
    }

    uint32_t tree_len = tree_end - root + 1u;
    if (tree_len < 6u || covered_ops != tree_len) return false;
    if (def_tgt == UINT32_MAX || def_tgt >= n) return false;
    if (def_tgt >= root && def_tgt <= tree_end) return false;
    if (n_cases < 5u) return false;

    int64_t min_v = c_vals[0], max_v = c_vals[0];
    for (uint32_t i = 0u; i < n_cases; i++) {
        if (c_tgts[i] >= root && c_tgts[i] <= tree_end) return false;
        if (is_unsigned) {
            if ((uint64_t)c_vals[i] < (uint64_t)min_v) min_v = c_vals[i];
            if ((uint64_t)c_vals[i] > (uint64_t)max_v) max_v = c_vals[i];
        } else {
            if (c_vals[i] < min_v) min_v = c_vals[i];
            if (c_vals[i] > max_v) max_v = c_vals[i];
        }
    }
    uint64_t span_u = (uint64_t)max_v - (uint64_t)min_v + 1ULL;
    if (span_u < 5ULL || span_u > (uint64_t)MAX_JT_SPAN) return false;
    if (span_u > 64ULL && (uint64_t)n_cases * 20ULL < span_u) return false;
    if (min_v < INT32_MIN || min_v > INT32_MAX) return false;

    jts.seen_tmp_mask[plan_idx] = seen_tmp_mask;

    plan.tree_start = root;
    plan.tree_end   = tree_end;
    plan.def_tgt    = def_tgt;
    plan.span       = (uint32_t)span_u;
    plan.min_v      = min_v;
    plan.r_key      = r_key;
    plan.r_idx      = NO_REG;
    plan.r_base     = NO_REG;
    plan.is_32bit   = is_32bit;
    for (uint32_t s = 0u; s < plan.span; s++) plan.targets[s] = def_tgt;
    for (uint32_t i = 0u; i < n_cases; i++) {
        uint32_t off = (uint32_t)((uint64_t)c_vals[i] - (uint64_t)min_v);
        plan.targets[off] = c_tgts[i];
    }
    return true;
}

// ============================================================
// Main GPU Auto-Vectorizer & Post-RA Jump-Table Kernel (32-lane warp cooperative)
// ============================================================
__global__ void k_ir_opt_simd(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_ctrl,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    SimdWorkerScratch* __restrict__ d_wscr,
    uint32_t fast_o3,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    uint32_t lane  = threadIdx.x & 31u;
    uint32_t g_wid = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    SimdWorkerScratch& sc = d_wscr[g_wid];
    const bool use_fast = (fast_o3 != 0u);

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_ctrl, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        bool do_simd   = env_wants_simd(cfl);
        bool do_jtable = env_wants_jtable(cfl);
        if (!do_simd && !do_jtable) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 12u) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        // 32-lane warp pre-filter: check hazards, legacy SSE FP vs GP-to-XMM spills, backward branches,
        // constant-branch fold candidates, FP peephole candidates, NOPs, and switch-split roots in ONE coalesced scan!
        uint32_t my_flags = 0u;
        // bit0=haz, bit1=back, bit2=sse, bit3=gp_xmm, bit4=sw_root, bit5=nop, bit6=cand_back_exact, bit7=const_br, bit8=fp_peep, bit9=any_back_jmp_or_ne
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp oi = ops[i];
            uint8_t op = oi.op;
            if (op == IR_NOP) {
                my_flags |= (1u << 5);
            } else if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                (op == IR_LEA && oi.r2 == 255u) || (op == IR_CALL_R64 && oi.r2 == 1u) ||
                op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET) {
                my_flags |= (1u << 0);
            } else if (op == IR_JMP) {
                uint32_t tgt = (uint32_t)oi.imm;
                if (tgt < i) {
                    my_flags |= (1u << 1) | (1u << 9);
                    uint32_t span = i - tgt;
                    if (span >= 6u && span <= 480u) my_flags |= (1u << 6);
                }
            } else if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)oi.imm;
                if (tgt < i) {
                    my_flags |= (1u << 1);
                    if (oi.r1 == CC_NE) {
                        my_flags |= (1u << 9);
                        uint32_t span = i - tgt;
                        if (span >= 10u && span <= 96u) my_flags |= (1u << 6);
                    }
                }
            } else if (op == IR_MOVQ_XR || op == IR_MOVQ_RX || op == IR_MOVD_XR || op == IR_MOVD_RX) {
                my_flags |= (1u << 3);
            } else if (op >= IR_MOVSD_RR && op <= IR_CVTTSS2SI64) {
                my_flags |= (1u << 2);
                if (op == IR_MOVSD_XM || op == IR_MOVSD_RR || op == IR_ADDSD || op == IR_MULSD) {
                    my_flags |= (1u << 8);
                }
            }
            if ((op == IR_CMP_RI32 || op == IR_CMP_RI64) && i + 2u < n &&
                ops[i + 1u].op == IR_JCC && ops[i + 1u].r1 == CC_E &&
                ops[i + 2u].op == IR_JCC && (ops[i + 2u].r1 == CC_G || ops[i + 2u].r1 == CC_A)) {
                my_flags |= (1u << 4);
            }
            if (use_fast && i + 2u < n &&
                (op == IR_MOV_RI32 || op == IR_MOV_RI64 ||
                 ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && oi.r1 == oi.r2))) {
                const IrOp o1 = ops[i + 1u];
                const IrOp o2 = ops[i + 2u];
                if ((o1.flags & 1u) == 0u && (o2.flags & 1u) == 0u &&
                    o2.op == IR_JCC && (o2.r1 == CC_E || o2.r1 == CC_NE) &&
                    (((o1.op == IR_TEST_RR32 || o1.op == IR_TEST_RR64) && o1.r1 == oi.r1 && o1.r2 == oi.r1) ||
                     ((o1.op == IR_CMP_RI32  || o1.op == IR_CMP_RI64)  && o1.r1 == oi.r1))) {
                    my_flags |= (1u << 7);
                }
            }
        }
        for (int off = 16; off > 0; off >>= 1) my_flags |= __shfl_xor_sync(0xFFFFFFFFu, my_flags, off);
        if ((my_flags & (1u << 0)) != 0u) continue;
        bool has_back            = (my_flags & (1u << 1)) != 0u;
        bool func_has_legacy_sse = (my_flags & (1u << 2)) != 0u;
        bool func_has_gp_xmm     = (my_flags & (1u << 3)) != 0u;
        bool has_sw              = (my_flags & (1u << 4)) != 0u;
        bool has_nop_init        = (my_flags & (1u << 5)) != 0u;
        bool has_cand_back       = (my_flags & (1u << 6)) != 0u || (has_nop_init && (my_flags & (1u << 9)) != 0u);
        bool has_const_br        = (my_flags & (1u << 7)) != 0u;
        bool has_fp_peep         = (my_flags & (1u << 8)) != 0u;

        bool run_simd = do_simd && has_back && n <= MAX_SIMD_IR_OPS &&
                        (!use_fast || has_cand_back || has_const_br || has_fp_peep);
        bool run_jt   = do_jtable && has_sw && n >= 16u && n <= 60000u;
        if (!run_simd && !run_jt) continue;

        // Compute exact function return register mask from C return type
        uint16_t ret_gp  = (uint16_t)((1u << RAX) | (1u << RDX));
        uint16_t ret_xmm = (uint16_t)((1u << XMM0) | (1u << XMM1));
        if (fj.sym_id < env.num_syms) {
            uint32_t ftid = env.syms[fj.sym_id].type_id;
            if (ftid < env.num_types && env.types[ftid].kind == TY_FUNC) {
                uint32_t rtid = env.types[ftid].base;
                if (rtid < env.num_types) {
                    uint8_t rk = env.types[rtid].kind;
                    if (rk == TY_VOID) {
                        ret_gp = 0u; ret_xmm = 0u;
                    } else if (rk == TY_F32 || rk == TY_F64 || rk == TY_F80) {
                        ret_gp = 0u; ret_xmm = (uint16_t)(1u << XMM0);
                    } else if (rk <= TY_U64 || rk == TY_PTR || rk == TY_ENUM || rk == TY_NULLPTR) {
                        ret_gp = (uint16_t)(1u << RAX); ret_xmm = 0u;
                    }
                }
            }
        }

        uint32_t cur_off = fm.ir_off;
        uint32_t cur_n   = n;

        if (run_simd) {
        // Copy function into per-warp global scratch (32-lane coalesced!)
        for (uint32_t i = lane; i < n; i += 32u) sc.work[i] = ops[i];
        __syncwarp();

        uint32_t any_modified = 0u;

        // Compact IR_NOPs left by ir_opt_regalloc so loop header/step matchers see dense IR!
        if (has_nop_init) {
            if (use_fast) {
                uint32_t out_p = 0u;
                uint32_t exc_mask = (1u << lane) - 1u;
                for (uint32_t base = 0u; base < cur_n; base += 32u) {
                    uint32_t i = base + lane;
                    IrOp lo{};
                    bool live = false;
                    if (i < cur_n) {
                        lo = sc.work[i];
                        live = (lo.op != IR_NOP);
                    }
                    uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                    uint32_t pos = out_p + (uint32_t)__popc(m & exc_mask);
                    if (i < cur_n) {
                        sc.old_to_new[i] = (uint16_t)pos;
                        if (live) sc.out_buf[pos] = lo;
                    }
                    out_p += (uint32_t)__popc(m);
                }
                if (lane == 0u) sc.old_to_new[cur_n] = (uint16_t)out_p;
                __syncwarp();
                if (out_p >= 4u && out_p < cur_n) {
                    for (uint32_t k = lane; k < out_p; k += 32u) {
                        IrOp o = sc.out_buf[k];
                        if (o.op == IR_JMP || o.op == IR_JCC) {
                            uint32_t ot = (uint32_t)o.imm;
                            uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                            if (nt >= out_p) nt = out_p - 1u;
                            o.imm = (uint64_t)nt;
                        }
                        sc.work[k] = o;
                    }
                    __syncwarp();
                    cur_n = out_p;
                    refresh_branch_targets(sc.work, cur_n, lane);
                    // Re-check exact 3-op constant-branch pattern in 32-lane parallel after NOP compaction!
                    if (!has_const_br) {
                        uint32_t my_cb = 0u;
                        for (uint32_t i = lane; i + 2u < cur_n; i += 32u) {
                            const IrOp o0 = sc.work[i];
                            uint8_t op0 = o0.op;
                            if (op0 == IR_MOV_RI32 || op0 == IR_MOV_RI64 ||
                                ((op0 == IR_XOR_RR32 || op0 == IR_XOR_RR64) && o0.r1 == o0.r2)) {
                                const IrOp o1 = sc.work[i + 1u];
                                const IrOp o2 = sc.work[i + 2u];
                                if ((o1.flags & 1u) == 0u && (o2.flags & 1u) == 0u &&
                                    o2.op == IR_JCC && (o2.r1 == CC_E || o2.r1 == CC_NE) &&
                                    (((o1.op == IR_TEST_RR32 || o1.op == IR_TEST_RR64) && o1.r1 == o0.r1 && o1.r2 == o0.r1) ||
                                     ((o1.op == IR_CMP_RI32  || o1.op == IR_CMP_RI64)  && o1.r1 == o0.r1))) {
                                    my_cb = 1u; break;
                                }
                            }
                        }
                        has_const_br = (__any_sync(0xFFFFFFFFu, my_cb != 0u) != 0);
                    }
                }
            } else {
                uint32_t comp_n = cur_n;
                if (lane == 0u) {
                    uint32_t w = 0u;
                    for (uint32_t i = 0u; i < cur_n; i++) {
                        sc.old_to_new[i] = (uint16_t)w;
                        if (sc.work[i].op != IR_NOP) w++;
                    }
                    sc.old_to_new[cur_n] = (uint16_t)w;
                    if (w >= 4u && w < cur_n) {
                        uint32_t wp = 0u;
                        for (uint32_t i = 0u; i < cur_n; i++) {
                            if (sc.work[i].op != IR_NOP) {
                                IrOp o = sc.work[i];
                                if (o.op == IR_JMP || o.op == IR_JCC) {
                                    uint32_t ot = (uint32_t)o.imm;
                                    uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (w - 1u);
                                    if (nt >= w) nt = w - 1u;
                                    o.imm = (uint64_t)nt;
                                }
                                sc.work[wp++] = o;
                            }
                        }
                        comp_n = wp;
                    }
                }
                comp_n = __shfl_sync(0xFFFFFFFFu, comp_n, 0);
                if (comp_n < cur_n) {
                    cur_n = comp_n;
                    refresh_branch_targets(sc.work, cur_n, lane);
                }
            }
        }

        // Fold dead constant branches inside loops (e.g. FFmpeg swscale input_pixel compile-time flags)
        if (!use_fast || has_const_br) {
            bool did_fold_b = false;
            if (use_fast) {
                did_fold_b = fold_const_branches_for_simd_warp(sc.work, cur_n, lane, sc);
            } else {
                uint32_t did_fold = 0u;
                uint32_t fold_n = cur_n;
                if (lane == 0u) {
                    if (fold_const_branches_for_simd(sc.work, fold_n, sc)) did_fold = 1u;
                }
                did_fold = __shfl_sync(0xFFFFFFFFu, did_fold, 0);
                fold_n   = __shfl_sync(0xFFFFFFFFu, fold_n, 0);
                if (did_fold) { cur_n = fold_n; did_fold_b = true; }
            }
            if (did_fold_b) {
                refresh_branch_targets(sc.work, cur_n, lane);
                any_modified = 1u;
                has_cand_back = true;
            }
        }

        // Up to MAX_VEC_LOOPS vectorization iterations per function
        uint32_t need_deferred_vzu = 0u;
        uint32_t min_cand_B = 6u;
        for (uint32_t viter = 0u; viter < MAX_VEC_LOOPS && (!use_fast || has_cand_back); viter++) {
            uint32_t did_vec = 0u;
            uint32_t used_ymm_no_vzu = 0u;
            uint32_t new_n = cur_n;

            // Fast 32-lane coalesced collection of candidate backward-branch PCs (avoids 12K-op lane-0 scan!)
            uint32_t n_bcands = 0u;
            uint32_t bcand_ovf = 0u;
            if (use_fast) {
                if (min_cand_B + 1u >= cur_n) break;
                uint32_t exc_mask = (1u << lane) - 1u;
                for (uint32_t base = min_cand_B; base < cur_n; base += 32u) {
                    uint32_t bi = base + lane;
                    bool is_bc = false;
                    if (bi + 1u < cur_n) {
                        const IrOp o = sc.work[bi];
                        if (o.op == IR_JMP) {
                            uint32_t h = (uint32_t)o.imm;
                            if (h < bi && (bi - h) >= 6u && (bi - h) <= 480u) is_bc = true;
                        } else if (o.op == IR_JCC && o.r1 == CC_NE) {
                            uint32_t h = (uint32_t)o.imm;
                            if (h < bi && (bi - h) >= 10u && (bi - h) <= 96u) is_bc = true;
                        }
                    }
                    uint32_t m = __ballot_sync(0xFFFFFFFFu, is_bc);
                    if (m != 0u) {
                        uint32_t add = (uint32_t)__popc(m);
                        if (n_bcands + add <= MAX_SIMD_BBS) {
                            if (is_bc) {
                                sc.bb_start[n_bcands + (uint32_t)__popc(m & exc_mask)] = (uint16_t)bi;
                            }
                            n_bcands += add;
                        } else {
                            bcand_ovf = 1u;
                        }
                    }
                }
                __syncwarp();
                if (n_bcands == 0u && bcand_ovf == 0u) break;
                // Copy collected candidate PCs to end of sc.old_to_new (sc.bb_start may be overwritten by compute_bb_liveness!)
                if (bcand_ovf == 0u) {
                    for (uint32_t k = lane; k < n_bcands; k += 32u) {
                        sc.old_to_new[MAX_SIMD_IR_OPS - n_bcands + k] = sc.bb_start[k];
                    }
                    __syncwarp();
                }
            }

            uint32_t num_bbs = 0u;
            bool liv_ready = false;
            bool liv_ok    = true;
            uint32_t sp_mode = 0u, sp_prefix = 0u, sp_vec_end = 0u, sp_tail_src = 0u;
            uint32_t sp_old_B = 0u, sp_mid_lo = 0u, sp_flags = 0u, sp_u16_exit_patch = UINT32_MAX;
            uint32_t resume_i = (use_fast && bcand_ovf == 0u) ? 0u : 6u;

            while (true) {
                uint32_t need_liv = 0u;
                if (lane == 0u) {
                    const bool use_clist = use_fast && (bcand_ovf == 0u);
                    const uint32_t clist_off = MAX_SIMD_IR_OPS - n_bcands;
                    const uint32_t loop_lim = use_clist ? n_bcands : cur_n;
                    for (uint32_t iter_i = resume_i; iter_i < loop_lim; iter_i++) {
                        uint32_t B = use_clist ? (uint32_t)sc.old_to_new[clist_off + iter_i] : iter_i;
                        // Check backward JCC CC_NE u16 saturating subtract loop (e.g. zlib slide_hash)
                        if (sc.work[B].op == IR_JCC && sc.work[B].r1 == CC_NE && (uint32_t)sc.work[B].imm < B) {
                            uint32_t H = (uint32_t)sc.work[B].imm;
                            if (B - H >= 10u && B - H <= 96u && B + 1u < cur_n) {
                                if (use_fast) {
                                    uint32_t p0 = H;
                                    while (p0 < B && sc.work[p0].op == IR_NOP) p0++;
                                    if (p0 >= B) continue;
                                    const IrOp& o0 = sc.work[p0];
                                    bool u16_hdr = (o0.op == IR_LEA && (int64_t)o0.imm == -2) ||
                                                   (o0.op == IR_ADD_RI64 && (int64_t)o0.imm == -2) ||
                                                   (o0.op == IR_SUB_RI64 && (int64_t)o0.imm == 2);
                                    if (!u16_hdr) continue;
                                }
                                if (!liv_ready) {
                                    if (use_fast) { need_liv = 1u; resume_i = iter_i; break; }
                                    liv_ok    = compute_bb_liveness(sc.work, cur_n, env, ret_gp, ret_xmm, sc, num_bbs, false);
                                    liv_ready = true;
                                }
                                if (!liv_ok) break;
                                uint16_t exit_bb = sc.bb_of[B + 1u];
                                uint16_t exit_lg = sc.bb_in_gp[exit_bb];
                                uint16_t exit_lx = sc.bb_in_xmm[exit_bb];

                                bool fit = (H < MAX_SIMD_IR_OPS);
                                uint32_t out_p = 0u;
                                if (fit) {
                                    if (!use_fast) {
                                        for (uint32_t i = 0u; i < H; i++) {
                                            sc.old_to_new[i] = (uint16_t)out_p;
                                            sc.out_buf[out_p++] = sc.work[i];
                                        }
                                    } else {
                                        out_p = H;
                                    }
                                }
                                uint32_t vec_prehdr_pos = out_p;
                                uint32_t n_tail_p = 0u;
                                uint32_t exit_patch_pos = UINT32_MAX;
                                uint32_t max_emit = MAX_SIMD_IR_OPS - (cur_n - H) - 12u;
                                bool emit_vzu_u16 = func_has_legacy_sse;
                                bool emitted_u16 = fit && try_vectorize_u16_sat_sub(
                                    sc.work, cur_n, B, fm.used_callee_mask, exit_lg, exit_lx,
                                    emit_vzu_u16, sc, out_p, max_emit,
                                    sc.tail_patches, n_tail_p, exit_patch_pos);
                                if (emitted_u16) {
                                    if (!emit_vzu_u16) used_ymm_no_vzu = 1u;
                                    uint32_t tail_new_pos = out_p;
                                    for (uint32_t p = 0u; p < n_tail_p; p++) {
                                        sc.out_buf[sc.tail_patches[p]].imm = (uint64_t)tail_new_pos;
                                    }
                                    if (use_fast) {
                                        sp_mode = 2u; sp_prefix = H; sp_vec_end = tail_new_pos;
                                        sp_tail_src = H; sp_old_B = B; sp_mid_lo = H;
                                        sp_flags = 0u; sp_u16_exit_patch = exit_patch_pos;
                                        new_n = tail_new_pos + (cur_n - H);
                                        did_vec = 1u;
                                        break;
                                    }
                                    sc.old_to_new[H] = (uint16_t)vec_prehdr_pos;
                                    uint32_t tail_back_new = UINT32_MAX;
                                    for (uint32_t i = H; i < cur_n; i++) {
                                        if (i != H) sc.old_to_new[i] = (uint16_t)out_p;
                                        if (i == B) tail_back_new = out_p;
                                        sc.out_buf[out_p++] = sc.work[i];
                                    }
                                    sc.old_to_new[cur_n] = (uint16_t)out_p;
                                    if (exit_patch_pos != UINT32_MAX) {
                                        sc.out_buf[exit_patch_pos].imm = (uint64_t)sc.old_to_new[B + 1u];
                                    }
                                    auto remap_range = [&](uint32_t s, uint32_t e) {
                                        for (uint32_t i = s; i < e; i++) {
                                            uint8_t op = sc.out_buf[i].op;
                                            if (op == IR_JMP || op == IR_JCC) {
                                                if (i == tail_back_new) {
                                                    sc.out_buf[i].imm = (uint64_t)tail_new_pos;
                                                } else {
                                                    uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                                                    uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                                    if (nt >= out_p) nt = out_p - 1u;
                                                    sc.out_buf[i].imm = (uint64_t)nt;
                                                }
                                            }
                                        }
                                    };
                                    remap_range(0u, vec_prehdr_pos);
                                    remap_range(tail_new_pos, out_p);
                                    new_n   = out_p;
                                    did_vec = 1u;
                                    break;
                                }
                            }
                            continue;
                        }

                        if (sc.work[B].op != IR_JMP || (uint32_t)sc.work[B].imm >= B) continue;

                        // Check ChaCha20 4-lane 128-bit XMM loop (handles GP & XMM-spilled counter + state!)
                        {
                            uint32_t H_ch = (uint32_t)sc.work[B].imm;
                            if (B - H_ch >= 80u && B - H_ch <= 480u && B + 1u < cur_n) {
                                bool ch_ok = true;
                                if (use_fast) {
                                    ch_ok = false;
                                    for (uint32_t k = H_ch; k < B && k <= H_ch + 4u; k++) {
                                        if (sc.work[k].op == IR_JCC) {
                                            if ((uint32_t)sc.work[k].imm == B + 1u && k > H_ch &&
                                                (sc.work[k].r1 == CC_GE || sc.work[k].r1 == CC_AE)) {
                                                const IrOp& co = sc.work[k - 1u];
                                                if (co.op == IR_CMP_RI32 || co.op == IR_CMP_RI64) {
                                                    int64_t bi = (int64_t)(int32_t)(int64_t)co.imm;
                                                    if (bi >= 1LL && bi <= 100LL) {
                                                        // ChaCha20 8-QR body MUST contain at least one 32-bit rotate!
                                                        for (uint32_t rk = k + 1u; rk < B; rk++) {
                                                            uint8_t rop = sc.work[rk].op;
                                                            if (rop == IR_ROL_I32 || rop == IR_ROR_I32) { ch_ok = true; break; }
                                                        }
                                                    }
                                                }
                                            }
                                            break;
                                        }
                                        if (op_forbidden_in_vec_body(sc.work[k])) break;
                                    }
                                }
                                if (ch_ok) {
                                    if (!liv_ready) {
                                        if (use_fast) { need_liv = 1u; resume_i = iter_i; break; }
                                        liv_ok    = compute_bb_liveness(sc.work, cur_n, env, ret_gp, ret_xmm, sc, num_bbs, false);
                                        liv_ready = true;
                                    }
                                    if (!liv_ok) break;
                                    uint16_t exit_bb = sc.bb_of[B + 1u];
                                    uint16_t exit_lg = sc.bb_in_gp[exit_bb];
                                    uint16_t exit_lx = sc.bb_in_xmm[exit_bb];
                                    uint32_t out_p = 0u;
                                    bool fit_ch = (H_ch < MAX_SIMD_IR_OPS);
                                    if (fit_ch) {
                                        if (!use_fast) {
                                            for (uint32_t i = 0u; i < H_ch; i++) {
                                                sc.old_to_new[i] = (uint16_t)out_p;
                                                sc.out_buf[out_p++] = sc.work[i];
                                            }
                                        } else {
                                            out_p = H_ch;
                                        }
                                    }
                                    uint32_t ch_entry = out_p;
                                    uint32_t ch_H = 0u, ch_exit_patch = UINT32_MAX;
                                    uint32_t max_emit_ch = MAX_SIMD_IR_OPS - (cur_n - (B + 1u)) - 12u;
                                    if (fit_ch && try_vectorize_chacha20(
                                            sc.work, cur_n, B, fm.used_callee_mask, exit_lg, exit_lx,
                                            sc, out_p, max_emit_ch, ch_H, ch_exit_patch)) {
                                        uint32_t after_new = out_p;
                                        if (ch_exit_patch != UINT32_MAX) sc.out_buf[ch_exit_patch].imm = (uint64_t)after_new;
                                        if (use_fast) {
                                            sp_mode = 1u; sp_prefix = H_ch; sp_vec_end = after_new;
                                            sp_tail_src = B + 1u; sp_old_B = B; sp_mid_lo = ch_H;
                                            sp_flags = 0u; sp_u16_exit_patch = UINT32_MAX;
                                            new_n = after_new + (cur_n - (B + 1u));
                                            did_vec = 1u;
                                            break;
                                        }
                                        for (uint32_t i = ch_H; i <= B; i++) sc.old_to_new[i] = (uint16_t)ch_entry;
                                        for (uint32_t i = B + 1u; i < cur_n; i++) {
                                            sc.old_to_new[i] = (uint16_t)out_p;
                                            sc.out_buf[out_p++] = sc.work[i];
                                        }
                                        sc.old_to_new[cur_n] = (uint16_t)out_p;
                                        auto remap_ch = [&](uint32_t s, uint32_t e) {
                                            for (uint32_t i = s; i < e; i++) {
                                                uint8_t op = sc.out_buf[i].op;
                                                if (op == IR_JMP || op == IR_JCC) {
                                                    uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                                                    uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                                    if (nt >= out_p) nt = out_p - 1u;
                                                    sc.out_buf[i].imm = (uint64_t)nt;
                                                }
                                            }
                                        };
                                        remap_ch(0u, ch_entry);
                                        remap_ch(after_new, out_p);
                                        new_n   = out_p;
                                        did_vec = 1u;
                                        break;
                                    }
                                }
                            }
                        }

                        LoopDesc& ld = sc.cur_ld;
                        bool matched_1x = match_1x_counted_loop(sc.work, cur_n, B, ld);
                        if (!matched_1x) {
                            // Try Stride-8 64B byte-XOR loop (`mbedtls_chacha20_update`) and 8-wide outer loop (`yuv2planeX_8_c`)!
                            uint32_t H_sp = (uint32_t)sc.work[B].imm;
                            if (B - H_sp >= 32u && B - H_sp <= 260u && B + 1u < cur_n) {
                                bool s8_cand = true, yuv_cand = true;
                                if (use_fast) {
                                    s8_cand = (H_sp + 4u <= B) &&
                                        (sc.work[H_sp].op == IR_CMP_RI64 || sc.work[H_sp].op == IR_CMP_RI32) &&
                                        sc.work[H_sp + 1u].op == IR_JCC && (uint32_t)sc.work[H_sp + 1u].imm == B + 1u &&
                                        (sc.work[H_sp + 1u].r1 == CC_AE || sc.work[H_sp + 1u].r1 == CC_GE) &&
                                        (sc.work[B - 1u].op == IR_ADD_RI64 || sc.work[B - 1u].op == IR_ADD_RI32) &&
                                        sc.work[B - 1u].imm == 8ULL;
                                    yuv_cand = (B - H_sp >= 36u) &&
                                        (((sc.work[H_sp].op == IR_MOVSXD_RM || sc.work[H_sp].op == IR_MOV_RM32) &&
                                          sc.work[H_sp].r2 == RBP && sc.work[H_sp + 1u].op == IR_CMP_RR32 &&
                                          sc.work[H_sp + 2u].op == IR_JCC && sc.work[H_sp + 2u].r1 == CC_GE &&
                                          (uint32_t)sc.work[H_sp + 2u].imm == B + 1u) ||
                                         (sc.work[H_sp].op == IR_CMP_RR32 && sc.work[H_sp + 1u].op == IR_JCC &&
                                          sc.work[H_sp + 1u].r1 == CC_GE && (uint32_t)sc.work[H_sp + 1u].imm == B + 1u));
                                    if (yuv_cand) {
                                        bool has_mr8 = (B >= 5u) &&
                                            ((sc.work[B - 2u].op == IR_MOV_MR8 && sc.work[B - 3u].op == IR_POP) ||
                                             (sc.work[B - 4u].op == IR_MOV_MR8 && sc.work[B - 5u].op == IR_POP));
                                        if (!has_mr8) yuv_cand = false;
                                    }
                                    if (!s8_cand && !yuv_cand) continue;
                                }
                                if (!liv_ready) {
                                    if (use_fast) { need_liv = 1u; resume_i = iter_i; break; }
                                    liv_ok    = compute_bb_liveness(sc.work, cur_n, env, ret_gp, ret_xmm, sc, num_bbs, false);
                                    liv_ready = true;
                                }
                                if (!liv_ok) break;
                                uint16_t exit_bb = sc.bb_of[B + 1u];
                                uint16_t exit_lg = sc.bb_in_gp[exit_bb];
                                uint16_t exit_lx = sc.bb_in_xmm[exit_bb];
                                uint32_t out_p = 0u;
                                bool fit_sp = (H_sp < MAX_SIMD_IR_OPS);
                                if (fit_sp) {
                                    if (!use_fast) {
                                        for (uint32_t i = 0u; i < H_sp; i++) {
                                            sc.old_to_new[i] = (uint16_t)out_p;
                                            sc.out_buf[out_p++] = sc.work[i];
                                        }
                                    } else {
                                        out_p = H_sp;
                                    }
                                }
                                uint32_t sp_entry = out_p;
                                uint32_t n_tail_p = 0u, sp_H = 0u;
                                uint32_t max_emit_sp = MAX_SIMD_IR_OPS - (cur_n - H_sp) - 12u;
                                bool emit_vzu_sp = func_has_legacy_sse;
                                bool em_sp = fit_sp && s8_cand && try_vectorize_stride8_u8_xor(
                                    sc.work, cur_n, B, fm.used_callee_mask, exit_lg, exit_lx, emit_vzu_sp,
                                    sc, out_p, max_emit_sp, sc.tail_patches, n_tail_p, sp_H);
                                if (!em_sp && fit_sp && yuv_cand) {
                                    out_p = sp_entry; n_tail_p = 0u;
                                    em_sp = try_vectorize_yuv2planeX(
                                        sc.work, cur_n, B, fm.used_callee_mask, exit_lg, exit_lx, emit_vzu_sp,
                                        sc, out_p, max_emit_sp, sc.tail_patches, n_tail_p, sp_H);
                                }
                                if (em_sp) {
                                    if (!emit_vzu_sp) used_ymm_no_vzu = 1u;
                                    uint32_t tail_new_pos = out_p;
                                    for (uint32_t p = 0u; p < n_tail_p; p++) {
                                        sc.out_buf[sc.tail_patches[p]].imm = (uint64_t)tail_new_pos;
                                    }
                                    if (use_fast) {
                                        sp_mode = 2u; sp_prefix = H_sp; sp_vec_end = tail_new_pos;
                                        sp_tail_src = sp_H; sp_old_B = B; sp_mid_lo = sp_H;
                                        sp_flags = 0u; sp_u16_exit_patch = UINT32_MAX;
                                        new_n = tail_new_pos + (cur_n - sp_H);
                                        did_vec = 1u;
                                        break;
                                    }
                                    sc.old_to_new[sp_H] = (uint16_t)sp_entry;
                                    uint32_t tail_back_new = UINT32_MAX;
                                    for (uint32_t i = sp_H; i < cur_n; i++) {
                                        if (i != sp_H) sc.old_to_new[i] = (uint16_t)out_p;
                                        if (i == B) tail_back_new = out_p;
                                        sc.out_buf[out_p++] = sc.work[i];
                                    }
                                    sc.old_to_new[cur_n] = (uint16_t)out_p;
                                    auto remap_sp = [&](uint32_t s, uint32_t e) {
                                        for (uint32_t i = s; i < e; i++) {
                                            uint8_t op = sc.out_buf[i].op;
                                            if (op == IR_JMP || op == IR_JCC) {
                                                if (i == tail_back_new) {
                                                    sc.out_buf[i].imm = (uint64_t)tail_new_pos;
                                                } else {
                                                    uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                                                    uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                                    if (nt >= out_p) nt = out_p - 1u;
                                                    sc.out_buf[i].imm = (uint64_t)nt;
                                                }
                                            }
                                        }
                                    };
                                    remap_sp(0u, sp_entry);
                                    remap_sp(tail_new_pos, out_p);
                                    new_n   = out_p;
                                    did_vec = 1u;
                                    break;
                                }
                            }
                            continue;
                        }

                        VecAnalysis& va = *reinterpret_cast<VecAnalysis*>(sc.pad_va);
                        bool dag_ok = build_vec_dag(sc.work, cur_n, ld, cfl, sc, va);

                        bool can_csr = true, can_xxh = true, can_dvf = true;
                        if (use_fast && !dag_ok) {
                            can_csr = func_has_legacy_sse && (ld.bound_off == 0);
                            can_xxh = !ld.is_32bit && ld.is_unsigned && !ld.is_inclusive;
                            can_dvf = ld.is_32bit && !ld.is_unsigned && !ld.is_inclusive && (ld.bound_off == 0);
                            if (can_csr || can_xxh || can_dvf) {
                                uint32_t bflags = 0u;
                                // bit0=store, bit1=s16_ld, bit2=imul32, bit3=addsd, bit4=mulsd, bit5=shr64_32, bit6=xor64
                                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                                    const IrOp& bk = sc.work[k];
                                    uint8_t kop = bk.op;
                                    if (kop == IR_MOV_MR64 || kop == IR_MOV_MR32 || kop == IR_MOV_MR16 ||
                                        kop == IR_MOV_MR8 || kop == IR_MOVSD_MX || kop == IR_MOVSS_MX) bflags |= 1u;
                                    else if (kop == IR_MOVSX_RM16) bflags |= 2u;
                                    else if (kop == IR_IMUL_RR32)  bflags |= 4u;
                                    else if (kop == IR_ADDSD)      bflags |= 8u;
                                    else if (kop == IR_MULSD)      bflags |= 16u;
                                    else if (kop == IR_SHR_I64 && bk.r2 == 32u) bflags |= 32u;
                                    else if (kop == IR_XOR_RR64)   bflags |= 64u;
                                }
                                if ((bflags & 1u) != 0u || (bflags & 24u) != 24u) can_csr = false;
                                if ((bflags & 96u) != 96u)                        can_xxh = false;
                                if ((bflags & 1u) != 0u || (bflags & 6u) != 6u)   can_dvf = false;
                            }
                            if (!can_csr && !can_xxh && !can_dvf) continue;
                        }

                        if (!liv_ready) {
                            if (use_fast) { need_liv = 1u; resume_i = iter_i; break; }
                            liv_ok    = compute_bb_liveness(sc.work, cur_n, env, ret_gp, ret_xmm, sc, num_bbs, false);
                            liv_ready = true;
                        }
                        if (!liv_ok) break;

                        uint16_t exit_bb  = sc.bb_of[ld.exit_tgt];
                        uint16_t exit_lg  = sc.bb_in_gp[exit_bb];
                        uint16_t exit_lx  = sc.bb_in_xmm[exit_bb];

                        // Trim dead `ir_opt_unroll` precheck before Case-B replacement (eliminates 6-8 wasted ops/row!)
                        if (ld.is_case_b) {
                            trim_dead_unroll_precheck(sc.work, cur_n, ld, sc, exit_lg, exit_lx);
                        }

                        // Build rewritten function in sc.out_buf!
                        uint32_t out_p = 0u;
                        bool fit = (ld.replace_start < MAX_SIMD_IR_OPS);
                        if (fit) {
                            if (!use_fast) {
                                for (uint32_t i = 0u; i < ld.replace_start; i++) {
                                    sc.old_to_new[i] = (uint16_t)out_p;
                                    sc.out_buf[out_p++] = sc.work[i];
                                }
                            } else {
                                out_p = ld.replace_start;
                            }
                        }
                        uint32_t vec_prehdr_pos = out_p;
                        uint32_t n_tail_p = 0u;
                        uint32_t max_emit = MAX_SIMD_IR_OPS - (cur_n - ld.H) - 12u;

                        bool emitted = false;
                        bool replace_whole_loop = false;
                        uint32_t whole_exit_p0 = UINT32_MAX, whole_exit_p1 = UINT32_MAX;
                        if (fit && dag_ok) {
                            bool emit_vzu_dag = func_has_legacy_sse;
                            emitted = emit_vectorized_loop(ld, va, fm.used_callee_mask, exit_lg, exit_lx,
                                                           emit_vzu_dag,
                                                           sc, out_p, max_emit,
                                                           sc.tail_patches, n_tail_p);
                            if (emitted && !emit_vzu_dag) used_ymm_no_vzu = 1u;
                        }
                        if (!emitted && fit && !dag_ok && can_csr) {
                            out_p = vec_prehdr_pos;
                            n_tail_p = 0u;
                            whole_exit_p0 = UINT32_MAX; whole_exit_p1 = UINT32_MAX;
                            emitted = try_vectorize_csr_spmv(sc.work, ld, fm.used_callee_mask, exit_lg, exit_lx,
                                                             sc, out_p, max_emit,
                                                             whole_exit_p0, whole_exit_p1);
                            if (emitted) replace_whole_loop = true;
                        }
                        if (!emitted && fit && !dag_ok && can_xxh) {
                            out_p = vec_prehdr_pos;
                            n_tail_p = 0u;
                            bool emit_vzu_xxh = func_has_legacy_sse;
                            emitted = try_vectorize_xxh3_stripe(sc.work, ld, fm.used_callee_mask, exit_lg, exit_lx,
                                                                emit_vzu_xxh,
                                                                sc, out_p, max_emit,
                                                                sc.tail_patches, n_tail_p);
                            if (emitted && !emit_vzu_xxh) used_ymm_no_vzu = 1u;
                        }
                        if (!emitted && fit && !dag_ok && can_dvf) {
                            out_p = vec_prehdr_pos;
                            n_tail_p = 0u;
                            whole_exit_p0 = UINT32_MAX; whole_exit_p1 = UINT32_MAX;
                            emitted = try_optimize_dual_vfilter_loop(sc.work, ld, fm.used_callee_mask, exit_lg, exit_lx,
                                                                     sc, out_p, max_emit,
                                                                     whole_exit_p0);
                            if (emitted) replace_whole_loop = true;
                        }

                        if (emitted && replace_whole_loop) {
                            uint32_t after_new = out_p;
                            if (whole_exit_p0 != UINT32_MAX) sc.out_buf[whole_exit_p0].imm = (uint64_t)after_new;
                            if (whole_exit_p1 != UINT32_MAX) sc.out_buf[whole_exit_p1].imm = (uint64_t)after_new;
                            if (use_fast) {
                                sp_mode = 1u; sp_prefix = ld.replace_start; sp_vec_end = after_new;
                                sp_tail_src = ld.B + 1u; sp_old_B = ld.B; sp_mid_lo = ld.replace_start;
                                sp_flags = 0u; sp_u16_exit_patch = UINT32_MAX;
                                new_n = after_new + (cur_n - (ld.B + 1u));
                                did_vec = 1u;
                                break;
                            }
                            for (uint32_t i = ld.replace_start; i <= ld.B; i++) {
                                sc.old_to_new[i] = (uint16_t)vec_prehdr_pos;
                            }
                            for (uint32_t i = ld.B + 1u; i < cur_n; i++) {
                                sc.old_to_new[i] = (uint16_t)out_p;
                                sc.out_buf[out_p++] = sc.work[i];
                            }
                            sc.old_to_new[cur_n] = (uint16_t)out_p;
                            auto remap_wh = [&](uint32_t s, uint32_t e) {
                                for (uint32_t i = s; i < e; i++) {
                                    uint8_t op = sc.out_buf[i].op;
                                    if (op == IR_JMP || op == IR_JCC) {
                                        uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                                        uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                        if (nt >= out_p) nt = out_p - 1u;
                                        sc.out_buf[i].imm = (uint64_t)nt;
                                    }
                                }
                            };
                            remap_wh(0u, vec_prehdr_pos);
                            remap_wh(after_new, out_p);
                            new_n   = out_p;
                            did_vec = 1u;
                            break;
                        } else if (emitted) {
                            uint32_t tail_new_pos = out_p;
                            for (uint32_t p = 0u; p < n_tail_p; p++) {
                                sc.out_buf[sc.tail_patches[p]].imm = (uint64_t)tail_new_pos;
                            }
                            if (use_fast) {
                                sp_mode = 2u; sp_prefix = ld.replace_start; sp_vec_end = tail_new_pos;
                                sp_tail_src = ld.H; sp_old_B = ld.B; sp_mid_lo = ld.replace_start;
                                sp_flags = (ld.is_case_b ? 1u : 0u) | ((dag_ok && va.clamp_lo > 0u) ? 2u : 0u);
                                sp_u16_exit_patch = UINT32_MAX;
                                new_n = tail_new_pos + (cur_n - ld.H);
                                did_vec = 1u;
                                break;
                            }
                            if (ld.is_case_b) {
                                for (uint32_t i = ld.replace_start; i < ld.replace_end; i++) {
                                    sc.old_to_new[i] = (uint16_t)vec_prehdr_pos;
                                }
                                sc.old_to_new[ld.H] = (uint16_t)tail_new_pos;
                            } else {
                                sc.old_to_new[ld.H] = (uint16_t)vec_prehdr_pos;
                            }

                            uint32_t tail_back_new = UINT32_MAX;
                            for (uint32_t i = ld.H; i < cur_n; i++) {
                                if (i != ld.H) sc.old_to_new[i] = (uint16_t)out_p;
                                if (i == ld.B) tail_back_new = out_p;
                                sc.out_buf[out_p++] = sc.work[i];
                            }
                            sc.old_to_new[cur_n] = (uint16_t)out_p;

                            uint32_t tail_back_tgt = (dag_ok && va.clamp_lo > 0u) ? vec_prehdr_pos : tail_new_pos;
                            auto remap_range = [&](uint32_t s, uint32_t e) {
                                for (uint32_t i = s; i < e; i++) {
                                    uint8_t op = sc.out_buf[i].op;
                                    if (op == IR_JMP || op == IR_JCC) {
                                        if (i == tail_back_new) {
                                            sc.out_buf[i].imm = (uint64_t)tail_back_tgt;
                                        } else {
                                            uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                                            uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                            if (nt >= out_p) nt = out_p - 1u;
                                            sc.out_buf[i].imm = (uint64_t)nt;
                                        }
                                    }
                                }
                            };
                            remap_range(0u, vec_prehdr_pos);
                            remap_range(tail_new_pos, out_p);

                            new_n   = out_p;
                            did_vec = 1u;
                            break;
                        }
                    }
                }
                need_liv = __shfl_sync(0xFFFFFFFFu, need_liv, 0);
                if (!need_liv) break;
                liv_ok = compute_bb_liveness_warp(sc.work, cur_n, env, ret_gp, ret_xmm, sc, num_bbs, lane);
                liv_ready = true;
                if (!liv_ok) break;
            }

            did_vec = __shfl_sync(0xFFFFFFFFu, did_vec, 0);
            used_ymm_no_vzu = __shfl_sync(0xFFFFFFFFu, used_ymm_no_vzu, 0);
            new_n   = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            if (!did_vec) break;
            if (used_ymm_no_vzu) need_deferred_vzu = 1u;

            if (use_fast) {
                sp_mode           = __shfl_sync(0xFFFFFFFFu, sp_mode, 0);
                sp_prefix         = __shfl_sync(0xFFFFFFFFu, sp_prefix, 0);
                sp_vec_end        = __shfl_sync(0xFFFFFFFFu, sp_vec_end, 0);
                sp_tail_src       = __shfl_sync(0xFFFFFFFFu, sp_tail_src, 0);
                sp_old_B          = __shfl_sync(0xFFFFFFFFu, sp_old_B, 0);
                sp_mid_lo         = __shfl_sync(0xFFFFFFFFu, sp_mid_lo, 0);
                sp_flags          = __shfl_sync(0xFFFFFFFFu, sp_flags, 0);
                sp_u16_exit_patch = __shfl_sync(0xFFFFFFFFu, sp_u16_exit_patch, 0);

                // 32-lane coalesced old_to_new map + tail copy + in-place prefix/tail branch remap!
                for (uint32_t i = lane; i <= cur_n; i += 32u) {
                    uint32_t nv;
                    if (sp_mode == 1u) {
                        if (i >= sp_mid_lo && i <= sp_old_B) nv = sp_prefix;
                        else if (i < sp_prefix) nv = i;
                        else nv = sp_vec_end + (i - sp_tail_src);
                    } else {
                        if (i < sp_prefix) nv = i;
                        else if (i < sp_tail_src) nv = sp_prefix;
                        else if (i == sp_tail_src) nv = ((sp_flags & 1u) != 0u) ? sp_vec_end : sp_prefix;
                        else nv = sp_vec_end + (i - sp_tail_src);
                    }
                    sc.old_to_new[i] = (uint16_t)nv;
                }
                uint32_t tail_len = cur_n - sp_tail_src;
                for (uint32_t k = lane; k < tail_len; k += 32u) {
                    sc.out_buf[sp_vec_end + k] = sc.work[sp_tail_src + k];
                }
                __syncwarp();
                if (lane == 0u && sp_u16_exit_patch != UINT32_MAX) {
                    sc.out_buf[sp_u16_exit_patch].imm = (uint64_t)sc.old_to_new[sp_old_B + 1u];
                }
                __syncwarp();
                for (uint32_t i = lane; i < sp_prefix; i += 32u) {
                    uint8_t op = sc.work[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t ot = (uint32_t)sc.work[i].imm;
                        uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (new_n - 1u);
                        if (nt >= new_n) nt = new_n - 1u;
                        sc.work[i].imm = (uint64_t)nt;
                    }
                }
                for (uint32_t i = sp_prefix + lane; i < sp_vec_end; i += 32u) {
                    sc.work[i] = sc.out_buf[i];
                }
                uint32_t tail_back_new = (sp_mode == 2u) ? (sp_vec_end + (sp_old_B - sp_tail_src)) : UINT32_MAX;
                uint32_t tail_back_tgt = ((sp_flags & 2u) != 0u) ? sp_prefix : sp_vec_end;
                for (uint32_t i = sp_vec_end + lane; i < new_n; i += 32u) {
                    IrOp o = sc.out_buf[i];
                    if (o.op == IR_JMP || o.op == IR_JCC) {
                        if (i == tail_back_new) {
                            o.imm = (uint64_t)tail_back_tgt;
                        } else {
                            uint32_t ot = (uint32_t)o.imm;
                            uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (new_n - 1u);
                            if (nt >= new_n) nt = new_n - 1u;
                            o.imm = (uint64_t)nt;
                        }
                    }
                    sc.work[i] = o;
                }
                __syncwarp();
                min_cand_B = (sp_mode == 1u) ? sp_vec_end : (sp_vec_end + (sp_old_B - sp_tail_src) + 1u);
            } else {
                // Copy sc.out_buf -> sc.work in 32-lane parallel and refresh branch targets
                for (uint32_t i = lane; i < new_n; i += 32u) sc.work[i] = sc.out_buf[i];
                __syncwarp();
            }
            refresh_branch_targets(sc.work, new_n, lane);
            cur_n = new_n;
            any_modified = 1u;
        }

        // If 256-bit YMM loops deferred VZEROUPPER (pure-integer function), upgrade legacy GP-to-XMM
        // spill MOVQ/MOVD to pure-VEX VMOVQ/VMOVD (zero AVX-SSE penalty!) and insert VZEROUPPER before LEAVE/RET/CALL!
        if (need_deferred_vzu) {
            if (func_has_gp_xmm) {
                for (uint32_t i = lane; i < cur_n; i += 32u) {
                    uint8_t op = sc.work[i].op;
                    if (op == IR_MOVQ_XR)      sc.work[i].op = IR_VMOVQ_XR;
                    else if (op == IR_MOVQ_RX) sc.work[i].op = IR_VMOVQ_RX;
                    else if (op == IR_MOVD_XR) sc.work[i].op = IR_VMOVD_XR;
                    else if (op == IR_MOVD_RX) sc.work[i].op = IR_VMOVD_RX;
                }
                __syncwarp();
            }
            uint32_t new_n = cur_n;
            uint32_t did_vzu = 0u;
            if (lane == 0u) {
                uint32_t out_p = 0u;
                bool ok = true;
                for (uint32_t i = 0u; i < cur_n; i++) {
                    sc.old_to_new[i] = (uint16_t)out_p;
                    uint8_t op = sc.work[i].op;
                    bool prev_leave = (i > 0u && sc.work[i - 1u].op == IR_LEAVE);
                    bool need_here = (op == IR_LEAVE) || (op == IR_RET && !prev_leave) ||
                                     (op == IR_CALL_SYM) || (op == IR_CALL_R64);
                    if (need_here) {
                        if (out_p + 2u > MAX_SIMD_IR_OPS) { ok = false; break; }
                        sc.out_buf[out_p++] = IrOp{IR_VZEROUPPER, 0u, 0u, 0u, 0u, 0ULL};
                    }
                    if (out_p >= MAX_SIMD_IR_OPS) { ok = false; break; }
                    sc.out_buf[out_p++] = sc.work[i];
                }
                if (ok && out_p > cur_n) {
                    sc.old_to_new[cur_n] = (uint16_t)out_p;
                    for (uint32_t i = 0u; i < out_p; i++) {
                        uint8_t op = sc.out_buf[i].op;
                        if (op == IR_JMP || op == IR_JCC) {
                            uint32_t ot = (uint32_t)sc.out_buf[i].imm;
                            uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                            if (nt >= out_p) nt = out_p - 1u;
                            sc.out_buf[i].imm = (uint64_t)nt;
                        }
                    }
                    new_n = out_p;
                    did_vzu = 1u;
                }
            }
            did_vzu = __shfl_sync(0xFFFFFFFFu, did_vzu, 0);
            new_n   = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            if (did_vzu) {
                for (uint32_t i = lane; i < new_n; i += 32u) sc.work[i] = sc.out_buf[i];
                __syncwarp();
                refresh_branch_targets(sc.work, new_n, lane);
                cur_n = new_n;
            }
        }

        // Run fast scalar FP64 VEX-SIB load & ADDSD/MOVSD peephole (+ -Ofast FMA) (2 passes, only if function uses scalar FP!)
        uint32_t did_peep = 0u;
        bool run_peep = func_has_legacy_sse;
        if (use_fast && run_peep) {
            if (!has_fp_peep) {
                run_peep = false;
            } else {
                // Exact 32-lane coalesced pair check before serial run_scalar_fp_peephole!
                uint32_t my_p = 0u;
                bool fast_m = ((cfl & CF_FAST_MATH) != 0u);
                for (uint32_t i = lane; i + 1u < cur_n; i += 32u) {
                    const IrOp o0 = sc.work[i];
                    uint8_t op0 = o0.op;
                    if (op0 != IR_LEA_SIB && op0 != IR_ADDSD && op0 != IR_MULSD && op0 != IR_MOVSD_RR) continue;
                    const IrOp o1 = sc.work[i + 1u];
                    uint8_t op1 = o1.op;
                    if (op1 == IR_NOP) { my_p = 1u; break; }
                    if ((o1.flags & 1u) != 0u) continue;
                    if ((op0 == IR_LEA_SIB && op1 == IR_MOVSD_XM && o1.r2 == o0.r1) ||
                        ((op0 == IR_ADDSD || op0 == IR_MULSD) && op1 == IR_MOVSD_RR && o1.r1 == o0.r2 && o1.r2 == o0.r1) ||
                        (op0 == IR_MOVSD_RR && (op1 == IR_ADDSD || op1 == IR_SUBSD || op1 == IR_MULSD) && (o1.r2 == o0.r1 || o1.r1 == o0.r1)) ||
                        (fast_m && op0 == IR_MULSD && op1 == IR_ADDSD && o1.r2 == o0.r1)) {
                        my_p = 1u; break;
                    }
                }
                run_peep = (__any_sync(0xFFFFFFFFu, my_p != 0u) != 0);
            }
        }
        if (run_peep) {
            if (use_fast) {
                bool p1 = run_scalar_fp_peephole_warp(sc.work, cur_n, cfl, lane);
                bool p2 = p1 ? run_scalar_fp_peephole_warp(sc.work, cur_n, cfl, lane) : false;
                if (p1 || p2) {
                    uint32_t out_p = 0u;
                    uint32_t exc_mask = (1u << lane) - 1u;
                    for (uint32_t base = 0u; base < cur_n; base += 32u) {
                        uint32_t i = base + lane;
                        IrOp lo{};
                        bool live = false;
                        if (i < cur_n) {
                            lo = sc.work[i];
                            live = (lo.op != IR_NOP);
                        }
                        uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                        uint32_t pos = out_p + (uint32_t)__popc(m & exc_mask);
                        if (i < cur_n) {
                            sc.old_to_new[i] = (uint16_t)pos;
                            if (live) sc.out_buf[pos] = lo;
                        }
                        out_p += (uint32_t)__popc(m);
                    }
                    if (lane == 0u) sc.old_to_new[cur_n] = (uint16_t)out_p;
                    __syncwarp();
                    if (out_p >= 4u && out_p < cur_n) {
                        for (uint32_t k = lane; k < out_p; k += 32u) {
                            IrOp o = sc.out_buf[k];
                            if (o.op == IR_JMP || o.op == IR_JCC) {
                                uint32_t ot = (uint32_t)o.imm;
                                uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (out_p - 1u);
                                if (nt >= out_p) nt = out_p - 1u;
                                o.imm = (uint64_t)nt;
                            }
                            sc.work[k] = o;
                        }
                        __syncwarp();
                        cur_n = out_p;
                    }
                    did_peep = 1u;
                }
            } else if (lane == 0u) {
                bool p1 = run_scalar_fp_peephole(sc.work, cur_n, cfl);
                bool p2 = p1 ? run_scalar_fp_peephole(sc.work, cur_n, cfl) : false;
                if (p1 || p2) {
                    // Compact any IR_NOPs created by peephole
                    uint32_t w = 0u;
                    for (uint32_t i = 0u; i < cur_n; i++) {
                        sc.old_to_new[i] = (uint16_t)w;
                        if (sc.work[i].op != IR_NOP) w++;
                    }
                    sc.old_to_new[cur_n] = (uint16_t)w;
                    if (w >= 4u && w < cur_n) {
                        uint32_t wp = 0u;
                        for (uint32_t i = 0u; i < cur_n; i++) {
                            if (sc.work[i].op != IR_NOP) {
                                IrOp o = sc.work[i];
                                if (o.op == IR_JMP || o.op == IR_JCC) {
                                    uint32_t ot = (uint32_t)o.imm;
                                    uint32_t nt = (ot <= cur_n) ? (uint32_t)sc.old_to_new[ot] : (w - 1u);
                                    if (nt >= w) nt = w - 1u;
                                    o.imm = (uint64_t)nt;
                                }
                                sc.work[wp++] = o;
                            }
                        }
                        cur_n = wp;
                    }
                    did_peep = 1u;
                }
            }
        }
        if (!use_fast) {
            did_peep = __shfl_sync(0xFFFFFFFFu, did_peep, 0);
            cur_n    = __shfl_sync(0xFFFFFFFFu, cur_n, 0);
        }
        if (did_peep) {
            refresh_branch_targets(sc.work, cur_n, lane);
            any_modified = 1u;
        }

        if (any_modified) {
            // Commit modified IR to d_ir_arena (reuse in-place if cur_n <= fm.ir_len, else allocate fresh slice!)
            uint32_t dst_off = fm.ir_off;
            if (cur_n > fm.ir_len) {
                if (lane == 0u) dst_off = atomicAdd(d_ir_bump, cur_n);
                dst_off = __shfl_sync(0xFFFFFFFFu, dst_off, 0);
                if (dst_off + cur_n > ir_arena_cap) continue;
            }
            IrOp* dst_ops = d_ir_arena + dst_off;
            for (uint32_t i = lane; i < cur_n; i += 32u) dst_ops[i] = sc.work[i];
            __syncwarp();
            if (d_ir_loc) {
                arch_d::ir_loc_copy_approx(
                    d_ir_loc + fm.ir_off, d_ir_loc + dst_off,
                    (dst_off == fm.ir_off) ? reinterpret_cast<uint32_t*>(sc.out_buf) : nullptr,
                    fm.ir_len, cur_n, lane);
            }
            if (lane == 0u) {
                d_meta[jid].ir_off = dst_off;
                d_meta[jid].ir_len = cur_n;
            }
            cur_off = dst_off;
            fm.ir_off = dst_off;
            fm.ir_len = cur_n;
        }
        } // end if (run_simd)

        // Post-RA O(1) PIC-safe Switch Jump-Table Tree Collapser (32-lane warp-parallel + bit-parallel liveness!)
        if (run_jt && cur_n >= 16u && cur_n <= 60000u) {
            const IrOp* cur_ops = d_ir_arena + cur_off;
            if (cur_ops[cur_n - 1u].op == IR_RET) {
                JtWarpScratch& jts = *reinterpret_cast<JtWarpScratch*>(sc.work);
                JtPlan* plans      = reinterpret_cast<JtPlan*>(sc.out_buf);

                // Stage 1: 32-lane coalesced candidate switch-root scan
                uint32_t n_cands = 0u;
                for (uint32_t base = 0u; base + 6u < cur_n && n_cands < MAX_JT_CANDS; base += 32u) {
                    uint32_t i = base + lane;
                    bool is_cand = false;
                    if (i + 6u < cur_n) {
                        uint8_t op = cur_ops[i].op;
                        if ((op == IR_CMP_RI32 || op == IR_CMP_RI64) &&
                            cur_ops[i + 1u].op == IR_JCC && cur_ops[i + 1u].r1 == CC_E &&
                            cur_ops[i + 2u].op == IR_JCC &&
                            (cur_ops[i + 2u].r1 == CC_G || cur_ops[i + 2u].r1 == CC_A)) {
                            // Skip obvious immediate left-child fallthrough inside a binary switch tree
                            bool is_left_child = (i >= 3u && cur_ops[i - 3u].op == op &&
                                                  cur_ops[i - 3u].r1 == cur_ops[i].r1 &&
                                                  cur_ops[i - 2u].op == IR_JCC && cur_ops[i - 2u].r1 == CC_E &&
                                                  cur_ops[i - 1u].op == IR_JCC &&
                                                  (cur_ops[i - 1u].r1 == CC_G || cur_ops[i - 1u].r1 == CC_A));
                            if (!is_left_child) is_cand = true;
                        }
                    }
                    uint32_t mask = __ballot_sync(0xFFFFFFFFu, is_cand);
                    if (mask != 0u) {
                        uint32_t pre = __popc(mask & ((1u << lane) - 1u));
                        if (is_cand && n_cands + pre < MAX_JT_CANDS) {
                            jts.cand_roots[n_cands + pre] = i;
                        }
                        n_cands += __popc(mask);
                        if (n_cands > MAX_JT_CANDS) n_cands = MAX_JT_CANDS;
                    }
                }
                __syncwarp();

                // Stage 2: Parse switch-tree local structures (<= 2048 ops/tree, zero 0..cur_n scans)
                if (use_fast && n_cands > 0u) {
                    for (uint32_t i = lane; i < 2048u; i += 32u) {
                        jts.case_ht_gen[i] = 0u;
                        jts.vis_ht_gen[i]  = 0u;
                        jts.uniq_ht_gen[i] = 0u;
                    }
                    if (lane == 0u) jts.ht_gen = 0u;
                    __syncwarp();
                }
                uint32_t raw_plans = 0u;
                if (lane == 0u) {
                    uint32_t skip_until = 0u;
                    for (uint32_t c = 0u; c < n_cands && raw_plans < MAX_JT_TREES; c++) {
                        uint32_t root = jts.cand_roots[c];
                        if (c > 0u && root <= skip_until) continue;
                        if (try_parse_switch_tree_structure(cur_ops, cur_n, root, jts, raw_plans, plans[raw_plans], use_fast)) {
                            skip_until = plans[raw_plans].tree_end;
                            raw_plans++;
                        }
                    }
                }
                raw_plans = __shfl_sync(0xFFFFFFFFu, raw_plans, 0);
                __syncwarp();

                if (raw_plans > 0u) {
                    // Stage 3: Single 32-lane coalesced scan checking external branches into (tree_start..tree_end]
                    uint32_t bad_mask = 0u;
                    for (uint32_t i = lane; i < cur_n; i += 32u) {
                        uint8_t op = cur_ops[i].op;
                        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && cur_ops[i].r2 == 255u) ||
                            op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET) {
                            uint32_t t = (uint32_t)cur_ops[i].imm;
                            for (uint32_t p = 0u; p < raw_plans; p++) {
                                uint32_t ts = plans[p].tree_start, te = plans[p].tree_end;
                                if ((i < ts || i > te) && (t > ts && t <= te)) {
                                    bad_mask |= (1u << p);
                                }
                            }
                        }
                    }
                    for (int off = 16; off > 0; off >>= 1) {
                        bad_mask |= __shfl_xor_sync(0xFFFFFFFFu, bad_mask, off);
                    }

                    // Stage 4: 32-lane parallel + 16-GP bit-parallel dead scratch register selection
                    static const uint8_t GP_ORDER[14] = {RAX, RCX, RDX, R8, R9, R10, R11, RSI, RDI, RBX, R12, R13, R14, R15};
                    uint16_t avail_mask = 0u;
                    for (int g = 0; g < 14; g++) {
                        uint8_t r = GP_ORDER[g];
                        if (can_write_gp(r, fm.used_callee_mask)) avail_mask |= (uint16_t)(1u << r);
                    }

                    uint32_t n_plans = 0u;
                    uint32_t extra_ops = 0u;
                    for (uint32_t p = 0u; p < raw_plans; p++) {
                        if ((bad_mask & (1u << p)) != 0u) continue;
                        uint32_t def_tgt = plans[p].def_tgt;
                        uint32_t nu = 0u;
                        if (lane == 0u) {
                            jts.cur_uniq[nu++] = def_tgt;
                            uint32_t sp = plans[p].span;
                            if (use_fast) {
                                uint16_t ugen = ++jts.ht_gen;
                                if (ugen == 0u) {
                                    for (uint32_t i = 0u; i < 2048u; i++) jts.uniq_ht_gen[i] = 0u;
                                    ugen = jts.ht_gen = 1u;
                                }
                                for (uint32_t s = 0u; s < sp; s++) {
                                    uint32_t t = plans[p].targets[s];
                                    if (t == def_tgt) continue;
                                    if (s > 0u && t == plans[p].targets[s - 1u]) continue;
                                    uint32_t h = (t * 2654435761u) >> 21;
                                    bool dup = false;
                                    while (jts.uniq_ht_gen[h] == ugen) {
                                        if (jts.cur_uniq[jts.uniq_ht_idx[h]] == t) { dup = true; break; }
                                        h = (h + 1u) & 2047u;
                                    }
                                    if (!dup) {
                                        jts.uniq_ht_gen[h] = ugen;
                                        jts.uniq_ht_idx[h] = (uint16_t)nu;
                                        jts.cur_uniq[nu++] = t;
                                    }
                                }
                            } else {
                                for (uint32_t s = 0u; s < sp; s++) {
                                    uint32_t t = plans[p].targets[s];
                                    if (t == def_tgt) continue;
                                    if (s > 0u && t == plans[p].targets[s - 1u]) continue;
                                    bool dup = false;
                                    for (uint32_t u = 1u; u < nu; u++) {
                                        if (jts.cur_uniq[u] == t) { dup = true; break; }
                                    }
                                    if (!dup) jts.cur_uniq[nu++] = t;
                                }
                            }
                        }
                        nu = __shfl_sync(0xFFFFFFFFu, nu, 0);
                        __syncwarp();

                        static constexpr uint16_t CALLER_GP_MASK = (uint16_t)(
                            (1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI) |
                            (1u << R8)  | (1u << R9)  | (1u << R10) | (1u << R11));
                        uint16_t caller_avail = (uint16_t)(avail_mask & CALLER_GP_MASK);
                        uint16_t callee_avail = (uint16_t)(avail_mask & ~CALLER_GP_MASK);

                        // Fast pass 1: check caller-saved regs only (terminates at first IR_CALL_SYM!)
                        uint32_t live_all = 0u;
                        if (use_fast) {
                            for (uint32_t ubase = 0u; ubase < nu; ubase += 32u) {
                                uint16_t cand = (uint16_t)(caller_avail & ~(uint16_t)live_all);
                                if (cand == 0u) break;
                                uint32_t u = ubase + lane;
                                uint32_t my_l = 0u;
                                if (u < nu) {
                                    uint32_t kd = (u == 0u) ? UINT32_MAX : def_tgt;
                                    my_l = (uint32_t)live_gp_mask_at_target(cur_ops, cur_n, jts.cur_uniq[u], cand, ret_gp, kd, plans[p].tree_start, 384u, jts, lane, true);
                                }
                                for (int off = 16; off > 0; off >>= 1) my_l |= __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
                                live_all |= my_l;
                            }
                        } else {
                            uint16_t my_live = 0u;
                            for (uint32_t u = lane; u < nu; u += 32u) {
                                uint16_t cand = (uint16_t)(caller_avail & ~my_live);
                                if (cand == 0u) break;
                                uint32_t kd = (u == 0u) ? UINT32_MAX : def_tgt;
                                my_live |= live_gp_mask_at_target(cur_ops, cur_n, jts.cur_uniq[u], cand, ret_gp, kd, UINT32_MAX, 384u, jts, lane, false);
                            }
                            live_all = (uint32_t)my_live;
                            for (int off = 16; off > 0; off >>= 1) {
                                live_all |= __shfl_xor_sync(0xFFFFFFFFu, live_all, off);
                            }
                        }
                        uint16_t dead_mask = (uint16_t)(caller_avail & ~(uint16_t)live_all);

                        // Fallback pass 2: only check callee-saved regs if caller-saved yielded < 2 dead scratch regs
                        if (__popc((uint32_t)dead_mask) < 2 && callee_avail != 0u) {
                            uint32_t live_c = 0u;
                            if (use_fast) {
                                for (uint32_t ubase = 0u; ubase < nu; ubase += 32u) {
                                    uint16_t cand = (uint16_t)(callee_avail & ~(uint16_t)live_c);
                                    if (cand == 0u) break;
                                    uint32_t u = ubase + lane;
                                    uint32_t my_l = 0u;
                                    if (u < nu) {
                                        uint32_t kd = (u == 0u) ? UINT32_MAX : def_tgt;
                                        my_l = (uint32_t)live_gp_mask_at_target(cur_ops, cur_n, jts.cur_uniq[u], cand, ret_gp, kd, plans[p].tree_start, 256u, jts, lane, true);
                                    }
                                    for (int off = 16; off > 0; off >>= 1) my_l |= __shfl_xor_sync(0xFFFFFFFFu, my_l, off);
                                    live_c |= my_l;
                                }
                            } else {
                                uint16_t my_live_c = 0u;
                                for (uint32_t u = lane; u < nu; u += 32u) {
                                    uint16_t cand = (uint16_t)(callee_avail & ~my_live_c);
                                    if (cand == 0u) break;
                                    uint32_t kd = (u == 0u) ? UINT32_MAX : def_tgt;
                                    my_live_c |= live_gp_mask_at_target(cur_ops, cur_n, jts.cur_uniq[u], cand, ret_gp, kd, UINT32_MAX, 256u, jts, lane, false);
                                }
                                live_c = (uint32_t)my_live_c;
                                for (int off = 16; off > 0; off >>= 1) {
                                    live_c |= __shfl_xor_sync(0xFFFFFFFFu, live_c, off);
                                }
                            }
                            dead_mask |= (uint16_t)(callee_avail & ~(uint16_t)live_c);
                        }

                        if (lane == 0u) {
                            uint16_t seen_tmp = jts.seen_tmp_mask[p];
                            uint8_t r_key = plans[p].r_key;
                            uint8_t r_idx = NO_REG, r_base = NO_REG;
                            if ((dead_mask & (1u << r_key)) != 0u) r_idx = r_key;
                            if (r_idx == NO_REG) {
                                for (int g = 0; g < 14; g++) {
                                    uint8_t r = GP_ORDER[g];
                                    if ((seen_tmp & (1u << r)) != 0u && (dead_mask & (1u << r)) != 0u) { r_idx = r; break; }
                                }
                            }
                            if (r_idx == NO_REG) {
                                for (int g = 0; g < 14; g++) {
                                    uint8_t r = GP_ORDER[g];
                                    if ((dead_mask & (1u << r)) != 0u) { r_idx = r; break; }
                                }
                            }
                            if (r_idx != NO_REG) {
                                for (int g = 0; g < 14; g++) {
                                    uint8_t r = GP_ORDER[g];
                                    if (r != r_idx && (seen_tmp & (1u << r)) != 0u && (dead_mask & (1u << r)) != 0u) { r_base = r; break; }
                                }
                                if (r_base == NO_REG) {
                                    for (int g = 0; g < 14; g++) {
                                        uint8_t r = GP_ORDER[g];
                                        if (r != r_idx && (dead_mask & (1u << r)) != 0u) { r_base = r; break; }
                                    }
                                }
                            }
                            if (r_idx != NO_REG && r_base != NO_REG) {
                                plans[p].r_idx  = r_idx;
                                plans[p].r_base = r_base;
                                if (n_plans != p) plans[n_plans] = plans[p];
                                extra_ops += plans[n_plans].span;
                                n_plans++;
                            }
                        }
                    }
                    n_plans   = __shfl_sync(0xFFFFFFFFu, n_plans, 0);
                    extra_ops = __shfl_sync(0xFFFFFFFFu, extra_ops, 0);
                    if (n_plans > 0u && extra_ops > 0u) {
                        uint32_t new_n = cur_n + extra_ops;
                        uint32_t dst_off = 0u;
                        if (lane == 0u) dst_off = atomicAdd(d_ir_bump, new_n);
                        dst_off = __shfl_sync(0xFFFFFFFFu, dst_off, 0);
                        if (dst_off + new_n <= ir_arena_cap) {
                            IrOp* dst_ops = d_ir_arena + dst_off;
                            for (uint32_t i = lane; i < cur_n; i += 32u) dst_ops[i] = cur_ops[i];
                            if (d_ir_loc) {
                                const uint32_t* src_loc = d_ir_loc + cur_off;
                                uint32_t* dst_loc = d_ir_loc + dst_off;
                                for (uint32_t i = lane; i < cur_n; i += 32u) dst_loc[i] = src_loc[i];
                                for (uint32_t i = cur_n + lane; i < new_n; i += 32u) dst_loc[i] = 0u;
                            }
                            __syncwarp();
                            if (lane == 0u) {
                                uint32_t tbl_pos = cur_n;
                                for (uint32_t p = 0u; p < n_plans; p++) {
                                    const JtPlan& pl = plans[p];
                                    uint32_t tbl_ir = tbl_pos;
                                    for (uint32_t s = 0u; s < pl.span; s++) {
                                        uint32_t tgt = pl.targets[s];
                                        dst_ops[tbl_pos++] = IrOp{IR_JTABLE_TARGET, 0u, 0u, (uint8_t)(s == 0u ? 1u : 0u), tbl_ir, (uint64_t)tgt};
                                        dst_ops[tgt].flags |= 1u;
                                    }
                                    uint8_t orig_fl = dst_ops[pl.tree_start].flags;
                                    uint32_t w = pl.tree_start;
                                    if (pl.is_32bit) {
                                        if (pl.r_idx != pl.r_key || pl.min_v == 0) {
                                            dst_ops[w++] = IrOp{IR_MOV_RR32, pl.r_idx, pl.r_key, 0u, 0u, 0ULL};
                                        }
                                        if (pl.min_v != 0) {
                                            dst_ops[w++] = IrOp{IR_SUB_RI32, pl.r_idx, 0u, 0u, 0u, (uint64_t)(int64_t)(int32_t)pl.min_v};
                                        }
                                        dst_ops[w++] = IrOp{IR_CMP_RI32, pl.r_idx, 0u, 0u, 0u, (uint64_t)(uint32_t)(pl.span - 1u)};
                                    } else {
                                        if (pl.r_idx != pl.r_key) {
                                            dst_ops[w++] = IrOp{IR_MOV_RR64, pl.r_idx, pl.r_key, 0u, 0u, 0ULL};
                                        }
                                        if (pl.min_v != 0) {
                                            dst_ops[w++] = IrOp{IR_SUB_RI64, pl.r_idx, 0u, 0u, 0u, (uint64_t)pl.min_v};
                                        }
                                        dst_ops[w++] = IrOp{IR_CMP_RI64, pl.r_idx, 0u, 0u, 0u, (uint64_t)(pl.span - 1u)};
                                    }
                                    dst_ops[w++] = IrOp{IR_JCC, CC_A, 0u, 0u, 0u, (uint64_t)pl.def_tgt};
                                    dst_ops[w++] = IrOp{IR_JTABLE_JMP, pl.r_base, pl.r_idx, 0u, pl.span, (uint64_t)tbl_ir};
                                    while (w <= pl.tree_end) {
                                        dst_ops[w++] = IrOp{IR_NOP, 0u, 0u, 0u, 0u, 0ULL};
                                    }
                                    dst_ops[pl.tree_start].flags = orig_fl;
                                    dst_ops[pl.def_tgt].flags |= 1u;
                                }
                                d_meta[jid].ir_off = dst_off;
                                d_meta[jid].ir_len = new_n;
                            }
                            __syncwarp();
                        }
                    }
                }
            }
        }
    }
}

__global__ void k_sync_icf_dups_simd(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t num_jobs,
    IrFuncMeta* __restrict__ d_meta)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    if (!(d_jobs[jid].func_flags & 512u)) return;
    uint32_t c = d_icf_canon[jid];
    if (c < num_jobs) d_meta[jid] = d_meta[c];
}

} // namespace

namespace arch_d {

void launch_ir_opt_simd(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    uint32_t num_jobs,
    IrOp* d_ir_arena,
    uint32_t* d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* d_meta,
    DevBuf& scratch_buf,
    uint32_t wave_compile_flags,
    const uint32_t* d_icf_canon,
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;
    if (wave_compile_flags != 0u && !env_wants_simd(wave_compile_flags) && !env_wants_jtable(wave_compile_flags)) return;

    uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK;
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t off_ctrl = 0ULL;
    size_t off_wscr = align16(off_ctrl + 16ULL * sizeof(uint32_t));
    size_t total_sz = align16(off_wscr + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(SimdWorkerScratch));

    uint8_t* base          = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl       = reinterpret_cast<uint32_t*>(base + off_ctrl);
    SimdWorkerScratch* d_w = reinterpret_cast<SimdWorkerScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, sizeof(uint32_t)));

    static std::once_flag s_simd_once;
    std::call_once(s_simd_once, []() {
        uint32_t lut[256];
        build_simd_eff_lut(lut);
        CUDA_CHECK(cudaMemcpyToSymbol(c_simd_eff_lut, lut, sizeof(lut)));
        gpu_prefer_max_l1(k_ir_opt_simd);
    });
    uint32_t fast_o3 = (std::getenv("GPUCC_NO_O3_FAST") == nullptr) ? 1u : 0u;
    k_ir_opt_simd<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_w, fast_o3, d_ir_loc);

    if (d_icf_canon != nullptr && num_jobs > 1u) {
        k_sync_icf_dups_simd<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta);
    }
}

} // namespace arch_d
