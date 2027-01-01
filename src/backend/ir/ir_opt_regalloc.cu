#include "backend/ir/ir_passes.hpp"
#include "core/dev_utils.cuh"
#include <mutex>

namespace {

static constexpr uint32_t RA_HT_MAX   = 2048u;
static constexpr uint32_t RA_BKT_MAX  = 1024u;
static constexpr uint32_t RA_BACK_MAX = 512u;
static constexpr uint32_t RA_JMP_MAX  = 4096u;
static constexpr uint32_t RA_LEA_MAX  = 512u;
static constexpr uint32_t RA_CAND_MAX = 256u;

// Access-type bitmask for -O2/-O3 slot classification (stored in top 8 bits of ht_state)
static constexpr uint8_t RA_ACC_RM64 = 1u << 0;
static constexpr uint8_t RA_ACC_MR64 = 1u << 1;
static constexpr uint8_t RA_ACC_RM32 = 1u << 2;
static constexpr uint8_t RA_ACC_SX32 = 1u << 3;
static constexpr uint8_t RA_ACC_MR32 = 1u << 4;
static constexpr uint8_t RA_ACC_F64  = 1u << 5;
static constexpr uint8_t RA_ACC_F32  = 1u << 6;
static constexpr uint8_t RA_ACC_BAD  = 1u << 7;

struct alignas(16) RegAllocWarpScratch {
    int32_t  ht_disp[RA_HT_MAX];
    uint32_t ht_state[RA_HT_MAX];
    int32_t  ht_lea_span[RA_HT_MAX];
    uint32_t ht_span[RA_HT_MAX];
    uint32_t ht_first_pc[RA_HT_MAX];
    uint32_t ht_last_pc[RA_HT_MAX];
    uint16_t ht_prom_idx[RA_HT_MAX];
    uint16_t used_slots[RA_HT_MAX];

    uint32_t bkt_touch[RA_BKT_MAX];
    uint32_t bkt_live_bwd[RA_BKT_MAX];
    uint32_t bkt_live_out[RA_BKT_MAX];
    uint32_t bkt_def_fwd[RA_BKT_MAX];
    uint32_t bkt_bwd_use[RA_BKT_MAX];
    uint32_t bkt_bwd_kill[RA_BKT_MAX];
    uint32_t bkt_fwd_gen[RA_BKT_MAX];
    uint32_t bkt_fwd_kill[RA_BKT_MAX];
    uint8_t  bkt_flags[RA_BKT_MAX];

    uint32_t back_lo[RA_BACK_MAX];
    uint32_t back_hi[RA_BACK_MAX];
    uint32_t jmp_src[RA_JMP_MAX];
    uint32_t jmp_tgt[RA_JMP_MAX];
    int32_t  lea_disp[RA_LEA_MAX];
    int32_t  lea_span[RA_LEA_MAX];

    uint32_t cand_score[RA_CAND_MAX];
    uint32_t cand_lo[RA_CAND_MAX];
    uint32_t cand_hi[RA_CAND_MAX];
    uint32_t cand_first[RA_CAND_MAX];
    int32_t  cand_disp[RA_CAND_MAX];
    uint16_t cand_slot[RA_CAND_MAX];
    uint16_t cand_busy_gp[RA_CAND_MAX];
    uint16_t cand_busy_xmm[RA_CAND_MAX];
    int16_t  cand_next_reg[RA_CAND_MAX];
    uint8_t  cand_kind[RA_CAND_MAX];     // 1=64b, 2=s32, 3=u32, 4=mixed_gp, 5=f64, 6=f32
    uint8_t  cand_reg[RA_CAND_MAX];      // 255=unassigned
    uint8_t  cand_self_reg[RA_CAND_MAX]; // 255=none
    uint8_t  cand_has_call[RA_CAND_MAX];

    int16_t  gp_head[16];
    int16_t  xmm_head[16];
    uint8_t  gp_pk_state[16];
    uint8_t  uniform_pk[16];
};

struct OptWarpSmem {
    int32_t  ht_disp[256];     // 0 = empty, <0 = negative rbp disp (-O1 path)
    uint32_t ht_state[256];    // top 8 bits = kind (0/1/2/3/4/5/6/255), low 24 bits = uses (-O1 path)
    int32_t  ht_lea_span[256]; // >0 = max LEA span seen at this disp (-O1 path)
    uint32_t ht_span[256];     // max byte access width (1/2/4/8) seen at this disp (-O1 path)
    uint32_t loop_arr[512];    // -O1: [0..63] loop bitmask; -O2+: [0..511] atomic loop nesting depth
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;
    uint32_t n_back;
    uint32_t back_ovf;
    uint32_t ovf_back_lo;
    uint32_t ovf_back_hi;
    uint32_t n_jmps;
    uint32_t jmp_ovf;
    uint32_t n_used_slots;
};

// Exact x86-64 / SSE2 register & EFLAGS use-def table covering all 147 opcodes in ir_op.hpp.
// Used at -O2+ for exact free-register discovery and dead-register/flag peephole proofs.
__device__ inline void regalloc_op_effects(
    const IrOp& o,
    uint16_t& gp_use,
    uint16_t& gp_def,
    uint16_t& xmm_use,
    uint16_t& xmm_def,
    bool& writes_flags,
    bool& reads_flags)
{
    gp_use = 0u; gp_def = 0u;
    xmm_use = 0u; xmm_def = 0u;
    writes_flags = false;
    reads_flags  = false;

    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto xbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };

    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_CLABEL:
        case IR_MFENCE:
        case IR_UD2:
        case IR_JMP:
            break;
        case IR_RET:
            gp_use = gbit(RAX) | gbit(RDX) | gbit(RSP);
            xmm_use = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_LEAVE:
            gp_use = gbit(RBP) | gbit(RAX) | gbit(RDX);
            gp_def = gbit(RSP) | gbit(RBP);
            xmm_use = xbit(XMM0) | xbit(XMM1);
            break;
        case IR_PROLOGUE_SUB_RSP:
            gp_use = gbit(RSP) | gbit(RBP);
            gp_def = gbit(RSP) | ((o.r2 != 0u || o.aux > 16u) ? gbit(R11) : 0u);
            writes_flags = (o.imm != 0ULL || o.aux > 16u);
            break;
        case IR_PUSH:
            gp_use = gbit(o.r1) | gbit(RSP);
            gp_def = gbit(RSP);
            break;
        case IR_POP:
            gp_use = gbit(RSP);
            gp_def = gbit(o.r1) | gbit(RSP);
            break;
        case IR_MOV_RR64:
        case IR_MOV_RR32:
        case IR_MOVSX_RR8:
        case IR_MOVZX_RR8:
        case IR_MOVSX_RR16:
        case IR_MOVZX_RR16:
        case IR_MOVSXD_RR:
            gp_use = gbit(o.r2);
            gp_def = gbit(o.r1);
            break;
        case IR_MOV_RI64:
        case IR_MOV_RI32:
            gp_def = gbit(o.r1);
            writes_flags = (o.imm == 0ULL); // lowered as `xor r32, r32` when imm == 0
            break;
        case IR_MOV_RM64:
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16:
            gp_use = gbit(o.r2);
            gp_def = gbit(o.r1);
            break;
        case IR_MOV_MR64:
        case IR_MOV_MR32:
        case IR_MOV_MR16:
        case IR_MOV_MR8:
            gp_use = gbit(o.r1) | gbit(o.r2);
            break;
        case IR_LEA:
            if (o.r2 == 255u) {
                gp_def = gbit(o.r1);
            } else {
                gp_use = gbit(o.r2);
                gp_def = gbit(o.r1);
            }
            break;
        case IR_LEA_RIP_RELOC:
        case IR_MOV_RIP_GOT:
        case IR_MOV_SYM_32S:
            gp_def = gbit(o.r1);
            break;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32:
            gp_use = gbit(o.r1) | gbit(o.r2);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_XOR_RR64:
        case IR_XOR_RR32:
            gp_use = (o.r1 == o.r2) ? 0u : (uint16_t)(gbit(o.r1) | gbit(o.r2));
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_CMP_RR64: case IR_TEST_RR64:
        case IR_CMP_RR32: case IR_TEST_RR32:
            gp_use = gbit(o.r1) | gbit(o.r2);
            writes_flags = true;
            break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            gp_use = gbit(o.r1);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_CMP_RI64:
        case IR_CMP_RI32:
            gp_use = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_IMUL_RRI64:
        case IR_IMUL_RRI32:
            gp_use = gbit(o.r2);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_CQO:
        case IR_CDQ:
            gp_use = gbit(RAX);
            gp_def = gbit(RDX);
            break;
        case IR_IDIV64: case IR_DIV64:
        case IR_IDIV32: case IR_DIV32:
            gp_use = gbit(RAX) | gbit(RDX) | gbit(o.r1);
            gp_def = gbit(RAX) | gbit(RDX);
            writes_flags = true;
            break;
        case IR_MUL64:
        case IR_IMUL64:
            gp_use = gbit(RAX) | gbit(o.r1);
            gp_def = gbit(RAX) | gbit(RDX);
            writes_flags = true;
            break;
        case IR_NEG64: case IR_NEG32:
            gp_use = gbit(o.r1);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_NOT64: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
            gp_use = gbit(o.r1);
            gp_def = gbit(o.r1);
            break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
            gp_use = gbit(o.r1) | gbit(RCX);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            gp_use = gbit(o.r1);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_CMOVCC64:
        case IR_CMOVCC32:
            gp_use = gbit(o.r1) | gbit(o.r2);
            gp_def = gbit(o.r1);
            reads_flags = true;
            break;
        case IR_LEA_SIB:
            gp_use = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | gbit((uint8_t)(o.aux & 0xFFu));
            gp_def = gbit(o.r1);
            break;
        case IR_SETCC:
            gp_def = gbit(o.r2);
            reads_flags = true;
            break;
        case IR_JCC:
            reads_flags = true;
            break;
        case IR_CALL_SYM:
            gp_use = gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
            gp_def = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
            xmm_use = 0x00FFu;
            xmm_def = 0xFFFFu;
            writes_flags = true;
            break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                gp_use = 0xFFFFu;
                xmm_use = 0xFFFFu;
                reads_flags = true;
            } else {
                gp_use = gbit(o.r1) | gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
                gp_def = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
                xmm_use = 0x00FFu;
                xmm_def = 0xFFFFu;
                writes_flags = true;
            }
            break;
        case IR_REP_MOVSB:
            gp_use = gbit(RDI) | gbit(RSI) | gbit(RCX);
            gp_def = gbit(RDI) | gbit(RSI) | gbit(RCX);
            break;
        case IR_REP_STOSB:
            gp_use = gbit(RAX) | gbit(RDI) | gbit(RCX);
            gp_def = gbit(RDI) | gbit(RCX);
            break;
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            gp_use = gbit(o.r1) | gbit(o.r2);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_POPCNT32: case IR_POPCNT64:
            gp_use = gbit(o.r2);
            gp_def = gbit(o.r1);
            writes_flags = true;
            break;
        case IR_MOVSD_RR: case IR_MOVSS_RR:
        case IR_CVTSS2SD: case IR_CVTSD2SS:
            xmm_use = xbit(o.r2);
            xmm_def = xbit(o.r1);
            break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
            gp_use = gbit(o.r2);
            xmm_def = xbit(o.r1);
            break;
        case IR_MOVSD_MX: case IR_MOVSS_MX:
            gp_use = gbit(o.r1);
            xmm_use = xbit(o.r2);
            break;
        case IR_MOVQ_XR: case IR_MOVD_XR:
        case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            gp_use = gbit(o.r2);
            xmm_def = xbit(o.r1);
            break;
        case IR_MOVQ_RX: case IR_MOVD_RX:
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            xmm_use = xbit(o.r2);
            gp_def = gbit(o.r1);
            break;
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
            xmm_use = xbit(o.r1) | xbit(o.r2);
            xmm_def = xbit(o.r1);
            break;
        case IR_UCOMISD: case IR_UCOMISS:
            xmm_use = xbit(o.r1) | xbit(o.r2);
            writes_flags = true;
            break;
        case IR_PXOR_XX:
            xmm_use = (o.r1 == o.r2) ? 0u : (uint16_t)(xbit(o.r1) | xbit(o.r2));
            xmm_def = xbit(o.r1);
            break;
        case IR_XCHG_MR:
        case IR_LOCK_XADD_MR:
            gp_use = gbit(o.r1) | gbit(o.r2);
            gp_def = gbit(o.r1);
            writes_flags = (o.op == IR_LOCK_XADD_MR);
            break;
        case IR_LOCK_CMPXCHG_MR:
            gp_use = gbit(RAX) | gbit(o.r1) | gbit(o.r2);
            gp_def = gbit(RAX);
            writes_flags = true;
            break;
        case IR_LEA_TLS:
            gp_def = gbit(RAX) | gbit(o.r1);
            writes_flags = true;
            break;
        default:
            gp_use = 0xFFFFu;
            gp_def = 0xFFFFu;
            xmm_use = 0xFFFFu;
            xmm_def = 0xFFFFu;
            reads_flags = true;
            writes_flags = true;
            break;
    }
}

__device__ __forceinline__ bool is_ctrl_flow_op(uint8_t op) {
    return op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
           op == IR_UD2 || op == IR_CALL_SYM || op == IR_CALL_R64 ||
           op == IR_INLINE_ASM || op == IR_RAW_BYTES || op == IR_ASM_BARRIER;
}

__device__ __forceinline__ bool is_gp_zext32_producer(const IrOp& o, uint8_t& out_dst) {
    switch (o.op) {
        case IR_MOV_RR32: case IR_MOV_RI32: case IR_MOV_RM32:
        case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR32: case IR_IMUL_RRI32:
        case IR_NEG32: case IR_NOT32: case IR_BSWAP32:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_SHL_I32:  case IR_SHR_I32:  case IR_SAR_I32:
        case IR_ROL_I32:  case IR_ROR_I32:  case IR_ROL_CL32: case IR_ROR_CL32:
        case IR_POPCNT32: case IR_MOVD_RX:
            out_dst = o.r1;
            return true;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_comm_gp64(uint8_t op) {
    return op == IR_ADD_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 ||
           op == IR_XOR_RR64 || op == IR_IMUL_RR64;
}

__device__ __forceinline__ bool is_comm_gp32(uint8_t op) {
    return op == IR_ADD_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 ||
           op == IR_XOR_RR32 || op == IR_IMUL_RR32;
}

__device__ __forceinline__ bool is_unary_imm_gp64(const IrOp& o) {
    switch (o.op) {
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
        case IR_SHL_I64:  case IR_SHR_I64:  case IR_SAR_I64:  case IR_ROL_I64: case IR_ROR_I64:
        case IR_NEG64:    case IR_NOT64:    case IR_BSWAP64:
            return o.r1 == RAX;
        case IR_IMUL_RRI64:
            return o.r1 == RAX && o.r2 == RAX;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_unary_imm_gp32(const IrOp& o) {
    switch (o.op) {
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_SHL_I32:  case IR_SHR_I32:  case IR_SAR_I32:  case IR_ROL_I32: case IR_ROR_I32:
        case IR_NEG32:    case IR_NOT32:    case IR_BSWAP32:
            return o.r1 == RAX;
        case IR_IMUL_RRI32:
            return o.r1 == RAX && o.r2 == RAX;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_sd_binop(uint8_t op) {
    return op == IR_ADDSD || op == IR_SUBSD || op == IR_MULSD || op == IR_DIVSD;
}

__device__ __forceinline__ bool is_ss_binop(uint8_t op) {
    return op == IR_ADDSS || op == IR_SUBSS || op == IR_MULSS || op == IR_DIVSS;
}

__device__ __forceinline__ bool is_fp_comm(uint8_t op) {
    return op == IR_ADDSD || op == IR_MULSD || op == IR_ADDSS || op == IR_MULSS;
}

__device__ __forceinline__ bool is_nonneg_i32_producer(const IrOp& o, uint8_t& out_dst) {
    switch (o.op) {
        case IR_MOV_RI32:
        case IR_MOV_RI64:
            if (o.imm <= 0x7FFFFFFFULL) { out_dst = o.r1; return true; }
            return false;
        case IR_MOVZX_RM8:
        case IR_MOVZX_RM16:
        case IR_MOVZX_RR8:
        case IR_MOVZX_RR16:
        case IR_POPCNT32:
        case IR_POPCNT64:
            out_dst = o.r1;
            return true;
        case IR_SETCC:
            out_dst = o.r2;
            return true;
        case IR_SHR_I32:
            if (o.r2 >= 1u) { out_dst = o.r1; return true; }
            return false;
        case IR_AND_RI32:
        case IR_AND_RI64:
            if (o.imm <= 0x7FFFFFFFULL) { out_dst = o.r1; return true; }
            return false;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_gp_load_any(uint8_t op) {
    return op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
           op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16;
}

__device__ __forceinline__ bool is_gp_store_any(uint8_t op) {
    return op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8;
}

__device__ __forceinline__ bool is_gp_32_overwrite_only(const IrOp& o, uint8_t r) {
    switch (o.op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_SHL_I32:  case IR_SHR_I32:  case IR_SAR_I32:  case IR_ROL_I32: case IR_ROR_I32:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_ROL_CL32: case IR_ROR_CL32:
        case IR_NEG32:    case IR_NOT32:    case IR_BSWAP32:
            return o.r1 == r;
        case IR_IMUL_RRI32:
            return o.r1 == r && o.r2 == r;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_gp_32_read_only(const IrOp& o, uint8_t r) {
    switch (o.op) {
        case IR_CMP_RI32:
            return o.r1 == r;
        case IR_CMP_RR32: case IR_TEST_RR32:
            return o.r1 == r || o.r2 == r;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            return o.r2 == r && o.r1 != r;
        case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVZX_RR8: case IR_MOVSX_RR8:
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: case IR_IMUL_RRI32:
            return o.r2 == r;
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
        case IR_CMOVCC32:
            return o.r2 == r && o.r1 != r;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_gp64_2addr_alu(const IrOp& o, uint8_t rt, uint8_t dst) {
    switch (o.op) {
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
            return o.r1 == rt && o.r2 != rt && o.r2 != dst && o.r2 < 16u;
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
        case IR_SHL_I64:  case IR_SHR_I64:  case IR_SAR_I64:  case IR_ROL_I64: case IR_ROR_I64:
        case IR_NEG64:    case IR_NOT64:    case IR_BSWAP64:
            return o.r1 == rt;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_ROL_CL64: case IR_ROR_CL64:
            return o.r1 == rt && dst != RCX;
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_gp32_2addr_alu(const IrOp& o, uint8_t rt, uint8_t dst) {
    switch (o.op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
            return o.r1 == rt && o.r2 != rt && o.r2 != dst && o.r2 < 16u;
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_SHL_I32:  case IR_SHR_I32:  case IR_SAR_I32:  case IR_ROL_I32: case IR_ROR_I32:
        case IR_NEG32:    case IR_NOT32:    case IR_BSWAP32:
            return o.r1 == rt;
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_ROL_CL32: case IR_ROR_CL32:
            return o.r1 == rt && dst != RCX;
        default:
            return false;
    }
}

struct RaAbiInfo {
    uint16_t arg_gp;
    uint16_t arg_xmm;
    uint8_t  ret_rdx;
    uint8_t  ret_xmm1;
};

struct RaOpEff {
    uint16_t gu, gd, xu, xd, crg, crx;
};

// Compute conservative SysV ABI incoming parameter register masks & return-register flags for a function type.
__device__ __noinline__ RaAbiInfo regalloc_func_abi_info(
    const TuEnv& env,
    uint32_t ftid,
    uint32_t sym_id)
{
    static constexpr uint16_t ALL_ARG_GP =
        (uint16_t)((1u << RDI) | (1u << RSI) | (1u << RDX) | (1u << RCX) | (1u << R8) | (1u << R9));
    static constexpr uint8_t GP_ARG_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};

    RaAbiInfo res;
    res.arg_gp   = (uint16_t)(ALL_ARG_GP | (1u << RAX));
    res.arg_xmm  = 0x00FFu;
    res.ret_rdx  = 1u;
    res.ret_xmm1 = 1u;

    if (ftid >= env.num_types) return res;
    const TypeRec& ft = env.types[ftid];
    if (ft.kind != TY_FUNC) return res;

    // Return-value classification
    bool has_sret = false;
    if (ft.base < env.num_types) {
        const TypeRec& rt = env.types[ft.base];
        uint8_t rk = rt.kind;
        if (rk != TY_STRUCT && rk != TY_UNION && rk != TY_I128 && rk != TY_U128 && rk != TY_F80) {
            res.ret_rdx  = 0u;
            res.ret_xmm1 = 0u;
        } else if ((rk == TY_STRUCT || rk == TY_UNION) && rt.size > 16u) {
            has_sret     = true;
            res.ret_rdx  = 0u;
            res.ret_xmm1 = 0u;
        } else if (rk == TY_I128 || rk == TY_U128) {
            res.ret_rdx  = 1u;
            res.ret_xmm1 = 0u;
        }
    }

    if (ft.is_variadic) return res;
    if (sym_id < env.num_syms && (env.syms[sym_id].sym_flags & SYMF_KR_EMPTY) != 0u) return res;
    if (ft.members_count > 0u && (env.params == nullptr || ft.members_start + ft.members_count > env.num_params)) {
        return res;
    }

    uint32_t ngp = has_sret ? 1u : 0u;
    uint32_t nxmm = 0u;
    for (uint32_t p = 0u; p < ft.members_count; p++) {
        uint32_t ptid = env.params[ft.members_start + p].type_id;
        if (ptid >= env.num_types) { ngp = 6u; nxmm = 8u; break; }
        uint8_t pk = env.types[ptid].kind;
        if (pk == TY_VOID) continue;
        if (pk == TY_F32 || pk == TY_F64) {
            nxmm++;
        } else if (pk == TY_STRUCT || pk == TY_UNION || pk == TY_VA_LIST || pk == TY_F80) {
            ngp  += 2u;
            nxmm += 2u;
        } else if (pk == TY_I128 || pk == TY_U128) {
            ngp += 2u;
        } else {
            ngp++;
        }
        if (ngp >= 6u && nxmm >= 8u) break;
    }
    if (ngp > 6u) ngp = 6u;
    if (nxmm > 8u) nxmm = 8u;
    uint16_t gm = 0u;
    for (uint32_t k = 0u; k < ngp; k++) gm |= (uint16_t)(1u << GP_ARG_REGS[k]);
    res.arg_gp  = gm;
    res.arg_xmm = (nxmm == 0u) ? 0u : (uint16_t)((1u << nxmm) - 1u);
    return res;
}

__device__ __noinline__ RaOpEff regalloc_op_effects_exact(
    const IrOp& o,
    const TuEnv& env,
    bool func_ret_rdx,
    bool func_ret_xmm1)
{
    RaOpEff e{0u, 0u, 0u, 0u, 0u, 0u};
    bool wf = false, rf = false;
    regalloc_op_effects(o, e.gu, e.gd, e.xu, e.xd, wf, rf);
    if (o.op == IR_RET || o.op == IR_LEAVE) {
        if (!func_ret_rdx)  e.gu &= (uint16_t)~(1u << RDX);
        if (!func_ret_xmm1) e.xu &= (uint16_t)~(1u << XMM1);
    } else if (o.op == IR_CALL_SYM) {
        uint32_t sid = (uint32_t)o.imm;
        RaAbiInfo ai;
        ai.arg_gp   = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) | (1u << RCX) | (1u << R8) | (1u << R9));
        ai.arg_xmm  = 0x00FFu;
        ai.ret_rdx  = 1u;
        ai.ret_xmm1 = 1u;
        if (sid < env.num_syms) {
            ai = regalloc_func_abi_info(env, env.syms[sid].type_id, sid);
        }
        e.gu  = (uint16_t)(ai.arg_gp | (1u << RSP));
        e.xu  = ai.arg_xmm;
        e.crg = (uint16_t)((1u << RAX) | (ai.ret_rdx ? (1u << RDX) : 0u));
        e.crx = (uint16_t)((1u << XMM0) | (ai.ret_xmm1 ? (1u << XMM1) : 0u));
    } else if (o.op == IR_CALL_R64 && o.r2 == 0u) {
        e.crg = (uint16_t)((1u << RAX) | (1u << RDX));
        e.crx = (uint16_t)((1u << XMM0) | (1u << XMM1));
    }
    return e;
}

__device__ inline void opt_regalloc_warp(
    uint32_t jid,
    uint32_t lane,
    OptWarpSmem& ws,
    RegAllocWarpScratch& gws,
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    OptTraceRec* __restrict__ d_opt_tr = nullptr)
{
    (void)d_src;
    if (d_jobs[jid].func_flags & 512u) return; // FJ_ICF_DUP: canonical representative optimizes shared IR
    uint64_t t_all = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    IrFuncMeta& fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    IrOp* ops = d_ir_arena + fm.ir_off;
    const TuEnv& env = d_envs[d_jobs[jid].tu_id];

    // True -O0 unoptimized baseline: preserve only segment prefix bits required by x86 lowering,
    // skip all peephole fusion and callee-saved register promotion!
    if (cf_is_opt_o0(env.compile_flags)) {
        for (uint32_t i = lane; i < n; i += 32u) {
            ops[i].flags &= 0x30u;
        }
        if (lane == 0u) {
            fm.used_callee_mask = 0u;
            fm.callee_save_base = 0;
        }
        return;
    }
    if (n < 4) return;

    const bool is_o2 = (cf_opt_level(env.compile_flags) >= 2u);
    const uint32_t lshift = (n <= 4096u) ? 3u : ((n <= 16384u) ? 5u : ((n <= 32768u) ? 6u : 7u));

    uint64_t t_s0 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    if (is_o2) {
        for (uint32_t s = lane; s < 512u; s += 32u) ws.loop_arr[s] = 0u;
    } else {
        ws.loop_arr[lane]      = 0u;
        ws.loop_arr[lane + 32] = 0u;
        for (uint32_t s = lane; s < 256u; s += 32u) {
            ws.ht_disp[s]     = 0;
            ws.ht_state[s]    = 0u;
            ws.ht_lea_span[s] = 0;
            ws.ht_span[s]     = 0u;
        }
    }
    if (lane == 0) {
        ws.n_leas = 0u; ws.lea_ovf = 0u; ws.ht_count = 0u; ws.ht_ovf = 0u;
        ws.n_back = 0u; ws.back_ovf = 0u; ws.ovf_back_lo = 0xFFFFFFFFu; ws.ovf_back_hi = 0u;
        ws.n_jmps = 0u; ws.jmp_ovf = 0u;
        ws.n_used_slots = 0u;
    }

    // Step 0a (32-lane coalesced): clear flags, detect inline-asm/barrier, setjmp, and call-free status
    constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
    constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
    constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
    uint32_t my_asm = 0u, my_sj = 0u, my_call = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        ops[i].flags &= 0x30u; // preserve segment prefix bits (4..5)
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) {
            my_asm = 1u;
            my_call = 1u;
        } else if (op == IR_LEA_TLS) {
            my_call = 1u;
        } else if ((op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u)) {
            my_sj = 1u;
            my_call = 1u;
        } else if (op == IR_CALL_R64) {
            my_call = 1u;
        } else if (op == IR_CALL_SYM) {
            my_call = 1u;
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms) {
                uint64_t nh = env.syms[sid].name_hash;
                if (nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP) my_sj = 1u;
            }
        }
    }
    bool has_asm         = (__any_sync(0xFFFFFFFFu, my_asm) != 0);
    bool has_setjmp      = (__any_sync(0xFFFFFFFFu, my_sj) != 0);
    bool has_call_or_asm = (__any_sync(0xFFFFFFFFu, my_call) != 0);
    __syncwarp();

    // Step 0b (32-lane coalesced): mark branch targets (bit 0), loop-bucket depth, & all/backward edges
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) ops[tgt].flags |= 1u;
            if (is_o2 && !has_asm && !has_setjmp && tgt < n) {
                uint32_t ji = atomicAdd(&ws.n_jmps, 1u);
                if (ji < RA_JMP_MAX) {
                    gws.jmp_src[ji] = i;
                    gws.jmp_tgt[ji] = tgt;
                } else {
                    atomicOr(&ws.jmp_ovf, 1u);
                }
            }
            if (!has_asm && !has_setjmp && tgt <= i) {
                if (is_o2) {
                    uint32_t bi = atomicAdd(&ws.n_back, 1u);
                    if (bi < RA_BACK_MAX) {
                        gws.back_lo[bi] = tgt;
                        gws.back_hi[bi] = i;
                    } else {
                        atomicOr(&ws.back_ovf, 1u);
                        atomicMin(&ws.ovf_back_lo, tgt);
                        atomicMax(&ws.ovf_back_hi, i);
                    }
                    if (tgt < i && i - tgt <= 32768u) {
                        uint32_t b0 = tgt >> lshift;
                        uint32_t b1 = i >> lshift;
                        if (b0 < 512u) {
                            if (b1 >= 512u) b1 = 511u;
                            for (uint32_t b = b0; b <= b1; b++) {
                                atomicAdd(&ws.loop_arr[b], 1u);
                            }
                        }
                    }
                } else if (tgt < i && i - tgt <= 2048u) {
                    uint32_t b0 = tgt >> 6;
                    uint32_t b1 = i >> 6;
                    if (b1 >= 2048u) b1 = 2047u;
                    for (uint32_t b = b0; b <= b1; b++) {
                        atomicOr(&ws.loop_arr[b >> 5], 1u << (b & 31u));
                    }
                }
            }
        } else if (op == IR_LEA && ops[i].r2 == 255u) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) ops[tgt].flags |= 1u;
        }
    }
    __syncwarp();
    if (has_asm) return;

    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0; };
    uint64_t t_s1 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Step 1 (32-lane L1-tiled chunk-parallel): Peephole Push/Pop & Assignment Fusion + Compare-Branch Fusion
    uint32_t tile_stride = (n < 256u) ? n : (32u * 256u);
    uint32_t lane_chunk  = (n < 256u) ? n : 256u;
    for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
        uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
        uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
        for (uint32_t i = c_s; i < c_e; i++) {
            uint8_t op = ops[i].op;
            if ((ops[i].flags & 0x30u) != 0) continue;
            if (op != IR_PUSH && op != IR_LEA && op != IR_ADD_RI64 && op != IR_SUB_RI64 && op != IR_MOV_RR64 &&
                op != IR_CMP_RR64 && op != IR_CMP_RR32 && op != IR_CMP_RI64 && op != IR_CMP_RI32) continue;

            // 1A: Eliminate ADD_RI64 r, 0 / SUB_RI64 r, 0 / MOV_RR r, r
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && ops[i].imm == 0) {
                ops[i].op = IR_NOP; continue;
            }
            if (op == IR_MOV_RR64 && ops[i].r1 == ops[i].r2) {
                ops[i].op = IR_NOP; continue;
            }

            // 1B: Direct Local Assignment Fusion
            if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                ops[i+1].op == IR_PUSH && ops[i+1].r1 == RAX &&
                ops[i+3].op == IR_POP  && ops[i+3].r1 == RCX &&
                (ops[i+4].op == IR_MOV_MR64 || ops[i+4].op == IR_MOV_MR32 || ops[i+4].op == IR_MOV_MR16 || ops[i+4].op == IR_MOV_MR8) &&
                (ops[i+4].flags & 0x30u) == 0 &&
                ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && ops[i+4].imm == 0)
            {
                uint8_t mid = ops[i+2].op;
                bool safe_mid = (mid == IR_MOV_RI64 || mid == IR_MOV_RI32 || mid == IR_MOV_RM64 ||
                                 mid == IR_MOV_RM32 || mid == IR_MOVSXD_RM || mid == IR_MOVZX_RM8 ||
                                 mid == IR_MOVSX_RM8 || mid == IR_MOVZX_RM16 || mid == IR_MOVSX_RM16 ||
                                 mid == IR_LEA || mid == IR_LEA_RIP_RELOC || mid == IR_MOV_RIP_GOT || mid == IR_MOV_SYM_32S);
                if (safe_mid && ops[i+2].r1 == RAX) {
                    uint64_t disp = ops[i].imm;
                    ops[i].op = IR_NOP;
                    ops[i+1].op = IR_NOP;
                    ops[i+3].op = IR_NOP;
                    ops[i+4].r1 = RBP;
                    ops[i+4].imm = disp;
                    continue;
                }
            }

            // 1C: Binary Push/Pop Elimination + Immediate-RHS ALU Fusion
            if (op == IR_PUSH && ops[i].r1 == RAX && i + 3 < c_e &&
                !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+2].op == IR_POP && ops[i+2].r1 == RCX)
            {
                uint8_t m = ops[i+1].op;
                bool simple_load = (m == IR_MOV_RI64 || m == IR_MOV_RI32 ||
                                    ((m == IR_MOV_RM64 || m == IR_MOV_RM32 || m == IR_MOVSXD_RM ||
                                      m == IR_MOVSX_RM8 || m == IR_MOVZX_RM8 || m == IR_MOVSX_RM16 || m == IR_MOVZX_RM16) &&
                                     ops[i+1].r2 == RBP && (ops[i+1].flags & 0x30u) == 0));
                uint8_t alu = ops[i+3].op;
                if (simple_load && ops[i+1].r1 == RAX) {
                    uint8_t fl3 = ops[i+3].flags;
                    ops[i] = {IR_MOV_RR64, RCX, RAX, ops[i].flags, 0, 0};
                    ops[i+2].op = IR_NOP;
                    if ((m == IR_MOV_RI64 || m == IR_MOV_RI32) &&
                        (int64_t)ops[i+1].imm >= -2147483648LL && (int64_t)ops[i+1].imm <= 2147483647LL) {
                        uint64_t imm = ops[i+1].imm;
                        if (alu == IR_CMP_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_CMP_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_CMP_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_IMUL_RR64 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_IMUL_RRI64, RAX, RAX, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR64 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR64 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI64, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_ADD_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_ADD_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_AND_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_AND_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_OR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_OR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_XOR_RR32 && ops[i+3].r1 == RAX && ops[i+3].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3] = {IR_XOR_RI32, RAX, 0, fl3, 0, imm};
                        } else if (alu == IR_SUB_RR32 && ops[i+3].r1 == RCX && ops[i+3].r2 == RAX &&
                                   i + 4 < c_e && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR32 &&
                                   ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                            ops[i+3] = {IR_SUB_RI32, RAX, 0, fl3, 0, imm};
                        } else if (imm < 64 && alu == IR_MOV_RR64 && ops[i+3].r1 == RDX && ops[i+3].r2 == RAX &&
                                   i + 6 < c_e && !is_tgt_c(i+4) && !is_tgt_c(i+5) && !is_tgt_c(i+6) &&
                                   ops[i+4].op == IR_MOV_RR64 && ops[i+4].r1 == RAX && ops[i+4].r2 == RCX &&
                                   ops[i+5].op == IR_MOV_RR64 && ops[i+5].r1 == RCX && ops[i+5].r2 == RDX &&
                                   (ops[i+6].op == IR_SHL_CL64 || ops[i+6].op == IR_SHR_CL64 || ops[i+6].op == IR_SAR_CL64) &&
                                   ops[i+6].r1 == RAX) {
                            uint8_t sh_op = (ops[i+6].op == IR_SHL_CL64) ? IR_SHL_I64 :
                                            (ops[i+6].op == IR_SHR_CL64) ? IR_SHR_I64 : IR_SAR_I64;
                            uint8_t fl6 = ops[i+6].flags;
                            ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                            ops[i+3].op = IR_NOP; ops[i+4].op = IR_NOP; ops[i+5].op = IR_NOP;
                            ops[i+6] = {sh_op, RAX, (uint8_t)imm, fl6, 0, 0};
                        }
                    }
                    continue;
                }
            }

            // 1D: Compare + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops)
            if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) &&
                i + 3 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                ops[i+1].op == IR_SETCC && ops[i+1].r2 == RAX &&
                ops[i+2].op == IR_TEST_RR64 && ops[i+2].r1 == RAX && ops[i+2].r2 == RAX &&
                ops[i+3].op == IR_JCC && (ops[i+3].r1 == CC_E || ops[i+3].r1 == CC_NE))
            {
                uint8_t cc = ops[i+1].r1;
                if (ops[i+3].r1 == CC_E) cc ^= 1;
                ops[i].flags |= 4u;
                ops[i+1].op = IR_NOP;
                ops[i+2].op = IR_NOP;
                ops[i+3].r1 = cc;
                continue;
            }
        }
    }
    __syncwarp();

    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    static const uint32_t W_TBL[7] = {1u, 16u, 128u, 1024u, 4096u, 16384u, 65536u};

    // =========================================================================
    // -O1 PATH: 100% UNCHANGED ORIGINAL TOP-5 CALLEE-SAVED PROMOTION & STEP 3
    // =========================================================================
    if (!is_o2) {
        if (has_setjmp) return;
        uint64_t t_s2cand = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

        auto ht_find_or_add = [&](int32_t d) -> int {
            uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & 255u;
            for (uint32_t step = 0; step < 16u; step++) {
                uint32_t p = (h + step) & 255u;
                int32_t prev = atomicCAS(&ws.ht_disp[p], 0, d);
                if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return (int)p; }
                if (prev == d) return (int)p;
            }
            return -1;
        };

        const uint32_t u_cap = 65000u;
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            uint8_t op = o.op;
            if (op == IR_NOP || (o.flags & 0x30u) != 0) continue;
            int32_t d = (int32_t)(int64_t)o.imm;
            if (d >= 0) continue;
            uint8_t req_k = 0;
            int32_t lea_sp = 0;
            uint32_t acc_span = 0u;
            if (op == IR_LEA && o.r2 == RBP) {
                req_k = 255;
                lea_sp = o.aux ? (int32_t)o.aux : 1024;
            } else if (op == IR_MOV_RM64 && o.r2 == RBP) { req_k = 1; acc_span = 8u; }
            else if (op == IR_MOV_MR64 && o.r1 == RBP)   { req_k = 1; acc_span = 8u; }
            else if (op == IR_MOVSXD_RM && o.r2 == RBP)  { req_k = 2; acc_span = 4u; }
            else if (op == IR_MOV_RM32 && o.r2 == RBP)   { req_k = 3; acc_span = 4u; }
            else if (op == IR_MOV_MR32 && o.r1 == RBP)   { req_k = 4; acc_span = 4u; }
            else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8) && o.r2 == RBP)   { req_k = 255; acc_span = 1u; }
            else if ((op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) && o.r2 == RBP) { req_k = 255; acc_span = 2u; }
            else if (op == IR_MOVSD_XM && o.r2 == RBP)   { req_k = 255; acc_span = 8u; }
            else if (op == IR_MOVSS_XM && o.r2 == RBP)   { req_k = 255; acc_span = 4u; }
            else if (op == IR_MOV_MR8 && o.r1 == RBP)    { req_k = 255; acc_span = 1u; }
            else if (op == IR_MOV_MR16 && o.r1 == RBP)   { req_k = 255; acc_span = 2u; }
            else if (op == IR_MOVSD_MX && o.r1 == RBP)   { req_k = 255; acc_span = 8u; }
            else if (op == IR_MOVSS_MX && o.r1 == RBP)   { req_k = 255; acc_span = 4u; }
            else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                req_k = 255;
                acc_span = o.aux ? (uint32_t)o.aux : 8u;
            }
            else continue;

            int slot = ht_find_or_add(d);
            if (lea_sp > 0) {
                if (slot >= 0) {
                    atomicMax(&ws.ht_lea_span[slot], lea_sp);
                    atomicOr(&ws.ht_state[slot], 255u << 24);
                } else {
                    atomicOr(&ws.lea_ovf, 1u);
                }
                continue;
            }
            if (slot < 0) {
                atomicOr(&ws.ht_ovf, 1u);
                continue;
            }
            atomicMax(&ws.ht_span[slot], acc_span);
            uint32_t b = i >> 6;
            uint32_t w = (b < 2048u && (ws.loop_arr[b >> 5] & (1u << (b & 31u)))) ? 8u : 1u;
            uint32_t old = atomicOr(&ws.ht_state[slot], 0u);
            while (true) {
                uint8_t cur_k = (uint8_t)(old >> 24);
                uint32_t cur_u = old & 0x00FFFFFFu;
                uint8_t new_k = cur_k;
                if (cur_k == 255u || req_k == 255u) new_k = 255u;
                else if (cur_k == 0u) new_k = req_k;
                else if (cur_k == 4u && (req_k == 2u || req_k == 3u)) new_k = req_k;
                else if (req_k == 4u && (cur_k == 2u || cur_k == 3u)) new_k = cur_k;
                else if (cur_k != req_k) new_k = 255u;
                uint32_t new_u = (new_k == 255u) ? 0u : ((cur_u + w > u_cap) ? u_cap : (cur_u + w));
                uint32_t nv = ((uint32_t)new_k << 24) | new_u;
                if (nv == old) break;
                uint32_t prev = atomicCAS(&ws.ht_state[slot], old, nv);
                if (prev == old) break;
                old = prev;
            }
        }
        __syncwarp();
        if (ws.ht_ovf != 0u) return;

        uint64_t t_s2lea = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
        if (ws.lea_ovf == 0u) {
            for (uint32_t s = lane; s < 256u; s += 32u) {
                int32_t sp = ws.ht_lea_span[s];
                if (sp > 0) {
                    uint32_t li = atomicAdd(&ws.n_leas, 1u);
                    if (li < 128u) {
                        ws.lea_disp[li] = ws.ht_disp[s];
                        ws.lea_span[li] = sp;
                    } else {
                        atomicOr(&ws.lea_ovf, 1u);
                    }
                }
            }
            __syncwarp();
            if (ws.lea_ovf == 0u) {
                uint32_t nleas = ws.n_leas;
                if (nleas > 0u) {
                    for (uint32_t s = lane; s < 256u; s += 32u) {
                        int32_t cd = ws.ht_disp[s];
                        if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
                            int32_t cspan = ws.ht_span[s] ? (int32_t)ws.ht_span[s] : 8;
                            for (uint32_t l = 0; l < nleas; l++) {
                                if (cd < ws.lea_disp[l] + ws.lea_span[l] && cd + cspan > ws.lea_disp[l]) {
                                    ws.ht_state[s] = (255u << 24);
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (ws.lea_ovf != 0u) {
            for (uint32_t i = lane; i < n; i += 32u) {
                IrOp o = ops[i];
                if (o.op == IR_LEA && o.r2 == RBP) {
                    int32_t bd = (int32_t)(int64_t)o.imm;
                    if (bd < 0) {
                        int32_t span = o.aux ? (int32_t)o.aux : 1024;
                        for (uint32_t s = 0; s < 256u; s++) {
                            int32_t cd = ws.ht_disp[s];
                            int32_t cspan = ws.ht_span[s] ? (int32_t)ws.ht_span[s] : 8;
                            if (cd < 0 && cd < bd + span && cd + cspan > bd) {
                                atomicOr(&ws.ht_state[s], 255u << 24);
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        for (uint32_t s = lane; s < 256u; s += 32u) {
            int32_t cd = ws.ht_disp[s];
            if (cd < 0 && (ws.ht_state[s] >> 24) != 255u) {
                int32_t cspan = ws.ht_span[s] ? (int32_t)ws.ht_span[s] : 8;
                for (uint32_t t = 0; t < 256u; t++) {
                    if (t == s) continue;
                    int32_t od = ws.ht_disp[t];
                    if (od < 0) {
                        int32_t ospan = (int32_t)ws.ht_span[t];
                        if (ospan > 0 && cd < od + ospan && od < cd + cspan) {
                            ws.ht_state[s] = (255u << 24);
                            break;
                        }
                    }
                }
            }
        }
        __syncwarp();

        uint64_t t_s2rew = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
        int32_t prom_disp[5];
        uint8_t prom_kind[5];
        int nprom = 0;

        for (int r = 0; r < 5; r++) {
            uint32_t best_u = 1u;
            int32_t  best_s = -1;
            for (uint32_t s = lane; s < 256u; s += 32u) {
                if (ws.ht_disp[s] < 0) {
                    uint32_t st = ws.ht_state[s];
                    uint8_t k = (uint8_t)(st >> 24);
                    uint32_t u = st & 0x00FFFFFFu;
                    if (k >= 1u && k <= 3u && u > best_u) {
                        best_u = u;
                        best_s = (int32_t)s;
                    }
                }
            }
            for (int off = 16; off > 0; off >>= 1) {
                uint32_t ou = __shfl_xor_sync(0xFFFFFFFFu, best_u, off);
                int32_t  os = __shfl_xor_sync(0xFFFFFFFFu, best_s, off);
                if (os >= 0 && (best_s < 0 || ou > best_u || (ou == best_u && os < best_s))) {
                    best_u = ou;
                    best_s = os;
                }
            }
            if (best_s < 0) break;
            prom_disp[nprom] = ws.ht_disp[best_s];
            prom_kind[nprom] = (uint8_t)(ws.ht_state[best_s] >> 24);
            __syncwarp();
            if (lane == 0) ws.ht_state[best_s] = (254u << 24);
            __syncwarp();
            nprom++;
        }

        if (nprom == 0) {
            if (d_opt_tr && lane == 0) {
                uint64_t t_end = clock64();
                uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
                if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
                    d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
                    d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
                    d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
                    d_opt_tr->s2_setjmp_kclk = 0u;
                    d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
                    d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
                    d_opt_tr->s2_rew_kclk = 0u; d_opt_tr->s3_kclk = 0u; d_opt_tr->nc = ws.n_leas;
                }
            }
            return;
        }

        uint32_t used_mask = 0u;
        if (lane == 0) {
            for (uint32_t i = 0; i < 8u && i < n; i++) {
                if (ops[i].op == IR_PROLOGUE_SUB_RSP) {
                    uint32_t orig_frame = (uint32_t)ops[i].imm;
                    uint32_t save_bytes = ((uint32_t)nprom * 8u + 15u) & ~15u;
                    ops[i].imm = orig_frame + save_bytes;
                    fm.callee_save_base = -(int32_t)(orig_frame + 8);
                    used_mask = (1u << nprom) - 1u;
                    fm.used_callee_mask = (uint8_t)used_mask;
                    break;
                }
            }
        }
        used_mask = __shfl_sync(0xFFFFFFFFu, used_mask, 0);
        if (used_mask == 0u) return;

        // Step 2D (32-lane coalesced): Rewrite promoted local accesses
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            uint8_t op = o.op;
            if ((o.flags & 0x30u) != 0) continue;
            if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
                int32_t d = (int32_t)(int64_t)o.imm;
                for (int r = 0; r < nprom; r++) {
                    if (prom_disp[r] == d) {
                        uint8_t preg = CALLEE_REGS[r];
                        if (op == IR_MOV_RM64) ops[i] = {IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                        else if (op == IR_MOVSXD_RM) ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                        else ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                        break;
                    }
                }
            } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
                int32_t d = (int32_t)(int64_t)o.imm;
                for (int r = 0; r < nprom; r++) {
                    if (prom_disp[r] == d) {
                        uint8_t preg = CALLEE_REGS[r];
                        if (op == IR_MOV_MR64) ops[i] = {IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                        else if (prom_kind[r] == 2) ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                        else ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                        break;
                    }
                }
            }
        }
        __syncwarp();

        uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
        // Step 3 (32-lane L1-tiled chunk-parallel): Original Post-RegAlloc Peephole Pass
        auto is_prom_reg = [](uint8_t r) -> bool {
            return r == RBX || r == R12 || r == R13 || r == R14 || r == R15;
        };
        auto is_load_from_prom = [&](const IrOp& o) -> bool {
            return (o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) &&
                   o.r1 == RAX && is_prom_reg(o.r2);
        };
        for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
            uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
            uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
            for (uint32_t i = c_s; i < c_e; i++) {
                uint8_t op = ops[i].op;
                if ((ops[i].flags & 0x30u) != 0) continue;
                if (op != IR_MOV_RR64 && op != IR_MOV_RR32 && op != IR_MOVSXD_RR) continue;

                // 3A: Store-reload / copy-back elimination
                if (i + 1 < c_e && !is_tgt_c(i+1) &&
                    ((op == IR_MOV_RR64 && ops[i+1].op == IR_MOV_RR64) ||
                     (op == IR_MOV_RR32 && ops[i+1].op == IR_MOV_RR32)) &&
                    ops[i].r1 == ops[i+1].r2 && ops[i].r2 == ops[i+1].r1) {
                    ops[i+1].op = IR_NOP;
                    continue;
                }

                // 3B: MOV RAX, p; CMP_RI64/32 RAX, imm (flags&4) -> CMP_RI p, imm
                if (is_load_from_prom(ops[i]) && i + 1 < c_e && !is_tgt_c(i+1) &&
                    (ops[i+1].op == IR_CMP_RI64 || ops[i+1].op == IR_CMP_RI32) &&
                    ops[i+1].r1 == RAX && (ops[i+1].flags & 4u)) {
                    uint8_t p = ops[i].r2;
                    ops[i].op = IR_NOP;
                    ops[i+1].r1 = p;
                    continue;
                }

                // 3C/3D: Promoted-register binary compare/ALU fusion
                if (is_load_from_prom(ops[i]) && i + 4 < c_e &&
                    !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) &&
                    ops[i+1].op == IR_MOV_RR64 && ops[i+1].r1 == RCX && ops[i+1].r2 == RAX &&
                    is_load_from_prom(ops[i+2]) && ops[i+3].op == IR_NOP) {
                    uint8_t p1 = ops[i].r2;
                    uint8_t p2 = ops[i+2].r2;
                    uint8_t op4 = ops[i+4].op;
                    if ((op4 == IR_CMP_RR64 || op4 == IR_CMP_RR32) &&
                        ops[i+4].r1 == RCX && ops[i+4].r2 == RAX && (ops[i+4].flags & 4u)) {
                        ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP;
                        ops[i+4].r1 = p1; ops[i+4].r2 = p2;
                        continue;
                    }
                    if ((op4 == IR_ADD_RR64 || op4 == IR_ADD_RR32 || op4 == IR_AND_RR64 || op4 == IR_AND_RR32 ||
                         op4 == IR_OR_RR64  || op4 == IR_OR_RR32  || op4 == IR_XOR_RR64 || op4 == IR_XOR_RR32 ||
                         op4 == IR_IMUL_RR64 || op4 == IR_IMUL_RR32) &&
                        ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                        ops[i].op = IR_NOP; ops[i+1].op = IR_NOP;
                        ops[i+4].r2 = p1;
                        continue;
                    }
                    if (i + 5 < c_e && !is_tgt_c(i+5) &&
                        ((op4 == IR_SUB_RR64 && ops[i+5].op == IR_MOV_RR64) ||
                         (op4 == IR_SUB_RR32 && ops[i+5].op == IR_MOV_RR32)) &&
                        ops[i+4].r1 == RCX && ops[i+4].r2 == RAX &&
                        ops[i+5].r1 == RAX && ops[i+5].r2 == RCX) {
                        ops[i+1].op = IR_NOP; ops[i+2].op = IR_NOP; ops[i+5].op = IR_NOP;
                        ops[i+4].r1 = RAX; ops[i+4].r2 = p2;
                        continue;
                    }
                }

                // 3E: Direct in-place promoted-register update
                if (op == IR_MOV_RR64 && ops[i].r1 == RAX && is_prom_reg(ops[i].r2) &&
                    i + 2 < c_e && !is_tgt_c(i+1) && !is_tgt_c(i+2) &&
                    (ops[i+1].op == IR_ADD_RI64 || ops[i+1].op == IR_SUB_RI64) && ops[i+1].r1 == RAX &&
                    ops[i+2].op == IR_MOV_RR64 && ops[i+2].r1 == ops[i].r2 && ops[i+2].r2 == RAX) {
                    uint8_t p = ops[i].r2;
                    uint8_t aop = ops[i+1].op;
                    uint64_t imm = ops[i+1].imm;
                    ops[i]   = {aop, p, 0, ops[i].flags, 0, imm};
                    ops[i+1] = {IR_MOV_RR64, RAX, p, 0, 0, 0};
                    ops[i+2].op = IR_NOP;
                    continue;
                }
            }
        }
        __syncwarp();
        if (d_opt_tr && lane == 0) {
            uint64_t t_end = clock64();
            uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
            if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
                d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
                d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
                d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
                d_opt_tr->s2_setjmp_kclk = 0u;
                d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
                d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
                d_opt_tr->s2_rew_kclk = (uint32_t)((t_s3 - t_s2rew) >> 10);
                d_opt_tr->s3_kclk = (uint32_t)((t_end - t_s3) >> 10);
                d_opt_tr->nc = ws.n_leas;
            }
        }
        return;
    }

    // =========================================================================
    // -O2/-O3 PATH: LIVE-INTERVAL LINEAR-SCAN REGISTER ALLOCATOR (UP TO 256
    //               PACKED GP+XMM INTERVALS, CALL-FREE CALLER-SAVED PROMOTION,
    //               MEGA-FUNCTION SUPPORT <= 65,536 IR OPS) & 2-ADDRESS COALESCER
    // =========================================================================

    uint64_t t_s2cand = (d_opt_tr && lane == 0) ? clock64() : 0ULL;
    uint64_t t_s2lea  = t_s2cand;
    uint64_t t_s2rew  = t_s2cand;

    // Function SysV ABI masks (used by BOTH live-interval liveness AND Step 3 deadness at RET/LEAVE!)
    uint16_t func_entry_gp = 0u, func_entry_xmm = 0u;
    bool func_ret_rdx = true, func_ret_xmm1 = true;
    if (lane == 0u) {
        RaAbiInfo ai = regalloc_func_abi_info(env, d_jobs[jid].type_id, d_jobs[jid].sym_id);
        func_entry_gp  = ai.arg_gp;
        func_entry_xmm = ai.arg_xmm;
        func_ret_rdx   = (ai.ret_rdx != 0u);
        func_ret_xmm1  = (ai.ret_xmm1 != 0u);
    }
    func_entry_gp  = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)func_entry_gp, 0);
    func_entry_xmm = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)func_entry_xmm, 0);
    func_ret_rdx   = (__shfl_sync(0xFFFFFFFFu, func_ret_rdx ? 1u : 0u, 0) != 0u);
    func_ret_xmm1  = (__shfl_sync(0xFFFFFFFFu, func_ret_xmm1 ? 1u : 0u, 0) != 0u);

    // Step 3 per-register uniform promoted kind lookup (stored in gws.uniform_pk[0..15] to avoid local stack!)
    uint32_t prom_gp_mask = 0u; // bit r = 1 iff register r holds ONLY uniform kind 1/2/3 promoted slots
    if (lane < 16u) gws.uniform_pk[lane] = 0u;
    __syncwarp();

    // Run live-interval register allocation when no setjmp/computed-goto and n <= 65536
    if (!has_setjmp && n <= 65536u) {
        // Dynamic hash table capacity scaled to function size (zero overhead on small funcs, mega-func ready!)
        const uint32_t ht_cap = (n <= 512u) ? 256u : ((n <= 2048u) ? 512u : ((n <= 8192u) ? 1024u : RA_HT_MAX));
        const uint32_t ht_mask = ht_cap - 1u;
        const uint32_t ht_probe = (ht_cap <= 512u) ? 32u : 128u;

        // Dynamic bucket shift so num_bkts <= RA_BKT_MAX (1024): exact per-op for n <= 1024!
        uint32_t bshift = 0u;
        while (((n - 1u) >> bshift) >= RA_BKT_MAX) bshift++;
        const uint32_t num_bkts = ((n - 1u) >> bshift) + 1u;

        for (uint32_t s = lane; s < ht_cap; s += 32u) {
            gws.ht_disp[s]     = 0;
            gws.ht_state[s]    = 0u;
            gws.ht_lea_span[s] = 0;
            gws.ht_span[s]     = 0u;
            gws.ht_first_pc[s] = 0xFFFFFFFFu;
            gws.ht_last_pc[s]  = 0u;
            gws.ht_prom_idx[s] = 0xFFFFu;
        }
        __syncwarp();

        auto ght_find_or_add = [&](int32_t d) -> int {
            uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & ht_mask;
            for (uint32_t step = 0u; step < ht_probe; step++) {
                uint32_t p = (h + step) & ht_mask;
                int32_t prev = atomicCAS(&gws.ht_disp[p], 0, d);
                if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return (int)p; }
                if (prev == d) return (int)p;
            }
            return -1;
        };
        auto ght_find = [&](int32_t d) -> int {
            uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & ht_mask;
            for (uint32_t step = 0u; step < ht_probe; step++) {
                uint32_t p = (h + step) & ht_mask;
                int32_t v = gws.ht_disp[p];
                if (v == d) return (int)p;
                if (v == 0) return -1;
            }
            return -1;
        };

        // Step 2A-O2 (32-lane coalesced): Collect stack slots, [first_pc, last_pc], loop-weighted scores, & LEAs
        const uint32_t u_cap = 0x00F00000u;
        for (uint32_t i = lane; i < n; i += 32u) {
            IrOp o = ops[i];
            uint8_t op = o.op;
            if (op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
            int32_t d = (int32_t)(int64_t)o.imm;
            if (d >= 0) continue;

            uint8_t req_m = 0u;
            int32_t lea_sp = 0;
            uint32_t acc_span = 0u;
            if (op == IR_LEA && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                lea_sp = o.aux ? (int32_t)o.aux : 1024;
            } else if (op == IR_LEA_SIB && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                lea_sp = -d;
            } else if (op == IR_MOV_RM64 && o.r2 == RBP) { req_m = RA_ACC_RM64; acc_span = 8u; }
            else if (op == IR_MOV_MR64 && o.r1 == RBP)   { req_m = RA_ACC_MR64; acc_span = 8u; }
            else if (op == IR_MOVSXD_RM && o.r2 == RBP)  { req_m = RA_ACC_SX32; acc_span = 4u; }
            else if (op == IR_MOV_RM32 && o.r2 == RBP)   { req_m = RA_ACC_RM32; acc_span = 4u; }
            else if (op == IR_MOV_MR32 && o.r1 == RBP)   { req_m = RA_ACC_MR32; acc_span = 4u; }
            else if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8) && o.r2 == RBP)   { req_m = RA_ACC_BAD; acc_span = 1u; }
            else if ((op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) && o.r2 == RBP) { req_m = RA_ACC_BAD; acc_span = 2u; }
            else if (op == IR_MOVSD_XM && o.r2 == RBP)   { req_m = RA_ACC_F64; acc_span = 8u; }
            else if (op == IR_MOVSS_XM && o.r2 == RBP)   { req_m = RA_ACC_F32; acc_span = 4u; }
            else if (op == IR_MOV_MR8 && o.r1 == RBP)    { req_m = RA_ACC_BAD; acc_span = 1u; }
            else if (op == IR_MOV_MR16 && o.r1 == RBP)   { req_m = RA_ACC_BAD; acc_span = 2u; }
            else if (op == IR_MOVSD_MX && o.r1 == RBP)   { req_m = RA_ACC_F64; acc_span = 8u; }
            else if (op == IR_MOVSS_MX && o.r1 == RBP)   { req_m = RA_ACC_F32; acc_span = 4u; }
            else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                acc_span = o.aux ? (uint32_t)o.aux : 8u;
            }
            else continue;

            int slot = ght_find_or_add(d);
            if (lea_sp > 0) {
                if (slot >= 0) {
                    atomicMax(&gws.ht_lea_span[slot], lea_sp);
                    atomicOr(&gws.ht_state[slot], (uint32_t)RA_ACC_BAD << 24);
                } else {
                    atomicOr(&ws.lea_ovf, 1u);
                }
                continue;
            }
            if (slot < 0) {
                atomicOr(&ws.ht_ovf, 1u);
                continue;
            }
            atomicMax(&gws.ht_span[slot], acc_span);
            atomicMin(&gws.ht_first_pc[slot], i);
            atomicMax(&gws.ht_last_pc[slot], i);

            uint32_t lb = i >> lshift;
            uint32_t ld = (lb < 512u) ? ws.loop_arr[lb] : 0u;
            if (ld > 6u) ld = 6u;
            uint32_t w = W_TBL[ld];
            uint32_t old = atomicOr(&gws.ht_state[slot], 0u);
            while (true) {
                uint8_t cur_m = (uint8_t)(old >> 24);
                uint32_t cur_u = old & 0x00FFFFFFu;
                uint8_t new_m = (uint8_t)(cur_m | req_m);
                uint32_t new_u = (new_m & RA_ACC_BAD) ? 0u : ((cur_u + w > u_cap) ? u_cap : (cur_u + w));
                uint32_t nv = ((uint32_t)new_m << 24) | new_u;
                if (nv == old) break;
                uint32_t prev = atomicCAS(&gws.ht_state[slot], old, nv);
                if (prev == old) break;
                old = prev;
            }
        }
        __syncwarp();

        t_s2lea = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

        if (ws.ht_ovf == 0u) {
            // Step 2B-O2 (32-lane parallel): Compact non-empty slots & LEAs, reject LEA-aliased & overlapping slots
            for (uint32_t s = lane; s < ht_cap; s += 32u) {
                if (gws.ht_disp[s] < 0) {
                    uint32_t ui = atomicAdd(&ws.n_used_slots, 1u);
                    if (ui < RA_HT_MAX) gws.used_slots[ui] = (uint16_t)s;
                    int32_t sp = gws.ht_lea_span[s];
                    if (sp > 0 && ws.lea_ovf == 0u) {
                        uint32_t li = atomicAdd(&ws.n_leas, 1u);
                        if (li < RA_LEA_MAX) {
                            gws.lea_disp[li] = gws.ht_disp[s];
                            gws.lea_span[li] = sp;
                        } else {
                            atomicOr(&ws.lea_ovf, 1u);
                        }
                    }
                }
            }
            __syncwarp();

            uint32_t n_used = ws.n_used_slots;
            if (n_used > RA_HT_MAX) n_used = RA_HT_MAX;

            if (ws.lea_ovf == 0u) {
                uint32_t nleas = ws.n_leas;
                if (nleas > 0u) {
                    for (uint32_t ui = lane; ui < n_used; ui += 32u) {
                        uint32_t s = gws.used_slots[ui];
                        if ((gws.ht_state[s] >> 24) & RA_ACC_BAD) continue;
                        int32_t cd = gws.ht_disp[s];
                        int32_t cspan = gws.ht_span[s] ? (int32_t)gws.ht_span[s] : 8;
                        for (uint32_t l = 0u; l < nleas; l++) {
                            if (cd < gws.lea_disp[l] + gws.lea_span[l] && cd + cspan > gws.lea_disp[l]) {
                                gws.ht_state[s] = ((uint32_t)RA_ACC_BAD << 24);
                                break;
                            }
                        }
                    }
                }
            } else {
                for (uint32_t i = lane; i < n; i += 32u) {
                    IrOp o = ops[i];
                    if ((o.op == IR_LEA || o.op == IR_LEA_SIB) && o.r2 == RBP) {
                        int32_t bd = (int32_t)(int64_t)o.imm;
                        if (bd < 0) {
                            int32_t span = (o.op == IR_LEA) ? (o.aux ? (int32_t)o.aux : 1024) : (-bd);
                            for (uint32_t ui = 0u; ui < n_used; ui++) {
                                uint32_t s = gws.used_slots[ui];
                                int32_t cd = gws.ht_disp[s];
                                int32_t cspan = gws.ht_span[s] ? (int32_t)gws.ht_span[s] : 8;
                                if (cd < bd + span && cd + cspan > bd) {
                                    atomicOr(&gws.ht_state[s], (uint32_t)RA_ACC_BAD << 24);
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();

            // Pairwise overlap check over compacted non-empty slots (O(n_used^2 / 32) — blazing fast!)
            for (uint32_t ui = lane; ui < n_used; ui += 32u) {
                uint32_t s = gws.used_slots[ui];
                if ((gws.ht_state[s] >> 24) & RA_ACC_BAD) continue;
                int32_t cd = gws.ht_disp[s];
                int32_t cspan = gws.ht_span[s] ? (int32_t)gws.ht_span[s] : 8;
                for (uint32_t uj = 0u; uj < n_used; uj++) {
                    if (uj == ui) continue;
                    uint32_t t = gws.used_slots[uj];
                    int32_t od = gws.ht_disp[t];
                    int32_t ospan = (int32_t)gws.ht_span[t];
                    if (ospan > 0 && cd < od + ospan && od < cd + cspan) {
                        gws.ht_state[s] = ((uint32_t)RA_ACC_BAD << 24);
                        break;
                    }
                }
            }
            __syncwarp();

            // Step 2C-O2a (32-lane parallel): Compute exact per-bucket transfer summaries ONCE (zero atomics!)
            constexpr uint32_t CALL_KILL_MASK =
                ((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI) |
                 (1u << R8)  | (1u << R9)  | (1u << R10) | (1u << R11)) | (0xFFFFu << 16);
            for (uint32_t b = lane; b < num_bkts; b += 32u) {
                uint32_t bs = b << bshift;
                uint32_t be = bs + (1u << bshift);
                if (be > n) be = n;
                uint32_t touch = 0u, bwd_use = 0u, bwd_kill = 0u;
                uint32_t fwd_gen = 0u, fwd_kill = 0u;
                uint8_t  bf = 0u; // bit0=call, bit1=ret/leave, bit2=has_tgt, bit3=has_cf, bit4=no_fall
                bool straight_bwd = true;
                bool last_no_fall = false;
                for (uint32_t i = bs; i < be; i++) {
                    const IrOp& o = ops[i];
                    if ((o.flags & 1u) != 0u) {
                        bf |= 4u;
                        if (i > bs) { straight_bwd = false; fwd_kill = 0u; }
                    }
                    uint8_t op = o.op;
                    if (op == IR_NOP) continue;
                    last_no_fall = (op == IR_JMP || op == IR_RET || op == IR_LEAVE || op == IR_UD2);
                    if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE || op == IR_UD2) {
                        bf |= 8u;
                        straight_bwd = false;
                    }
                    if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_LEA_TLS ||
                        op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) bf |= 1u;
                    if (op == IR_RET || op == IR_LEAVE) bf |= 2u;

                    RaOpEff ef = regalloc_op_effects_exact(o, env, func_ret_rdx, func_ret_xmm1);
                    uint32_t um = (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                    uint32_t dm = (uint32_t)ef.gd | ((uint32_t)ef.xd << 16);
                    touch |= (um | dm);
                    if (straight_bwd) {
                        bwd_use  |= (um & ~bwd_kill);
                        bwd_kill |= dm;
                    } else {
                        bwd_use  |= um;
                    }
                    if (op == IR_CALL_SYM || (op == IR_CALL_R64 && o.r2 == 0u)) {
                        uint32_t ret_m = (uint32_t)ef.crg | ((uint32_t)ef.crx << 16);
                        if ((bf & 4u) == 0u && (bf & 8u) == 0u) {
                            fwd_kill = (CALL_KILL_MASK & ~ret_m);
                            fwd_gen  = (fwd_gen & ~CALL_KILL_MASK) | ret_m;
                        } else {
                            fwd_gen |= ret_m;
                        }
                    } else {
                        fwd_gen  |= dm;
                        fwd_kill &= ~dm;
                    }
                }
                if (!straight_bwd) bwd_kill = 0u;
                if (last_no_fall && (bf & 4u) == 0u) bf |= 16u;
                gws.bkt_touch[b]    = touch;
                gws.bkt_bwd_use[b]  = bwd_use;
                gws.bkt_bwd_kill[b] = bwd_kill;
                gws.bkt_fwd_gen[b]  = fwd_gen;
                gws.bkt_fwd_kill[b] = fwd_kill;
                gws.bkt_flags[b]    = bf;
                gws.bkt_live_bwd[b] = bwd_use;
                gws.bkt_live_out[b] = 0u;
                gws.bkt_def_fwd[b]  = 0u;
            }
            __syncwarp();

            // Step 2C-O2a2: Detect prologue region, prologue_sub_idx, banned GP mask,
            //               and run O(num_bkts + n_jmps) bucket-level backward/forward fixed-point!
            uint32_t prologue_end = 0u;
            int32_t  prologue_sub_idx = -1;
            uint16_t banned_gp = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RSP) | (1u << RBP));
            if (lane == 0u) {
                for (uint32_t i = 0u; i < 8u && i < n; i++) {
                    if (ops[i].op == IR_PROLOGUE_SUB_RSP) { prologue_sub_idx = (int32_t)i; break; }
                }
                if (prologue_sub_idx >= 0) {
                    const IrOp& po = ops[prologue_sub_idx];
                    if (po.r2 != 0u || po.aux > 16u) banned_gp |= (uint16_t)(1u << R11);
                }
                if (n >= 3u &&
                    ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
                    ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP &&
                    ops[2].op == IR_PROLOGUE_SUB_RSP)
                {
                    uint32_t p = 3u;
                    while (p < n && !is_tgt_c(p)) {
                        const IrOp& o = ops[p];
                        uint8_t op = o.op;
                        if (op == IR_NOP) { p++; continue; }
                        if ((o.flags & 0x30u) == 0u) {
                            if ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8) &&
                                o.r1 == RBP && (int32_t)(int64_t)o.imm < 0 &&
                                (o.r2 == RDI || o.r2 == RSI || o.r2 == RDX || o.r2 == RCX || o.r2 == R8 || o.r2 == R9)) {
                                func_entry_gp |= (uint16_t)(1u << o.r2);
                                p++; continue;
                            }
                            if ((op == IR_MOVSD_MX || op == IR_MOVSS_MX) &&
                                o.r1 == RBP && (int32_t)(int64_t)o.imm < 0 && o.r2 < 8u) {
                                func_entry_xmm |= (uint16_t)(1u << o.r2);
                                p++; continue;
                            }
                            if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r2 < 8u) {
                                func_entry_xmm |= (uint16_t)(1u << o.r2);
                                p++; continue;
                            }
                        }
                        break;
                    }
                    prologue_end = p;
                }

                uint32_t n_jmps_df = ws.n_jmps;
                bool jmp_ovf_df = (ws.jmp_ovf != 0u);
                if (jmp_ovf_df) {
                    for (uint32_t b = 0u; b < num_bkts; b++) {
                        gws.bkt_live_bwd[b] = 0xFFFFFFFFu;
                        gws.bkt_def_fwd[b]  = 0xFFFFFFFFu;
                    }
                } else {
                    // Bucket-level backward liveness fixed-point (ZERO ops[] reads!)
                    bool bwd_conv = false;
                    for (int it = 0; it < 16; it++) {
                        bool chg = false;
                        for (uint32_t ji = 0u; ji < n_jmps_df; ji++) {
                            uint32_t sb = gws.jmp_src[ji] >> bshift;
                            uint32_t tb = gws.jmp_tgt[ji] >> bshift;
                            uint32_t lo_p = gws.bkt_live_out[sb];
                            uint32_t lo_n = lo_p | gws.bkt_live_bwd[tb];
                            if (lo_n != lo_p) gws.bkt_live_out[sb] = lo_n;
                        }
                        for (int32_t b = (int32_t)num_bkts - 1; b >= 0; b--) {
                            uint32_t out = gws.bkt_live_out[b];
                            if ((gws.bkt_flags[b] & 16u) == 0u && (uint32_t)(b + 1) < num_bkts) {
                                out |= gws.bkt_live_bwd[b + 1];
                            }
                            uint32_t in = gws.bkt_bwd_use[b] | (out & ~gws.bkt_bwd_kill[b]);
                            uint32_t prev = gws.bkt_live_bwd[b];
                            uint32_t nxt  = prev | in;
                            if (nxt != prev) { gws.bkt_live_bwd[b] = nxt; chg = true; }
                        }
                        if (!chg) { bwd_conv = true; break; }
                    }
                    if (!bwd_conv) {
                        for (uint32_t b = 0u; b < num_bkts; b++) gws.bkt_live_bwd[b] = 0xFFFFFFFFu;
                    }

                    // Bucket-level forward may-be-defined fixed-point (ZERO ops[] reads!)
                    uint32_t entry_mask = (uint32_t)func_entry_gp | ((uint32_t)func_entry_xmm << 16);
                    gws.bkt_def_fwd[0] = entry_mask;
                    bool fwd_conv = false;
                    for (int it = 0; it < 16; it++) {
                        bool chg = false;
                        for (uint32_t b = 0u; b < num_bkts; b++) {
                            uint32_t in  = gws.bkt_def_fwd[b];
                            uint32_t out = gws.bkt_fwd_gen[b] | (in & ~gws.bkt_fwd_kill[b]);
                            uint32_t cur = in | out;
                            if (cur != in) { gws.bkt_def_fwd[b] = cur; chg = true; }
                            if ((gws.bkt_flags[b] & 16u) == 0u && (b + 1u) < num_bkts) {
                                uint32_t pn = gws.bkt_def_fwd[b + 1u];
                                uint32_t nn = pn | out;
                                if (nn != pn) { gws.bkt_def_fwd[b + 1u] = nn; chg = true; }
                            }
                        }
                        for (uint32_t ji = 0u; ji < n_jmps_df; ji++) {
                            uint32_t sb = gws.jmp_src[ji] >> bshift;
                            uint32_t tb = gws.jmp_tgt[ji] >> bshift;
                            uint32_t pt = gws.bkt_def_fwd[tb];
                            uint32_t nt = pt | gws.bkt_def_fwd[sb];
                            if (nt != pt) { gws.bkt_def_fwd[tb] = nt; chg = true; }
                        }
                        if (!chg) { fwd_conv = true; break; }
                    }
                    if (!fwd_conv) {
                        for (uint32_t b = 0u; b < num_bkts; b++) gws.bkt_def_fwd[b] = 0xFFFFFFFFu;
                    }
                }
            }
            prologue_end     = __shfl_sync(0xFFFFFFFFu, prologue_end, 0);
            prologue_sub_idx = __shfl_sync(0xFFFFFFFFu, prologue_sub_idx, 0);
            banned_gp        = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)banned_gp, 0);
            __syncwarp();

            // Step 2C-O2b: Collect up to RA_CAND_MAX (256) valid GP/XMM candidates & sort by score desc (lane 0)
            uint32_t ncand = 0u;
            if (lane == 0u) {
                const bool allow_sse = ((env.compile_flags & CF_NO_SSE) == 0u);
                for (uint32_t ui = 0u; ui < n_used; ui++) {
                    uint32_t s = gws.used_slots[ui];
                    uint32_t st = gws.ht_state[s];
                    uint8_t am = (uint8_t)(st >> 24);
                    uint32_t sc = st & 0x00FFFFFFu;
                    if ((am & RA_ACC_BAD) != 0u || sc < 2u) continue;
                    uint32_t fpc = gws.ht_first_pc[s];
                    uint32_t lpc = gws.ht_last_pc[s];
                    if (fpc > lpc || lpc >= n) continue;

                    uint8_t kind = 0u;
                    uint8_t gp_bits = (uint8_t)(am & (RA_ACC_RM64 | RA_ACC_MR64 | RA_ACC_RM32 | RA_ACC_SX32 | RA_ACC_MR32));
                    uint8_t fp_bits = (uint8_t)(am & (RA_ACC_F64 | RA_ACC_F32));
                    if (gp_bits != 0u && fp_bits != 0u) continue;
                    if (fp_bits != 0u) {
                        if (!allow_sse) continue;
                        if (fp_bits == RA_ACC_F64) kind = 5u;
                        else if (fp_bits == RA_ACC_F32) kind = 6u;
                        else continue;
                    } else if (gp_bits != 0u) {
                        // Require at least one load so we don't waste regs on dead write-only slots
                        if ((gp_bits & (RA_ACC_RM64 | RA_ACC_RM32 | RA_ACC_SX32)) == 0u) continue;
                        bool has64 = (gp_bits & (RA_ACC_RM64 | RA_ACC_MR64)) != 0u;
                        bool has32 = (gp_bits & (RA_ACC_RM32 | RA_ACC_SX32 | RA_ACC_MR32)) != 0u;
                        if (has64 && !has32) {
                            kind = 1u; // pure 64-bit
                        } else if (!has64 && (gp_bits & RA_ACC_RM32) == 0u) {
                            kind = 2u; // pure s32 (MOVSXD_RM + optional MOV_MR32)
                        } else if (!has64 && (gp_bits & RA_ACC_SX32) == 0u) {
                            kind = 3u; // pure u32 (MOV_RM32 + optional MOV_MR32)
                        } else if ((gp_bits & RA_ACC_MR32) == 0u || (gp_bits & RA_ACC_RM64) == 0u) {
                            // Safe mixed-width GP (either no MR32, or no RM64 -> upper 32 bits never depend on MR32!)
                            kind = 4u;
                        } else {
                            // Both MR32 and RM64 present (e.g., inlined arg-spill slot reused for uint32_t!):
                            // Sound iff EVERY RM64 of d is preceded in the SAME BB by MR64 of d (no intervening MR32)!
                            int32_t disp = gws.ht_disp[s];
                            bool last_mr64 = false;
                            bool ok_mix = true;
                            for (uint32_t k = fpc; k <= lpc; k++) {
                                const IrOp& ok = ops[k];
                                if ((ok.flags & 1u) != 0u) last_mr64 = false;
                                if (ok.op == IR_NOP || (ok.flags & 0x30u) != 0u) continue;
                                if (ok.op == IR_MOV_MR64 && ok.r1 == RBP && (int32_t)(int64_t)ok.imm == disp) {
                                    last_mr64 = true;
                                } else if (ok.op == IR_MOV_MR32 && ok.r1 == RBP && (int32_t)(int64_t)ok.imm == disp) {
                                    last_mr64 = false;
                                } else if (ok.op == IR_MOV_RM64 && ok.r2 == RBP && (int32_t)(int64_t)ok.imm == disp) {
                                    if (!last_mr64) { ok_mix = false; break; }
                                }
                            }
                            if (!ok_mix) continue;
                            kind = 4u;
                        }
                    } else continue;

                    uint32_t dst_c = ncand;
                    if (ncand < RA_CAND_MAX) {
                        ncand++;
                    } else {
                        // Replace lowest-scoring candidate if this one is hotter
                        uint32_t min_sc = sc;
                        int32_t  min_i  = -1;
                        for (uint32_t c = 0u; c < RA_CAND_MAX; c++) {
                            if (gws.cand_score[c] < min_sc) { min_sc = gws.cand_score[c]; min_i = (int32_t)c; }
                        }
                        if (min_i < 0) continue;
                        dst_c = (uint32_t)min_i;
                    }
                    gws.cand_score[dst_c] = sc;
                    gws.cand_lo[dst_c]    = fpc;
                    gws.cand_hi[dst_c]    = lpc;
                    gws.cand_first[dst_c] = fpc;
                    gws.cand_disp[dst_c]  = gws.ht_disp[s];
                    gws.cand_slot[dst_c]  = (uint16_t)s;
                    gws.cand_kind[dst_c]  = kind;
                    gws.cand_reg[dst_c]   = 255u;
                    gws.cand_self_reg[dst_c] = 255u;
                    gws.cand_has_call[dst_c] = 0u;
                }

                // Shell sort candidates by score descending (tie-break by shorter interval, then disp)
                for (uint32_t gap = ncand >> 1; gap > 0u; gap >>= 1) {
                    for (uint32_t i = gap; i < ncand; i++) {
                        uint32_t ts = gws.cand_score[i];
                        uint32_t tlo = gws.cand_lo[i], thi = gws.cand_hi[i], tf = gws.cand_first[i];
                        int32_t  td = gws.cand_disp[i];
                        uint16_t tsl = gws.cand_slot[i];
                        uint8_t  tk = gws.cand_kind[i];
                        uint32_t j = i;
                        while (j >= gap) {
                            uint32_t ps = gws.cand_score[j - gap];
                            bool better = (ts > ps) ||
                                          (ts == ps && (thi - tlo) < (gws.cand_hi[j - gap] - gws.cand_lo[j - gap]));
                            if (!better) break;
                            gws.cand_score[j] = ps;
                            gws.cand_lo[j]    = gws.cand_lo[j - gap];
                            gws.cand_hi[j]    = gws.cand_hi[j - gap];
                            gws.cand_first[j] = gws.cand_first[j - gap];
                            gws.cand_disp[j]  = gws.cand_disp[j - gap];
                            gws.cand_slot[j]  = gws.cand_slot[j - gap];
                            gws.cand_kind[j]  = gws.cand_kind[j - gap];
                            j -= gap;
                        }
                        gws.cand_score[j] = ts;
                        gws.cand_lo[j]    = tlo;
                        gws.cand_hi[j]    = thi;
                        gws.cand_first[j] = tf;
                        gws.cand_disp[j]  = td;
                        gws.cand_slot[j]  = tsl;
                        gws.cand_kind[j]  = tk;
                    }
                }
            }
            ncand = __shfl_sync(0xFFFFFFFFu, ncand, 0);
            __syncwarp();

            // Step 2C-O2c (32-lane parallel): Compute atomic fixed-point loop-closed intervals [lo, hi],
            //                                 exact per-interval call presence, busy GP/XMM masks, & self-bind!
            if (ncand > 0u) {
                uint32_t n_back = ws.n_back;
                if (n_back > RA_BACK_MAX) n_back = RA_BACK_MAX;
                bool back_ovf = (ws.back_ovf != 0u);
                uint32_t ovf_lo = ws.ovf_back_lo;
                uint32_t ovf_hi = ws.ovf_back_hi;
                uint32_t n_jmps = ws.n_jmps;
                if (n_jmps > RA_JMP_MAX) n_jmps = RA_JMP_MAX;
                bool jmp_ovf = (ws.jmp_ovf != 0u);

                for (uint32_t c = lane; c < ncand; c += 32u) {
                    uint32_t lo = gws.cand_lo[c];
                    uint32_t hi = gws.cand_hi[c];
                    int32_t  cd = gws.cand_disp[c];

                    // Single-Entry Store-Headed Region Theorem:
                    // If ops[lo] is a full store to `cd` AND no jump enters `(lo, hi]` from outside `[lo, hi]`,
                    // every execution path reaching any read of `cd` MUST enter at `lo` and overwrite `cd` first!
                    // Thus `cd` is provably dead outside `[lo, hi]` — NO enclosing loop needs to extend `[lo, hi]`!
                    bool single_entry_def = false;
                    {
                        const IrOp& of = ops[lo];
                        bool is_def_at_lo = ((of.flags & 0x30u) == 0u) && (of.r1 == RBP) &&
                                            ((int32_t)(int64_t)of.imm == cd) &&
                                            (of.op == IR_MOV_MR64 || of.op == IR_MOV_MR32 ||
                                             of.op == IR_MOVSD_MX || of.op == IR_MOVSS_MX);
                        if (is_def_at_lo) {
                            bool has_internal_tgt = false;
                            uint32_t tb0 = (lo + 1u) >> bshift;
                            uint32_t tb1 = hi >> bshift;
                            if (tb0 < tb1) {
                                for (uint32_t tb = tb0 + 1u; tb < tb1; tb++) {
                                    if ((gws.bkt_flags[tb] & 4u) != 0u) { has_internal_tgt = true; break; }
                                }
                            }
                            if (!has_internal_tgt && (gws.bkt_flags[tb0] & 4u) != 0u) {
                                uint32_t te0 = ((tb0 + 1u) << bshift) - 1u;
                                if (te0 > hi) te0 = hi;
                                for (uint32_t k = lo + 1u; k <= te0; k++) {
                                    if ((ops[k].flags & 1u) != 0u) { has_internal_tgt = true; break; }
                                }
                            }
                            if (!has_internal_tgt && tb1 > tb0 && (gws.bkt_flags[tb1] & 4u) != 0u) {
                                uint32_t ts1 = tb1 << bshift;
                                if (ts1 <= lo) ts1 = lo + 1u;
                                for (uint32_t k = ts1; k <= hi; k++) {
                                    if ((ops[k].flags & 1u) != 0u) { has_internal_tgt = true; break; }
                                }
                            }
                            if (!has_internal_tgt) {
                                single_entry_def = true;
                            } else if (!jmp_ovf) {
                                bool ext_entry = false;
                                for (uint32_t ji = 0u; ji < n_jmps; ji++) {
                                    uint32_t jt = gws.jmp_tgt[ji];
                                    if (jt > lo && jt <= hi) {
                                        uint32_t js = gws.jmp_src[ji];
                                        if (js < lo || js > hi) { ext_entry = true; break; }
                                    }
                                }
                                if (!ext_entry) single_entry_def = true;
                            }
                        }
                    }

                    // If NOT a single-entry store-headed region, close transitively against all backward edges!
                    if (!single_entry_def) {
                        bool ext = true;
                        while (ext) {
                            ext = false;
                            for (uint32_t bi = 0u; bi < n_back; bi++) {
                                uint32_t blo = gws.back_lo[bi];
                                uint32_t bhi = gws.back_hi[bi];
                                if (lo <= bhi && hi >= blo) {
                                    if (blo < lo) { lo = blo; ext = true; }
                                    if (bhi > hi) { hi = bhi; ext = true; }
                                }
                            }
                            if (back_ovf && lo <= ovf_hi && hi >= ovf_lo) {
                                if (ovf_lo < lo) { lo = ovf_lo; ext = true; }
                                if (ovf_hi > hi) { hi = ovf_hi; ext = true; }
                            }
                        }
                    }
                    gws.cand_lo[c] = lo;
                    gws.cand_hi[c] = hi;

                    // Compute exact per-interval busy_gp, busy_xmm, has_call
                    uint32_t b_lo = lo >> bshift;
                    uint32_t b_hi = hi >> bshift;
                    uint32_t busy_m = 0u;
                    uint8_t  has_c  = 0u;

                    // Live-across from all spanned buckets (bkt_live_bwd & bkt_def_fwd)
                    for (uint32_t b = b_lo; b <= b_hi; b++) {
                        busy_m |= (gws.bkt_live_bwd[b] & gws.bkt_def_fwd[b]);
                    }
                    // Interior buckets: O(1) summary touch & call flag
                    for (uint32_t b = b_lo + 1u; b < b_hi; b++) {
                        busy_m |= gws.bkt_touch[b];
                        if ((gws.bkt_flags[b] & 1u) != 0u) has_c = 1u;
                    }
                    // Exact scan on edge bucket(s) for touch & call flag
                    uint32_t e0 = ((b_lo + 1u) << bshift) - 1u;
                    if (e0 > hi) e0 = hi;
                    for (uint32_t k = lo; k <= e0; k++) {
                        const IrOp& ok = ops[k];
                        if (ok.op == IR_NOP) continue;
                        RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                        busy_m |= (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                        if (ok.op == IR_CALL_SYM || ok.op == IR_CALL_R64 || ok.op == IR_LEA_TLS ||
                            ok.op == IR_INLINE_ASM || ok.op == IR_ASM_BARRIER || ok.op == IR_RAW_BYTES) {
                            has_c = 1u;
                        }
                    }
                    if (b_hi > b_lo) {
                        uint32_t s1 = b_hi << bshift;
                        if (s1 < lo) s1 = lo;
                        for (uint32_t k = s1; k <= hi; k++) {
                            const IrOp& ok = ops[k];
                            if (ok.op == IR_NOP) continue;
                            RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                            busy_m |= (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                            if (ok.op == IR_CALL_SYM || ok.op == IR_CALL_R64 || ok.op == IR_LEA_TLS ||
                                ok.op == IR_INLINE_ASM || ok.op == IR_ASM_BARRIER || ok.op == IR_RAW_BYTES) {
                                has_c = 1u;
                            }
                        }
                    }

                    gws.cand_busy_gp[c]  = (uint16_t)(busy_m & 0xFFFFu);
                    gws.cand_busy_xmm[c] = (uint16_t)(busy_m >> 16);
                    gws.cand_has_call[c] = has_c;

                    // Check zero-move self-binding for prologue incoming parameter homing store
                    uint8_t self_r = 255u;
                    if (!has_c && lo == gws.cand_first[c] && lo >= 3u && lo < prologue_end) {
                        const IrOp& ol = ops[lo];
                        int32_t cd = gws.cand_disp[c];
                        uint8_t ck = gws.cand_kind[c];
                        if ((ol.flags & 0x30u) == 0u && ol.r1 == RBP && (int32_t)(int64_t)ol.imm == cd) {
                            uint8_t try_r = 255u;
                            bool is_fp_self = false;
                            if (ck <= 4u && (ol.op == IR_MOV_MR64 || ol.op == IR_MOV_MR32) &&
                                (ol.r2 == RDI || ol.r2 == RSI || ol.r2 == RDX || ol.r2 == R8 || ol.r2 == R9)) {
                                try_r = ol.r2;
                            } else if ((ck == 5u && ol.op == IR_MOVSD_MX) || (ck == 6u && ol.op == IR_MOVSS_MX)) {
                                if (ol.r2 >= 2u && ol.r2 < 8u) { try_r = ol.r2; is_fp_self = true; }
                            }
                            if (try_r != 255u) {
                                uint32_t rbit = is_fp_self ? (1u << (16u + try_r)) : (1u << try_r);
                                bool conflict = false;
                                // Check interior/remaining buckets (b_lo + 1 .. b_hi) for touch or live
                                for (uint32_t b = b_lo + 1u; b <= b_hi; b++) {
                                    uint32_t bm = gws.bkt_live_bwd[b] & gws.bkt_def_fwd[b];
                                    if (b < b_hi) bm |= gws.bkt_touch[b];
                                    if ((bm & rbit) != 0u) { conflict = true; break; }
                                }
                                // Also check live-out right after b_lo if b_lo == b_hi and b_lo + 1 < num_bkts
                                if (!conflict && b_lo == b_hi && (b_lo + 1u) < num_bkts) {
                                    if (((gws.bkt_live_bwd[b_lo + 1u] & gws.bkt_def_fwd[b_lo + 1u]) & rbit) != 0u) {
                                        conflict = true;
                                    }
                                }
                                // Exact scan of remaining ops in b_lo strictly after lo (up to end of b_lo or hi)
                                uint32_t end_blo = ((b_lo + 1u) << bshift) - 1u;
                                if (end_blo >= n) end_blo = n - 1u;
                                uint32_t scan_e = (b_lo == b_hi) ? end_blo : ((e0 < n) ? e0 : (n - 1u));
                                if (!conflict) {
                                    for (uint32_t k = lo + 1u; k <= scan_e; k++) {
                                        const IrOp& ok = ops[k];
                                        if (ok.op == IR_NOP) continue;
                                        RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                        uint32_t bm = (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                        if ((bm & rbit) != 0u) { conflict = true; break; }
                                        if (k > hi && (ok.op == IR_JMP || ok.op == IR_JCC || ok.op == IR_CALL_SYM || ok.op == IR_CALL_R64)) {
                                            conflict = true; break;
                                        }
                                    }
                                }
                                // Exact scan of edge bucket b_hi if b_hi > b_lo
                                if (!conflict && b_hi > b_lo) {
                                    uint32_t s1 = b_hi << bshift;
                                    for (uint32_t k = s1; k <= hi; k++) {
                                        const IrOp& ok = ops[k];
                                        if (ok.op == IR_NOP) continue;
                                        RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                        uint32_t bm = (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                        if ((bm & rbit) != 0u) { conflict = true; break; }
                                    }
                                }
                                if (!conflict) self_r = try_r;
                            }
                        }
                    }
                    gws.cand_self_reg[c] = self_r;
                }
                __syncwarp();

                // Step 2C-O2d (lane 0): Greedy Priority-Ordered Live-Interval Packing across 12 GP + 14 XMM regs!
                uint32_t any_promoted = 0u;

                if (lane == 0u) {
                    static const uint8_t CALLER_POOL[7] = {R10, R11, R8, R9, RSI, RDI, RDX};
                    static const uint8_t XMM_POOL[14]   = {
                        XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
                        XMM2, XMM3, XMM4,  XMM5,  XMM6,  XMM7
                    };

                    #pragma unroll
                    for (int r = 0; r < 16; r++) {
                        gws.gp_head[r] = -1;
                        gws.xmm_head[r] = -1;
                        gws.gp_pk_state[r] = 0u;
                        gws.uniform_pk[r] = 0u;
                    }

                    // Compute function-wide raw GP touch mask so reg_pk[] only marks regs untouched by raw IR
                    uint16_t func_raw_gp = 0u;
                    for (uint32_t b = 0u; b < num_bkts; b++) {
                        func_raw_gp |= (uint16_t)(gws.bkt_touch[b] & 0xFFFFu);
                    }

                    auto fits_on = [&](const int16_t* heads, uint8_t r, uint32_t lo, uint32_t hi) -> bool {
                        for (int16_t p = heads[r]; p >= 0; p = gws.cand_next_reg[p]) {
                            if (lo <= gws.cand_hi[p] && hi >= gws.cand_lo[p]) return false;
                        }
                        return true;
                    };

                    uint8_t callee_mask = 0u;
                    int ncallee_used = 0;

                    for (uint32_t c = 0u; c < ncand; c++) {
                        uint8_t  ck    = gws.cand_kind[c];
                        uint32_t lo    = gws.cand_lo[c];
                        uint32_t hi    = gws.cand_hi[c];
                        uint8_t  has_c = gws.cand_has_call[c];
                        uint8_t  sr    = gws.cand_self_reg[c];

                        if (ck <= 4u) {
                            uint16_t busy = (uint16_t)(gws.cand_busy_gp[c] | banned_gp);
                            uint8_t chosen = 255u;

                            // Priority 1: Zero-move self-binding to incoming ABI register
                            if (!has_c && sr != 255u && ((banned_gp & (1u << sr)) == 0u) &&
                                fits_on(gws.gp_head, sr, lo, hi)) {
                                chosen = sr;
                            }
                            // Priority 2: Call-free interval -> Caller-saved GP pool {R10, R11, R8, R9, RSI, RDI, RDX}
                            if (chosen == 255u && !has_c) {
                                for (int k = 0; k < 7; k++) {
                                    uint8_t r = CALLER_POOL[k];
                                    if ((busy & (1u << r)) == 0u && fits_on(gws.gp_head, r, lo, hi)) {
                                        chosen = r;
                                        break;
                                    }
                                }
                            }
                            // Priority 3: Callee-saved pool {RBX, R12..R15} (reuse already-saved regs first!)
                            if (chosen == 255u && prologue_sub_idx >= 0) {
                                for (int pass_cs = 0; pass_cs < 2 && chosen == 255u; pass_cs++) {
                                    for (int k = 0; k < 5; k++) {
                                        bool already = (callee_mask & (1u << k)) != 0u;
                                        if ((pass_cs == 0) != already) continue;
                                        uint8_t r = CALLEE_REGS[k];
                                        if ((busy & (1u << r)) == 0u && fits_on(gws.gp_head, r, lo, hi)) {
                                            chosen = r;
                                            if (!already) {
                                                callee_mask |= (uint8_t)(1u << k);
                                                ncallee_used++;
                                            }
                                            break;
                                        }
                                    }
                                }
                            }

                            if (chosen != 255u) {
                                gws.cand_reg[c]      = chosen;
                                gws.cand_next_reg[c] = gws.gp_head[chosen];
                                gws.gp_head[chosen]  = (int16_t)c;
                                gws.ht_prom_idx[gws.cand_slot[c]] = (uint16_t)c;
                                any_promoted = 1u;
                                if (ck >= 1u && ck <= 3u && (func_raw_gp & (1u << chosen)) == 0u) {
                                    if (gws.gp_pk_state[chosen] == 0u) gws.gp_pk_state[chosen] = ck;
                                    else if (gws.gp_pk_state[chosen] != ck) gws.gp_pk_state[chosen] = 255u;
                                } else {
                                    gws.gp_pk_state[chosen] = 255u;
                                }
                            }
                        } else {
                            // XMM FP candidate (call-free intervals only!)
                            if (has_c) continue;
                            uint16_t busy_x = gws.cand_busy_xmm[c];
                            uint8_t chosen = 255u;
                            if (sr != 255u && fits_on(gws.xmm_head, sr, lo, hi)) {
                                chosen = sr;
                            }
                            if (chosen == 255u) {
                                for (int k = 0; k < 14; k++) {
                                    uint8_t xr = XMM_POOL[k];
                                    if ((busy_x & (1u << xr)) == 0u && fits_on(gws.xmm_head, xr, lo, hi)) {
                                        chosen = xr;
                                        break;
                                    }
                                }
                            }
                            if (chosen != 255u) {
                                gws.cand_reg[c]      = chosen;
                                gws.cand_next_reg[c] = gws.xmm_head[chosen];
                                gws.xmm_head[chosen] = (int16_t)c;
                                gws.ht_prom_idx[gws.cand_slot[c]] = (uint16_t)c;
                                any_promoted = 1u;
                            }
                        }
                    }

                    // Patch prologue stack frame for any callee-saved registers used
                    if (ncallee_used > 0 && prologue_sub_idx >= 0) {
                        uint32_t orig_frame = (uint32_t)ops[prologue_sub_idx].imm;
                        uint32_t save_bytes = ((uint32_t)ncallee_used * 8u + 15u) & ~15u;
                        ops[prologue_sub_idx].imm = orig_frame + save_bytes;
                        fm.callee_save_base = -(int32_t)(orig_frame + 8u);
                        fm.used_callee_mask = callee_mask;
                    } else {
                        fm.callee_save_base = 0;
                        fm.used_callee_mask = 0u;
                    }

                    for (int r = 0; r < 16; r++) {
                        if (gws.gp_pk_state[r] >= 1u && gws.gp_pk_state[r] <= 3u) {
                            gws.uniform_pk[r] = gws.gp_pk_state[r];
                            prom_gp_mask |= (1u << r);
                        }
                    }
                }

                any_promoted = __shfl_sync(0xFFFFFFFFu, any_promoted, 0);
                prom_gp_mask = __shfl_sync(0xFFFFFFFFu, prom_gp_mask, 0);
                __syncwarp();

                t_s2rew = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

                // Step 2D-O2 (32-lane coalesced, O(1) hash-indexed rewrite of ALL promoted GP & XMM accesses!)
                if (any_promoted != 0u) {
                    for (uint32_t i = lane; i < n; i += 32u) {
                        IrOp o = ops[i];
                        uint8_t op = o.op;
                        if (op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    uint16_t pidx = gws.ht_prom_idx[sl];
                                    if (pidx != 0xFFFFu) {
                                        uint8_t preg = gws.cand_reg[pidx];
                                        uint8_t pk   = gws.cand_kind[pidx];
                                        if (op == IR_MOV_RM64) {
                                            ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                    : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                        } else if (op == IR_MOVSXD_RM) {
                                            // Pure s32 (pk==2) keeps preg sign-extended on every store -> MOV_RR64!
                                            if (pk == 2u) {
                                                ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                        : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                            } else {
                                                ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                                            }
                                        } else {
                                            ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                                        }
                                    }
                                }
                            }
                        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r1 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    uint16_t pidx = gws.ht_prom_idx[sl];
                                    if (pidx != 0xFFFFu) {
                                        uint8_t preg = gws.cand_reg[pidx];
                                        uint8_t pk   = gws.cand_kind[pidx];
                                        if (op == IR_MOV_MR64) {
                                            ops[i] = (preg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                    : IrOp{IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                                        } else if (pk == 2u) {
                                            ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                                        } else {
                                            ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                                        }
                                    }
                                }
                            }
                        } else if ((op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    uint16_t pidx = gws.ht_prom_idx[sl];
                                    if (pidx != 0xFFFFu) {
                                        uint8_t xreg = gws.cand_reg[pidx];
                                        uint8_t mop  = (gws.cand_kind[pidx] == 5u) ? IR_MOVSD_RR : IR_MOVSS_RR;
                                        ops[i] = (o.r1 == xreg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                : IrOp{mop, o.r1, xreg, o.flags, 0, 0};
                                    }
                                }
                            }
                        } else if ((op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    uint16_t pidx = gws.ht_prom_idx[sl];
                                    if (pidx != 0xFFFFu) {
                                        uint8_t xreg = gws.cand_reg[pidx];
                                        uint8_t mop  = (gws.cand_kind[pidx] == 5u) ? IR_MOVSD_RR : IR_MOVSS_RR;
                                        ops[i] = (xreg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                : IrOp{mop, xreg, o.r2, o.flags, 0, 0};
                                    }
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
            }
        }
    }

    uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    auto next_op = [&](uint32_t idx, uint32_t c_e) -> int32_t {
        uint32_t k = idx + 1u;
        while (k < c_e && !is_tgt_c(k) && ops[k].op == IR_NOP) k++;
        if (k >= c_e || is_tgt_c(k)) return -1;
        return (int32_t)k;
    };

    const int dead_tot_lim  = (n <= 4096u) ? 96 : 40;
    const int dead_live_lim = (n <= 4096u) ? 36 : 16;

    auto gp_reg_dead_at = [&](uint8_t reg, uint32_t start_idx, uint32_t c_s, uint32_t limit) -> bool {
        uint16_t bit = (uint16_t)(1u << reg);
        uint32_t k = start_idx;
        bool jumped = false;
        int live_steps = 0;
        for (int tot = 0; tot < dead_tot_lim && live_steps < dead_live_lim && k < limit; tot++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) { k++; continue; }
            if (o.op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (!jumped && tgt >= c_s && tgt < limit) {
                    jumped = true;
                    k = tgt;
                    continue;
                }
                return false;
            }
            live_steps++;
            if (o.op == IR_LEAVE || o.op == IR_RET) {
                if (reg == RCX || reg == RSI || reg == RDI ||
                    reg == R8  || reg == R9  || reg == R10 || reg == R11) return true;
                if (reg == RDX && !func_ret_rdx) return true;
                return false;
            }
            uint16_t gu, gd, xu, xd;
            bool wf, rf;
            regalloc_op_effects(o, gu, gd, xu, xd, wf, rf);
            if ((gu & bit) != 0u) return false;
            if ((gd & bit) != 0u) return true;
            if (is_ctrl_flow_op(o.op)) return false;
            k++;
        }
        return false;
    };

    auto xmm_reg_dead_at = [&](uint8_t xreg, uint32_t start_idx, uint32_t c_s, uint32_t limit) -> bool {
        uint16_t bit = (uint16_t)(1u << xreg);
        uint32_t k = start_idx;
        bool jumped = false;
        int live_steps = 0;
        for (int tot = 0; tot < dead_tot_lim && live_steps < dead_live_lim && k < limit; tot++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) { k++; continue; }
            if (o.op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (!jumped && tgt >= c_s && tgt < limit) {
                    jumped = true;
                    k = tgt;
                    continue;
                }
                return false;
            }
            live_steps++;
            if (o.op == IR_LEAVE || o.op == IR_RET) {
                if (xreg >= 2u && xreg < 16u) return true;
                if (xreg == XMM1 && !func_ret_xmm1) return true;
                return false;
            }
            uint16_t gu, gd, xu, xd;
            bool wf, rf;
            regalloc_op_effects(o, gu, gd, xu, xd, wf, rf);
            if ((xu & bit) != 0u) return false;
            if ((xd & bit) != 0u) return true;
            if (is_ctrl_flow_op(o.op)) return false;
            k++;
        }
        return false;
    };

    auto flags_dead_at = [&](uint32_t start_idx, uint32_t c_s, uint32_t limit) -> bool {
        uint32_t k = start_idx;
        bool jumped = false;
        int live_steps = 0;
        for (int tot = 0; tot < dead_tot_lim && live_steps < dead_live_lim && k < limit; tot++) {
            const IrOp& o = ops[k];
            if (o.op == IR_NOP) { k++; continue; }
            if (o.op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (!jumped && tgt >= c_s && tgt < limit) {
                    jumped = true;
                    k = tgt;
                    continue;
                }
                return false;
            }
            live_steps++;
            if (o.op == IR_LEAVE || o.op == IR_RET) return true;
            uint16_t gu, gd, xu, xd;
            bool wf, rf;
            regalloc_op_effects(o, gu, gd, xu, xd, wf, rf);
            if (rf) return false;
            if (wf) return true;
            if (is_ctrl_flow_op(o.op)) return false;
            k++;
        }
        return false;
    };

    auto is_full64_equiv = [&](uint8_t mov_op, uint8_t reg) -> bool {
        if (mov_op == IR_MOV_RR64) return true;
        if (mov_op == IR_MOVSXD_RR) return gws.uniform_pk[reg] == 2u;
        if (mov_op == IR_MOV_RR32)  return gws.uniform_pk[reg] == 3u;
        return false;
    };

    auto is_work_gp = [](uint8_t r) -> bool {
        return r < 16u && r != RAX && r != RSP && r != RBP;
    };

    // Step 3-O2 (up to 4 passes for <= 4096, 2 passes for mega-functions; warp-wide early exit)
    // Comprehensive GP & XMM 2-address coalescing, shuttle-copy elimination, sext/zext cleanup, LEA/ADD folding!
    const int max_s3_passes = (n <= 4096u) ? 4 : 2;
    for (int pass = 0; pass < max_s3_passes; pass++) {
        uint32_t my_chg = 0u;
        for (uint32_t tbase = 0; tbase < n; tbase += tile_stride) {
            uint32_t c_s = (n < 256u) ? (lane == 0u ? 0u : n) : (tbase + lane * lane_chunk);
            uint32_t c_e = (c_s + lane_chunk < n) ? (c_s + lane_chunk) : n;
            for (uint32_t i = c_s; i < c_e; i++) {
                IrOp o0 = ops[i];
                uint8_t op = o0.op;
                if (op == IR_NOP || (o0.flags & 0x30u) != 0) continue;

                // P0a: Redundant self-moves
                if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }

                // P0e: Dead scratch moves into RAX/RCX or XMM0/XMM1
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && (o0.r1 == XMM0 || o0.r1 == XMM1) &&
                    xmm_reg_dead_at(o0.r1, i + 1u, c_s, c_e)) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR) &&
                    (o0.r1 == RAX || o0.r1 == RCX) &&
                    gp_reg_dead_at(o0.r1, i + 1u, c_s, c_e)) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }

                // P0b: Redundant `MOV_RR32 r, r` right after a 32-bit zero-extending producer of `r`
                {
                    uint8_t zdst = 0u;
                    if (is_gp_zext32_producer(o0, zdst) && zdst < 16u) {
                        int32_t i1 = next_op(i, c_e);
                        if (i1 >= 0 && ops[i1].op == IR_MOV_RR32 && ops[i1].r1 == zdst && ops[i1].r2 == zdst) {
                            ops[i1].op = IR_NOP; my_chg = 1u;
                        }
                    }
                }

                // P0f: Redundant `MOVSXD_RR r, r` after provably [0, INT32_MAX] zero-extended producer or MOVSXD
                {
                    uint8_t ndst = 0u;
                    bool is_sext_or_nn = is_nonneg_i32_producer(o0, ndst);
                    if (!is_sext_or_nn && (op == IR_MOVSXD_RR || op == IR_MOVSXD_RM)) {
                        ndst = o0.r1; is_sext_or_nn = true;
                    }
                    if (is_sext_or_nn && ndst < 16u) {
                        int32_t i1 = next_op(i, c_e);
                        if (i1 >= 0 && ops[i1].op == IR_MOVSXD_RR && ops[i1].r2 == ndst) {
                            if (ops[i1].r1 == ndst) {
                                ops[i1].op = IR_NOP; my_chg = 1u;
                            } else {
                                ops[i1].op = IR_MOV_RR64; my_chg = 1u;
                            }
                        }
                    }
                }

                // P0g: Redundant `MOVZX_RR8/16 r, r` & redundant `AND_RI32 r, 0xFF` before `MOV_MR8`
                if (((op == IR_AND_RI32 || op == IR_AND_RI64) && o0.imm <= 0xFFULL) ||
                    op == IR_MOVZX_RM8 || op == IR_MOVZX_RR8 || op == IR_SETCC) {
                    uint8_t u8dst = (op == IR_SETCC) ? o0.r2 : o0.r1;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOVZX_RR8 && ops[i1].r1 == u8dst && ops[i1].r2 == u8dst) {
                        ops[i1].op = IR_NOP; my_chg = 1u;
                    }
                }
                if (((op == IR_AND_RI32 || op == IR_AND_RI64) && o0.imm <= 0xFFFFULL) ||
                    op == IR_MOVZX_RM16 || op == IR_MOVZX_RR16) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOVZX_RR16 && ops[i1].r1 == o0.r1 && ops[i1].r2 == o0.r1) {
                        ops[i1].op = IR_NOP; my_chg = 1u;
                    }
                }
                if (op == IR_MOVZX_RR8 && o0.r1 == o0.r2 && o0.r1 < 16u) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOV_MR8 && (ops[i1].flags & 0x30u) == 0u &&
                        ops[i1].r2 == o0.r1 && ops[i1].r1 != o0.r1 &&
                        gp_reg_dead_at(o0.r1, (uint32_t)i1 + 1u, c_s, c_e)) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                if (op == IR_AND_RI32 && o0.imm == 0xFFULL && o0.r1 < 16u) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOV_MR8 && (ops[i1].flags & 0x30u) == 0u &&
                        ops[i1].r2 == o0.r1 && ops[i1].r1 != o0.r1 &&
                        gp_reg_dead_at(o0.r1, (uint32_t)i1 + 1u, c_s, c_e) &&
                        flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }

                // P0h: Redundant `MOV_RR32 r, r` right before a 32-bit consumer of `r`
                if (op == IR_MOV_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                        if (is_gp_32_overwrite_only(ops[i1], o0.r1) ||
                            (is_gp_32_read_only(ops[i1], o0.r1) &&
                             gp_reg_dead_at(o0.r1, (uint32_t)i1 + 1u, c_s, c_e))) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            continue;
                        }
                    }
                }

                // P0c: Redundant `MOVSXD_RR RAX, RAX` right before `MOVSXD_RR dst, RAX` when RAX dead
                if (op == IR_MOVSXD_RR && o0.r1 == RAX && o0.r2 == RAX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOVSXD_RR && ops[i1].r2 == RAX &&
                        ops[i1].r1 != RAX && gp_reg_dead_at(RAX, (uint32_t)i1 + 1u, c_s, c_e)) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }

                // P0d: Store-reload / copy-back elimination (GP 64/32 & XMM SD/SS across 0+ NOPs)
                if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == op && ops[i1].r1 == o0.r2 && ops[i1].r2 == o0.r1) {
                        bool safe = (op != IR_MOV_RR32) || (o0.r2 == RAX) || (gws.uniform_pk[o0.r2] == 3u);
                        if (safe) {
                            ops[i1].op = IR_NOP; my_chg = 1u;
                        }
                    }
                }

                // P1b-comm: Commutative 32-bit & 64-bit ALU destination fold!
                //   `COMM_GP32/64 rt, dst; MOV_RR32/64 dst, rt` (rt dead) -> `COMM_GP32/64 dst, rt`
                //   Also 2-op chain: `COMM_GP32 rt, dst; <ROL/ROR/SHL/SHR/NEG/NOT_32> rt; MOV_RR32/64 dst, rt`
                if ((is_comm_gp32(op) || is_comm_gp64(op)) &&
                    o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                    o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP) {
                    uint8_t rt = o0.r1, dst = o0.r2;
                    bool is64 = is_comm_gp64(op);
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                        const IrOp& o1 = ops[i1];
                        if (((is64 && o1.op == IR_MOV_RR64) ||
                             (!is64 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64))) &&
                            o1.r1 == dst && o1.r2 == rt &&
                            gp_reg_dead_at(rt, (uint32_t)i1 + 1u, c_s, c_e)) {
                            ops[i].r1 = dst;
                            ops[i].r2 = rt;
                            ops[i1].op = IR_NOP; my_chg = 1u;
                            continue;
                        }
                        if (!is64 && is_unary_imm_gp32(IrOp{o1.op, (uint8_t)((o1.r1 == rt) ? RAX : 255u), (uint8_t)((o1.r2 == rt) ? RAX : o1.r2), 0u, o1.aux, o1.imm})) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r1 == dst && ops[i2].r2 == rt &&
                                gp_reg_dead_at(rt, (uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i].r1  = dst;
                                ops[i].r2  = rt;
                                ops[i1].r1 = dst;
                                if (ops[i1].op == IR_IMUL_RRI32) ops[i1].r2 = dst;
                                ops[i2].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // P1b-2addr: General 2-address GP ALU shuttle coalescing!
                //   `MOV_RR64 rt, dst; <GP64_2ADDR_ALU> rt, src; MOV_RR64 dst, rt` (rt dead) -> `<ALU> dst, src`
                //   `MOV_RR32 rt, dst; <GP32_2ADDR_ALU> rt, src; MOV_RR32/64 dst, rt` (rt dead) -> `<ALU> dst, src`
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32) &&
                    o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                    o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP) {
                    uint8_t rt = o0.r1, dst = o0.r2;
                    bool is64 = (op == IR_MOV_RR64);
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u &&
                        (is64 ? is_gp64_2addr_alu(ops[i1], rt, dst) : is_gp32_2addr_alu(ops[i1], rt, dst))) {
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                            ((is64 && ops[i2].op == IR_MOV_RR64) ||
                             (!is64 && (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64))) &&
                            ops[i2].r1 == dst && ops[i2].r2 == rt &&
                            gp_reg_dead_at(rt, (uint32_t)i2 + 1u, c_s, c_e)) {
                            ops[i1].r1 = dst;
                            ops[i].op  = IR_NOP;
                            ops[i2].op = IR_NOP; my_chg = 1u;
                            continue;
                        }
                    }
                }

                // P4e-lea1: `MOV_RR64 rt, base; ADD_RI64/SUB_RI64 rt, imm32; [MOV_RR64 dst, rt]` (flags dead) -> `IR_LEA`
                if (op == IR_MOV_RR64 && o0.r1 < 16u && o0.r2 < 16u &&
                    o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
                    uint8_t rt = o0.r1, base = o0.r2;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u &&
                        (ops[i1].op == IR_ADD_RI64 || ops[i1].op == IR_SUB_RI64) && ops[i1].r1 == rt) {
                        int64_t disp = (ops[i1].op == IR_ADD_RI64) ? (int64_t)ops[i1].imm : -(int64_t)ops[i1].imm;
                        if (disp >= -2147483648LL && disp <= 2147483647LL) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == rt &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                gp_reg_dead_at(rt, (uint32_t)i2 + 1u, c_s, c_e) &&
                                flags_dead_at((uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i] = {IR_LEA, ops[i2].r1, base, o0.flags, 0u, (uint64_t)disp};
                                ops[i1].op = IR_NOP;
                                ops[i2].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                                ops[i] = {IR_LEA, rt, base, o0.flags, 0u, (uint64_t)disp};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // P4e-add-mem: `ADD_RI64/SUB_RI64 rt, d1; LOAD/STORE [rt + d2]` (flags dead, rt overwritten/dead)
                //              -> `LOAD/STORE [rt + d1 + d2]` (crushes struct field derefs in mega-functions!)
                if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) &&
                    o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                    uint8_t rt = o0.r1;
                    int64_t d1 = (op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)o0.imm
                                                     : -(int64_t)(int32_t)(int64_t)o0.imm;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                        IrOp& ot = ops[i1];
                        bool is_ld = is_gp_load_any(ot.op) || ot.op == IR_MOVSD_XM || ot.op == IR_MOVSS_XM;
                        bool is_st = is_gp_store_any(ot.op) || ot.op == IR_MOVSD_MX || ot.op == IR_MOVSS_MX;
                        if (is_ld && ot.r2 == rt) {
                            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
                            bool dead_ok = (is_gp_load_any(ot.op) && ot.r1 == rt) ||
                                           gp_reg_dead_at(rt, (uint32_t)i1 + 1u, c_s, c_e);
                            if (dead_ok && sum >= -2147483648LL && sum <= 2147483647LL &&
                                flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                                ot.imm = (uint64_t)sum;
                                ops[i].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                        if (is_st && ot.r1 == rt && (!is_gp_store_any(ot.op) || ot.r2 != rt)) {
                            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
                            if (sum >= -2147483648LL && sum <= 2147483647LL &&
                                gp_reg_dead_at(rt, (uint32_t)i1 + 1u, c_s, c_e) &&
                                flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                                ot.imm = (uint64_t)sum;
                                ops[i].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // P4e-lea2: `IR_LEA rt, [base + d1]; <0..3 independent ops>; LOAD/STORE [rt + d2]` -> `[base + d1 + d2]`
                if (op == IR_LEA && o0.r2 < 16u && o0.r2 != RSP && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                    uint8_t rt = o0.r1, base = o0.r2;
                    int64_t d1 = (int64_t)(int32_t)(int64_t)o0.imm;
                    uint16_t rt_bit = (uint16_t)(1u << rt);
                    uint16_t bs_bit = (uint16_t)(1u << base);
                    int32_t cur = next_op(i, c_e);
                    for (int skip = 0; skip < 4 && cur >= 0; skip++) {
                        IrOp& ot = ops[cur];
                        if ((ot.flags & 0x30u) != 0u) break;
                        bool is_ld = is_gp_load_any(ot.op) || ot.op == IR_MOVSD_XM || ot.op == IR_MOVSS_XM;
                        bool is_st = is_gp_store_any(ot.op) || ot.op == IR_MOVSD_MX || ot.op == IR_MOVSS_MX;
                        if (is_ld && ot.r2 == rt) {
                            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
                            bool dead_ok = (is_gp_load_any(ot.op) && ot.r1 == rt) ||
                                           gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e);
                            if (dead_ok && sum >= -2147483648LL && sum <= 2147483647LL) {
                                ot.r2  = base;
                                ot.imm = (uint64_t)sum;
                                ops[i].op = IR_NOP; my_chg = 1u;
                            }
                            break;
                        }
                        if (is_st && ot.r1 == rt && (!is_gp_store_any(ot.op) || ot.r2 != rt)) {
                            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
                            if (sum >= -2147483648LL && sum <= 2147483647LL &&
                                gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                                ot.r1  = base;
                                ot.imm = (uint64_t)sum;
                                ops[i].op = IR_NOP; my_chg = 1u;
                            }
                            break;
                        }
                        if (is_ctrl_flow_op(ot.op)) break;
                        uint16_t gu, gd, xu, xd; bool wf, rf;
                        regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
                        if (((gu | gd) & rt_bit) != 0u || (gd & bs_bit) != 0u) break;
                        cur = next_op((uint32_t)cur, c_e);
                    }
                    if (ops[i].op == IR_NOP) continue;
                }

                // P4d: General GP source-copy folding across 0..2 independent ops!
                //      `MOV_RR64/MOV_RR32/MOVSXD_RR rt, rs; <0..2 indep>; <CONSUMER(rt)>` (rt dead) -> fold `rs`!
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR) &&
                    o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                    o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP) {
                    uint8_t rt = o0.r1, rs = o0.r2;
                    bool full64 = (op == IR_MOV_RR64);
                    uint16_t rt_bit = (uint16_t)(1u << rt);
                    uint16_t rs_bit = (uint16_t)(1u << rs);
                    int32_t cur = next_op(i, c_e);
                    for (int skip = 0; skip < 3 && cur >= 0; skip++) {
                        IrOp& ot = ops[cur];
                        if ((ot.flags & 0x30u) != 0u) break;
                        bool folded = false;
                        uint8_t top = ot.op;
                        // 32-bit consumers (valid for MOV_RR64, MOV_RR32, AND MOVSXD_RR!)
                        if ((is_comm_gp32(top) || top == IR_SUB_RR32 || top == IR_CMOVCC32) &&
                            ot.r2 == rt && ot.r1 != rt &&
                            gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                            ot.r2 = rs; folded = true;
                        } else if ((top == IR_CMP_RR32 || top == IR_TEST_RR32) &&
                                   (ot.r1 == rt || ot.r2 == rt) &&
                                   gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                            if (ot.r1 == rt) ot.r1 = rs;
                            if (ot.r2 == rt) ot.r2 = rs;
                            folded = true;
                        } else if (top == IR_CMP_RI32 && ot.r1 == rt &&
                                   gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                            ot.r1 = rs; folded = true;
                        } else if ((top == IR_MOV_MR32 || top == IR_MOV_MR16 || top == IR_MOV_MR8) &&
                                   ot.r2 == rt && ot.r1 != rt &&
                                   gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                            ot.r2 = rs; folded = true;
                        } else if ((top == IR_MOV_RR32 || top == IR_MOVSXD_RR ||
                                    top == IR_MOVZX_RR8 || top == IR_MOVSX_RR8 ||
                                    top == IR_MOVZX_RR16 || top == IR_MOVSX_RR16 ||
                                    top == IR_IMUL_RRI32) && ot.r2 == rt &&
                                   (ot.r1 == rt || gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e))) {
                            ot.r2 = rs; folded = true;
                        }
                        // 64-bit consumers (ONLY valid when o0 is full 64-bit MOV_RR64!)
                        else if (full64) {
                            if ((is_comm_gp64(top) || top == IR_SUB_RR64 || top == IR_CMOVCC64) &&
                                ot.r2 == rt && ot.r1 != rt &&
                                gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                                ot.r2 = rs; folded = true;
                            } else if ((top == IR_CMP_RR64 || top == IR_TEST_RR64) &&
                                       (ot.r1 == rt || ot.r2 == rt) &&
                                       gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                                if (ot.r1 == rt) ot.r1 = rs;
                                if (ot.r2 == rt) ot.r2 = rs;
                                folded = true;
                            } else if (top == IR_CMP_RI64 && ot.r1 == rt &&
                                       gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                                ot.r1 = rs; folded = true;
                            } else if (is_gp_store_any(top) && (ot.r1 == rt || ot.r2 == rt) &&
                                       gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e)) {
                                if (ot.r1 == rt) ot.r1 = rs;
                                if (ot.r2 == rt) ot.r2 = rs;
                                folded = true;
                            } else if ((is_gp_load_any(top) || top == IR_LEA || top == IR_IMUL_RRI64 || top == IR_MOV_RR64) &&
                                       ot.r2 == rt &&
                                       (ot.r1 == rt || gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e))) {
                                ot.r2 = rs; folded = true;
                            } else if (top == IR_LEA_SIB &&
                                       (ot.r2 == rt || (uint8_t)(ot.aux & 0xFFu) == rt) &&
                                       (ot.r1 == rt || gp_reg_dead_at(rt, (uint32_t)cur + 1u, c_s, c_e))) {
                                if (ot.r2 == rt) ot.r2 = rs;
                                if ((uint8_t)(ot.aux & 0xFFu) == rt) ot.aux = (ot.aux & ~0xFFu) | (uint32_t)rs;
                                folded = true;
                            }
                        }
                        if (folded) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        if (is_ctrl_flow_op(top)) break;
                        uint16_t gu, gd, xu, xd; bool wf, rf;
                        regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
                        if (((gu | gd) & rt_bit) != 0u || (gd & rs_bit) != 0u) break;
                        cur = next_op((uint32_t)cur, c_e);
                    }
                    if (ops[i].op == IR_NOP) continue;
                }

                // P4c: `MOV_RR64 RCX, pbase; <COMM_GP64|CMP_RR32/64> ...` (RCX dead)
                if (op == IR_MOV_RR64 && o0.r1 == RCX && is_work_gp(o0.r2) && o0.r2 != RCX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && gp_reg_dead_at(RCX, (uint32_t)i1 + 1u, c_s, c_e)) {
                        if (is_comm_gp64(ops[i1].op) && ops[i1].r1 == RAX && ops[i1].r2 == RCX) {
                            ops[i].op = IR_NOP;
                            ops[i1].r2 = o0.r2; my_chg = 1u;
                            continue;
                        }
                        if ((ops[i1].op == IR_CMP_RR32 || ops[i1].op == IR_CMP_RR64) &&
                            ops[i1].r1 == RCX && ops[i1].r2 != RCX) {
                            ops[i].op = IR_NOP;
                            ops[i1].r1 = o0.r2; my_chg = 1u;
                            continue;
                        }
                    }
                }

                // P4b: Scaled-index `IMUL_RRI64 RAX, RAX, {2,4,8}` / `SHL_I64 RAX, {1,2,3}` + `ADD_RR64 RAX, base`
                //      -> `IR_LEA_SIB RAX, base, (scale << 8) | RAX, 0`
                if ((op == IR_IMUL_RRI64 && o0.r1 == RAX && o0.r2 == RAX &&
                     (o0.imm == 2ULL || o0.imm == 4ULL || o0.imm == 8ULL)) ||
                    (op == IR_SHL_I64 && o0.r1 == RAX && (o0.r2 == 1u || o0.r2 == 2u || o0.r2 == 3u))) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_ADD_RR64 && ops[i1].r1 == RAX &&
                        ops[i1].r2 < 16u && ops[i1].r2 != RAX && ops[i1].r2 != RSP &&
                        flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                        uint32_t sc = (op == IR_SHL_I64) ? (uint32_t)o0.r2
                                                         : (o0.imm == 2ULL ? 1u : (o0.imm == 4ULL ? 2u : 3u));
                        ops[i] = {IR_LEA_SIB, RAX, ops[i1].r2, o0.flags, (sc << 8) | (uint32_t)RAX, 0ULL};
                        ops[i1].op = IR_NOP;
                        continue;
                    }
                }

                // P4a: Register-saved `MOV_RR64/32/MOVSXD RAX, p; PUSH RAX; ...; POP RCX; [ALU RAX, RCX]` elimination
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR) &&
                    o0.r1 == RAX && is_work_gp(o0.r2) && o0.r2 != RCX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_PUSH && ops[i1].r1 == RAX) {
                        uint8_t pbase = o0.r2;
                        uint16_t pbit = (uint16_t)(1u << pbase);
                        uint16_t rsp_bit = (uint16_t)(1u << RSP);
                        int32_t ik = -1;
                        uint32_t scan_end = ((uint32_t)i1 + 18u < c_e) ? ((uint32_t)i1 + 18u) : c_e;
                        for (uint32_t k = (uint32_t)i1 + 1u; k < scan_end; k++) {
                            if (is_tgt_c(k)) break;
                            const IrOp& ok = ops[k];
                            if (ok.op == IR_NOP) continue;
                            if (ok.op == IR_POP && ok.r1 == RCX) { ik = (int32_t)k; break; }
                            if (is_ctrl_flow_op(ok.op) || ok.op == IR_PUSH || ok.op == IR_POP) break;
                            uint16_t gu, gd, xu, xd;
                            bool wf, rf;
                            regalloc_op_effects(ok, gu, gd, xu, xd, wf, rf);
                            if ((gd & pbit) != 0u || ((gu | gd) & rsp_bit) != 0u) break;
                        }
                        if (ik > i1) {
                            bool rax_dead_inner = gp_reg_dead_at(RAX, (uint32_t)i1 + 1u, c_s, (uint32_t)ik);
                            int32_t ia = next_op((uint32_t)ik, c_e);
                            bool full_64_ok = (op == IR_MOV_RR64) ||
                                              (op == IR_MOVSXD_RR && gws.uniform_pk[pbase] == 2u) ||
                                              (op == IR_MOV_RR32  && gws.uniform_pk[pbase] == 3u);
                            if (ia >= 0 && ops[ia].r1 == RAX && ops[ia].r2 == RCX &&
                                ((is_comm_gp32(ops[ia].op)) || (is_comm_gp64(ops[ia].op) && full_64_ok)) &&
                                gp_reg_dead_at(RCX, (uint32_t)ia + 1u, c_s, c_e)) {
                                if (rax_dead_inner) ops[i].op = IR_NOP;
                                ops[i1].op = IR_NOP;
                                ops[ik].op = IR_NOP;
                                ops[ia].r2 = pbase;
                                continue;
                            } else if (full_64_ok) {
                                if (rax_dead_inner) ops[i].op = IR_NOP;
                                ops[i1].op = IR_NOP;
                                ops[ik] = {IR_MOV_RR64, RCX, pbase, ops[ik].flags, 0, 0};
                                continue;
                            }
                        }
                    }
                }

                // P1: In-place GP unary & immediate updates (64-bit, unsigned 32-bit, signed 32-bit)
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR) &&
                    o0.r1 == RAX && is_work_gp(o0.r2)) {
                    uint8_t p = o0.r2;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0) {
                        const IrOp& o1 = ops[i1];
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        // 64-bit in-place
                        if (op == IR_MOV_RR64 && is_unary_imm_gp64(o1) && i2 >= 0 &&
                            ops[i2].op == IR_MOV_RR64 && ops[i2].r1 == p && ops[i2].r2 == RAX) {
                            bool rdead = gp_reg_dead_at(RAX, (uint32_t)i2 + 1u, c_s, c_e);
                            IrOp fused = o1;
                            fused.r1 = p;
                            if (fused.op == IR_IMUL_RRI64) fused.r2 = p;
                            fused.flags = (uint8_t)(o0.flags | (o1.flags & ~1u));
                            ops[i] = fused;
                            ops[i1] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                            : IrOp{IR_MOV_RR64, RAX, p, 0, 0, 0};
                            ops[i2].op = IR_NOP;
                            continue;
                        }
                        // Unsigned 32-bit in-place
                        if (op == IR_MOV_RR32 && is_unary_imm_gp32(o1) && i2 >= 0 &&
                            ops[i2].op == IR_MOV_RR32 && ops[i2].r1 == p && ops[i2].r2 == RAX) {
                            bool rdead = gp_reg_dead_at(RAX, (uint32_t)i2 + 1u, c_s, c_e);
                            IrOp fused = o1;
                            fused.r1 = p;
                            if (fused.op == IR_IMUL_RRI32) fused.r2 = p;
                            fused.flags = (uint8_t)(o0.flags | (o1.flags & ~1u));
                            ops[i] = fused;
                            ops[i1] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                            : IrOp{IR_MOV_RR32, RAX, p, 0, 0, 0};
                            ops[i2].op = IR_NOP;
                            continue;
                        }
                        // Signed 32-bit `int` increment/decrement (`j++`, `i += 16`)
                        if ((op == IR_MOVSXD_RR || op == IR_MOV_RR64) &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 ||
                             o1.op == IR_ADD_RI32 || o1.op == IR_SUB_RI32) &&
                            o1.r1 == RAX && i2 >= 0 &&
                            (int64_t)o1.imm >= -2147483648LL && (int64_t)o1.imm <= 2147483647LL) {
                            int32_t i_sx = -1;
                            int32_t i_st = i2;
                            if (ops[i2].op == IR_MOVSXD_RR && ops[i2].r1 == RAX && ops[i2].r2 == RAX) {
                                i_sx = i2;
                                i_st = next_op((uint32_t)i2, c_e);
                            }
                            if (i_st >= 0 && ops[i_st].op == IR_MOVSXD_RR &&
                                ops[i_st].r1 == p && ops[i_st].r2 == RAX) {
                                bool is_64 = (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64);
                                if (!is_64 || flags_dead_at((uint32_t)i_st + 1u, c_s, c_e)) {
                                    bool rdead = gp_reg_dead_at(RAX, (uint32_t)i_st + 1u, c_s, c_e);
                                    uint8_t aop = (o1.op == IR_ADD_RI64 || o1.op == IR_ADD_RI32)
                                                      ? IR_ADD_RI32 : IR_SUB_RI32;
                                    ops[i]  = {aop, p, 0, o0.flags, 0, o1.imm};
                                    ops[i1] = {IR_MOVSXD_RR, p, p, 0, 0, 0};
                                    if (i_sx >= 0) ops[i_sx].op = IR_NOP;
                                    ops[i_st] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                                      : IrOp{IR_MOV_RR64, RAX, p, 0, 0, 0};
                                    continue;
                                }
                            }
                        }

                        // P2a: `MOV RAX, p; CMP_RI64/32 RAX, imm` -> `CMP_RI p, imm`
                        if ((o1.op == IR_CMP_RI64 || o1.op == IR_CMP_RI32) && o1.r1 == RAX &&
                            ((o1.flags & 4u) != 0u || gp_reg_dead_at(RAX, (uint32_t)i1 + 1u, c_s, c_e))) {
                            bool width_ok = (o1.op == IR_CMP_RI32) || is_full64_equiv(op, p);
                            if (width_ok) {
                                ops[i].op = IR_NOP;
                                ops[i1].r1 = p; my_chg = 1u;
                                continue;
                            }
                        }

                        // P2b: `MOV RAX, p1; MOV RCX, RAX; <load RAX>; <CMP/ALU>; [MOV p1, RAX]` (skips 0+ NOPs!)
                        if (o1.op == IR_MOV_RR64 && o1.r1 == RCX && o1.r2 == RAX && p != RCX && i2 >= 0) {
                            const IrOp& o2 = ops[i2];
                            int32_t i3 = next_op((uint32_t)i2, c_e);
                            if (i3 >= 0) {
                                const IrOp& o3 = ops[i3];
                                // Subcase 1: o2 loads from a GP register p2
                                if ((o2.op == IR_MOV_RR64 || o2.op == IR_MOV_RR32 || o2.op == IR_MOVSXD_RR) &&
                                    o2.r1 == RAX && is_work_gp(o2.r2) && o2.r2 != RCX) {
                                    uint8_t p2 = o2.r2;
                                    // Compare: CMP_RR RCX, RAX -> CMP_RR p1, p2
                                    if ((o3.op == IR_CMP_RR64 || o3.op == IR_CMP_RR32) &&
                                        o3.r1 == RCX && o3.r2 == RAX &&
                                        ((o3.flags & 4u) != 0u ||
                                         (gp_reg_dead_at(RAX, (uint32_t)i3 + 1u, c_s, c_e) &&
                                          gp_reg_dead_at(RCX, (uint32_t)i3 + 1u, c_s, c_e)))) {
                                        bool w_ok = (o3.op == IR_CMP_RR32) ||
                                                    (is_full64_equiv(op, p) && is_full64_equiv(o2.op, p2));
                                        if (w_ok) {
                                            ops[i].op = IR_NOP;
                                            ops[i1].op = IR_NOP;
                                            ops[i2].op = IR_NOP;
                                            ops[i3].r1 = p;
                                            ops[i3].r2 = p2; my_chg = 1u;
                                            continue;
                                        }
                                    }
                                    // Commutative ALU: ADD/AND/OR/XOR/IMUL RAX, RCX
                                    if ((is_comm_gp64(o3.op) || is_comm_gp32(o3.op)) &&
                                        o3.r1 == RAX && o3.r2 == RCX) {
                                        int32_t i4 = next_op((uint32_t)i3, c_e);
                                        bool is64 = is_comm_gp64(o3.op);
                                        // Check in-place store-back `MOV p1, RAX`
                                        if (i4 >= 0 && ops[i4].r1 == p && ops[i4].r2 == RAX &&
                                            ((is64 && op == IR_MOV_RR64 && o2.op == IR_MOV_RR64 && ops[i4].op == IR_MOV_RR64) ||
                                             (!is64 && op == IR_MOV_RR32 && o2.op == IR_MOV_RR32 && ops[i4].op == IR_MOV_RR32)) &&
                                            gp_reg_dead_at(RCX, (uint32_t)i4 + 1u, c_s, c_e)) {
                                            bool rdead = gp_reg_dead_at(RAX, (uint32_t)i4 + 1u, c_s, c_e);
                                            ops[i]  = {o3.op, p, p2, o0.flags, 0, 0};
                                            ops[i1].op = IR_NOP;
                                            ops[i2].op = IR_NOP;
                                            ops[i3].op = IR_NOP;
                                            ops[i4] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                                            : IrOp{is64 ? IR_MOV_RR64 : IR_MOV_RR32, RAX, p, 0, 0, 0};
                                            my_chg = 1u;
                                            continue;
                                        }
                                        // Otherwise: fold `p1` directly into RHS of ALU (saves 2 moves)
                                        bool w_ok = !is64 || is_full64_equiv(op, p);
                                        if (w_ok && gp_reg_dead_at(RCX, (uint32_t)i3 + 1u, c_s, c_e)) {
                                            ops[i].op = IR_NOP;
                                            ops[i1].op = IR_NOP;
                                            ops[i3].r2 = p; my_chg = 1u;
                                            continue;
                                        }
                                    }
                                    // Non-commutative SUB: `SUB RCX, RAX; MOV RAX, RCX; [MOV p1, RAX]`
                                    if ((o3.op == IR_SUB_RR64 || o3.op == IR_SUB_RR32) &&
                                        o3.r1 == RCX && o3.r2 == RAX) {
                                        int32_t i4 = next_op((uint32_t)i3, c_e);
                                        bool is64 = (o3.op == IR_SUB_RR64);
                                        if (i4 >= 0 && ops[i4].op == (is64 ? IR_MOV_RR64 : IR_MOV_RR32) &&
                                            ops[i4].r1 == RAX && ops[i4].r2 == RCX) {
                                            int32_t i5 = next_op((uint32_t)i4, c_e);
                                            if (i5 >= 0 && ops[i5].r1 == p && ops[i5].r2 == RAX &&
                                                ((is64 && op == IR_MOV_RR64 && o2.op == IR_MOV_RR64 && ops[i5].op == IR_MOV_RR64) ||
                                                 (!is64 && op == IR_MOV_RR32 && o2.op == IR_MOV_RR32 && ops[i5].op == IR_MOV_RR32)) &&
                                                gp_reg_dead_at(RCX, (uint32_t)i5 + 1u, c_s, c_e)) {
                                                bool rdead = gp_reg_dead_at(RAX, (uint32_t)i5 + 1u, c_s, c_e);
                                                ops[i]  = {o3.op, p, p2, o0.flags, 0, 0};
                                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                                ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                ops[i5] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                                                : IrOp{is64 ? IR_MOV_RR64 : IR_MOV_RR32, RAX, p, 0, 0, 0};
                                                my_chg = 1u;
                                                continue;
                                            }
                                            bool w_ok = !is64 || is_full64_equiv(o2.op, p2);
                                            if (w_ok && gp_reg_dead_at(RCX, (uint32_t)i4 + 1u, c_s, c_e)) {
                                                ops[i1].op = IR_NOP;
                                                ops[i2].op = IR_NOP;
                                                ops[i3].r1 = RAX;
                                                ops[i3].r2 = p2;
                                                ops[i4].op = IR_NOP; my_chg = 1u;
                                                continue;
                                            }
                                        }
                                    }
                                }
                                // Subcase 2: o2 loads from memory `[base + disp]` (e.g. spilled ChaCha20 state!)
                                if ((o2.op == IR_MOV_RM64 || o2.op == IR_MOV_RM32 || o2.op == IR_MOVSXD_RM) &&
                                    (o2.flags & 0x30u) == 0u && o2.r1 == RAX &&
                                    o2.r2 != RAX && o2.r2 != RCX &&
                                    (is_comm_gp64(o3.op) || is_comm_gp32(o3.op)) &&
                                    o3.r1 == RAX && o3.r2 == RCX) {
                                    bool is64 = is_comm_gp64(o3.op);
                                    int32_t i4 = next_op((uint32_t)i3, c_e);
                                    if (i4 >= 0 && ops[i4].r1 == p && ops[i4].r2 == RAX &&
                                        ((is64 && op == IR_MOV_RR64 && ops[i4].op == IR_MOV_RR64) ||
                                         (!is64 && op == IR_MOV_RR32 && ops[i4].op == IR_MOV_RR32)) &&
                                        gp_reg_dead_at(RAX, (uint32_t)i4 + 1u, c_s, c_e) &&
                                        gp_reg_dead_at(RCX, (uint32_t)i4 + 1u, c_s, c_e)) {
                                        ops[i].op  = IR_NOP;
                                        ops[i1].op = IR_NOP;
                                        ops[i3].r1 = p;
                                        ops[i3].r2 = RAX;
                                        ops[i4].op = IR_NOP; my_chg = 1u;
                                        continue;
                                    }
                                    bool w_ok = !is64 || is_full64_equiv(op, p);
                                    if (w_ok && gp_reg_dead_at(RCX, (uint32_t)i3 + 1u, c_s, c_e)) {
                                        ops[i].op  = IR_NOP;
                                        ops[i1].op = IR_NOP;
                                        ops[i3].r2 = p; my_chg = 1u;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }

                // P3c: `MOV_RM32/64 RCX, [base+disp]; MOV_RR32/64 RAX, p; <COMM_ALU> RAX, RCX` (RCX dead)
                //      -> `MOV_RM32/64 RAX, [base+disp]; <COMM_ALU> RAX, p`
                if ((op == IR_MOV_RM32 || op == IR_MOV_RM64) && o0.r1 == RCX && o0.r2 != RAX && o0.r2 != RCX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0) {
                        const IrOp& o1 = ops[i1];
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        if (i2 >= 0 &&
                            ((op == IR_MOV_RM32 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) && is_comm_gp32(ops[i2].op)) ||
                             (op == IR_MOV_RM64 && o1.op == IR_MOV_RR64 && is_comm_gp64(ops[i2].op))) &&
                            o1.r1 == RAX && is_work_gp(o1.r2) && o1.r2 != RCX &&
                            ops[i2].r1 == RAX && ops[i2].r2 == RCX &&
                            gp_reg_dead_at(RCX, (uint32_t)i2 + 1u, c_s, c_e)) {
                            ops[i].r1  = RAX;
                            ops[i1].op = IR_NOP;
                            ops[i2].r2 = o1.r2; my_chg = 1u;
                            continue;
                        }
                    }
                }

                // P3b: General `MOV_RR64 RCX, RAX; MOV_RR* RAX, p2; <COMM_ALU> RAX, RCX` -> `<COMM_ALU> RAX, p2`
                if (op == IR_MOV_RR64 && o0.r1 == RCX && o0.r2 == RAX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0) {
                        const IrOp& o1 = ops[i1];
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        if (i2 >= 0 &&
                            (o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) &&
                            o1.r1 == RAX && is_work_gp(o1.r2) && o1.r2 != RCX) {
                            const IrOp& o2 = ops[i2];
                            bool match64 = is_comm_gp64(o2.op) && is_full64_equiv(o1.op, o1.r2);
                            bool match32 = is_comm_gp32(o2.op);
                            if ((match64 || match32) && o2.r1 == RAX && o2.r2 == RCX &&
                                gp_reg_dead_at(RCX, (uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i].op  = IR_NOP;
                                ops[i1].op = IR_NOP;
                                ops[i2].r2 = o1.r2; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // P3a: 2-op GP copy-shuttle collapse (load/LEA/IMUL/move into RAX -> move to dst, RAX dead)
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                     op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                     op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                     op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16 ||
                     op == IR_LEA || op == IR_LEA_SIB || op == IR_LEA_RIP_RELOC ||
                     op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
                     op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
                     op == IR_POPCNT64 || op == IR_POPCNT32 ||
                     op == IR_MOVQ_RX || op == IR_MOVD_RX ||
                     op == IR_CVTTSD2SI64 || op == IR_CVTTSS2SI64) &&
                    o0.r1 == RAX) {
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                        const IrOp& o1 = ops[i1];
                        if ((o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) &&
                            o1.r2 == RAX && is_work_gp(o1.r1) &&
                            gp_reg_dead_at(RAX, (uint32_t)i1 + 1u, c_s, c_e)) {
                            uint8_t dst = o1.r1;
                            if (op == IR_MOV_RR64 && o1.op == IR_MOV_RR64) {
                                ops[i] = (dst == o0.r2) ? IrOp{IR_NOP, 0, 0, o0.flags, 0, 0}
                                                        : IrOp{IR_MOV_RR64, dst, o0.r2, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (op == IR_MOV_RR32 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64)) {
                                ops[i] = {IR_MOV_RR32, dst, o0.r2, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (op == IR_MOVSXD_RR && (o1.op == IR_MOVSXD_RR || o1.op == IR_MOV_RR64)) {
                                ops[i] = {IR_MOVSXD_RR, dst, o0.r2, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (op == IR_MOV_RI64 && o1.op == IR_MOV_RR64) {
                                ops[i].r1 = dst;
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (op == IR_MOV_RI64 && o1.op == IR_MOVSXD_RR) {
                                uint64_t sext = (uint64_t)(int64_t)(int32_t)o0.imm;
                                if (((o0.imm == 0ULL) == (sext == 0ULL)) || flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                                    ops[i] = {IR_MOV_RI64, dst, 0, o0.flags, 0, sext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    continue;
                                }
                            }
                            if ((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o1.op == IR_MOV_RR32) {
                                uint64_t zext = (uint64_t)(uint32_t)o0.imm;
                                if (((o0.imm == 0ULL) == (zext == 0ULL)) || flags_dead_at((uint32_t)i1 + 1u, c_s, c_e)) {
                                    ops[i] = {IR_MOV_RI32, dst, 0, o0.flags, 0, zext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    continue;
                                }
                            }
                            if ((op == IR_MOV_RM64 || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                                 op == IR_LEA || op == IR_LEA_SIB || op == IR_LEA_RIP_RELOC ||
                                 op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
                                 op == IR_IMUL_RRI64 || op == IR_POPCNT64 ||
                                 op == IR_MOVQ_RX || op == IR_CVTTSD2SI64 || op == IR_CVTTSS2SI64) &&
                                o1.op == IR_MOV_RR64) {
                                ops[i].r1 = dst;
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if ((op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                                 op == IR_IMUL_RRI32 || op == IR_POPCNT32 || op == IR_MOVD_RX) &&
                                (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64)) {
                                ops[i].r1 = dst;
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (op == IR_MOVSXD_RM && (o1.op == IR_MOVSXD_RR || o1.op == IR_MOV_RR64)) {
                                ops[i].r1 = dst;
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // =============================================================
                // P5: XMM SHUTTLE-COPY & BINARY FP FUSION (double & float!)
                // =============================================================

                // P5d (Commutative chain fold — BOTH liveness-free AND dead-XMM0 forms!):
                // `MOVS*_RR XMM0, XMM1; MOVS*_RR XMM1, xa; COMM_FP XMM1, XMM0; [MOVS*_RR XMM0, XMM1]`
                // -> `COMM_FP XMM1, xa; [MOVS*_RR XMM0, XMM1]`
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM0 && o0.r2 == XMM1) {
                    const bool is_sd = (op == IR_MOVSD_RR);
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == op && ops[i1].r1 == XMM1 &&
                        ops[i1].r2 != XMM0 && ops[i1].r2 != XMM1) {
                        uint8_t xa = ops[i1].r2;
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        if (i2 >= 0 && (is_sd ? is_sd_binop(ops[i2].op) : is_ss_binop(ops[i2].op)) &&
                            is_fp_comm(ops[i2].op) && ops[i2].r1 == XMM1 && ops[i2].r2 == XMM0) {
                            int32_t i3 = next_op((uint32_t)i2, c_e);
                            if ((i3 >= 0 && ops[i3].op == op && ops[i3].r1 == XMM0 && ops[i3].r2 == XMM1) ||
                                xmm_reg_dead_at(XMM0, (uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i].op  = IR_NOP;
                                ops[i1].op = IR_NOP;
                                ops[i2].r2 = xa; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                }

                // P5e: General XMM 2-address shuttle coalescing & 0..2-op XMM source copy folding!
                //      1) `MOVS*_RR xt, xd; <FP_OP> xt, xs; MOVS*_RR xd, xt` (xt dead) -> `<FP_OP> xd, xs`
                //      2) `MOVS*_RR xt, xsrc; <0..2 indep>; <FP_CONSUMER(xt)>` (xt dead) -> fold `xsrc`!
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u) {
                    const bool is_sd = (op == IR_MOVSD_RR);
                    uint8_t xt = o0.r1, xs = o0.r2;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (is_sd ? is_sd_binop(ops[i1].op) : is_ss_binop(ops[i1].op)) &&
                        ops[i1].r1 == xt && ops[i1].r2 != xt) {
                        uint8_t rhs = ops[i1].r2;
                        int32_t i2 = next_op((uint32_t)i1, c_e);
                        if (i2 >= 0 && ops[i2].op == op && ops[i2].r2 == xt && ops[i2].r1 != xt &&
                            xmm_reg_dead_at(xt, (uint32_t)i2 + 1u, c_s, c_e)) {
                            uint8_t xd = ops[i2].r1;
                            if (xd == xs) {
                                ops[i] = {ops[i1].op, xd, rhs, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (xd == rhs && is_fp_comm(ops[i1].op)) {
                                ops[i] = {ops[i1].op, xd, xs, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                            if (xd != rhs) {
                                ops[i]  = {op, xd, xs, o0.flags, 0, 0};
                                ops[i1] = {ops[i1].op, xd, rhs, 0, 0, 0};
                                ops[i2].op = IR_NOP; my_chg = 1u;
                                continue;
                            }
                        }
                    }
                    // General 0..2-op XMM source copy fold
                    uint16_t xt_bit = (uint16_t)(1u << xt);
                    uint16_t xs_bit = (uint16_t)(1u << xs);
                    int32_t cur = i1;
                    for (int skip = 0; skip < 3 && cur >= 0; skip++) {
                        IrOp& ot = ops[cur];
                        if ((ot.flags & 0x30u) != 0u) break;
                        bool folded = false;
                        uint8_t top = ot.op;
                        if ((is_sd ? is_sd_binop(top) : is_ss_binop(top)) &&
                            ot.r2 == xt && ot.r1 != xt &&
                            xmm_reg_dead_at(xt, (uint32_t)cur + 1u, c_s, c_e)) {
                            ot.r2 = xs; folded = true;
                        } else if (top == (is_sd ? IR_UCOMISD : IR_UCOMISS) &&
                                   (ot.r1 == xt || ot.r2 == xt) &&
                                   xmm_reg_dead_at(xt, (uint32_t)cur + 1u, c_s, c_e)) {
                            if (ot.r1 == xt) ot.r1 = xs;
                            if (ot.r2 == xt) ot.r2 = xs;
                            folded = true;
                        } else if (top == (is_sd ? IR_MOVSD_MX : IR_MOVSS_MX) &&
                                   ot.r2 == xt &&
                                   xmm_reg_dead_at(xt, (uint32_t)cur + 1u, c_s, c_e)) {
                            ot.r2 = xs; folded = true;
                        } else if ((top == op || (is_sd ? (top == IR_CVTSD2SS || top == IR_CVTTSD2SI64)
                                                        : (top == IR_CVTSS2SD || top == IR_CVTTSS2SI64))) &&
                                   ot.r2 == xt &&
                                   ((top == op && ot.r1 == xt) || xmm_reg_dead_at(xt, (uint32_t)cur + 1u, c_s, c_e))) {
                            ot.r2 = xs; folded = true;
                        }
                        if (folded) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        if (is_ctrl_flow_op(top)) break;
                        uint16_t gu, gd, xu, xd; bool wf, rf;
                        regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
                        if (((xu | xd) & xt_bit) != 0u || (xd & xs_bit) != 0u) break;
                        cur = next_op((uint32_t)cur, c_e);
                    }
                    if (ops[i].op == IR_NOP) continue;
                }

                // P5c: Direct XMM RHS fold: `MOVS*_RR XMM0, xb (xb != XMM0); OP XMM1, XMM0` (XMM0 dead)
                //      -> `OP XMM1, xb` (collapses Horner chains & squaring!)
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM0 && o0.r2 != XMM0) {
                    const bool is_sd = (op == IR_MOVSD_RR);
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && (is_sd ? is_sd_binop(ops[i1].op) : is_ss_binop(ops[i1].op)) &&
                        ops[i1].r1 == XMM1 && ops[i1].r2 == XMM0 &&
                        xmm_reg_dead_at(XMM0, (uint32_t)i1 + 1u, c_s, c_e)) {
                        ops[i].op  = IR_NOP;
                        ops[i1].r2 = o0.r2;
                        continue;
                    }
                    // Also `MOVS*_RR XMM0, xb; MOVS*_MX [base+disp], XMM0` (XMM0 dead) -> `MOVS*_MX [base+disp], xb`
                    if (i1 >= 0 && ops[i1].op == (is_sd ? IR_MOVSD_MX : IR_MOVSS_MX) &&
                        (ops[i1].flags & 0x30u) == 0u && ops[i1].r2 == XMM0 &&
                        xmm_reg_dead_at(XMM0, (uint32_t)i1 + 1u, c_s, c_e)) {
                        ops[i].op  = IR_NOP;
                        ops[i1].r2 = o0.r2;
                        continue;
                    }
                }

                // P5a: 2-op XMM shuttle collapse (write XMM0/XMM1 -> copy to xd, src scratch dead)
                if ((op == IR_MOVSD_RR || op == IR_MOVSD_XM || op == IR_MOVQ_XR ||
                     op == IR_CVTSI2SD64 || op == IR_CVTSS2SD) &&
                    (o0.r1 == XMM0 || o0.r1 == XMM1)) {
                    uint8_t xtmp = o0.r1;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOVSD_RR && ops[i1].r2 == xtmp && ops[i1].r1 != xtmp &&
                        xmm_reg_dead_at(xtmp, (uint32_t)i1 + 1u, c_s, c_e)) {
                        uint8_t xd = ops[i1].r1;
                        if (op == IR_MOVSD_RR && xd == o0.r2) {
                            ops[i].op = IR_NOP;
                        } else {
                            ops[i].r1 = xd;
                        }
                        ops[i1].op = IR_NOP;
                        continue;
                    }
                }
                if ((op == IR_MOVSS_RR || op == IR_MOVSS_XM || op == IR_MOVD_XR ||
                     op == IR_CVTSI2SS64 || op == IR_CVTSD2SS) &&
                    (o0.r1 == XMM0 || o0.r1 == XMM1)) {
                    uint8_t xtmp = o0.r1;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0 && ops[i1].op == IR_MOVSS_RR && ops[i1].r2 == xtmp && ops[i1].r1 != xtmp &&
                        xmm_reg_dead_at(xtmp, (uint32_t)i1 + 1u, c_s, c_e)) {
                        uint8_t xd = ops[i1].r1;
                        if (op == IR_MOVSS_RR && xd == o0.r2) {
                            ops[i].op = IR_NOP;
                        } else {
                            ops[i].r1 = xd;
                        }
                        ops[i1].op = IR_NOP;
                        continue;
                    }
                }

                // P5b: Binary FP shuttle fusion starting at `MOVS*_RR XMM1, xa`
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM1) {
                    const bool is_sd = (op == IR_MOVSD_RR);
                    const uint8_t mov_op = is_sd ? IR_MOVSD_RR : IR_MOVSS_RR;
                    const uint8_t ucom_op = is_sd ? IR_UCOMISD : IR_UCOMISS;
                    uint8_t xa = o0.r2;
                    int32_t i1 = next_op(i, c_e);
                    if (i1 >= 0) {
                        const IrOp& o1 = ops[i1];
                        // Form X1d (Squaring / self-op): `MOV XMM1, XMM0; OP XMM1, XMM0; MOV XMM0, XMM1`
                        if (xa == XMM0 && (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
                            o1.r1 == XMM1 && o1.r2 == XMM0) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r1 == XMM0 && ops[i2].r2 == XMM1 &&
                                xmm_reg_dead_at(XMM1, (uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i] = {o1.op, XMM0, XMM0, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP;
                                ops[i2].op = IR_NOP;
                                continue;
                            }
                        }
                        // Form X1e (Already-folded RHS `MOV XMM1, xa; OP XMM1, xb; MOV xd, XMM1`):
                        if (xa != XMM0 && xa != XMM1 &&
                            (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
                            o1.r1 == XMM1 && o1.r2 != XMM0 && o1.r2 != XMM1) {
                            uint8_t xb = o1.r2;
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r2 == XMM1 &&
                                ops[i2].r1 != XMM1 &&
                                xmm_reg_dead_at(XMM1, (uint32_t)i2 + 1u, c_s, c_e)) {
                                uint8_t xd = ops[i2].r1;
                                if (xd == xa) {
                                    ops[i] = {o1.op, xa, xb, o0.flags, 0, 0};
                                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                    continue;
                                }
                                if (xd == xb && is_fp_comm(o1.op)) {
                                    ops[i] = {o1.op, xb, xa, o0.flags, 0, 0};
                                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                    continue;
                                }
                                if (xd != xb) {
                                    ops[i]  = {mov_op, xd, xa, o0.flags, 0, 0};
                                    ops[i1] = {o1.op, xd, xb, 0, 0, 0};
                                    ops[i2].op = IR_NOP;
                                    continue;
                                }
                                if (is_fp_comm(o1.op)) {
                                    ops[i]  = {mov_op, xd, xb, o0.flags, 0, 0};
                                    ops[i1] = {o1.op, xd, xa, 0, 0, 0};
                                    ops[i2].op = IR_NOP;
                                    continue;
                                }
                            }
                        }
                        // Form X1c (Commutative with RHS already in XMM0):
                        // `MOV XMM1, xa; {ADD|MUL} XMM1, XMM0; MOV XMM0, XMM1` -> `{ADD|MUL} XMM0, xa`
                        if (xa != XMM0 && xa != XMM1 &&
                            (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
                            is_fp_comm(o1.op) && o1.r1 == XMM1 && o1.r2 == XMM0) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r1 == XMM0 && ops[i2].r2 == XMM1 &&
                                xmm_reg_dead_at(XMM1, (uint32_t)i2 + 1u, c_s, c_e)) {
                                ops[i] = {o1.op, XMM0, xa, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP;
                                ops[i2].op = IR_NOP;
                                continue;
                            }
                        }
                        // Form X1a / X1b / X2: `MOV XMM1, xa; MOV XMM0, xb; <OP|UCOMI> XMM1, XMM0; ...`
                        if (o1.op == mov_op && o1.r1 == XMM0 && o1.r2 != XMM0 && o1.r2 != XMM1) {
                            uint8_t xb = o1.r2;
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0) {
                                const IrOp& o2 = ops[i2];
                                // X2: FP compare `UCOMISD/SS XMM1, XMM0` -> `UCOMISD/SS xa, xb`
                                if (o2.op == ucom_op && o2.r1 == XMM1 && o2.r2 == XMM0 &&
                                    xmm_reg_dead_at(XMM1, (uint32_t)i2 + 1u, c_s, c_e) &&
                                    xmm_reg_dead_at(XMM0, (uint32_t)i2 + 1u, c_s, c_e)) {
                                    ops[i].op = IR_NOP;
                                    ops[i1].op = IR_NOP;
                                    ops[i2].r1 = xa;
                                    ops[i2].r2 = xb;
                                    continue;
                                }
                                // X1a/X1b: `OP XMM1, XMM0; MOV XMM0, XMM1; [MOV xd, XMM0]`
                                // OR direct `OP XMM1, XMM0; MOV xd, XMM1` (when P5a already folded XMM0!)
                                if ((is_sd ? is_sd_binop(o2.op) : is_ss_binop(o2.op)) &&
                                    o2.r1 == XMM1 && o2.r2 == XMM0) {
                                    int32_t i3 = next_op((uint32_t)i2, c_e);
                                    if (i3 >= 0 && ops[i3].op == mov_op && ops[i3].r2 == XMM1) {
                                        // Direct `MOV xd, XMM1` (xd != XMM0 && xd != XMM1)
                                        if (ops[i3].r1 != XMM0 && ops[i3].r1 != XMM1 &&
                                            xa != XMM0 && xa != XMM1 &&
                                            xmm_reg_dead_at(XMM0, (uint32_t)i3 + 1u, c_s, c_e) &&
                                            xmm_reg_dead_at(XMM1, (uint32_t)i3 + 1u, c_s, c_e)) {
                                            uint8_t xd = ops[i3].r1;
                                            if (xd == xa) {
                                                ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                                continue;
                                            }
                                            if (xd == xb && is_fp_comm(o2.op)) {
                                                ops[i] = {o2.op, xb, xa, o0.flags, 0, 0};
                                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                                continue;
                                            }
                                            if (xd != xb) {
                                                ops[i]  = {mov_op, xd, xa, o0.flags, 0, 0};
                                                ops[i1] = {o2.op, xd, xb, 0, 0, 0};
                                                ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                                continue;
                                            }
                                            if (is_fp_comm(o2.op)) {
                                                ops[i]  = {mov_op, xd, xb, o0.flags, 0, 0};
                                                ops[i1] = {o2.op, xd, xa, 0, 0, 0};
                                                ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                                continue;
                                            }
                                        }
                                        if (ops[i3].r1 == XMM0) {
                                            // Form X1b (Horner chain, xa == XMM0): 4 ops -> 1 op `OP XMM0, xb`!
                                            if (xa == XMM0 && xmm_reg_dead_at(XMM1, (uint32_t)i3 + 1u, c_s, c_e)) {
                                                ops[i] = {o2.op, XMM0, xb, o0.flags, 0, 0};
                                                ops[i1].op = IR_NOP;
                                                ops[i2].op = IR_NOP;
                                                ops[i3].op = IR_NOP;
                                                continue;
                                            }
                                            // Form X1a (xa != XMM0 && xa != XMM1)
                                            if (xa != XMM0 && xa != XMM1) {
                                                int32_t i4 = next_op((uint32_t)i3, c_e);
                                                if (i4 >= 0 && ops[i4].op == mov_op && ops[i4].r2 == XMM0 &&
                                                    ops[i4].r1 != XMM0 && ops[i4].r1 != XMM1 &&
                                                    xmm_reg_dead_at(XMM0, (uint32_t)i4 + 1u, c_s, c_e) &&
                                                    xmm_reg_dead_at(XMM1, (uint32_t)i4 + 1u, c_s, c_e)) {
                                                    uint8_t xd = ops[i4].r1;
                                                    if (xd == xa) {
                                                        ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                                        ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                        continue;
                                                    }
                                                    if (xd == xb && is_fp_comm(o2.op)) {
                                                        ops[i] = {o2.op, xb, xa, o0.flags, 0, 0};
                                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                                        ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                        continue;
                                                    }
                                                    if (xd != xb) {
                                                        ops[i]  = {mov_op, xd, xa, o0.flags, 0, 0};
                                                        ops[i1] = {o2.op, xd, xb, 0, 0, 0};
                                                        ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                        continue;
                                                    }
                                                    if (is_fp_comm(o2.op)) {
                                                        ops[i]  = {mov_op, xd, xb, o0.flags, 0, 0};
                                                        ops[i1] = {o2.op, xd, xa, 0, 0, 0};
                                                        ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                        continue;
                                                    }
                                                }
                                                if (xmm_reg_dead_at(XMM1, (uint32_t)i3 + 1u, c_s, c_e)) {
                                                    ops[i]  = {mov_op, XMM0, xa, o0.flags, 0, 0};
                                                    ops[i1] = {o2.op, XMM0, xb, 0, 0, 0};
                                                    ops[i2].op = IR_NOP;
                                                    ops[i3].op = IR_NOP;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
                                // Alternate `OP XMM0, XMM1` form (commutative)
                                if ((is_sd ? is_sd_binop(o2.op) : is_ss_binop(o2.op)) &&
                                    is_fp_comm(o2.op) && o2.r1 == XMM0 && o2.r2 == XMM1 &&
                                    xa != XMM0 && xa != XMM1 &&
                                    xmm_reg_dead_at(XMM1, (uint32_t)i2 + 1u, c_s, c_e)) {
                                    int32_t i3 = next_op((uint32_t)i2, c_e);
                                    if (i3 >= 0 && ops[i3].op == mov_op && ops[i3].r2 == XMM0 &&
                                        ops[i3].r1 == xa && xmm_reg_dead_at(XMM0, (uint32_t)i3 + 1u, c_s, c_e)) {
                                        ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                        continue;
                                    }
                                    ops[i].op = IR_NOP;
                                    ops[i2].r2 = xa;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_chg != 0u) == 0 && pass >= 1) break;
        __syncwarp();
    }

    if (d_opt_tr && lane == 0) {
        uint64_t t_end = clock64();
        uint32_t kclk = (uint32_t)((t_end - t_all) >> 10);
        if (kclk > atomicMax(&d_opt_tr->max_kclk, kclk)) {
            d_opt_tr->tu_id = d_jobs[jid].tu_id; d_opt_tr->sym_id = d_jobs[jid].sym_id; d_opt_tr->ir_len = n;
            d_opt_tr->s0_kclk = (uint32_t)((t_s1 - t_s0) >> 10);
            d_opt_tr->s1_kclk = (uint32_t)((t_s2cand - t_s1) >> 10);
            d_opt_tr->s2_setjmp_kclk = 0u;
            d_opt_tr->s2_cand_kclk = (uint32_t)((t_s2lea - t_s2cand) >> 10);
            d_opt_tr->s2_lea_kclk = (uint32_t)((t_s2rew - t_s2lea) >> 10);
            d_opt_tr->s2_rew_kclk = (uint32_t)((t_s3 - t_s2rew) >> 10);
            d_opt_tr->s3_kclk = (uint32_t)((t_end - t_s3) >> 10);
            d_opt_tr->nc = ws.n_leas;
        }
    }
}

__global__ void k_arch_d_opt_regalloc(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    const char* __restrict__ d_src,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    OptTraceRec* __restrict__ d_opt_tr,
    RegAllocWarpScratch* __restrict__ d_warp_scr)
{
    __shared__ OptWarpSmem s_warps[4];
    uint32_t warp_id = threadIdx.x >> 5;
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t g_warp  = blockIdx.x * 4u + warp_id;
    OptWarpSmem& ws  = s_warps[warp_id];
    RegAllocWarpScratch& gws = d_warp_scr[g_warp];
    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        opt_regalloc_warp(jid, lane, ws, gws, d_jobs, d_envs, d_src, d_ir_arena, d_meta, d_opt_tr);
        __syncwarp();
    }
}

} // namespace

namespace arch_d {

void launch_opt_regalloc(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    const char* d_src,
    uint32_t num_jobs,
    uint32_t* d_next_job,
    IrOp* d_ir_arena,
    IrFuncMeta* d_meta,
    OptTraceRec* d_opt_tr)
{
    if (num_jobs == 0u) return;
    uint32_t blocks = warp_blocks;
    uint32_t max_needed = (num_jobs + 3u) / 4u;
    if (blocks > max_needed) blocks = max_needed;
    if (blocks > 64u) blocks = 64u;
    if (blocks < 1u) blocks = 1u;

    static std::mutex s_scr_mu;
    static DevBuf s_scr_buf;
    RegAllocWarpScratch* d_scr = nullptr;
    {
        std::lock_guard<std::mutex> lk(s_scr_mu);
        d_scr = s_scr_buf.ensure<RegAllocWarpScratch>((size_t)blocks * 4ULL);
    }

    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() { gpu_prefer_max_l1(k_arch_d_opt_regalloc); });
    k_arch_d_opt_regalloc<<<blocks, 128>>>(
        d_jobs, d_sorted_job_idx, d_envs, d_src, num_jobs, d_next_job, d_ir_arena, d_meta, d_opt_tr, d_scr);
}

} // namespace arch_d
