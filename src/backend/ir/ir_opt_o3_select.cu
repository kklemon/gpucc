#include "backend/ir/ir_opt_o3_select.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <mutex>

namespace {

static constexpr uint32_t MAX_CMOV_IR_OPS     = 8192u;
static constexpr uint32_t MAX_POST_RA_COMPACT = 4096u;
static constexpr uint32_t MAX_CFG_BBS         = 256u;
static constexpr uint32_t SLOT_HT_CAP         = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS     = 192u;
static constexpr uint32_t WARPS_PER_BLOCK     = 4u;
static constexpr uint32_t BLOCK_THREADS       = WARPS_PER_BLOCK * 32u;

static constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
static constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
static constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
static constexpr uint64_t H_LONGJMP   = fnv1a_cstr("longjmp");
static constexpr uint64_t H__LONGJMP  = fnv1a_cstr("_longjmp");
static constexpr uint64_t H_SIGLONGJMP= fnv1a_cstr("siglongjmp");
static constexpr uint64_t H_VFORK     = fnv1a_cstr("vfork");
static constexpr uint64_t H_ALLOCA    = fnv1a_cstr("alloca");
static constexpr uint64_t H_BALLOCA   = fnv1a_cstr("__builtin_alloca");

__device__ __forceinline__ bool is_hazard_callee_hash(uint64_t nh) {
    return nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP ||
           nh == H_LONGJMP || nh == H__LONGJMP || nh == H_SIGLONGJMP ||
           nh == H_VFORK || nh == H_ALLOCA || nh == H_BALLOCA;
}

__device__ __forceinline__ bool job_is_dead_or_dup(const FuncJob& fj) {
    if (fj.func_flags & 512u) return true; // FJ_ICF_DUP
    if (fj.func_flags & 64u)  return true; // Mini-GAS inline-asm path
    if ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) return true; // pruned dead & not needed by ICF
    return false;
}

__device__ __forceinline__ bool is_callee_saved_gp(uint8_t r) {
    return r == RBX || r == R12 || r == R13 || r == R14 || r == R15;
}

__device__ __forceinline__ bool is_caller_scratch_gp(uint8_t r) {
    return r < 16u && r != RSP && r != RBP && !is_callee_saved_gp(r);
}

// ============================================================
// Exact x86-64 / SSE2 Register & EFLAGS Use-Def Table (all 147 IR opcodes)
// ============================================================
struct SelOpEff {
    uint16_t gu;
    uint16_t gd;
    uint16_t xu;
    uint16_t xd;
    uint8_t  fl; // bit0=writes_flags, bit1=reads_flags
};

__device__ __noinline__ SelOpEff sel_op_effects(const IrOp& o) {
    SelOpEff e{0u, 0u, 0u, 0u, 0u};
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
            if (o.imm != 0ULL || o.aux > 16u) e.fl = 1u;
            break;
        case IR_PUSH:
            e.gu = gbit(o.r1) | gbit(RSP);
            e.gd = gbit(RSP);
            break;
        case IR_POP:
            e.gu = gbit(RSP);
            e.gd = gbit(o.r1) | gbit(RSP);
            break;
        case IR_MOV_RR64:
        case IR_MOV_RR32:
        case IR_MOVSX_RR8:
        case IR_MOVZX_RR8:
        case IR_MOVSX_RR16:
        case IR_MOVZX_RR16:
        case IR_MOVSXD_RR:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_MOV_RI64:
        case IR_MOV_RI32:
            e.gd = gbit(o.r1);
            // CRITICAL: mov_ri64/32 with imm == 0 lowers to `xor r32, r32` which CLOBBERS EFLAGS!
            if (o.imm == 0ULL) e.fl = 1u;
            break;
        case IR_MOV_RM64:
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_MOV_MR64:
        case IR_MOV_MR32:
        case IR_MOV_MR16:
        case IR_MOV_MR8:
            e.gu = gbit(o.r1) | gbit(o.r2);
            break;
        case IR_LEA:
            if (o.r2 != 255u) e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_LEA_RIP_RELOC:
        case IR_MOV_RIP_GOT:
        case IR_MOV_SYM_32S:
            e.gd = gbit(o.r1);
            break;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_XOR_RR64:
        case IR_XOR_RR32:
            e.gu = (o.r1 == o.r2) ? 0u : (uint16_t)(gbit(o.r1) | gbit(o.r2));
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMP_RR64: case IR_TEST_RR64:
        case IR_CMP_RR32: case IR_TEST_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.fl = 1u;
            break;
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMP_RI64:
        case IR_CMP_RI32:
            e.gu = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_IMUL_RRI64:
        case IR_IMUL_RRI32:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CQO:
        case IR_CDQ:
            e.gu = gbit(RAX);
            e.gd = gbit(RDX);
            break;
        case IR_IDIV64: case IR_DIV64:
        case IR_IDIV32: case IR_DIV32:
            e.gu = gbit(RAX) | gbit(RDX) | gbit(o.r1);
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_MUL64:
        case IR_IMUL64:
            e.gu = gbit(RAX) | gbit(o.r1);
            e.gd = gbit(RAX) | gbit(RDX);
            e.fl = 1u;
            break;
        case IR_NEG64: case IR_NEG32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_NOT64: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
            e.gu = gbit(o.r1) | gbit(RCX);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_CMOVCC64:
        case IR_CMOVCC32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 2u;
            break;
        case IR_LEA_SIB:
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | gbit((uint8_t)(o.aux & 0xFFu));
            e.gd = gbit(o.r1);
            break;
        case IR_SETCC:
            e.gd = gbit(o.r2);
            e.fl = 2u;
            break;
        case IR_JCC:
            e.fl = 2u;
            break;
        case IR_CALL_SYM:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
            e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
            e.xu = 0x00FFu;
            e.xd = 0xFFFFu;
            e.fl = 1u;
            break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                e.gu = 0xFFFFu; e.xu = 0xFFFFu; e.fl = 2u;
            } else {
                e.gu = gbit(o.r1) | gbit(RAX) | gbit(RDI) | gbit(RSI) | gbit(RDX) | gbit(RCX) | gbit(R8) | gbit(R9) | gbit(RSP);
                e.gd = gbit(RAX) | gbit(RCX) | gbit(RDX) | gbit(RSI) | gbit(RDI) | gbit(R8) | gbit(R9) | gbit(R10) | gbit(R11);
                e.xu = 0x00FFu;
                e.xd = 0xFFFFu;
                e.fl = 1u;
            }
            break;
        case IR_REP_MOVSB:
            e.gu = gbit(RDI) | gbit(RSI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RSI) | gbit(RCX);
            break;
        case IR_REP_STOSB:
            e.gu = gbit(RAX) | gbit(RDI) | gbit(RCX);
            e.gd = gbit(RDI) | gbit(RCX);
            break;
        case IR_BSR32: case IR_BSR64: case IR_BSF32: case IR_BSF64:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_POPCNT32: case IR_POPCNT64:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = 1u;
            break;
        case IR_MOVSD_RR: case IR_MOVSS_RR:
        case IR_CVTSS2SD: case IR_CVTSD2SS:
            e.xu = xbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVSD_XM: case IR_MOVSS_XM:
            e.gu = gbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVSD_MX: case IR_MOVSS_MX:
            e.gu = gbit(o.r1);
            e.xu = xbit(o.r2);
            break;
        case IR_MOVQ_XR: case IR_MOVD_XR:
        case IR_CVTSI2SD64: case IR_CVTSI2SS64:
            e.gu = gbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_MOVQ_RX: case IR_MOVD_RX:
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            e.xu = xbit(o.r2);
            e.gd = gbit(o.r1);
            break;
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.xd = xbit(o.r1);
            break;
        case IR_UCOMISD: case IR_UCOMISS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.fl = 1u;
            break;
        case IR_PXOR_XX:
            e.xu = (o.r1 == o.r2) ? 0u : (uint16_t)(xbit(o.r1) | xbit(o.r2));
            e.xd = xbit(o.r1);
            break;
        case IR_XCHG_MR:
        case IR_LOCK_XADD_MR:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            if (o.op == IR_LOCK_XADD_MR) e.fl = 1u;
            break;
        case IR_LOCK_CMPXCHG_MR:
            e.gu = gbit(RAX) | gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(RAX);
            e.fl = 1u;
            break;
        case IR_LEA_TLS:
            e.gd = gbit(RAX) | gbit(o.r1);
            e.fl = 1u;
            break;
        default:
            e.gu = 0xFFFFu; e.gd = 0xFFFFu;
            e.xu = 0xFFFFu; e.xd = 0xFFFFu;
            e.fl = 3u;
            break;
    }
    return e;
}

__device__ __forceinline__ bool is_gp_load_op(uint8_t op, uint8_t& out_w) {
    switch (op) {
        case IR_MOV_RM64:   out_w = 8u; return true;
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:  out_w = 4u; return true;
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16: out_w = 2u; return true;
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:  out_w = 1u; return true;
        default:            out_w = 0u; return false;
    }
}

__device__ __forceinline__ bool is_any_mem_load(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    out_xmm = false;
    if (is_gp_load_op(op, out_w)) return true;
    if (op == IR_MOVSD_XM) { out_w = 8u; out_xmm = true; return true; }
    if (op == IR_MOVSS_XM) { out_w = 4u; out_xmm = true; return true; }
    out_w = 0u;
    return false;
}

__device__ __forceinline__ bool is_any_mem_store(uint8_t op, uint8_t& out_w, bool& out_xmm) {
    out_xmm = false;
    switch (op) {
        case IR_MOV_MR64: out_w = 8u; return true;
        case IR_MOV_MR32: out_w = 4u; return true;
        case IR_MOV_MR16: out_w = 2u; return true;
        case IR_MOV_MR8:  out_w = 1u; return true;
        case IR_MOVSD_MX: out_w = 8u; out_xmm = true; return true;
        case IR_MOVSS_MX: out_w = 4u; out_xmm = true; return true;
        default:          out_w = 0u; return false;
    }
}

__device__ __forceinline__ bool is_int_cmp_or_test(uint8_t op) {
    // STRICTLY INTEGER ONLY! NEVER IR_UCOMISD / IR_UCOMISS (IEEE-754 NaN safety)!
    return op == IR_CMP_RR64 || op == IR_CMP_RR32 ||
           op == IR_CMP_RI64 || op == IR_CMP_RI32 ||
           op == IR_TEST_RR64 || op == IR_TEST_RR32;
}

__device__ __forceinline__ bool is_zext32_producer(const IrOp& o) {
    switch (o.op) {
        case IR_MOV_RR32: case IR_MOV_RI32: case IR_MOV_RM32:
        case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR32: case IR_IMUL_RRI32:
        case IR_NEG32: case IR_NOT32: case IR_BSWAP32:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I32: case IR_ROR_I32:
        case IR_POPCNT32: case IR_CMOVCC32:
            return true;
        case IR_MOV_RI64:
            return (o.imm >> 32) == 0ULL;
        default:
            return false;
    }
}

__device__ __noinline__ void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u; // strictly preserve %gs/%fs segment bits
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) {
                atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                         1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
            }
        }
    }
    __syncwarp();
}

__device__ __noinline__ bool func_has_cmov_hazards(const IrOp* ops, uint32_t n, const TuEnv& env, uint32_t lane) {
    uint32_t my_haz = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) {
            my_haz = 1u;
        } else if ((op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u)) {
            my_haz = 1u;
        } else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)ops[i].imm;
            if (sid < nsyms && is_hazard_callee_hash(env.syms[sid].name_hash)) my_haz = 1u;
        }
    }
    return (__any_sync(0xFFFFFFFFu, my_haz != 0u) != 0);
}

// ============================================================
// PART 1: GPU-PARALLEL CMOVcc IF-CONVERTER (`launch_ir_opt_cmov_select`)
// ============================================================

struct CmovWarpSmem {
    int32_t  ht_disp[SLOT_HT_CAP];
    uint8_t  ht_width[SLOT_HT_CAP];
    uint8_t  ht_flags[SLOT_HT_CAP];   // bit0=escaped/overlap/mixed, bit1=has_load, bit2=has_store, bit3=has_fp
    uint8_t  ht_load_op[SLOT_HT_CAP]; // consistent GP load opcode for clean slot (0=none, 255=mixed)
    uint8_t  ht_used[MAX_CLEAN_SLOTS];
    uint16_t ht_loads[SLOT_HT_CAP];
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;

    uint16_t use_gp[MAX_CFG_BBS];
    uint16_t def_gp[MAX_CFG_BBS];
    uint16_t in_gp[MAX_CFG_BBS];
    uint16_t out_gp[MAX_CFG_BBS];
    uint8_t  use_fl[MAX_CFG_BBS];
    uint8_t  def_fl[MAX_CFG_BBS];
    uint8_t  in_fl[MAX_CFG_BBS];
    uint8_t  out_fl[MAX_CFG_BBS];
};

struct alignas(16) CmovWorkerScratch {
    IrOp     work[MAX_CMOV_IR_OPS];
    IrOp     out_buf[MAX_CMOV_IR_OPS];
    IrOp     t_raw[6];
    IrOp     f_raw[6];
    IrOp     seq[24];
    IrOp     addr_t[4];
    IrOp     addr_f[4];
    IrOp     body[5];
    IrOp     arm_old[1];
    uint16_t idx_map[MAX_CMOV_IR_OPS + 1u];
    uint16_t op_gu[MAX_CMOV_IR_OPS];
    uint16_t op_gd[MAX_CMOV_IR_OPS];
    uint8_t  op_fl[MAX_CMOV_IR_OPS];
    uint16_t op_live_gp[MAX_CMOV_IR_OPS]; // live GP regs AFTER op[i]
    uint8_t  op_live_fl[MAX_CMOV_IR_OPS]; // EFLAGS live AFTER op[i]
    uint16_t jmp_in_cnt[MAX_CMOV_IR_OPS]; // exact incoming explicit JMP/JCC count per op
    uint8_t  bb_of[MAX_CMOV_IR_OPS];

    uint16_t bb_start[MAX_CFG_BBS];
    uint16_t bb_end[MAX_CFG_BBS];
    int16_t  succ0[MAX_CFG_BBS];
    int16_t  succ1[MAX_CFG_BBS];
    uint8_t  exit_flags[MAX_CFG_BBS];
    uint8_t  reach[MAX_CFG_BBS];
    uint8_t  tmp_q[MAX_CFG_BBS];
};

__device__ __forceinline__ int cmov_slot_find(const CmovWarpSmem& sm, int32_t d) {
    if (d >= 0) return -1;
    uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
    for (uint32_t step = 0u; step < 32u; step++) {
        uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
        int32_t cur = sm.ht_disp[p];
        if (cur == d) return (int)p;
        if (cur == 0) return -1;
    }
    return -1;
}

__device__ inline int cmov_slot_find_or_add_lane0(CmovWarpSmem& sm, int32_t d) {
    if (d >= 0) return -1;
    uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
    for (uint32_t step = 0u; step < 32u; step++) {
        uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
        int32_t cur = sm.ht_disp[p];
        if (cur == d) return (int)p;
        if (cur == 0) {
            if (sm.ht_count >= MAX_CLEAN_SLOTS) { sm.ht_ovf = 1u; return -1; }
            sm.ht_disp[p] = d;
            sm.ht_used[sm.ht_count] = (uint8_t)p;
            sm.ht_count++;
            return (int)p;
        }
    }
    sm.ht_ovf = 1u;
    return -1;
}

__device__ __noinline__ void cmov_classify_rbp_slots(
    const IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]    = 0;
        sm.ht_width[s]   = 0u;
        sm.ht_flags[s]   = 0u;
        sm.ht_load_op[s] = 0u;
        sm.ht_loads[s]   = 0u;
    }
    if (lane == 0u) {
        sm.n_leas   = 0u;
        sm.lea_ovf  = 0u;
        sm.ht_count = 0u;
        sm.ht_ovf   = 0u;
    }
    __syncwarp();

    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool cand = false;
        if (i < n) {
            const IrOp o = ops[i];
            if (o.op != IR_NOP && (o.flags & 0x30u) == 0u &&
                (o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) {
                cand = true;
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                const IrOp o = ops[base + (uint32_t)b];
                uint8_t op = o.op;
                int32_t d = (int32_t)(int64_t)o.imm;

                if (op == IR_LEA && o.r2 == RBP) {
                    int32_t sp = (o.aux > 0u && o.aux <= 0x40000000u) ? (int32_t)o.aux : 4096;
                    if (sm.n_leas < 128u) {
                        bool merged = false;
                        for (uint32_t l = 0u; l < sm.n_leas; l++) {
                            if (sm.lea_disp[l] == d) {
                                if (sp > sm.lea_span[l]) sm.lea_span[l] = sp;
                                merged = true;
                                break;
                            }
                        }
                        if (!merged) {
                            sm.lea_disp[sm.n_leas] = d;
                            sm.lea_span[sm.n_leas] = sp;
                            sm.n_leas++;
                        }
                    } else {
                        sm.lea_ovf = 1u;
                    }
                    continue;
                }

                if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s >= 0) {
                        sm.ht_width[s]   = 255u;
                        sm.ht_flags[s]  |= 1u | 2u | 4u;
                        sm.ht_load_op[s] = 255u;
                    }
                    continue;
                }

                uint8_t w = 0u;
                bool is_xmm = false;
                if (is_any_mem_load(op, w, is_xmm)) {
                    if (o.r2 != RBP) continue;
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s < 0) continue;
                    if (sm.ht_width[s] == 0u) sm.ht_width[s] = w;
                    else if (sm.ht_width[s] != w) { sm.ht_width[s] = 255u; sm.ht_flags[s] |= 1u; }
                    sm.ht_flags[s] |= 2u | (is_xmm ? 8u : 0u);
                    if (!is_xmm) {
                        if (sm.ht_load_op[s] == 0u) sm.ht_load_op[s] = op;
                        else if (sm.ht_load_op[s] != op) sm.ht_load_op[s] = 255u;
                    }
                    if (sm.ht_loads[s] < 65534u) sm.ht_loads[s]++;
                } else if (is_any_mem_store(op, w, is_xmm)) {
                    if (o.r1 != RBP) continue;
                    int s = cmov_slot_find_or_add_lane0(sm, d);
                    if (s < 0) continue;
                    if (sm.ht_width[s] == 0u) sm.ht_width[s] = w;
                    else if (sm.ht_width[s] != w) { sm.ht_width[s] = 255u; sm.ht_flags[s] |= 1u; }
                    sm.ht_flags[s] |= 4u | (is_xmm ? 8u : 0u);
                }
            }
        }
    }
    __syncwarp();

    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (sm.ht_width[s] >= 1u && sm.ht_width[s] <= 8u) ? (int32_t)sm.ht_width[s] : 8;
        bool esc = ((sm.ht_flags[s] & 1u) != 0u) || (sm.lea_ovf != 0u);
        if (!esc) {
            for (uint32_t l = 0u; l < sm.n_leas; l++) {
                int32_t ld = sm.lea_disp[l];
                int32_t ls = sm.lea_span[l];
                if (cd < ld + ls && ld < cd + cw) { esc = true; break; }
            }
        }
        if (!esc) {
            for (uint32_t j = 0u; j < hc; j++) {
                if (j == idx) continue;
                uint32_t t = (uint32_t)sm.ht_used[j];
                int32_t od = sm.ht_disp[t];
                int32_t ow = (sm.ht_width[t] >= 1u && sm.ht_width[t] <= 8u) ? (int32_t)sm.ht_width[t] : 8;
                if (cd < od + ow && od < cd + cw) { esc = true; break; }
            }
        }
        if (esc) sm.ht_flags[s] |= 1u;
    }
    __syncwarp();
}

__device__ __forceinline__ bool is_clean_gp_rbp_slot(const CmovWarpSmem& sm, int32_t disp) {
    if (sm.ht_ovf != 0u || disp >= 0) return false;
    int s = cmov_slot_find(sm, disp);
    return s >= 0 && (sm.ht_flags[s] & (1u | 8u)) == 0u;
}

__device__ __noinline__ uint32_t cmov_build_cfg_and_liveness(
    const IrOp* ops, uint32_t n, uint32_t lane, CmovWarpSmem& sm, CmovWorkerScratch& wsc)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

    for (uint32_t i = lane; i < n; i += 32u) {
        wsc.jmp_in_cnt[i] = 0u;
        wsc.op_live_fl[i] = (i == 0u) ? 1u : 0u; // temp BB leader marker
    }
    __syncwarp();

    // 32-lane parallel incoming-branch count + BB leader marking!
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (i > 0u && (o.flags & 1u) != 0u) wsc.op_live_fl[i] = 1u;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt < n) {
                wsc.op_live_fl[tgt] = 1u;
                // Atomic increment on uint16_t slot using 32-bit aligned word
                uint32_t* wptr = (uint32_t*)((uintptr_t)&wsc.jmp_in_cnt[tgt] & ~3ULL);
                uint32_t shift = (uint32_t)(((uintptr_t)&wsc.jmp_in_cnt[tgt] & 2u) * 8u);
                atomicAdd(wptr, 1u << shift);
            }
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        } else if (op == IR_RET || op == IR_UD2 || (op == IR_CALL_R64 && o.r2 == 1u)) {
            if (i + 1u < n) wsc.op_live_fl[i + 1u] = 1u;
        }
    }
    __syncwarp();

    // 32-lane warp-ballot BB construction (`bb_start`, `bb_end`, `bb_of`)!
    uint32_t cur_bb = 0u;
    uint32_t lane_inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wsc.op_live_fl[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (cur_bb + cnt <= MAX_CFG_BBS) {
            uint32_t inc = (uint32_t)__popc(m & lane_inc_mask);
            uint32_t bid = cur_bb + inc - 1u;
            if (ldr) {
                wsc.bb_start[bid]   = (uint16_t)i;
                wsc.succ0[bid]      = -1;
                wsc.succ1[bid]      = -1;
                wsc.exit_flags[bid] = 0u;
                wsc.reach[bid]      = 0u;
            }
            if (i < n) wsc.bb_of[i] = (uint8_t)bid;
        }
        cur_bb += cnt;
    }
    __syncwarp();
    uint32_t num_bbs = (cur_bb > 0u && cur_bb <= MAX_CFG_BBS) ? cur_bb : 0u;
    if (num_bbs == 0u) return 0u;

    // 32-lane parallel BB end & successor edges!
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b];
        uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wsc.bb_start[b + 1u] : n;
        wsc.bb_end[b] = (uint16_t)be;
        int32_t last_i = -1;
        for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
            if (ops[k].op != IR_NOP) { last_i = k; break; }
        }
        if (last_i < 0) {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            continue;
        }
        const IrOp lo = ops[last_i];
        uint8_t lop = lo.op;
        if (lop == IR_RET || lop == IR_UD2) {
            wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_CALL_R64 && lo.r2 == 1u) {
            wsc.exit_flags[b] |= 2u;
        } else if (lop == IR_JMP) {
            uint32_t tgt = (uint32_t)lo.imm;
            wsc.succ0[b] = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
        } else if (lop == IR_JCC) {
            int16_t s0 = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
            uint32_t tgt = (uint32_t)lo.imm;
            int16_t s1 = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
            if (tgt >= n) wsc.exit_flags[b] |= 1u;
            wsc.succ0[b] = s0;
            wsc.succ1[b] = (s1 != s0) ? s1 : -1;
        } else {
            wsc.succ0[b] = (b + 1u < num_bbs) ? (int16_t)(b + 1u) : -1;
        }
    }
    __syncwarp();
    if (lane == 0u) {
        uint32_t qh = 0u, qt = 0u;
        wsc.reach[0] = 1u;
        wsc.tmp_q[qt++] = 0u;
        while (qh < qt) {
            uint8_t u = wsc.tmp_q[qh++];
            int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
            if (s0 >= 0 && !wsc.reach[s0]) { wsc.reach[s0] = 1u; wsc.tmp_q[qt++] = (uint8_t)s0; }
            if (s1 >= 0 && !wsc.reach[s1]) { wsc.reach[s1] = 1u; wsc.tmp_q[qt++] = (uint8_t)s1; }
        }
    }
    __syncwarp();

    // 32-lane parallel per-op register/flag effect precomputation
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP) {
            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_fl[i] = 0u;
        } else {
            SelOpEff ef = sel_op_effects(o);
            wsc.op_gu[i] = ef.gu;
            wsc.op_gd[i] = ef.gd;
            wsc.op_fl[i] = ef.fl;
        }
    }
    __syncwarp();

    // 32-lane parallel BB use/def summary
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        if (!wsc.reach[b]) {
            sm.use_gp[b] = 0u; sm.def_gp[b] = 0u; sm.in_gp[b] = 0u; sm.out_gp[b] = 0u;
            sm.use_fl[b] = 0u; sm.def_fl[b] = 0u; sm.in_fl[b] = 0u; sm.out_fl[b] = 0u;
            continue;
        }
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        uint16_t ug = 0u, dg = 0u;
        uint8_t  uf = 0u, df = 0u;
        for (uint32_t i = bs; i < be; i++) {
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            ug |= (uint16_t)(gu & ~dg);
            dg |= gd;
            if ((flm & 2u) && !df) uf = 1u;
            if (flm & 1u) df = 1u;
        }
        sm.use_gp[b] = ug; sm.def_gp[b] = dg; sm.in_gp[b] = ug; sm.out_gp[b] = 0u;
        sm.use_fl[b] = uf; sm.def_fl[b] = df; sm.in_fl[b] = uf; sm.out_fl[b] = 0u;
    }
    __syncwarp();

    if (lane == 0u) {
        bool converged = false;
        for (uint32_t iter = 0u; iter < 24u; iter++) {
            bool changed = false;
            for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                uint32_t b = (uint32_t)bi;
                if (!wsc.reach[b]) continue;
                uint16_t og = 0u;
                uint8_t  of = 0u;
                uint8_t ef = wsc.exit_flags[b];
                if (ef & 2u) { og = 0xFFFFu; of = 1u; }
                else if (ef & 1u) { og = RET_GP; of = 0u; }
                int16_t s0 = wsc.succ0[b], s1 = wsc.succ1[b];
                if (s0 >= 0) { og |= sm.in_gp[s0]; of |= sm.in_fl[s0]; }
                if (s1 >= 0) { og |= sm.in_gp[s1]; of |= sm.in_fl[s1]; }
                sm.out_gp[b] = og;
                sm.out_fl[b] = of;
                uint16_t ig = (uint16_t)(sm.use_gp[b] | (og & ~sm.def_gp[b]));
                uint8_t  if_ = (uint8_t)(sm.use_fl[b] | (sm.def_fl[b] ? 0u : of));
                if (ig != sm.in_gp[b] || if_ != sm.in_fl[b]) {
                    sm.in_gp[b] = ig;
                    sm.in_fl[b] = if_;
                    changed = true;
                }
            }
            if (!changed) { converged = true; break; }
        }
        if (!converged) {
            for (uint32_t b = 0u; b < num_bbs; b++) {
                sm.out_gp[b] = 0xFFFFu; sm.in_gp[b] = 0xFFFFu;
                sm.out_fl[b] = 1u;      sm.in_fl[b] = 1u;
            }
        }
    }
    __syncwarp();

    // 32-lane parallel per-op live-out tables
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        if (!wsc.reach[b]) {
            for (uint32_t i = bs; i < be; i++) {
                wsc.op_live_gp[i] = 0xFFFFu;
                wsc.op_live_fl[i] = 1u;
            }
            continue;
        }
        uint16_t lg = sm.out_gp[b];
        uint8_t  lf = sm.out_fl[b];
        for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
            uint32_t i = (uint32_t)ii;
            wsc.op_live_gp[i] = lg;
            wsc.op_live_fl[i] = lf;
            uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
            uint8_t  flm = wsc.op_fl[i];
            lg = (uint16_t)((lg & ~gd) | gu);
            lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
        }
    }
    __syncwarp();
    return num_bbs;
}

// Check if an instruction is 100% trap-free, side-effect-free, pure GP compute
// (ONLY allows clean unescaped non-volatile [RBP - disp] memory loads; NEVER non-RBP loads, DIV, CALL, stores, FP, atomics!)
__device__ __noinline__ bool is_trap_free_arm_op(
    const IrOp& o, const CmovWarpSmem& sm, bool allow_alu, uint8_t& out_dst, bool& out_writes_fl)
{
    out_dst = 255u;
    out_writes_fl = false;
    if ((o.flags & 0x30u) != 0u) return false;

    SelOpEff ef = sel_op_effects(o);
    if (ef.xu != 0u || ef.xd != 0u) return false;
    out_writes_fl = (ef.fl & 1u) != 0u;

    // Must write exactly 1 caller-saved GP reg (NEVER RSP, RBP, or callee-saved RBX/R12..R15!)
    if (ef.gd == 0u || (ef.gd & (ef.gd - 1u)) != 0u) return false;
    uint8_t dst = (uint8_t)(__ffs((int)ef.gd) - 1);
    if (!is_caller_scratch_gp(dst)) return false;
    out_dst = dst;

    switch (o.op) {
        case IR_MOV_RR64:
        case IR_MOV_RR32:
        case IR_MOV_RI64:
        case IR_MOV_RI32:
        case IR_MOVSX_RR8:
        case IR_MOVZX_RR8:
        case IR_MOVSX_RR16:
        case IR_MOVZX_RR16:
        case IR_MOVSXD_RR:
        case IR_LEA_RIP_RELOC:
        case IR_MOV_SYM_32S:
            return true;

        case IR_LEA:
            return o.r2 != 255u;

        case IR_LEA_SIB:
            return true;

        case IR_MOV_RM64:
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16:
            // ONLY clean, unescaped, non-volatile local stack slot [RBP - disp]!
            return (o.r2 == RBP) && is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)o.imm);

        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: case IR_IMUL_RRI32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            return allow_alu;

        default:
            return false;
    }
}

// Pick a free caller-saved scratch GP register not in `forbidden_mask`.
// Prioritizes RDX, RCX first because opt_regalloc's CALLER_POOL is {R8,R9,R10,R11,RSI,RDI}!
__device__ __forceinline__ int pick_scratch_gp(uint16_t forbidden_mask) {
    static const uint8_t PREF[7] = {RDX, RCX, R10, R11, R9, R8, RAX};
    for (int i = 0; i < 7; i++) {
        uint8_t r = PREF[i];
        if ((forbidden_mask & (uint16_t)(1u << r)) == 0u) return (int)r;
    }
    return -1;
}

// Rename a pure single-destination arm (all ops write `old_dst`, no implicit regs) so it writes `new_dst` instead,
// preserving `old_dst` completely untouched even if the arm reads `old_dst` before overwriting it!
__device__ __noinline__ bool emit_renamed_arm(
    const IrOp* src_ops, uint32_t cnt, uint8_t old_dst, uint8_t new_dst,
    IrOp* dst_buf, uint32_t& dst_len, uint32_t dst_cap)
{
    if (old_dst == new_dst) {
        if (dst_len + cnt > dst_cap) return false;
        for (uint32_t k = 0u; k < cnt; k++) {
            IrOp o = src_ops[k];
            o.flags &= 0x30u;
            dst_buf[dst_len++] = o;
        }
        return true;
    }

    bool renamed = false;
    for (uint32_t k = 0u; k < cnt; k++) {
        IrOp o = src_ops[k];
        o.flags &= 0x30u;
        SelOpEff ef = sel_op_effects(o);
        uint16_t obit = (uint16_t)(1u << old_dst);
        bool reads_old = (ef.gu & obit) != 0u;

        if (!renamed) {
            if (!reads_old) {
                // First op overwrites old_dst without reading it -> simply change destination r1!
                o.r1 = new_dst;
                renamed = true;
                if (dst_len >= dst_cap) return false;
                dst_buf[dst_len++] = o;
                continue;
            }
            // First op BOTH reads and writes old_dst:
            bool non_destructive =
                o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 ||
                o.op == IR_MOVSX_RR8 || o.op == IR_MOVZX_RR8 ||
                o.op == IR_MOVSX_RR16 || o.op == IR_MOVZX_RR16 ||
                o.op == IR_MOVSXD_RR || o.op == IR_LEA || o.op == IR_LEA_SIB ||
                o.op == IR_IMUL_RRI64 || o.op == IR_IMUL_RRI32;
            if (non_destructive) {
                o.r1 = new_dst; // source operand(s) still read old_dst!
                renamed = true;
                if (dst_len >= dst_cap) return false;
                dst_buf[dst_len++] = o;
                continue;
            }
            // Read-modify-write (e.g. ADD_RI64 old_dst, 1): copy old_dst -> new_dst first (preserves EFLAGS!)
            if (dst_len + 2u > dst_cap) return false;
            dst_buf[dst_len++] = {IR_MOV_RR64, new_dst, old_dst, 0u, 0u, 0ULL};
            // Now replace old_dst with new_dst in o
            if (o.r1 == old_dst) o.r1 = new_dst;
            if (o.op == IR_ADD_RR64 || o.op == IR_SUB_RR64 || o.op == IR_AND_RR64 ||
                o.op == IR_OR_RR64  || o.op == IR_XOR_RR64 || o.op == IR_IMUL_RR64 ||
                o.op == IR_ADD_RR32 || o.op == IR_SUB_RR32 || o.op == IR_AND_RR32 ||
                o.op == IR_OR_RR32  || o.op == IR_XOR_RR32 || o.op == IR_IMUL_RR32) {
                if (o.r2 == old_dst) o.r2 = new_dst;
            }
            dst_buf[dst_len++] = o;
            renamed = true;
        } else {
            // Already computing in new_dst: remap ALL reads & writes of old_dst -> new_dst
            if (o.r1 == old_dst) o.r1 = new_dst;
            switch (o.op) {
                case IR_MOV_RR64: case IR_MOV_RR32:
                case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
                case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
                case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32:
                case IR_IMUL_RRI64: case IR_IMUL_RRI32:
                case IR_LEA:
                    if (o.r2 == old_dst) o.r2 = new_dst;
                    break;
                case IR_LEA_SIB: {
                    if (o.r2 == old_dst) o.r2 = new_dst;
                    uint8_t idx = (uint8_t)(o.aux & 0xFFu);
                    if (idx == old_dst) o.aux = (o.aux & ~0xFFu) | (uint32_t)new_dst;
                    break;
                }
                default:
                    break;
            }
            if (dst_len >= dst_cap) return false;
            dst_buf[dst_len++] = o;
        }
    }
    return true;
}

// Compute live-in GP registers of a sequence of ops (ignoring writes to `single_dst` after first write)
__device__ __forceinline__ void arm_use_def_info(
    const IrOp* aops, uint32_t cnt, uint16_t& out_live_in, bool& out_clobbers_fl, bool& out_zext32)
{
    uint16_t ug = 0u, dg = 0u;
    bool cfl = false;
    for (uint32_t k = 0u; k < cnt; k++) {
        SelOpEff ef = sel_op_effects(aops[k]);
        ug |= (uint16_t)(ef.gu & ~dg);
        dg |= ef.gd;
        if (ef.fl & 1u) cfl = true;
    }
    out_live_in = ug;
    out_clobbers_fl = cfl;
    out_zext32 = (cnt > 0u) && is_zext32_producer(aops[cnt - 1u]);
}

// Emit branchless `cond ? arm_t : arm_f` into `dst` (arms write `t_dst` / `f_dst`, defaulting to `dst`)
__device__ __noinline__ bool emit_branchless_diamond(
    const IrOp& cmp_op, uint8_t cc_false, uint8_t dst,
    const IrOp* arm_t, uint32_t nt,
    const IrOp* arm_f, uint32_t nf,
    uint16_t live_out_join,
    IrOp* out_seq, uint32_t& out_cnt, uint32_t out_cap,
    uint8_t t_dst_in = 255u, uint8_t f_dst_in = 255u)
{
    uint8_t t_dst = (t_dst_in < 16u) ? t_dst_in : dst;
    uint8_t f_dst = (f_dst_in < 16u) ? f_dst_in : dst;
    out_cnt = 0u;
    SelOpEff cmp_ef = sel_op_effects(cmp_op);
    uint16_t cmp_uses = cmp_ef.gu;
    uint16_t live_other = (uint16_t)(live_out_join & ~(uint16_t)(1u << dst));
    uint8_t cc_true = (uint8_t)(cc_false ^ 1u);

    uint16_t t_in = 0u, f_in = 0u;
    bool t_fl = false, f_fl = false;
    bool t_z32 = false, f_z32 = false;
    arm_use_def_info(arm_t, nt, t_in, t_fl, t_z32);
    arm_use_def_info(arm_f, nf, f_in, f_fl, f_z32);

    uint8_t cmov_op = (t_z32 && f_z32) ? IR_CMOVCC32 : IR_CMOVCC64;
    uint16_t dbit = (uint16_t)(1u << dst);
    IrOp clean_cmp = cmp_op;
    clean_cmp.flags &= 0x30u;

    // Case 1: NEITHER arm clobbers EFLAGS -> emit CMP FIRST, then both arms, then CMOV!
    if (!t_fl && !f_fl) {
        // Check if we can emit one arm into r_tmp and the other directly into dst
        uint16_t forb_tmp = (uint16_t)(live_other | dbit | t_in | f_in);
        int r_tmp = pick_scratch_gp(forb_tmp);
        if (r_tmp >= 0) {
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = clean_cmp;
            // If arm_f reads dst and arm_t does not, emit arm_f -> r_tmp FIRST so dst is intact!
            if ((f_in & dbit) != 0u && (t_in & dbit) == 0u) {
                if (!emit_renamed_arm(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                return true;
            }
            // If arm_t reads dst and arm_f does not, emit arm_t -> r_tmp FIRST!
            if ((t_in & dbit) != 0u && (f_in & dbit) == 0u) {
                if (!emit_renamed_arm(arm_t, nt, t_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm(arm_f, nf, f_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_true, 0ULL};
                return true;
            }
            // If NEITHER reads dst, emit arm_t -> dst, arm_f -> r_tmp, CMOV cc_false dst, r_tmp!
            if ((t_in & dbit) == 0u && (f_in & dbit) == 0u) {
                if (!emit_renamed_arm(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
                if (!emit_renamed_arm(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
                if (out_cnt >= out_cap) return false;
                out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                return true;
            }
            // Both read dst: emit arm_f -> r_tmp first (dst intact!), then arm_t -> dst, then CMOV!
            if (!emit_renamed_arm(arm_f, nf, f_dst, (uint8_t)r_tmp, out_seq, out_cnt, out_cap)) return false;
            if (!emit_renamed_arm(arm_t, nt, t_dst, dst, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
            return true;
        }
        return false;
    }

    // Case 2: ONLY ONE arm clobbers EFLAGS (e.g. `MOV_RI 0` or `ADD`)!
    // Hoist ONLY the flag-clobbering arm BEFORE `cmp_op` into `r_hoist`, keep the other AFTER `cmp_op` into `dst`!
    if (t_fl != f_fl) {
        const IrOp* h_arm = t_fl ? arm_t : arm_f;
        uint32_t    h_cnt = t_fl ? nt : nf;
        uint16_t    h_in  = t_fl ? t_in : f_in;
        uint8_t     h_dst = t_fl ? t_dst : f_dst;
        const IrOp* p_arm = t_fl ? arm_f : arm_t;
        uint32_t    p_cnt = t_fl ? nf : nt;
        uint16_t    p_in  = t_fl ? f_in : t_in;
        uint8_t     p_dst = t_fl ? f_dst : t_dst;
        uint8_t     cc_h  = t_fl ? cc_true : cc_false;

        uint16_t forb_h = (uint16_t)(cmp_uses | live_other | dbit | p_in | h_in);
        int r_h = pick_scratch_gp(forb_h);
        if (r_h >= 0) {
            if (!emit_renamed_arm(h_arm, h_cnt, h_dst, (uint8_t)r_h, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = clean_cmp;
            if (!emit_renamed_arm(p_arm, p_cnt, p_dst, dst, out_seq, out_cnt, out_cap)) return false;
            if (out_cnt >= out_cap) return false;
            out_seq[out_cnt++] = {cmov_op, dst, (uint8_t)r_h, 0u, cc_h, 0ULL};
            return true;
        }
    }

    // Case 3: BOTH arms clobber EFLAGS (or Case 2 fallback): hoist BOTH arms BEFORE `cmp_op`!
    uint16_t forb_t = (uint16_t)(cmp_uses | live_other | f_in);
    int r_t = ((forb_t & dbit) == 0u) ? (int)dst : pick_scratch_gp((uint16_t)(forb_t | t_in | dbit));
    if (r_t < 0) return false;
    uint16_t forb_f = (uint16_t)(cmp_uses | live_other | f_in | (uint16_t)(1u << r_t));
    int r_f = pick_scratch_gp((uint16_t)(forb_f | dbit));
    if (r_f < 0) return false;

    if (!emit_renamed_arm(arm_t, nt, t_dst, (uint8_t)r_t, out_seq, out_cnt, out_cap)) return false;
    if (!emit_renamed_arm(arm_f, nf, f_dst, (uint8_t)r_f, out_seq, out_cnt, out_cap)) return false;
    if (out_cnt >= out_cap) return false;
    out_seq[out_cnt++] = clean_cmp;
    if (out_cnt >= out_cap) return false;
    out_seq[out_cnt++] = {cmov_op, (uint8_t)r_t, (uint8_t)r_f, 0u, cc_false, 0ULL};
    if ((uint8_t)r_t != dst) {
        if (out_cnt >= out_cap) return false;
        out_seq[out_cnt++] = {IR_MOV_RR64, dst, (uint8_t)r_t, 0u, 0u, 0ULL};
    }
    return true;
}

// Match an integer condition feeding `IR_JCC` at `j_idx` (handles BOTH unfused CMP+SETCC+TEST+JCC and fused CMP+JCC!)
__device__ __forceinline__ bool match_int_jcc_cond(
    const IrOp* ops, uint32_t j_idx, const uint16_t* jmp_in_cnt,
    uint32_t& out_cond_start, IrOp& out_cmp, uint8_t& out_cc_false, uint8_t& out_bool_reg)
{
    out_bool_reg = 255u;
    if (j_idx < 4u || ops[j_idx].op != IR_JCC) return false;
    if ((ops[j_idx].flags & 1u) != 0u || jmp_in_cnt[j_idx] > 0u) return false;

    auto prev_non_nop = [&](int32_t p) -> int32_t {
        while (p >= 3 && ops[p].op == IR_NOP) {
            if ((ops[p].flags & 1u) != 0u || jmp_in_cnt[p] > 0u) return -1;
            p--;
        }
        return (p >= 3) ? p : -1;
    };

    int32_t p1 = prev_non_nop((int32_t)j_idx - 1);
    if (p1 < 3) return false;

    // Form A: Unfused `CMP/TEST; SETCC cc_set, reg_b; TEST_RR reg_b, reg_b; JCC (CC_E|CC_NE), tgt`
    if ((ops[j_idx].r1 == CC_E || ops[j_idx].r1 == CC_NE) &&
        (ops[p1].op == IR_TEST_RR64 || ops[p1].op == IR_TEST_RR32) &&
        ops[p1].r1 == ops[p1].r2 && (ops[p1].flags & 1u) == 0u && jmp_in_cnt[p1] == 0u) {
        uint8_t reg_b = ops[p1].r1;
        int32_t p2 = prev_non_nop(p1 - 1);
        if (p2 >= 3 && ops[p2].op == IR_SETCC && ops[p2].r2 == reg_b &&
            (ops[p2].flags & 1u) == 0u && jmp_in_cnt[p2] == 0u) {
            int32_t p3 = prev_non_nop(p2 - 1);
            if (p3 >= 3 && is_int_cmp_or_test(ops[p3].op) && (ops[p3].flags & 0x30u) == 0u) {
                uint8_t cc_set = ops[p2].r1;
                out_cond_start = (uint32_t)p3;
                out_cmp        = ops[p3];
                out_cc_false   = (ops[j_idx].r1 == CC_E) ? (uint8_t)(cc_set ^ 1u) : cc_set;
                out_bool_reg   = reg_b;
                return true;
            }
        }
    }

    // Form B: Already-fused `CMP/TEST; JCC cc_false, tgt`
    if (is_int_cmp_or_test(ops[p1].op) && (ops[p1].flags & 0x30u) == 0u) {
        out_cond_start = (uint32_t)p1;
        out_cmp        = ops[p1];
        out_cc_false   = ops[j_idx].r1;
        return true;
    }
    return false;
}

// Sub-pass 1A: Fold short-circuit materialized boolean branches:
//   MOV_RI RAX, c1; JMP L_test; L_b: MOV_RI RAX, c2; L_test: TEST RAX, RAX; JCC CC_E/CC_NE, L_tgt
// Eliminates redundant 0/1 materialization & branch, exposing clean triangles for CMOV!
__device__ __noinline__ bool fold_short_circuit_bools_lane0(
    IrOp* ops, uint32_t n, const CmovWorkerScratch& wsc)
{
    bool changed = false;
    for (uint32_t i = 3u; i + 4u < n; i++) {
        const IrOp& o0 = ops[i];
        if ((o0.op != IR_MOV_RI32 && o0.op != IR_MOV_RI64) || o0.r1 != RAX) continue;
        if (o0.imm != 0ULL && o0.imm != 1ULL) continue;

        uint32_t i1 = i + 1u;
        if (ops[i1].op != IR_JMP || wsc.jmp_in_cnt[i1] > 0u) continue;
        uint32_t i2 = i + 2u;
        if ((ops[i2].op != IR_MOV_RI32 && ops[i2].op != IR_MOV_RI64) || ops[i2].r1 != RAX) continue;
        if (ops[i2].imm != (1ULL - o0.imm)) continue;

        uint32_t i3 = i + 3u;
        if ((uint32_t)ops[i1].imm != i3) continue;
        if ((ops[i3].op != IR_TEST_RR64 && ops[i3].op != IR_TEST_RR32) ||
            ops[i3].r1 != RAX || ops[i3].r2 != RAX) continue;
        if (wsc.jmp_in_cnt[i3] != 1u) continue; // ONLY targeted by i1!

        uint32_t i4 = i + 4u;
        if (ops[i4].op != IR_JCC || (ops[i4].r1 != CC_E && ops[i4].r1 != CC_NE) ||
            wsc.jmp_in_cnt[i4] > 0u) continue;

        // RAX and EFLAGS MUST be dead after i4!
        if ((wsc.op_live_gp[i4] & (uint16_t)(1u << RAX)) != 0u) continue;
        if (wsc.op_live_fl[i4] != 0u) continue;

        uint32_t l_tgt  = (uint32_t)ops[i4].imm;
        uint32_t l_fall = i4 + 1u;
        if (l_tgt >= n || l_fall >= n) continue;

        bool a_jumps = (o0.imm == 0ULL && ops[i4].r1 == CC_E) || (o0.imm != 0ULL && ops[i4].r1 == CC_NE);
        uint32_t dest_a = a_jumps ? l_tgt : l_fall;
        uint32_t dest_b = a_jumps ? l_fall : l_tgt;

        // Redirect all jumps targeting i2 -> dest_b, and i -> dest_a
        for (uint32_t k = 0u; k < n; k++) {
            uint8_t kop = ops[k].op;
            if (kop == IR_JMP || kop == IR_JCC) {
                uint32_t kt = (uint32_t)ops[k].imm;
                if (kt == i2) ops[k].imm = (uint64_t)dest_b;
                else if (kt == i) ops[k].imm = (uint64_t)dest_a;
            }
        }
        ops[i]  = (dest_a == l_fall) ? IrOp{IR_NOP, 0, 0, 0u, 0u, 0ULL}
                                     : IrOp{IR_JMP, 0, 0, 0u, 0u, (uint64_t)dest_a};
        ops[i1] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i2] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i3] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        ops[i4] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
        changed = true;
        i = i4;
    }
    return changed;
}

// One full rewrite pass over `ops[0..n-1]` -> `wsc.out_buf[0..new_n-1]` (lane 0).
// Zero-copy on non-matching functions: defers writing `out_buf` & `idx_map` until the FIRST match!
__device__ __noinline__ uint32_t cmov_rewrite_pass_lane0(
    const IrOp* ops, uint32_t n, bool is_o3, const CmovWarpSmem& sm, CmovWorkerScratch& wsc, bool& out_changed)
{
    out_changed = false;
    IrOp* out = wsc.out_buf;
    uint32_t out_n = 0u;
    auto ensure_prefix_copied = [&](uint32_t upto) {
        if (out_changed) return;
        out_n = 0u;
        for (uint32_t p = 0u; p < upto; p++) {
            wsc.idx_map[p] = (uint16_t)out_n;
            if (ops[p].op != IR_NOP) {
                IrOp o = ops[p];
                o.flags &= 0x30u;
                out[out_n++] = o;
            }
        }
    };

    const uint32_t max_diamond_arm = is_o3 ? 4u : 1u;
    const uint32_t max_tri_body    = is_o3 ? 3u : 0u; // compute ops before store (up to 3 at -O3)

    uint32_t i = 0u;
    while (i < n) {
        // Look ahead for an `IR_JCC` whose integer condition starts right at `i`!
        bool matched = false;
        uint32_t cond_j = n;
        if (i >= 3u && is_int_cmp_or_test(ops[i].op) && (ops[i].flags & 0x30u) == 0u) {
            // Scan forward up to 4 non-NOP ops for the JCC matching `i`
            uint32_t scan_lim = (i + 8u < n) ? (i + 8u) : n;
            for (uint32_t j = i + 1u; j < scan_lim; j++) {
                if (ops[j].op == IR_JCC) {
                    uint32_t cs = 0u;
                    IrOp cmp_op{};
                    uint8_t cc_false = 0u, bool_reg = 255u;
                    if (match_int_jcc_cond(ops, j, wsc.jmp_in_cnt, cs, cmp_op, cc_false, bool_reg) && cs == i) {
                        cond_j = j;
                    }
                    break;
                }
                if (ops[j].op != IR_NOP && ops[j].op != IR_SETCC &&
                    ops[j].op != IR_TEST_RR64 && ops[j].op != IR_TEST_RR32) {
                    break;
                }
            }
        }

        if (cond_j < n) {
            uint32_t cs = 0u;
            IrOp cmp_op{};
            uint8_t cc_false = 0u, bool_reg = 255u;
            match_int_jcc_cond(ops, cond_j, wsc.jmp_in_cnt, cs, cmp_op, cc_false, bool_reg);
            uint32_t else_idx = (uint32_t)ops[cond_j].imm;

            // =================================================================
            // TRY PATTERN 1 & 2: DIAMOND (Standard or Return-Diamond)
            // =================================================================
            if (else_idx > cond_j + 1u && else_idx < n && wsc.jmp_in_cnt[else_idx] == 1u) {
                // Collect true arm ops in [cond_j + 1 .. t_jmp) where t_jmp is IR_JMP join_idx right before else_idx
                int32_t t_jmp = -1;
                bool t_shape_ok = true;
                IrOp* t_raw = wsc.t_raw;
                uint32_t t_raw_n = 0u;
                for (uint32_t k = cond_j + 1u; k < else_idx; k++) {
                    if ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u) { t_shape_ok = false; break; }
                    if (ops[k].op == IR_NOP) continue;
                    if (ops[k].op == IR_JMP) {
                        t_jmp = (int32_t)k;
                        // Ensure only NOPs between t_jmp and else_idx
                        for (uint32_t q = k + 1u; q < else_idx; q++) {
                            if (ops[q].op != IR_NOP || (ops[q].flags & 1u) != 0u || wsc.jmp_in_cnt[q] > 0u) {
                                t_shape_ok = false;
                                break;
                            }
                        }
                        break;
                    }
                    if (t_raw_n >= 6u) { t_shape_ok = false; break; }
                    t_raw[t_raw_n++] = ops[k];
                }

                if (t_shape_ok && t_jmp >= 0 && t_raw_n >= 1u) {
                    uint32_t join_idx = (uint32_t)ops[t_jmp].imm;
                    if (join_idx > else_idx && join_idx < n) {
                        // Collect false arm ops starting at else_idx until either join_idx (standard)
                        // OR an `IR_JMP join_idx` (return-diamond)!
                        IrOp* f_raw = wsc.f_raw;
                        uint32_t f_raw_n = 0u;
                        uint32_t region_end = n; // exclusive end in ops[]
                        bool need_trail_jmp = false;
                        bool f_shape_ok = true;

                        for (uint32_t k = else_idx; k < n; k++) {
                            if (k == join_idx) {
                                region_end = k;
                                need_trail_jmp = false;
                                break;
                            }
                            if (k > else_idx && ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u)) {
                                f_shape_ok = false;
                                break;
                            }
                            if (ops[k].op == IR_NOP) continue;
                            if (ops[k].op == IR_JMP) {
                                if ((uint32_t)ops[k].imm == join_idx) {
                                    region_end = k + 1u;
                                    need_trail_jmp = (region_end != join_idx);
                                    break;
                                }
                                f_shape_ok = false;
                                break;
                            }
                            if (f_raw_n >= 6u) { f_shape_ok = false; break; }
                            f_raw[f_raw_n++] = ops[k];
                        }

                        // Live-in at join_idx: compute from BB or op_live_gp!
                        if (f_shape_ok && region_end <= n && f_raw_n >= 1u) {
                            // EFLAGS live-in at join_idx MUST be 0
                            uint8_t join_bb = wsc.bb_of[join_idx];
                            uint16_t live_join_gp = (join_idx == wsc.bb_start[join_bb])
                                ? sm.in_gp[join_bb]
                                : (uint16_t)((wsc.op_live_gp[join_idx] & ~sel_op_effects(ops[join_idx]).gd) |
                                             sel_op_effects(ops[join_idx]).gu);
                            uint8_t live_join_fl = (join_idx == wsc.bb_start[join_bb])
                                ? sm.in_fl[join_bb]
                                : wsc.op_live_fl[join_idx];

                            if (live_join_fl == 0u) {
                                // Check for common trailing clean-slot store (sinkable!)
                                bool has_sink_store = false;
                                IrOp sink_store{};
                                uint8_t sw_t = 0u, sw_f = 0u;
                                bool sx_t = false, sx_f = false;
                                if (t_raw_n >= 2u && f_raw_n >= 2u &&
                                    is_any_mem_store(t_raw[t_raw_n - 1u].op, sw_t, sx_t) && !sx_t &&
                                    is_any_mem_store(f_raw[f_raw_n - 1u].op, sw_f, sx_f) && !sx_f &&
                                    t_raw[t_raw_n - 1u].op == f_raw[f_raw_n - 1u].op &&
                                    t_raw[t_raw_n - 1u].r1 == RBP && f_raw[f_raw_n - 1u].r1 == RBP &&
                                    t_raw[t_raw_n - 1u].r2 == f_raw[f_raw_n - 1u].r2 &&
                                    t_raw[t_raw_n - 1u].imm == f_raw[f_raw_n - 1u].imm &&
                                    (t_raw[t_raw_n - 1u].flags & 0x30u) == 0u &&
                                    (f_raw[f_raw_n - 1u].flags & 0x30u) == 0u &&
                                    is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)t_raw[t_raw_n - 1u].imm)) {
                                    has_sink_store = true;
                                    sink_store = t_raw[t_raw_n - 1u];
                                    sink_store.flags &= 0x30u;
                                    t_raw_n--;
                                    f_raw_n--;
                                }

                                // ---- Try Pattern 1: Pure Trap-Free Value Diamond ----
                                // Also supports non-commutative scratch-reg arms like `SUB_RR32 rcx, rax; MOV_RR32 rax, rcx`
                                // (e.g. zlib `m >= wsize ? m - wsize : 0`) when the scratch reg is dead at join!
                                if (t_raw_n <= max_diamond_arm && f_raw_n <= max_diamond_arm) {
                                    uint8_t dst = 255u;
                                    uint8_t t_eff_dst = 255u, f_eff_dst = 255u;
                                    uint32_t t_eff_n = t_raw_n, f_eff_n = f_raw_n;
                                    bool all_ok = true;
                                    auto check_arm = [&](const IrOp* raw, uint32_t rn, uint8_t& out_final_dst, uint8_t& out_eff_dst, uint32_t& out_eff_n) -> bool {
                                        uint8_t d0 = 255u;
                                        bool single_ok = true;
                                        for (uint32_t k = 0u; k < rn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op(raw[k], sm, is_o3, d, wf)) return false;
                                            if (d0 == 255u) d0 = d;
                                            else if (d != d0) { single_ok = false; break; }
                                        }
                                        if (single_ok && d0 < 16u) {
                                            out_final_dst = d0; out_eff_dst = d0; out_eff_n = rn;
                                            return true;
                                        }
                                        // Allow trailing `MOV_RR64/32 final_dst, r_scr` where r_scr is dead at join and all prior ops write r_scr!
                                        if (rn >= 2u) {
                                            const IrOp& last = raw[rn - 1u];
                                            if ((last.op == IR_MOV_RR64 || last.op == IR_MOV_RR32) &&
                                                last.r1 != last.r2 && is_caller_scratch_gp(last.r1) && is_caller_scratch_gp(last.r2) &&
                                                (last.flags & 0x30u) == 0u &&
                                                (live_join_gp & (uint16_t)(1u << last.r2)) == 0u) {
                                                if (last.op == IR_MOV_RR32 && !is_zext32_producer(raw[rn - 2u])) return false;
                                                uint8_t r_scr = last.r2;
                                                for (uint32_t k = 0u; k + 1u < rn; k++) {
                                                    uint8_t d = 255u; bool wf = false;
                                                    if (!is_trap_free_arm_op(raw[k], sm, is_o3, d, wf) || d != r_scr) return false;
                                                }
                                                out_final_dst = last.r1;
                                                out_eff_dst   = r_scr;
                                                out_eff_n     = rn - 1u;
                                                return true;
                                            }
                                        }
                                        return false;
                                    };
                                    uint8_t t_fin = 255u, f_fin = 255u;
                                    if (!check_arm(t_raw, t_raw_n, t_fin, t_eff_dst, t_eff_n) ||
                                        !check_arm(f_raw, f_raw_n, f_fin, f_eff_dst, f_eff_n) ||
                                        t_fin != f_fin || t_fin >= 16u) {
                                        all_ok = false;
                                    } else {
                                        dst = t_fin;
                                    }
                                    // If we sank a store, it must store `dst`!
                                    if (all_ok && has_sink_store && sink_store.r2 != dst) all_ok = false;
                                    // If Form A (unfused SETCC wrote bool_reg), bool_reg must not be read by arms
                                    // and must either be overwritten (`dst == bool_reg`) or dead at join!
                                    if (all_ok && bool_reg < 16u) {
                                        uint16_t bbit = (uint16_t)(1u << bool_reg);
                                        uint16_t tin = 0u, fin = 0u; bool tfl = false, ffl = false, tz = false, fz = false;
                                        arm_use_def_info(t_raw, t_eff_n, tin, tfl, tz);
                                        arm_use_def_info(f_raw, f_eff_n, fin, ffl, fz);
                                        if ((tin & bbit) != 0u || (fin & bbit) != 0u) all_ok = false;
                                        if (dst != bool_reg && (live_join_gp & bbit) != 0u) all_ok = false;
                                    }

                                    if (all_ok && dst < 16u) {
                                        IrOp* seq = wsc.seq;
                                        uint32_t seq_n = 0u;
                                        if (emit_branchless_diamond(
                                                cmp_op, cc_false, dst, t_raw, t_eff_n, f_raw, f_eff_n,
                                                live_join_gp, seq, seq_n, 22u, t_eff_dst, f_eff_dst)) {
                                            if (has_sink_store) seq[seq_n++] = sink_store;
                                            if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                            if ((out_changed ? out_n : i) + seq_n <= MAX_CMOV_IR_OPS) {
                                                ensure_prefix_copied(i);
                                                for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                out_changed = true;
                                                matched = true;
                                                i = region_end;
                                            }
                                        }
                                    }
                                }

                                // Pattern 1b (-O3): 2-temp binary ALU arm (4-op or 5-op Fast-Path 3) vs 1-op arm
                                // e.g. zlib `m >= wsize ? m - wsize : 0` where t_raw is:
                                //   4-op: {LD d0; LD d1; ALU d0, d1; MOV df, d0}
                                //   5-op: {LD d0; MOV d1, d0; LD d0; ALU d1, d0; MOV df, d1}
                                if (!matched && is_o3 && !has_sink_store &&
                                    (((t_raw_n == 4u || t_raw_n == 5u) && f_raw_n == 1u) ||
                                     ((f_raw_n == 4u || f_raw_n == 5u) && t_raw_n == 1u))) {
                                    bool t_is_big = (t_raw_n >= 4u);
                                    const IrOp* ab = t_is_big ? t_raw : f_raw;
                                    uint32_t    nb = t_is_big ? t_raw_n : f_raw_n;
                                    const IrOp* a1 = t_is_big ? f_raw : t_raw;
                                    const IrOp& op_a   = ab[0];
                                    const IrOp& op_b   = (nb == 5u) ? ab[2] : ab[1];
                                    const IrOp& op_alu = (nb == 5u) ? ab[3] : ab[2];
                                    const IrOp& op_fin = (nb == 5u) ? ab[4] : ab[3];
                                    uint8_t da = 255u, db = 255u, dalu = 255u, dfin = 255u, df = 255u;
                                    bool wa = false, wb = false, walu = false, wfin = false, wf1 = false;
                                    bool shape_ok =
                                        is_trap_free_arm_op(op_a,   sm, true, da,   wa) &&
                                        is_trap_free_arm_op(op_b,   sm, true, db,   wb) &&
                                        is_trap_free_arm_op(op_alu, sm, true, dalu, walu) &&
                                        is_trap_free_arm_op(op_fin, sm, true, dfin, wfin) &&
                                        is_trap_free_arm_op(a1[0],  sm, true, df,   wf1) &&
                                        dfin == df &&
                                        (op_fin.op == IR_MOV_RR32 || op_fin.op == IR_MOV_RR64) &&
                                        op_fin.r1 == df && op_fin.r2 == dalu &&
                                        (op_fin.op != IR_MOV_RR32 || is_zext32_producer(op_alu)) &&
                                        (op_alu.op == IR_SUB_RR32 || op_alu.op == IR_SUB_RR64 ||
                                         op_alu.op == IR_ADD_RR32 || op_alu.op == IR_ADD_RR64 ||
                                         op_alu.op == IR_AND_RR32 || op_alu.op == IR_AND_RR64 ||
                                         op_alu.op == IR_OR_RR32  || op_alu.op == IR_OR_RR64  ||
                                         op_alu.op == IR_XOR_RR32 || op_alu.op == IR_XOR_RR64);
                                    uint8_t lhs_r = 255u, rhs_r = 255u;
                                    if (shape_ok) {
                                        if (nb == 4u) {
                                            lhs_r = da; rhs_r = db;
                                            if (da == db || dalu != da || op_alu.r1 != da || op_alu.r2 != db) shape_ok = false;
                                        } else {
                                            const IrOp& op_cp = ab[1];
                                            uint8_t dcp = 255u; bool wcp = false;
                                            if (!is_trap_free_arm_op(op_cp, sm, true, dcp, wcp) ||
                                                (op_cp.op != IR_MOV_RR64 && !(op_cp.op == IR_MOV_RR32 && is_zext32_producer(op_a))) ||
                                                op_cp.r2 != da || dcp == da || db != da ||
                                                dalu != dcp || op_alu.r1 != dcp || op_alu.r2 != db) {
                                                shape_ok = false;
                                            }
                                            lhs_r = dcp; rhs_r = db;
                                        }
                                    }
                                    if (shape_ok &&
                                        (lhs_r == df || (live_join_gp & (uint16_t)(1u << lhs_r)) == 0u) &&
                                        (rhs_r == df || (live_join_gp & (uint16_t)(1u << rhs_r)) == 0u)) {
                                        SelOpEff ea    = sel_op_effects(op_a);
                                        SelOpEff eb    = sel_op_effects(op_b);
                                        SelOpEff e_a1  = sel_op_effects(a1[0]);
                                        SelOpEff e_cmp = sel_op_effects(cmp_op);
                                        bool reg_indep =
                                            (ea.gu & (uint16_t)(1u << da)) == 0u &&
                                            (eb.gu & (uint16_t)((1u << lhs_r) | (1u << rhs_r) | (1u << da))) == 0u;
                                        if (reg_indep && bool_reg < 16u) {
                                            uint16_t bbit = (uint16_t)(1u << bool_reg);
                                            if (((ea.gu | eb.gu | e_a1.gu) & bbit) != 0u) reg_indep = false;
                                            if (df != bool_reg && (live_join_gp & bbit) != 0u) reg_indep = false;
                                        }
                                        if (reg_indep) {
                                            uint16_t live_other = (uint16_t)(live_join_gp & ~(uint16_t)(1u << df));
                                            uint16_t base_forb  = (uint16_t)(e_cmp.gu | live_other | ea.gu | eb.gu | e_a1.gu);
                                            int r_a = pick_scratch_gp((uint16_t)(base_forb | (1u << df)));
                                            int r_b = (r_a >= 0) ? pick_scratch_gp((uint16_t)(base_forb | (1u << df) | (1u << r_a))) : -1;
                                            int r_c = (r_b >= 0) ? pick_scratch_gp((uint16_t)(base_forb | (1u << df) | (1u << r_a) | (1u << r_b))) : -1;
                                            if (r_a >= 0 && r_b >= 0 && r_c >= 0) {
                                                IrOp* seq = wsc.seq;
                                                uint32_t seq_n = 0u;
                                                IrOp o0 = op_a;   o0.flags &= 0x30u; o0.r1 = (uint8_t)r_a;
                                                IrOp o1 = op_b;   o1.flags &= 0x30u; o1.r1 = (uint8_t)r_b;
                                                IrOp o2 = op_alu; o2.flags &= 0x30u; o2.r1 = (uint8_t)r_a; o2.r2 = (uint8_t)r_b;
                                                seq[seq_n++] = o0;
                                                seq[seq_n++] = o1;
                                                seq[seq_n++] = o2;
                                                if (emit_renamed_arm(a1, 1u, df, (uint8_t)r_c, seq, seq_n, 20u)) {
                                                    IrOp clean_cmp = cmp_op; clean_cmp.flags &= 0x30u;
                                                    seq[seq_n++] = clean_cmp;
                                                    uint8_t cm_op = (is_zext32_producer(op_alu) && is_zext32_producer(a1[0])) ? IR_CMOVCC32 : IR_CMOVCC64;
                                                    uint8_t cm_cc = t_is_big ? cc_false : (uint8_t)(cc_false ^ 1u);
                                                    seq[seq_n++] = {cm_op, (uint8_t)r_a, (uint8_t)r_c, 0u, cm_cc, 0ULL};
                                                    seq[seq_n++] = {IR_MOV_RR64, df, (uint8_t)r_a, 0u, 0u, 0ULL};
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if ((out_changed ? out_n : i) + seq_n <= MAX_CMOV_IR_OPS) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }

                                // ---- Try Pattern 2: Trap-Free Address-Select Diamond (`*(cond ? addr1 : addr2)`) ----
                                // ZERO speculative loads! Computes addresses with LEA, selects address via CMOVCC64,
                                // then executes ONE SINGLE load at the chosen address! (e.g. BST `cur = (k < cur->k) ? cur->l : cur->r`)
                                if (!matched && t_raw_n >= 1u && f_raw_n >= 1u && t_raw_n <= 3u && f_raw_n <= 3u) {
                                    const IrOp& tl = t_raw[t_raw_n - 1u];
                                    const IrOp& fl = f_raw[f_raw_n - 1u];
                                    uint8_t lw_t = 0u, lw_f = 0u;
                                    if (is_gp_load_op(tl.op, lw_t) && is_gp_load_op(fl.op, lw_f) &&
                                        tl.op == fl.op && tl.r1 == fl.r1 &&
                                        is_caller_scratch_gp(tl.r1) &&
                                        (tl.flags & 0x30u) == 0u && (fl.flags & 0x30u) == 0u &&
                                        tl.r2 != RBP && fl.r2 != RBP &&
                                        tl.r2 != RSP && fl.r2 != RSP &&
                                        (!has_sink_store || sink_store.r2 == tl.r1)) {
                                        uint8_t dst = tl.r1;
                                        bool pref_ok = true;
                                        uint32_t ptn = t_raw_n - 1u;
                                        uint32_t pfn = f_raw_n - 1u;
                                        // Prefix ops compute the base pointer into `tl.r2` / `fl.r2`, all writing `dst`
                                        // (or empty prefix if base pointer is already in a register)
                                        for (uint32_t k = 0u; k < ptn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op(t_raw[k], sm, is_o3, d, wf) || d != dst) {
                                                pref_ok = false; break;
                                            }
                                        }
                                        for (uint32_t k = 0u; pref_ok && k < pfn; k++) {
                                            uint8_t d = 255u; bool wf = false;
                                            if (!is_trap_free_arm_op(f_raw[k], sm, is_o3, d, wf) || d != dst) {
                                                pref_ok = false; break;
                                            }
                                        }
                                        if (pref_ok && ((ptn > 0u && tl.r2 != dst) || (pfn > 0u && fl.r2 != dst))) {
                                            pref_ok = false;
                                        }

                                        if (pref_ok) {
                                            // Special ultra-compact fast path when BOTH arms have the EXACT SAME
                                            // 0-or-1-op flag-preserving base prefix (e.g. `cur->left` vs `cur->right`)!
                                            bool same_pref = (ptn == pfn) && (tl.r2 == fl.r2);
                                            for (uint32_t k = 0u; same_pref && k < ptn; k++) {
                                                if (t_raw[k].op != f_raw[k].op || t_raw[k].r1 != f_raw[k].r1 ||
                                                    t_raw[k].r2 != f_raw[k].r2 || t_raw[k].aux != f_raw[k].aux ||
                                                    t_raw[k].imm != f_raw[k].imm) {
                                                    same_pref = false;
                                                }
                                            }

                                            bool bool_ok = true;
                                            if (bool_reg < 16u) {
                                                uint16_t bbit = (uint16_t)(1u << bool_reg);
                                                if (dst != bool_reg && (live_join_gp & bbit) != 0u) bool_ok = false;
                                                if (ptn == 0u && tl.r2 == bool_reg) bool_ok = false;
                                                if (pfn == 0u && fl.r2 == bool_reg) bool_ok = false;
                                            }

                                            if (bool_ok && same_pref && ptn <= 1u &&
                                                (ptn == 0u || (sel_op_effects(t_raw[0]).fl & 1u) == 0u)) {
                                                uint16_t live_other = (uint16_t)(live_join_gp & ~(uint16_t)(1u << dst));
                                                uint16_t base_bit = (uint16_t)(1u << tl.r2);
                                                int r_tmp = pick_scratch_gp((uint16_t)(live_other | (1u << dst) | base_bit));
                                                if (r_tmp >= 0) {
                                                    // Check if BOTH arms load fields of the EXACT SAME struct (tagged with `aux == struct_size <= 64`)
                                                    // AND the struct pointer was ALREADY dereferenced right before `cmp_op` in the dominating header!
                                                    // If provably non-trapping, load BOTH fields in parallel BEFORE CMOV (matches gcc -O3 on BST!)!
                                                    bool safe_dual_load = false;
                                                    if (is_o3 && tl.aux > 0u && tl.aux <= 64u && tl.aux == fl.aux &&
                                                        (tl.op == IR_MOV_RM64 || tl.op == IR_MOV_RM32 || tl.op == IR_MOVSXD_RM)) {
                                                        uint32_t st_sz = tl.aux;
                                                        int32_t td = (int32_t)(int64_t)tl.imm;
                                                        int32_t fd = (int32_t)(int64_t)fl.imm;
                                                        if (td >= 0 && fd >= 0 &&
                                                            (uint32_t)td + (uint32_t)lw_t <= st_sz &&
                                                            (uint32_t)fd + (uint32_t)lw_f <= st_sz) {
                                                            auto proved_deref_in_bb = [&](uint32_t scan_lo, uint32_t scan_hi) -> bool {
                                                                if (ptn == 0u) {
                                                                    uint8_t br = tl.r2;
                                                                    uint16_t brb = (uint16_t)(1u << br);
                                                                    for (int32_t k = (int32_t)scan_hi - 1; k >= (int32_t)scan_lo; k--) {
                                                                        const IrOp& ko = ops[k];
                                                                        if (ko.op == IR_NOP) continue;
                                                                        if (ko.op == IR_CALL_SYM || ko.op == IR_CALL_R64) return false;
                                                                        uint8_t kw = 0u; bool kx = false;
                                                                        if (is_any_mem_load(ko.op, kw, kx) && ko.r2 == br && (ko.flags & 0x30u) == 0u) {
                                                                            int32_t kd = (int32_t)(int64_t)ko.imm;
                                                                            if (kd >= 0 && (uint32_t)kd + (uint32_t)kw <= st_sz) return true;
                                                                        }
                                                                        if ((wsc.op_gd[k] & brb) != 0u) return false;
                                                                    }
                                                                    return false;
                                                                } else if (t_raw[0].op == IR_MOV_RM64 && t_raw[0].r2 == RBP &&
                                                                           is_clean_gp_rbp_slot(sm, (int32_t)(int64_t)t_raw[0].imm)) {
                                                                    int32_t pslot = (int32_t)(int64_t)t_raw[0].imm;
                                                                    uint16_t derefed_regs = 0u;
                                                                    for (int32_t k = (int32_t)scan_hi - 1; k >= (int32_t)scan_lo; k--) {
                                                                        const IrOp& ko = ops[k];
                                                                        if (ko.op == IR_NOP) continue;
                                                                        if (ko.op == IR_CALL_SYM || ko.op == IR_CALL_R64) return false;
                                                                        if (ko.op == IR_MOV_MR64 && ko.r1 == RBP && (int32_t)(int64_t)ko.imm == pslot) return false;
                                                                        if (ko.op == IR_MOV_RM64 && ko.r2 == RBP && (int32_t)(int64_t)ko.imm == pslot && ko.r1 < 16u) {
                                                                            if ((derefed_regs & (uint16_t)(1u << ko.r1)) != 0u) return true;
                                                                        }
                                                                        uint16_t add_src = 0u;
                                                                        if (ko.op == IR_MOV_RR64 && ko.r1 < 16u && ko.r2 < 16u &&
                                                                            (derefed_regs & (uint16_t)(1u << ko.r1)) != 0u) {
                                                                            add_src = (uint16_t)(1u << ko.r2);
                                                                        }
                                                                        derefed_regs &= (uint16_t)~wsc.op_gd[k];
                                                                        derefed_regs |= add_src;
                                                                        uint8_t kw = 0u; bool kx = false;
                                                                        if (is_any_mem_load(ko.op, kw, kx) && ko.r2 < 16u && ko.r2 != RBP && ko.r2 != RSP &&
                                                                            (ko.flags & 0x30u) == 0u) {
                                                                            int32_t kd = (int32_t)(int64_t)ko.imm;
                                                                            if (kd >= 0 && (uint32_t)kd + (uint32_t)kw <= st_sz) {
                                                                                derefed_regs |= (uint16_t)(1u << ko.r2);
                                                                            }
                                                                        }
                                                                    }
                                                                    return false;
                                                                }
                                                                return false;
                                                            };
                                                            uint8_t cur_bb = wsc.bb_of[i];
                                                            uint32_t bbs = wsc.bb_start[cur_bb];
                                                            if (proved_deref_in_bb(bbs, i)) {
                                                                safe_dual_load = true;
                                                            } else if (cur_bb > 0u && wsc.jmp_in_cnt[bbs] == 1u) {
                                                                // Check sole predecessor BB if no fallthrough from cur_bb - 1!
                                                                bool has_ft = (wsc.succ0[cur_bb - 1u] == (int16_t)cur_bb ||
                                                                               wsc.succ1[cur_bb - 1u] == (int16_t)cur_bb);
                                                                if (!has_ft) {
                                                                    int32_t pbb = -1;
                                                                    for (uint32_t b = 0u; b < MAX_CFG_BBS; b++) {
                                                                        if (!wsc.reach[b]) continue;
                                                                        if (wsc.succ0[b] == (int16_t)cur_bb || wsc.succ1[b] == (int16_t)cur_bb) {
                                                                            if (pbb < 0) pbb = (int32_t)b;
                                                                            else { pbb = -2; break; }
                                                                        }
                                                                    }
                                                                    if (pbb >= 0) {
                                                                        // Ensure nothing in [bbs..i) overwrote base_r/pslot or called
                                                                        bool clean_prefix = true;
                                                                        for (uint32_t k = bbs; k < i; k++) {
                                                                            uint8_t kop = ops[k].op;
                                                                            if (kop == IR_CALL_SYM || kop == IR_CALL_R64) { clean_prefix = false; break; }
                                                                            if (ptn == 0u && (wsc.op_gd[k] & base_bit) != 0u) { clean_prefix = false; break; }
                                                                            if (ptn == 1u && kop == IR_MOV_MR64 && ops[k].r1 == RBP && ops[k].imm == t_raw[0].imm) { clean_prefix = false; break; }
                                                                        }
                                                                        if (clean_prefix && proved_deref_in_bb(wsc.bb_start[pbb], wsc.bb_end[pbb])) {
                                                                            safe_dual_load = true;
                                                                        }
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }

                                                    IrOp* seq = wsc.seq;
                                                    uint32_t seq_n = 0u;
                                                    IrOp clean_cmp = cmp_op;
                                                    clean_cmp.flags &= 0x30u;
                                                    seq[seq_n++] = clean_cmp;
                                                    uint8_t base_r = tl.r2;
                                                    if (ptn == 1u) {
                                                        IrOp p0 = t_raw[0];
                                                        p0.flags &= 0x30u;
                                                        seq[seq_n++] = p0;
                                                        base_r = dst;
                                                    }
                                                    if (safe_dual_load) {
                                                        uint8_t cm_op = (tl.op == IR_MOV_RM32) ? IR_CMOVCC32 : IR_CMOVCC64;
                                                        seq[seq_n++] = {fl.op, (uint8_t)r_tmp, base_r, 0u, 0u, fl.imm};
                                                        seq[seq_n++] = {tl.op, dst, base_r, 0u, 0u, tl.imm};
                                                        seq[seq_n++] = {cm_op, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                                                    } else {
                                                        // LEA r_tmp, [base_r + disp_F] (preserves EFLAGS!)
                                                        seq[seq_n++] = {IR_LEA, (uint8_t)r_tmp, base_r, 0u, 0u, fl.imm};
                                                        // LEA dst, [base_r + disp_T] (or MOV if disp_T == 0 && base_r != dst)
                                                        if (tl.imm != 0ULL) {
                                                            seq[seq_n++] = {IR_LEA, dst, base_r, 0u, 0u, tl.imm};
                                                        } else if (base_r != dst) {
                                                            seq[seq_n++] = {IR_MOV_RR64, dst, base_r, 0u, 0u, 0ULL};
                                                        }
                                                        seq[seq_n++] = {IR_CMOVCC64, dst, (uint8_t)r_tmp, 0u, cc_false, 0ULL};
                                                        // Single non-speculative load from selected address!
                                                        seq[seq_n++] = {tl.op, dst, dst, 0u, 0u, 0ULL};
                                                    }
                                                    if (has_sink_store) seq[seq_n++] = sink_store;
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if ((out_changed ? out_n : i) + seq_n <= MAX_CMOV_IR_OPS) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            } else if (bool_ok) {
                                                // General Address-Select: replace trailing load with LEA addr into dst!
                                                IrOp* addr_t = wsc.addr_t;
                                                IrOp* addr_f = wsc.addr_f;
                                                uint32_t atn = 0u, afn = 0u;
                                                for (uint32_t k = 0u; k < ptn; k++) addr_t[atn++] = t_raw[k];
                                                if (ptn == 0u || tl.imm != 0ULL) {
                                                    addr_t[atn++] = (tl.imm == 0ULL)
                                                        ? IrOp{IR_MOV_RR64, dst, tl.r2, 0u, 0u, 0ULL}
                                                        : IrOp{IR_LEA, dst, tl.r2, 0u, 0u, tl.imm};
                                                }
                                                for (uint32_t k = 0u; k < pfn; k++) addr_f[afn++] = f_raw[k];
                                                if (pfn == 0u || fl.imm != 0ULL) {
                                                    addr_f[afn++] = (fl.imm == 0ULL)
                                                        ? IrOp{IR_MOV_RR64, dst, fl.r2, 0u, 0u, 0ULL}
                                                        : IrOp{IR_LEA, dst, fl.r2, 0u, 0u, fl.imm};
                                                }
                                                IrOp* seq = wsc.seq;
                                                uint32_t seq_n = 0u;
                                                if (emit_branchless_diamond(
                                                        cmp_op, cc_false, dst, addr_t, atn, addr_f, afn,
                                                        live_join_gp, seq, seq_n, 20u)) {
                                                    seq[seq_n++] = {tl.op, dst, dst, 0u, 0u, 0ULL};
                                                    if (has_sink_store) seq[seq_n++] = sink_store;
                                                    if (need_trail_jmp) seq[seq_n++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)join_idx};
                                                    if ((out_changed ? out_n : i) + seq_n <= MAX_CMOV_IR_OPS) {
                                                        ensure_prefix_copied(i);
                                                        for (uint32_t m = i; m < region_end; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                                        out_changed = true;
                                                        matched = true;
                                                        i = region_end;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // =================================================================
            // TRY PATTERN 3 (-O3 ONLY): CLEAN STACK-SLOT TRIANGLE (`if (cond) local = val;`)
            // =================================================================
            if (!matched && is_o3 && max_tri_body > 0u && else_idx > cond_j + 1u && else_idx < n) {
                uint32_t join_idx = else_idx;
                IrOp* body = wsc.body;
                uint32_t body_n = 0u;
                bool tri_ok = true;
                for (uint32_t k = cond_j + 1u; k < join_idx; k++) {
                    if ((ops[k].flags & 1u) != 0u || wsc.jmp_in_cnt[k] > 0u) { tri_ok = false; break; }
                    if (ops[k].op == IR_NOP) continue;
                    if (body_n >= max_tri_body + 1u) { tri_ok = false; break; }
                    body[body_n++] = ops[k];
                }
                if (tri_ok && body_n >= 2u) {
                    const IrOp& st = body[body_n - 1u];
                    uint32_t comp_n = body_n - 1u;
                    int32_t st_disp = (int32_t)(int64_t)st.imm;
                    int s_idx = ((st.op == IR_MOV_MR64 || st.op == IR_MOV_MR32) &&
                                 st.r1 == RBP && (st.flags & 0x30u) == 0u &&
                                 is_clean_gp_rbp_slot(sm, st_disp))
                                ? cmov_slot_find(sm, st_disp) : -1;
                    // Require consistent load opcode on this clean slot so opt_regalloc STILL promotes it!
                    uint8_t slot_ld_op = (s_idx >= 0) ? sm.ht_load_op[s_idx] : 0u;
                    bool ld_ok = (st.op == IR_MOV_MR64 && (slot_ld_op == IR_MOV_RM64 || slot_ld_op == 0u)) ||
                                 (st.op == IR_MOV_MR32 && (slot_ld_op == IR_MOVSXD_RM || slot_ld_op == IR_MOV_RM32));
                    if (s_idx >= 0 && ld_ok && is_caller_scratch_gp(st.r2)) {
                        uint8_t load_op = (st.op == IR_MOV_MR64) ? IR_MOV_RM64 : slot_ld_op;
                        uint8_t dst = st.r2;
                        uint8_t join_bb = wsc.bb_of[join_idx];
                        uint16_t live_join_gp = (join_idx == wsc.bb_start[join_bb])
                            ? sm.in_gp[join_bb]
                            : (uint16_t)((wsc.op_live_gp[join_idx] & ~sel_op_effects(ops[join_idx]).gd) |
                                         sel_op_effects(ops[join_idx]).gu);
                        uint8_t live_join_fl = (join_idx == wsc.bb_start[join_bb])
                            ? sm.in_fl[join_bb]
                            : wsc.op_live_fl[join_idx];

                        // `dst` (usually RAX) must be DEAD at join_idx (since untaken path didn't set dst!)
                        // and EFLAGS must be DEAD at join_idx!
                        if (live_join_fl == 0u && (live_join_gp & (uint16_t)(1u << dst)) == 0u) {
                            bool comp_ok = true;
                            for (uint32_t k = 0u; k < comp_n; k++) {
                                uint8_t d = 255u; bool wf = false;
                                if (!is_trap_free_arm_op(body[k], sm, true, d, wf) || d != dst) {
                                    comp_ok = false; break;
                                }
                            }
                            if (comp_ok && bool_reg < 16u) {
                                uint16_t bbit = (uint16_t)(1u << bool_reg);
                                uint16_t cin = 0u; bool cfl = false, cz = false;
                                arm_use_def_info(body, comp_n, cin, cfl, cz);
                                if ((cin & bbit) != 0u || (live_join_gp & bbit) != 0u) comp_ok = false;
                            }
                            if (comp_ok) {
                                wsc.arm_old[0] = {load_op, dst, RBP, 0u, 0u, st.imm};
                                IrOp* seq = wsc.seq;
                                uint32_t seq_n = 0u;
                                // Diamond: cond ? body_val : old_slot_val -> dst; then store dst -> slot!
                                if (emit_branchless_diamond(
                                        cmp_op, cc_false, dst, body, comp_n, wsc.arm_old, 1u,
                                        live_join_gp, seq, seq_n, 22u)) {
                                    IrOp clean_st = st;
                                    clean_st.flags &= 0x30u;
                                    seq[seq_n++] = clean_st;
                                    if ((out_changed ? out_n : i) + seq_n <= MAX_CMOV_IR_OPS) {
                                        ensure_prefix_copied(i);
                                        for (uint32_t m = i; m < join_idx; m++) wsc.idx_map[m] = (uint16_t)out_n;
                                        for (uint32_t s = 0u; s < seq_n; s++) out[out_n++] = seq[s];
                                        out_changed = true;
                                        matched = true;
                                        i = join_idx;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!matched) {
            if (out_changed) {
                wsc.idx_map[i] = (uint16_t)out_n;
                if (ops[i].op != IR_NOP) {
                    if (out_n >= MAX_CMOV_IR_OPS) {
                        out_changed = false;
                        return n;
                    }
                    IrOp o = ops[i];
                    o.flags &= 0x30u;
                    out[out_n++] = o;
                }
            }
            i++;
        }
    }
    if (!out_changed || out_n < 3u) return n;
    wsc.idx_map[n] = (uint16_t)out_n;

    // Remap all JMP / JCC targets via idx_map
    for (uint32_t k = 0u; k < out_n; k++) {
        uint8_t kop = out[k].op;
        if (kop == IR_JMP || kop == IR_JCC) {
            uint32_t old_t = (uint32_t)out[k].imm;
            uint32_t new_t = (old_t <= n) ? (uint32_t)wsc.idx_map[old_t] : out_n;
            if (new_t >= out_n) new_t = out_n - 1u;
            out[k].imm = (uint64_t)new_t;
        }
    }
    return out_n;
}

__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_ir_opt_cmov_select(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    CmovWorkerScratch* __restrict__ d_wscratch,
    uint32_t* __restrict__ d_ir_loc)
{
    __shared__ CmovWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    CmovWarpSmem& sm       = s_smem[wid_blk];
    CmovWorkerScratch& wsc = d_wscratch[g_wid];

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        uint32_t opt_lvl = cf_opt_level(cfl);
        if (opt_lvl < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;
        bool is_o3 = (opt_lvl >= 3u) && !cf_is_opt_size(cfl);

        IrFuncMeta fm = d_meta[jid];
        uint32_t orig_n = fm.ir_len;
        if (orig_n < 6u || orig_n > MAX_CMOV_IR_OPS || fm.used_callee_mask != 0u) continue;
        IrOp* arena_ops = d_ir_arena + fm.ir_off;

        if (func_has_cmov_hazards(arena_ops, orig_n, env, lane)) continue;

        // Tight lossless warp-parallel pre-filter:
        //   bit 0: short-circuit 0/1 boolean materialization (`MOV_RI 0/1; JMP +2; MOV_RI 1/0; TEST RAX,RAX; JCC`)
        //   bit 1: int-cmp/test-fed short forward `IR_JCC` (`tgt - i <= 20`) with <= 6 non-NOP arm ops,
        //          ZERO calls/ret/div/rep/atomic/FP ops, and ZERO non-RBP memory stores!
        uint32_t my_cand = 0u;
        for (uint32_t i = lane; i < orig_n; i += 32u) {
            const IrOp oi = arena_ops[i];
            if (oi.op == IR_JCC && i >= 4u) {
                uint32_t tgt = (uint32_t)oi.imm;
                // Check short-circuit bool candidate right at i
                if ((oi.r1 == CC_E || oi.r1 == CC_NE) &&
                    (arena_ops[i - 1u].op == IR_TEST_RR64 || arena_ops[i - 1u].op == IR_TEST_RR32) &&
                    arena_ops[i - 1u].r1 == RAX && arena_ops[i - 1u].r2 == RAX &&
                    (arena_ops[i - 2u].op == IR_MOV_RI32 || arena_ops[i - 2u].op == IR_MOV_RI64) &&
                    arena_ops[i - 2u].r1 == RAX && arena_ops[i - 2u].imm <= 1ULL &&
                    arena_ops[i - 3u].op == IR_JMP) {
                    my_cand |= 1u;
                }
                if (tgt > i + 1u && tgt - i <= 20u && tgt < orig_n) {
                    // Require an integer CMP/TEST within the preceding 4 ops
                    bool has_cmp = false;
                    uint32_t lo_c = (i >= 7u) ? (i - 4u) : 3u;
                    for (uint32_t c = i - 1u; c >= lo_c; c--) {
                        uint8_t cop = arena_ops[c].op;
                        if (is_int_cmp_or_test(cop)) { has_cmp = true; break; }
                        if (cop != IR_NOP && cop != IR_SETCC && cop != IR_TEST_RR64 && cop != IR_TEST_RR32) break;
                    }
                    if (has_cmp) {
                        bool arm_bad = false;
                        uint32_t arm_ops = 0u;
                        for (uint32_t k = i + 1u; k < tgt; k++) {
                            const IrOp ko = arena_ops[k];
                            uint8_t kop = ko.op;
                            if (kop == IR_NOP) continue;
                            if (kop == IR_JMP) break; // diamond true arm ends at JMP join
                            arm_ops++;
                            if (arm_ops > 6u) { arm_bad = true; break; }
                            if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_RET || kop == IR_LEAVE ||
                                kop == IR_REP_MOVSB || kop == IR_REP_STOSB || kop == IR_UD2 ||
                                kop == IR_IDIV64 || kop == IR_DIV64 || kop == IR_IDIV32 || kop == IR_DIV32 ||
                                kop == IR_PUSH || kop == IR_POP || kop == IR_JCC ||
                                (kop >= IR_MOVSD_RR && kop <= IR_PXOR_XX) ||
                                kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR) {
                                arm_bad = true; break;
                            }
                            uint8_t sw = 0u; bool sx = false;
                            if (is_any_mem_store(kop, sw, sx) && (sx || ko.r1 != RBP)) {
                                arm_bad = true; break;
                            }
                        }
                        if (!arm_bad && arm_ops >= 1u) my_cand |= 2u;
                    }
                }
            }
        }
        uint32_t cand_mask = my_cand;
        for (int off = 16; off > 0; off >>= 1) cand_mask |= __shfl_xor_sync(0xFFFFFFFFu, cand_mask, off);
        if (cand_mask == 0u) continue;

        // Zero-copy Round 0 directly on `arena_ops` (only materialize `wsc.work` if modified!)
        uint32_t cur_n = orig_n;
        bool in_work = false;
        bool any_changed = false;
        const uint32_t max_rounds = is_o3 ? 3u : 2u;

        for (uint32_t round = 0u; round < max_rounds; round++) {
            IrOp* cur_ops = in_work ? wsc.work : arena_ops;
            refresh_branch_targets(cur_ops, cur_n, lane);
            uint32_t nb = cmov_build_cfg_and_liveness(cur_ops, cur_n, lane, sm, wsc);
            if (nb == 0u) break;

            // Sub-pass 1A: fold short-circuit boolean 0/1 materializations (only when SC candidate present!)
            if ((cand_mask & 1u) != 0u || round > 0u) {
                if (!in_work) {
                    uint32_t sc_hit = 0u;
                    if (lane == 0u) {
                        for (uint32_t k = 3u; k + 4u < cur_n; k++) {
                            if ((cur_ops[k].op == IR_MOV_RI32 || cur_ops[k].op == IR_MOV_RI64) && cur_ops[k].r1 == RAX && cur_ops[k].imm <= 1ULL &&
                                cur_ops[k + 1u].op == IR_JMP && (uint32_t)cur_ops[k + 1u].imm == k + 3u &&
                                (cur_ops[k + 3u].op == IR_TEST_RR64 || cur_ops[k + 3u].op == IR_TEST_RR32) &&
                                cur_ops[k + 3u].r1 == RAX && cur_ops[k + 3u].r2 == RAX &&
                                cur_ops[k + 4u].op == IR_JCC) {
                                sc_hit = 1u; break;
                            }
                        }
                    }
                    if (__shfl_sync(0xFFFFFFFFu, sc_hit, 0) != 0u) {
                        for (uint32_t k = lane; k < cur_n; k += 32u) wsc.work[k] = arena_ops[k];
                        __syncwarp();
                        in_work = true;
                        cur_ops = wsc.work;
                    }
                }
                if (in_work) {
                    uint32_t sc_chg = 0u;
                    if (lane == 0u && fold_short_circuit_bools_lane0(cur_ops, cur_n, wsc)) sc_chg = 1u;
                    sc_chg = __shfl_sync(0xFFFFFFFFu, sc_chg, 0);
                    if (sc_chg != 0u) {
                        any_changed = true;
                        refresh_branch_targets(cur_ops, cur_n, lane);
                        nb = cmov_build_cfg_and_liveness(cur_ops, cur_n, lane, sm, wsc);
                        if (nb == 0u) break;
                    }
                }
            }

            cmov_classify_rbp_slots(cur_ops, cur_n, lane, sm);

            uint32_t new_n = cur_n;
            uint32_t chg_flag = 0u;
            if (lane == 0u) {
                bool chg = false;
                new_n = cmov_rewrite_pass_lane0(cur_ops, cur_n, is_o3, sm, wsc, chg);
                if (chg) chg_flag = 1u;
            }
            new_n    = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            chg_flag = __shfl_sync(0xFFFFFFFFu, chg_flag, 0);

            if (chg_flag == 0u) break;
            any_changed = true;
            in_work = true;
            cur_n = new_n;
            for (uint32_t i = lane; i < cur_n; i += 32u) wsc.work[i] = wsc.out_buf[i];
            __syncwarp();
        }

        if (!any_changed) continue;
        refresh_branch_targets(wsc.work, cur_n, lane);

        if (cur_n <= orig_n) {
            for (uint32_t i = lane; i < cur_n; i += 32u) arena_ops[i] = wsc.work[i];
            __syncwarp();
            if (d_ir_loc) {
                uint32_t* my_loc = d_ir_loc + fm.ir_off;
                arch_d::ir_loc_copy_approx(my_loc, my_loc, reinterpret_cast<uint32_t*>(wsc.out_buf), orig_n, cur_n, lane);
            }
            if (lane == 0u) d_meta[jid].ir_len = cur_n;
        } else {
            uint32_t new_off = UINT32_MAX;
            if (lane == 0u) {
                uint32_t o = atomicAdd(d_ir_bump, cur_n);
                if (o <= ir_arena_cap && cur_n <= ir_arena_cap - o) new_off = o;
            }
            new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
            if (new_off != UINT32_MAX) {
                IrOp* dst_ops = d_ir_arena + new_off;
                for (uint32_t i = lane; i < cur_n; i += 32u) dst_ops[i] = wsc.work[i];
                __syncwarp();
                if (d_ir_loc) {
                    arch_d::ir_loc_copy_approx(d_ir_loc + fm.ir_off, d_ir_loc + new_off, nullptr, orig_n, cur_n, lane);
                }
                if (lane == 0u) {
                    d_meta[jid].ir_off = new_off;
                    d_meta[jid].ir_len = cur_n;
                }
            }
        }
        __syncwarp();
    }
}

// ============================================================
// PART 2: POST-REGALLOC CFG & CODE-SIZE FINISHER (`launch_ir_opt_post_ra_finish`)
// ============================================================

struct PostRaWarpSmem {
    uint16_t idx_map[MAX_POST_RA_COMPACT + 1u]; // 8194 bytes
    uint32_t tgt_any[MAX_POST_RA_COMPACT / 32u]; // 512 bytes: bit i = 1 if op[i] targeted by >= 1 jump
};

__device__ __forceinline__ bool post_ra_is_ctrl_flow(uint8_t op) {
    return op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
           op == IR_UD2 || op == IR_CALL_SYM || op == IR_CALL_R64 ||
           op == IR_INLINE_ASM || op == IR_RAW_BYTES || op == IR_ASM_BARRIER;
}

__device__ __forceinline__ bool post_ra_is_comm_gp64(uint8_t op) {
    return op == IR_ADD_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 ||
           op == IR_XOR_RR64 || op == IR_IMUL_RR64;
}

__device__ __forceinline__ bool post_ra_is_comm_gp32(uint8_t op) {
    return op == IR_ADD_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 ||
           op == IR_XOR_RR32 || op == IR_IMUL_RR32;
}

__device__ __forceinline__ bool post_ra_gp_dead_at(
    const IrOp* ops, uint32_t n, uint8_t reg, uint32_t start_idx)
{
    uint16_t bit = (uint16_t)(1u << reg);
    uint32_t wk_k[8];
    uint8_t  wk_jcc[8];
    int wsp = 0;
    wk_k[wsp] = start_idx; wk_jcc[wsp] = 3u; wsp++;
    while (wsp > 0) {
        wsp--;
        uint32_t k = wk_k[wsp];
        uint8_t jcc_ok = wk_jcc[wsp];
        int jmp_hops = 0;
        int live_steps = 0;
        bool path_dead = false;
        for (int tot = 0; tot < 56 && live_steps < 32 && k < n; tot++) {
            const IrOp& o = ops[k];
            uint8_t op = o.op;
            if (op == IR_NOP) { k++; continue; }
            if (op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jmp_hops < 3 && tgt < n) {
                    jmp_hops++;
                    k = tgt;
                    continue;
                }
                return false;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jcc_ok != 0u && wsp <= 6 && tgt < n && k + 1u < n) {
                    uint8_t nj = (uint8_t)(jcc_ok - 1u);
                    wk_k[wsp] = tgt;    wk_jcc[wsp] = nj; wsp++;
                    wk_k[wsp] = k + 1u; wk_jcc[wsp] = nj; wsp++;
                    path_dead = true;
                    break;
                }
                return false;
            }
            live_steps++;
            if (op == IR_LEAVE || op == IR_RET) {
                if (reg == RCX || reg == RSI || reg == RDI ||
                    reg == R8  || reg == R9  || reg == R10 || reg == R11) {
                    path_dead = true;
                    break;
                }
                return false;
            }
            SelOpEff ef = sel_op_effects(o);
            if ((ef.gu & bit) != 0u) return false;
            if ((ef.gd & bit) != 0u) { path_dead = true; break; }
            if (post_ra_is_ctrl_flow(op)) return false;
            k++;
        }
        if (!path_dead) return false;
    }
    return true;
}

// Returns true iff instruction `o` reads ONLY the low <=32 bits of `reg` (never bits 63..32!).
__device__ __forceinline__ bool post_ra_op_reads_lo32_only(const IrOp& o, uint8_t reg) {
    switch (o.op) {
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_IMUL_RR32: case IR_CMP_RR32: case IR_TEST_RR32:
        case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
        case IR_CMP_RI32: case IR_IMUL_RRI32:
        case IR_NEG32: case IR_NOT32: case IR_BSWAP32: case IR_POPCNT32: case IR_BSR32: case IR_BSF32:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32: case IR_ROL_I32: case IR_ROR_I32:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32: case IR_ROL_CL32: case IR_ROR_CL32:
        case IR_CMOVCC32:
        case IR_MOV_RR32: case IR_MOVSXD_RR: case IR_MOVZX_RR8: case IR_MOVSX_RR8:
        case IR_MOVZX_RR16: case IR_MOVSX_RR16: case IR_MOVD_XR:
        case IR_CDQ: case IR_IDIV32: case IR_DIV32:
            return true;
        case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
            // Address base `r1` uses all 64 bits; value `r2` uses only low 32/16/8 bits!
            return (o.r1 != reg && o.r2 == reg);
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64: case IR_ROL_CL64: case IR_ROR_CL64:
            return (reg == RCX && o.r1 != RCX);
        default:
            return false;
    }
}

// Returns true iff bits 63..32 of `reg` are provably never read before `reg` is completely overwritten (32b or 64b def).
__device__ __forceinline__ bool post_ra_gp_hi32_dead_at(
    const IrOp* ops, uint32_t n, uint8_t reg, uint32_t start_idx)
{
    uint16_t bit = (uint16_t)(1u << reg);
    uint32_t wk_k[4];
    uint8_t  wk_jcc[4];
    int wsp = 0;
    wk_k[wsp] = start_idx; wk_jcc[wsp] = 2u; wsp++;
    while (wsp > 0) {
        wsp--;
        uint32_t k = wk_k[wsp];
        uint8_t jcc_ok = wk_jcc[wsp];
        int jmp_hops = 0;
        int live_steps = 0;
        bool path_dead = false;
        for (int tot = 0; tot < 40 && live_steps < 22 && k < n; tot++) {
            const IrOp& o = ops[k];
            uint8_t op = o.op;
            if (op == IR_NOP) { k++; continue; }
            if (op == IR_JMP) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jmp_hops < 2 && tgt < n) {
                    jmp_hops++;
                    k = tgt;
                    continue;
                }
                return false;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (jcc_ok != 0u && wsp <= 2 && tgt < n && k + 1u < n) {
                    uint8_t nj = (uint8_t)(jcc_ok - 1u);
                    wk_k[wsp] = tgt;    wk_jcc[wsp] = nj; wsp++;
                    wk_k[wsp] = k + 1u; wk_jcc[wsp] = nj; wsp++;
                    path_dead = true;
                    break;
                }
                return false;
            }
            live_steps++;
            if (op == IR_LEAVE || op == IR_RET) {
                if (reg == RCX || reg == RSI || reg == RDI ||
                    reg == R8  || reg == R9  || reg == R10 || reg == R11) {
                    path_dead = true;
                    break;
                }
                return false;
            }
            SelOpEff ef = sel_op_effects(o);
            if ((ef.gu & bit) != 0u) {
                if (!post_ra_op_reads_lo32_only(o, reg)) return false;
                if ((ef.gd & bit) != 0u && op != IR_SETCC) { path_dead = true; break; }
            } else if ((ef.gd & bit) != 0u && op != IR_SETCC) {
                path_dead = true;
                break;
            }
            if (post_ra_is_ctrl_flow(op)) return false;
            k++;
        }
        if (!path_dead) return false;
    }
    return true;
}

// Returns true iff EFLAGS are provably overwritten before being read on all paths starting at `start_idx`.
__device__ __forceinline__ bool post_ra_flags_dead_at(
    const IrOp* ops, uint32_t n, uint32_t start_idx)
{
    uint32_t k = start_idx;
    int jmp_hops = 0;
    int live_steps = 0;
    for (int tot = 0; tot < 32 && live_steps < 18 && k < n; tot++) {
        const IrOp& o = ops[k];
        uint8_t op = o.op;
        if (op == IR_NOP) { k++; continue; }
        if (op == IR_JMP) {
            uint32_t tgt = (uint32_t)o.imm;
            if (jmp_hops < 2 && tgt < n) { jmp_hops++; k = tgt; continue; }
            return false;
        }
        if (op == IR_JCC) return false; // reads EFLAGS!
        live_steps++;
        if (op == IR_LEAVE || op == IR_RET) return true;
        SelOpEff ef = sel_op_effects(o);
        if ((ef.fl & 2u) != 0u) return false;
        if ((ef.fl & 1u) != 0u) return true;
        if (post_ra_is_ctrl_flow(op)) return false;
        k++;
    }
    return false;
}

// Returns true iff `o` provably produces a non-negative 32-bit value `[0..0x7FFFFFFF]` zero-extended in all 64 bits
// (i.e. both zext32 == 1 AND sext32 == 1!).
__device__ __forceinline__ bool is_nonneg_zext32_producer(const IrOp& o) {
    switch (o.op) {
        case IR_MOVZX_RM8: case IR_MOVZX_RM16: case IR_MOVZX_RR8: case IR_MOVZX_RR16:
        case IR_POPCNT32: case IR_POPCNT64: case IR_SETCC:
            return true;
        case IR_XOR_RR32: case IR_XOR_RR64:
            return o.r1 == o.r2;
        case IR_MOV_RI32:
            return ((uint32_t)o.imm & 0x80000000u) == 0u;
        case IR_MOV_RI64:
            return o.imm <= 0x7FFFFFFFULL;
        case IR_AND_RI32:
            return ((uint32_t)(int32_t)o.imm & 0x80000000u) == 0u;
        case IR_AND_RI64:
            return (int32_t)o.imm >= 0;
        case IR_SHR_I32:
            return (o.r2 & 31u) >= 1u;
        case IR_SHR_I64:
            return (o.r2 & 63u) >= 33u;
        default:
            return false;
    }
}

// Post-RA Canonical 32-bit Index `MOVSXD` Elimination:
// If GP reg `r` is only ever read in low 32 bits after BB0 arg-saves, every def of `r` is sext32 or upgradeable
// (`MOV_RR32 -> MOVSXD_RR`, `MOV_RM32 -> MOVSXD_RM`), and every `MOVSXD_RR dst, r` is preceded by a def of `r` on
// all paths from function entry, keep `r` canonically sign-extended and replace every `MOVSXD_RR dst, r` with `MOV_RR64`!
__device__ __noinline__ bool post_ra_elim_sext_index_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm, bool has_comp_goto)
{
    if (has_comp_goto || n < 8u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        uint32_t bb0_end = n;
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            if ((o.flags & 1u) != 0u || o.op == IR_JMP || o.op == IR_JCC ||
                o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_CALL_SYM || o.op == IR_CALL_R64) {
                bb0_end = i;
                break;
            }
        }

        uint8_t  seen_def_bb0[16];
        uint8_t  bad_use[16];
        uint8_t  bad_def[16];
        uint16_t sext_uses[16];
        for (int r = 0; r < 16; r++) {
            seen_def_bb0[r] = 0u;
            bad_use[r] = (r == RSP || r == RBP || r == RAX || r == RDX) ? 1u : 0u;
            bad_def[r] = 0u;
            sext_uses[r] = 0u;
        }

        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            if (o.op == IR_NOP) continue;
            SelOpEff ef = sel_op_effects(o);
            uint16_t gu = ef.gu;
            while (gu) {
                int r = __ffs((uint32_t)gu) - 1;
                gu &= (uint16_t)(gu - 1u);
                if (bad_use[r]) continue;
                if (!post_ra_op_reads_lo32_only(o, (uint8_t)r)) {
                    if (!(i < bb0_end && !seen_def_bb0[r])) bad_use[r] = 1u;
                }
            }
            if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (o.flags & 0x30u) == 0u) {
                uint8_t r = o.r2;
                if (!bad_use[r]) {
                    if (i < bb0_end && !seen_def_bb0[r]) bad_use[r] = 1u;
                    else if (sext_uses[r] < 65534u) sext_uses[r]++;
                }
            }
            uint16_t gd = ef.gd;
            while (gd) {
                int r = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                if (i < bb0_end) seen_def_bb0[r] = 1u;
                if (bad_def[r] || bad_use[r]) continue;
                bool ok_def = ((o.flags & 0x30u) == 0u) && (
                    is_nonneg_zext32_producer(o) ||
                    o.op == IR_MOVSXD_RR || o.op == IR_MOVSXD_RM ||
                    o.op == IR_MOVSX_RR8 || o.op == IR_MOVSX_RM8 ||
                    o.op == IR_MOVSX_RR16 || o.op == IR_MOVSX_RM16 ||
                    (o.op == IR_MOV_RI64 && (int64_t)(int32_t)(uint32_t)o.imm == (int64_t)o.imm) ||
                    (o.op == IR_MOV_RR32 && o.r1 == (uint8_t)r) ||
                    (o.op == IR_MOV_RM32 && o.r1 == (uint8_t)r));
                if (!ok_def) bad_def[r] = 1u;
            }
        }

        uint16_t cand_mask = 0u;
        for (int r = 0; r < 16; r++) {
            if (!bad_use[r] && !bad_def[r] && sext_uses[r] >= 2u) {
                cand_mask |= (uint16_t)(1u << r);
            }
        }
        if (cand_mask != 0u) {
            uint16_t ok_mask = 0u;
            uint16_t cm = cand_mask;
            while (cm) {
                int r = __ffs((uint32_t)cm) - 1;
                cm &= (uint16_t)(cm - 1u);
                uint16_t rbit = (uint16_t)(1u << r);
                // Exact undef-reachability BFS from i=3 using sm.idx_map[] as visited stamp:
                // Verify NO path from entry reaches `IR_MOVSXD_RR _, r` without first defining `r`!
                for (uint32_t k = 0u; k < n; k++) sm.idx_map[k] = 0u;
                uint16_t q[128];
                uint32_t qh = 0u, qt = 0u;
                bool safe = true;
                q[qt++] = 3u;
                sm.idx_map[3u] = 1u;
                while (qh < qt && safe) {
                    uint32_t k = q[qh++];
                    while (k < n) {
                        const IrOp& o = ops[k];
                        if (o.op == IR_NOP) { k++; continue; }
                        if (o.op == IR_MOVSXD_RR && o.r2 == (uint8_t)r) { safe = false; break; }
                        SelOpEff ef = sel_op_effects(o);
                        if ((ef.gd & rbit) != 0u) break; // defined on this path!
                        if (o.op == IR_RET || o.op == IR_LEAVE || o.op == IR_UD2) break;
                        if (o.op == IR_JMP) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                            break;
                        }
                        if (o.op == IR_JCC) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t < n && !sm.idx_map[t]) {
                                if (qt >= 128u) { safe = false; break; }
                                sm.idx_map[t] = 1u; q[qt++] = (uint16_t)t;
                            }
                        }
                        k++;
                        if (k < n && sm.idx_map[k]) break;
                        if (k < n) sm.idx_map[k] = 1u;
                    }
                }
                if (safe) ok_mask |= rbit;
            }
            if (ok_mask != 0u) {
                for (uint32_t i = 3u; i < n; i++) {
                    IrOp& o = ops[i];
                    if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                    if (o.op == IR_MOV_RR32 && o.r1 < 16u && (ok_mask & (uint16_t)(1u << o.r1)) != 0u) {
                        o.op = IR_MOVSXD_RR;
                        chg_u = 1u;
                    } else if (o.op == IR_MOV_RM32 && o.r1 < 16u && (ok_mask & (uint16_t)(1u << o.r1)) != 0u) {
                        o.op = IR_MOVSXD_RM;
                        chg_u = 1u;
                    } else if (o.op == IR_MOVSXD_RR && o.r2 < 16u && (ok_mask & (uint16_t)(1u << o.r2)) != 0u) {
                        if (o.r1 == o.r2) o.op = IR_NOP;
                        else o.op = IR_MOV_RR64;
                        chg_u = 1u;
                    }
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

__device__ __forceinline__ uint32_t post_ra_next_live(const IrOp* ops, uint32_t n, uint32_t idx) {
    while (idx < n && ops[idx].op == IR_NOP) idx++;
    return idx;
}

__device__ __forceinline__ int32_t post_ra_next_in_bb(const IrOp* ops, uint32_t n, uint32_t idx) {
    uint32_t k = idx + 1u;
    while (k < n && (ops[k].flags & 1u) == 0u && ops[k].op == IR_NOP) k++;
    if (k >= n || (ops[k].flags & 1u) != 0u) return -1;
    return (int32_t)k;
}

__device__ __forceinline__ bool post_ra_is_inplace_gp64(uint8_t op) {
    return op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64 ||
           op == IR_ADD_RR64 || op == IR_SUB_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 || op == IR_XOR_RR64 ||
           op == IR_IMUL_RR64 ||
           op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64 || op == IR_ROL_I64 || op == IR_ROR_I64 ||
           op == IR_NEG64 || op == IR_NOT64 || op == IR_BSWAP64;
}

__device__ __forceinline__ bool post_ra_is_inplace_gp32(uint8_t op) {
    return op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32 ||
           op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 || op == IR_XOR_RR32 ||
           op == IR_IMUL_RR32 ||
           op == IR_SHL_I32 || op == IR_SHR_I32 || op == IR_SAR_I32 || op == IR_ROL_I32 || op == IR_ROR_I32 ||
           op == IR_NEG32 || op == IR_NOT32 || op == IR_BSWAP32;
}

__device__ __forceinline__ bool post_ra_is_peep_cand(const IrOp& o0) {
    uint8_t op = o0.op;
    if (op == IR_NOP || (o0.flags & 0x30u) != 0u) return false;
    if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSD_RR || op == IR_MOVSS_RR ||
        op == IR_MOVSXD_RR || op == IR_MOVSXD_RM ||
        op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
        op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
        post_ra_is_comm_gp64(op) || post_ra_is_comm_gp32(op) || is_zext32_producer(o0)) {
        return true;
    }
    uint8_t lw = 0u;
    return is_gp_load_op(op, lw);
}

__device__ __noinline__ bool post_ra_peephole_warp(IrOp* ops, uint32_t n, uint32_t lane) {
    const int max_passes = (n > 2048u) ? 2 : 3;
    bool any_chg = false;
    for (int pass = 0; pass < max_passes; pass++) {
        uint32_t chg_u = 0u;
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            bool cand = false;
            if (idx_l < n) {
                const IrOp o0 = ops[idx_l];
                if (post_ra_is_peep_cand(o0)) {
                    uint8_t op = o0.op;
                    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                        cand = true;
                    } else if (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                               op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                               (op == IR_LEA && o0.r1 < 16u && o0.r2 < 16u && o0.r2 != RSP) ||
                               (op == IR_LEA_SIB && o0.r1 < 16u) ||
                               (op == IR_XOR_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u)) {
                        if (o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                            (op == IR_MOV_RI64 || op == IR_MOV_RI32 || op == IR_LEA || op == IR_LEA_SIB || op == IR_XOR_RR32 || (o0.r2 < 16u && o0.r2 != RSP))) {
                            // Always check dead-mov / dead-const / dead-lea / dead-sext / dead-zext32 / shuttle / copy-fold / LEA-fold candidates!
                            cand = true;
                        }
                    } else if (idx_l + 1u < n) {
                        const IrOp o1 = ops[idx_l + 1u];
                        uint8_t op1 = o1.op;
                        if (op1 == IR_NOP) {
                            cand = true;
                        } else if ((o1.flags & 1u) == 0u) {
                            if ((op1 == IR_MOV_RR64 || op1 == IR_MOV_RR32 ||
                                 op1 == IR_MOVZX_RR8 || op1 == IR_MOVZX_RR16 ||
                                 op1 == IR_MOVSXD_RR) && o1.r2 == o0.r1) cand = true;
                            else if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                                     (op1 == IR_ADD_RI64 || op1 == IR_ADD_RI32 || op1 == IR_SUB_RI64 || op1 == IR_SUB_RI32) &&
                                     o1.r1 == o0.r1) cand = true;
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
                    IrOp o0 = ops[i];
                    uint8_t op = o0.op;
                    if (op == IR_NOP || (o0.flags & 0x30u) != 0u) continue;

                    // 1. Identity move elimination (NEVER IR_MOV_RR32 r, r blindly because it zero-extends!)
                    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                        ops[i].op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }

                    // 1b. Dead flag-free GP move/const/sext/LEA elimination (`MOV_RR64/32/RI64/RI32/MOVSXD_RR/LEA/LEA_SIB rt, ...` where `rt` is dead at i+1!)
                    if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                         op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                         op == IR_LEA || op == IR_LEA_SIB) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                        !(op == IR_LEA && o0.r2 == 255u) &&
                        !((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o0.imm == 0ULL && !post_ra_flags_dead_at(ops, n, i + 1u)) &&
                        post_ra_gp_dead_at(ops, n, o0.r1, i + 1u)) {
                        ops[i].op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }

                    // 1c. Dead sign-extension / zero-extension elimination (`MOVSXD_RR dst, src` / `MOV_RR32 r, r`
                    //     whose upper 32 bits are provably never read before `dst` is overwritten!)
                    if ((op == IR_MOVSXD_RR || op == IR_MOV_RR32) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                        post_ra_gp_hi32_dead_at(ops, n, o0.r1, i + 1u)) {
                        if (o0.r1 == o0.r2) {
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        } else if (op == IR_MOVSXD_RR) {
                            ops[i].op = IR_MOV_RR32;
                            chg_u = 1u;
                            continue;
                        }
                    }

                    // 1d. Narrow load + widening zero-extension folding:
                    //     `MOVSX_RM8 r, [b+d]; MOVZX_RR8 dst, r` -> `MOVZX_RM8 dst, [b+d]` (when r==dst or r dead!)
                    //     `MOVZX_RM8 r, [b+d]; MOVZX_RR8 dst, r` -> `MOVZX_RM8 dst, [b+d]` (when r==dst or r dead!)
                    //     (Same for 16-bit!)
                    if ((op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) &&
                        o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r2 == o0.r1 &&
                            ops[i1].r1 < 16u && ops[i1].r1 != RSP && ops[i1].r1 != RBP) {
                            bool match8  = (op == IR_MOVSX_RM8  || op == IR_MOVZX_RM8)  && ops[i1].op == IR_MOVZX_RR8;
                            bool match16 = (op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16) && ops[i1].op == IR_MOVZX_RR16;
                            if ((match8 || match16) &&
                                (ops[i1].r1 == o0.r1 || post_ra_gp_dead_at(ops, n, o0.r1, (uint32_t)i1 + 1u))) {
                                ops[i].op = match8 ? IR_MOVZX_RM8 : IR_MOVZX_RM16;
                                ops[i].r1 = ops[i1].r1;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                    }

                    // 2. Redundant `MOVSXD_RR r, r` right after `MOVSXD_RR r, _` or `MOVSXD_RM r, _`
                    if (op == IR_MOVSXD_RR || op == IR_MOVSXD_RM) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && ops[i1].op == IR_MOVSXD_RR && ops[i1].r1 == o0.r1 && ops[i1].r2 == o0.r1) {
                            ops[i1].op = IR_NOP;
                            chg_u = 1u;
                        }
                    }

                    // 3. Redundant `MOV_RR32 r, r` right after 32-bit zero-extending producer of `r`
                    //    & Redundant `MOVSXD_RR dst, r` right after provably non-negative `[0..2^31-1]` producer of `r`!
                    if (is_zext32_producer(o0) && o0.r1 < 16u) {
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u) {
                            if (ops[i1].op == IR_MOV_RR32 && ops[i1].r1 == o0.r1 && ops[i1].r2 == o0.r1) {
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                            } else if (is_nonneg_zext32_producer(o0) && ops[i1].op == IR_MOVSXD_RR && ops[i1].r2 == o0.r1) {
                                if (ops[i1].r1 == o0.r1) ops[i1].op = IR_NOP;
                                else ops[i1].op = IR_MOV_RR64;
                                chg_u = 1u;
                            }
                        }
                    }

                    // 4. Post-RA `MOV_RR64 r_tmp, r_src` single-use copy & shuttle folding
                    if (op == IR_MOV_RR64 && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 < 0) continue;
                        IrOp& o1 = ops[i1];
                        if ((o1.flags & 0x30u) != 0u) continue;

                        // 4a. Triangle post-RA collapse
                        if (o1.op == IR_CMOVCC64 && o1.r1 == rt && o1.r2 != rt && o1.r2 != rs) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && ops[i2].op == IR_MOV_RR64 && ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                ops[i].op = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4a2. In-place 2-address ALU/Shift/Rotate shuttle collapse:
                        // `MOV_RR64 rt, rs; OP_INPLACE rt [, r2]; MOV_RR64/32 rs, rt` (rt dead) -> `OP_INPLACE rs [, r2]`!
                        if (rs != RBP && o1.r1 == rt &&
                            (post_ra_is_inplace_gp64(o1.op) || post_ra_is_inplace_gp32(o1.op))) {
                            bool is32_inpl = post_ra_is_inplace_gp32(o1.op);
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                (ops[i2].op == IR_MOV_RR64 || (is32_inpl && ops[i2].op == IR_MOV_RR32)) &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                if ((o1.op == IR_ADD_RR64 || o1.op == IR_SUB_RR64 || o1.op == IR_AND_RR64 ||
                                     o1.op == IR_OR_RR64  || o1.op == IR_XOR_RR64 || o1.op == IR_IMUL_RR64 ||
                                     o1.op == IR_ADD_RR32 || o1.op == IR_SUB_RR32 || o1.op == IR_AND_RR32 ||
                                     o1.op == IR_OR_RR32  || o1.op == IR_XOR_RR32 || o1.op == IR_IMUL_RR32) &&
                                    o1.r2 == rt) {
                                    o1.r2 = rs;
                                }
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4a3. Swap-forward `MOV_RR64 rt, rs; MOV_RR64 r2, rt` (`r2 != rt, rs`) -> `MOV_RR64 r2, rs; MOV_RR64 rt, rs`!
                        // Unlocks immediate 4a2 collapse for `*(s++)` / `*(d++)` (`mov rbx,rax; mov rax,r11; add $4,rax; mov rax,rbx`)!
                        if (o1.op == IR_MOV_RR64 && o1.r2 == rt && o1.r1 != rt && o1.r1 != rs &&
                            o1.r1 < 16u && o1.r1 != RSP && o1.r1 != RBP && !post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                            uint8_t r2_dst = o1.r1;
                            ops[i].r1  = r2_dst;
                            ops[i].r2  = rs;
                            ops[i1].r1 = rt;
                            ops[i1].r2 = rs;
                            chg_u = 1u;
                            continue;
                        }

                        // 4a4. LEA / LEA_SIB fusion & 2-op producer-to-different-dst shuttle collapse!
                        // `MOV_RR64 rt, rs; ADD_RI64 rt, imm` (flags dead) -> `LEA rt, [rs + imm]` (or `LEA_SIB` with trailing `SHL`, or `LEA dst, [rs + imm]`!)
                        if (o1.op == IR_ADD_RI64 && o1.r1 == rt && rs != RSP &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t d32 = (int32_t)(int64_t)o1.imm;
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == rt &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                ops[i1] = {IR_LEA, ops[i2].r1, rs, (uint8_t)(o1.flags & 0x30u), 0u, (uint64_t)(int64_t)d32};
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_SHL_I64 && ops[i2].r1 == rt &&
                                ops[i2].r2 >= 1u && ops[i2].r2 <= 3u && rs != RBP &&
                                post_ra_flags_dead_at(ops, n, (uint32_t)i2 + 1u)) {
                                int64_t sd = (int64_t)d32 << ops[i2].r2;
                                if (sd >= -2147483648LL && sd <= 2147483647LL) {
                                    ops[i1] = {IR_LEA_SIB, rt, 255u, (uint8_t)(o1.flags & 0x30u),
                                               ((uint32_t)ops[i2].r2 << 8) | (uint32_t)rs, (uint64_t)(int64_t)(int32_t)sd};
                                    ops[i].op  = IR_NOP;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                            ops[i1] = {IR_LEA, rt, rs, (uint8_t)(o1.flags & 0x30u), 0u, (uint64_t)(int64_t)d32};
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                        // `MOV_RR64 rt, rs; SHL_I64 rt, 1..3; ADD_RI32/64 rt, d2 [; MOVSXD_RR]` -> `LEA_SIB rt, [none + rs*(1<<sh) + d2]`!
                        if (o1.op == IR_SHL_I64 && o1.r1 == rt && o1.r2 >= 1u && o1.r2 <= 3u && rs != RSP && rs != RBP) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u && ops[i2].r1 == rt &&
                                (ops[i2].op == IR_ADD_RI64 || ops[i2].op == IR_ADD_RI32) &&
                                post_ra_flags_dead_at(ops, n, (uint32_t)i2 + 1u)) {
                                bool ok_shl_add = (ops[i2].op == IR_ADD_RI64);
                                if (!ok_shl_add) {
                                    int32_t i3 = post_ra_next_in_bb(ops, n, (uint32_t)i2);
                                    if (i3 >= 0 && ops[i3].op == IR_MOVSXD_RR && ops[i3].r2 == rt &&
                                        (ops[i3].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i3 + 1u))) {
                                        ok_shl_add = true;
                                    }
                                }
                                if (ok_shl_add) {
                                    int32_t d2 = (int32_t)(int64_t)ops[i2].imm;
                                    ops[i2] = {IR_LEA_SIB, rt, 255u, (uint8_t)(o1.flags & 0x30u),
                                               ((uint32_t)o1.r2 << 8) | (uint32_t)rs, (uint64_t)(int64_t)d2};
                                    ops[i].op  = IR_NOP;
                                    ops[i1].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // `MOV_RR64 rt, rs; ADD_RR64 rt, r2; MOV_RR64 dst, rt` (flags dead, rt dead) -> `LEA_SIB dst, rs, r2, 0, 0`!
                        if (o1.op == IR_ADD_RR64 && o1.r1 == rt && o1.r2 != rt &&
                            rs != RSP && o1.r2 < 16u && o1.r2 != RSP &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == rt &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                ops[i1] = {IR_LEA_SIB, ops[i2].r1, rs, (uint8_t)(o1.flags & 0x30u), (uint32_t)o1.r2, 0ULL};
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // `MOV_RR64 rt, rs; OP_INPLACE rt; MOV_RR64/32 dst, rt` (dst != rs, rt dead) -> `MOV_RR64 dst, rs; OP_INPLACE dst`!
                        if (o1.r1 == rt && (post_ra_is_inplace_gp64(o1.op) || post_ra_is_inplace_gp32(o1.op))) {
                            bool is32_in = post_ra_is_inplace_gp32(o1.op);
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR64 || (is32_in && ops[i2].op == IR_MOV_RR32)) &&
                                ops[i2].r2 == rt && ops[i2].r1 != rt && ops[i2].r1 != rs &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t dst = ops[i2].r1;
                                SelOpEff e1 = sel_op_effects(o1);
                                if (((e1.gu & (uint16_t)(1u << dst)) == 0u)) {
                                    ops[i].r1  = dst;
                                    o1.r1      = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // `MOV_RR64 dst, src; CMP(..., src)` (src dead after CMP) -> rewrite CMP to use `dst`!
                        // Frees `src` right after `MOV_RR64` so Rule 6 collapses producer directly into `dst`!
                        if (rs != RBP && rs != RSP &&
                            ((o1.op == IR_CMP_RI64 || o1.op == IR_CMP_RI32) && o1.r1 == rs ||
                             (o1.op == IR_CMP_RR64 || o1.op == IR_CMP_RR32) && (o1.r1 == rs || o1.r2 == rs)) &&
                            post_ra_gp_dead_at(ops, n, rs, (uint32_t)i1 + 1u)) {
                            if (o1.r1 == rs) o1.r1 = rt;
                            if ((o1.op == IR_CMP_RR64 || o1.op == IR_CMP_RR32) && o1.r2 == rs) o1.r2 = rt;
                            chg_u = 1u;
                            continue;
                        }

                        // 4b. BST Address-Select pair collapse
                        if (o1.op == IR_LEA && o1.r2 == rt && o1.r1 != rt && o1.r1 != rs) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && ops[i2].op == IR_LEA && ops[i2].r1 == rt && ops[i2].r2 == rt) {
                                o1.r2 = rs;
                                ops[i2].r2 = rs;
                                ops[i].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }

                        // 4c-4f. Generalized Multi-Op Shuttle Copy-Propagation for `MOV_RR64 rt, rs` (0..4 intervening indep ops!)
                        {
                            uint16_t rt_bit = (uint16_t)(1u << rt);
                            uint16_t rs_bit = (uint16_t)(1u << rs);
                            int32_t cur_k = (int32_t)i;
                            bool folded_m64 = false;
                            for (int step = 0; step < 5; step++) {
                                cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                                if (cur_k < 0) break;
                                IrOp& ok = ops[cur_k];
                                if ((ok.flags & 0x30u) != 0u) break;

                                // Round-trip `MOV_RR64 rt, rs; <indep>; MOV_RR64 rs, rt` -> kill `ok` (and `o0` if rt dead)!
                                if (ok.op == IR_MOV_RR64 && ok.r1 == rs && ok.r2 == rt) {
                                    ok.op = IR_NOP;
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) ops[i].op = IR_NOP;
                                    chg_u = 1u;
                                    folded_m64 = true;
                                    break;
                                }
                                uint8_t lw = 0u;
                                if (is_gp_load_op(ok.op, lw) && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOVSD_XM || ok.op == IR_MOVSS_XM) && ok.r2 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_LEA && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_LEA_SIB) {
                                    uint8_t idx_r = (uint8_t)(ok.aux & 0xFFu);
                                    bool b_hit = (ok.r2 == rt);
                                    bool i_hit = (idx_r == rt);
                                    if ((b_hit || i_hit) && (!i_hit || rs != RSP)) {
                                        if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                            if (b_hit) ok.r2 = rs;
                                            if (i_hit) ok.aux = (ok.aux & ~0xFFu) | (uint32_t)rs;
                                            ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                        }
                                        break;
                                    }
                                }
                                if ((ok.op == IR_MOV_RR64 || ok.op == IR_MOV_RR32 || ok.op == IR_MOVSXD_RR ||
                                     ok.op == IR_MOVZX_RR8 || ok.op == IR_MOVSX_RR8 ||
                                     ok.op == IR_MOVZX_RR16 || ok.op == IR_MOVSX_RR16 ||
                                     ok.op == IR_IMUL_RRI64 || ok.op == IR_IMUL_RRI32) && ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMOVCC64 || ok.op == IR_CMOVCC32) && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RI64 || ok.op == IR_CMP_RI32) && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RR64 || ok.op == IR_CMP_RR32 ||
                                     ok.op == IR_TEST_RR64 || ok.op == IR_TEST_RR32) &&
                                    (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_MR64 || ok.op == IR_MOV_MR32 ||
                                     ok.op == IR_MOV_MR16 || ok.op == IR_MOV_MR8) &&
                                    (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOVSD_MX || ok.op == IR_MOVSS_MX) && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if ((post_ra_is_comm_gp64(ok.op) || post_ra_is_comm_gp32(ok.op) ||
                                     ok.op == IR_SUB_RR64 || ok.op == IR_SUB_RR32) &&
                                    ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m64 = true;
                                    }
                                    break;
                                }
                                if (post_ra_is_ctrl_flow(ok.op)) break;
                                SelOpEff ek = sel_op_effects(ok);
                                if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                            }
                            if (folded_m64) continue;
                        }

                        // 4g. Post-increment/decrement load & store collapse (`*p++`, `*p++ = v`):
                        // `MOV_RR64 rt, rs; ADD/SUB_RI64 rs, imm (or LEA rs, [rs+imm]); LOAD/STORE [rt + d]`
                        // -> `LOAD/STORE [rs + d]; ADD/SUB_RI64 rs, imm` (preserves EFLAGS identically & kills MOV!)
                        if (rs != RBP && o1.r1 == rs &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 || (o1.op == IR_LEA && o1.r2 == rs))) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u) {
                                IrOp o2 = ops[i2];
                                uint8_t lw2 = 0u;
                                bool is_gp_ld = is_gp_load_op(o2.op, lw2);
                                bool is_fp_ld = (o2.op == IR_MOVSD_XM || o2.op == IR_MOVSS_XM);
                                if (((is_gp_ld && o2.r2 == rt && o2.r1 != rs &&
                                      (o2.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) ||
                                     (is_fp_ld && o2.r2 == rt &&
                                      post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)))) {
                                    IrOp new_ld = o2;
                                    new_ld.r2 = rs;
                                    new_ld.flags = (uint8_t)((o2.flags & 0x30u) | (ops[i].flags & 1u));
                                    IrOp new_inc = o1;
                                    new_inc.flags &= 0x30u;
                                    ops[i]  = new_ld;
                                    ops[i1] = new_inc;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                                bool is_gp_st = (o2.op == IR_MOV_MR64 || o2.op == IR_MOV_MR32 ||
                                                 o2.op == IR_MOV_MR16 || o2.op == IR_MOV_MR8);
                                bool is_fp_st = (o2.op == IR_MOVSD_MX || o2.op == IR_MOVSS_MX);
                                if (((is_gp_st && o2.r1 == rt && o2.r2 != rs && o2.r2 != rt) ||
                                     (is_fp_st && o2.r1 == rt)) &&
                                    post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                    IrOp new_st = o2;
                                    new_st.r1 = rs;
                                    new_st.flags = (uint8_t)((o2.flags & 0x30u) | (ops[i].flags & 1u));
                                    IrOp new_inc = o1;
                                    new_inc.flags &= 0x30u;
                                    ops[i]  = new_st;
                                    ops[i1] = new_inc;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                    }

                    // 5. Post-RA `MOV_RR32 rt, rs` folding into 32-bit consumers & 32-bit in-place shuttles!
                    if (op == IR_MOV_RR32 && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 < 0) continue;
                        IrOp& o1 = ops[i1];
                        if ((o1.flags & 0x30u) != 0u) continue;

                        // 5a. 32-bit in-place shuttle: `MOV_RR32 rt, rs; OP32 rt; MOV_RR32/64 rs, rt` (rt dead) -> `OP32 rs`!
                        if (rs != RBP && o1.r1 == rt && post_ra_is_inplace_gp32(o1.op)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                o1.r1 = rs;
                                if ((post_ra_is_comm_gp32(o1.op) || o1.op == IR_SUB_RR32) && o1.r2 == rt) o1.r2 = rs;
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // 5a2. 32->64->32 in-place RI shuttle (`MOV_RR32 rt, rs; ADD/SUB/AND/OR/XOR_RI64 rt, imm; MOV_RR32 rs, rt`) -> `OP_RI32 rs, imm`!
                        if (rs != RBP && o1.r1 == rt &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 || o1.op == IR_AND_RI64 ||
                             o1.op == IR_OR_RI64  || o1.op == IR_XOR_RI64) &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                ops[i2].op == IR_MOV_RR32 && ops[i2].r1 == rs && ops[i2].r2 == rt &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t op32 = (o1.op == IR_ADD_RI64) ? IR_ADD_RI32 :
                                               (o1.op == IR_SUB_RI64) ? IR_SUB_RI32 :
                                               (o1.op == IR_AND_RI64) ? IR_AND_RI32 :
                                               (o1.op == IR_OR_RI64)  ? IR_OR_RI32  : IR_XOR_RI32;
                                o1.op = op32;
                                o1.r1 = rs;
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        // 5a3. `MOV_RR32 rt, rs; OP32 rt; MOV_RR64/32 dst, rt` (dst != rs, rt dead) -> `MOV_RR32 dst, rs; OP32 dst`!
                        if (o1.r1 == rt && post_ra_is_inplace_gp32(o1.op)) {
                            int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r2 == rt && ops[i2].r1 != rt && ops[i2].r1 != rs &&
                                ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                uint8_t dst = ops[i2].r1;
                                SelOpEff e1 = sel_op_effects(o1);
                                if ((e1.gu & (uint16_t)(1u << dst)) == 0u) {
                                    ops[i].r1  = dst;
                                    o1.r1      = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        // 5b. `MOV_RR32 rt, rs; MOV_RR64 dst, rt` (rt dead) -> `MOV_RR32 dst, rs` (zero-ext preserved!)
                        if (o1.op == IR_MOV_RR64 && o1.r2 == rt &&
                            o1.r1 < 16u && o1.r1 != RSP && o1.r1 != RBP &&
                            (o1.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u))) {
                            o1.op = IR_MOV_RR32;
                            o1.r2 = rs;
                            ops[i].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                        // 5c-5d. Multi-Op Shuttle Copy-Propagation for `MOV_RR32 rt, rs` into 32-bit-only consumers (0..4 indep ops!)
                        {
                            uint16_t rt_bit = (uint16_t)(1u << rt);
                            uint16_t rs_bit = (uint16_t)(1u << rs);
                            int32_t cur_k = (int32_t)i;
                            bool folded_m32 = false;
                            for (int step = 0; step < 5; step++) {
                                cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                                if (cur_k < 0) break;
                                IrOp& ok = ops[cur_k];
                                if ((ok.flags & 0x30u) != 0u) break;

                                if (ok.op == IR_CMOVCC32 && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if (ok.op == IR_CMP_RI32 && ok.r1 == rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_CMP_RR32 || ok.op == IR_TEST_RR32) && (ok.r1 == rt || ok.r2 == rt)) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        if (ok.r1 == rt) ok.r1 = rs;
                                        if (ok.r2 == rt) ok.r2 = rs;
                                        ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((post_ra_is_comm_gp32(ok.op) || ok.op == IR_SUB_RR32) && ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_MR32 || ok.op == IR_MOV_MR16 || ok.op == IR_MOV_MR8) &&
                                    ok.r2 == rt && ok.r1 != rt) {
                                    if (post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if ((ok.op == IR_MOV_RR32 || ok.op == IR_MOVSXD_RR ||
                                     ok.op == IR_MOVZX_RR8 || ok.op == IR_MOVSX_RR8 ||
                                     ok.op == IR_MOVZX_RR16 || ok.op == IR_MOVSX_RR16 || ok.op == IR_IMUL_RRI32) &&
                                    ok.r2 == rt) {
                                    if (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r2 = rs; ops[i].op = IR_NOP; chg_u = 1u; folded_m32 = true;
                                    }
                                    break;
                                }
                                if (post_ra_is_ctrl_flow(ok.op)) break;
                                SelOpEff ek = sel_op_effects(ok);
                                if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                            }
                            if (folded_m32) continue;
                        }
                    }

                    // 5e. Post-RA `LEA rt, [rs + disp]` folding into subsequent `LEA_SIB` (incl. RBP!) or load/store `[rt + d2]` (up to 3 intervening ops!)
                    if (op == IR_LEA && o0.r1 < 16u && o0.r2 < 16u &&
                        o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r1 != o0.r2) {
                        uint8_t rt = o0.r1;
                        uint8_t rs = o0.r2;
                        uint16_t rt_bit = (uint16_t)(1u << rt);
                        uint16_t rs_bit = (uint16_t)(1u << rs);
                        int64_t d0 = (int64_t)(int32_t)o0.imm;
                        int32_t cur_k = (int32_t)i;
                        bool folded_lea = false;
                        for (int step = 0; step < 4; step++) {
                            cur_k = post_ra_next_in_bb(ops, n, (uint32_t)cur_k);
                            if (cur_k < 0) break;
                            IrOp& ok = ops[cur_k];
                            if ((ok.flags & 0x30u) != 0u) break;
                            if (ok.op == IR_LEA_SIB && ok.r2 == rt && (uint8_t)(ok.aux & 0xFFu) != rt) {
                                int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                    (ok.r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u))) {
                                    ok.r2 = rs;
                                    ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                    ops[i].op = IR_NOP;
                                    chg_u = 1u;
                                    folded_lea = true;
                                }
                                break;
                            }
                            if (rs != RBP) {
                                uint8_t kw = 0u; bool kxmm = false;
                                if (is_any_mem_store(ok.op, kw, kxmm) && ok.r1 == rt && (kxmm || ok.r2 != rt)) {
                                    int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                    if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                        post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u)) {
                                        ok.r1 = rs;
                                        ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                        ops[i].op = IR_NOP;
                                        chg_u = 1u;
                                        folded_lea = true;
                                    }
                                    break;
                                }
                                if (is_any_mem_load(ok.op, kw, kxmm) && ok.r2 == rt) {
                                    int64_t nd = d0 + (int64_t)(int32_t)ok.imm;
                                    if (nd >= -2147483648LL && nd <= 2147483647LL &&
                                        ((!kxmm && ok.r1 == rt) || post_ra_gp_dead_at(ops, n, rt, (uint32_t)cur_k + 1u))) {
                                        ok.r2 = rs;
                                        ok.imm = (uint64_t)(int64_t)(int32_t)nd;
                                        ops[i].op = IR_NOP;
                                        chg_u = 1u;
                                        folded_lea = true;
                                    }
                                    break;
                                }
                            }
                            if (post_ra_is_ctrl_flow(ok.op)) break;
                            SelOpEff ek = sel_op_effects(ok);
                            if (((ek.gu | ek.gd) & rt_bit) != 0u || (ek.gd & rs_bit) != 0u) break;
                        }
                        if (folded_lea) continue;
                    }

                    // 5g. Fold `IR_LEA_SIB r, [... + d1]; ADD_RI64 r, d2` (or `ADD_RI32 r, d2; MOVSXD_RR dst, r`) -> `IR_LEA_SIB r, [... + d1+d2]`!
                    if (op == IR_LEA_SIB && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        uint8_t rt = o0.r1;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r1 == rt &&
                            (ops[i1].op == IR_ADD_RI64 || ops[i1].op == IR_ADD_RI32) &&
                            post_ra_flags_dead_at(ops, n, (uint32_t)i1 + 1u)) {
                            int64_t nd = (int64_t)(int32_t)o0.imm + (int64_t)(int32_t)ops[i1].imm;
                            if (nd >= -2147483648LL && nd <= 2147483647LL) {
                                bool ok_fold = (ops[i1].op == IR_ADD_RI64);
                                if (!ok_fold) {
                                    int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                                    if (i2 >= 0 && ops[i2].op == IR_MOVSXD_RR && ops[i2].r2 == rt &&
                                        (ops[i2].r1 == rt || post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u))) {
                                        ok_fold = true;
                                    }
                                }
                                if (ok_fold) {
                                    ops[i].imm = (uint64_t)(int64_t)(int32_t)nd;
                                    ops[i1].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                    }

                    // 5f. Fold zero-idiom `XOR_RR32 rt, rt; MOV_RR32/64 dst, rt` (rt dead) -> `XOR_RR32 dst, dst`!
                    if (op == IR_XOR_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                        uint8_t rt = o0.r1;
                        int32_t i1 = post_ra_next_in_bb(ops, n, i);
                        if (i1 >= 0 && (ops[i1].op == IR_MOV_RR32 || ops[i1].op == IR_MOV_RR64) &&
                            ops[i1].r2 == rt && ops[i1].r1 != rt && ops[i1].r1 < 16u &&
                            ops[i1].r1 != RSP && ops[i1].r1 != RBP &&
                            (ops[i1].flags & 0x30u) == 0u &&
                            post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                            ops[i].r1 = ops[i1].r1;
                            ops[i].r2 = ops[i1].r1;
                            ops[i1].op = IR_NOP;
                            chg_u = 1u;
                            continue;
                        }
                    }

                    // 6. Post-RA Destination Folding (`PRODUCER rt; MOV_RR64/32 dst, rt`)
                    {
                        uint8_t lw = 0u;
                        bool is_dest_foldable64 =
                            is_gp_load_op(op, lw) ||
                            op == IR_MOV_RI64 || op == IR_MOV_RI32 ||
                            op == IR_LEA || op == IR_LEA_SIB || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32;
                        bool is_dest_foldable32 =
                            op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                            op == IR_MOV_RI32 || op == IR_IMUL_RRI32;
                        if (is_dest_foldable64 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                            uint8_t rt = o0.r1;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 && ops[i1].r2 == rt &&
                                (ops[i1].op == IR_MOV_RR64 || (is_dest_foldable32 && ops[i1].op == IR_MOV_RR32)) &&
                                ops[i1].r1 != rt && ops[i1].r1 < 16u &&
                                ops[i1].r1 != RSP && ops[i1].r1 != RBP &&
                                (ops[i1].flags & 0x30u) == 0u &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                                ops[i].r1 = ops[i1].r1;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                        if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                            o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                            uint8_t rt = o0.r1;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 && (ops[i1].flags & 0x30u) == 0u && ops[i1].r1 == rt &&
                                ((op == IR_IMUL_RRI64 && (ops[i1].op == IR_ADD_RI64 || ops[i1].op == IR_SUB_RI64)) ||
                                 (op == IR_IMUL_RRI32 && (ops[i1].op == IR_ADD_RI32 || ops[i1].op == IR_SUB_RI32)))) {
                                int32_t i2 = post_ra_next_in_bb(ops, n, (uint32_t)i1);
                                if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u && ops[i2].r2 == rt &&
                                    (ops[i2].op == IR_MOV_RR64 || (op == IR_IMUL_RRI32 && ops[i2].op == IR_MOV_RR32)) &&
                                    ops[i2].r1 != rt && ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                    post_ra_gp_dead_at(ops, n, rt, (uint32_t)i2 + 1u)) {
                                    uint8_t dst = ops[i2].r1;
                                    ops[i].r1  = dst;
                                    ops[i1].r1 = dst;
                                    ops[i2].op = IR_NOP;
                                    chg_u = 1u;
                                    continue;
                                }
                            }
                        }
                        if ((post_ra_is_comm_gp64(op) || post_ra_is_comm_gp32(op)) &&
                            o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                            o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP) {
                            bool is32_c = post_ra_is_comm_gp32(op);
                            uint8_t rt  = o0.r1;
                            uint8_t dst = o0.r2;
                            int32_t i1 = post_ra_next_in_bb(ops, n, i);
                            if (i1 >= 0 &&
                                (ops[i1].op == IR_MOV_RR64 || (is32_c && ops[i1].op == IR_MOV_RR32)) &&
                                ops[i1].r1 == dst && ops[i1].r2 == rt &&
                                (ops[i1].flags & 0x30u) == 0u &&
                                post_ra_gp_dead_at(ops, n, rt, (uint32_t)i1 + 1u)) {
                                ops[i].r1 = dst;
                                ops[i].r2 = rt;
                                ops[i1].op = IR_NOP;
                                chg_u = 1u;
                                continue;
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
        if (__shfl_sync(0xFFFFFFFFu, chg_u, 0) == 0u) break;
        any_chg = true;
    }
    return any_chg;
}

struct PostRaMemEnt {
    int32_t disp;
    uint8_t base_reg;
    uint8_t val_reg;
    uint8_t load_op;  // 0 = from store (4/8B), else exact GP load opcode
    uint8_t width;
    uint8_t valid;
};

struct PostRaCmpState {
    uint64_t imm;
    uint8_t  op;
    uint8_t  r1;
    uint8_t  r2;
    uint8_t  valid;
};

struct PostRaSibReg {
    int32_t disp;
    uint8_t base_reg; // 0..15 or 255
    uint8_t idx_reg;  // 0..15
    uint8_t sc;
    uint8_t valid;
};

struct PostRaSibMemEnt {
    int32_t disp;
    uint8_t base_reg;
    uint8_t idx_reg;
    uint8_t sc;
    uint8_t val_reg;
    uint8_t load_op; // 0 = from store (4/8B), else exact GP load opcode
    uint8_t width;
    uint8_t valid;
};

struct PostRaStateSnap {
    uint32_t       tgt;
    int8_t         copy_of[16];
    uint64_t       cval[16];
    uint16_t       cvalid_m;
    uint16_t       zext32_m;
    uint16_t       sext32_m;
    uint16_t       rbp_local_m;
    PostRaMemEnt   mem[8];
    PostRaCmpState cmp;
    uint8_t        valid;
};

// Post-RA Local + Single-Predecessor Heap/SIB Load CSE, Store-to-Load Forwarding,
// Redundant Constant-Load & Redundant CMP Elimination!
// Runs AFTER register allocation when hot pointers (`s`, `cur`, `target`, `cctx`) live in dedicated registers!
__device__ __noinline__ bool post_ra_load_cse_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm,
    bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt, bool allow_strict_alias, bool has_any_rbp_lea, bool has_comp_goto)
{
    if (has_comp_goto || n < 6u || n > 16384u) return false;
    const bool use_snap = (n <= MAX_POST_RA_COMPACT);

    // 32-lane parallel incoming jump count into sm.idx_map[0..n) when n <= 4096
    if (use_snap) {
        for (uint32_t i = lane; i < n; i += 32u) sm.idx_map[i] = 0u;
        __syncwarp();
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t t = (uint32_t)ops[i].imm;
                if (t < n) {
                    uint32_t* wptr = (uint32_t*)((uintptr_t)&sm.idx_map[t] & ~3ULL);
                    uint32_t shift = (uint32_t)(((uintptr_t)&sm.idx_map[t] & 2u) * 8u);
                    atomicAdd(wptr, 1u << shift);
                }
            }
        }
        __syncwarp();
    }

    uint32_t chg_u = 0u;
    if (lane == 0u) {
        int8_t copy_of[16];
        uint64_t reg_cval[16];
        uint16_t reg_cvalid_m = 0u;
        uint16_t reg_zext32_m = 0u;
        uint16_t reg_sext32_m = 0u;
        uint16_t reg_rbp_local_m = 0u;
        PostRaSibReg reg_sib[16];
        PostRaSibMemEnt sib_mem[8];
        PostRaMemEnt mem[8];
        PostRaCmpState last_cmp{};
        PostRaStateSnap snaps[4];
        uint8_t mem_rr = 0u;
        uint8_t sib_rr = 0u;
        uint8_t snap_rr = 0u;
        for (int s = 0; s < 4; s++) snaps[s].valid = 0u;

        auto reset_state = [&]() {
            for (int r = 0; r < 16; r++) { copy_of[r] = -1; reg_cval[r] = 0ULL; reg_sib[r].valid = 0u; }
            reg_cvalid_m = 0u; reg_zext32_m = 0u; reg_sext32_m = 0u; reg_rbp_local_m = 0u;
            for (int k = 0; k < 8; k++) { mem[k].valid = 0u; sib_mem[k].valid = 0u; }
            last_cmp.valid = 0u;
        };
        auto clear_mem = [&]() {
            for (int k = 0; k < 8; k++) { mem[k].valid = 0u; sib_mem[k].valid = 0u; }
        };
        auto canon = [&](uint8_t r) -> uint8_t {
            if (r < 16u && copy_of[r] >= 0) return (uint8_t)copy_of[r];
            return r;
        };
        auto clobber_reg = [&](uint8_t r) {
            if (r >= 16u) return;
            uint16_t rbit = (uint16_t)(1u << r);
            reg_cvalid_m &= (uint16_t)~rbit;
            reg_zext32_m &= (uint16_t)~rbit;
            reg_sext32_m &= (uint16_t)~rbit;
            reg_rbp_local_m &= (uint16_t)~rbit;
            reg_sib[r].valid = 0u;
            copy_of[r] = -1;
            int8_t new_root = -1;
            for (int k = 0; k < 16; k++) {
                if (copy_of[k] == (int8_t)r) {
                    if (new_root < 0) {
                        new_root = (int8_t)k;
                        copy_of[k] = -1;
                    } else {
                        copy_of[k] = new_root;
                    }
                }
            }
            for (int k = 0; k < 16; k++) {
                if (!reg_sib[k].valid) continue;
                if (reg_sib[k].base_reg == r) {
                    if (new_root >= 0) reg_sib[k].base_reg = (uint8_t)new_root;
                    else { reg_sib[k].valid = 0u; continue; }
                }
                if (reg_sib[k].idx_reg == r) {
                    if (new_root >= 0) reg_sib[k].idx_reg = (uint8_t)new_root;
                    else reg_sib[k].valid = 0u;
                }
            }
            for (int m = 0; m < 8; m++) {
                if (mem[m].valid) {
                    if (mem[m].base_reg == r) {
                        if (new_root >= 0) mem[m].base_reg = (uint8_t)new_root;
                        else { mem[m].valid = 0u; }
                    }
                    if (mem[m].valid && mem[m].val_reg == r) {
                        if (new_root >= 0) mem[m].val_reg = (uint8_t)new_root;
                        else mem[m].valid = 0u;
                    }
                }
                if (sib_mem[m].valid) {
                    if (sib_mem[m].base_reg == r) {
                        if (new_root >= 0) sib_mem[m].base_reg = (uint8_t)new_root;
                        else { sib_mem[m].valid = 0u; continue; }
                    }
                    if (sib_mem[m].idx_reg == r) {
                        if (new_root >= 0) sib_mem[m].idx_reg = (uint8_t)new_root;
                        else { sib_mem[m].valid = 0u; continue; }
                    }
                    if (sib_mem[m].val_reg == r) {
                        if (new_root >= 0) sib_mem[m].val_reg = (uint8_t)new_root;
                        else sib_mem[m].valid = 0u;
                    }
                }
            }
            if (last_cmp.valid) {
                if (last_cmp.r1 == r) {
                    if (new_root >= 0) last_cmp.r1 = (uint8_t)new_root;
                    else last_cmp.valid = 0u;
                }
                if (last_cmp.valid && (last_cmp.op == IR_CMP_RR64 || last_cmp.op == IR_CMP_RR32) && last_cmp.r2 == r) {
                    if (new_root >= 0) last_cmp.r2 = (uint8_t)new_root;
                    else last_cmp.valid = 0u;
                }
            }
        };
        auto mem_insert = [&](uint8_t base_r, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
            if (base_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
            int empty_i = -1;
            for (int m = 0; m < 8; m++) {
                if (mem[m].valid) {
                    if (mem[m].base_reg == base_r && mem[m].disp == disp && mem[m].width == w) {
                        mem[m].val_reg = val_r;
                        mem[m].load_op = load_op;
                        return;
                    }
                } else if (empty_i < 0) {
                    empty_i = m;
                }
            }
            int slot = (empty_i >= 0) ? empty_i : (int)(mem_rr++ & 7u);
            mem[slot] = {disp, base_r, val_r, load_op, w, 1u};
        };
        auto sib_mem_insert = [&](uint8_t base_r, uint8_t idx_r, uint8_t sc, int32_t disp, uint8_t val_r, uint8_t load_op, uint8_t w) {
            if ((base_r >= 16u && base_r != 255u) || idx_r >= 16u || val_r >= 16u || base_r == RSP || val_r == RSP) return;
            int empty_i = -1;
            for (int m = 0; m < 8; m++) {
                if (sib_mem[m].valid) {
                    if (sib_mem[m].base_reg == base_r && sib_mem[m].idx_reg == idx_r &&
                        sib_mem[m].sc == sc && sib_mem[m].disp == disp && sib_mem[m].width == w) {
                        sib_mem[m].val_reg = val_r;
                        sib_mem[m].load_op = load_op;
                        return;
                    }
                } else if (empty_i < 0) {
                    empty_i = m;
                }
            }
            int slot = (empty_i >= 0) ? empty_i : (int)(sib_rr++ & 7u);
            sib_mem[slot] = {disp, base_r, idx_r, sc, val_r, load_op, w, 1u};
        };
        auto is_sole_pred_target = [&](uint32_t tgt) -> bool {
            if (!use_snap || tgt >= n || sm.idx_map[tgt] != 1u) return false;
            for (int32_t k = (int32_t)tgt - 1; k >= 3; k--) {
                uint8_t kop = ops[k].op;
                if (kop == IR_NOP) continue;
                return (kop == IR_JMP || kop == IR_RET || kop == IR_UD2);
            }
            return false;
        };
        auto save_snap = [&](uint32_t tgt) {
            int slot = -1;
            for (int s = 0; s < 4; s++) {
                if (!snaps[s].valid || snaps[s].tgt == tgt) { slot = s; break; }
            }
            if (slot < 0) slot = (int)(snap_rr++ & 3u);
            snaps[slot].tgt = tgt;
            for (int r = 0; r < 16; r++) { snaps[slot].copy_of[r] = copy_of[r]; snaps[slot].cval[r] = reg_cval[r]; }
            snaps[slot].cvalid_m = reg_cvalid_m;
            snaps[slot].zext32_m = reg_zext32_m;
            snaps[slot].sext32_m = reg_sext32_m;
            snaps[slot].rbp_local_m = reg_rbp_local_m;
            for (int m = 0; m < 8; m++)  snaps[slot].mem[m] = mem[m];
            snaps[slot].cmp = last_cmp;
            snaps[slot].valid = 1u;
        };

        reset_state();
        bool prev_uncond = false;
        for (uint32_t i = 3u; i < n; i++) {
            IrOp& o = ops[i];
            if ((o.flags & 1u) != 0u) {
                bool restored = false;
                if (use_snap && prev_uncond && sm.idx_map[i] == 1u) {
                    for (int s = 0; s < 4; s++) {
                        if (snaps[s].valid && snaps[s].tgt == i) {
                            for (int r = 0; r < 16; r++) { copy_of[r] = snaps[s].copy_of[r]; reg_cval[r] = snaps[s].cval[r]; reg_sib[r].valid = 0u; }
                            reg_cvalid_m = snaps[s].cvalid_m;
                            reg_zext32_m = snaps[s].zext32_m;
                            reg_sext32_m = snaps[s].sext32_m;
                            reg_rbp_local_m = snaps[s].rbp_local_m;
                            for (int m = 0; m < 8; m++) { mem[m] = snaps[s].mem[m]; sib_mem[m].valid = 0u; }
                            last_cmp = snaps[s].cmp;
                            snaps[s].valid = 0u;
                            restored = true;
                            break;
                        }
                    }
                }
                if (!restored) reset_state();
                prev_uncond = false;
            }
            uint8_t op = o.op;
            if (op == IR_NOP) continue;

            if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                if (op == IR_JMP) {
                    uint32_t tgt = (uint32_t)o.imm;
                    if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                }
                reset_state();
                prev_uncond = true;
                continue;
            }
            if (op == IR_JCC) {
                uint32_t tgt = (uint32_t)o.imm;
                if (tgt > i && is_sole_pred_target(tgt)) save_snap(tgt);
                prev_uncond = false;
                continue;
            }
            prev_uncond = false;

            if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM ||
                op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR ||
                op == IR_REP_MOVSB || op == IR_REP_STOSB || op == IR_LEA_TLS) {
                reset_state();
                continue;
            }
            if ((o.flags & 0x30u) != 0u) {
                clear_mem();
                last_cmp.valid = 0u;
                SelOpEff ef = sel_op_effects(o);
                uint16_t gd = ef.gd;
                while (gd) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); clobber_reg((uint8_t)r); }
                continue;
            }

            // Multi-use canonical copy substitution for read-only GP source operands:
            // Substitutes `canon(r)` when `copy_of[r] >= 0` (so multi-use shuttle `MOV_RR64` dies in follow-up peephole!)
            {
                auto subst_ro = [&](uint8_t& reg, bool allow_rsp_no) {
                    if (reg < 16u && copy_of[reg] >= 0) {
                        uint8_t c = canon(reg);
                        if (c < 16u && c != reg && (!allow_rsp_no || c != RSP)) {
                            reg = c;
                            chg_u = 1u;
                        }
                    }
                };
                uint8_t mw_s = 0u; bool mx_s = false;
                if (op == IR_LEA && o.r2 < 16u && o.r2 != RBP) {
                    subst_ro(o.r2, true);
                } else if (op == IR_LEA_SIB) {
                    if (o.r2 < 16u && o.r2 != RBP) subst_ro(o.r2, true);
                    uint8_t ir_s = (uint8_t)(o.aux & 0xFFu);
                    if (ir_s < 16u && copy_of[ir_s] >= 0) {
                        uint8_t c = canon(ir_s);
                        if (c < 16u && c != RSP && c != ir_s) {
                            o.aux = (o.aux & ~0xFFu) | (uint32_t)c;
                            chg_u = 1u;
                        }
                    }
                } else if (is_any_mem_load(op, mw_s, mx_s) && o.r2 < 16u && o.r2 != RBP && o.r2 != RSP) {
                    subst_ro(o.r2, true);
                } else if (is_any_mem_store(op, mw_s, mx_s)) {
                    if (o.r1 < 16u && o.r1 != RBP && o.r1 != RSP) subst_ro(o.r1, true);
                    if (!mx_s && o.r2 < 16u) subst_ro(o.r2, true);
                } else if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_TEST_RR64 || op == IR_TEST_RR32) {
                    subst_ro(o.r1, true);
                    subst_ro(o.r2, true);
                } else if (op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                    subst_ro(o.r1, true);
                } else if (op == IR_ADD_RR64 || op == IR_SUB_RR64 || op == IR_AND_RR64 || op == IR_OR_RR64 ||
                           op == IR_XOR_RR64 || op == IR_IMUL_RR64 ||
                           op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_AND_RR32 || op == IR_OR_RR32 ||
                           op == IR_XOR_RR32 || op == IR_IMUL_RR32 ||
                           op == IR_CMOVCC64 || op == IR_CMOVCC32 ||
                           op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 ||
                           op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 || op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16) {
                    subst_ro(o.r2, true);
                }
            }

            // Redundant constant-load elimination (kills repeated `mov $0x80078071, %edx` in unrolled adler32 / divmod!)
            if ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint64_t cv = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                uint16_t rbit = (uint16_t)(1u << o.r1);
                if ((reg_cvalid_m & rbit) != 0u && reg_cval[o.r1] == cv &&
                    (cv != 0ULL || post_ra_flags_dead_at(ops, n, i + 1u))) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                if (cv == 0ULL) last_cmp.valid = 0u;
                clobber_reg(o.r1);
                reg_cvalid_m |= rbit;
                reg_cval[o.r1] = cv;
                if ((cv >> 32) == 0ULL) reg_zext32_m |= rbit;
                if ((int64_t)(int32_t)(uint32_t)cv == (int64_t)cv) reg_sext32_m |= rbit;
                continue;
            }

            if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint8_t src_root = canon(o.r2);
                if (canon(o.r1) == src_root) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = reg_cval[o.r2];
                bool sz = (reg_zext32_m & sbit) != 0u;
                bool ss = (reg_sext32_m & sbit) != 0u;
                bool srl = (reg_rbp_local_m & sbit) != 0u;
                PostRaSibReg ssib = reg_sib[o.r2];
                clobber_reg(o.r1);
                src_root = canon(o.r2);
                if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                if (sz)  reg_zext32_m |= dbit;
                if (ss)  reg_sext32_m |= dbit;
                if (srl) reg_rbp_local_m |= dbit;
                if (ssib.valid && ssib.base_reg != o.r1 && ssib.idx_reg != o.r1) reg_sib[o.r1] = ssib;
                continue;
            }

            if (op == IR_MOV_RR32 && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                if ((reg_zext32_m & sbit) != 0u) {
                    uint8_t src_root = canon(o.r2);
                    if (canon(o.r1) == src_root) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    // Source is already zext32 -> downgrade MOV_RR32 to MOV_RR64 so peephole folds it into 64-bit ops!
                    o.op = IR_MOV_RR64;
                    bool scv = (reg_cvalid_m & sbit) != 0u;
                    uint64_t scval = reg_cval[o.r2];
                    bool ss = (reg_sext32_m & sbit) != 0u;
                    clobber_reg(o.r1);
                    src_root = canon(o.r2);
                    if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                    if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                    reg_zext32_m |= dbit;
                    if (ss) reg_sext32_m |= dbit;
                    chg_u = 1u;
                    continue;
                }
                bool scv = (reg_cvalid_m & sbit) != 0u;
                uint64_t scval = (uint64_t)(uint32_t)reg_cval[o.r2];
                clobber_reg(o.r1);
                reg_zext32_m |= dbit;
                if (scv) {
                    reg_cvalid_m |= dbit;
                    reg_cval[o.r1] = scval;
                    if ((scval & 0x80000000ULL) == 0ULL) reg_sext32_m |= dbit;
                }
                continue;
            }

            if (op == IR_MOVSXD_RR && o.r1 < 16u && o.r2 < 16u &&
                o.r1 != RSP && o.r1 != RBP && o.r2 != RSP) {
                uint16_t sbit = (uint16_t)(1u << o.r2);
                uint16_t dbit = (uint16_t)(1u << o.r1);
                if ((reg_sext32_m & sbit) != 0u) {
                    uint8_t src_root = canon(o.r2);
                    if (canon(o.r1) == src_root) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    o.op = IR_MOV_RR64;
                    bool scv = (reg_cvalid_m & sbit) != 0u;
                    uint64_t scval = reg_cval[o.r2];
                    bool sz = (reg_zext32_m & sbit) != 0u;
                    clobber_reg(o.r1);
                    src_root = canon(o.r2);
                    if (src_root != o.r1) copy_of[o.r1] = (int8_t)src_root;
                    if (scv) { reg_cvalid_m |= dbit; reg_cval[o.r1] = scval; }
                    if (sz)  reg_zext32_m |= dbit;
                    reg_sext32_m |= dbit;
                    chg_u = 1u;
                    continue;
                }
                clobber_reg(o.r1);
                reg_sext32_m |= dbit;
                continue;
            }

            if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                bool is_rl = (o.r2 == RBP) || (o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u);
                clobber_reg(o.r1);
                if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
                continue;
            }

            if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t br = (o.r2 < 16u) ? canon(o.r2) : o.r2;
                uint8_t ir = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc = (uint8_t)((o.aux >> 8) & 0xFFu);
                if (ir < 16u) ir = canon(ir);
                int32_t d = (int32_t)(int64_t)o.imm;
                bool is_rl = (br == RBP) || (br < 16u && (reg_rbp_local_m & (uint16_t)(1u << br)) != 0u);
                // Find alternate live alias if clobbering br or ir in-place
                uint8_t rec_br = br, rec_ir = ir;
                if (o.r1 == br) {
                    rec_br = 254u;
                    for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)br) { rec_br = (uint8_t)k; break; }
                }
                if (o.r1 == ir) {
                    rec_ir = 254u;
                    for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)ir) { rec_ir = (uint8_t)k; break; }
                }
                clobber_reg(o.r1);
                if (is_rl) reg_rbp_local_m |= (uint16_t)(1u << o.r1);
                if ((rec_br < 16u || rec_br == 255u) && rec_ir < 16u && rec_br != o.r1 && rec_ir != o.r1) {
                    reg_sib[o.r1] = {d, (uint8_t)((rec_br < 16u) ? canon(rec_br) : 255u), canon(rec_ir), sc, 1u};
                }
                continue;
            }

            // GP Memory Load CSE / Store-to-Load Forwarding (including SIB-addressed loads like `w[i-15]` in SHA-256!)
            uint8_t lw = 0u;
            bool load_opt_ok = allow_non_rbp_mem_opt ||
                (allow_rbp_local_opt && o.r2 < 16u && (reg_rbp_local_m & (uint16_t)(1u << o.r2)) != 0u);
            if (load_opt_ok && is_gp_load_op(op, lw) && o.r2 != RBP && o.r2 != RSP &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t cb = canon(o.r2);
                int32_t d  = (int32_t)(int64_t)o.imm;
                PostRaSibReg psib = (o.r2 < 16u) ? reg_sib[o.r2] : PostRaSibReg{0, 0, 0, 0, 0u};
                int hit_m = -1;
                for (int m = 0; m < 8; m++) {
                    if (!mem[m].valid || mem[m].base_reg != cb || mem[m].disp != d || mem[m].width != lw) continue;
                    if (mem[m].load_op == op ||
                        (mem[m].load_op == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                        hit_m = m;
                        break;
                    }
                }
                int hit_sib = -1;
                if (hit_m < 0 && psib.valid) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        int32_t sd = (int32_t)tot_d;
                        uint8_t sb = (psib.base_reg < 16u) ? canon(psib.base_reg) : psib.base_reg;
                        uint8_t si = canon(psib.idx_reg);
                        for (int m = 0; m < 8; m++) {
                            if (!sib_mem[m].valid || sib_mem[m].base_reg != sb || sib_mem[m].idx_reg != si ||
                                sib_mem[m].sc != psib.sc || sib_mem[m].disp != sd || sib_mem[m].width != lw) continue;
                            if (sib_mem[m].load_op == op ||
                                (sib_mem[m].load_op == 0u && (op == IR_MOV_RM64 || op == IR_MOV_RM32))) {
                                hit_sib = m;
                                break;
                            }
                        }
                    }
                }
                if (hit_m >= 0 || hit_sib >= 0) {
                    uint8_t vr = (hit_m >= 0) ? canon(mem[hit_m].val_reg) : canon(sib_mem[hit_sib].val_reg);
                    uint8_t src_lop = (hit_m >= 0) ? mem[hit_m].load_op : sib_mem[hit_sib].load_op;
                    bool need_zext32 = (src_lop == 0u && op == IR_MOV_RM32);
                    if (!need_zext32 && canon(o.r1) == vr) {
                        o.op = IR_NOP;
                        chg_u = 1u;
                        continue;
                    }
                    o.op  = need_zext32 ? IR_MOV_RR32 : IR_MOV_RR64;
                    o.r2  = vr;
                    o.aux = 0u;
                    o.imm = 0ULL;
                    clobber_reg(o.r1);
                    if (!need_zext32) {
                        uint8_t vr2 = canon(vr);
                        if (vr2 != o.r1) copy_of[o.r1] = (int8_t)vr2;
                    }
                    if (is_zext32_producer({op, o.r1, 0, 0, 0, 0})) reg_zext32_m |= (uint16_t)(1u << o.r1);
                    if (is_nonneg_zext32_producer({op, o.r1, 0, 0, 0, 0}) || op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                        reg_sext32_m |= (uint16_t)(1u << o.r1);
                    }
                    chg_u = 1u;
                    continue;
                }
                // Miss: record loaded value in mem[] and sib_mem[]!
                uint8_t rec_base = cb;
                if (o.r1 == cb) {
                    rec_base = 255u;
                    for (int k = 0; k < 16; k++) {
                        if (k != (int)o.r1 && copy_of[k] == (int8_t)cb) { rec_base = (uint8_t)k; break; }
                    }
                }
                uint8_t rec_sb = psib.base_reg, rec_si = psib.idx_reg;
                if (psib.valid) {
                    if (o.r1 == rec_sb) {
                        rec_sb = 254u;
                        for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)psib.base_reg) { rec_sb = (uint8_t)k; break; }
                    }
                    if (o.r1 == rec_si) {
                        rec_si = 254u;
                        for (int k = 0; k < 16; k++) if (k != (int)o.r1 && copy_of[k] == (int8_t)psib.idx_reg) { rec_si = (uint8_t)k; break; }
                    }
                }
                clobber_reg(o.r1);
                if (is_zext32_producer(o)) reg_zext32_m |= (uint16_t)(1u << o.r1);
                if (is_nonneg_zext32_producer(o) || op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16) {
                    reg_sext32_m |= (uint16_t)(1u << o.r1);
                }
                if (rec_base < 16u && rec_base != o.r1) {
                    mem_insert(canon(rec_base), d, o.r1, op, lw);
                }
                if (psib.valid && (rec_sb < 16u || rec_sb == 255u) && rec_si < 16u && rec_sb != o.r1 && rec_si != o.r1) {
                    int64_t tot_d = (int64_t)psib.disp + (int64_t)d;
                    if (tot_d >= -2147483648LL && tot_d <= 2147483647LL) {
                        sib_mem_insert((rec_sb < 16u) ? canon(rec_sb) : 255u, canon(rec_si), psib.sc, (int32_t)tot_d, o.r1, op, lw);
                    }
                }
                continue;
            }

            // Memory Store: alias-aware invalidation + store-to-load recording (mem[] and sib_mem[]!)
            uint8_t sw = 0u; bool sx = false;
            if (is_any_mem_store(op, sw, sx)) {
                if (o.r1 == RBP) {
                    if (has_any_rbp_lea) clear_mem();
                } else if (o.r1 == RSP || o.r1 >= 16u) {
                    clear_mem();
                } else {
                    uint8_t cb = canon(o.r1);
                    int64_t st_lo = (int64_t)(int32_t)o.imm;
                    int64_t st_hi = st_lo + (int64_t)sw;
                    for (int m = 0; m < 8; m++) {
                        if (!mem[m].valid) continue;
                        if (mem[m].base_reg == cb) {
                            int64_t e_lo = (int64_t)mem[m].disp;
                            int64_t e_hi = e_lo + (int64_t)mem[m].width;
                            if (e_hi <= st_lo || st_hi <= e_lo) continue;
                            mem[m].valid = 0u;
                        } else {
                            bool no_alias = allow_strict_alias &&
                                ((sw == 2u && (mem[m].width == 4u || mem[m].width == 8u)) ||
                                 ((sw == 4u || sw == 8u) && mem[m].width == 2u));
                            if (!no_alias) mem[m].valid = 0u;
                        }
                    }
                    PostRaSibReg st_sib = reg_sib[o.r1];
                    if (st_sib.valid) {
                        uint8_t sb = (st_sib.base_reg < 16u) ? canon(st_sib.base_reg) : st_sib.base_reg;
                        uint8_t si = canon(st_sib.idx_reg);
                        int64_t s_lo = (int64_t)st_sib.disp + st_lo;
                        int64_t s_hi = s_lo + (int64_t)sw;
                        for (int m = 0; m < 8; m++) {
                            if (!sib_mem[m].valid) continue;
                            if (sib_mem[m].base_reg == sb && sib_mem[m].idx_reg == si && sib_mem[m].sc == st_sib.sc) {
                                int64_t e_lo = (int64_t)sib_mem[m].disp;
                                int64_t e_hi = e_lo + (int64_t)sib_mem[m].width;
                                if (e_hi <= s_lo || s_hi <= e_lo) continue;
                                sib_mem[m].valid = 0u;
                            } else {
                                sib_mem[m].valid = 0u;
                            }
                        }
                        if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP &&
                            s_lo >= -2147483648LL && s_lo <= 2147483647LL) {
                            sib_mem_insert(sb, si, st_sib.sc, (int32_t)s_lo, canon(o.r2), 0u, sw);
                        }
                    } else {
                        for (int m = 0; m < 8; m++) sib_mem[m].valid = 0u;
                    }
                    if (!sx && (sw == 8u || sw == 4u) && o.r2 < 16u && o.r2 != RSP) {
                        mem_insert(cb, (int32_t)st_lo, canon(o.r2), 0u, sw);
                    }
                }
                continue;
            }

            // Redundant CMP elimination (e.g. BST `if (k == cur->key) ...; cur = (k < cur->key) ? ...`)
            if (op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                uint8_t c1 = canon(o.r1);
                uint8_t c2 = (op == IR_CMP_RR64 || op == IR_CMP_RR32) ? canon(o.r2) : 0u;
                if (last_cmp.valid && last_cmp.op == op &&
                    last_cmp.r1 == c1 && last_cmp.r2 == c2 && last_cmp.imm == o.imm) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                    continue;
                }
                last_cmp = {o.imm, op, c1, c2, 1u};
                continue;
            }

            // Generic instruction: update flags, clobber defined GP regs, and propagate zext32/sext32/zero-idiom!
            SelOpEff ef = sel_op_effects(o);
            if ((ef.fl & 1u) != 0u) last_cmp.valid = 0u;
            uint16_t gd = ef.gd;
            while (gd) {
                int r = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                clobber_reg((uint8_t)r);
            }
            if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint16_t rbit = (uint16_t)(1u << o.r1);
                reg_cvalid_m |= rbit;
                reg_cval[o.r1] = 0ULL;
                reg_zext32_m |= rbit;
                reg_sext32_m |= rbit;
            } else if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && ef.gd == (uint16_t)(1u << o.r1)) {
                uint16_t rbit = (uint16_t)(1u << o.r1);
                if (is_zext32_producer(o)) reg_zext32_m |= rbit;
                if (is_nonneg_zext32_producer(o) || op == IR_MOVSXD_RM ||
                    op == IR_MOVSX_RR8 || op == IR_MOVSX_RM8 || op == IR_MOVSX_RR16 || op == IR_MOVSX_RM16) {
                    reg_sext32_m |= rbit;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

// Post-RA Dead Unread `[RBP - disp]` Store Elimination:
// Kills stack-frame stores left over by inlining/unrolling/SROA (e.g. `rotr32` arg slots in `sha256_blocks`)
// whose `[d, d+w)` interval does not overlap any `IR_LEA [RBP]` object span or any `[RBP - disp]` load/atomic.
__device__ __noinline__ bool post_ra_dse_rbp_stores_warp(
    IrOp* ops, uint32_t n, uint32_t lane, bool has_comp_goto)
{
    if (has_comp_goto || n < 6u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        int32_t lea_lo[16], lea_hi[16];
        uint32_t n_lea = 0u;
        int32_t rd_lo[64], rd_hi[64];
        uint32_t n_rd = 0u;
        bool safe = true;

        for (uint32_t i = 3u; i < n; i++) {
            const IrOp& o = ops[i];
            uint8_t op = o.op;
            if (op == IR_NOP) continue;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                op == IR_REP_MOVSB || op == IR_REP_STOSB ||
                (op == IR_MOV_RR64 && o.r2 == RBP) ||
                (op == IR_LEA_SIB && (o.r2 == RBP || (uint8_t)(o.aux & 0xFFu) == RBP))) {
                safe = false; break;
            }
            if (op == IR_LEA && o.r2 == RBP) {
                if (o.aux == 0u || o.aux > 0x1000000u) { safe = false; break; }
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t h = (int32_t)((int64_t)d + (int64_t)o.aux);
                bool dup = false;
                for (uint32_t k = 0u; k < n_lea; k++) {
                    if (lea_lo[k] == d && lea_hi[k] == h) { dup = true; break; }
                }
                if (!dup) {
                    if (n_lea >= 16u) { safe = false; break; }
                    lea_lo[n_lea] = d; lea_hi[n_lea] = h; n_lea++;
                }
                continue;
            }
            if ((op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR || op == IR_XCHG_MR) && o.r1 == RBP) {
                safe = false; break;
            }
            uint8_t lw = 0u; bool lxmm = false;
            if (is_any_mem_load(op, lw, lxmm) && o.r2 == RBP) {
                int32_t d = (int32_t)(int64_t)o.imm;
                int32_t h = d + (int32_t)lw;
                if (d < 0) {
                    bool dup = false;
                    for (uint32_t k = 0u; k < n_rd; k++) {
                        if (rd_lo[k] <= d && rd_hi[k] >= h) { dup = true; break; }
                    }
                    if (!dup) {
                        if (n_rd >= 64u) { safe = false; break; }
                        rd_lo[n_rd] = d; rd_hi[n_rd] = h; n_rd++;
                    }
                }
            }
        }

        if (safe) {
            for (uint32_t i = 3u; i < n; i++) {
                IrOp& o = ops[i];
                uint8_t sw = 0u; bool sx = false;
                if ((o.flags & 0x30u) != 0u || !is_any_mem_store(o.op, sw, sx) || o.r1 != RBP) continue;
                int32_t d = (int32_t)(int64_t)o.imm;
                if (d >= 0) continue;
                int32_t h = d + (int32_t)sw;
                bool used = false;
                for (uint32_t k = 0u; k < n_lea; k++) {
                    if (d < lea_hi[k] && h > lea_lo[k]) { used = true; break; }
                }
                if (!used) {
                    for (uint32_t k = 0u; k < n_rd; k++) {
                        if (d < rd_hi[k] && h > rd_lo[k]) { used = true; break; }
                    }
                }
                if (!used) {
                    o.op = IR_NOP;
                    chg_u = 1u;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

// Post-RA Repeated SIB-Load Scratch-Reg Hoist:
// Catches `LEA_SIB rAddr, [base+idx*sc+disp]; MOV_RM32/64 rAddr, [rAddr]; OP_UNARY rAddr; MOV_RR64 rDst, rAddr`
// followed by 1+ identical `LEA_SIB + MOV_RM32/64` in the same BB (e.g. `w[i-15]`/`w[i-2]` loaded 3x in SHA-256!).
// Loads once into a dead caller-saved scratch reg `r_free`, moves+rotates directly in `rDst`, and replaces
// subsequent redundant `(LEA_SIB, MOV_RM)` pairs with `MOV_RR64 orig_dst, r_free` + `IR_NOP` (ZERO IR growth!).
__device__ __noinline__ bool post_ra_hoist_repeated_sib_loads_warp(
    IrOp* ops, uint32_t n, uint32_t lane, bool allow_non_rbp_mem_opt, bool allow_rbp_local_opt, bool has_comp_goto)
{
    if ((!allow_non_rbp_mem_opt && !allow_rbp_local_opt) || has_comp_goto || n < 10u || n > MAX_POST_RA_COMPACT) return false;
    uint32_t chg_u = 0u;
    if (lane == 0u) {
        auto is_unary_imm_inplace = [](uint8_t op, bool is32) -> bool {
            if (is32) {
                return op == IR_ROR_I32 || op == IR_ROL_I32 || op == IR_SHR_I32 || op == IR_SHL_I32 ||
                       op == IR_SAR_I32 || op == IR_NOT32 || op == IR_NEG32 || op == IR_BSWAP32 ||
                       op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32;
            }
            return op == IR_ROR_I64 || op == IR_ROL_I64 || op == IR_SHR_I64 || op == IR_SHL_I64 ||
                   op == IR_SAR_I64 || op == IR_NOT64 || op == IR_NEG64 || op == IR_BSWAP64 ||
                   op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64;
        };
        static const uint8_t kScratchOrder[8] = {RDX, RDI, R11, R10, R9, R8, RCX, RSI};

        uint16_t rbp_local_m = 0u;
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp o0 = ops[i];
            if ((o0.flags & 1u) != 0u) rbp_local_m = 0u;
            if (o0.op == IR_NOP) continue;
            if (post_ra_is_ctrl_flow(o0.op)) { rbp_local_m = 0u; continue; }

            bool base_is_rbp_local = false;
            if (o0.op == IR_LEA_SIB) {
                base_is_rbp_local = (o0.r2 == RBP) ||
                    (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u);
            }

            if ((allow_non_rbp_mem_opt || (allow_rbp_local_opt && base_is_rbp_local)) &&
                i + 5u < n &&
                o0.op == IR_LEA_SIB && (o0.flags & 0x30u) == 0u &&
                o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                uint8_t rAddr = o0.r1;
                uint8_t base  = o0.r2;
                uint8_t idx   = (uint8_t)(o0.aux & 0xFFu);
                if (!((base < 16u && base == rAddr) || idx == rAddr)) {
                    int32_t i1 = post_ra_next_in_bb(ops, n, i);
                    int32_t i2 = (i1 >= 0) ? post_ra_next_in_bb(ops, n, (uint32_t)i1) : -1;
                    int32_t i3 = (i2 >= 0) ? post_ra_next_in_bb(ops, n, (uint32_t)i2) : -1;
                    if (i3 >= 0) {
                        const IrOp o1 = ops[i1];
                        const IrOp o2 = ops[i2];
                        const IrOp o3 = ops[i3];
                        bool is32 = (o1.op == IR_MOV_RM32);
                        if ((is32 || o1.op == IR_MOV_RM64) && (o1.flags & 0x30u) == 0u &&
                            o1.r1 == rAddr && o1.r2 == rAddr && o1.imm == 0ULL &&
                            (o2.flags & 0x30u) == 0u && o2.r1 == rAddr && is_unary_imm_inplace(o2.op, is32) &&
                            (o3.flags & 0x30u) == 0u && o3.r2 == rAddr &&
                            (o3.op == IR_MOV_RR64 || (is32 && o3.op == IR_MOV_RR32)) &&
                            o3.r1 != rAddr && o3.r1 < 16u && o3.r1 != RSP && o3.r1 != RBP &&
                            o3.r1 != base && o3.r1 != idx &&
                            post_ra_gp_dead_at(ops, n, rAddr, (uint32_t)i3 + 1u)) {
                            uint16_t touched = (uint16_t)((1u << rAddr) | (1u << o3.r1) | (1u << idx));
                            if (base < 16u) touched |= (uint16_t)(1u << base);
                            uint32_t hit_j[4], hit_j1[4];
                            uint32_t nhits = 0u;
                            uint16_t touched_at_last = touched;
                            uint32_t last_j1 = (uint32_t)i3;
                            int32_t k = (int32_t)i3;
                            for (int step = 0; step < 32 && nhits < 4u; step++) {
                                k = post_ra_next_in_bb(ops, n, (uint32_t)k);
                                if (k < 0) break;
                                const IrOp& ok = ops[k];
                                uint8_t kop = ok.op;
                                if ((ok.flags & 0x30u) != 0u || post_ra_is_ctrl_flow(kop)) break;
                                uint8_t sw = 0u; bool sx = false;
                                if (is_any_mem_store(kop, sw, sx) ||
                                    kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR || kop == IR_XCHG_MR ||
                                    kop == IR_REP_MOVSB || kop == IR_REP_STOSB) break;

                                if (kop == IR_LEA_SIB && ok.r2 == base && ok.aux == o0.aux && ok.imm == o0.imm &&
                                    ok.r1 < 16u && ok.r1 != RSP && ok.r1 != RBP) {
                                    int32_t k1 = post_ra_next_in_bb(ops, n, (uint32_t)k);
                                    if (k1 >= 0 && ops[k1].op == o1.op && (ops[k1].flags & 0x30u) == 0u &&
                                        ops[k1].r2 == ok.r1 && ops[k1].imm == 0ULL &&
                                        ops[k1].r1 < 16u && ops[k1].r1 != RSP && ops[k1].r1 != RBP &&
                                        (ops[k1].r1 == ok.r1 || post_ra_gp_dead_at(ops, n, ok.r1, (uint32_t)k1 + 1u))) {
                                        SelOpEff ek = sel_op_effects(ok);
                                        SelOpEff ek1 = sel_op_effects(ops[k1]);
                                        touched |= (uint16_t)(ek.gu | ek.gd | ek1.gu | ek1.gd);
                                        hit_j[nhits] = (uint32_t)k;
                                        hit_j1[nhits] = (uint32_t)k1;
                                        nhits++;
                                        touched_at_last = touched;
                                        last_j1 = (uint32_t)k1;
                                        k = k1;
                                        continue;
                                    }
                                }
                                SelOpEff ek = sel_op_effects(ok);
                                if ((base < 16u && (ek.gd & (uint16_t)(1u << base)) != 0u) ||
                                    (ek.gd & (uint16_t)(1u << idx)) != 0u) break;
                                touched |= (uint16_t)(ek.gu | ek.gd);
                            }
                            if (nhits > 0u) {
                                uint8_t r_free = 255u;
                                for (int c = 0; c < 8; c++) {
                                    uint8_t cand_r = kScratchOrder[c];
                                    if ((touched_at_last & (uint16_t)(1u << cand_r)) != 0u) continue;
                                    if (post_ra_gp_dead_at(ops, n, cand_r, last_j1 + 1u)) {
                                        r_free = cand_r;
                                        break;
                                    }
                                }
                                if (r_free != 255u) {
                                    ops[i1].r1 = r_free;
                                    IrOp new_op = o2;
                                    new_op.r1 = o3.r1;
                                    new_op.flags &= 0x30u;
                                    ops[i2] = {IR_MOV_RR64, o3.r1, r_free, (uint8_t)(o2.flags & 1u), 0u, 0ULL};
                                    ops[i3] = new_op;
                                    for (uint32_t h = 0u; h < nhits; h++) {
                                        uint32_t j = hit_j[h], j1 = hit_j1[h];
                                        ops[j]  = {IR_MOV_RR64, ops[j1].r1, r_free, (uint8_t)(ops[j].flags & 1u), 0u, 0ULL};
                                        ops[j1].op = IR_NOP;
                                    }
                                    chg_u = 1u;
                                    rbp_local_m &= (uint16_t)~touched_at_last;
                                    if (base < 16u && base_is_rbp_local) rbp_local_m |= (uint16_t)(1u << base);
                                    i = last_j1;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // Update `rbp_local_m` provenance for `o0`
            if (o0.op == IR_LEA && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                bool rl = (o0.r2 == RBP) || (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u);
                if (rl) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else    rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else if (o0.op == IR_LEA_SIB && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                if (base_is_rbp_local) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else                   rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else if (o0.op == IR_MOV_RR64 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                if (o0.r2 < 16u && (rbp_local_m & (uint16_t)(1u << o0.r2)) != 0u) rbp_local_m |= (uint16_t)(1u << o0.r1);
                else rbp_local_m &= (uint16_t)~(1u << o0.r1);
            } else {
                SelOpEff e0 = sel_op_effects(o0);
                rbp_local_m &= (uint16_t)~e0.gd;
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, chg_u, 0) != 0u);
}

__device__ __noinline__ bool post_ra_cfg_finish_warp(
    IrOp* ops, uint32_t n, uint32_t lane, PostRaWarpSmem& sm, bool has_comp_goto)
{
    if (has_comp_goto) return false;
    const bool use_bitmap = (n <= MAX_POST_RA_COMPACT);

    bool any_chg = false;
    const uint32_t max_iters = use_bitmap ? 3u : 2u;
    for (uint32_t iter = 0u; iter < max_iters; iter++) {
        uint32_t changed_u = 0u;
        uint32_t step34_chg_u = 0u;

        // 1. 32-lane parallel jump-chain threading (JMP -> JMP and JCC -> JMP, up to 6 hops, cycle-safe)
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op != IR_JMP && op != IR_JCC) continue;
            uint32_t orig_t = (uint32_t)ops[i].imm;
            uint32_t t = post_ra_next_live(ops, n, orig_t);
            for (int hop = 0; hop < 6; hop++) {
                if (t < n && ops[t].op == IR_JMP) {
                    uint32_t t2 = post_ra_next_live(ops, n, (uint32_t)ops[t].imm);
                    if (t2 < n && t2 != t && t2 != i) {
                        t = t2;
                        continue;
                    }
                }
                break;
            }
            if (t < n && t != orig_t) {
                ops[i].imm = (uint64_t)t;
                changed_u = 1u;
            }
        }
        __syncwarp();

        // 2. Build incoming-target bitmap (O(N) 32-lane parallel for ALL function sizes!
        //    For n <= 4096 uses SMEM bitmap; for n > 4096 uses bit 1 of ops[t].flags -> O(1) lookup, ZERO O(N^2)!)
        auto mark_targets_parallel = [&]() {
            if (use_bitmap) {
                uint32_t words = (n + 31u) >> 5;
                for (uint32_t w = lane; w < words; w += 32u) sm.tgt_any[w] = 0u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t t = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (t < n) atomicOr(&sm.tgt_any[t >> 5], 1u << (t & 31u));
                    }
                }
            } else {
                for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= (uint8_t)~2u;
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t t = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (t < n) {
                            atomicOr((uint32_t*)((uintptr_t)&ops[t] & ~3ULL),
                                     2u << ((((uintptr_t)&ops[t].flags) & 3u) * 8u));
                        }
                    }
                }
            }
            __syncwarp();
        };

        mark_targets_parallel();

        auto is_targeted = [&](uint32_t idx) -> bool {
            if (use_bitmap) return (sm.tgt_any[idx >> 5] & (1u << (idx & 31u))) != 0u;
            return (ops[idx].flags & 2u) != 0u;
        };

        // 3 & 4 (32-lane warp-ballot filtered): Invert `JCC cc, after_j; JMP real_tgt` and kill fallthrough jumps!
        for (uint32_t base = 0u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            uint8_t op_l = (idx_l < n) ? ops[idx_l].op : IR_NOP;
            uint32_t m_br = __ballot_sync(0xFFFFFFFFu, op_l == IR_JCC || op_l == IR_JMP);
            if (m_br == 0u) continue;
            if (lane == 0u) {
                while (m_br) {
                    int b = __ffs(m_br) - 1;
                    m_br &= (m_br - 1u);
                    uint32_t i = base + (uint32_t)b;
                    uint8_t op = ops[i].op;
                    if (op == IR_JCC) {
                        uint32_t j = post_ra_next_live(ops, n, i + 1u);
                        if (j < n && ops[j].op == IR_JMP) {
                            uint32_t after_j = post_ra_next_live(ops, n, j + 1u);
                            uint32_t over_t  = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                            if (over_t == after_j && after_j < n) {
                                uint32_t real_tgt = (uint32_t)ops[j].imm;
                                ops[i].r1  = (uint8_t)(ops[i].r1 ^ 1u);
                                ops[i].imm = (uint64_t)real_tgt;
                                if (!is_targeted(j)) {
                                    ops[j].op = IR_NOP;
                                }
                                changed_u = 1u;
                                step34_chg_u = 1u;
                            }
                        }
                    }
                    op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t after_i  = post_ra_next_live(ops, n, i + 1u);
                        uint32_t tgt_live = post_ra_next_live(ops, n, (uint32_t)ops[i].imm);
                        if (tgt_live == after_i && after_i < n) {
                            ops[i].op = IR_NOP;
                            changed_u = 1u;
                            step34_chg_u = 1u;
                        }
                    }
                }
            }
            __syncwarp();
        }

        // 5. Recompute targets ONLY if step 3/4 modified branches, then prune dead untargeted tail!
        if (__shfl_sync(0xFFFFFFFFu, step34_chg_u, 0) != 0u) {
            mark_targets_parallel();
        }
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            uint8_t op_l = (idx_l < n) ? ops[idx_l].op : IR_NOP;
            uint32_t m_term = __ballot_sync(0xFFFFFFFFu, op_l == IR_JMP || op_l == IR_RET || op_l == IR_UD2);
            if (m_term == 0u) continue;
            if (lane == 0u) {
                while (m_term) {
                    int b = __ffs(m_term) - 1;
                    m_term &= (m_term - 1u);
                    uint32_t i = base + (uint32_t)b;
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_RET || op == IR_UD2) {
                        uint32_t k = i + 1u;
                        while (k < n) {
                            if (ops[k].op == IR_NOP) { k++; continue; }
                            if (is_targeted(k)) break;
                            ops[k].op = IR_NOP;
                            changed_u = 1u;
                            k++;
                        }
                    }
                }
            }
            __syncwarp();
        }

        if (__any_sync(0xFFFFFFFFu, changed_u != 0u) == 0) break;
        any_chg = true;
    }
    return any_chg;
}

__global__ void k_ir_opt_post_ra_finish(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t* __restrict__ d_ir_loc)
{
    __shared__ PostRaWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;
    uint32_t n_warps = gridDim.x * WARPS_PER_BLOCK;
    PostRaWarpSmem& sm = s_smem[wid_blk];

    for (uint32_t idx = g_wid; idx < num_jobs; idx += n_warps) {
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        if (cf_opt_level(cfl) < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 4u || n > 65536u) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        // Detect inline asm, computed goto, branches, RBP-LEAs, and existing NOPs (32-lane parallel)
        uint32_t my_asm = 0u, my_cg = 0u, my_br = 0u, my_nop = 0u, my_rlea = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) my_asm = 1u;
            else if ((op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u)) my_cg = 1u;
            else if (op == IR_JMP || op == IR_JCC) my_br = 1u;
            else if (op == IR_NOP) my_nop = 1u;
            else if (op == IR_LEA && ops[i].r2 == RBP) my_rlea = 1u;
        }
        if (__any_sync(0xFFFFFFFFu, my_asm != 0u) != 0) continue;
        bool has_comp_goto    = (__any_sync(0xFFFFFFFFu, my_cg != 0u) != 0);
        bool has_br           = (__any_sync(0xFFFFFFFFu, my_br != 0u) != 0);
        bool has_nop          = (__any_sync(0xFFFFFFFFu, my_nop != 0u) != 0);
        bool has_any_rbp_lea       = (__any_sync(0xFFFFFFFFu, my_rlea != 0u) != 0);
        bool allow_strict          = ((cfl & CF_NO_STRICT_ALIASING) == 0u);
        bool allow_non_rbp_mem_opt = (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A01u);
        bool allow_rbp_local_opt   = allow_non_rbp_mem_opt || (ops[0].op == IR_PUSH && ops[0].r1 == RBP && ops[0].aux == 0x5A02u);
        if (lane == 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP && (ops[0].aux == 0x5A01u || ops[0].aux == 0x5A02u)) {
            ops[0].aux = 0u;
        }
        __syncwarp();

        // Refresh branch targets before peepholes (always clear stale bit 0; only scan branches if present!)
        if (has_br || has_comp_goto) {
            refresh_branch_targets(ops, n, lane);
        } else {
            for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= 0x30u;
            __syncwarp();
        }

        // Step A0a: Post-RA dead unread `[RBP - disp]` store elimination (runs BEFORE LEA [RBP] -> LEA_SIB folding!)
        bool dse_rbp_chg = post_ra_dse_rbp_stores_warp(ops, n, lane, has_comp_goto);
        // Step A0b: Canonical 32-bit index MOVSXD elimination!
        bool sext_chg = post_ra_elim_sext_index_warp(ops, n, lane, sm, has_comp_goto);
        // Step A (32-lane warp-ballot filtered): post-RA move/CMOV/LEA/shuttle cleanup
        bool peep_chg = post_ra_peephole_warp(ops, n, lane) || sext_chg || dse_rbp_chg;
        // Step A1b: Hoist repeated SIB loads (e.g. `w[i-15]`/`w[i-2]` 3x in SHA-256) into a dead caller-saved reg!
        bool sib_chg  = post_ra_hoist_repeated_sib_loads_warp(ops, n, lane, allow_non_rbp_mem_opt, allow_rbp_local_opt, has_comp_goto);
        // Step A2: Post-RA heap/SIB-load CSE, multi-use copy subst, store-to-load forwarding, const-load & redundant CMP elimination!
        bool cse_chg  = post_ra_load_cse_warp(ops, n, lane, sm, allow_non_rbp_mem_opt, allow_rbp_local_opt, allow_strict, has_any_rbp_lea, has_comp_goto);
        if (sib_chg || cse_chg) {
            peep_chg = post_ra_peephole_warp(ops, n, lane) || peep_chg;
        }
        peep_chg = peep_chg || sib_chg || cse_chg;
        // Step B (32-lane warp): CFG jump finish (O(N), skipped completely when function has 0 branches!)
        bool cfg_chg  = (has_br && !has_comp_goto) ? post_ra_cfg_finish_warp(ops, n, lane, sm, false) : false;

        // Step C: In-place dense IR_NOP compaction (skipped completely when unchanged and no NOPs exist!)
        bool compacted = false;
        if ((peep_chg || cfg_chg || has_nop) && n <= MAX_POST_RA_COMPACT) {
            uint32_t out_p = 0u;
            uint32_t exc_mask = (1u << lane) - 1u;
            for (uint32_t base = 0u; base < n; base += 32u) {
                uint32_t i = base + lane;
                bool live = (i < n) && (ops[i].op != IR_NOP);
                uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                if (i < n) sm.idx_map[i] = (uint16_t)(out_p + (uint32_t)__popc(m & exc_mask));
                out_p += (uint32_t)__popc(m);
            }
            if (lane == 0u) sm.idx_map[n] = (uint16_t)out_p;
            __syncwarp();
            uint32_t new_n = out_p;

            if (new_n >= 3u && new_n < n) {
                // Remap ALL branch & label-LEA targets in parallel BEFORE moving ops!
                if (has_br || has_comp_goto) {
                    for (uint32_t i = lane; i < n; i += 32u) {
                        uint8_t op = ops[i].op;
                        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
                            uint32_t old_t = (uint32_t)ops[i].imm;
                            uint32_t nt = (old_t <= n) ? (uint32_t)sm.idx_map[old_t] : new_n;
                            if (nt >= new_n) nt = new_n - 1u;
                            ops[i].imm = (uint64_t)nt;
                        }
                    }
                    __syncwarp();
                }

                // Left-to-right in-place compaction (`w <= i` always!)
                if (lane == 0u) {
                    uint32_t w = 0u;
                    for (uint32_t i = 0u; i < n; i++) {
                        if (ops[i].op != IR_NOP) {
                            if (w != i) ops[w] = ops[i];
                            w++;
                        }
                    }
                    d_meta[jid].ir_len = new_n;
                }
                __syncwarp();
                if (d_ir_loc) {
                    arch_d::ir_loc_compact_inplace(d_ir_loc + fm.ir_off, n, new_n, sm.idx_map, lane);
                }
                n = new_n;
                compacted = true;
            }
        }

        // Final exact `flags & 1u` refresh ONLY if CFG/compaction moved or retargeted branches!
        if ((cfg_chg || compacted) && (has_br || has_comp_goto)) {
            refresh_branch_targets(ops, n, lane);
        }
    }
}

__global__ void k_sync_icf_dups_post_ra(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t num_jobs,
    IrFuncMeta* __restrict__ d_meta)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    if (!(d_jobs[jid].func_flags & 512u)) return;
    uint32_t c = d_icf_canon[jid];
    if (c < num_jobs) {
        d_meta[jid] = d_meta[c];
    }
}

} // namespace

namespace arch_d {

void launch_ir_opt_cmov_select(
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
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;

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
    size_t total_sz = align16(off_wscr + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(CmovWorkerScratch));

    uint8_t* base          = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl       = reinterpret_cast<uint32_t*>(base + off_ctrl);
    CmovWorkerScratch* d_w = reinterpret_cast<CmovWorkerScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, sizeof(uint32_t)));

    static std::once_flag s_cmov_once;
    std::call_once(s_cmov_once, []() { gpu_prefer_max_l1(k_ir_opt_cmov_select); });
    k_ir_opt_cmov_select<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_w, d_ir_loc);
}

void launch_ir_opt_post_ra_finish(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    uint32_t num_jobs,
    IrOp* d_ir_arena,
    IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon,
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;

    uint32_t blocks = (num_jobs + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && blocks > warp_blocks) blocks = warp_blocks;
    if (blocks < 1u) blocks = 1u;

    static std::once_flag s_postra_once;
    std::call_once(s_postra_once, []() {
        if (gpu_dev_info().cc_major >= 7) {
            cudaFuncSetAttribute(k_ir_opt_post_ra_finish, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
    });
    k_ir_opt_post_ra_finish<<<blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ir_arena, d_meta, d_ir_loc);

    if (d_icf_canon != nullptr && num_jobs > 1u) {
        k_sync_icf_dups_post_ra<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta);
    }
}

} // namespace arch_d
