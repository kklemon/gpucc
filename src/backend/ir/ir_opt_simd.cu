#include "backend/ir/ir_opt_simd.hpp"
#include "core/x86_defs.hpp"
#include <mutex>

namespace {

static constexpr uint32_t MAX_SIMD_IR_OPS  = 4096u;
static constexpr uint32_t MAX_SIMD_BBS     = 256u;
static constexpr uint32_t MAX_DAG_NODES    = 256u;
static constexpr uint32_t MAX_PTR_GROUPS   = 12u;
static constexpr uint32_t MAX_VEC_STORES   = 8u;
static constexpr uint32_t MAX_VEC_LOOPS    = 4u;
static constexpr uint32_t NUM_WORK_WARPS   = 328u;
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

__device__ __noinline__ SimdOpEff simd_op_effects(const IrOp& o) {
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
            e.gu = gbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_MOVSD_MX: case IR_MOVSS_MX:
            e.gu = gbit(o.r1); e.xu = xbit(o.r2); break;
        case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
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
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | ((o.aux & 0x8000u) ? gbit((uint8_t)(o.aux & 0xFFu)) : 0u);
            e.xd = xbit(o.r1); break;
        case IR_VMOVUPD_MY: case IR_VMOVUPS_MY: case IR_VMOVDQU_MY: case IR_VMOVSD_MX:
            e.gu = ((o.r1 < 16u) ? gbit(o.r1) : 0u) | ((o.aux & 0x8000u) ? gbit((uint8_t)(o.aux & 0xFFu)) : 0u);
            e.xu = xbit(o.r2); break;
        case IR_VMOVAPD_RR: case IR_VSQRTPD: case IR_VSQRTPS:
        case IR_VBROADCASTSD_YR: case IR_VBROADCASTSS_YR: case IR_VPBROADCASTD_YR: case IR_VPBROADCASTQ_YR:
        case IR_VPSLLD_I: case IR_VPSRLD_I: case IR_VPSRAD_I:
        case IR_VPSLLQ_I: case IR_VPSRLQ_I: case IR_VPSRLDQ_I:
        case IR_VEXTRACTF128: case IR_VEXTRACTI128: case IR_VPERMPD_I:
        case IR_VCVTDQ2PD: case IR_VCVTTPD2DQ:
            e.xu = xbit(o.r2); e.xd = xbit(o.r1); break;
        case IR_VADDPD: case IR_VSUBPD: case IR_VMULPD: case IR_VDIVPD:
        case IR_VADDPS: case IR_VSUBPS: case IR_VMULPS: case IR_VDIVPS:
        case IR_VPADDD: case IR_VPSUBD: case IR_VPMULLD:
        case IR_VPADDQ: case IR_VPSUBQ: case IR_VPMULUDQ:
        case IR_VPADDB: case IR_VPADDW:
        case IR_VPAND: case IR_VPOR: case IR_VHADDPD: case IR_VPHADDD:
        case IR_VPUNPCKLQDQ: case IR_VPUNPCKHQDQ:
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
    DK_INV_RBP_64,   // imm = disp (pointer or i64 loaded from [rbp+disp])
    DK_INV_RBP_32,   // imm = disp (i32 loaded from [rbp+disp])
    DK_INV_RBP_F64,  // imm = disp (double loaded from [rbp+disp])
    DK_INV_RBP_F32,  // imm = disp (float loaded from [rbp+disp])
    DK_INV_LEA_RBP,  // imm = disp (&[rbp+disp] stack array base)
    DK_CONST,        // imm = uint64_t integer constant
    DK_CONST_FP,     // imm = uint64_t bit-pattern, et = ET_F64 or ET_F32
    DK_IV,           // induction variable iv
    DK_AFFINE_IDX,   // r1 = inv_gp_reg (or NO_REG), disp = const_off (iv + inv_gp + const_off)
    DK_ADDR,         // r1 = ptr_group_idx, disp = byte_disp, aux = scale_shift (2 or 3)
    DK_VEC_LOAD,     // lhs = addr_node (or ptr_group in r1, disp in disp), et = elem type
    DK_VEC_OP,       // r1 = vop_kind, lhs = node1, rhs = node2 (or INVALID_NODE), disp = imm_shift/const, et = elem type
    DK_VEC_SDIV_POW2,// lhs = i32_node, disp = shift_k (1..30), et = ET_I32
    DK_RED_IN        // r1 = gp_reg (initial reduction accumulator)
};

enum VecOpKind : uint8_t {
    VOP_ADD = 1,
    VOP_SUB,
    VOP_MUL,
    VOP_DIV,
    VOP_AND,
    VOP_OR,
    VOP_XOR,
    VOP_SHL_I,
    VOP_SHR_I,
    VOP_SAR_I,
    VOP_FMADD  // dst = a * b + c (only under CF_FAST_MATH!)
};

enum BaseKind : uint8_t {
    PB_GP      = 0,  // GP register holding pointer
    PB_RBP_MEM = 1,  // [rbp + base_disp] holding pointer
    PB_RBP_LEA = 2   // &[rbp + base_disp] (stack array)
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
    uint8_t  is_32bit;     // 1 if 32-bit CMP
    uint8_t  is_unsigned;  // 1 if CC_AE / CC_A / CC_E
    uint8_t  is_inclusive; // 1 if CC_G / CC_A (bound_excl = bound + 1)
    uint8_t  bound_kind;   // 0=imm, 1=gp_reg, 2=rbp32, 3=rbp64
    uint8_t  bound_reg;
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
__device__ __noinline__ bool compute_bb_liveness(
    const IrOp* ops, uint32_t n, uint16_t ret_gp, uint16_t ret_xmm,
    SimdWorkerScratch& sc, uint32_t& out_num_bbs)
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
            SimdOpEff ef = simd_op_effects(ops[i]);
            if (ops[i].op == IR_RET) {
                ef.gu = (uint16_t)(ret_gp | (1u << RSP));
                ef.xu = ret_xmm;
            } else if (ops[i].op == IR_LEAVE) {
                ef.gu = (uint16_t)(ret_gp | (1u << RBP));
                ef.xu = ret_xmm;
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
    if (H >= B || B - H < 6u || B - H > 240u || B + 1u >= n) return false;
    if (H > 0u && ops[H - 1u].op == IR_VZEROUPPER) return false; // already vectorized tail!
    if (H >= 4u && ops[H - 1u].op == IR_JCC && (uint32_t)ops[H - 1u].imm < H - 1u) {
        uint32_t uh = (uint32_t)ops[H - 1u].imm;
        for (uint32_t k = uh; k < H; k++) {
            if (ops[k].op >= IR_VZEROUPPER) return false; // already vectorized tail (deferred vzeroupper)!
        }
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

    // 2. Match +1 step on iv_reg immediately before B
    uint8_t iv_reg = NO_REG;
    uint32_t step_start = B;
    if (B >= jcc_idx + 4u &&
        ops[B - 3u].op == IR_LEA && ops[B - 3u].imm == 1ULL &&
        ops[B - 2u].op == IR_MOVSXD_RR && ops[B - 2u].r1 == ops[B - 3u].r1 && ops[B - 2u].r2 == ops[B - 3u].r1 &&
        ops[B - 1u].op == IR_MOV_RR64 && ops[B - 1u].r1 == ops[B - 3u].r2 && ops[B - 1u].r2 == ops[B - 3u].r1) {
        iv_reg = ops[B - 3u].r2;
        step_start = B - 3u;
    } else if (B >= jcc_idx + 3u &&
               ops[B - 2u].op == IR_LEA && ops[B - 2u].imm == 1ULL &&
               (ops[B - 1u].op == IR_MOVSXD_RR || ops[B - 1u].op == IR_MOV_RR64) &&
               ops[B - 1u].r1 == ops[B - 2u].r2 && ops[B - 1u].r2 == ops[B - 2u].r1) {
        iv_reg = ops[B - 2u].r2;
        step_start = B - 2u;
    } else if (B >= jcc_idx + 3u &&
               (ops[B - 2u].op == IR_ADD_RI32 || ops[B - 2u].op == IR_ADD_RI64) && ops[B - 2u].imm == 1ULL &&
               ops[B - 1u].op == IR_MOVSXD_RR && ops[B - 1u].r1 == ops[B - 2u].r1 && ops[B - 1u].r2 == ops[B - 2u].r1) {
        iv_reg = ops[B - 2u].r1;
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
               ops[B - 4u].op == IR_MOV_RR64 &&
               (ops[B - 3u].op == IR_ADD_RI64 || ops[B - 3u].op == IR_ADD_RI32) &&
               ops[B - 3u].r1 == ops[B - 4u].r1 && ops[B - 3u].imm == 1ULL &&
               ops[B - 2u].op == IR_MOVSXD_RR && ops[B - 2u].r1 == ops[B - 4u].r1 && ops[B - 2u].r2 == ops[B - 4u].r1 &&
               ops[B - 1u].op == IR_MOV_RR64 && ops[B - 1u].r1 == ops[B - 4u].r2 && ops[B - 1u].r2 == ops[B - 4u].r1) {
        iv_reg = ops[B - 4u].r2;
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

    // Track copies inside [H .. jcc_idx - 2]
    uint8_t copy_of[16];
    int32_t rbp_src[16];
    uint8_t rbp_w[16];
    for (uint8_t r = 0u; r < 16u; r++) { copy_of[r] = r; rbp_src[r] = 0; rbp_w[r] = 0u; }
    for (uint32_t k = H; k + 1u < jcc_idx; k++) {
        const IrOp& o = ops[k];
        if ((o.op == IR_MOV_RR64 || o.op == IR_MOV_RR32 || o.op == IR_MOVSXD_RR) && o.r1 < 16u && o.r2 < 16u) {
            copy_of[o.r1] = copy_of[o.r2];
            rbp_w[o.r1]   = rbp_w[o.r2];
            rbp_src[o.r1] = rbp_src[o.r2];
        } else if ((o.op == IR_MOVSXD_RM || o.op == IR_MOV_RM32) && o.r2 == RBP && o.r1 < 16u) {
            copy_of[o.r1] = NO_REG;
            rbp_w[o.r1]   = 4u;
            rbp_src[o.r1] = (int32_t)(int64_t)o.imm;
        } else if (o.op == IR_MOV_RM64 && o.r2 == RBP && o.r1 < 16u) {
            copy_of[o.r1] = NO_REG;
            rbp_w[o.r1]   = 8u;
            rbp_src[o.r1] = (int32_t)(int64_t)o.imm;
        } else {
            return false;
        }
    }

    uint8_t bound_kind = 0u, bound_reg = NO_REG;
    int64_t bound_imm = 0;
    if (cmp_op.op == IR_CMP_RI32 || cmp_op.op == IR_CMP_RI64) {
        is_32bit = (cmp_op.op == IR_CMP_RI32) ? 1u : 0u;
        if (cmp_op.r1 >= 16u || copy_of[cmp_op.r1] != iv_reg) return false;
        bound_kind = 0u;
        bound_imm  = (int64_t)(int32_t)(int64_t)cmp_op.imm;
    } else if (cmp_op.op == IR_CMP_RR32 || cmp_op.op == IR_CMP_RR64) {
        is_32bit = (cmp_op.op == IR_CMP_RR32) ? 1u : 0u;
        if (cmp_op.r1 >= 16u || cmp_op.r2 >= 16u) return false;
        if (copy_of[cmp_op.r1] != iv_reg) return false;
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
    ld.is_32bit      = is_32bit;
    ld.is_unsigned   = is_unsigned;
    ld.is_inclusive  = is_inclusive;
    ld.bound_kind    = bound_kind;
    ld.bound_reg     = bound_reg;
    ld.bound_imm     = bound_imm;

    // 4. Optional Case B: check if ops[H-1] is an unrolled main loop (stride 2 or 4) for this exact 1x tail!
    if (H >= 6u && ops[H - 1u].op == IR_JCC) {
        uint8_t ucc = ops[H - 1u].r1;
        uint32_t uhdr = (uint32_t)ops[H - 1u].imm;
        bool cc_ok = is_unsigned ? (ucc == CC_BE || ucc == CC_B) : (ucc == CC_LE || ucc == CC_L);
        if (cc_ok && uhdr < H - 4u && (H - uhdr) <= 400u) {
            bool ok = true;
            for (uint32_t k = uhdr + 1u; k < H; k++) {
                if ((ops[k].flags & 1u) != 0u) { ok = false; break; }
            }
            for (uint32_t k = uhdr; k + 1u < H && ok; k++) {
                if (op_forbidden_in_vec_body(ops[k])) ok = false;
            }
            // Find stride increment on iv_reg near end of unrolled loop (H-6 .. H-2)
            uint32_t stride = 0u;
            if (ok) {
                for (uint32_t k = (H > uhdr + 6u ? H - 6u : uhdr); k + 1u < H; k++) {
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
                // Verify store counts match stride * tail_store_count and exact store opcodes match!
                uint32_t tail_st[6] = {}, unr_st[6] = {};
                auto st_bucket = [](uint8_t op) -> int {
                    if (op == IR_MOVSD_MX) return 0;
                    if (op == IR_MOVSS_MX) return 1;
                    if (op == IR_MOV_MR32) return 2;
                    if (op == IR_MOV_MR64) return 3;
                    if (op == IR_MOV_MR16) return 4;
                    if (op == IR_MOV_MR8)  return 5;
                    return -1;
                };
                uint32_t tail_tot_st = 0u;
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    int b = st_bucket(ops[k].op);
                    if (b >= 0) { tail_st[b]++; tail_tot_st++; }
                }
                for (uint32_t k = uhdr; k + 1u < H; k++) {
                    int b = st_bucket(ops[k].op);
                    if (b >= 0) unr_st[b]++;
                }
                bool match = (tail_tot_st > 0u);
                for (int b = 0; b < 6; b++) {
                    if (unr_st[b] != tail_st[b] * stride) match = false;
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
    uint8_t  vf;           // 4 or 8
    uint8_t  has_red;
    uint8_t  red_reg;
    uint8_t  red_op;       // VOP_ADD or VOP_XOR
    uint8_t  red_et;       // ET_I32 or ET_I64
    uint16_t red_val_node;
    uint16_t body_gp_def;
    uint16_t body_xmm_def;
    uint16_t body_xmm_in;  // XMM regs read before write in body (ro live-ins!)
    uint16_t body_gp_in;   // GP regs read before write in body
};

__device__ __noinline__ bool build_vec_dag(
    const IrOp* ops, const LoopDesc& ld, uint32_t cfl,
    SimdWorkerScratch& sc, VecAnalysis& va)
{
    va = {};
    const bool wrapv = (cfl & CF_WRAPV) != 0u;

    // 1. Scan body for modified GP/XMM regs and modified [rbp+disp] slots
    uint16_t body_gd = 0u, body_xd = 0u;
    int32_t  mod_rbp[16];
    uint32_t n_mod_rbp = 0u;
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
        SimdOpEff ef = simd_op_effects(o);
        body_gd |= ef.gd;
        body_xd |= ef.xd;
        if ((o.op == IR_MOV_MR64 || o.op == IR_MOV_MR32 || o.op == IR_MOV_MR16 || o.op == IR_MOV_MR8 ||
             o.op == IR_MOVSD_MX || o.op == IR_MOVSS_MX) && o.r1 == RBP) {
            if (n_mod_rbp < 16u) mod_rbp[n_mod_rbp++] = (int32_t)(int64_t)o.imm;
            else return false;
        }
    }
    va.body_gp_def  = body_gd;
    va.body_xmm_def = body_xd;

    auto is_rbp_mod = [&](int32_t disp) -> bool {
        for (uint32_t i = 0u; i < n_mod_rbp; i++) {
            int32_t d = mod_rbp[i];
            if (disp >= d - 8 && disp <= d + 8) return true;
        }
        return false;
    };

    auto add_node = [&](uint8_t kind, uint8_t et = ET_NONE, uint8_t r1 = 0u,
                        uint16_t lhs = INVALID_NODE, uint16_t rhs = INVALID_NODE,
                        int32_t disp = 0, uint64_t imm = 0ULL) -> uint16_t {
        // Simple CSE for constants and invariant loads
        if (kind == DK_CONST || kind == DK_CONST_FP ||
            kind == DK_INV_GP || kind == DK_INV_XMM ||
            kind == DK_INV_RBP_64 || kind == DK_INV_RBP_32 ||
            kind == DK_INV_RBP_F64 || kind == DK_INV_RBP_F32 ||
            kind == DK_INV_LEA_RBP || kind == DK_IV) {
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
            return d.kind == DK_INV_GP || d.kind == DK_INV_RBP_32 || d.kind == DK_CONST;
        }
        if (req_et == ET_I64) {
            return d.kind == DK_INV_GP || d.kind == DK_INV_RBP_64 || d.kind == DK_CONST;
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
        if (sc_sh != 2u && sc_sh != 3u) return INVALID_NODE;
        const DagNode& bn = sc.dag[base_n];
        uint8_t bk = 0u, breg = NO_REG;
        int32_t bdisp = 0;
        if (bn.kind == DK_INV_GP)           { bk = PB_GP;      breg = bn.r1; }
        else if (bn.kind == DK_INV_RBP_64)  { bk = PB_RBP_MEM; bdisp = (int32_t)bn.imm; }
        else if (bn.kind == DK_INV_LEA_RBP) { bk = PB_RBP_LEA; bdisp = (int32_t)bn.imm; }
        else return INVALID_NODE;

        const DagNode& in = sc.dag[idx_n];
        uint8_t inv_idx = NO_REG;
        int32_t elem_off = 0;
        if (in.kind == DK_IV) {
            inv_idx = NO_REG; elem_off = 0;
        } else if (in.kind == DK_AFFINE_IDX) {
            if (in.r1 != NO_REG && wrapv && ld.is_32bit) return INVALID_NODE;
            inv_idx = in.r1; elem_off = in.disp;
        } else {
            return INVALID_NODE;
        }
        int64_t tot_disp = (int64_t)disp + ((int64_t)elem_off << sc_sh);
        if (tot_disp < -32768LL || tot_disp > 32767LL) return INVALID_NODE;
        uint8_t pg = get_or_add_pg(bk, breg, bdisp, inv_idx, sc_sh);
        if (pg == NO_REG) return INVALID_NODE;
        return add_node(DK_ADDR, ET_NONE, pg, INVALID_NODE, INVALID_NODE, (int32_t)tot_disp, sc_sh);
    };

    // Detect signed-div-by-pow2 pattern: `r_tmp = x; sar64 r_tmp, 63; shr64 r_tmp, 64-k; add64 x, r_tmp; sar64 x, k`
    uint16_t sdiv_src[16];
    uint8_t  sdiv_k[16];
    for (int r = 0; r < 16; r++) { sdiv_src[r] = INVALID_NODE; sdiv_k[r] = 0u; }

    auto mark_read_gp = [&](uint8_t r) {
        if (r < 16u && (body_gd & (1u << r)) == 0u) va.body_gp_in |= (uint16_t)(1u << r);
    };
    auto mark_read_xmm = [&](uint8_t r) {
        if (r < 16u && (body_xd & (1u << r)) == 0u) va.body_xmm_in |= (uint16_t)(1u << r);
    };

    // Symbolic execution of [body_start .. step_start - 1]
    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
        const IrOp& o = ops[k];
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
                gp[o.r1] = gp[o.r2];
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
                    if (is_rbp_mod(d)) return false;
                    gp[o.r1] = add_node(DK_INV_RBP_64, ET_I64, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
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
                    if (is_rbp_mod(d)) return false;
                    gp[o.r1] = add_node(DK_INV_RBP_32, ET_I32, 0u, INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
                } else {
                    mark_read_gp(o.r2);
                    uint16_t an = gp[o.r2];
                    if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || sc.dag[an].imm != 2ULL) return false;
                    int32_t tot_d = sc.dag[an].disp + (int32_t)(int64_t)o.imm;
                    uint8_t pg = sc.dag[an].r1;
                    PtrGroup& p = sc.pgs[pg];
                    if (p.has_load && tot_d != p.min_disp) p.multi_disp = 1u;
                    if (p.has_store && tot_d != p.first_store_disp) p.multi_disp = 1u;
                    p.has_load = 1u;
                    if (tot_d < p.min_disp) p.min_disp = tot_d;
                    if (tot_d > p.max_disp) p.max_disp = tot_d;
                    gp[o.r1] = add_node(DK_VEC_LOAD, ET_I32, pg, INVALID_NODE, INVALID_NODE, tot_d);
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
                uint16_t an = make_addr(gp[o.r2], gp[idx_r], sc_sh, (int32_t)(int64_t)o.imm);
                if (an == INVALID_NODE) return false;
                gp[o.r1] = an;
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
                if (!is_vector_node(sn)) return false;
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

                // Affine index addition: `(iv + const) + inv_gp`
                if (o.op == IR_ADD_RR32 || o.op == IR_ADD_RR64) {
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
                if (!is_vector_node(sn)) return false;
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
            case IR_MOVQ_XR: {
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (sn != INVALID_NODE && sc.dag[sn].kind == DK_CONST) {
                    xm[o.r1] = add_node(DK_CONST_FP, ET_F64, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[sn].imm);
                } else {
                    return false;
                }
                break;
            }
            case IR_MOVD_XR: {
                mark_read_gp(o.r2);
                uint16_t sn = gp[o.r2];
                if (sn != INVALID_NODE && sc.dag[sn].kind == DK_CONST) {
                    xm[o.r1] = add_node(DK_CONST_FP, ET_F32, 0u, INVALID_NODE, INVALID_NODE, 0, sc.dag[sn].imm & 0xFFFFFFFFULL);
                } else {
                    return false;
                }
                break;
            }
            case IR_MOVSD_XM:
            case IR_MOVSS_XM: {
                uint8_t et = (o.op == IR_MOVSD_XM) ? ET_F64 : ET_F32;
                uint64_t req_sc = (et == ET_F64) ? 3ULL : 2ULL;
                if (o.r2 == RBP) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (is_rbp_mod(d)) return false;
                    xm[o.r1] = add_node((et == ET_F64) ? DK_INV_RBP_F64 : DK_INV_RBP_F32, et, 0u,
                                        INVALID_NODE, INVALID_NODE, 0, (uint64_t)(int64_t)d);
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
                if (o.r1 == RBP) return false;
                mark_read_gp(o.r1);
                mark_read_xmm(o.r2);
                uint8_t et = (o.op == IR_MOVSD_MX) ? ET_F64 : ET_F32;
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
                sc.stores[va.n_stores++] = VecStoreRec{pg, et, tot_d, vn};
                break;
            }
            case IR_MOV_MR32:
            case IR_MOV_MR64: {
                if (o.r1 == RBP) return false;
                mark_read_gp(o.r1);
                mark_read_gp(o.r2);
                uint8_t et = (o.op == IR_MOV_MR64) ? ET_I64 : ET_I32;
                uint64_t req_sc = (et == ET_I64) ? 3ULL : 2ULL;
                uint16_t an = gp[o.r1], vn = gp[o.r2];
                if (an == INVALID_NODE || sc.dag[an].kind != DK_ADDR || sc.dag[an].imm != req_sc) return false;
                if (!is_vec_or_scalar_ok(vn, et)) return false;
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
                sc.stores[va.n_stores++] = VecStoreRec{pg, et, tot_d, vn};
                break;
            }
            default:
                return false;
        }
    }

    if (sp_depth != 0u) return false;
    if (va.n_stores == 0u && !va.has_red) return false;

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

    va.vf = has_8b ? 4u : 8u;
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

    // Compute peak live temporaries inside the body (to see how many YMMs we can dedicate to hoisting constants!)
    // First, conservatively decide which invariant nodes to hoist:
    // - DK_INV_GP, DK_INV_RBP_32, DK_INV_RBP_64 ALWAYS hoisted (only 1 or 2 per loop, e.g. `aik`!)
    // - DK_CONST_FP / DK_CONST / DK_INV_RBP_F64 / DK_INV_RBP_F32 hoisted if used >= 1 time AND we keep >= 6 YMMs free for body!
    uint32_t n_avail_init = (uint32_t)__popc((uint32_t)avail_ymm);
    if (n_avail_init < 3u) return false;

    auto alloc_ymm = [&](uint16_t& mask) -> uint8_t {
        if (mask == 0u) return NO_REG;
        uint8_t r = (uint8_t)(__ffs((int)mask) - 1);
        mask &= (uint16_t)~(1u << r);
        return r;
    };

    // Pass A: hoist invariant scalars used in vector ops (DK_INV_GP, DK_INV_RBP_32/64)
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        DagNode& d = sc.dag[i];
        if (!d.is_needed) continue;
        if (d.kind == DK_INV_GP || d.kind == DK_INV_RBP_32 || d.kind == DK_INV_RBP_64) {
            uint8_t r = alloc_ymm(avail_ymm);
            if (r == NO_REG) return false;
            d.vreg    = r;
            d.hoisted = 1u;
        }
    }
    // Pass B: hoist FP/int constants & invariant RBP floats while keeping ample YMMs for body!
    // Keep >= 6 YMMs free (1 scratch + >= 5 body) when hoisting multi-use constants,
    // and >= 8 YMMs free when hoisting single-use constants (so high-pressure loops like poly_horner never run out!).
    for (int min_uses = 2; min_uses >= 1; min_uses--) {
        int keep_free = (min_uses >= 2) ? 6 : 8;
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

    // Reserve 1 scratch YMM for on-the-fly non-hoisted constants / sdiv_pow2 temp
    uint8_t scratch_ymm = alloc_ymm(avail_ymm);
    if (scratch_ymm == NO_REG) return false;

    // Linear-scan allocate YMMs for all body-computed vector nodes (DK_VEC_LOAD, DK_VEC_OP, DK_VEC_SDIV_POW2)
    uint16_t dyn_mask = avail_ymm;
    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        DagNode& d = sc.dag[i];
        if (!d.is_needed || d.hoisted) continue;
        if (d.kind == DK_VEC_LOAD || d.kind == DK_VEC_OP || d.kind == DK_VEC_SDIV_POW2) {
            // Free operands whose last_use == i BEFORE allocating dst (since AVX2 allows dst == src!)
            // Wait: for VOP_FMADD, dst = third (accumulator), so free after if needed!
            uint8_t dst_r = NO_REG;
            if (d.kind == DK_VEC_OP && d.r1 == VOP_FMADD) {
                if (d.third < va.n_nodes && !sc.dag[d.third].hoisted && sc.dag[d.third].last_use == i) {
                    dst_r = sc.dag[d.third].vreg;
                }
            }
            if (dst_r == NO_REG) {
                // Check if lhs or rhs dies at i -> reuse its reg!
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

            // Release any operand dying at i that wasn't reused as dst_r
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

    // --------------------------------------------------------
    // Emit Preheader:
    //   A. Load exclusive bound into t0 (64-bit properly extended)
    //   B. Check remaining = bound_excl - iv >= VF (and < 2^40) -> else jump to H_tail
    // --------------------------------------------------------
    auto emit_load_excl_bound = [&](uint8_t dst) -> bool {
        if (ld.bound_kind == 0u) {
            int64_t b = ld.bound_imm + (ld.is_inclusive ? 1LL : 0LL);
            if (emit(IR_MOV_RI64, dst, 0u, (uint64_t)b) == UINT32_MAX) return false;
        } else if (ld.bound_kind == 1u) {
            if (ld.is_32bit) {
                if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, dst, ld.bound_reg) == UINT32_MAX) return false;
            } else {
                if (emit(IR_MOV_RR64, dst, ld.bound_reg) == UINT32_MAX) return false;
            }
            if (ld.is_inclusive) {
                if (emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
            }
        } else if (ld.bound_kind == 2u) {
            if (emit(ld.is_unsigned ? IR_MOV_RM32 : IR_MOVSXD_RM, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (ld.is_inclusive) {
                if (emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
            }
        } else {
            if (emit(IR_MOV_RM64, dst, RBP, (uint64_t)ld.bound_imm) == UINT32_MAX) return false;
            if (ld.is_inclusive) {
                if (emit(IR_ADD_RI64, dst, 0u, 1ULL) == UINT32_MAX) return false;
            }
        }
        return true;
    };

    // Properly extend iv into t1 (don't modify iv yet until all guards pass!)
    if (ld.is_32bit) {
        if (emit(ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR, t1, ld.iv_reg) == UINT32_MAX) return false;
    } else {
        if (emit(IR_MOV_RR64, t1, ld.iv_reg) == UINT32_MAX) return false;
    }
    if (!emit_load_excl_bound(t0)) return false;

    if (ld.is_32bit && !ld.is_unsigned) {
        // 32-bit signed values in 64-bit: (bound_excl - iv) cannot overflow 64-bit and is <= 2^32!
        if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_L)) return false;
    } else {
        // If (signed/unsigned) bound_excl <= iv -> goto H_tail
        if (emit(IR_CMP_RR64, t0, t1) == UINT32_MAX) return false;
        if (!emit_jcc_tail(ld.is_unsigned ? CC_BE : CC_LE)) return false;
        if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
        if (emit(IR_CMP_RI64, t0, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_B)) return false;
        if (emit(IR_CMP_RI64, t0, 0u, 0x10000000ULL) == UINT32_MAX) return false;
        if (!emit_jcc_tail(CC_A)) return false;
    }

    // --------------------------------------------------------
    //   C. Materialize all hoisted PtrGroup row pointers!
    // --------------------------------------------------------
    for (uint8_t i = 0u; i < va.n_pgs; i++) {
        const PtrGroup& p = sc.pgs[i];
        if (p.base_kind == PB_GP && p.inv_idx_reg == NO_REG) continue;
        if (p.base_kind == PB_GP) {
            if (emit(IR_MOV_RR64, p.hoist_gp, p.base_reg) == UINT32_MAX) return false;
        } else if (p.base_kind == PB_RBP_MEM) {
            if (emit(IR_MOV_RM64, p.hoist_gp, RBP, (uint64_t)(int64_t)p.base_disp) == UINT32_MAX) return false;
        } else {
            if (emit(IR_LEA, p.hoist_gp, RBP, (uint64_t)(int64_t)p.base_disp) == UINT32_MAX) return false;
        }
        if (p.inv_idx_reg != NO_REG) {
            if (emit(IR_MOVSXD_RR, t0, p.inv_idx_reg) == UINT32_MAX) return false;
            if (emit(IR_LEA_SIB, p.hoist_gp, p.hoist_gp, 0ULL,
                     ((uint32_t)p.scale_shift << 8) | (uint32_t)t0) == UINT32_MAX) return false;
        }
    }

    // --------------------------------------------------------
    //   D. Runtime Non-Overlap Alias Guards for every (store_pg, other_pg) pair!
    //      Same-scale pairs use 1-branch interval check:
    //        (uint64_t)((pa - pb) + D + (a_max - b_min - 1)) < 2*D + (a_max - a_min) + (b_max - b_min) - 1
    //      Mixed-scale pairs use exact 2-branch range check!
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
        for (uint8_t a = 0u; a < va.n_pgs; a++) {
            if (!sc.pgs[a].has_store) continue;
            const PtrGroup& pa = sc.pgs[a];
            for (uint8_t b = 0u; b < va.n_pgs; b++) {
                if (b == a) continue;
                if (b < a && sc.pgs[b].has_store) continue;
                const PtrGroup& pb = sc.pgs[b];

                if (pa.scale_shift == pb.scale_shift) {
                    // 1-branch exact interval non-overlap check!
                    int64_t d_a  = (int64_t)pa.max_disp - (int64_t)pb.min_disp;
                    int64_t d_ab = ((int64_t)pa.max_disp - (int64_t)pa.min_disp) +
                                   ((int64_t)pb.max_disp - (int64_t)pb.min_disp);
                    // t0 = D = (bound_excl - iv) << scale_shift
                    if (!emit_load_excl_bound(t0)) return false;
                    if (emit(ld.is_32bit ? (ld.is_unsigned ? IR_MOV_RR32 : IR_MOVSXD_RR) : IR_MOV_RR64,
                             t1, ld.iv_reg) == UINT32_MAX) return false;
                    if (emit(IR_SUB_RR64, t0, t1) == UINT32_MAX) return false;
                    if (emit(IR_SHL_I64, t0, pa.scale_shift) == UINT32_MAX) return false;
                    // t1 = (pa - pb) + D + (d_a - 1)
                    if (emit(IR_MOV_RR64, t1, pa.hoist_gp) == UINT32_MAX) return false;
                    if (emit(IR_SUB_RR64, t1, pb.hoist_gp) == UINT32_MAX) return false;
                    if (emit(IR_LEA_SIB, t1, t1, (uint64_t)(int64_t)(d_a - 1LL),
                             (uint32_t)t0) == UINT32_MAX) return false;
                    // t0 = 2*D + d_ab - 1
                    if (emit(IR_LEA_SIB, t0, t0, (uint64_t)(int64_t)(d_ab - 1LL),
                             (uint32_t)t0) == UINT32_MAX) return false;
                    if (emit(IR_CMP_RR64, t1, t0) == UINT32_MAX) return false;
                    if (!emit_jcc_tail(CC_B)) return false;
                } else {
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
        if (d.kind == DK_INV_GP) {
            if (et == ET_I64) {
                if (emit(IR_MOVQ_XR, dst_vreg, d.r1) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTQ_YR, dst_vreg, dst_vreg, 0ULL, 0u) != UINT32_MAX;
            } else {
                if (emit(IR_MOVD_XR, dst_vreg, d.r1) == UINT32_MAX) return false;
                return emit(IR_VPBROADCASTD_YR, dst_vreg, dst_vreg, 0ULL, aux128) != UINT32_MAX;
            }
        }
        if (d.kind == DK_CONST || d.kind == DK_CONST_FP) {
            if (d.imm == 0ULL) {
                return emit(IR_VPXOR, dst_vreg, dst_vreg, 0ULL, (uint32_t)dst_vreg | aux128) != UINT32_MAX;
            }
            if (et == ET_F64 || et == ET_I64) {
                if (emit(IR_MOV_RI64, t0, 0u, d.imm) == UINT32_MAX) return false;
                if (emit(IR_MOVQ_XR, dst_vreg, t0) == UINT32_MAX) return false;
                return emit((et == ET_F64) ? IR_VBROADCASTSD_YR : IR_VPBROADCASTQ_YR, dst_vreg, dst_vreg) != UINT32_MAX;
            } else {
                if (emit(IR_MOV_RI32, t0, 0u, d.imm & 0xFFFFFFFFULL) == UINT32_MAX) return false;
                if (emit(IR_MOVD_XR, dst_vreg, t0) == UINT32_MAX) return false;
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
    if (lim_is_imm) {
        lim_imm_val = (ld.bound_imm + (ld.is_inclusive ? 1LL : 0LL)) - (int64_t)va.vf;
        if (lim_imm_val < INT32_MIN || lim_imm_val > INT32_MAX) lim_is_imm = false;
    }
    if (!lim_is_imm) {
        if (!emit_load_excl_bound(t1)) return false;
        if (emit(IR_SUB_RI64, t1, 0u, (uint64_t)va.vf) == UINT32_MAX) return false;
    }

    // --------------------------------------------------------
    //   F. Emit AVX2 Vector Loop Body (L_vec)
    // --------------------------------------------------------
    uint32_t L_vec = out_pos;

    auto resolve_opnd = [&](uint16_t nid, uint8_t req_et, uint8_t& out_vreg) -> bool {
        const DagNode& d = sc.dag[nid];
        if (d.vreg != NO_REG) { out_vreg = d.vreg; return true; }
        // Non-hoisted constant or invariant RBP load: materialize into scratch_ymm
        if (!emit_materialize_scalar_to_ymm(d, scratch_ymm, req_et)) return false;
        out_vreg = scratch_ymm;
        return true;
    };

    for (uint16_t i = 0u; i < va.n_nodes; i++) {
        const DagNode& d = sc.dag[i];
        if (!d.is_needed || d.hoisted) continue;
        bool is_128 = (va.vf == 4u && elem_size_bytes(d.et) == 4u);
        uint32_t aux128 = is_128 ? 0x100u : 0u;
        uint32_t mem128 = is_128 ? 0x10000u : 0u;

        if (d.kind == DK_VEC_LOAD) {
            const PtrGroup& p = sc.pgs[d.r1];
            uint32_t maux = 0x8000u | mem128 | ((uint32_t)p.scale_shift << 8) | (uint32_t)ld.iv_reg;
            uint8_t lop = (d.et == ET_F64) ? IR_VMOVUPD_YM :
                          ((d.et == ET_F32) ? IR_VMOVUPS_YM : IR_VMOVDQU_YM);
            if (emit(lop, d.vreg, p.hoist_gp, (uint64_t)(int64_t)d.disp, maux) == UINT32_MAX) return false;
        } else if (d.kind == DK_VEC_SDIV_POW2) {
            uint8_t s1 = NO_REG;
            if (!resolve_opnd(d.lhs, ET_I32, s1)) return false;
            // Exact signed int32 / 2^k:
            //   scratch = s1 >> 31 (arith); scratch = scratch >>> (32 - k); dst = s1 + scratch; dst = dst >> k (arith)
            if (emit(IR_VPSRAD_I, scratch_ymm, s1, 31ULL, aux128) == UINT32_MAX) return false;
            if (emit(IR_VPSRLD_I, scratch_ymm, scratch_ymm, (uint64_t)(32 - d.disp), aux128) == UINT32_MAX) return false;
            if (emit(IR_VPADDD, d.vreg, s1, 0ULL, (uint32_t)scratch_ymm | aux128) == UINT32_MAX) return false;
            if (emit(IR_VPSRAD_I, d.vreg, d.vreg, (uint64_t)d.disp, aux128) == UINT32_MAX) return false;
        } else if (d.kind == DK_VEC_OP) {
            if (d.r1 == VOP_SHL_I || d.r1 == VOP_SHR_I || d.r1 == VOP_SAR_I) {
                uint8_t s1 = NO_REG;
                if (!resolve_opnd(d.lhs, d.et, s1)) return false;
                uint8_t sop = IR_VPSLLD_I;
                if (d.et == ET_I32) {
                    sop = (d.r1 == VOP_SHL_I) ? IR_VPSLLD_I : ((d.r1 == VOP_SHR_I) ? IR_VPSRLD_I : IR_VPSRAD_I);
                } else {
                    sop = (d.r1 == VOP_SHL_I) ? IR_VPSLLQ_I : IR_VPSRLQ_I;
                }
                if (emit(sop, d.vreg, s1, (uint64_t)(uint8_t)d.disp, aux128) == UINT32_MAX) return false;
            } else if (d.r1 == VOP_FMADD) {
                // d.vreg = lhs * rhs + third
                uint8_t sa = NO_REG, sb = NO_REG, sc_r = NO_REG;
                // Only one operand may need scratch_ymm; bail if >1 unhoisted
                int unhoisted = (sc.dag[d.lhs].vreg == NO_REG ? 1 : 0) +
                                (sc.dag[d.rhs].vreg == NO_REG ? 1 : 0) +
                                (sc.dag[d.third].vreg == NO_REG ? 1 : 0);
                if (unhoisted > 1) return false;
                if (!resolve_opnd(d.lhs, d.et, sa)) return false;
                if (!resolve_opnd(d.rhs, d.et, sb)) return false;
                if (!resolve_opnd(d.third, d.et, sc_r)) return false;
                if (d.vreg != sc_r) {
                    if (emit(IR_VMOVAPD_RR, d.vreg, sc_r, 0ULL, aux128) == UINT32_MAX) return false;
                }
                uint8_t fop = (d.et == ET_F64) ? IR_VFMADD231PD : IR_VFMADD231PS;
                if (emit(fop, d.vreg, sa, 0ULL, (uint32_t)sb | aux128) == UINT32_MAX) return false;
            } else {
                // Binary op: check at most one operand uses scratch_ymm
                if (sc.dag[d.lhs].vreg == NO_REG && sc.dag[d.rhs].vreg == NO_REG) return false;
                uint8_t s1 = NO_REG, s2 = NO_REG;
                if (!resolve_opnd(d.lhs, d.et, s1)) return false;
                if (!resolve_opnd(d.rhs, d.et, s2)) return false;
                uint8_t vop_ir = IR_NOP;
                if (d.et == ET_F64) {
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
                    if (d.r1 == VOP_ADD) vop_ir = IR_VPADDD;
                    else if (d.r1 == VOP_SUB) vop_ir = IR_VPSUBD;
                    else if (d.r1 == VOP_MUL) vop_ir = IR_VPMULLD;
                    else if (d.r1 == VOP_AND) vop_ir = IR_VPAND;
                    else if (d.r1 == VOP_OR)  vop_ir = IR_VPOR;
                    else if (d.r1 == VOP_XOR) vop_ir = IR_VPXOR;
                } else if (d.et == ET_I64) {
                    if (d.r1 == VOP_ADD) vop_ir = IR_VPADDQ;
                    else if (d.r1 == VOP_SUB) vop_ir = IR_VPSUBQ;
                    else if (d.r1 == VOP_AND) vop_ir = IR_VPAND;
                    else if (d.r1 == VOP_OR)  vop_ir = IR_VPOR;
                    else if (d.r1 == VOP_XOR) vop_ir = IR_VPXOR;
                }
                if (vop_ir == IR_NOP) return false;
                if (emit(vop_ir, d.vreg, s1, 0ULL, (uint32_t)s2 | aux128) == UINT32_MAX) return false;
            }
        }
    }

    // Emit stores
    for (uint8_t s = 0u; s < va.n_stores; s++) {
        const VecStoreRec& sr = sc.stores[s];
        const PtrGroup& p = sc.pgs[sr.ptr_group];
        bool is_128 = (va.vf == 4u && elem_size_bytes(sr.et) == 4u);
        uint32_t mem128 = is_128 ? 0x10000u : 0u;
        uint8_t sv = NO_REG;
        if (!resolve_opnd(sr.val_node, sr.et, sv)) return false;
        uint32_t maux = 0x8000u | mem128 | ((uint32_t)p.scale_shift << 8) | (uint32_t)ld.iv_reg;
        uint8_t sop = (sr.et == ET_F64) ? IR_VMOVUPD_MY :
                      ((sr.et == ET_F32) ? IR_VMOVUPS_MY : IR_VMOVDQU_MY);
        if (emit(sop, p.hoist_gp, sv, (uint64_t)(int64_t)sr.disp, maux) == UINT32_MAX) return false;
    }

    // Emit reduction accumulate
    if (va.has_red) {
        uint8_t rv = NO_REG;
        if (!resolve_opnd(va.red_val_node, va.red_et, rv)) return false;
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

    // --------------------------------------------------------
    //   G. Post-Loop Horizontal Reduction (if integer reduction) + VZEROUPPER!
    // --------------------------------------------------------
    if (va.has_red) {
        bool is_128 = (va.vf == 4u && va.red_et == ET_I32);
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
            if (emit(IR_MOVD_RX, t0, red_ymm) == UINT32_MAX) return false;
            if (emit((va.red_op == VOP_XOR) ? IR_XOR_RR32 : IR_ADD_RR32, va.red_reg, t0) == UINT32_MAX) return false;
        } else {
            if (emit(IR_MOVQ_RX, t0, red_ymm) == UINT32_MAX) return false;
            if (emit((va.red_op == VOP_XOR) ? IR_XOR_RR64 : IR_ADD_RR64, va.red_reg, t0) == UINT32_MAX) return false;
        }
    }

    if (emit_loop_vzeroupper) {
        if (emit(IR_VZEROUPPER) == UINT32_MAX) return false;
    }
    return true;
}

// ============================================================
// Scalar FP64 VEX-SIB Load Folding + ADDSD/MOVSD Copy Folding (+ -Ofast FMA!)
// ============================================================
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
// Main GPU Auto-Vectorizer Kernel (32-lane warp cooperative)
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
    SimdWorkerScratch* __restrict__ d_wscr)
{
    uint32_t lane  = threadIdx.x & 31u;
    uint32_t g_wid = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);
    SimdWorkerScratch& sc = d_wscr[g_wid];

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
        if (!env_wants_simd(cfl)) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 12u || n > MAX_SIMD_IR_OPS) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        // 32-lane warp pre-filter: check hazards, legacy SSE presence & backward branches!
        uint32_t my_haz = 0u, my_back = 0u, my_sse = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                (op == IR_LEA && ops[i].r2 == 255u) || (op == IR_CALL_R64 && ops[i].r2 == 1u) ||
                op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET) {
                my_haz = 1u;
            }
            if ((op == IR_JMP || op == IR_JCC) && (uint32_t)ops[i].imm < i) {
                my_back = 1u;
            }
            if (op >= IR_MOVSD_RR && op <= IR_CVTTSS2SI64) {
                my_sse = 1u;
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_haz != 0u) != 0) continue;
        if (__any_sync(0xFFFFFFFFu, my_back != 0u) == 0) continue;
        bool func_has_legacy_sse = (__any_sync(0xFFFFFFFFu, my_sse != 0u) != 0);

        // Copy function into per-warp global scratch (32-lane coalesced!)
        for (uint32_t i = lane; i < n; i += 32u) sc.work[i] = ops[i];
        __syncwarp();

        uint32_t cur_n = n;
        uint32_t any_modified = 0u;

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

        // Up to MAX_VEC_LOOPS vectorization iterations per function
        for (uint32_t viter = 0u; viter < MAX_VEC_LOOPS; viter++) {
            uint32_t did_vec = 0u;
            uint32_t new_n = cur_n;

            if (lane == 0u) {
                uint32_t num_bbs = 0u;
                bool liv_ready = false;
                bool liv_ok    = true;
                for (uint32_t B = 6u; B < cur_n; B++) {
                    if (sc.work[B].op != IR_JMP || (uint32_t)sc.work[B].imm >= B) continue;
                    LoopDesc& ld = sc.cur_ld;
                    if (!match_1x_counted_loop(sc.work, cur_n, B, ld)) continue;

                    VecAnalysis& va = *reinterpret_cast<VecAnalysis*>(sc.pad_va);
                    if (!build_vec_dag(sc.work, ld, cfl, sc, va)) continue;

                    if (!liv_ready) {
                        liv_ok    = compute_bb_liveness(sc.work, cur_n, ret_gp, ret_xmm, sc, num_bbs);
                        liv_ready = true;
                    }
                    if (!liv_ok) break;

                    uint16_t exit_bb  = sc.bb_of[ld.exit_tgt];
                    uint16_t exit_lg  = sc.bb_in_gp[exit_bb];
                    uint16_t exit_lx  = sc.bb_in_xmm[exit_bb];

                    // Build rewritten function in sc.out_buf!
                    // 1. Copy prefix [0 .. replace_start - 1]
                    uint32_t out_p = 0u;
                    bool fit = (ld.replace_start < MAX_SIMD_IR_OPS);
                    if (fit) {
                        for (uint32_t i = 0u; i < ld.replace_start; i++) {
                            sc.old_to_new[i] = (uint16_t)out_p;
                            sc.out_buf[out_p++] = sc.work[i];
                        }
                    }
                    uint32_t vec_prehdr_pos = out_p;
                    uint32_t n_tail_p = 0u;

                    if (fit && emit_vectorized_loop(ld, va, fm.used_callee_mask, exit_lg, exit_lx,
                                                    true,
                                                    sc, out_p, MAX_SIMD_IR_OPS - (cur_n - ld.H) - 4u,
                                                    sc.tail_patches, n_tail_p)) {
                        uint32_t tail_new_pos = out_p;
                        // Map replaced region [replace_start .. replace_end - 1] -> vec_prehdr_pos
                        if (ld.is_case_b) {
                            for (uint32_t i = ld.replace_start; i < ld.replace_end; i++) {
                                sc.old_to_new[i] = (uint16_t)vec_prehdr_pos;
                            }
                            sc.old_to_new[ld.H] = (uint16_t)tail_new_pos;
                        } else {
                            // Case A: external jumps to H enter vec_prehdr_pos; tail backedge explicitly set to tail_new_pos!
                            sc.old_to_new[ld.H] = (uint16_t)vec_prehdr_pos;
                        }

                        // Patch vector guard / alias jumps to tail_new_pos
                        for (uint32_t p = 0u; p < n_tail_p; p++) {
                            sc.out_buf[sc.tail_patches[p]].imm = (uint64_t)tail_new_pos;
                        }

                        // Copy tail & suffix [H .. cur_n - 1]
                        uint32_t tail_back_new = UINT32_MAX;
                        for (uint32_t i = ld.H; i < cur_n; i++) {
                            if (i != ld.H) sc.old_to_new[i] = (uint16_t)out_p;
                            if (i == ld.B) tail_back_new = out_p;
                            sc.out_buf[out_p++] = sc.work[i];
                        }
                        sc.old_to_new[cur_n] = (uint16_t)out_p;

                        // Remap branches in copied prefix [0 .. vec_prehdr_pos - 1] and suffix [tail_new_pos .. out_p - 1]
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
            }

            did_vec = __shfl_sync(0xFFFFFFFFu, did_vec, 0);
            new_n   = __shfl_sync(0xFFFFFFFFu, new_n, 0);
            if (!did_vec) break;

            // Copy sc.out_buf -> sc.work in 32-lane parallel and refresh branch targets
            for (uint32_t i = lane; i < new_n; i += 32u) sc.work[i] = sc.out_buf[i];
            __syncwarp();
            refresh_branch_targets(sc.work, new_n, lane);
            cur_n = new_n;
            any_modified = 1u;
        }

        // Run fast scalar FP64 VEX-SIB load & ADDSD/MOVSD peephole (+ -Ofast FMA) (2 passes, only if function uses scalar FP!)
        uint32_t did_peep = 0u;
        if (lane == 0u && func_has_legacy_sse) {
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
        did_peep = __shfl_sync(0xFFFFFFFFu, did_peep, 0);
        cur_n    = __shfl_sync(0xFFFFFFFFu, cur_n, 0);
        if (did_peep) {
            refresh_branch_targets(sc.work, cur_n, lane);
            any_modified = 1u;
        }

        if (!any_modified) continue;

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
        if (lane == 0u) {
            d_meta[jid].ir_off = dst_off;
            d_meta[jid].ir_len = cur_n;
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
    const uint32_t* d_icf_canon)
{
    if (num_jobs == 0u) return;
    if (wave_compile_flags != 0u && !env_wants_simd(wave_compile_flags)) return;

    uint32_t active_warps = (num_jobs < NUM_WORK_WARPS) ? num_jobs : NUM_WORK_WARPS;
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
    std::call_once(s_simd_once, []() { gpu_prefer_max_l1(k_ir_opt_simd); });
    k_ir_opt_simd<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_w);

    if (d_icf_canon != nullptr && num_jobs > 1u) {
        k_sync_icf_dups_simd<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta);
    }
}

} // namespace arch_d
