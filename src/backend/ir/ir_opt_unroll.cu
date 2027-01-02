#include "backend/ir/ir_opt_unroll.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t MAX_OPT_IR_OPS    = 4096u;
static constexpr uint32_t MAX_LIV_BBS       = 256u;
static constexpr uint32_t MAX_WSC_LIV_BBS   = 1024u;
static constexpr uint32_t UNROLL_MAX_IR_OPS = 3600u;
static constexpr uint32_t MAX_FULL_TRIPS    = 16u;
static constexpr uint32_t MAX_FULL_BODY_OPS = 256u;
static constexpr uint32_t MAX_RT4_BODY_OPS  = 64u;
static constexpr uint32_t MAX_RT2_BODY_OPS  = 240u;
static constexpr uint32_t WARPS_PER_BLOCK   = 4u;
static constexpr uint32_t BLOCK_THREADS     = WARPS_PER_BLOCK * 32u;
static constexpr uint32_t SLOT_HT_CAP       = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS   = 192u;
static constexpr uint32_t MAX_SKIP_HDRS     = 16u;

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

__device__ __forceinline__ bool env_wants_unroll(uint32_t cfl) {
    return cf_opt_level(cfl) >= 3u &&
           (cfl & CF_NO_UNROLL_LOOPS) == 0u &&
           !cf_is_opt_size(cfl) &&
           (cfl & CF_SYNTAX_ONLY) == 0u;
}

struct UnrollSimpleIvLoop {
    uint32_t hdr, body_start, latch;
    int32_t  iv_disp;
    uint8_t  has_const_bound;
    int32_t  const_bound;
    uint8_t  is_le;
    uint8_t  is_unrolled_main;
    uint16_t store_cnt;
};

// ============================================================
// Per-Warp Global Scratch Buffer (~135 KB/warp, L1-cached)
// ============================================================
struct alignas(16) UnrollWorkerScratch {
    IrOp     buf[MAX_OPT_IR_OPS];
    uint16_t idx_map[MAX_OPT_IR_OPS + 1u];
    uint16_t live_gp[MAX_OPT_IR_OPS + 1u];
    uint16_t live_xmm[MAX_OPT_IR_OPS + 1u];
    uint8_t  live_fl[MAX_OPT_IR_OPS + 1u];
    uint16_t op_gu[MAX_OPT_IR_OPS];
    uint16_t op_gd[MAX_OPT_IR_OPS];
    uint16_t op_xu[MAX_OPT_IR_OPS];
    uint16_t op_xd[MAX_OPT_IR_OPS];
    uint8_t  op_fl[MAX_OPT_IR_OPS];
    uint16_t bb_of[MAX_OPT_IR_OPS];
    int8_t   sp_arr[MAX_OPT_IR_OPS + 1u];
    uint16_t wliv_bb_start[MAX_WSC_LIV_BBS];
    uint16_t wliv_use_gp[MAX_WSC_LIV_BBS];
    uint16_t wliv_def_gp[MAX_WSC_LIV_BBS];
    uint16_t wliv_in_gp[MAX_WSC_LIV_BBS];
    uint16_t wliv_use_xmm[MAX_WSC_LIV_BBS];
    uint16_t wliv_def_xmm[MAX_WSC_LIV_BBS];
    uint16_t wliv_in_xmm[MAX_WSC_LIV_BBS];
    uint16_t wliv_succ0[MAX_WSC_LIV_BBS];
    uint16_t wliv_succ1[MAX_WSC_LIV_BBS];
    uint8_t  wliv_exit_fl[MAX_WSC_LIV_BBS];
    uint8_t  wliv_fl_bits[MAX_WSC_LIV_BBS];
    uint16_t ck_ug[32];
    uint16_t ck_dg[32];
    uint16_t ck_ux[32];
    uint16_t ck_dx[32];
    uint8_t  ck_uf[32];
    uint8_t  ck_df[32];
    uint16_t jmp_src[512];
    uint16_t jmp_tgt[512];
    uint16_t cand_latches[256];
    uint32_t n_jmps;
    uint32_t jmp_ovf;
    uint8_t  slot_nonneg[SLOT_HT_CAP];
    uint16_t slot_copy_src[SLOT_HT_CAP];
    UnrollSimpleIvLoop iv_loops[32];
};

struct UnrollLivBbSmem {
    uint16_t bb_start[MAX_LIV_BBS];
    uint16_t use_gp[MAX_LIV_BBS];
    uint16_t def_gp[MAX_LIV_BBS];
    uint16_t in_gp[MAX_LIV_BBS];
    uint16_t use_xmm[MAX_LIV_BBS];
    uint16_t def_xmm[MAX_LIV_BBS];
    uint16_t in_xmm[MAX_LIV_BBS];
    uint8_t  succ0[MAX_LIV_BBS];
    uint8_t  succ1[MAX_LIV_BBS];
    uint8_t  exit_fl[MAX_LIV_BBS];
    uint8_t  fl_bits[MAX_LIV_BBS];
};

// Compact Per-Warp SMEM (~11.0 KB/warp -> 44 KB/block at 4 warps/block)
struct UnrollWarpSmem {
    int32_t  ht_disp[SLOT_HT_CAP];
    uint32_t ht_ls[SLOT_HT_CAP];    // low 16b=loads, high 16b=stores (32-lane atomicAdd)
    uint32_t ht_meta[SLOT_HT_CAP];  // bits[7:0]=flags, bits[15:8]=width_mask (32-lane atomicOr)
    uint8_t  ht_width[SLOT_HT_CAP];
    uint8_t  ht_flags[SLOT_HT_CAP]; // bit0=escaped/overlap/mixed, bit1=has_load, bit2=has_store
    uint8_t  ht_used[MAX_CLEAN_SLOTS];
    uint16_t ht_loads[SLOT_HT_CAP];
    uint16_t ht_stores[SLOT_HT_CAP];
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;

    // Intra-BB constant & RBP-offset provenance for post-unroll stack-array scalarization
    uint64_t c_val[16];
    int32_t  p_disp[16];
    uint32_t p_aux[16];
    uint8_t  c_valid[16];
    uint8_t  p_valid[16];

    uint64_t stk_val[16];
    int32_t  stk_disp[16];
    uint32_t stk_aux[16];
    uint32_t stk_push_idx[16];
    uint8_t  stk_kind[16]; // 0=unknown, 1=const, 2=rbp_ptr

    // Full-unroll exact simulated per-iteration IV values & runtime-unroll visited headers
    uint64_t iter_vals[MAX_FULL_TRIPS];
    uint32_t skip_hdrs[MAX_SKIP_HDRS];
    uint32_t n_skip_hdrs;
    int32_t  unrolled_s32_iv[8];
    uint32_t n_unrolled_s32_iv;

    UnrollLivBbSmem liv;
};

static_assert(sizeof(UnrollWarpSmem) * WARPS_PER_BLOCK <= 48000u, "UnrollWarpSmem must fit 48KB SMEM");

// ============================================================
// Exact x86-64 / SSE2 Register & EFLAGS Use-Def Analyzer
// ============================================================
struct OpEffects {
    uint16_t gu;
    uint16_t gd;
    uint16_t xu;
    uint16_t xd;
    uint8_t  fl; // bit0=writes_flags, bit1=reads_flags, bit2=is_pure_reg_def
};

__constant__ uint32_t c_unr_eff_lut[256];

static void build_unr_eff_lut(uint32_t lut[256]) {
    constexpr uint32_t GU_R1   = 1u << 0;
    constexpr uint32_t GU_R2   = 1u << 1;
    constexpr uint32_t GU_RSP  = 1u << 2;
    constexpr uint32_t GU_RCX  = 1u << 3;
    constexpr uint32_t GU_RAX  = 1u << 4;
    constexpr uint32_t GU_RDX  = 1u << 5;
    constexpr uint32_t GD_R1   = 1u << 6;
    constexpr uint32_t GD_R2   = 1u << 7;
    constexpr uint32_t GD_RSP  = 1u << 8;
    constexpr uint32_t GD_RAX  = 1u << 9;
    constexpr uint32_t GD_RDX  = 1u << 10;
    constexpr uint32_t XU_R1   = 1u << 11;
    constexpr uint32_t XU_R2   = 1u << 12;
    constexpr uint32_t XD_R1   = 1u << 13;
    constexpr uint32_t FL_W    = 1u << 14;
    constexpr uint32_t FL_R    = 1u << 15;
    constexpr uint32_t FL_PG1  = 1u << 16;
    constexpr uint32_t FL_PG2  = 1u << 17;
    constexpr uint32_t FL_PX1  = 1u << 18;
    constexpr uint32_t FL_P4   = 1u << 19;
    auto SP = [](uint32_t s) -> uint32_t { return s << 24; };

    for (int i = 0; i < 256; i++) lut[i] = SP(7u);

    lut[IR_NOP] = 0u; lut[IR_ASM_BARRIER] = 0u; lut[IR_CLABEL] = 0u;
    lut[IR_MFENCE] = 0u; lut[IR_UD2] = 0u; lut[IR_RET] = 0u; lut[IR_JMP] = 0u;
    lut[IR_JCC] = FL_R;
    lut[IR_PUSH] = GU_R1 | GU_RSP | GD_RSP;
    lut[IR_POP]  = GU_RSP | GD_R1 | GD_RSP;

    uint32_t mov_rr = GU_R2 | GD_R1 | FL_PG1;
    lut[IR_MOV_RR64] = mov_rr; lut[IR_MOV_RR32] = mov_rr;
    lut[IR_MOVSX_RR8] = mov_rr; lut[IR_MOVZX_RR8] = mov_rr;
    lut[IR_MOVSX_RR16] = mov_rr; lut[IR_MOVZX_RR16] = mov_rr;
    lut[IR_MOVSXD_RR] = mov_rr;

    lut[IR_MOV_RI64] = SP(3u); lut[IR_MOV_RI32] = SP(3u);

    uint32_t mov_rm = GU_R2 | GD_R1;
    lut[IR_MOV_RM64] = mov_rm; lut[IR_MOV_RM32] = mov_rm;
    lut[IR_MOVSXD_RM] = mov_rm; lut[IR_MOVSX_RM8] = mov_rm; lut[IR_MOVZX_RM8] = mov_rm;
    lut[IR_MOVSX_RM16] = mov_rm; lut[IR_MOVZX_RM16] = mov_rm;

    uint32_t mov_mr = GU_R1 | GU_R2;
    lut[IR_MOV_MR64] = mov_mr; lut[IR_MOV_MR32] = mov_mr;
    lut[IR_MOV_MR16] = mov_mr; lut[IR_MOV_MR8] = mov_mr;

    lut[IR_LEA] = SP(4u);
    lut[IR_LEA_SIB] = SP(5u);
    lut[IR_LEA_RIP_RELOC] = GD_R1 | FL_PG1;
    lut[IR_MOV_SYM_32S]   = GD_R1 | FL_PG1;
    lut[IR_MOV_RIP_GOT]   = GD_R1;

    uint32_t alu_rr = GU_R1 | GU_R2 | GD_R1 | FL_W | FL_PG1;
    lut[IR_ADD_RR64] = alu_rr; lut[IR_SUB_RR64] = alu_rr; lut[IR_AND_RR64] = alu_rr;
    lut[IR_OR_RR64] = alu_rr;  lut[IR_IMUL_RR64] = alu_rr;
    lut[IR_ADD_RR32] = alu_rr; lut[IR_SUB_RR32] = alu_rr; lut[IR_AND_RR32] = alu_rr;
    lut[IR_OR_RR32] = alu_rr;  lut[IR_IMUL_RR32] = alu_rr;
    lut[IR_BSR32] = alu_rr; lut[IR_BSR64] = alu_rr; lut[IR_BSF32] = alu_rr; lut[IR_BSF64] = alu_rr;

    lut[IR_XOR_RR64] = SP(1u); lut[IR_XOR_RR32] = SP(1u);

    uint32_t cmp_rr = GU_R1 | GU_R2 | FL_W;
    lut[IR_CMP_RR64] = cmp_rr; lut[IR_TEST_RR64] = cmp_rr;
    lut[IR_CMP_RR32] = cmp_rr; lut[IR_TEST_RR32] = cmp_rr;

    uint32_t alu_ri = GU_R1 | GD_R1 | FL_W | FL_PG1;
    lut[IR_ADD_RI64] = alu_ri; lut[IR_OR_RI64] = alu_ri; lut[IR_AND_RI64] = alu_ri;
    lut[IR_SUB_RI64] = alu_ri; lut[IR_XOR_RI64] = alu_ri;
    lut[IR_ADD_RI32] = alu_ri; lut[IR_OR_RI32] = alu_ri; lut[IR_AND_RI32] = alu_ri;
    lut[IR_SUB_RI32] = alu_ri; lut[IR_XOR_RI32] = alu_ri;
    lut[IR_NEG64] = alu_ri; lut[IR_NEG32] = alu_ri;
    lut[IR_SHL_I64] = alu_ri; lut[IR_SHR_I64] = alu_ri; lut[IR_SAR_I64] = alu_ri;
    lut[IR_SHL_I32] = alu_ri; lut[IR_SHR_I32] = alu_ri; lut[IR_SAR_I32] = alu_ri;
    lut[IR_ROL_I64] = alu_ri; lut[IR_ROR_I64] = alu_ri; lut[IR_ROL_I32] = alu_ri; lut[IR_ROR_I32] = alu_ri;

    lut[IR_CMP_RI64] = GU_R1 | FL_W;
    lut[IR_CMP_RI32] = GU_R1 | FL_W;

    uint32_t rri = GU_R2 | GD_R1 | FL_W | FL_PG1;
    lut[IR_IMUL_RRI64] = rri; lut[IR_IMUL_RRI32] = rri;
    lut[IR_POPCNT32] = rri;   lut[IR_POPCNT64] = rri;

    lut[IR_CQO] = GU_RAX | GD_RDX | FL_P4;
    lut[IR_CDQ] = GU_RAX | GD_RDX | FL_P4;

    uint32_t div_op = GU_R1 | GU_RAX | GU_RDX | GD_RAX | GD_RDX | FL_W;
    lut[IR_IDIV64] = div_op; lut[IR_DIV64] = div_op; lut[IR_IDIV32] = div_op; lut[IR_DIV32] = div_op;

    uint32_t mul_op = GU_R1 | GU_RAX | GD_RAX | GD_RDX | FL_W | FL_P4;
    lut[IR_MUL64] = mul_op; lut[IR_IMUL64] = mul_op;

    uint32_t u_pure = GU_R1 | GD_R1 | FL_PG1;
    lut[IR_NOT64] = u_pure; lut[IR_NOT32] = u_pure; lut[IR_BSWAP32] = u_pure; lut[IR_BSWAP64] = u_pure;

    uint32_t sh_cl = GU_R1 | GU_RCX | GD_R1 | FL_W | FL_PG1;
    lut[IR_SHL_CL64] = sh_cl; lut[IR_SHR_CL64] = sh_cl; lut[IR_SAR_CL64] = sh_cl;
    lut[IR_SHL_CL32] = sh_cl; lut[IR_SHR_CL32] = sh_cl; lut[IR_SAR_CL32] = sh_cl;
    lut[IR_ROL_CL64] = sh_cl; lut[IR_ROR_CL64] = sh_cl; lut[IR_ROL_CL32] = sh_cl; lut[IR_ROR_CL32] = sh_cl;

    lut[IR_CMOVCC64] = GU_R1 | GU_R2 | GD_R1 | FL_R | FL_PG1;
    lut[IR_CMOVCC32] = GU_R1 | GU_R2 | GD_R1 | FL_R | FL_PG1;
    lut[IR_SETCC]    = GD_R2 | FL_R | FL_PG2;

    lut[IR_CALL_SYM] = SP(6u); lut[IR_CALL_R64] = SP(6u);

    uint32_t x_rr = XU_R2 | XD_R1 | FL_PX1;
    lut[IR_MOVSD_RR] = x_rr; lut[IR_MOVSS_RR] = x_rr; lut[IR_CVTSS2SD] = x_rr; lut[IR_CVTSD2SS] = x_rr;
    lut[IR_MOVSD_XM] = GU_R2 | XD_R1; lut[IR_MOVSS_XM] = GU_R2 | XD_R1;
    lut[IR_MOVSD_MX] = GU_R1 | XU_R2; lut[IR_MOVSS_MX] = GU_R1 | XU_R2;

    uint32_t x_gr = GU_R2 | XD_R1 | FL_PX1;
    lut[IR_MOVQ_XR] = x_gr; lut[IR_MOVD_XR] = x_gr; lut[IR_CVTSI2SD64] = x_gr; lut[IR_CVTSI2SS64] = x_gr;

    uint32_t g_xr = XU_R2 | GD_R1 | FL_PG1;
    lut[IR_MOVQ_RX] = g_xr; lut[IR_MOVD_RX] = g_xr; lut[IR_CVTTSD2SI64] = g_xr; lut[IR_CVTTSS2SI64] = g_xr;

    uint32_t x_alu = XU_R1 | XU_R2 | XD_R1 | FL_PX1;
    lut[IR_ADDSD] = x_alu; lut[IR_SUBSD] = x_alu; lut[IR_MULSD] = x_alu; lut[IR_DIVSD] = x_alu;
    lut[IR_ADDSS] = x_alu; lut[IR_SUBSS] = x_alu; lut[IR_MULSS] = x_alu; lut[IR_DIVSS] = x_alu;
    lut[IR_UCOMISD] = XU_R1 | XU_R2 | FL_W; lut[IR_UCOMISS] = XU_R1 | XU_R2 | FL_W;
    lut[IR_PXOR_XX] = SP(2u);

    lut[IR_XCHG_MR]         = GU_R1 | GU_R2 | GD_R1;
    lut[IR_LOCK_XADD_MR]    = GU_R1 | GU_R2 | GD_R1 | FL_W;
    lut[IR_LOCK_CMPXCHG_MR] = GU_R1 | GU_R2 | GU_RAX | GD_RAX | FL_W;
    lut[IR_LEA_TLS]         = GD_R1 | GD_RAX | FL_W;
}

__device__ __noinline__ OpEffects ir_op_reg_effects(const IrOp& o) {
    OpEffects e{0u, 0u, 0u, 0u, 0u};

    auto gbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto xbit = [](uint8_t r) -> uint16_t { return (r < 16u) ? (uint16_t)(1u << r) : 0u; };
    auto pure_gp = [](uint8_t r) -> uint8_t { return (r < 16u && r != RSP && r != RBP) ? 4u : 0u; };

    switch (o.op) {
        case IR_NOP:
        case IR_ASM_BARRIER:
        case IR_CLABEL:
        case IR_MFENCE:
        case IR_UD2:
        case IR_RET:
            break;
        case IR_LEAVE:
            e.gu = gbit(RBP);
            e.gd = gbit(RSP) | gbit(RBP);
            break;
        case IR_PROLOGUE_SUB_RSP:
            e.gu = gbit(RSP) | gbit(RBP);
            e.gd = gbit(RSP) | (o.r2 ? gbit(R11) : 0u);
            if (o.imm != 0ULL || o.aux > 16u) e.fl |= 1u;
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
            e.fl = pure_gp(o.r1);
            break;
        case IR_MOV_RI64:
        case IR_MOV_RI32:
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(pure_gp(o.r1) | (o.imm == 0ULL ? 1u : 0u));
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
            if (o.r2 == 255u) {
                e.gd = gbit(o.r1);
                e.fl = pure_gp(o.r1);
            } else {
                e.gu = gbit(o.r2);
                e.gd = gbit(o.r1);
                // NEVER delete ParseIR's volatile/_Atomic sentinel `IR_LEA R11, RBP`!
                if (!(o.r1 == R11 && o.r2 == RBP)) e.fl = pure_gp(o.r1);
            }
            break;
        case IR_LEA_RIP_RELOC:
        case IR_MOV_SYM_32S:
            e.gd = gbit(o.r1);
            e.fl = pure_gp(o.r1);
            break;
        case IR_MOV_RIP_GOT:
            e.gd = gbit(o.r1);
            break;
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_IMUL_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_IMUL_RR32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_XOR_RR64:
        case IR_XOR_RR32:
            e.gu = (o.r1 == o.r2) ? 0u : (uint16_t)(gbit(o.r1) | gbit(o.r2));
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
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
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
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
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_CQO:
        case IR_CDQ:
            e.gu = gbit(RAX);
            e.gd = gbit(RDX);
            e.fl = 4u;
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
            e.fl = 5u;
            break;
        case IR_NEG64: case IR_NEG32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_NOT64: case IR_NOT32:
        case IR_BSWAP32: case IR_BSWAP64:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = pure_gp(o.r1);
            break;
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
            e.gu = gbit(o.r1) | gbit(RCX);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
            e.gu = gbit(o.r1);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_CMOVCC64:
        case IR_CMOVCC32:
            e.gu = gbit(o.r1) | gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(2u | pure_gp(o.r1));
            break;
        case IR_LEA_SIB:
            e.gu = ((o.r2 < 16u) ? gbit(o.r2) : 0u) | gbit((uint8_t)(o.aux & 0xFFu));
            e.gd = gbit(o.r1);
            e.fl = pure_gp(o.r1);
            break;
        case IR_SETCC:
            e.gd = gbit(o.r2);
            e.fl = (uint8_t)(2u | pure_gp(o.r2));
            break;
        case IR_JMP:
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
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_POPCNT32: case IR_POPCNT64:
            e.gu = gbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = (uint8_t)(1u | pure_gp(o.r1));
            break;
        case IR_MOVSD_RR: case IR_MOVSS_RR:
        case IR_CVTSS2SD: case IR_CVTSD2SS:
            e.xu = xbit(o.r2);
            e.xd = xbit(o.r1);
            e.fl = (o.r1 < 16u) ? 4u : 0u;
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
            e.fl = (o.r1 < 16u) ? 4u : 0u;
            break;
        case IR_MOVQ_RX: case IR_MOVD_RX:
        case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
            e.xu = xbit(o.r2);
            e.gd = gbit(o.r1);
            e.fl = pure_gp(o.r1);
            break;
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.xd = xbit(o.r1);
            e.fl = (o.r1 < 16u) ? 4u : 0u;
            break;
        case IR_UCOMISD: case IR_UCOMISS:
            e.xu = xbit(o.r1) | xbit(o.r2);
            e.fl = 1u;
            break;
        case IR_PXOR_XX:
            e.xu = (o.r1 == o.r2) ? 0u : (uint16_t)(xbit(o.r1) | xbit(o.r2));
            e.xd = xbit(o.r1);
            e.fl = (o.r1 < 16u) ? 4u : 0u;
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
            e.gu = 0xFFFFu; e.xu = 0xFFFFu; e.fl = 3u;
            break;
    }
    return e;
}

__device__ __forceinline__ OpEffects ir_op_reg_effects_lut(const IrOp& o) {
    uint32_t m = c_unr_eff_lut[o.op];
    uint32_t sp = m >> 24;
    uint16_t b1 = (o.r1 < 16u) ? (uint16_t)(1u << o.r1) : 0u;
    uint16_t b2 = (o.r2 < 16u) ? (uint16_t)(1u << o.r2) : 0u;
    uint8_t pg1 = (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) ? 4u : 0u;
    if (sp == 0u) {
        OpEffects e{0u, 0u, 0u, 0u, 0u};
        uint16_t gu = 0u, gd = 0u, xu = 0u, xd = 0u;
        uint8_t fl = 0u;
        if (m & (1u << 0))  gu |= b1;
        if (m & (1u << 1))  gu |= b2;
        if (m & (1u << 2))  gu |= (uint16_t)(1u << RSP);
        if (m & (1u << 3))  gu |= (uint16_t)(1u << RCX);
        if (m & (1u << 4))  gu |= (uint16_t)(1u << RAX);
        if (m & (1u << 5))  gu |= (uint16_t)(1u << RDX);
        if (m & (1u << 6))  gd |= b1;
        if (m & (1u << 7))  gd |= b2;
        if (m & (1u << 8))  gd |= (uint16_t)(1u << RSP);
        if (m & (1u << 9))  gd |= (uint16_t)(1u << RAX);
        if (m & (1u << 10)) gd |= (uint16_t)(1u << RDX);
        if (m & (1u << 11)) xu |= b1;
        if (m & (1u << 12)) xu |= b2;
        if (m & (1u << 13)) xd |= b1;
        if (m & (1u << 14)) fl |= 1u;
        if (m & (1u << 15)) fl |= 2u;
        if (m & (1u << 16)) fl |= pg1;
        if (m & (1u << 17)) fl |= (o.r2 < 16u && o.r2 != RSP && o.r2 != RBP) ? 4u : 0u;
        if (m & (1u << 18)) fl |= (o.r1 < 16u) ? 4u : 0u;
        if (m & (1u << 19)) fl |= 4u;
        e.gu = gu; e.gd = gd; e.xu = xu; e.xd = xd; e.fl = fl;
        return e;
    }
    if (sp == 1u) {
        return OpEffects{(o.r1 == o.r2) ? (uint16_t)0u : (uint16_t)(b1 | b2), b1, 0u, 0u, (uint8_t)(1u | pg1)};
    }
    if (sp == 2u) {
        return OpEffects{0u, 0u, (o.r1 == o.r2) ? (uint16_t)0u : (uint16_t)(b1 | b2), b1, (o.r1 < 16u) ? (uint8_t)4u : (uint8_t)0u};
    }
    if (sp == 3u) {
        return OpEffects{0u, b1, 0u, 0u, (uint8_t)(pg1 | (o.imm == 0ULL ? 1u : 0u))};
    }
    if (sp == 4u) {
        if (o.r2 == 255u) return OpEffects{0u, b1, 0u, 0u, pg1};
        return OpEffects{b2, b1, 0u, 0u, (o.r1 == R11 && o.r2 == RBP) ? (uint8_t)0u : pg1};
    }
    if (sp == 5u) {
        uint8_t idx = (uint8_t)(o.aux & 0xFFu);
        uint16_t bi = (idx < 16u) ? (uint16_t)(1u << idx) : 0u;
        return OpEffects{(uint16_t)(b2 | bi), b1, 0u, 0u, pg1};
    }
    if (sp == 6u) {
        if (o.op == IR_CALL_R64 && o.r2 == 1u) return OpEffects{0xFFFFu, 0u, 0xFFFFu, 0u, 2u};
        static constexpr uint16_t CALL_GU = (uint16_t)((1u << RAX)|(1u << RDI)|(1u << RSI)|(1u << RDX)|(1u << RCX)|(1u << R8)|(1u << R9)|(1u << RSP));
        static constexpr uint16_t CALL_GD = (uint16_t)((1u << RAX)|(1u << RCX)|(1u << RDX)|(1u << RSI)|(1u << RDI)|(1u << R8)|(1u << R9)|(1u << R10)|(1u << R11));
        uint16_t gu = (o.op == IR_CALL_R64) ? (uint16_t)(b1 | CALL_GU) : CALL_GU;
        return OpEffects{gu, CALL_GD, 0x00FFu, 0xFFFFu, 1u};
    }
    return ir_op_reg_effects(o);
}

__device__ __forceinline__ bool is_mem_load_op(uint8_t op, uint8_t& out_width, bool& out_is_xmm) {
    out_is_xmm = false;
    switch (op) {
        case IR_MOV_RM64:   out_width = 8u; return true;
        case IR_MOV_RM32:
        case IR_MOVSXD_RM:  out_width = 4u; return true;
        case IR_MOVSX_RM16:
        case IR_MOVZX_RM16: out_width = 2u; return true;
        case IR_MOVSX_RM8:
        case IR_MOVZX_RM8:  out_width = 1u; return true;
        case IR_MOVSD_XM:   out_width = 8u; out_is_xmm = true; return true;
        case IR_MOVSS_XM:   out_width = 4u; out_is_xmm = true; return true;
        default:            out_width = 0u; return false;
    }
}

__device__ __forceinline__ bool is_mem_store_op(uint8_t op, uint8_t& out_width, bool& out_is_xmm) {
    out_is_xmm = false;
    switch (op) {
        case IR_MOV_MR64: out_width = 8u; return true;
        case IR_MOV_MR32: out_width = 4u; return true;
        case IR_MOV_MR16: out_width = 2u; return true;
        case IR_MOV_MR8:  out_width = 1u; return true;
        case IR_MOVSD_MX: out_width = 8u; out_is_xmm = true; return true;
        case IR_MOVSS_MX: out_width = 4u; out_is_xmm = true; return true;
        default:          out_width = 0u; return false;
    }
}

__device__ __forceinline__ bool is_loop_forbidden_op(uint8_t op) {
    return op == IR_CALL_SYM || op == IR_CALL_R64 ||
           op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
           op == IR_CLABEL || op == IR_RET || op == IR_LEAVE || op == IR_UD2 ||
           op == IR_REP_MOVSB || op == IR_REP_STOSB ||
           op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR ||
           op == IR_MFENCE || op == IR_PROLOGUE_SUB_RSP;
}

__device__ __noinline__ void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u; // preserve %gs/%fs segment bits (4..5)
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

__device__ __noinline__ bool func_has_opt_hazards(const IrOp* ops, uint32_t n, const TuEnv& env, uint32_t lane) {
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

__device__ __noinline__ void normalize_prologue_op(IrOp* ops, uint32_t n, uint32_t lane) {
    if (lane == 0u && n >= 4u &&
        ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
        ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP)
    {
        if (ops[2].op == IR_SUB_RI64 && ops[2].r1 == RSP &&
            (int64_t)ops[2].imm >= 0 && ((uint64_t)ops[2].imm & 15ULL) == 0ULL &&
            (uint64_t)ops[2].imm <= 0x40000000ULL)
        {
            ops[2] = {IR_PROLOGUE_SUB_RSP, RSP, 0u, (uint8_t)(ops[2].flags & 1u), 0u, (uint64_t)(uint32_t)ops[2].imm};
        } else if (ops[2].op == IR_NOP) {
            ops[2] = {IR_PROLOGUE_SUB_RSP, RSP, 0u, (uint8_t)(ops[2].flags & 1u), 0u, 0ULL};
        }
    }
    __syncwarp();
}

// 32-lane parallel Basic-Block Summary Backward Liveness in SMEM (num_bbs <= 256)
__device__ __noinline__ void compute_exact_liveness(
    const IrOp* ops, uint32_t n, uint32_t lane, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc, bool use_fast = true)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    if (lane == 0u) {
        wsc.live_gp[n]  = RET_GP;
        wsc.live_xmm[n] = RET_XMM;
        wsc.live_fl[n]  = 0u;
    }
    if (n == 0u) {
        __syncwarp();
        return;
    }

    for (uint32_t i = lane; i < n; i += 32u) {
        OpEffects e = use_fast ? ir_op_reg_effects_lut(ops[i]) : ir_op_reg_effects(ops[i]);
        wsc.op_gu[i]   = e.gu;
        wsc.op_gd[i]   = e.gd;
        wsc.op_xu[i]   = e.xu;
        wsc.op_xd[i]   = e.xd;
        wsc.op_fl[i]   = e.fl;
        wsc.live_fl[i] = (i == 0u) ? 1u : 0u;
    }
    __syncwarp();

    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t t = (uint32_t)o.imm;
            if (t < n) wsc.live_fl[t] = 1u;
            if (i + 1u < n) wsc.live_fl[i + 1u] = 1u;
        } else if (op == IR_RET || op == IR_LEAVE || op == IR_UD2 ||
                   (op == IR_CALL_R64 && o.r2 == 1u) || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
            if (i + 1u < n) wsc.live_fl[i + 1u] = 1u;
        }
    }
    __syncwarp();

    uint32_t cur_bb = 0u;
    uint32_t lane_inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wsc.live_fl[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (cur_bb + cnt <= MAX_WSC_LIV_BBS) {
            uint32_t inc = (uint32_t)__popc(m & lane_inc_mask);
            uint32_t bid = cur_bb + inc - 1u;
            if (ldr) {
                if (bid < MAX_LIV_BBS) sm.liv.bb_start[bid] = (uint16_t)i;
                wsc.wliv_bb_start[bid] = (uint16_t)i;
            }
            if (i < n) wsc.bb_of[i] = (uint16_t)bid;
        }
        cur_bb += cnt;
    }
    uint32_t num_bbs = cur_bb;
    __syncwarp();

    if (num_bbs > 0u && num_bbs <= MAX_LIV_BBS) {
        uint32_t my_giant = 0u;
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            uint32_t bs = (uint32_t)sm.liv.bb_start[b];
            uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
            if (be - bs > 128u) {
                my_giant = 1u;
            } else {
                uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
                uint8_t  uf = 0u, df = 0u;
                for (uint32_t i = bs; i < be; i++) {
                    uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint8_t  flm = wsc.op_fl[i];
                    ug |= (uint16_t)(gu & ~dg); dg |= gd;
                    ux |= (uint16_t)(xu & ~dx); dx |= xd;
                    if ((flm & 2u) && !df) uf = 1u;
                    if (flm & 1u) df = 1u;
                }
                sm.liv.use_gp[b]  = ug; sm.liv.def_gp[b]  = dg; sm.liv.in_gp[b]  = ug;
                sm.liv.use_xmm[b] = ux; sm.liv.def_xmm[b] = dx; sm.liv.in_xmm[b] = ux;
                sm.liv.fl_bits[b] = (uint8_t)(uf | (df << 1) | (uf << 2));
            }

            const IrOp lo = ops[be - 1u];
            uint8_t lop = lo.op;
            uint8_t efl = 0u, s0 = 0u, s1 = 0u;
            if (lop == IR_RET || lop == IR_LEAVE || lop == IR_UD2) {
                efl = 4u;
            } else if (lop == IR_JMP) {
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) { efl = 1u; s0 = (uint8_t)wsc.bb_of[t]; }
                else       { efl = 4u; }
            } else if (lop == IR_JCC) {
                if (b + 1u < num_bbs) { efl |= 1u; s0 = (uint8_t)(b + 1u); }
                else                  { efl |= 4u; }
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) {
                    uint8_t bt = (uint8_t)wsc.bb_of[t];
                    if ((efl & 1u) == 0u) { efl |= 1u; s0 = bt; }
                    else if (bt != s0)    { efl |= 2u; s1 = bt; }
                } else {
                    efl |= 4u;
                }
            } else if ((lop == IR_CALL_R64 && lo.r2 == 1u) || lop == IR_INLINE_ASM || lop == IR_RAW_BYTES) {
                efl = 8u;
            } else {
                if (b + 1u < num_bbs) { efl = 1u; s0 = (uint8_t)(b + 1u); }
                else                  { efl = 4u; }
            }
            sm.liv.exit_fl[b] = efl;
            sm.liv.succ0[b]   = s0;
            sm.liv.succ1[b]   = s1;
        }
        bool has_giant = (__any_sync(0xFFFFFFFFu, my_giant != 0u) != 0);
        __syncwarp();
        if (has_giant) {
            uint32_t n_giants = 0u;
            for (uint32_t b = 0u; b < num_bbs; b++) {
                uint32_t bs = (uint32_t)sm.liv.bb_start[b];
                uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
                if (be - bs <= 128u) continue;
                n_giants++;
                uint32_t chunk = ((be - bs) + 31u) >> 5;
                uint32_t cs = bs + lane * chunk;
                uint32_t ce = cs + chunk;
                if (cs > be) cs = be;
                if (ce > be) ce = be;
                uint32_t ug = 0u, dg = 0u, ux = 0u, dx = 0u, uf = 0u, df = 0u;
                for (uint32_t i = cs; i < ce; i++) {
                    uint32_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint32_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint32_t flm = wsc.op_fl[i];
                    ug |= (gu & ~dg); dg |= gd;
                    ux |= (xu & ~dx); dx |= xd;
                    if ((flm & 2u) && !df) uf = 1u;
                    if (flm & 1u) df = 1u;
                }
                if (n_giants == 1u) {
                    wsc.ck_ug[lane] = (uint16_t)ug; wsc.ck_dg[lane] = (uint16_t)dg;
                    wsc.ck_ux[lane] = (uint16_t)ux; wsc.ck_dx[lane] = (uint16_t)dx;
                    wsc.ck_uf[lane] = (uint8_t)uf;  wsc.ck_df[lane] = (uint8_t)df;
                }
                for (int off = 1; off < 32; off <<= 1) {
                    uint32_t ug2 = __shfl_down_sync(0xFFFFFFFFu, ug, off);
                    uint32_t dg2 = __shfl_down_sync(0xFFFFFFFFu, dg, off);
                    uint32_t ux2 = __shfl_down_sync(0xFFFFFFFFu, ux, off);
                    uint32_t dx2 = __shfl_down_sync(0xFFFFFFFFu, dx, off);
                    uint32_t uf2 = __shfl_down_sync(0xFFFFFFFFu, uf, off);
                    uint32_t df2 = __shfl_down_sync(0xFFFFFFFFu, df, off);
                    if (lane + (uint32_t)off < 32u) {
                        ug |= (ug2 & ~dg); dg |= dg2;
                        ux |= (ux2 & ~dx); dx |= dx2;
                        uf |= (uf2 & (df ? 0u : 1u)); df |= df2;
                    }
                }
                if (lane == 0u) {
                    sm.liv.use_gp[b]  = (uint16_t)ug; sm.liv.def_gp[b]  = (uint16_t)dg; sm.liv.in_gp[b]  = (uint16_t)ug;
                    sm.liv.use_xmm[b] = (uint16_t)ux; sm.liv.def_xmm[b] = (uint16_t)dx; sm.liv.in_xmm[b] = (uint16_t)ux;
                    sm.liv.fl_bits[b] = (uint8_t)(uf | (df << 1) | (uf << 2));
                }
            }
            __syncwarp();
        }

        uint32_t converged_flag = 0u;
        if (num_bbs == 1u) {
            converged_flag = 1u;
        } else {
            const int32_t b_last = (((int32_t)num_bbs - 1) & ~31);
            for (uint32_t iter = 0u; iter < 48u; iter++) {
                uint32_t my_chg = 0u;
                for (int32_t base = b_last; base >= 0; base -= 32) {
                    uint32_t b = (uint32_t)base + lane;
                    uint16_t ig = 0u, ix = 0u; uint8_t nfb = 0u;
                    bool chg = false;
                    if (b < num_bbs) {
                        uint8_t efl = sm.liv.exit_fl[b];
                        uint16_t og = 0u, ox = 0u; uint8_t of = 0u;
                        if (efl & 8u) {
                            og = 0xFFFFu; ox = 0xFFFFu; of = 1u;
                        } else {
                            if (efl & 4u) { og = RET_GP; ox = RET_XMM; }
                            if (efl & 1u) {
                                uint8_t s0 = sm.liv.succ0[b];
                                og |= sm.liv.in_gp[s0];
                                ox |= sm.liv.in_xmm[s0];
                                of |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u);
                            }
                            if (efl & 2u) {
                                uint8_t s1 = sm.liv.succ1[b];
                                og |= sm.liv.in_gp[s1];
                                ox |= sm.liv.in_xmm[s1];
                                of |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u);
                            }
                        }
                        ig = (uint16_t)(sm.liv.use_gp[b]  | (og & ~sm.liv.def_gp[b]));
                        ix = (uint16_t)(sm.liv.use_xmm[b] | (ox & ~sm.liv.def_xmm[b]));
                        uint8_t fb = sm.liv.fl_bits[b];
                        uint8_t if_ = (uint8_t)((fb & 1u) | ((fb & 2u) ? 0u : of));
                        nfb = (uint8_t)((fb & 3u) | (if_ << 2));
                        if (ig != sm.liv.in_gp[b] || ix != sm.liv.in_xmm[b] || nfb != fb) {
                            chg = true; my_chg = 1u;
                        }
                    }
                    __syncwarp();
                    if (chg) {
                        sm.liv.in_gp[b]   = ig;
                        sm.liv.in_xmm[b]  = ix;
                        sm.liv.fl_bits[b] = nfb;
                    }
                    __syncwarp();
                }
                if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) { converged_flag = 1u; break; }
            }
        }

        if (!converged_flag) {
            for (uint32_t i = lane; i < n; i += 32u) {
                wsc.live_gp[i] = 0xFFFFu; wsc.live_xmm[i] = 0xFFFFu; wsc.live_fl[i] = 1u;
            }
            if (lane == 0u) { wsc.live_gp[n] = 0xFFFFu; wsc.live_xmm[n] = 0xFFFFu; wsc.live_fl[n] = 1u; }
        } else {
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                uint32_t bs = (uint32_t)sm.liv.bb_start[b];
                uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
                if (be - bs > 128u) continue;
                uint8_t efl = sm.liv.exit_fl[b];
                uint16_t lg = 0u, lx = 0u;
                uint8_t  lf = 0u;
                if (efl & 8u) {
                    lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u;
                } else {
                    if (efl & 4u) { lg = RET_GP; lx = RET_XMM; }
                    if (efl & 1u) {
                        uint8_t s0 = sm.liv.succ0[b];
                        lg |= sm.liv.in_gp[s0];
                        lx |= sm.liv.in_xmm[s0];
                        lf |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u);
                    }
                    if (efl & 2u) {
                        uint8_t s1 = sm.liv.succ1[b];
                        lg |= sm.liv.in_gp[s1];
                        lx |= sm.liv.in_xmm[s1];
                        lf |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u);
                    }
                }
                for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
                    uint32_t i = (uint32_t)ii;
                    uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint8_t  flm = wsc.op_fl[i];
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                    wsc.live_gp[i]  = lg;
                    wsc.live_xmm[i] = lx;
                    wsc.live_fl[i]  = lf;
                }
            }
            if (has_giant) {
                __syncwarp();
                uint32_t g_idx = 0u;
                for (uint32_t b = 0u; b < num_bbs; b++) {
                    uint32_t bs = (uint32_t)sm.liv.bb_start[b];
                    uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
                    if (be - bs <= 128u) continue;
                    g_idx++;
                    uint32_t chunk = ((be - bs) + 31u) >> 5;
                    uint32_t cs = bs + lane * chunk;
                    uint32_t ce = cs + chunk;
                    if (cs > be) cs = be;
                    if (ce > be) ce = be;
                    if (g_idx > 1u) {
                        uint32_t ug = 0u, dg = 0u, ux = 0u, dx = 0u, uf = 0u, df = 0u;
                        for (uint32_t i = cs; i < ce; i++) {
                            uint32_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                            uint32_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                            uint32_t flm = wsc.op_fl[i];
                            ug |= (gu & ~dg); dg |= gd;
                            ux |= (xu & ~dx); dx |= xd;
                            if ((flm & 2u) && !df) uf = 1u;
                            if (flm & 1u) df = 1u;
                        }
                        wsc.ck_ug[lane] = (uint16_t)ug; wsc.ck_dg[lane] = (uint16_t)dg;
                        wsc.ck_ux[lane] = (uint16_t)ux; wsc.ck_dx[lane] = (uint16_t)dx;
                        wsc.ck_uf[lane] = (uint8_t)uf;  wsc.ck_df[lane] = (uint8_t)df;
                        __syncwarp();
                    }
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint16_t lg = 0u, lx = 0u; uint8_t lf = 0u;
                    if (efl & 8u) { lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u; }
                    else {
                        if (efl & 4u) { lg = RET_GP; lx = RET_XMM; }
                        if (efl & 1u) { uint8_t s0 = sm.liv.succ0[b]; lg |= sm.liv.in_gp[s0]; lx |= sm.liv.in_xmm[s0]; lf |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint8_t s1 = sm.liv.succ1[b]; lg |= sm.liv.in_gp[s1]; lx |= sm.liv.in_xmm[s1]; lf |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u); }
                    }
                    for (int c = 31; c > (int)lane; c--) {
                        lg = (uint16_t)(wsc.ck_ug[c] | (lg & ~wsc.ck_dg[c]));
                        lx = (uint16_t)(wsc.ck_ux[c] | (lx & ~wsc.ck_dx[c]));
                        lf = (uint8_t)(wsc.ck_uf[c] | (wsc.ck_df[c] ? 0u : lf));
                    }
                    for (int32_t ii = (int32_t)ce - 1; ii >= (int32_t)cs; ii--) {
                        uint32_t i = (uint32_t)ii;
                        uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                        uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                        uint8_t  flm = wsc.op_fl[i];
                        lg = (uint16_t)((lg & ~gd) | gu);
                        lx = (uint16_t)((lx & ~xd) | xu);
                        lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                        wsc.live_gp[i]  = lg;
                        wsc.live_xmm[i] = lx;
                        wsc.live_fl[i]  = lf;
                    }
                    __syncwarp();
                }
            }
        }
        __syncwarp();
        return;
    }

    if (num_bbs > MAX_LIV_BBS && num_bbs <= MAX_WSC_LIV_BBS) {
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            uint32_t bs = (uint32_t)wsc.wliv_bb_start[b];
            uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wsc.wliv_bb_start[b + 1u] : n;
            uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
            uint8_t  uf = 0u, df = 0u;
            for (uint32_t i = bs; i < be; i++) {
                uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                uint8_t  flm = wsc.op_fl[i];
                ug |= (uint16_t)(gu & ~dg); dg |= gd;
                ux |= (uint16_t)(xu & ~dx); dx |= xd;
                if ((flm & 2u) && !df) uf = 1u;
                if (flm & 1u) df = 1u;
            }
            wsc.wliv_use_gp[b]  = ug; wsc.wliv_def_gp[b]  = dg; wsc.wliv_in_gp[b]  = ug;
            wsc.wliv_use_xmm[b] = ux; wsc.wliv_def_xmm[b] = dx; wsc.wliv_in_xmm[b] = ux;
            wsc.wliv_fl_bits[b] = (uint8_t)(uf | (df << 1) | (uf << 2));

            const IrOp lo = ops[be - 1u];
            uint8_t lop = lo.op;
            uint8_t efl = 0u; uint16_t s0 = 0u, s1 = 0u;
            if (lop == IR_RET || lop == IR_LEAVE || lop == IR_UD2) { efl = 4u; }
            else if (lop == IR_JMP) {
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) { efl = 1u; s0 = wsc.bb_of[t]; } else { efl = 4u; }
            } else if (lop == IR_JCC) {
                if (b + 1u < num_bbs) { efl |= 1u; s0 = (uint16_t)(b + 1u); } else { efl |= 4u; }
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) {
                    uint16_t bt = wsc.bb_of[t];
                    if ((efl & 1u) == 0u) { efl |= 1u; s0 = bt; }
                    else if (bt != s0)    { efl |= 2u; s1 = bt; }
                } else { efl |= 4u; }
            } else if ((lop == IR_CALL_R64 && lo.r2 == 1u) || lop == IR_INLINE_ASM || lop == IR_RAW_BYTES) {
                efl = 8u;
            } else {
                if (b + 1u < num_bbs) { efl = 1u; s0 = (uint16_t)(b + 1u); } else { efl = 4u; }
            }
            wsc.wliv_exit_fl[b] = efl; wsc.wliv_succ0[b] = s0; wsc.wliv_succ1[b] = s1;
        }
        __syncwarp();
        uint32_t converged_flag = 0u;
        const int32_t b_last = (((int32_t)num_bbs - 1) & ~31);
        for (uint32_t iter = 0u; iter < 40u; iter++) {
            uint32_t my_chg = 0u;
            for (int32_t base = b_last; base >= 0; base -= 32) {
                uint32_t b = (uint32_t)base + lane;
                uint16_t ig = 0u, ix = 0u; uint8_t nfb = 0u;
                bool chg = false;
                if (b < num_bbs) {
                    uint8_t efl = wsc.wliv_exit_fl[b];
                    uint16_t og = 0u, ox = 0u; uint8_t of = 0u;
                    if (efl & 8u) { og = 0xFFFFu; ox = 0xFFFFu; of = 1u; }
                    else {
                        if (efl & 4u) { og = RET_GP; ox = RET_XMM; }
                        if (efl & 1u) { uint16_t s0 = wsc.wliv_succ0[b]; og |= wsc.wliv_in_gp[s0]; ox |= wsc.wliv_in_xmm[s0]; of |= (uint8_t)((wsc.wliv_fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint16_t s1 = wsc.wliv_succ1[b]; og |= wsc.wliv_in_gp[s1]; ox |= wsc.wliv_in_xmm[s1]; of |= (uint8_t)((wsc.wliv_fl_bits[s1] >> 2) & 1u); }
                    }
                    ig = (uint16_t)(wsc.wliv_use_gp[b]  | (og & ~wsc.wliv_def_gp[b]));
                    ix = (uint16_t)(wsc.wliv_use_xmm[b] | (ox & ~wsc.wliv_def_xmm[b]));
                    uint8_t fb = wsc.wliv_fl_bits[b];
                    uint8_t if_ = (uint8_t)((fb & 1u) | ((fb & 2u) ? 0u : of));
                    nfb = (uint8_t)((fb & 3u) | (if_ << 2));
                    if (ig != wsc.wliv_in_gp[b] || ix != wsc.wliv_in_xmm[b] || nfb != fb) {
                        chg = true; my_chg = 1u;
                    }
                }
                __syncwarp();
                if (chg) { wsc.wliv_in_gp[b] = ig; wsc.wliv_in_xmm[b] = ix; wsc.wliv_fl_bits[b] = nfb; }
                __syncwarp();
            }
            if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) { converged_flag = 1u; break; }
        }
        if (!converged_flag) {
            for (uint32_t i = lane; i < n; i += 32u) { wsc.live_gp[i] = 0xFFFFu; wsc.live_xmm[i] = 0xFFFFu; wsc.live_fl[i] = 1u; }
            if (lane == 0u) { wsc.live_gp[n] = 0xFFFFu; wsc.live_xmm[n] = 0xFFFFu; wsc.live_fl[n] = 1u; }
        } else {
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                uint32_t bs = (uint32_t)wsc.wliv_bb_start[b];
                uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wsc.wliv_bb_start[b + 1u] : n;
                uint8_t efl = wsc.wliv_exit_fl[b];
                uint16_t lg = 0u, lx = 0u; uint8_t lf = 0u;
                if (efl & 8u) { lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u; }
                else {
                    if (efl & 4u) { lg = RET_GP; lx = RET_XMM; }
                    if (efl & 1u) { uint16_t s0 = wsc.wliv_succ0[b]; lg |= wsc.wliv_in_gp[s0]; lx |= wsc.wliv_in_xmm[s0]; lf |= (uint8_t)((wsc.wliv_fl_bits[s0] >> 2) & 1u); }
                    if (efl & 2u) { uint16_t s1 = wsc.wliv_succ1[b]; lg |= wsc.wliv_in_gp[s1]; lx |= wsc.wliv_in_xmm[s1]; lf |= (uint8_t)((wsc.wliv_fl_bits[s1] >> 2) & 1u); }
                }
                for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
                    uint32_t i = (uint32_t)ii;
                    uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint8_t  flm = wsc.op_fl[i];
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                    wsc.live_gp[i] = lg; wsc.live_xmm[i] = lx; wsc.live_fl[i] = lf;
                }
            }
        }
        __syncwarp();
        return;
    }

    for (uint32_t i = lane; i < n; i += 32u) { wsc.live_gp[i] = 0xFFFFu; wsc.live_xmm[i] = 0xFFFFu; wsc.live_fl[i] = 1u; }
    if (lane == 0u) { wsc.live_gp[n] = 0xFFFFu; wsc.live_xmm[n] = 0xFFFFu; wsc.live_fl[n] = 1u; }
    __syncwarp();
}

__device__ __forceinline__ void get_live_out(
    const IrOp* ops, uint32_t i, uint32_t n, const UnrollWorkerScratch& wsc,
    uint16_t& out_gp, uint16_t& out_xmm, uint8_t& out_fl)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    const IrOp o = ops[i];
    uint8_t op = o.op;
    if (op == IR_RET || op == IR_LEAVE || op == IR_UD2) {
        out_gp = RET_GP; out_xmm = RET_XMM; out_fl = 0u;
    } else if (op == IR_JMP) {
        uint32_t t = (uint32_t)o.imm;
        out_gp  = (t < n) ? wsc.live_gp[t]  : RET_GP;
        out_xmm = (t < n) ? wsc.live_xmm[t] : RET_XMM;
        out_fl  = (t < n) ? wsc.live_fl[t]  : 0u;
    } else if (op == IR_JCC) {
        uint32_t t = (uint32_t)o.imm;
        out_gp  = wsc.live_gp[i + 1u]  | ((t < n) ? wsc.live_gp[t]  : RET_GP);
        out_xmm = wsc.live_xmm[i + 1u] | ((t < n) ? wsc.live_xmm[t] : RET_XMM);
        out_fl  = wsc.live_fl[i + 1u]  | ((t < n) ? wsc.live_fl[t]  : 0u);
    } else if ((op == IR_CALL_R64 && o.r2 == 1u) || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
        out_gp = 0xFFFFu; out_xmm = 0xFFFFu; out_fl = 1u;
    } else {
        out_gp  = wsc.live_gp[i + 1u];
        out_xmm = wsc.live_xmm[i + 1u];
        out_fl  = wsc.live_fl[i + 1u];
    }
}

// ============================================================
// Negative-[RBP + disp] Slot Table & Exact Byte-Overlap Classification
// ============================================================
__device__ __forceinline__ int slot_ht_find(const UnrollWarpSmem& sm, int32_t d) {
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

__device__ __noinline__ void classify_rbp_slots(
    const IrOp* ops, uint32_t n, uint32_t lane, UnrollWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]   = 0;
        sm.ht_ls[s]     = 0u;
        sm.ht_meta[s]   = 0u;
        sm.ht_width[s]  = 0u;
        sm.ht_flags[s]  = 0u;
        sm.ht_loads[s]  = 0u;
        sm.ht_stores[s] = 0u;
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
        bool is_lea = false;
        bool is_slot_op = false;
        int32_t d = 0;
        uint32_t meta_bits = 0u;
        uint32_t ls_inc = 0u;
        if (i < n) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (op != IR_NOP && (o.flags & 0x30u) == 0u &&
                (o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) {
                d = (int32_t)(int64_t)o.imm;
                if (op == IR_LEA && o.r2 == RBP) {
                    is_lea = true;
                } else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                    is_slot_op = true;
                    meta_bits = (1u | 2u | 4u | 8u) | (16u << 8);
                    ls_inc = 0x00010001u;
                } else {
                    uint8_t w = 0u;
                    bool is_xmm = false;
                    if (is_mem_load_op(op, w, is_xmm)) {
                        if (o.r2 == RBP) {
                            is_slot_op = true;
                            uint32_t wm = (w == 1u) ? 1u : (w == 2u) ? 2u : (w == 4u) ? 4u : (w == 8u) ? 8u : 16u;
                            meta_bits = 2u | (wm << 8);
                            ls_inc = 1u;
                        }
                    } else if (is_mem_store_op(op, w, is_xmm)) {
                        if (o.r1 == RBP) {
                            is_slot_op = true;
                            uint32_t wm = (w == 1u) ? 1u : (w == 2u) ? 2u : (w == 4u) ? 4u : (w == 8u) ? 8u : 16u;
                            meta_bits = 4u | (wm << 8);
                            ls_inc = (1u << 16);
                        }
                    }
                }
            }
        }
        if (is_slot_op) {
            int s = -1;
            uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
            for (uint32_t step = 0u; step < 32u; step++) {
                uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
                int32_t cur = sm.ht_disp[p];
                if (cur == d) { s = (int)p; break; }
                if (cur == 0) {
                    int32_t prev = atomicCAS(&sm.ht_disp[p], 0, d);
                    if (prev == d) { s = (int)p; break; }
                    if (prev == 0) {
                        uint32_t idx_u = atomicAdd(&sm.ht_count, 1u);
                        if (idx_u < MAX_CLEAN_SLOTS) sm.ht_used[idx_u] = (uint8_t)p;
                        else atomicOr(&sm.ht_ovf, 1u);
                        s = (int)p;
                        break;
                    }
                }
            }
            if (s >= 0) {
                atomicOr(&sm.ht_meta[s], meta_bits);
                atomicAdd(&sm.ht_ls[s], ls_inc);
            } else {
                atomicOr(&sm.ht_ovf, 1u);
            }
        }
        uint32_t m_lea = __ballot_sync(0xFFFFFFFFu, is_lea);
        if (m_lea != 0u && lane == 0u) {
            while (m_lea) {
                int b = __ffs(m_lea) - 1;
                m_lea &= (m_lea - 1u);
                const IrOp o = ops[base + (uint32_t)b];
                int32_t ld = (int32_t)(int64_t)o.imm;
                int32_t sp = (o.aux > 0u && o.aux <= 0x40000000u) ? (int32_t)o.aux : 4096;
                if (sm.n_leas < 128u) {
                    bool merged = false;
                    for (uint32_t l = 0u; l < sm.n_leas; l++) {
                        if (sm.lea_disp[l] == ld) {
                            if (sp > sm.lea_span[l]) sm.lea_span[l] = sp;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        sm.lea_disp[sm.n_leas] = ld;
                        sm.lea_span[sm.n_leas] = sp;
                        sm.n_leas++;
                    }
                } else {
                    sm.lea_ovf = 1u;
                }
            }
        }
    }
    __syncwarp();

    uint32_t hc = sm.ht_count;
    if (hc > MAX_CLEAN_SLOTS) {
        hc = MAX_CLEAN_SLOTS;
        if (lane == 0u) { sm.ht_count = hc; sm.ht_ovf = 1u; }
    }
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        uint32_t mt = sm.ht_meta[s];
        uint32_t wm = (mt >> 8) & 0xFFu;
        uint8_t fl = (uint8_t)(mt & 0xFFu);
        uint8_t w = (wm == 1u) ? 1u : (wm == 2u) ? 2u : (wm == 4u) ? 4u : (wm == 8u) ? 8u : 255u;
        if (w == 255u) fl |= 1u;
        uint32_t ls = sm.ht_ls[s];
        sm.ht_width[s]  = w;
        sm.ht_flags[s]  = fl;
        sm.ht_loads[s]  = (uint16_t)(ls & 0xFFFFu);
        sm.ht_stores[s] = (uint16_t)(ls >> 16);
    }
    __syncwarp();

    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (sm.ht_width[s] >= 1u && sm.ht_width[s] <= 8u) ? (int32_t)sm.ht_width[s] : 8;
        bool hard_esc = ((sm.ht_flags[s] & 8u) != 0u) || (sm.lea_ovf != 0u);
        if (!hard_esc) {
            for (uint32_t l = 0u; l < sm.n_leas; l++) {
                int32_t ld = sm.lea_disp[l];
                int32_t ls = sm.lea_span[l];
                if (cd < ld + ls && ld < cd + cw) { hard_esc = true; break; }
            }
        }
        if (!hard_esc) {
            for (uint32_t j = 0u; j < hc; j++) {
                if (j == idx) continue;
                uint32_t t = (uint32_t)sm.ht_used[j];
                int32_t od = sm.ht_disp[t];
                int32_t ow = (sm.ht_width[t] >= 1u && sm.ht_width[t] <= 8u) ? (int32_t)sm.ht_width[t] : 8;
                if (cd < od + ow && od < cd + cw) { hard_esc = true; break; }
            }
        }
        if (hard_esc) sm.ht_flags[s] |= (1u | 8u);
    }
    __syncwarp();
}

__device__ __noinline__ uint32_t compact_nops_and_thread_jumps(
    IrOp* ops, uint32_t n, uint32_t lane, UnrollWorkerScratch& wsc, uint32_t* loc = nullptr)
{
    if (n < 4u || n > MAX_OPT_IR_OPS) return n;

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
            wsc.idx_map[i] = (uint16_t)pos;
            if (live) {
                lo.flags &= 0x30u;
                wsc.buf[pos] = lo;
            }
        }
        out_p += (uint32_t)__popc(m);
    }
    if (lane == 0u) wsc.idx_map[n] = (uint16_t)out_p;
    __syncwarp();

    uint32_t new_n = out_p;
    if (new_n >= 3u && new_n <= n) {
        uint32_t my_ft = 0u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            uint8_t kop = wsc.buf[k].op;
            if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && wsc.buf[k].r2 == 255u)) {
                uint32_t t  = (uint32_t)wsc.buf[k].imm;
                uint32_t nt = (t <= n) ? (uint32_t)wsc.idx_map[t] : new_n;
                if (nt >= new_n) nt = new_n - 1u;
                wsc.buf[k].imm = (uint64_t)nt;
                if (kop == IR_JMP && nt == k + 1u) my_ft = 1u;
            }
        }
        __syncwarp();
        uint32_t has_ft = __any_sync(0xFFFFFFFFu, my_ft != 0u);
        for (uint32_t k = lane; k < new_n; k += 32u) {
            IrOp o = wsc.buf[k];
            uint8_t kop = o.op;
            if (kop == IR_JMP || kop == IR_JCC) {
                uint32_t nt = (uint32_t)o.imm;
                for (int hop = 0; hop < 4; hop++) {
                    if (nt < new_n && wsc.buf[nt].op == IR_JMP) {
                        uint32_t t2 = (uint32_t)wsc.buf[nt].imm;
                        if (t2 != nt && t2 != k) { nt = t2; continue; }
                    }
                    break;
                }
                if (kop == IR_JMP && nt == k + 1u) {
                    o = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                    has_ft = 1u;
                } else {
                    o.imm = (uint64_t)nt;
                }
            }
            ops[k] = o;
        }
        __syncwarp();
        if (loc) arch_d::ir_loc_compact_inplace(loc, n, new_n, wsc.idx_map, lane);
        if (__any_sync(0xFFFFFFFFu, has_ft != 0u)) {
            uint32_t out2 = 0u;
            for (uint32_t base = 0u; base < new_n; base += 32u) {
                uint32_t i = base + lane;
                IrOp lo{};
                bool live = false;
                if (i < new_n) {
                    lo = ops[i];
                    live = (lo.op != IR_NOP);
                }
                uint32_t m = __ballot_sync(0xFFFFFFFFu, live);
                uint32_t pos = out2 + (uint32_t)__popc(m & exc_mask);
                if (i < new_n) {
                    wsc.idx_map[i] = (uint16_t)pos;
                    if (live) wsc.buf[pos] = lo;
                }
                out2 += (uint32_t)__popc(m);
            }
            if (lane == 0u) wsc.idx_map[new_n] = (uint16_t)out2;
            __syncwarp();
            if (out2 >= 3u && out2 < new_n) {
                for (uint32_t k = lane; k < out2; k += 32u) {
                    IrOp o = wsc.buf[k];
                    uint8_t kop = o.op;
                    if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && o.r2 == 255u)) {
                        uint32_t t  = (uint32_t)o.imm;
                        uint32_t nt = (t <= new_n) ? (uint32_t)wsc.idx_map[t] : out2;
                        if (nt >= out2) nt = out2 - 1u;
                        o.imm = (uint64_t)nt;
                    }
                    ops[k] = o;
                }
                __syncwarp();
                if (loc) arch_d::ir_loc_compact_inplace(loc, new_n, out2, wsc.idx_map, lane);
                new_n = out2;
            }
        }
        refresh_branch_targets(ops, new_n, lane);
        return new_n;
    }
    return n;
}

__device__ __noinline__ bool sweep_dead_pure_defs(
    IrOp* ops, uint32_t n, uint32_t lane, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc)
{
    compute_exact_liveness(ops, n, lane, sm, wsc);
    uint32_t my_removed = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp& o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP) continue;

        if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 == o.r2) {
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
            my_removed = 1u;
            continue;
        }

        uint16_t gd  = wsc.op_gd[i];
        uint16_t xd  = wsc.op_xd[i];
        uint8_t  flm = wsc.op_fl[i];
        bool wf   = (flm & 1u) != 0u;
        bool pdef = (flm & 4u) != 0u;

        bool clean_dead_load = false;
        if (!pdef && (o.flags & 0x30u) == 0u && sm.ht_ovf == 0u) {
            uint8_t lw = 0u; bool lxmm = false;
            if (is_mem_load_op(op, lw, lxmm) && o.r2 == RBP) {
                int32_t d = (int32_t)(int64_t)o.imm;
                int s = slot_ht_find(sm, d);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && (lxmm || (o.r1 != RSP && o.r1 != RBP))) {
                    clean_dead_load = true;
                }
            }
        }
        if (!pdef && !clean_dead_load) continue;
        if (gd == 0u && xd == 0u) continue;

        uint16_t og, ox; uint8_t ofl;
        get_live_out(ops, i, n, wsc, og, ox, ofl);
        if ((gd & og) == 0u && (xd & ox) == 0u && (!wf || ofl == 0u)) {
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
            my_removed = 1u;
        }
    }
    return (__any_sync(0xFFFFFFFFu, my_removed != 0u) != 0);
}

// ============================================================
// Loop Descriptor & Exact Header / Step Parsers
// ============================================================
enum BoundKind : uint8_t {
    BK_NONE  = 0,
    BK_CONST = 1,
    BK_SLOT  = 2,
    BK_EXPR  = 3
};

struct LoopDesc {
    uint32_t  hdr;
    uint32_t  jcc_idx;
    uint32_t  body_start;
    uint32_t  step_start;
    uint32_t  latch;
    uint32_t  exit_idx;
    int32_t   iv_disp;
    uint8_t   iv_width;      // 4 or 8
    uint8_t   iv_signed_load;// 1 if MOVSXD_RM, 0 if MOV_RM32/MOV_RM64
    uint8_t   cmp_is_32;     // 1 if CMP_*32, 0 if CMP_*64
    uint8_t   continue_cc;   // X64CC for continuing loop
    BoundKind bound_kind;
    int32_t   bound_disp;    // BK_SLOT: bound slot disp; BK_EXPR: base inv slot disp
    uint64_t  bound_const;   // BK_CONST: sign/zero-extended limit value
    uint32_t  bexpr_s;       // BK_EXPR: start idx of pure bound expr in header
    uint32_t  bexpr_e;       // BK_EXPR: end idx (inclusive) of pure bound expr in header
    int64_t   step_val;      // constant step (+1, +2, -1, etc.)
};

__device__ __forceinline__ bool is_iv_load_op(const IrOp& o, int32_t& out_disp, uint8_t& out_w, uint8_t& out_sload) {
    if ((o.flags & 0x30u) != 0u || o.r2 != RBP) return false;
    int32_t d = (int32_t)(int64_t)o.imm;
    if (d >= 0) return false;
    if (o.op == IR_MOVSXD_RM) { out_disp = d; out_w = 4u; out_sload = 1u; return true; }
    if (o.op == IR_MOV_RM32)  { out_disp = d; out_w = 4u; out_sload = 0u; return true; }
    if (o.op == IR_MOV_RM64)  { out_disp = d; out_w = 8u; out_sload = 0u; return true; }
    return false;
}

__device__ __forceinline__ bool match_jcc_tail(
    const IrOp* ops, uint32_t n, uint32_t after_cmp, uint32_t expected_exit,
    uint32_t& out_jcc_idx, uint8_t& out_continue_cc)
{
    uint32_t p = after_cmp;
    while (p < n && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
    if (p >= n || (ops[p].flags & 1u)) return false;

    // Fused form: `JCC exit_cc, exit_idx`
    if (ops[p].op == IR_JCC && (uint32_t)ops[p].imm == expected_exit) {
        out_jcc_idx = p;
        out_continue_cc = (uint8_t)(ops[p].r1 ^ 1u);
        return true;
    }

    // Unfused form: `SETCC cc, RAX; TEST_RR64 RAX, RAX; JCC CC_E/CC_NE, exit_idx`
    if (ops[p].op == IR_SETCC && ops[p].r2 == RAX) {
        uint8_t scc = ops[p].r1;
        uint32_t q = p + 1u;
        while (q < n && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
        if (q < n && !(ops[q].flags & 1u) &&
            (ops[q].op == IR_TEST_RR64 || ops[q].op == IR_TEST_RR32) &&
            ops[q].r1 == RAX && ops[q].r2 == RAX)
        {
            uint32_t r = q + 1u;
            while (r < n && ops[r].op == IR_NOP && !(ops[r].flags & 1u)) r++;
            if (r < n && !(ops[r].flags & 1u) &&
                ops[r].op == IR_JCC && (uint32_t)ops[r].imm == expected_exit)
            {
                if (ops[r].r1 == CC_E) {
                    out_jcc_idx = r;
                    out_continue_cc = scc;
                    return true;
                }
                if (ops[r].r1 == CC_NE) {
                    out_jcc_idx = r;
                    out_continue_cc = (uint8_t)(scc ^ 1u);
                    return true;
                }
            }
        }
    }
    return false;
}

__device__ __noinline__ bool parse_loop_header_and_step(
    const IrOp* ops, uint32_t n, uint32_t hdr, uint32_t latch,
    const UnrollWarpSmem& sm, LoopDesc& ld)
{
    if (hdr < 3u || latch <= hdr + 4u || latch + 1u >= n) return false;
    if (ops[latch].op != IR_JMP || (uint32_t)ops[latch].imm != hdr) return false;
    if (sm.ht_ovf != 0u) return false;

    uint32_t exit_idx = latch + 1u;

    // 1. Parse header load of IV `[RBP + iv_disp]`
    int32_t iv_disp = 0;
    uint8_t iv_w = 0u, iv_sload = 0u;
    if (!is_iv_load_op(ops[hdr], iv_disp, iv_w, iv_sload)) return false;
    uint8_t iv_reg = ops[hdr].r1;
    if (iv_reg >= 16u || iv_reg == RSP || iv_reg == RBP) return false;

    int iv_slot = slot_ht_find(sm, iv_disp);
    if (iv_slot < 0) return false;
    bool iv_strict_clean = ((sm.ht_flags[iv_slot] & 1u) == 0u && sm.ht_width[iv_slot] == iv_w);
    // Allow sibling-scope slot reuse (mixed widths elsewhere in the function) if slot is NOT
    // address-taken/atomic/overlapping (bit 3 == 0) — we verify uniform width inside [hdr..latch] below!
    if (!iv_strict_clean && (sm.ht_flags[iv_slot] & 8u) != 0u) return false;

    // 2. Match header guard (BK_CONST, BK_SLOT, or BK_EXPR)
    uint32_t p = hdr + 1u;
    while (p < latch && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
    if (p >= latch || (ops[p].flags & 1u)) return false;

    // Skip optional redundant width-preserving self-extension on `iv_reg`
    if ((iv_w == 4u && iv_sload && ops[p].op == IR_MOVSXD_RR && ops[p].r1 == iv_reg && ops[p].r2 == iv_reg) ||
        (iv_w == 4u && !iv_sload && ops[p].op == IR_MOV_RR32 && ops[p].r1 == iv_reg && ops[p].r2 == iv_reg)) {
        p++;
        while (p < latch && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
        if (p >= latch || (ops[p].flags & 1u)) return false;
    }

    BoundKind bk = BK_NONE;
    int32_t  bound_disp = 0;
    uint64_t bound_const = 0ULL;
    uint32_t bexpr_s = 0u, bexpr_e = 0u;
    uint8_t  cmp_is_32 = 0u;
    uint32_t jcc_idx = 0u;
    uint8_t  continue_cc = 0u;

    // Shape H1: `CMP_RI32 / CMP_RI64 iv_reg, limit`
    if ((ops[p].op == IR_CMP_RI32 || ops[p].op == IR_CMP_RI64) && ops[p].r1 == iv_reg) {
        cmp_is_32 = (ops[p].op == IR_CMP_RI32) ? 1u : 0u;
        if (cmp_is_32 && iv_w != 4u) return false;
        if (match_jcc_tail(ops, n, p + 1u, exit_idx, jcc_idx, continue_cc)) {
            bk = BK_CONST;
            if (cmp_is_32) {
                bound_const = iv_sload ? (uint64_t)(int64_t)(int32_t)(int64_t)ops[p].imm
                                       : (uint64_t)(uint32_t)ops[p].imm;
            } else {
                bound_const = ops[p].imm;
            }
        }
    }

    // Shape H2: `(MOV_RR64 r_lhs, iv_reg;) LOAD RAX, [RBP + bound_disp]; (MOV_RR64 RCX, r_lhs;) CMP_RR32/64 r_lhs, RAX`
    if (bk == BK_NONE) {
        uint32_t q = p;
        uint8_t lhs_reg = iv_reg;
        if (lhs_reg == RAX && ops[q].op == IR_MOV_RR64 && ops[q].r2 == RAX &&
            ops[q].r1 < 16u && ops[q].r1 != RAX && ops[q].r1 != RSP && ops[q].r1 != RBP) {
            lhs_reg = ops[q].r1;
            q++;
            while (q < latch && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
        }
        if (lhs_reg != RAX && q + 1u < latch && !(ops[q].flags & 1u)) {
            int32_t bd = 0; uint8_t bw = 0u, bsload = 0u;
            if (is_iv_load_op(ops[q], bd, bw, bsload) && ops[q].r1 == RAX &&
                bd != iv_disp && bw == iv_w && bsload == iv_sload)
            {
                int bslot = slot_ht_find(sm, bd);
                if (bslot >= 0 && ((sm.ht_flags[bslot] & 8u) == 0u) &&
                    (((sm.ht_flags[bslot] & 1u) == 0u && sm.ht_width[bslot] == bw) || (sm.ht_flags[bslot] & 8u) == 0u)) {
                    uint32_t r = q + 1u;
                    while (r < latch && ops[r].op == IR_NOP && !(ops[r].flags & 1u)) r++;
                    if (r < latch && !(ops[r].flags & 1u) &&
                        ops[r].op == IR_MOV_RR64 && ops[r].r1 == RCX && ops[r].r2 == lhs_reg) {
                        lhs_reg = RCX;
                        r++;
                        while (r < latch && ops[r].op == IR_NOP && !(ops[r].flags & 1u)) r++;
                    }
                    if (r < latch && !(ops[r].flags & 1u) &&
                        ((iv_w == 4u && ops[r].op == IR_CMP_RR32) || (iv_w == 8u && ops[r].op == IR_CMP_RR64)) &&
                        ops[r].r1 == lhs_reg && ops[r].r2 == RAX)
                    {
                        cmp_is_32 = (ops[r].op == IR_CMP_RR32) ? 1u : 0u;
                        if (match_jcc_tail(ops, n, r + 1u, exit_idx, jcc_idx, continue_cc)) {
                            bk = BK_SLOT;
                            bound_disp = bd;
                        }
                    }
                }
            }
        }
    }

    // Shape H3: `PUSH RAX; LOAD RAX, [RBP + inv_disp]; ADD_RI/SUB_RI RAX, delta; (ext); POP RCX; CMP_RR RCX, RAX`
    // (Also supports `MOV_RR64 r_tmp, RAX; ...; MOV_RR64 RCX, r_tmp; CMP_RR RCX, RAX`!)
    if (bk == BK_NONE && iv_reg == RAX && p + 4u < latch) {
        bool used_push = (ops[p].op == IR_PUSH && ops[p].r1 == RAX);
        uint8_t saved_r = 255u;
        if (!used_push && ops[p].op == IR_MOV_RR64 && ops[p].r2 == RAX &&
            ops[p].r1 < 16u && ops[p].r1 != RAX && ops[p].r1 != RSP && ops[p].r1 != RBP) {
            saved_r = ops[p].r1;
        }
        if (used_push || saved_r < 16u) {
            uint32_t es = p + 1u;
            while (es < latch && ops[es].op == IR_NOP && !(ops[es].flags & 1u)) es++;
            int32_t bd = 0; uint8_t bw = 0u, bsload = 0u;
            if (es + 2u < latch && !(ops[es].flags & 1u) &&
                is_iv_load_op(ops[es], bd, bw, bsload) && ops[es].r1 == RAX &&
                bd != iv_disp && bw == iv_w && bsload == iv_sload)
            {
                int bslot = slot_ht_find(sm, bd);
                if (bslot >= 0 && ((sm.ht_flags[bslot] & 8u) == 0u) &&
                    (((sm.ht_flags[bslot] & 1u) == 0u && sm.ht_width[bslot] == bw) || (sm.ht_flags[bslot] & 8u) == 0u)) {
                    uint32_t e1 = es + 1u;
                    if (e1 < latch && !(ops[e1].flags & 1u) && ops[e1].r1 == RAX &&
                        (ops[e1].op == IR_ADD_RI32 || ops[e1].op == IR_SUB_RI32 ||
                         ops[e1].op == IR_ADD_RI64 || ops[e1].op == IR_SUB_RI64))
                    {
                        uint32_t ee = e1;
                        uint32_t nxt = e1 + 1u;
                        if (nxt < latch && !(ops[nxt].flags & 1u) && ops[nxt].r1 == RAX && ops[nxt].r2 == RAX &&
                            ((iv_w == 4u && iv_sload && ops[nxt].op == IR_MOVSXD_RR) ||
                             (iv_w == 4u && !iv_sload && ops[nxt].op == IR_MOV_RR32)))
                        {
                            ee = nxt;
                            nxt++;
                        }
                        if (nxt + 1u < latch && !(ops[nxt].flags & 1u) && !(ops[nxt + 1u].flags & 1u)) {
                            bool restore_ok = used_push
                                ? (ops[nxt].op == IR_POP && ops[nxt].r1 == RCX)
                                : (ops[nxt].op == IR_MOV_RR64 && ops[nxt].r1 == RCX && ops[nxt].r2 == saved_r);
                            uint32_t cmp_p = nxt + 1u;
                            if (restore_ok &&
                                ((iv_w == 4u && ops[cmp_p].op == IR_CMP_RR32) ||
                                 (iv_w == 8u && ops[cmp_p].op == IR_CMP_RR64)) &&
                                ops[cmp_p].r1 == RCX && ops[cmp_p].r2 == RAX)
                            {
                                cmp_is_32 = (ops[cmp_p].op == IR_CMP_RR32) ? 1u : 0u;
                                if (match_jcc_tail(ops, n, cmp_p + 1u, exit_idx, jcc_idx, continue_cc)) {
                                    bk = BK_EXPR;
                                    bound_disp = bd;
                                    bexpr_s = es;
                                    bexpr_e = ee;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (bk == BK_NONE) return false;
    uint32_t body_start = jcc_idx + 1u;
    if (body_start >= latch) return false;

    // 3. Parse step + latch backwards from `latch - 1`
    int32_t sp = (int32_t)latch - 1;
    while (sp > (int32_t)body_start && ops[sp].op == IR_NOP && !(ops[sp].flags & 1u)) sp--;
    // Optional dead post-inc restore `MOV_RR64 RAX, R11`
    if (sp > (int32_t)body_start && !(ops[sp].flags & 1u) &&
        ops[sp].op == IR_MOV_RR64 && ops[sp].r1 == RAX && ops[sp].r2 == R11) {
        sp--;
        while (sp > (int32_t)body_start && ops[sp].op == IR_NOP && !(ops[sp].flags & 1u)) sp--;
    }

    // Must be store to `[RBP + iv_disp]` from `RAX`
    if (sp <= (int32_t)body_start || (ops[sp].flags & 0x30u) != 0u) return false;
    bool store_ok = ((iv_w == 4u && ops[sp].op == IR_MOV_MR32) || (iv_w == 8u && ops[sp].op == IR_MOV_MR64)) &&
                    ops[sp].r1 == RBP && ops[sp].r2 == RAX && (int32_t)(int64_t)ops[sp].imm == iv_disp;
    if (!store_ok) return false;
    if (ops[sp].flags & 1u) return false;
    sp--;

    while (sp > (int32_t)body_start && ops[sp].op == IR_NOP && !(ops[sp].flags & 1u)) sp--;
    // Optional width-preserving extension before store
    if (sp > (int32_t)body_start && !(ops[sp].flags & 1u) &&
        ops[sp].r1 == RAX && ops[sp].r2 == RAX &&
        ((iv_w == 4u && ops[sp].op == IR_MOVSXD_RR) || (iv_w == 4u && ops[sp].op == IR_MOV_RR32)))
    {
        sp--;
        while (sp > (int32_t)body_start && ops[sp].op == IR_NOP && !(ops[sp].flags & 1u)) sp--;
    }
    if (sp <= (int32_t)body_start || (ops[sp].flags & 1u)) return false;

    int64_t  step_val = 0;
    uint32_t step_start = 0u;
    bool     step_ok = false;

    // Form S1: `LOAD RAX, [iv]; (MOV R11, RAX); ADD_RI/SUB_RI RAX, step_val`
    uint8_t aop = ops[sp].op;
    if (ops[sp].r1 == RAX &&
        (aop == IR_ADD_RI64 || aop == IR_ADD_RI32 || aop == IR_SUB_RI64 || aop == IR_SUB_RI32))
    {
        int64_t imm_v = (int64_t)(int32_t)(int64_t)ops[sp].imm;
        step_val = (aop == IR_ADD_RI64 || aop == IR_ADD_RI32) ? imm_v : -imm_v;
        int32_t q = sp - 1;
        while (q > (int32_t)body_start && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q--;
        if (q > (int32_t)body_start && !(ops[q].flags & 1u) &&
            ops[q].op == IR_MOV_RR64 && ops[q].r1 == R11 && ops[q].r2 == RAX)
        {
            q--;
            while (q > (int32_t)body_start && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q--;
        }
        int32_t ld_d = 0; uint8_t ld_w = 0u, ld_sl = 0u;
        if (q >= (int32_t)body_start && is_iv_load_op(ops[q], ld_d, ld_w, ld_sl) &&
            ops[q].r1 == RAX && ld_d == iv_disp && ld_w == iv_w)
        {
            step_start = (uint32_t)q;
            step_ok = true;
        }
    }

    // Form S2: `MOV_RI64 RAX, K; (PUSH RAX;) LOAD RAX, [iv]; MOV RCX, RAX; (POP RAX;) ADD_RR32/64 RAX, RCX`
    if (!step_ok && (aop == IR_ADD_RR32 || aop == IR_ADD_RR64) && ops[sp].r1 == RAX && ops[sp].r2 == RCX) {
        if (sp >= (int32_t)body_start + 5 &&
            !(ops[sp - 1].flags & 1u) && !(ops[sp - 2].flags & 1u) &&
            !(ops[sp - 3].flags & 1u) && !(ops[sp - 4].flags & 1u) &&
            ops[sp - 1].op == IR_POP && ops[sp - 1].r1 == RAX &&
            ops[sp - 2].op == IR_MOV_RR64 && ops[sp - 2].r1 == RCX && ops[sp - 2].r2 == RAX &&
            ops[sp - 4].op == IR_PUSH && ops[sp - 4].r1 == RAX &&
            (ops[sp - 5].op == IR_MOV_RI64 || ops[sp - 5].op == IR_MOV_RI32) && ops[sp - 5].r1 == RAX)
        {
            int32_t ld_d = 0; uint8_t ld_w = 0u, ld_sl = 0u;
            if (is_iv_load_op(ops[sp - 3], ld_d, ld_w, ld_sl) &&
                ops[sp - 3].r1 == RAX && ld_d == iv_disp && ld_w == iv_w)
            {
                step_val = (int64_t)(int32_t)(int64_t)ops[sp - 5].imm;
                step_start = (uint32_t)(sp - 5);
                step_ok = true;
            }
        }
    }

    if (!step_ok || step_val == 0 || step_val < -16 || step_val > 16) return false;
    if (step_start <= body_start) return false;

    // 4. Verify ZERO forbidden ops in `[hdr .. latch]`, ZERO other writes to `iv_disp` in `[hdr .. step_start - 1]`,
    //    uniform width for `iv_disp` / `bound_disp` inside `[hdr .. latch]` (for sibling-scope slot reuse),
    //    and (for BK_SLOT / BK_EXPR) ZERO writes to `bound_disp` anywhere in `[hdr .. latch]`!
    for (uint32_t k = hdr; k <= latch; k++) {
        const IrOp o = ops[k];
        if (is_loop_forbidden_op(o.op)) return false;
        uint8_t sw = 0u; bool sxmm = false;
        if (is_mem_store_op(o.op, sw, sxmm) && (o.flags & 0x30u) == 0u && o.r1 == RBP) {
            int32_t sd = (int32_t)(int64_t)o.imm;
            if (sd == iv_disp && (k < step_start || sxmm || sw != iv_w)) return false;
            if ((bk == BK_SLOT || bk == BK_EXPR) && sd == bound_disp) return false;
        }
        uint8_t lw = 0u; bool lxmm = false;
        if (is_mem_load_op(o.op, lw, lxmm) && (o.flags & 0x30u) == 0u && o.r2 == RBP) {
            int32_t ld_d = (int32_t)(int64_t)o.imm;
            if (ld_d == iv_disp && (lxmm || lw != iv_w)) return false;
            if ((bk == BK_SLOT || bk == BK_EXPR) && ld_d == bound_disp && (lxmm || lw != iv_w)) return false;
        }
    }

    ld.hdr            = hdr;
    ld.jcc_idx        = jcc_idx;
    ld.body_start     = body_start;
    ld.step_start     = step_start;
    ld.latch          = latch;
    ld.exit_idx       = exit_idx;
    ld.iv_disp        = iv_disp;
    ld.iv_width       = iv_w;
    ld.iv_signed_load = iv_sload;
    ld.cmp_is_32      = cmp_is_32;
    ld.continue_cc    = continue_cc;
    ld.bound_kind     = bk;
    ld.bound_disp     = bound_disp;
    ld.bound_const    = bound_const;
    ld.bexpr_s        = bexpr_s;
    ld.bexpr_e        = bexpr_e;
    ld.step_val       = step_val;
    return true;
}

__device__ __forceinline__ bool eval_cmp_cc(
    uint64_t lhs, uint64_t rhs, uint8_t cmp_is_32, uint8_t cc, bool& supported)
{
    supported = true;
    if (cmp_is_32) {
        uint32_t lu = (uint32_t)lhs, ru = (uint32_t)rhs;
        int32_t  ls = (int32_t)lu,   rs = (int32_t)ru;
        switch (cc) {
            case CC_L:  return ls <  rs;
            case CC_LE: return ls <= rs;
            case CC_G:  return ls >  rs;
            case CC_GE: return ls >= rs;
            case CC_B:  return lu <  ru;
            case CC_BE: return lu <= ru;
            case CC_A:  return lu >  ru;
            case CC_AE: return lu >= ru;
            case CC_NE: return lu != ru;
            case CC_E:  return lu == ru;
            default: supported = false; return false;
        }
    } else {
        int64_t ls = (int64_t)lhs, rs = (int64_t)rhs;
        switch (cc) {
            case CC_L:  return ls <  rs;
            case CC_LE: return ls <= rs;
            case CC_G:  return ls >  rs;
            case CC_GE: return ls >= rs;
            case CC_B:  return lhs <  rhs;
            case CC_BE: return lhs <= rhs;
            case CC_A:  return lhs >  rhs;
            case CC_AE: return lhs >= rhs;
            case CC_NE: return lhs != rhs;
            case CC_E:  return lhs == rhs;
            default: supported = false; return false;
        }
    }
}

// Verify exact CFG-consistent RSP balance inside `[body_start .. step_start - 1]` (all internal branches strictly forward!)
__device__ __noinline__ bool verify_body_internal_cfg_and_sp(
    const IrOp* ops, uint32_t body_start, uint32_t step_start, bool allow_internal_branches,
    UnrollWorkerScratch& wsc)
{
    for (uint32_t k = body_start; k <= step_start; k++) wsc.sp_arr[k] = -1;
    wsc.sp_arr[body_start] = 0;

    int32_t sp = 0;
    bool reach = true;

    for (uint32_t k = body_start; k < step_start; k++) {
        const IrOp o = ops[k];
        uint8_t op = o.op;

        if (k > body_start && (o.flags & 1u)) {
            if (!allow_internal_branches) return false;
            if (reach) {
                int32_t sq = sp >> 3;
                if (sq < 0 || sq > 64) return false;
                if (wsc.sp_arr[k] >= 0 && wsc.sp_arr[k] != (int8_t)sq) return false;
                wsc.sp_arr[k] = (int8_t)sq;
            } else if (wsc.sp_arr[k] >= 0) {
                sp = (int32_t)wsc.sp_arr[k] * 8;
                reach = true;
            }
        }
        if (!reach) continue;
        if (op == IR_NOP) continue;

        if (op == IR_JMP || op == IR_JCC) {
            if (!allow_internal_branches) return false;
            uint32_t t = (uint32_t)o.imm;
            // Strictly forward inside `[body_start .. step_start - 1]` (reject break/continue/back-edge!)
            if (t <= k || t >= step_start) return false;
            int32_t sq = sp >> 3;
            if (sq < 0 || sq > 64) return false;
            if (wsc.sp_arr[t] >= 0 && wsc.sp_arr[t] != (int8_t)sq) return false;
            wsc.sp_arr[t] = (int8_t)sq;
            if (op == IR_JMP) reach = false;
            continue;
        }
        if (op == IR_PUSH) {
            sp += 8;
        } else if (op == IR_POP) {
            sp -= 8;
            if (sp < 0) return false;
        } else if (op == IR_SUB_RI64 && o.r1 == RSP) {
            int64_t d = (int64_t)o.imm;
            if (d < 0 || (d & 7) != 0 || d > 512) return false;
            sp += (int32_t)d;
        } else if (op == IR_ADD_RI64 && o.r1 == RSP) {
            int64_t d = (int64_t)o.imm;
            if (d < 0 || (d & 7) != 0 || sp < (int32_t)d) return false;
            sp -= (int32_t)d;
        } else {
            OpEffects e = ir_op_reg_effects_lut(o);
            if (e.gd & (1u << RSP)) return false;
        }
    }

    if (reach && sp != 0) return false;
    return true;
}

__device__ __noinline__ void collect_jumps_warp(
    const IrOp* ops, uint32_t n, uint32_t lane, UnrollWorkerScratch& wsc)
{
    uint32_t cnt = 0u;
    uint32_t ovf = 0u;
    uint32_t exc_mask = (1u << lane) - 1u;
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool is_j = (i < n) && (ops[i].op == IR_JMP || ops[i].op == IR_JCC);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_j);
        if (m == 0u) continue;
        uint32_t add = (uint32_t)__popc(m);
        if (cnt + add <= 512u) {
            if (is_j) {
                uint32_t pos = cnt + (uint32_t)__popc(m & exc_mask);
                wsc.jmp_src[pos] = (uint16_t)i;
                wsc.jmp_tgt[pos] = (uint16_t)ops[i].imm;
            }
            cnt += add;
        } else {
            ovf = 1u;
        }
    }
    if (lane == 0u) {
        wsc.n_jmps  = cnt;
        wsc.jmp_ovf = ovf;
    }
    __syncwarp();
}

// ============================================================
// PART 1: Full Small Constant-Trip Inner-Loop Unrolling (0 <= trips <= 16)
// ============================================================
__device__ __noinline__ bool try_full_unroll_one_loop(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc,
    bool& io_slots_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 10u || n >= UNROLL_MAX_IR_OPS) return false;

    // Fast 32-lane pre-check BEFORE classify_rbp_slots & compute_exact_liveness:
    // collect candidate latches in ascending order via __ballot_sync into wsc.jmp_src!
    uint32_t n_cands = 0u;
    uint32_t exc_mask = (1u << lane) - 1u;
    for (uint32_t base = 5u; base + 1u < n; base += 32u) {
        uint32_t latch = base + lane;
        bool is_c = false;
        if (latch + 1u < n && ops[latch].op == IR_JMP) {
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr >= 3u && hdr < latch && (latch - hdr) <= MAX_FULL_BODY_OPS + 32u) {
                uint8_t prev_op = ops[hdr - 1u].op;
                if (prev_op != IR_JMP && prev_op != IR_RET && prev_op != IR_LEAVE && prev_op != IR_UD2) {
                    int32_t lp = (int32_t)latch - 1;
                    while (lp > (int32_t)hdr && ops[lp].op == IR_NOP) lp--;
                    if (lp > (int32_t)hdr) {
                        uint8_t lop = ops[lp].op;
                        if ((lop == IR_MOV_MR32 || lop == IR_MOV_MR64) && ops[lp].r1 == RBP && (int32_t)(int64_t)ops[lp].imm < 0) {
                            uint32_t lim = (hdr + 20u < latch) ? (hdr + 20u) : latch;
                            bool jcc_ok = false, has_cmp_imm = false;
                            for (uint32_t k = hdr; k < lim; k++) {
                                uint8_t kop = ops[k].op;
                                if (kop == IR_CMP_RI32 || kop == IR_CMP_RI64) has_cmp_imm = true;
                                if (kop == IR_JCC) {
                                    if ((uint32_t)ops[k].imm == latch + 1u) jcc_ok = true;
                                    break;
                                }
                            }
                            if (jcc_ok && has_cmp_imm) {
                                bool bad = false;
                                for (uint32_t k = hdr; k < latch; k++) {
                                    uint8_t kop = ops[k].op;
                                    if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_INLINE_ASM ||
                                        kop == IR_ASM_BARRIER || kop == IR_RAW_BYTES) { bad = true; break; }
                                    if ((kop == IR_JMP || kop == IR_JCC) && (uint32_t)ops[k].imm <= k) { bad = true; break; }
                                }
                                if (!bad) is_c = true;
                            }
                        }
                    }
                }
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_c);
        if (m != 0u) {
            if (is_c) {
                uint32_t p = n_cands + (uint32_t)__popc(m & exc_mask);
                if (p < 256u) wsc.cand_latches[p] = (uint16_t)latch;
            }
            n_cands += (uint32_t)__popc(m);
            if (!use_fast) break;
        }
    }
    if (n_cands == 0u) return false;
    __syncwarp();

    if (!io_slots_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        io_slots_valid = true;
    }
    if (sm.ht_ovf != 0u) return false;

    // Lazy liveness check: verify at least ONE candidate loop passes `parse_loop_header_and_step` BEFORE `compute_exact_liveness`!
    uint32_t any_parsed = 0u;
    if (lane == 0u) {
        const bool use_clist = use_fast && (n_cands <= 256u);
        const uint32_t clim = use_clist ? n_cands : (n - 1u);
        for (uint32_t ci = use_clist ? 0u : 5u; ci < clim; ci++) {
            uint32_t latch = use_clist ? (uint32_t)wsc.cand_latches[ci] : ci;
            if (ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch || (latch - hdr) > MAX_FULL_BODY_OPS + 32u) continue;
            uint8_t prev_op = ops[hdr - 1u].op;
            if (prev_op == IR_JMP || prev_op == IR_RET || prev_op == IR_LEAVE || prev_op == IR_UD2) continue;
            LoopDesc ld{};
            if (parse_loop_header_and_step(ops, n, hdr, latch, sm, ld) &&
                ld.bound_kind == BK_CONST &&
                ld.step_start > ld.body_start && (ld.step_start - ld.body_start) <= MAX_FULL_BODY_OPS) {
                any_parsed = 1u;
                break;
            }
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, any_parsed, 0) == 0u) return false;

    compute_exact_liveness(ops, n, lane, sm, wsc, use_fast);
    collect_jumps_warp(ops, n, lane, wsc);

    uint32_t did_unroll = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;
    uint32_t sp_hdr = 0u, sp_latch = 0u, sp_unr_end = 0u;
    int32_t  sp_kill_init = -1;

    if (lane == 0u) {
        // Count current approximate BBs so we never push `ir_opt_cfg` past `MAX_CFG_BBS = 256`
        uint32_t cur_bbs = 1u;
        for (uint32_t i = 1u; i < n; i++) {
            if (ops[i].flags & 1u) cur_bbs++;
        }

        const bool use_clist = use_fast && (n_cands <= 256u);
        const uint32_t jlim = use_clist ? n_cands : (n - 1u);
        for (uint32_t ji = use_clist ? 0u : 5u; ji < jlim; ji++) {
            uint32_t latch = use_clist ? (uint32_t)wsc.cand_latches[ji] : ji;
            if (latch < 5u || latch + 1u >= n || ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;

            // Verify `hdr - 1` falls through cleanly into `hdr`
            uint8_t prev_op = ops[hdr - 1u].op;
            if (prev_op == IR_JMP || prev_op == IR_RET || prev_op == IR_LEAVE || prev_op == IR_UD2) continue;

            // Verify via jump table (`O(n_jmps)`):
            //   1. `latch` is the ONLY jump in `[0 .. n-1]` targeting `hdr`!
            //   2. NO jump outside `[hdr .. latch]` targets ANY op in `(hdr .. latch]`!
            //   3. NO nested back-edge inside `[hdr .. latch - 1]`!
            bool cfg_ok = true;
            if (wsc.jmp_ovf == 0u) {
                uint32_t nj = wsc.n_jmps;
                for (uint32_t m = 0u; m < nj; m++) {
                    uint32_t k = (uint32_t)wsc.jmp_src[m];
                    uint32_t tgt = (uint32_t)wsc.jmp_tgt[m];
                    if (k < hdr || k > latch) {
                        if (tgt >= hdr && tgt <= latch) { cfg_ok = false; break; }
                    } else if (k < latch) {
                        if (tgt <= k) { cfg_ok = false; break; }
                    }
                }
            } else {
                for (uint32_t k = 0u; k < n; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop != IR_JMP && kop != IR_JCC) continue;
                    uint32_t tgt = (uint32_t)ops[k].imm;
                    if (k < hdr || k > latch) {
                        if (tgt >= hdr && tgt <= latch) { cfg_ok = false; break; }
                    } else if (k < latch) {
                        if (tgt <= k) { cfg_ok = false; break; }
                    }
                }
            }
            if (!cfg_ok) continue;

            LoopDesc ld{};
            if (!parse_loop_header_and_step(ops, n, hdr, latch, sm, ld)) continue;
            if (ld.bound_kind != BK_CONST) continue;

            uint32_t body_len = ld.step_start - ld.body_start;
            if (body_len == 0u || body_len > MAX_FULL_BODY_OPS) continue;

            // Verify no jump inside `[hdr .. latch]` targets `step_start` (e.g. `continue`) or `exit_idx` (other than `jcc_idx`)
            bool body_jumps_ok = true;
            uint32_t body_internal_j = 0u;
            for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                if (ops[k].op == IR_JMP || ops[k].op == IR_JCC) {
                    uint32_t t = (uint32_t)ops[k].imm;
                    if (t <= k || t >= ld.step_start) { body_jumps_ok = false; break; }
                    body_internal_j++;
                }
            }
            if (!body_jumps_ok) continue;

            // Verify RSP balance inside body
            if (!verify_body_internal_cfg_and_sp(ops, ld.body_start, ld.step_start, true, wsc)) continue;

            // Verify RAX and EFLAGS dead at `exit_idx` so we can write `final_iv` safely
            if ((wsc.live_gp[ld.exit_idx] & (1u << RAX)) != 0u || wsc.live_fl[ld.exit_idx] != 0u) continue;

            // Find constant preheader initialization of `[RBP + iv_disp]` in the BB immediately preceding `hdr`!
            bool has_const_init = false;
            uint64_t init_val = 0ULL;
            int32_t init_store_idx = -1;
            {
                int32_t p = (int32_t)hdr - 1;
                int32_t store_idx = -1;
                uint8_t src_reg = 255u;
                while (p >= 3) {
                    const IrOp po = ops[p];
                    uint8_t pop = po.op;
                    if (pop == IR_JMP || pop == IR_JCC || pop == IR_CALL_SYM || pop == IR_CALL_R64 ||
                        pop == IR_RET || pop == IR_LEAVE || pop == IR_INLINE_ASM || pop == IR_RAW_BYTES) {
                        break;
                    }
                    uint8_t sw = 0u; bool sxmm = false;
                    if (is_mem_store_op(pop, sw, sxmm) && (po.flags & 0x30u) == 0u &&
                        po.r1 == RBP && (int32_t)(int64_t)po.imm == ld.iv_disp)
                    {
                        if (!sxmm && sw == ld.iv_width) {
                            store_idx = p;
                            src_reg = po.r2;
                        }
                        break;
                    }
                    if (po.flags & 1u) break;
                    p--;
                }
                if (store_idx >= 3 && src_reg < 16u && !(ops[store_idx].flags & 1u)) {
                    init_store_idx = store_idx;
                    int32_t q = store_idx - 1;
                    while (q >= 3) {
                        const IrOp qo = ops[q];
                        uint8_t qop = qo.op;
                        if (qop == IR_NOP) {
                            if (qo.flags & 1u) break;
                            q--;
                            continue;
                        }
                        if (qop == IR_JMP || qop == IR_JCC || qop == IR_CALL_SYM || qop == IR_CALL_R64 ||
                            qop == IR_RET || qop == IR_LEAVE) {
                            break;
                        }
                        if (qop == IR_MOV_RI64 && qo.r1 == src_reg) {
                            init_val = qo.imm; has_const_init = true; break;
                        }
                        if (qop == IR_MOV_RI32 && qo.r1 == src_reg) {
                            init_val = (uint64_t)(uint32_t)qo.imm; has_const_init = true; break;
                        }
                        if ((qop == IR_XOR_RR32 || qop == IR_XOR_RR64) && qo.r1 == src_reg && qo.r2 == src_reg) {
                            init_val = 0ULL; has_const_init = true; break;
                        }
                        if ((qop == IR_MOV_RR32 || qop == IR_MOV_RR64 || qop == IR_MOVSXD_RR) &&
                            qo.r1 == src_reg && qo.r2 < 16u) {
                            src_reg = qo.r2;
                            if (qo.flags & 1u) break;
                            q--;
                            continue;
                        }
                        OpEffects qe = use_fast ? ir_op_reg_effects_lut(qo) : ir_op_reg_effects(qo);
                        if (qe.gd & (1u << src_reg)) break;
                        if (qo.flags & 1u) break;
                        q--;
                    }
                }
            }
            if (!has_const_init) continue;

            // Bit-exact x86-64 loop simulation up to `MAX_FULL_TRIPS` (16) iterations!
            uint64_t cur = (ld.iv_width == 4u)
                ? (ld.iv_signed_load ? (uint64_t)(int64_t)(int32_t)init_val : (uint64_t)(uint32_t)init_val)
                : init_val;
            uint32_t trips = 0u;
            bool exact_fit = false;
            bool cc_ok = true;
            for (uint32_t it = 0u; it <= MAX_FULL_TRIPS; it++) {
                bool cont = eval_cmp_cc(cur, ld.bound_const, ld.cmp_is_32, ld.continue_cc, cc_ok);
                if (!cc_ok) break;
                if (!cont) {
                    trips = it;
                    exact_fit = true;
                    break;
                }
                if (it == MAX_FULL_TRIPS) break;
                sm.iter_vals[it] = cur;
                uint64_t nxt = cur + (uint64_t)ld.step_val;
                if (ld.iv_width == 4u) {
                    nxt = ld.iv_signed_load ? (uint64_t)(int64_t)(int32_t)nxt : (uint64_t)(uint32_t)nxt;
                }
                cur = nxt;
            }
            if (!cc_ok || !exact_fit) continue;
            if (cur_bbs + body_internal_j * 2u * trips > 200u) continue;
            uint32_t max_unr_body = (trips <= 4u) ? 1024u : 512u;
            if (trips * body_len > max_unr_body) continue;
            // Preserve 256-bit AVX2 vectorization in `ir_opt_simd` on branchless >=8-trip non-RBP pointer-array
            // loops (e.g. `XXH3_accumulate_512`), while still full-unrolling `trips <= 7` and any loop referencing
            // an `[RBP - disp]` local array (`IR_LEA [RBP - ...]`) for downstream SROA scalarization!
            if (trips >= 8u && body_internal_j == 0u && ld.step_val == 1ULL) {
                bool has_non_rbp_mem_st = false;
                bool has_rbp_lea = false;
                for (uint32_t k = hdr; k < latch; k++) {
                    uint8_t sw = 0u; bool sxmm = false;
                    if (ops[k].op == IR_LEA && ops[k].r2 == RBP && (int32_t)(int64_t)ops[k].imm < 0) {
                        has_rbp_lea = true;
                    } else if (k >= ld.body_start && k < ld.step_start &&
                               is_mem_store_op(ops[k].op, sw, sxmm) &&
                               ops[k].r1 != RBP && ops[k].r1 != RSP && sw >= 4u) {
                        has_non_rbp_mem_st = true;
                    }
                }
                if (has_non_rbp_mem_st && !has_rbp_lea) continue;
            }

            uint64_t final_iv = cur;
            uint32_t loop_span = latch - hdr + 1u;
            uint32_t extra_tail = (trips > 0u) ? 2u : 0u;
            uint32_t est_len = (n - loop_span) + trips * body_len + extra_tail;
            if (est_len > UNROLL_MAX_IR_OPS || est_len >= MAX_OPT_IR_OPS) continue;

            // Build unrolled IR into `wsc.buf`!
            uint32_t out_p = 0u;
            if (use_fast) {
                out_p = hdr;
            } else {
                for (uint32_t i = 0u; i < hdr; i++) {
                    wsc.idx_map[i] = (uint16_t)out_p;
                    wsc.buf[out_p++] = ops[i];
                }
            }

            uint32_t unroll_start = out_p;
            if (!use_fast) {
                for (uint32_t i = hdr; i <= latch; i++) {
                    wsc.idx_map[i] = (uint16_t)unroll_start;
                }
            }

            bool iv_load_left = false;
            for (uint32_t it = 0u; it < trips; it++) {
                uint32_t iter_base = out_p;
                uint64_t iv_v = sm.iter_vals[it];
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    IrOp co = ops[k];
                    co.flags &= 0x30u;
                    // Substitute constant IV loads directly (avoiding EFLAGS clobber if iv_v == 0 and flags live!)
                    if ((co.flags & 0x30u) == 0u && co.r2 == RBP && (int32_t)(int64_t)co.imm == ld.iv_disp &&
                        (iv_v != 0ULL || wsc.live_fl[k + 1u] == 0u))
                    {
                        if (co.op == IR_MOVSXD_RM) {
                            co = {IR_MOV_RI64, co.r1, 0u, 0u, 0u, (uint64_t)(int64_t)(int32_t)iv_v};
                        } else if (co.op == IR_MOV_RM32) {
                            co = {IR_MOV_RI32, co.r1, 0u, 0u, 0u, (uint64_t)(uint32_t)iv_v};
                        } else if (co.op == IR_MOV_RM64) {
                            co = {IR_MOV_RI64, co.r1, 0u, 0u, 0u, iv_v};
                        } else {
                            uint8_t lw = 0u; bool lx = false;
                            if (is_mem_load_op(co.op, lw, lx)) iv_load_left = true;
                        }
                    } else if ((co.flags & 0x30u) == 0u && co.r2 == RBP && (int32_t)(int64_t)co.imm == ld.iv_disp) {
                        uint8_t lw = 0u; bool lx = false;
                        if (is_mem_load_op(co.op, lw, lx)) iv_load_left = true;
                    } else if (co.op == IR_JMP || co.op == IR_JCC) {
                        uint32_t orig_t = (uint32_t)co.imm;
                        co.imm = (uint64_t)(iter_base + (orig_t - ld.body_start));
                    }
                    wsc.buf[out_p++] = co;
                }
            }

            // Check if clean unescaped IV slot is completely dead outside [hdr .. latch]
            bool iv_read_outside = false;
            int iv_s_chk = use_fast ? slot_ht_find(sm, ld.iv_disp) : -1;
            if (use_fast && sm.ht_ovf == 0u && iv_s_chk >= 0) {
                uint32_t inside_loads = 0u;
                for (uint32_t k = hdr; k <= latch; k++) {
                    const IrOp& ko = ops[k];
                    uint8_t lw = 0u; bool lx = false;
                    if ((ko.flags & 0x30u) == 0u && is_mem_load_op(ko.op, lw, lx) &&
                        ko.r2 == RBP && (int32_t)(int64_t)ko.imm == ld.iv_disp) {
                        inside_loads++;
                    }
                }
                iv_read_outside = (inside_loads < (uint32_t)sm.ht_loads[iv_s_chk]);
            } else {
                for (uint32_t k = 0u; k < n; k++) {
                    if (k >= hdr && k <= latch) continue;
                    const IrOp& ko = ops[k];
                    uint8_t lw = 0u; bool lx = false;
                    if ((ko.flags & 0x30u) == 0u && is_mem_load_op(ko.op, lw, lx) &&
                        ko.r2 == RBP && (int32_t)(int64_t)ko.imm == ld.iv_disp) {
                        iv_read_outside = true;
                        break;
                    }
                }
            }

            if (trips > 0u && (iv_read_outside || iv_load_left)) {
                if (ld.iv_width == 4u) {
                    wsc.buf[out_p++] = {IR_MOV_RI64, RAX, 0u, 0u, 0u,
                                        ld.iv_signed_load ? (uint64_t)(int64_t)(int32_t)final_iv
                                                          : (uint64_t)(uint32_t)final_iv};
                    wsc.buf[out_p++] = {IR_MOV_MR32, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)ld.iv_disp};
                } else {
                    wsc.buf[out_p++] = {IR_MOV_RI64, RAX, 0u, 0u, 0u, final_iv};
                    wsc.buf[out_p++] = {IR_MOV_MR64, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)ld.iv_disp};
                }
            } else if (!iv_read_outside && !iv_load_left && init_store_idx >= 3 && (uint32_t)init_store_idx < hdr) {
                if (use_fast) {
                    sp_kill_init = init_store_idx;
                } else {
                    uint32_t is_out = (uint32_t)wsc.idx_map[init_store_idx];
                    wsc.buf[is_out] = {IR_NOP, 0u, 0u, (uint8_t)(wsc.buf[is_out].flags & 1u), 0u, 0ULL};
                }
            }

            if (use_fast) {
                sp_hdr = hdr;
                sp_latch = latch;
                sp_unr_end = out_p;
                uint32_t total_len = out_p + (n - (latch + 1u));
                if (total_len <= n) {
                    new_off = fm.ir_off;
                    new_len = total_len;
                    did_unroll = 1u;
                } else {
                    uint32_t alloc_off = atomicAdd(d_ir_bump, total_len);
                    if (alloc_off + total_len <= ir_arena_cap) {
                        new_off = alloc_off;
                        new_len = total_len;
                        did_unroll = 1u;
                    }
                }
                break;
            }

            for (uint32_t i = latch + 1u; i < n; i++) {
                wsc.idx_map[i] = (uint16_t)out_p;
                wsc.buf[out_p++] = ops[i];
            }
            wsc.idx_map[n] = (uint16_t)out_p;

            // Remap all external branches (`orig_i < hdr || orig_i > latch`)
            for (uint32_t orig_i = 0u; orig_i < n; orig_i++) {
                if (orig_i >= hdr && orig_i <= latch) continue;
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k  = (uint32_t)wsc.idx_map[orig_i];
                    uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                    uint32_t nt = (orig_t <= n) ? (uint32_t)wsc.idx_map[orig_t] : out_p;
                    if (nt >= out_p) nt = out_p - 1u;
                    wsc.buf[out_k].imm = (uint64_t)nt;
                }
            }

            // Allocate expanded slice in `d_ir_arena` (or write in-place if `out_p <= n`)
            if (out_p <= n) {
                new_off = fm.ir_off;
                new_len = out_p;
                did_unroll = 1u;
            } else {
                uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
                if (alloc_off + out_p <= ir_arena_cap) {
                    new_off = alloc_off;
                    new_len = out_p;
                    did_unroll = 1u;
                }
            }
            break; // unroll one loop per pass, then scalarize & re-scan
        }
    }

    did_unroll = __shfl_sync(0xFFFFFFFFu, did_unroll, 0);
    if (did_unroll != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        if (use_fast) {
            sp_hdr       = __shfl_sync(0xFFFFFFFFu, sp_hdr, 0);
            sp_latch     = __shfl_sync(0xFFFFFFFFu, sp_latch, 0);
            sp_unr_end   = __shfl_sync(0xFFFFFFFFu, sp_unr_end, 0);
            sp_kill_init = __shfl_sync(0xFFFFFFFFu, sp_kill_init, 0);
            auto remap_t = [&](uint32_t ot) -> uint32_t {
                uint32_t nt;
                if (ot < sp_hdr) nt = ot;
                else if (ot <= sp_latch) nt = sp_hdr;
                else if (ot <= n) nt = sp_unr_end + (ot - (sp_latch + 1u));
                else nt = new_len;
                if (nt >= new_len) nt = new_len - 1u;
                return nt;
            };
            uint32_t tail_len = n - (sp_latch + 1u);
            if (dst == ops) {
                for (uint32_t k = lane; k < tail_len; k += 32u) {
                    IrOp o = ops[sp_latch + 1u + k];
                    if (o.op == IR_JMP || o.op == IR_JCC) o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                    wsc.buf[sp_unr_end + k] = o;
                }
                __syncwarp();
                for (uint32_t i = lane; i < sp_hdr; i += 32u) {
                    IrOp o = ops[i];
                    if ((int32_t)i == sp_kill_init) {
                        o = {IR_NOP, 0u, 0u, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                    } else if (o.op == IR_JMP || o.op == IR_JCC) {
                        o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                    }
                    dst[i] = o;
                }
                for (uint32_t i = sp_hdr + lane; i < new_len; i += 32u) dst[i] = wsc.buf[i];
            } else {
                for (uint32_t i = lane; i < sp_hdr; i += 32u) {
                    IrOp o = ops[i];
                    if ((int32_t)i == sp_kill_init) {
                        o = {IR_NOP, 0u, 0u, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                    } else if (o.op == IR_JMP || o.op == IR_JCC) {
                        o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                    }
                    dst[i] = o;
                }
                for (uint32_t i = sp_hdr + lane; i < sp_unr_end; i += 32u) dst[i] = wsc.buf[i];
                for (uint32_t k = lane; k < tail_len; k += 32u) {
                    IrOp o = ops[sp_latch + 1u + k];
                    if (o.op == IR_JMP || o.op == IR_JCC) o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                    dst[sp_unr_end + k] = o;
                }
            }
        } else {
            for (uint32_t k = lane; k < new_len; k += 32u) {
                dst[k] = wsc.buf[k];
            }
        }
        __syncwarp();
        if (d_ir_loc) {
            if (use_fast) {
                for (uint32_t i = lane; i <= n; i += 32u) {
                    uint32_t m = (i < sp_hdr) ? i
                               : (i <= sp_latch) ? sp_hdr
                               : (sp_unr_end + (i - (sp_latch + 1u)));
                    wsc.idx_map[i] = (uint16_t)m;
                }
                __syncwarp();
            }
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wsc.buf), n, new_len, wsc.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) {
            fm.ir_off = new_off;
            fm.ir_len = new_len;
        }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        return true;
    }
    return false;
}

// ============================================================
// Post-Unroll Stack-Array Scalarization Helper
// Folds constant index arithmetic on `IR_LEA r, RBP, arr_disp`, rewrites `[r_rbp_derived + off]`
// directly to `[RBP + const_disp]`, collapses `PUSH/POP` stack-pointer shuttles, and sweeps dead LEAs!
// ============================================================
__device__ __noinline__ bool run_scalarize_arrays(
    IrOp* ops, uint32_t& io_n, uint32_t lane, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc,
    bool use_fast = true, uint32_t* loc = nullptr)
{
    uint32_t n = io_n;
    // Fast 32-lane pre-filter: skip entirely if function has 0 non-sentinel `IR_LEA RBP`!
    uint32_t my_lea = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        if (ops[i].op == IR_LEA && ops[i].r2 == RBP && ops[i].r1 != R11) { my_lea = 1u; break; }
    }
    if (!__any_sync(0xFFFFFFFFu, my_lea != 0u)) return false;

    uint32_t changed = 0u;
    compute_exact_liveness(ops, n, lane, sm, wsc, use_fast);

    if (lane == 0u) {
        int psp = 0;
        uint16_t c_m = 0u, p_m = 0u;
        auto has_c = [&](uint8_t r) -> bool { return ((c_m >> r) & 1u) != 0u; };
        auto has_p = [&](uint8_t r) -> bool { return ((p_m >> r) & 1u) != 0u; };
        auto set_c = [&](uint8_t r, uint64_t v) { c_m |= (uint16_t)(1u << r); p_m &= (uint16_t)~(1u << r); sm.c_val[r] = v; };
        auto set_p = [&](uint8_t r, int32_t d, uint32_t a) { p_m |= (uint16_t)(1u << r); c_m &= (uint16_t)~(1u << r); sm.p_disp[r] = d; sm.p_aux[r] = a; };
        auto clr_r = [&](uint8_t r) { uint16_t b = (uint16_t)~(1u << r); c_m &= b; p_m &= b; };
        auto reset_bb = [&]() { c_m = 0u; p_m = 0u; psp = 0; };
        auto derive_sub_aux = [](uint32_t base_aux, int64_t delta) -> uint32_t {
            if (base_aux == 0u || delta < 0) return 0u;
            return ((uint64_t)delta < (uint64_t)base_aux) ? (uint32_t)((uint64_t)base_aux - (uint64_t)delta) : 0u;
        };
        reset_bb();

        for (uint32_t i = 0u; i < n; i++) {
            IrOp& o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) reset_bb();
            if (op == IR_NOP) continue;

            if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
                op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                reset_bb();
                continue;
            }

            // Track balanced intra-BB PUSH/POP for constants and `RBP + disp` pointers
            if (op == IR_PUSH && o.r1 < 16u) {
                if (o.r1 == RSP) { psp = 0; continue; }
                uint8_t kind = 0u;
                uint64_t val = 0ULL;
                int32_t disp = 0;
                uint32_t aux = 0u;
                if (has_p(o.r1)) {
                    kind = 2u; disp = sm.p_disp[o.r1]; aux = sm.p_aux[o.r1];
                } else if (has_c(o.r1)) {
                    kind = 1u; val = sm.c_val[o.r1];
                }
                if (psp < 16) {
                    sm.stk_kind[psp]     = kind;
                    sm.stk_val[psp]      = val;
                    sm.stk_disp[psp]     = disp;
                    sm.stk_aux[psp]      = aux;
                    sm.stk_push_idx[psp] = i;
                    psp++;
                } else {
                    psp = 0;
                }
                continue;
            }
            if (op == IR_POP && o.r1 < 16u) {
                if (o.r1 == RSP || o.r1 == RBP) {
                    psp = 0;
                    clr_r(o.r1);
                    continue;
                }
                if (psp > 0) {
                    psp--;
                    uint8_t kind = sm.stk_kind[psp];
                    if (kind == 2u) {
                        uint32_t pidx = sm.stk_push_idx[psp];
                        int32_t  disp = sm.stk_disp[psp];
                        uint32_t aux  = sm.stk_aux[psp];
                        ops[pidx] = {IR_NOP, 0, 0, (uint8_t)(ops[pidx].flags & 1u), 0u, 0ULL};
                        o = {IR_LEA, o.r1, RBP, (uint8_t)(o.flags & 1u), aux, (uint64_t)(int64_t)disp};
                        set_p(o.r1, disp, aux);
                        changed = 1u;
                        continue;
                    } else if (kind == 1u) {
                        set_c(o.r1, sm.stk_val[psp]);
                        continue;
                    }
                }
                clr_r(o.r1);
                continue;
            }

            // Immediate loads
            if (op == IR_MOV_RI64 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                set_c(o.r1, o.imm);
                continue;
            }
            if (op == IR_MOV_RI32 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                set_c(o.r1, (uint64_t)(uint32_t)o.imm);
                continue;
            }
            if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                set_c(o.r1, 0ULL);
                continue;
            }

            // Register copies & sign/zero extensions
            if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                if (o.r2 == RSP) psp = 0;
                if (has_c(o.r2))      set_c(o.r1, sm.c_val[o.r2]);
                else if (has_p(o.r2)) set_p(o.r1, sm.p_disp[o.r2], sm.p_aux[o.r2]);
                else                  clr_r(o.r1);
                continue;
            }
            if ((op == IR_MOV_RR32 || op == IR_MOVSXD_RR || op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 ||
                 op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                if (has_c(o.r2)) {
                    uint64_t v = sm.c_val[o.r2];
                    if (op == IR_MOV_RR32)   v = (uint64_t)(uint32_t)v;
                    if (op == IR_MOVSXD_RR)  v = (uint64_t)(int64_t)(int32_t)v;
                    if (op == IR_MOVZX_RR8)  v = (uint64_t)(uint8_t)v;
                    if (op == IR_MOVSX_RR8)  v = (uint64_t)(int64_t)(int8_t)v;
                    if (op == IR_MOVZX_RR16) v = (uint64_t)(uint16_t)v;
                    if (op == IR_MOVSX_RR16) v = (uint64_t)(int64_t)(int16_t)v;
                    set_c(o.r1, v);
                } else {
                    clr_r(o.r1);
                }
                continue;
            }

            // LEA & LEA_SIB provenance
            if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r2 != 255u) {
                if (o.r2 == RSP) psp = 0;
                if (o.r2 == RBP) {
                    if (o.r1 != R11) set_p(o.r1, (int32_t)(int64_t)o.imm, o.aux);
                    else             clr_r(o.r1);
                    continue;
                }
                if (o.r2 < 16u && has_p(o.r2)) {
                    int64_t off = (int64_t)(int32_t)(int64_t)o.imm;
                    int64_t nd  = (int64_t)sm.p_disp[o.r2] + off;
                    if (nd >= -2147483648LL && nd <= 2147483647LL) {
                        uint32_t naux = o.aux ? o.aux : derive_sub_aux(sm.p_aux[o.r2], off);
                        set_p(o.r1, (int32_t)nd, naux);
                        continue;
                    }
                }
                clr_r(o.r1);
                continue;
            }
            if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t base = o.r2;
                uint8_t idx  = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc   = (uint8_t)((o.aux >> 8) & 0xFFu);
                int64_t disp = (int64_t)(int32_t)(int64_t)o.imm;
                if (base == RSP) psp = 0;
                if (idx < 16u && has_c(idx)) {
                    int64_t idx_off = (int64_t)(sm.c_val[idx] << sc) + disp;
                    if (base == RBP || (base < 16u && has_p(base))) {
                        int64_t bd = (base == RBP) ? 0LL : (int64_t)sm.p_disp[base];
                        int64_t nd = bd + idx_off;
                        if (nd >= -2147483648LL && nd <= 2147483647LL) {
                            set_p(o.r1, (int32_t)nd, (base < 16u && base != RBP) ? derive_sub_aux(sm.p_aux[base], idx_off) : 0u);
                        } else clr_r(o.r1);
                    } else if (base == 255u || (base < 16u && has_c(base))) {
                        uint64_t bv = (base == 255u) ? 0ULL : sm.c_val[base];
                        set_c(o.r1, bv + (uint64_t)idx_off);
                    } else clr_r(o.r1);
                } else {
                    clr_r(o.r1);
                }
                continue;
            }

            // Constant index & pointer-offset arithmetic
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                int64_t delta = (op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)o.imm
                                                    : -(int64_t)(int32_t)(int64_t)o.imm;
                if (has_p(o.r1)) {
                    int64_t nd = (int64_t)sm.p_disp[o.r1] + delta;
                    if (nd >= -2147483648LL && nd <= 2147483647LL) {
                        sm.p_disp[o.r1] = (int32_t)nd;
                        sm.p_aux[o.r1]  = derive_sub_aux(sm.p_aux[o.r1], delta);
                    } else {
                        clr_r(o.r1);
                    }
                } else if (has_c(o.r1)) {
                    sm.c_val[o.r1] += (uint64_t)delta;
                }
                continue;
            }
            if ((op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32) &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                p_m &= (uint16_t)~(1u << o.r1);
                if (has_c(o.r1)) {
                    uint32_t a = (uint32_t)sm.c_val[o.r1];
                    uint32_t b = (uint32_t)(int32_t)(int64_t)o.imm;
                    uint32_t res = (op == IR_ADD_RI32) ? (a + b) :
                                   (op == IR_SUB_RI32) ? (a - b) :
                                   (op == IR_AND_RI32) ? (a & b) :
                                   (op == IR_OR_RI32)  ? (a | b) : (a ^ b);
                    sm.c_val[o.r1] = (uint64_t)res;
                }
                continue;
            }
            if ((op == IR_AND_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64) &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                p_m &= (uint16_t)~(1u << o.r1);
                if (has_c(o.r1)) {
                    uint64_t b = (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
                    if (op == IR_AND_RI64) sm.c_val[o.r1] &= b;
                    else if (op == IR_OR_RI64) sm.c_val[o.r1] |= b;
                    else sm.c_val[o.r1] ^= b;
                }
                continue;
            }
            if ((op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64 ||
                 op == IR_SHL_I32 || op == IR_SHR_I32 || op == IR_SAR_I32) &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                p_m &= (uint16_t)~(1u << o.r1);
                if (has_c(o.r1)) {
                    uint64_t v = sm.c_val[o.r1];
                    uint8_t sh = o.r2;
                    if (op == IR_SHL_I64)      v = v << (sh & 63u);
                    else if (op == IR_SHR_I64) v = v >> (sh & 63u);
                    else if (op == IR_SAR_I64) v = (uint64_t)((int64_t)v >> (sh & 63u));
                    else if (op == IR_SHL_I32) v = (uint64_t)((uint32_t)v << (sh & 31u));
                    else if (op == IR_SHR_I32) v = (uint64_t)((uint32_t)v >> (sh & 31u));
                    else                       v = (uint64_t)(uint32_t)((int32_t)(uint32_t)v >> (sh & 31u));
                    sm.c_val[o.r1] = v;
                    if (wsc.live_fl[i + 1u] == 0u) {
                        uint8_t movop = (op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64) ? IR_MOV_RI64 : IR_MOV_RI32;
                        o = {movop, o.r1, 0u, (uint8_t)(o.flags & 1u), 0u, v};
                        changed = 1u;
                    }
                }
                continue;
            }
            if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                if (has_c(o.r2)) {
                    int64_t imm_v = (int64_t)(int32_t)(int64_t)o.imm;
                    uint64_t v = (op == IR_IMUL_RRI64)
                        ? (uint64_t)((int64_t)sm.c_val[o.r2] * imm_v)
                        : (uint64_t)(uint32_t)((int32_t)(uint32_t)sm.c_val[o.r2] * (int32_t)imm_v);
                    set_c(o.r1, v);
                    if (wsc.live_fl[i + 1u] == 0u) {
                        o = {(uint8_t)((op == IR_IMUL_RRI64) ? IR_MOV_RI64 : IR_MOV_RI32),
                             o.r1, 0u, (uint8_t)(o.flags & 1u), 0u, v};
                        changed = 1u;
                    }
                } else {
                    clr_r(o.r1);
                }
                continue;
            }
            if (op == IR_ADD_RR64 && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                if (has_p(o.r1) && has_c(o.r2)) {
                    int64_t off = (int64_t)sm.c_val[o.r2];
                    int64_t nd  = (int64_t)sm.p_disp[o.r1] + off;
                    if (nd >= -2147483648LL && nd <= 2147483647LL) {
                        set_p(o.r1, (int32_t)nd, derive_sub_aux(sm.p_aux[o.r1], off));
                    } else clr_r(o.r1);
                } else if (has_c(o.r1) && has_p(o.r2)) {
                    int64_t off = (int64_t)sm.c_val[o.r1];
                    int64_t nd  = (int64_t)sm.p_disp[o.r2] + off;
                    if (nd >= -2147483648LL && nd <= 2147483647LL) {
                        set_p(o.r1, (int32_t)nd, derive_sub_aux(sm.p_aux[o.r2], off));
                    } else clr_r(o.r1);
                } else if (has_c(o.r1) && has_c(o.r2)) {
                    uint64_t v = sm.c_val[o.r1] + sm.c_val[o.r2];
                    set_c(o.r1, v);
                    if (wsc.live_fl[i + 1u] == 0u) {
                        o = {IR_MOV_RI64, o.r1, 0u, (uint8_t)(o.flags & 1u), 0u, v};
                        changed = 1u;
                    }
                } else if ((has_c(o.r1) || has_c(o.r2)) && wsc.live_fl[i + 1u] == 0u) {
                    int64_t cv = has_c(o.r1) ? (int64_t)sm.c_val[o.r1] : (int64_t)sm.c_val[o.r2];
                    uint8_t other = has_c(o.r1) ? o.r2 : o.r1;
                    if (other < 16u && other != RSP && cv >= -2147483648LL && cv <= 2147483647LL) {
                        if (cv == 0LL) {
                            if (o.r1 == other) o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            else               o = {IR_MOV_RR64, o.r1, other, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        } else {
                            o = {IR_LEA, o.r1, other, (uint8_t)(o.flags & 1u), 0u, (uint64_t)(int64_t)(int32_t)cv};
                        }
                        changed = 1u;
                    }
                    clr_r(o.r1);
                } else {
                    clr_r(o.r1);
                }
                continue;
            }
            if ((op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_IMUL_RR32 ||
                 op == IR_SUB_RR64 || op == IR_IMUL_RR64) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                if (has_c(o.r1) && has_c(o.r2)) {
                    uint64_t a = sm.c_val[o.r1], b = sm.c_val[o.r2];
                    uint64_t v = (op == IR_ADD_RR32)  ? (uint64_t)((uint32_t)a + (uint32_t)b) :
                                 (op == IR_SUB_RR32)  ? (uint64_t)((uint32_t)a - (uint32_t)b) :
                                 (op == IR_IMUL_RR32) ? (uint64_t)((uint32_t)a * (uint32_t)b) :
                                 (op == IR_SUB_RR64)  ? (a - b) : (a * b);
                    set_c(o.r1, v);
                } else {
                    clr_r(o.r1);
                }
                continue;
            }

            // Memory loads & stores: rewrite `[r_rbp_derived + off]` -> `[RBP + const_disp]`!
            uint8_t mw = 0u; bool mxmm = false;
            if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, mxmm)) {
                if (op == IR_MOV_RM64 && o.r2 == RSP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                    int64_t off64 = (int64_t)o.imm;
                    if (off64 >= 0 && (off64 & 7LL) == 0LL && (off64 >> 3) < (int64_t)psp) {
                        int idx = psp - 1 - (int)(off64 >> 3);
                        if (sm.stk_kind[idx] == 2u) {
                            o = {IR_LEA, o.r1, RBP, (uint8_t)(o.flags & 1u), sm.stk_aux[idx], (uint64_t)(int64_t)sm.stk_disp[idx]};
                            set_p(o.r1, sm.stk_disp[idx], sm.stk_aux[idx]);
                            changed = 1u;
                            continue;
                        }
                    }
                }
                if (o.r2 != RBP && o.r2 < 16u && has_p(o.r2)) {
                    int64_t nd = (int64_t)sm.p_disp[o.r2] + (int64_t)(int32_t)(int64_t)o.imm;
                    if (nd < 0 && nd >= -2147483648LL) {
                        o.r2  = RBP;
                        o.imm = (uint64_t)nd;
                        changed = 1u;
                    }
                }
                if (o.r2 == RSP || (!mxmm && o.r1 == RSP)) psp = 0;
                if (!mxmm && o.r1 < 16u) clr_r(o.r1);
                continue;
            }
            if ((o.flags & 0x30u) == 0u && is_mem_store_op(op, mw, mxmm)) {
                if (o.r1 != RBP && o.r1 < 16u && has_p(o.r1)) {
                    int64_t nd = (int64_t)sm.p_disp[o.r1] + (int64_t)(int32_t)(int64_t)o.imm;
                    if (nd < 0 && nd >= -2147483648LL) {
                        o.r1  = RBP;
                        o.imm = (uint64_t)nd;
                        changed = 1u;
                    }
                }
                if (o.r1 == RSP || (!mxmm && o.r2 == RSP)) psp = 0;
                continue;
            }

            // Default: invalidate all defined GP regs and RSP stack if RSP touched (O(1) bitmask!)
            if (psp > 0 || (c_m | p_m) != 0u) {
                uint16_t gd = wsc.op_gd[i];
                if (psp > 0 && ((wsc.op_gu[i] | gd) & (1u << RSP))) psp = 0;
                c_m &= (uint16_t)~gd;
                p_m &= (uint16_t)~gd;
            }
        }
    }
    __syncwarp();

    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    if (changed != 0u) {
        // Sweep dead address-computation chains (including dead `IR_LEA r, RBP`, preserving `R11` volatile sentinels!)
        classify_rbp_slots(ops, n, lane, sm);
        sweep_dead_pure_defs(ops, n, lane, sm, wsc);
        io_n = compact_nops_and_thread_jumps(ops, n, lane, wsc, loc);
        return true;
    }
    return false;
}

// ============================================================
// PART 2: Overflow-Proof `4x` / `2x` Runtime-Counted & Large-Const Inner Loop Unrolling
// ============================================================
__device__ __forceinline__ IrOp make_iv_load_ext64(uint8_t dst, int32_t disp, uint8_t iv_w, uint8_t iv_sload) {
    if (iv_w == 8u) return {IR_MOV_RM64, dst, RBP, 0u, 0u, (uint64_t)(int64_t)disp};
    if (iv_sload)   return {IR_MOVSXD_RM, dst, RBP, 0u, 0u, (uint64_t)(int64_t)disp};
    return {IR_MOV_RM32, dst, RBP, 0u, 0u, (uint64_t)(int64_t)disp};
}

__device__ __noinline__ bool try_runtime_unroll_one_loop(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane, uint32_t compile_flags,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc,
    bool& io_slots_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 10u || n >= UNROLL_MAX_IR_OPS) return false;

    // Fast 32-lane pre-check BEFORE classify_rbp_slots & compute_exact_liveness:
    // collect candidate latches in ascending order via __ballot_sync into wsc.jmp_src!
    uint32_t n_cands = 0u;
    uint32_t exc_mask = (1u << lane) - 1u;
    for (uint32_t base = 5u; base + 1u < n; base += 32u) {
        uint32_t latch = base + lane;
        bool is_c = false;
        if (latch + 1u < n && ops[latch].op == IR_JMP) {
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr >= 3u && hdr < latch && (latch - hdr) <= MAX_RT2_BODY_OPS + 36u) {
                bool skipped = false;
                for (uint32_t s = 0u; s < sm.n_skip_hdrs; s++) {
                    if (sm.skip_hdrs[s] == hdr) { skipped = true; break; }
                }
                if (!skipped) {
                    int32_t lp = (int32_t)latch - 1;
                    while (lp > (int32_t)hdr && ops[lp].op == IR_NOP) lp--;
                    if (lp > (int32_t)hdr) {
                        uint8_t lop = ops[lp].op;
                        if ((lop == IR_MOV_MR32 || lop == IR_MOV_MR64) && ops[lp].r1 == RBP && (int32_t)(int64_t)ops[lp].imm < 0) {
                            uint32_t lim = (hdr + 24u < latch) ? (hdr + 24u) : latch;
                            uint32_t jcc_pos = 0u;
                            for (uint32_t k = hdr; k < lim; k++) {
                                if (ops[k].op == IR_JCC) {
                                    if ((uint32_t)ops[k].imm == latch + 1u) jcc_pos = k;
                                    break;
                                }
                            }
                            if (jcc_pos != 0u) {
                                bool bad = false;
                                for (uint32_t k = jcc_pos + 1u; k < latch; k++) {
                                    uint8_t kop = ops[k].op;
                                    if (kop == IR_JMP || kop == IR_JCC || kop == IR_RET || kop == IR_LEAVE ||
                                        kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_INLINE_ASM ||
                                        kop == IR_ASM_BARRIER || kop == IR_RAW_BYTES) { bad = true; break; }
                                }
                                if (!bad) is_c = true;
                            }
                        }
                    }
                }
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_c);
        if (m != 0u) {
            if (is_c) {
                uint32_t p = n_cands + (uint32_t)__popc(m & exc_mask);
                if (p < 256u) wsc.cand_latches[p] = (uint16_t)latch;
            }
            n_cands += (uint32_t)__popc(m);
            if (!use_fast) break;
        }
    }
    if (n_cands == 0u) return false;
    __syncwarp();

    if (!io_slots_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        io_slots_valid = true;
    }
    if (sm.ht_ovf != 0u) return false;

    // Lazy liveness check: verify at least ONE candidate loop passes `parse_loop_header_and_step` BEFORE `compute_exact_liveness`!
    uint32_t any_rt_parsed = 0u;
    if (lane == 0u) {
        const bool use_clist = use_fast && (n_cands <= 256u);
        const uint32_t clim = use_clist ? n_cands : (n - 1u);
        for (uint32_t ci = use_clist ? 0u : 5u; ci < clim; ci++) {
            uint32_t latch = use_clist ? (uint32_t)wsc.cand_latches[ci] : ci;
            if (ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch || (latch - hdr) > MAX_RT2_BODY_OPS + 36u) continue;
            bool skipped = false;
            for (uint32_t s = 0u; s < sm.n_skip_hdrs; s++) {
                if (sm.skip_hdrs[s] == hdr) { skipped = true; break; }
            }
            if (skipped) continue;
            LoopDesc ld{};
            if (parse_loop_header_and_step(ops, n, hdr, latch, sm, ld) &&
                ld.step_start > ld.body_start && (ld.step_start - ld.body_start) <= MAX_RT2_BODY_OPS) {
                any_rt_parsed = 1u;
                break;
            }
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, any_rt_parsed, 0) == 0u) return false;

    compute_exact_liveness(ops, n, lane, sm, wsc, use_fast);
    collect_jumps_warp(ops, n, lane, wsc);

    uint32_t did_unroll = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;
    uint32_t sp_hdr = 0u, sp_latch = 0u, sp_new_exit = 0u, sp_new_frame = 0u;

    if (lane == 0u) {
        const bool no_wrapv = (compile_flags & CF_WRAPV) == 0u;

        // Check whether prologue supports clean local-slot allocation (for `BK_EXPR` bound and precomputed `limit_U = N - U`!)
        const bool can_alloc_frame =
            (fm.used_callee_mask == 0u) &&
            (ops[0].op == IR_PUSH && ops[0].r1 == RBP) &&
            (ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP) &&
            (ops[2].op == IR_PROLOGUE_SUB_RSP && ops[2].aux <= 16u && (uint64_t)ops[2].imm <= 0x40000000ULL);
        const uint32_t cur_frame = can_alloc_frame ? (uint32_t)ops[2].imm : 0u;

        const bool use_clist = use_fast && (n_cands <= 256u);
        const uint32_t jlim = use_clist ? n_cands : (n - 1u);
        for (uint32_t ji = use_clist ? 0u : 5u; ji < jlim; ji++) {
            uint32_t latch = use_clist ? (uint32_t)wsc.cand_latches[ji] : ji;
            if (latch < 5u || latch + 1u >= n || ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;

            // Skip headers we already created (U-way main loop & 1x remainder epilogue)
            bool already_unrolled = false;
            for (uint32_t s = 0u; s < sm.n_skip_hdrs; s++) {
                if (sm.skip_hdrs[s] == hdr) { already_unrolled = true; break; }
            }
            if (already_unrolled) continue;

            // Verify via jump table (`O(n_jmps)`):
            //   1. No jump outside `[hdr .. latch]` targets `(hdr .. latch]` (unique loop entry at `hdr`!)
            //   2. No nested back-edge inside `[hdr .. latch - 1]`!
            bool cfg_ok = true;
            if (wsc.jmp_ovf == 0u) {
                uint32_t nj = wsc.n_jmps;
                for (uint32_t m = 0u; m < nj; m++) {
                    uint32_t k = (uint32_t)wsc.jmp_src[m];
                    uint32_t tgt = (uint32_t)wsc.jmp_tgt[m];
                    if (k < hdr || k > latch) {
                        if (tgt > hdr && tgt <= latch) { cfg_ok = false; break; }
                    } else if (k < latch) {
                        if (tgt <= k) { cfg_ok = false; break; }
                    }
                }
            } else {
                for (uint32_t k = 0u; k < n; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop != IR_JMP && kop != IR_JCC) continue;
                    uint32_t tgt = (uint32_t)ops[k].imm;
                    if (k < hdr || k > latch) {
                        if (tgt > hdr && tgt <= latch) { cfg_ok = false; break; }
                    } else if (k < latch) {
                        if (tgt <= k) { cfg_ok = false; break; }
                    }
                }
            }
            if (!cfg_ok) continue;

            LoopDesc ld{};
            if (!parse_loop_header_and_step(ops, n, hdr, latch, sm, ld)) continue;

            // Require strict `+1` step and strict `<` (`CC_L` signed or `CC_B` unsigned)!
            if (ld.step_val != 1) continue;
            bool is_signed_lt   = (ld.continue_cc == CC_L) && (ld.iv_width == 8u || ld.iv_signed_load != 0u);
            bool is_unsigned_lt = (ld.continue_cc == CC_B) && (ld.iv_width == 8u || ld.iv_signed_load == 0u);
            if (!is_signed_lt && !is_unsigned_lt) continue;
            // Ensure 32-bit comparison matches 32-bit IV and 64-bit comparison matches 64-bit IV
            if ((ld.iv_width == 4u && !ld.cmp_is_32) || (ld.iv_width == 8u && ld.cmp_is_32)) continue;

            // For `BK_EXPR` (e.g. `j < jj + 16`), require clean local-slot allocation!
            if (ld.bound_kind == BK_EXPR && !can_alloc_frame) continue;

            // Require STRICT single-basic-block body `[body_start .. step_start - 1]` and balanced RSP!
            uint32_t body_len = ld.step_start - ld.body_start;
            uint32_t step_len = latch - ld.step_start;
            if (body_len == 0u || body_len > MAX_RT2_BODY_OPS) continue;
            if (!verify_body_internal_cfg_and_sp(ops, ld.body_start, ld.step_start, false, wsc)) continue;

            // Also ensure no `flags & 1` branch target inside `[step_start .. latch]`
            bool step_clean = true;
            for (uint32_t k = ld.step_start; k <= latch; k++) {
                if (ops[k].flags & 1u) { step_clean = false; break; }
            }
            if (!step_clean) continue;

            // Preserve 1x inner vertical-filter tap reduction loops (`val += src[j][i] * filter[j]`)
            // so `ir_opt_simd` can outer-loop-vectorize `yuv2planeX_8_c` (8-wide AVX2) and CSE
            // `yuv2rgb*_X_c` dual-accumulator vertical filters (11 insns/tap vs 22+ scalar unrolled)!
            if ((compile_flags & CF_NO_VECTORIZE) == 0u) {
                bool has_non_rbp_st = false;
                bool has_ptr_arr_ld = false;
                bool has_s16_ld     = false;
                bool has_imul32     = false;
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    uint8_t kop = ops[k].op;
                    uint8_t sw = 0u; bool sxmm = false;
                    if (is_mem_store_op(kop, sw, sxmm) && ops[k].r1 != RBP && ops[k].r1 != RSP) {
                        has_non_rbp_st = true;
                        break;
                    }
                    if (kop == IR_MOV_RM64 && ops[k].r2 != RBP && ops[k].r2 != RSP) has_ptr_arr_ld = true;
                    else if (kop == IR_MOVSX_RM16 && ops[k].r2 != RBP && ops[k].r2 != RSP) has_s16_ld = true;
                    else if (kop == IR_IMUL_RR32) has_imul32 = true;
                }
                if (!has_non_rbp_st && has_ptr_arr_ld && has_s16_ld && has_imul32) continue;
            }

            // Count IV loads in body so our buffer-size estimate is exact even if every load emits an offset op
            uint32_t n_iv_loads = 0u;
            for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                int32_t d = 0; uint8_t w = 0u, sl = 0u;
                if (is_iv_load_op(ops[k], d, w, sl) && d == ld.iv_disp && w == ld.iv_width) {
                    n_iv_loads++;
                }
            }

            // Choose unroll factor `U`: `4x` for compact bodies (`<= 64` ops), `2x` for medium bodies (`<= 240` ops)
            uint32_t U = (body_len <= MAX_RT4_BODY_OPS) ? 4u : 2u;

            // For `BK_CONST`, check if `bound_const - U` can even be reached without underflowing IV type!
            // If `bound_const < TYPE_MIN + U`, `rem >= U` is mathematically impossible for any valid `i`, so skip!
            uint64_t const_limit_u = 0ULL;
            if (ld.bound_kind == BK_CONST) {
                if (is_signed_lt) {
                    int64_t tmin = (ld.iv_width == 4u) ? -2147483648LL : (-9223372036854775807LL - 1LL);
                    int64_t bc   = (ld.iv_width == 4u) ? (int64_t)(int32_t)ld.bound_const : (int64_t)ld.bound_const;
                    if (bc < tmin + (int64_t)U) continue;
                    const_limit_u = (ld.iv_width == 4u)
                        ? (uint64_t)(int64_t)(int32_t)(bc - (int64_t)U)
                        : (uint64_t)(bc - (int64_t)U);
                } else {
                    uint64_t bc = (ld.iv_width == 4u) ? (uint64_t)(uint32_t)ld.bound_const : ld.bound_const;
                    if (bc < (uint64_t)U) continue;
                    const_limit_u = bc - (uint64_t)U;
                }
            }

            uint32_t est_extra = (U + 1u) * body_len + (U - 1u) * n_iv_loads + step_len + 56u;
            if (n + est_extra > UNROLL_MAX_IR_OPS || n + est_extra >= MAX_OPT_IR_OPS) {
                if (U == 4u) {
                    U = 2u;
                    if (ld.bound_kind == BK_CONST) {
                        if (is_signed_lt) {
                            int64_t tmin = (ld.iv_width == 4u) ? -2147483648LL : (-9223372036854775807LL - 1LL);
                            int64_t bc   = (ld.iv_width == 4u) ? (int64_t)(int32_t)ld.bound_const : (int64_t)ld.bound_const;
                            if (bc < tmin + (int64_t)U) continue;
                            const_limit_u = (ld.iv_width == 4u)
                                ? (uint64_t)(int64_t)(int32_t)(bc - (int64_t)U)
                                : (uint64_t)(bc - (int64_t)U);
                        } else {
                            uint64_t bc = (ld.iv_width == 4u) ? (uint64_t)(uint32_t)ld.bound_const : ld.bound_const;
                            if (bc < (uint64_t)U) continue;
                            const_limit_u = bc - (uint64_t)U;
                        }
                    }
                    est_extra = (U + 1u) * body_len + (U - 1u) * n_iv_loads + step_len + 56u;
                    if (n + est_extra > UNROLL_MAX_IR_OPS || n + est_extra >= MAX_OPT_IR_OPS) continue;
                } else {
                    continue;
                }
            }

            // Verify scratch registers (`RAX`, `RCX`, `EFLAGS`) are 100% dead at `hdr` and `exit_idx`!
            constexpr uint16_t SCR_MASK = (uint16_t)((1u << RAX) | (1u << RCX));
            if ((wsc.live_gp[hdr] & SCR_MASK) != 0u || wsc.live_fl[hdr] != 0u) continue;
            if ((wsc.live_gp[ld.exit_idx] & SCR_MASK) != 0u || wsc.live_fl[ld.exit_idx] != 0u) continue;

            // Detect an associative+commutative integer reduction accumulator slot `[RBP + acc_disp]`
            // to break the serial carry chain across odd/even unrolled copies (2x ILP, bit-exact for ADD/XOR/OR/AND)!
            bool     has_multi_acc = false;
            int32_t  acc0_disp     = 0;
            int32_t  acc1_disp     = 0;
            uint8_t  acc_op        = 0u;
            uint8_t  acc_ld_op     = 0u;
            uint8_t  acc_st_op     = 0u;
            uint32_t acc_ld_k      = UINT32_MAX;
            uint32_t acc_st_k      = UINT32_MAX;
            if (can_alloc_frame && U >= 2u && sm.ht_ovf == 0u) {
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    const IrOp st = ops[k];
                    if ((st.op != IR_MOV_MR64 && st.op != IR_MOV_MR32) || st.r1 != RBP ||
                        (st.flags & 0x30u) != 0u || (int32_t)(int64_t)st.imm >= 0) continue;
                    int32_t cand_d = (int32_t)(int64_t)st.imm;
                    if (cand_d == ld.iv_disp || cand_d == ld.bound_disp) continue;
                    int cs = slot_ht_find(sm, cand_d);
                    if (cs < 0 || (sm.ht_flags[cs] & 1u) != 0u) continue;
                    uint8_t cw = (st.op == IR_MOV_MR64) ? 8u : 4u;
                    if (sm.ht_width[cs] != cw) continue;

                    // Verify `cand_d` has EXACTLY 1 load and 1 store in `[hdr .. latch]`, both in `[body_start .. step_start)`!
                    uint32_t lcnt = 0u, scnt = 0u, lpos = UINT32_MAX;
                    bool bad_acc = false;
                    for (uint32_t q = hdr; q <= latch; q++) {
                        uint8_t mw = 0u; bool mxmm = false;
                        if ((ops[q].flags & 0x30u) != 0u) continue;
                        if (is_mem_load_op(ops[q].op, mw, mxmm) && ops[q].r2 == RBP && (int32_t)(int64_t)ops[q].imm == cand_d) {
                            if (mxmm || q < ld.body_start || q >= ld.step_start) { bad_acc = true; break; }
                            lcnt++; lpos = q;
                        } else if (is_mem_store_op(ops[q].op, mw, mxmm) && ops[q].r1 == RBP && (int32_t)(int64_t)ops[q].imm == cand_d) {
                            if (mxmm || q < ld.body_start || q >= ld.step_start) { bad_acc = true; break; }
                            scnt++;
                        }
                    }
                    if (bad_acc || lcnt != 1u || scnt != 1u || lpos >= k) continue;

                    // Trace backwards from `k` (store) to find associative+commutative binop directly producing `st.r2`!
                    int32_t p = (int32_t)k - 1;
                    uint8_t r_res = st.r2;
                    while (p > (int32_t)lpos && (ops[p].op == IR_NOP ||
                           (cw == 4u && (ops[p].op == IR_MOVSXD_RR || ops[p].op == IR_MOV_RR32) &&
                            ops[p].r1 == r_res && ops[p].r2 == r_res))) {
                        p--;
                    }
                    if (p <= (int32_t)lpos) continue;
                    uint8_t bop = ops[p].op;
                    bool ok_bop = (cw == 8u)
                        ? (bop == IR_ADD_RR64 || bop == IR_XOR_RR64 || bop == IR_OR_RR64 || bop == IR_AND_RR64)
                        : (bop == IR_ADD_RR32 || bop == IR_XOR_RR32 || bop == IR_OR_RR32 || bop == IR_AND_RR32);
                    if (!ok_bop || ops[p].r1 != r_res || ops[p].r1 == ops[p].r2) continue;

                    // Verify `lpos`'s loaded reg flows ONLY into one operand of `ops[p]` (via optional MOV_RR64) and nowhere else!
                    uint8_t r_cur = ops[lpos].r1;
                    bool clean_chain = true;
                    for (uint32_t q = lpos + 1u; q < (uint32_t)p; q++) {
                        uint8_t qop = ops[q].op;
                        if (qop == IR_NOP) continue;
                        if (qop == IR_MOV_RR64 && ops[q].r2 == r_cur && ops[q].r1 < 16u &&
                            ops[q].r1 != RSP && ops[q].r1 != RBP &&
                            (wsc.live_gp[q + 1u] & (1u << r_cur)) == 0u) {
                            r_cur = ops[q].r1;
                            continue;
                        }
                        if ((wsc.op_gu[q] | wsc.op_gd[q]) & (1u << r_cur)) {
                            clean_chain = false; break;
                        }
                    }
                    if (!clean_chain) continue;
                    if (r_cur != ops[p].r1 && r_cur != ops[p].r2) continue;
                    // Verify `r_cur` (if not `r_res`) is dead after `p`, and `r_res` is dead after `k`!
                    if (r_cur != r_res && (wsc.live_gp[p + 1u] & (1u << r_cur)) != 0u) continue;
                    if ((wsc.live_gp[k + 1u] & (1u << r_res)) != 0u) continue;

                    has_multi_acc = true;
                    acc0_disp     = cand_d;
                    acc_op        = bop;
                    acc_ld_op     = ops[lpos].op;
                    acc_st_op     = st.op;
                    acc_ld_k      = lpos;
                    acc_st_k      = k;
                    break;
                }
            }

            // Allocate clean stack slots for `BK_EXPR` bound, precomputed `limit_U = N - U`, and multi-acc `acc1`!
            int32_t  use_bound_disp = ld.bound_disp;
            bool     use_lim_slot   = false;
            int32_t  lim_disp       = 0;
            uint32_t alloc_bytes    = 0u;
            if (ld.bound_kind == BK_EXPR) {
                alloc_bytes += 8u;
                use_bound_disp = -(int32_t)(cur_frame + alloc_bytes);
            }
            if ((ld.bound_kind == BK_SLOT || ld.bound_kind == BK_EXPR) && can_alloc_frame) {
                alloc_bytes += 8u;
                lim_disp     = -(int32_t)(cur_frame + alloc_bytes);
                use_lim_slot = true;
            }
            if (has_multi_acc) {
                alloc_bytes += 8u;
                acc1_disp    = -(int32_t)(cur_frame + alloc_bytes);
            }
            uint32_t new_frame = (alloc_bytes > 0u) ? ((cur_frame + alloc_bytes + 15u) & ~15u) : cur_frame;

            uint8_t exit_cc     = is_signed_lt ? CC_GE : CC_AE;
            uint8_t latch_cc    = is_signed_lt ? CC_LE : CC_BE;
            uint8_t cmp_rr_op   = (ld.iv_width == 4u) ? IR_CMP_RR32 : IR_CMP_RR64;
            uint8_t cmp_ri_op   = (ld.iv_width == 4u) ? IR_CMP_RI32 : IR_CMP_RI64;
            uint8_t store_iv_op = (ld.iv_width == 4u) ? IR_MOV_MR32 : IR_MOV_MR64;

            auto emit_load_bound = [&](uint32_t& pos) {
                if (ld.bound_kind == BK_CONST) {
                    wsc.buf[pos++] = {IR_MOV_RI64, RAX, 0u, 0u, 0u, ld.bound_const};
                } else {
                    wsc.buf[pos++] = make_iv_load_ext64(RAX, use_bound_disp, ld.iv_width, ld.iv_signed_load);
                }
            };

            auto is_slot_loop_invariant = [&](int32_t slot_disp) -> bool {
                int s = slot_ht_find(sm, slot_disp);
                if (s < 0 || (sm.ht_flags[s] & 1u) != 0u) return false;
                for (uint32_t q = hdr; q <= latch; q++) {
                    uint8_t sw = 0u; bool sxmm = false;
                    if (is_mem_store_op(ops[q].op, sw, sxmm) && (ops[q].flags & 0x30u) == 0u &&
                        ops[q].r1 == RBP && (int32_t)(int64_t)ops[q].imm == slot_disp) {
                        return false;
                    }
                }
                return true;
            };

            auto get_scale_factor = [](const IrOp& o, uint8_t r_idx, int64_t& out_scale) -> bool {
                if (o.op == IR_SHL_I64 && o.r1 == r_idx && o.r2 >= 1u && o.r2 <= 3u) {
                    out_scale = 1LL << o.r2;
                    return true;
                }
                if (o.op == IR_IMUL_RRI64 && o.r1 == r_idx && o.r2 == r_idx) {
                    int64_t im = (int64_t)o.imm;
                    if (im == 1LL || im == 2LL || im == 4LL || im == 8LL) {
                        out_scale = im;
                        return true;
                    }
                }
                return false;
            };

            auto is_pure_base_op = [](const IrOp& o, uint8_t r_idx, uint8_t& out_base) -> bool {
                if ((o.flags & 0x30u) != 0u) return false;
                uint8_t op = o.op;
                if (op != IR_MOV_RM64 && op != IR_MOV_RR64 && op != IR_POP && op != IR_LEA) return false;
                if (o.r1 >= 16u || o.r1 == RSP || o.r1 == RBP || o.r1 == r_idx) return false;
                if ((op == IR_MOV_RM64 || op == IR_MOV_RR64 || op == IR_LEA) && (o.r2 == r_idx || o.r2 == 255u)) return false;
                out_base = o.r1;
                return true;
            };

            auto try_match_add_addr = [&](uint32_t pos, uint8_t r_idx, uint32_t& out_add_k, uint8_t& out_raddr) -> bool {
                if (pos >= ld.step_start) return false;
                if (ops[pos].op == IR_ADD_RR64) {
                    uint8_t a1 = ops[pos].r1, a2 = ops[pos].r2;
                    if ((a1 == r_idx || a2 == r_idx) && a1 != a2 && a1 < 16u && a2 < 16u && a1 != RSP && a1 != RBP &&
                        wsc.live_fl[pos + 1u] == 0u &&
                        (a1 == r_idx || (wsc.live_gp[pos + 1u] & (1u << r_idx)) == 0u))
                    {
                        out_add_k = pos;
                        out_raddr = a1;
                        return true;
                    }
                }
                uint8_t rbase = 255u;
                if (pos + 1u < ld.step_start && is_pure_base_op(ops[pos], r_idx, rbase) &&
                    ops[pos + 1u].op == IR_ADD_RR64)
                {
                    uint8_t a1 = ops[pos + 1u].r1, a2 = ops[pos + 1u].r2;
                    if (((a1 == r_idx && a2 == rbase) || (a1 == rbase && a2 == r_idx)) &&
                        a1 != RSP && a1 != RBP &&
                        wsc.live_fl[pos + 2u] == 0u &&
                        (a1 == r_idx || (wsc.live_gp[pos + 2u] & (1u << r_idx)) == 0u))
                    {
                        out_add_k = pos + 1u;
                        out_raddr = a1;
                        return true;
                    }
                }
                return false;
            };

            auto try_match_lea_sib = [&](uint32_t pos, uint8_t r_idx, uint32_t& out_lea_k, int64_t& out_scale) -> bool {
                if (pos >= ld.step_start) return false;
                auto check_sib = [&](uint32_t q) -> bool {
                    const IrOp& lo = ops[q];
                    if (lo.op != IR_LEA_SIB) return false;
                    uint8_t idx_r = (uint8_t)(lo.aux & 0xFFu);
                    uint8_t sc    = (uint8_t)((lo.aux >> 8) & 0xFFu);
                    if (idx_r != r_idx || lo.r2 == r_idx || sc > 3u) return false;
                    if (lo.r1 >= 16u || lo.r1 == RSP || lo.r1 == RBP) return false;
                    if (lo.r1 != r_idx && (wsc.live_gp[q + 1u] & (1u << r_idx)) != 0u) return false;
                    out_lea_k = q;
                    out_scale = 1LL << sc;
                    return true;
                };
                if (check_sib(pos)) return true;
                uint8_t rbase = 255u;
                if (pos + 1u < ld.step_start && is_pure_base_op(ops[pos], r_idx, rbase) && check_sib(pos + 1u)) {
                    return true;
                }
                return false;
            };

            auto emit_lea_sib_offset_fold = [&](uint32_t& pos, uint32_t start_k, uint32_t lea_k, int64_t byte_off, uint32_t& io_k) -> bool {
                int64_t nd = (int64_t)(int32_t)(int64_t)ops[lea_k].imm + byte_off;
                if (nd < -2147483648LL || nd > 2147483647LL) return false;
                for (uint32_t q = start_k; q < lea_k; q++) {
                    IrOp co = ops[q];
                    co.flags &= 0x30u;
                    wsc.buf[pos++] = co;
                }
                IrOp lo = ops[lea_k];
                lo.flags &= 0x30u;
                lo.imm = (uint64_t)(int64_t)(int32_t)nd;
                wsc.buf[pos++] = lo;
                io_k = lea_k;
                return true;
            };

            // Emit folded `+(u * scale)` right after `ops[add_k]`, directly into adjacent dead-addr load/store if possible!
            auto emit_addr_offset_fold = [&](uint32_t& pos, uint32_t add_k, uint8_t r_addr, int64_t byte_off, uint32_t& io_k) {
                if (add_k + 1u < ld.step_start && (ops[add_k + 1u].flags & 0x30u) == 0u) {
                    const IrOp mo = ops[add_k + 1u];
                    uint8_t mw = 0u; bool mxmm = false;
                    bool is_ld = is_mem_load_op(mo.op, mw, mxmm);
                    bool is_st = is_mem_store_op(mo.op, mw, mxmm);
                    bool can_fold_mem = false;
                    if (is_ld && mo.r2 == r_addr) {
                        if ((!mxmm && mo.r1 == r_addr) || (wsc.live_gp[add_k + 2u] & (1u << r_addr)) == 0u) {
                            can_fold_mem = true;
                        }
                    } else if (is_st && mo.r1 == r_addr && (mxmm || mo.r2 != r_addr)) {
                        if ((wsc.live_gp[add_k + 2u] & (1u << r_addr)) == 0u) {
                            can_fold_mem = true;
                        }
                    }
                    if (can_fold_mem) {
                        int64_t nd = (int64_t)(int32_t)(int64_t)mo.imm + byte_off;
                        if (nd >= -2147483648LL && nd <= 2147483647LL) {
                            IrOp m2 = mo;
                            m2.flags &= 0x30u;
                            m2.imm = (uint64_t)(int64_t)(int32_t)nd;
                            wsc.buf[pos++] = m2;
                            io_k = add_k + 1u;
                            return;
                        }
                    }
                }
                // Otherwise emit `ADD_RI64 r_addr, byte_off` (`ir_opt_loop_tco` step 3D folds it directly into `IR_LEA_SIB` disp32!)
                wsc.buf[pos++] = {IR_ADD_RI64, r_addr, 0u, 0u, 0u, (uint64_t)byte_off};
                io_k = add_k;
            };

            // ================================================================
            // Splice overflow-proof `U`-way unrolled main loop + exact `1x` epilogue!
            // ================================================================
            uint32_t out_p = 0u;
            if (use_fast) {
                out_p = hdr;
            } else {
                for (uint32_t i = 0u; i < hdr; i++) {
                    wsc.idx_map[i] = (uint16_t)out_p;
                    wsc.buf[out_p++] = ops[i];
                }
                if (alloc_bytes > 0u) {
                    wsc.buf[2].imm = (uint64_t)new_frame;
                }
            }

            uint32_t precheck_entry = out_p;
            if (!use_fast) {
                for (uint32_t i = hdr; i <= latch; i++) {
                    wsc.idx_map[i] = (uint16_t)precheck_entry;
                }
            }

            // 1. If `BK_EXPR`, evaluate invariant bound expression ONCE into `[RBP + use_bound_disp]`
            if (ld.bound_kind == BK_EXPR) {
                for (uint32_t k = ld.bexpr_s; k <= ld.bexpr_e; k++) {
                    IrOp ho = ops[k];
                    ho.flags &= 0x30u;
                    wsc.buf[out_p++] = ho;
                }
                wsc.buf[out_p++] = {store_iv_op, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)use_bound_disp};
            }

            // 2. Exact 0-trip guard: `if (!(i < N)) goto new_exit_idx;`
            wsc.buf[out_p++] = make_iv_load_ext64(RCX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
            emit_load_bound(out_p);
            wsc.buf[out_p++] = {cmp_rr_op, RCX, RAX, 0u, 0u, 0ULL};
            uint32_t pre_exit_jcc = out_p;
            wsc.buf[out_p++] = {IR_JCC, exit_cc, 0u, 0u, 0u, 0ULL}; // patched -> new_exit_idx

            // 3. Overflow-proof exact unsigned remaining trip count:
            //    Since `i < N` is proven above, `(uint64_t)ext64(N) - (uint64_t)ext64(i)` is EXACT `rem >= 1`!
            wsc.buf[out_p++] = {IR_SUB_RR64, RAX, RCX, 0u, 0u, 0ULL};
            wsc.buf[out_p++] = {IR_CMP_RI64, RAX, 0u, 0u, 0u, (uint64_t)U};
            uint32_t pre_rem_jcc = out_p;
            wsc.buf[out_p++] = {IR_JCC, CC_B, 0u, 0u, 0u, 0ULL}; // patched -> rem_hdr

            // 3b. Now `rem >= U` is mathematically PROVEN!
            //     Therefore `limit_U = N - U` CANNOT underflow `i`'s signed/unsigned type!
            //     Precompute `limit_U = N - U` ONCE before `loopU_hdr` into `[RBP + lim_disp]`!
            if (use_lim_slot) {
                emit_load_bound(out_p);
                wsc.buf[out_p++] = {(uint8_t)((ld.iv_width == 4u) ? IR_SUB_RI32 : IR_SUB_RI64),
                                    RAX, 0u, 0u, 0u, (uint64_t)U};
                if (ld.iv_width == 4u && ld.iv_signed_load) {
                    wsc.buf[out_p++] = {IR_MOVSXD_RR, RAX, RAX, 0u, 0u, 0ULL};
                }
                wsc.buf[out_p++] = {store_iv_op, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)lim_disp};
            }
            if (has_multi_acc) {
                uint64_t id_val = (acc_op == IR_AND_RR64 || acc_op == IR_AND_RR32) ? ~0ULL : 0ULL;
                wsc.buf[out_p++] = {IR_MOV_RI64, RAX, 0u, 0u, 0u, id_val};
                wsc.buf[out_p++] = {acc_st_op, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)acc1_disp};
            }

            // 4. `U`-way unrolled main loop with ONE `i += U` step and offset-folded `i + u` memory accesses!
            uint32_t loopU_hdr = out_p;
            for (uint32_t u = 0u; u < U; u++) {
                const bool use_acc1 = has_multi_acc && ((u & 1u) != 0u);
                if (u == 0u) {
                    for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                        IrOp co = ops[k];
                        co.flags &= 0x30u;
                        wsc.buf[out_p++] = co;
                    }
                    continue;
                }
                for (uint32_t k = ld.body_start; k < ld.step_start; k++) {
                    if (use_acc1 && (k == acc_ld_k || k == acc_st_k)) {
                        IrOp co = ops[k];
                        co.flags &= 0x30u;
                        co.imm = (uint64_t)(int64_t)acc1_disp;
                        wsc.buf[out_p++] = co;
                        continue;
                    }
                    int32_t id = 0; uint8_t iw = 0u, isl = 0u;
                    if (!is_iv_load_op(ops[k], id, iw, isl) || id != ld.iv_disp || iw != ld.iv_width) {
                        IrOp co = ops[k];
                        co.flags &= 0x30u;
                        wsc.buf[out_p++] = co;
                        continue;
                    }
                    uint8_t r_iv = ops[k].r1;

                    // Pattern P1: Direct scaled pointer `[base + i*scale + 0]` (either `IR_LEA_SIB` or `SHL + ADD`)!
                    {
                        uint32_t lea_k = 0u; int64_t sib_scale = 1LL;
                        if (try_match_lea_sib(k + 1u, r_iv, lea_k, sib_scale) &&
                            emit_lea_sib_offset_fold(out_p, k, lea_k, (int64_t)u * sib_scale, k)) {
                            continue;
                        }
                        uint32_t p = k + 1u;
                        int64_t scale = 1LL;
                        if (p < ld.step_start && get_scale_factor(ops[p], r_iv, scale)) {
                            p++;
                        }
                        uint32_t add_k = 0u; uint8_t r_addr = 255u;
                        if (try_match_add_addr(p, r_iv, add_k, r_addr)) {
                            for (uint32_t q = k; q <= add_k; q++) {
                                IrOp co = ops[q];
                                co.flags &= 0x30u;
                                wsc.buf[out_p++] = co;
                            }
                            emit_addr_offset_fold(out_p, add_k, r_addr, (int64_t)u * scale, k);
                            continue;
                        }
                    }

                    // Pattern P2: Signed 32-bit `row + i` scaled pointer (`no_wrapv` & loop-invariant `row`!)
                    // Since `u = 0` already executed `row + i` without UB and `u` executes `row + (i + u)`,
                    // `(int64_t)(int32_t)(row + (i + u)) == (int64_t)(int32_t)(row + i) + u` is 100% exact!
                    if (no_wrapv && is_signed_lt && ld.iv_width == 4u && ld.iv_signed_load &&
                        k >= ld.body_start + 1u && k + 3u < ld.step_start &&
                        ops[k + 1u].op == IR_ADD_RR32 && ops[k + 1u].r1 == r_iv &&
                        ops[k + 2u].op == IR_MOVSXD_RR && ops[k + 2u].r1 == r_iv && ops[k + 2u].r2 == r_iv)
                    {
                        uint8_t r_row = ops[k + 1u].r2;
                        bool row_inv = false;
                        if (r_row != r_iv && r_row < 16u) {
                            if (k >= ld.body_start + 2u &&
                                ops[k - 1u].op == IR_MOV_RR64 && ops[k - 1u].r1 == r_row &&
                                ops[k - 2u].op == IR_MOVSXD_RM && ops[k - 2u].r1 == ops[k - 1u].r2 &&
                                ops[k - 2u].r2 == RBP && (ops[k - 2u].flags & 0x30u) == 0u &&
                                is_slot_loop_invariant((int32_t)(int64_t)ops[k - 2u].imm)) {
                                row_inv = true;
                            } else if (ops[k - 1u].op == IR_MOVSXD_RM && ops[k - 1u].r1 == r_row &&
                                       ops[k - 1u].r2 == RBP && (ops[k - 1u].flags & 0x30u) == 0u &&
                                       is_slot_loop_invariant((int32_t)(int64_t)ops[k - 1u].imm)) {
                                row_inv = true;
                            }
                        }
                        if (row_inv) {
                            uint32_t lea_k = 0u; int64_t sib_scale = 1LL;
                            if (try_match_lea_sib(k + 3u, r_iv, lea_k, sib_scale) &&
                                emit_lea_sib_offset_fold(out_p, k, lea_k, (int64_t)u * sib_scale, k)) {
                                continue;
                            }
                            uint32_t p = k + 3u;
                            int64_t scale = 1LL;
                            if (p < ld.step_start && get_scale_factor(ops[p], r_iv, scale)) {
                                p++;
                            }
                            uint32_t add_k = 0u; uint8_t r_addr = 255u;
                            if (try_match_add_addr(p, r_iv, add_k, r_addr)) {
                                for (uint32_t q = k; q <= add_k; q++) {
                                    IrOp co = ops[q];
                                    co.flags &= 0x30u;
                                    wsc.buf[out_p++] = co;
                                }
                                emit_addr_offset_fold(out_p, add_k, r_addr, (int64_t)u * scale, k);
                                continue;
                            }
                        }
                    }

                    // Pattern P0: General IV use (with adjacent `ADD_RI`/`SUB_RI` merge, e.g. `(c - 1) + 1 -> c`!)
                    {
                        IrOp co = ops[k];
                        co.flags &= 0x30u;
                        wsc.buf[out_p++] = co;

                        bool merged_imm = false;
                        if (k + 1u < ld.step_start && ops[k + 1u].r1 == r_iv && wsc.live_fl[k + 2u] == 0u) {
                            uint8_t nop = ops[k + 1u].op;
                            bool is_add32 = (nop == IR_ADD_RI32 || nop == IR_SUB_RI32) && (ld.iv_width == 4u);
                            bool is_add64 = (nop == IR_ADD_RI64 || nop == IR_SUB_RI64) &&
                                            (ld.iv_width == 8u || ld.iv_signed_load != 0u);
                            if (is_add32 || is_add64) {
                                int64_t c0 = (nop == IR_ADD_RI32 || nop == IR_ADD_RI64)
                                    ? (int64_t)(int32_t)(int64_t)ops[k + 1u].imm
                                    : -(int64_t)(int32_t)(int64_t)ops[k + 1u].imm;
                                int64_t comb = c0 + (int64_t)u;
                                if (comb >= -2147483647LL && comb <= 2147483647LL) {
                                    if (comb > 0LL) {
                                        wsc.buf[out_p++] = {(uint8_t)(is_add32 ? IR_ADD_RI32 : IR_ADD_RI64),
                                                            r_iv, 0u, 0u, 0u, (uint64_t)comb};
                                    } else if (comb < 0LL) {
                                        wsc.buf[out_p++] = {(uint8_t)(is_add32 ? IR_SUB_RI32 : IR_SUB_RI64),
                                                            r_iv, 0u, 0u, 0u, (uint64_t)(-comb)};
                                    }
                                    k = k + 1u;
                                    merged_imm = true;
                                }
                            }
                        }
                        if (!merged_imm) {
                            if (wsc.live_fl[k + 1u] == 0u) {
                                // Since `rem >= U`, `i + u` cannot overflow `int32`/`uint32`/`int64`/`uint64`!
                                uint8_t aop = (ld.iv_width == 4u && !ld.iv_signed_load) ? IR_ADD_RI32 : IR_ADD_RI64;
                                wsc.buf[out_p++] = {aop, r_iv, 0u, 0u, 0u, (uint64_t)u};
                            } else {
                                // EFLAGS live: `IR_LEA r_iv, r_iv, u` preserves EFLAGS and exact upper 32 bits!
                                wsc.buf[out_p++] = {IR_LEA, r_iv, r_iv, 0u, 0u, (uint64_t)u};
                            }
                        }
                    }
                }
            }

            // Single `i += U` step at the end of `loopU_hdr` (fused by `ir_opt_regalloc` into ONE `ADD_RI32/64 r_iv, U`!)
            wsc.buf[out_p++] = make_iv_load_ext64(RAX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
            wsc.buf[out_p++] = {(uint8_t)((ld.iv_width == 4u) ? IR_ADD_RI32 : IR_ADD_RI64),
                                RAX, 0u, 0u, 0u, (uint64_t)U};
            if (ld.iv_width == 4u && ld.iv_signed_load) {
                wsc.buf[out_p++] = {IR_MOVSXD_RR, RAX, RAX, 0u, 0u, 0ULL};
            }
            wsc.buf[out_p++] = {store_iv_op, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)ld.iv_disp};

            // Compact overflow-proof latch test: `if (i <= limit_U) goto loopU_hdr;`!
            if (ld.bound_kind == BK_CONST) {
                bool imm_fits32 = (ld.iv_width == 4u) ||
                                  ((int64_t)const_limit_u >= -2147483648LL && (int64_t)const_limit_u <= 2147483647LL);
                wsc.buf[out_p++] = make_iv_load_ext64(RAX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
                if (imm_fits32) {
                    wsc.buf[out_p++] = {cmp_ri_op, RAX, 0u, 0u, 0u, const_limit_u};
                } else {
                    wsc.buf[out_p++] = {IR_MOV_RI64, RCX, 0u, 0u, 0u, const_limit_u};
                    wsc.buf[out_p++] = {cmp_rr_op, RAX, RCX, 0u, 0u, 0ULL};
                }
                wsc.buf[out_p++] = {IR_JCC, latch_cc, 0u, 0u, 0u, (uint64_t)loopU_hdr};
            } else if (use_lim_slot) {
                wsc.buf[out_p++] = make_iv_load_ext64(RCX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
                wsc.buf[out_p++] = make_iv_load_ext64(RAX, lim_disp, ld.iv_width, ld.iv_signed_load);
                wsc.buf[out_p++] = {cmp_rr_op, RCX, RAX, 0u, 0u, 0ULL};
                wsc.buf[out_p++] = {IR_JCC, latch_cc, 0u, 0u, 0u, (uint64_t)loopU_hdr};
            } else {
                // Fallback when prologue can't allocate `lim_disp`
                wsc.buf[out_p++] = make_iv_load_ext64(RCX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
                emit_load_bound(out_p);
                wsc.buf[out_p++] = {IR_SUB_RR64, RAX, RCX, 0u, 0u, 0ULL};
                wsc.buf[out_p++] = {IR_CMP_RI64, RAX, 0u, 0u, 0u, (uint64_t)U};
                wsc.buf[out_p++] = {IR_JCC, CC_AE, 0u, 0u, 0u, (uint64_t)loopU_hdr};
            }

            // Merge secondary integer accumulator `acc1` into `acc0` ONLY on fall-through from `loopU_hdr`!
            if (has_multi_acc) {
                wsc.buf[out_p++] = {acc_ld_op, RAX, RBP, 0u, 0u, (uint64_t)(int64_t)acc0_disp};
                wsc.buf[out_p++] = {acc_ld_op, RCX, RBP, 0u, 0u, (uint64_t)(int64_t)acc1_disp};
                wsc.buf[out_p++] = {acc_op,    RAX, RCX, 0u, 0u, 0ULL};
                wsc.buf[out_p++] = {acc_st_op, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)acc0_disp};
            }

            // 5. Exact 1x remainder epilogue loop (entered with `i <= N`, immediately exits if `i == N`!)
            uint32_t rem_hdr = out_p;
            wsc.buf[out_p++] = make_iv_load_ext64(RCX, ld.iv_disp, ld.iv_width, ld.iv_signed_load);
            emit_load_bound(out_p);
            wsc.buf[out_p++] = {cmp_rr_op, RCX, RAX, 0u, 0u, 0ULL};
            uint32_t rem_exit_jcc = out_p;
            wsc.buf[out_p++] = {IR_JCC, exit_cc, 0u, 0u, 0u, 0ULL}; // patched -> new_exit_idx
            for (uint32_t k = ld.body_start; k < latch; k++) {
                IrOp co = ops[k];
                co.flags &= 0x30u;
                wsc.buf[out_p++] = co;
            }
            wsc.buf[out_p++] = {IR_JMP, 0u, 0u, 0u, 0u, (uint64_t)rem_hdr};

            // 6. Tail `[latch + 1 .. n - 1]`
            uint32_t new_exit_idx = out_p;
            // Patch our newly emitted jump targets
            wsc.buf[pre_exit_jcc].imm = (uint64_t)new_exit_idx;
            wsc.buf[pre_rem_jcc].imm  = (uint64_t)rem_hdr;
            wsc.buf[rem_exit_jcc].imm = (uint64_t)new_exit_idx;

            if (use_fast) {
                uint32_t total_len = new_exit_idx + (n - (latch + 1u));
                for (uint32_t s = 0u; s < sm.n_skip_hdrs; s++) {
                    uint32_t old_h = sm.skip_hdrs[s];
                    uint32_t nh = (old_h < hdr) ? old_h
                                : (old_h <= latch) ? precheck_entry
                                : (old_h <= n) ? (new_exit_idx + (old_h - (latch + 1u)))
                                : total_len;
                    sm.skip_hdrs[s] = nh;
                }
                if (sm.n_skip_hdrs + 2u <= MAX_SKIP_HDRS) {
                    sm.skip_hdrs[sm.n_skip_hdrs++] = loopU_hdr;
                    sm.skip_hdrs[sm.n_skip_hdrs++] = rem_hdr;
                }
                if (is_signed_lt && ld.iv_width == 4u && sm.n_unrolled_s32_iv < 8u) {
                    sm.unrolled_s32_iv[sm.n_unrolled_s32_iv++] = ld.iv_disp;
                }
                uint32_t alloc_off = atomicAdd(d_ir_bump, total_len);
                if (alloc_off + total_len <= ir_arena_cap) {
                    new_off = alloc_off;
                    new_len = total_len;
                    sp_hdr = hdr;
                    sp_latch = latch;
                    sp_new_exit = new_exit_idx;
                    sp_new_frame = (alloc_bytes > 0u) ? new_frame : 0u;
                    did_unroll = 1u;
                }
                break;
            }

            for (uint32_t i = latch + 1u; i < n; i++) {
                wsc.idx_map[i] = (uint16_t)out_p;
                wsc.buf[out_p++] = ops[i];
            }
            wsc.idx_map[n] = (uint16_t)out_p;

            // Remap all original external branches (including external jumps to `hdr` -> `precheck_entry`!)
            for (uint32_t orig_i = 0u; orig_i < n; orig_i++) {
                if (orig_i >= hdr && orig_i <= latch) continue;
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k  = (uint32_t)wsc.idx_map[orig_i];
                    uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                    uint32_t nt = (orig_t <= n) ? (uint32_t)wsc.idx_map[orig_t] : out_p;
                    if (nt >= out_p) nt = out_p - 1u;
                    wsc.buf[out_k].imm = (uint64_t)nt;
                }
            }

            // Remap previously recorded `skip_hdrs` and add `loopU_hdr` & `rem_hdr`
            for (uint32_t s = 0u; s < sm.n_skip_hdrs; s++) {
                uint32_t old_h = sm.skip_hdrs[s];
                sm.skip_hdrs[s] = (old_h <= n) ? (uint32_t)wsc.idx_map[old_h] : out_p;
            }
            if (sm.n_skip_hdrs + 2u <= MAX_SKIP_HDRS) {
                sm.skip_hdrs[sm.n_skip_hdrs++] = loopU_hdr;
                sm.skip_hdrs[sm.n_skip_hdrs++] = rem_hdr;
            }
            if (is_signed_lt && ld.iv_width == 4u && sm.n_unrolled_s32_iv < 8u) {
                sm.unrolled_s32_iv[sm.n_unrolled_s32_iv++] = ld.iv_disp;
            }

            // Allocate expanded slice in `d_ir_arena`
            uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
            if (alloc_off + out_p <= ir_arena_cap) {
                new_off = alloc_off;
                new_len = out_p;
                did_unroll = 1u;
            }
            break;
        }
    }

    did_unroll = __shfl_sync(0xFFFFFFFFu, did_unroll, 0);
    if (did_unroll != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        if (use_fast) {
            sp_hdr       = __shfl_sync(0xFFFFFFFFu, sp_hdr, 0);
            sp_latch     = __shfl_sync(0xFFFFFFFFu, sp_latch, 0);
            sp_new_exit  = __shfl_sync(0xFFFFFFFFu, sp_new_exit, 0);
            sp_new_frame = __shfl_sync(0xFFFFFFFFu, sp_new_frame, 0);
            auto remap_t = [&](uint32_t ot) -> uint32_t {
                uint32_t nt;
                if (ot < sp_hdr) nt = ot;
                else if (ot <= sp_latch) nt = sp_hdr;
                else if (ot <= n) nt = sp_new_exit + (ot - (sp_latch + 1u));
                else nt = new_len;
                if (nt >= new_len) nt = new_len - 1u;
                return nt;
            };
            for (uint32_t i = lane; i < sp_hdr; i += 32u) {
                IrOp o = ops[i];
                if (i == 2u && sp_new_frame > 0u) o.imm = (uint64_t)sp_new_frame;
                if (o.op == IR_JMP || o.op == IR_JCC) o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                dst[i] = o;
            }
            for (uint32_t i = sp_hdr + lane; i < sp_new_exit; i += 32u) dst[i] = wsc.buf[i];
            uint32_t tail_len = n - (sp_latch + 1u);
            for (uint32_t k = lane; k < tail_len; k += 32u) {
                IrOp o = ops[sp_latch + 1u + k];
                if (o.op == IR_JMP || o.op == IR_JCC) o.imm = (uint64_t)remap_t((uint32_t)o.imm);
                dst[sp_new_exit + k] = o;
            }
        } else {
            for (uint32_t k = lane; k < new_len; k += 32u) {
                dst[k] = wsc.buf[k];
            }
        }
        __syncwarp();
        if (d_ir_loc) {
            if (use_fast) {
                for (uint32_t i = lane; i <= n; i += 32u) {
                    uint32_t m = (i < sp_hdr) ? i
                               : (i <= sp_latch) ? sp_hdr
                               : (sp_new_exit + (i - (sp_latch + 1u)));
                    wsc.idx_map[i] = (uint16_t)m;
                }
                __syncwarp();
            }
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wsc.buf), n, new_len, wsc.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) {
            fm.ir_off = new_off;
            fm.ir_len = new_len;
        }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        return true;
    }
    return false;
}

// ============================================================
// PART 3: Post-Unroll Non-Negative 4-byte Loop IV `MOVSXD_RM -> MOV_RM32` Widening (O(N) single-pass!)
// ============================================================
__device__ __noinline__ bool run_nonneg_iv_widening_unroll(
    IrOp* ops, uint32_t n, uint32_t lane, UnrollWarpSmem& sm, UnrollWorkerScratch& wsc,
    bool& io_slots_valid, bool use_fast = true)
{
    uint32_t my_sx = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        if (ops[i].op == IR_MOVSXD_RM && ops[i].r2 == RBP && (ops[i].flags & 0x30u) == 0u &&
            (int32_t)(int64_t)ops[i].imm < 0) {
            my_sx = 1u; break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_sx != 0u)) return false;

    if (!io_slots_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        io_slots_valid = true;
    }
    if (sm.ht_ovf != 0u) return false;
    collect_jumps_warp(ops, n, lane, wsc);

    uint32_t changed = 0u;
    if (lane == 0u && wsc.jmp_ovf == 0u) {
        // `slot_nonneg[s]` bits: bit0=const_nonneg_init, bit1=disqualified, bit2=copy_init, bit7=proven_nonneg
        for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            uint8_t bad = ((sm.ht_flags[s] & 1u) != 0u || sm.ht_width[s] != 4u ||
                           sm.ht_stores[s] == 0u || sm.ht_loads[s] == 0u) ? 2u : 0u;
            wsc.slot_nonneg[s]   = bad;
            wsc.slot_copy_src[s] = 0xFFFFu;
        }

        UnrollSimpleIvLoop* loops = wsc.iv_loops;
        uint32_t n_loops = 0u;

        for (uint32_t m = 0u; m < wsc.n_jmps && n_loops < 32u; m++) {
            uint32_t latch = (uint32_t)wsc.jmp_src[m];
            uint32_t hdr   = (uint32_t)wsc.jmp_tgt[m];
            if (hdr < 3u || hdr >= latch || latch + 1u >= n) continue;

            if (ops[latch].op == IR_JCC) {
                bool is_u_hdr = false;
                for (uint32_t u = 0u; u < sm.n_skip_hdrs; u++) {
                    if (sm.skip_hdrs[u] == hdr) { is_u_hdr = true; break; }
                }
                if (is_u_hdr) {
                    int32_t p = (int32_t)latch - 1;
                    int32_t iv_d = 0;
                    for (int back = 0; back < 8 && p >= (int32_t)hdr; back++, p--) {
                        if (ops[p].op == IR_MOV_MR32 && ops[p].r1 == RBP && (ops[p].flags & 0x30u) == 0u &&
                            (int32_t)(int64_t)ops[p].imm < 0) {
                            iv_d = (int32_t)(int64_t)ops[p].imm;
                            break;
                        }
                    }
                    bool tracked = false;
                    for (uint32_t u = 0u; u < sm.n_unrolled_s32_iv; u++) {
                        if (sm.unrolled_s32_iv[u] == iv_d) { tracked = true; break; }
                    }
                    if (tracked) {
                        loops[n_loops++] = {hdr, hdr, latch, iv_d, 0u, 0, 0u, 1u, 0u};
                    }
                }
                continue;
            }
            if (ops[latch].op != IR_JMP) continue;

            bool se = true;
            for (uint32_t j = 0u; j < wsc.n_jmps; j++) {
                uint32_t js = (uint32_t)wsc.jmp_src[j];
                uint32_t jt = (uint32_t)wsc.jmp_tgt[j];
                if ((js < hdr || js > latch) && (jt > hdr && jt <= latch)) { se = false; break; }
            }
            if (!se) continue;

            const IrOp h0 = ops[hdr];
            if ((h0.op != IR_MOVSXD_RM && h0.op != IR_MOV_RM32) || h0.r2 != RBP ||
                (h0.flags & 0x30u) != 0u || (int32_t)(int64_t)h0.imm >= 0) continue;
            int32_t iv_d = (int32_t)(int64_t)h0.imm;
            uint8_t r_iv = h0.r1;
            int iv_s = slot_ht_find(sm, iv_d);
            if (iv_s < 0 || (wsc.slot_nonneg[iv_s] & 2u) != 0u) continue;

            uint32_t p = hdr + 1u;
            while (p < latch && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
            if (p >= latch || (ops[p].flags & 1u)) continue;

            uint8_t has_cb = 0u, is_le = 0u;
            int32_t cb_val = 0;
            uint32_t jcc_p = 0u;
            uint8_t cont_cc = 0u;
            bool guard_ok = false;

            if (ops[p].op == IR_CMP_RI32 && ops[p].r1 == r_iv) {
                has_cb = 1u;
                cb_val = (int32_t)(int64_t)ops[p].imm;
                if (match_jcc_tail(ops, n, p + 1u, latch + 1u, jcc_p, cont_cc)) {
                    if (cont_cc == CC_L)       { is_le = 0u; guard_ok = true; }
                    else if (cont_cc == CC_LE) { is_le = 1u; guard_ok = true; }
                }
            } else {
                uint32_t q = p;
                uint8_t cmp_lhs = r_iv;
                if (ops[q].op == IR_MOV_RR64 && ops[q].r2 == r_iv && ops[q].r1 < 16u && ops[q].r1 != RAX) {
                    cmp_lhs = ops[q].r1; q++;
                    while (q < latch && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
                }
                if (q + 2u < latch && !(ops[q].flags & 1u) &&
                    (((ops[q].op == IR_MOVSXD_RM || ops[q].op == IR_MOV_RM32 || ops[q].op == IR_MOV_RM64) && ops[q].r2 == RBP) ||
                     ops[q].op == IR_MOV_RI64 || ops[q].op == IR_MOV_RI32) &&
                    ops[q].r1 == RAX)
                {
                    if (ops[q].op == IR_MOV_RI64 || ops[q].op == IR_MOV_RI32) {
                        has_cb = 1u; cb_val = (int32_t)(int64_t)ops[q].imm;
                    }
                    uint32_t cp = q + 1u;
                    while (cp < latch && ops[cp].op == IR_NOP && !(ops[cp].flags & 1u)) cp++;
                    if (cp < latch && !(ops[cp].flags & 1u) &&
                        ops[cp].op == IR_MOV_RR64 && ops[cp].r2 == cmp_lhs && ops[cp].r1 == RCX) {
                        cmp_lhs = RCX; cp++;
                        while (cp < latch && ops[cp].op == IR_NOP && !(ops[cp].flags & 1u)) cp++;
                    }
                    if (cp + 1u < latch && !(ops[cp].flags & 1u) &&
                        ops[cp].op == IR_CMP_RR32 && ops[cp].r1 == cmp_lhs && ops[cp].r2 == RAX)
                    {
                        if (match_jcc_tail(ops, n, cp + 1u, latch + 1u, jcc_p, cont_cc) && cont_cc == CC_L) {
                            guard_ok = true;
                        }
                    }
                }
            }
            if (!guard_ok || jcc_p + 1u >= latch) continue;
            loops[n_loops++] = {hdr, jcc_p + 1u, latch, iv_d, has_cb, cb_val, is_le, 0u, 0u};
        }

        // Single O(N) pass over all `IR_MOV_MR32 [RBP - d]` stores (warp-ballot filtered when use_fast!)
        if (!use_fast) {
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp o = ops[i];
            if (o.op != IR_MOV_MR32 || o.r1 != RBP || (o.flags & 0x30u) != 0u) continue;
            int32_t d = (int32_t)(int64_t)o.imm;
            if (d >= 0) continue;
            int s = slot_ht_find(sm, d);
            if (s < 0 || (wsc.slot_nonneg[s] & 2u) != 0u) continue;

            for (uint32_t l = 0u; l < n_loops; l++) {
                if (loops[l].iv_disp == d && i >= loops[l].hdr && i <= loops[l].latch) {
                    loops[l].store_cnt++;
                }
            }

            uint8_t r_val = o.r2;
            bool st_ok = false;
            int32_t p = (int32_t)i - 1;
            while (p >= 3 && !(ops[p + 1].flags & 1u)) {
                if (ops[p].op == IR_NOP) { p--; continue; }
                if ((ops[p].op == IR_MOVSXD_RR || ops[p].op == IR_MOV_RR32) &&
                    ops[p].r1 == r_val && ops[p].r2 == r_val) { p--; continue; }
                break;
            }
            if (p >= 3 && !(ops[p + 1].flags & 1u)) {
                const IrOp po = ops[p];
                if ((po.op == IR_MOV_RI64 || po.op == IR_MOV_RI32) && po.r1 == r_val) {
                    if ((int32_t)(int64_t)po.imm >= 0) { st_ok = true; wsc.slot_nonneg[s] |= 1u; }
                } else if ((po.op == IR_XOR_RR32 || po.op == IR_XOR_RR64) && po.r1 == r_val && po.r2 == r_val) {
                    st_ok = true; wsc.slot_nonneg[s] |= 1u;
                } else if ((po.op == IR_MOVSXD_RM || po.op == IR_MOV_RM32) && po.r1 == r_val &&
                           po.r2 == RBP && (po.flags & 0x30u) == 0u && (int32_t)(int64_t)po.imm < 0) {
                    int s_src = slot_ht_find(sm, (int32_t)(int64_t)po.imm);
                    if (s_src >= 0 && s_src != s && (wsc.slot_nonneg[s_src] & 2u) == 0u) {
                        if (wsc.slot_copy_src[s] == 0xFFFFu || wsc.slot_copy_src[s] == (uint16_t)s_src) {
                            wsc.slot_copy_src[s] = (uint16_t)s_src;
                            wsc.slot_nonneg[s] |= 4u;
                            st_ok = true;
                        }
                    }
                } else if ((po.op == IR_ADD_RI32 || po.op == IR_ADD_RI64) && po.r1 == r_val) {
                    int64_t step = (int64_t)(int32_t)(int64_t)po.imm;
                    if (step >= 1LL && step <= 64LL) {
                        int32_t q = p - 1;
                        while (q >= 3 && !(ops[q + 1].flags & 1u) &&
                               (ops[q].op == IR_NOP || (ops[q].op == IR_MOV_RR64 && ops[q].r1 == R11 && ops[q].r2 == r_val))) {
                            q--;
                        }
                        if (q >= 3 && !(ops[q + 1].flags & 1u) &&
                            (ops[q].op == IR_MOVSXD_RM || ops[q].op == IR_MOV_RM32) &&
                            ops[q].r1 == r_val && ops[q].r2 == RBP && (ops[q].flags & 0x30u) == 0u &&
                            (int32_t)(int64_t)ops[q].imm == d)
                        {
                            for (uint32_t l = 0u; l < n_loops; l++) {
                                if (loops[l].iv_disp != d || i < loops[l].body_start || i > loops[l].latch) continue;
                                if (loops[l].is_unrolled_main) { st_ok = true; break; }
                                if (step == 1LL && loops[l].is_le == 0u) { st_ok = true; break; }
                                if (loops[l].has_const_bound) {
                                    int64_t max_in = loops[l].is_le ? (int64_t)loops[l].const_bound
                                                                    : ((int64_t)loops[l].const_bound - 1LL);
                                    if (max_in + step <= 2147483647LL) { st_ok = true; break; }
                                }
                            }
                        }
                    }
                }
            }
            if (!st_ok) wsc.slot_nonneg[s] |= 2u;
        }
        }
        if (!use_fast) {
        for (uint32_t l = 0u; l < n_loops; l++) {
            if (loops[l].store_cnt > 1u) {
                int s = slot_ht_find(sm, loops[l].iv_disp);
                if (s >= 0) wsc.slot_nonneg[s] |= 2u;
            }
        }
        uint32_t n_proven = 0u;
        for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            uint8_t fl = wsc.slot_nonneg[s];
            if ((fl & 2u) == 0u && (fl & 1u) != 0u && (fl & 4u) == 0u) {
                wsc.slot_nonneg[s] |= 128u;
                n_proven++;
            }
        }
        if (n_proven > 0u) {
            for (int pass = 0; pass < 2; pass++) {
                for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
                    uint32_t s = (uint32_t)sm.ht_used[idx];
                    uint8_t fl = wsc.slot_nonneg[s];
                    if ((fl & (2u | 128u)) == 0u && (fl & 4u) != 0u) {
                        uint16_t src_s = wsc.slot_copy_src[s];
                        if (src_s < SLOT_HT_CAP && (wsc.slot_nonneg[src_s] & 128u) != 0u) {
                            wsc.slot_nonneg[s] |= 128u;
                            n_proven++;
                        }
                    }
                }
            }

            for (uint32_t i = 3u; i < n; i++) {
                IrOp& o = ops[i];
                if (o.op == IR_MOVSXD_RM && o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && (wsc.slot_nonneg[s] & 128u) != 0u) {
                        o.op = IR_MOV_RM32;
                        changed = 1u;
                        if (i + 1u < n && !(ops[i + 1u].flags & 1u) &&
                            ops[i + 1u].op == IR_MOVSXD_RR && ops[i + 1u].r1 == o.r1 && ops[i + 1u].r2 == o.r1) {
                            ops[i + 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        }
                    }
                } else if (o.op == IR_MOV_MR32 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && (wsc.slot_nonneg[s] & 128u) != 0u && i >= 5u && !(o.flags & 1u) && !(ops[i - 1u].flags & 1u) &&
                        ops[i - 1u].op == IR_MOVSXD_RR && ops[i - 1u].r1 == o.r2 && ops[i - 1u].r2 == o.r2 &&
                        (ops[i - 2u].op == IR_ADD_RI32 || ops[i - 2u].op == IR_ADD_RI64) && ops[i - 2u].r1 == o.r2) {
                        ops[i - 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        changed = 1u;
                    }
                }
            }
        }
        } else {
            wsc.n_jmps = n_loops;
        }
    }
    __syncwarp();
    if (use_fast && wsc.jmp_ovf == 0u) {
        uint32_t n_loops = wsc.n_jmps;
        UnrollSimpleIvLoop* loops = wsc.iv_loops;
        // Warp-ballot filtered store scan (32 lanes scan ops, lane 0 only processes matching `IR_MOV_MR32 [RBP-d]`!)
        for (uint32_t base = 3u; base < n; base += 32u) {
            uint32_t i = base + lane;
            bool is_st = false;
            if (i < n) {
                const IrOp o = ops[i];
                if (o.op == IR_MOV_MR32 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && (wsc.slot_nonneg[s] & 2u) == 0u) is_st = true;
                }
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, is_st);
            if (m != 0u && lane == 0u) {
                while (m) {
                    int bit = __ffs((int)m) - 1;
                    m &= (m - 1u);
                    uint32_t si = base + (uint32_t)bit;
                    const IrOp o = ops[si];
                    int32_t d = (int32_t)(int64_t)o.imm;
                    int s = slot_ht_find(sm, d);
                    if (s < 0 || (wsc.slot_nonneg[s] & 2u) != 0u) continue;
                    for (uint32_t l = 0u; l < n_loops; l++) {
                        if (loops[l].iv_disp == d && si >= loops[l].hdr && si <= loops[l].latch) {
                            loops[l].store_cnt++;
                        }
                    }
                    uint8_t r_val = o.r2;
                    bool st_ok = false;
                    int32_t p = (int32_t)si - 1;
                    while (p >= 3 && !(ops[p + 1].flags & 1u)) {
                        if (ops[p].op == IR_NOP) { p--; continue; }
                        if ((ops[p].op == IR_MOVSXD_RR || ops[p].op == IR_MOV_RR32) &&
                            ops[p].r1 == r_val && ops[p].r2 == r_val) { p--; continue; }
                        break;
                    }
                    if (p >= 3 && !(ops[p + 1].flags & 1u)) {
                        const IrOp po = ops[p];
                        if ((po.op == IR_MOV_RI64 || po.op == IR_MOV_RI32) && po.r1 == r_val) {
                            if ((int32_t)(int64_t)po.imm >= 0) { st_ok = true; wsc.slot_nonneg[s] |= 1u; }
                        } else if ((po.op == IR_XOR_RR32 || po.op == IR_XOR_RR64) && po.r1 == r_val && po.r2 == r_val) {
                            st_ok = true; wsc.slot_nonneg[s] |= 1u;
                        } else if ((po.op == IR_MOVSXD_RM || po.op == IR_MOV_RM32) && po.r1 == r_val &&
                                   po.r2 == RBP && (po.flags & 0x30u) == 0u && (int32_t)(int64_t)po.imm < 0) {
                            int s_src = slot_ht_find(sm, (int32_t)(int64_t)po.imm);
                            if (s_src >= 0 && s_src != s && (wsc.slot_nonneg[s_src] & 2u) == 0u) {
                                if (wsc.slot_copy_src[s] == 0xFFFFu || wsc.slot_copy_src[s] == (uint16_t)s_src) {
                                    wsc.slot_copy_src[s] = (uint16_t)s_src;
                                    wsc.slot_nonneg[s] |= 4u;
                                    st_ok = true;
                                }
                            }
                        } else if ((po.op == IR_ADD_RI32 || po.op == IR_ADD_RI64) && po.r1 == r_val) {
                            int64_t step = (int64_t)(int32_t)(int64_t)po.imm;
                            if (step >= 1LL && step <= 64LL) {
                                int32_t q = p - 1;
                                while (q >= 3 && !(ops[q + 1].flags & 1u) &&
                                       (ops[q].op == IR_NOP || (ops[q].op == IR_MOV_RR64 && ops[q].r1 == R11 && ops[q].r2 == r_val))) {
                                    q--;
                                }
                                if (q >= 3 && !(ops[q + 1].flags & 1u) &&
                                    (ops[q].op == IR_MOVSXD_RM || ops[q].op == IR_MOV_RM32) &&
                                    ops[q].r1 == r_val && ops[q].r2 == RBP && (ops[q].flags & 0x30u) == 0u &&
                                    (int32_t)(int64_t)ops[q].imm == d)
                                {
                                    for (uint32_t l = 0u; l < n_loops; l++) {
                                        if (loops[l].iv_disp != d || si < loops[l].body_start || si > loops[l].latch) continue;
                                        if (loops[l].is_unrolled_main) { st_ok = true; break; }
                                        if (step == 1LL && loops[l].is_le == 0u) { st_ok = true; break; }
                                        if (loops[l].has_const_bound) {
                                            int64_t max_in = loops[l].is_le ? (int64_t)loops[l].const_bound
                                                                            : ((int64_t)loops[l].const_bound - 1LL);
                                            if (max_in + step <= 2147483647LL) { st_ok = true; break; }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (!st_ok) wsc.slot_nonneg[s] |= 2u;
                }
            }
            __syncwarp();
        }
        uint32_t n_proven = 0u;
        if (lane == 0u) {
            for (uint32_t l = 0u; l < n_loops; l++) {
                if (loops[l].store_cnt > 1u) {
                    int s = slot_ht_find(sm, loops[l].iv_disp);
                    if (s >= 0) wsc.slot_nonneg[s] |= 2u;
                }
            }
            for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
                uint32_t s = (uint32_t)sm.ht_used[idx];
                uint8_t fl = wsc.slot_nonneg[s];
                if ((fl & 2u) == 0u && (fl & 1u) != 0u && (fl & 4u) == 0u) {
                    wsc.slot_nonneg[s] |= 128u;
                    n_proven++;
                }
            }
            if (n_proven > 0u) {
                for (int pass = 0; pass < 2; pass++) {
                    for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
                        uint32_t s = (uint32_t)sm.ht_used[idx];
                        uint8_t fl = wsc.slot_nonneg[s];
                        if ((fl & (2u | 128u)) == 0u && (fl & 4u) != 0u) {
                            uint16_t src_s = wsc.slot_copy_src[s];
                            if (src_s < SLOT_HT_CAP && (wsc.slot_nonneg[src_s] & 128u) != 0u) {
                                wsc.slot_nonneg[s] |= 128u;
                                n_proven++;
                            }
                        }
                    }
                }
            }
        }
        n_proven = __shfl_sync(0xFFFFFFFFu, n_proven, 0);
        __syncwarp();
        if (n_proven > 0u) {
            uint32_t my_chg = 0u;
            for (uint32_t i = 3u + lane; i < n; i += 32u) {
                IrOp& o = ops[i];
                if (o.op == IR_MOVSXD_RM && o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && (wsc.slot_nonneg[s] & 128u) != 0u) {
                        o.op = IR_MOV_RM32;
                        my_chg = 1u;
                        if (i + 1u < n && !(ops[i + 1u].flags & 1u) &&
                            ops[i + 1u].op == IR_MOVSXD_RR && ops[i + 1u].r1 == o.r1 && ops[i + 1u].r2 == o.r1) {
                            ops[i + 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        }
                    }
                } else if (o.op == IR_MOV_MR32 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && (wsc.slot_nonneg[s] & 128u) != 0u && i >= 5u && !(o.flags & 1u) && !(ops[i - 1u].flags & 1u) &&
                        ops[i - 1u].op == IR_MOVSXD_RR && ops[i - 1u].r1 == o.r2 && ops[i - 1u].r2 == o.r2 &&
                        (ops[i - 2u].op == IR_ADD_RI32 || ops[i - 2u].op == IR_ADD_RI64) && ops[i - 2u].r1 == o.r2) {
                        ops[i - 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        my_chg = 1u;
                    }
                }
            }
            changed = __any_sync(0xFFFFFFFFu, my_chg != 0u) ? 1u : 0u;
        }
        return changed != 0u;
    }
    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    return changed != 0u;
}

// ============================================================
// Main Work-Stealing Warp Kernel
// ============================================================
__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_opt_unroll(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    UnrollWorkerScratch* __restrict__ d_wscratch,
    uint32_t fast_o3,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ UnrollWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    UnrollWarpSmem&      sm  = s_smem[wid_blk];
    UnrollWorkerScratch& wsc = d_wscratch[g_wid];
    const bool use_fast      = (fast_o3 != 0u);

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        if (!env_wants_unroll(env.compile_flags)) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 10u || n > MAX_OPT_IR_OPS) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        if (func_has_opt_hazards(ops, n, env, lane)) continue;

        // Fast warp-parallel check: does this function have ANY backward branch?
        uint32_t has_back = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op == IR_JMP && (uint32_t)ops[i].imm < i) has_back = 1u;
        }
        if (!__any_sync(0xFFFFFFFFu, has_back != 0u)) continue;

        normalize_prologue_op(ops, n, lane);
        refresh_branch_targets(ops, n, lane);

        if (lane == 0u) { sm.n_skip_hdrs = 0u; sm.n_unrolled_s32_iv = 0u; }
        __syncwarp();

        bool any_changed = false;
        bool slots_valid = false;

        // Part 1: Full Small Constant-Trip Inner-Loop Unrolling (up to 4 loops) + Post-Unroll Stack-Array Scalarization
        bool still_has_back = true;
        for (int pass = 0; pass < 4; pass++) {
            if (!try_full_unroll_one_loop(ops, n, lane, d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc, slots_valid, use_fast, d_ir_loc)) {
                break;
            }
            any_changed = true;
            slots_valid = false;
            uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            if (run_scalarize_arrays(ops, n, lane, sm, wsc, use_fast, d_ir_loc ? (d_ir_loc + cur_off) : nullptr)) {
                if (lane == 0u) fm.ir_len = n;
                __syncwarp();
            }
            // Fast 32-lane check: if full unrolling removed the last backward branch, skip all remaining loop passes!
            uint32_t hb = 0u;
            for (uint32_t i = lane; i < n; i += 32u) {
                if (ops[i].op == IR_JMP && (uint32_t)ops[i].imm < i) hb = 1u;
            }
            if (!__any_sync(0xFFFFFFFFu, hb != 0u)) { still_has_back = false; break; }
        }

        // Part 2: Overflow-Proof `4x`/`2x` Runtime-Counted & Large-Const Single-BB Innermost Loop Unrolling
        if (still_has_back) {
            for (int pass = 0; pass < 4; pass++) {
                if (!try_runtime_unroll_one_loop(ops, n, lane, env.compile_flags, d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc, slots_valid, use_fast, d_ir_loc)) {
                    break;
                }
                any_changed = true;
                slots_valid = false;
            }

            // Part 3: Post-Unroll Non-Negative 4-byte IV `MOVSXD_RM -> MOV_RM32` Widening (O(N) single-pass!)
            if (run_nonneg_iv_widening_unroll(ops, n, lane, sm, wsc, slots_valid, use_fast)) {
                any_changed = true;
                uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
                n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
                if (lane == 0u) fm.ir_len = n;
                __syncwarp();
            }
        }

        if (any_changed && lane == 0u) {
            d_meta[jid] = fm;
        }
        __syncwarp();
    }
}

} // namespace

namespace arch_d {

void launch_ir_opt_unroll(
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
    uint32_t* d_ir_loc)
{
    if (num_jobs == 0u) return;
    if (wave_compile_flags != 0u &&
        (cf_opt_level(wave_compile_flags) < 3u ||
         (wave_compile_flags & (CF_NO_UNROLL_LOOPS | CF_SYNTAX_ONLY)) != 0u ||
         cf_is_opt_size(wave_compile_flags))) {
        return;
    }

    uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK; // 1 block/SM across all SMs -> max L1 for UnrollWorkerScratch!
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t off_ctrl   = 0ULL;
    size_t off_wscr   = align16(off_ctrl + 16ULL * sizeof(uint32_t));
    size_t total_sz   = align16(off_wscr + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(UnrollWorkerScratch));

    uint8_t* base              = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl           = reinterpret_cast<uint32_t*>(base + off_ctrl);
    UnrollWorkerScratch* d_wsc = reinterpret_cast<UnrollWorkerScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, sizeof(uint32_t)));

    static std::once_flag s_unr_once;
    std::call_once(s_unr_once, []() {
        uint32_t lut[256];
        build_unr_eff_lut(lut);
        CUDA_CHECK(cudaMemcpyToSymbol(c_unr_eff_lut, lut, sizeof(lut)));
        gpu_prefer_max_l1(k_opt_unroll);
    });
    uint32_t fast_o3 = (std::getenv("GPUCC_NO_O3_FAST") == nullptr) ? 1u : 0u;
    k_opt_unroll<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl,
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc,
        fast_o3, d_ir_loc);
}

} // namespace arch_d
