#include "backend/ir/ir_opt_loop_tco.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t MAX_OPT_IR_OPS  = 4096u;
static constexpr uint32_t MAX_LIV_BBS     = 512u;
static constexpr uint32_t MAX_WSC_LIV_BBS = 1024u;
static constexpr uint32_t WARPS_PER_BLOCK = 4u;
static constexpr uint32_t BLOCK_THREADS   = WARPS_PER_BLOCK * 32u;
static constexpr uint32_t SLOT_HT_CAP     = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS = 192u;

static constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
static constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
static constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
static constexpr uint64_t H_LONGJMP   = fnv1a_cstr("longjmp");
static constexpr uint64_t H__LONGJMP  = fnv1a_cstr("_longjmp");
static constexpr uint64_t H_SIGLONGJMP= fnv1a_cstr("siglongjmp");
static constexpr uint64_t H_VFORK             = fnv1a_cstr("vfork");
static constexpr uint64_t H_ALLOCA            = fnv1a_cstr("alloca");
static constexpr uint64_t H_BALLOCA           = fnv1a_cstr("__builtin_alloca");
static constexpr uint64_t H_PTHREAD_SPINLOCK  = fnv1a_cstr("pthread_spinlock_t");

__device__ __forceinline__ bool is_hazard_callee_hash(uint64_t nh) {
    return nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP ||
           nh == H_LONGJMP || nh == H__LONGJMP || nh == H_SIGLONGJMP ||
           nh == H_VFORK || nh == H_ALLOCA || nh == H_BALLOCA;
}

__device__ __forceinline__ bool job_is_dead_or_dup(const FuncJob& fj) {
    if (fj.func_flags & 512u) return true; // FJ_ICF_DUP
    if (fj.func_flags & 64u)  return true; // Mini-GAS inline-asm path
    if ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) return true; // pruned dead
    return false;
}

struct RowBaseEntry {
    int32_t ptr_disp;
    int32_t row_disp;
    int32_t row_disp2; // 0 if single inv slot, <0 if (row_disp * row_disp2)
    int32_t new_disp;
    uint8_t sc;
    uint8_t row_u32;
    uint8_t row2_u32;
};

struct RowBaseRewrite {
    uint32_t lea_pc;
    uint32_t ptr_def_pc;
    uint32_t add_pc;
    uint32_t add_sext_pc;
    uint32_t sub_pc;
    uint32_t sub_sext_pc;
    int32_t  new_lea_disp;
    uint8_t  entry_idx;
    uint8_t  var_is_r1;
    uint8_t  var_src_reg;
};

struct LtcoSimpleIvLoop {
    uint32_t hdr, body_start, latch;
    int32_t  iv_disp;
    uint8_t  has_const_bound;
    int32_t  const_bound;
    uint8_t  is_le;
    uint16_t store_cnt;
};

struct alignas(16) LoopTcoScratch {
    IrOp     buf[MAX_OPT_IR_OPS];
    uint16_t idx_map[MAX_OPT_IR_OPS + 1u];
    uint16_t live_gp[MAX_OPT_IR_OPS + 1u];
    uint16_t live_xmm[MAX_OPT_IR_OPS + 1u];
    uint8_t  live_fl[MAX_OPT_IR_OPS + 1u];
    uint16_t op_gu[MAX_OPT_IR_OPS];
    uint16_t op_gd[MAX_OPT_IR_OPS];
    uint16_t op_xu[MAX_OPT_IR_OPS];
    uint16_t op_xd[MAX_OPT_IR_OPS];
    uint8_t  op_fl[MAX_OPT_IR_OPS]; // bit0=writes_flags, bit1=reads_flags, bit2=is_pure_reg_def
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
    uint64_t slot_cval[SLOT_HT_CAP];
    uint8_t  slot_cknown[SLOT_HT_CAP];
    uint64_t reg_cval[16];
    uint8_t  reg_cknown[16];
    int32_t  t_disp[4];
    uint64_t t_val[4];
    uint8_t  t_w[4];
    uint16_t jmp_src[512];
    uint16_t jmp_tgt[512];
    uint32_t n_jmps;
    uint32_t jmp_ovf;
    union {
        struct {
            uint8_t        r_kind[16];
            int32_t        r_disp[16];
            int32_t        r_disp2[16];
            uint32_t       r_pc0[16];
            uint32_t       r_pc1[16];
            uint32_t       r_pc2[16];
            uint32_t       r_pc3[16];
            int32_t        r_off[16];
            uint8_t        r_aux0[16];
            uint8_t        r_aux1[16];
            RowBaseEntry   entries[8];
            RowBaseRewrite rews[24];
        } rb;
        struct {
            uint8_t  p_kind[16];
            int16_t  p_ptr_s[16];
            int16_t  p_idx_s[16];
            uint8_t  p_idx_s32[16];
            uint8_t  p_sc[16];
            int32_t  p_off[16];
            int32_t  f_off[6];
            int32_t  f_acc_disp[6];
            uint8_t  f_w[6];
            uint8_t  f_xmm[6];
            uint8_t  f_ld_op[6];
            uint8_t  f_st_op[6];
            uint8_t  f_loads[6];
            uint8_t  f_stores[6];
            uint32_t acc_pcs[32];
            uint8_t  acc_is_st[32];
            uint8_t  acc_fidx[32];
        } ma;
        struct {
            int32_t  ptr_slot[16];
            int32_t  ptr_off[16];
            int32_t  st_slot[8];
            int32_t  st_disp[8];
            uint8_t  st_w[8];
            int32_t  h_ptr_slot[4];
            int32_t  h_disp[4];
            int32_t  h_new_disp[4];
            uint8_t  h_op[4];
            uint8_t  h_w[4];
            uint8_t  h_xmm[4];
            uint16_t rw_pc[24];
            uint8_t  rw_ent[24];
        } sl;
        LtcoSimpleIvLoop iv_loops[24];
    };
};

struct LivBbSmem {
    uint16_t bb_start[MAX_LIV_BBS];
    uint16_t use_gp[MAX_LIV_BBS];
    uint16_t def_gp[MAX_LIV_BBS];
    uint16_t in_gp[MAX_LIV_BBS];
    uint16_t use_xmm[MAX_LIV_BBS];
    uint16_t def_xmm[MAX_LIV_BBS];
    uint16_t in_xmm[MAX_LIV_BBS];
    uint16_t succ0[MAX_LIV_BBS];
    uint16_t succ1[MAX_LIV_BBS];
    uint8_t  exit_fl[MAX_LIV_BBS];
    uint8_t  fl_bits[MAX_LIV_BBS];
};

// Compact per-warp SMEM (~15.2 KB/warp -> 62.3 KB/block at 4 warps/block, 64 KB SMEM + 64 KB L1D!)
// `ht_ls` is only used transiently inside `classify_rbp_slots`/`recount_rbp_slot_uses`, never overlapping `liv`.
struct LoopTcoWarpSmem {
    int32_t  ht_disp[SLOT_HT_CAP];      // 0 = empty, <0 = negative RBP displacement
    uint32_t ht_meta[SLOT_HT_CAP];      // bits[7:0]=flags, bits[15:8]=width_mask (32-lane atomicOr)
    uint8_t  ht_width[SLOT_HT_CAP];     // 1/2/4/8 consistent width, 255 = mixed/invalid
    uint8_t  ht_flags[SLOT_HT_CAP];     // bit0=escaped/overlap, bit1=has_load, bit2=has_store, bit3=multi_store, bit4=restrict_ro, bit5=loop_written, bit6=hoisted_write
    uint8_t  ht_used[MAX_CLEAN_SLOTS];
    uint16_t ht_loads[SLOT_HT_CAP];
    uint16_t ht_stores[SLOT_HT_CAP];
    uint16_t ht_loop_stores[SLOT_HT_CAP];
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;
    union {
        uint32_t  ht_ls[SLOT_HT_CAP];   // low 16b = loads, high 16b = stores (32-lane atomicAdd)
        LivBbSmem liv;
    };
};

static_assert(sizeof(LoopTcoWarpSmem) * WARPS_PER_BLOCK <= 65536u, "LoopTcoWarpSmem must fit 64KB SMEM");

// ============================================================
// Exact x86-64 / SSE2 Register & EFLAGS Use-Def Analyzer (Register-Returned POD)
// ============================================================
struct OpEffects {
    uint16_t gu;
    uint16_t gd;
    uint16_t xu;
    uint16_t xd;
    uint8_t  fl; // bit0=writes_flags, bit1=reads_flags, bit2=is_pure_reg_def
};

__constant__ uint32_t c_ltco_eff_lut[256];

static void build_ltco_eff_lut(uint32_t lut[256]) {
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

__device__ __noinline__ OpEffects ir_op_reg_effects_pod(const IrOp& o) {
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
    uint32_t m = c_ltco_eff_lut[o.op];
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
    return ir_op_reg_effects_pod(o);
}

__device__ __forceinline__ void ir_op_reg_effects(
    const IrOp& o,
    uint16_t& gp_use,
    uint16_t& gp_def,
    uint16_t& xmm_use,
    uint16_t& xmm_def,
    bool& writes_flags,
    bool& reads_flags,
    bool& is_pure_reg_def)
{
    OpEffects e = ir_op_reg_effects_lut(o);
    gp_use = e.gu; gp_def = e.gd; xmm_use = e.xu; xmm_def = e.xd;
    writes_flags = (e.fl & 1u) != 0u;
    reads_flags  = (e.fl & 2u) != 0u;
    is_pure_reg_def = (e.fl & 4u) != 0u;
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

__device__ inline uint16_t compute_ret_gp_mask(const FuncJob& fj, const TuEnv& env) {
    static constexpr uint16_t BASE_RET_GP =
        (uint16_t)((1u << RBX) | (1u << RBP) | (1u << RSP) |
                   (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
    if (fj.sym_id >= env.num_syms) return (uint16_t)(BASE_RET_GP | (1u << RAX) | (1u << RDX));
    uint32_t tid = (fj.type_id != 0u && fj.type_id < env.max_types) ? fj.type_id : env.syms[fj.sym_id].type_id;
    if (tid >= env.max_types || env.types[tid].kind != TY_FUNC) return (uint16_t)(BASE_RET_GP | (1u << RAX) | (1u << RDX));
    uint32_t rtid = env.types[tid].base;
    if (rtid >= env.max_types) return (uint16_t)(BASE_RET_GP | (1u << RAX) | (1u << RDX));
    uint8_t rk = env.types[rtid].kind;
    if (rk == TY_VOID) return BASE_RET_GP;
    if (rk == TY_F32 || rk == TY_F64 || rk == TY_F80) return BASE_RET_GP;
    if (rk != TY_STRUCT && rk != TY_UNION && rk != TY_I128 && rk != TY_U128 && env.types[rtid].size <= 8u) {
        return (uint16_t)(BASE_RET_GP | (1u << RAX));
    }
    return (uint16_t)(BASE_RET_GP | (1u << RAX) | (1u << RDX));
}

// 32-lane parallel Basic-Block Summary Backward Liveness in SMEM (num_bbs <= 256)
__device__ __noinline__ void compute_exact_liveness(
    const IrOp* ops, uint32_t n, uint32_t lane, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr, uint16_t ret_gp, bool use_fast = true)
{
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    if (lane == 0u) {
        wscr.live_gp[n]  = ret_gp;
        wscr.live_xmm[n] = RET_XMM;
        wscr.live_fl[n]  = 0u;
    }
    if (n == 0u) {
        __syncwarp();
        return;
    }

    for (uint32_t i = lane; i < n; i += 32u) {
        OpEffects ef = use_fast ? ir_op_reg_effects_lut(ops[i]) : ir_op_reg_effects_pod(ops[i]);
        wscr.op_gu[i]   = ef.gu;
        wscr.op_gd[i]   = ef.gd;
        wscr.op_xu[i]   = ef.xu;
        wscr.op_xd[i]   = ef.xd;
        wscr.op_fl[i]   = ef.fl;
        wscr.live_fl[i] = (i == 0u) ? 1u : 0u;
    }
    __syncwarp();

    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_JMP || op == IR_JCC) {
            uint32_t t = (uint32_t)o.imm;
            if (t < n) wscr.live_fl[t] = 1u;
            if (i + 1u < n) wscr.live_fl[i + 1u] = 1u;
        } else if (op == IR_RET || op == IR_LEAVE || op == IR_UD2 ||
                   (op == IR_CALL_R64 && o.r2 == 1u) || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
            if (i + 1u < n) wscr.live_fl[i + 1u] = 1u;
        }
    }
    __syncwarp();

    uint32_t cur_bb = 0u;
    uint32_t lane_inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wscr.live_fl[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (cur_bb + cnt <= MAX_WSC_LIV_BBS) {
            uint32_t inc = (uint32_t)__popc(m & lane_inc_mask);
            uint32_t bid = cur_bb + inc - 1u;
            if (ldr) {
                if (bid < MAX_LIV_BBS) sm.liv.bb_start[bid] = (uint16_t)i;
                wscr.wliv_bb_start[bid] = (uint16_t)i;
            }
            if (i < n) wscr.bb_of[i] = (uint16_t)bid;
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
                    uint16_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                    uint16_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                    uint8_t  flm = wscr.op_fl[i];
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
            uint8_t efl = 0u;
            uint16_t s0 = 0u, s1 = 0u;
            if (lop == IR_RET || lop == IR_LEAVE || lop == IR_UD2) {
                efl = 4u;
            } else if (lop == IR_JMP) {
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) { efl = 1u; s0 = wscr.bb_of[t]; }
                else       { efl = 4u; }
            } else if (lop == IR_JCC) {
                if (b + 1u < num_bbs) { efl |= 1u; s0 = (uint16_t)(b + 1u); }
                else                  { efl |= 4u; }
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) {
                    uint16_t bt = wscr.bb_of[t];
                    if ((efl & 1u) == 0u) { efl |= 1u; s0 = bt; }
                    else if (bt != s0)    { efl |= 2u; s1 = bt; }
                } else {
                    efl |= 4u;
                }
            } else if ((lop == IR_CALL_R64 && lo.r2 == 1u) || lop == IR_INLINE_ASM || lop == IR_RAW_BYTES) {
                efl = 8u;
            } else {
                if (b + 1u < num_bbs) { efl = 1u; s0 = (uint16_t)(b + 1u); }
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
                    uint32_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                    uint32_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                    uint32_t flm = wscr.op_fl[i];
                    ug |= (gu & ~dg); dg |= gd;
                    ux |= (xu & ~dx); dx |= xd;
                    if ((flm & 2u) && !df) uf = 1u;
                    if (flm & 1u) df = 1u;
                }
                if (n_giants == 1u) {
                    wscr.ck_ug[lane] = (uint16_t)ug; wscr.ck_dg[lane] = (uint16_t)dg;
                    wscr.ck_ux[lane] = (uint16_t)ux; wscr.ck_dx[lane] = (uint16_t)dx;
                    wscr.ck_uf[lane] = (uint8_t)uf;  wscr.ck_df[lane] = (uint8_t)df;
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
                    uint16_t ig = 0u, ix = 0u;
                    uint8_t  nfb = 0u;
                    bool chg = false;
                    if (b < num_bbs) {
                        uint8_t efl = sm.liv.exit_fl[b];
                        uint16_t og = 0u, ox = 0u;
                        uint8_t  of = 0u;
                        if (efl & 8u) {
                            og = 0xFFFFu; ox = 0xFFFFu; of = 1u;
                        } else {
                            if (efl & 4u) { og = ret_gp; ox = RET_XMM; }
                            if (efl & 1u) {
                                uint16_t s0 = sm.liv.succ0[b];
                                og |= sm.liv.in_gp[s0];
                                ox |= sm.liv.in_xmm[s0];
                                of |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u);
                            }
                            if (efl & 2u) {
                                uint16_t s1 = sm.liv.succ1[b];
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
                wscr.live_gp[i] = 0xFFFFu; wscr.live_xmm[i] = 0xFFFFu; wscr.live_fl[i] = 1u;
            }
            if (lane == 0u) { wscr.live_gp[n] = 0xFFFFu; wscr.live_xmm[n] = 0xFFFFu; wscr.live_fl[n] = 1u; }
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
                    if (efl & 4u) { lg = ret_gp; lx = RET_XMM; }
                    if (efl & 1u) {
                        uint16_t s0 = sm.liv.succ0[b];
                        lg |= sm.liv.in_gp[s0];
                        lx |= sm.liv.in_xmm[s0];
                        lf |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u);
                    }
                    if (efl & 2u) {
                        uint16_t s1 = sm.liv.succ1[b];
                        lg |= sm.liv.in_gp[s1];
                        lx |= sm.liv.in_xmm[s1];
                        lf |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u);
                    }
                }
                for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
                    uint32_t i = (uint32_t)ii;
                    uint16_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                    uint16_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                    uint8_t  flm = wscr.op_fl[i];
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                    wscr.live_gp[i]  = lg;
                    wscr.live_xmm[i] = lx;
                    wscr.live_fl[i]  = lf;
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
                            uint32_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                            uint32_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                            uint32_t flm = wscr.op_fl[i];
                            ug |= (gu & ~dg); dg |= gd;
                            ux |= (xu & ~dx); dx |= xd;
                            if ((flm & 2u) && !df) uf = 1u;
                            if (flm & 1u) df = 1u;
                        }
                        wscr.ck_ug[lane] = (uint16_t)ug; wscr.ck_dg[lane] = (uint16_t)dg;
                        wscr.ck_ux[lane] = (uint16_t)ux; wscr.ck_dx[lane] = (uint16_t)dx;
                        wscr.ck_uf[lane] = (uint8_t)uf;  wscr.ck_df[lane] = (uint8_t)df;
                        __syncwarp();
                    }
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint16_t lg = 0u, lx = 0u; uint8_t lf = 0u;
                    if (efl & 8u) { lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u; }
                    else {
                        if (efl & 4u) { lg = ret_gp; lx = RET_XMM; }
                        if (efl & 1u) { uint16_t s0 = sm.liv.succ0[b]; lg |= sm.liv.in_gp[s0]; lx |= sm.liv.in_xmm[s0]; lf |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint16_t s1 = sm.liv.succ1[b]; lg |= sm.liv.in_gp[s1]; lx |= sm.liv.in_xmm[s1]; lf |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u); }
                    }
                    for (int c = 31; c > (int)lane; c--) {
                        lg = (uint16_t)(wscr.ck_ug[c] | (lg & ~wscr.ck_dg[c]));
                        lx = (uint16_t)(wscr.ck_ux[c] | (lx & ~wscr.ck_dx[c]));
                        lf = (uint8_t)(wscr.ck_uf[c] | (wscr.ck_df[c] ? 0u : lf));
                    }
                    for (int32_t ii = (int32_t)ce - 1; ii >= (int32_t)cs; ii--) {
                        uint32_t i = (uint32_t)ii;
                        uint16_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                        uint16_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                        uint8_t  flm = wscr.op_fl[i];
                        lg = (uint16_t)((lg & ~gd) | gu);
                        lx = (uint16_t)((lx & ~xd) | xu);
                        lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                        wscr.live_gp[i]  = lg;
                        wscr.live_xmm[i] = lx;
                        wscr.live_fl[i]  = lf;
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
            uint32_t bs = (uint32_t)wscr.wliv_bb_start[b];
            uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wscr.wliv_bb_start[b + 1u] : n;
            uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
            uint8_t  uf = 0u, df = 0u;
            for (uint32_t i = bs; i < be; i++) {
                uint16_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                uint16_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                uint8_t  flm = wscr.op_fl[i];
                ug |= (uint16_t)(gu & ~dg); dg |= gd;
                ux |= (uint16_t)(xu & ~dx); dx |= xd;
                if ((flm & 2u) && !df) uf = 1u;
                if (flm & 1u) df = 1u;
            }
            wscr.wliv_use_gp[b]  = ug; wscr.wliv_def_gp[b]  = dg; wscr.wliv_in_gp[b]  = ug;
            wscr.wliv_use_xmm[b] = ux; wscr.wliv_def_xmm[b] = dx; wscr.wliv_in_xmm[b] = ux;
            wscr.wliv_fl_bits[b] = (uint8_t)(uf | (df << 1) | (uf << 2));

            const IrOp lo = ops[be - 1u];
            uint8_t lop = lo.op;
            uint8_t efl = 0u; uint16_t s0 = 0u, s1 = 0u;
            if (lop == IR_RET || lop == IR_LEAVE || lop == IR_UD2) { efl = 4u; }
            else if (lop == IR_JMP) {
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) { efl = 1u; s0 = wscr.bb_of[t]; } else { efl = 4u; }
            } else if (lop == IR_JCC) {
                if (b + 1u < num_bbs) { efl |= 1u; s0 = (uint16_t)(b + 1u); } else { efl |= 4u; }
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) {
                    uint16_t bt = wscr.bb_of[t];
                    if ((efl & 1u) == 0u) { efl |= 1u; s0 = bt; }
                    else if (bt != s0)    { efl |= 2u; s1 = bt; }
                } else { efl |= 4u; }
            } else if ((lop == IR_CALL_R64 && lo.r2 == 1u) || lop == IR_INLINE_ASM || lop == IR_RAW_BYTES) {
                efl = 8u;
            } else {
                if (b + 1u < num_bbs) { efl = 1u; s0 = (uint16_t)(b + 1u); } else { efl = 4u; }
            }
            wscr.wliv_exit_fl[b] = efl; wscr.wliv_succ0[b] = s0; wscr.wliv_succ1[b] = s1;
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
                    uint8_t efl = wscr.wliv_exit_fl[b];
                    uint16_t og = 0u, ox = 0u; uint8_t of = 0u;
                    if (efl & 8u) { og = 0xFFFFu; ox = 0xFFFFu; of = 1u; }
                    else {
                        if (efl & 4u) { og = ret_gp; ox = RET_XMM; }
                        if (efl & 1u) { uint16_t s0 = wscr.wliv_succ0[b]; og |= wscr.wliv_in_gp[s0]; ox |= wscr.wliv_in_xmm[s0]; of |= (uint8_t)((wscr.wliv_fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint16_t s1 = wscr.wliv_succ1[b]; og |= wscr.wliv_in_gp[s1]; ox |= wscr.wliv_in_xmm[s1]; of |= (uint8_t)((wscr.wliv_fl_bits[s1] >> 2) & 1u); }
                    }
                    ig = (uint16_t)(wscr.wliv_use_gp[b]  | (og & ~wscr.wliv_def_gp[b]));
                    ix = (uint16_t)(wscr.wliv_use_xmm[b] | (ox & ~wscr.wliv_def_xmm[b]));
                    uint8_t fb = wscr.wliv_fl_bits[b];
                    uint8_t if_ = (uint8_t)((fb & 1u) | ((fb & 2u) ? 0u : of));
                    nfb = (uint8_t)((fb & 3u) | (if_ << 2));
                    if (ig != wscr.wliv_in_gp[b] || ix != wscr.wliv_in_xmm[b] || nfb != fb) {
                        chg = true; my_chg = 1u;
                    }
                }
                __syncwarp();
                if (chg) { wscr.wliv_in_gp[b] = ig; wscr.wliv_in_xmm[b] = ix; wscr.wliv_fl_bits[b] = nfb; }
                __syncwarp();
            }
            if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) { converged_flag = 1u; break; }
        }
        if (!converged_flag) {
            for (uint32_t i = lane; i < n; i += 32u) { wscr.live_gp[i] = 0xFFFFu; wscr.live_xmm[i] = 0xFFFFu; wscr.live_fl[i] = 1u; }
            if (lane == 0u) { wscr.live_gp[n] = 0xFFFFu; wscr.live_xmm[n] = 0xFFFFu; wscr.live_fl[n] = 1u; }
        } else {
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                uint32_t bs = (uint32_t)wscr.wliv_bb_start[b];
                uint32_t be = (b + 1u < num_bbs) ? (uint32_t)wscr.wliv_bb_start[b + 1u] : n;
                uint8_t efl = wscr.wliv_exit_fl[b];
                uint16_t lg = 0u, lx = 0u; uint8_t lf = 0u;
                if (efl & 8u) { lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u; }
                else {
                    if (efl & 4u) { lg = ret_gp; lx = RET_XMM; }
                    if (efl & 1u) { uint16_t s0 = wscr.wliv_succ0[b]; lg |= wscr.wliv_in_gp[s0]; lx |= wscr.wliv_in_xmm[s0]; lf |= (uint8_t)((wscr.wliv_fl_bits[s0] >> 2) & 1u); }
                    if (efl & 2u) { uint16_t s1 = wscr.wliv_succ1[b]; lg |= wscr.wliv_in_gp[s1]; lx |= wscr.wliv_in_xmm[s1]; lf |= (uint8_t)((wscr.wliv_fl_bits[s1] >> 2) & 1u); }
                }
                for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
                    uint32_t i = (uint32_t)ii;
                    uint16_t gu = wscr.op_gu[i], gd = wscr.op_gd[i];
                    uint16_t xu = wscr.op_xu[i], xd = wscr.op_xd[i];
                    uint8_t  flm = wscr.op_fl[i];
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)(((flm & 1u) ? 0u : lf) | ((flm & 2u) ? 1u : 0u));
                    wscr.live_gp[i] = lg; wscr.live_xmm[i] = lx; wscr.live_fl[i] = lf;
                }
            }
        }
        __syncwarp();
        return;
    }

    for (uint32_t i = lane; i < n; i += 32u) { wscr.live_gp[i] = 0xFFFFu; wscr.live_xmm[i] = 0xFFFFu; wscr.live_fl[i] = 1u; }
    if (lane == 0u) { wscr.live_gp[n] = 0xFFFFu; wscr.live_xmm[n] = 0xFFFFu; wscr.live_fl[n] = 1u; }
    __syncwarp();
}

__device__ __forceinline__ void get_live_out(
    const IrOp* ops, uint32_t i, uint32_t n, const LoopTcoScratch& wscr, uint16_t ret_gp,
    uint16_t& out_gp, uint16_t& out_xmm, uint8_t& out_fl)
{
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    const IrOp o = ops[i];
    uint8_t op = o.op;
    if (op == IR_RET || op == IR_LEAVE || op == IR_UD2) {
        out_gp = ret_gp; out_xmm = RET_XMM; out_fl = 0u;
    } else if (op == IR_JMP) {
        uint32_t t = (uint32_t)o.imm;
        out_gp  = (t < n) ? wscr.live_gp[t]  : ret_gp;
        out_xmm = (t < n) ? wscr.live_xmm[t] : RET_XMM;
        out_fl  = (t < n) ? wscr.live_fl[t]  : 0u;
    } else if (op == IR_JCC) {
        uint32_t t = (uint32_t)o.imm;
        out_gp  = wscr.live_gp[i + 1u]  | ((t < n) ? wscr.live_gp[t]  : ret_gp);
        out_xmm = wscr.live_xmm[i + 1u] | ((t < n) ? wscr.live_xmm[t] : RET_XMM);
        out_fl  = wscr.live_fl[i + 1u]  | ((t < n) ? wscr.live_fl[t]  : 0u);
    } else if ((op == IR_CALL_R64 && o.r2 == 1u) || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
        out_gp = 0xFFFFu; out_xmm = 0xFFFFu; out_fl = 1u;
    } else {
        out_gp  = wscr.live_gp[i + 1u];
        out_xmm = wscr.live_xmm[i + 1u];
        out_fl  = wscr.live_fl[i + 1u];
    }
}

__device__ inline void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u; // preserve %gs/%fs segment bits (4..5)
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_JMP || op == IR_JCC || (op == IR_LEA && ops[i].r2 == 255u)) {
            uint32_t tgt = (uint32_t)ops[i].imm;
            if (tgt < n) atomicOr((uint32_t*)((uintptr_t)&ops[tgt] & ~3ULL),
                                  1u << ((((uintptr_t)&ops[tgt].flags) & 3u) * 8u));
        }
    }
    __syncwarp();
}

__device__ inline bool func_has_opt_hazards(const IrOp* ops, uint32_t n, const TuEnv& env, uint32_t lane) {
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

__device__ inline void normalize_prologue_op(IrOp* ops, uint32_t n, uint32_t lane) {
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

// ============================================================
// Negative-[RBP + disp] Slot Table & Overlap Classification
// ============================================================
__device__ inline int slot_ht_find(const LoopTcoWarpSmem& sm, int32_t d) {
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
    const IrOp* ops, uint32_t n, uint32_t lane, LoopTcoWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]        = 0;
        sm.ht_ls[s]          = 0u;
        sm.ht_meta[s]        = 0u;
        sm.ht_width[s]       = 0u;
        sm.ht_flags[s]       = 0u;
        sm.ht_loads[s]       = 0u;
        sm.ht_stores[s]      = 0u;
        sm.ht_loop_stores[s] = 0u;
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
                    ls_inc = 0x00020002u;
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
        uint16_t ld_cnt = (uint16_t)(ls & 0xFFFFu);
        uint16_t st_cnt = (uint16_t)(ls >> 16);
        if (st_cnt > 1u) fl |= 8u;
        sm.ht_width[s]  = w;
        sm.ht_flags[s]  = fl;
        sm.ht_loads[s]  = ld_cnt;
        sm.ht_stores[s] = st_cnt;
    }
    __syncwarp();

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

__device__ __noinline__ void recount_rbp_slot_uses(
    const IrOp* ops, uint32_t n, uint32_t lane, LoopTcoWarpSmem& sm)
{
    if (sm.ht_ovf != 0u || sm.ht_count == 0u) return;
    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        sm.ht_ls[s] = 0u;
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
        if ((o.r1 != RBP && o.r2 != RBP) || (int32_t)(int64_t)o.imm >= 0) continue;
        int32_t d = (int32_t)(int64_t)o.imm;
        uint8_t w = 0u; bool is_xmm = false;
        if (is_mem_load_op(o.op, w, is_xmm) && o.r2 == RBP) {
            int s = slot_ht_find(sm, d);
            if (s >= 0) atomicAdd(&sm.ht_ls[s], 1u);
        } else if (is_mem_store_op(o.op, w, is_xmm) && o.r1 == RBP) {
            int s = slot_ht_find(sm, d);
            if (s >= 0) atomicAdd(&sm.ht_ls[s], 1u << 16);
        }
    }
    __syncwarp();
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        uint32_t ls = sm.ht_ls[s];
        sm.ht_loads[s]  = (uint16_t)(ls & 0xFFFFu);
        sm.ht_stores[s] = (uint16_t)(ls >> 16);
    }
    __syncwarp();
}

__device__ __noinline__ uint32_t compact_nops_and_thread_jumps(
    IrOp* ops, uint32_t n, uint32_t lane, LoopTcoScratch& wscr, uint32_t* loc = nullptr)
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
            wscr.idx_map[i] = (uint16_t)pos;
            if (live) {
                lo.flags &= 0x30u;
                wscr.buf[pos] = lo;
            }
        }
        out_p += (uint32_t)__popc(m);
    }
    if (lane == 0u) wscr.idx_map[n] = (uint16_t)out_p;
    __syncwarp();

    uint32_t new_n = out_p;
    if (new_n >= 3u && new_n <= n) {
        uint32_t my_ft = 0u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            uint8_t kop = wscr.buf[k].op;
            if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && wscr.buf[k].r2 == 255u)) {
                uint32_t t  = (uint32_t)wscr.buf[k].imm;
                uint32_t nt = (t <= n) ? (uint32_t)wscr.idx_map[t] : new_n;
                if (nt >= new_n) nt = new_n - 1u;
                wscr.buf[k].imm = (uint64_t)nt;
                if (kop == IR_JMP && nt == k + 1u) my_ft = 1u;
            }
        }
        __syncwarp();
        uint32_t has_ft = __any_sync(0xFFFFFFFFu, my_ft != 0u);
        for (uint32_t k = lane; k < new_n; k += 32u) {
            IrOp o = wscr.buf[k];
            uint8_t kop = o.op;
            if (kop == IR_JMP || kop == IR_JCC) {
                uint32_t nt = (uint32_t)o.imm;
                for (int hop = 0; hop < 4; hop++) {
                    if (nt < new_n && wscr.buf[nt].op == IR_JMP) {
                        uint32_t t2 = (uint32_t)wscr.buf[nt].imm;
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
        if (loc) arch_d::ir_loc_compact_inplace(loc, n, new_n, wscr.idx_map, lane);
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
                    wscr.idx_map[i] = (uint16_t)pos;
                    if (live) wscr.buf[pos] = lo;
                }
                out2 += (uint32_t)__popc(m);
            }
            if (lane == 0u) wscr.idx_map[new_n] = (uint16_t)out2;
            __syncwarp();
            if (out2 >= 3u && out2 < new_n) {
                for (uint32_t k = lane; k < out2; k += 32u) {
                    IrOp o = wscr.buf[k];
                    uint8_t kop = o.op;
                    if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && o.r2 == 255u)) {
                        uint32_t t  = (uint32_t)o.imm;
                        uint32_t nt = (t <= new_n) ? (uint32_t)wscr.idx_map[t] : out2;
                        if (nt >= out2) nt = out2 - 1u;
                        o.imm = (uint64_t)nt;
                    }
                    ops[k] = o;
                }
                __syncwarp();
                if (loc) arch_d::ir_loc_compact_inplace(loc, new_n, out2, wscr.idx_map, lane);
                new_n = out2;
            }
        }
        refresh_branch_targets(ops, new_n, lane);
        return new_n;
    }
    return n;
}

__device__ __noinline__ void sweep_dead_pure_defs(
    IrOp* ops, uint32_t n, uint32_t lane, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr, uint16_t ret_gp, bool use_fast = true)
{
    compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp& o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP) continue;

        if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 == o.r2) {
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
            continue;
        }

        uint16_t gd  = wscr.op_gd[i];
        uint16_t xd  = wscr.op_xd[i];
        uint8_t  flm = wscr.op_fl[i];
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
        get_live_out(ops, i, n, wscr, ret_gp, og, ox, ofl);
        if ((gd & og) == 0u && (xd & ox) == 0u && (!wf || ofl == 0u)) {
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
        }
    }
    __syncwarp();
}

// ============================================================
// PART 1: Escape-Safe Self Tail-Call Elimination (TCO)
// ============================================================
__device__ inline bool check_return_ext_matches(uint8_t op, uint8_t ret_kind) {
    if (op == IR_MOVSXD_RR && (ret_kind == TY_I32 || ret_kind == TY_ENUM)) return true;
    if (op == IR_MOV_RR32  && ret_kind == TY_U32) return true;
    if (op == IR_MOVSX_RR16 && ret_kind == TY_I16) return true;
    if (op == IR_MOVZX_RR16 && ret_kind == TY_U16) return true;
    if (op == IR_MOVSX_RR8  && ret_kind == TY_I8) return true;
    if (op == IR_MOVZX_RR8  && (ret_kind == TY_U8 || ret_kind == TY_BOOL)) return true;
    return false;
}

__device__ __noinline__ bool run_self_tco(
    IrOp* ops, uint32_t n, uint32_t lane,
    const FuncJob& fj, const TuEnv& env, const IrFuncMeta& fm,
    LoopTcoScratch& wscr, bool use_fast = true)
{
    if (n < 8u || fm.used_callee_mask != 0u) return false;
    if (fj.sym_id >= env.num_syms) return false;
    const SymRec& sym = env.syms[fj.sym_id];
    uint32_t tid = (fj.type_id != 0u && fj.type_id < env.max_types) ? fj.type_id : sym.type_id;
    if (tid >= env.max_types || env.types[tid].kind != TY_FUNC || env.types[tid].is_variadic != 0u) return false;
    uint32_t rtid = env.types[tid].base;
    if (rtid >= env.max_types) return false;
    uint8_t rkind = env.types[rtid].kind;
    // Reject hidden sret pointer returns (`TY_STRUCT`/`TY_UNION`) and unknown large returns
    if (rkind == TY_STRUCT || rkind == TY_UNION || rkind == TY_ARRAY || rkind == TY_VA_LIST) return false;
    if (rkind != TY_VOID && env.types[rtid].size > 16u) return false;

    // Require standard prologue with 0 stack parameters (`ops[2].r2 == 0`) and <= 16B alignment (`ops[2].aux <= 16`)
    if (ops[0].op != IR_PUSH || ops[0].r1 != RBP ||
        ops[1].op != IR_MOV_RR64 || ops[1].r1 != RBP || ops[1].r2 != RSP ||
        ops[2].op != IR_PROLOGUE_SUB_RSP || ops[2].r2 != 0u || ops[2].aux > 16u) {
        return false;
    }

    // Parallel scan: verify >= 1 tail-position self-call AND ZERO `IR_LEA` with `r2 == RBP`!
    uint32_t my_self = 0u, my_bad = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_CALL_SYM && (uint32_t)o.imm == fj.sym_id && i >= 3u) {
            if (!use_fast) {
                my_self = 1u;
            } else {
                uint32_t q = i + 1u;
                if (q < n && !(ops[q].flags & 1u) &&
                    ops[q].op == IR_MOV_RM64 && ops[q].r1 == RSP && ops[q].r2 == RSP && (int64_t)ops[q].imm == 0LL) {
                    q = i + 2u;
                }
                uint32_t hops = 0u;
                while (q < n && hops < 32u) {
                    hops++;
                    const IrOp qo = ops[q];
                    uint8_t qop = qo.op;
                    if (qop == IR_NOP) { q++; continue; }
                    if (qop == IR_JMP) { q = (uint32_t)qo.imm; continue; }
                    if ((qop == IR_MOV_RR64 || qop == IR_MOVSD_RR || qop == IR_MOVSS_RR) && qo.r1 == qo.r2) { q++; continue; }
                    if (qo.r1 == RAX && qo.r2 == RAX && check_return_ext_matches(qop, rkind)) { q++; continue; }
                    if (qop == IR_LEAVE && qo.aux <= 16u && q + 1u < n && ops[q + 1u].op == IR_RET) { my_self = 1u; break; }
                    break;
                }
            }
        }
        if (op == IR_LEA && o.r2 == RBP) my_bad = 1u;
        if (op == IR_LEAVE && o.aux > 16u) my_bad = 1u;
    }
    if (!__any_sync(0xFFFFFFFFu, my_self != 0u) || __any_sync(0xFFFFFFFFu, my_bad != 0u)) return false;

    uint32_t changed = 0u;
    if (lane == 0u) {
        // Verify exact CFG-consistent stack balance across `[3 .. n)` so we know `sp_depth == 0` at every tail call!
        for (uint32_t i = 0u; i <= n; i++) wscr.sp_arr[i] = -1;
        int32_t sp_depth = 0;
        bool reachable = true;
        bool in_call_wrap = false;
        int32_t wrap_saved_sp = 0;
        bool stack_ok = true;

        for (uint32_t i = 3u; i < n && stack_ok; i++) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) {
                if (in_call_wrap) { stack_ok = false; break; }
                if (reachable) {
                    int32_t sq = sp_depth >> 3;
                    if (sq < 0 || sq > 64) { stack_ok = false; break; }
                    if (wscr.sp_arr[i] >= 0 && wscr.sp_arr[i] != (int8_t)sq) { stack_ok = false; break; }
                    wscr.sp_arr[i] = (int8_t)sq;
                } else if (wscr.sp_arr[i] >= 0) {
                    sp_depth = (int32_t)wscr.sp_arr[i] * 8;
                    reachable = true;
                }
            } else if (wscr.sp_arr[i] >= 0 && !reachable) {
                sp_depth = (int32_t)wscr.sp_arr[i] * 8;
                reachable = true;
            }
            if (!reachable) continue;
            if (op == IR_NOP) continue;

            // Record stack depth before instruction
            if (sp_depth < 0 || (sp_depth & 7) != 0 || (sp_depth >> 3) > 64) { stack_ok = false; break; }
            wscr.sp_arr[i] = (int8_t)(sp_depth >> 3);

            // Detect 4-op 16B alignment call wrapper
            if (!in_call_wrap && i + 3u < n &&
                op == IR_MOV_RR64 && o.r1 == R11 && o.r2 == RSP &&
                !(ops[i+1].flags & 1u) && !(ops[i+2].flags & 1u) && !(ops[i+3].flags & 1u) &&
                ops[i+1].op == IR_SUB_RI64 && ops[i+1].r1 == RSP && (int64_t)ops[i+1].imm == 16LL &&
                ops[i+2].op == IR_AND_RI64 && ops[i+2].r1 == RSP && ops[i+2].imm == 0xFFFFFFFFFFFFFFF0ULL &&
                ops[i+3].op == IR_MOV_MR64 && ops[i+3].r1 == RSP && ops[i+3].r2 == R11 && (int64_t)ops[i+3].imm == 0LL)
            {
                in_call_wrap = true;
                wrap_saved_sp = sp_depth;
                i += 3u;
                continue;
            }
            if (in_call_wrap && op == IR_MOV_RM64 && o.r1 == RSP && o.r2 == RSP && (int64_t)o.imm == 0LL) {
                in_call_wrap = false;
                sp_depth = wrap_saved_sp;
                continue;
            }
            if (op == IR_PUSH) {
                sp_depth += 8;
            } else if (op == IR_POP) {
                sp_depth -= 8;
                if (sp_depth < 0) stack_ok = false;
            } else if (op == IR_SUB_RI64 && o.r1 == RSP) {
                int64_t d = (int64_t)o.imm;
                if (d < 0 || (d & 7) != 0 || d > 512) stack_ok = false;
                else sp_depth += (int32_t)d;
            } else if (op == IR_ADD_RI64 && o.r1 == RSP) {
                int64_t d = (int64_t)o.imm;
                if (d < 0 || (d & 7) != 0 || sp_depth < (int32_t)d) stack_ok = false;
                else sp_depth -= (int32_t)d;
            } else if (op == IR_JMP) {
                if (in_call_wrap) { stack_ok = false; break; }
                uint32_t t = (uint32_t)o.imm;
                int32_t sq = sp_depth >> 3;
                if (t < n) {
                    if (wscr.sp_arr[t] >= 0 && wscr.sp_arr[t] != (int8_t)sq) stack_ok = false;
                    else wscr.sp_arr[t] = (int8_t)sq;
                }
                reachable = false;
            } else if (op == IR_JCC) {
                if (in_call_wrap) { stack_ok = false; break; }
                uint32_t t = (uint32_t)o.imm;
                int32_t sq = sp_depth >> 3;
                if (t < n) {
                    if (wscr.sp_arr[t] >= 0 && wscr.sp_arr[t] != (int8_t)sq) stack_ok = false;
                    else wscr.sp_arr[t] = (int8_t)sq;
                }
            } else if (op == IR_LEAVE || op == IR_RET || op == IR_UD2) {
                if (in_call_wrap) { stack_ok = false; break; }
                reachable = false;
            } else {
                OpEffects ef = use_fast ? ir_op_reg_effects_lut(o) : ir_op_reg_effects_pod(o);
                if (ef.gd & (1u << RSP)) stack_ok = false;
            }
        }

        if (stack_ok) {
            for (uint32_t c = 3u; c < n; c++) {
                if (ops[c].op != IR_CALL_SYM || (uint32_t)ops[c].imm != fj.sym_id) continue;

                // 1. Check whether `c` is wrapped by the standard 16B alignment wrapper
                bool has_wrap = false;
                uint32_t wrap_start = c;
                uint32_t after_call = c + 1u;

                if (c + 1u < n && !(ops[c + 1u].flags & 1u) &&
                    ops[c + 1u].op == IR_MOV_RM64 && ops[c + 1u].r1 == RSP && ops[c + 1u].r2 == RSP &&
                    (int64_t)ops[c + 1u].imm == 0LL)
                {
                    // Scan backwards from `c - 1` across arg setup ops (none may read/write RSP or have flags&1!)
                    bool found_w = false;
                    int32_t p = (int32_t)c - 1;
                    while (p >= 6) {
                        if (ops[p].flags & 1u) break;
                        // Check if `[p-3 .. p]` is the 4-op wrapper
                        if (ops[p - 3].op == IR_MOV_RR64 && ops[p - 3].r1 == R11 && ops[p - 3].r2 == RSP &&
                            !(ops[p - 2].flags & 1u) && !(ops[p - 1].flags & 1u) && !(ops[p].flags & 1u) &&
                            ops[p - 2].op == IR_SUB_RI64 && ops[p - 2].r1 == RSP && (int64_t)ops[p - 2].imm == 16LL &&
                            ops[p - 1].op == IR_AND_RI64 && ops[p - 1].r1 == RSP && ops[p - 1].imm == 0xFFFFFFFFFFFFFFF0ULL &&
                            ops[p].op == IR_MOV_MR64 && ops[p].r1 == RSP && ops[p].r2 == R11 && (int64_t)ops[p].imm == 0LL)
                        {
                            wrap_start = (uint32_t)(p - 3);
                            has_wrap = true;
                            found_w = true;
                            break;
                        }
                        // Arg setup op must not touch RSP or control flow
                        uint8_t pop = ops[p].op;
                        if (pop == IR_JMP || pop == IR_JCC || pop == IR_CALL_SYM || pop == IR_CALL_R64 ||
                            pop == IR_LEAVE || pop == IR_RET || pop == IR_PUSH || pop == IR_POP) break;
                        OpEffects ef = use_fast ? ir_op_reg_effects_lut(ops[p]) : ir_op_reg_effects_pod(ops[p]);
                        if ((ef.gu | ef.gd) & (1u << RSP)) break;
                        p--;
                    }
                    if (!found_w) continue;
                    after_call = c + 2u;
                } else {
                    // Unwrapped call: check sp_depth == 0 right at `c`
                    if (wscr.sp_arr[c] != 0) continue;
                }

                // Verify stack depth right at `wrap_start` is 0!
                if (wscr.sp_arr[wrap_start] != 0) continue;
                // Also verify `ops[c]` itself isn't targeted if we're removing wrapper? Wait: if `ops[c].flags & 1`
                // while `has_wrap`, someone jumped straight to `c` without the wrapper -> bail!
                if (has_wrap && (ops[c].flags & 1u)) continue;

                // 2. Verify strict tail position starting at `after_call`!
                uint32_t q = after_call;
                uint32_t hops = 0u;
                bool is_tail = false;
                while (q < n && hops < 32u) {
                    hops++;
                    const IrOp qo = ops[q];
                    uint8_t qop = qo.op;
                    if (qop == IR_NOP) { q++; continue; }
                    if (qop == IR_JMP) { q = (uint32_t)qo.imm; continue; }
                    if ((qop == IR_MOV_RR64 || qop == IR_MOVSD_RR || qop == IR_MOVSS_RR) && qo.r1 == qo.r2) {
                        q++; continue;
                    }
                    if (qo.r1 == RAX && qo.r2 == RAX && check_return_ext_matches(qop, rkind)) {
                        q++; continue;
                    }
                    if (qop == IR_LEAVE && qo.aux <= 16u && q + 1u < n && ops[q + 1u].op == IR_RET) {
                        is_tail = true;
                        break;
                    }
                    break;
                }
                if (!is_tail) continue;

                // 3. Transform self tail-call into `IR_JMP 3`!
                if (has_wrap) {
                    uint8_t wfl = (uint8_t)(ops[wrap_start].flags & 1u);
                    ops[wrap_start]      = {IR_NOP, 0, 0, wfl, 0u, 0ULL};
                    ops[wrap_start + 1u] = {IR_NOP, 0, 0, 0u,  0u, 0ULL};
                    ops[wrap_start + 2u] = {IR_NOP, 0, 0, 0u,  0u, 0ULL};
                    ops[wrap_start + 3u] = {IR_NOP, 0, 0, 0u,  0u, 0ULL};
                    ops[c + 1u]          = {IR_NOP, 0, 0, 0u,  0u, 0ULL};
                }
                ops[c] = {IR_JMP, 0, 0, (uint8_t)(ops[c].flags & 1u), 0u, 3ULL};
                changed = 1u;
            }
        }
    }
    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    if (changed != 0u) {
        refresh_branch_targets(ops, n, lane);
    }
    return changed != 0u;
}

// ============================================================
// PART 2: Bitwise Rotate (`IR_ROL_*`/`IR_ROR_*`) + GP Push/Pop + Scaled `IR_LEA_SIB` Combiner
// ============================================================
__device__ __forceinline__ bool is_simple_load_to_rax(const IrOp& o) {
    if (o.r1 != RAX || (o.flags & 0x30u) != 0u) return false;
    if (o.op == IR_MOV_RR32 || o.op == IR_MOV_RR64) return (o.r2 < 16u && o.r2 != RAX && o.r2 != RSP);
    if (o.op == IR_MOV_RM32 || o.op == IR_MOV_RM64) return (o.r2 == RBP && (int32_t)(int64_t)o.imm < 0);
    return false;
}

__device__ __forceinline__ bool same_simple_load(const IrOp& a, const IrOp& b) {
    return a.op == b.op && a.r1 == b.r1 && a.r2 == b.r2 && a.imm == b.imm &&
           (a.flags & 0x30u) == 0u && (b.flags & 0x30u) == 0u;
}

__device__ __forceinline__ bool is_load_32_zext(const IrOp& o) {
    return o.op == IR_MOV_RR32 || o.op == IR_MOV_RM32 ||
           o.op == IR_MOVZX_RM8 || o.op == IR_MOVZX_RM16 ||
           o.op == IR_MOVZX_RR8 || o.op == IR_MOVZX_RR16;
}

__device__ inline bool rbp_disp_overlaps_lea(const LoopTcoWarpSmem& sm, int32_t d, int32_t w) {
    if (sm.lea_ovf != 0u) return true;
    for (uint32_t l = 0u; l < sm.n_leas; l++) {
        int32_t ld = sm.lea_disp[l];
        int32_t ls = sm.lea_span[l];
        if (d < ld + ls && ld < d + w) return true;
    }
    return false;
}

__device__ __noinline__ bool run_rotate_combiner(
    IrOp* ops, uint32_t n, uint32_t lane,
    LoopTcoWarpSmem& sm, LoopTcoScratch& wscr, uint16_t ret_gp, bool& io_slots_valid, bool use_fast = true)
{
    // Fast 32-lane pre-filter: a rotate requires BOTH a left shift, a right shift, AND an OR/XOR combiner!
    // Bit 3 tracks whether Pattern R1's exact 22-op variable-shift sequence can match (when use_fast).
    // Bit 4 tracks whether Pattern R2's exact `SHL_I/SHR_I RAX, k -> PUSH RAX / MOV_RR64 rsave, RAX` can match!
    uint32_t my_bits = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_SHL_I64 || op == IR_SHL_I32) {
            my_bits |= 1u;
            if (use_fast && o.r1 == RAX && o.r2 >= 1u && o.r2 <= 63u) {
                uint32_t q = i + 1u;
                while (q < n && !(ops[q].flags & 1u) &&
                       (ops[q].op == IR_NOP || (ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX))) q++;
                if (q < n && !(ops[q].flags & 1u) &&
                    ((ops[q].op == IR_PUSH && ops[q].r1 == RAX) ||
                     (ops[q].op == IR_MOV_RR64 && ops[q].r2 == RAX && ops[q].r1 < 16u &&
                      ops[q].r1 != RAX && ops[q].r1 != RCX && ops[q].r1 != RSP && ops[q].r1 != RBP))) {
                    my_bits |= 16u;
                }
            }
        } else if (op == IR_SHL_CL64 || op == IR_SHL_CL32) {
            my_bits |= 1u;
            if (!use_fast) my_bits |= 8u;
            else if (i >= 6u && i + 15u < n && ops[i + 1u].op == IR_PUSH && ops[i + 1u].r1 == RAX &&
                     ops[i + 9u].op == IR_POP && ops[i + 9u].r1 == RCX &&
                     ops[i + 14u].op == IR_POP && ops[i + 14u].r1 == RCX) {
                my_bits |= 8u;
            }
        } else if (op == IR_SHR_I64 || op == IR_SHR_I32) {
            my_bits |= 2u;
            if (use_fast && o.r1 == RAX && o.r2 >= 1u && o.r2 <= 63u) {
                uint32_t q = i + 1u;
                while (q < n && !(ops[q].flags & 1u) &&
                       (ops[q].op == IR_NOP || (ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX))) q++;
                if (q < n && !(ops[q].flags & 1u) &&
                    ((ops[q].op == IR_PUSH && ops[q].r1 == RAX) ||
                     (ops[q].op == IR_MOV_RR64 && ops[q].r2 == RAX && ops[q].r1 < 16u &&
                      ops[q].r1 != RAX && ops[q].r1 != RCX && ops[q].r1 != RSP && ops[q].r1 != RBP))) {
                    my_bits |= 16u;
                }
            }
        } else if (op == IR_SHR_CL64 || op == IR_SHR_CL32) {
            my_bits |= 2u;
            if (!use_fast) my_bits |= 8u;
            else if (i >= 6u && i + 15u < n && ops[i + 1u].op == IR_PUSH && ops[i + 1u].r1 == RAX &&
                     ops[i + 9u].op == IR_POP && ops[i + 9u].r1 == RCX &&
                     ops[i + 14u].op == IR_POP && ops[i + 14u].r1 == RCX) {
                my_bits |= 8u;
            }
        } else if (op == IR_OR_RR32 || op == IR_OR_RR64 || op == IR_XOR_RR32 || op == IR_XOR_RR64) {
            my_bits |= 4u;
        }
    }
    for (int off = 16; off > 0; off >>= 1) my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, off);
    if ((my_bits & 7u) != 7u) return false;
    bool has_var_shift = ((my_bits & 8u) != 0u);
    if (use_fast && !has_var_shift && (my_bits & 16u) == 0u) return false;

    if (has_var_shift && !io_slots_valid) { classify_rbp_slots(ops, n, lane, sm); io_slots_valid = true; }
    compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
    uint32_t changed = 0u;

    // Fast 32-lane warp-ballot path for constant-count rotates (Pattern R2 only — skips `update_consts` & all non-shift ops!)
    if (!has_var_shift) {
        uint32_t skip_until = 0u;
        for (uint32_t base = 0u; base < n; base += 32u) {
            uint32_t idx_l = base + lane;
            bool cand = false;
            if (idx_l < n) {
                const IrOp o = ops[idx_l];
                uint8_t op = o.op;
                cand = ((op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SHL_I32 || op == IR_SHR_I32) &&
                        o.r1 == RAX && o.r2 >= 1u && o.r2 <= 63u);
            }
            uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
            if (m == 0u) continue;
            if (lane == 0u) {
                while (m) {
                    int bit = __ffs(m) - 1;
                    m &= (m - 1u);
                    uint32_t i = base + (uint32_t)bit;
                    if (i < skip_until) continue;
                    uint8_t op = ops[i].op;
                    if (!((op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SHL_I32 || op == IR_SHR_I32) &&
                          ops[i].r1 == RAX && ops[i].r2 >= 1u && ops[i].r2 <= 63u)) continue;

                    bool sh1_left = (op == IR_SHL_I64 || op == IR_SHL_I32);
                    uint8_t k1 = ops[i].r2;

                    int32_t src_idx = -1;
                    bool src_zext32 = (op == IR_SHL_I32 || op == IR_SHR_I32);
                    bool src_is_store = false;
                    if (!(ops[i].flags & 1u) && i >= 1u) {
                        int32_t p = (int32_t)i - 1;
                        while (p >= 0) {
                            if (ops[p].op == IR_NOP) {
                                if (ops[p].flags & 1u) { p = -1; break; }
                                p--;
                                continue;
                            }
                            if (ops[p].op == IR_MOV_RR32 && ops[p].r1 == RAX && ops[p].r2 == RAX) {
                                src_zext32 = true;
                                if (ops[p].flags & 1u) { p = -1; break; }
                                p--;
                                continue;
                            }
                            break;
                        }
                        if (p >= 0) {
                            const IrOp po = ops[p];
                            if (is_simple_load_to_rax(po)) {
                                src_idx = p;
                                if (is_load_32_zext(po)) src_zext32 = true;
                            } else if ((po.op == IR_MOV_MR32 || po.op == IR_MOV_MR64) &&
                                       po.r1 == RBP && po.r2 == RAX && (po.flags & 0x30u) == 0u &&
                                       (int32_t)(int64_t)po.imm < 0) {
                                src_idx = p;
                                src_is_store = true;
                                if (po.op == IR_MOV_MR32) src_zext32 = true;
                            }
                        }
                    }

                    if (src_idx < 0) continue;
                    uint32_t q = i + 1u;
                    bool ok_fwd = true;
                    auto skip_nops_same_bb = [&]() {
                        while (q < n && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
                    };
                    skip_nops_same_bb();

                    bool sh1_trunc32 = (op == IR_SHL_I32 || op == IR_SHR_I32);
                    if (q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        sh1_trunc32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    bool used_push = false;
                    uint8_t rsave = 255u;
                    if (q < n && !(ops[q].flags & 1u)) {
                        if (ops[q].op == IR_PUSH && ops[q].r1 == RAX) {
                            used_push = true;
                            q++;
                        } else if (ops[q].op == IR_MOV_RR64 && ops[q].r2 == RAX &&
                                   ops[q].r1 < 16u && ops[q].r1 != RAX && ops[q].r1 != RCX &&
                                   ops[q].r1 != RSP && ops[q].r1 != RBP) {
                            rsave = ops[q].r1;
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    bool x2_zext32 = false;
                    if (ok_fwd && q < n && !(ops[q].flags & 1u)) {
                        const IrOp so = ops[src_idx];
                        const IrOp qo = ops[q];
                        bool matched_reload = false;
                        if (!src_is_store) {
                            if (same_simple_load(so, qo) &&
                                !((so.op == IR_MOV_RR32 || so.op == IR_MOV_RR64) && so.r2 == rsave)) {
                                matched_reload = true;
                                if (is_load_32_zext(qo)) x2_zext32 = true;
                            }
                        } else {
                            if ((qo.flags & 0x30u) == 0u && qo.r1 == RAX && qo.r2 == RBP && qo.imm == so.imm &&
                                ((so.op == IR_MOV_MR32 && qo.op == IR_MOV_RM32) ||
                                 (so.op == IR_MOV_MR64 && qo.op == IR_MOV_RM64))) {
                                matched_reload = true;
                                if (qo.op == IR_MOV_RM32) x2_zext32 = true;
                            }
                        }
                        if (matched_reload) q++;
                        else ok_fwd = false;
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        x2_zext32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    uint8_t k2 = 0u;
                    bool sh2_trunc32 = false;
                    if (ok_fwd && q < n && !(ops[q].flags & 1u) && ops[q].r1 == RAX) {
                        uint8_t op2 = ops[q].op;
                        if (sh1_left && (op2 == IR_SHR_I64 || op2 == IR_SHR_I32)) {
                            k2 = ops[q].r2;
                            if (op2 == IR_SHR_I32) { x2_zext32 = true; sh2_trunc32 = true; }
                            q++;
                        } else if (!sh1_left && (op2 == IR_SHL_I64 || op2 == IR_SHL_I32)) {
                            k2 = ops[q].r2;
                            if (op2 == IR_SHL_I32) sh2_trunc32 = true;
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        sh2_trunc32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    if (ok_fwd && q < n && !(ops[q].flags & 1u)) {
                        if (used_push && ops[q].op == IR_POP && ops[q].r1 == RCX) {
                            q++;
                        } else if (!used_push && ops[q].op == IR_MOV_RR64 && ops[q].r1 == RCX && ops[q].r2 == rsave) {
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].r1 == RAX && ops[q].r2 == RCX)
                    {
                        uint8_t cmb = ops[q].op;
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, q, n, wscr, ret_gp, og, ox, ofl);
                        uint16_t dead_mask = (uint16_t)((1u << RCX) | (used_push ? 0u : (1u << rsave)));

                        if ((og & dead_mask) == 0u && ofl == 0u) {
                            uint8_t k_shl = sh1_left ? k1 : k2;
                            bool emit_ok = false;
                            uint8_t emit_op = 0u;

                            if ((uint32_t)k1 + (uint32_t)k2 == 32u && k1 >= 1u && k1 <= 31u && k2 >= 1u && k2 <= 31u) {
                                bool shr_input_zext32 = sh1_left ? x2_zext32 : src_zext32;
                                bool shl_out_trunc32  = sh1_left ? sh1_trunc32 : sh2_trunc32;
                                bool cmb_is_32 = (cmb == IR_OR_RR32 || cmb == IR_XOR_RR32);
                                bool cmb_is_64 = (cmb == IR_OR_RR64 || cmb == IR_XOR_RR64);
                                if (shr_input_zext32 && (cmb_is_32 || (cmb_is_64 && shl_out_trunc32))) {
                                    emit_ok = true;
                                    emit_op = IR_ROL_I32;
                                }
                            } else if ((uint32_t)k1 + (uint32_t)k2 == 64u && k1 >= 1u && k1 <= 63u && k2 >= 1u && k2 <= 63u) {
                                if ((cmb == IR_OR_RR64 || cmb == IR_XOR_RR64) &&
                                    !sh1_trunc32 && !sh2_trunc32 &&
                                    (op == IR_SHL_I64 || op == IR_SHR_I64)) {
                                    emit_ok = true;
                                    emit_op = IR_ROL_I64;
                                }
                            }

                            if (emit_ok) {
                                uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                                ops[i] = {emit_op, RAX, k_shl, fl, 0u, 0ULL};
                                for (uint32_t k = i + 1u; k <= q; k++) {
                                    ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                }
                                changed = 1u;
                                skip_until = q + 1u;
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
        changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
        return changed != 0u;
    }

    if (lane == 0u) {
        uint64_t* reg_cval   = wscr.reg_cval;
        uint8_t*  reg_cknown = wscr.reg_cknown;
        int32_t*  t_disp     = wscr.t_disp;
        uint64_t* t_val      = wscr.t_val;
        uint8_t*  t_w        = wscr.t_w;
        uint8_t   c_epoch    = 1u;
        for (uint32_t s = 0u; s < SLOT_HT_CAP; s++) wscr.slot_cknown[s] = 0u;
        auto reset_consts = [&]() {
            #pragma unroll
            for (int r = 0; r < 16; r++) { reg_cval[r] = 0ULL; reg_cknown[r] = 0u; }
            #pragma unroll
            for (int k = 0; k < 4; k++) { t_disp[k] = 0; t_val[k] = 0ULL; t_w[k] = 0u; }
            c_epoch++;
            if (c_epoch == 0u) {
                for (uint32_t s = 0u; s < SLOT_HT_CAP; s++) wscr.slot_cknown[s] = 0u;
                c_epoch = 1u;
            }
        };
        reset_consts();

        auto query_load_const = [&](const IrOp& lo, uint64_t& out_v) -> bool {
            if (lo.op == IR_MOV_RR32 || lo.op == IR_MOV_RR64) {
                if (lo.r2 < 16u && reg_cknown[lo.r2]) {
                    out_v = (lo.op == IR_MOV_RR32) ? (uint64_t)(uint32_t)reg_cval[lo.r2] : reg_cval[lo.r2];
                    return true;
                }
            } else if ((lo.op == IR_MOV_RM32 || lo.op == IR_MOV_RM64) && lo.r2 == RBP) {
                int32_t d = (int32_t)(int64_t)lo.imm;
                uint8_t w = (lo.op == IR_MOV_RM32) ? 4u : 8u;
                for (int k = 0; k < 4; k++) {
                    if (t_w[k] == w && t_disp[k] == d) {
                        out_v = t_val[k];
                        return true;
                    }
                }
                if (sm.ht_ovf == 0u) {
                    int s = slot_ht_find(sm, d);
                    if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && wscr.slot_cknown[s] == c_epoch) {
                        out_v = (lo.op == IR_MOV_RM32) ? (uint64_t)(uint32_t)wscr.slot_cval[s] : wscr.slot_cval[s];
                        return true;
                    }
                }
            }
            return false;
        };

        auto update_consts = [&](uint32_t idx_op, const IrOp& o) {
            uint8_t op = o.op;
            if (op == IR_NOP) return;
            if (op == IR_JMP || op == IR_JCC || op == IR_CALL_SYM || op == IR_CALL_R64 ||
                op == IR_LEAVE || op == IR_RET || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                reset_consts();
                return;
            }
            if ((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o.r1 < 16u) {
                reg_cknown[o.r1] = 1u;
                reg_cval[o.r1]   = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                return;
            }
            if ((op == IR_MOV_RR64 || op == IR_MOV_RR32) && o.r1 < 16u && o.r2 < 16u) {
                if (reg_cknown[o.r2]) {
                    reg_cknown[o.r1] = 1u;
                    reg_cval[o.r1]   = (op == IR_MOV_RR32) ? (uint64_t)(uint32_t)reg_cval[o.r2] : reg_cval[o.r2];
                } else {
                    reg_cknown[o.r1] = 0u;
                }
                return;
            }
            uint8_t mw = 0u; bool mxmm = false;
            if (is_mem_store_op(op, mw, mxmm) && (o.flags & 0x30u) == 0u) {
                if (o.r1 == RBP && (int32_t)(int64_t)o.imm < 0) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    for (int k = 0; k < 4; k++) {
                        if (t_w[k] != 0u && d < t_disp[k] + (int32_t)t_w[k] && t_disp[k] < d + (int32_t)mw) {
                            t_w[k] = 0u;
                        }
                    }
                    if (!mxmm && (op == IR_MOV_MR64 || op == IR_MOV_MR32) &&
                        o.r2 < 16u && reg_cknown[o.r2] && !rbp_disp_overlaps_lea(sm, d, (int32_t)mw)) {
                        int slot_t = 0;
                        for (int k = 0; k < 4; k++) { if (t_w[k] == 0u) { slot_t = k; break; } }
                        t_disp[slot_t] = d;
                        t_w[slot_t]    = mw;
                        t_val[slot_t]  = (mw == 4u) ? (uint64_t)(uint32_t)reg_cval[o.r2] : reg_cval[o.r2];
                    }
                    if (sm.ht_ovf == 0u) {
                        int s = slot_ht_find(sm, d);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                            if (!mxmm && (op == IR_MOV_MR64 || op == IR_MOV_MR32) && o.r2 < 16u && reg_cknown[o.r2]) {
                                wscr.slot_cknown[s] = c_epoch;
                                wscr.slot_cval[s]   = (mw == 4u) ? (uint64_t)(uint32_t)reg_cval[o.r2] : reg_cval[o.r2];
                            } else {
                                wscr.slot_cknown[s] = 0u;
                            }
                        }
                    }
                }
                return;
            }
            if ((op == IR_MOV_RM64 || op == IR_MOV_RM32) && o.r2 == RBP && (o.flags & 0x30u) == 0u && o.r1 < 16u) {
                uint64_t cv = 0ULL;
                if (query_load_const(o, cv)) {
                    reg_cknown[o.r1] = 1u;
                    reg_cval[o.r1]   = cv;
                    return;
                }
            }
            uint16_t gd = wscr.op_gd[idx_op];
            while (gd != 0u) {
                int b = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                reg_cknown[b] = 0u;
            }
        };

        for (uint32_t i = 0u; i < n; i++) {
            if (ops[i].flags & 1u) reset_consts();
            if (ops[i].op == IR_NOP) continue;

            // --------------------------------------------------------
            // Pattern R1: 22-op Variable-Count Rotate (32b & 64b)
            //   Also matches inlined `rotl32(x, k)` / `rotr32(x, k)` with constant `k` -> `IR_ROL_I32`/`IR_ROR_I32`!
            // --------------------------------------------------------
            if (i + 21u < n && is_simple_load_to_rax(ops[i])) {
                bool no_mid_tgt = true;
                for (uint32_t k = 1u; k <= 21u; k++) {
                    if (ops[i + k].flags & 1u) { no_mid_tgt = false; break; }
                }
                if (no_mid_tgt &&
                    ops[i + 1u].op == IR_MOV_RR64 && ops[i + 1u].r1 == RCX && ops[i + 1u].r2 == RAX &&
                    is_simple_load_to_rax(ops[i + 2u]) &&
                    ops[i + 3u].op == IR_MOV_RR64 && ops[i + 3u].r1 == RDX && ops[i + 3u].r2 == RAX &&
                    ops[i + 4u].op == IR_MOV_RR64 && ops[i + 4u].r1 == RAX && ops[i + 4u].r2 == RCX &&
                    ops[i + 5u].op == IR_MOV_RR64 && ops[i + 5u].r1 == RCX && ops[i + 5u].r2 == RDX &&
                    ops[i + 6u].r1 == RAX &&
                    ops[i + 7u].op == IR_PUSH && ops[i + 7u].r1 == RAX &&
                    same_simple_load(ops[i], ops[i + 8u]) &&
                    ops[i + 9u].op == IR_PUSH && ops[i + 9u].r1 == RAX &&
                    (ops[i + 10u].op == IR_MOV_RI64 || ops[i + 10u].op == IR_MOV_RI32) && ops[i + 10u].r1 == RAX &&
                    ops[i + 11u].op == IR_MOV_RR64 && ops[i + 11u].r1 == RCX && ops[i + 11u].r2 == RAX &&
                    same_simple_load(ops[i + 2u], ops[i + 12u]) &&
                    (ops[i + 13u].op == IR_SUB_RR32 || ops[i + 13u].op == IR_SUB_RR64) && ops[i + 13u].r1 == RCX && ops[i + 13u].r2 == RAX &&
                    (ops[i + 14u].op == IR_MOV_RR32 || ops[i + 14u].op == IR_MOV_RR64) && ops[i + 14u].r1 == RAX && ops[i + 14u].r2 == RCX &&
                    ops[i + 15u].op == IR_POP && ops[i + 15u].r1 == RCX &&
                    ops[i + 16u].op == IR_MOV_RR64 && ops[i + 16u].r1 == RDX && ops[i + 16u].r2 == RAX &&
                    ops[i + 17u].op == IR_MOV_RR64 && ops[i + 17u].r1 == RAX && ops[i + 17u].r2 == RCX &&
                    ops[i + 18u].op == IR_MOV_RR64 && ops[i + 18u].r1 == RCX && ops[i + 18u].r2 == RDX &&
                    ops[i + 19u].r1 == RAX &&
                    ops[i + 20u].op == IR_POP && ops[i + 20u].r1 == RCX &&
                    ops[i + 21u].r1 == RAX && ops[i + 21u].r2 == RCX)
                {
                    uint8_t sh1 = ops[i + 6u].op;
                    uint8_t sh2 = ops[i + 19u].op;
                    uint8_t cmb = ops[i + 21u].op;
                    uint64_t w_imm = ops[i + 10u].imm;
                    uint8_t rot_cl = 0u, rot_imm = 0u;
                    uint32_t W = 0u;

                    if (w_imm == 32ULL && (cmb == IR_OR_RR32 || cmb == IR_XOR_RR32)) {
                        if (sh1 == IR_SHL_CL32 && sh2 == IR_SHR_CL32) { rot_cl = IR_ROL_CL32; rot_imm = IR_ROL_I32; W = 32u; }
                        else if (sh1 == IR_SHR_CL32 && sh2 == IR_SHL_CL32) { rot_cl = IR_ROR_CL32; rot_imm = IR_ROR_I32; W = 32u; }
                    } else if (w_imm == 64ULL && (cmb == IR_OR_RR64 || cmb == IR_XOR_RR64)) {
                        if (sh1 == IR_SHL_CL64 && sh2 == IR_SHR_CL64) { rot_cl = IR_ROL_CL64; rot_imm = IR_ROL_I64; W = 64u; }
                        else if (sh1 == IR_SHR_CL64 && sh2 == IR_SHL_CL64) { rot_cl = IR_ROR_CL64; rot_imm = IR_ROR_I64; W = 64u; }
                    }

                    if (W != 0u) {
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, i + 21u, n, wscr, ret_gp, og, ox, ofl);
                        if ((og & ((1u << RCX) | (1u << RDX))) == 0u && ofl == 0u) {
                            IrOp load_x = ops[i];
                            IrOp load_n = ops[i + 2u];
                            uint64_t kv = 0ULL;
                            if (query_load_const(load_n, kv) && kv >= 1ULL && kv < (uint64_t)W) {
                                // Constant-count rotate -> 2 ops!
                                ops[i]      = load_x;
                                ops[i + 1u] = {rot_imm, RAX, (uint8_t)kv, 0u, 0u, 0ULL};
                                for (uint32_t k = 2u; k <= 21u; k++) ops[i + k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            } else {
                                // Variable-count rotate -> 3 ops!
                                IrOp load_n_rcx = load_n;
                                load_n_rcx.r1 = RCX;
                                load_n_rcx.flags &= 0x30u;
                                ops[i]      = load_x;
                                ops[i + 1u] = load_n_rcx;
                                ops[i + 2u] = {rot_cl, RAX, 0u, 0u, 0u, 0ULL};
                                for (uint32_t k = 3u; k <= 21u; k++) ops[i + k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            }
                            reg_cknown[RAX] = 0u;
                            reg_cknown[RCX] = 0u;
                            reg_cknown[RDX] = 0u;
                            changed = 1u;
                            i += 21u;
                            continue;
                        }
                    }
                }
            }

            // --------------------------------------------------------
            // Pattern R2: Constant-Count Rotate (`(x << k) |^ (x >> (W - k))`)
            //   Handles both 32-bit (`k1 + k2 == 32`) and 64-bit (`k1 + k2 == 64`),
            //   whether saved via `MOV rsave, RAX` or `PUSH RAX`, and whether `x` was loaded or just stored to `[RBP+d]`!
            // --------------------------------------------------------
            uint8_t op = ops[i].op;
            if ((op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SHL_I32 || op == IR_SHR_I32) &&
                ops[i].r1 == RAX && ops[i].r2 >= 1u && ops[i].r2 <= 63u)
            {
                bool sh1_left = (op == IR_SHL_I64 || op == IR_SHL_I32);
                uint8_t k1 = ops[i].r2;

                // Identify source of RAX right before `ops[i]` (skipping any `MOV_RR32 RAX, RAX` / `NOP` run in same BB)
                int32_t src_idx = -1;
                bool src_zext32 = (op == IR_SHL_I32 || op == IR_SHR_I32);
                bool src_is_store = false;
                if (!(ops[i].flags & 1u) && i >= 1u) {
                    int32_t p = (int32_t)i - 1;
                    while (p >= 0) {
                        if (ops[p].op == IR_NOP) {
                            if (ops[p].flags & 1u) { p = -1; break; }
                            p--;
                            continue;
                        }
                        if (ops[p].op == IR_MOV_RR32 && ops[p].r1 == RAX && ops[p].r2 == RAX) {
                            src_zext32 = true;
                            if (ops[p].flags & 1u) { p = -1; break; }
                            p--;
                            continue;
                        }
                        break;
                    }
                    if (p >= 0) {
                        const IrOp po = ops[p];
                        if (is_simple_load_to_rax(po)) {
                            src_idx = p;
                            if (is_load_32_zext(po)) src_zext32 = true;
                        } else if ((po.op == IR_MOV_MR32 || po.op == IR_MOV_MR64) &&
                                   po.r1 == RBP && po.r2 == RAX && (po.flags & 0x30u) == 0u &&
                                   (int32_t)(int64_t)po.imm < 0) {
                            src_idx = p;
                            src_is_store = true;
                            if (po.op == IR_MOV_MR32) src_zext32 = true;
                        }
                    }
                }

                if (src_idx >= 0) {
                    // Match forward from `i + 1`
                    uint32_t q = i + 1u;
                    bool ok_fwd = true;
                    auto skip_nops_same_bb = [&]() {
                        while (q < n && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
                    };
                    skip_nops_same_bb();

                    bool sh1_trunc32 = (op == IR_SHL_I32 || op == IR_SHR_I32);
                    if (q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        sh1_trunc32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    // Save op: PUSH RAX or MOV_RR64 rsave, RAX
                    bool used_push = false;
                    uint8_t rsave = 255u;
                    if (q < n && !(ops[q].flags & 1u)) {
                        if (ops[q].op == IR_PUSH && ops[q].r1 == RAX) {
                            used_push = true;
                            q++;
                        } else if (ops[q].op == IR_MOV_RR64 && ops[q].r2 == RAX &&
                                   ops[q].r1 < 16u && ops[q].r1 != RAX && ops[q].r1 != RCX &&
                                   ops[q].r1 != RSP && ops[q].r1 != RBP) {
                            rsave = ops[q].r1;
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    // Reload op must match `ops[src_idx]`!
                    bool x2_zext32 = false;
                    if (ok_fwd && q < n && !(ops[q].flags & 1u)) {
                        const IrOp so = ops[src_idx];
                        const IrOp qo = ops[q];
                        bool matched_reload = false;
                        if (!src_is_store) {
                            // Reloading same reg or same `[RBP+d]` (note: `rsave` must not be `so.r2`!)
                            if (same_simple_load(so, qo) &&
                                !((so.op == IR_MOV_RR32 || so.op == IR_MOV_RR64) && so.r2 == rsave)) {
                                matched_reload = true;
                                if (is_load_32_zext(qo)) x2_zext32 = true;
                            }
                        } else {
                            // `so` was `MOV_MR32/64 [RBP+d], RAX`; `qo` must be `MOV_RM32/64 RAX, [RBP+d]`
                            if ((qo.flags & 0x30u) == 0u && qo.r1 == RAX && qo.r2 == RBP && qo.imm == so.imm &&
                                ((so.op == IR_MOV_MR32 && qo.op == IR_MOV_RM32) ||
                                 (so.op == IR_MOV_MR64 && qo.op == IR_MOV_RM64))) {
                                matched_reload = true;
                                if (qo.op == IR_MOV_RM32) x2_zext32 = true;
                            }
                        }
                        if (matched_reload) q++;
                        else ok_fwd = false;
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    // Optional MOV_RR32 RAX, RAX before sh2
                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        x2_zext32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    // Second shift (opposite direction!)
                    uint8_t k2 = 0u;
                    bool sh2_trunc32 = false;
                    if (ok_fwd && q < n && !(ops[q].flags & 1u) && ops[q].r1 == RAX) {
                        uint8_t op2 = ops[q].op;
                        if (sh1_left && (op2 == IR_SHR_I64 || op2 == IR_SHR_I32)) {
                            k2 = ops[q].r2;
                            if (op2 == IR_SHR_I32) { x2_zext32 = true; sh2_trunc32 = true; }
                            q++;
                        } else if (!sh1_left && (op2 == IR_SHL_I64 || op2 == IR_SHL_I32)) {
                            k2 = ops[q].r2;
                            if (op2 == IR_SHL_I32) sh2_trunc32 = true;
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    // Optional MOV_RR32 RAX, RAX after sh2
                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].op == IR_MOV_RR32 && ops[q].r1 == RAX && ops[q].r2 == RAX) {
                        sh2_trunc32 = true;
                        q++;
                        skip_nops_same_bb();
                    }

                    // Restore op: matching POP RCX or MOV_RR64 RCX, rsave
                    if (ok_fwd && q < n && !(ops[q].flags & 1u)) {
                        if (used_push && ops[q].op == IR_POP && ops[q].r1 == RCX) {
                            q++;
                        } else if (!used_push && ops[q].op == IR_MOV_RR64 && ops[q].r1 == RCX && ops[q].r2 == rsave) {
                            q++;
                        } else {
                            ok_fwd = false;
                        }
                    } else {
                        ok_fwd = false;
                    }
                    skip_nops_same_bb();

                    // Combiner op: OR_RR32/XOR_RR32 or OR_RR64/XOR_RR64 RAX, RCX
                    if (ok_fwd && q < n && !(ops[q].flags & 1u) &&
                        ops[q].r1 == RAX && ops[q].r2 == RCX)
                    {
                        uint8_t cmb = ops[q].op;
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, q, n, wscr, ret_gp, og, ox, ofl);
                        uint16_t dead_mask = (uint16_t)((1u << RCX) | (used_push ? 0u : (1u << rsave)));

                        if ((og & dead_mask) == 0u && ofl == 0u) {
                            uint8_t k_shl = sh1_left ? k1 : k2;
                            bool emit_ok = false;
                            uint8_t emit_op = 0u;

                            if ((uint32_t)k1 + (uint32_t)k2 == 32u && k1 >= 1u && k1 <= 31u && k2 >= 1u && k2 <= 31u) {
                                bool shr_input_zext32 = sh1_left ? x2_zext32 : src_zext32;
                                bool shl_out_trunc32  = sh1_left ? sh1_trunc32 : sh2_trunc32;
                                bool cmb_is_32 = (cmb == IR_OR_RR32 || cmb == IR_XOR_RR32);
                                bool cmb_is_64 = (cmb == IR_OR_RR64 || cmb == IR_XOR_RR64);
                                if (shr_input_zext32 && (cmb_is_32 || (cmb_is_64 && shl_out_trunc32))) {
                                    emit_ok = true;
                                    emit_op = IR_ROL_I32;
                                }
                            } else if ((uint32_t)k1 + (uint32_t)k2 == 64u && k1 >= 1u && k1 <= 63u && k2 >= 1u && k2 <= 63u) {
                                if ((cmb == IR_OR_RR64 || cmb == IR_XOR_RR64) &&
                                    !sh1_trunc32 && !sh2_trunc32 &&
                                    (op == IR_SHL_I64 || op == IR_SHR_I64)) {
                                    emit_ok = true;
                                    emit_op = IR_ROL_I64;
                                }
                            }

                            if (emit_ok) {
                                uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                                ops[i] = {emit_op, RAX, k_shl, fl, 0u, 0ULL};
                                for (uint32_t k = i + 1u; k <= q; k++) {
                                    ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                }
                                reg_cknown[RAX] = 0u;
                                reg_cknown[RCX] = 0u;
                                if (!used_push) reg_cknown[rsave] = 0u;
                                changed = 1u;
                                i = q;
                                continue;
                            }
                        }
                    }
                }
            }

            update_consts(i, ops[i]);
        }
    }
    __syncwarp();
    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    return changed != 0u;
}

// ============================================================
// PART 2B: Intra-Block Temp-Slot Forward, GP PUSH/POP + [RSP+off] -> Scratch Reg,
//          Scaled `IR_LEA_SIB` Combiner & Address-Offset Folding
// ============================================================
struct GpPushFrame {
    uint32_t push_idx;
    uint16_t gp_touched;
    uint16_t gp_written;
    uint32_t peek_idx[4];
    uint8_t  peek_cnt;
    uint8_t  valid;
};

__device__ __forceinline__ bool is_32bit_only_alu_rmw(uint8_t op) {
    return op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_IMUL_RR32 ||
           op == IR_AND_RR32 || op == IR_OR_RR32  || op == IR_XOR_RR32 ||
           op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_AND_RI32 ||
           op == IR_OR_RI32  || op == IR_XOR_RI32 || op == IR_NEG32 || op == IR_NOT32 ||
           op == IR_SHL_I32  || op == IR_SHR_I32  || op == IR_SAR_I32 ||
           op == IR_ROL_I32  || op == IR_ROR_I32  ||
           op == IR_SHL_CL32 || op == IR_SHR_CL32 || op == IR_SAR_CL32 ||
           op == IR_ROL_CL32 || op == IR_ROR_CL32;
}

__device__ __noinline__ bool run_gp_pushpop_and_lea_sib(
    IrOp* ops, uint32_t n, uint32_t lane,
    LoopTcoWarpSmem& sm, LoopTcoScratch& wscr, uint16_t ret_gp, bool& io_slots_valid, bool use_fast = true)
{
    uint32_t changed = 0u;
    uint32_t step1_chg = 0u;

    // Single 32-lane pre-scan BEFORE compute_exact_liveness: check if ANY of Step 1 / Step 2 / Step 3 has a candidate!
    uint32_t my_push = 0u, my_pop = 0u, my_s2 = 0u, my_s3 = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (use_fast) {
            if (i >= 3u && op == IR_PUSH && o.r1 < 16u && o.r1 != RSP) my_push = 1u;
            if (i >= 3u && op == IR_POP  && o.r1 < 16u && o.r1 != RSP) my_pop  = 1u;
        } else {
            if (op == IR_PUSH && o.r1 < 16u && o.r1 != RSP) { my_push = 1u; my_pop = 1u; }
        }
        if (i + 1u < n) {
            const IrOp o1 = ops[i + 1u];
            uint8_t op1 = o1.op;
            if (op1 == IR_NOP) {
                if (op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_RM64 || op == IR_MOVSXD_RM ||
                    op == IR_MOV_RM32 || op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                    op == IR_MOVSD_XM || op == IR_MOVSS_XM || op == IR_MOVSD_RR || op == IR_MOVSS_RR) my_s2 = 1u;
                if (op == IR_SHL_I64 || op == IR_IMUL_RRI64 || op == IR_MOV_RR64 ||
                    op == IR_LEA_SIB || op == IR_ADD_RI64 || op == IR_SUB_RI64) my_s3 = 1u;
            } else if ((o1.flags & 1u) == 0u) {
                uint8_t mw1 = 0u; bool mx1 = false;
                if ((op == IR_MOV_MR64 && op1 == IR_MOV_RM64 && o.imm == o1.imm && o.r1 == RBP && o1.r2 == RBP) ||
                    (op == IR_MOV_MR32 && op1 == IR_MOV_RM32 && o.imm == o1.imm && o.r1 == RBP && o1.r2 == RBP) ||
                    ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) && o.r1 == RAX && op1 == IR_MOV_RR64 && o1.r2 == RAX) ||
                    (op == IR_MOV_RR64 && (o.r1 == o1.r2 || o.r1 == o1.r1) &&
                     (!use_fast || op1 == IR_MOV_RR64 || op1 == IR_MOV_RR32 || is_mem_load_op(op1, mw1, mx1) || is_mem_store_op(op1, mw1, mx1))) ||
                    (op == IR_MOVSXD_RR && o.r1 == o.r2) ||
                    (op == IR_MOV_RR32 && o.r1 == RAX && o.r2 == RAX && (op1 == IR_ROL_I32 || op1 == IR_ROR_I32 || op1 == IR_ROL_CL32 || op1 == IR_ROR_CL32)) ||
                    ((op == IR_MOVSD_XM && op1 == IR_MOVSD_RR) || (op == IR_MOVSS_XM && op1 == IR_MOVSS_RR)) ||
                    ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o1.r2 == o.r1)) {
                    my_s2 = 1u;
                }
                if ((op == IR_SHL_I64 && o.r2 >= 1u && o.r2 <= 3u && op1 == IR_ADD_RR64) ||
                    (op == IR_IMUL_RRI64 && (o.imm == 2ULL || o.imm == 4ULL || o.imm == 8ULL)) ||
                    (op == IR_MOV_RR64 && (op1 == IR_LEA_SIB || (op1 == IR_SHL_I64 && o1.r2 >= 1u && o1.r2 <= 3u) ||
                                           (op1 == IR_IMUL_RRI64 && (o1.imm == 2ULL || o1.imm == 4ULL || o1.imm == 8ULL)))) ||
                    (op == IR_LEA_SIB && (!use_fast || op1 == IR_ADD_RI64 || op1 == IR_SUB_RI64)) ||
                    ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP &&
                     (o1.r1 == o.r1 || o1.r2 == o.r1) &&
                     (!use_fast || is_mem_load_op(op1, mw1, mx1) || is_mem_store_op(op1, mw1, mx1)))) {
                    my_s3 = 1u;
                }
            }
        } else if (op == IR_IMUL_RRI64 && (o.imm == 2ULL || o.imm == 4ULL || o.imm == 8ULL)) {
            my_s3 = 1u;
        }
    }
    bool has_push = (__any_sync(0xFFFFFFFFu, my_push != 0u) != 0) &&
                    (__any_sync(0xFFFFFFFFu, my_pop  != 0u) != 0);
    bool has_s2   = (__any_sync(0xFFFFFFFFu, my_s2 != 0u) != 0);
    bool has_s3   = (__any_sync(0xFFFFFFFFu, my_s3 != 0u) != 0);
    if (!has_push && !has_s2 && !has_s3) return false;

    if (!io_slots_valid && has_s2) {
        classify_rbp_slots(ops, n, lane, sm);
        io_slots_valid = true;
    }

    compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
    if (has_push) {
        static constexpr uint8_t SCRATCH_REGS[8] = {R10, R9, R8, R11, RDX, RCX, RSI, RDI};
        GpPushFrame stk[4];
        int sp = 0;
        int fp_depth = 0;
        uint32_t s1_start = use_fast ? 3u : 0u;

        for (uint32_t base = s1_start; base < n; base += 32u) {
            if (use_fast) {
                uint32_t idx_l = base + lane;
                bool is_p = (idx_l < n && ops[idx_l].op == IR_PUSH && ops[idx_l].r1 < 16u && ops[idx_l].r1 != RSP);
                uint32_t pm = __ballot_sync(0xFFFFFFFFu, is_p);
                int cur_sp = __shfl_sync(0xFFFFFFFFu, sp, 0);
                if (cur_sp == 0 && pm == 0u) continue;
            }
            if (lane == 0u) {
            uint32_t chunk_end = (base + 32u < n) ? (base + 32u) : n;
            for (uint32_t i = base; i < chunk_end; i++) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (sp == 0) {
                if (op == IR_PUSH && o.r1 < 16u && o.r1 != RSP) {
                    stk[0] = {i, 0u, 0u, {0u, 0u, 0u, 0u}, 0u, 1u};
                    sp = 1; fp_depth = 0;
                }
                continue;
            }
            if (o.flags & 1u) { sp = 0; fp_depth = 0; }
            if (op == IR_NOP) continue;

            if (op == IR_PUSH && o.r1 < 16u && o.r1 != RSP) {
                if (fp_depth == 0 && sp < 4) {
                    stk[sp++] = {i, 0u, 0u, {0u, 0u, 0u, 0u}, 0u, 1u};
                } else {
                    sp = 0; fp_depth = 0;
                }
                continue;
            }
            // Allow balanced FP stack spill (`SUB RSP, 8; MOVSD/SS [RSP], XMM; ...; MOVSD/SS XMM, [RSP]; ADD RSP, 8`)
            // above GP push frames so FP compound assignments (`C[idx] += a * b`, `y[row] += ...`) promote cleanly!
            if (sp > 0 && op == IR_SUB_RI64 && o.r1 == RSP && (int64_t)o.imm == 8LL) {
                if (fp_depth < 4) fp_depth++;
                else { sp = 0; fp_depth = 0; }
                continue;
            }
            if (sp > 0 && op == IR_ADD_RI64 && o.r1 == RSP && (int64_t)o.imm == 8LL) {
                if (fp_depth > 0) fp_depth--;
                else { sp = 0; fp_depth = 0; }
                continue;
            }
            if (sp > 0 && fp_depth > 0 && (o.flags & 0x30u) == 0u &&
                (((op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RSP) ||
                 ((op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RSP)))
            {
                int64_t off = (int64_t)o.imm;
                if (off >= 0 && off < (int64_t)fp_depth * 8LL) continue;
                sp = 0; fp_depth = 0;
                continue;
            }
            // Compound-assignment `[RSP + off]` peek (`off = 0, 8, 16, 24` -> `stk[sp - 1 - ((off >> 3) - fp_depth)]`)!
            if (sp > 0 && (o.flags & 0x30u) == 0u &&
                (op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM) &&
                o.r2 == RSP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP)
            {
                int64_t off = (int64_t)o.imm;
                int64_t q = off >> 3;
                if (off >= 0 && (off & 7LL) == 0LL && q >= (int64_t)fp_depth && (q - fp_depth) < (int64_t)sp) {
                    int tf = sp - 1 - (int)(q - fp_depth);
                    if (stk[tf].valid && stk[tf].peek_cnt < 4u) {
                        stk[tf].peek_idx[stk[tf].peek_cnt++] = i;
                        uint16_t db = (uint16_t)(1u << o.r1);
                        for (int f = 0; f < sp; f++) {
                            stk[f].gp_touched |= db;
                            stk[f].gp_written |= db;
                        }
                        continue;
                    }
                }
                sp = 0; fp_depth = 0;
                continue;
            }
            if (op == IR_POP && o.r1 < 16u && o.r1 != RSP) {
                if (sp > 0 && fp_depth == 0) {
                    GpPushFrame fr = stk[--sp];
                    if (fr.valid) {
                        uint8_t r_src = ops[fr.push_idx].r1;
                        uint8_t r_dst = o.r1;
                        uint16_t live_after_push = wscr.live_gp[fr.push_idx + 1u];
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, i, n, wscr, ret_gp, og, ox, ofl);

                        int chosen = -1;
                        if (r_src != RBP && (fr.gp_written & (1u << r_src)) == 0u) {
                            chosen = (int)r_src;
                        } else if (r_dst != RBP && (fr.gp_touched & (1u << r_dst)) == 0u &&
                                   (live_after_push & (1u << r_dst)) == 0u) {
                            chosen = (int)r_dst;
                        } else {
                            for (int k = 0; k < 8; k++) {
                                uint8_t cand = SCRATCH_REGS[k];
                                if ((fr.gp_touched & (1u << cand)) == 0u &&
                                    (live_after_push & (1u << cand)) == 0u &&
                                    (og & (1u << cand)) == 0u) {
                                    chosen = (int)cand;
                                    break;
                                }
                            }
                        }
                        if (chosen >= 0) {
                            uint8_t sr = (uint8_t)chosen;
                            uint8_t pfl = (uint8_t)(ops[fr.push_idx].flags & 1u);
                            if (sr == r_src) {
                                ops[fr.push_idx] = {IR_NOP, 0, 0, pfl, 0u, 0ULL};
                            } else {
                                ops[fr.push_idx] = {IR_MOV_RR64, sr, r_src, pfl, 0u, 0ULL};
                            }
                            for (uint8_t p = 0u; p < fr.peek_cnt; p++) {
                                uint32_t pk = fr.peek_idx[p];
                                uint8_t pkop = ops[pk].op;
                                uint8_t pkfl = (uint8_t)(ops[pk].flags & 1u);
                                uint8_t pkdst = ops[pk].r1;
                                uint8_t rop = (pkop == IR_MOV_RM64) ? IR_MOV_RR64 :
                                              (pkop == IR_MOV_RM32) ? IR_MOV_RR32 : IR_MOVSXD_RR;
                                ops[pk] = {rop, pkdst, sr, pkfl, 0u, 0ULL};
                            }
                            if (sr == r_dst) {
                                ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            } else {
                                ops[i] = {IR_MOV_RR64, r_dst, sr, 0u, 0u, 0ULL};
                            }
                            // Shift `[RSP + off]` down by 8 bytes for any enclosing frame's peeks taken while `fr` was on stack!
                            for (int f = 0; f < sp; f++) {
                                for (uint8_t p = 0u; p < stk[f].peek_cnt; p++) {
                                    uint32_t pk = stk[f].peek_idx[p];
                                    if (pk > fr.push_idx) {
                                        ops[pk].imm -= 8ULL;
                                    }
                                }
                            }
                            uint16_t add_w = (uint16_t)((sr != r_src ? (1u << sr) : 0u) |
                                                        (sr != r_dst ? (1u << r_dst) : 0u));
                            uint16_t add_t = (uint16_t)(add_w | (1u << sr) | (1u << r_dst) | (1u << r_src));
                            for (int f = 0; f < sp; f++) {
                                stk[f].gp_touched |= add_t;
                                stk[f].gp_written |= add_w;
                            }
                            step1_chg = 1u;
                            changed = 1u;
                            continue;
                        }
                    }
                    // Could not eliminate -> invalidate enclosing frames
                    sp = 0; fp_depth = 0;
                } else {
                    sp = 0; fp_depth = 0;
                }
                continue;
            }
            if (sp > 0) {
                if (op == IR_JMP || op == IR_JCC || op == IR_CALL_SYM || op == IR_CALL_R64 ||
                    op == IR_LEAVE || op == IR_RET || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                    sp = 0; fp_depth = 0;
                    continue;
                }
                uint16_t gu = wscr.op_gu[i];
                uint16_t gd = wscr.op_gd[i];
                if ((gu | gd) & (1u << RSP)) {
                    sp = 0; fp_depth = 0;
                    continue;
                }
                uint16_t gt = (uint16_t)(gu | gd);
                for (int f = 0; f < sp; f++) {
                    stk[f].gp_touched |= gt;
                    stk[f].gp_written |= gd;
                }
            }
            }
            }
        }
    }
    __syncwarp();
    step1_chg = __shfl_sync(0xFFFFFFFFu, step1_chg, 0);

    // Step 2 (32-lane warp-ballot filtered!): Post-Rotate Clean Temp-Slot Forwarding + GP/XMM Load & Copy Folding + Dead MOVSXD!
    if (step1_chg != 0u) {
        if (!io_slots_valid) { classify_rbp_slots(ops, n, lane, sm); io_slots_valid = true; }
        compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
    }
    if (has_s2 || step1_chg != 0u) for (uint32_t base = 0u; base + 1u < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool cand = false;
        if (idx_l + 1u < n) {
            const IrOp o = ops[idx_l];
            uint8_t op = o.op;
            const IrOp o1 = ops[idx_l + 1u];
            uint8_t op1 = o1.op;
            if (op1 == IR_NOP) {
                cand = (op == IR_MOV_MR64 || op == IR_MOV_MR32 ||
                        op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32 ||
                        op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                        op == IR_MOVSD_XM || op == IR_MOVSS_XM ||
                        op == IR_MOVSD_RR || op == IR_MOVSS_RR);
            } else if ((o1.flags & 1u) == 0u) {
                uint8_t mw1 = 0u; bool mx1 = false;
                if (op == IR_MOV_MR64) cand = (op1 == IR_MOV_RM64 && o.imm == o1.imm && o.r1 == RBP && o1.r2 == RBP);
                else if (op == IR_MOV_MR32) cand = (op1 == IR_MOV_RM32 && o.imm == o1.imm && o.r1 == RBP && o1.r2 == RBP);
                else if (op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32) {
                    cand = (o.r1 == RAX && op1 == IR_MOV_RR64 && o1.r2 == RAX);
                } else if (op == IR_MOV_RR64) {
                    cand = (o.r1 == o1.r2 || o.r1 == o1.r1) &&
                           (!use_fast || op1 == IR_MOV_RR64 || op1 == IR_MOV_RR32 || is_mem_load_op(op1, mw1, mx1) || is_mem_store_op(op1, mw1, mx1));
                }
                else if (op == IR_MOVSXD_RR) cand = (o.r1 == o.r2);
                else if (op == IR_MOV_RR32) cand = (o.r1 == RAX && o.r2 == RAX && (op1 == IR_ROL_I32 || op1 == IR_ROR_I32 || op1 == IR_ROL_CL32 || op1 == IR_ROR_CL32));
                else if (op == IR_MOVSD_XM) cand = (op1 == IR_MOVSD_RR);
                else if (op == IR_MOVSS_XM) cand = (op1 == IR_MOVSS_RR);
                else if (op == IR_MOVSD_RR || op == IR_MOVSS_RR) cand = (o1.r2 == o.r1);
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int bit = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t i = base + (uint32_t)bit;
                IrOp& a = ops[i];
                if (a.op == IR_NOP) continue;

                uint32_t j = i + 1u;
                while (j < n && ops[j].op == IR_NOP && !(ops[j].flags & 1u)) j++;
                if (j >= n || (ops[j].flags & 1u)) continue;
                IrOp& b = ops[j];

                uint16_t og_j = 0u, ox_j = 0u; uint8_t ofl_j = 0u;
                bool lo_ready = false;
                auto ensure_lo = [&]() {
                    if (!lo_ready) {
                        get_live_out(ops, j, n, wscr, ret_gp, og_j, ox_j, ofl_j);
                        lo_ready = true;
                    }
                };

                if ((a.flags & 0x30u) == 0u && (b.flags & 0x30u) == 0u &&
                    ((a.op == IR_MOV_MR64 && b.op == IR_MOV_RM64) || (a.op == IR_MOV_MR32 && b.op == IR_MOV_RM32)) &&
                    a.r1 == RBP && b.r2 == RBP && a.imm == b.imm && (int32_t)(int64_t)a.imm < 0)
                {
                    int32_t d = (int32_t)(int64_t)a.imm;
                    int32_t w = (a.op == IR_MOV_MR64) ? 8 : 4;
                    if (!rbp_disp_overlaps_lea(sm, d, w)) {
                        uint8_t mvop = (b.op == IR_MOV_RM64) ? IR_MOV_RR64 : IR_MOV_RR32;
                        if (b.r1 == a.r2 && mvop == IR_MOV_RR64) {
                            ensure_lo();
                            b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        } else {
                            b = {mvop, b.r1, a.r2, 0u, 0u, 0ULL};
                        }
                        changed = 1u;
                        continue;
                    }
                }

                if ((a.op == IR_MOV_RM64 || a.op == IR_MOVSXD_RM || a.op == IR_MOV_RM32) &&
                    (a.flags & 0x30u) == 0u && a.r1 == RAX &&
                    b.op == IR_MOV_RR64 && b.r2 == RAX && b.r1 < 16u && b.r1 != RSP && b.r1 != RBP)
                {
                    ensure_lo();
                    if ((og_j & (1u << RAX)) == 0u) {
                        a.r1 = b.r1;
                        b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        changed = 1u;
                        continue;
                    }
                }

                if (a.op == IR_MOV_RR64 && (b.op == IR_MOV_RR64 || b.op == IR_MOV_RR32) &&
                    a.r1 == b.r2 && a.r1 != RSP && a.r1 != RBP)
                {
                    ensure_lo();
                    if ((og_j & (1u << a.r1)) == 0u || b.r1 == a.r1) {
                        uint8_t fl = (uint8_t)(a.flags & 1u);
                        if (b.op == IR_MOV_RR64 && b.r1 == a.r2) {
                            a = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                            b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        } else {
                            b.r2 = a.r2;
                            b.flags = (uint8_t)((b.flags & ~1u) | fl);
                            a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        }
                        changed = 1u;
                        continue;
                    }
                }

                // Pointer-Copy Memory-Base Folding: `MOV_RR64 rptr, rsrc; MOV_RM*/MOV_MR* [rptr + disp]`!
                if (a.op == IR_MOV_RR64 && a.r1 < 16u && a.r2 < 16u &&
                    a.r1 != RSP && a.r1 != RBP && a.r2 != RSP && (b.flags & 0x30u) == 0u)
                {
                    uint8_t mw = 0u; bool mxmm = false;
                    if (is_mem_load_op(b.op, mw, mxmm) && b.r2 == a.r1) {
                        bool dst_eq = (!mxmm && b.r1 == a.r1);
                        if (!dst_eq) ensure_lo();
                        if (dst_eq || (og_j & (1u << a.r1)) == 0u) {
                            uint8_t fl = (uint8_t)(a.flags & 1u);
                            b.r2 = a.r2;
                            b.flags = (uint8_t)((b.flags & ~1u) | fl);
                            a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            changed = 1u;
                            continue;
                        }
                    }
                    if (is_mem_store_op(b.op, mw, mxmm) && b.r1 == a.r1 && (mxmm || b.r2 != a.r1)) {
                        ensure_lo();
                        if ((og_j & (1u << a.r1)) == 0u) {
                            uint8_t fl = (uint8_t)(a.flags & 1u);
                            b.r1 = a.r2;
                            b.flags = (uint8_t)((b.flags & ~1u) | fl);
                            a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            changed = 1u;
                            continue;
                        }
                    }
                }

                // Dead `IR_MOVSXD_RR r, r` whose first consumer in the same BB is 32-bit-only!
                if (a.op == IR_MOVSXD_RR && a.r1 == a.r2 && a.r1 < 16u && a.r1 != RSP && a.r1 != RBP) {
                    uint8_t r = a.r1;
                    uint16_t rbit = (uint16_t)(1u << r);
                    uint32_t q = j;
                    int steps = 0;
                    while (q < n && steps < 5) {
                        if (ops[q].op == IR_NOP) { q++; continue; }
                        if (ops[q].flags & 1u) { q = n; break; }
                        uint16_t qgu = wscr.op_gu[q], qgd = wscr.op_gd[q];
                        if (((qgu | qgd) & rbit) != 0u) break;
                        uint8_t qop = ops[q].op;
                        if (qop == IR_JMP || qop == IR_JCC || qop == IR_CALL_SYM || qop == IR_CALL_R64 ||
                            qop == IR_LEAVE || qop == IR_RET) { q = n; break; }
                        q++; steps++;
                    }
                    if (q < n) {
                        const IrOp& c = ops[q];
                        uint16_t og_q, ox_q; uint8_t ofl_q;
                        get_live_out(ops, q, n, wscr, ret_gp, og_q, ox_q, ofl_q);
                        bool kill_sext = false;
                        if (is_32bit_only_alu_rmw(c.op) && c.r1 == r) {
                            kill_sext = true;
                        } else if ((c.op == IR_ADD_RR32 || c.op == IR_SUB_RR32 || c.op == IR_IMUL_RR32 ||
                                    c.op == IR_AND_RR32 || c.op == IR_OR_RR32  || c.op == IR_XOR_RR32) &&
                                   c.r2 == r && (og_q & rbit) == 0u) {
                            kill_sext = true;
                        } else if ((c.op == IR_MOV_MR32 || c.op == IR_MOV_MR16 || c.op == IR_MOV_MR8) &&
                                   c.r2 == r && c.r1 != r && (og_q & rbit) == 0u) {
                            kill_sext = true;
                        } else if (c.op == IR_MOV_RR32 && c.r2 == r && (c.r1 == r || (og_q & rbit) == 0u)) {
                            kill_sext = true;
                        } else if ((c.op == IR_CMP_RI32 && c.r1 == r && (og_q & rbit) == 0u) ||
                                   ((c.op == IR_CMP_RR32 || c.op == IR_TEST_RR32) &&
                                    (c.r1 == r || c.r2 == r) && (og_q & rbit) == 0u)) {
                            kill_sext = true;
                        }
                        if (kill_sext) {
                            uint8_t fl = (uint8_t)(a.flags & 1u);
                            a = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                            changed = 1u;
                            continue;
                        }
                    }
                }

                if (a.op == IR_MOV_RR32 && a.r1 == RAX && a.r2 == RAX &&
                    (b.op == IR_ROL_I32 || b.op == IR_ROR_I32 || b.op == IR_ROL_CL32 || b.op == IR_ROR_CL32) &&
                    b.r1 == RAX)
                {
                    uint8_t fl = (uint8_t)(a.flags & 1u);
                    b.flags = (uint8_t)((b.flags & ~1u) | fl);
                    a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                    changed = 1u;
                    continue;
                }

                if (((a.op == IR_MOVSD_XM && b.op == IR_MOVSD_RR) || (a.op == IR_MOVSS_XM && b.op == IR_MOVSS_RR)) &&
                    a.r1 == b.r2 && b.r1 < 16u)
                {
                    ensure_lo();
                    if ((ox_j & (1u << a.r1)) == 0u || b.r1 == a.r1) {
                        a.r1 = b.r1;
                        b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        changed = 1u;
                        continue;
                    }
                }

                if (a.op == IR_MOVSD_RR && a.r1 < 16u && a.r2 < 16u &&
                    ((b.op == IR_MOVSD_RR || b.op == IR_ADDSD || b.op == IR_SUBSD ||
                      b.op == IR_MULSD || b.op == IR_DIVSD || b.op == IR_MOVSD_MX) &&
                     b.r2 == a.r1 &&
                     ((b.op == IR_MOVSD_RR || b.op == IR_MOVSD_MX) ? true : (b.r1 != a.r1))))
                {
                    ensure_lo();
                    if ((ox_j & (1u << a.r1)) == 0u || (b.op == IR_MOVSD_RR && b.r1 == a.r1)) {
                        uint8_t fl = (uint8_t)(a.flags & 1u);
                        if (b.op == IR_MOVSD_RR && b.r1 == a.r2) {
                            a = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                            b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        } else {
                            b.r2 = a.r2;
                            b.flags = (uint8_t)((b.flags & ~1u) | fl);
                            a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        }
                        changed = 1u;
                        continue;
                    }
                }
                if (a.op == IR_MOVSS_RR && a.r1 < 16u && a.r2 < 16u &&
                    ((b.op == IR_MOVSS_RR || b.op == IR_ADDSS || b.op == IR_SUBSS ||
                      b.op == IR_MULSS || b.op == IR_DIVSS || b.op == IR_MOVSS_MX) &&
                     b.r2 == a.r1 &&
                     ((b.op == IR_MOVSS_RR || b.op == IR_MOVSS_MX) ? true : (b.r1 != a.r1))))
                {
                    ensure_lo();
                    if ((ox_j & (1u << a.r1)) == 0u || (b.op == IR_MOVSS_RR && b.r1 == a.r1)) {
                        uint8_t fl = (uint8_t)(a.flags & 1u);
                        if (b.op == IR_MOVSS_RR && b.r1 == a.r2) {
                            a = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                            b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wscr.live_gp[j] = og_j; wscr.live_xmm[j] = ox_j; wscr.live_fl[j] = ofl_j;
                        } else {
                            b.r2 = a.r2;
                            b.flags = (uint8_t)((b.flags & ~1u) | fl);
                            a = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        }
                        changed = 1u;
                        continue;
                    }
                }
            }
        }
        __syncwarp();
    }

    // Step 3 (32-lane warp-ballot filtered!): Scaled `IR_LEA_SIB` Combiner + Displacement Folding + Pow2 IMUL Reduction!
    uint32_t any_chg_s2 = __shfl_sync(0xFFFFFFFFu, changed, 0);
    if (has_s3 || any_chg_s2 != 0u) for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool cand = false;
        if (idx_l < n) {
            const IrOp o = ops[idx_l];
            uint8_t op = o.op;
            if (op == IR_SHL_I64) cand = (o.r2 >= 1u && o.r2 <= 3u && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP);
            else if (op == IR_IMUL_RRI64) cand = (o.imm == 2ULL || o.imm == 4ULL || o.imm == 8ULL);
            else if (op == IR_LEA_SIB) cand = (idx_l + 1u < n && (ops[idx_l + 1u].op == IR_NOP || ops[idx_l + 1u].op == IR_ADD_RI64 || ops[idx_l + 1u].op == IR_SUB_RI64));
            else if (op == IR_MOV_RR64 && idx_l + 1u < n) {
                uint8_t op1 = ops[idx_l + 1u].op;
                cand = (op1 == IR_NOP || op1 == IR_LEA_SIB || op1 == IR_SHL_I64 || op1 == IR_IMUL_RRI64);
            } else if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && idx_l + 1u < n && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                const IrOp o1 = ops[idx_l + 1u];
                uint8_t mw1 = 0u; bool mx1 = false;
                cand = (o1.op == IR_NOP || ((o1.flags & 1u) == 0u && (o1.r1 == o.r1 || o1.r2 == o.r1) &&
                        (!use_fast || is_mem_load_op(o1.op, mw1, mx1) || is_mem_store_op(o1.op, mw1, mx1))));
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, cand);
        if (m == 0u) continue;
        if (lane == 0u) {
            auto get_scale_shift = [](const IrOp& o, uint8_t& out_dst, uint8_t& out_src, uint8_t& out_s) -> bool {
                if (o.op == IR_SHL_I64 && o.r2 >= 1u && o.r2 <= 3u && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                    out_dst = o.r1; out_src = o.r1; out_s = o.r2;
                    return true;
                }
                if (o.op == IR_IMUL_RRI64 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r2 < 16u && o.r2 != RSP) {
                    int64_t im = (int64_t)o.imm;
                    if (im == 2LL) { out_dst = o.r1; out_src = o.r2; out_s = 1u; return true; }
                    if (im == 4LL) { out_dst = o.r1; out_src = o.r2; out_s = 2u; return true; }
                    if (im == 8LL) { out_dst = o.r1; out_src = o.r2; out_s = 3u; return true; }
                }
                return false;
            };
            auto next_in_bb = [&](uint32_t cur) -> uint32_t {
                uint32_t p = cur + 1u;
                while (p < n && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
                if (p >= n || (ops[p].flags & 1u)) return n;
                return p;
            };

            while (m) {
                int bit = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t i = base + (uint32_t)bit;
                if (ops[i].op == IR_NOP) continue;

                uint8_t sd = 0u, ss = 0u, sh = 0u;
                uint32_t j = next_in_bb(i);
                uint32_t k = (j < n) ? next_in_bb(j) : n;

                if (j < n && ops[i].op == IR_MOV_RR64 && ops[j].op == IR_LEA_SIB &&
                    ops[i].r1 < 16u && ops[i].r2 < 16u && ops[i].r1 != RSP && ops[i].r1 != RBP && ops[i].r2 != RSP &&
                    ops[j].r2 == ops[i].r1 && (uint8_t)(ops[j].aux & 0xFFu) != ops[i].r1)
                {
                    uint16_t og_j, ox_j; uint8_t ofl_j;
                    get_live_out(ops, j, n, wscr, ret_gp, og_j, ox_j, ofl_j);
                    if (ops[j].r1 == ops[i].r1 || (og_j & (1u << ops[i].r1)) == 0u) {
                        uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                        ops[j].r2 = ops[i].r2;
                        ops[j].flags = (uint8_t)((ops[j].flags & ~1u) | fl);
                        ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        changed = 1u;
                        continue;
                    }
                }

                if (k < n && ops[i].op == IR_MOV_RR64 && ops[i].r1 != ops[i].r2 &&
                    ops[i].r1 < 16u && ops[i].r2 < 16u && ops[i].r1 != RSP && ops[i].r1 != RBP && ops[i].r2 != RSP &&
                    get_scale_shift(ops[j], sd, ss, sh) && ops[k].op == IR_ADD_RR64 &&
                    ops[i].r1 != sd && ops[i].r1 != ss &&
                    ((ops[k].r1 == sd && ops[k].r2 == ops[i].r1) || (ops[k].r1 == ops[i].r1 && ops[k].r2 == sd)))
                {
                    uint16_t og_k, ox_k; uint8_t ofl_k;
                    get_live_out(ops, k, n, wscr, ret_gp, og_k, ox_k, ofl_k);
                    uint8_t a1 = ops[k].r1;
                    if (ofl_k == 0u && a1 != RSP && a1 != RBP &&
                        (a1 == sd || (og_k & (1u << sd)) == 0u) &&
                        (a1 == ops[i].r1 || (og_k & (1u << ops[i].r1)) == 0u))
                    {
                        uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                        ops[i] = {IR_LEA_SIB, a1, ops[i].r2, fl, ((uint32_t)sh << 8) | (uint32_t)ss, 0ULL};
                        ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        changed = 1u;
                        continue;
                    }
                }

                if (k < n &&
                    ops[i].op == IR_MOV_RR64 && ops[i].r1 != ops[i].r2 &&
                    ops[i].r1 < 16u && ops[i].r2 < 16u && ops[i].r2 != RSP && ops[i].r2 != RBP &&
                    ops[j].op == IR_SHL_I64 && ops[j].r1 == ops[i].r2 && ops[j].r2 >= 1u && ops[j].r2 <= 3u &&
                    ops[k].op == IR_ADD_RR64 && ops[k].r1 == ops[i].r2 && ops[k].r2 == ops[i].r1)
                {
                    uint16_t og_k, ox_k; uint8_t ofl_k;
                    get_live_out(ops, k, n, wscr, ret_gp, og_k, ox_k, ofl_k);
                    if ((og_k & (1u << ops[i].r1)) == 0u && ofl_k == 0u) {
                        uint8_t rx = ops[i].r2;
                        uint8_t s  = ops[j].r2;
                        uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                        ops[i] = {IR_LEA_SIB, rx, rx, fl, ((uint32_t)s << 8) | (uint32_t)rx, 0ULL};
                        ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        changed = 1u;
                        continue;
                    }
                }

                if (j < n && get_scale_shift(ops[i], sd, ss, sh) && ops[j].op == IR_ADD_RR64) {
                    uint8_t a1 = ops[j].r1, a2 = ops[j].r2;
                    if ((a1 == sd || a2 == sd) && a1 != a2 && a1 < 16u && a2 < 16u && a1 != RSP && a1 != RBP) {
                        uint8_t rbase = (a1 == sd) ? a2 : a1;
                        uint16_t og_j, ox_j; uint8_t ofl_j;
                        get_live_out(ops, j, n, wscr, ret_gp, og_j, ox_j, ofl_j);
                        if (ofl_j == 0u && (a1 == sd || (og_j & (1u << sd)) == 0u)) {
                            uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                            ops[i] = {IR_LEA_SIB, a1, rbase, fl, ((uint32_t)sh << 8) | (uint32_t)ss, 0ULL};
                            ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            changed = 1u;
                            continue;
                        }
                    }
                }

                if (k < n && get_scale_shift(ops[i], sd, ss, sh) && ops[k].op == IR_ADD_RR64) {
                    uint8_t bop = ops[j].op;
                    bool is_base_def =
                        (bop == IR_MOV_RR64 || bop == IR_MOV_RM64 || bop == IR_LEA || bop == IR_POP) &&
                        (ops[j].flags & 0x30u) == 0u && ops[j].r1 < 16u && ops[j].r1 != RSP && ops[j].r1 != RBP &&
                        ops[j].r1 != sd && ops[j].r1 != ss &&
                        !((bop == IR_MOV_RR64 || bop == IR_MOV_RM64 || bop == IR_LEA) && (ops[j].r2 == sd || ops[j].r2 == 255u));
                    if (is_base_def) {
                        uint8_t rbase = ops[j].r1;
                        uint8_t a1 = ops[k].r1, a2 = ops[k].r2;
                        if (((a1 == sd && a2 == rbase) || (a1 == rbase && a2 == sd)) && a1 != RSP && a1 != RBP) {
                            uint16_t og_k, ox_k; uint8_t ofl_k;
                            get_live_out(ops, k, n, wscr, ret_gp, og_k, ox_k, ofl_k);
                            if (ofl_k == 0u && (a1 == sd || (og_k & (1u << sd)) == 0u)) {
                                uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                                if (bop == IR_MOV_RR64 && a1 == sd && ops[j].r2 < 16u &&
                                    ops[j].r2 != sd && (og_k & (1u << rbase)) == 0u) {
                                    uint8_t rreal = ops[j].r2;
                                    ops[i] = {IR_LEA_SIB, a1, rreal, fl, ((uint32_t)sh << 8) | (uint32_t)ss, 0ULL};
                                    ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                    ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                } else {
                                    IrOp saved_b = ops[j];
                                    saved_b.flags = (uint8_t)((saved_b.flags & ~1u) | fl);
                                    ops[i] = saved_b;
                                    ops[j] = {IR_LEA_SIB, a1, rbase, 0u, ((uint32_t)sh << 8) | (uint32_t)ss, 0ULL};
                                    ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                }
                                changed = 1u;
                                continue;
                            }
                        }
                    }
                }

                if (j < n && ops[i].op == IR_LEA_SIB &&
                    (ops[j].op == IR_ADD_RI64 || ops[j].op == IR_SUB_RI64) && ops[j].r1 == ops[i].r1)
                {
                    uint16_t og_j, ox_j; uint8_t ofl_j;
                    get_live_out(ops, j, n, wscr, ret_gp, og_j, ox_j, ofl_j);
                    if (ofl_j == 0u) {
                        int64_t delta = (ops[j].op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)ops[j].imm
                                                                   : -(int64_t)(int32_t)(int64_t)ops[j].imm;
                        int64_t nd = (int64_t)(int32_t)(int64_t)ops[i].imm + delta;
                        if (nd >= -2147483648LL && nd <= 2147483647LL) {
                            ops[i].imm = (uint64_t)(int64_t)(int32_t)nd;
                            ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            changed = 1u;
                            continue;
                        }
                    }
                }

                if (j < n && (ops[i].op == IR_ADD_RI64 || ops[i].op == IR_SUB_RI64) &&
                    ops[i].r1 < 16u && ops[i].r1 != RSP && ops[i].r1 != RBP && (ops[j].flags & 0x30u) == 0u)
                {
                    uint8_t rptr = ops[i].r1;
                    uint16_t og_i, ox_i; uint8_t ofl_i;
                    get_live_out(ops, i, n, wscr, ret_gp, og_i, ox_i, ofl_i);
                    if (ofl_i == 0u) {
                        uint8_t mw = 0u; bool mxmm = false;
                        bool is_ld = is_mem_load_op(ops[j].op, mw, mxmm);
                        bool is_st = is_mem_store_op(ops[j].op, mw, mxmm);
                        uint16_t og_j, ox_j; uint8_t ofl_j;
                        get_live_out(ops, j, n, wscr, ret_gp, og_j, ox_j, ofl_j);
                        bool can_fold = false;
                        if (is_ld && ops[j].r2 == rptr) {
                            if ((!mxmm && ops[j].r1 == rptr) || (og_j & (1u << rptr)) == 0u) can_fold = true;
                        } else if (is_st && ops[j].r1 == rptr && (mxmm || ops[j].r2 != rptr)) {
                            if ((og_j & (1u << rptr)) == 0u) can_fold = true;
                        }
                        if (can_fold) {
                            int64_t delta = (ops[i].op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)ops[i].imm
                                                                       : -(int64_t)(int32_t)(int64_t)ops[i].imm;
                            int64_t nd = (int64_t)(int32_t)(int64_t)ops[j].imm + delta;
                            if (nd >= -2147483648LL && nd <= 2147483647LL) {
                                uint8_t fl = (uint8_t)(ops[i].flags & 1u);
                                ops[j].imm = (uint64_t)(int64_t)(int32_t)nd;
                                ops[j].flags = (uint8_t)((ops[j].flags & ~1u) | fl);
                                ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                changed = 1u;
                                continue;
                            }
                        }
                    }
                }

                if (ops[i].op == IR_IMUL_RRI64 && ops[i].r1 == ops[i].r2 &&
                    ops[i].r1 < 16u && ops[i].r1 != RSP && ops[i].r1 != RBP)
                {
                    int64_t im = (int64_t)ops[i].imm;
                    uint8_t sh_amt = (im == 2LL) ? 1u : ((im == 4LL) ? 2u : ((im == 8LL) ? 3u : 0u));
                    if (sh_amt != 0u) {
                        uint16_t og_i, ox_i; uint8_t ofl_i;
                        get_live_out(ops, i, n, wscr, ret_gp, og_i, ox_i, ofl_i);
                        if (ofl_i == 0u) {
                            ops[i] = {IR_SHL_I64, ops[i].r1, sh_amt, (uint8_t)(ops[i].flags & 1u), 0u, 0ULL};
                            changed = 1u;
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    return changed != 0u;
}

// ============================================================
// PART 3: Trap-Safe Natural-Loop LICM with 0-Trip Guarded Preheader
// ============================================================

// Parallel GPU-strided volatile-type token classifier (O(N / (blocks * 256)) instead of 1 serial thread!)
// Returns: 0 = not a volatile type decl, 1 = general volatile/atomic struct/typedef,
//          2 = standard glibc `typedef volatile int pthread_spinlock_t;` (checked per-function!).
__device__ inline uint32_t classify_volatile_type_token(
    const uint8_t* kinds, const int32_t* depths, const uint64_t* vals,
    uint32_t tok_start, uint32_t tok_end, uint32_t p)
{
    int32_t d = depths ? __ldg(depths + p) : 0;
    if (d <= 0) {
        uint32_t lim = (p > tok_start + 32u) ? (p - 32u) : tok_start;
        bool saw_tdef = false;
        for (int32_t q = (int32_t)p - 1; q >= (int32_t)lim; q--) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
            if (k == TK_TYPEDEF) { saw_tdef = true; break; }
        }
        if (!saw_tdef) return 0u;
        // Recognize exact glibc `<bits/pthreadtypes.h>` decl: `typedef volatile int pthread_spinlock_t;`
        if (vals && __ldg(kinds + p) == TK_VOLATILE) {
            uint32_t flim = (p + 8u < tok_end) ? (p + 8u) : tok_end;
            for (uint32_t q = p + 1u; q < flim; q++) {
                uint8_t k = __ldg(kinds + q);
                if (k == TK_SEMI) {
                    if (q >= p + 2u && __ldg(kinds + q - 1u) == TK_IDENT &&
                        __ldg(vals + q - 1u) == H_PTHREAD_SPINLOCK) {
                        return 2u;
                    }
                    break;
                }
                if (k == TK_LBRACE || k == TK_RBRACE || k == TK_COMMA) break;
            }
        }
        return 1u;
    }
    int32_t bal = 0;
    uint32_t lim = (p > tok_start + 512u) ? (p - 512u) : tok_start;
    int32_t open_brace = -1;
    for (int32_t q = (int32_t)p - 1; q >= (int32_t)lim; q--) {
        uint8_t k = __ldg(kinds + q);
        if (k == TK_RBRACE) { bal++; }
        else if (k == TK_LBRACE) {
            if (bal == 0) {
                if (!depths || __ldg(depths + q) == 0) { open_brace = q; break; }
            } else {
                bal--;
            }
        }
    }
    if (open_brace < 0) return 1u;
    int32_t prev = open_brace - 1;
    int32_t p_lim = (open_brace > (int32_t)tok_start + 16) ? (open_brace - 16) : (int32_t)tok_start;
    if (prev >= (int32_t)tok_start && __ldg(kinds + prev) == TK_RPAREN) {
        int pb = 1;
        int32_t r = prev - 1;
        int32_t r_lim = (prev > (int32_t)tok_start + 64) ? (prev - 64) : (int32_t)tok_start;
        while (r >= r_lim && pb > 0) {
            uint8_t rk = __ldg(kinds + r);
            if (rk == TK_RPAREN) pb++;
            else if (rk == TK_LPAREN) pb--;
            r--;
        }
        if (r >= (int32_t)tok_start && __ldg(kinds + r) != TK_ATTRIBUTE) {
            return 0u;
        }
    }
    for (int32_t q = prev; q >= p_lim; q--) {
        uint8_t k = __ldg(kinds + q);
        if (k == TK_STRUCT || k == TK_UNION) return 1u;
        if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
    }
    return 0u;
}

__global__ void k_scan_tu_volatile_types(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t blocks_per_tu,
    uint32_t* __restrict__ d_tu_has_vol_type,
    uint32_t* __restrict__ d_pch_has_vol_type)
{
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tu_blocks = num_tus * blocks_per_tu;

    if (bid >= tu_blocks) {
        if (!pch_ts.d_kind || pch_ts.total_tokens == 0u) return;
        uint32_t sub = bid - tu_blocks;
        uint32_t stride = blocks_per_tu * blockDim.x;
        for (uint32_t p = sub * blockDim.x + tid; p < pch_ts.total_tokens; p += stride) {
            uint8_t k = __ldg(pch_ts.d_kind + p);
            if (k == TK_VOLATILE || k == TK_ATOMIC) {
                uint32_t cls = classify_volatile_type_token(
                    pch_ts.d_kind, pch_ts.d_depth, pch_ts.d_val, 0u, pch_ts.total_tokens, p);
                if (cls != 0u) {
                    atomicOr(d_pch_has_vol_type, cls);
                    if (cls == 1u) return;
                }
            } else if (k == TK_IDENT && pch_ts.d_val && __ldg(pch_ts.d_val + p) == H_PTHREAD_SPINLOCK) {
                // If `pthread_spinlock_t` is re-typedef'd or embedded in a struct/union, fall back conservatively!
                uint32_t cls = classify_volatile_type_token(
                    pch_ts.d_kind, pch_ts.d_depth, pch_ts.d_val, 0u, pch_ts.total_tokens, p);
                if (cls == 1u) {
                    // Exclude the `typedef volatile int pthread_spinlock_t;` declaration itself!
                    bool is_own_decl = (p >= 2u && __ldg(pch_ts.d_kind + p - 2u) == TK_VOLATILE &&
                                        p + 1u < pch_ts.total_tokens && __ldg(pch_ts.d_kind + p + 1u) == TK_SEMI);
                    if (!is_own_decl) { atomicOr(d_pch_has_vol_type, 1u); return; }
                }
            }
        }
        return;
    }

    uint32_t t = bid / blocks_per_tu;
    uint32_t sub = bid % blocks_per_tu;
    if (t >= num_tus || !ts.d_kind) return;
    const TuDesc td = d_tus[t];
    uint32_t t_s = td.tok_start;
    uint32_t t_e = td.tok_start + td.tok_count;
    if (t_e > ts.total_tokens) t_e = ts.total_tokens;
    uint32_t stride = blocks_per_tu * blockDim.x;
    for (uint32_t p = t_s + sub * blockDim.x + tid; p < t_e; p += stride) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_VOLATILE || k == TK_ATOMIC) {
            uint32_t cls = classify_volatile_type_token(
                ts.d_kind, ts.d_depth, ts.d_val, t_s, t_e, p);
            if (cls != 0u) {
                atomicOr(&d_tu_has_vol_type[t], cls);
                if (cls == 1u) return;
            }
        } else if (k == TK_IDENT && ts.d_val && __ldg(ts.d_val + p) == H_PTHREAD_SPINLOCK) {
            uint32_t cls = classify_volatile_type_token(
                ts.d_kind, ts.d_depth, ts.d_val, t_s, t_e, p);
            if (cls == 1u) {
                bool is_own_decl = (p >= t_s + 2u && __ldg(ts.d_kind + p - 2u) == TK_VOLATILE &&
                                    p + 1u < t_e && __ldg(ts.d_kind + p + 1u) == TK_SEMI);
                if (!is_own_decl) { atomicOr(&d_tu_has_vol_type[t], 1u); return; }
            }
        }
    }
}

// Inspect function signature & body tokens `[sig_start .. fj.body_end]` (32-lane parallel volatile scan!):
//   - sets `out_has_vol = true` if `TK_VOLATILE` or `TK_ATOMIC` (or `pthread_spinlock_t` when `check_spinlock`)
//     appears anywhere in signature or body
//   - computes `out_restrict_gp_mask` (bit g in 0..5 set iff GP param g has `TK_RESTRICT` and is `TY_PTR`)
__device__ inline void inspect_func_tokens_for_licm_warp(
    const TokenStreamSoA& ts, const TokenStreamSoA& pch_ts,
    const TuDesc& tud, const FuncJob& fj, const TuEnv& env,
    uint32_t lane, bool check_spinlock, bool& out_has_vol, uint8_t& out_restrict_gp_mask)
{
    out_has_vol = true;
    out_restrict_gp_mask = 0u;

    bool in_pch = ((fj.func_flags & 256u) != 0u) && (pch_ts.d_kind != nullptr);
    const TokenStreamSoA& fts = in_pch ? pch_ts : ts;
    if (!fts.d_kind) return;

    uint32_t tu_beg = in_pch ? 0u : tud.tok_start;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;
    if (bs < tu_beg || bs > be || be >= fts.total_tokens) return;

    // 32-lane parallel volatile/atomic scan over function body `[bs .. be]` FIRST (32x faster!)
    uint32_t my_vol = 0u;
    for (uint32_t p = bs + lane; p <= be; p += 32u) {
        uint8_t k = __ldg(fts.d_kind + p);
        if (k == TK_VOLATILE || k == TK_ATOMIC ||
            (check_spinlock && k == TK_IDENT && fts.d_val && __ldg(fts.d_val + p) == H_PTHREAD_SPINLOCK)) {
            my_vol = 1u; break;
        }
    }
    if (__any_sync(0xFFFFFFFFu, my_vol != 0u)) {
        out_has_vol = true;
        return;
    }

    uint32_t vol_sig = 0u;
    uint32_t rmask_u = 0u;
    if (lane == 0u) {
        uint32_t rp = bs, lp = bs;
        bool found_params = false;
        {
            uint32_t p = bs;
            int guard = 0;
            while (p > tu_beg && guard < 32) {
                p--; guard++;
                uint8_t k = __ldg(fts.d_kind + p);
                if (k == TK_RPAREN) {
                    uint32_t m = fts.d_match ? __ldg(fts.d_match + p) : UINT32_MAX;
                    if (m < p && m >= tu_beg && __ldg(fts.d_kind + m) == TK_LPAREN) {
                        if (m > tu_beg && __ldg(fts.d_kind + m - 1u) == TK_ATTRIBUTE) { p = m - 1u; continue; }
                        rp = p; lp = m; found_params = true; break;
                    }
                    int dep = 1; uint32_t q = p;
                    while (q > tu_beg && dep > 0) {
                        q--;
                        uint8_t qk = __ldg(fts.d_kind + q);
                        if (qk == TK_RPAREN) dep++;
                        else if (qk == TK_LPAREN) dep--;
                    }
                    if (dep == 0) {
                        if (q > tu_beg && __ldg(fts.d_kind + q - 1u) == TK_ATTRIBUTE) { p = q - 1u; continue; }
                        rp = p; lp = q; found_params = true; break;
                    }
                    break;
                }
                if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
            }
        }
        uint32_t sig_start = found_params ? lp : bs;
        for (int back = 0; back < 16 && sig_start > tu_beg; back++) {
            uint8_t k = __ldg(fts.d_kind + sig_start - 1u);
            if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
            sig_start--;
        }
        for (uint32_t p = sig_start; p < bs; p++) {
            uint8_t k = __ldg(fts.d_kind + p);
            if (k == TK_VOLATILE || k == TK_ATOMIC ||
                (check_spinlock && k == TK_IDENT && fts.d_val && __ldg(fts.d_val + p) == H_PTHREAD_SPINLOCK)) {
                vol_sig = 1u; break;
            }
        }
        if (vol_sig == 0u && found_params && fj.sym_id < env.num_syms) {
            uint32_t tid = (fj.type_id != 0u && fj.type_id < env.max_types) ? fj.type_id : env.syms[fj.sym_id].type_id;
            if (tid < env.max_types) {
                const TypeRec fty = env.types[tid];
                if (fty.kind == TY_FUNC && fty.is_variadic == 0u) {
                    uint32_t p_idx = 0u, gp_idx = 0u;
                    int pdep = 0, bdep = 0;
                    bool cur_has_restrict = false;
                    auto finish_param = [&]() {
                        if (p_idx < fty.members_count && fty.members_start + p_idx < env.max_params) {
                            uint32_t ptid = env.params[fty.members_start + p_idx].type_id;
                            if (ptid < env.max_types) {
                                uint8_t pk = env.types[ptid].kind;
                                if (pk == TY_F32 || pk == TY_F64 || pk == TY_F80) {
                                } else if (pk == TY_STRUCT || pk == TY_UNION || pk == TY_I128 || pk == TY_U128 || pk == TY_VA_LIST) {
                                    gp_idx = 99u;
                                } else {
                                    if (gp_idx < 6u && (pk == TY_PTR || pk == TY_ARRAY) && cur_has_restrict) {
                                        rmask_u |= (1u << gp_idx);
                                    }
                                    gp_idx++;
                                }
                            }
                        }
                        p_idx++; cur_has_restrict = false;
                    };
                    for (uint32_t p = lp + 1u; p < rp; p++) {
                        uint8_t k = __ldg(fts.d_kind + p);
                        if (k == TK_LPAREN) { pdep++; continue; }
                        if (k == TK_RPAREN) { if (pdep > 0) pdep--; continue; }
                        if (k == TK_LBRACK) { bdep++; continue; }
                        if (k == TK_RBRACK) { if (bdep > 0) bdep--; continue; }
                        if (pdep == 0 && bdep == 0) {
                            if (k == TK_COMMA) finish_param();
                            else if (k == TK_RESTRICT) cur_has_restrict = true;
                        }
                    }
                    if (lp + 1u < rp) finish_param();
                }
            }
        }
    }
    out_has_vol = (__shfl_sync(0xFFFFFFFFu, vol_sig, 0) != 0u);
    out_restrict_gp_mask = (uint8_t)__shfl_sync(0xFFFFFFFFu, rmask_u, 0);
}

// Mark unescaped single-write `restrict` pointer parameter slots:
//   - bit 7 (`128u`): ANY single-store unescaped `restrict` pointer parameter slot
//   - bit 4 (`16u`):  STRICTLY read-only `restrict` pointer parameter slot
__device__ inline void mark_readonly_restrict_param_slots_warp(
    const IrOp* ops, uint32_t n, uint32_t lane, uint8_t restrict_gp_mask, LoopTcoWarpSmem& sm, const LoopTcoScratch& wscr)
{
    if (restrict_gp_mask == 0u || sm.ht_ovf != 0u) return;

    static constexpr uint8_t ABI_GP[6] = {RDI, RSI, RDX, RCX, R8, R9};
    int32_t my_s = -1;
    if (lane == 0u) {
        uint16_t clobbered = 0u;
        for (uint32_t i = 3u; i < n && i < 32u; i++) {
            const IrOp o = ops[i];
            if (o.flags & 1u) break;
            uint8_t op = o.op;
            if (op == IR_NOP) continue;
            if (op == IR_JMP || op == IR_JCC || op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_LEAVE || op == IR_RET) break;
            if (op == IR_MOV_MR64 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                for (int g = 0; g < 6; g++) {
                    if ((restrict_gp_mask & (1u << g)) && o.r2 == ABI_GP[g] && (clobbered & (1u << ABI_GP[g])) == 0u) {
                        int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == 8u && sm.ht_stores[s] == 1u) {
                            sm.ht_flags[s] |= 128u;
                        }
                    }
                }
            }
            clobbered |= wscr.op_gd[i];
        }
    }
    __syncwarp();

    // 6 lanes check the 6 ABI restrict param slots IN PARALLEL!
    if (lane < 6u && (restrict_gp_mask & (1u << lane))) {
        uint16_t clobbered = 0u;
        for (uint32_t i = 3u; i < n && i < 32u; i++) {
            const IrOp o = ops[i];
            if (o.flags & 1u) break;
            uint8_t op = o.op;
            if (op == IR_NOP) continue;
            if (op == IR_JMP || op == IR_JCC || op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_LEAVE || op == IR_RET) break;
            if (op == IR_MOV_MR64 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0 &&
                o.r2 == ABI_GP[lane] && (clobbered & (1u << ABI_GP[lane])) == 0u) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == 8u && sm.ht_stores[s] == 1u) my_s = s;
            }
            clobbered |= wscr.op_gd[i];
        }
    }
    if (my_s >= 0) {
        int s = my_s;
        int32_t disp = sm.ht_disp[s];
        uint16_t tracked_regs = 0u;
        bool ro_ok = true;

        for (uint32_t i = 3u; i < n && ro_ok; i++) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) {
                if (tracked_regs != 0u) { ro_ok = false; break; }
            }
            if (op == IR_NOP) continue;

            if (op == IR_MOV_RM64 && o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == disp) {
                if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                    tracked_regs |= (uint16_t)(1u << o.r1);
                    continue;
                }
                ro_ok = false; break;
            }
            if (op == IR_MOV_MR64 && o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == disp) {
                continue;
            }

            if (tracked_regs == 0u) continue;

            uint16_t gu = wscr.op_gu[i];
            uint16_t gd = wscr.op_gd[i];
            if ((gu & tracked_regs) != 0u) {
                uint8_t lw = 0u; bool lxmm = false;
                if (is_mem_load_op(op, lw, lxmm) && (o.flags & 0x30u) == 0u && (tracked_regs & (1u << o.r2))) {
                    if (!lxmm) tracked_regs &= (uint16_t)~(1u << o.r1);
                    continue;
                }
                if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && (tracked_regs & (1u << o.r1))) continue;
                if (op == IR_MOV_RR64 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && (tracked_regs & (1u << o.r2))) {
                    tracked_regs |= (uint16_t)(1u << o.r1); continue;
                }
                if (op == IR_LEA && o.r2 < 16u && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && (tracked_regs & (1u << o.r2))) {
                    tracked_regs |= (uint16_t)(1u << o.r1); continue;
                }
                if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP &&
                    o.r2 < 16u && (tracked_regs & (1u << o.r2)) && (tracked_regs & (1u << (o.aux & 0xFFu))) == 0u) {
                    tracked_regs |= (uint16_t)(1u << o.r1); continue;
                }
                if (op == IR_ADD_RR64 && o.r1 < 16u && o.r2 < 16u &&
                    ((tracked_regs & (1u << o.r1)) != 0u) != ((tracked_regs & (1u << o.r2)) != 0u)) {
                    tracked_regs |= (uint16_t)(1u << o.r1); continue;
                }
                ro_ok = false; break;
            }
            tracked_regs &= (uint16_t)~gd;
        }
        if (ro_ok) sm.ht_flags[s] |= 16u;
    }
    __syncwarp();
}

__device__ __forceinline__ bool is_pure_header_op(const IrOp& o) {
    uint8_t op = o.op;
    if ((o.flags & 0x30u) != 0u) return false;
    switch (op) {
        case IR_NOP:
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOV_RI64: case IR_MOV_RI32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64:
        case IR_CMP_RR64: case IR_TEST_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_CMP_RR32: case IR_TEST_RR32:
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64: case IR_CMP_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32: case IR_CMP_RI32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: case IR_IMUL_RRI32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_SETCC: case IR_LEA_SIB:
        case IR_PUSH: case IR_POP:
            return true;
        case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
        case IR_MOVSX_RM8: case IR_MOVZX_RM8: case IR_MOVSX_RM16: case IR_MOVZX_RM16:
            return (o.r2 == RBP && (int32_t)(int64_t)o.imm < 0);
        default:
            return false;
    }
}

__device__ __forceinline__ bool is_hoistable_alu_op(uint8_t op) {
    switch (op) {
        case IR_NOP:
        case IR_MOV_RR64: case IR_MOV_RR32: case IR_MOV_RI64: case IR_MOV_RI32:
        case IR_MOVSX_RR8: case IR_MOVZX_RR8: case IR_MOVSX_RR16: case IR_MOVZX_RR16: case IR_MOVSXD_RR:
        case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64:
        case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32:
        case IR_ADD_RI64: case IR_OR_RI64: case IR_AND_RI64: case IR_SUB_RI64: case IR_XOR_RI64:
        case IR_ADD_RI32: case IR_OR_RI32: case IR_AND_RI32: case IR_SUB_RI32: case IR_XOR_RI32:
        case IR_IMUL_RR64: case IR_IMUL_RR32: case IR_IMUL_RRI64: case IR_IMUL_RRI32:
        case IR_MUL64: case IR_IMUL64:
        case IR_CQO: case IR_CDQ: case IR_IDIV64: case IR_DIV64: case IR_IDIV32: case IR_DIV32:
        case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
        case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
        case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
        case IR_SHL_I64: case IR_SHR_I64: case IR_SAR_I64:
        case IR_SHL_I32: case IR_SHR_I32: case IR_SAR_I32:
        case IR_ROL_I64: case IR_ROR_I64: case IR_ROL_I32: case IR_ROR_I32:
        case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
        case IR_BSWAP32: case IR_BSWAP64: case IR_POPCNT32: case IR_POPCNT64:
        case IR_LEA_SIB:
        case IR_MOVSD_RR: case IR_MOVSS_RR: case IR_MOVQ_XR: case IR_MOVQ_RX: case IR_MOVD_XR: case IR_MOVD_RX:
        case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
        case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
        case IR_PXOR_XX: case IR_CVTSS2SD: case IR_CVTSD2SS:
        case IR_CVTSI2SD64: case IR_CVTSI2SS64: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
        case IR_PUSH: case IR_POP:
            return true;
        default:
            return false;
    }
}

__device__ __noinline__ void collect_jumps_warp(
    const IrOp* ops, uint32_t n, uint32_t lane, LoopTcoScratch& wscr)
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
                wscr.jmp_src[pos] = (uint16_t)i;
                wscr.jmp_tgt[pos] = (uint16_t)ops[i].imm;
            }
            cnt += add;
        } else {
            ovf = 1u;
        }
    }
    if (lane == 0u) {
        wscr.n_jmps  = cnt;
        wscr.jmp_ovf = ovf;
    }
    __syncwarp();
}

// Run one iteration of Natural-Loop LICM (hoisting innermost eligible loop); returns true if IR was modified!
__device__ __noinline__ bool run_licm_one_loop(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane,
    bool allow_non_rbp_loads, bool strict_alias, uint8_t restrict_gp_mask, uint16_t ret_gp,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr,
    uint32_t& io_hoisted_loop_mask_lo, uint32_t& io_hoisted_loop_mask_hi,
    bool& io_analysis_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 12u || n + 48u >= MAX_OPT_IR_OPS) return false;
    if (ops[2].op != IR_PROLOGUE_SUB_RSP || ops[2].aux > 16u || ops[2].imm > 0x20000000ULL) return false;

    // Fast 32-lane pre-check BEFORE classify_rbp_slots & compute_exact_liveness:
    // does ANY unhoisted backward `IR_JMP` have a valid pure loop header `JCC -> latch + 1`?
    uint32_t my_cand_loop = 0u;
    for (uint32_t latch = 5u + lane; latch + 1u < n; latch += 32u) {
        if (ops[latch].op != IR_JMP) continue;
        uint32_t hdr = (uint32_t)ops[latch].imm;
        if (hdr < 3u || hdr >= latch) continue;
        uint32_t lhash = ((hdr * 2654435761u) ^ (latch * 2246822519u)) & 63u;
        if (lhash < 32u ? ((io_hoisted_loop_mask_lo & (1u << lhash)) != 0u)
                        : ((io_hoisted_loop_mask_hi & (1u << (lhash - 32u))) != 0u)) {
            continue;
        }
        uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
        for (uint32_t k = hdr; k < hdr_lim; k++) {
            if (k > hdr && (ops[k].flags & 1u)) break;
            if (ops[k].op == IR_JCC) {
                if ((uint32_t)ops[k].imm == latch + 1u) my_cand_loop = 1u;
                break;
            }
            if (!is_pure_header_op(ops[k])) break;
        }
        if (my_cand_loop) break;
    }
    if (!__any_sync(0xFFFFFFFFu, my_cand_loop != 0u)) return false;

    if (!io_analysis_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        if (sm.ht_ovf != 0u) return false;
        compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
        collect_jumps_warp(ops, n, lane, wscr);
        mark_readonly_restrict_param_slots_warp(ops, n, lane, restrict_gp_mask, sm, wscr);
        io_analysis_valid = true;
    } else if (sm.ht_ovf != 0u) {
        return false;
    }

    uint32_t did_hoist = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;

    if (lane == 0u) {
        // Discover all single-entry natural loops `[hdr .. latch]` (pick smallest unhoisted eligible loop!)
        uint32_t best_hdr = 0u, best_latch = 0u, best_jcc = 0u;
        uint32_t best_span = UINT32_MAX;
        // Mode 1 = H1 statement prefix at body_start; Mode 2 = H2 pure header subexpr; Mode 3 = H3 body prefix expr
        uint32_t best_mode = 0u;
        uint32_t best_s = 0u, best_e = 0u; // hoisted range [best_s .. best_e] (inclusive)
        uint8_t  best_m2_kind = 0u;        // 0=64b, 1=s32 (MOVSXD_RM/MOV_MR32), 2=u32 (MOV_RM32/MOV_MR32)

        const bool use_jlist = use_fast && (wscr.jmp_ovf == 0u);
        const uint32_t j_lim = use_jlist ? wscr.n_jmps : (n - 1u);
        for (uint32_t ji = use_jlist ? 0u : 5u; ji < j_lim; ji++) {
            uint32_t latch = use_jlist ? (uint32_t)wscr.jmp_src[ji] : ji;
            if (latch < 5u || latch + 1u >= n || ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;
            uint32_t span = latch - hdr;
            if (span >= best_span) continue;

            // Avoid re-hoisting the exact same loop twice
            uint32_t lhash = ((hdr * 2654435761u) ^ (latch * 2246822519u)) & 63u;
            if (lhash < 32u ? ((io_hoisted_loop_mask_lo & (1u << lhash)) != 0u)
                            : ((io_hoisted_loop_mask_hi & (1u << (lhash - 32u))) != 0u)) {
                continue;
            }

            // 1. FAST FIRST: Verify pure side-effect-free loop header guard `[hdr .. jcc_idx]` with `jcc_target == latch + 1`!
            uint32_t jcc_idx = 0u;
            int32_t hdr_sp = 0;
            bool hdr_ok = false;
            uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
            for (uint32_t k = hdr; k < hdr_lim; k++) {
                if (k > hdr && (ops[k].flags & 1u)) break;
                const IrOp ko = ops[k];
                if (ko.op == IR_JCC) {
                    if ((uint32_t)ko.imm == latch + 1u && hdr_sp == 0) {
                        jcc_idx = k;
                        hdr_ok = true;
                    }
                    break;
                }
                if (!is_pure_header_op(ko)) break;
                if (ko.op == IR_PUSH) hdr_sp += 8;
                else if (ko.op == IR_POP) { hdr_sp -= 8; if (hdr_sp < 0) break; }
            }
            if (!hdr_ok) continue;

            uint32_t body_start = jcc_idx + 1u;
            if (body_start >= latch) continue;

            // 2. Verify single-entry natural loop via precomputed jump list (`O(n_jmps)`)!
            bool loop_ok = true;
            if (wscr.jmp_ovf == 0u) {
                uint32_t nj = wscr.n_jmps;
                for (uint32_t m = 0u; m < nj; m++) {
                    uint32_t k = (uint32_t)wscr.jmp_src[m];
                    uint32_t tgt = (uint32_t)wscr.jmp_tgt[m];
                    if (k < hdr || k > latch) {
                        if (tgt > hdr && tgt <= latch) { loop_ok = false; break; }
                    } else {
                        if (tgt < hdr) { loop_ok = false; break; }
                    }
                }
            } else {
                for (uint32_t k = 0u; k < n && loop_ok; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop == IR_JMP || kop == IR_JCC) {
                        uint32_t tgt = (uint32_t)ops[k].imm;
                        if (k < hdr || k > latch) {
                            if (tgt > hdr && tgt <= latch) loop_ok = false;
                        } else {
                            if (tgt < hdr) loop_ok = false;
                        }
                    }
                }
            }
            if (!loop_ok) continue;

            // Require no caller-saved GP reg or EFLAGS live across `hdr` or `body_start` (O(1) check BEFORE scanning loop!)
            static constexpr uint16_t PRESERVED_GP =
                (uint16_t)((1u << RBP) | (1u << RSP) | (1u << RBX) |
                           (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
            if ((wscr.live_gp[hdr] & ~PRESERVED_GP) != 0u || wscr.live_fl[hdr] != 0u) continue;
            if ((wscr.live_gp[body_start] & ~PRESERVED_GP) != 0u || wscr.live_fl[body_start] != 0u) continue;

            bool loop_has_non_rbp_store = false;
            uint8_t loop_non_rbp_store_w = 0u; // bit0=1B, bit1=2B, bit2=4B, bit3=8B, bit4=unknown
            uint16_t loop_xmm_written = 0u;
            uint32_t hc = sm.ht_count;
            for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                uint32_t s = (uint32_t)sm.ht_used[idx_s];
                sm.ht_flags[s] &= (uint8_t)~(32u | 64u);
                sm.ht_loop_stores[s] = 0u;
            }

            for (uint32_t k = hdr; k <= latch && loop_ok; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_REP_MOVSB || kop == IR_REP_STOSB ||
                    kop == IR_MFENCE || kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR ||
                    kop == IR_INLINE_ASM || kop == IR_RAW_BYTES || kop == IR_ASM_BARRIER ||
                    (ko.flags & 0x30u) != 0u) {
                    loop_ok = false;
                    break;
                }
                loop_xmm_written |= wscr.op_xd[k];

                uint8_t mw = 0u; bool mxmm = false;
                if (is_mem_store_op(kop, mw, mxmm)) {
                    if (ko.r1 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                        int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                            sm.ht_flags[s] |= 32u;
                            if (sm.ht_loop_stores[s] < 65534u) sm.ht_loop_stores[s]++;
                        } else {
                            loop_has_non_rbp_store = true;
                            loop_non_rbp_store_w |= (mw == 1u ? 1u : (mw == 2u ? 2u : (mw == 4u ? 4u : (mw == 8u ? 8u : 16u))));
                        }
                    } else {
                        loop_has_non_rbp_store = true;
                        loop_non_rbp_store_w |= (mw == 1u ? 1u : (mw == 2u ? 2u : (mw == 4u ? 4u : (mw == 8u ? 8u : 16u))));
                    }
                }
            }
            if (!loop_ok) continue;

            // 3A. Try Mode 1: Contiguous Hoistable Loop-Invariant Statement Prefix starting at `body_start`!
            //     (Handles `opt_licm_hoist`, `licm_zero_trip_guard` `cand1` + `cand2`!)
            {
                uint32_t cur_s = body_start;
                uint32_t hoisted_end = 0u;

                while (cur_s < latch) {
                    if (cur_s > body_start && (ops[cur_s].flags & 1u)) break;
                    // Scan one self-contained statement `[cur_s .. st_e]` ending in a store to an unescaped RBP slot
                    int32_t sp = 0;
                    uint16_t defined_gp = PRESERVED_GP;
                    uint16_t defined_xmm = (uint16_t)(~loop_xmm_written);
                    uint16_t restrict_regs = 0u;
                    bool stmt_ok = true;
                    bool found_end = false;
                    uint32_t st_e = cur_s;
                    int dst_slot = -1;

                    for (uint32_t k = cur_s; k < latch; k++) {
                        if (k > cur_s && (ops[k].flags & 1u)) { stmt_ok = false; break; }
                        const IrOp ko = ops[k];
                        uint8_t kop = ko.op;
                        if (kop == IR_NOP) continue;
                        if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && ko.r2 == RBP)) { stmt_ok = false; break; }

                        uint8_t mw = 0u; bool mxmm = false;
                        if (is_mem_store_op(kop, mw, mxmm)) {
                            // Must be the final store of the statement at sp == 0 to an unescaped RBP slot!
                            if (sp != 0 || ko.r1 != RBP || (int32_t)(int64_t)ko.imm >= 0) { stmt_ok = false; break; }
                            if ((!mxmm && (defined_gp & (1u << ko.r2)) == 0u) ||
                                (mxmm  && (defined_xmm & (1u << ko.r2)) == 0u)) { stmt_ok = false; break; }
                            int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                            if (s < 0 || (sm.ht_flags[s] & 1u) != 0u || sm.ht_width[s] != mw ||
                                sm.ht_loop_stores[s] != 1u) { stmt_ok = false; break; }
                            // Verify `s` is NOT read anywhere in `[hdr .. k]` (so we don't break loop-carried dep!)
                            bool read_before = false;
                            int32_t sd = sm.ht_disp[s];
                            for (uint32_t q = hdr; q <= k; q++) {
                                uint8_t qw = 0u; bool qxmm = false;
                                if (is_mem_load_op(ops[q].op, qw, qxmm) && ops[q].r2 == RBP &&
                                    (int32_t)(int64_t)ops[q].imm == sd) {
                                    read_before = true; break;
                                }
                            }
                            if (read_before) { stmt_ok = false; break; }
                            // Verify live-out of `k` has no caller-saved GP reg or flags or newly-defined XMM live!
                            uint16_t og, ox; uint8_t ofl;
                            get_live_out(ops, k, n, wscr, ret_gp, og, ox, ofl);
                            if ((og & ~PRESERVED_GP) != 0u || ofl != 0u || (ox & loop_xmm_written) != 0u) {
                                stmt_ok = false; break;
                            }
                            st_e = k;
                            dst_slot = s;
                            found_end = true;
                            break;
                        }

                        if (is_mem_load_op(kop, mw, mxmm)) {
                            if (ko.r2 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                                int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                                // Slot must be unescaped AND (not written in loop OR written by an already-hoisted prefix stmt!)
                                if (s < 0 || (sm.ht_flags[s] & 1u) != 0u) { stmt_ok = false; break; }
                                if ((sm.ht_flags[s] & 32u) != 0u && (sm.ht_flags[s] & 64u) == 0u) { stmt_ok = false; break; }
                                if (!mxmm) {
                                    defined_gp |= (uint16_t)(1u << ko.r1);
                                    if (kop == IR_MOV_RM64 && (sm.ht_flags[s] & 16u) != 0u) {
                                        restrict_regs |= (uint16_t)(1u << ko.r1);
                                    } else {
                                        restrict_regs &= (uint16_t)~(1u << ko.r1);
                                    }
                                } else {
                                    defined_xmm |= (uint16_t)(1u << ko.r1);
                                }
                                continue;
                            }
                            // Non-RBP load: strictly gated on `!vol` AND (`!loop_has_non_rbp_store` OR proven `restrict_ro` OR strict-aliasing disjoint width)!
                            if (!allow_non_rbp_loads || (defined_gp & (1u << ko.r2)) == 0u) { stmt_ok = false; break; }
                            bool sa_ok = strict_alias && (loop_non_rbp_store_w & (1u | 16u)) == 0u &&
                                         ((mw == 8u && (loop_non_rbp_store_w & 8u) == 0u) ||
                                          (mw == 4u && (loop_non_rbp_store_w & (4u | 8u)) == 0u));
                            if (loop_has_non_rbp_store && (restrict_regs & (1u << ko.r2)) == 0u && !sa_ok) { stmt_ok = false; break; }
                            if (!mxmm) {
                                defined_gp |= (uint16_t)(1u << ko.r1);
                                restrict_regs &= (uint16_t)~(1u << ko.r1);
                            } else {
                                defined_xmm |= (uint16_t)(1u << ko.r1);
                            }
                            continue;
                        }

                        if (!is_hoistable_alu_op(kop)) { stmt_ok = false; break; }
                        if (kop == IR_PUSH) sp += 8;
                        else if (kop == IR_POP) { sp -= 8; if (sp < 0) { stmt_ok = false; break; } }

                        uint16_t gu, gd, xu, xd;
                        bool wf, rf, pdef;
                        ir_op_reg_effects(ko, gu, gd, xu, xd, wf, rf, pdef);
                        if ((gu & ~defined_gp) != 0u || (xu & ~defined_xmm) != 0u) { stmt_ok = false; break; }

                        // Propagate `restrict_regs` through simple pointer offset arithmetic
                        uint16_t new_rr = (uint16_t)(restrict_regs & ~gd);
                        if ((kop == IR_ADD_RI64 || kop == IR_SUB_RI64) && (restrict_regs & (1u << ko.r1))) {
                            new_rr |= (uint16_t)(1u << ko.r1);
                        } else if (kop == IR_MOV_RR64 && (restrict_regs & (1u << ko.r2))) {
                            new_rr |= (uint16_t)(1u << ko.r1);
                        }
                        restrict_regs = new_rr;
                        defined_gp  |= gd;
                        defined_xmm |= xd;
                    }

                    if (!stmt_ok || !found_end || dst_slot < 0) break;
                    // Mark `dst_slot` as hoisted-written so subsequent statements in prefix can chain off it!
                    sm.ht_flags[dst_slot] |= 64u;
                    hoisted_end = st_e;
                    cur_s = st_e + 1u;
                }

                if (hoisted_end >= body_start) {
                    best_hdr = hdr; best_latch = latch; best_jcc = jcc_idx;
                    best_span = span; best_mode = 1u;
                    best_s = body_start; best_e = hoisted_end;
                    continue;
                }
            }

            // 3B. Try Mode 3: Hoistable Loop-Invariant Expression at `body_start` ending with `PUSH RAX` or `MOV_RR64 rtmp, RAX`
            //     (Handles `inner_only_ptr->x * (o + 2) + k` in `licm_nested_zero_inner`!)
            {
                int32_t sp = 0;
                uint16_t defined_gp = PRESERVED_GP;
                uint16_t defined_xmm = (uint16_t)(~loop_xmm_written);
                uint16_t restrict_regs = 0u;
                bool has_expensive = false;
                uint32_t best_ex_e = 0u;

                for (uint32_t k = body_start; k < latch && k < body_start + 24u; k++) {
                    if (k > body_start && (ops[k].flags & 1u)) break;
                    const IrOp ko = ops[k];
                    uint8_t kop = ko.op;
                    if (kop == IR_NOP) continue;
                    if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && ko.r2 == RBP)) break;

                    uint8_t mw = 0u; bool mxmm = false;
                    if (is_mem_store_op(kop, mw, mxmm)) break;

                    if (is_mem_load_op(kop, mw, mxmm)) {
                        if (ko.r2 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                            int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                            if (s < 0 || (sm.ht_flags[s] & (1u | 32u)) != 0u) break;
                            if (!mxmm) {
                                defined_gp |= (uint16_t)(1u << ko.r1);
                                if (kop == IR_MOV_RM64 && (sm.ht_flags[s] & 16u) != 0u) restrict_regs |= (uint16_t)(1u << ko.r1);
                                else restrict_regs &= (uint16_t)~(1u << ko.r1);
                            } else {
                                defined_xmm |= (uint16_t)(1u << ko.r1);
                            }
                        } else {
                            if (!allow_non_rbp_loads || (defined_gp & (1u << ko.r2)) == 0u) break;
                            bool sa_ok = strict_alias && (loop_non_rbp_store_w & (1u | 16u)) == 0u &&
                                         ((mw == 8u && (loop_non_rbp_store_w & 8u) == 0u) ||
                                          (mw == 4u && (loop_non_rbp_store_w & (4u | 8u)) == 0u));
                            if (loop_has_non_rbp_store && (restrict_regs & (1u << ko.r2)) == 0u && !sa_ok) break;
                            has_expensive = true;
                            if (!mxmm) {
                                defined_gp |= (uint16_t)(1u << ko.r1);
                                restrict_regs &= (uint16_t)~(1u << ko.r1);
                            } else {
                                defined_xmm |= (uint16_t)(1u << ko.r1);
                            }
                        }
                    } else if (is_hoistable_alu_op(kop)) {
                        if (kop == IR_PUSH) sp += 8;
                        else if (kop == IR_POP) { sp -= 8; if (sp < 0) break; }
                        uint16_t gu, gd, xu, xd;
                        bool wf, rf, pdef;
                        ir_op_reg_effects(ko, gu, gd, xu, xd, wf, rf, pdef);
                        if ((gu & ~defined_gp) != 0u || (xu & ~defined_xmm) != 0u) break;
                        if (kop == IR_IMUL_RR64 || kop == IR_IMUL_RR32 || kop == IR_IMUL_RRI64 || kop == IR_IMUL_RRI32 ||
                            kop == IR_IDIV64 || kop == IR_DIV64 || kop == IR_IDIV32 || kop == IR_DIV32) {
                            has_expensive = true;
                        }
                        uint16_t new_rr = (uint16_t)(restrict_regs & ~gd);
                        if ((kop == IR_ADD_RI64 || kop == IR_SUB_RI64) && (restrict_regs & (1u << ko.r1))) new_rr |= (uint16_t)(1u << ko.r1);
                        else if (kop == IR_MOV_RR64 && (restrict_regs & (1u << ko.r2))) new_rr |= (uint16_t)(1u << ko.r1);
                        restrict_regs = new_rr;
                        defined_gp  |= gd;
                        defined_xmm |= xd;
                    } else {
                        break;
                    }

                    // Candidate cut-point: `sp == 0`, `RAX` is the ONLY newly-live GP output, flags dead, >= 3 ops & has_expensive!
                    if (sp == 0 && has_expensive && k >= body_start + 2u) {
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, k, n, wscr, ret_gp, og, ox, ofl);
                        if ((og & ~(PRESERVED_GP | (1u << RAX))) == 0u && (og & (1u << RAX)) != 0u &&
                            ofl == 0u && (ox & loop_xmm_written) == 0u) {
                            best_ex_e = k;
                        }
                    }
                }
                if (best_ex_e >= body_start + 2u) {
                    best_hdr = hdr; best_latch = latch; best_jcc = jcc_idx;
                    best_span = span; best_mode = 3u;
                    best_s = body_start; best_e = best_ex_e;
                    continue;
                }
            }

            // 3C. Try Mode 2: Pure Non-Trapping Loop-Invariant Bound Expression inside Header `[hdr .. jcc_idx - 1]`!
            //     (Handles `j < jj + 16`, `k < kk + 16`, `i < ii + 16` in `01_gemm_tile_i32.c`!)
            for (uint32_t s_pos = hdr; s_pos + 2u < jcc_idx; s_pos++) {
                const IrOp o0 = ops[s_pos];
                const IrOp o1 = ops[s_pos + 1u];
                const IrOp o2 = ops[s_pos + 2u];
                // Match: `MOVSXD_RM/MOV_RM64 RAX, [RBP+d_inv]; ADD_RI32/SUB_RI32/ADD_RI64/SUB_RI64 RAX, imm; (optional MOVSXD_RR RAX, RAX)`
                if ((o0.op == IR_MOVSXD_RM || o0.op == IR_MOV_RM64 || o0.op == IR_MOV_RM32) &&
                    o0.r1 == RAX && o0.r2 == RBP && (int32_t)(int64_t)o0.imm < 0 &&
                    (o1.op == IR_ADD_RI32 || o1.op == IR_SUB_RI32 || o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64) &&
                    o1.r1 == RAX)
                {
                    int sl = slot_ht_find(sm, (int32_t)(int64_t)o0.imm);
                    if (sl >= 0 && (sm.ht_flags[sl] & (1u | 32u)) == 0u) {
                        uint32_t e_pos = s_pos + 1u;
                        if ((o2.op == IR_MOVSXD_RR || o2.op == IR_MOV_RR32) && o2.r1 == RAX && o2.r2 == RAX) {
                            e_pos = s_pos + 2u;
                        }
                        uint16_t og, ox; uint8_t ofl;
                        get_live_out(ops, e_pos, n, wscr, ret_gp, og, ox, ofl);
                        if (ofl == 0u && (og & (1u << RAX)) != 0u) {
                            best_hdr = hdr; best_latch = latch; best_jcc = jcc_idx;
                            best_span = span; best_mode = 2u;
                            best_s = s_pos; best_e = e_pos;
                            if (o1.op == IR_ADD_RI32 || o1.op == IR_SUB_RI32) {
                                best_m2_kind = (o0.op == IR_MOVSXD_RM || (e_pos == s_pos + 2u && o2.op == IR_MOVSXD_RR)) ? 1u : 2u;
                            } else {
                                best_m2_kind = 0u;
                            }
                            break;
                        }
                    }
                }
            }
        }

        // Perform the splice for `(best_hdr, best_latch, best_jcc, best_mode, best_s, best_e)`!
        if (best_mode != 0u) {
            uint32_t hdr = best_hdr;
            uint32_t latch = best_latch;
            uint32_t jcc_idx = best_jcc;
            uint32_t body_start = jcc_idx + 1u;
            uint32_t exit_target = latch + 1u;

            uint32_t out_p = 0u;
            bool ok_splice = true;
            uint32_t cur_frame = (uint32_t)ops[2].imm;
            int32_t  new_slot_disp = 0;

            if (best_mode == 2u || best_mode == 3u) {
                new_slot_disp = -(int32_t)(cur_frame + 8u);
                cur_frame = (cur_frame + 8u + 15u) & ~15u;
            }

            // 1. Copy `[0 .. hdr - 1]` 1-to-1
            for (uint32_t i = 0u; i < hdr; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }

            uint32_t preheader_entry = out_p;
            uint32_t new_hdr = 0u;
            uint32_t pre_jcc_pos = UINT32_MAX;
            uint32_t pre_jmp_pos = UINT32_MAX;

            if (best_mode == 2u) {
                // Pure non-trapping header subexpr `[best_s .. best_e]` hoisted unconditionally BEFORE `new_hdr`!
                uint32_t hlen = best_e - best_s + 1u;
                if (out_p + hlen + 1u + (n - hdr) + 4u >= MAX_OPT_IR_OPS) {
                    ok_splice = false;
                } else {
                    for (uint32_t k = best_s; k <= best_e; k++) {
                        IrOp ho = ops[k];
                        ho.flags &= 0x30u;
                        wscr.buf[out_p++] = ho;
                    }
                    uint8_t m2_st = (best_m2_kind != 0u) ? IR_MOV_MR32 : IR_MOV_MR64;
                    uint8_t m2_ld = (best_m2_kind == 1u) ? IR_MOVSXD_RM :
                                    ((best_m2_kind == 2u) ? IR_MOV_RM32 : IR_MOV_RM64);
                    wscr.buf[out_p++] = {m2_st, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)new_slot_disp};

                    new_hdr = out_p;
                    for (uint32_t i = hdr; i < n; i++) {
                        wscr.idx_map[i] = (uint16_t)out_p;
                        if (i == best_s) {
                            wscr.buf[out_p++] = {m2_ld, RAX, RBP, 0u, 0u, (uint64_t)(int64_t)new_slot_disp};
                        } else if (i > best_s && i <= best_e) {
                            // elided inside header!
                        } else {
                            wscr.buf[out_p++] = ops[i];
                        }
                    }
                    wscr.idx_map[n] = (uint16_t)out_p;
                }
            } else {
                // Mode 1 (hoisted stmt prefix) or Mode 3 (hoisted expr prefix):
                // Emit **0-TRIP GUARDED PREHEADER**:
                //   preheader_entry:
                //     [Duplicated Header Guard: hdr .. jcc_idx - 1]
                //     JCC exit_cond -> new_exit_target
                //     [Hoisted Prefix: best_s .. best_e] (+ MOV_MR64 [RBP-new_slot], RAX for Mode 3)
                //     JMP new_body_start
                //   new_hdr:
                //     [Header Guard: hdr .. jcc_idx]
                //   new_body_start:
                //     (Mode 3: MOV_RM64 RAX, [RBP-new_slot])
                //     [Rest of Body: best_e + 1 .. n - 1]
                uint32_t hdr_len = jcc_idx - hdr + 1u;
                uint32_t hoist_len = best_e - best_s + 1u;
                uint32_t est_len = hdr + hdr_len + hoist_len + 4u + (n - hdr);
                if (est_len >= MAX_OPT_IR_OPS) {
                    ok_splice = false;
                } else {
                    for (uint32_t k = hdr; k <= jcc_idx; k++) {
                        IrOp ho = ops[k];
                        ho.flags &= 0x30u;
                        if (k == jcc_idx) pre_jcc_pos = out_p;
                        wscr.buf[out_p++] = ho;
                    }
                    for (uint32_t k = best_s; k <= best_e; k++) {
                        IrOp ho = ops[k];
                        ho.flags &= 0x30u;
                        wscr.buf[out_p++] = ho;
                    }
                    if (best_mode == 3u) {
                        wscr.buf[out_p++] = {IR_MOV_MR64, RBP, RAX, 0u, 0u, (uint64_t)(int64_t)new_slot_disp};
                    }
                    pre_jmp_pos = out_p;
                    wscr.buf[out_p++] = {IR_JMP, 0, 0, 0u, 0u, 0ULL}; // patched to new_body_start below!

                    new_hdr = out_p;
                    for (uint32_t i = hdr; i <= jcc_idx; i++) {
                        wscr.idx_map[i] = (uint16_t)out_p;
                        wscr.buf[out_p++] = ops[i];
                    }
                    uint32_t new_body_start = out_p;
                    for (uint32_t i = body_start; i < n; i++) {
                        wscr.idx_map[i] = (uint16_t)out_p;
                        if (i >= best_s && i <= best_e) {
                            if (best_mode == 3u && i == best_s) {
                                wscr.buf[out_p++] = {IR_MOV_RM64, RAX, RBP, 0u, 0u, (uint64_t)(int64_t)new_slot_disp};
                            }
                            // else elided inside loop body!
                        } else {
                            wscr.buf[out_p++] = ops[i];
                        }
                    }
                    wscr.idx_map[n] = (uint16_t)out_p;

                    // Patch preheader's `JCC -> new_exit_target` and `JMP -> new_body_start`
                    wscr.buf[pre_jcc_pos].imm = (uint64_t)wscr.idx_map[exit_target];
                    wscr.buf[pre_jmp_pos].imm = (uint64_t)new_body_start;
                }
            }

            if (ok_splice) {
                // Update frame size in `wscr.buf[2]`
                wscr.buf[2].imm = (uint64_t)cur_frame;

                // Remap all original branches (iterate jump list when available -> 15x faster!)
                const bool use_jl_rm = use_fast && (wscr.jmp_ovf == 0u);
                const uint32_t rm_lim = use_jl_rm ? wscr.n_jmps : n;
                for (uint32_t mi = 0u; mi < rm_lim; mi++) {
                    uint32_t orig_i = use_jl_rm ? (uint32_t)wscr.jmp_src[mi] : mi;
                    if (orig_i >= best_s && orig_i <= best_e) continue;
                    uint8_t kop = ops[orig_i].op;
                    if (kop == IR_JMP || kop == IR_JCC) {
                        uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                        uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                        uint32_t nt = 0u;
                        if (orig_t == hdr) {
                            nt = (orig_i >= hdr && orig_i <= latch) ? new_hdr : preheader_entry;
                        } else {
                            nt = (orig_t <= n) ? (uint32_t)wscr.idx_map[orig_t] : out_p;
                        }
                        if (nt >= out_p) nt = out_p - 1u;
                        wscr.buf[out_k].imm = (uint64_t)nt;
                    }
                }

                // Allocate new slice in `d_ir_arena` (or write in-place if `out_p <= n`)
                if (out_p <= n) {
                    new_off = fm.ir_off;
                    new_len = out_p;
                    did_hoist = 1u;
                } else {
                    uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
                    if (alloc_off + out_p <= ir_arena_cap) {
                        new_off = alloc_off;
                        new_len = out_p;
                        did_hoist = 1u;
                    }
                }
                if (did_hoist != 0u) {
                    // Record new loop hash so we don't re-hoist this loop
                    uint32_t new_latch = (uint32_t)wscr.idx_map[latch];
                    uint32_t nhash = ((new_hdr * 2654435761u) ^ (new_latch * 2246822519u)) & 63u;
                    if (nhash < 32u) io_hoisted_loop_mask_lo |= (1u << nhash);
                    else             io_hoisted_loop_mask_hi |= (1u << (nhash - 32u));
                }
            }
        }
    }

    did_hoist = __shfl_sync(0xFFFFFFFFu, did_hoist, 0);
    if (did_hoist != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        for (uint32_t k = lane; k < new_len; k += 32u) {
            dst[k] = wscr.buf[k];
        }
        __syncwarp();
        if (d_ir_loc) {
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_len, wscr.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) {
            fm.ir_off = new_off;
            fm.ir_len = new_len;
        }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        io_analysis_valid = false;
        return true;
    }
    return false;
}

// ============================================================
// PART 3B: Invariant Row-Base Pointer Hoisting (`&arr[row + idx]` -> `row_base = &arr[row]; row_base[idx]`)
// Pure non-trapping integer `IR_LEA_SIB` hoisting before innermost natural loops (gated on `!CF_WRAPV`).
// ============================================================
__device__ __noinline__ bool run_row_base_hoist(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane, uint8_t restrict_gp_mask, uint16_t ret_gp,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr,
    bool& io_analysis_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 12u || n + 64u >= MAX_OPT_IR_OPS) return false;
    if (ops[2].op != IR_PROLOGUE_SUB_RSP || ops[2].aux > 16u || ops[2].imm > 0x20000000ULL) return false;

    // Fast 32-lane pre-filter: require at least one `IR_LEA_SIB`, one `IR_ADD_RR32`, and one backward `IR_JMP`!
    uint32_t my_bits = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        uint8_t op = ops[i].op;
        if (op == IR_LEA_SIB) my_bits |= 1u;
        else if (op == IR_ADD_RR32) my_bits |= 2u;
        else if (op == IR_JMP && (uint32_t)ops[i].imm < i) my_bits |= 4u;
    }
    for (int off = 16; off > 0; off >>= 1) my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, off);
    if ((my_bits & 7u) != 7u) return false;

    if (!io_analysis_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        if (sm.ht_ovf != 0u) return false;
        compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
        collect_jumps_warp(ops, n, lane, wscr);
        mark_readonly_restrict_param_slots_warp(ops, n, lane, restrict_gp_mask, sm, wscr);
        io_analysis_valid = true;
    } else if (sm.ht_ovf != 0u) {
        return false;
    }

    uint32_t did_hoist = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;

    if (lane == 0u) {
        static constexpr uint16_t PRESERVED_GP =
            (uint16_t)((1u << RBP) | (1u << RSP) | (1u << RBX) |
                       (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

        const bool use_jlist = use_fast && (wscr.jmp_ovf == 0u);
        const uint32_t j_lim = use_jlist ? wscr.n_jmps : (n - 1u);
        for (uint32_t ji = use_jlist ? 0u : 5u; ji < j_lim; ji++) {
            uint32_t latch = use_jlist ? (uint32_t)wscr.jmp_src[ji] : ji;
            if (latch < 5u || latch + 1u >= n || ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;

            // Require pure header with JCC -> latch + 1 and no nested back-edge inside `[hdr .. latch - 1]`
            uint32_t jcc_idx = 0u;
            bool hdr_ok = false;
            uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
            for (uint32_t k = hdr; k < hdr_lim; k++) {
                if (k > hdr && (ops[k].flags & 1u)) break;
                if (ops[k].op == IR_JCC) {
                    if ((uint32_t)ops[k].imm == latch + 1u) { jcc_idx = k; hdr_ok = true; }
                    break;
                }
                if (!is_pure_header_op(ops[k])) break;
            }
            if (!hdr_ok) continue;
            uint32_t body_start = jcc_idx + 1u;
            if (body_start >= latch) continue;

            // Single-entry natural innermost loop check via jump table
            bool loop_ok = true;
            if (wscr.jmp_ovf == 0u) {
                uint32_t nj = wscr.n_jmps;
                for (uint32_t m = 0u; m < nj; m++) {
                    uint32_t k = (uint32_t)wscr.jmp_src[m];
                    uint32_t tgt = (uint32_t)wscr.jmp_tgt[m];
                    if (k < hdr || k > latch) {
                        if (tgt > hdr && tgt <= latch) { loop_ok = false; break; }
                    } else if (k < latch) {
                        if (tgt <= k) { loop_ok = false; break; } // nested loop
                    }
                }
            } else {
                loop_ok = false;
            }
            if (!loop_ok) continue;
            if ((wscr.live_gp[hdr] & ~PRESERVED_GP) != 0u || wscr.live_fl[hdr] != 0u) continue;

            // Mark loop-written RBP slots (bit 5 = 32u) & reject calls/asm/atomics
            uint32_t hc = sm.ht_count;
            for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                sm.ht_flags[sm.ht_used[idx_s]] &= (uint8_t)~32u;
            }
            bool has_lea_sib = false;
            bool has_pos_rbp_store = false;
            uint16_t loop_def_gp = 0u;
            for (uint32_t k = hdr; k <= latch; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_REP_MOVSB || kop == IR_REP_STOSB ||
                    kop == IR_MFENCE || kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR ||
                    kop == IR_INLINE_ASM || kop == IR_RAW_BYTES || kop == IR_ASM_BARRIER ||
                    (ko.flags & 0x30u) != 0u) {
                    loop_ok = false;
                    break;
                }
                loop_def_gp |= wscr.op_gd[k];
                if (kop == IR_LEA_SIB) has_lea_sib = true;
                uint8_t mw = 0u; bool mxmm = false;
                if (is_mem_store_op(kop, mw, mxmm) && ko.r1 == RBP) {
                    int32_t sd = (int32_t)(int64_t)ko.imm;
                    if (sd < 0) {
                        int s = slot_ht_find(sm, sd);
                        if (s >= 0) sm.ht_flags[s] |= 32u;
                    } else {
                        has_pos_rbp_store = true;
                    }
                }
            }
            if (!loop_ok || !has_lea_sib) continue;
            uint16_t inv_callee_gp = (uint16_t)(PRESERVED_GP & ~((1u << RSP) | (1u << RBP)) & ~loop_def_gp);

            // Track intra-BB symbolic register provenance across `[body_start .. latch)` (in `wscr.rb` — ZERO local stack!)
            uint8_t*  r_kind  = wscr.rb.r_kind;
            int32_t*  r_disp  = wscr.rb.r_disp;
            int32_t*  r_disp2 = wscr.rb.r_disp2;
            uint32_t* r_pc0   = wscr.rb.r_pc0;
            uint32_t* r_pc1  = wscr.rb.r_pc1;
            uint32_t* r_pc2  = wscr.rb.r_pc2;
            uint32_t* r_pc3  = wscr.rb.r_pc3;
            int32_t*  r_off  = wscr.rb.r_off;
            uint8_t*  r_aux0 = wscr.rb.r_aux0;
            uint8_t*  r_aux1 = wscr.rb.r_aux1;
            auto reset_prov = [&]() {
                #pragma unroll
                for (int r = 0; r < 16; r++) r_kind[r] = 0u;
            };
            reset_prov();

            RowBaseEntry* entries = wscr.rb.entries;
            uint32_t n_entries = 0u;
            RowBaseRewrite* rews = wscr.rb.rews;
            uint32_t n_rews = 0u;

            for (uint32_t k = body_start; k < latch; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (ko.flags & 1u) reset_prov();
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) { reset_prov(); continue; }

                // Invalidate any PTR_SLOT (kind 1) if its register is read before its LEA_SIB
                uint16_t gu = wscr.op_gu[k];
                uint16_t gd = wscr.op_gd[k];

                if (kop == IR_LEA_SIB && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    uint8_t r_base = ko.r2;
                    uint8_t r_idx  = (uint8_t)(ko.aux & 0xFFu);
                    uint8_t sc     = (uint8_t)((ko.aux >> 8) & 0xFFu);
                    if (sc <= 3u && r_base < 16u && r_idx < 16u && r_base != r_idx &&
                        r_kind[r_base] == 1u && r_kind[r_idx] == 4u && r_pc1[r_idx] != UINT32_MAX &&
                        n_rews < 24u)
                    {
                        uint32_t ptr_def = r_pc0[r_base];
                        uint32_t add_pc  = r_pc0[r_idx];
                        uint32_t sext_pc = r_pc1[r_idx];
                        uint32_t sub_pc  = r_pc2[r_idx];
                        uint32_t ssext   = r_pc3[r_idx];
                        uint16_t og_k, ox_k; uint8_t ofl_k;
                        get_live_out(ops, k, n, wscr, ret_gp, og_k, ox_k, ofl_k);
                        bool base_dead = (ko.r1 == r_base) || ((og_k & (1u << r_base)) == 0u);
                        bool idx_dead  = (ko.r1 == r_idx)  || ((og_k & (1u << r_idx)) == 0u);
                        bool ptr_direct = (ops[ptr_def].op == IR_MOV_RM64 && ops[ptr_def].r2 == RBP);
                        int64_t new_d = (int64_t)(int32_t)(int64_t)ko.imm + ((int64_t)r_off[r_idx] << sc);
                        if (base_dead && idx_dead && ptr_direct &&
                            new_d >= -2147483648LL && new_d <= 2147483647LL)
                        {
                            // Ensure `ptr_def` isn't already claimed by another rewrite
                            bool ptr_dup = false;
                            for (uint32_t q = 0u; q < n_rews; q++) {
                                if (rews[q].ptr_def_pc == ptr_def || rews[q].add_pc == add_pc) { ptr_dup = true; break; }
                            }
                            if (!ptr_dup) {
                                int32_t p_disp   = r_disp[r_base];
                                int32_t rw_disp  = r_disp[r_idx];
                                int32_t rw_disp2 = r_disp2[r_idx];
                                uint8_t rw_u32   = (uint8_t)(r_aux0[r_idx] >> 4);
                                uint8_t rw2_u32  = (uint8_t)(r_aux0[r_idx] >> 5) & 1u;
                                rw_u32 &= 1u;
                                int found_e = -1;
                                for (uint32_t e = 0u; e < n_entries; e++) {
                                    if (entries[e].ptr_disp == p_disp && entries[e].row_disp == rw_disp &&
                                        entries[e].row_disp2 == rw_disp2 && entries[e].sc == sc &&
                                        entries[e].row_u32 == rw_u32 && entries[e].row2_u32 == rw2_u32) {
                                        found_e = (int)e; break;
                                    }
                                }
                                if (found_e < 0 && n_entries < 8u) {
                                    found_e = (int)n_entries;
                                    entries[n_entries++] = {p_disp, rw_disp, rw_disp2, 0, sc, rw_u32, rw2_u32};
                                }
                                if (found_e >= 0) {
                                    rews[n_rews++] = {k, ptr_def, add_pc, sext_pc, sub_pc, ssext,
                                                      (int32_t)new_d, (uint8_t)found_e, (uint8_t)(r_aux0[r_idx] & 1u), r_aux1[r_idx]};
                                }
                            }
                        }
                    }
                    r_kind[ko.r1] = 0u;
                    continue;
                }

                // Clear kind 1/3/4 if their register is read by any non-matching op (so we don't mutate a shared def!)
                uint16_t u_tmp = gu;
                while (u_tmp) {
                    int rb = __ffs((uint32_t)u_tmp) - 1;
                    u_tmp &= (uint16_t)(u_tmp - 1u);
                    if (r_kind[rb] == 1u) {
                        // Allow transferring PTR_SLOT ownership across a single dead-source MOV_RR64!
                        if (!(kop == IR_MOV_RR64 && ko.r2 == rb && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP)) {
                            r_kind[rb] = 0u;
                        }
                    } else if (r_kind[rb] == 4u && !(kop == IR_MOVSXD_RR && ko.r1 == rb && ko.r2 == rb && r_pc1[rb] == UINT32_MAX)) {
                        r_kind[rb] = 0u;
                    }
                }

                if (kop == IR_MOV_RM64 && ko.r2 == RBP && (int32_t)(int64_t)ko.imm < 0 &&
                    ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP)
                {
                    int32_t d = (int32_t)(int64_t)ko.imm;
                    int s = slot_ht_find(sm, d);
                    if (s >= 0 && (sm.ht_flags[s] & (1u | 32u)) == 0u && sm.ht_width[s] == 8u) {
                        r_kind[ko.r1] = 1u;
                        r_disp[ko.r1] = d;
                        r_pc0[ko.r1]  = k;
                    } else {
                        r_kind[ko.r1] = 0u;
                    }
                    continue;
                }
                if ((kop == IR_MOVSXD_RM || kop == IR_MOV_RM32) && ko.r2 == RBP &&
                    ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP)
                {
                    int32_t d = (int32_t)(int64_t)ko.imm;
                    bool inv_i32 = false;
                    if (d < 0) {
                        int s = slot_ht_find(sm, d);
                        if (s >= 0 && (sm.ht_flags[s] & 32u) == 0u) {
                            if ((sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == 4u) {
                                inv_i32 = true;
                            } else if (((sm.ht_meta[s] >> 8) & ~(4u | 8u)) == 0u && (sm.ht_meta[s] >> 8) != 0u &&
                                       !rbp_disp_overlaps_lea(sm, d, 8)) {
                                // Clean unescaped slot accessed at 4B/8B widths across scopes (e.g. reused local or 7th+ stack arg)
                                // and never written inside the inner loop!
                                bool ov = false;
                                for (uint32_t q = 0u; q < hc; q++) {
                                    uint32_t s2 = (uint32_t)sm.ht_used[q];
                                    if ((int)s2 == s) continue;
                                    int32_t d2 = sm.ht_disp[s2];
                                    int32_t w2 = (sm.ht_width[s2] > 0u && sm.ht_width[s2] <= 8u) ? (int32_t)sm.ht_width[s2] : 8;
                                    if (d < d2 + w2 && d2 < d + 8) { ov = true; break; }
                                }
                                if (!ov) inv_i32 = true;
                            }
                        }
                    } else if (d >= 16 && (d & 7) == 0 && !has_pos_rbp_store && sm.lea_ovf == 0u) {
                        inv_i32 = true;
                    }
                    if (inv_i32) {
                        r_kind[ko.r1]  = 2u;
                        r_disp[ko.r1]  = d;
                        r_disp2[ko.r1] = 0;
                        r_aux0[ko.r1]  = (kop == IR_MOV_RM32) ? 16u : 0u;
                    } else if (kop == IR_MOVSXD_RM && d < 0) {
                        r_kind[ko.r1] = 3u;
                        r_off[ko.r1]  = 0;
                        r_pc2[ko.r1]  = UINT32_MAX;
                        r_pc3[ko.r1]  = UINT32_MAX;
                    } else {
                        r_kind[ko.r1] = 0u;
                    }
                    continue;
                }
                if ((kop == IR_MOV_RR64 || kop == IR_MOV_RR32 || kop == IR_MOVSXD_RR) &&
                    ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP &&
                    !(kop == IR_MOVSXD_RR && ko.r1 == ko.r2)) {
                    if (kop == IR_MOV_RR64 && r_kind[ko.r2] == 1u) {
                        uint16_t og_m, ox_m; uint8_t ofl_m;
                        get_live_out(ops, k, n, wscr, ret_gp, og_m, ox_m, ofl_m);
                        if (ko.r1 == ko.r2 || (og_m & (1u << ko.r2)) == 0u) {
                            uint8_t src_r = ko.r2;
                            int32_t pd = r_disp[src_r];
                            uint32_t pp = r_pc0[src_r];
                            r_kind[src_r] = 0u;
                            r_kind[ko.r1] = 1u;
                            r_disp[ko.r1] = pd;
                            r_pc0[ko.r1]  = pp;
                        } else {
                            r_kind[ko.r2] = 0u;
                            r_kind[ko.r1] = 0u;
                        }
                    } else if (r_kind[ko.r2] == 2u) {
                        r_kind[ko.r1]  = 2u;
                        r_disp[ko.r1]  = r_disp[ko.r2];
                        r_disp2[ko.r1] = r_disp2[ko.r2];
                        r_aux0[ko.r1]  = r_aux0[ko.r2];
                    } else if ((kop == IR_MOVSXD_RR || kop == IR_MOV_RR32) &&
                               (inv_callee_gp & (1u << ko.r2)) != 0u) {
                        // Loop-invariant callee-saved GP register (e.g. 7th+ arg `filterSize` in R14)
                        r_kind[ko.r1]  = 2u;
                        r_disp[ko.r1]  = 1 + (int32_t)ko.r2; // encoded 1..15 (disjoint from <0 and >=16)
                        r_disp2[ko.r1] = 0;
                        r_aux0[ko.r1]  = (kop == IR_MOV_RR32) ? 16u : 0u;
                    } else {
                        r_kind[ko.r1] = 0u;
                    }
                    continue;
                }
                if (kop == IR_IMUL_RR32 && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    bool r2_inv_gp = (r_kind[ko.r2] == 0u && (inv_callee_gp & (1u << ko.r2)) != 0u);
                    if (r_kind[ko.r1] == 2u && r_disp2[ko.r1] == 0 &&
                        ((r_kind[ko.r2] == 2u && r_disp2[ko.r2] == 0) || r2_inv_gp)) {
                        r_disp2[ko.r1] = r2_inv_gp ? (1 + (int32_t)ko.r2) : r_disp[ko.r2];
                        uint8_t r2_u = r2_inv_gp ? 0u : (uint8_t)(r_aux0[ko.r2] & 16u);
                        r_aux0[ko.r1]  = (uint8_t)((r_aux0[ko.r1] & 16u) | (r2_u << 1));
                    } else {
                        r_kind[ko.r1] = 0u;
                    }
                    continue;
                }
                if ((kop == IR_ADD_RI32 || kop == IR_SUB_RI32) && ko.r1 < 16u && r_kind[ko.r1] == 3u &&
                    r_pc2[ko.r1] == UINT32_MAX && wscr.live_fl[k + 1u] == 0u)
                {
                    int64_t delta = (kop == IR_ADD_RI32) ? (int64_t)(int32_t)(int64_t)ko.imm
                                                         : -(int64_t)(int32_t)(int64_t)ko.imm;
                    if (delta >= -1024LL && delta <= 1024LL) {
                        r_off[ko.r1] = (int32_t)delta;
                        r_pc2[ko.r1] = k;
                        r_pc3[ko.r1] = UINT32_MAX;
                        continue;
                    }
                }
                if (kop == IR_MOVSXD_RR && ko.r1 == ko.r2 && ko.r1 < 16u) {
                    uint8_t r = ko.r1;
                    if (r_kind[r] == 2u) {
                        continue;
                    }
                    if (r_kind[r] == 3u && r_pc2[r] != UINT32_MAX && r_pc3[r] == UINT32_MAX) {
                        r_pc3[r] = k;
                        continue;
                    }
                    if (r_kind[r] == 4u && r_pc1[r] == UINT32_MAX) {
                        r_pc1[r] = k;
                        continue;
                    }
                }
                if (kop == IR_ADD_RR32 && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != ko.r2 &&
                    ko.r1 != RSP && ko.r1 != RBP && wscr.live_fl[k + 1u] == 0u)
                {
                    uint8_t r1 = ko.r1, r2 = ko.r2;
                    if (r_kind[r1] == 3u && r_kind[r2] == 2u) {
                        int32_t rwd = r_disp[r2];
                        int32_t rwd2 = r_disp2[r2];
                        uint8_t ufl = (uint8_t)(r_aux0[r2] & 48u);
                        int32_t voff = r_off[r1];
                        uint32_t spc = r_pc2[r1], ssext = r_pc3[r1];
                        r_kind[r1]  = 4u;
                        r_disp[r1]  = rwd;
                        r_disp2[r1] = rwd2;
                        r_pc0[r1]   = k;
                        r_pc1[r1]   = UINT32_MAX; // awaits IR_MOVSXD_RR!
                        r_pc2[r1]   = spc;
                        r_pc3[r1]   = ssext;
                        r_off[r1]   = voff;
                        r_aux0[r1]  = (uint8_t)(1u | ufl); // var_is_r1 + u32 flags
                        r_aux1[r1]  = r1;
                        continue;
                    }
                    if (r_kind[r1] == 2u && r_kind[r2] == 3u) {
                        int32_t rwd = r_disp[r1];
                        int32_t rwd2 = r_disp2[r1];
                        uint8_t ufl = (uint8_t)(r_aux0[r1] & 48u);
                        int32_t voff = r_off[r2];
                        uint32_t spc = r_pc2[r2], ssext = r_pc3[r2];
                        r_kind[r1]  = 4u;
                        r_disp[r1]  = rwd;
                        r_disp2[r1] = rwd2;
                        r_pc0[r1]   = k;
                        r_pc1[r1]   = UINT32_MAX; // awaits IR_MOVSXD_RR!
                        r_pc2[r1]   = spc;
                        r_pc3[r1]   = ssext;
                        r_off[r1]   = voff;
                        r_aux0[r1]  = ufl; // var is r2 + u32 flags!
                        r_aux1[r1]  = r2;
                        continue;
                    }
                }

                // Default: clear provenance of any overwritten GP regs
                uint16_t d_tmp = gd;
                while (d_tmp) {
                    int rb = __ffs((uint32_t)d_tmp) - 1;
                    d_tmp &= (uint16_t)(d_tmp - 1u);
                    r_kind[rb] = 0u;
                }
            }

            if (n_rews == 0u || n_entries == 0u) continue;
            uint32_t pre_ops = n_entries * 7u;
            if (n + pre_ops + 4u >= MAX_OPT_IR_OPS) continue;

            // Allocate one 8-byte stack slot per unique `(ptr_disp, row_disp, row_disp2, sc)`
            uint32_t cur_frame = (uint32_t)ops[2].imm;
            for (uint32_t e = 0u; e < n_entries; e++) {
                cur_frame += 8u;
                entries[e].new_disp = -(int32_t)cur_frame;
            }
            cur_frame = (cur_frame + 15u) & ~15u;

            // Apply rewrites directly to a working copy in `wscr.buf`!
            uint32_t out_p = 0u;
            for (uint32_t i = 0u; i < hdr; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.buf[2].imm = (uint64_t)cur_frame;

            uint32_t preheader_entry = out_p;
            auto emit_load_row_op = [&](uint8_t dst, int32_t rdisp, uint8_t is_u32) {
                if (rdisp >= 1 && rdisp <= 15) {
                    wscr.buf[out_p++] = {is_u32 ? IR_MOV_RR32 : IR_MOVSXD_RR, dst, (uint8_t)(rdisp - 1), 0u, 0u, 0ULL};
                } else {
                    wscr.buf[out_p++] = {is_u32 ? IR_MOV_RM32 : IR_MOVSXD_RM, dst, RBP, 0u, 0u, (uint64_t)(int64_t)rdisp};
                }
            };
            for (uint32_t e = 0u; e < n_entries; e++) {
                if (entries[e].row_disp2 != 0) {
                    emit_load_row_op(RAX, entries[e].row_disp,  entries[e].row_u32);
                    emit_load_row_op(RCX, entries[e].row_disp2, entries[e].row2_u32);
                    wscr.buf[out_p++] = {IR_IMUL_RR32, RAX, RCX, 0u, 0u, 0ULL};
                    wscr.buf[out_p++] = {IR_MOVSXD_RR, RCX, RAX, 0u, 0u, 0ULL};
                    wscr.buf[out_p++] = {IR_MOV_RM64,  RAX, RBP, 0u, 0u, (uint64_t)(int64_t)entries[e].ptr_disp};
                } else {
                    wscr.buf[out_p++] = {IR_MOV_RM64,  RAX, RBP, 0u, 0u, (uint64_t)(int64_t)entries[e].ptr_disp};
                    emit_load_row_op(RCX, entries[e].row_disp,  entries[e].row_u32);
                }
                wscr.buf[out_p++] = {IR_LEA_SIB,   RAX, RAX, 0u, ((uint32_t)entries[e].sc << 8) | (uint32_t)RCX, 0ULL};
                wscr.buf[out_p++] = {IR_MOV_MR64,  RBP, RAX, 0u, 0u, (uint64_t)(int64_t)entries[e].new_disp};
            }

            uint32_t new_hdr = out_p;
            for (uint32_t i = hdr; i < n; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.idx_map[n] = (uint16_t)out_p;

            // Patch rewritten loop body ops in `wscr.buf`!
            for (uint32_t r = 0u; r < n_rews; r++) {
                const RowBaseRewrite& rw = rews[r];
                int32_t ndisp = entries[rw.entry_idx].new_disp;
                uint32_t p_out = (uint32_t)wscr.idx_map[rw.ptr_def_pc];
                uint32_t a_out = (uint32_t)wscr.idx_map[rw.add_pc];
                uint32_t e_out = (uint32_t)wscr.idx_map[rw.add_sext_pc];
                uint32_t l_out = (uint32_t)wscr.idx_map[rw.lea_pc];

                wscr.buf[p_out].imm = (uint64_t)(int64_t)ndisp;
                if (rw.var_is_r1) {
                    wscr.buf[a_out] = {IR_NOP, 0, 0, (uint8_t)(wscr.buf[a_out].flags & 1u), 0u, 0ULL};
                } else {
                    wscr.buf[a_out] = {IR_MOV_RR64, wscr.buf[a_out].r1, rw.var_src_reg,
                                       (uint8_t)(wscr.buf[a_out].flags & 1u), 0u, 0ULL};
                }
                wscr.buf[e_out] = {IR_NOP, 0, 0, (uint8_t)(wscr.buf[e_out].flags & 1u), 0u, 0ULL};
                if (rw.sub_pc != UINT32_MAX) {
                    uint32_t s_out = (uint32_t)wscr.idx_map[rw.sub_pc];
                    wscr.buf[s_out] = {IR_NOP, 0, 0, (uint8_t)(wscr.buf[s_out].flags & 1u), 0u, 0ULL};
                }
                if (rw.sub_sext_pc != UINT32_MAX) {
                    uint32_t ss_out = (uint32_t)wscr.idx_map[rw.sub_sext_pc];
                    wscr.buf[ss_out] = {IR_NOP, 0, 0, (uint8_t)(wscr.buf[ss_out].flags & 1u), 0u, 0ULL};
                }
                wscr.buf[l_out].imm = (uint64_t)(int64_t)rw.new_lea_disp;
            }

            // Remap all jumps (iterate jump list when available!)
            const bool use_jl_rm = use_fast && (wscr.jmp_ovf == 0u);
            const uint32_t rm_lim = use_jl_rm ? wscr.n_jmps : n;
            for (uint32_t mi = 0u; mi < rm_lim; mi++) {
                uint32_t orig_i = use_jl_rm ? (uint32_t)wscr.jmp_src[mi] : mi;
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                    uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                    uint32_t nt = 0u;
                    if (orig_t == hdr) {
                        nt = (orig_i >= hdr && orig_i <= latch) ? new_hdr : preheader_entry;
                    } else {
                        nt = (orig_t <= n) ? (uint32_t)wscr.idx_map[orig_t] : out_p;
                    }
                    if (nt >= out_p) nt = out_p - 1u;
                    wscr.buf[out_k].imm = (uint64_t)nt;
                }
            }

            uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
            if (alloc_off + out_p <= ir_arena_cap) {
                new_off = alloc_off;
                new_len = out_p;
                did_hoist = 1u;
            }
            break;
        }
    }

    did_hoist = __shfl_sync(0xFFFFFFFFu, did_hoist, 0);
    if (did_hoist != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        for (uint32_t k = lane; k < new_len; k += 32u) dst[k] = wscr.buf[k];
        __syncwarp();
        if (d_ir_loc) {
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_len, wscr.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) { fm.ir_off = new_off; fm.ir_len = new_len; }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        io_analysis_valid = false;
        return true;
    }
    return false;
}

// ============================================================
// PART 3D: Store-Free / Disjoint-Struct-Field / Strict-Aliasing Invariant Load LICM
//   Handles BOTH top-tested (`IR_JMP`) AND bottom-tested `do-while` (`IR_JCC`) call-free loops!
//   Hoists unconditionally-executed `[s + const_disp]` loads (`s` in unescaped invariant RBP slot)
//   into preheader stack slots (subsequently promoted to GP/XMM registers by `ir_opt_regalloc.cu`).
// ============================================================
__device__ __noinline__ bool run_struct_load_licm(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane,
    bool strict_alias, uint8_t restrict_gp_mask, uint16_t ret_gp,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr,
    bool& io_analysis_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 12u || n + 64u >= MAX_OPT_IR_OPS) return false;
    if (ops[2].op != IR_PROLOGUE_SUB_RSP || ops[2].aux > 16u || ops[2].imm > 0x20000000ULL) return false;

    // Fast 32-lane pre-check: require at least one non-RBP memory load AND one backward branch
    uint32_t my_bits = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if ((op == IR_JMP || op == IR_JCC) && (uint32_t)o.imm < i) my_bits |= 1u;
        uint8_t mw = 0u; bool mx = false;
        if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, mx) && o.r2 != RBP && o.r2 != RSP) my_bits |= 2u;
    }
    for (int off = 16; off > 0; off >>= 1) my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, off);
    if ((my_bits & 3u) != 3u) return false;

    if (!io_analysis_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        if (sm.ht_ovf != 0u) return false;
        compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
        collect_jumps_warp(ops, n, lane, wscr);
        mark_readonly_restrict_param_slots_warp(ops, n, lane, restrict_gp_mask, sm, wscr);
        io_analysis_valid = true;
    } else if (sm.ht_ovf != 0u) {
        return false;
    }
    if (wscr.jmp_ovf != 0u) return false;

    uint32_t did_hoist = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;

    if (lane == 0u) {
        static constexpr uint16_t PRESERVED_GP =
            (uint16_t)((1u << RBP) | (1u << RSP) | (1u << RBX) |
                       (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

        int32_t*  ptr_slot = wscr.sl.ptr_slot;
        int32_t*  ptr_off  = wscr.sl.ptr_off;
        int32_t*  st_slot  = wscr.sl.st_slot;
        int32_t*  st_disp  = wscr.sl.st_disp;
        uint8_t*  st_w     = wscr.sl.st_w;

        auto reset_ptrs = [&]() {
            #pragma unroll
            for (int r = 0; r < 16; r++) { ptr_slot[r] = 0; ptr_off[r] = 0; }
        };
        auto step_ptr_prov = [&](const IrOp& ko, uint32_t k) {
            uint8_t kop = ko.op;
            if (kop == IR_MOV_RM64 && ko.r2 == RBP && (ko.flags & 0x30u) == 0u &&
                (int32_t)(int64_t)ko.imm < 0 && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                int32_t d = (int32_t)(int64_t)ko.imm;
                int s = slot_ht_find(sm, d);
                if (s >= 0 && (sm.ht_flags[s] & (1u | 32u)) == 0u && sm.ht_width[s] == 8u) {
                    ptr_slot[ko.r1] = d;
                    ptr_off[ko.r1]  = 0;
                    return;
                }
            }
            if (kop == IR_MOV_RR64 && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                ptr_slot[ko.r1] = ptr_slot[ko.r2];
                ptr_off[ko.r1]  = ptr_off[ko.r2];
                return;
            }
            if (kop == IR_LEA && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP && ptr_slot[ko.r2] < 0) {
                int64_t noff = (int64_t)ptr_off[ko.r2] + (int64_t)(int32_t)(int64_t)ko.imm;
                if (noff >= -2147483648LL && noff <= 2147483647LL) {
                    ptr_slot[ko.r1] = ptr_slot[ko.r2];
                    ptr_off[ko.r1]  = (int32_t)noff;
                    return;
                }
            }
            if ((kop == IR_ADD_RI64 || kop == IR_SUB_RI64) && ko.r1 < 16u && ptr_slot[ko.r1] < 0) {
                int64_t d = (int64_t)(int32_t)(int64_t)ko.imm;
                int64_t noff = (kop == IR_ADD_RI64) ? ((int64_t)ptr_off[ko.r1] + d) : ((int64_t)ptr_off[ko.r1] - d);
                if (noff >= -2147483648LL && noff <= 2147483647LL) {
                    ptr_off[ko.r1] = (int32_t)noff;
                    return;
                }
            }
            uint16_t gd = wscr.op_gd[k];
            while (gd) {
                int rb = __ffs((uint32_t)gd) - 1;
                gd &= (uint16_t)(gd - 1u);
                ptr_slot[rb] = 0; ptr_off[rb] = 0;
            }
        };

        const uint32_t j_lim = use_fast ? wscr.n_jmps : (n - 1u);
        for (uint32_t ji = use_fast ? 0u : 5u; ji < j_lim; ji++) {
            uint32_t latch = use_fast ? (uint32_t)wscr.jmp_src[ji] : ji;
            if (latch < 5u || latch + 1u >= n) continue;
            uint8_t lop = ops[latch].op;
            if (lop != IR_JMP && lop != IR_JCC) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;

            bool is_dowhile = (lop == IR_JCC);
            uint32_t jcc_idx = hdr;
            uint32_t body_start = hdr;

            if (!is_dowhile) {
                bool hdr_ok = false;
                int32_t hdr_sp = 0;
                uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
                for (uint32_t k = hdr; k < hdr_lim; k++) {
                    if (k > hdr && (ops[k].flags & 1u)) break;
                    const IrOp ko = ops[k];
                    if (ko.op == IR_JCC) {
                        if ((uint32_t)ko.imm == latch + 1u && hdr_sp == 0) { jcc_idx = k; hdr_ok = true; }
                        break;
                    }
                    if (!is_pure_header_op(ko)) break;
                    if (ko.op == IR_PUSH) hdr_sp += 8;
                    else if (ko.op == IR_POP) { hdr_sp -= 8; if (hdr_sp < 0) break; }
                }
                if (hdr_ok) {
                    body_start = jcc_idx + 1u;
                    if (body_start >= latch) continue;
                } else {
                    // Also recognize pre-CFG bottom-tested `do-while` loops: `IR_JCC -> latch+1; IR_JMP hdr`!
                    int32_t q = (int32_t)latch - 1;
                    while (q > (int32_t)hdr && ops[q].op == IR_NOP) q--;
                    if (q > (int32_t)hdr && ops[q].op == IR_JCC && (uint32_t)ops[q].imm == latch + 1u) {
                        is_dowhile = true;
                        body_start = hdr;
                    } else {
                        continue;
                    }
                }
            }

            // Single-entry natural loop check via jump table
            bool loop_ok = true;
            uint32_t nj = wscr.n_jmps;
            for (uint32_t m = 0u; m < nj; m++) {
                uint32_t k = (uint32_t)wscr.jmp_src[m];
                uint32_t tgt = (uint32_t)wscr.jmp_tgt[m];
                if (k < hdr || k > latch) {
                    if (tgt > hdr && tgt <= latch) { loop_ok = false; break; }
                } else {
                    if (tgt < hdr) { loop_ok = false; break; }
                }
            }
            if (!loop_ok) continue;
            if ((wscr.live_gp[hdr] & ~PRESERVED_GP) != 0u || wscr.live_fl[hdr] != 0u) continue;
            if (!is_dowhile && ((wscr.live_gp[body_start] & ~PRESERVED_GP) != 0u || wscr.live_fl[body_start] != 0u)) continue;

            // Fast 32-op pre-check BEFORE Pass A & Pass B: Pass C only inspects `[body_start .. min(body_start+32, latch))`!
            // If there is ZERO non-RBP load from an unescaped 8-byte RBP pointer slot in that prefix, skip Pass A & Pass B!
            int32_t cand_psl[4];
            uint32_t n_cand_psl = 0u;
            bool cand_ovf = false;
            if (use_fast) {
                reset_ptrs();
                uint32_t scan_lim0 = (body_start + 32u < latch) ? (body_start + 32u) : latch;
                for (uint32_t k = body_start; k < scan_lim0; k++) {
                    const IrOp ko = ops[k];
                    if (k > body_start && (ko.flags & 1u)) break;
                    uint8_t kop = ko.op;
                    if (kop == IR_NOP) continue;
                    if (kop == IR_JMP || kop == IR_JCC) break;
                    uint8_t lw = 0u; bool lxmm = false;
                    if (is_mem_load_op(kop, lw, lxmm) && ko.r2 < 16u && ko.r2 != RBP && ko.r2 != RSP &&
                        ptr_slot[ko.r2] < 0) {
                        int32_t psl = ptr_slot[ko.r2];
                        bool dup = false;
                        for (uint32_t c = 0u; c < n_cand_psl; c++) if (cand_psl[c] == psl) { dup = true; break; }
                        if (!dup) {
                            if (n_cand_psl < 4u) cand_psl[n_cand_psl++] = psl;
                            else cand_ovf = true;
                        }
                    }
                    // Track pointer provenance ignoring bit 32u (not computed yet!)
                    if (kop == IR_MOV_RM64 && ko.r2 == RBP && (ko.flags & 0x30u) == 0u &&
                        (int32_t)(int64_t)ko.imm < 0 && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                        int32_t d = (int32_t)(int64_t)ko.imm;
                        int s = slot_ht_find(sm, d);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == 8u) {
                            ptr_slot[ko.r1] = d; ptr_off[ko.r1] = 0; continue;
                        }
                    }
                    step_ptr_prov(ko, k);
                }
                if (n_cand_psl == 0u) continue;
            }

            // Pass A: mark loop-written RBP slots & reject calls/asm/atomics
            uint32_t hc = sm.ht_count;
            for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                sm.ht_flags[sm.ht_used[idx_s]] &= (uint8_t)~32u;
            }
            for (uint32_t k = hdr; k <= latch && loop_ok; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_REP_MOVSB || kop == IR_REP_STOSB ||
                    kop == IR_MFENCE || kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR ||
                    kop == IR_INLINE_ASM || kop == IR_RAW_BYTES || kop == IR_ASM_BARRIER ||
                    (ko.flags & 0x30u) != 0u) {
                    loop_ok = false; break;
                }
                uint8_t mw = 0u; bool mx = false;
                if (is_mem_store_op(kop, mw, mx) && ko.r1 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                    if (s >= 0) sm.ht_flags[s] |= 32u;
                }
            }
            if (!loop_ok) continue;
            if (use_fast && !cand_ovf) {
                bool any_inv = false;
                for (uint32_t c = 0u; c < n_cand_psl; c++) {
                    int s = slot_ht_find(sm, cand_psl[c]);
                    if (s >= 0 && (sm.ht_flags[s] & 32u) == 0u) { any_inv = true; break; }
                }
                if (!any_inv) continue;
            }

            // Pass B: classify all non-RBP memory stores in [hdr .. latch] (width mask + exact same-struct-base offsets!)
            uint8_t  store_w_mask = 0u;
            uint32_t n_st = 0u;
            bool     all_st_tracked = true;
            reset_ptrs();
            for (uint32_t k = hdr; k <= latch; k++) {
                const IrOp ko = ops[k];
                if (ko.flags & 1u) reset_ptrs();
                uint8_t kop = ko.op;
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) { reset_ptrs(); continue; }
                uint8_t mw = 0u; bool mx = false;
                if (is_mem_store_op(kop, mw, mx)) {
                    bool is_clean_rbp = false;
                    if (ko.r1 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                        int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) is_clean_rbp = true;
                    }
                    if (!is_clean_rbp) {
                        store_w_mask |= (mw == 1u ? 1u : (mw == 2u ? 2u : (mw == 4u ? 4u : (mw == 8u ? 8u : 16u))));
                        if (all_st_tracked && ko.r1 < 16u && ptr_slot[ko.r1] < 0 && n_st < 8u) {
                            int64_t td = (int64_t)ptr_off[ko.r1] + (int64_t)(int32_t)(int64_t)ko.imm;
                            if (td >= -2147483648LL && td <= 2147483647LL) {
                                st_slot[n_st] = ptr_slot[ko.r1];
                                st_disp[n_st] = (int32_t)td;
                                st_w[n_st]    = mw;
                                n_st++;
                            } else {
                                all_st_tracked = false;
                            }
                        } else {
                            all_st_tracked = false;
                        }
                    }
                }
                step_ptr_prov(ko, k);
            }

            // Pass C: collect up to 4 unconditionally-executed invariant struct loads in [body_start .. first branch]
            uint32_t n_hoist = 0u;
            reset_ptrs();
            uint32_t scan_lim = (body_start + 32u < latch) ? (body_start + 32u) : latch;
            for (uint32_t k = body_start; k < scan_lim && n_hoist < 4u; k++) {
                const IrOp ko = ops[k];
                if (k > body_start && (ko.flags & 1u)) break;
                uint8_t kop = ko.op;
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) break;

                uint8_t lw = 0u; bool lxmm = false;
                if (is_mem_load_op(kop, lw, lxmm) && ko.r2 < 16u && ko.r2 != RBP && ko.r2 != RSP &&
                    ptr_slot[ko.r2] < 0) {
                    int32_t psl = ptr_slot[ko.r2];
                    int64_t td  = (int64_t)ptr_off[ko.r2] + (int64_t)(int32_t)(int64_t)ko.imm;
                    if (td >= -2147483648LL && td <= 2147483647LL) {
                        int32_t ldisp = (int32_t)td;
                        // Check alias safety: store-free OR restrict_ro OR disjoint same-struct-base OR strict-aliasing width!
                        int ps_idx = slot_ht_find(sm, psl);
                        bool ro_res = (ps_idx >= 0 && (sm.ht_flags[ps_idx] & 16u) != 0u);
                        bool same_disjoint = all_st_tracked && (n_st > 0u);
                        if (same_disjoint) {
                            for (uint32_t j = 0u; j < n_st; j++) {
                                if (st_slot[j] != psl ||
                                    !((int64_t)ldisp + (int64_t)lw <= (int64_t)st_disp[j] ||
                                      (int64_t)st_disp[j] + (int64_t)st_w[j] <= (int64_t)ldisp)) {
                                    same_disjoint = false;
                                    break;
                                }
                            }
                        }
                        bool sa_ok = strict_alias && (store_w_mask & (1u | 16u)) == 0u &&
                                     ((lw == 8u && (store_w_mask & 8u) == 0u) ||
                                      (lw == 4u && (store_w_mask & (4u | 8u)) == 0u));
                        if (store_w_mask == 0u || ro_res || same_disjoint || sa_ok) {
                            // Deduplicate against already collected entries
                            bool dup = false;
                            for (uint32_t e = 0u; e < n_hoist; e++) {
                                if (wscr.sl.h_ptr_slot[e] == psl && wscr.sl.h_disp[e] == ldisp && wscr.sl.h_op[e] == kop) {
                                    dup = true; break;
                                }
                            }
                            if (!dup) {
                                if (lxmm) {
                                    uint16_t lx = is_dowhile ? wscr.live_xmm[hdr] : wscr.live_xmm[body_start];
                                    if ((lx & (1u << XMM0)) != 0u) { step_ptr_prov(ko, k); continue; }
                                }
                                wscr.sl.h_ptr_slot[n_hoist] = psl;
                                wscr.sl.h_disp[n_hoist]     = ldisp;
                                wscr.sl.h_op[n_hoist]       = kop;
                                wscr.sl.h_w[n_hoist]        = lw;
                                wscr.sl.h_xmm[n_hoist]      = lxmm ? 1u : 0u;
                                n_hoist++;
                            }
                        }
                    }
                }
                step_ptr_prov(ko, k);
            }
            if (n_hoist == 0u) continue;

            // Pass D: find all matching loads across the ENTIRE loop body [body_start .. latch]
            uint32_t n_rw = 0u;
            reset_ptrs();
            for (uint32_t k = body_start; k <= latch && n_rw < 24u; k++) {
                const IrOp ko = ops[k];
                if (ko.flags & 1u) reset_ptrs();
                uint8_t kop = ko.op;
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) { reset_ptrs(); continue; }
                uint8_t lw = 0u; bool lxmm = false;
                if (is_mem_load_op(kop, lw, lxmm) && ko.r2 < 16u && ko.r2 != RBP && ko.r2 != RSP &&
                    ptr_slot[ko.r2] < 0) {
                    int32_t psl = ptr_slot[ko.r2];
                    int64_t td  = (int64_t)ptr_off[ko.r2] + (int64_t)(int32_t)(int64_t)ko.imm;
                    for (uint32_t e = 0u; e < n_hoist; e++) {
                        if (wscr.sl.h_ptr_slot[e] == psl && (int64_t)wscr.sl.h_disp[e] == td && wscr.sl.h_op[e] == kop) {
                            wscr.sl.rw_pc[n_rw]  = (uint16_t)k;
                            wscr.sl.rw_ent[n_rw] = (uint8_t)e;
                            n_rw++;
                            break;
                        }
                    }
                }
                step_ptr_prov(ko, k);
            }
            if (n_rw == 0u) continue;

            // Check buffer capacity
            uint32_t hdr_len = is_dowhile ? 0u : (jcc_idx - hdr + 1u);
            uint32_t est_len = n + hdr_len + n_hoist * 3u + 4u;
            if (est_len >= MAX_OPT_IR_OPS) continue;

            // Allocate one 8-byte stack slot per hoisted struct field
            uint32_t cur_frame = (uint32_t)ops[2].imm;
            for (uint32_t e = 0u; e < n_hoist; e++) {
                cur_frame += 8u;
                wscr.sl.h_new_disp[e] = -(int32_t)cur_frame;
            }
            cur_frame = (cur_frame + 15u) & ~15u;

            uint32_t out_p = 0u;
            for (uint32_t i = 0u; i < hdr; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.buf[2].imm = (uint64_t)cur_frame;

            uint32_t preheader_entry = out_p;
            uint32_t pre_jcc_pos = UINT32_MAX;
            uint32_t pre_jmp_pos = UINT32_MAX;

            if (!is_dowhile) {
                for (uint32_t k = hdr; k <= jcc_idx; k++) {
                    IrOp ho = ops[k];
                    ho.flags &= 0x30u;
                    if (k == jcc_idx) pre_jcc_pos = out_p;
                    wscr.buf[out_p++] = ho;
                }
            }
            for (uint32_t e = 0u; e < n_hoist; e++) {
                uint8_t ld_op = wscr.sl.h_op[e];
                uint8_t lw    = wscr.sl.h_w[e];
                bool    lxmm  = (wscr.sl.h_xmm[e] != 0u);
                uint8_t st_op = lxmm ? ((lw == 8u) ? IR_MOVSD_MX : IR_MOVSS_MX)
                                     : ((lw == 8u) ? IR_MOV_MR64 : ((lw == 4u) ? IR_MOV_MR32 : ((lw == 2u) ? IR_MOV_MR16 : IR_MOV_MR8)));
                uint8_t reg   = lxmm ? XMM0 : RAX;
                wscr.buf[out_p++] = {IR_MOV_RM64, RAX, RBP, 0u, 0u, (uint64_t)(int64_t)wscr.sl.h_ptr_slot[e]};
                wscr.buf[out_p++] = {ld_op, reg, RAX, 0u, 0u, (uint64_t)(int64_t)wscr.sl.h_disp[e]};
                wscr.buf[out_p++] = {st_op, RBP, reg, 0u, 0u, (uint64_t)(int64_t)wscr.sl.h_new_disp[e]};
            }
            if (!is_dowhile) {
                pre_jmp_pos = out_p;
                wscr.buf[out_p++] = {IR_JMP, 0, 0, 0u, 0u, 0ULL};
            }

            uint32_t new_hdr = out_p;
            uint32_t new_body_start = out_p;
            for (uint32_t i = hdr; i < n; i++) {
                if (i == body_start) new_body_start = out_p;
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.idx_map[n] = (uint16_t)out_p;

            if (!is_dowhile) {
                wscr.buf[pre_jcc_pos].imm = (uint64_t)wscr.idx_map[latch + 1u];
                wscr.buf[pre_jmp_pos].imm = (uint64_t)new_body_start;
            }

            // Rewrite all matched in-loop loads to load from the hoisted RBP stack slot!
            for (uint32_t r = 0u; r < n_rw; r++) {
                uint32_t out_k = (uint32_t)wscr.idx_map[wscr.sl.rw_pc[r]];
                uint8_t  ent   = wscr.sl.rw_ent[r];
                wscr.buf[out_k].r2  = RBP;
                wscr.buf[out_k].imm = (uint64_t)(int64_t)wscr.sl.h_new_disp[ent];
            }

            // Remap all original jumps (jump list!)
            const bool use_jl_rm = use_fast && (wscr.jmp_ovf == 0u);
            const uint32_t rm_lim = use_jl_rm ? wscr.n_jmps : n;
            for (uint32_t mi = 0u; mi < rm_lim; mi++) {
                uint32_t orig_i = use_jl_rm ? (uint32_t)wscr.jmp_src[mi] : mi;
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                    uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                    uint32_t nt = 0u;
                    if (orig_t == hdr) {
                        nt = (orig_i >= hdr && orig_i <= latch) ? new_hdr : preheader_entry;
                    } else {
                        nt = (orig_t <= n) ? (uint32_t)wscr.idx_map[orig_t] : out_p;
                    }
                    if (nt >= out_p) nt = out_p - 1u;
                    wscr.buf[out_k].imm = (uint64_t)nt;
                }
            }

            uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
            if (alloc_off + out_p <= ir_arena_cap) {
                new_off = alloc_off;
                new_len = out_p;
                did_hoist = 1u;
            }
            break;
        }
    }

    did_hoist = __shfl_sync(0xFFFFFFFFu, did_hoist, 0);
    if (did_hoist != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        for (uint32_t k = lane; k < new_len; k += 32u) dst[k] = wscr.buf[k];
        __syncwarp();
        if (d_ir_loc) {
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_len, wscr.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) { fm.ir_off = new_off; fm.ir_len = new_len; }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        io_analysis_valid = false;
        return true;
    }
    return false;
}

// ============================================================
// PART 3C: Inner-Loop Invariant Memory-Accumulator Scalarization
// (`*acc += ...`, `c[idx] += ...`, `y[row] += ...` with 0-trip guard & dedicated exit store!)
// ============================================================
__device__ __noinline__ bool run_mem_accum_scalarize(
    IrOp*& io_ops, uint32_t& io_n, uint32_t lane,
    bool strict_alias, uint8_t restrict_gp_mask, uint16_t ret_gp,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr,
    bool& io_analysis_valid, bool use_fast = true, uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
    IrOp* ops = io_ops;
    uint32_t n = io_n;
    if (n < 12u || n + 64u >= MAX_OPT_IR_OPS) return false;
    if (ops[2].op != IR_PROLOGUE_SUB_RSP || ops[2].aux > 16u || ops[2].imm > 0x20000000ULL) return false;

    // Fast 32-lane pre-check: require a non-RBP store AND a backward JMP!
    uint32_t my_bits = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t mw = 0u; bool mxmm = false;
        if (is_mem_store_op(o.op, mw, mxmm) && (o.flags & 0x30u) == 0u && o.r1 != RBP && o.r1 != RSP) my_bits |= 1u;
        if (o.op == IR_JMP && (uint32_t)o.imm < i) my_bits |= 2u;
    }
    for (int off = 16; off > 0; off >>= 1) my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, off);
    if ((my_bits & 3u) != 3u) return false;

    if (!io_analysis_valid) {
        classify_rbp_slots(ops, n, lane, sm);
        if (sm.ht_ovf != 0u) return false;
        compute_exact_liveness(ops, n, lane, sm, wscr, ret_gp, use_fast);
        collect_jumps_warp(ops, n, lane, wscr);
        mark_readonly_restrict_param_slots_warp(ops, n, lane, restrict_gp_mask, sm, wscr);
        io_analysis_valid = true;
    } else if (sm.ht_ovf != 0u) {
        return false;
    }

    uint32_t did_scal = 0u;
    uint32_t new_off = fm.ir_off;
    uint32_t new_len = n;

    if (lane == 0u) {
        static constexpr uint16_t PRESERVED_GP =
            (uint16_t)((1u << RBP) | (1u << RSP) | (1u << RBX) |
                       (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

        const bool use_jlist = use_fast && (wscr.jmp_ovf == 0u);
        const uint32_t j_lim = use_jlist ? wscr.n_jmps : (n - 1u);
        for (uint32_t ji = use_jlist ? 0u : 5u; ji < j_lim; ji++) {
            uint32_t latch = use_jlist ? (uint32_t)wscr.jmp_src[ji] : ji;
            if (latch < 5u || latch + 1u >= n || ops[latch].op != IR_JMP) continue;
            uint32_t hdr = (uint32_t)ops[latch].imm;
            if (hdr < 3u || hdr >= latch) continue;

            // Pure 0-trip header guard `[hdr .. jcc_idx]` with `jcc_target == latch + 1`
            uint32_t jcc_idx = 0u;
            int32_t hdr_sp = 0;
            bool hdr_ok = false;
            uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
            for (uint32_t k = hdr; k < hdr_lim; k++) {
                if (k > hdr && (ops[k].flags & 1u)) break;
                const IrOp ko = ops[k];
                if (ko.op == IR_JCC) {
                    if ((uint32_t)ko.imm == latch + 1u && hdr_sp == 0) { jcc_idx = k; hdr_ok = true; }
                    break;
                }
                if (!is_pure_header_op(ko)) break;
                if (ko.op == IR_PUSH) hdr_sp += 8;
                else if (ko.op == IR_POP) { hdr_sp -= 8; if (hdr_sp < 0) break; }
            }
            if (!hdr_ok) continue;
            uint32_t body_start = jcc_idx + 1u;
            uint32_t exit_target = latch + 1u;
            if (body_start >= latch) continue;

            // Single-entry, single-exit-target (`exit_target == latch + 1`, allowing internal `break -> exit_target`!)
            bool loop_ok = true;
            if (wscr.jmp_ovf == 0u) {
                uint32_t nj = wscr.n_jmps;
                for (uint32_t m = 0u; m < nj; m++) {
                    uint32_t k = (uint32_t)wscr.jmp_src[m];
                    uint32_t tgt = (uint32_t)wscr.jmp_tgt[m];
                    if (k < hdr || k > latch) {
                        if (tgt > hdr && tgt <= latch) { loop_ok = false; break; }
                    } else {
                        if (tgt < hdr) { loop_ok = false; break; }
                        if (tgt > latch && tgt != exit_target) { loop_ok = false; break; } // all exits must target exit_target
                        if (k < latch && tgt <= k) { loop_ok = false; break; }             // no nested loop
                    }
                }
            } else {
                loop_ok = false;
            }
            if (!loop_ok) continue;

            // Require caller-saved GP + EFLAGS dead at `hdr`, `body_start`, and `exit_target`
            if ((wscr.live_gp[hdr] & ~PRESERVED_GP) != 0u || wscr.live_fl[hdr] != 0u) continue;
            if ((wscr.live_gp[body_start] & ~PRESERVED_GP) != 0u || wscr.live_fl[body_start] != 0u) continue;
            if ((wscr.live_gp[exit_target] & ~PRESERVED_GP) != 0u || wscr.live_fl[exit_target] != 0u) continue;

            // Mark loop-written RBP slots & reject forbidden ops
            uint32_t hc = sm.ht_count;
            for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                sm.ht_flags[sm.ht_used[idx_s]] &= (uint8_t)~32u;
            }
            for (uint32_t k = hdr; k <= latch; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_REP_MOVSB || kop == IR_REP_STOSB ||
                    kop == IR_MFENCE || kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR ||
                    kop == IR_INLINE_ASM || kop == IR_RAW_BYTES || kop == IR_ASM_BARRIER ||
                    kop == IR_RET || kop == IR_LEAVE || kop == IR_UD2 ||
                    (ko.flags & 0x30u) != 0u) {
                    loop_ok = false;
                    break;
                }
                uint8_t mw = 0u; bool mxmm = false;
                if (is_mem_store_op(kop, mw, mxmm) && ko.r1 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                    if (s >= 0) sm.ht_flags[s] |= 32u;
                }
            }
            if (!loop_ok) continue;

            // 2-Pass Symbolic Address Provenance in `[body_start .. latch)` (in `wscr.ma` — ZERO local stack!)
            // Supports BOTH single indexed accumulator (`c[idx] += ...`) AND multi-field struct-pointer
            // accumulators (`st->f0 += ..., st->f1 += ..., ...` up to 6 disjoint fields across multi-BB bodies)!
            uint8_t* p_kind    = wscr.ma.p_kind;
            int16_t* p_ptr_s   = wscr.ma.p_ptr_s;
            int16_t* p_idx_s   = wscr.ma.p_idx_s;
            uint8_t* p_idx_s32 = wscr.ma.p_idx_s32;
            uint8_t* p_sc      = wscr.ma.p_sc;
            int32_t* p_off     = wscr.ma.p_off;
            auto reset_p = [&]() {
                #pragma unroll
                for (int r = 0; r < 16; r++) {
                    p_kind[r] = 0u; p_ptr_s[r] = -1; p_idx_s[r] = -1;
                    p_idx_s32[r] = 0u; p_sc[r] = 0u; p_off[r] = 0;
                }
            };
            auto step_prov = [&](const IrOp& ko, uint32_t k) {
                uint8_t kop = ko.op;
                if (kop == IR_MOV_RR64 && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    p_kind[ko.r1] = p_kind[ko.r2]; p_ptr_s[ko.r1] = p_ptr_s[ko.r2];
                    p_idx_s[ko.r1] = p_idx_s[ko.r2]; p_idx_s32[ko.r1] = p_idx_s32[ko.r2];
                    p_sc[ko.r1] = p_sc[ko.r2]; p_off[ko.r1] = p_off[ko.r2];
                    return;
                }
                if ((kop == IR_MOVSXD_RR || kop == IR_MOV_RR32) && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    if (p_kind[ko.r2] == 3u) {
                        p_kind[ko.r1] = 3u;
                        p_idx_s[ko.r1] = p_idx_s[ko.r2];
                        p_idx_s32[ko.r1] = (kop == IR_MOVSXD_RR) ? 1u : 0u;
                    } else {
                        p_kind[ko.r1] = 0u;
                    }
                    return;
                }
                if ((kop == IR_ADD_RI64 || kop == IR_SUB_RI64) && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    if (p_kind[ko.r1] == 1u) {
                        int64_t delta = (kop == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)ko.imm
                                                             : -(int64_t)(int32_t)(int64_t)ko.imm;
                        int64_t noff = (int64_t)p_off[ko.r1] + delta;
                        if (noff >= -2147483648LL && noff <= 2147483647LL) p_off[ko.r1] = (int32_t)noff;
                        else p_kind[ko.r1] = ((sm.ht_flags[p_ptr_s[ko.r1]] & 128u) != 0u) ? 2u : 0u;
                    } else if (p_kind[ko.r1] != 2u) {
                        p_kind[ko.r1] = 0u;
                    }
                    return;
                }
                if (kop == IR_LEA && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    if (p_kind[ko.r2] == 1u) {
                        int64_t noff = (int64_t)p_off[ko.r2] + (int64_t)(int32_t)(int64_t)ko.imm;
                        if (noff >= -2147483648LL && noff <= 2147483647LL) {
                            p_kind[ko.r1] = 1u; p_ptr_s[ko.r1] = p_ptr_s[ko.r2];
                            p_idx_s[ko.r1] = p_idx_s[ko.r2]; p_idx_s32[ko.r1] = p_idx_s32[ko.r2];
                            p_sc[ko.r1] = p_sc[ko.r2]; p_off[ko.r1] = (int32_t)noff;
                        } else {
                            p_kind[ko.r1] = ((sm.ht_flags[p_ptr_s[ko.r2]] & 128u) != 0u) ? 2u : 0u;
                            p_ptr_s[ko.r1] = p_ptr_s[ko.r2];
                        }
                    } else if (p_kind[ko.r2] == 2u) {
                        p_kind[ko.r1] = 2u; p_ptr_s[ko.r1] = p_ptr_s[ko.r2];
                    } else {
                        p_kind[ko.r1] = 0u;
                    }
                    return;
                }
                if (kop == IR_LEA_SIB && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    uint8_t rb = ko.r2;
                    uint8_t ri = (uint8_t)(ko.aux & 0xFFu);
                    uint8_t sc = (uint8_t)((ko.aux >> 8) & 0xFFu);
                    if (rb < 16u && p_kind[rb] == 1u && p_idx_s[rb] < 0 &&
                        ri < 16u && p_kind[ri] == 3u && sc <= 3u)
                    {
                        int64_t noff = (int64_t)p_off[rb] + (int64_t)(int32_t)(int64_t)ko.imm;
                        if (noff >= -2147483648LL && noff <= 2147483647LL) {
                            p_kind[ko.r1] = 1u; p_ptr_s[ko.r1] = p_ptr_s[rb];
                            p_idx_s[ko.r1] = p_idx_s[ri]; p_idx_s32[ko.r1] = p_idx_s32[ri];
                            p_sc[ko.r1] = sc; p_off[ko.r1] = (int32_t)noff;
                            return;
                        }
                    }
                    if (rb < 16u && (p_kind[rb] == 1u || p_kind[rb] == 2u) &&
                        p_ptr_s[rb] >= 0 && (sm.ht_flags[p_ptr_s[rb]] & 128u) != 0u) {
                        p_kind[ko.r1] = 2u; p_ptr_s[ko.r1] = p_ptr_s[rb];
                        return;
                    }
                    p_kind[ko.r1] = 0u;
                    return;
                }
                if (kop == IR_ADD_RR64 && ko.r1 < 16u && ko.r2 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    bool b1 = (p_kind[ko.r1] == 1u || p_kind[ko.r1] == 2u) && p_ptr_s[ko.r1] >= 0 && (sm.ht_flags[p_ptr_s[ko.r1]] & 128u) != 0u;
                    bool b2 = (p_kind[ko.r2] == 1u || p_kind[ko.r2] == 2u) && p_ptr_s[ko.r2] >= 0 && (sm.ht_flags[p_ptr_s[ko.r2]] & 128u) != 0u;
                    if (b1 && !b2) { p_kind[ko.r1] = 2u; return; }
                    if (b2 && !b1) { p_kind[ko.r1] = 2u; p_ptr_s[ko.r1] = p_ptr_s[ko.r2]; return; }
                    p_kind[ko.r1] = 0u;
                    return;
                }
                uint16_t gd = wscr.op_gd[k];
                while (gd) {
                    int rb = __ffs((uint32_t)gd) - 1;
                    gd &= (uint16_t)(gd - 1u);
                    p_kind[rb] = 0u;
                }
            };
            auto step_rbp_load = [&](const IrOp& ko, bool mxmm) {
                if (!mxmm && ko.r1 < 16u && ko.r1 != RSP && ko.r1 != RBP) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)ko.imm);
                    if (s >= 0 && (sm.ht_flags[s] & (1u | 32u)) == 0u) {
                        if (ko.op == IR_MOV_RM64 && sm.ht_width[s] == 8u) {
                            p_kind[ko.r1] = 1u; p_ptr_s[ko.r1] = (int16_t)s; p_idx_s[ko.r1] = -1;
                            p_idx_s32[ko.r1] = 0u; p_sc[ko.r1] = 0u; p_off[ko.r1] = 0;
                        } else if ((ko.op == IR_MOVSXD_RM || ko.op == IR_MOV_RM32) && sm.ht_width[s] == 4u) {
                            p_kind[ko.r1] = 3u; p_idx_s[ko.r1] = (int16_t)s;
                            p_idx_s32[ko.r1] = (ko.op == IR_MOVSXD_RM) ? 1u : 0u;
                        } else {
                            p_kind[ko.r1] = 0u;
                        }
                    } else {
                        p_kind[ko.r1] = 0u;
                    }
                }
            };

            // Pass 1: Collect all non-RBP stores and verify they share one invariant base pointer `acc_ptr_s`
            int16_t  acc_ptr_s = -1;
            int16_t  acc_idx_s = -1;
            uint8_t  acc_idx_s32 = 0u;
            uint8_t  acc_sc = 0u;
            uint32_t n_fields = 0u;
            uint32_t n_acc_pcs = 0u;
            bool     scal_ok = true;
            bool     any_xmm_field = false;

            reset_p();
            for (uint32_t k = body_start; k < latch && scal_ok; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (ko.flags & 1u) reset_p();
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) { reset_p(); continue; }

                uint8_t mw = 0u; bool mxmm = false;
                if (is_mem_store_op(kop, mw, mxmm)) {
                    if (ko.r1 == RBP || ko.r1 == RSP) continue;
                    if (ko.r1 >= 16u || p_kind[ko.r1] != 1u || (mw != 4u && mw != 8u)) {
                        scal_ok = false; break;
                    }
                    int64_t tot_off = (int64_t)p_off[ko.r1] + (int64_t)(int32_t)(int64_t)ko.imm;
                    if (tot_off < -2147483648LL || tot_off > 2147483647LL) { scal_ok = false; break; }
                    int32_t foff = (int32_t)tot_off;
                    if (n_fields == 0u) {
                        acc_ptr_s   = p_ptr_s[ko.r1];
                        acc_idx_s   = p_idx_s[ko.r1];
                        acc_idx_s32 = p_idx_s32[ko.r1];
                        acc_sc      = p_sc[ko.r1];
                        wscr.ma.f_off[0]    = foff;
                        wscr.ma.f_w[0]      = mw;
                        wscr.ma.f_xmm[0]    = mxmm ? 1u : 0u;
                        wscr.ma.f_ld_op[0]  = 0u;
                        wscr.ma.f_st_op[0]  = kop;
                        wscr.ma.f_loads[0]  = 0u;
                        wscr.ma.f_stores[0] = 1u;
                        n_fields = 1u;
                        if (mxmm) any_xmm_field = true;
                        if (n_acc_pcs >= 32u) { scal_ok = false; break; }
                        wscr.ma.acc_pcs[n_acc_pcs]   = k;
                        wscr.ma.acc_is_st[n_acc_pcs] = 1u;
                        wscr.ma.acc_fidx[n_acc_pcs]  = 0u;
                        n_acc_pcs++;
                    } else {
                        if (p_ptr_s[ko.r1] != acc_ptr_s || p_idx_s[ko.r1] != acc_idx_s ||
                            p_idx_s32[ko.r1] != acc_idx_s32 || p_sc[ko.r1] != acc_sc) {
                            scal_ok = false; break;
                        }
                        // Indexed accumulator only allows 1 field; struct-pointer (`acc_idx_s < 0`) allows up to 6 disjoint fields!
                        int found_f = -1;
                        for (uint32_t f = 0u; f < n_fields; f++) {
                            if (wscr.ma.f_off[f] == foff) {
                                if (wscr.ma.f_w[f] != mw || wscr.ma.f_xmm[f] != (mxmm ? 1u : 0u) ||
                                    wscr.ma.f_st_op[f] != kop) {
                                    scal_ok = false;
                                }
                                found_f = (int)f;
                                break;
                            }
                            // Check non-overlap against existing field f
                            int64_t f0 = (int64_t)wscr.ma.f_off[f], f1 = f0 + (int64_t)wscr.ma.f_w[f];
                            int64_t n0 = (int64_t)foff,              n1 = n0 + (int64_t)mw;
                            if (n0 < f1 && f0 < n1) { scal_ok = false; break; }
                        }
                        if (!scal_ok) break;
                        if (found_f < 0) {
                            if (acc_idx_s >= 0 || n_fields >= 6u) { scal_ok = false; break; }
                            found_f = (int)n_fields;
                            wscr.ma.f_off[n_fields]    = foff;
                            wscr.ma.f_w[n_fields]      = mw;
                            wscr.ma.f_xmm[n_fields]    = mxmm ? 1u : 0u;
                            wscr.ma.f_ld_op[n_fields]  = 0u;
                            wscr.ma.f_st_op[n_fields]  = kop;
                            wscr.ma.f_loads[n_fields]  = 0u;
                            wscr.ma.f_stores[n_fields] = 0u;
                            if (mxmm) any_xmm_field = true;
                            n_fields++;
                        }
                        wscr.ma.f_stores[found_f]++;
                        if (n_acc_pcs >= 32u) { scal_ok = false; break; }
                        wscr.ma.acc_pcs[n_acc_pcs]   = k;
                        wscr.ma.acc_is_st[n_acc_pcs] = 1u;
                        wscr.ma.acc_fidx[n_acc_pcs]  = (uint8_t)found_f;
                        n_acc_pcs++;
                    }
                    continue;
                }
                if (is_mem_load_op(kop, mw, mxmm)) {
                    if (ko.r2 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                        step_rbp_load(ko, mxmm);
                    } else if (!mxmm && ko.r1 < 16u) {
                        p_kind[ko.r1] = 0u;
                    }
                    continue;
                }
                step_prov(ko, k);
            }
            if (!scal_ok || n_fields == 0u || acc_ptr_s < 0) continue;

            // Pass 2: Verify ALL non-RBP loads either match a promoted field OR are provably non-aliasing!
            uint32_t other_restrict_loads = 0u;
            reset_p();
            for (uint32_t k = body_start; k < latch && scal_ok; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (ko.flags & 1u) reset_p();
                if (kop == IR_NOP) continue;
                if (kop == IR_JMP || kop == IR_JCC) { reset_p(); continue; }

                uint8_t mw = 0u; bool mxmm = false;
                if (is_mem_load_op(kop, mw, mxmm)) {
                    if (ko.r2 == RBP && (int32_t)(int64_t)ko.imm < 0) {
                        step_rbp_load(ko, mxmm);
                        continue;
                    }
                    if (ko.r2 == RSP) {
                        if (!mxmm && ko.r1 < 16u) p_kind[ko.r1] = 0u;
                        continue;
                    }
                    if (ko.r2 >= 16u) { scal_ok = false; break; }
                    int matched_f = -1;
                    bool disjoint_same_struct = false;
                    if (p_kind[ko.r2] == 1u && p_ptr_s[ko.r2] == acc_ptr_s &&
                        p_idx_s[ko.r2] == acc_idx_s && p_idx_s32[ko.r2] == acc_idx_s32 && p_sc[ko.r2] == acc_sc) {
                        int64_t tot_off = (int64_t)p_off[ko.r2] + (int64_t)(int32_t)(int64_t)ko.imm;
                        bool any_overlap = false;
                        for (uint32_t f = 0u; f < n_fields; f++) {
                            int64_t f0 = (int64_t)wscr.ma.f_off[f], f1 = f0 + (int64_t)wscr.ma.f_w[f];
                            if (tot_off == f0 && mw == wscr.ma.f_w[f] && (mxmm ? 1u : 0u) == wscr.ma.f_xmm[f]) {
                                matched_f = (int)f;
                                break;
                            }
                            if (tot_off < f1 && f0 < tot_off + (int64_t)mw) {
                                any_overlap = true;
                            }
                        }
                        if (matched_f < 0 && !any_overlap) disjoint_same_struct = true;
                        else if (matched_f < 0 && any_overlap) { scal_ok = false; break; }
                    }
                    if (matched_f >= 0) {
                        if (wscr.ma.f_ld_op[matched_f] == 0u) wscr.ma.f_ld_op[matched_f] = kop;
                        else if (wscr.ma.f_ld_op[matched_f] != kop) { scal_ok = false; break; }
                        if (n_acc_pcs >= 32u) { scal_ok = false; break; }
                        wscr.ma.acc_pcs[n_acc_pcs]   = k;
                        wscr.ma.acc_is_st[n_acc_pcs] = 0u;
                        wscr.ma.acc_fidx[n_acc_pcs]  = (uint8_t)matched_f;
                        n_acc_pcs++;
                        wscr.ma.f_loads[matched_f]++;
                    } else if (!disjoint_same_struct) {
                        // Provably non-aliasing other load?
                        // (a) Different `restrict` parameter slot (and `acc_ptr_s` is `restrict`), OR
                        // (b) Strict-aliasing disjoint type (non-char: FP vs int, or 2-byte load vs 4/8-byte accum)!
                        bool res_ok = (p_kind[ko.r2] == 1u || p_kind[ko.r2] == 2u) &&
                                      p_ptr_s[ko.r2] >= 0 && p_ptr_s[ko.r2] != acc_ptr_s &&
                                      (sm.ht_flags[p_ptr_s[ko.r2]] & 128u) != 0u &&
                                      (sm.ht_flags[acc_ptr_s] & 128u) != 0u;
                        bool sa_ok = false;
                        if (strict_alias && mw >= 2u) {
                            sa_ok = true;
                            for (uint32_t f = 0u; f < n_fields; f++) {
                                bool diff_class = ((mxmm ? 1u : 0u) != wscr.ma.f_xmm[f]);
                                bool diff_int_w = (!mxmm && wscr.ma.f_xmm[f] == 0u && mw == 2u && wscr.ma.f_w[f] >= 4u);
                                if (!diff_class && !diff_int_w) { sa_ok = false; break; }
                            }
                        }
                        if (res_ok) {
                            other_restrict_loads++;
                        } else if (!sa_ok) {
                            scal_ok = false; break;
                        }
                    }
                    if (!mxmm && ko.r1 < 16u) p_kind[ko.r1] = 0u;
                    continue;
                }
                step_prov(ko, k);
            }
            (void)other_restrict_loads;
            if (!scal_ok) continue;

            // Require at least one field to be read AND written (true accumulator), and synthesize matching load op for write-only fields
            bool any_rw = false;
            for (uint32_t f = 0u; f < n_fields; f++) {
                if (wscr.ma.f_loads[f] > 0u && wscr.ma.f_stores[f] > 0u) any_rw = true;
                if (wscr.ma.f_ld_op[f] == 0u) {
                    if (wscr.ma.f_xmm[f]) wscr.ma.f_ld_op[f] = (wscr.ma.f_w[f] == 8u) ? IR_MOVSD_XM : IR_MOVSS_XM;
                    else                  wscr.ma.f_ld_op[f] = (wscr.ma.f_w[f] == 8u) ? IR_MOV_RM64 : IR_MOV_RM32;
                }
                if (wscr.ma.f_st_op[f] == 0u) { scal_ok = false; break; }
            }
            if (!scal_ok || !any_rw) continue;

            // For XMM accumulator, pick any XMM0..XMM7 register dead at `hdr`, `body_start`, and `exit_target`!
            uint8_t acc_tmp_xmm = XMM0;
            if (any_xmm_field) {
                uint16_t busy_xmm = (uint16_t)(wscr.live_xmm[hdr] | wscr.live_xmm[body_start] | wscr.live_xmm[exit_target]);
                bool found_xmm = false;
                for (uint8_t xr = 0u; xr < 8u; xr++) {
                    if ((busy_xmm & (uint16_t)(1u << xr)) == 0u) { acc_tmp_xmm = xr; found_xmm = true; break; }
                }
                if (!found_xmm) continue;
            }

            uint32_t hdr_len = jcc_idx - hdr + 1u;
            uint32_t est_len = n + hdr_len + 12u + n_fields * 5u;
            if (est_len >= MAX_OPT_IR_OPS) continue;

            // Allocate 8-byte stack slots: `[RBP + addr_disp]` (for base ptr) + `[RBP + f_acc_disp[0..n_fields-1]]`
            uint32_t cur_frame = (uint32_t)ops[2].imm;
            cur_frame += 8u;
            int32_t addr_disp = -(int32_t)cur_frame;
            for (uint32_t f = 0u; f < n_fields; f++) {
                cur_frame += 8u;
                wscr.ma.f_acc_disp[f] = -(int32_t)cur_frame;
            }
            cur_frame = (cur_frame + 15u) & ~15u;

            uint32_t out_p = 0u;
            for (uint32_t i = 0u; i < hdr; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.buf[2].imm = (uint64_t)cur_frame;

            // 1. 0-trip guarded preheader: if 0 trips, jump straight to `new_exit` (skipping loads AND exit stores!)
            uint32_t preheader_entry = out_p;
            uint32_t pre_jcc_pos = UINT32_MAX;
            for (uint32_t k = hdr; k <= jcc_idx; k++) {
                IrOp ho = ops[k];
                ho.flags &= 0x30u;
                if (k == jcc_idx) pre_jcc_pos = out_p;
                wscr.buf[out_p++] = ho;
            }
            // Compute invariant base address in RCX -> store in `[RBP + addr_disp]`
            wscr.buf[out_p++] = {IR_MOV_RM64, RCX, RBP, 0u, 0u, (uint64_t)(int64_t)sm.ht_disp[acc_ptr_s]};
            if (acc_idx_s >= 0) {
                uint8_t ild = acc_idx_s32 ? IR_MOVSXD_RM : IR_MOV_RM32;
                wscr.buf[out_p++] = {ild, RAX, RBP, 0u, 0u, (uint64_t)(int64_t)sm.ht_disp[acc_idx_s]};
                wscr.buf[out_p++] = {IR_LEA_SIB, RCX, RCX, 0u, ((uint32_t)acc_sc << 8) | (uint32_t)RAX, (uint64_t)(int64_t)wscr.ma.f_off[0]};
            }
            wscr.buf[out_p++] = {IR_MOV_MR64, RBP, RCX, 0u, 0u, (uint64_t)(int64_t)addr_disp};
            // Load initial value of each field from `[RCX + field_off]` into `[RBP + f_acc_disp[f]]`
            for (uint32_t f = 0u; f < n_fields; f++) {
                int64_t f_rel = (acc_idx_s >= 0) ? 0LL : (int64_t)wscr.ma.f_off[f];
                if (wscr.ma.f_xmm[f]) {
                    wscr.buf[out_p++] = {wscr.ma.f_ld_op[f], acc_tmp_xmm, RCX, 0u, 0u, (uint64_t)f_rel};
                    wscr.buf[out_p++] = {wscr.ma.f_st_op[f], RBP, acc_tmp_xmm, 0u, 0u, (uint64_t)(int64_t)wscr.ma.f_acc_disp[f]};
                } else {
                    wscr.buf[out_p++] = {wscr.ma.f_ld_op[f], RAX, RCX, 0u, 0u, (uint64_t)f_rel};
                    wscr.buf[out_p++] = {wscr.ma.f_st_op[f], RBP, RAX, 0u, 0u, (uint64_t)(int64_t)wscr.ma.f_acc_disp[f]};
                }
            }

            // 2. Loop header & body
            uint32_t new_hdr = out_p;
            for (uint32_t i = hdr; i <= latch; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }

            // Rewrite in-loop accumulator loads & stores to `[RBP + f_acc_disp[f]]`!
            for (uint32_t p = 0u; p < n_acc_pcs; p++) {
                uint32_t out_k = (uint32_t)wscr.idx_map[wscr.ma.acc_pcs[p]];
                int32_t  fdisp = wscr.ma.f_acc_disp[wscr.ma.acc_fidx[p]];
                if (wscr.ma.acc_is_st[p]) {
                    wscr.buf[out_k].r1  = RBP;
                    wscr.buf[out_k].imm = (uint64_t)(int64_t)fdisp;
                } else {
                    wscr.buf[out_k].r2  = RBP;
                    wscr.buf[out_k].imm = (uint64_t)(int64_t)fdisp;
                }
            }

            // 3. Dedicated exit-store block (reached from `new_hdr`'s exit JCC and any `break -> exit_target` after >= 1 iter!)
            uint32_t exit_store_blk = out_p;
            wscr.buf[out_p++] = {IR_MOV_RM64, RCX, RBP, 0u, 0u, (uint64_t)(int64_t)addr_disp};
            for (uint32_t f = 0u; f < n_fields; f++) {
                int64_t f_rel = (acc_idx_s >= 0) ? 0LL : (int64_t)wscr.ma.f_off[f];
                if (wscr.ma.f_xmm[f]) {
                    wscr.buf[out_p++] = {wscr.ma.f_ld_op[f], acc_tmp_xmm, RBP, 0u, 0u, (uint64_t)(int64_t)wscr.ma.f_acc_disp[f]};
                    wscr.buf[out_p++] = {wscr.ma.f_st_op[f], RCX, acc_tmp_xmm, 0u, 0u, (uint64_t)f_rel};
                } else {
                    wscr.buf[out_p++] = {wscr.ma.f_ld_op[f], RAX, RBP, 0u, 0u, (uint64_t)(int64_t)wscr.ma.f_acc_disp[f]};
                    wscr.buf[out_p++] = {wscr.ma.f_st_op[f], RCX, RAX, 0u, 0u, (uint64_t)f_rel};
                }
            }

            // 4. Tail `[latch + 1 .. n - 1]`
            uint32_t new_exit = out_p;
            for (uint32_t i = exit_target; i < n; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.idx_map[n] = (uint16_t)out_p;

            // Patch preheader exit jump
            wscr.buf[pre_jcc_pos].imm = (uint64_t)new_exit;

            // Remap original jumps (jump list!)
            const bool use_jl_rm = use_fast && (wscr.jmp_ovf == 0u);
            const uint32_t rm_lim = use_jl_rm ? wscr.n_jmps : n;
            for (uint32_t mi = 0u; mi < rm_lim; mi++) {
                uint32_t orig_i = use_jl_rm ? (uint32_t)wscr.jmp_src[mi] : mi;
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                    uint32_t orig_t = (uint32_t)ops[orig_i].imm;
                    uint32_t nt = 0u;
                    if (orig_i >= hdr && orig_i <= latch && orig_t == exit_target) {
                        nt = exit_store_blk;
                    } else if (orig_t == hdr) {
                        nt = (orig_i >= hdr && orig_i <= latch) ? new_hdr : preheader_entry;
                    } else {
                        nt = (orig_t <= n) ? (uint32_t)wscr.idx_map[orig_t] : out_p;
                    }
                    if (nt >= out_p) nt = out_p - 1u;
                    wscr.buf[out_k].imm = (uint64_t)nt;
                }
            }

            uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
            if (alloc_off + out_p <= ir_arena_cap) {
                new_off = alloc_off;
                new_len = out_p;
                did_scal = 1u;
            }
            break;
        }
    }

    did_scal = __shfl_sync(0xFFFFFFFFu, did_scal, 0);
    if (did_scal != 0u) {
        new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
        new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
        IrOp* dst = d_ir_arena + new_off;
        for (uint32_t k = lane; k < new_len; k += 32u) dst[k] = wscr.buf[k];
        __syncwarp();
        if (d_ir_loc) {
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + new_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_len, wscr.idx_map, lane);
        }
        io_ops = dst;
        io_n   = new_len;
        if (lane == 0u) { fm.ir_off = new_off; fm.ir_len = new_len; }
        __syncwarp();
        refresh_branch_targets(io_ops, io_n, lane);
        io_analysis_valid = false;
        return true;
    }
    return false;
}

// ============================================================
// PART 4: Provably Non-Negative 4-byte Loop IV `MOVSXD_RM -> MOV_RM32` Widening (O(N) single-pass!)
// On x86-64, `MOV r32, [RBP - d]` zero-extends to all 64 bits; when a clean 4-byte slot
// is provably in `[0, INT32_MAX]` at every write in the function, `MOV_RM32` == `MOVSXD_RM`
// with ZERO frame resizing and lets `ir_opt_regalloc` promote it as pure `pk == 3` (zero `movslq`)!
// ============================================================
__device__ __noinline__ bool run_nonneg_iv_widening(
    IrOp* ops, uint32_t n, uint32_t lane, LoopTcoWarpSmem& sm, LoopTcoScratch& wscr)
{
    // Fast 32-lane pre-filter: require at least one `IR_MOVSXD_RM [RBP - d]` AND one backward `IR_JMP`!
    uint32_t my_bits = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_MOVSXD_RM && o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) my_bits |= 1u;
        if (o.op == IR_JMP && (uint32_t)o.imm < i) my_bits |= 2u;
    }
    for (int off = 16; off > 0; off >>= 1) my_bits |= __shfl_xor_sync(0xFFFFFFFFu, my_bits, off);
    if ((my_bits & 3u) != 3u) return false;

    classify_rbp_slots(ops, n, lane, sm);
    if (sm.ht_ovf != 0u) return false;
    collect_jumps_warp(ops, n, lane, wscr);

    uint32_t changed = 0u;
    if (lane == 0u && wscr.jmp_ovf == 0u) {
        // `slot_cknown[s]` bits: bit0=has_const_nonneg_init, bit1=disqualified, bit2=has_copy_init, bit7=proven_nonneg
        // `slot_cval[s]` holds `copy_src_slot` when bit2 is set!
        for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            uint8_t bad = ((sm.ht_flags[s] & 1u) != 0u || sm.ht_width[s] != 4u ||
                           sm.ht_stores[s] == 0u || sm.ht_loads[s] == 0u) ? 2u : 0u;
            wscr.slot_cknown[s] = bad;
            wscr.slot_cval[s]   = 0xFFFFFFFFULL;
        }

        LtcoSimpleIvLoop* loops = wscr.iv_loops;
        uint32_t n_loops = 0u;

        for (uint32_t m = 0u; m < wscr.n_jmps && n_loops < 24u; m++) {
            uint32_t latch = (uint32_t)wscr.jmp_src[m];
            uint32_t hdr   = (uint32_t)wscr.jmp_tgt[m];
            if (ops[latch].op != IR_JMP || hdr < 3u || hdr >= latch || latch + 1u >= n) continue;

            bool se = true;
            for (uint32_t j = 0u; j < wscr.n_jmps; j++) {
                uint32_t js = (uint32_t)wscr.jmp_src[j];
                uint32_t jt = (uint32_t)wscr.jmp_tgt[j];
                if ((js < hdr || js > latch) && (jt > hdr && jt <= latch)) { se = false; break; }
            }
            if (!se) continue;

            const IrOp h0 = ops[hdr];
            if ((h0.op != IR_MOVSXD_RM && h0.op != IR_MOV_RM32) || h0.r2 != RBP ||
                (h0.flags & 0x30u) != 0u || (int32_t)(int64_t)h0.imm >= 0) continue;
            int32_t iv_d = (int32_t)(int64_t)h0.imm;
            uint8_t r_iv = h0.r1;
            int iv_s = slot_ht_find(sm, iv_d);
            if (iv_s < 0 || (wscr.slot_cknown[iv_s] & 2u) != 0u) continue;

            uint32_t p = hdr + 1u;
            while (p < latch && ops[p].op == IR_NOP && !(ops[p].flags & 1u)) p++;
            if (p >= latch || (ops[p].flags & 1u)) continue;

            auto match_exit_jcc = [&](uint32_t after_cmp, uint32_t exp_exit, uint32_t& out_jcc, uint8_t& out_cont_cc) -> bool {
                uint32_t q = after_cmp;
                while (q < latch && ops[q].op == IR_NOP && !(ops[q].flags & 1u)) q++;
                if (q >= latch || (ops[q].flags & 1u)) return false;
                if (ops[q].op == IR_JCC && (uint32_t)ops[q].imm == exp_exit) {
                    out_jcc = q; out_cont_cc = (uint8_t)(ops[q].r1 ^ 1u); return true;
                }
                if (ops[q].op == IR_SETCC && ops[q].r2 == RAX) {
                    uint8_t scc = ops[q].r1;
                    uint32_t r = q + 1u;
                    while (r < latch && ops[r].op == IR_NOP && !(ops[r].flags & 1u)) r++;
                    if (r < latch && !(ops[r].flags & 1u) &&
                        (ops[r].op == IR_TEST_RR64 || ops[r].op == IR_TEST_RR32) &&
                        ops[r].r1 == RAX && ops[r].r2 == RAX) {
                        uint32_t s2 = r + 1u;
                        while (s2 < latch && ops[s2].op == IR_NOP && !(ops[s2].flags & 1u)) s2++;
                        if (s2 < latch && !(ops[s2].flags & 1u) &&
                            ops[s2].op == IR_JCC && (uint32_t)ops[s2].imm == exp_exit) {
                            if (ops[s2].r1 == CC_E)  { out_jcc = s2; out_cont_cc = scc; return true; }
                            if (ops[s2].r1 == CC_NE) { out_jcc = s2; out_cont_cc = (uint8_t)(scc ^ 1u); return true; }
                        }
                    }
                }
                return false;
            };

            uint8_t has_cb = 0u, is_le = 0u;
            int32_t cb_val = 0;
            uint32_t jcc_p = 0u;
            uint8_t cont_cc = 0u;
            bool guard_ok = false;

            if (ops[p].op == IR_CMP_RI32 && ops[p].r1 == r_iv) {
                has_cb = 1u;
                cb_val = (int32_t)(int64_t)ops[p].imm;
                if (match_exit_jcc(p + 1u, latch + 1u, jcc_p, cont_cc)) {
                    if (cont_cc == CC_L)  { is_le = 0u; guard_ok = true; }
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
                    (ops[q].op == IR_MOVSXD_RM || ops[q].op == IR_MOV_RM32 || ops[q].op == IR_MOV_RM64) &&
                    ops[q].r1 == RAX && ops[q].r2 == RBP)
                {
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
                        if (match_exit_jcc(cp + 1u, latch + 1u, jcc_p, cont_cc) && cont_cc == CC_L) {
                            guard_ok = true;
                        }
                    }
                }
            }
            if (!guard_ok || jcc_p + 1u >= latch) continue;
            loops[n_loops++] = {hdr, jcc_p + 1u, latch, iv_d, has_cb, cb_val, is_le, 0u};
        }

        // Single O(N) pass over all `IR_MOV_MR32 [RBP - d]` stores!
        for (uint32_t i = 3u; i < n; i++) {
            const IrOp o = ops[i];
            if (o.op != IR_MOV_MR32 || o.r1 != RBP || (o.flags & 0x30u) != 0u) continue;
            int32_t d = (int32_t)(int64_t)o.imm;
            if (d >= 0) continue;
            int s = slot_ht_find(sm, d);
            if (s < 0 || (wscr.slot_cknown[s] & 2u) != 0u) continue;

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
                    if ((int32_t)(int64_t)po.imm >= 0) { st_ok = true; wscr.slot_cknown[s] |= 1u; }
                } else if ((po.op == IR_XOR_RR32 || po.op == IR_XOR_RR64) && po.r1 == r_val && po.r2 == r_val) {
                    st_ok = true; wscr.slot_cknown[s] |= 1u;
                } else if ((po.op == IR_MOVSXD_RM || po.op == IR_MOV_RM32) && po.r1 == r_val &&
                           po.r2 == RBP && (po.flags & 0x30u) == 0u && (int32_t)(int64_t)po.imm < 0) {
                    int s_src = slot_ht_find(sm, (int32_t)(int64_t)po.imm);
                    if (s_src >= 0 && s_src != s && (wscr.slot_cknown[s_src] & 2u) == 0u) {
                        if (wscr.slot_cval[s] == 0xFFFFFFFFULL || wscr.slot_cval[s] == (uint64_t)(uint32_t)s_src) {
                            wscr.slot_cval[s] = (uint64_t)(uint32_t)s_src;
                            wscr.slot_cknown[s] |= 4u;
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
            if (!st_ok) wscr.slot_cknown[s] |= 2u;
        }
        // Disqualify any loop IV that had > 1 store inside its loop
        for (uint32_t l = 0u; l < n_loops; l++) {
            if (loops[l].store_cnt > 1u) {
                int s = slot_ht_find(sm, loops[l].iv_disp);
                if (s >= 0) wscr.slot_cknown[s] |= 2u;
            }
        }
        // Resolve 2-hop copy-init chain (`i = ii`) in O(ht_count)
        for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            uint8_t fl = wscr.slot_cknown[s];
            if ((fl & 2u) == 0u && (fl & 1u) != 0u && (fl & 4u) == 0u) {
                wscr.slot_cknown[s] |= 128u;
            }
        }
        for (int pass = 0; pass < 2; pass++) {
            for (uint32_t idx = 0u; idx < sm.ht_count; idx++) {
                uint32_t s = (uint32_t)sm.ht_used[idx];
                uint8_t fl = wscr.slot_cknown[s];
                if ((fl & (2u | 128u)) == 0u && (fl & 4u) != 0u) {
                    uint32_t src_s = (uint32_t)wscr.slot_cval[s];
                    if (src_s < SLOT_HT_CAP && (wscr.slot_cknown[src_s] & 128u) != 0u) {
                        wscr.slot_cknown[s] |= 128u;
                    }
                }
            }
        }

        for (uint32_t i = 3u; i < n; i++) {
            IrOp& o = ops[i];
            if (o.op == IR_MOVSXD_RM && o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm < 0) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (wscr.slot_cknown[s] & 128u) != 0u) {
                    o.op = IR_MOV_RM32;
                    changed = 1u;
                    if (i + 1u < n && !(ops[i + 1u].flags & 1u) &&
                        ops[i + 1u].op == IR_MOVSXD_RR && ops[i + 1u].r1 == o.r1 && ops[i + 1u].r2 == o.r1) {
                        ops[i + 1u] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                    }
                }
            }
        }
    }
    __syncwarp();
    changed = __shfl_sync(0xFFFFFFFFu, changed, 0);
    return changed != 0u;
}

// ============================================================
// Main Work-Stealing Warp Kernel
// ============================================================
__global__ __launch_bounds__(BLOCK_THREADS, 1) void k_opt_loop_tco(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_has_vol_type,
    const uint32_t* __restrict__ d_pch_has_vol_type,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    LoopTcoScratch* __restrict__ d_wscratch,
    uint32_t fast_o3,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    extern __shared__ LoopTcoWarpSmem s_smem[];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    LoopTcoWarpSmem& sm  = s_smem[wid_blk];
    LoopTcoScratch&  wsc = d_wscratch[g_wid];
    uint32_t pch_vol     = d_pch_has_vol_type ? (*d_pch_has_vol_type) : 0u;
    const bool use_fast  = (fast_o3 != 0u);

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
        if (cf_opt_level(cfl) < 2u || (cfl & CF_SYNTAX_ONLY) != 0u) continue;

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 4u || n > MAX_OPT_IR_OPS) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        if (func_has_opt_hazards(ops, n, env, lane)) continue;

        // Fast 32-lane pre-scan: detect self-calls & backward jumps (including do-while IR_JCC!) upfront!
        uint32_t my_pre = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            if (o.op == IR_CALL_SYM && (uint32_t)o.imm == fj.sym_id) my_pre |= 1u;
            else if ((o.op == IR_JMP || o.op == IR_JCC) && (uint32_t)o.imm < i) my_pre |= 2u;
        }
        for (int off = 16; off > 0; off >>= 1) my_pre |= __shfl_xor_sync(0xFFFFFFFFu, my_pre, off);
        bool has_self_call = ((my_pre & 1u) != 0u);
        bool has_back_jmp  = ((my_pre & 2u) != 0u);

        normalize_prologue_op(ops, n, lane);
        refresh_branch_targets(ops, n, lane);

        uint16_t ret_gp = compute_ret_gp_mask(fj, env);
        bool any_changed = false;

        // Pass 1: Escape-Safe Self Tail-Call Elimination (TCO)
        if (has_self_call && run_self_tco(ops, n, lane, fj, env, fm, wsc, use_fast)) {
            any_changed = true;
            has_back_jmp = true;
            uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
            if (lane == 0u) fm.ir_len = n;
            __syncwarp();
        }

        // Pass 2: Bitwise Rotate Combiner + GP Push/Pop + [RSP+off] + Scaled `IR_LEA_SIB` + Offset Fold
        bool slots_valid = false;
        bool rot_hit = run_rotate_combiner(ops, n, lane, sm, wsc, ret_gp, slots_valid, use_fast);
        if (rot_hit) {
            any_changed = true;
            sweep_dead_pure_defs(ops, n, lane, sm, wsc, ret_gp, use_fast);
            uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
            if (lane == 0u) fm.ir_len = n;
            __syncwarp();
            slots_valid = false;
        }

        bool lea_hit = run_gp_pushpop_and_lea_sib(ops, n, lane, sm, wsc, ret_gp, slots_valid, use_fast);
        if (lea_hit) {
            any_changed = true;
            if (!slots_valid) { classify_rbp_slots(ops, n, lane, sm); slots_valid = true; }
            sweep_dead_pure_defs(ops, n, lane, sm, wsc, ret_gp, use_fast);
            recount_rbp_slot_uses(ops, n, lane, sm);
            if (sm.ht_ovf == 0u) {
                uint32_t my_dse = 0u;
                for (uint32_t i = lane; i < n; i += 32u) {
                    IrOp o = ops[i];
                    uint8_t mw = 0u; bool mxmm = false;
                    if ((o.flags & 0x30u) == 0u && is_mem_store_op(o.op, mw, mxmm) && o.r1 == RBP) {
                        int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_loads[s] == 0u) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            my_dse = 1u;
                        }
                    }
                }
                if (__any_sync(0xFFFFFFFFu, my_dse != 0u)) {
                    sweep_dead_pure_defs(ops, n, lane, sm, wsc, ret_gp, use_fast);
                }
            }
            uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
            if (lane == 0u) fm.ir_len = n;
            __syncwarp();
            slots_valid = false;
        }

        // Pass 3: Trap-Safe Natural-Loop LICM + Row-Base Pointer Hoisting + Invariant Mem-Accum Scalarization
        if (has_back_jmp && !cf_is_opt_size(cfl) && n >= 12u && n + 48u < MAX_OPT_IR_OPS &&
            ops[2].op == IR_PROLOGUE_SUB_RSP && ops[2].aux <= 16u && ops[2].imm <= 0x20000000ULL) {
            uint32_t my_cand_loop = 0u;
            for (uint32_t latch = 5u + lane; latch + 1u < n; latch += 32u) {
                uint8_t lop = ops[latch].op;
                if (lop != IR_JMP && lop != IR_JCC) continue;
                uint32_t hdr = (uint32_t)ops[latch].imm;
                if (hdr < 3u || hdr >= latch) continue;
                if (lop == IR_JMP) {
                    uint32_t hdr_lim = (hdr + 22u < latch) ? (hdr + 22u) : latch;
                    bool hdr_jcc = false;
                    for (uint32_t k = hdr; k < hdr_lim; k++) {
                        if (k > hdr && (ops[k].flags & 1u)) break;
                        if (ops[k].op == IR_JCC) {
                            if ((uint32_t)ops[k].imm == latch + 1u) hdr_jcc = true;
                            break;
                        }
                        if (!is_pure_header_op(ops[k])) break;
                    }
                    if (!hdr_jcc) {
                        int32_t q = (int32_t)latch - 1;
                        while (q > (int32_t)hdr && ops[q].op == IR_NOP) q--;
                        if (!(q > (int32_t)hdr && ops[q].op == IR_JCC && (uint32_t)ops[q].imm == latch + 1u)) continue;
                    }
                }
                // Quick reject loops containing any call/asm/atomic/rep!
                bool has_call = false;
                for (uint32_t k = hdr; k <= latch; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_REP_MOVSB || kop == IR_REP_STOSB ||
                        kop == IR_MFENCE || kop == IR_XCHG_MR || kop == IR_LOCK_XADD_MR || kop == IR_LOCK_CMPXCHG_MR ||
                        kop == IR_INLINE_ASM || kop == IR_RAW_BYTES || kop == IR_ASM_BARRIER) {
                        has_call = true; break;
                    }
                }
                if (!has_call) { my_cand_loop = 1u; break; }
            }
            if (__any_sync(0xFFFFFFFFu, my_cand_loop != 0u)) {
                uint32_t tu_vol_bits = d_tu_has_vol_type[fj.tu_id] |
                    (((env.pch_src != nullptr || (fj.func_flags & 256u) != 0u)) ? pch_vol : 0u);
                bool has_vol = true;
                uint8_t restrict_mask = 0u;
                inspect_func_tokens_for_licm_warp(ts, pch_ts, d_tus[fj.tu_id], fj, env, lane,
                                                  (tu_vol_bits & 2u) != 0u, has_vol, restrict_mask);
                bool tu_vol = ((tu_vol_bits & 1u) != 0u);
                bool allow_non_rbp = !has_vol && !tu_vol;
                bool strict_alias  = ((cfl & CF_NO_STRICT_ALIASING) == 0u);

                uint32_t hoisted_lo = 0u, hoisted_hi = 0u;
                bool loop_opt_hit = false;
                bool analysis_valid = false;
                // Pass 3A: Inner-Loop Invariant Memory-Accumulator Scalarization (`*acc += ...`, `c[idx] += ...`)
                if (allow_non_rbp) {
                    for (int iter = 0; iter < 2; iter++) {
                        if (!run_mem_accum_scalarize(ops, n, lane, strict_alias, restrict_mask, ret_gp,
                                                     d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc,
                                                     analysis_valid, use_fast, d_ir_loc)) {
                            break;
                        }
                        loop_opt_hit = true;
                        any_changed = true;
                    }
                }
                // Pass 3B: Trap-Safe Natural-Loop LICM
                for (int iter = 0; iter < 4; iter++) {
                    if (!run_licm_one_loop(ops, n, lane, allow_non_rbp, strict_alias, restrict_mask, ret_gp,
                                           d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc,
                                           hoisted_lo, hoisted_hi, analysis_valid, use_fast, d_ir_loc)) {
                        break;
                    }
                    loop_opt_hit = true;
                    any_changed = true;
                }
                // Pass 3C: Invariant Row-Base Pointer Hoisting (`&arr[row + c]` -> `row_base[c]`, gated on `!CF_WRAPV`)
                if ((cfl & CF_WRAPV) == 0u) {
                    for (int iter = 0; iter < 3; iter++) {
                        if (!run_row_base_hoist(ops, n, lane, restrict_mask, ret_gp,
                                                d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc,
                                                analysis_valid, use_fast, d_ir_loc)) {
                            break;
                        }
                        loop_opt_hit = true;
                        any_changed = true;
                    }
                }
                // Pass 3D: Store-Free / Disjoint-Struct-Field / Strict-Aliasing Invariant Load LICM (while + do-while!)
                if (allow_non_rbp) {
                    for (int iter = 0; iter < 2; iter++) {
                        if (!run_struct_load_licm(ops, n, lane, strict_alias, restrict_mask, ret_gp,
                                                  d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wsc,
                                                  analysis_valid, use_fast, d_ir_loc)) {
                            break;
                        }
                        loop_opt_hit = true;
                        any_changed = true;
                    }
                }
                if (loop_opt_hit) {
                    classify_rbp_slots(ops, n, lane, sm);
                    sweep_dead_pure_defs(ops, n, lane, sm, wsc, ret_gp, use_fast);
                    uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
                    n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
                    if (lane == 0u) fm.ir_len = n;
                    __syncwarp();
                }
            }
        }

        // Pass 4: Non-Negative 4-byte IV `MOVSXD_RM -> MOV_RM32` Widening (for `-O2`/`-Os`; `-O3` runs it post-unroll!)
        bool will_unroll = (cf_opt_level(cfl) >= 3u) && ((cfl & CF_NO_UNROLL_LOOPS) == 0u) && !cf_is_opt_size(cfl);
        if (!will_unroll) {
            if (run_nonneg_iv_widening(ops, n, lane, sm, wsc)) {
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

void launch_ir_opt_loop_tco(
    uint32_t warp_blocks,
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuDesc* d_tus,
    uint32_t num_tus,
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
    if (num_jobs == 0u || num_tus == 0u) return;
    if (wave_compile_flags != 0u &&
        (cf_opt_level(wave_compile_flags) < 2u || (wave_compile_flags & CF_SYNTAX_ONLY) != 0u)) {
        return;
    }

    uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK; // 1 block/SM across all SMs -> max L1 for LoopTcoScratch!
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t off_ctrl   = 0ULL;
    size_t off_tu_vol = align16(off_ctrl   + 16ULL * sizeof(uint32_t));
    size_t off_wscr   = align16(off_tu_vol + (size_t)(num_tus + 1u) * sizeof(uint32_t));
    size_t total_sz   = align16(off_wscr   + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(LoopTcoScratch));

    uint8_t* base         = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl      = reinterpret_cast<uint32_t*>(base + off_ctrl);
    uint32_t* d_tu_vol    = reinterpret_cast<uint32_t*>(base + off_tu_vol);
    uint32_t* d_pch_vol   = d_tu_vol + num_tus;
    LoopTcoScratch* d_wsc = reinterpret_cast<LoopTcoScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_tu_vol, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));

    // Parallel multi-block TU volatile-type scanner (up to 64 blocks on small num_tus!)
    uint32_t blocks_per_tu = (num_tus <= 8u) ? 16u : ((num_tus <= 64u) ? 4u : 1u);
    uint32_t vol_blocks = num_tus * blocks_per_tu +
                          ((pch_ts.d_kind && pch_ts.total_tokens > 0u) ? blocks_per_tu : 0u);
    k_scan_tu_volatile_types<<<vol_blocks, 256u>>>(
        ts, pch_ts, d_tus, num_tus, blocks_per_tu, d_tu_vol, d_pch_vol);

    constexpr size_t kLtcoSmemBytes = sizeof(LoopTcoWarpSmem) * WARPS_PER_BLOCK;
    static std::once_flag s_ltco_once;
    std::call_once(s_ltco_once, []() {
        uint32_t lut[256];
        build_ltco_eff_lut(lut);
        CUDA_CHECK(cudaMemcpyToSymbol(c_ltco_eff_lut, lut, sizeof(lut)));
        cudaFuncSetAttribute(k_opt_loop_tco, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)kLtcoSmemBytes);
        cudaFuncSetAttribute(k_opt_loop_tco, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    });
    uint32_t fast_o3 = (std::getenv("GPUCC_NO_O3_FAST") == nullptr) ? 1u : 0u;
    k_opt_loop_tco<<<work_blocks, BLOCK_THREADS, kLtcoSmemBytes>>>(
        ts, pch_ts, d_tus, d_tu_vol, d_pch_vol, d_jobs, d_sorted_job_idx, d_envs, num_jobs,
        d_ctrl + 0u, d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc,
        fast_o3, d_ir_loc);
}

} // namespace arch_d
