#include "backend/ir/ir_opt_cfg.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t MAX_OPT_IR_OPS  = 8192u;
static constexpr uint32_t MAX_CFG_BBS     = 256u;
static constexpr uint32_t WARPS_PER_BLOCK = 4u;
static constexpr uint32_t BLOCK_THREADS   = WARPS_PER_BLOCK * 32u;
static constexpr uint32_t SLOT_HT_CAP     = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS = 192u;
static constexpr uint32_t GVN_HT_CAP      = 1024u;
static constexpr uint32_t MAX_GVN_VNS     = 480u;
static constexpr uint32_t MAX_PEND_PTRS   = 16u;
static constexpr uint32_t MEM_CACHE_CAP   = 8u;
static constexpr int      FWD_STK_CAP     = 16;

static constexpr uint8_t TU_VOL_TYPE   = 1u << 0; // TK_VOLATILE / TK_ATOMIC in typedef or struct/union
static constexpr uint8_t TU_VOL_GLOBAL = 1u << 1; // TK_VOLATILE / TK_ATOMIC at file scope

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

__device__ __forceinline__ bool fits_i32(uint64_t v) {
    int64_t sv = (int64_t)v;
    return sv >= -2147483648LL && sv <= 2147483647LL;
}

__device__ __forceinline__ bool is_pow2_u64(uint64_t v) {
    return v != 0ULL && (v & (v - 1ULL)) == 0ULL;
}

__device__ __forceinline__ uint8_t ctz_u64(uint64_t v) {
    return (uint8_t)(__ffsll((long long)v) - 1);
}

struct alignas(8) VnInfo {
    int8_t   reg;      // -1 or 0..31
    uint8_t  flags;    // bit0=zext32, bit1=sext32, bits2..6=slot_w (5 bits: bit4=is_xmm, bits0..3=bytes)
    uint16_t reg_gen;
    int16_t  slot;     // -1 or 0..255
    uint16_t slot_gen;

    __device__ __forceinline__ uint8_t zext32() const { return flags & 1u; }
    __device__ __forceinline__ uint8_t sext32() const { return (flags >> 1) & 1u; }
    __device__ __forceinline__ uint8_t slot_w() const { return (flags >> 2) & 31u; }
    __device__ __forceinline__ void set_slot_w(uint8_t sw) {
        flags = (uint8_t)((flags & 3u) | ((sw & 31u) << 2));
    }
};

struct PendPtrStore {
    uint16_t ptr_vn;
    uint16_t op_idx;
    int32_t  off;
    uint8_t  width;
    uint8_t  pad[3];
};

struct MemCacheEnt {
    uint16_t base_vn;
    uint16_t val_vn;
    int32_t  disp;
    uint8_t  width;
    uint8_t  load_op; // 0 = from store, else exact IR_MOV_RM* / IR_MOVSD_XM / IR_MOVSS_XM
    uint8_t  is_xmm;
    uint8_t  valid;
};

struct alignas(16) GvnSlot {
    uint64_t imm;
    uint32_t v1_v2; // (uint32_t)v1 | ((uint32_t)v2 << 16)
    uint32_t meta;  // bits0..9: epoch (10b), bits10..18: res_vn (9b), bits19..25: tag (7b), bits26..31: aux (6b)
};

// ============================================================
// Per-Warp Shared Memory (~31.2 KB/warp -> 62.4 KB/block at 2 warps/block, leaving 64 KB L1D!)
// Disjoint-lifetime union overlays liveness & forward-dataflow + SMEM GVN table!
// ============================================================
struct CfgWarpSmem {
    // Negative-[RBP + disp] slot classification hash table
    int32_t  ht_disp[SLOT_HT_CAP];
    uint32_t ht_ls[SLOT_HT_CAP];      // low 16b = loads, high 16b = stores (32-lane atomicAdd!)
    uint8_t  ht_width[SLOT_HT_CAP];
    uint8_t  ht_flags[SLOT_HT_CAP];   // bit0=escaped/overlap/mixed, bit1=has_load, bit2=has_store, bit3=has_fp
    uint8_t  ht_used[MAX_CLEAN_SLOTS];
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;

    union {
        // Phase 0: Scratch for 32-lane parallel `classify_rbp_slots` (1,024 B/warp — ZERO extra SMEM!)
        uint32_t ht_meta[SLOT_HT_CAP];
        // Phase A: BB-summary backward liveness bitmasks (5,120 B/warp)
        struct {
            uint16_t use_gp[MAX_CFG_BBS];
            uint16_t def_gp[MAX_CFG_BBS];
            uint16_t in_gp[MAX_CFG_BBS];
            uint16_t out_gp[MAX_CFG_BBS];
            uint16_t use_xmm[MAX_CFG_BBS];
            uint16_t def_xmm[MAX_CFG_BBS];
            uint16_t in_xmm[MAX_CFG_BBS];
            uint16_t out_xmm[MAX_CFG_BBS];
            uint8_t  use_fl[MAX_CFG_BBS];
            uint8_t  def_fl[MAX_CFG_BBS];
            uint8_t  in_fl[MAX_CFG_BBS];
            uint8_t  out_fl[MAX_CFG_BBS];
        };
        // Phase B: Forward pass live register / stack / pending-store / clean-slot / SMEM VN state (7,168 B/warp)
        struct {
            uint64_t     c_val[16];
            uint64_t     stk_cval[FWD_STK_CAP];
            uint16_t     copy_gen[16];
            uint16_t     xcopy_gen[16];
            uint16_t     cur_reg_gen[32];
            alignas(8) uint16_t reg_vn[32];
            uint16_t     stk_vn[FWD_STK_CAP];
            alignas(8) int8_t  copy_of[16];
            alignas(8) int8_t  xcopy_of[16];
            uint8_t      xcopy_w[16];
            uint8_t      stk_cvalid[FWD_STK_CAP];
            uint8_t      stk_zext32[FWD_STK_CAP];
            uint8_t      stk_sext32[FWD_STK_CAP];
            PendPtrStore pend[MAX_PEND_PTRS];
            uint16_t     bb_slot_epoch[SLOT_HT_CAP];
            uint16_t     slot_pend_epoch[SLOT_HT_CAP];
            int16_t      slot_pend_st[SLOT_HT_CAP];
            uint16_t     slot_vn[SLOT_HT_CAP];
            uint16_t     slot_wgen[SLOT_HT_CAP];
            uint8_t      slot_vn_w[SLOT_HT_CAP];
            uint8_t      bb_slot_cvalid[SLOT_HT_CAP];
            uint8_t      bb_slot_cw[SLOT_HT_CAP];
            MemCacheEnt  mc[MEM_CACHE_CAP];
            VnInfo       vn[MAX_GVN_VNS];
            uint16_t     reg_def_idx[16];
        };
    };

    __device__ __forceinline__ uint16_t loads(uint32_t s)  const { return (uint16_t)(ht_ls[s] & 0xFFFFu); }
    __device__ __forceinline__ uint16_t stores(uint32_t s) const { return (uint16_t)(ht_ls[s] >> 16); }
};

static_assert(sizeof(CfgWarpSmem) * WARPS_PER_BLOCK <= 48000u, "CfgWarpSmem must fit 48KB static SMEM");

// ============================================================
// GVN Table Entry (24 bytes)
// ============================================================
enum GvnTag : uint8_t {
    GVN_NONE = 0,
    GVN_CONST,
    GVN_ZEXT32,
    GVN_SEXT32,
    GVN_ZEXT8,
    GVN_SEXT8,
    GVN_ZEXT16,
    GVN_SEXT16,
    GVN_ADD64,
    GVN_SUB64,
    GVN_AND64,
    GVN_OR64,
    GVN_XOR64,
    GVN_IMUL64,
    GVN_ADD32,
    GVN_SUB32,
    GVN_AND32,
    GVN_OR32,
    GVN_XOR32,
    GVN_IMUL32,
    GVN_ADD_IMM64,
    GVN_AND_IMM64,
    GVN_OR_IMM64,
    GVN_XOR_IMM64,
    GVN_IMUL_IMM64,
    GVN_ADD_IMM32,
    GVN_AND_IMM32,
    GVN_OR_IMM32,
    GVN_XOR_IMM32,
    GVN_IMUL_IMM32,
    GVN_SHL_I64,
    GVN_SHR_I64,
    GVN_SAR_I64,
    GVN_ROL_I64,
    GVN_ROR_I64,
    GVN_SHL_I32,
    GVN_SHR_I32,
    GVN_SAR_I32,
    GVN_ROL_I32,
    GVN_ROR_I32,
    GVN_SHL_CL64,
    GVN_SHR_CL64,
    GVN_SAR_CL64,
    GVN_ROL_CL64,
    GVN_ROR_CL64,
    GVN_SHL_CL32,
    GVN_SHR_CL32,
    GVN_SAR_CL32,
    GVN_ROL_CL32,
    GVN_ROR_CL32,
    GVN_NEG64,
    GVN_NOT64,
    GVN_NEG32,
    GVN_NOT32,
    GVN_BSWAP32,
    GVN_BSWAP64,
    GVN_POPCNT32,
    GVN_POPCNT64,
    GVN_LEA_SIB,
    GVN_LEA_RIP,
    GVN_ADDSD,
    GVN_SUBSD,
    GVN_MULSD,
    GVN_DIVSD,
    GVN_ADDSS,
    GVN_SUBSS,
    GVN_MULSS,
    GVN_DIVSS,
    GVN_CVTSS2SD,
    GVN_CVTSD2SS,
    GVN_CVTSI2SD64,
    GVN_CVTSI2SS64,
    GVN_MUL64_LO,
    GVN_MUL64_HI,
    GVN_IMUL64_LO,
    GVN_IMUL64_HI,
    GVN_MEM_LOAD
};

// GvnSlot defined above CfgWarpSmem (16-byte aligned, SMEM-resident in fast path!)

// ============================================================
// Per-Warp Global Scratch Buffer (~162 KB/warp, L1-cached)
// ============================================================
struct alignas(16) CfgWorkerScratch {
    IrOp     buf[MAX_OPT_IR_OPS];
    uint16_t idx_map[MAX_OPT_IR_OPS + 1u];
    uint16_t op_gu[MAX_OPT_IR_OPS];
    uint16_t op_gd[MAX_OPT_IR_OPS];
    uint16_t op_xu[MAX_OPT_IR_OPS];
    uint16_t op_xd[MAX_OPT_IR_OPS];
    uint8_t  op_fl[MAX_OPT_IR_OPS];
    uint8_t  op_fl_live[MAX_OPT_IR_OPS];
    uint8_t  bb_of[MAX_OPT_IR_OPS];

    // 32-chunk parallel giant-BB backward liveness/DCE scratch
    uint16_t ck_ug[32];
    uint16_t ck_dg[32];
    uint16_t ck_ux[32];
    uint16_t ck_dx[32];
    uint8_t  ck_uf[32];
    uint8_t  ck_df[32];

    // CFG representation (num_bbs <= 256)
    uint16_t bb_start[MAX_CFG_BBS];
    uint16_t bb_end[MAX_CFG_BBS];
    int16_t  succ0[MAX_CFG_BBS];
    int16_t  succ1[MAX_CFG_BBS];
    uint8_t  exit_flags[MAX_CFG_BBS];
    uint8_t  reach[MAX_CFG_BBS];
    uint8_t  rpo[MAX_CFG_BBS];
    uint16_t in_deg[MAX_CFG_BBS];
    int16_t  sole_pred[MAX_CFG_BBS];
    uint16_t pred_off[MAX_CFG_BBS + 1u];
    uint8_t  pred_list[MAX_CFG_BBS * 2u];
    uint64_t dom[MAX_CFG_BBS][4];

    // Temporary BFS/DFS/CSR scratch for build_cfg_and_prune_unreachable (zero stack lmem!)
    uint16_t tmp_pcur[MAX_CFG_BBS];
    uint8_t  tmp_q[MAX_CFG_BBS];
    uint8_t  tmp_vis[MAX_CFG_BBS];
    uint8_t  tmp_stk_bb[MAX_CFG_BBS];
    uint8_t  tmp_stk_st[MAX_CFG_BBS];
    uint8_t  tmp_post[MAX_CFG_BBS];

    // Per-BB exit register constants for CFG-wide single-pred / meet constant propagation
    uint16_t exit_cvalid[MAX_CFG_BBS];
    uint16_t exit_zext32[MAX_CFG_BBS];
    uint16_t exit_sext32[MAX_CFG_BBS];
    uint64_t exit_cval[MAX_CFG_BBS][16];
    uint8_t  bb_visited[MAX_CFG_BBS];

    // Single-store dominated clean-slot constants (persistent epoch-indexed across functions!)
    uint8_t  sdef_bb[SLOT_HT_CAP];
    uint16_t sdef_idx[SLOT_HT_CAP];
    uint16_t sdef_epoch[SLOT_HT_CAP];
    uint8_t  sdef_cw[SLOT_HT_CAP];
    uint64_t sdef_cval[SLOT_HT_CAP];

    // Intra-BB clean-slot 64-bit constant values (metadata/epochs live in SMEM!)
    uint64_t bb_slot_cval[SLOT_HT_CAP];

    // Persistent warp-level epoch counters (eliminates per-function GVN & sdef zeroing!)
    uint16_t persist_gvn_epoch;
    uint16_t persist_fn_epoch;

    // GVN hash table (16-byte alignas(16) for single LDG/STG.128!)
    GvnSlot  gvn_ht[GVN_HT_CAP];
    struct alignas(16) VnExpr {
        uint64_t imm;
        uint16_t v1;
        uint16_t v2;
        uint8_t  tag;
        uint8_t  aux;
        uint16_t _pad;
    };
    VnExpr   vn_expr[MAX_GVN_VNS];
};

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

__constant__ uint32_t c_cfg_eff_lut[256];

static void build_cfg_eff_lut(uint32_t lut[256]) {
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
    uint32_t m = c_cfg_eff_lut[o.op];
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

__device__ __forceinline__ bool is_pure_flag_cmp_op(uint8_t op) {
    return op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32 ||
           op == IR_TEST_RR64 || op == IR_TEST_RR32 || op == IR_UCOMISD || op == IR_UCOMISS;
}

__device__ __noinline__ void refresh_branch_targets(IrOp* ops, uint32_t n, uint32_t lane) {
    for (uint32_t i = lane; i < n; i += 32u) {
        ops[i].flags &= 0x30u;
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

// ============================================================
// Negative-[RBP + disp] Slot Table & Exact Byte-Overlap Classification
// ============================================================
__device__ __forceinline__ int slot_ht_find(const CfgWarpSmem& sm, int32_t d) {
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
    const IrOp* ops, uint32_t n, uint32_t lane, CfgWarpSmem& sm)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]   = 0;
        sm.ht_ls[s]     = 0u;
        sm.ht_meta[s]   = 0u;
        sm.ht_width[s]  = 0u;
        sm.ht_flags[s]  = 0u;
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
        int32_t d = 0;
        uint32_t meta_bits = 0u;
        uint32_t ls_inc = 0u;
        bool is_slot_op = false;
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
                    meta_bits = (1u | 2u | 4u | 16u | 32u) | (16u << 8);
                    ls_inc = 0x00010001u;
                } else {
                    uint8_t w = 0u;
                    bool is_xmm = false;
                    if (is_mem_load_op(op, w, is_xmm)) {
                        if (o.r2 == RBP) {
                            is_slot_op = true;
                            uint32_t wm = (w == 1u) ? 1u : (w == 2u) ? 2u : (w == 4u) ? 4u : (w == 8u) ? 8u : 16u;
                            meta_bits = (2u | (is_xmm ? 8u : 0u)) | (wm << 8);
                            ls_inc = 1u;
                        }
                    } else if (is_mem_store_op(op, w, is_xmm)) {
                        if (o.r1 == RBP) {
                            is_slot_op = true;
                            uint32_t wm = (w == 1u) ? 1u : (w == 2u) ? 2u : (w == 4u) ? 4u : (w == 8u) ? 8u : 16u;
                            meta_bits = (4u | (is_xmm ? 8u : 0u)) | (wm << 8);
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
        if (w == 255u) fl |= (1u | 16u);
        sm.ht_width[s] = w;
        sm.ht_flags[s] = fl;
    }
    __syncwarp();

    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (sm.ht_width[s] >= 1u && sm.ht_width[s] <= 8u) ? (int32_t)sm.ht_width[s] : 8;
        bool other_ovl = false;
        for (uint32_t j = 0u; j < hc; j++) {
            if (j == idx) continue;
            uint32_t t = (uint32_t)sm.ht_used[j];
            int32_t od = sm.ht_disp[t];
            int32_t ow = (sm.ht_width[t] >= 1u && sm.ht_width[t] <= 8u) ? (int32_t)sm.ht_width[t] : 8;
            if (cd < od + ow && od < cd + cw) { other_ovl = true; break; }
        }
        bool ovl = other_ovl || ((sm.ht_flags[s] & 16u) != 0u);
        bool lea_esc = (sm.lea_ovf != 0u);
        if (!lea_esc) {
            for (uint32_t l = 0u; l < sm.n_leas; l++) {
                int32_t ld = sm.lea_disp[l];
                int32_t ls = sm.lea_span[l];
                if (cd < ld + ls && ld < cd + cw) { lea_esc = true; break; }
            }
        }
        bool esc = ovl || ((sm.ht_flags[s] & 1u) != 0u) || lea_esc;
        if (other_ovl || lea_esc) sm.ht_flags[s] |= 32u;
        if (ovl) sm.ht_flags[s] |= 1u | 16u;
        else if (esc) sm.ht_flags[s] |= 1u;
    }
    __syncwarp();
}

// Fast 32-lane parallel SMEM recount of `ht_ls` (loads/stores) for existing RBP slots!
__device__ __noinline__ void recount_rbp_slot_uses(
    const IrOp* ops, uint32_t n, uint32_t lane, CfgWarpSmem& sm)
{
    if (sm.ht_ovf != 0u || sm.ht_count == 0u) return;
    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        if ((sm.ht_flags[s] & 32u) == 0u) sm.ht_ls[s] = 0u;
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
        if (o.r1 != RBP && o.r2 != RBP) continue;
        int32_t d = (int32_t)(int64_t)o.imm;
        if (d >= 0) continue;
        uint8_t w = 0u; bool is_xmm = false;
        if (o.r2 == RBP && is_mem_load_op(o.op, w, is_xmm)) {
            int s = slot_ht_find(sm, d);
            if (s >= 0 && (sm.ht_flags[s] & 32u) == 0u) atomicAdd(&sm.ht_ls[s], 1u);
        } else if (o.r1 == RBP && is_mem_store_op(o.op, w, is_xmm)) {
            int s = slot_ht_find(sm, d);
            if (s >= 0 && (sm.ht_flags[s] & 32u) == 0u) atomicAdd(&sm.ht_ls[s], 1u << 16);
        }
    }
    __syncwarp();
}

// ============================================================
// Build CFG, Run BFS Unreachable-BB Elim, Predecessors, RPO, Dominators
// Zero local stack arrays (all temporaries live in wsc)!
// ============================================================
__device__ __noinline__ uint32_t build_cfg_and_prune_unreachable(
    IrOp* ops, uint32_t n, uint32_t lane, CfgWorkerScratch& wsc,
    uint32_t& out_num_rpo, bool& out_pruned_any, bool use_fast = true)
{
    uint32_t num_bbs = 0u;
    uint32_t num_rpo = 0u;
    uint32_t pruned  = 0u;

    // Phase 1 (32-lane parallel): Mark BB leaders in `wsc.op_fl_live[0..n)` & build `bb_start`/`bb_end`/`bb_of` via warp-ballot!
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        wsc.op_fl_live[i] = (i == 0u || (o.flags & 1u) != 0u) ? 1u : 0u;
    }
    __syncwarp();
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_UD2 ||
            (op == IR_CALL_R64 && o.r2 == 1u)) {
            if (i + 1u < n) wsc.op_fl_live[i + 1u] = 1u;
        }
    }
    __syncwarp();

    uint32_t nb_par = 0u;
    uint32_t inc_mask = (lane == 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool ldr = (i < n) && (wsc.op_fl_live[i] != 0u);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ldr);
        uint32_t cnt = (uint32_t)__popc(m);
        if (nb_par + cnt <= MAX_CFG_BBS) {
            uint32_t inc = (uint32_t)__popc(m & inc_mask);
            uint32_t bid = nb_par + inc - 1u;
            if (ldr) wsc.bb_start[bid] = (uint16_t)i;
            if (i < n) wsc.bb_of[i] = (uint8_t)bid;
        }
        nb_par += cnt;
    }
    __syncwarp();

    if (nb_par > 0u && nb_par <= MAX_CFG_BBS) {
        for (uint32_t b = lane; b < nb_par; b += 32u) {
            uint32_t bs = wsc.bb_start[b];
            uint32_t be = (b + 1u < nb_par) ? wsc.bb_start[b + 1u] : (uint16_t)n;
            wsc.bb_end[b]     = (uint16_t)be;
            wsc.reach[b]      = 0u;
            int16_t s0 = -1, s1 = -1;
            uint8_t ef = 0u;
            int32_t last_i = -1;
            for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
                if (ops[k].op != IR_NOP) { last_i = k; break; }
            }
            if (last_i < 0) {
                s0 = (b + 1u < nb_par) ? (int16_t)(b + 1u) : -1;
            } else {
                const IrOp lo = ops[last_i];
                uint8_t lop = lo.op;
                if (lop == IR_RET || lop == IR_UD2) {
                    ef = 1u;
                } else if (lop == IR_CALL_R64 && lo.r2 == 1u) {
                    ef = 2u;
                } else if (lop == IR_JMP) {
                    uint32_t tgt = (uint32_t)lo.imm;
                    s0 = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
                    if (tgt >= n) ef = 1u;
                } else if (lop == IR_JCC) {
                    s0 = (b + 1u < nb_par) ? (int16_t)(b + 1u) : -1;
                    uint32_t tgt = (uint32_t)lo.imm;
                    int16_t st = (tgt < n) ? (int16_t)wsc.bb_of[tgt] : -1;
                    if (tgt >= n) ef = 1u;
                    s1 = (st != s0) ? st : -1;
                } else {
                    s0 = (b + 1u < nb_par) ? (int16_t)(b + 1u) : -1;
                }
            }
            wsc.succ0[b]      = s0;
            wsc.succ1[b]      = s1;
            wsc.exit_flags[b] = ef;
        }
        __syncwarp();
    }

    if (lane == 0u) {
        uint32_t nb = nb_par;
        bool ovf = (nb > MAX_CFG_BBS);
        if (!ovf && nb == 1u && use_fast) {
            wsc.reach[0]     = 1u;
            wsc.in_deg[0]    = 0u;
            wsc.sole_pred[0] = -1;
            wsc.pred_off[0]  = 0u;
            wsc.pred_off[1]  = 0u;
            wsc.rpo[0]       = 0u;
            wsc.dom[0][0]    = 1ULL; wsc.dom[0][1] = 0ULL; wsc.dom[0][2] = 0ULL; wsc.dom[0][3] = 0ULL;
            num_rpo = 1u;
            num_bbs = 1u;
        } else if (!ovf && nb > 0u) {

            // BFS reachability from BB 0
            uint32_t qh = 0u, qt = 0u;
            wsc.reach[0] = 1u;
            wsc.tmp_q[qt++] = 0u;
            while (qh < qt) {
                uint8_t u = wsc.tmp_q[qh++];
                int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
                if (s0 >= 0 && !wsc.reach[s0]) { wsc.reach[s0] = 1u; wsc.tmp_q[qt++] = (uint8_t)s0; }
                if (s1 >= 0 && !wsc.reach[s1]) { wsc.reach[s1] = 1u; wsc.tmp_q[qt++] = (uint8_t)s1; }
            }

            // Eliminate unreachable BBs (parallelized below after lane-0 BFS!)
            // Reachable predecessor CSR & in_deg / sole_pred
            for (uint32_t b = 1u; b < nb; b++) {
                if (!wsc.reach[b]) {
                    wsc.succ0[b] = -1;
                    wsc.succ1[b] = -1;
                    wsc.exit_flags[b] = 0u;
                }
            }

            // Reachable predecessor CSR & in_deg / sole_pred
            for (uint32_t b = 0u; b < nb; b++) {
                wsc.in_deg[b]    = 0u;
                wsc.sole_pred[b] = -1;
            }
            for (uint32_t u = 0u; u < nb; u++) {
                if (!wsc.reach[u]) continue;
                int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
                if (s0 >= 0 && wsc.reach[s0]) {
                    wsc.in_deg[s0]++;
                    wsc.sole_pred[s0] = (wsc.in_deg[s0] == 1u) ? (int16_t)u : -1;
                }
                if (s1 >= 0 && wsc.reach[s1]) {
                    wsc.in_deg[s1]++;
                    wsc.sole_pred[s1] = (wsc.in_deg[s1] == 1u) ? (int16_t)u : -1;
                }
            }
            uint16_t poff = 0u;
            for (uint32_t b = 0u; b < nb; b++) {
                wsc.pred_off[b] = poff;
                wsc.tmp_pcur[b] = poff;
                poff += wsc.in_deg[b];
            }
            wsc.pred_off[nb] = poff;
            for (uint32_t u = 0u; u < nb; u++) {
                if (!wsc.reach[u]) continue;
                int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
                if (s0 >= 0 && wsc.reach[s0]) wsc.pred_list[wsc.tmp_pcur[s0]++] = (uint8_t)u;
                if (s1 >= 0 && wsc.reach[s1]) wsc.pred_list[wsc.tmp_pcur[s1]++] = (uint8_t)u;
            }

            // Iterative DFS for Reverse Postorder (RPO)
            for (uint32_t b = 0u; b < nb; b++) wsc.tmp_vis[b] = 0u;
            uint32_t sp = 0u, npost = 0u;
            wsc.tmp_vis[0] = 1u;
            wsc.tmp_stk_bb[sp] = 0u;
            wsc.tmp_stk_st[sp] = 0u;
            sp++;
            while (sp > 0u) {
                uint8_t u  = wsc.tmp_stk_bb[sp - 1u];
                uint8_t st = wsc.tmp_stk_st[sp - 1u];
                if (st == 0u) {
                    wsc.tmp_stk_st[sp - 1u] = 1u;
                    int16_t s0 = wsc.succ0[u];
                    if (s0 >= 0 && !wsc.tmp_vis[s0]) {
                        wsc.tmp_vis[s0] = 1u;
                        wsc.tmp_stk_bb[sp] = (uint8_t)s0;
                        wsc.tmp_stk_st[sp] = 0u;
                        sp++;
                    }
                } else if (st == 1u) {
                    wsc.tmp_stk_st[sp - 1u] = 2u;
                    int16_t s1 = wsc.succ1[u];
                    if (s1 >= 0 && !wsc.tmp_vis[s1]) {
                        wsc.tmp_vis[s1] = 1u;
                        wsc.tmp_stk_bb[sp] = (uint8_t)s1;
                        wsc.tmp_stk_st[sp] = 0u;
                        sp++;
                    }
                } else {
                    wsc.tmp_post[npost++] = u;
                    sp--;
                }
            }
            for (uint32_t k = 0u; k < npost; k++) {
                wsc.rpo[k] = wsc.tmp_post[npost - 1u - k];
            }
            num_rpo = npost;

            if (!use_fast) {
                for (uint32_t b = 1u; b < nb; b++) {
                    if (wsc.reach[b]) continue;
                    uint32_t bs = wsc.bb_start[b];
                    uint32_t be = wsc.bb_end[b];
                    for (uint32_t i = bs; i < be; i++) {
                        if (i >= 3u && ops[i].op != IR_NOP) {
                            ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            pruned = 1u;
                        }
                    }
                }
                uint64_t f0 = 0ULL, f1 = 0ULL, f2 = 0ULL, f3 = 0ULL;
                for (uint32_t b = 0u; b < nb; b++) {
                    if (wsc.reach[b]) {
                        uint64_t bit = 1ULL << (b & 63u);
                        if      (b < 64u)  f0 |= bit;
                        else if (b < 128u) f1 |= bit;
                        else if (b < 192u) f2 |= bit;
                        else               f3 |= bit;
                    }
                }
                wsc.dom[0][0] = 1ULL; wsc.dom[0][1] = 0ULL; wsc.dom[0][2] = 0ULL; wsc.dom[0][3] = 0ULL;
                for (uint32_t b = 1u; b < nb; b++) {
                    wsc.dom[b][0] = f0; wsc.dom[b][1] = f1; wsc.dom[b][2] = f2; wsc.dom[b][3] = f3;
                }
                for (uint32_t iter = 0u; iter < 16u; iter++) {
                    bool chg = false;
                    for (uint32_t ri = 1u; ri < num_rpo; ri++) {
                        uint8_t b = wsc.rpo[ri];
                        uint16_t ps = wsc.pred_off[b];
                        uint16_t pe = wsc.pred_off[b + 1u];
                        if (ps >= pe) continue;
                        uint64_t d0 = f0, d1 = f1, d2 = f2, d3 = f3;
                        for (uint16_t pi = ps; pi < pe; pi++) {
                            uint8_t p = wsc.pred_list[pi];
                            d0 &= wsc.dom[p][0];
                            d1 &= wsc.dom[p][1];
                            d2 &= wsc.dom[p][2];
                            d3 &= wsc.dom[p][3];
                        }
                        uint64_t bit = 1ULL << (b & 63u);
                        if      (b < 64u)  d0 |= bit;
                        else if (b < 128u) d1 |= bit;
                        else if (b < 192u) d2 |= bit;
                        else               d3 |= bit;
                        if (d0 != wsc.dom[b][0] || d1 != wsc.dom[b][1] ||
                            d2 != wsc.dom[b][2] || d3 != wsc.dom[b][3]) {
                            wsc.dom[b][0] = d0; wsc.dom[b][1] = d1;
                            wsc.dom[b][2] = d2; wsc.dom[b][3] = d3;
                            chg = true;
                        }
                    }
                    if (!chg) break;
                }
            }
            num_bbs = nb;
        }
    }

    num_bbs = __shfl_sync(0xFFFFFFFFu, num_bbs, 0);
    num_rpo = __shfl_sync(0xFFFFFFFFu, num_rpo, 0);
    if (use_fast && num_bbs > 1u) {
        // 32-lane parallel unreachable-BB pruning!
        if (num_rpo < num_bbs) {
            uint32_t my_pruned = 0u;
            for (uint32_t i = 3u + lane; i < n; i += 32u) {
                uint8_t b = wsc.bb_of[i];
                if (!wsc.reach[b] && ops[i].op != IR_NOP) {
                    ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                    my_pruned = 1u;
                }
            }
            if (__any_sync(0xFFFFFFFFu, my_pruned != 0u)) pruned = 1u;
        }
        // 32-lane parallel exact dominators (RPO 32-BB chunks, 1-word for nb<=64, 4-word for nb>64)!
        if (num_bbs <= 64u) {
            uint64_t f0 = 0ULL;
            uint32_t m0 = __ballot_sync(0xFFFFFFFFu, lane < num_bbs && wsc.reach[lane] != 0u);
            uint32_t m1 = (num_bbs > 32u) ? __ballot_sync(0xFFFFFFFFu, (lane + 32u) < num_bbs && wsc.reach[lane + 32u] != 0u) : 0u;
            f0 = (uint64_t)m0 | ((uint64_t)m1 << 32);
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                wsc.dom[b][0] = (b == 0u) ? 1ULL : f0;
                wsc.dom[b][1] = 0ULL; wsc.dom[b][2] = 0ULL; wsc.dom[b][3] = 0ULL;
            }
            __syncwarp();
            for (uint32_t iter = 0u; iter < 20u; iter++) {
                uint32_t my_chg = 0u;
                for (uint32_t base = 0u; base < num_rpo; base += 32u) {
                    uint32_t ri = base + lane;
                    uint8_t b = 0u;
                    uint64_t d0 = 0ULL;
                    bool chg = false;
                    if (ri >= 1u && ri < num_rpo) {
                        b = wsc.rpo[ri];
                        uint16_t ps = wsc.pred_off[b];
                        uint16_t pe = wsc.pred_off[b + 1u];
                        if (ps < pe) {
                            d0 = f0;
                            for (uint16_t pi = ps; pi < pe; pi++) {
                                d0 &= wsc.dom[wsc.pred_list[pi]][0];
                            }
                            d0 |= (1ULL << b);
                            if (d0 != wsc.dom[b][0]) { chg = true; my_chg = 1u; }
                        }
                    }
                    __syncwarp();
                    if (chg) wsc.dom[b][0] = d0;
                    __syncwarp();
                }
                if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) break;
            }
        } else {
            uint64_t fm[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            for (uint32_t w = 0u; w < 4u; w++) {
                uint32_t b0 = w * 64u + lane;
                uint32_t b1 = b0 + 32u;
                uint32_t lo = __ballot_sync(0xFFFFFFFFu, b0 < num_bbs && wsc.reach[b0] != 0u);
                uint32_t hi = __ballot_sync(0xFFFFFFFFu, b1 < num_bbs && wsc.reach[b1] != 0u);
                fm[w] = (uint64_t)lo | ((uint64_t)hi << 32);
            }
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                if (b == 0u) {
                    wsc.dom[0][0] = 1ULL; wsc.dom[0][1] = 0ULL; wsc.dom[0][2] = 0ULL; wsc.dom[0][3] = 0ULL;
                } else {
                    wsc.dom[b][0] = fm[0]; wsc.dom[b][1] = fm[1]; wsc.dom[b][2] = fm[2]; wsc.dom[b][3] = fm[3];
                }
            }
            __syncwarp();
            for (uint32_t iter = 0u; iter < 24u; iter++) {
                uint32_t my_chg = 0u;
                for (uint32_t base = 0u; base < num_rpo; base += 32u) {
                    uint32_t ri = base + lane;
                    uint8_t b = 0u;
                    uint64_t d0 = 0ULL, d1 = 0ULL, d2 = 0ULL, d3 = 0ULL;
                    bool chg = false;
                    if (ri >= 1u && ri < num_rpo) {
                        b = wsc.rpo[ri];
                        uint16_t ps = wsc.pred_off[b];
                        uint16_t pe = wsc.pred_off[b + 1u];
                        if (ps < pe) {
                            d0 = fm[0]; d1 = fm[1]; d2 = fm[2]; d3 = fm[3];
                            for (uint16_t pi = ps; pi < pe; pi++) {
                                uint8_t p = wsc.pred_list[pi];
                                d0 &= wsc.dom[p][0];
                                d1 &= wsc.dom[p][1];
                                d2 &= wsc.dom[p][2];
                                d3 &= wsc.dom[p][3];
                            }
                            uint64_t bit = 1ULL << (b & 63u);
                            if      (b < 64u)  d0 |= bit;
                            else if (b < 128u) d1 |= bit;
                            else if (b < 192u) d2 |= bit;
                            else               d3 |= bit;
                            if (d0 != wsc.dom[b][0] || d1 != wsc.dom[b][1] ||
                                d2 != wsc.dom[b][2] || d3 != wsc.dom[b][3]) {
                                chg = true; my_chg = 1u;
                            }
                        }
                    }
                    __syncwarp();
                    if (chg) {
                        wsc.dom[b][0] = d0; wsc.dom[b][1] = d1;
                        wsc.dom[b][2] = d2; wsc.dom[b][3] = d3;
                    }
                    __syncwarp();
                }
                if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) break;
            }
        }
    }
    out_num_rpo = num_rpo;
    out_pruned_any = (__shfl_sync(0xFFFFFFFFu, pruned, 0) != 0u);
    return num_bbs;
}

__device__ __forceinline__ bool dom_test(const CfgWorkerScratch& wsc, uint8_t b, uint8_t cand_dom) {
    return ((wsc.dom[b][cand_dom >> 6] >> (cand_dom & 63u)) & 1ULL) != 0ULL;
}

// ============================================================
// Fast BB-Summary Backward Liveness (32-lane parallel BB summaries + SMEM fixed-point)
// ============================================================
__device__ __noinline__ bool run_bb_liveness_and_dce(
    IrOp* ops, uint32_t n, uint32_t num_bbs, uint32_t lane,
    CfgWarpSmem& sm, CfgWorkerScratch& wsc,
    bool do_dce, bool use_clean_slots, bool use_fast = true)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    bool any_killed = false;
    uint32_t max_passes = (do_dce && n <= MAX_OPT_IR_OPS) ? 2u : 1u;

    for (uint32_t pass = 0u; pass < max_passes; pass++) {
        // 32-lane parallel per-op use/def precomputation (pass 1 skips when use_fast since killed ops zeroed their effects!)
        if (pass == 0u || !use_fast) {
            for (uint32_t i = lane; i < n; i += 32u) {
                const IrOp o = ops[i];
                if (o.op == IR_NOP) {
                    wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                } else {
                    OpEffects ef = use_fast ? ir_op_reg_effects_lut(o) : ir_op_reg_effects(o);
                    wsc.op_gu[i] = ef.gu; wsc.op_gd[i] = ef.gd;
                    wsc.op_xu[i] = ef.xu; wsc.op_xd[i] = ef.xd;
                    wsc.op_fl[i] = ef.fl;
                }
            }
            __syncwarp();
        }

        uint32_t my_giant = 0u;
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            if (!wsc.reach[b]) {
                sm.use_gp[b] = 0u; sm.def_gp[b] = 0u; sm.in_gp[b] = 0u; sm.out_gp[b] = 0u;
                sm.use_xmm[b] = 0u; sm.def_xmm[b] = 0u; sm.in_xmm[b] = 0u; sm.out_xmm[b] = 0u;
                sm.use_fl[b] = 0u; sm.def_fl[b] = 0u; sm.in_fl[b] = 0u; sm.out_fl[b] = 0u;
                continue;
            }
            uint32_t bs = wsc.bb_start[b];
            uint32_t be = wsc.bb_end[b];
            if (be - bs > 128u) { my_giant = 1u; continue; } // handled by 32-lane warp-tree below!
            uint16_t ug = 0u, dg = 0u, ux = 0u, dx = 0u;
            uint8_t  uf = 0u, df = 0u;
            for (uint32_t i = bs; i < be; i++) {
                uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                uint8_t  flm = wsc.op_fl[i];
                ug |= (uint16_t)(gu & ~dg);
                dg |= gd;
                ux |= (uint16_t)(xu & ~dx);
                dx |= xd;
                if ((flm & 2u) && !df) uf = 1u;
                if (flm & 1u) df = 1u;
            }
            sm.use_gp[b]  = ug; sm.def_gp[b]  = dg; sm.in_gp[b]  = ug; sm.out_gp[b]  = 0u;
            sm.use_xmm[b] = ux; sm.def_xmm[b] = dx; sm.in_xmm[b] = ux; sm.out_xmm[b] = 0u;
            sm.use_fl[b]  = uf; sm.def_fl[b]  = df; sm.in_fl[b]  = uf; sm.out_fl[b]  = 0u;
        }
        bool has_giant = (__any_sync(0xFFFFFFFFu, my_giant != 0u) != 0);
        __syncwarp();
        // 32-lane parallel associative warp-tree summary for any giant BB (`be - bs > 128`, e.g. unrolled loops!)
        if (has_giant) {
            for (uint32_t b = 0u; b < num_bbs; b++) {
                if (!wsc.reach[b]) continue;
                uint32_t bs = wsc.bb_start[b];
                uint32_t be = wsc.bb_end[b];
                if (be - bs <= 128u) continue;
                uint32_t len = be - bs;
                uint32_t chunk = (len + 31u) >> 5;
                uint32_t cs = bs + lane * chunk;
                uint32_t ce = cs + chunk;
                if (cs > be) cs = be;
                if (ce > be) ce = be;
                uint32_t ug = 0u, dg = 0u, ux = 0u, dx = 0u, uf = 0u, df = 0u;
                for (uint32_t i = cs; i < ce; i++) {
                    uint32_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint32_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint32_t flm = wsc.op_fl[i];
                    ug |= (gu & ~dg);
                    dg |= gd;
                    ux |= (xu & ~dx);
                    dx |= xd;
                    if ((flm & 2u) && !df) uf = 1u;
                    if (flm & 1u) df = 1u;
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
                    sm.use_gp[b]  = (uint16_t)ug; sm.def_gp[b]  = (uint16_t)dg; sm.in_gp[b]  = (uint16_t)ug; sm.out_gp[b]  = 0u;
                    sm.use_xmm[b] = (uint16_t)ux; sm.def_xmm[b] = (uint16_t)dx; sm.in_xmm[b] = (uint16_t)ux; sm.out_xmm[b] = 0u;
                    sm.use_fl[b]  = (uint8_t)uf;  sm.def_fl[b]  = (uint8_t)df;  sm.in_fl[b]  = (uint8_t)uf;  sm.out_fl[b]  = 0u;
                }
            }
            __syncwarp();
        }

        bool converged = false;
        if (use_fast && num_bbs == 1u) {
            if (lane == 0u && wsc.reach[0]) {
                uint8_t ef = wsc.exit_flags[0];
                uint16_t og = (ef & 2u) ? 0xFFFFu : ((ef & 1u) ? RET_GP : 0u);
                uint16_t ox = (ef & 2u) ? 0xFFFFu : ((ef & 1u) ? RET_XMM : 0u);
                uint8_t  of = (ef & 2u) ? 1u : 0u;
                sm.out_gp[0] = og; sm.out_xmm[0] = ox; sm.out_fl[0] = of;
                sm.in_gp[0]  = (uint16_t)(sm.use_gp[0]  | (og & ~sm.def_gp[0]));
                sm.in_xmm[0] = (uint16_t)(sm.use_xmm[0] | (ox & ~sm.def_xmm[0]));
                sm.in_fl[0]  = (uint8_t)(sm.use_fl[0]  | (sm.def_fl[0] ? 0u : of));
            }
            converged = true;
            __syncwarp();
        } else {
            const int32_t b_last = (((int32_t)num_bbs - 1) & ~31);
            for (uint32_t iter = 0u; iter < 40u; iter++) {
                uint32_t my_chg = 0u;
                for (int32_t base = b_last; base >= 0; base -= 32) {
                    uint32_t b = (uint32_t)base + lane;
                    bool active = (b < num_bbs && wsc.reach[b]);
                    uint16_t og = 0u, ox = 0u, ig = 0u, ix = 0u;
                    uint8_t  of = 0u, if_ = 0u;
                    bool chg = false;
                    if (active) {
                        uint8_t ef = wsc.exit_flags[b];
                        if (ef & 2u) {
                            og = 0xFFFFu; ox = 0xFFFFu; of = 1u;
                        } else if (ef & 1u) {
                            og = RET_GP; ox = RET_XMM; of = 0u;
                        }
                        int16_t s0 = wsc.succ0[b];
                        int16_t s1 = wsc.succ1[b];
                        if (s0 >= 0) { og |= sm.in_gp[s0]; ox |= sm.in_xmm[s0]; of |= sm.in_fl[s0]; }
                        if (s1 >= 0) { og |= sm.in_gp[s1]; ox |= sm.in_xmm[s1]; of |= sm.in_fl[s1]; }
                        ig = (uint16_t)(sm.use_gp[b]  | (og & ~sm.def_gp[b]));
                        ix = (uint16_t)(sm.use_xmm[b] | (ox & ~sm.def_xmm[b]));
                        if_ = (uint8_t)(sm.use_fl[b]  | (sm.def_fl[b] ? 0u : of));
                        if (ig != sm.in_gp[b] || ix != sm.in_xmm[b] || if_ != sm.in_fl[b]) {
                            chg = true; my_chg = 1u;
                        }
                    }
                    __syncwarp();
                    if (active) {
                        sm.out_gp[b]  = og;
                        sm.out_xmm[b] = ox;
                        sm.out_fl[b]  = of;
                        if (chg) {
                            sm.in_gp[b]  = ig;
                            sm.in_xmm[b] = ix;
                            sm.in_fl[b]  = if_;
                        }
                    }
                    __syncwarp();
                }
                if (!__any_sync(0xFFFFFFFFu, my_chg != 0u)) { converged = true; break; }
            }
        }
        if (!converged) {
            for (uint32_t b = lane; b < num_bbs; b += 32u) {
                sm.out_gp[b] = 0xFFFFu; sm.out_xmm[b] = 0xFFFFu; sm.out_fl[b] = 1u;
                sm.in_gp[b]  = 0xFFFFu; sm.in_xmm[b]  = 0xFFFFu; sm.in_fl[b]  = 1u;
            }
        }
        __syncwarp();

        uint32_t my_killed = 0u;
        uint32_t my_giant_b = 0u;
        for (uint32_t b = lane; b < num_bbs; b += 32u) {
            uint32_t bs = wsc.bb_start[b];
            uint32_t be = wsc.bb_end[b];
            if (!wsc.reach[b]) {
                for (uint32_t i = bs; i < be; i++) wsc.op_fl_live[i] = 1u;
                continue;
            }
            if (be - bs > 128u) {
                my_giant_b = 1u;
                continue;
            }
            uint16_t lg = sm.out_gp[b];
            uint16_t lx = sm.out_xmm[b];
            uint8_t  lf = sm.out_fl[b];

            for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
                uint32_t i = (uint32_t)ii;
                wsc.op_fl_live[i] = lf;
                IrOp o = ops[i];
                uint8_t op = o.op;
                if (op == IR_NOP) continue;

                uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                uint8_t  flm = wsc.op_fl[i];
                bool wf   = (flm & 1u) != 0u;
                bool rf   = (flm & 2u) != 0u;
                bool pdef = (flm & 4u) != 0u;

                if (i < 3u) {
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)((wf ? 0u : lf) | (rf ? 1u : 0u));
                    continue;
                }

                if (do_dce) {
                    if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 == o.r2) {
                        ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                        my_killed = 1u;
                        continue;
                    }
                    if (is_pure_flag_cmp_op(op) && lf == 0u) {
                        ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                        my_killed = 1u;
                        continue;
                    }
                    bool clean_dead_load = false;
                    if (!pdef && use_clean_slots && sm.ht_ovf == 0u && (o.flags & 0x30u) == 0u) {
                        uint8_t lw = 0u; bool lxmm = false;
                        if (is_mem_load_op(op, lw, lxmm) && o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            int s = slot_ht_find(sm, d);
                            if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && (lxmm || (o.r1 != RSP && o.r1 != RBP))) {
                                clean_dead_load = true;
                            }
                        }
                    }
                    if ((pdef || clean_dead_load) && (gd != 0u || xd != 0u) &&
                        (gd & lg) == 0u && (xd & lx) == 0u && (!wf || lf == 0u)) {
                        ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                        my_killed = 1u;
                        continue;
                    }
                }

                lg = (uint16_t)((lg & ~gd) | gu);
                lx = (uint16_t)((lx & ~xd) | xu);
                lf = (uint8_t)((wf ? 0u : lf) | (rf ? 1u : 0u));
            }
        }
        // 32-lane parallel backward liveness/DCE for giant BBs (`be - bs > 128`, e.g. unrolled loops!)
        if (__any_sync(0xFFFFFFFFu, my_giant_b != 0u)) {
            __syncwarp();
            for (uint32_t b = 0u; b < num_bbs; b++) {
                if (!wsc.reach[b]) continue;
                uint32_t bs = wsc.bb_start[b];
                uint32_t be = wsc.bb_end[b];
                if (be - bs <= 128u) continue;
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
                wsc.ck_ug[lane] = (uint16_t)ug; wsc.ck_dg[lane] = (uint16_t)dg;
                wsc.ck_ux[lane] = (uint16_t)ux; wsc.ck_dx[lane] = (uint16_t)dx;
                wsc.ck_uf[lane] = (uint8_t)uf;  wsc.ck_df[lane] = (uint8_t)df;
                __syncwarp();
                uint16_t lg = sm.out_gp[b];
                uint16_t lx = sm.out_xmm[b];
                uint8_t  lf = sm.out_fl[b];
                for (int c = 31; c > (int)lane; c--) {
                    lg = (uint16_t)(wsc.ck_ug[c] | (lg & ~wsc.ck_dg[c]));
                    lx = (uint16_t)(wsc.ck_ux[c] | (lx & ~wsc.ck_dx[c]));
                    lf = (uint8_t)(wsc.ck_uf[c] | (wsc.ck_df[c] ? 0u : lf));
                }
                for (int32_t ii = (int32_t)ce - 1; ii >= (int32_t)cs; ii--) {
                    uint32_t i = (uint32_t)ii;
                    wsc.op_fl_live[i] = lf;
                    IrOp o = ops[i];
                    uint8_t op = o.op;
                    if (op == IR_NOP) continue;
                    uint16_t gu = wsc.op_gu[i], gd = wsc.op_gd[i];
                    uint16_t xu = wsc.op_xu[i], xd = wsc.op_xd[i];
                    uint8_t  flm = wsc.op_fl[i];
                    bool wf   = (flm & 1u) != 0u;
                    bool rf   = (flm & 2u) != 0u;
                    bool pdef = (flm & 4u) != 0u;
                    if (i >= 3u && do_dce) {
                        if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 == o.r2) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                            my_killed = 1u;
                            continue;
                        }
                        if (is_pure_flag_cmp_op(op) && lf == 0u) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                            my_killed = 1u;
                            continue;
                        }
                        bool clean_dead_load = false;
                        if (!pdef && use_clean_slots && sm.ht_ovf == 0u && (o.flags & 0x30u) == 0u) {
                            uint8_t lw = 0u; bool lxmm = false;
                            if (is_mem_load_op(op, lw, lxmm) && o.r2 == RBP) {
                                int32_t d = (int32_t)(int64_t)o.imm;
                                int s = slot_ht_find(sm, d);
                                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && (lxmm || (o.r1 != RSP && o.r1 != RBP))) {
                                    clean_dead_load = true;
                                }
                            }
                        }
                        if ((pdef || clean_dead_load) && (gd != 0u || xd != 0u) &&
                            (gd & lg) == 0u && (xd & lx) == 0u && (!wf || lf == 0u)) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            wsc.op_gu[i] = 0u; wsc.op_gd[i] = 0u; wsc.op_xu[i] = 0u; wsc.op_xd[i] = 0u; wsc.op_fl[i] = 0u;
                            my_killed = 1u;
                            continue;
                        }
                    }
                    lg = (uint16_t)((lg & ~gd) | gu);
                    lx = (uint16_t)((lx & ~xd) | xu);
                    lf = (uint8_t)((wf ? 0u : lf) | (rf ? 1u : 0u));
                }
                __syncwarp();
            }
        }
        bool killed_this_pass = (__any_sync(0xFFFFFFFFu, my_killed != 0u) != 0);
        if (killed_this_pass) any_killed = true;
        if (!killed_this_pass) break;
    }
    return any_killed;
}

// ============================================================
// Exact x86-64 EFLAGS Condition Code Evaluator
// ============================================================
__device__ __forceinline__ uint16_t eval_cc_mask_from_flags(bool cf, bool zf, bool sf, bool of, bool pf) {
    uint16_t m = 0u;
    if (of)                m |= (1u << CC_O);
    if (!of)               m |= (1u << CC_NO);
    if (cf)                m |= (1u << CC_B);
    if (!cf)               m |= (1u << CC_AE);
    if (zf)                m |= (1u << CC_E);
    if (!zf)               m |= (1u << CC_NE);
    if (cf || zf)          m |= (1u << CC_BE);
    if (!cf && !zf)        m |= (1u << CC_A);
    if (sf)                m |= (1u << CC_S);
    if (!sf)               m |= (1u << CC_NS);
    if (pf)                m |= (1u << CC_P);
    if (!pf)               m |= (1u << CC_NP);
    if (sf != of)          m |= (1u << CC_L);
    if (sf == of)          m |= (1u << CC_GE);
    if (zf || (sf != of))  m |= (1u << CC_LE);
    if (!zf && (sf == of)) m |= (1u << CC_G);
    return m;
}

__device__ __forceinline__ uint16_t eval_cmp_test_cc(uint8_t op, uint64_t u1, uint64_t u2) {
    if (op == IR_CMP_RR64 || op == IR_CMP_RI64) {
        uint64_t res = u1 - u2;
        return eval_cc_mask_from_flags(
            u1 < u2, res == 0ULL, (res >> 63) != 0ULL,
            (((u1 ^ u2) & (u1 ^ res)) >> 63) != 0ULL,
            (__popc((uint32_t)(res & 0xFFu)) & 1) == 0);
    }
    if (op == IR_CMP_RR32 || op == IR_CMP_RI32) {
        uint32_t a = (uint32_t)u1, b = (uint32_t)u2, res = a - b;
        return eval_cc_mask_from_flags(
            a < b, res == 0u, (res >> 31) != 0u,
            (((a ^ b) & (a ^ res)) >> 31) != 0u,
            (__popc(res & 0xFFu) & 1) == 0);
    }
    if (op == IR_TEST_RR64) {
        uint64_t res = u1 & u2;
        return eval_cc_mask_from_flags(
            false, res == 0ULL, (res >> 63) != 0ULL, false,
            (__popc((uint32_t)(res & 0xFFu)) & 1) == 0);
    }
    uint32_t res = (uint32_t)u1 & (uint32_t)u2;
    return eval_cc_mask_from_flags(
        false, res == 0u, (res >> 31) != 0u, false,
        (__popc(res & 0xFFu) & 1) == 0);
}

__device__ __forceinline__ uint64_t apply_load_ext(uint8_t load_op, uint64_t raw) {
    switch (load_op) {
        case IR_MOV_RM64:   return raw;
        case IR_MOV_RM32:   return (uint64_t)(uint32_t)raw;
        case IR_MOVSXD_RM:  return (uint64_t)(int64_t)(int32_t)(uint32_t)raw;
        case IR_MOVZX_RM16: return (uint64_t)(uint16_t)raw;
        case IR_MOVSX_RM16: return (uint64_t)(int64_t)(int16_t)(uint16_t)raw;
        case IR_MOVZX_RM8:  return (uint64_t)(uint8_t)raw;
        case IR_MOVSX_RM8:  return (uint64_t)(int64_t)(int8_t)(uint8_t)raw;
        default:            return raw;
    }
}

// ============================================================
// Free Non-Inlined Helpers for Forward Dataflow (NEVER take &FwdCtx -> 0 STL/LDL spills!)
// ============================================================
__device__ __forceinline__ uint16_t alloc_vn_free(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint16_t& next_vn, uint8_t is_z32, uint8_t is_s32)
{
    if (next_vn >= MAX_GVN_VNS) return 0u;
    uint16_t v = next_vn++;
    sm.vn[v] = VnInfo{-1, (uint8_t)((is_z32 & 1u) | ((is_s32 & 1u) << 1)), 0u, -1, 0u};
    wsc.vn_expr[v].tag = GVN_NONE;
    return v;
}

__device__ __forceinline__ void bind_vn_to_reg_free(CfgWarpSmem& sm, uint16_t v, uint8_t renc) {
    sm.reg_vn[renc] = v;
    if (v > 0u && v < MAX_GVN_VNS) {
        VnInfo vi = sm.vn[v];
        int8_t er = vi.reg;
        if (er < 0 || vi.reg_gen != sm.cur_reg_gen[(uint8_t)er] ||
            (er == (int8_t)RAX && renc != RAX && renc != RCX && renc < 16u)) {
            sm.vn[v].reg     = (int8_t)renc;
            sm.vn[v].reg_gen = sm.cur_reg_gen[renc];
        }
    }
}

__device__ __forceinline__ int8_t get_live_vn_reg_free(CfgWarpSmem& sm, uint16_t v) {
    if (v == 0u || v >= MAX_GVN_VNS) return -1;
    VnInfo vi = sm.vn[v];
    int8_t r = vi.reg;
    if (r >= 0 && vi.reg_gen == sm.cur_reg_gen[(uint8_t)r]) return r;
    if (r >= 0) {
        int lo = (r < 16) ? 0 : 16;
        int hi = lo + 16;
        for (int k = lo; k < hi; k++) {
            if (sm.reg_vn[k] == v) {
                sm.vn[v].reg     = (int8_t)k;
                sm.vn[v].reg_gen = sm.cur_reg_gen[k];
                return (int8_t)k;
            }
        }
    }
    sm.vn[v].reg = -1;
    return -1;
}

__device__ __forceinline__ int16_t get_live_vn_slot_free(CfgWarpSmem& sm, uint16_t v) {
    if (v == 0u || v >= MAX_GVN_VNS) return -1;
    VnInfo vi = sm.vn[v];
    int16_t s = vi.slot;
    if (s >= 0 && vi.slot_gen == sm.slot_wgen[s]) return s;
    sm.vn[v].slot = -1;
    return -1;
}

__device__ __noinline__ uint32_t gvn_lookup_or_insert_free(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc,
    uint16_t gvn_epoch, uint16_t next_vn,
    uint8_t tag, uint8_t aux, uint16_t v1, uint16_t v2, uint64_t imm,
    uint8_t is_z32, uint8_t is_s32)
{
    if (tag == GVN_NONE) return ((uint32_t)next_vn << 16);
    if (next_vn >= MAX_GVN_VNS && v1 == 0u && v2 == 0u && tag != GVN_CONST) return ((uint32_t)next_vn << 16);
    uint64_t h = ((uint64_t)tag << 48) ^ ((uint64_t)aux << 40) ^
                 ((uint64_t)v1 << 16) ^ (uint64_t)v2 ^ (imm * 0x9E3779B97F4A7C15ULL);
    h ^= (h >> 33);
    h *= 0xFF51AFD7ED558CCDULL;
    uint32_t idx = (uint32_t)(h ^ (h >> 33)) & (GVN_HT_CAP - 1u);
    uint32_t v1_v2 = (uint32_t)v1 | ((uint32_t)v2 << 16);
    uint32_t ep10  = (uint32_t)(gvn_epoch & 0x3FFu);
    uint32_t key_m = ep10 | (((uint32_t)(tag & 0x7Fu)) << 19) | (((uint32_t)(aux & 0x3Fu)) << 26);
    for (uint32_t step = 0u; step < 2u; step++) {
        uint32_t p = (idx + step) & (GVN_HT_CAP - 1u);
        uint4 raw = *reinterpret_cast<const uint4*>(&wsc.gvn_ht[p]);
        if ((raw.w & 0x3FFu) != ep10) {
            uint16_t nv = alloc_vn_free(sm, wsc, next_vn, is_z32, is_s32);
            if (nv == 0u) return ((uint32_t)next_vn << 16);
            uint4 ins;
            ins.x = (uint32_t)(imm & 0xFFFFFFFFULL);
            ins.y = (uint32_t)(imm >> 32);
            ins.z = v1_v2;
            ins.w = key_m | (((uint32_t)(nv & 0x1FFu)) << 10);
            *reinterpret_cast<uint4*>(&wsc.gvn_ht[p]) = ins;
            uint4 ve;
            ve.x = ins.x;
            ve.y = ins.y;
            ve.z = v1_v2;
            ve.w = (uint32_t)tag | ((uint32_t)aux << 8);
            *reinterpret_cast<uint4*>(&wsc.vn_expr[nv]) = ve;
            return ((uint32_t)next_vn << 16) | (uint32_t)nv;
        }
        if (raw.z == v1_v2 && (raw.w & 0xFFF803FFu) == key_m &&
            (((uint64_t)raw.y << 32) | (uint64_t)raw.x) == imm) {
            return ((uint32_t)next_vn << 16) | 0x8000u | ((raw.w >> 10) & 0x1FFu);
        }
    }
    return ((uint32_t)next_vn << 16);
}

struct FwdColdRet {
    uint32_t pk;
    uint32_t m1;
    uint32_t m2;
};

__device__ __noinline__ uint32_t get_gp_vn_slow_free(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc,
    uint16_t gvn_epoch, uint16_t next_vn, uint8_t r, uint8_t rfl)
{
    if (rfl & 1u) {
        if (next_vn < MAX_GVN_VNS) {
            uint64_t cv = sm.c_val[r];
            uint8_t z32 = ((cv >> 32) == 0ULL) ? 1u : 0u;
            uint8_t s32 = ((int64_t)(int32_t)(uint32_t)cv == (int64_t)cv) ? 1u : 0u;
            uint32_t pk = gvn_lookup_or_insert_free(sm, wsc, gvn_epoch, next_vn, GVN_CONST, 0u, 0u, 0u, cv, z32, s32);
            next_vn = (uint16_t)(pk >> 16);
            uint16_t cvn = (uint16_t)(pk & 0x7FFFu);
            if (cvn != 0u) {
                bind_vn_to_reg_free(sm, cvn, r);
                return ((uint32_t)next_vn << 16) | (uint32_t)cvn;
            }
        }
    }
    uint16_t cur = sm.reg_vn[r];
    if (cur == 0u && next_vn < MAX_GVN_VNS) {
        cur = alloc_vn_free(sm, wsc, next_vn, (uint8_t)((rfl >> 1) & 1u), (uint8_t)((rfl >> 2) & 1u));
        bind_vn_to_reg_free(sm, cur, r);
    }
    return ((uint32_t)next_vn << 16) | (uint32_t)cur;
}

__device__ __noinline__ FwdColdRet try_gvn_replace_slow_free(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint16_t ebb_epoch,
    uint32_t m1, uint32_t m2,
    IrOp* o_ptr, uint32_t i, uint8_t dst, bool dst_xmm, bool is_32bit,
    uint16_t res_vn, bool allow_slot_reload)
{
    if (wsc.op_fl_live[i] != 0u) return {0u, m1, m2};
    IrOp& o = *o_ptr;
    uint8_t fl = (uint8_t)(o.flags & 1u);
    uint16_t cval_m = (uint16_t)(m1 & 0xFFFFu);
    uint16_t copy_m = (uint16_t)(m1 >> 16);
    uint16_t z32_m  = (uint16_t)(m2 & 0xFFFFu);
    uint16_t s32_m  = (uint16_t)(m2 >> 16);

    auto pack_ret = [&](uint32_t hit) -> FwdColdRet {
        return {hit, (uint32_t)cval_m | ((uint32_t)copy_m << 16), (uint32_t)z32_m | ((uint32_t)s32_m << 16)};
    };
    auto clob_gp = [&](uint8_t r) {
        if (r >= 16u) return;
        uint16_t nb = (uint16_t)~(1u << r);
        cval_m &= nb; z32_m &= nb; s32_m &= nb; copy_m &= nb;
        sm.reg_vn[r] = 0u; sm.cur_reg_gen[r]++;
    };
    auto clob_xmm = [&](uint8_t x) {
        if (x >= 16u) return;
        sm.xcopy_of[x] = -1; sm.xcopy_w[x] = 0u;
        sm.reg_vn[16u + x] = 0u; sm.cur_reg_gen[16u + x]++;
    };
    auto ensure_ebb = [&](int s) {
        if (sm.bb_slot_epoch[s] != ebb_epoch) {
            sm.bb_slot_epoch[s]   = ebb_epoch;
            sm.bb_slot_cvalid[s]  = 0u;
            sm.slot_vn[s]         = 0u;
            sm.slot_vn_w[s]       = 0u;
            sm.slot_pend_st[s]    = -1;
            sm.slot_pend_epoch[s] = 0u;
        }
    };

    int8_t lr = get_live_vn_reg_free(sm, res_vn);
    if (lr >= 0) {
        bool lr_xmm = (lr >= 16);
        uint8_t lreg = lr_xmm ? (uint8_t)(lr - 16) : (uint8_t)lr;
        if (lr_xmm == dst_xmm) {
            if (!dst_xmm) {
                if (lreg == dst && (!is_32bit || ((z32_m >> dst) & 1u) != 0u)) {
                    o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                    return pack_ret(1u);
                }
                if (is_32bit) {
                    o = {IR_MOV_RR32, dst, lreg, fl, 0u, 0ULL};
                    uint16_t lz = (uint16_t)((z32_m >> lreg) & 1u);
                    clob_gp(dst);
                    z32_m |= (uint16_t)(1u << dst);
                    if (lz && lreg != RSP && lreg != RBP && lreg != dst) {
                        copy_m |= (uint16_t)(1u << dst);
                        sm.copy_of[dst]  = (int8_t)lreg;
                        sm.copy_gen[dst] = sm.cur_reg_gen[lreg];
                    }
                    bind_vn_to_reg_free(sm, res_vn, dst);
                    return pack_ret(1u);
                } else {
                    o = {IR_MOV_RR64, dst, lreg, fl, 0u, 0ULL};
                    uint16_t lz = (uint16_t)((z32_m >> lreg) & 1u);
                    uint16_t ls = (uint16_t)((s32_m >> lreg) & 1u);
                    clob_gp(dst);
                    if (lz) z32_m |= (uint16_t)(1u << dst);
                    if (ls) s32_m |= (uint16_t)(1u << dst);
                    if (lreg != RSP && lreg != RBP && lreg != dst) {
                        copy_m |= (uint16_t)(1u << dst);
                        sm.copy_of[dst]  = (int8_t)lreg;
                        sm.copy_gen[dst] = sm.cur_reg_gen[lreg];
                    }
                    bind_vn_to_reg_free(sm, res_vn, dst);
                    return pack_ret(1u);
                }
            } else {
                if (lreg == dst) {
                    o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                    return pack_ret(1u);
                }
                o = {is_32bit ? IR_MOVSS_RR : IR_MOVSD_RR, dst, lreg, fl, 0u, 0ULL};
                clob_xmm(dst);
                sm.xcopy_of[dst]  = (int8_t)lreg;
                sm.xcopy_w[dst]   = is_32bit ? 4u : 8u;
                sm.xcopy_gen[dst] = sm.cur_reg_gen[16u + lreg];
                bind_vn_to_reg_free(sm, res_vn, (uint8_t)(16u + dst));
                return pack_ret(1u);
            }
        }
    }

    if (allow_slot_reload && sm.ht_ovf == 0u) {
        int16_t s = get_live_vn_slot_free(sm, res_vn);
        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
            VnInfo vi = sm.vn[res_vn];
            uint8_t sw = vi.slot_w();
            bool sw_xmm = (sw & 16u) != 0u;
            uint8_t sbytes = sw & 15u;
            if (!dst_xmm && !sw_xmm) {
                if (!is_32bit && sbytes == 8u) {
                    o = {IR_MOV_RM64, dst, RBP, fl, 0u, (uint64_t)(int64_t)sm.ht_disp[s]};
                    ensure_ebb(s);
                    sm.slot_pend_st[s] = -1;
                    clob_gp(dst);
                    if (vi.zext32()) z32_m |= (uint16_t)(1u << dst);
                    if (vi.sext32()) s32_m |= (uint16_t)(1u << dst);
                    bind_vn_to_reg_free(sm, res_vn, dst);
                    return pack_ret(1u);
                }
                if (is_32bit && (sbytes == 4u || sbytes == 8u)) {
                    o = {IR_MOV_RM32, dst, RBP, fl, 0u, (uint64_t)(int64_t)sm.ht_disp[s]};
                    ensure_ebb(s);
                    sm.slot_pend_st[s] = -1;
                    clob_gp(dst);
                    z32_m |= (uint16_t)(1u << dst);
                    bind_vn_to_reg_free(sm, res_vn, dst);
                    return pack_ret(1u);
                }
            } else if (dst_xmm && sw_xmm) {
                if (!is_32bit && sbytes == 8u) {
                    o = {IR_MOVSD_XM, dst, RBP, fl, 0u, (uint64_t)(int64_t)sm.ht_disp[s]};
                    ensure_ebb(s);
                    sm.slot_pend_st[s] = -1;
                    clob_xmm(dst);
                    bind_vn_to_reg_free(sm, res_vn, (uint8_t)(16u + dst));
                    return pack_ret(1u);
                }
                if (is_32bit && sbytes == 4u) {
                    o = {IR_MOVSS_XM, dst, RBP, fl, 0u, (uint64_t)(int64_t)sm.ht_disp[s]};
                    ensure_ebb(s);
                    sm.slot_pend_st[s] = -1;
                    clob_xmm(dst);
                    bind_vn_to_reg_free(sm, res_vn, (uint8_t)(16u + dst));
                    return pack_ret(1u);
                }
            }
        }
    }
    return pack_ret(0u);
}

// ============================================================
// Clean Non-Inlined Forward Dataflow State Context (Zero Local Spills!)
// ============================================================
struct FwdCtx {
    CfgWarpSmem&      sm;
    CfgWorkerScratch& wsc;
    int               stk_sp;
    bool              fl_valid;
    uint16_t          fl_cc_mask;
    uint16_t          ebb_epoch;
    uint16_t          gvn_epoch;
    uint16_t          pend_epoch;
    uint16_t          esc_epoch;
    uint16_t          esc_pend_epoch;
    uint16_t          fn_epoch;
    uint16_t          mem_epoch;
    uint16_t          next_vn;
    uint32_t          npend;
    uint32_t          cfg_chg;
    uint32_t          ir_chg;
    uint8_t           add_cf_width;  // 0=invalid, 4=32-bit ADD CF valid, 8=64-bit ADD CF valid
    uint8_t           mc_rr;
    uint8_t           mc_valid_mask;
    bool              allow_strict_alias;
    uint16_t          rdef_m;
    uint16_t          cval_m;
    uint16_t          copy_m;
    uint16_t          z32_m;
    uint16_t          s32_m;
    uint16_t          add_cf_sum_vn;
    uint16_t          add_cf_op1_vn;
    uint16_t          add_cf_op2_vn;

    __device__ __forceinline__ uint32_t pack_m1() const { return (uint32_t)cval_m | ((uint32_t)copy_m << 16); }
    __device__ __forceinline__ uint32_t pack_m2() const { return (uint32_t)z32_m  | ((uint32_t)s32_m  << 16); }
    __device__ __forceinline__ void unpack_m(uint32_t m1, uint32_t m2) {
        cval_m = (uint16_t)(m1 & 0xFFFFu); copy_m = (uint16_t)(m1 >> 16);
        z32_m  = (uint16_t)(m2 & 0xFFFFu); s32_m  = (uint16_t)(m2 >> 16);
    }
    __device__ __forceinline__ bool is_cval(uint8_t r) const { return ((cval_m >> r) & 1u) != 0u; }
    __device__ __forceinline__ bool is_z32(uint8_t r)  const { return ((z32_m  >> r) & 1u) != 0u; }
    __device__ __forceinline__ bool is_s32(uint8_t r)  const { return ((s32_m  >> r) & 1u) != 0u; }
    __device__ __forceinline__ void set_z32(uint8_t r) { z32_m |= (uint16_t)(1u << r); }
    __device__ __forceinline__ void set_s32(uint8_t r) { s32_m |= (uint16_t)(1u << r); }
    __device__ __forceinline__ void set_copy(uint8_t dst, uint8_t src) {
        copy_m |= (uint16_t)(1u << dst);
        sm.copy_of[dst]  = (int8_t)src;
        sm.copy_gen[dst] = sm.cur_reg_gen[src];
    }

    __device__ __forceinline__ void clear_mem_cache() {
        mc_valid_mask = 0u;
    }

    __device__ __forceinline__ void normalize_ptr_off(uint16_t p_vn, int32_t d, uint16_t& out_bvn, int32_t& out_disp) const {
        int64_t acc = (int64_t)d;
        uint16_t cur = p_vn;
        for (int step = 0; step < 2 && cur > 0u && cur < MAX_GVN_VNS; step++) {
            const CfgWorkerScratch::VnExpr ve = wsc.vn_expr[cur];
            if (ve.tag == GVN_ADD_IMM64 && ve.v1 > 0u) {
                int64_t nxt = acc + (int64_t)ve.imm;
                if (nxt < -2147483648LL || nxt > 2147483647LL) break;
                acc = nxt;
                cur = ve.v1;
            } else {
                break;
            }
        }
        out_bvn  = cur;
        out_disp = (int32_t)acc;
    }

    __device__ __forceinline__ void mc_insert(uint16_t bvn, int32_t disp, uint8_t width, uint8_t load_op, uint8_t is_xmm, uint16_t val_vn) {
        if (bvn == 0u || val_vn == 0u || val_vn >= MAX_GVN_VNS) return;
        int empty_idx = -1;
        uint8_t vm = mc_valid_mask;
        #pragma unroll
        for (uint32_t k = 0u; k < MEM_CACHE_CAP; k++) {
            if (vm & (1u << k)) {
                if (sm.mc[k].base_vn == bvn && sm.mc[k].disp == disp &&
                    sm.mc[k].width == width && sm.mc[k].is_xmm == is_xmm) {
                    sm.mc[k].val_vn  = val_vn;
                    sm.mc[k].load_op = load_op;
                    return;
                }
            } else if (empty_idx < 0) {
                empty_idx = (int)k;
            }
        }
        uint32_t slot = (empty_idx >= 0) ? (uint32_t)empty_idx : (uint32_t)(mc_rr++ & (MEM_CACHE_CAP - 1u));
        sm.mc[slot] = {bvn, val_vn, disp, width, load_op, is_xmm, 1u};
        mc_valid_mask |= (uint8_t)(1u << slot);
    }

    __device__ __forceinline__ void mc_on_non_rbp_store(uint16_t st_bvn, int32_t st_disp, uint8_t mw, bool is_xmm, uint16_t val_vn) {
        if (mc_valid_mask != 0u) {
            int64_t st_lo = (int64_t)st_disp;
            int64_t st_hi = st_lo + (int64_t)mw;
            uint8_t vm = mc_valid_mask;
            #pragma unroll
            for (uint32_t k = 0u; k < MEM_CACHE_CAP; k++) {
                if (!(vm & (1u << k))) continue;
                if (st_bvn != 0u && sm.mc[k].base_vn == st_bvn) {
                    int64_t e_lo = (int64_t)sm.mc[k].disp;
                    int64_t e_hi = e_lo + (int64_t)sm.mc[k].width;
                    if (e_hi <= st_lo || st_hi <= e_lo) continue; // provably disjoint fields of same base!
                    vm &= (uint8_t)~(1u << k);
                } else {
                    bool no_alias = allow_strict_alias &&
                        ((mw == 2u && (sm.mc[k].width == 4u || sm.mc[k].width == 8u)) ||
                         ((mw == 4u || mw == 8u) && sm.mc[k].width == 2u));
                    if (!no_alias) vm &= (uint8_t)~(1u << k);
                }
            }
            mc_valid_mask = vm;
        }
        if (st_bvn != 0u && val_vn != 0u && (mw == 8u || mw == 4u)) {
            mc_insert(st_bvn, st_disp, mw, 0u, is_xmm ? 1u : 0u, val_vn);
        }
    }

    __device__ __forceinline__ uint16_t mc_lookup(uint16_t ld_bvn, int32_t ld_disp, uint8_t mw, uint8_t load_op, bool is_xmm) const {
        uint8_t vm = mc_valid_mask;
        if (vm == 0u || ld_bvn == 0u) return 0u;
        uint8_t xmm_b = is_xmm ? 1u : 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < MEM_CACHE_CAP; k++) {
            if (!(vm & (1u << k))) continue;
            const MemCacheEnt& e = sm.mc[k];
            if (e.base_vn != ld_bvn || e.disp != ld_disp || e.width != mw || e.is_xmm != xmm_b) continue;
            if (e.load_op == load_op) return e.val_vn;
            if (e.load_op == 0u &&
                (load_op == IR_MOV_RM64 || load_op == IR_MOV_RM32 || load_op == IR_MOVSD_XM || load_op == IR_MOVSS_XM)) {
                return e.val_vn;
            }
        }
        return 0u;
    }

    __device__ __forceinline__ void clear_reg_defs() {
        rdef_m = 0u;
    }

    __device__ __forceinline__ void clobber_gp(uint8_t r) {
        if (r >= 16u) return;
        uint16_t nb = (uint16_t)~(1u << r);
        cval_m &= nb;
        z32_m  &= nb;
        s32_m  &= nb;
        copy_m &= nb;
        rdef_m &= nb;
        sm.reg_vn[r] = 0u;
        sm.cur_reg_gen[r]++;
    }

    __device__ __forceinline__ void clobber_xmm(uint8_t x) {
        if (x >= 16u) return;
        sm.xcopy_of[x] = -1;
        sm.xcopy_w[x]  = 0u;
        sm.reg_vn[16u + x] = 0u;
        sm.cur_reg_gen[16u + x]++;
    }

    __device__ __forceinline__ void bump_pend_epoch()     { pend_epoch++; }
    __device__ __forceinline__ void bump_esc_epoch()      { esc_epoch++; }
    __device__ __forceinline__ void bump_esc_pend_epoch() { esc_pend_epoch++; }

    __device__ __forceinline__ void reset_ebb() {
        ebb_epoch++;
        gvn_epoch++;
        if (gvn_epoch >= 1023u || gvn_epoch == 0u) {
            for (uint32_t k = 0u; k < GVN_HT_CAP; k++) wsc.gvn_ht[k].meta = 0u;
            gvn_epoch = 1u;
        }
        pend_epoch++;
        esc_epoch++;
        esc_pend_epoch++;
        mem_epoch  = 1u;
        next_vn    = 1u;
        stk_sp     = 0;
        fl_valid   = false;
        fl_cc_mask = 0u;
        add_cf_width = 0u;
        add_cf_sum_vn = 0u;
        add_cf_op1_vn = 0u;
        add_cf_op2_vn = 0u;
        cval_m = 0u;
        copy_m = 0u;
        z32_m  = 0u;
        s32_m  = 0u;
        clear_reg_defs();
        clear_mem_cache();
        npend      = 0u;
        uint64_t* p_xcp = reinterpret_cast<uint64_t*>(sm.xcopy_of);
        uint64_t* p_rvn = reinterpret_cast<uint64_t*>(sm.reg_vn);
        p_xcp[0] = ~0ULL; p_xcp[1] = ~0ULL;
        #pragma unroll
        for (int k = 0; k < 8; k++) p_rvn[k] = 0ULL;
    }

    __device__ __forceinline__ void ensure_slot_ebb(int s) {
        if (sm.bb_slot_epoch[s] != ebb_epoch) {
            sm.bb_slot_epoch[s]   = ebb_epoch;
            sm.bb_slot_cvalid[s]  = 0u;
            sm.slot_vn[s]         = 0u;
            sm.slot_vn_w[s]       = 0u;
            sm.slot_pend_st[s]    = -1;
            sm.slot_pend_epoch[s] = 0u;
        }
    }

    __device__ __forceinline__ void ensure_slot_esc(int s) {
        if (sm.bb_slot_epoch[s] != esc_epoch) {
            sm.bb_slot_epoch[s]   = esc_epoch;
            sm.bb_slot_cvalid[s]  = 0u;
            sm.slot_vn[s]         = 0u;
            sm.slot_vn_w[s]       = 0u;
            sm.slot_pend_st[s]    = -1;
            sm.slot_pend_epoch[s] = 0u;
        }
    }

    __device__ __forceinline__ uint16_t alloc_vn(uint8_t is_z32, uint8_t is_s32) {
        return alloc_vn_free(sm, wsc, next_vn, is_z32, is_s32);
    }

    __device__ __forceinline__ void bind_vn_to_reg(uint16_t v, uint8_t renc) {
        bind_vn_to_reg_free(sm, v, renc);
    }

    __device__ __forceinline__ int8_t get_live_vn_reg(uint16_t v) {
        return get_live_vn_reg_free(sm, v);
    }

    __device__ __forceinline__ int16_t get_live_vn_slot(uint16_t v) {
        return get_live_vn_slot_free(sm, v);
    }

    __device__ __forceinline__ uint16_t gvn_lookup_or_insert(
        uint8_t tag, uint8_t aux, uint16_t v1, uint16_t v2, uint64_t imm,
        uint8_t is_z32, uint8_t is_s32, bool& out_hit)
    {
        uint32_t pk = gvn_lookup_or_insert_free(sm, wsc, gvn_epoch, next_vn, tag, aux, v1, v2, imm, is_z32, is_s32);
        next_vn = (uint16_t)(pk >> 16);
        out_hit = ((pk & 0x8000u) != 0u);
        return (uint16_t)(pk & 0x7FFFu);
    }

    __device__ __forceinline__ uint16_t get_gp_vn(uint8_t r) {
        if (r >= 16u) return 0u;
        uint16_t cur = sm.reg_vn[r];
        uint8_t is_c = (uint8_t)((cval_m >> r) & 1u);
        if (!is_c && (cur != 0u || next_vn >= MAX_GVN_VNS)) return cur;
        uint8_t rfl = (uint8_t)(is_c | (((z32_m >> r) & 1u) << 1) | (((s32_m >> r) & 1u) << 2));
        uint32_t pk = get_gp_vn_slow_free(sm, wsc, gvn_epoch, next_vn, r, rfl);
        next_vn = (uint16_t)(pk >> 16);
        return (uint16_t)(pk & 0xFFFFu);
    }

    __device__ __forceinline__ uint16_t get_xmm_vn(uint8_t x) {
        if (x >= 16u) return 0u;
        uint16_t cur = sm.reg_vn[16u + x];
        if (cur == 0u && next_vn < MAX_GVN_VNS) {
            cur = alloc_vn(0u, 0u);
            bind_vn_to_reg(cur, (uint8_t)(16u + x));
        }
        return cur;
    }

    __device__ __forceinline__ void set_gp_const(uint8_t r, uint64_t v) {
        if (r >= 16u || r == RSP || r == RBP) return;
        clobber_gp(r);
        uint16_t b = (uint16_t)(1u << r);
        cval_m |= b;
        sm.c_val[r] = v;
        if ((v >> 32) == 0ULL) z32_m |= b;
        if ((int64_t)(int32_t)(uint32_t)v == (int64_t)v) s32_m |= b;
    }

    __device__ __forceinline__ void resolve_gp_src(uint8_t& r) {
        if (r >= 16u || ((copy_m >> r) & 1u) == 0u) return;
        int8_t s = sm.copy_of[r];
        if (s >= 0 && sm.copy_gen[r] == sm.cur_reg_gen[(uint8_t)s]) {
            if (s != RSP && s != RBP) { r = (uint8_t)s; ir_chg = 1u; }
        } else {
            copy_m &= (uint16_t)~(1u << r);
        }
    }

    __device__ __forceinline__ void resolve_xmm_src(uint8_t& x, uint8_t req_w) {
        if (x >= 16u) return;
        int8_t s = sm.xcopy_of[x];
        if (s >= 0) {
            if (sm.xcopy_gen[x] == sm.cur_reg_gen[16u + (uint8_t)s]) {
                if (sm.xcopy_w[x] >= req_w) { x = (uint8_t)s; ir_chg = 1u; }
            } else {
                sm.xcopy_of[x] = -1;
            }
        }
    }

    __device__ __forceinline__ bool try_gvn_replace(
        IrOp& o, uint32_t i, uint8_t dst, bool dst_xmm, bool is_32bit,
        uint16_t res_vn, bool hit, bool allow_slot_reload)
    {
        if (!hit || res_vn == 0u || res_vn >= MAX_GVN_VNS) return false;
        if (wsc.op_fl_live[i] != 0u) return false;
        if (get_live_vn_reg(res_vn) < 0 &&
            (!allow_slot_reload || sm.ht_ovf != 0u || get_live_vn_slot(res_vn) < 0)) {
            return false;
        }
        FwdColdRet r = try_gvn_replace_slow_free(sm, wsc, ebb_epoch, pack_m1(), pack_m2(), &o, i, dst, dst_xmm, is_32bit, res_vn, allow_slot_reload);
        if (r.pk != 0u) {
            unpack_m(r.m1, r.m2);
            if (!dst_xmm && dst < 16u) rdef_m &= (uint16_t)~(1u << dst);
            ir_chg = 1u;
            return true;
        }
        return false;
    }

    __device__ __forceinline__ void emit_zext32_self(IrOp& o, uint8_t r, uint8_t fl) {
        if (is_z32(r)) {
            o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
        } else {
            o = {IR_MOV_RR32, r, r, fl, 0u, 0ULL};
            uint16_t vn1 = get_gp_vn(r);
            bool h = false;
            uint16_t rv = gvn_lookup_or_insert(GVN_ZEXT32, 0u, vn1, 0u, 0ULL, 1u, 0u, h);
            clobber_gp(r);
            set_z32(r);
            bind_vn_to_reg(rv, r);
        }
        ir_chg = 1u;
    }
};

// Forward step handlers: hot paths inlined; cold/medium paths __noinline__ WITHOUT escaping &FwdCtx (0 STL/LDL, fits L1 I-cache!)
__device__ __forceinline__ bool fwd_handle_bin_rr(FwdCtx& ctx, IrOp* ops, uint32_t bs, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ FwdColdRet fwd_handle_bin_ri_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ uint32_t fwd_try_rotate_fusion_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    IrOp* ops, uint32_t i, uint16_t dk, uint8_t fl, bool is64, uint16_t v1_raw, uint16_t v2_raw);
__device__ __noinline__ FwdColdRet fwd_handle_shifts_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t bs, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ FwdColdRet fwd_handle_mul64_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i);
__device__ __noinline__ FwdColdRet fwd_handle_ext_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ FwdColdRet fwd_handle_unary_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ FwdColdRet fwd_handle_lea_sib_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead);
__device__ __noinline__ FwdColdRet fwd_handle_fp_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl);
__device__ __forceinline__ void fwd_handle_mem_store(FwdCtx& ctx, IrOp* ops, uint32_t i, uint8_t b, uint8_t mw, bool is_xmm, bool allow_non_rbp_mem_opt);
__device__ __forceinline__ void fwd_handle_mem_load(FwdCtx& ctx, IrOp& o, uint32_t i, uint8_t b, uint8_t mw, bool is_xmm, uint8_t fl, bool allow_non_rbp_mem_opt);

__device__ __noinline__ FwdColdRet fwd_handle_bin_ri_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    uint8_t op = o.op;
    bool is_rri = (op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32);
    bool is64   = (op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_AND_RI64 ||
                   op == IR_OR_RI64  || op == IR_XOR_RI64 || op == IR_IMUL_RRI64);
    if (is_rri) ctx.resolve_gp_src(o.r2);
    uint8_t src_r = is_rri ? o.r2 : o.r1;
    int32_t imm32 = (int32_t)(int64_t)o.imm;
    uint64_t imm64 = (uint64_t)(int64_t)imm32;

    if (ctx.is_cval(src_r)) {
        uint64_t a = sm.c_val[src_r], res = 0ULL;
        if (is64) {
            if      (op == IR_ADD_RI64) res = a + imm64;
            else if (op == IR_SUB_RI64) res = a - imm64;
            else if (op == IR_AND_RI64) res = a & imm64;
            else if (op == IR_OR_RI64)  res = a | imm64;
            else if (op == IR_XOR_RI64) res = a ^ imm64;
            else                        res = a * imm64;
        } else {
            uint32_t a32 = (uint32_t)a, m32 = (uint32_t)imm32, r32 = 0u;
            if      (op == IR_ADD_RI32) r32 = a32 + m32;
            else if (op == IR_SUB_RI32) r32 = a32 - m32;
            else if (op == IR_AND_RI32) r32 = a32 & m32;
            else if (op == IR_OR_RI32)  r32 = a32 | m32;
            else if (op == IR_XOR_RI32) r32 = a32 ^ m32;
            else                        r32 = a32 * m32;
            res = (uint64_t)r32;
        }
        ctx.fl_valid = false;
        if (fl_dead) {
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, res};
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return ret(2u | (ctx.ir_chg ? 1u : 0u));
    }

    if (fl_dead) {
        if ((op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_OR_RI64 || op == IR_XOR_RI64) && imm32 == 0) {
            o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
            return ret(3u);
        }
        if ((op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_OR_RI32 || op == IR_XOR_RI32) && imm32 == 0) {
            ctx.emit_zext32_self(o, o.r1, fl);
            return ret(3u);
        }
        if ((op == IR_AND_RI64 || op == IR_AND_RI32 || op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) && imm32 == 0) {
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, 0ULL};
            ctx.set_gp_const(o.r1, 0ULL);
            return ret(3u);
        }
        if (op == IR_AND_RI64 && imm32 == -1) {
            o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
            return ret(3u);
        }
        if (op == IR_AND_RI32 && imm32 == -1) {
            ctx.emit_zext32_self(o, o.r1, fl);
            return ret(3u);
        }
        if (is_rri && imm32 == 1) {
            if (o.r1 == o.r2 && (is64 || ctx.is_z32(o.r1))) {
                o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
            } else {
                o = {is64 ? IR_MOV_RR64 : IR_MOV_RR32, o.r1, o.r2, fl, 0u, 0ULL};
                uint16_t vn2 = ctx.get_gp_vn(o.r2);
                if (is64) {
                    bool sz = ctx.is_z32(o.r2), ss = ctx.is_s32(o.r2);
                    ctx.clobber_gp(o.r1); if (sz) ctx.set_z32(o.r1); if (ss) ctx.set_s32(o.r1);
                    ctx.bind_vn_to_reg(vn2, o.r1);
                } else {
                    bool h = false;
                    uint16_t rv = ctx.is_z32(o.r2) ? vn2 : ctx.gvn_lookup_or_insert(GVN_ZEXT32, 0u, vn2, 0u, 0ULL, 1u, 0u, h);
                    ctx.clobber_gp(o.r1); ctx.set_z32(o.r1); ctx.bind_vn_to_reg(rv, o.r1);
                }
            }
            return ret(3u);
        }
        if (is_rri && imm32 == -1 && o.r1 == o.r2) {
            uint16_t vn1 = ctx.get_gp_vn(o.r1);
            o = {is64 ? IR_NEG64 : IR_NEG32, o.r1, 0, fl, 0u, 0ULL};
            bool hit = false;
            uint16_t rv = ctx.gvn_lookup_or_insert(is64 ? GVN_NEG64 : GVN_NEG32, 0u, vn1, 0u, 0ULL, is64 ? 0u : 1u, 0u, hit);
            ctx.clobber_gp(o.r1); if (!is64) ctx.set_z32(o.r1); ctx.bind_vn_to_reg(rv, o.r1);
            return ret(3u);
        }
        if (is_rri && o.r1 == o.r2 && imm32 > 1 && is_pow2_u64((uint64_t)(uint32_t)imm32)) {
            uint8_t sh = ctz_u64((uint64_t)(uint32_t)imm32);
            if (sh < (is64 ? 64u : 32u)) {
                uint16_t vn1 = ctx.get_gp_vn(o.r1);
                o = {is64 ? IR_SHL_I64 : IR_SHL_I32, o.r1, sh, fl, 0u, 0ULL};
                bool hit = false;
                uint16_t rv = ctx.gvn_lookup_or_insert(is64 ? GVN_SHL_I64 : GVN_SHL_I32, sh, vn1, 0u, 0ULL, is64 ? 0u : 1u, 0u, hit);
                ctx.clobber_gp(o.r1); if (!is64) ctx.set_z32(o.r1); ctx.bind_vn_to_reg(rv, o.r1);
                return ret(3u);
            }
        }
        if (op == IR_IMUL_RRI64 && o.r2 != RSP && (imm32 == 3 || imm32 == 5 || imm32 == 9)) {
            uint8_t sc = (imm32 == 3) ? 1u : (imm32 == 5 ? 2u : 3u);
            uint16_t vn2 = ctx.get_gp_vn(o.r2);
            o = {IR_LEA_SIB, o.r1, o.r2, fl, ((uint32_t)sc << 8) | (uint32_t)o.r2, 0ULL};
            bool hit = false;
            uint16_t rv = ctx.gvn_lookup_or_insert(GVN_IMUL_IMM64, 0u, vn2, 0u, imm64, 0u, 0u, hit);
            ctx.clobber_gp(o.r1); ctx.bind_vn_to_reg(rv, o.r1);
            return ret(3u);
        }
    }

    uint16_t v1 = ctx.get_gp_vn(src_r);
    uint8_t tag = GVN_NONE;
    uint64_t g_imm = is64 ? imm64 : (uint64_t)(uint32_t)imm32;
    switch (op) {
        case IR_ADD_RI64:   tag = GVN_ADD_IMM64; break;
        case IR_SUB_RI64:   tag = GVN_ADD_IMM64; g_imm = (uint64_t)(-(int64_t)imm64); break;
        case IR_AND_RI64:   tag = GVN_AND_IMM64; break;
        case IR_OR_RI64:    tag = GVN_OR_IMM64;  break;
        case IR_XOR_RI64:   tag = GVN_XOR_IMM64; break;
        case IR_IMUL_RRI64: tag = GVN_IMUL_IMM64; break;
        case IR_ADD_RI32:   tag = GVN_ADD_IMM32; break;
        case IR_SUB_RI32:   tag = GVN_ADD_IMM32; g_imm = (uint64_t)(uint32_t)(-(int32_t)imm32); break;
        case IR_AND_RI32:   tag = GVN_AND_IMM32; break;
        case IR_OR_RI32:    tag = GVN_OR_IMM32;  break;
        case IR_XOR_RI32:   tag = GVN_XOR_IMM32; break;
        case IR_IMUL_RRI32: tag = GVN_IMUL_IMM32; break;
    }
    bool hit = false;
    uint8_t out_z32 = (!is64 || (op == IR_AND_RI64 && imm32 >= 0)) ? 1u : 0u;
    uint8_t out_s32 = ((op == IR_AND_RI32 || op == IR_AND_RI64) && imm32 >= 0) ? 1u : 0u;
    uint16_t rvn = v1 ? ctx.gvn_lookup_or_insert(tag, 0u, v1, 0u, g_imm, out_z32, out_s32, hit) : 0u;
    if (ctx.try_gvn_replace(o, i, o.r1, false, !is64, rvn, hit, is_rri)) {
        return ret(3u);
    }
    ctx.clobber_gp(o.r1);
    if (out_z32) ctx.set_z32(o.r1);
    if (out_s32) ctx.set_s32(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    return ret(2u | (ctx.ir_chg ? 1u : 0u));
}

__device__ __noinline__ uint32_t fwd_try_rotate_fusion_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    IrOp* ops, uint32_t i, uint16_t dk, uint8_t fl, bool is64, uint16_t v1_raw, uint16_t v2_raw)
{
    IrOp& o = ops[i];
    uint8_t op = o.op;
    uint8_t dst_r = o.r1;
    auto strip_z32 = [&](uint16_t v) -> uint16_t {
        if (!is64) {
            for (int s = 0; s < 2 && v > 0u && v < MAX_GVN_VNS; s++) {
                const CfgWorkerScratch::VnExpr ve = wsc.vn_expr[v];
                if (ve.tag == GVN_ZEXT32) v = ve.v1;
                else if (ve.tag == GVN_AND_IMM32 && (uint32_t)ve.imm == 0xFFFFFFFFu) v = ve.v1;
                else if (ve.tag == GVN_AND_IMM64 && ve.imm == 0xFFFFFFFFULL) v = ve.v1;
                else break;
            }
        }
        return v;
    };
    const CfgWorkerScratch::VnExpr ve1 = wsc.vn_expr[v1_raw];
    const CfgWorkerScratch::VnExpr ve2 = wsc.vn_expr[v2_raw];
    uint8_t t1 = ve1.tag, t2 = ve2.tag;
    uint8_t a1 = ve1.aux, a2 = ve2.aux;
    uint16_t b1 = strip_z32(ve1.v1);
    uint16_t b2 = strip_z32(ve2.v1);
    uint8_t new_rot_op = IR_NOP;
    uint8_t rot_sh = 0u;
    uint8_t rot_gvn_tag = GVN_NONE;
    uint16_t rot_v2 = 0u;

    if (b1 != 0u && b1 == b2) {
        if (!is64) {
            bool is_1_shl = (t1 == GVN_SHL_I32 || t1 == GVN_SHL_I64);
            bool is_1_shr = (t1 == GVN_SHR_I32) || (t1 == GVN_SHR_I64 && ve1.v1 < MAX_GVN_VNS && sm.vn[ve1.v1].zext32());
            bool is_2_shl = (t2 == GVN_SHL_I32 || t2 == GVN_SHL_I64);
            bool is_2_shr = (t2 == GVN_SHR_I32) || (t2 == GVN_SHR_I64 && ve2.v1 < MAX_GVN_VNS && sm.vn[ve2.v1].zext32());
            if (is_1_shl && is_2_shr && a1 >= 1u && a1 <= 31u && a2 >= 1u && a2 <= 31u && (uint32_t)a1 + (uint32_t)a2 == 32u) {
                new_rot_op = IR_ROR_I32; rot_sh = a2; rot_gvn_tag = GVN_ROR_I32;
            } else if (is_1_shr && is_2_shl && a1 >= 1u && a1 <= 31u && a2 >= 1u && a2 <= 31u && (uint32_t)a1 + (uint32_t)a2 == 32u) {
                new_rot_op = IR_ROR_I32; rot_sh = a1; rot_gvn_tag = GVN_ROR_I32;
            } else if (op == IR_OR_RR32 &&
                       ((t1 == GVN_SHL_CL32 && t2 == GVN_SHR_CL32) || (t1 == GVN_SHR_CL32 && t2 == GVN_SHL_CL32))) {
                uint16_t c1 = ve1.v2, c2 = ve2.v2;
                auto is_comp32 = [&](uint16_t x, uint16_t y) -> bool {
                    if (y == 0u || y >= MAX_GVN_VNS) return false;
                    CfgWorkerScratch::VnExpr ey = wsc.vn_expr[y];
                    if (ey.tag == GVN_AND_IMM32 && (uint32_t)ey.imm == 31u) { y = ey.v1; if (y == 0u || y >= MAX_GVN_VNS) return false; ey = wsc.vn_expr[y]; }
                    if (x < MAX_GVN_VNS) {
                        const CfgWorkerScratch::VnExpr ex = wsc.vn_expr[x];
                        if (ex.tag == GVN_AND_IMM32 && (uint32_t)ex.imm == 31u) x = ex.v1;
                    }
                    if ((ey.tag == GVN_NEG32 || ey.tag == GVN_NEG64) && strip_z32(ey.v1) == strip_z32(x)) return true;
                    if ((ey.tag == GVN_SUB32 || ey.tag == GVN_SUB64) && ey.v1 < MAX_GVN_VNS) {
                        const CfgWorkerScratch::VnExpr ev1 = wsc.vn_expr[ey.v1];
                        if (ev1.tag == GVN_CONST && (ev1.imm == 32ULL || ev1.imm == 0ULL) &&
                            strip_z32(ey.v2) == strip_z32(x)) return true;
                    }
                    return false;
                };
                if (is_comp32(c1, c2) || is_comp32(c2, c1)) {
                    new_rot_op = (t1 == GVN_SHL_CL32) ? IR_ROL_CL32 : IR_ROR_CL32;
                    rot_gvn_tag = (t1 == GVN_SHL_CL32) ? GVN_ROL_CL32 : GVN_ROR_CL32;
                    rot_v2 = c1;
                }
            }
        } else {
            if (t1 == GVN_SHL_I64 && t2 == GVN_SHR_I64 && a1 >= 1u && a1 <= 63u && a2 >= 1u && a2 <= 63u && (uint32_t)a1 + (uint32_t)a2 == 64u) {
                new_rot_op = IR_ROR_I64; rot_sh = a2; rot_gvn_tag = GVN_ROR_I64;
            } else if (t1 == GVN_SHR_I64 && t2 == GVN_SHL_I64 && a1 >= 1u && a1 <= 63u && a2 >= 1u && a2 <= 63u && (uint32_t)a1 + (uint32_t)a2 == 64u) {
                new_rot_op = IR_ROR_I64; rot_sh = a1; rot_gvn_tag = GVN_ROR_I64;
            } else if (op == IR_OR_RR64 &&
                       ((t1 == GVN_SHL_CL64 && t2 == GVN_SHR_CL64) || (t1 == GVN_SHR_CL64 && t2 == GVN_SHL_CL64))) {
                uint16_t c1 = ve1.v2, c2 = ve2.v2;
                auto is_comp64 = [&](uint16_t x, uint16_t y) -> bool {
                    if (y == 0u || y >= MAX_GVN_VNS) return false;
                    CfgWorkerScratch::VnExpr ey = wsc.vn_expr[y];
                    if ((ey.tag == GVN_AND_IMM64 || ey.tag == GVN_AND_IMM32) && (ey.imm & 63ULL) == 63ULL) { y = ey.v1; if (y == 0u || y >= MAX_GVN_VNS) return false; ey = wsc.vn_expr[y]; }
                    if (x < MAX_GVN_VNS) {
                        const CfgWorkerScratch::VnExpr ex = wsc.vn_expr[x];
                        if ((ex.tag == GVN_AND_IMM64 || ex.tag == GVN_AND_IMM32) && (ex.imm & 63ULL) == 63ULL) x = ex.v1;
                    }
                    if ((ey.tag == GVN_NEG64 || ey.tag == GVN_NEG32) && ey.v1 == x) return true;
                    if ((ey.tag == GVN_SUB64 || ey.tag == GVN_SUB32) && ey.v1 < MAX_GVN_VNS) {
                        const CfgWorkerScratch::VnExpr ev1 = wsc.vn_expr[ey.v1];
                        if (ev1.tag == GVN_CONST && (ev1.imm == 64ULL || ev1.imm == 0ULL) &&
                            ey.v2 == x) return true;
                    }
                    return false;
                };
                if (is_comp64(c1, c2) || is_comp64(c2, c1)) {
                    new_rot_op = (t1 == GVN_SHL_CL64) ? IR_ROL_CL64 : IR_ROR_CL64;
                    rot_gvn_tag = (t1 == GVN_SHL_CL64) ? GVN_ROL_CL64 : GVN_ROR_CL64;
                    rot_v2 = c1;
                }
            }
        }
    }

    if (new_rot_op != IR_NOP) {
        const IrOp& kd = ops[dk];
        bool dk_ok = (kd.r1 == dst_r && (kd.flags & 0x30u) == 0u);
        if (dk_ok) {
            uint16_t rbit = (uint16_t)(1u << dst_r);
            for (uint32_t j = (uint32_t)dk + 1u; j < i; j++) {
                if (ops[j].op == IR_NOP) continue;
                if ((ops[j].flags & 1u) != 0u || ((wsc.op_gu[j] | wsc.op_gd[j]) & rbit) != 0u ||
                    (wsc.op_fl[j] & 2u) != 0u) {
                    dk_ok = false; break;
                }
            }
        }
        if (dk_ok) {
            ops[dk] = {new_rot_op, dst_r, rot_sh, (uint8_t)(kd.flags & 1u), 0u, 0ULL};
            o       = {IR_NOP, 0, 0, fl, 0u, 0ULL};
            uint32_t pk = gvn_lookup_or_insert_free(sm, wsc, (uint16_t)(epochs_pk >> 16), next_vn, rot_gvn_tag, rot_sh, b1, rot_v2, 0ULL, is64 ? 0u : 1u, 0u);
            next_vn = (uint16_t)(pk >> 16);
            uint16_t rvn_rot = (uint16_t)(pk & 0x7FFFu);
            sm.reg_vn[dst_r] = 0u; sm.cur_reg_gen[dst_r]++;
            bind_vn_to_reg_free(sm, rvn_rot, dst_r);
            return ((uint32_t)next_vn << 16) | 1u;
        }
    }
    return ((uint32_t)next_vn << 16);
}

__device__ __forceinline__ bool fwd_handle_bin_rr(FwdCtx& ctx, IrOp* ops, uint32_t bs, uint32_t i, uint8_t fl, bool fl_dead) {
    CfgWarpSmem& sm = ctx.sm;
    CfgWorkerScratch& wsc = ctx.wsc;
    IrOp& o = ops[i];
    uint8_t op = o.op;
    if (o.r1 != o.r2) ctx.resolve_gp_src(o.r2);
    bool is64 = (op == IR_ADD_RR64 || op == IR_SUB_RR64 || op == IR_AND_RR64 ||
                 op == IR_OR_RR64  || op == IR_XOR_RR64 || op == IR_IMUL_RR64);
    bool comm = (op != IR_SUB_RR64 && op != IR_SUB_RR32);

    if ((op == IR_XOR_RR64 || op == IR_XOR_RR32 || op == IR_SUB_RR64 || op == IR_SUB_RR32) &&
        (o.r1 == o.r2 || (sm.reg_vn[o.r1] != 0u && sm.reg_vn[o.r1] == sm.reg_vn[o.r2])))
    {
        ctx.fl_valid = true;
        if (op == IR_XOR_RR64 || op == IR_XOR_RR32) {
            ctx.fl_cc_mask = eval_cmp_test_cc(is64 ? IR_TEST_RR64 : IR_TEST_RR32, 0ULL, 0ULL);
        } else {
            ctx.fl_cc_mask = eval_cmp_test_cc(is64 ? IR_CMP_RR64 : IR_CMP_RR32, 0ULL, 0ULL);
            if (fl_dead) {
                o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, 0ULL};
                ctx.ir_chg = 1u;
            }
        }
        ctx.set_gp_const(o.r1, 0ULL);
        return false;
    }

    if (ctx.is_cval(o.r1) && ctx.is_cval(o.r2)) {
        uint64_t a = sm.c_val[o.r1], b2 = sm.c_val[o.r2], res = 0ULL;
        if (is64) {
            if      (op == IR_ADD_RR64) res = a + b2;
            else if (op == IR_SUB_RR64) res = a - b2;
            else if (op == IR_AND_RR64) res = a & b2;
            else if (op == IR_OR_RR64)  res = a | b2;
            else if (op == IR_XOR_RR64) res = a ^ b2;
            else                        res = a * b2;
        } else {
            uint32_t a32 = (uint32_t)a, b32 = (uint32_t)b2, r32 = 0u;
            if      (op == IR_ADD_RR32) r32 = a32 + b32;
            else if (op == IR_SUB_RR32) r32 = a32 - b32;
            else if (op == IR_AND_RR32) r32 = a32 & b32;
            else if (op == IR_OR_RR32)  r32 = a32 | b32;
            else if (op == IR_XOR_RR32) r32 = a32 ^ b32;
            else                        r32 = a32 * b32;
            res = (uint64_t)r32;
        }
        ctx.fl_valid = false;
        if (fl_dead) {
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, res};
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return false;
    }

    if ((op == IR_AND_RR64 || op == IR_OR_RR64 || op == IR_AND_RR32 || op == IR_OR_RR32) &&
        fl_dead && (o.r1 == o.r2 || (sm.reg_vn[o.r1] != 0u && sm.reg_vn[o.r1] == sm.reg_vn[o.r2])))
    {
        ctx.fl_valid = false;
        if (is64) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; }
        else      { ctx.emit_zext32_self(o, o.r1, fl); }
        return false;
    }

    if (ctx.is_cval(o.r2)) {
        uint64_t c = is64 ? sm.c_val[o.r2] : (uint64_t)(uint32_t)sm.c_val[o.r2];
        if (!is64 || fits_i32(c)) {
            uint64_t imm = (uint64_t)(int64_t)(int32_t)c;
            uint8_t new_op = 0u;
            if      (op == IR_ADD_RR64)  new_op = IR_ADD_RI64;
            else if (op == IR_SUB_RR64)  new_op = IR_SUB_RI64;
            else if (op == IR_AND_RR64)  new_op = IR_AND_RI64;
            else if (op == IR_OR_RR64)   new_op = IR_OR_RI64;
            else if (op == IR_XOR_RR64)  new_op = IR_XOR_RI64;
            else if (op == IR_IMUL_RR64) new_op = IR_IMUL_RRI64;
            else if (op == IR_ADD_RR32)  new_op = IR_ADD_RI32;
            else if (op == IR_SUB_RR32)  new_op = IR_SUB_RI32;
            else if (op == IR_AND_RR32)  new_op = IR_AND_RI32;
            else if (op == IR_OR_RR32)   new_op = IR_OR_RI32;
            else if (op == IR_XOR_RR32)  new_op = IR_XOR_RI32;
            else if (op == IR_IMUL_RR32) new_op = IR_IMUL_RRI32;
            if (new_op == IR_IMUL_RRI64 || new_op == IR_IMUL_RRI32) {
                o = {new_op, o.r1, o.r1, fl, 0u, imm};
            } else {
                o = {new_op, o.r1, 0, fl, 0u, imm};
            }
            ctx.ir_chg = 1u;
            return true;
        }
        if (fl_dead && (op == IR_IMUL_RR64) && is_pow2_u64(c)) {
            uint8_t sh = ctz_u64(c);
            if (sh > 0u && sh < 64u) {
                uint16_t vn1 = ctx.get_gp_vn(o.r1);
                o = {IR_SHL_I64, o.r1, sh, fl, 0u, 0ULL};
                ctx.fl_valid = false;
                bool hit = false;
                uint16_t rvn = ctx.gvn_lookup_or_insert(GVN_SHL_I64, sh, vn1, 0u, 0ULL, 0u, 0u, hit);
                ctx.clobber_gp(o.r1); ctx.bind_vn_to_reg(rvn, o.r1); ctx.ir_chg = 1u;
                return false;
            }
        }
    } else if (ctx.is_cval(o.r1) && comm && fl_dead) {
        uint64_t c = is64 ? sm.c_val[o.r1] : (uint64_t)(uint32_t)sm.c_val[o.r1];
        if ((op == IR_ADD_RR64 || op == IR_OR_RR64 || op == IR_XOR_RR64) && c == 0ULL) {
            o = {IR_MOV_RR64, o.r1, o.r2, fl, 0u, 0ULL};
            uint16_t vn2 = ctx.get_gp_vn(o.r2);
            bool sz = ctx.is_z32(o.r2), ss = ctx.is_s32(o.r2);
            ctx.fl_valid = false;
            ctx.clobber_gp(o.r1); if (sz) ctx.set_z32(o.r1); if (ss) ctx.set_s32(o.r1);
            if (o.r2 != RSP && o.r2 != RBP && o.r2 != o.r1) ctx.set_copy(o.r1, o.r2);
            ctx.bind_vn_to_reg(vn2, o.r1); ctx.ir_chg = 1u; return false;
        }
        if ((op == IR_ADD_RR32 || op == IR_OR_RR32 || op == IR_XOR_RR32) && c == 0ULL) {
            o = {IR_MOV_RR32, o.r1, o.r2, fl, 0u, 0ULL};
            uint16_t vn2 = ctx.get_gp_vn(o.r2); bool h = false;
            uint16_t rv = ctx.is_z32(o.r2) ? vn2 : ctx.gvn_lookup_or_insert(GVN_ZEXT32, 0u, vn2, 0u, 0ULL, 1u, 0u, h);
            ctx.fl_valid = false;
            ctx.clobber_gp(o.r1); ctx.set_z32(o.r1); ctx.bind_vn_to_reg(rv, o.r1); ctx.ir_chg = 1u; return false;
        }
        if (op == IR_ADD_RR64 && fits_i32(c) && o.r2 != RSP) {
            uint16_t vn2 = ctx.get_gp_vn(o.r2);
            uint64_t imm = (uint64_t)(int64_t)(int32_t)c;
            o = {IR_LEA, o.r1, o.r2, fl, 0u, imm};
            ctx.fl_valid = false;
            bool hit = false;
            uint16_t rvn = ctx.gvn_lookup_or_insert(GVN_ADD_IMM64, 0u, vn2, 0u, imm, 0u, 0u, hit);
            ctx.clobber_gp(o.r1); ctx.bind_vn_to_reg(rvn, o.r1); ctx.ir_chg = 1u; return false;
        }
        if ((op == IR_AND_RR64 || op == IR_IMUL_RR64 || op == IR_AND_RR32 || op == IR_IMUL_RR32) && c == 0ULL) {
            ctx.fl_valid = false;
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, 0ULL};
            ctx.set_gp_const(o.r1, 0ULL); ctx.ir_chg = 1u; return false;
        }
        if ((op == IR_IMUL_RR64 || op == IR_IMUL_RR32) && (!is64 || fits_i32(c))) {
            uint64_t imm = (uint64_t)(int64_t)(int32_t)c;
            o = {is64 ? IR_IMUL_RRI64 : IR_IMUL_RRI32, o.r1, o.r2, fl, 0u, imm};
            ctx.ir_chg = 1u;
            return true;
        }
    }

    uint16_t v1_raw = ctx.get_gp_vn(o.r1);
    uint16_t v2_raw = ctx.get_gp_vn(o.r2);

    // GVN Bitwise Rotate Idiom Fusion (fast guard inline via `rdef_m` bitmask; fusion helper outlined!)
    if (fl_dead && (ctx.rdef_m & (uint16_t)(1u << o.r1)) != 0u &&
        v1_raw > 0u && v1_raw < MAX_GVN_VNS && v2_raw > 0u && v2_raw < MAX_GVN_VNS &&
        (op == IR_OR_RR32 || op == IR_XOR_RR32 || op == IR_ADD_RR32 ||
         op == IR_OR_RR64 || op == IR_XOR_RR64 || op == IR_ADD_RR64) &&
        o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
        uint16_t dk = sm.reg_def_idx[o.r1];
        if (dk >= bs && dk < i) {
            uint8_t t1 = wsc.vn_expr[v1_raw].tag, t2 = wsc.vn_expr[v2_raw].tag;
            if (t1 >= GVN_SHL_I64 && t1 <= GVN_ROR_CL32 && t2 >= GVN_SHL_I64 && t2 <= GVN_ROR_CL32) {
                uint32_t epk = ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch;
                uint32_t pk = fwd_try_rotate_fusion_noinline(sm, wsc, epk, ctx.next_vn, ops, i, dk, fl, is64, v1_raw, v2_raw);
                ctx.next_vn = (uint16_t)(pk >> 16);
                if (pk & 1u) {
                    ctx.fl_valid = false;
                    ctx.add_cf_width = 0u;
                    uint16_t nb = (uint16_t)~(1u << o.r1);
                    ctx.cval_m &= nb; ctx.z32_m &= nb; ctx.s32_m &= nb; ctx.copy_m &= nb; ctx.rdef_m &= nb;
                    if (!is64) ctx.set_z32(o.r1);
                    ctx.ir_chg = 1u;
                    return false;
                }
            }
        }
    }

    uint16_t v1 = v1_raw;
    uint16_t v2 = v2_raw;
    if (comm && v1 > v2) { uint16_t t = v1; v1 = v2; v2 = t; }
    uint8_t tag = GVN_NONE;
    switch (op) {
        case IR_ADD_RR64:  tag = GVN_ADD64;  break;
        case IR_SUB_RR64:  tag = GVN_SUB64;  break;
        case IR_AND_RR64:  tag = GVN_AND64;  break;
        case IR_OR_RR64:   tag = GVN_OR64;   break;
        case IR_XOR_RR64:  tag = GVN_XOR64;  break;
        case IR_IMUL_RR64: tag = GVN_IMUL64; break;
        case IR_ADD_RR32:  tag = GVN_ADD32;  break;
        case IR_SUB_RR32:  tag = GVN_SUB32;  break;
        case IR_AND_RR32:  tag = GVN_AND32;  break;
        case IR_OR_RR32:   tag = GVN_OR32;   break;
        case IR_XOR_RR32:  tag = GVN_XOR32;  break;
        case IR_IMUL_RR32: tag = GVN_IMUL32; break;
    }
    bool hit = false;
    uint16_t rvn = (v1 && v2) ? ctx.gvn_lookup_or_insert(tag, 0u, v1, v2, 0ULL, is64 ? 0u : 1u, 0u, hit) : 0u;
    ctx.fl_valid = false;
    ctx.add_cf_width = 0u;
    if (ctx.try_gvn_replace(o, i, o.r1, false, !is64, rvn, hit, true)) return false;
    ctx.clobber_gp(o.r1);
    if (!is64) ctx.set_z32(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    if ((op == IR_ADD_RR64 || op == IR_ADD_RR32) && rvn != 0u && v1_raw != 0u && v2_raw != 0u) {
        ctx.add_cf_width  = is64 ? 8u : 4u;
        ctx.add_cf_sum_vn = rvn;
        ctx.add_cf_op1_vn = v1_raw;
        ctx.add_cf_op2_vn = v2_raw;
    }
    return false;
}

__device__ __noinline__ FwdColdRet fwd_handle_shifts_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t bs, uint32_t i, uint8_t fl, bool fl_dead)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    uint8_t op = o.op;

    if (op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SAR_CL64 ||
        op == IR_SHL_CL32 || op == IR_SHR_CL32 || op == IR_SAR_CL32 ||
        op == IR_ROL_CL64 || op == IR_ROR_CL64 || op == IR_ROL_CL32 || op == IR_ROR_CL32)
    {
        bool is64 = (op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SAR_CL64 ||
                     op == IR_ROL_CL64 || op == IR_ROR_CL64);
        if (ctx.is_cval(RCX) && fl_dead) {
            uint8_t sh = (uint8_t)(sm.c_val[RCX] & (is64 ? 63ULL : 31ULL));
            uint8_t iop = IR_NOP;
            switch (op) {
                case IR_SHL_CL64: iop = IR_SHL_I64; break;
                case IR_SHR_CL64: iop = IR_SHR_I64; break;
                case IR_SAR_CL64: iop = IR_SAR_I64; break;
                case IR_ROL_CL64: iop = IR_ROL_I64; break;
                case IR_ROR_CL64: iop = IR_ROR_I64; break;
                case IR_SHL_CL32: iop = IR_SHL_I32; break;
                case IR_SHR_CL32: iop = IR_SHR_I32; break;
                case IR_SAR_CL32: iop = IR_SAR_I32; break;
                case IR_ROL_CL32: iop = IR_ROL_I32; break;
                case IR_ROR_CL32: iop = IR_ROR_I32; break;
            }
            o = {iop, o.r1, sh, fl, 0u, 0ULL};
            ctx.ir_chg = 1u;
            op = iop;
        } else {
            uint16_t v1 = ctx.get_gp_vn(o.r1);
            uint16_t v2 = ctx.get_gp_vn(RCX);
            uint8_t tag = GVN_NONE;
            switch (op) {
                case IR_SHL_CL64: tag = GVN_SHL_CL64; break;
                case IR_SHR_CL64: tag = GVN_SHR_CL64; break;
                case IR_SAR_CL64: tag = GVN_SAR_CL64; break;
                case IR_ROL_CL64: tag = GVN_ROL_CL64; break;
                case IR_ROR_CL64: tag = GVN_ROR_CL64; break;
                case IR_SHL_CL32: tag = GVN_SHL_CL32; break;
                case IR_SHR_CL32: tag = GVN_SHR_CL32; break;
                case IR_SAR_CL32: tag = GVN_SAR_CL32; break;
                case IR_ROL_CL32: tag = GVN_ROL_CL32; break;
                case IR_ROR_CL32: tag = GVN_ROR_CL32; break;
            }
            bool hit = false;
            uint16_t rvn = (v1 && v2) ? ctx.gvn_lookup_or_insert(tag, 0u, v1, v2, 0ULL, is64 ? 0u : 1u, 0u, hit) : 0u;
            if (ctx.try_gvn_replace(o, i, o.r1, false, !is64, rvn, hit, true)) {
                return ret(3u);
            }
            ctx.clobber_gp(o.r1);
            if (!is64) ctx.set_z32(o.r1);
            ctx.bind_vn_to_reg(rvn, o.r1);
            uint32_t rdef_bit = 0u;
            if (o.r1 < 16u && (op == IR_SHL_CL64 || op == IR_SHR_CL64 || op == IR_SHL_CL32 || op == IR_SHR_CL32)) {
                sm.reg_def_idx[o.r1] = (uint16_t)i;
                rdef_bit = 4u;
            }
            return ret(rdef_bit | 2u | (ctx.ir_chg ? 1u : 0u));
        }
    }

    bool is64 = (op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SAR_I64 ||
                 op == IR_ROL_I64 || op == IR_ROR_I64);
    uint8_t sh = (uint8_t)(o.r2 & (is64 ? 63u : 31u));
    if (ctx.is_cval(o.r1)) {
        uint64_t a = sm.c_val[o.r1], res = 0ULL;
        if (is64) {
            if      (op == IR_SHL_I64) res = a << sh;
            else if (op == IR_SHR_I64) res = a >> sh;
            else if (op == IR_SAR_I64) res = (uint64_t)((int64_t)a >> sh);
            else if (op == IR_ROL_I64) res = sh ? ((a << sh) | (a >> (64u - sh))) : a;
            else                       res = sh ? ((a >> sh) | (a << (64u - sh))) : a;
        } else {
            uint32_t a32 = (uint32_t)a, r32 = 0u;
            if      (op == IR_SHL_I32) r32 = a32 << sh;
            else if (op == IR_SHR_I32) r32 = a32 >> sh;
            else if (op == IR_SAR_I32) r32 = (uint32_t)((int32_t)a32 >> sh);
            else if (op == IR_ROL_I32) r32 = sh ? ((a32 << sh) | (a32 >> (32u - sh))) : a32;
            else                       r32 = sh ? ((a32 >> sh) | (a32 << (32u - sh))) : a32;
            res = (uint64_t)r32;
        }
        if (fl_dead) {
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, res};
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return ret(2u | (ctx.ir_chg ? 1u : 0u));
    }
    if (sh == 0u && fl_dead) {
        if (is64) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; }
        else      { ctx.emit_zext32_self(o, o.r1, fl); }
        return ret(3u);
    }
    uint16_t v1 = ctx.get_gp_vn(o.r1);
    if (op == IR_SHR_I64 && sh == 63u && fl_dead && i > bs && (o.flags & 1u) == 0u) {
        int32_t pk = (int32_t)i - 1;
        while (pk >= (int32_t)bs && ops[pk].op == IR_NOP && (ops[pk].flags & 1u) == 0u) pk--;
        if (pk >= (int32_t)bs && ops[pk].op == IR_SAR_I64 && ops[pk].r1 == o.r1 &&
            ops[pk].r2 >= 1u && ops[pk].r2 <= 63u && wsc.op_fl_live[pk] == 0u &&
            (ops[pk].flags & 0x30u) == 0u) {
            ops[pk] = {IR_NOP, 0, 0, (uint8_t)(ops[pk].flags & 1u), 0u, 0ULL};
            ctx.ir_chg = 1u;
        }
    }
    uint16_t gvn_v1 = v1;
    if (op == IR_SHR_I64 && sh == 63u && gvn_v1 > 0u && gvn_v1 < MAX_GVN_VNS) {
        for (int step = 0; step < 3 && gvn_v1 > 0u && gvn_v1 < MAX_GVN_VNS; step++) {
            const CfgWorkerScratch::VnExpr ve = wsc.vn_expr[gvn_v1];
            uint8_t vt = ve.tag;
            if (vt == GVN_SAR_I64 && ve.v1 > 0u) {
                gvn_v1 = ve.v1;
            } else if (vt == GVN_IMUL_IMM64 && ve.v1 > 0u && ve.v1 < MAX_GVN_VNS &&
                       sm.vn[ve.v1].sext32() != 0u &&
                       (int64_t)ve.imm > 0LL && ve.imm <= 0x7FFFFFFFULL) {
                gvn_v1 = ve.v1;
            } else if (vt == GVN_IMUL64 && ve.v1 > 0u && ve.v2 > 0u &&
                       ve.v1 < MAX_GVN_VNS && ve.v2 < MAX_GVN_VNS) {
                uint16_t a1 = ve.v1, a2 = ve.v2;
                const CfgWorkerScratch::VnExpr e1 = wsc.vn_expr[a1], e2 = wsc.vn_expr[a2];
                if (e1.tag == GVN_CONST && e1.imm >= 1ULL && e1.imm <= 0xFFFFFFFFULL && sm.vn[a2].sext32()) {
                    gvn_v1 = a2;
                } else if (e2.tag == GVN_CONST && e2.imm >= 1ULL && e2.imm <= 0xFFFFFFFFULL && sm.vn[a1].sext32()) {
                    gvn_v1 = a1;
                } else break;
            } else if (vt == GVN_IMUL64_HI && ve.v1 > 0u && ve.v2 > 0u &&
                       ve.v1 < MAX_GVN_VNS && ve.v2 < MAX_GVN_VNS) {
                uint16_t a1 = ve.v1, a2 = ve.v2;
                const CfgWorkerScratch::VnExpr e1 = wsc.vn_expr[a1], e2 = wsc.vn_expr[a2];
                if (e1.tag == GVN_CONST && e1.imm >= 1ULL && e1.imm <= 0x7FFFFFFFFFFFFFFFULL) {
                    gvn_v1 = a2;
                } else if (e2.tag == GVN_CONST && e2.imm >= 1ULL && e2.imm <= 0x7FFFFFFFFFFFFFFFULL) {
                    gvn_v1 = a1;
                } else break;
            } else if (vt == GVN_ADD64 && ve.v1 > 0u && ve.v2 > 0u &&
                       ve.v1 < MAX_GVN_VNS && ve.v2 < MAX_GVN_VNS) {
                uint16_t a1 = ve.v1, a2 = ve.v2;
                auto match_hi_neg = [&](uint16_t hi_v, uint16_t x_v) -> bool {
                    const CfgWorkerScratch::VnExpr eh = wsc.vn_expr[hi_v];
                    if (eh.tag != GVN_IMUL64_HI) return false;
                    uint16_t m1 = eh.v1, m2 = eh.v2;
                    if (m1 == x_v && m2 < MAX_GVN_VNS && wsc.vn_expr[m2].tag == GVN_CONST && wsc.vn_expr[m2].imm >= 0x8000000000000000ULL) return true;
                    if (m2 == x_v && m1 < MAX_GVN_VNS && wsc.vn_expr[m1].tag == GVN_CONST && wsc.vn_expr[m1].imm >= 0x8000000000000000ULL) return true;
                    return false;
                };
                if (match_hi_neg(a1, a2)) gvn_v1 = a2;
                else if (match_hi_neg(a2, a1)) gvn_v1 = a1;
                else break;
            } else {
                break;
            }
        }
    }
    uint8_t tag = GVN_NONE;
    switch (op) {
        case IR_SHL_I64: tag = GVN_SHL_I64; break;
        case IR_SHR_I64: tag = GVN_SHR_I64; break;
        case IR_SAR_I64: tag = GVN_SAR_I64; break;
        case IR_ROL_I64: tag = GVN_ROL_I64; break;
        case IR_ROR_I64: tag = GVN_ROR_I64; break;
        case IR_SHL_I32: tag = GVN_SHL_I32; break;
        case IR_SHR_I32: tag = GVN_SHR_I32; break;
        case IR_SAR_I32: tag = GVN_SAR_I32; break;
        case IR_ROL_I32: tag = GVN_ROL_I32; break;
        case IR_ROR_I32: tag = GVN_ROR_I32; break;
    }
    uint8_t out_z32 = (!is64 || (op == IR_SHR_I64 && sh >= 32u)) ? 1u : 0u;
    uint8_t out_s32 = ((op == IR_SHR_I32 && sh >= 1u) ||
                       (op == IR_SHR_I64 && sh >= 33u) ||
                       (op == IR_SAR_I64 && sh >= 32u)) ? 1u : 0u;
    bool hit = false;
    uint16_t rvn = gvn_v1 ? ctx.gvn_lookup_or_insert(tag, sh, gvn_v1, 0u, 0ULL, out_z32, out_s32, hit) : 0u;
    if (ctx.try_gvn_replace(o, i, o.r1, false, !is64, rvn, hit, true)) {
        return ret(3u);
    }
    ctx.clobber_gp(o.r1);
    if (out_z32) ctx.set_z32(o.r1);
    if (out_s32) ctx.set_s32(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    uint32_t rdef_bit = 0u;
    if (o.r1 < 16u && (op == IR_SHL_I64 || op == IR_SHR_I64 || op == IR_SHL_I32 || op == IR_SHR_I32)) {
        sm.reg_def_idx[o.r1] = (uint16_t)i;
        rdef_bit = 4u;
    }
    return ret(rdef_bit | 2u | (ctx.ir_chg ? 1u : 0u));
}

__device__ __noinline__ FwdColdRet fwd_handle_mul64_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    ctx.resolve_gp_src(o.r1);
    bool is_signed = (o.op == IR_IMUL64);
    if (ctx.is_cval(RAX) && ctx.is_cval(o.r1)) {
        uint64_t a = sm.c_val[RAX], b2 = sm.c_val[o.r1];
        uint64_t lo = a * b2;
        uint64_t hi = is_signed ? (uint64_t)__mul64hi((long long)a, (long long)b2)
                                : __umul64hi(a, b2);
        ctx.set_gp_const(RAX, lo);
        ctx.set_gp_const(RDX, hi);
        return ret(2u | (ctx.ir_chg ? 1u : 0u));
    }
    uint16_t v1 = ctx.get_gp_vn(RAX);
    uint16_t v2 = ctx.get_gp_vn(o.r1);
    if (v1 > v2) { uint16_t t = v1; v1 = v2; v2 = t; }
    bool hit_lo = false, hit_hi = false;
    uint16_t vn_lo = (v1 && v2) ? ctx.gvn_lookup_or_insert(is_signed ? GVN_IMUL64_LO : GVN_MUL64_LO, 0u, v1, v2, 0ULL, 0u, 0u, hit_lo) : 0u;
    uint16_t vn_hi = (v1 && v2) ? ctx.gvn_lookup_or_insert(is_signed ? GVN_IMUL64_HI : GVN_MUL64_HI, 0u, v1, v2, 0ULL, 0u, 0u, hit_hi) : 0u;
    ctx.clobber_gp(RAX);
    ctx.clobber_gp(RDX);
    ctx.bind_vn_to_reg(vn_lo, RAX);
    ctx.bind_vn_to_reg(vn_hi, RDX);
    return ret(2u | (ctx.ir_chg ? 1u : 0u));
}

__device__ __noinline__ FwdColdRet fwd_handle_ext_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    uint8_t op = o.op;
    ctx.resolve_gp_src(o.r2);
    if (op == IR_MOVSXD_RR && o.r1 == o.r2 && ctx.is_s32(o.r1)) {
        o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
        return ret(1u);
    }
    if (o.r1 == o.r2 && sm.reg_vn[o.r1] > 0u && sm.reg_vn[o.r1] < MAX_GVN_VNS) {
        uint8_t etag = wsc.vn_expr[sm.reg_vn[o.r1]].tag;
        if ((op == IR_MOVZX_RR8 && etag == GVN_ZEXT8) ||
            (op == IR_MOVZX_RR16 && (etag == GVN_ZEXT16 || etag == GVN_ZEXT8))) {
            o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
            return ret(1u);
        }
    }
    if (ctx.is_cval(o.r2)) {
        uint64_t cv = sm.c_val[o.r2], res = 0ULL;
        if      (op == IR_MOVSXD_RR)  res = (uint64_t)(int64_t)(int32_t)(uint32_t)cv;
        else if (op == IR_MOVSX_RR8)  res = (uint64_t)(int64_t)(int8_t)(uint8_t)cv;
        else if (op == IR_MOVZX_RR8)  res = (uint64_t)(uint8_t)cv;
        else if (op == IR_MOVSX_RR16) res = (uint64_t)(int64_t)(int16_t)(uint16_t)cv;
        else                          res = (uint64_t)(uint16_t)cv;
        if (res != 0ULL || fl_dead) {
            o = {IR_MOV_RI64, o.r1, 0, fl, 0u, res};
            if (res == 0ULL) ctx.fl_valid = false;
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return ret(((!ctx.fl_valid) ? 2u : 0u) | (ctx.ir_chg ? 1u : 0u));
    }
    uint16_t svn = ctx.get_gp_vn(o.r2);
    if (op == IR_MOVSXD_RR && ctx.is_s32(o.r2)) {
        o = {IR_MOV_RR64, o.r1, o.r2, fl, 0u, 0ULL};
        bool sz = ctx.is_z32(o.r2);
        ctx.clobber_gp(o.r1);
        if (sz) ctx.set_z32(o.r1);
        ctx.set_s32(o.r1);
        if (o.r2 != RSP && o.r2 != RBP && o.r2 != o.r1) ctx.set_copy(o.r1, o.r2);
        ctx.bind_vn_to_reg(svn, o.r1);
        return ret(1u);
    }
    uint8_t tag = (op == IR_MOVSXD_RR) ? GVN_SEXT32 :
                  (op == IR_MOVSX_RR8) ? GVN_SEXT8 :
                  (op == IR_MOVZX_RR8) ? GVN_ZEXT8 :
                  (op == IR_MOVSX_RR16) ? GVN_SEXT16 : GVN_ZEXT16;
    uint8_t oz = (op == IR_MOVZX_RR8 || op == IR_MOVZX_RR16) ? 1u : 0u;
    bool hit = false;
    uint16_t rvn = svn ? ctx.gvn_lookup_or_insert(tag, 0u, svn, 0u, 0ULL, oz, 1u, hit) : 0u;
    if (ctx.try_gvn_replace(o, i, o.r1, false, false, rvn, hit, false)) {
        return ret(1u);
    }
    ctx.clobber_gp(o.r1);
    if (oz) ctx.set_z32(o.r1);
    ctx.set_s32(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    return ret(ctx.ir_chg ? 1u : 0u);
}

__device__ __noinline__ FwdColdRet fwd_handle_unary_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    uint8_t op = o.op;
    bool is_src_r2 = (op == IR_POPCNT32 || op == IR_POPCNT64);
    if (is_src_r2) ctx.resolve_gp_src(o.r2);
    uint8_t src_r = is_src_r2 ? o.r2 : o.r1;
    bool is64 = (op == IR_NEG64 || op == IR_NOT64 || op == IR_BSWAP64 || op == IR_POPCNT64);
    bool wf_op = (op == IR_NEG64 || op == IR_NEG32 || op == IR_POPCNT32 || op == IR_POPCNT64);
    if (ctx.is_cval(src_r)) {
        uint64_t a = sm.c_val[src_r], res = 0ULL;
        if      (op == IR_NEG64)    res = (uint64_t)(-(int64_t)a);
        else if (op == IR_NOT64)    res = ~a;
        else if (op == IR_NEG32)    res = (uint64_t)(uint32_t)(-(int32_t)(uint32_t)a);
        else if (op == IR_NOT32)    res = (uint64_t)(uint32_t)(~(uint32_t)a);
        else if (op == IR_BSWAP32)  res = (uint64_t)__byte_perm((uint32_t)a, 0u, 0x0123u);
        else if (op == IR_BSWAP64) {
            uint32_t lo = __byte_perm((uint32_t)(a >> 32), 0u, 0x0123u);
            uint32_t hi = __byte_perm((uint32_t)a, 0u, 0x0123u);
            res = ((uint64_t)hi << 32) | (uint64_t)lo;
        }
        else if (op == IR_POPCNT32) res = (uint64_t)(uint32_t)__popc((uint32_t)a);
        else                        res = (uint64_t)(uint32_t)__popcll(a);
        if (wf_op) ctx.fl_valid = false;
        if ((!wf_op && res != 0ULL) || fl_dead) {
            o = {is64 ? IR_MOV_RI64 : IR_MOV_RI32, o.r1, 0, fl, 0u, res};
            if (res == 0ULL) ctx.fl_valid = false;
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return ret(((!ctx.fl_valid) ? 2u : 0u) | (ctx.ir_chg ? 1u : 0u));
    }
    uint16_t v1 = ctx.get_gp_vn(src_r);
    uint8_t tag = (op == IR_NEG64) ? GVN_NEG64 : (op == IR_NOT64) ? GVN_NOT64 :
                  (op == IR_NEG32) ? GVN_NEG32 : (op == IR_NOT32) ? GVN_NOT32 :
                  (op == IR_BSWAP32) ? GVN_BSWAP32 : (op == IR_BSWAP64) ? GVN_BSWAP64 :
                  (op == IR_POPCNT32) ? GVN_POPCNT32 : GVN_POPCNT64;
    uint8_t out_z32 = (!is64 || op == IR_POPCNT64) ? 1u : 0u;
    uint8_t out_s32 = (op == IR_POPCNT32 || op == IR_POPCNT64) ? 1u : 0u;
    bool hit = false;
    uint16_t rvn = v1 ? ctx.gvn_lookup_or_insert(tag, 0u, v1, 0u, 0ULL, out_z32, out_s32, hit) : 0u;
    if (wf_op) ctx.fl_valid = false;
    if (ctx.try_gvn_replace(o, i, o.r1, false, !is64, rvn, hit, false)) {
        return ret(((!ctx.fl_valid) ? 2u : 0u) | 1u);
    }
    ctx.clobber_gp(o.r1);
    if (out_z32) ctx.set_z32(o.r1);
    if (out_s32) ctx.set_s32(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    return ret(((!ctx.fl_valid) ? 2u : 0u) | (ctx.ir_chg ? 1u : 0u));
}

__device__ __noinline__ FwdColdRet fwd_handle_lea_sib_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl, bool fl_dead)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    if (o.r2 < 16u && o.r2 != RBP && o.r2 != RSP) ctx.resolve_gp_src(o.r2);
    uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
    uint8_t sc    = (uint8_t)((o.aux >> 8) & 0xFFu);
    uint8_t idx_orig = idx_r;
    ctx.resolve_gp_src(idx_r);
    if (idx_r != RSP) {
        if (idx_r != idx_orig) o.aux = ((uint32_t)sc << 8) | (uint32_t)idx_r;
    } else {
        idx_r = idx_orig;
    }
    uint64_t disp64 = (uint64_t)(int64_t)(int32_t)o.imm;
    if ((o.r2 == 255u || ctx.is_cval(o.r2)) && ctx.is_cval(idx_r)) {
        uint64_t base_v = (o.r2 == 255u) ? 0ULL : sm.c_val[o.r2];
        uint64_t res = base_v + (sm.c_val[idx_r] << sc) + disp64;
        if (res != 0ULL || fl_dead) {
            o = {IR_MOV_RI64, o.r1, 0, fl, 0u, res};
            if (res == 0ULL) ctx.fl_valid = false;
            ctx.ir_chg = 1u;
        }
        ctx.set_gp_const(o.r1, res);
        return ret(((!ctx.fl_valid) ? 2u : 0u) | (ctx.ir_chg ? 1u : 0u));
    }
    if (o.r2 < 16u && o.r2 != RSP && ctx.is_cval(idx_r)) {
        int64_t off64 = (int64_t)(int32_t)o.imm + (int64_t)(sm.c_val[idx_r] << sc);
        if (off64 >= -2147483648LL && off64 <= 2147483647LL) {
            int32_t off32 = (int32_t)off64;
            o = {IR_LEA, o.r1, o.r2, fl, 0u, (uint64_t)(int64_t)off32};
            ctx.ir_chg = 1u;
            uint16_t bvn = ctx.get_gp_vn(o.r2);
            bool hit = false;
            uint16_t rvn = bvn ? ctx.gvn_lookup_or_insert(GVN_ADD_IMM64, 0u, bvn, 0u, (uint64_t)(int64_t)off32, 0u, 0u, hit) : 0u;
            if (ctx.try_gvn_replace(o, i, o.r1, false, false, rvn, hit, false)) {
                return ret(1u);
            }
            ctx.clobber_gp(o.r1);
            ctx.bind_vn_to_reg(rvn, o.r1);
            return ret(1u);
        }
    }
    uint16_t vb = (o.r2 == 255u) ? 0u : ctx.get_gp_vn(o.r2);
    uint16_t vi = ctx.get_gp_vn(idx_r);
    bool hit = false;
    uint16_t rvn = vi ? ctx.gvn_lookup_or_insert(GVN_LEA_SIB, (uint8_t)((o.r2 == 255u ? 16u : 0u) | sc), vb, vi, disp64, 0u, 0u, hit) : 0u;
    if (ctx.try_gvn_replace(o, i, o.r1, false, false, rvn, hit, true)) {
        return ret(1u);
    }
    ctx.clobber_gp(o.r1);
    ctx.bind_vn_to_reg(rvn, o.r1);
    return ret(ctx.ir_chg ? 1u : 0u);
}

__device__ __noinline__ FwdColdRet fwd_handle_fp_noinline(
    CfgWarpSmem& sm, CfgWorkerScratch& wsc, uint32_t epochs_pk, uint16_t next_vn,
    uint32_t m1, uint32_t m2, IrOp* ops, uint32_t i, uint8_t fl)
{
    FwdCtx ctx{sm, wsc, 0, true, 0u, (uint16_t)(epochs_pk & 0xFFFFu), (uint16_t)(epochs_pk >> 16),
               0u, 0u, 0u, 0u, 0u, next_vn, 0u, 0u, 0u, 0u, 0u, 0u, false, 0u,
               (uint16_t)(m1 & 0xFFFFu), (uint16_t)(m1 >> 16), (uint16_t)(m2 & 0xFFFFu), (uint16_t)(m2 >> 16),
               0u, 0u, 0u};
    auto ret = [&](uint32_t flg) -> FwdColdRet {
        return {((uint32_t)ctx.next_vn << 16) | flg, ctx.pack_m1(), ctx.pack_m2()};
    };
    IrOp& o = ops[i];
    uint8_t op = o.op;
    switch (op) {
    case IR_MOVSD_RR: case IR_MOVSS_RR: {
        uint8_t w = (op == IR_MOVSD_RR) ? 8u : 4u;
        ctx.resolve_xmm_src(o.r2, w);
        if (o.r1 == o.r2) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; break; }
        uint16_t svn = ctx.get_xmm_vn(o.r2);
        ctx.clobber_xmm(o.r1);
        sm.xcopy_of[o.r1]  = (int8_t)o.r2;
        sm.xcopy_w[o.r1]   = w;
        sm.xcopy_gen[o.r1] = sm.cur_reg_gen[16u + o.r2];
        ctx.bind_vn_to_reg(svn, (uint8_t)(16u + o.r1));
        break;
    }
    case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
    case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS: {
        bool is32 = (op == IR_ADDSS || op == IR_SUBSS || op == IR_MULSS || op == IR_DIVSS);
        ctx.resolve_xmm_src(o.r2, is32 ? 4u : 8u);
        uint16_t v1 = ctx.get_xmm_vn(o.r1);
        uint16_t v2 = ctx.get_xmm_vn(o.r2);
        bool comm = (op == IR_ADDSD || op == IR_MULSD || op == IR_ADDSS || op == IR_MULSS);
        if (comm && v1 > v2) { uint16_t t = v1; v1 = v2; v2 = t; }
        uint8_t tag = (op == IR_ADDSD) ? GVN_ADDSD : (op == IR_SUBSD) ? GVN_SUBSD :
                      (op == IR_MULSD) ? GVN_MULSD : (op == IR_DIVSD) ? GVN_DIVSD :
                      (op == IR_ADDSS) ? GVN_ADDSS : (op == IR_SUBSS) ? GVN_SUBSS :
                      (op == IR_MULSS) ? GVN_MULSS : GVN_DIVSS;
        bool hit = false;
        uint16_t rvn = (v1 && v2) ? ctx.gvn_lookup_or_insert(tag, 0u, v1, v2, 0ULL, 0u, 0u, hit) : 0u;
        if (ctx.try_gvn_replace(o, i, o.r1, true, is32, rvn, hit, true)) break;
        ctx.clobber_xmm(o.r1);
        ctx.bind_vn_to_reg(rvn, (uint8_t)(16u + o.r1));
        break;
    }
    case IR_CVTSS2SD: case IR_CVTSD2SS: {
        ctx.resolve_xmm_src(o.r2, (op == IR_CVTSS2SD) ? 4u : 8u);
        uint16_t v1 = ctx.get_xmm_vn(o.r2);
        bool hit = false;
        uint16_t rvn = v1 ? ctx.gvn_lookup_or_insert((op == IR_CVTSS2SD) ? GVN_CVTSS2SD : GVN_CVTSD2SS, 0u, v1, 0u, 0ULL, 0u, 0u, hit) : 0u;
        if (ctx.try_gvn_replace(o, i, o.r1, true, (op == IR_CVTSD2SS), rvn, hit, false)) break;
        ctx.clobber_xmm(o.r1);
        ctx.bind_vn_to_reg(rvn, (uint8_t)(16u + o.r1));
        break;
    }
    case IR_CVTSI2SD64: case IR_CVTSI2SS64: {
        ctx.resolve_gp_src(o.r2);
        uint16_t v1 = ctx.get_gp_vn(o.r2);
        bool hit = false;
        uint16_t rvn = v1 ? ctx.gvn_lookup_or_insert((op == IR_CVTSI2SD64) ? GVN_CVTSI2SD64 : GVN_CVTSI2SS64, 0u, v1, 0u, 0ULL, 0u, 0u, hit) : 0u;
        if (ctx.try_gvn_replace(o, i, o.r1, true, (op == IR_CVTSI2SS64), rvn, hit, false)) break;
        ctx.clobber_xmm(o.r1);
        ctx.bind_vn_to_reg(rvn, (uint8_t)(16u + o.r1));
        break;
    }
    case IR_MOVQ_XR: case IR_MOVD_XR: {
        ctx.resolve_gp_src(o.r2); ctx.clobber_xmm(o.r1);
        break;
    }
    case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64: {
        bool is32 = (op == IR_MOVD_RX || op == IR_CVTTSS2SI64);
        ctx.resolve_xmm_src(o.r2, is32 ? 4u : 8u);
        ctx.clobber_gp(o.r1);
        if (op == IR_MOVD_RX) ctx.set_z32(o.r1);
        return ret(4u | (ctx.ir_chg ? 1u : 0u));
    }
    case IR_UCOMISD: case IR_UCOMISS: {
        uint8_t w = (op == IR_UCOMISD) ? 8u : 4u;
        ctx.resolve_xmm_src(o.r1, w);
        ctx.resolve_xmm_src(o.r2, w);
        ctx.fl_valid = false;
        break;
    }
    }
    return ret(((!ctx.fl_valid) ? 2u : 0u) | (ctx.ir_chg ? 1u : 0u));
}

__device__ __forceinline__ void fwd_handle_mem_store(
    FwdCtx& ctx, IrOp* ops, uint32_t i, uint8_t b, uint8_t mw, bool is_xmm, bool allow_non_rbp_mem_opt)
{
    CfgWarpSmem& sm = ctx.sm;
    CfgWorkerScratch& wsc = ctx.wsc;
    IrOp& o = ops[i];

    if (o.r1 != RBP && o.r1 != RSP) ctx.resolve_gp_src(o.r1);
    if (!is_xmm) ctx.resolve_gp_src(o.r2);
    else         ctx.resolve_xmm_src(o.r2, mw);

    int32_t d = (int32_t)(int64_t)o.imm;
    if (o.r1 == RBP && d < 0 && sm.ht_ovf == 0u) {
        int s = (wsc.idx_map[i] < SLOT_HT_CAP) ? (int)wsc.idx_map[i] : -1;
        if (s >= 0 && (sm.ht_flags[s] & 16u) == 0u && sm.ht_width[s] == mw &&
            ((sm.ht_flags[s] & 1u) == 0u || allow_non_rbp_mem_opt)) {
            bool is_esc = (sm.ht_flags[s] & 1u) != 0u;
            uint16_t cur_pend_ep = is_esc ? ctx.esc_pend_epoch : ctx.pend_epoch;
            if (is_esc) {
                ctx.ensure_slot_esc(s);
                ctx.mem_epoch++;
                ctx.clear_mem_cache();
                ctx.npend = 0u;
            } else {
                ctx.ensure_slot_ebb(s);
            }
            if (sm.slot_pend_epoch[s] == cur_pend_ep && sm.slot_pend_st[s] >= 0) {
                uint32_t pi = (uint32_t)sm.slot_pend_st[s];
                ops[pi] = {IR_NOP, 0, 0, (uint8_t)(ops[pi].flags & 1u), 0u, 0ULL};
                ctx.ir_chg = 1u;
            }
            sm.slot_wgen[s]++;
            if (sm.slot_wgen[s] == 0u) sm.slot_wgen[s] = 1u;
            sm.slot_pend_st[s]    = (int16_t)i;
            sm.slot_pend_epoch[s] = cur_pend_ep;

            if (!is_xmm && ctx.is_cval(o.r2)) {
                sm.bb_slot_cvalid[s] = 1u;
                sm.bb_slot_cw[s]     = mw;
                wsc.bb_slot_cval[s]  = sm.c_val[o.r2];
                if (!is_esc && sm.stores(s) == 1u) {
                    wsc.sdef_bb[s]    = b;
                    wsc.sdef_idx[s]   = (uint16_t)i;
                    wsc.sdef_epoch[s] = ctx.fn_epoch;
                    wsc.sdef_cw[s]    = mw;
                    wsc.sdef_cval[s]  = sm.c_val[o.r2];
                }
            } else {
                sm.bb_slot_cvalid[s] = 0u;
            }

            uint16_t val_vn = 0u;
            if (!is_xmm) {
                uint16_t raw_vn = ctx.get_gp_vn(o.r2);
                if (mw == 4u && raw_vn && !sm.vn[raw_vn].zext32()) {
                    bool h = false;
                    val_vn = ctx.gvn_lookup_or_insert(GVN_ZEXT32, 0u, raw_vn, 0u, 0ULL, 1u, 0u, h);
                } else {
                    val_vn = raw_vn;
                }
            } else {
                val_vn = ctx.get_xmm_vn(o.r2);
            }
            sm.slot_vn[s]   = val_vn;
            sm.slot_vn_w[s] = (uint8_t)((is_xmm ? 16u : 0u) | mw);
            if (!is_esc && val_vn > 0u && val_vn < MAX_GVN_VNS) {
                int16_t es = ctx.get_live_vn_slot(val_vn);
                if (es < 0) {
                    sm.vn[val_vn].slot     = (int16_t)s;
                    sm.vn[val_vn].slot_gen = sm.slot_wgen[s];
                    sm.vn[val_vn].set_slot_w(sm.slot_vn_w[s]);
                }
            }
            return;
        }
    }

    // Non-clean store: bump mem_epoch & invalidate all LEA-escaped stack slots!
    ctx.mem_epoch++;
    ctx.bump_esc_epoch();
    ctx.bump_esc_pend_epoch();
    if (allow_non_rbp_mem_opt && o.r1 != RBP && o.r1 != RSP) {
        uint16_t p_vn = ctx.get_gp_vn(o.r1);
        uint16_t st_bvn = 0u;
        int32_t  st_disp = d;
        ctx.normalize_ptr_off(p_vn, d, st_bvn, st_disp);
        uint16_t st_val_vn = is_xmm ? ctx.get_xmm_vn(o.r2) : ctx.get_gp_vn(o.r2);
        ctx.mc_on_non_rbp_store(st_bvn, st_disp, mw, is_xmm, st_val_vn);
        if (p_vn != 0u) {
            bool matched = false;
            uint32_t out_k = 0u;
            for (uint32_t k = 0u; k < ctx.npend; k++) {
                if (sm.pend[k].ptr_vn == p_vn && sm.pend[k].off == d) {
                    if (mw >= sm.pend[k].width) {
                        uint32_t pi = (uint32_t)sm.pend[k].op_idx;
                        ops[pi] = {IR_NOP, 0, 0, (uint8_t)(ops[pi].flags & 1u), 0u, 0ULL};
                        ctx.ir_chg = 1u;
                        sm.pend[out_k++] = {p_vn, (uint16_t)i, d, mw, {0, 0, 0}};
                        matched = true;
                    }
                }
            }
            ctx.npend = out_k;
            if (!matched && ctx.npend < MAX_PEND_PTRS) {
                sm.pend[ctx.npend++] = {p_vn, (uint16_t)i, d, mw, {0, 0, 0}};
            }
            return;
        }
    } else {
        ctx.clear_mem_cache();
    }
    ctx.npend = 0u;
}

__device__ __forceinline__ void fwd_handle_mem_load(
    FwdCtx& ctx, IrOp& o, uint32_t i, uint8_t b, uint8_t mw, bool is_xmm,
    uint8_t fl, bool allow_non_rbp_mem_opt)
{
    CfgWarpSmem& sm = ctx.sm;
    CfgWorkerScratch& wsc = ctx.wsc;
    uint8_t op = o.op;

    if (o.r2 != RBP && o.r2 != RSP) ctx.resolve_gp_src(o.r2);
    int32_t d = (int32_t)(int64_t)o.imm;

    if (o.r2 == RBP && d < 0 && sm.ht_ovf == 0u) {
        int s = (wsc.idx_map[i] < SLOT_HT_CAP) ? (int)wsc.idx_map[i] : -1;
        if (s >= 0 && (sm.ht_flags[s] & 16u) == 0u && sm.ht_width[s] == mw &&
            ((sm.ht_flags[s] & 1u) == 0u || allow_non_rbp_mem_opt)) {
            bool is_esc = (sm.ht_flags[s] & 1u) != 0u;
            if (is_esc) {
                ctx.ensure_slot_esc(s);
                ctx.npend = 0u;
            } else {
                ctx.ensure_slot_ebb(s);
            }

            if (!is_xmm && o.r1 != RSP && o.r1 != RBP) {
                bool has_c = false;
                uint64_t raw_c = 0ULL;
                if (sm.bb_slot_cvalid[s] && sm.bb_slot_cw[s] >= mw) {
                    has_c = true;
                    raw_c = wsc.bb_slot_cval[s];
                } else if (!is_esc && sm.stores(s) == 1u && wsc.sdef_epoch[s] == ctx.fn_epoch && wsc.sdef_cw[s] >= mw &&
                           ((wsc.sdef_bb[s] == b && i > wsc.sdef_idx[s]) ||
                            (wsc.sdef_bb[s] != b && dom_test(wsc, b, wsc.sdef_bb[s])))) {
                    has_c = true;
                    raw_c = wsc.sdef_cval[s];
                }
                if (has_c) {
                    uint64_t ext_c = apply_load_ext(op, raw_c);
                    if (ext_c != 0ULL || wsc.op_fl_live[i] == 0u) {
                        if (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) {
                            o = {IR_MOV_RI32, o.r1, 0, fl, 0u, (uint64_t)(uint32_t)ext_c};
                        } else {
                            o = {IR_MOV_RI64, o.r1, 0, fl, 0u, ext_c};
                        }
                        if (ext_c == 0ULL) ctx.fl_valid = false;
                        ctx.set_gp_const(o.r1, ext_c);
                        ctx.ir_chg = 1u;
                        return;
                    }
                    sm.slot_pend_st[s] = -1;
                    ctx.set_gp_const(o.r1, ext_c);
                    return;
                }
            }

            uint16_t sv = sm.slot_vn[s];
            bool sv_is_new = (sv == 0u);
            if (sv_is_new) {
                uint8_t z32 = (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ? 1u : 0u;
                uint8_t s32 = (op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                               op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ? 1u : 0u;
                sv = ctx.alloc_vn(z32, s32);
                sm.slot_vn[s]   = sv;
                sm.slot_vn_w[s] = (uint8_t)((is_xmm ? 16u : 0u) | mw);
                if (!is_esc && sv > 0u && sv < MAX_GVN_VNS) {
                    sm.vn[sv].slot     = (int16_t)s;
                    sm.vn[sv].slot_gen = sm.slot_wgen[s];
                    sm.vn[sv].set_slot_w(sm.slot_vn_w[s]);
                }
            }
            uint16_t load_vn = sv;
            if (!is_xmm && sv) {
                bool h = false;
                if      (op == IR_MOVSXD_RM && !sm.vn[sv].sext32()) load_vn = ctx.gvn_lookup_or_insert(GVN_SEXT32, 0u, sv, 0u, 0ULL, 0u, 1u, h);
                else if (op == IR_MOVZX_RM8)  load_vn = ctx.gvn_lookup_or_insert(GVN_ZEXT8,  0u, sv, 0u, 0ULL, 1u, 1u, h);
                else if (op == IR_MOVSX_RM8)  load_vn = ctx.gvn_lookup_or_insert(GVN_SEXT8,  0u, sv, 0u, 0ULL, 0u, 1u, h);
                else if (op == IR_MOVZX_RM16) load_vn = ctx.gvn_lookup_or_insert(GVN_ZEXT16, 0u, sv, 0u, 0ULL, 1u, 1u, h);
                else if (op == IR_MOVSX_RM16) load_vn = ctx.gvn_lookup_or_insert(GVN_SEXT16, 0u, sv, 0u, 0ULL, 0u, 1u, h);
            }

            bool is_32_zext = (op == IR_MOV_RM32 || op == IR_MOVSS_XM);
            if (!sv_is_new && o.r1 != RSP && o.r1 != RBP &&
                ctx.try_gvn_replace(o, i, o.r1, is_xmm, is_32_zext, load_vn, true, false)) {
                return;
            }

            sm.slot_pend_st[s] = -1;
            if (!is_xmm) {
                ctx.clobber_gp(o.r1);
                if (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_z32(o.r1);
                if (op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                    op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_s32(o.r1);
                ctx.bind_vn_to_reg(load_vn, o.r1);
            } else {
                ctx.clobber_xmm(o.r1);
                ctx.bind_vn_to_reg(load_vn, (uint8_t)(16u + o.r1));
            }
            return;
        }
    }

    // Non-clean load: MUST clear all pending non-RBP AND LEA-escaped stack stores!
    ctx.npend = 0u;
    ctx.bump_esc_pend_epoch();

    if (allow_non_rbp_mem_opt && o.r2 != RBP && o.r2 != RSP &&
        (is_xmm || (o.r1 != RSP && o.r1 != RBP)))
    {
        uint16_t bvn = ctx.get_gp_vn(o.r2);
        uint16_t nbvn = 0u;
        int32_t  ndisp = d;
        ctx.normalize_ptr_off(bvn, d, nbvn, ndisp);
        bool is_32_zext = (op == IR_MOV_RM32 || op == IR_MOVSS_XM);
        uint16_t mc_vn = ctx.mc_lookup(nbvn, ndisp, mw, op, is_xmm);
        if (mc_vn != 0u && ctx.try_gvn_replace(o, i, o.r1, is_xmm, is_32_zext, mc_vn, true, true)) {
            return;
        }
        bool hit = false;
        uint8_t z32 = (!is_xmm && (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16)) ? 1u : 0u;
        uint8_t s32 = (!is_xmm && (op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                                   op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16)) ? 1u : 0u;
        uint8_t lcode = (op == IR_MOV_RM64) ? 0u : (op == IR_MOV_RM32) ? 1u : (op == IR_MOVSXD_RM) ? 2u
                      : (op == IR_MOVZX_RM16) ? 3u : (op == IR_MOVSX_RM16) ? 4u : (op == IR_MOVZX_RM8) ? 5u
                      : (op == IR_MOVSX_RM8) ? 6u : (op == IR_MOVSD_XM) ? 7u : 8u;
        uint16_t rvn = bvn ? ctx.gvn_lookup_or_insert(GVN_MEM_LOAD, lcode, bvn, ctx.mem_epoch, (uint64_t)(int64_t)d, z32, s32, hit) : 0u;
        if (ctx.try_gvn_replace(o, i, o.r1, is_xmm, is_32_zext, rvn, hit, true)) return;
        if (!is_xmm) {
            ctx.clobber_gp(o.r1);
            if (z32) ctx.set_z32(o.r1);
            if (s32) ctx.set_s32(o.r1);
            ctx.bind_vn_to_reg(rvn, o.r1);
        } else {
            ctx.clobber_xmm(o.r1);
            ctx.bind_vn_to_reg(rvn, (uint8_t)(16u + o.r1));
        }
        if (nbvn != 0u && rvn != 0u) {
            ctx.mc_insert(nbvn, ndisp, mw, op, is_xmm ? 1u : 0u, rvn);
        }
        return;
    }

    if (!is_xmm) {
        if (o.r1 == RSP) ctx.stk_sp = 0;
        ctx.clobber_gp(o.r1);
        if (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_z32(o.r1);
        if (op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
            op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_s32(o.r1);
    } else {
        ctx.clobber_xmm(o.r1);
    }
}

// ============================================================
// Forward CFG Dataflow Driver (RPO Walk over Reachable BBs)
// ============================================================
__device__ __noinline__ void run_forward_cfg_dataflow(
    IrOp* __restrict__ ops, uint32_t n, uint32_t num_bbs, uint32_t num_rpo,
    uint32_t lane, bool allow_non_rbp_mem_opt, bool allow_strict_alias,
    CfgWarpSmem& sm, CfgWorkerScratch& wsc,
    bool& out_cfg_changed, bool& out_ir_changed)
{
    // Initialize SMEM-resident slot state in 32-lane parallel (~40 cycles!)
    for (uint32_t i = lane; i < SLOT_HT_CAP; i += 32u) {
        sm.bb_slot_epoch[i]   = 0u;
        sm.slot_pend_epoch[i] = 0u;
        sm.slot_wgen[i]       = 1u;
        sm.slot_vn[i]         = 0u;
        sm.slot_vn_w[i]       = 0u;
        sm.slot_pend_st[i]    = -1;
    }
    for (uint32_t i = lane; i < num_bbs; i += 32u) {
        wsc.exit_cvalid[i] = 0u;
        wsc.exit_zext32[i] = 0u;
        wsc.exit_sext32[i] = 0u;
        wsc.bb_visited[i]  = 0u;
    }
    if (lane < 32u) {
        sm.cur_reg_gen[lane] = 1u;
        sm.reg_vn[lane]      = 0u;
    }
    if (lane < 16u) {
        sm.copy_gen[lane]  = 0u;
        sm.xcopy_gen[lane] = 0u;
    }
    // 32-lane parallel pre-lookup of negative-[RBP+disp] slot indices into `wsc.idx_map[0..n)`!
    if (sm.ht_ovf == 0u) {
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            uint16_t si = 0xFFFFu;
            if ((o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0) si = (uint16_t)s;
            }
            wsc.idx_map[i] = si;
        }
    }
    __syncwarp();

    uint32_t cfg_chg = 0u;
    uint32_t ir_chg  = 0u;

    if (lane == 0u) {
        uint16_t fn_ep = (uint16_t)(wsc.persist_fn_epoch + 1u);
        if (fn_ep == 0u) {
            for (uint32_t i = 0u; i < SLOT_HT_CAP; i++) wsc.sdef_epoch[i] = 0u;
            fn_ep = 1u;
        }
        wsc.persist_fn_epoch = fn_ep;

        FwdCtx ctx{sm, wsc, 0, false, 0u, 1u, wsc.persist_gvn_epoch, 1u, 1u, 1u, fn_ep, 1u, 1u, 0u, 0u, 0u, 0u, 0u, 0u, allow_strict_alias, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        ctx.clear_mem_cache();
        int16_t prev_bb = -1;

        for (uint32_t ri = 0u; ri < num_rpo; ri++) {
            uint8_t b = wsc.rpo[ri];
            if (!wsc.reach[b]) continue;

            bool inherited_ebb = (b > 0u && wsc.sole_pred[b] >= 0 && wsc.sole_pred[b] == prev_bb);
            if (!inherited_ebb) {
                ctx.reset_ebb();
                uint16_t ps = wsc.pred_off[b];
                uint16_t pe = wsc.pred_off[b + 1u];
                if (b > 0u && ps < pe) {
                    bool all_vis = true;
                    for (uint16_t pi = ps; pi < pe; pi++) {
                        if (!wsc.bb_visited[wsc.pred_list[pi]]) { all_vis = false; break; }
                    }
                    if (all_vis) {
                        uint8_t p0 = wsc.pred_list[ps];
                        uint16_t cmask = wsc.exit_cvalid[p0];
                        uint16_t zmask = wsc.exit_zext32[p0];
                        uint16_t smask = wsc.exit_sext32[p0];
                        for (uint16_t pi = ps + 1u; pi < pe; pi++) {
                            uint8_t p = wsc.pred_list[pi];
                            cmask &= wsc.exit_cvalid[p];
                            zmask &= wsc.exit_zext32[p];
                            smask &= wsc.exit_sext32[p];
                            uint16_t tmp = cmask;
                            while (tmp) {
                                int r = __ffs((uint32_t)tmp) - 1;
                                tmp &= (uint16_t)(tmp - 1u);
                                if (wsc.exit_cval[p][r] != wsc.exit_cval[p0][r]) {
                                    cmask &= (uint16_t)~(1u << r);
                                }
                            }
                        }
                        uint16_t nr_mask = (uint16_t)~((1u << RSP) | (1u << RBP));
                        ctx.z32_m = (uint16_t)(zmask & nr_mask);
                        ctx.s32_m = (uint16_t)(smask & nr_mask);
                        uint16_t cm = (uint16_t)(cmask & nr_mask);
                        while (cm) {
                            int r = __ffs((uint32_t)cm) - 1;
                            cm &= (uint16_t)(cm - 1u);
                            ctx.set_gp_const((uint8_t)r, wsc.exit_cval[p0][r]);
                        }
                    }
                }
            } else if (wsc.succ1[prev_bb] >= 0) {
                ctx.npend = 0u;
                // Do not carry RAX/RCX stack/ALU expression temps across conditional branch edges (downstream RA peepholes fold CMP/ALU temps!),
                // EXCEPT preserve live heap-load VNs (`GVN_MEM_LOAD`) so repeated field loads across branches (e.g. BST `cur->key`, zlib `s->strstart`) are eliminated!
                uint16_t rax_vn = sm.reg_vn[RAX];
                uint16_t rcx_vn = sm.reg_vn[RCX];
                if (rax_vn == 0u || rax_vn >= MAX_GVN_VNS || wsc.vn_expr[rax_vn].tag != GVN_MEM_LOAD) ctx.clobber_gp(RAX);
                if (rcx_vn == 0u || rcx_vn >= MAX_GVN_VNS || wsc.vn_expr[rcx_vn].tag != GVN_MEM_LOAD) ctx.clobber_gp(RCX);
                ctx.bump_pend_epoch(); // O(1) invalidation of all pending stores (replaces 256-slot loop!)
                ctx.bump_esc_pend_epoch();
            }

            uint32_t bs = wsc.bb_start[b];
            uint32_t be = wsc.bb_end[b];
            ctx.clear_reg_defs();
            ctx.add_cf_width = 0u;

            for (uint32_t i = bs; i < be; i++) {
                IrOp& o = ops[i];
                uint8_t op = o.op;
                if (op == IR_NOP || i < 3u) continue;
                uint8_t orig_op = op;
                if ((o.flags & 0x30u) != 0u) {
                    ctx.npend = 0u;
                    ctx.mem_epoch++;
                    ctx.clear_mem_cache();
                    ctx.bump_esc_epoch();
                    ctx.bump_esc_pend_epoch();
                    if (wsc.op_fl[i] & 1u) { ctx.fl_valid = false; ctx.add_cf_width = 0u; }
                    uint16_t gd = wsc.op_gd[i], xd = wsc.op_xd[i];
                    while (gd) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); ctx.clobber_gp((uint8_t)r); }
                    while (xd) { int x = __ffs((uint32_t)xd) - 1; xd &= (uint16_t)(xd - 1u); ctx.clobber_xmm((uint8_t)x); }
                    continue;
                }

                uint8_t fl = (uint8_t)(o.flags & 1u);

            lbl_dispatch:
                switch (op) {
                // Memory Stores (most frequent!)
                case IR_MOV_MR64: case IR_MOV_MR32: case IR_MOV_MR16: case IR_MOV_MR8:
                case IR_MOVSD_MX: case IR_MOVSS_MX: {
                    uint8_t mw = (op == IR_MOV_MR64 || op == IR_MOVSD_MX) ? 8u
                               : (op == IR_MOV_MR32 || op == IR_MOVSS_MX) ? 4u
                               : (op == IR_MOV_MR16 ? 2u : 1u);
                    bool is_xmm = (op == IR_MOVSD_MX || op == IR_MOVSS_MX);
                    if (ctx.next_vn >= MAX_GVN_VNS && o.r1 == RBP && (int32_t)(int64_t)o.imm < 0 && sm.ht_ovf == 0u) {
                        if (!is_xmm) ctx.resolve_gp_src(o.r2);
                        else         ctx.resolve_xmm_src(o.r2, mw);
                        uint8_t senc = is_xmm ? (uint8_t)(16u + o.r2) : o.r2;
                        int s = (wsc.idx_map[i] < SLOT_HT_CAP) ? (int)wsc.idx_map[i] : -1;
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == mw &&
                            (is_xmm || !ctx.is_cval(o.r2)) && sm.reg_vn[senc] == 0u) {
                            ctx.ensure_slot_ebb(s);
                            if (sm.slot_pend_epoch[s] == ctx.pend_epoch && sm.slot_pend_st[s] >= 0) {
                                uint32_t pi = (uint32_t)sm.slot_pend_st[s];
                                ops[pi] = {IR_NOP, 0, 0, (uint8_t)(ops[pi].flags & 1u), 0u, 0ULL};
                                ctx.ir_chg = 1u;
                            }
                            sm.slot_wgen[s]++;
                            if (sm.slot_wgen[s] == 0u) sm.slot_wgen[s] = 1u;
                            sm.slot_pend_st[s]    = (int16_t)i;
                            sm.slot_pend_epoch[s] = ctx.pend_epoch;
                            sm.bb_slot_cvalid[s]  = 0u;
                            sm.slot_vn[s]         = 0u;
                            break;
                        }
                    }
                    fwd_handle_mem_store(ctx, ops, i, b, mw, is_xmm, allow_non_rbp_mem_opt);
                    break;
                }
                // Memory Loads (most frequent!)
                case IR_MOV_RM64: case IR_MOV_RM32: case IR_MOVSXD_RM:
                case IR_MOVZX_RM16: case IR_MOVSX_RM16: case IR_MOVZX_RM8: case IR_MOVSX_RM8:
                case IR_MOVSD_XM: case IR_MOVSS_XM: {
                    uint8_t mw = (op == IR_MOV_RM64 || op == IR_MOVSD_XM) ? 8u
                               : (op == IR_MOV_RM32 || op == IR_MOVSXD_RM || op == IR_MOVSS_XM) ? 4u
                               : ((op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16) ? 2u : 1u);
                    bool is_xmm = (op == IR_MOVSD_XM || op == IR_MOVSS_XM);
                    if (ctx.next_vn >= MAX_GVN_VNS && o.r2 == RBP && (int32_t)(int64_t)o.imm < 0 && sm.ht_ovf == 0u) {
                        int s = (wsc.idx_map[i] < SLOT_HT_CAP) ? (int)wsc.idx_map[i] : -1;
                        if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.ht_width[s] == mw) {
                            ctx.ensure_slot_ebb(s);
                            if (!sm.bb_slot_cvalid[s] && !(sm.stores(s) == 1u && wsc.sdef_epoch[s] == ctx.fn_epoch) && sm.slot_vn[s] == 0u) {
                                sm.slot_pend_st[s] = -1;
                                if (!is_xmm) {
                                    ctx.clobber_gp(o.r1);
                                    if (op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_z32(o.r1);
                                    if (op == IR_MOVSXD_RM || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                                        op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16) ctx.set_s32(o.r1);
                                } else {
                                    ctx.clobber_xmm(o.r1);
                                }
                                break;
                            }
                        }
                    }
                    fwd_handle_mem_load(ctx, o, i, b, mw, is_xmm, fl, allow_non_rbp_mem_opt);
                    break;
                }
                // Register moves & immediate loads
                case IR_MOV_RI64: {
                    if (o.imm == 0ULL) ctx.fl_valid = false;
                    ctx.set_gp_const(o.r1, o.imm);
                    break;
                }
                case IR_MOV_RI32: {
                    uint64_t v = (uint64_t)(uint32_t)o.imm;
                    if (v == 0ULL) ctx.fl_valid = false;
                    ctx.set_gp_const(o.r1, v);
                    break;
                }
                case IR_MOV_RR64: {
                    ctx.resolve_gp_src(o.r2);
                    if (o.r1 == o.r2) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; break; }
                    if (o.r1 == RSP || o.r1 == RBP) { if (o.r1 == RSP) ctx.stk_sp = 0; ctx.clobber_gp(o.r1); break; }
                    if (ctx.is_cval(o.r2)) {
                        uint64_t cv = sm.c_val[o.r2];
                        if (fits_i32(cv) && (cv != 0ULL || wsc.op_fl_live[i] == 0u)) {
                            o = {IR_MOV_RI64, o.r1, 0, fl, 0u, cv};
                            if (cv == 0ULL) ctx.fl_valid = false;
                            ctx.ir_chg = 1u;
                        }
                        ctx.set_gp_const(o.r1, cv);
                        break;
                    }
                    uint16_t svn = ctx.get_gp_vn(o.r2);
                    bool sz = ctx.is_z32(o.r2), ss = ctx.is_s32(o.r2);
                    int8_t root = (o.r2 != RSP && o.r2 != RBP) ? (int8_t)o.r2 : -1;
                    ctx.clobber_gp(o.r1);
                    if (sz) ctx.set_z32(o.r1);
                    if (ss) ctx.set_s32(o.r1);
                    if (root >= 0 && root != (int8_t)o.r1) ctx.set_copy(o.r1, (uint8_t)root);
                    ctx.bind_vn_to_reg(svn, o.r1);
                    break;
                }
                case IR_MOV_RR32: {
                    ctx.resolve_gp_src(o.r2);
                    if (o.r1 == o.r2 && ctx.is_z32(o.r1)) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; break; }
                    if (o.r1 == RSP || o.r1 == RBP) { if (o.r1 == RSP) ctx.stk_sp = 0; ctx.clobber_gp(o.r1); break; }
                    if (ctx.is_cval(o.r2)) {
                        uint64_t cv = (uint64_t)(uint32_t)sm.c_val[o.r2];
                        if (cv != 0ULL || wsc.op_fl_live[i] == 0u) {
                            o = {IR_MOV_RI32, o.r1, 0, fl, 0u, cv};
                            if (cv == 0ULL) ctx.fl_valid = false;
                            ctx.ir_chg = 1u;
                        }
                        ctx.set_gp_const(o.r1, cv);
                        break;
                    }
                    uint16_t svn = ctx.get_gp_vn(o.r2);
                    bool src_z32 = ctx.is_z32(o.r2);
                    bool hit = false;
                    uint16_t rvn = (src_z32 || !svn) ? svn : ctx.gvn_lookup_or_insert(GVN_ZEXT32, 0u, svn, 0u, 0ULL, 1u, 0u, hit);
                    int8_t root = (src_z32 && o.r2 != RSP && o.r2 != RBP) ? (int8_t)o.r2 : -1;
                    ctx.clobber_gp(o.r1);
                    ctx.set_z32(o.r1);
                    if (root >= 0 && root != (int8_t)o.r1) ctx.set_copy(o.r1, (uint8_t)root);
                    ctx.bind_vn_to_reg(rvn, o.r1);
                    break;
                }
                // Binary GP RR / RI / Shifts
                case IR_ADD_RR64: case IR_SUB_RR64: case IR_AND_RR64: case IR_OR_RR64: case IR_XOR_RR64: case IR_IMUL_RR64:
                case IR_ADD_RR32: case IR_SUB_RR32: case IR_AND_RR32: case IR_OR_RR32: case IR_XOR_RR32: case IR_IMUL_RR32: {
                    if (ctx.next_vn >= MAX_GVN_VNS && o.r1 < 16u && o.r2 < 16u &&
                        o.r1 != o.r2 && o.r1 != RSP && o.r1 != RBP) {
                        ctx.resolve_gp_src(o.r2);
                        if (!ctx.is_cval(o.r1) && !ctx.is_cval(o.r2) && o.r1 != o.r2) {
                            ctx.fl_valid = false;
                            ctx.add_cf_width = 0u;
                            ctx.clobber_gp(o.r1);
                            if (op == IR_ADD_RR32 || op == IR_SUB_RR32 || op == IR_AND_RR32 ||
                                op == IR_OR_RR32  || op == IR_XOR_RR32 || op == IR_IMUL_RR32) {
                                ctx.set_z32(o.r1);
                            }
                            break;
                        }
                    }
                    if (fwd_handle_bin_rr(ctx, ops, bs, i, fl, wsc.op_fl_live[i] == 0u)) {
                        op = o.op;
                        goto lbl_dispatch;
                    }
                    break;
                }
                case IR_ADD_RI64: case IR_SUB_RI64: case IR_AND_RI64: case IR_OR_RI64: case IR_XOR_RI64:
                case IR_ADD_RI32: case IR_SUB_RI32: case IR_AND_RI32: case IR_OR_RI32: case IR_XOR_RI32:
                case IR_IMUL_RRI64: case IR_IMUL_RRI32: {
                    if (o.r1 == RSP || o.r1 == RBP) {
                        if (o.r1 == RSP) ctx.stk_sp = 0;
                        ctx.fl_valid = false;
                        ctx.clobber_gp(o.r1);
                        break;
                    }
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_bin_ri_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i, fl, wsc.op_fl_live[i] == 0u);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if (dreg < 16u) ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                case IR_SHL_CL64: case IR_SHR_CL64: case IR_SAR_CL64:
                case IR_SHL_CL32: case IR_SHR_CL32: case IR_SAR_CL32:
                case IR_ROL_CL64: case IR_ROR_CL64: case IR_ROL_CL32: case IR_ROR_CL32:
                case IR_SHL_I64:  case IR_SHR_I64:  case IR_SAR_I64:
                case IR_SHL_I32:  case IR_SHR_I32:  case IR_SAR_I32:
                case IR_ROL_I64:  case IR_ROR_I64:  case IR_ROL_I32:  case IR_ROR_I32: {
                    if (ctx.next_vn >= MAX_GVN_VNS &&
                        (op == IR_ROL_I32 || op == IR_ROR_I32 || op == IR_SHL_I32 || op == IR_SHR_I32 || op == IR_SAR_I32) &&
                        o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && !ctx.is_cval(o.r1) && (o.r2 & 31u) != 0u) {
                        ctx.fl_valid = false;
                        ctx.clobber_gp(o.r1);
                        ctx.set_z32(o.r1);
                        break;
                    }
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_shifts_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, bs, i, fl, wsc.op_fl_live[i] == 0u);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if (dreg < 16u) {
                        if (r.pk & 4u) ctx.rdef_m |= (uint16_t)(1u << dreg);
                        else           ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    }
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                // Widening 64x64->128 multiply (`IR_MUL64` / `IR_IMUL64`) GVN tracking
                case IR_MUL64: case IR_IMUL64: {
                    FwdColdRet r = fwd_handle_mul64_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    ctx.rdef_m &= (uint16_t)~((1u << RAX) | (1u << RDX));
                    ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                // Branch / SETCC / CMOVCC
                case IR_JCC: {
                    if (ctx.fl_valid && o.r1 < 16u) {
                        bool taken = (((ctx.fl_cc_mask >> o.r1) & 1u) != 0u);
                        o = taken ? IrOp{IR_JMP, 0, 0, fl, 0u, o.imm}
                                  : IrOp{IR_NOP, 0, 0, fl, 0u, 0ULL};
                        ctx.cfg_chg = 1u;
                        ctx.ir_chg  = 1u;
                    }
                    ctx.npend = 0u;
                    break;
                }
                case IR_SETCC: {
                    if (ctx.fl_valid && o.r1 < 16u && o.r2 < 16u && o.r2 != RSP && o.r2 != RBP) {
                        uint64_t bit = ((ctx.fl_cc_mask >> o.r1) & 1u) ? 1ULL : 0ULL;
                        if (bit != 0ULL || wsc.op_fl_live[i] == 0u) {
                            o = {IR_MOV_RI32, o.r2, 0, fl, 0u, bit};
                            if (bit == 0ULL) ctx.fl_valid = false;
                            ctx.ir_chg = 1u;
                        }
                        ctx.set_gp_const(o.r2, bit);
                        break;
                    }
                    if (o.r2 < 16u) { ctx.clobber_gp(o.r2); ctx.set_z32(o.r2); ctx.set_s32(o.r2); }
                    break;
                }
                case IR_CMOVCC64: case IR_CMOVCC32: {
                    ctx.resolve_gp_src(o.r2);
                    bool is32 = (op == IR_CMOVCC32);
                    if (ctx.fl_valid && o.aux < 16u) {
                        bool taken = (((ctx.fl_cc_mask >> o.aux) & 1u) != 0u);
                        if (taken) {
                            if (!is32 && o.r1 == o.r2) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; break; }
                            o = {is32 ? IR_MOV_RR32 : IR_MOV_RR64, o.r1, o.r2, fl, 0u, 0ULL};
                            ctx.ir_chg = 1u;
                            op = o.op;
                            goto lbl_dispatch;
                        } else {
                            if (!is32 || ctx.is_z32(o.r1)) { o = {IR_NOP, 0, 0, fl, 0u, 0ULL}; ctx.ir_chg = 1u; break; }
                            o = {IR_MOV_RR32, o.r1, o.r1, fl, 0u, 0ULL};
                            ctx.ir_chg = 1u;
                            op = o.op;
                            goto lbl_dispatch;
                        }
                    } else {
                        ctx.clobber_gp(o.r1);
                        if (is32) ctx.set_z32(o.r1);
                        break;
                    }
                }
                // PUSH / POP value tracking
                case IR_PUSH: {
                    ctx.resolve_gp_src(o.r1);
                    uint16_t vn = ctx.get_gp_vn(o.r1);
                    if (ctx.stk_sp < FWD_STK_CAP) {
                        sm.stk_cvalid[ctx.stk_sp] = ctx.is_cval(o.r1) ? 1u : 0u;
                        sm.stk_cval[ctx.stk_sp]   = sm.c_val[o.r1];
                        sm.stk_zext32[ctx.stk_sp] = ctx.is_z32(o.r1) ? 1u : 0u;
                        sm.stk_sext32[ctx.stk_sp] = ctx.is_s32(o.r1) ? 1u : 0u;
                        sm.stk_vn[ctx.stk_sp]     = vn;
                        ctx.stk_sp++;
                    } else {
                        ctx.stk_sp = 0;
                    }
                    break;
                }
                case IR_POP: {
                    if (ctx.stk_sp > 0) {
                        ctx.stk_sp--;
                        if (o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                            ctx.clobber_gp(o.r1);
                            if (sm.stk_cvalid[ctx.stk_sp]) {
                                ctx.set_gp_const(o.r1, sm.stk_cval[ctx.stk_sp]);
                            } else {
                                if (sm.stk_zext32[ctx.stk_sp]) ctx.set_z32(o.r1);
                                if (sm.stk_sext32[ctx.stk_sp]) ctx.set_s32(o.r1);
                                ctx.bind_vn_to_reg(sm.stk_vn[ctx.stk_sp], o.r1);
                            }
                        }
                    } else {
                        ctx.clobber_gp(o.r1);
                    }
                    break;
                }
                // Extensions
                case IR_MOVSXD_RR: case IR_MOVSX_RR8: case IR_MOVZX_RR8:
                case IR_MOVSX_RR16: case IR_MOVZX_RR16: {
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_ext_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i, fl, wsc.op_fl_live[i] == 0u);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if (dreg < 16u) ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                // Compare & Test
                case IR_CMP_RR64: case IR_CMP_RR32: case IR_TEST_RR64: case IR_TEST_RR32: {
                    ctx.resolve_gp_src(o.r1);
                    ctx.resolve_gp_src(o.r2);
                    bool is64 = (op == IR_CMP_RR64 || op == IR_TEST_RR64);
                    bool is_cmp = (op == IR_CMP_RR64 || op == IR_CMP_RR32);
                    uint16_t v1 = ctx.get_gp_vn(o.r1);
                    uint16_t v2 = ctx.get_gp_vn(o.r2);
                    if (ctx.is_cval(o.r1) && ctx.is_cval(o.r2)) {
                        ctx.fl_valid = true;
                        ctx.fl_cc_mask = eval_cmp_test_cc(op, sm.c_val[o.r1], sm.c_val[o.r2]);
                        break;
                    }
                    if (is_cmp && (o.r1 == o.r2 || (v1 != 0u && v1 == v2))) {
                        ctx.fl_valid = true;
                        ctx.fl_cc_mask = eval_cmp_test_cc(op, 0ULL, 0ULL);
                        ctx.add_cf_width = 0u;
                        break;
                    }
                    // Redundant unsigned-carry CMP elimination right after `ADD`:
                    // For ALL unsigned W-bit A, B: `((A + B) mod 2^W < A) == ((A + B) mod 2^W < B) == CF(ADD A, B)`!
                    if (is_cmp && ctx.add_cf_width == (is64 ? 8u : 4u) && ctx.add_cf_sum_vn != 0u &&
                        v1 != 0u && v2 != 0u) {
                        bool dir_ok = (v1 == ctx.add_cf_sum_vn && (v2 == ctx.add_cf_op1_vn || v2 == ctx.add_cf_op2_vn));
                        bool rev_ok = !dir_ok && (v2 == ctx.add_cf_sum_vn && (v1 == ctx.add_cf_op1_vn || v1 == ctx.add_cf_op2_vn));
                        if (dir_ok || rev_ok) {
                            uint32_t k = i + 1u;
                            while (k < be && ops[k].op == IR_NOP && (ops[k].flags & 1u) == 0u) k++;
                            if (k < be && (ops[k].flags & 1u) == 0u && wsc.op_fl_live[k] == 0u) {
                                uint8_t kop = ops[k].op;
                                bool is_fl_cons = (kop == IR_SETCC || kop == IR_JCC || kop == IR_CMOVCC64 || kop == IR_CMOVCC32);
                                if (is_fl_cons) {
                                    uint8_t cc = (kop == IR_CMOVCC64 || kop == IR_CMOVCC32) ? (uint8_t)ops[k].aux : ops[k].r1;
                                    if (dir_ok && (cc == CC_B || cc == CC_AE)) {
                                        o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                                        ctx.ir_chg = 1u;
                                        break;
                                    }
                                    if (rev_ok && (cc == CC_A || cc == CC_BE)) {
                                        uint8_t new_cc = (cc == CC_A) ? CC_B : CC_AE;
                                        if (kop == IR_CMOVCC64 || kop == IR_CMOVCC32) ops[k].aux = new_cc;
                                        else ops[k].r1 = new_cc;
                                        o = {IR_NOP, 0, 0, fl, 0u, 0ULL};
                                        ctx.ir_chg = 1u;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if (is_cmp && ctx.is_cval(o.r2) && (!is64 || fits_i32(sm.c_val[o.r2]))) {
                        o = {is64 ? IR_CMP_RI64 : IR_CMP_RI32, o.r1, 0, o.flags, 0u, (uint64_t)(int64_t)(int32_t)sm.c_val[o.r2]};
                        ctx.ir_chg = 1u;
                    }
                    ctx.fl_valid = false;
                    ctx.add_cf_width = 0u;
                    break;
                }
                case IR_CMP_RI64: case IR_CMP_RI32: {
                    ctx.resolve_gp_src(o.r1);
                    if (ctx.is_cval(o.r1)) {
                        ctx.fl_valid = true;
                        ctx.fl_cc_mask = eval_cmp_test_cc(op, sm.c_val[o.r1], (uint64_t)(int64_t)(int32_t)o.imm);
                        break;
                    }
                    ctx.fl_valid = false;
                    break;
                }
                // Unary Integer Ops
                case IR_NEG64: case IR_NOT64: case IR_NEG32: case IR_NOT32:
                case IR_BSWAP32: case IR_BSWAP64: case IR_POPCNT32: case IR_POPCNT64: {
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_unary_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i, fl, wsc.op_fl_live[i] == 0u);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if (dreg < 16u) ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                // LEA / LEA_SIB / LEA_RIP_RELOC
                case IR_LEA: {
                    if (o.r1 == R11 && o.r2 == RBP) { ctx.clobber_gp(R11); break; }
                    if (o.r2 < 16u && o.r2 != RBP && o.r2 != RSP) ctx.resolve_gp_src(o.r2);
                    if (o.r2 < 16u) {
                        uint64_t disp64 = (uint64_t)(int64_t)(int32_t)o.imm;
                        if (ctx.is_cval(o.r2)) {
                            uint64_t res = sm.c_val[o.r2] + disp64;
                            if (res != 0ULL || wsc.op_fl_live[i] == 0u) {
                                o = {IR_MOV_RI64, o.r1, 0, fl, 0u, res};
                                if (res == 0ULL) ctx.fl_valid = false;
                                ctx.ir_chg = 1u;
                            }
                            ctx.set_gp_const(o.r1, res);
                            break;
                        }
                        uint16_t v1 = ctx.get_gp_vn(o.r2);
                        bool hit = false;
                        uint16_t rvn = v1 ? ctx.gvn_lookup_or_insert(GVN_ADD_IMM64, 0u, v1, 0u, disp64, 0u, 0u, hit) : 0u;
                        if (ctx.try_gvn_replace(o, i, o.r1, false, false, rvn, hit, false)) break;
                        ctx.clobber_gp(o.r1);
                        ctx.bind_vn_to_reg(rvn, o.r1);
                        break;
                    }
                    ctx.clobber_gp(o.r1);
                    break;
                }
                case IR_LEA_SIB: {
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_lea_sib_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i, fl, wsc.op_fl_live[i] == 0u);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if (dreg < 16u) ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                case IR_LEA_RIP_RELOC: {
                    bool hit = false;
                    uint16_t rvn = ctx.gvn_lookup_or_insert(GVN_LEA_RIP, o.r2, (uint16_t)(o.aux & 0xFFFFu), (uint16_t)(o.aux >> 16), o.imm, 0u, 0u, hit);
                    if (ctx.try_gvn_replace(o, i, o.r1, false, false, rvn, hit, false)) break;
                    ctx.clobber_gp(o.r1);
                    ctx.bind_vn_to_reg(rvn, o.r1);
                    break;
                }
                // SSE2 FP CopyProp & GVN
                case IR_MOVSD_RR: case IR_MOVSS_RR:
                case IR_ADDSD: case IR_SUBSD: case IR_MULSD: case IR_DIVSD:
                case IR_ADDSS: case IR_SUBSS: case IR_MULSS: case IR_DIVSS:
                case IR_CVTSS2SD: case IR_CVTSD2SS:
                case IR_CVTSI2SD64: case IR_CVTSI2SS64:
                case IR_MOVQ_XR: case IR_MOVD_XR:
                case IR_MOVQ_RX: case IR_MOVD_RX: case IR_CVTTSD2SI64: case IR_CVTTSS2SI64:
                case IR_UCOMISD: case IR_UCOMISS: {
                    uint8_t dreg = o.r1;
                    FwdColdRet r = fwd_handle_fp_noinline(
                        sm, wsc, ((uint32_t)ctx.gvn_epoch << 16) | (uint32_t)ctx.ebb_epoch,
                        ctx.next_vn, ctx.pack_m1(), ctx.pack_m2(), ops, i, fl);
                    ctx.next_vn = (uint16_t)(r.pk >> 16);
                    ctx.unpack_m(r.m1, r.m2);
                    if ((r.pk & 4u) && dreg < 16u) ctx.rdef_m &= (uint16_t)~(1u << dreg);
                    if (r.pk & 2u) ctx.fl_valid = false;
                    if (r.pk & 1u) ctx.ir_chg = 1u;
                    break;
                }
                default: {
                    // Barriers, Calls, Atomics, Divisions & Remaining Ops (uses precomputed `wsc.op_gd/xd/fl` -> ZERO `__noinline__` calls!)
                    if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_MFENCE ||
                        op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR ||
                        op == IR_REP_MOVSB || op == IR_REP_STOSB ||
                        op == IR_IDIV64 || op == IR_DIV64 || op == IR_IDIV32 || op == IR_DIV32 ||
                        op == IR_JMP || op == IR_RET || op == IR_LEAVE || op == IR_UD2)
                    {
                        ctx.npend = 0u;
                        if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_MFENCE ||
                            op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR ||
                            op == IR_REP_MOVSB || op == IR_REP_STOSB) {
                            ctx.mem_epoch++;
                            ctx.clear_mem_cache();
                            ctx.bump_esc_epoch();
                            ctx.bump_esc_pend_epoch();
                            ctx.stk_sp = 0;
                        }
                    }
                    if (wsc.op_fl[i] & 1u) { ctx.fl_valid = false; ctx.add_cf_width = 0u; }
                    uint16_t gd = wsc.op_gd[i], xd = wsc.op_xd[i];
                    if (gd & (1u << RSP)) ctx.stk_sp = 0;
                    while (gd != 0u) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); ctx.clobber_gp((uint8_t)r); }
                    while (xd != 0u) { int x = __ffs((uint32_t)xd) - 1; xd &= (uint16_t)(xd - 1u); ctx.clobber_xmm((uint8_t)x); }
                    break;
                }
                }
                // Maintain exact ADD-CF validity across any flag-modifying op (guarded on `add_cf_width != 0` -> skips global load on 98% of ops!)
                if (ctx.add_cf_width != 0u && o.op != IR_NOP && o.op != IR_ADD_RR64 && o.op != IR_ADD_RR32) {
                    if (o.op != orig_op) {
                        if (o.op != IR_MOV_RR64 && o.op != IR_MOV_RR32 &&
                            o.op != IR_MOVSXD_RR && o.op != IR_MOVZX_RR8 && o.op != IR_MOVSX_RR8 &&
                            o.op != IR_MOVZX_RR16 && o.op != IR_MOVSX_RR16 && o.op != IR_LEA && o.op != IR_LEA_SIB) {
                            ctx.add_cf_width = 0u;
                        }
                    } else if ((wsc.op_fl[i] & 1u) != 0u ||
                               ((o.op == IR_MOV_RI64 || o.op == IR_MOV_RI32) && o.imm == 0ULL)) {
                        ctx.add_cf_width = 0u;
                    }
                }
            }

            uint16_t nr_mask = (uint16_t)~((1u << RSP) | (1u << RBP));
            uint16_t cv_m = (uint16_t)(ctx.cval_m & nr_mask);
            uint16_t ctmp = cv_m;
            while (ctmp) {
                int r = __ffs((uint32_t)ctmp) - 1;
                ctmp &= (uint16_t)(ctmp - 1u);
                wsc.exit_cval[b][r] = sm.c_val[r];
            }
            wsc.exit_cvalid[b] = cv_m;
            wsc.exit_zext32[b] = (uint16_t)(ctx.z32_m & nr_mask);
            wsc.exit_sext32[b] = (uint16_t)(ctx.s32_m & nr_mask);
            wsc.bb_visited[b]  = 1u;
            prev_bb = (int16_t)b;
        }
        wsc.persist_gvn_epoch = ctx.gvn_epoch;
        cfg_chg = ctx.cfg_chg;
        ir_chg  = ctx.ir_chg;
    }

    out_cfg_changed = (__shfl_sync(0xFFFFFFFFu, cfg_chg, 0) != 0u);
    out_ir_changed  = (__shfl_sync(0xFFFFFFFFu, ir_chg, 0) != 0u);
}

// ============================================================
// Intra-BB Short PUSH/POP Elimination Peephole (32-lane warp-ballot filtered!)
// ============================================================
__device__ __noinline__ bool run_push_pop_elim(IrOp* ops, uint32_t n, uint32_t lane) {
    uint32_t chg = 0u;
    for (uint32_t base = 3u; base < n; base += 32u) {
        uint32_t idx_l = base + lane;
        bool is_push = false;
        if (idx_l < n) {
            const IrOp po = ops[idx_l];
            is_push = (po.op == IR_PUSH && po.r1 < 16u && po.r1 != RSP && (po.flags & 0x30u) == 0u);
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, is_push);
        if (m == 0u) continue;
        if (lane == 0u) {
            while (m) {
                int b = __ffs(m) - 1;
                m &= (m - 1u);
                uint32_t i = base + (uint32_t)b;
                const IrOp& po = ops[i];
                if (po.op != IR_PUSH || po.r1 >= 16u || po.r1 == RSP || (po.flags & 0x30u) != 0u) continue;
                uint8_t rs = po.r1;
                uint32_t mid_cnt = 0u;
                uint16_t mid_touch = 0u;
                bool ok = true;
                uint32_t j = i + 1u;
                for (; j < n && mid_cnt <= 8u; j++) {
                    const IrOp& mj = ops[j];
                    if (mj.flags & 1u) { ok = false; break; }
                    if (mj.op == IR_NOP) continue;
                    if (mj.op == IR_POP && (mj.flags & 0x30u) == 0u) break;
                    if (mj.op == IR_PUSH || mj.op == IR_JMP || mj.op == IR_JCC || mj.op == IR_RET ||
                        mj.op == IR_LEAVE || mj.op == IR_UD2 || mj.op == IR_CALL_SYM || mj.op == IR_CALL_R64 ||
                        mj.op == IR_INLINE_ASM || mj.op == IR_ASM_BARRIER || mj.op == IR_RAW_BYTES ||
                        mj.op == IR_REP_MOVSB || mj.op == IR_REP_STOSB) {
                        ok = false; break;
                    }
                    OpEffects ef = ir_op_reg_effects_lut(mj);
                    if ((ef.gu | ef.gd) & (1u << RSP)) { ok = false; break; }
                    mid_touch |= (uint16_t)(ef.gu | ef.gd);
                    mid_cnt++;
                }
                if (!ok || j >= n || ops[j].op != IR_POP) continue;
                uint8_t rd = ops[j].r1;
                if (rd >= 16u || rd == RSP || rd == RBP) continue;
                if ((mid_touch & (1u << rd)) != 0u) continue;

                uint8_t fl_i = (uint8_t)(ops[i].flags & 1u);
                ops[i] = (rd == rs) ? IrOp{IR_NOP, 0, 0, fl_i, 0u, 0ULL}
                                    : IrOp{IR_MOV_RR64, rd, rs, fl_i, 0u, 0ULL};
                ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                chg = 1u;
            }
        }
        __syncwarp();
    }
    return (__shfl_sync(0xFFFFFFFFu, chg, 0) != 0u);
}

// ============================================================
// Fallthrough-Jump Elimination, Jump Threading & Exact `IR_NOP` Compaction (32-lane parallel!)
// ============================================================
__device__ __noinline__ uint32_t compact_nops_and_thread_jumps(
    IrOp* ops, uint32_t n, uint32_t lane, CfgWorkerScratch& wsc, uint32_t* loc = nullptr)
{
    if (n < 4u || n > MAX_OPT_IR_OPS) return n;

    // 1. 32-lane parallel warp-ballot prefix sum into `wsc.idx_map[0..n]` + parallel scatter into `wsc.buf`!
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
        // 2. Remap all jump & label-LEA targets into compacted `[0..new_n)` indices (32-lane parallel)
        uint32_t my_ft_jmp = 0u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            uint8_t kop = wsc.buf[k].op;
            if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && wsc.buf[k].r2 == 255u)) {
                uint32_t t  = (uint32_t)wsc.buf[k].imm;
                uint32_t nt = (t <= n) ? (uint32_t)wsc.idx_map[t] : new_n;
                if (nt >= new_n) nt = new_n - 1u;
                wsc.buf[k].imm = (uint64_t)nt;
                if (kop == IR_JMP && nt == k + 1u) my_ft_jmp = 1u;
            }
        }
        __syncwarp();

        // 3. 4-hop jump threading + eliminate any fallthrough `JMP k+1` exposed by compaction!
        uint32_t has_ft = __any_sync(0xFFFFFFFFu, my_ft_jmp != 0u);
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
        // Second compact pass ONLY if a fallthrough `IR_JMP` was just turned into `IR_NOP` (rare, ~15 Kclk!)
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

// ============================================================
// Pre-Pass Kernel: Volatile Token Scanner (< 0.05 ms)
// ============================================================

__device__ inline uint8_t classify_volatile_token(
    const uint8_t* kinds, const int32_t* depths, uint32_t tok_start, uint32_t p)
{
    int32_t d = depths ? __ldg(depths + p) : 0;
    if (d <= 0) {
        uint8_t fl = TU_VOL_GLOBAL;
        uint32_t lim = (p > tok_start + 32u) ? (p - 32u) : tok_start;
        for (int32_t q = (int32_t)p - 1; q >= (int32_t)lim; q--) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
            if (k == TK_TYPEDEF) { fl |= TU_VOL_TYPE; break; }
        }
        return fl;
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
    if (open_brace < 0) return TU_VOL_TYPE;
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
        if (k == TK_STRUCT || k == TK_UNION) return TU_VOL_TYPE;
        if (k == TK_SEMI || k == TK_RBRACE || k == TK_LBRACE) break;
    }
    return 0u;
}

__device__ __forceinline__ bool is_pthread_spinlock_ident(const TokenStreamSoA& ts, uint32_t q) {
    if (!ts.d_src || !ts.d_off || !ts.d_len) return false;
    if (__ldg(ts.d_len + q) != 18u) return false;
    uint32_t off = __ldg(ts.d_off + q);
    if (off + 18u > ts.src_size) return false;
    const char* s = ts.d_src + off;
    static constexpr const char kName[19] = "pthread_spinlock_t";
    #pragma unroll
    for (int i = 0; i < 18; i++) {
        if (s[i] != kName[i]) return false;
    }
    return true;
}

__device__ __forceinline__ bool is_glibc_spinlock_typedef_vol(
    const TokenStreamSoA& ts, uint32_t t_s, uint32_t t_e, uint32_t p)
{
    return p > t_s && p + 3u < t_e &&
           (!ts.d_depth || __ldg(ts.d_depth + p) == 0) &&
           __ldg(ts.d_kind + p - 1u) == TK_TYPEDEF &&
           __ldg(ts.d_kind + p + 1u) == TK_INT_KW &&
           __ldg(ts.d_kind + p + 2u) == TK_IDENT &&
           __ldg(ts.d_kind + p + 3u) == TK_SEMI &&
           is_pthread_spinlock_ident(ts, p + 2u);
}

__global__ void k_scan_tu_volatile(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t blocks_per_tu,
    uint32_t* __restrict__ d_tu_vol_flags,
    uint32_t* __restrict__ d_pch_vol_flag)
{
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t tu_blocks = num_tus * blocks_per_tu;

    if (bid >= tu_blocks) {
        if (!pch_ts.d_kind || pch_ts.total_tokens == 0u) return;
        uint32_t sub = bid - tu_blocks;
        uint32_t stride = blocks_per_tu * blockDim.x;
        uint32_t my_fl = 0u;
        for (uint32_t p = sub * blockDim.x + tid; p < pch_ts.total_tokens; p += stride) {
            uint8_t k = __ldg(pch_ts.d_kind + p);
            if (k == TK_VOLATILE || k == TK_ATOMIC) {
                if (k == TK_VOLATILE && is_glibc_spinlock_typedef_vol(pch_ts, 0u, pch_ts.total_tokens, p)) continue;
                my_fl |= (uint32_t)classify_volatile_token(pch_ts.d_kind, pch_ts.d_depth, 0u, p);
                if (my_fl == (TU_VOL_TYPE | TU_VOL_GLOBAL)) break;
            } else if (k == TK_IDENT && pch_ts.d_len && __ldg(pch_ts.d_len + p) == 18u &&
                       is_pthread_spinlock_ident(pch_ts, p)) {
                if (!(p >= 3u && p + 1u < pch_ts.total_tokens &&
                      is_glibc_spinlock_typedef_vol(pch_ts, 0u, pch_ts.total_tokens, p - 2u))) {
                    my_fl |= TU_VOL_TYPE;
                    if (my_fl == (TU_VOL_TYPE | TU_VOL_GLOBAL)) break;
                }
            }
        }
        if (my_fl) atomicOr(d_pch_vol_flag, my_fl);
        return;
    }

    uint32_t t = bid / blocks_per_tu;
    uint32_t sub = bid % blocks_per_tu;
    if (t >= num_tus || !ts.d_kind) return;
    uint32_t fl = d_envs[t].compile_flags;
    if (cf_opt_level(fl) < 2u || (fl & CF_SYNTAX_ONLY) != 0u) return;

    const TuDesc td = d_tus[t];
    uint32_t t_s = td.tok_start;
    uint32_t t_e = td.tok_start + td.tok_count;
    if (t_e > ts.total_tokens) t_e = ts.total_tokens;
    uint32_t stride = blocks_per_tu * blockDim.x;

    uint32_t my_fl = 0u;
    for (uint32_t p = t_s + sub * blockDim.x + tid; p < t_e; p += stride) {
        uint8_t k = __ldg(ts.d_kind + p);
        if (k == TK_VOLATILE || k == TK_ATOMIC) {
            if (k == TK_VOLATILE && is_glibc_spinlock_typedef_vol(ts, t_s, t_e, p)) continue;
            my_fl |= (uint32_t)classify_volatile_token(ts.d_kind, ts.d_depth, t_s, p);
            if (my_fl == (TU_VOL_TYPE | TU_VOL_GLOBAL)) break;
        } else if (k == TK_IDENT && ts.d_len && __ldg(ts.d_len + p) == 18u &&
                   is_pthread_spinlock_ident(ts, p)) {
            if (!(p >= t_s + 3u && p + 1u < t_e &&
                  is_glibc_spinlock_typedef_vol(ts, t_s, t_e, p - 2u))) {
                my_fl |= TU_VOL_TYPE;
                if (my_fl == (TU_VOL_TYPE | TU_VOL_GLOBAL)) break;
            }
        }
    }
    if (my_fl) atomicOr(&d_tu_vol_flags[t], my_fl);
}

__device__ __noinline__ uint8_t detect_fn_has_volatile(
    const FuncJob& fj,
    const TuDesc& td,
    const TokenStreamSoA& ts,
    const TokenStreamSoA& pch_ts,
    const IrOp* ops,
    uint32_t n,
    uint8_t tu_vol_fl,
    uint32_t lane)
{
    uint32_t my_body_vol = 0u;
    uint32_t my_glob_vol = 0u;
    bool in_pch = (fj.body_start & 0x80000000u) != 0u;
    const TokenStreamSoA& fts = in_pch ? pch_ts : ts;

    if (fts.d_kind && fts.total_tokens > 0u) {
        uint32_t b_start = fj.body_start & 0x7FFFFFFFu;
        uint32_t b_end   = fj.body_end   & 0x7FFFFFFFu;
        uint32_t min_tok = in_pch ? 0u : td.tok_start;
        if (b_start < fts.total_tokens) {
            if (b_end >= fts.total_tokens) b_end = fts.total_tokens - 1u;
            if (lane == 0u) {
                uint32_t sig_lim = (b_start > min_tok + 128u) ? (b_start - 128u) : min_tok;
                for (int32_t p = (int32_t)b_start - 1; p >= (int32_t)sig_lim; p--) {
                    uint8_t k = __ldg(fts.d_kind + p);
                    if (k == TK_SEMI || k == TK_RBRACE) break;
                    if (k == TK_VOLATILE || k == TK_ATOMIC) { my_body_vol = 1u; break; }
                }
            }
            for (uint32_t p = b_start + lane; p <= b_end; p += 32u) {
                uint8_t k = __ldg(fts.d_kind + p);
                if (k == TK_VOLATILE || k == TK_ATOMIC) { my_body_vol = 1u; break; }
            }
        }
    }

    if ((tu_vol_fl & TU_VOL_GLOBAL) != 0u) {
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            if ((o.op == IR_LEA_RIP_RELOC && o.r2 != REL_RODATA) ||
                o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S) {
                my_glob_vol = 1u;
                break;
            }
        }
    }

    uint8_t res = 0u;
    if (__any_sync(0xFFFFFFFFu, my_body_vol != 0u) != 0) res |= 1u;
    if (__any_sync(0xFFFFFFFFu, my_glob_vol != 0u) != 0) res |= 2u;
    return res;
}

// ============================================================
// Constant-State Jump Threading (Sub-pass A: -O2+, zero bloat)
// & DFA Switch-in-Loop Jump Threading (Sub-pass B: -O3, non--Os)
// ============================================================
__device__ __noinline__ bool eval_pure_switch_tree_lane0(
    const IrOp* ops, uint32_t n, uint32_t start_k, uint64_t init_rax,
    uint32_t& out_tgt, bool& out_clob_rcx)
{
    uint32_t k = start_k;
    uint64_t rax = init_rax;
    uint64_t rcx = 0ULL;
    bool rcx_valid = false;
    bool fl_valid  = false;
    uint16_t cc_mask = 0u;
    bool did_cmp   = false;
    out_clob_rcx   = false;

    for (int step = 0; step < 36 && k < n; step++) {
        const IrOp& o = ops[k];
        uint8_t op = o.op;
        if (op == IR_NOP) { k++; continue; }
        if ((o.flags & 0x30u) != 0u) break;
        if (op == IR_MOV_RR32 && o.r1 == RCX && o.r2 == RAX) {
            rcx = (uint64_t)(uint32_t)rax; rcx_valid = true; out_clob_rcx = true; k++; continue;
        }
        if (op == IR_MOV_RR64 && o.r1 == RCX && o.r2 == RAX) {
            rcx = rax; rcx_valid = true; out_clob_rcx = true; k++; continue;
        }
        if (op == IR_SUB_RI32 && o.r1 == RCX && rcx_valid) {
            rcx = (uint64_t)(uint32_t)((uint32_t)rcx - (uint32_t)(int32_t)o.imm);
            fl_valid = false; k++; continue;
        }
        if (op == IR_SUB_RI64 && o.r1 == RCX && rcx_valid) {
            rcx = rcx - (uint64_t)(int64_t)(int32_t)o.imm;
            fl_valid = false; k++; continue;
        }
        if ((op == IR_CMP_RI32 || op == IR_CMP_RI64) &&
            (o.r1 == RAX || (o.r1 == RCX && rcx_valid))) {
            uint64_t lhs_v = (o.r1 == RAX) ? rax : rcx;
            cc_mask = eval_cmp_test_cc(op, lhs_v, (uint64_t)(int64_t)(int32_t)o.imm);
            fl_valid = true; did_cmp = true; k++; continue;
        }
        if (op == IR_JCC && fl_valid && o.r1 < 16u) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt >= n) return false;
            bool taken = (((cc_mask >> o.r1) & 1u) != 0u);
            k = taken ? tgt : (k + 1u);
            continue;
        }
        if (op == IR_JMP) {
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt >= n || tgt == k) return false;
            k = tgt;
            continue;
        }
        // Reached first non-switch-dispatch op!
        if (!did_cmp) return false;
        out_tgt = k;
        return true;
    }
    return false;
}

__device__ __noinline__ int bb_const_write_to_slot_lane0(
    const IrOp* ops, uint32_t bs, uint32_t be, int32_t slot_disp, uint64_t& out_val)
{
    // Returns: 0 = PASS_THROUGH (never writes slot), 1 = CONST (out_val set), 2 = VARYING
    uint64_t cv[16];
    uint8_t  valid[16];
    for (int r = 0; r < 16; r++) { cv[r] = 0ULL; valid[r] = 0u; }
    int res = 0;
    for (uint32_t i = bs; i < be; i++) {
        const IrOp& o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP) continue;
        if ((op == IR_MOV_MR32 || op == IR_MOV_MR64) && o.r1 == RBP &&
            (int32_t)(int64_t)o.imm == slot_disp && (o.flags & 0x30u) == 0u) {
            if (o.r2 < 16u && valid[o.r2]) {
                res = 1;
                out_val = (op == IR_MOV_MR32) ? (uint64_t)(uint32_t)cv[o.r2] : cv[o.r2];
            } else {
                res = 2;
            }
            continue;
        }
        if (op == IR_MOV_RI64 && o.r1 < 16u) {
            cv[o.r1] = o.imm; valid[o.r1] = 1u;
        } else if (op == IR_MOV_RI32 && o.r1 < 16u) {
            cv[o.r1] = (uint64_t)(uint32_t)o.imm; valid[o.r1] = 1u;
        } else if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u) {
            cv[o.r1] = 0ULL; valid[o.r1] = 1u;
        } else if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u) {
            cv[o.r1] = cv[o.r2]; valid[o.r1] = valid[o.r2];
        } else if (op == IR_MOV_RR32 && o.r1 < 16u && o.r2 < 16u) {
            cv[o.r1] = (uint64_t)(uint32_t)cv[o.r2]; valid[o.r1] = valid[o.r2];
        } else {
            OpEffects ef = ir_op_reg_effects_lut(o);
            uint16_t gd = ef.gd;
            while (gd) { int r = __ffs((uint32_t)gd) - 1; gd &= (uint16_t)(gd - 1u); valid[r] = 0u; }
        }
    }
    return res;
}

__device__ __noinline__ uint32_t run_dfa_jump_threading_lane0(
    IrOp* ops, uint32_t n, uint32_t num_bbs, bool is_o3,
    const CfgWarpSmem& sm, CfgWorkerScratch& wsc,
    bool& out_grew_in_buf, bool& out_changed)
{
    out_grew_in_buf = false;
    out_changed     = false;
    if (num_bbs < 4u || num_bbs > MAX_CFG_BBS || sm.ht_ovf != 0u) return n;

    // ---- Sub-pass A: Direct Constant-State Jump Threading (-O2+, zero code growth!) ----
    // If BB `b` sets clean slot `s = K` and ends in `IR_JMP D`, where `D` starts by loading `s` into `RAX`
    // and runs a pure switch/cmp decision tree reaching `T` with RAX/RCX/EFLAGS dead at `T`, redirect `JMP D` -> `JMP T`!
    for (uint32_t b = 0u; b < num_bbs; b++) {
        if (!wsc.reach[b] || wsc.succ0[b] < 0 || wsc.succ1[b] >= 0) continue;
        uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
        int32_t jmp_i = -1;
        for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
            if (ops[k].op != IR_NOP) { jmp_i = k; break; }
        }
        if (jmp_i < 0 || ops[jmp_i].op != IR_JMP) continue;
        uint32_t d_idx = (uint32_t)ops[jmp_i].imm;
        if (d_idx >= n) continue;
        while (d_idx < n && ops[d_idx].op == IR_NOP) d_idx++;
        if (d_idx >= n) continue;

        const IrOp& ld = ops[d_idx];
        if ((ld.op != IR_MOV_RM64 && ld.op != IR_MOV_RM32 && ld.op != IR_MOVSXD_RM) ||
            ld.r1 != RAX || ld.r2 != RBP || (ld.flags & 0x30u) != 0u) continue;
        int32_t sdisp = (int32_t)(int64_t)ld.imm;
        int sidx = slot_ht_find(sm, sdisp);
        if (sidx < 0 || (sm.ht_flags[sidx] & 1u) != 0u) continue;

        uint64_t kval = 0ULL;
        if (bb_const_write_to_slot_lane0(ops, bs, be, sdisp, kval) != 1) continue;
        uint64_t ext_v = apply_load_ext(ld.op, kval);
        uint32_t tgt = 0u;
        bool clob_rcx = false;
        if (!eval_pure_switch_tree_lane0(ops, n, d_idx + 1u, ext_v, tgt, clob_rcx)) continue;
        if (tgt >= n || tgt == d_idx) continue;
        uint8_t tbb = wsc.bb_of[tgt];
        if (tgt != wsc.bb_start[tbb]) continue;
        if ((sm.in_gp[tbb] & (uint16_t)(1u << RAX)) != 0u) continue;
        if (clob_rcx && (sm.in_gp[tbb] & (uint16_t)(1u << RCX)) != 0u) continue;
        if (sm.in_fl[tbb] != 0u) continue;

        ops[jmp_i].imm = (uint64_t)tgt;
        out_changed = true;
    }
    if (out_changed) return n; // Let CFG rebuild & clean up before Sub-pass B!

    // ---- Sub-pass B: DFA Switch-in-Loop Jump Threading (-O3, non--Os, n <= 4096) ----
    if (!is_o3 || n > 4096u || num_bbs < 6u) return n;

    // Search for a loop header feeding a switch decision tree on a clean local slot `mode_slot`!
    for (uint32_t h_disp = 1u; h_disp < num_bbs; h_disp++) {
        if (!wsc.reach[h_disp]) continue;
        uint32_t hds = wsc.bb_start[h_disp], hde = wsc.bb_end[h_disp];

        // Find last 1 or 2 live ops in h_disp: `[load mode_slot -> RAX]` followed by optional `IR_JMP D`
        int32_t last_i = -1, prev_i = -1;
        for (int32_t k = (int32_t)hde - 1; k >= (int32_t)hds; k--) {
            if (ops[k].op != IR_NOP) {
                if (last_i < 0) last_i = k;
                else { prev_i = k; break; }
            }
        }
        if (last_i < 0) continue;
        uint32_t d_start = 0u;
        int32_t  load_i  = -1;
        if (ops[last_i].op == IR_JMP) {
            if (prev_i < 0) continue;
            load_i  = prev_i;
            d_start = (uint32_t)ops[last_i].imm;
        } else {
            load_i  = last_i;
            d_start = hde;
        }
        if (d_start >= n) continue;
        while (d_start < n && ops[d_start].op == IR_NOP) d_start++;
        if (d_start >= n) continue;

        const IrOp& ld = ops[load_i];
        if ((ld.op != IR_MOV_RM64 && ld.op != IR_MOV_RM32 && ld.op != IR_MOVSXD_RM) ||
            ld.r1 != RAX || ld.r2 != RBP || (ld.flags & 0x30u) != 0u) continue;
        int32_t mode_disp = (int32_t)(int64_t)ld.imm;
        int ms = slot_ht_find(sm, mode_disp);
        if (ms < 0 || (sm.ht_flags[ms] & (1u | 8u)) != 0u) continue;

        // First op of D must look like a switch decision tree on RAX
        uint8_t d0_op = ops[d_start].op;
        if (!((d0_op == IR_CMP_RI32 || d0_op == IR_CMP_RI64) && ops[d_start].r1 == RAX) &&
            !((d0_op == IR_MOV_RR32 || d0_op == IR_MOV_RR64) && ops[d_start].r1 == RCX && ops[d_start].r2 == RAX)) {
            continue;
        }

        // Check if h_disp is preceded by a loop-exit check BB `h_cond` (`sole_pred[h_disp] == h_cond`,
        // `h_cond` falls through to `h_disp` and conditionally exits via `JCC exit_bb`)
        int32_t h_cond = -1;
        uint32_t hdr_bb = h_disp;
        if (wsc.sole_pred[h_disp] >= 0) {
            uint32_t cand_hc = (uint32_t)wsc.sole_pred[h_disp];
            if (cand_hc + 1u == h_disp && wsc.succ0[cand_hc] == (int16_t)h_disp && wsc.succ1[cand_hc] >= 0) {
                h_cond = (int32_t)cand_hc;
                hdr_bb = cand_hc;
            }
        }

        // Look for a single loop backedge latch BB `l_latch` (`succ0 == hdr_bb`, `succ1 == -1`, `in_deg >= 2`)
        int32_t l_latch = -1;
        uint16_t hps = wsc.pred_off[hdr_bb], hpe = wsc.pred_off[hdr_bb + 1u];
        for (uint16_t pi = hps; pi < hpe; pi++) {
            uint8_t p = wsc.pred_list[pi];
            if (p != hdr_bb && p != h_disp && dom_test(wsc, p, (uint8_t)hdr_bb) &&
                wsc.succ0[p] == (int16_t)hdr_bb && wsc.succ1[p] < 0 && wsc.in_deg[p] >= 2u) {
                if (l_latch < 0) l_latch = (int32_t)p;
                else { l_latch = -2; break; }
            }
        }
        if (l_latch < 0) continue; // Only thread structured switch-in-loop DFAs with a clean latch!

        // Validate purity and compactness of `l_latch`, `h_cond` (if present), and `h_disp[..load_i)`
        auto check_pure_region = [&](uint32_t s_i, uint32_t e_i, bool allow_exit_jcc, uint32_t& out_cnt) -> bool {
            uint32_t cnt = 0u;
            for (uint32_t k = s_i; k < e_i; k++) {
                const IrOp& o = ops[k];
                uint8_t op = o.op;
                if (op == IR_NOP) continue;
                if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_RET || op == IR_LEAVE ||
                    op == IR_UD2 || op == IR_CLABEL || op == IR_PUSH || op == IR_POP ||
                    op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
                    op == IR_REP_MOVSB || op == IR_REP_STOSB || op == IR_JMP) {
                    return false;
                }
                if (op == IR_JCC) {
                    if (!allow_exit_jcc || k + 1u != e_i) return false;
                    uint32_t jt = (uint32_t)o.imm;
                    if (jt >= n) return false;
                    uint8_t jbb = wsc.bb_of[jt];
                    if (jbb == (uint8_t)l_latch || jbb == (uint8_t)hdr_bb || jbb == (uint8_t)h_disp) return false;
                }
                uint8_t mw = 0u; bool mx = false;
                if (is_mem_store_op(op, mw, mx) && o.r1 == RBP && (int32_t)(int64_t)o.imm == mode_disp) return false;
                cnt++;
            }
            out_cnt = cnt;
            return true;
        };

        // Find latch's trailing JMP hdr_bb
        uint32_t ls = wsc.bb_start[l_latch], le = wsc.bb_end[l_latch];
        int32_t latch_jmp = -1;
        for (int32_t k = (int32_t)le - 1; k >= (int32_t)ls; k--) {
            if (ops[k].op != IR_NOP) { latch_jmp = k; break; }
        }
        if (latch_jmp < 0 || ops[latch_jmp].op != IR_JMP) continue;

        uint32_t cnt_latch = 0u, cnt_hcond = 0u, cnt_hdisp = 0u;
        if (!check_pure_region(ls, (uint32_t)latch_jmp, false, cnt_latch) || cnt_latch > 10u) continue;
        if (h_cond >= 0) {
            if (!check_pure_region(wsc.bb_start[h_cond], wsc.bb_end[h_cond], true, cnt_hcond) || cnt_hcond > 10u) continue;
        }
        if (!check_pure_region(hds, (uint32_t)load_i, false, cnt_hdisp) || cnt_hdisp > 12u) continue;
        uint32_t stub_len = cnt_latch + cnt_hcond + cnt_hdisp + 1u; // +1 for final IR_JMP case_tgt
        if (stub_len > 22u) continue;

        // Collect all distinct constant values written to `mode_disp` anywhere in the function (<= 16)
        uint64_t state_vals[16];
        uint32_t state_tgts[16];
        uint32_t nstates = 0u;
        for (uint32_t b = 0u; b < num_bbs && nstates < 16u; b++) {
            if (!wsc.reach[b]) continue;
            uint64_t kv = 0ULL;
            if (bb_const_write_to_slot_lane0(ops, wsc.bb_start[b], wsc.bb_end[b], mode_disp, kv) == 1) {
                uint64_t ev = apply_load_ext(ld.op, kv);
                bool dup = false;
                for (uint32_t s = 0u; s < nstates; s++) {
                    if (state_vals[s] == ev) { dup = true; break; }
                }
                if (!dup) state_vals[nstates++] = ev;
            }
        }
        if (nstates < 3u) continue;

        // Symbolically evaluate switch tree `D` for each state value!
        bool states_ok = true;
        uint32_t valid_states = 0u;
        for (uint32_t s = 0u; s < nstates; s++) {
            uint32_t tgt = 0u;
            bool clob_rcx = false;
            if (!eval_pure_switch_tree_lane0(ops, n, d_start, state_vals[s], tgt, clob_rcx) || tgt >= n) {
                states_ok = false; break;
            }
            uint8_t tbb = wsc.bb_of[tgt];
            if (tgt != wsc.bb_start[tbb] || tbb == (uint8_t)l_latch || tbb == (uint8_t)hdr_bb || tbb == (uint8_t)h_disp) {
                states_ok = false; break;
            }
            if ((sm.in_gp[tbb] & (uint16_t)(1u << RAX)) != 0u ||
                (clob_rcx && (sm.in_gp[tbb] & (uint16_t)(1u << RCX)) != 0u) ||
                sm.in_fl[tbb] != 0u) {
                states_ok = false; break;
            }
            state_tgts[s] = tgt;
            valid_states++;
        }
        if (!states_ok || valid_states < 3u) continue;

        // Identify all pure switch-tree BBs `in_d[b]` reachable from `d_start`
        uint8_t in_d[MAX_CFG_BBS];
        for (uint32_t b = 0u; b < num_bbs; b++) in_d[b] = 0u;
        uint8_t dq[64];
        uint32_t dqh = 0u, dqt = 0u;
        uint8_t d0_bb = wsc.bb_of[d_start];
        auto is_switch_tree_bb = [&](uint8_t bb) -> bool {
            uint32_t s = wsc.bb_start[bb], e = wsc.bb_end[bb];
            bool has_cmp = false, has_jcc = false;
            for (uint32_t k = s; k < e; k++) {
                const IrOp& o = ops[k];
                uint8_t op = o.op;
                if (op == IR_NOP) continue;
                if ((op == IR_CMP_RI32 || op == IR_CMP_RI64) && (o.r1 == RAX || o.r1 == RCX)) { has_cmp = true; continue; }
                if ((op == IR_MOV_RR32 || op == IR_MOV_RR64) && o.r1 == RCX && o.r2 == RAX) continue;
                if ((op == IR_SUB_RI32 || op == IR_SUB_RI64) && o.r1 == RCX) continue;
                if (op == IR_JCC) { has_jcc = true; continue; }
                if (op == IR_JMP) continue;
                return false;
            }
            return has_cmp || has_jcc;
        };
        if (is_switch_tree_bb(d0_bb)) {
            in_d[d0_bb] = 1u;
            dq[dqt++] = d0_bb;
        }
        while (dqh < dqt && dqt < 64u) {
            uint8_t u = dq[dqh++];
            int16_t s0 = wsc.succ0[u], s1 = wsc.succ1[u];
            if (s0 >= 0 && !in_d[s0] && is_switch_tree_bb((uint8_t)s0)) { in_d[s0] = 1u; if (dqt < 64u) dq[dqt++] = (uint8_t)s0; }
            if (s1 >= 0 && !in_d[s1] && is_switch_tree_bb((uint8_t)s1)) { in_d[s1] = 1u; if (dqt < 64u) dq[dqt++] = (uint8_t)s1; }
        }

        // Exact forward constant-state dataflow over `num_bbs`!
        // Lattice: -1 = UNDEF, 0..15 = exact state index, -2 = VARYING
        int8_t bb_wr[MAX_CFG_BBS];
        int8_t in_st[MAX_CFG_BBS];
        int8_t out_st[MAX_CFG_BBS];
        for (uint32_t b = 0u; b < num_bbs; b++) {
            in_st[b]  = (b == 0u) ? (int8_t)-2 : (int8_t)-1;
            out_st[b] = -1;
            if (!wsc.reach[b]) { bb_wr[b] = -2; continue; }
            uint64_t kv = 0ULL;
            int wr = bb_const_write_to_slot_lane0(ops, wsc.bb_start[b], wsc.bb_end[b], mode_disp, kv);
            if (wr == 0) {
                bb_wr[b] = -3; // PASS_THROUGH
            } else if (wr == 1) {
                uint64_t ev = apply_load_ext(ld.op, kv);
                int8_t found = -2;
                for (uint32_t s = 0u; s < nstates; s++) {
                    if (state_vals[s] == ev) { found = (int8_t)s; break; }
                }
                bb_wr[b] = found;
            } else {
                bb_wr[b] = -2;
            }
        }
        auto meet_st = [](int8_t a, int8_t b2) -> int8_t {
            if (a == -1) return b2;
            if (b2 == -1) return a;
            return (a == b2) ? a : (int8_t)-2;
        };
        // Helper: if switch-tree BB `u` tests `CMP_RI32/64 RAX, K_val; JCC CC_E/CC_NE, tgt`, return exact state index on edge `(u -> s)`!
        auto switch_edge_state = [&](uint8_t u, uint8_t s) -> int8_t {
            uint32_t us = wsc.bb_start[u], ue = wsc.bb_end[u];
            int32_t j_i = -1, c_i = -1;
            for (int32_t k = (int32_t)ue - 1; k >= (int32_t)us; k--) {
                if (ops[k].op != IR_NOP) {
                    if (j_i < 0) j_i = k;
                    else { c_i = k; break; }
                }
            }
            if (j_i >= 0 && c_i >= 0 && ops[j_i].op == IR_JCC &&
                (ops[c_i].op == IR_CMP_RI32 || ops[c_i].op == IR_CMP_RI64) && ops[c_i].r1 == RAX) {
                uint64_t cmp_v = (ops[c_i].op == IR_CMP_RI32)
                    ? (uint64_t)(uint32_t)(int32_t)ops[c_i].imm
                    : (uint64_t)(int64_t)(int32_t)ops[c_i].imm;
                cmp_v = apply_load_ext(ld.op, cmp_v);
                uint32_t jt = (uint32_t)ops[j_i].imm;
                uint8_t jbb = (jt < n) ? wsc.bb_of[jt] : 255u;
                bool matches_eq = (ops[j_i].r1 == CC_E && s == jbb) ||
                                  (ops[j_i].r1 == CC_NE && s != jbb && (int16_t)s == wsc.succ0[u]);
                if (matches_eq) {
                    for (uint32_t k = 0u; k < nstates; k++) {
                        if (state_vals[k] == cmp_v) return (int8_t)k;
                    }
                }
            }
            return -2;
        };

        for (int iter = 0; iter < 16; iter++) {
            bool chg = false;
            for (uint32_t b = 0u; b < num_bbs; b++) {
                if (!wsc.reach[b]) continue;
                int8_t os = (bb_wr[b] == -3) ? in_st[b] : bb_wr[b];
                out_st[b] = os;
                if (os == -1 && !in_d[b]) continue;
                int16_t succs[2] = {wsc.succ0[b], wsc.succ1[b]};
                for (int si = 0; si < 2; si++) {
                    int16_t s = succs[si];
                    if (s < 0 || !wsc.reach[s]) continue;
                    int8_t ev = os;
                    if (in_d[b] && !in_d[s]) ev = switch_edge_state((uint8_t)b, (uint8_t)s);
                    int8_t ns = meet_st(in_st[s], ev);
                    if (ns != in_st[s]) { in_st[s] = ns; chg = true; }
                }
            }
            if (!chg) break;
        }

        // Count how many distinct states have explicit JMP/JCC edges into `l_latch`!
        uint8_t state_used[16];
        for (uint32_t s = 0u; s < nstates; s++) state_used[s] = 0u;
        uint32_t latch_start_idx = wsc.bb_start[l_latch];
        uint32_t n_edges = 0u;
        for (uint32_t b = 0u; b < num_bbs; b++) {
            if (!wsc.reach[b] || in_d[b] || b == (uint32_t)l_latch || b == hdr_bb || b == h_disp) continue;
            if (out_st[b] < 0 || (uint32_t)out_st[b] >= nstates) continue;
            uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
            for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
                uint8_t kop = ops[k].op;
                if (kop == IR_NOP) continue;
                if ((kop == IR_JMP || kop == IR_JCC) && (uint32_t)ops[k].imm == latch_start_idx) {
                    state_used[out_st[b]] = 1u;
                    n_edges++;
                }
                break;
            }
        }
        uint32_t n_used_states = 0u;
        for (uint32_t s = 0u; s < nstates; s++) n_used_states += state_used[s];
        if (n_edges < 2u || n_used_states == 0u) continue;
        uint32_t new_n = n + n_used_states * stub_len;
        if (new_n > MAX_OPT_IR_OPS) continue;

        // Materialize in `wsc.buf[0..new_n)`!
        for (uint32_t k = 0u; k < n; k++) wsc.buf[k] = ops[k];
        uint32_t stub_addr[16];
        uint32_t wp = n;
        for (uint32_t s = 0u; s < nstates; s++) {
            if (!state_used[s]) { stub_addr[s] = UINT32_MAX; continue; }
            stub_addr[s] = wp;
            for (uint32_t k = ls; k < (uint32_t)latch_jmp; k++) {
                if (ops[k].op == IR_NOP) continue;
                IrOp cp = ops[k]; cp.flags &= 0x30u;
                wsc.buf[wp++] = cp;
            }
            if (h_cond >= 0) {
                for (uint32_t k = wsc.bb_start[h_cond]; k < wsc.bb_end[h_cond]; k++) {
                    if (ops[k].op == IR_NOP) continue;
                    IrOp cp = ops[k]; cp.flags &= 0x30u;
                    wsc.buf[wp++] = cp;
                }
            }
            for (uint32_t k = hds; k < (uint32_t)load_i; k++) {
                if (ops[k].op == IR_NOP) continue;
                IrOp cp = ops[k]; cp.flags &= 0x30u;
                wsc.buf[wp++] = cp;
            }
            wsc.buf[wp++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)state_tgts[s]};
        }
        // Redirect all proven-state explicit JMP/JCC edges targeting `l_latch` -> `stub_addr[out_st[b]]`!
        for (uint32_t b = 0u; b < num_bbs; b++) {
            if (!wsc.reach[b] || in_d[b] || b == (uint32_t)l_latch || b == hdr_bb || b == h_disp) continue;
            if (out_st[b] < 0 || (uint32_t)out_st[b] >= nstates) continue;
            uint32_t sa = stub_addr[out_st[b]];
            if (sa == UINT32_MAX) continue;
            uint32_t bs = wsc.bb_start[b], be = wsc.bb_end[b];
            for (int32_t k = (int32_t)be - 1; k >= (int32_t)bs; k--) {
                uint8_t kop = wsc.buf[k].op;
                if (kop == IR_NOP) continue;
                if ((kop == IR_JMP || kop == IR_JCC) && (uint32_t)wsc.buf[k].imm == latch_start_idx) {
                    wsc.buf[k].imm = (uint64_t)sa;
                }
                break;
            }
        }
        out_grew_in_buf = true;
        out_changed     = true;
        return wp;
    }

    return n;
}

// ============================================================
// Main GPU-Parallel CFG Dataflow, GVN & DSE Kernel (1 Warp / Function)
// ============================================================
__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_ir_opt_cfg(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuDesc* __restrict__ d_tus,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    const uint32_t* __restrict__ d_tu_vol_flags,
    const uint32_t* __restrict__ d_pch_vol_flag,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    CfgWorkerScratch* __restrict__ d_wscratch,
    uint32_t fast_o3,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ CfgWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    CfgWarpSmem& sm       = s_smem[wid_blk];
    CfgWorkerScratch& wsc = d_wscratch[g_wid];
    uint8_t pch_vfl       = d_pch_vol_flag ? (uint8_t)(*d_pch_vol_flag) : 0u;
    const bool use_fast   = (fast_o3 != 0u);

    // One-time per-warp epoch table initialization
    for (uint32_t i = lane; i < GVN_HT_CAP; i += 32u)  wsc.gvn_ht[i].meta = 0u;
    for (uint32_t i = lane; i < SLOT_HT_CAP; i += 32u) wsc.sdef_epoch[i]   = 0u;
    if (lane == 0u) {
        wsc.persist_gvn_epoch = 0u;
        wsc.persist_fn_epoch  = 0u;
    }
    __syncwarp();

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
        uint32_t n = orig_n;
        if (n < 4u || n > MAX_OPT_IR_OPS) continue;
        uint32_t cur_ir_off = fm.ir_off;
        IrOp* ops = d_ir_arena + cur_ir_off;

        if (func_has_opt_hazards(ops, n, env, lane)) continue;

        uint8_t tu_vfl = (uint8_t)d_tu_vol_flags[fj.tu_id];
        if (env.pch_src != nullptr || (fj.body_start & 0x80000000u) != 0u) {
            tu_vfl |= pch_vfl;
        }
        uint8_t fn_vol_fl = detect_fn_has_volatile(fj, d_tus[fj.tu_id], ts, pch_ts, ops, n, tu_vfl, lane);
        bool fn_vol = (fn_vol_fl != 0u);
        bool allow_non_rbp_mem_opt = ((tu_vfl & TU_VOL_TYPE) == 0u) && !fn_vol;
        bool allow_rbp_local_opt   = ((tu_vfl & TU_VOL_TYPE) == 0u) && ((fn_vol_fl & 1u) == 0u);
        bool allow_strict_alias    = ((cfl & CF_NO_STRICT_ALIASING) == 0u);
        if (lane == 0u && ops[0].op == IR_PUSH && ops[0].r1 == RBP) {
            ops[0].aux = allow_non_rbp_mem_opt ? 0x5A01u : (allow_rbp_local_opt ? 0x5A02u : 0u);
        }
        __syncwarp();

        bool targets_fresh = false;
        const uint32_t max_rounds = 2u;
        for (uint32_t round = 0u; round < max_rounds; round++) {
            if (!use_fast || !targets_fresh) refresh_branch_targets(ops, n, lane);

            uint32_t num_rpo = 0u;
            bool pruned_unreach = false;
            uint32_t num_bbs = build_cfg_and_prune_unreachable(ops, n, lane, wsc, num_rpo, pruned_unreach, use_fast);
            if (num_bbs == 0u || num_rpo == 0u) break;

            bool did_pp_pre = false;
            if (use_fast && round == 0u) {
                did_pp_pre = run_push_pop_elim(ops, n, lane);
            }

            classify_rbp_slots(ops, n, lane, sm);
            bool did_dce0 = run_bb_liveness_and_dce(ops, n, num_bbs, lane, sm, wsc, true, true, use_fast);

            bool cfg_chg = false, ir_chg = false;
            run_forward_cfg_dataflow(
                ops, n, num_bbs, num_rpo, lane, allow_non_rbp_mem_opt, allow_strict_alias, sm, wsc, cfg_chg, ir_chg);

            bool cfg_pruned_bb = false;
            if (cfg_chg) {
                refresh_branch_targets(ops, n, lane);
                bool pruned2 = false;
                uint32_t nb2 = build_cfg_and_prune_unreachable(ops, n, lane, wsc, num_rpo, pruned2, use_fast);
                if (nb2 > 0u) {
                    if (nb2 < num_bbs) cfg_pruned_bb = true;
                    num_bbs = nb2;
                }
                if (pruned2) pruned_unreach = true;
            }

            if (ir_chg || cfg_chg || did_dce0) {
                recount_rbp_slot_uses(ops, n, lane, sm);
            }
            uint32_t killed_slot_st = 0u;
            if (sm.ht_ovf == 0u) {
                for (uint32_t i = lane; i < n; i += 32u) {
                    if (i < 3u) continue;
                    const IrOp o = ops[i];
                    uint8_t mw = 0u; bool is_xmm = false;
                    if ((o.flags & 0x30u) == 0u && is_mem_store_op(o.op, mw, is_xmm) && o.r1 == RBP) {
                        int32_t d = (int32_t)(int64_t)o.imm;
                        int s = slot_ht_find(sm, d);
                        if (s >= 0 && (sm.ht_flags[s] & 32u) == 0u && sm.loads(s) == 0u) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            killed_slot_st = 1u;
                        }
                    }
                }
            }
            bool did_slot_dse = (__any_sync(0xFFFFFFFFu, killed_slot_st != 0u) != 0);

            bool did_dce1 = false;
            if (cfg_chg || ir_chg || did_slot_dse) {
                did_dce1 = run_bb_liveness_and_dce(ops, n, num_bbs, lane, sm, wsc, true, true, use_fast);
            }
            bool did_pp   = run_push_pop_elim(ops, n, lane);
            bool will_run_r1 = use_fast && (round == 0u) &&
                               (cfg_pruned_bb || (ir_chg && n <= MAX_OPT_IR_OPS)) &&
                               (cfg_chg || cfg_pruned_bb || did_pp);
            bool did_dce2 = false;
            if (did_pp && n <= 4096u && !will_run_r1) {
                did_dce2 = run_bb_liveness_and_dce(ops, n, num_bbs, lane, sm, wsc, true, true, use_fast);
            }

            if (pruned_unreach || cfg_chg || ir_chg || did_dce0 || did_slot_dse || did_dce1 || did_pp || did_pp_pre || did_dce2) {
                n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_ir_off) : nullptr);
                targets_fresh = true;
            } else {
                targets_fresh = true;
            }

            if (!cfg_pruned_bb && !(ir_chg && n <= MAX_OPT_IR_OPS)) break;
            if (use_fast && round == 0u && !cfg_chg && !cfg_pruned_bb && !did_pp) break;
        }

        // Constant-State & DFA Switch-in-Loop Jump Threading (post-dataflow, uses fresh Phase-A liveness!)
        if (n >= 12u && n <= 4096u && d_ir_bump != nullptr) {
            bool do_jt = true;
            if (use_fast) {
                if (!targets_fresh) { refresh_branch_targets(ops, n, lane); targets_fresh = true; }
                // Exact 32-lane pre-filter:
                // Sub-pass A: JMP at `i` -> `[RBP+sdisp] -> RAX` -> switch tree AND last `[RBP+sdisp]` store in BB ending at `i` is constant!
                // Sub-pass B (-O3): backward JMP + `[RBP+mode_disp] -> RAX` at BB end -> switch tree AND >=3 stores to `mode_disp`!
                uint32_t my_jt_a = 0u;
                uint32_t my_back_jmp = 0u;
                int32_t  my_b_disp = 0;
                uint32_t my_b_cnt = 0u;
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    if (o.op == IR_JMP) {
                        uint32_t d = (uint32_t)o.imm;
                        if (d < i) my_back_jmp = 1u;
                        while (d < n && ops[d].op == IR_NOP) d++;
                        if (d + 1u < n) {
                            const IrOp ld = ops[d];
                            int32_t sdisp = (int32_t)(int64_t)ld.imm;
                            if ((ld.op == IR_MOV_RM64 || ld.op == IR_MOV_RM32 || ld.op == IR_MOVSXD_RM) &&
                                ld.r1 == RAX && ld.r2 == RBP && sdisp < 0 && (ld.flags & 0x30u) == 0u) {
                                uint32_t j = d + 1u;
                                while (j < n && ops[j].op == IR_NOP) j++;
                                if (j < n) {
                                    const IrOp oj = ops[j];
                                    if (((oj.op == IR_CMP_RI32 || oj.op == IR_CMP_RI64) && oj.r1 == RAX) ||
                                        ((oj.op == IR_MOV_RR32 || oj.op == IR_MOV_RR64) && oj.r1 == RCX && oj.r2 == RAX) ||
                                        oj.op == IR_JMP) {
                                        // Verify BB ending at `i` stores a CONST into `[RBP+sdisp]` (matches `bb_const_write_to_slot_lane0 == 1`!)
                                        int32_t st_reg = -1;
                                        bool found_const = false;
                                        for (int32_t k = (int32_t)i - 1; k >= 0; k--) {
                                            const IrOp ok = ops[k];
                                            uint8_t kop = ok.op;
                                            if (kop == IR_JMP || kop == IR_JCC || kop == IR_RET || kop == IR_UD2 ||
                                                (kop == IR_CALL_R64 && ok.r2 == 1u)) break;
                                            if (st_reg < 0) {
                                                if ((kop == IR_MOV_MR32 || kop == IR_MOV_MR64) && ok.r1 == RBP &&
                                                    (int32_t)(int64_t)ok.imm == sdisp && (ok.flags & 0x30u) == 0u) {
                                                    if (ok.r2 < 16u) st_reg = (int32_t)ok.r2;
                                                    else break;
                                                }
                                            } else {
                                                if (kop == IR_NOP) { if (ok.flags & 1u) break; continue; }
                                                if ((kop == IR_MOV_RI64 || kop == IR_MOV_RI32) && ok.r1 == (uint8_t)st_reg) {
                                                    found_const = true; break;
                                                }
                                                if ((kop == IR_XOR_RR32 || kop == IR_XOR_RR64) && ok.r1 == (uint8_t)st_reg && ok.r2 == (uint8_t)st_reg) {
                                                    found_const = true; break;
                                                }
                                                if ((kop == IR_MOV_RR64 || kop == IR_MOV_RR32) && ok.r1 == (uint8_t)st_reg && ok.r2 < 16u) {
                                                    st_reg = (int32_t)ok.r2;
                                                } else {
                                                    OpEffects ef = ir_op_reg_effects_lut(ok);
                                                    if (ef.gd & (1u << (uint8_t)st_reg)) break;
                                                }
                                            }
                                            if (ok.flags & 1u) break;
                                        }
                                        if (found_const) my_jt_a = 1u;
                                    }
                                }
                            }
                        }
                    } else if (is_o3 &&
                               (o.op == IR_MOV_RM64 || o.op == IR_MOV_RM32 || o.op == IR_MOVSXD_RM) &&
                               o.r1 == RAX && o.r2 == RBP && (int32_t)(int64_t)o.imm < 0 &&
                               (o.flags & 0x30u) == 0u) {
                        uint32_t j = i + 1u;
                        bool saw_lbl = false;
                        while (j < n && ops[j].op == IR_NOP) {
                            if (ops[j].flags & 1u) saw_lbl = true;
                            j++;
                        }
                        if (j < n) {
                            const IrOp oj = ops[j];
                            bool b_ok = false;
                            if (oj.op == IR_JMP) {
                                uint32_t d = (uint32_t)oj.imm;
                                while (d < n && ops[d].op == IR_NOP) d++;
                                if (d < n) {
                                    const IrOp od = ops[d];
                                    if (((od.op == IR_CMP_RI32 || od.op == IR_CMP_RI64) && od.r1 == RAX) ||
                                        ((od.op == IR_MOV_RR32 || od.op == IR_MOV_RR64) && od.r1 == RCX && od.r2 == RAX)) {
                                        b_ok = true;
                                    }
                                }
                            } else if ((saw_lbl || (oj.flags & 1u) != 0u) &&
                                       (((oj.op == IR_CMP_RI32 || oj.op == IR_CMP_RI64) && oj.r1 == RAX) ||
                                        ((oj.op == IR_MOV_RR32 || oj.op == IR_MOV_RR64) && oj.r1 == RCX && oj.r2 == RAX))) {
                                b_ok = true;
                            }
                            if (b_ok) {
                                int32_t md = (int32_t)(int64_t)o.imm;
                                if (my_b_cnt == 0u) { my_b_disp = md; my_b_cnt = 1u; }
                                else if (my_b_disp != md) { my_b_cnt = 2u; }
                            }
                        }
                    }
                }
                bool has_a = (__any_sync(0xFFFFFFFFu, my_jt_a != 0u) != 0);
                bool has_b = false;
                if (!has_a && is_o3 && __any_sync(0xFFFFFFFFu, my_back_jmp != 0u)) {
                    uint32_t b_mask = __ballot_sync(0xFFFFFFFFu, my_b_cnt > 0u);
                    if (b_mask != 0u) {
                        if (__any_sync(0xFFFFFFFFu, my_b_cnt > 1u) || __popc(b_mask) > 4) {
                            has_b = true;
                        } else {
                            // Verify >= 3 MOV_MR32/64 stores to at least one candidate mode_disp (exact requirement of nstates >= 3!)
                            int32_t c_disps[4];
                            uint32_t n_cd = 0u;
                            uint32_t bm = b_mask;
                            while (bm && n_cd < 4u) {
                                int b = __ffs(bm) - 1;
                                bm &= (bm - 1u);
                                int32_t cd = __shfl_sync(0xFFFFFFFFu, my_b_disp, b);
                                bool dup = false;
                                for (uint32_t q = 0u; q < n_cd; q++) if (c_disps[q] == cd) { dup = true; break; }
                                if (!dup) c_disps[n_cd++] = cd;
                            }
                            uint32_t sc[4] = {0u, 0u, 0u, 0u};
                            for (uint32_t i = lane; i < n; i += 32u) {
                                const IrOp o = ops[i];
                                if ((o.op == IR_MOV_MR32 || o.op == IR_MOV_MR64) && o.r1 == RBP && (o.flags & 0x30u) == 0u) {
                                    int32_t d = (int32_t)(int64_t)o.imm;
                                    for (uint32_t q = 0u; q < n_cd; q++) {
                                        if (d == c_disps[q]) sc[q]++;
                                    }
                                }
                            }
                            for (uint32_t q = 0u; q < n_cd; q++) {
                                uint32_t v = sc[q];
                                #pragma unroll
                                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
                                if (__shfl_sync(0xFFFFFFFFu, v, 0) >= 3u) { has_b = true; break; }
                            }
                        }
                    }
                }
                do_jt = (has_a || has_b);
            }
            if (do_jt) {
            if (!use_fast || !targets_fresh) refresh_branch_targets(ops, n, lane);
            uint32_t jt_rpo = 0u;
            bool jt_pruned = false;
            uint32_t jt_bbs = build_cfg_and_prune_unreachable(ops, n, lane, wsc, jt_rpo, jt_pruned, use_fast);
            if (jt_bbs >= 4u && jt_rpo > 0u) {
                classify_rbp_slots(ops, n, lane, sm);
                run_bb_liveness_and_dce(ops, n, jt_bbs, lane, sm, wsc, false, false, use_fast);
                uint32_t new_n = n;
                uint32_t jt_flags = 0u; // bit0=changed, bit1=grew_in_buf
                if (lane == 0u) {
                    bool grew = false, chg = false;
                    new_n = run_dfa_jump_threading_lane0(ops, n, jt_bbs, is_o3, sm, wsc, grew, chg);
                    if (chg)  jt_flags |= 1u;
                    if (grew) jt_flags |= 2u;
                }
                new_n    = __shfl_sync(0xFFFFFFFFu, new_n, 0);
                jt_flags = __shfl_sync(0xFFFFFFFFu, jt_flags, 0);
                if ((jt_flags & 1u) != 0u) {
                    bool ok_write = true;
                    if ((jt_flags & 2u) != 0u) {
                        if (new_n <= orig_n) {
                            for (uint32_t k = lane; k < new_n; k += 32u) ops[k] = wsc.buf[k];
                            __syncwarp();
                            if (d_ir_loc) {
                                uint32_t* my_loc = d_ir_loc + cur_ir_off;
                                arch_d::ir_loc_copy_approx(my_loc, my_loc, reinterpret_cast<uint32_t*>(wsc.buf), n, new_n, lane);
                            }
                            n = new_n;
                        } else {
                            uint32_t new_off = UINT32_MAX;
                            if (lane == 0u) {
                                uint32_t o_off = atomicAdd(d_ir_bump, new_n);
                                if (o_off <= ir_arena_cap && new_n <= ir_arena_cap - o_off) new_off = o_off;
                            }
                            new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
                            if (new_off != UINT32_MAX) {
                                IrOp* dst_ops = d_ir_arena + new_off;
                                for (uint32_t k = lane; k < new_n; k += 32u) dst_ops[k] = wsc.buf[k];
                                __syncwarp();
                                if (d_ir_loc) {
                                    arch_d::ir_loc_copy_approx(d_ir_loc + cur_ir_off, d_ir_loc + new_off, nullptr, n, new_n, lane);
                                }
                                ops = dst_ops;
                                cur_ir_off = new_off;
                                n = new_n;
                                orig_n = new_n;
                                if (lane == 0u) {
                                    d_meta[jid].ir_off = new_off;
                                    d_meta[jid].ir_len = new_n;
                                }
                            } else {
                                ok_write = false;
                            }
                        }
                    }
                    if (ok_write) {
                        refresh_branch_targets(ops, n, lane);
                        uint32_t jt_rpo2 = 0u;
                        bool jt_pruned2 = false;
                        uint32_t jt_bbs2 = build_cfg_and_prune_unreachable(ops, n, lane, wsc, jt_rpo2, jt_pruned2, use_fast);
                        if (jt_bbs2 > 0u) {
                            classify_rbp_slots(ops, n, lane, sm);
                            run_bb_liveness_and_dce(ops, n, jt_bbs2, lane, sm, wsc, true, true, use_fast);
                        }
                        n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + cur_ir_off) : nullptr);
                    }
                }
            }
            }
        }

        if (lane == 0u && n != d_meta[jid].ir_len) {
            d_meta[jid].ir_len = n;
        }
        __syncwarp();
    }
}

} // namespace

namespace arch_d {

void launch_ir_opt_cfg(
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
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK; // 1 block/SM across all SMs -> max L1 for CfgWorkerScratch!
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    size_t off_ctrl    = 0ULL;
    size_t off_tu_vol  = align16(off_ctrl   + 16ULL * sizeof(uint32_t));
    size_t off_wscr    = align16(off_tu_vol + (size_t)(num_tus + 1u) * sizeof(uint32_t));
    size_t total_sz    = align16(off_wscr   + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(CfgWorkerScratch));

    uint8_t* base            = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl         = reinterpret_cast<uint32_t*>(base + off_ctrl);
    uint32_t* d_tu_vol_flags = reinterpret_cast<uint32_t*>(base + off_tu_vol);
    uint32_t* d_pch_vol_flag = d_tu_vol_flags + num_tus;
    CfgWorkerScratch* d_wsc  = reinterpret_cast<CfgWorkerScratch*>(base + off_wscr);

    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, 2u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_tu_vol_flags, 0, (size_t)(num_tus + 1u) * sizeof(uint32_t)));

    uint32_t blocks_per_tu = (num_tus <= 8u) ? 16u : ((num_tus <= 64u) ? 4u : 1u);
    uint32_t vol_blocks = num_tus * blocks_per_tu +
                          ((pch_ts.d_kind && pch_ts.total_tokens > 0u) ? blocks_per_tu : 0u);
    k_scan_tu_volatile<<<vol_blocks, 256u>>>(
        ts, pch_ts, d_tus, d_envs, num_tus, blocks_per_tu, d_tu_vol_flags, d_pch_vol_flag);

    static std::once_flag s_cfg_once;
    std::call_once(s_cfg_once, []() {
        uint32_t lut[256];
        build_cfg_eff_lut(lut);
        CUDA_CHECK(cudaMemcpyToSymbol(c_cfg_eff_lut, lut, sizeof(lut)));
        gpu_prefer_max_l1(k_ir_opt_cfg);
    });
    uint32_t fast_o3 = (std::getenv("GPUCC_NO_O3_FAST") == nullptr) ? 1u : 0u;
    k_ir_opt_cfg<<<work_blocks, BLOCK_THREADS>>>(
        ts, pch_ts, d_tus, d_jobs, d_sorted_job_idx, d_envs, num_jobs,
        d_ctrl + 1u, d_tu_vol_flags, d_pch_vol_flag, d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc,
        fast_o3, d_ir_loc);
}

} // namespace arch_d
