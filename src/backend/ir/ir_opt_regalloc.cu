#include "backend/ir/ir_passes.hpp"
#include "core/dev_utils.cuh"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t RA_FL_FAST = 1u << 0;

struct RaSubTrace {
    uint32_t max_kclk;
    uint32_t ir_len;
    uint32_t n_used;
    uint32_t n_jmps;
    uint32_t n_back;
    uint32_t ncand_init;
    uint32_t ncand_final;
    uint32_t bshift;
    uint32_t num_bkts;
    uint32_t tot_acc;
    uint32_t k_2b;
    uint32_t k_2ca;
    uint32_t k_2ca2;
    uint32_t k_2cb;
    uint32_t k_2cb2_csr;
    uint32_t k_2cb2;
    uint32_t k_2cc;
    uint32_t k_sort;
    uint32_t k_pack;
    uint32_t k_2d;
    uint32_t k_2e;
    uint32_t k_s3;
};

static constexpr uint32_t RA_HT_MAX    = 2048u;
static constexpr uint32_t RA_BKT_MAX   = 256u;  // num_bkts <= 256 always (matches ws.bkt_*[256] in SMEM!)
static constexpr uint32_t RA_SBKT_MAX  = RA_BKT_MAX * 16u; // up to 16 fine sub-buckets per coarse bucket (4096 max)
static constexpr uint32_t RA_BACK_MAX  = 512u;
static constexpr uint32_t RA_JMP_MAX   = 4096u;
static constexpr uint32_t RA_LEA_MAX   = 512u;
static constexpr uint32_t RA_CAND_MAX  = 896u;
static constexpr uint32_t RA_SPLIT_MAX = 96u;
static constexpr uint32_t RA_ACC_MAX   = 16384u;
static constexpr uint32_t RA_PK_FLAT   = 256u;  // coalesced transposed flat L1 interval cache [256][32]
static constexpr uint32_t RA_S3_TILE   = 768u;
static constexpr uint32_t RA_S3_BUF    = 800u; // 25 * 32 >= ceil(768/31) * 32 for 20-cycle SMEM liveness!

// Access-type bitmask for -O2/-O3 slot classification (stored in 32-bit ht_mask)
static constexpr uint16_t RA_ACC_RM64        = 1u << 0;
static constexpr uint16_t RA_ACC_MR64        = 1u << 1;
static constexpr uint16_t RA_ACC_RM32        = 1u << 2;
static constexpr uint16_t RA_ACC_SX32        = 1u << 3;
static constexpr uint16_t RA_ACC_MR32        = 1u << 4;
static constexpr uint16_t RA_ACC_F64         = 1u << 5;
static constexpr uint16_t RA_ACC_F32         = 1u << 6;
static constexpr uint16_t RA_ACC_ZX8         = 1u << 7;
static constexpr uint16_t RA_ACC_SX8         = 1u << 8;
static constexpr uint16_t RA_ACC_MR8         = 1u << 9;
static constexpr uint16_t RA_ACC_ZX16        = 1u << 10;
static constexpr uint16_t RA_ACC_SX16        = 1u << 11;
static constexpr uint16_t RA_ACC_MR16        = 1u << 12;
static constexpr uint16_t RA_ACC_MIX3264_BAD = 1u << 13; // unsafe whole-func MR32+RM64 (still splittable!)
static constexpr uint16_t RA_ACC_BAD         = 1u << 15; // LEA/volatile/atomic/overlapping with another disp

__constant__ uint16_t c_ra_code_to_bit[15] = {
    RA_ACC_RM64, RA_ACC_SX32, RA_ACC_RM32, RA_ACC_ZX8,  RA_ACC_SX8,
    RA_ACC_ZX16, RA_ACC_SX16, RA_ACC_F64,  RA_ACC_F32,
    RA_ACC_MR64, RA_ACC_MR32, RA_ACC_MR8,  RA_ACC_MR16, RA_ACC_F64, RA_ACC_F32
};

struct alignas(16) RegAllocWarpScratch {
    int32_t  ht_disp[RA_HT_MAX];
    uint32_t ht_mask[RA_HT_MAX];
    uint32_t ht_score[RA_HT_MAX];
    int32_t  ht_lea_span[RA_HT_MAX];
    uint32_t ht_span[RA_HT_MAX];
    uint32_t ht_first_pc[RA_HT_MAX];
    uint32_t ht_last_pc[RA_HT_MAX];
    uint32_t ht_def_cnt[RA_HT_MAX];
    uint64_t ht_touch_mask[RA_HT_MAX];
    uint64_t ht_def_mask[RA_HT_MAX];
    uint16_t ht_prom_idx[RA_HT_MAX];
    uint16_t used_slots[RA_HT_MAX];

    uint32_t bkt_bwd_kill[RA_BKT_MAX];
    uint32_t bkt_fall_kill[RA_BKT_MAX];
    uint32_t bkt_fwd_gen[RA_BKT_MAX];
    uint32_t bkt_fwd_kill[RA_BKT_MAX];
    uint32_t bkt_in_min_src[RA_BKT_MAX];
    uint32_t bkt_in_max_src[RA_BKT_MAX];
    uint8_t  bkt_flags[RA_BKT_MAX];

    uint32_t back_lo[RA_BACK_MAX];
    uint32_t back_hi[RA_BACK_MAX];
    uint32_t jmp_src[RA_JMP_MAX];
    uint32_t jmp_tgt[RA_JMP_MAX];
    int32_t  lea_disp[RA_LEA_MAX];
    int32_t  lea_span[RA_LEA_MAX];

    uint64_t cand_const_imm[RA_CAND_MAX];
    uint32_t cand_score[RA_CAND_MAX];
    uint32_t cand_lo[RA_CAND_MAX];
    uint32_t cand_hi[RA_CAND_MAX];
    uint32_t cand_first[RA_CAND_MAX];
    int32_t  cand_disp[RA_CAND_MAX];
    uint16_t cand_slot[RA_CAND_MAX];
    uint16_t cand_busy_gp[RA_CAND_MAX];
    uint16_t cand_busy_xmm[RA_CAND_MAX];
    int16_t  cand_next_reg[RA_CAND_MAX];
    int16_t  cand_next_slot[RA_CAND_MAX];
    uint8_t  cand_kind[RA_CAND_MAX];         // 1=64b,2=s32,3=u32,4=mix3264,5=f64,6=f32,7=u8,8=s8,9=u16,10=s16,11=m8,12=m16,13=f64g64(X),14=f64g64(G),15=f32g32(X),16=f32g32(G),17=must_split
    uint8_t  cand_reg[RA_CAND_MAX];          // 255=unassigned, 254=const-remat
    uint8_t  cand_self_reg[RA_CAND_MAX];     // 255=none
    uint8_t  cand_has_call[RA_CAND_MAX];
    uint8_t  cand_is_const[RA_CAND_MAX];
    uint8_t  cand_single_entry[RA_CAND_MAX]; // bit0=proved single-entry, bit1=single-def, bit2=clean-ext for XMM spill

    // Zero-stack coalesced per-lane dead-gap splitting scratch (transposed [RA_SPLIT_MAX][32] for 100% coalescing!)
    uint32_t split_lo[RA_SPLIT_MAX][32];
    uint32_t split_hi[RA_SPLIT_MAX][32];
    uint32_t split_sc[RA_SPLIT_MAX][32];
    uint16_t split_us[RA_SPLIT_MAX][32];
    uint16_t split_df[RA_SPLIT_MAX][32];
    uint16_t split_mk[RA_SPLIT_MAX][32];

    uint8_t  uniform_pk[16];

    // Fast-path bucket-indexed packed jumps & coalesced CSR split-candidate access lists
    uint32_t sjmp[RA_JMP_MAX];                 // packed (tgt << 16) | src
    uint32_t bkt_jmp_cnt[RA_BKT_MAX + 1];
    uint16_t bkt_jmp_off[RA_BKT_MAX + 1];
    uint16_t bkt_call_pfx[RA_BKT_MAX + 1];
    uint16_t bkt_disp_pfx[RA_BKT_MAX + 1];
    uint16_t ht_split_cand[RA_HT_MAX];
    uint32_t cand_acc_cnt[RA_CAND_MAX + 1];
    uint16_t cand_acc_off[RA_CAND_MAX + 1];
    uint32_t tmp_acc[RA_ACC_MAX];
    uint32_t cand_acc[RA_ACC_MAX];

    // 8x finer sub-bucket summaries computed for free in Step 2C-O2a (when bshift >= 5)
    uint32_t sb_touch[RA_SBKT_MAX];
    uint32_t sb_use[RA_SBKT_MAX];
    uint32_t sb_bwd_use[RA_SBKT_MAX];
    uint32_t sb_bwd_kill[RA_SBKT_MAX];
    uint8_t  sb_flags[RA_SBKT_MAX];            // bit0=call, bit1=jmp/jcc, bit2=call_sym/call_r64

    // 1-bit-per-op branch/dispatch target bitmaps (n <= 65536 -> <= 2048 words)
    uint32_t tgt_bits[2048];
    uint32_t cg_tgt_bits[2048];
    uint32_t disp_bits[2048];

    // Pre-sorted compact 16-byte candidate metadata & 16B-aligned flat L1 per-reg interval arrays for pack
    uint4    pack_meta[RA_CAND_MAX];           // x=(hi<<16)|lo, y=(bx<<16)|bg, z=ck|(has_c<<8)|(sr<<16)|(se<<24), w=c|(sl<<10)|(flags<<22)
    alignas(16) uint32_t reg_intv[27][RA_PK_FLAT]; // 16B-aligned per-lane flat arrays for uint4 vectorized L1 scans!
    uint16_t ht_prom_tail[RA_HT_MAX];          // append-order tail so hottest segment is at head of list!
};

struct OptWarpSmem {
    union {
        struct {
            union {
                struct {
                    int32_t  ht_disp[256];     // 0 = empty, <0 = negative rbp disp (-O1 path)
                    uint32_t ht_state[256];    // top 8 bits = kind (0/1/2/3/4/5/6/255), low 24 bits = uses (-O1 path)
                    int32_t  ht_lea_span[256]; // >0 = max LEA span seen at this disp (-O1 path)
                    uint32_t ht_span[256];     // max byte access width (1/2/4/8) seen at this disp (-O1 path)
                    int32_t  lea_disp[128];
                    int32_t  lea_span[128];
                };
                struct {
                    // 20-cycle SMEM bucket summaries for -O2/-O3 (num_bkts <= 256, 0 extra SMEM bytes!)
                    uint32_t bkt_touch[256];
                    uint32_t bkt_live_bwd[256];
                    uint32_t bkt_live_out[256];
                    uint32_t bkt_def_fwd[256];
                    uint32_t bkt_bwd_use[256];
                };
                struct {
                    // Step 2B-O2 SMEM cache for pairwise overlap (5,120 bytes; aliases dead bkt_* before 2C-O2a!)
                    int32_t  s_od[1024];
                    uint8_t  s_osp[1024];
                } ovl;
            };
            uint32_t loop_arr[512];    // -O1: [0..63] loop bitmask; -O2+: [0..511] loop nesting depth
        };
        struct {
            // Post-2C-O2c sort & Step 2C-O2d packing scratch (7,168 bytes <= 7,200 bytes -> ZERO extra SMEM!)
            uint16_t s_ord[RA_CAND_MAX];
            union {
                struct {
                    uint32_t s_sc[RA_CAND_MAX];
                    uint16_t s_span[RA_CAND_MAX];
                };
                struct {
                    // Step 2C-O2d fast-path SMEM cache (5,376 bytes; aliases dead s_sc + s_span after sort!)
                    uint32_t sm_lohi[RA_CAND_MAX];
                    int16_t  sm_next_reg[RA_CAND_MAX];
                } fast_pk;
                struct {
                    uint32_t gp_lo_b[16];
                    uint32_t gp_hi_b[16];
                    uint32_t gp_cnt_b[16];
                    uint32_t xm_lo_b[16];
                    uint32_t xm_hi_b[16];
                    uint32_t xm_cnt_b[16];
                    int16_t  gp_hd[16];
                    int16_t  xm_hd[16];
                    uint8_t  gp_pk[16];
                };
            };
        } pack;
        struct {
            // Step 2D-O2 20-cycle SMEM cache for find_prom_cand (5,376 bytes <= 7,200 bytes -> ZERO extra SMEM!)
            uint32_t sm_lohi[RA_CAND_MAX]; // packed (hi << 16) | lo
            int16_t  sm_nxt[RA_CAND_MAX];
        } rew;
        struct {
            // Step 3-O2 20-cycle ZERO-bank-conflict SMEM liveness tile (7,200 bytes; aliases dead bkt/loop_arr!)
            uint32_t s3_u[RA_S3_BUF];
            uint32_t s3_k[RA_S3_BUF];
            uint8_t  s3_fl[RA_S3_BUF];
        };
    };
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
    uint32_t n_cand_extra;
};

// Compact 512-byte __constant__ LUT for branchless O(1) regalloc_op_effects!
static constexpr uint16_t EF_GU1     = 1u << 0;
static constexpr uint16_t EF_GU2     = 1u << 1;
static constexpr uint16_t EF_GD1     = 1u << 2;
static constexpr uint16_t EF_GD2     = 1u << 3;
static constexpr uint16_t EF_XU1     = 1u << 4;
static constexpr uint16_t EF_XU2     = 1u << 5;
static constexpr uint16_t EF_XD1     = 1u << 6;
static constexpr uint16_t EF_WF      = 1u << 7;
static constexpr uint16_t EF_RF      = 1u << 8;
static constexpr uint16_t EF_SPEC    = 1u << 9;
static constexpr uint16_t EF_CF      = 1u << 10;
static constexpr uint16_t EF_CL      = 1u << 11;
static constexpr uint16_t EF_ALL     = 1u << 12;
static constexpr uint16_t EF_WF_ZIMM = 1u << 13;
static constexpr uint16_t EF_XOR_GP  = 1u << 14;
static constexpr uint16_t EF_SIB     = 1u << 15;

struct OpEffLut {
    uint16_t t[256];
    constexpr OpEffLut() : t{} {
        for (int i = 0; i < 256; i++) t[i] = EF_ALL;
        t[IR_NOP] = 0u;
        t[IR_CLABEL] = 0u;
        t[IR_MFENCE] = 0u;
        t[IR_ASM_BARRIER] = EF_CF;
        t[IR_UD2] = EF_CF;
        t[IR_JMP] = EF_CF;
        t[IR_JCC] = EF_RF | EF_CF;
        t[IR_INLINE_ASM] = EF_ALL | EF_CF;
        t[IR_RAW_BYTES]  = EF_ALL | EF_CF;
        t[IR_RET]   = EF_SPEC | EF_CF;
        t[IR_LEAVE] = EF_SPEC | EF_CF;
        t[IR_PROLOGUE_SUB_RSP] = EF_SPEC;
        t[IR_PUSH] = EF_GU1 | EF_SPEC;
        t[IR_POP]  = EF_GD1 | EF_SPEC;
        t[IR_MOV_RR64] = EF_GU2 | EF_GD1; t[IR_MOV_RR32] = EF_GU2 | EF_GD1;
        t[IR_MOVSX_RR8] = EF_GU2 | EF_GD1; t[IR_MOVZX_RR8] = EF_GU2 | EF_GD1;
        t[IR_MOVSX_RR16] = EF_GU2 | EF_GD1; t[IR_MOVZX_RR16] = EF_GU2 | EF_GD1;
        t[IR_MOVSXD_RR] = EF_GU2 | EF_GD1;
        t[IR_MOV_RI64] = EF_GD1 | EF_WF_ZIMM; t[IR_MOV_RI32] = EF_GD1 | EF_WF_ZIMM;
        t[IR_MOV_RM64] = EF_GU2 | EF_GD1; t[IR_MOV_RM32] = EF_GU2 | EF_GD1;
        t[IR_MOVSXD_RM] = EF_GU2 | EF_GD1;
        t[IR_MOVSX_RM8] = EF_GU2 | EF_GD1; t[IR_MOVZX_RM8] = EF_GU2 | EF_GD1;
        t[IR_MOVSX_RM16] = EF_GU2 | EF_GD1; t[IR_MOVZX_RM16] = EF_GU2 | EF_GD1;
        t[IR_MOV_MR64] = EF_GU1 | EF_GU2; t[IR_MOV_MR32] = EF_GU1 | EF_GU2;
        t[IR_MOV_MR16] = EF_GU1 | EF_GU2; t[IR_MOV_MR8]  = EF_GU1 | EF_GU2;
        t[IR_LEA] = EF_GU2 | EF_GD1;
        t[IR_LEA_SIB] = EF_GU2 | EF_GD1 | EF_SIB;
        t[IR_LEA_RIP_RELOC] = EF_GD1; t[IR_MOV_RIP_GOT] = EF_GD1; t[IR_MOV_SYM_32S] = EF_GD1;
        t[IR_ADD_RR64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_SUB_RR64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_AND_RR64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_OR_RR64]  = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_IMUL_RR64]= EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_ADD_RR32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_SUB_RR32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_AND_RR32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_OR_RR32]  = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_IMUL_RR32]= EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_XOR_RR64] = EF_GD1 | EF_WF | EF_XOR_GP;
        t[IR_XOR_RR32] = EF_GD1 | EF_WF | EF_XOR_GP;
        t[IR_CMP_RR64] = EF_GU1 | EF_GU2 | EF_WF; t[IR_TEST_RR64] = EF_GU1 | EF_GU2 | EF_WF;
        t[IR_CMP_RR32] = EF_GU1 | EF_GU2 | EF_WF; t[IR_TEST_RR32] = EF_GU1 | EF_GU2 | EF_WF;
        t[IR_ADD_RI64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_OR_RI64]  = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_AND_RI64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_SUB_RI64] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_XOR_RI64] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_ADD_RI32] = EF_GU1 | EF_GD1 | EF_WF; t[IR_OR_RI32]  = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_AND_RI32] = EF_GU1 | EF_GD1 | EF_WF; t[IR_SUB_RI32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_XOR_RI32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_CMP_RI64] = EF_GU1 | EF_WF; t[IR_CMP_RI32] = EF_GU1 | EF_WF;
        t[IR_IMUL_RRI64] = EF_GU2 | EF_GD1 | EF_WF; t[IR_IMUL_RRI32] = EF_GU2 | EF_GD1 | EF_WF;
        t[IR_CQO] = EF_SPEC; t[IR_CDQ] = EF_SPEC;
        t[IR_IDIV64] = EF_GU1 | EF_WF | EF_SPEC; t[IR_DIV64] = EF_GU1 | EF_WF | EF_SPEC;
        t[IR_IDIV32] = EF_GU1 | EF_WF | EF_SPEC; t[IR_DIV32] = EF_GU1 | EF_WF | EF_SPEC;
        t[IR_MUL64]  = EF_GU1 | EF_WF | EF_SPEC; t[IR_IMUL64] = EF_GU1 | EF_WF | EF_SPEC;
        t[IR_NEG64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_NEG32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_NOT64] = EF_GU1 | EF_GD1; t[IR_NOT32] = EF_GU1 | EF_GD1;
        t[IR_BSWAP32] = EF_GU1 | EF_GD1; t[IR_BSWAP64] = EF_GU1 | EF_GD1;
        t[IR_SHL_CL64] = EF_GU1 | EF_GD1 | EF_WF | EF_CL; t[IR_SHR_CL64] = EF_GU1 | EF_GD1 | EF_WF | EF_CL;
        t[IR_SAR_CL64] = EF_GU1 | EF_GD1 | EF_WF | EF_CL; t[IR_SHL_CL32] = EF_GU1 | EF_GD1 | EF_WF | EF_CL;
        t[IR_SHR_CL32] = EF_GU1 | EF_GD1 | EF_WF | EF_CL; t[IR_SAR_CL32] = EF_GU1 | EF_GD1 | EF_WF | EF_CL;
        t[IR_ROL_CL64] = EF_GU1 | EF_GD1 | EF_WF | EF_CL; t[IR_ROR_CL64] = EF_GU1 | EF_GD1 | EF_WF | EF_CL;
        t[IR_ROL_CL32] = EF_GU1 | EF_GD1 | EF_WF | EF_CL; t[IR_ROR_CL32] = EF_GU1 | EF_GD1 | EF_WF | EF_CL;
        t[IR_SHL_I64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_SHR_I64] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_SAR_I64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_SHL_I32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_SHR_I32] = EF_GU1 | EF_GD1 | EF_WF; t[IR_SAR_I32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_ROL_I64] = EF_GU1 | EF_GD1 | EF_WF; t[IR_ROR_I64] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_ROL_I32] = EF_GU1 | EF_GD1 | EF_WF; t[IR_ROR_I32] = EF_GU1 | EF_GD1 | EF_WF;
        t[IR_CMOVCC64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_RF;
        t[IR_CMOVCC32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_RF;
        t[IR_SETCC] = EF_GD2 | EF_RF;
        t[IR_CALL_SYM] = EF_CF | EF_WF | EF_SPEC;
        t[IR_CALL_R64] = EF_CF | EF_SPEC;
        t[IR_REP_MOVSB] = EF_SPEC; t[IR_REP_STOSB] = EF_SPEC;
        t[IR_BSR32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF; t[IR_BSR64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_BSF32] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF; t[IR_BSF64] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_POPCNT32] = EF_GU2 | EF_GD1 | EF_WF; t[IR_POPCNT64] = EF_GU2 | EF_GD1 | EF_WF;
        t[IR_MOVSD_RR] = EF_XU2 | EF_XD1; t[IR_MOVSS_RR] = EF_XU2 | EF_XD1;
        t[IR_CVTSS2SD] = EF_XU2 | EF_XD1; t[IR_CVTSD2SS] = EF_XU2 | EF_XD1;
        t[IR_MOVSD_XM] = EF_GU2 | EF_XD1; t[IR_MOVSS_XM] = EF_GU2 | EF_XD1;
        t[IR_MOVQ_XR]  = EF_GU2 | EF_XD1; t[IR_MOVD_XR]  = EF_GU2 | EF_XD1;
        t[IR_CVTSI2SD64] = EF_GU2 | EF_XD1; t[IR_CVTSI2SS64] = EF_GU2 | EF_XD1;
        t[IR_MOVSD_MX] = EF_GU1 | EF_XU2; t[IR_MOVSS_MX] = EF_GU1 | EF_XU2;
        t[IR_MOVQ_RX]  = EF_XU2 | EF_GD1; t[IR_MOVD_RX]  = EF_XU2 | EF_GD1;
        t[IR_CVTTSD2SI64] = EF_XU2 | EF_GD1; t[IR_CVTTSS2SI64] = EF_XU2 | EF_GD1;
        t[IR_ADDSD] = EF_XU1 | EF_XU2 | EF_XD1; t[IR_SUBSD] = EF_XU1 | EF_XU2 | EF_XD1;
        t[IR_MULSD] = EF_XU1 | EF_XU2 | EF_XD1; t[IR_DIVSD] = EF_XU1 | EF_XU2 | EF_XD1;
        t[IR_ADDSS] = EF_XU1 | EF_XU2 | EF_XD1; t[IR_SUBSS] = EF_XU1 | EF_XU2 | EF_XD1;
        t[IR_MULSS] = EF_XU1 | EF_XU2 | EF_XD1; t[IR_DIVSS] = EF_XU1 | EF_XU2 | EF_XD1;
        t[IR_UCOMISD] = EF_XU1 | EF_XU2 | EF_WF; t[IR_UCOMISS] = EF_XU1 | EF_XU2 | EF_WF;
        t[IR_PXOR_XX] = EF_XD1 | EF_SPEC;
        t[IR_XCHG_MR] = EF_GU1 | EF_GU2 | EF_GD1;
        t[IR_LOCK_XADD_MR] = EF_GU1 | EF_GU2 | EF_GD1 | EF_WF;
        t[IR_LOCK_CMPXCHG_MR] = EF_GU1 | EF_GU2 | EF_WF | EF_SPEC;
        t[IR_LEA_TLS] = EF_GD1 | EF_WF | EF_SPEC;
        t[IR_JTABLE_JMP] = EF_GU1 | EF_GU2 | EF_GD1 | EF_GD2 | EF_WF | EF_CF;
        t[IR_JTABLE_TARGET] = EF_CF;
    }
};

__constant__ OpEffLut c_op_eff;

__device__ __noinline__ void regalloc_op_effects_special(
    const IrOp& o,
    uint16_t d,
    uint16_t g1,
    uint16_t g2,
    uint16_t& gp_use,
    uint16_t& gp_def,
    uint16_t& xmm_use,
    uint16_t& xmm_def,
    bool& writes_flags,
    bool& reads_flags)
{
    if (d & EF_ALL) {
        gp_use = 0xFFFFu; gp_def = 0xFFFFu;
        xmm_use = 0xFFFFu; xmm_def = 0xFFFFu;
        reads_flags = true; writes_flags = true;
        return;
    }
    switch (o.op) {
        case IR_RET:
            gp_use = (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RSP));
            xmm_use = (uint16_t)((1u << XMM0) | (1u << XMM1));
            break;
        case IR_LEAVE:
            gp_use = (uint16_t)((1u << RBP) | (1u << RAX) | (1u << RDX));
            gp_def = (uint16_t)((1u << RSP) | (1u << RBP));
            xmm_use = (uint16_t)((1u << XMM0) | (1u << XMM1));
            break;
        case IR_PROLOGUE_SUB_RSP:
            gp_use = (uint16_t)((1u << RSP) | (1u << RBP));
            gp_def = (uint16_t)((1u << RSP) | ((o.r2 != 0u || o.aux > 16u) ? (1u << R11) : 0u));
            writes_flags = (o.imm != 0ULL || o.aux > 16u);
            break;
        case IR_PUSH:
            gp_use |= (uint16_t)(1u << RSP);
            gp_def  = (uint16_t)(1u << RSP);
            break;
        case IR_POP:
            gp_use  = (uint16_t)(1u << RSP);
            gp_def |= (uint16_t)(1u << RSP);
            break;
        case IR_CQO:
        case IR_CDQ:
            gp_use = (uint16_t)(1u << RAX);
            gp_def = (uint16_t)(1u << RDX);
            break;
        case IR_IDIV64: case IR_DIV64:
        case IR_IDIV32: case IR_DIV32:
            gp_use |= (uint16_t)((1u << RAX) | (1u << RDX));
            gp_def  = (uint16_t)((1u << RAX) | (1u << RDX));
            break;
        case IR_MUL64:
        case IR_IMUL64:
            gp_use |= (uint16_t)(1u << RAX);
            gp_def  = (uint16_t)((1u << RAX) | (1u << RDX));
            break;
        case IR_CALL_SYM:
            gp_use = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) | (1u << RCX) | (1u << R8) | (1u << R9) | (1u << RSP));
            gp_def = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI) | (1u << R8) | (1u << R9) | (1u << R10) | (1u << R11));
            xmm_use = 0x00FFu;
            xmm_def = 0xFFFFu;
            break;
        case IR_CALL_R64:
            if (o.r2 == 1u) {
                gp_use = g1;
            } else {
                gp_use = (uint16_t)(g1 | (1u << RAX) | (1u << RDI) | (1u << RSI) | (1u << RDX) | (1u << RCX) | (1u << R8) | (1u << R9) | (1u << RSP));
                gp_def = (uint16_t)((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI) | (1u << R8) | (1u << R9) | (1u << R10) | (1u << R11));
                xmm_use = 0x00FFu;
                xmm_def = 0xFFFFu;
                writes_flags = true;
            }
            break;
        case IR_REP_MOVSB:
            gp_use = (uint16_t)((1u << RDI) | (1u << RSI) | (1u << RCX));
            gp_def = gp_use;
            break;
        case IR_REP_STOSB:
            gp_use = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RCX));
            gp_def = (uint16_t)((1u << RDI) | (1u << RCX));
            break;
        case IR_PXOR_XX:
            xmm_use = (o.r1 == o.r2) ? 0u : (uint16_t)(g1 | g2);
            break;
        case IR_LOCK_CMPXCHG_MR:
            gp_use |= (uint16_t)(1u << RAX);
            gp_def  = (uint16_t)(1u << RAX);
            break;
        case IR_LEA_TLS:
            gp_def |= (uint16_t)(1u << RAX);
            break;
        default:
            break;
    }
}

// Branchless O(1) __constant__ LUT x86-64 / SSE2 register & EFLAGS use-def query (~22 SASS ops!)
__device__ __forceinline__ void regalloc_op_effects(
    const IrOp& o,
    uint16_t& gp_use,
    uint16_t& gp_def,
    uint16_t& xmm_use,
    uint16_t& xmm_def,
    bool& writes_flags,
    bool& reads_flags)
{
    uint16_t d = c_op_eff.t[o.op];
    uint16_t g1 = (o.r1 < 16u) ? (uint16_t)(1u << o.r1) : 0u;
    uint16_t g2 = (o.r2 < 16u) ? (uint16_t)(1u << o.r2) : 0u;
    uint16_t gu = ((d & EF_GU1) ? g1 : 0u) | ((d & EF_GU2) ? g2 : 0u);
    if (d & EF_CL) gu |= (uint16_t)(1u << RCX);
    if ((d & EF_XOR_GP) && o.r1 != o.r2) gu |= (uint16_t)(g1 | g2);
    if (d & EF_SIB) {
        uint8_t idx = (uint8_t)(o.aux & 0xFFu);
        if (idx < 16u) gu |= (uint16_t)(1u << idx);
    }
    gp_use  = gu;
    gp_def  = ((d & EF_GD1) ? g1 : 0u) | ((d & EF_GD2) ? g2 : 0u);
    xmm_use = ((d & EF_XU1) ? g1 : 0u) | ((d & EF_XU2) ? g2 : 0u);
    xmm_def = ((d & EF_XD1) ? g1 : 0u);
    writes_flags = ((d & EF_WF) != 0u) || (((d & EF_WF_ZIMM) != 0u) && (o.imm == 0ULL));
    reads_flags  = ((d & EF_RF) != 0u);
    if (d & (EF_SPEC | EF_ALL)) {
        regalloc_op_effects_special(o, d, g1, g2, gp_use, gp_def, xmm_use, xmm_def, writes_flags, reads_flags);
    }
}

__device__ __forceinline__ bool is_ctrl_flow_op(uint8_t op) {
    return (c_op_eff.t[op] & EF_CF) != 0u;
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

__device__ __forceinline__ bool is_pure_nop_asm(const IrOp& o, const TuEnv& env) {
    if (o.op == IR_RAW_BYTES) {
        return o.r1 == 1u && (uint8_t)(o.imm & 0xFFULL) == 0x90u;
    }
    if (o.op == IR_INLINE_ASM && env.asm_text != nullptr) {
        uint32_t off = (uint32_t)o.imm;
        uint32_t len = (uint32_t)(o.imm >> 32);
        if (len == 0u || len > 32u) return false;
        const char* s = env.asm_text + off;
        uint32_t p = 0u;
        while (p < len && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) p++;
        uint32_t e = len;
        while (e > p && (s[e - 1u] == ' ' || s[e - 1u] == '\t' || s[e - 1u] == '\n' || s[e - 1u] == '\r' || s[e - 1u] == ';')) e--;
        uint32_t n = e - p;
        if (n == 3u && s[p] == 'n' && s[p + 1u] == 'o' && s[p + 2u] == 'p') return true;
        if (n >= 9u && s[p] == '.' && s[p + 1u] == 'p' && s[p + 2u] == '2' &&
            s[p + 3u] == 'a' && s[p + 4u] == 'l' && s[p + 5u] == 'i' &&
            s[p + 6u] == 'g' && s[p + 7u] == 'n' && (s[p + 8u] == ' ' || s[p + 8u] == '\t')) {
            uint32_t q = p + 9u;
            while (q < e && (s[q] == ' ' || s[q] == '\t')) q++;
            if (q >= e) return false;
            for (; q < e; q++) {
                char c = s[q];
                if (!((c >= '0' && c <= '9') || c == ',' || c == ' ' || c == '\t')) return false;
            }
            return true;
        }
    }
    return false;
}

__device__ __forceinline__ RaOpEff regalloc_op_effects_exact(
    const IrOp& o,
    const TuEnv& env,
    bool func_ret_rdx,
    bool func_ret_xmm1)
{
    RaOpEff e{0u, 0u, 0u, 0u, 0u, 0u};
    if ((o.op == IR_INLINE_ASM || o.op == IR_RAW_BYTES) && is_pure_nop_asm(o, env)) return e;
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

__device__ __forceinline__ int32_t s3_next_op(const IrOp* __restrict__ ops, uint32_t idx, uint32_t c_e) {
    uint32_t k = idx + 1u;
    while (k < c_e && ((ops[k].flags & 1u) == 0u) && ops[k].op == IR_NOP) k++;
    if (k >= c_e || ((ops[k].flags & 1u) != 0u)) return -1;
    return (int32_t)k;
}

__device__ __forceinline__ uint32_t s3_eval_live_gpxmm(
    const OptWarpSmem& ws, uint32_t pos, uint32_t c_s, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    uint32_t idx = ((pos - c_s) << shift) | lane;
    return ws.s3_u[idx] | (live_out_gpxmm & ~ws.s3_k[idx]);
}

__device__ __forceinline__ uint8_t s3_eval_live_fl(
    const OptWarpSmem& ws, uint32_t pos, uint32_t c_s, uint32_t shift, uint32_t lane, uint8_t live_out_fl)
{
    uint8_t f = ws.s3_fl[((pos - c_s) << shift) | lane];
    return (uint8_t)((f & 1u) | (live_out_fl & (uint8_t)(1u - ((f >> 1) & 1u))));
}

__device__ __forceinline__ bool s3_gp_dead(
    const OptWarpSmem& ws, uint8_t reg, uint32_t start_idx, uint32_t c_s, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    return (s3_eval_live_gpxmm(ws, start_idx - 1u, c_s, shift, lane, live_out_gpxmm) & (1u << reg)) == 0u;
}

__device__ __forceinline__ bool s3_xmm_dead(
    const OptWarpSmem& ws, uint8_t xreg, uint32_t start_idx, uint32_t c_s, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    return (s3_eval_live_gpxmm(ws, start_idx - 1u, c_s, shift, lane, live_out_gpxmm) & (1u << (16u + xreg))) == 0u;
}

__device__ __forceinline__ bool s3_fl_dead(
    const OptWarpSmem& ws, uint32_t start_idx, uint32_t c_s, uint32_t shift, uint32_t lane, uint8_t live_out_fl)
{
    return s3_eval_live_fl(ws, start_idx - 1u, c_s, shift, lane, live_out_fl) == 0u;
}

// Cold __noinline__ helper for P4a (PUSH RAX ... POP RCX scan) to keep hot Step 3 GP loop in L0/L1 I-cache!
__device__ __noinline__ int32_t s3_peephole_p4a(
    IrOp* __restrict__ ops, const OptWarpSmem& ws, uint32_t i, int32_t i1, uint8_t p,
    bool full_64_ok, uint32_t c_s, uint32_t c_e, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    uint16_t pbit = (uint16_t)(1u << p);
    uint16_t rsp_bit = (uint16_t)(1u << RSP);
    int32_t ik = -1;
    uint32_t scan_end = ((uint32_t)i1 + 18u < c_e) ? ((uint32_t)i1 + 18u) : c_e;
    for (uint32_t k = (uint32_t)i1 + 1u; k < scan_end; k++) {
        if ((ops[k].flags & 1u) != 0u) break;
        const IrOp ok = ops[k];
        if (ok.op == IR_NOP) continue;
        if (ok.op == IR_POP && ok.r1 == RCX) { ik = (int32_t)k; break; }
        if (is_ctrl_flow_op(ok.op) || ok.op == IR_PUSH || ok.op == IR_POP) break;
        uint16_t gu, gd, xu, xd; bool wf, rf;
        regalloc_op_effects(ok, gu, gd, xu, xd, wf, rf);
        if ((gd & pbit) != 0u || ((gu | gd) & rsp_bit) != 0u) break;
    }
    if (ik <= i1) return -2;
    bool rax_dead_inner = s3_gp_dead(ws, RAX, (uint32_t)i1 + 1u, c_s, shift, lane, live_out_gpxmm);
    int32_t ia = s3_next_op(ops, (uint32_t)ik, c_e);
    if (ia >= 0 && ops[ia].r1 == RAX && ops[ia].r2 == RCX &&
        (is_comm_gp32(ops[ia].op) || (is_comm_gp64(ops[ia].op) && full_64_ok)) &&
        s3_gp_dead(ws, RCX, (uint32_t)ia + 1u, c_s, shift, lane, live_out_gpxmm)) {
        if (rax_dead_inner) ops[i].op = IR_NOP;
        ops[i1].op = IR_NOP; ops[ik].op = IR_NOP;
        ops[ia].r2 = p;
        return ia;
    }
    if (full_64_ok) {
        if (rax_dead_inner) ops[i].op = IR_NOP;
        ops[i1].op = IR_NOP;
        ops[ik] = {IR_MOV_RR64, RCX, p, ops[ik].flags, 0, 0};
        return ik;
    }
    return -2;
}

// Cold __noinline__ helper for P4d (GP source-copy folding across 0..max_skip-1 independent ops)
__device__ __noinline__ int32_t s3_peephole_p4d(
    IrOp* __restrict__ ops, const OptWarpSmem& ws, uint32_t i, int32_t i1, uint8_t op, uint8_t rt, uint8_t rs,
    int max_skip, uint32_t c_s, uint32_t c_e, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    bool full64 = (op == IR_MOV_RR64);
    uint16_t rt_bit = (uint16_t)(1u << rt);
    uint16_t rs_bit = (uint16_t)(1u << rs);
    int32_t cur = i1;
    for (int skip = 0; skip < max_skip && cur >= 0; skip++) {
        IrOp& ot = ops[cur];
        if ((ot.flags & 0x30u) != 0u) break;
        bool folded = false;
        uint8_t top = ot.op;
        if ((is_comm_gp32(top) || top == IR_SUB_RR32 || top == IR_CMOVCC32) &&
            ot.r2 == rt && ot.r1 != rt && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
            ot.r2 = rs; folded = true;
        } else if ((top == IR_CMP_RR32 || top == IR_TEST_RR32) &&
                   (ot.r1 == rt || ot.r2 == rt) && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
            if (ot.r1 == rt) ot.r1 = rs;
            if (ot.r2 == rt) ot.r2 = rs;
            folded = true;
        } else if (top == IR_CMP_RI32 && ot.r1 == rt && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
            ot.r1 = rs; folded = true;
        } else if ((top == IR_MOV_MR32 || top == IR_MOV_MR16 || top == IR_MOV_MR8) &&
                   ot.r2 == rt && ot.r1 != rt && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
            ot.r2 = rs; folded = true;
        } else if ((top == IR_MOV_RR32 || top == IR_MOVSXD_RR ||
                    top == IR_MOVZX_RR8 || top == IR_MOVSX_RR8 ||
                    top == IR_MOVZX_RR16 || top == IR_MOVSX_RR16 ||
                    top == IR_IMUL_RRI32 || top == IR_MOVD_XR) && ot.r2 == rt &&
                   ((top != IR_MOVD_XR && ot.r1 == rt) || s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm))) {
            ot.r2 = rs; folded = true;
        } else if (full64) {
            if ((is_comm_gp64(top) || top == IR_SUB_RR64 || top == IR_CMOVCC64) &&
                ot.r2 == rt && ot.r1 != rt && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                ot.r2 = rs; folded = true;
            } else if ((top == IR_CMP_RR64 || top == IR_TEST_RR64) &&
                       (ot.r1 == rt || ot.r2 == rt) && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                if (ot.r1 == rt) ot.r1 = rs;
                if (ot.r2 == rt) ot.r2 = rs;
                folded = true;
            } else if (top == IR_CMP_RI64 && ot.r1 == rt && s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                ot.r1 = rs; folded = true;
            } else if (is_gp_store_any(top) && (ot.r1 == rt || ot.r2 == rt) &&
                       s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                if (ot.r1 == rt) ot.r1 = rs;
                if (ot.r2 == rt) ot.r2 = rs;
                folded = true;
            } else if (top == IR_MOVQ_XR && ot.r2 == rt &&
                       s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                ot.r2 = rs; folded = true;
            } else if ((is_gp_load_any(top) || top == IR_LEA || top == IR_IMUL_RRI64 || top == IR_MOV_RR64) &&
                       ot.r2 == rt && (ot.r1 == rt || s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm))) {
                ot.r2 = rs; folded = true;
            } else if (top == IR_LEA_SIB &&
                       (ot.r2 == rt || (uint8_t)(ot.aux & 0xFFu) == rt) &&
                       (ot.r1 == rt || s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm))) {
                if (ot.r2 == rt) ot.r2 = rs;
                if ((uint8_t)(ot.aux & 0xFFu) == rt) ot.aux = (ot.aux & ~0xFFu) | (uint32_t)rs;
                folded = true;
            }
        }
        if (folded) {
            ops[i].op = IR_NOP;
            return cur;
        }
        if (is_ctrl_flow_op(top)) break;
        uint16_t gu, gd, xu, xd; bool wf, rf;
        regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
        if (((gu | gd) & rt_bit) != 0u || (gd & rs_bit) != 0u) break;
        cur = s3_next_op(ops, (uint32_t)cur, c_e);
    }
    return -2;
}

// Cold __noinline__ helper for XMM peepholes (removes ~96 KB of cold FP SASS from hot GP Step 3 loop!)
// Returns -2 = no change, -1 = changed (no dirty_to refresh needed), >=0 = changed (dirty_to = ret)
__device__ __noinline__ int32_t s3_peephole_xmm(
    IrOp* __restrict__ ops, const OptWarpSmem& ws, uint32_t i, int32_t i1, const IrOp& o0, const IrOp& o1,
    uint32_t c_s, uint32_t c_e, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    uint8_t op = o0.op;
    #define xmm_d(R, S) s3_xmm_dead(ws, (R), (S), c_s, shift, lane, live_out_gpxmm)
    if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o1.op == op && o1.r1 == o0.r2 && o1.r2 == o0.r1) {
        ops[i1].op = IR_NOP; return -1;
    }
    if (op == IR_MOVQ_XR && o1.op == IR_MOVQ_RX && o1.r2 == o0.r1 && (o1.flags & 0x30u) == 0u) {
        if (o1.r1 == o0.r2) ops[i1].op = IR_NOP;
        else ops[i1] = {IR_MOV_RR64, o1.r1, o0.r2, o1.flags, 0, 0};
        return i1;
    }
    if (op == IR_MOVD_XR && o1.op == IR_MOVD_RX && o1.r2 == o0.r1 && (o1.flags & 0x30u) == 0u) {
        ops[i1] = {IR_MOV_RR32, o1.r1, o0.r2, o1.flags, 0, 0};
        return i1;
    }
    if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM0 && o0.r2 == XMM1) {
        const bool is_sd = (op == IR_MOVSD_RR);
        if (o1.op == op && o1.r1 == XMM1 && o1.r2 != XMM0 && o1.r2 != XMM1) {
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0 && (is_sd ? is_sd_binop(ops[i2].op) : is_ss_binop(ops[i2].op)) &&
                is_fp_comm(ops[i2].op) && ops[i2].r1 == XMM1 && ops[i2].r2 == XMM0) {
                int32_t i3 = s3_next_op(ops, (uint32_t)i2, c_e);
                if ((i3 >= 0 && ops[i3].op == op && ops[i3].r1 == XMM0 && ops[i3].r2 == XMM1) ||
                    xmm_d(XMM0, (uint32_t)i2 + 1u)) {
                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                    ops[i2].r2 = o1.r2;
                    return i2;
                }
            }
        }
    }
    if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u) {
        const bool is_sd = (op == IR_MOVSD_RR);
        uint8_t xt = o0.r1, xs = o0.r2;
        if ((is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) && o1.r1 == xt && o1.r2 != xt) {
            uint8_t rhs = o1.r2;
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0 && ops[i2].op == op && ops[i2].r2 == xt && ops[i2].r1 != xt &&
                xmm_d(xt, (uint32_t)i2 + 1u)) {
                uint8_t xd = ops[i2].r1;
                if (xd == xs) {
                    ops[i] = {o1.op, xd, rhs, o0.flags, 0, 0};
                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
                }
                if (xd == rhs && is_fp_comm(o1.op)) {
                    ops[i] = {o1.op, xd, xs, o0.flags, 0, 0};
                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
                }
                if (xd != rhs) {
                    ops[i]  = {op, xd, xs, o0.flags, 0, 0};
                    ops[i1] = {o1.op, xd, rhs, 0, 0, 0};
                    ops[i2].op = IR_NOP; return i2;
                }
            }
        }
        uint16_t xt_bit = (uint16_t)(1u << xt), xs_bit = (uint16_t)(1u << xs);
        int32_t cur = i1;
        for (int skip = 0; skip < 3 && cur >= 0; skip++) {
            IrOp& ot = ops[cur];
            if ((ot.flags & 0x30u) != 0u) break;
            bool folded = false;
            uint8_t top = ot.op;
            if ((is_sd ? is_sd_binop(top) : is_ss_binop(top)) &&
                ot.r2 == xt && ot.r1 != xt && xmm_d(xt, (uint32_t)cur + 1u)) {
                ot.r2 = xs; folded = true;
            } else if (top == (is_sd ? IR_UCOMISD : IR_UCOMISS) &&
                       (ot.r1 == xt || ot.r2 == xt) && xmm_d(xt, (uint32_t)cur + 1u)) {
                if (ot.r1 == xt) ot.r1 = xs;
                if (ot.r2 == xt) ot.r2 = xs;
                folded = true;
            } else if (top == (is_sd ? IR_MOVSD_MX : IR_MOVSS_MX) &&
                       ot.r2 == xt && xmm_d(xt, (uint32_t)cur + 1u)) {
                ot.r2 = xs; folded = true;
            } else if ((top == op || (is_sd ? (top == IR_CVTSD2SS || top == IR_CVTTSD2SI64)
                                            : (top == IR_CVTSS2SD || top == IR_CVTTSS2SI64))) &&
                       ot.r2 == xt && ((top == op && ot.r1 == xt) || xmm_d(xt, (uint32_t)cur + 1u))) {
                ot.r2 = xs; folded = true;
            }
            if (folded) {
                ops[i].op = IR_NOP; return cur;
            }
            if (is_ctrl_flow_op(top)) break;
            uint16_t gu, gd, xu, xd; bool wf, rf;
            regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
            if (((xu | xd) & xt_bit) != 0u || (xd & xs_bit) != 0u) break;
            cur = s3_next_op(ops, (uint32_t)cur, c_e);
        }
    }
    if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM0 && o0.r2 != XMM0) {
        const bool is_sd = (op == IR_MOVSD_RR);
        if ((is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
            o1.r1 == XMM1 && o1.r2 == XMM0 && xmm_d(XMM0, (uint32_t)i1 + 1u)) {
            ops[i].op = IR_NOP; ops[i1].r2 = o0.r2; return i1;
        }
        if (o1.op == (is_sd ? IR_MOVSD_MX : IR_MOVSS_MX) &&
            (o1.flags & 0x30u) == 0u && o1.r2 == XMM0 && xmm_d(XMM0, (uint32_t)i1 + 1u)) {
            ops[i].op = IR_NOP; ops[i1].r2 = o0.r2; return i1;
        }
    }
    if ((op == IR_MOVSD_RR || op == IR_MOVSD_XM || op == IR_MOVQ_XR ||
         op == IR_CVTSI2SD64 || op == IR_CVTSS2SD) &&
        (o0.r1 == XMM0 || o0.r1 == XMM1) &&
        o1.op == IR_MOVSD_RR && o1.r2 == o0.r1 && o1.r1 != o0.r1 &&
        xmm_d(o0.r1, (uint32_t)i1 + 1u)) {
        if (op == IR_MOVSD_RR && o1.r1 == o0.r2) ops[i].op = IR_NOP;
        else ops[i].r1 = o1.r1;
        ops[i1].op = IR_NOP; return -1;
    }
    if ((op == IR_MOVSS_RR || op == IR_MOVSS_XM || op == IR_MOVD_XR ||
         op == IR_CVTSI2SS64 || op == IR_CVTSD2SS) &&
        (o0.r1 == XMM0 || o0.r1 == XMM1) &&
        o1.op == IR_MOVSS_RR && o1.r2 == o0.r1 && o1.r1 != o0.r1 &&
        xmm_d(o0.r1, (uint32_t)i1 + 1u)) {
        if (op == IR_MOVSS_RR && o1.r1 == o0.r2) ops[i].op = IR_NOP;
        else ops[i].r1 = o1.r1;
        ops[i1].op = IR_NOP; return -1;
    }
    if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == XMM1) {
        const bool is_sd = (op == IR_MOVSD_RR);
        const uint8_t mov_op = is_sd ? IR_MOVSD_RR : IR_MOVSS_RR;
        const uint8_t ucom_op = is_sd ? IR_UCOMISD : IR_UCOMISS;
        uint8_t xa = o0.r2;
        if (xa == XMM0 && (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
            o1.r1 == XMM1 && o1.r2 == XMM0) {
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r1 == XMM0 && ops[i2].r2 == XMM1 &&
                xmm_d(XMM1, (uint32_t)i2 + 1u)) {
                ops[i] = {o1.op, XMM0, XMM0, o0.flags, 0, 0};
                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
            }
        }
        if (xa != XMM0 && xa != XMM1 && (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
            o1.r1 == XMM1 && o1.r2 != XMM0 && o1.r2 != XMM1) {
            uint8_t xb = o1.r2;
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r2 == XMM1 && ops[i2].r1 != XMM1 &&
                xmm_d(XMM1, (uint32_t)i2 + 1u)) {
                uint8_t xd = ops[i2].r1;
                if (xd == xa) {
                    ops[i] = {o1.op, xa, xb, o0.flags, 0, 0};
                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
                }
                if (xd == xb && is_fp_comm(o1.op)) {
                    ops[i] = {o1.op, xb, xa, o0.flags, 0, 0};
                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
                }
                if (xd != xb) {
                    ops[i]  = {mov_op, xd, xa, o0.flags, 0, 0};
                    ops[i1] = {o1.op, xd, xb, 0, 0, 0};
                    ops[i2].op = IR_NOP; return i2;
                }
                if (is_fp_comm(o1.op)) {
                    ops[i]  = {mov_op, xd, xb, o0.flags, 0, 0};
                    ops[i1] = {o1.op, xd, xa, 0, 0, 0};
                    ops[i2].op = IR_NOP; return i2;
                }
            }
        }
        if (xa != XMM0 && xa != XMM1 && (is_sd ? is_sd_binop(o1.op) : is_ss_binop(o1.op)) &&
            is_fp_comm(o1.op) && o1.r1 == XMM1 && o1.r2 == XMM0) {
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0 && ops[i2].op == mov_op && ops[i2].r1 == XMM0 && ops[i2].r2 == XMM1 &&
                xmm_d(XMM1, (uint32_t)i2 + 1u)) {
                ops[i] = {o1.op, XMM0, xa, o0.flags, 0, 0};
                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; return -1;
            }
        }
        if (o1.op == mov_op && o1.r1 == XMM0 && o1.r2 != XMM0 && o1.r2 != XMM1) {
            uint8_t xb = o1.r2;
            int32_t i2 = s3_next_op(ops, (uint32_t)i1, c_e);
            if (i2 >= 0) {
                const IrOp& o2 = ops[i2];
                if (o2.op == ucom_op && o2.r1 == XMM1 && o2.r2 == XMM0 &&
                    xmm_d(XMM1, (uint32_t)i2 + 1u) && xmm_d(XMM0, (uint32_t)i2 + 1u)) {
                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                    ops[i2].r1 = xa; ops[i2].r2 = xb; return i2;
                }
                if ((is_sd ? is_sd_binop(o2.op) : is_ss_binop(o2.op)) && o2.r1 == XMM1 && o2.r2 == XMM0) {
                    int32_t i3 = s3_next_op(ops, (uint32_t)i2, c_e);
                    if (i3 >= 0 && ops[i3].op == mov_op && ops[i3].r2 == XMM1) {
                        if (ops[i3].r1 != XMM0 && ops[i3].r1 != XMM1 && xa != XMM0 && xa != XMM1 &&
                            xmm_d(XMM0, (uint32_t)i3 + 1u) && xmm_d(XMM1, (uint32_t)i3 + 1u)) {
                            uint8_t xd = ops[i3].r1;
                            if (xd == xa) {
                                ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return -1;
                            }
                            if (xd == xb && is_fp_comm(o2.op)) {
                                ops[i] = {o2.op, xb, xa, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return -1;
                            }
                            if (xd != xb) {
                                ops[i] = {mov_op, xd, xa, o0.flags, 0, 0};
                                ops[i1] = {o2.op, xd, xb, 0, 0, 0};
                                ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return i3;
                            }
                            if (is_fp_comm(o2.op)) {
                                ops[i] = {mov_op, xd, xb, o0.flags, 0, 0};
                                ops[i1] = {o2.op, xd, xa, 0, 0, 0};
                                ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return i3;
                            }
                        }
                        if (ops[i3].r1 == XMM0) {
                            if (xa == XMM0 && xmm_d(XMM1, (uint32_t)i3 + 1u)) {
                                ops[i] = {o2.op, XMM0, xb, o0.flags, 0, 0};
                                ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return -1;
                            }
                            if (xa != XMM0 && xa != XMM1) {
                                int32_t i4 = s3_next_op(ops, (uint32_t)i3, c_e);
                                if (i4 >= 0 && ops[i4].op == mov_op && ops[i4].r2 == XMM0 &&
                                    ops[i4].r1 != XMM0 && ops[i4].r1 != XMM1 &&
                                    xmm_d(XMM0, (uint32_t)i4 + 1u) && xmm_d(XMM1, (uint32_t)i4 + 1u)) {
                                    uint8_t xd = ops[i4].r1;
                                    if (xd == xa) {
                                        ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                        ops[i3].op = IR_NOP; ops[i4].op = IR_NOP; return -1;
                                    }
                                    if (xd == xb && is_fp_comm(o2.op)) {
                                        ops[i] = {o2.op, xb, xa, o0.flags, 0, 0};
                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                        ops[i3].op = IR_NOP; ops[i4].op = IR_NOP; return -1;
                                    }
                                    if (xd != xb) {
                                        ops[i] = {mov_op, xd, xa, o0.flags, 0, 0};
                                        ops[i1] = {o2.op, xd, xb, 0, 0, 0};
                                        ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; ops[i4].op = IR_NOP; return i4;
                                    }
                                    if (is_fp_comm(o2.op)) {
                                        ops[i] = {mov_op, xd, xb, o0.flags, 0, 0};
                                        ops[i1] = {o2.op, xd, xa, 0, 0, 0};
                                        ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; ops[i4].op = IR_NOP; return i4;
                                    }
                                }
                                if (xmm_d(XMM1, (uint32_t)i3 + 1u)) {
                                    ops[i] = {mov_op, XMM0, xa, o0.flags, 0, 0};
                                    ops[i1] = {o2.op, XMM0, xb, 0, 0, 0};
                                    ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return i3;
                                }
                            }
                        }
                    }
                }
                if ((is_sd ? is_sd_binop(o2.op) : is_ss_binop(o2.op)) &&
                    is_fp_comm(o2.op) && o2.r1 == XMM0 && o2.r2 == XMM1 &&
                    xa != XMM0 && xa != XMM1 && xmm_d(XMM1, (uint32_t)i2 + 1u)) {
                    int32_t i3 = s3_next_op(ops, (uint32_t)i2, c_e);
                    if (i3 >= 0 && ops[i3].op == mov_op && ops[i3].r2 == XMM0 &&
                        ops[i3].r1 == xa && xmm_d(XMM0, (uint32_t)i3 + 1u)) {
                        ops[i] = {o2.op, xa, xb, o0.flags, 0, 0};
                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; return -1;
                    }
                    ops[i].op = IR_NOP; ops[i2].r2 = xa; return i2;
                }
            }
        }
    }
    #undef xmm_d
    return -2;
}

// Cold __noinline__ helper for P4e-lea2 (LEA base+d1 -> memory op folding across 0..max_skip-1 ops)
__device__ __noinline__ int32_t s3_peephole_lea2(
    IrOp* __restrict__ ops, const OptWarpSmem& ws, uint32_t i, int32_t i1, uint8_t rt, uint8_t base, int64_t d1,
    int max_skip, uint32_t c_s, uint32_t c_e, uint32_t shift, uint32_t lane, uint32_t live_out_gpxmm)
{
    uint16_t rt_bit = (uint16_t)(1u << rt);
    uint16_t bs_bit = (uint16_t)(1u << base);
    int32_t cur = i1;
    for (int skip = 0; skip < max_skip && cur >= 0; skip++) {
        IrOp& ot = ops[cur];
        if ((ot.flags & 0x30u) != 0u) break;
        bool is_ld = is_gp_load_any(ot.op) || ot.op == IR_MOVSD_XM || ot.op == IR_MOVSS_XM;
        bool is_st = is_gp_store_any(ot.op) || ot.op == IR_MOVSD_MX || ot.op == IR_MOVSS_MX;
        if (is_ld && ot.r2 == rt) {
            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
            bool dead_ok = (is_gp_load_any(ot.op) && ot.r1 == rt) ||
                           s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm);
            if (dead_ok && sum >= -2147483648LL && sum <= 2147483647LL) {
                ot.r2 = base; ot.imm = (uint64_t)sum;
                ops[i].op = IR_NOP;
                return cur;
            }
            break;
        }
        if (is_st && ot.r1 == rt && (!is_gp_store_any(ot.op) || ot.r2 != rt)) {
            int64_t sum = d1 + (int64_t)(int32_t)(int64_t)ot.imm;
            if (sum >= -2147483648LL && sum <= 2147483647LL &&
                s3_gp_dead(ws, rt, (uint32_t)cur + 1u, c_s, shift, lane, live_out_gpxmm)) {
                ot.r1 = base; ot.imm = (uint64_t)sum;
                ops[i].op = IR_NOP;
                return cur;
            }
            break;
        }
        if (is_ctrl_flow_op(ot.op)) break;
        uint16_t gu, gd, xu, xd; bool wf, rf;
        regalloc_op_effects(ot, gu, gd, xu, xd, wf, rf);
        if (((gu | gd) & rt_bit) != 0u || (gd & bs_bit) != 0u) break;
        cur = s3_next_op(ops, (uint32_t)cur, c_e);
    }
    return -2;
}

__device__ __noinline__ void opt_regalloc_step3_o2(
    IrOp* __restrict__ ops,
    uint32_t n,
    uint32_t lane,
    OptWarpSmem& ws,
    RegAllocWarpScratch& gws,
    bool func_ret_rdx,
    bool func_ret_xmm1,
    bool func_has_xmm)
{
    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0u; };
    auto is_full64_equiv = [&](uint8_t mov_op, uint8_t reg) -> bool {
        if (mov_op == IR_MOV_RR64) return true;
        if (mov_op == IR_MOVSXD_RR) return gws.uniform_pk[reg] == 2u;
        if (mov_op == IR_MOV_RR32)  return gws.uniform_pk[reg] == 3u;
        return false;
    };
    auto is_work_gp = [](uint8_t r) -> bool {
        return r < 16u && r != RAX && r != RSP && r != RBP;
    };

    const uint32_t RET_LIVE_GPXMM =
        ((1u << RAX) | (1u << RBX) | (1u << RSP) | (1u << RBP) |
         (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15) |
         (func_ret_rdx ? (1u << RDX) : 0u)) |
        (((1u << XMM0) | (func_ret_xmm1 ? (1u << XMM1) : 0u)) << 16);

    const int max_s3_passes = (n <= 16384u) ? 2 : 1;
    const int p4d_skip_lim  = (n <= 1024u) ? 3 : 1;
    const int lea2_skip_lim = (n <= 1024u) ? 4 : 1;
    for (uint32_t t0 = 0u; t0 < n; t0 += RA_S3_TILE) {
        const uint32_t t1 = (t0 + RA_S3_TILE < n) ? (t0 + RA_S3_TILE) : n;
        const uint32_t tile_len = t1 - t0;

        for (int pass = 0; pass < max_s3_passes; pass++) {
            uint32_t c_s, c_e;
            if (tile_len < 64u) {
                c_s = (lane == 0u) ? t0 : t1;
                c_e = t1;
            } else if ((pass & 1) == 0) {
                uint32_t ch = (tile_len + 31u) >> 5;
                c_s = t0 + lane * ch;
                if (c_s > t1) c_s = t1;
                c_e = (c_s + ch < t1) ? (c_s + ch) : t1;
            } else {
                uint32_t ch = (tile_len + 30u) / 31u;
                uint32_t half = ch >> 1;
                if (lane == 0u) {
                    c_s = t0;
                    c_e = (t0 + half < t1) ? (t0 + half) : t1;
                } else {
                    c_s = t0 + half + (lane - 1u) * ch;
                    if (c_s > t1) c_s = t1;
                    c_e = (c_s + ch < t1) ? (c_s + ch) : t1;
                }
            }

            // Phase L1 (32-lane parallel): O(1) LUT backward transfer scan into 20-cycle zero-bank-conflict SMEM!
            const uint32_t shift = (tile_len < 64u) ? 0u : 5u;
            uint32_t U = 0u, K = 0u;
            uint8_t ufl = 0u, kfl = 0u;
            if (c_s < c_e) {
                for (int32_t k = (int32_t)c_e - 1; k >= (int32_t)c_s; k--) {
                    uint32_t idx = (((uint32_t)k - c_s) << shift) | lane;
                    ws.s3_u[idx]  = U;
                    ws.s3_k[idx]  = K;
                    ws.s3_fl[idx] = (uint8_t)(ufl | (kfl << 1));

                    const IrOp o = ops[k];
                    uint8_t op = o.op;
                    if (op == IR_NOP) continue;
                    if (op == IR_LEAVE || op == IR_RET) {
                        U = RET_LIVE_GPXMM; K = 0xFFFFFFFFu;
                        ufl = 0u; kfl = 1u;
                    } else if (op == IR_JMP) {
                        uint32_t tgt = (uint32_t)o.imm;
                        if (tgt > (uint32_t)k && tgt < c_e) {
                            uint32_t tidx = ((tgt - 1u - c_s) << shift) | lane;
                            U = ws.s3_u[tidx]; K = ws.s3_k[tidx];
                            uint8_t f = ws.s3_fl[tidx];
                            ufl = f & 1u; kfl = (f >> 1) & 1u;
                        } else if (tgt == c_e) {
                            U = 0u; K = 0u; ufl = 0u; kfl = 0u;
                        } else {
                            U = 0xFFFFFFFFu; K = 0xFFFFFFFFu; ufl = 1u; kfl = 1u;
                        }
                    } else if (op == IR_JCC) {
                        uint32_t tgt = (uint32_t)o.imm;
                        if (tgt > (uint32_t)k && tgt < c_e) {
                            uint32_t tidx = ((tgt - 1u - c_s) << shift) | lane;
                            U |= ws.s3_u[tidx]; K &= ws.s3_k[tidx];
                        } else if (tgt == c_e) {
                            K = 0u;
                        } else {
                            U = 0xFFFFFFFFu; K = 0xFFFFFFFFu;
                        }
                        ufl = 1u; kfl = 1u;
                    } else if (op == IR_UD2 || op == IR_INLINE_ASM || op == IR_RAW_BYTES ||
                               op == IR_ASM_BARRIER || op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET ||
                               (op == IR_CALL_R64 && o.r2 == 1u)) {
                        U = 0xFFFFFFFFu; K = 0xFFFFFFFFu; ufl = 1u; kfl = 1u;
                    } else {
                        uint16_t gu, gd, xu, xd; bool wf, rf;
                        regalloc_op_effects(o, gu, gd, xu, xd, wf, rf);
                        uint32_t um = (uint32_t)gu | ((uint32_t)xu << 16);
                        uint32_t dm = (uint32_t)gd | ((uint32_t)xd << 16);
                        U = um | (U & ~dm);
                        K |= dm;
                        if (wf) { ufl = 0u; kfl = 1u; }
                        if (rf) { ufl = 1u; kfl = 1u; }
                    }
                }
            }

            // Phase L1.5 (5-step warp suffix composition — ZERO Phase L2 needed; evaluated on-demand!)
            uint32_t cU = U, cK = K;
            uint32_t cUf = ufl, cKf = kfl;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t nU  = __shfl_down_sync(0xFFFFFFFFu, cU, off);
                uint32_t nK  = __shfl_down_sync(0xFFFFFFFFu, cK, off);
                uint32_t nUf = __shfl_down_sync(0xFFFFFFFFu, cUf, off);
                uint32_t nKf = __shfl_down_sync(0xFFFFFFFFu, cKf, off);
                if (lane + (uint32_t)off < 32u) {
                    cU  = cU | (nU & ~cK);
                    cK  = cK | nK;
                    cUf = cUf | (nUf & ~cKf);
                    cKf = cKf | nKf;
                }
            }
            uint32_t live_in_gpxmm = cU | ~cK;
            uint32_t live_in_fl    = cUf | (1u & ~cKf);
            uint32_t next_in_gpxmm = __shfl_down_sync(0xFFFFFFFFu, live_in_gpxmm, 1);
            uint32_t next_in_fl    = __shfl_down_sync(0xFFFFFFFFu, live_in_fl, 1);
            const uint32_t live_out_gpxmm = (lane < 31u) ? next_in_gpxmm : 0xFFFFFFFFu;
            const uint8_t  live_out_fl    = (lane < 31u) ? (uint8_t)next_in_fl : 1u;

            #define next_op(IDX, CE)   s3_next_op(ops, (IDX), (CE))
            #define gp_dead(R, S)      s3_gp_dead(ws, (R), (S), c_s, shift, lane, live_out_gpxmm)
            #define xmm_dead(R, S)     s3_xmm_dead(ws, (R), (S), c_s, shift, lane, live_out_gpxmm)
            #define fl_dead(S)         s3_fl_dead(ws, (S), c_s, shift, lane, live_out_fl)

            uint32_t my_chg = 0u;
            IrOp prev_o; prev_o.op = IR_NOP; prev_o.flags = 0u; prev_o.r1 = 0u; prev_o.r2 = 0u; prev_o.aux = 0u; prev_o.imm = 0ULL;

            for (uint32_t i = c_s; i < c_e; i++) {
                if (is_tgt_c(i)) prev_o.op = IR_NOP;
                IrOp o0 = ops[i];
                uint8_t op = o0.op;
                if (op == IR_NOP) continue;
                if ((o0.flags & 0x30u) != 0u) { prev_o = o0; continue; }

                // Step A: Zero-lookahead & consumer-anchored peepholes (ZERO next_op / refresh_live!)
                if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o0.r1 == o0.r2) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }
                if (op == IR_MOV_RR32 && o0.r1 == o0.r2 && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    uint8_t zdst = 0u;
                    if (is_gp_zext32_producer(prev_o, zdst) && zdst == o0.r1) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                if (op == IR_MOVSXD_RR && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    uint8_t ndst = 0u;
                    bool is_sext_or_nn = is_nonneg_i32_producer(prev_o, ndst);
                    if (!is_sext_or_nn && (prev_o.op == IR_MOVSXD_RR || prev_o.op == IR_MOVSXD_RM)) {
                        ndst = prev_o.r1; is_sext_or_nn = true;
                    }
                    if (is_sext_or_nn && ndst == o0.r2) {
                        if (o0.r1 == ndst) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            continue;
                        }
                        ops[i].op = IR_MOV_RR64; o0.op = IR_MOV_RR64; op = IR_MOV_RR64; my_chg = 1u;
                    }
                }
                if (op == IR_MOVZX_RR8 && o0.r1 == o0.r2 && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    uint8_t pop = prev_o.op;
                    if (((pop == IR_AND_RI32 || pop == IR_AND_RI64) && prev_o.imm <= 0xFFULL && prev_o.r1 == o0.r1) ||
                        ((pop == IR_MOVZX_RM8 || pop == IR_MOVZX_RR8) && prev_o.r1 == o0.r1) ||
                        (pop == IR_SETCC && prev_o.r2 == o0.r1)) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                if (op == IR_MOVZX_RR16 && o0.r1 == o0.r2 && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    uint8_t pop = prev_o.op;
                    if (((pop == IR_AND_RI32 || pop == IR_AND_RI64) && prev_o.imm <= 0xFFFFULL && prev_o.r1 == o0.r1) ||
                        ((pop == IR_MOVZX_RM16 || pop == IR_MOVZX_RR16 || pop == IR_MOVZX_RM8 || pop == IR_MOVZX_RR8) && prev_o.r1 == o0.r1)) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                if (op == IR_MOVSX_RR8 && o0.r1 == o0.r2 && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    if ((prev_o.op == IR_MOVSX_RM8 || prev_o.op == IR_MOVSX_RR8) && prev_o.r1 == o0.r1) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                if (op == IR_MOVSX_RR16 && o0.r1 == o0.r2 && prev_o.op != IR_NOP && (prev_o.flags & 0x30u) == 0u) {
                    if ((prev_o.op == IR_MOVSX_RM16 || prev_o.op == IR_MOVSX_RR16 ||
                         prev_o.op == IR_MOVSX_RM8  || prev_o.op == IR_MOVSX_RR8) && prev_o.r1 == o0.r1) {
                        ops[i].op = IR_NOP; my_chg = 1u;
                        continue;
                    }
                }
                // Dead scratch moves & dead MOV_RI
                if (func_has_xmm && (op == IR_MOVSD_RR || op == IR_MOVSS_RR) &&
                    (o0.r1 == XMM0 || o0.r1 == XMM1) && xmm_dead(o0.r1, i + 1u)) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }
                if (func_has_xmm && (op == IR_MOVQ_XR || op == IR_MOVD_XR) && xmm_dead(o0.r1, i + 1u)) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }
                if ((op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR ||
                     op == IR_MOVZX_RR8 || op == IR_MOVSX_RR8 || op == IR_MOVZX_RR16 || op == IR_MOVSX_RR16 ||
                     op == IR_MOVQ_RX || op == IR_MOVD_RX) &&
                    (o0.r1 == RAX || o0.r1 == RCX) && gp_dead(o0.r1, i + 1u)) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }
                if ((op == IR_MOV_RI64 || op == IR_MOV_RI32) &&
                    o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP &&
                    gp_dead(o0.r1, i + 1u) && (o0.imm != 0ULL || fl_dead(i + 1u))) {
                    ops[i].op = IR_NOP; my_chg = 1u;
                    continue;
                }

                // Step B: Tight category pre-filter — skip ~80% of ops with ZERO next_op calls!
                bool is_gpmov = (op == IR_MOV_RR64 || op == IR_MOV_RR32 || op == IR_MOVSXD_RR);
                bool is_gpri  = (op == IR_MOV_RI64 || op == IR_MOV_RI32) &&
                                o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP;
                bool is_comm  = (is_comm_gp32(op) || is_comm_gp64(op)) &&
                                o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                                o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP;
                bool is_lea   = (op == IR_LEA || op == IR_ADD_RI64 || op == IR_SUB_RI64) &&
                                o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP;
                bool is_xmm   = func_has_xmm &&
                                (op == IR_MOVSD_RR || op == IR_MOVSS_RR || op == IR_MOVSD_XM || op == IR_MOVSS_XM ||
                                 op == IR_MOVQ_XR  || op == IR_MOVD_XR  || op == IR_CVTSI2SD64 || op == IR_CVTSI2SS64 ||
                                 op == IR_CVTSS2SD || op == IR_CVTSD2SS);
                bool is_misc  = (!is_gpmov && !is_gpri && !is_comm && !is_lea && !is_xmm) &&
                                ((o0.r1 == RAX &&
                                  (op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                                   op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16 ||
                                   op == IR_LEA_SIB || op == IR_LEA_RIP_RELOC || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
                                   op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32 || op == IR_SHL_I64 ||
                                   op == IR_POPCNT64 || op == IR_POPCNT32 || op == IR_MOVQ_RX || op == IR_MOVD_RX ||
                                   op == IR_CVTTSD2SI64 || op == IR_CVTTSS2SI64)) ||
                                 (o0.r1 == RCX && (op == IR_MOV_RM32 || op == IR_MOV_RM64)) ||
                                 (op == IR_MOVZX_RR8 && o0.r1 == o0.r2 && o0.r1 < 16u) ||
                                 (op == IR_AND_RI32 && o0.imm == 0xFFULL && o0.r1 < 16u));
                if (!is_gpmov && !is_gpri && !is_comm && !is_lea && !is_xmm && !is_misc) {
                    prev_o = o0;
                    continue;
                }

                // Step C: Hoist next_op(i, c_e) ONCE + mutually exclusive dispatch + single dirty_to refresh!
                int32_t i1 = next_op(i, c_e);
                if (i1 < 0) { prev_o = o0; continue; }
                const IrOp o1 = ops[i1];
                int32_t dirty_to = -1;

                do {
                    if (is_gpmov) {
                        // P0h: Redundant `MOV_RR32 r, r` right before a 32-bit consumer of `r`
                        if (op == IR_MOV_RR32 && o0.r1 == o0.r2 && o0.r1 < 16u && o0.r1 != RSP && o0.r1 != RBP) {
                            if ((o1.flags & 0x30u) == 0u &&
                                (is_gp_32_overwrite_only(o1, o0.r1) ||
                                 (is_gp_32_read_only(o1, o0.r1) && gp_dead(o0.r1, (uint32_t)i1 + 1u)))) {
                                ops[i].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                        }
                        // P0c: Redundant `MOVSXD_RR RAX, RAX` before `MOVSXD_RR dst, RAX`
                        if (op == IR_MOVSXD_RR && o0.r1 == RAX && o0.r2 == RAX) {
                            if (o1.op == IR_MOVSXD_RR && o1.r2 == RAX && o1.r1 != RAX && gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                        }
                        // P0d: Store-reload / copy-back elimination
                        if ((op == IR_MOV_RR64 || op == IR_MOV_RR32) && o1.op == op && o1.r1 == o0.r2 && o1.r2 == o0.r1) {
                            if ((op != IR_MOV_RR32) || (o0.r2 == RAX) || (gws.uniform_pk[o0.r2] == 3u)) {
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                        }
                        // P1b-2addr: General 2-address GP ALU shuttle coalescing
                        if ((op == IR_MOV_RR64 || op == IR_MOV_RR32) &&
                            o0.r1 < 16u && o0.r2 < 16u && o0.r1 != o0.r2 &&
                            o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP &&
                            (o1.flags & 0x30u) == 0u &&
                            ((op == IR_MOV_RR64) ? is_gp64_2addr_alu(o1, o0.r1, o0.r2) : is_gp32_2addr_alu(o1, o0.r1, o0.r2))) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (((op == IR_MOV_RR64) && ops[i2].op == IR_MOV_RR64) ||
                                 ((op == IR_MOV_RR32) && (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64))) &&
                                ops[i2].r1 == o0.r2 && ops[i2].r2 == o0.r1 &&
                                gp_dead(o0.r1, (uint32_t)i2 + 1u)) {
                                ops[i1].r1 = o0.r2;
                                ops[i].op  = IR_NOP;
                                ops[i2].op = IR_NOP; my_chg = 1u;
                                dirty_to = i2;
                                break;
                            }
                        }
                        // P4e-lea1: `MOV_RR64 rt, base; ADD/SUB_RI64 rt, imm32; [MOV_RR64 dst, rt]` -> `IR_LEA`
                        if (op == IR_MOV_RR64 && o0.r1 < 16u && o0.r2 < 16u &&
                            o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP &&
                            (o1.flags & 0x30u) == 0u &&
                            (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64) && o1.r1 == o0.r1) {
                            int64_t disp = (o1.op == IR_ADD_RI64) ? (int64_t)o1.imm : -(int64_t)o1.imm;
                            if (disp >= -2147483648LL && disp <= 2147483647LL) {
                                int32_t i2 = next_op((uint32_t)i1, c_e);
                                if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                    ops[i2].op == IR_MOV_RR64 && ops[i2].r2 == o0.r1 &&
                                    ops[i2].r1 < 16u && ops[i2].r1 != RSP && ops[i2].r1 != RBP &&
                                    gp_dead(o0.r1, (uint32_t)i2 + 1u) && fl_dead((uint32_t)i2 + 1u)) {
                                    ops[i] = {IR_LEA, ops[i2].r1, o0.r2, o0.flags, 0u, (uint64_t)disp};
                                    ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; my_chg = 1u;
                                    break;
                                }
                                if (fl_dead((uint32_t)i1 + 1u) &&
                                    !(i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                      ops[i2].op == IR_MOV_RR64 && ops[i2].r1 == o0.r2 && ops[i2].r2 == o0.r1)) {
                                    ops[i] = {IR_LEA, o0.r1, o0.r2, o0.flags, 0u, (uint64_t)disp};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    break;
                                }
                            }
                        }
                        // P4c: `MOV_RR64 RCX, pbase; <COMM_GP64|CMP_RR32/64>`
                        if (op == IR_MOV_RR64 && o0.r1 == RCX && is_work_gp(o0.r2) && o0.r2 != RCX &&
                            gp_dead(RCX, (uint32_t)i1 + 1u)) {
                            if (is_comm_gp64(o1.op) && o1.r1 == RAX && o1.r2 == RCX) {
                                ops[i].op = IR_NOP; ops[i1].r2 = o0.r2; my_chg = 1u;
                                dirty_to = i1;
                                break;
                            }
                            if ((o1.op == IR_CMP_RR32 || o1.op == IR_CMP_RR64) && o1.r1 == RCX && o1.r2 != RCX) {
                                ops[i].op = IR_NOP; ops[i1].r1 = o0.r2; my_chg = 1u;
                                dirty_to = i1;
                                break;
                            }
                        }
                        // P3b: `MOV_RR64 RCX, RAX; MOV_RR* RAX, p2; <COMM_ALU> RAX, RCX`
                        if (op == IR_MOV_RR64 && o0.r1 == RCX && o0.r2 == RAX &&
                            (o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) &&
                            o1.r1 == RAX && is_work_gp(o1.r2) && o1.r2 != RCX) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0) {
                                const IrOp& o2 = ops[i2];
                                bool match64 = is_comm_gp64(o2.op) && is_full64_equiv(o1.op, o1.r2);
                                bool match32 = is_comm_gp32(o2.op);
                                if ((match64 || match32) && o2.r1 == RAX && o2.r2 == RCX &&
                                    gp_dead(RCX, (uint32_t)i2 + 1u)) {
                                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                                    ops[i2].r2 = o1.r2; my_chg = 1u;
                                    dirty_to = i2;
                                    break;
                                }
                            }
                        }
                        if (o0.r1 == RAX) {
                            if (is_work_gp(o0.r2)) {
                                uint8_t p = o0.r2;
                                // P2a: `MOV RAX, p; CMP_RI64/32 RAX, imm` -> `CMP_RI p, imm`
                                if ((o1.op == IR_CMP_RI64 || o1.op == IR_CMP_RI32) && o1.r1 == RAX &&
                                    ((o1.flags & 4u) != 0u || gp_dead(RAX, (uint32_t)i1 + 1u))) {
                                    if ((o1.op == IR_CMP_RI32) || is_full64_equiv(op, p)) {
                                        ops[i].op = IR_NOP; ops[i1].r1 = p; my_chg = 1u;
                                        dirty_to = i1;
                                        break;
                                    }
                                }
                                // P4a: Register-saved PUSH RAX ... POP RCX elimination (cold __noinline__ helper)
                                if (n <= 4096u && p != RCX && o1.op == IR_PUSH && o1.r1 == RAX) {
                                    int32_t res = s3_peephole_p4a(ops, ws, i, i1, p, is_full64_equiv(op, p),
                                                                  c_s, c_e, shift, lane, live_out_gpxmm);
                                    if (res >= 0) { my_chg = 1u; dirty_to = res; break; }
                                }
                                int32_t i2 = next_op((uint32_t)i1, c_e);
                                if (i2 >= 0) {
                                    // P1: In-place GP unary & immediate updates (64-bit, u32, s32)
                                    if (op == IR_MOV_RR64 && is_unary_imm_gp64(o1) &&
                                        ops[i2].op == IR_MOV_RR64 && ops[i2].r1 == p && ops[i2].r2 == RAX) {
                                        bool rdead = gp_dead(RAX, (uint32_t)i2 + 1u);
                                        IrOp fused = o1; fused.r1 = p;
                                        if (fused.op == IR_IMUL_RRI64) fused.r2 = p;
                                        fused.flags = (uint8_t)(o0.flags | (o1.flags & ~1u));
                                        ops[i] = fused;
                                        ops[i1] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0} : IrOp{IR_MOV_RR64, RAX, p, 0, 0, 0};
                                        ops[i2].op = IR_NOP; my_chg = 1u;
                                        if (!rdead) dirty_to = i2;
                                        break;
                                    }
                                    if (op == IR_MOV_RR32 && is_unary_imm_gp32(o1) &&
                                        ops[i2].op == IR_MOV_RR32 && ops[i2].r1 == p && ops[i2].r2 == RAX) {
                                        bool rdead = gp_dead(RAX, (uint32_t)i2 + 1u);
                                        IrOp fused = o1; fused.r1 = p;
                                        if (fused.op == IR_IMUL_RRI32) fused.r2 = p;
                                        fused.flags = (uint8_t)(o0.flags | (o1.flags & ~1u));
                                        ops[i] = fused;
                                        ops[i1] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0} : IrOp{IR_MOV_RR32, RAX, p, 0, 0, 0};
                                        ops[i2].op = IR_NOP; my_chg = 1u;
                                        if (!rdead) dirty_to = i2;
                                        break;
                                    }
                                    if ((op == IR_MOVSXD_RR || op == IR_MOV_RR64) &&
                                        (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64 ||
                                         o1.op == IR_ADD_RI32 || o1.op == IR_SUB_RI32) &&
                                        o1.r1 == RAX &&
                                        (int64_t)o1.imm >= -2147483648LL && (int64_t)o1.imm <= 2147483647LL) {
                                        int32_t i_sx = -1, i_st = i2;
                                        if (ops[i2].op == IR_MOVSXD_RR && ops[i2].r1 == RAX && ops[i2].r2 == RAX) {
                                            i_sx = i2;
                                            i_st = next_op((uint32_t)i2, c_e);
                                        }
                                        if (i_st >= 0 && ops[i_st].op == IR_MOVSXD_RR &&
                                            ops[i_st].r1 == p && ops[i_st].r2 == RAX) {
                                            bool is_64 = (o1.op == IR_ADD_RI64 || o1.op == IR_SUB_RI64);
                                            if (!is_64 || fl_dead((uint32_t)i_st + 1u)) {
                                                bool rdead = gp_dead(RAX, (uint32_t)i_st + 1u);
                                                uint8_t aop = (o1.op == IR_ADD_RI64 || o1.op == IR_ADD_RI32) ? IR_ADD_RI32 : IR_SUB_RI32;
                                                ops[i]  = {aop, p, 0, o0.flags, 0, o1.imm};
                                                ops[i1] = {IR_MOVSXD_RR, p, p, 0, 0, 0};
                                                if (i_sx >= 0) ops[i_sx].op = IR_NOP;
                                                ops[i_st] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0} : IrOp{IR_MOV_RR64, RAX, p, 0, 0, 0};
                                                my_chg = 1u;
                                                dirty_to = i_st;
                                                break;
                                            }
                                        }
                                    }
                                    // P2b: `MOV RAX, p1; MOV RCX, RAX; <load RAX>; <CMP/ALU>; [MOV p1, RAX]`
                                    if (o1.op == IR_MOV_RR64 && o1.r1 == RCX && o1.r2 == RAX && p != RCX) {
                                        const IrOp& o2 = ops[i2];
                                        int32_t i3 = next_op((uint32_t)i2, c_e);
                                        if (i3 >= 0) {
                                            const IrOp& o3 = ops[i3];
                                            if ((o2.op == IR_MOV_RR64 || o2.op == IR_MOV_RR32 || o2.op == IR_MOVSXD_RR) &&
                                                o2.r1 == RAX && is_work_gp(o2.r2) && o2.r2 != RCX) {
                                                uint8_t p2 = o2.r2;
                                                if ((o3.op == IR_CMP_RR64 || o3.op == IR_CMP_RR32) &&
                                                    o3.r1 == RCX && o3.r2 == RAX &&
                                                    ((o3.flags & 4u) != 0u ||
                                                     (gp_dead(RAX, (uint32_t)i3 + 1u) && gp_dead(RCX, (uint32_t)i3 + 1u)))) {
                                                    if ((o3.op == IR_CMP_RR32) || (is_full64_equiv(op, p) && is_full64_equiv(o2.op, p2))) {
                                                        ops[i].op = IR_NOP; ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                                        ops[i3].r1 = p; ops[i3].r2 = p2; my_chg = 1u;
                                                        dirty_to = i3;
                                                        break;
                                                    }
                                                }
                                                if ((is_comm_gp64(o3.op) || is_comm_gp32(o3.op)) && o3.r1 == RAX && o3.r2 == RCX) {
                                                    int32_t i4 = next_op((uint32_t)i3, c_e);
                                                    bool is64 = is_comm_gp64(o3.op);
                                                    if (i4 >= 0 && ops[i4].r1 == p && ops[i4].r2 == RAX &&
                                                        ((is64 && op == IR_MOV_RR64 && o2.op == IR_MOV_RR64 && ops[i4].op == IR_MOV_RR64) ||
                                                         (!is64 && op == IR_MOV_RR32 && o2.op == IR_MOV_RR32 && ops[i4].op == IR_MOV_RR32)) &&
                                                        gp_dead(RCX, (uint32_t)i4 + 1u)) {
                                                        bool rdead = gp_dead(RAX, (uint32_t)i4 + 1u);
                                                        ops[i] = {o3.op, p, p2, o0.flags, 0, 0};
                                                        ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP;
                                                        ops[i4] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                                                        : IrOp{is64 ? IR_MOV_RR64 : IR_MOV_RR32, RAX, p, 0, 0, 0};
                                                        my_chg = 1u;
                                                        if (!rdead) dirty_to = i4;
                                                        break;
                                                    }
                                                    if ((!is64 || is_full64_equiv(op, p)) && gp_dead(RCX, (uint32_t)i3 + 1u)) {
                                                        ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                                                        ops[i3].r2 = p; my_chg = 1u;
                                                        dirty_to = i3;
                                                        break;
                                                    }
                                                }
                                                if ((o3.op == IR_SUB_RR64 || o3.op == IR_SUB_RR32) && o3.r1 == RCX && o3.r2 == RAX) {
                                                    int32_t i4 = next_op((uint32_t)i3, c_e);
                                                    bool is64 = (o3.op == IR_SUB_RR64);
                                                    if (i4 >= 0 && ops[i4].op == (is64 ? IR_MOV_RR64 : IR_MOV_RR32) &&
                                                        ops[i4].r1 == RAX && ops[i4].r2 == RCX) {
                                                        int32_t i5 = next_op((uint32_t)i4, c_e);
                                                        if (i5 >= 0 && ops[i5].r1 == p && ops[i5].r2 == RAX &&
                                                            ((is64 && op == IR_MOV_RR64 && o2.op == IR_MOV_RR64 && ops[i5].op == IR_MOV_RR64) ||
                                                             (!is64 && op == IR_MOV_RR32 && o2.op == IR_MOV_RR32 && ops[i5].op == IR_MOV_RR32)) &&
                                                            gp_dead(RCX, (uint32_t)i5 + 1u)) {
                                                            bool rdead = gp_dead(RAX, (uint32_t)i5 + 1u);
                                                            ops[i] = {o3.op, p, p2, o0.flags, 0, 0};
                                                            ops[i1].op = IR_NOP; ops[i2].op = IR_NOP; ops[i3].op = IR_NOP; ops[i4].op = IR_NOP;
                                                            ops[i5] = rdead ? IrOp{IR_NOP, 0, 0, 0, 0, 0}
                                                                            : IrOp{is64 ? IR_MOV_RR64 : IR_MOV_RR32, RAX, p, 0, 0, 0};
                                                            my_chg = 1u;
                                                            if (!rdead) dirty_to = i5;
                                                            break;
                                                        }
                                                        if ((!is64 || is_full64_equiv(o2.op, p2)) && gp_dead(RCX, (uint32_t)i4 + 1u)) {
                                                            ops[i1].op = IR_NOP; ops[i2].op = IR_NOP;
                                                            ops[i3].r1 = RAX; ops[i3].r2 = p2;
                                                            ops[i4].op = IR_NOP; my_chg = 1u;
                                                            dirty_to = i4;
                                                            break;
                                                        }
                                                    }
                                                }
                                            }
                                            if ((o2.op == IR_MOV_RM64 || o2.op == IR_MOV_RM32 || o2.op == IR_MOVSXD_RM) &&
                                                (o2.flags & 0x30u) == 0u && o2.r1 == RAX && o2.r2 != RAX && o2.r2 != RCX &&
                                                (is_comm_gp64(o3.op) || is_comm_gp32(o3.op)) && o3.r1 == RAX && o3.r2 == RCX) {
                                                bool is64 = is_comm_gp64(o3.op);
                                                int32_t i4 = next_op((uint32_t)i3, c_e);
                                                if (i4 >= 0 && ops[i4].r1 == p && ops[i4].r2 == RAX &&
                                                    ((is64 && op == IR_MOV_RR64 && ops[i4].op == IR_MOV_RR64) ||
                                                     (!is64 && op == IR_MOV_RR32 && ops[i4].op == IR_MOV_RR32)) &&
                                                    gp_dead(RAX, (uint32_t)i4 + 1u) && gp_dead(RCX, (uint32_t)i4 + 1u)) {
                                                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                                                    ops[i3].r1 = p; ops[i3].r2 = RAX;
                                                    ops[i4].op = IR_NOP; my_chg = 1u;
                                                    dirty_to = i4;
                                                    break;
                                                }
                                                if ((!is64 || is_full64_equiv(op, p)) && gp_dead(RCX, (uint32_t)i3 + 1u)) {
                                                    ops[i].op = IR_NOP; ops[i1].op = IR_NOP;
                                                    ops[i3].r2 = p; my_chg = 1u;
                                                    dirty_to = i3;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            // P3a (MOV_RR* into RAX -> MOV dst, RAX)
                            if ((o1.flags & 0x30u) == 0u &&
                                (o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) &&
                                o1.r2 == RAX && is_work_gp(o1.r1) && gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                uint8_t dst = o1.r1;
                                if (op == IR_MOV_RR64 && o1.op == IR_MOV_RR64) {
                                    ops[i] = (dst == o0.r2) ? IrOp{IR_NOP, 0, 0, o0.flags, 0, 0}
                                                            : IrOp{IR_MOV_RR64, dst, o0.r2, o0.flags, 0, 0};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    break;
                                } else if (op == IR_MOV_RR32 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64)) {
                                    ops[i] = {IR_MOV_RR32, dst, o0.r2, o0.flags, 0, 0};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    break;
                                } else if (op == IR_MOVSXD_RR && (o1.op == IR_MOVSXD_RR || o1.op == IR_MOV_RR64)) {
                                    ops[i] = {IR_MOVSXD_RR, dst, o0.r2, o0.flags, 0, 0};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                    break;
                                }
                            }
                        }
                        // P4d (fallback): General GP source-copy folding (cold __noinline__ helper)
                        if (o0.r1 != o0.r2 && o0.r1 < 16u && o0.r2 < 16u &&
                            o0.r1 != RSP && o0.r1 != RBP && o0.r2 != RSP && o0.r2 != RBP &&
                            !is_ctrl_flow_op(o1.op) &&
                            (p4d_skip_lim > 1 || o1.r1 == o0.r1 || o1.r2 == o0.r1 ||
                             (o1.op == IR_LEA_SIB && (uint8_t)(o1.aux & 0xFFu) == o0.r1))) {
                            int32_t res = s3_peephole_p4d(ops, ws, i, i1, op, o0.r1, o0.r2, p4d_skip_lim,
                                                          c_s, c_e, shift, lane, live_out_gpxmm);
                            if (res >= 0) { my_chg = 1u; dirty_to = res; break; }
                        }
                    } else if (is_gpri) {
                        if ((o1.flags & 0x30u) != 0u || o1.r2 != o0.r1) break;
                        // P3d: Immediate-RHS ALU/CMP folding!
                        if (o1.r1 != o0.r1 && gp_dead(o0.r1, (uint32_t)i1 + 1u)) {
                            uint8_t op1 = o1.op, dst = o1.r1, fl1 = o1.flags;
                            bool fit64 = (op == IR_MOV_RI64)
                                ? ((int64_t)o0.imm >= -2147483648LL && (int64_t)o0.imm <= 2147483647LL)
                                : ((uint32_t)o0.imm <= 0x7FFFFFFFu);
                            uint64_t imm64 = (op == IR_MOV_RI64) ? o0.imm : (uint64_t)(uint32_t)o0.imm;
                            uint64_t imm32 = (uint64_t)(int64_t)(int32_t)o0.imm;
                            bool folded_ri = false;
                            if (fit64) {
                                if      (op1 == IR_ADD_RR64)  { ops[i1] = {IR_ADD_RI64, dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_SUB_RR64)  { ops[i1] = {IR_SUB_RI64, dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_AND_RR64)  { ops[i1] = {IR_AND_RI64, dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_OR_RR64)   { ops[i1] = {IR_OR_RI64,  dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_XOR_RR64)  { ops[i1] = {IR_XOR_RI64, dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_CMP_RR64)  { ops[i1] = {IR_CMP_RI64, dst, 0, fl1, 0, imm64}; folded_ri = true; }
                                else if (op1 == IR_IMUL_RR64) { ops[i1] = {IR_IMUL_RRI64, dst, dst, fl1, 0, imm64}; folded_ri = true; }
                            }
                            if (!folded_ri) {
                                if      (op1 == IR_ADD_RR32)  { ops[i1] = {IR_ADD_RI32, dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_SUB_RR32)  { ops[i1] = {IR_SUB_RI32, dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_AND_RR32)  { ops[i1] = {IR_AND_RI32, dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_OR_RR32)   { ops[i1] = {IR_OR_RI32,  dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_XOR_RR32)  { ops[i1] = {IR_XOR_RI32, dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_CMP_RR32)  { ops[i1] = {IR_CMP_RI32, dst, 0, fl1, 0, imm32}; folded_ri = true; }
                                else if (op1 == IR_IMUL_RR32) { ops[i1] = {IR_IMUL_RRI32, dst, dst, fl1, 0, imm32}; folded_ri = true; }
                            }
                            if (folded_ri) {
                                ops[i].op = IR_NOP; my_chg = 1u;
                                dirty_to = i1;
                                break;
                            }
                        }
                        // P3a (MOV_RI into RAX -> MOV/MOVZX/MOVSX dst, RAX)
                        if (o0.r1 == RAX && (o1.flags & 0x30u) == 0u &&
                            (o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR ||
                             o1.op == IR_MOVZX_RR8 || o1.op == IR_MOVSX_RR8 ||
                             o1.op == IR_MOVZX_RR16 || o1.op == IR_MOVSX_RR16) &&
                            o1.r2 == RAX && is_work_gp(o1.r1) && gp_dead(RAX, (uint32_t)i1 + 1u)) {
                            uint8_t dst = o1.r1;
                            if (op == IR_MOV_RI64 && o1.op == IR_MOV_RR64) {
                                ops[i].r1 = dst; ops[i1].op = IR_NOP; my_chg = 1u;
                            } else if (op == IR_MOV_RI64 && o1.op == IR_MOVSXD_RR) {
                                uint64_t sext = (uint64_t)(int64_t)(int32_t)o0.imm;
                                if (((o0.imm == 0ULL) == (sext == 0ULL)) || fl_dead((uint32_t)i1 + 1u)) {
                                    ops[i] = {IR_MOV_RI64, dst, 0, o0.flags, 0, sext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                }
                            } else if (o1.op == IR_MOV_RR32) {
                                uint64_t zext = (uint64_t)(uint32_t)o0.imm;
                                if (((o0.imm == 0ULL) == (zext == 0ULL)) || fl_dead((uint32_t)i1 + 1u)) {
                                    ops[i] = {IR_MOV_RI32, dst, 0, o0.flags, 0, zext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                }
                            } else if (o1.op == IR_MOVZX_RR8 || o1.op == IR_MOVZX_RR16) {
                                uint64_t zext = (o1.op == IR_MOVZX_RR8) ? (uint64_t)(uint8_t)o0.imm : (uint64_t)(uint16_t)o0.imm;
                                if (((o0.imm == 0ULL) == (zext == 0ULL)) || fl_dead((uint32_t)i1 + 1u)) {
                                    ops[i] = {IR_MOV_RI32, dst, 0, o0.flags, 0, zext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                }
                            } else if (o1.op == IR_MOVSX_RR8 || o1.op == IR_MOVSX_RR16) {
                                uint64_t sext = (o1.op == IR_MOVSX_RR8) ? (uint64_t)(int64_t)(int8_t)o0.imm : (uint64_t)(int64_t)(int16_t)o0.imm;
                                if (((o0.imm == 0ULL) == (sext == 0ULL)) || fl_dead((uint32_t)i1 + 1u)) {
                                    ops[i] = {IR_MOV_RI64, dst, 0, o0.flags, 0, sext};
                                    ops[i1].op = IR_NOP; my_chg = 1u;
                                }
                            }
                        }
                    } else if (is_comm) {
                        // P1b-comm: Commutative 32-bit & 64-bit ALU destination fold!
                        uint8_t rt = o0.r1, dst = o0.r2;
                        if ((o1.flags & 0x30u) != 0u || (o1.r1 != dst && o1.r1 != rt)) break;
                        bool is64 = is_comm_gp64(op);
                        if (((is64 && o1.op == IR_MOV_RR64) ||
                             (!is64 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64))) &&
                            o1.r1 == dst && o1.r2 == rt && gp_dead(rt, (uint32_t)i1 + 1u)) {
                            ops[i].r1 = dst; ops[i].r2 = rt;
                            ops[i1].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        if (!is64 && o1.r1 == rt &&
                            is_unary_imm_gp32(IrOp{o1.op, RAX, (uint8_t)((o1.r2 == rt) ? RAX : o1.r2), 0u, o1.aux, o1.imm})) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 && (ops[i2].flags & 0x30u) == 0u &&
                                (ops[i2].op == IR_MOV_RR32 || ops[i2].op == IR_MOV_RR64) &&
                                ops[i2].r1 == dst && ops[i2].r2 == rt && gp_dead(rt, (uint32_t)i2 + 1u)) {
                                ops[i].r1 = dst; ops[i].r2 = rt;
                                ops[i1].r1 = dst;
                                if (ops[i1].op == IR_IMUL_RRI32) ops[i1].r2 = dst;
                                ops[i2].op = IR_NOP; my_chg = 1u;
                                dirty_to = i2;
                                break;
                            }
                        }
                    } else if (is_lea) {
                        if (op == IR_ADD_RI64 || op == IR_SUB_RI64) {
                            // P4e-add-mem
                            if ((o1.flags & 0x30u) == 0u) {
                                uint8_t rt = o0.r1;
                                int64_t d1 = (op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)o0.imm
                                                                 : -(int64_t)(int32_t)(int64_t)o0.imm;
                                bool is_ld = is_gp_load_any(o1.op) || o1.op == IR_MOVSD_XM || o1.op == IR_MOVSS_XM;
                                bool is_st = is_gp_store_any(o1.op) || o1.op == IR_MOVSD_MX || o1.op == IR_MOVSS_MX;
                                if (is_ld && o1.r2 == rt) {
                                    int64_t sum = d1 + (int64_t)(int32_t)(int64_t)o1.imm;
                                    bool dead_ok = (is_gp_load_any(o1.op) && o1.r1 == rt) || gp_dead(rt, (uint32_t)i1 + 1u);
                                    if (dead_ok && sum >= -2147483648LL && sum <= 2147483647LL && fl_dead((uint32_t)i1 + 1u)) {
                                        ops[i1].imm = (uint64_t)sum;
                                        ops[i].op = IR_NOP; my_chg = 1u;
                                        dirty_to = i1;
                                        break;
                                    }
                                }
                                if (is_st && o1.r1 == rt && (!is_gp_store_any(o1.op) || o1.r2 != rt)) {
                                    int64_t sum = d1 + (int64_t)(int32_t)(int64_t)o1.imm;
                                    if (sum >= -2147483648LL && sum <= 2147483647LL &&
                                        gp_dead(rt, (uint32_t)i1 + 1u) && fl_dead((uint32_t)i1 + 1u)) {
                                        ops[i1].imm = (uint64_t)sum;
                                        ops[i].op = IR_NOP; my_chg = 1u;
                                        dirty_to = i1;
                                        break;
                                    }
                                }
                            }
                        } else {
                            // IR_LEA: P4e-lea2 (cold __noinline__ helper) then P3a
                            if (o0.r2 < 16u && o0.r2 != RSP && !is_ctrl_flow_op(o1.op) &&
                                (lea2_skip_lim > 1 || o1.r1 == o0.r1 || o1.r2 == o0.r1)) {
                                int32_t lres = s3_peephole_lea2(ops, ws, i, i1, o0.r1, o0.r2,
                                                                (int64_t)(int32_t)(int64_t)o0.imm, lea2_skip_lim,
                                                                c_s, c_e, shift, lane, live_out_gpxmm);
                                if (lres >= 0) { my_chg = 1u; dirty_to = lres; break; }
                            }
                            if (o0.r1 == RAX && (o1.flags & 0x30u) == 0u && o1.op == IR_MOV_RR64 &&
                                o1.r2 == RAX && is_work_gp(o1.r1) && gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i].r1 = o1.r1; ops[i1].op = IR_NOP; my_chg = 1u;
                            }
                        }
                    } else if (is_misc) {
                        // P0g: MOVZX_RR8 / AND_RI32 0xFF before MOV_MR8
                        if (op == IR_MOVZX_RR8 && o0.r1 == o0.r2 && o0.r1 < 16u &&
                            o1.op == IR_MOV_MR8 && (o1.flags & 0x30u) == 0u &&
                            o1.r2 == o0.r1 && o1.r1 != o0.r1 && gp_dead(o0.r1, (uint32_t)i1 + 1u)) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        if (op == IR_AND_RI32 && o0.imm == 0xFFULL && o0.r1 < 16u &&
                            o1.op == IR_MOV_MR8 && (o1.flags & 0x30u) == 0u &&
                            o1.r2 == o0.r1 && o1.r1 != o0.r1 &&
                            gp_dead(o0.r1, (uint32_t)i1 + 1u) && fl_dead((uint32_t)i1 + 1u)) {
                            ops[i].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        // P4b: Scaled-index IMUL/SHL + ADD -> IR_LEA_SIB
                        if (((op == IR_IMUL_RRI64 && o0.r1 == RAX && o0.r2 == RAX &&
                              (o0.imm == 2ULL || o0.imm == 4ULL || o0.imm == 8ULL)) ||
                             (op == IR_SHL_I64 && o0.r1 == RAX && (o0.r2 == 1u || o0.r2 == 2u || o0.r2 == 3u))) &&
                            o1.op == IR_ADD_RR64 && o1.r1 == RAX &&
                            o1.r2 < 16u && o1.r2 != RAX && o1.r2 != RSP && fl_dead((uint32_t)i1 + 1u)) {
                            uint32_t sc = (op == IR_SHL_I64) ? (uint32_t)o0.r2 : (o0.imm == 2ULL ? 1u : (o0.imm == 4ULL ? 2u : 3u));
                            ops[i] = {IR_LEA_SIB, RAX, o1.r2, o0.flags, (sc << 8) | (uint32_t)RAX, 0ULL};
                            ops[i1].op = IR_NOP; my_chg = 1u;
                            break;
                        }
                        // P3c: MOV_RM RCX; MOV_RR RAX, p; COMM RAX, RCX
                        if ((op == IR_MOV_RM32 || op == IR_MOV_RM64) && o0.r1 == RCX && o0.r2 != RAX && o0.r2 != RCX) {
                            int32_t i2 = next_op((uint32_t)i1, c_e);
                            if (i2 >= 0 &&
                                ((op == IR_MOV_RM32 && (o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR) && is_comm_gp32(ops[i2].op)) ||
                                 (op == IR_MOV_RM64 && o1.op == IR_MOV_RR64 && is_comm_gp64(ops[i2].op))) &&
                                o1.r1 == RAX && is_work_gp(o1.r2) && o1.r2 != RCX &&
                                ops[i2].r1 == RAX && ops[i2].r2 == RCX && gp_dead(RCX, (uint32_t)i2 + 1u)) {
                                ops[i].r1 = RAX; ops[i1].op = IR_NOP;
                                ops[i2].r2 = o1.r2; my_chg = 1u;
                                dirty_to = i2;
                                break;
                            }
                        }
                        // P3a-xmm: Fuse `MOV_RM64/32 RAX, [mem]; MOVQ_XR/MOVD_XR xmm, RAX` -> `MOVSD_XM/MOVSS_XM xmm, [mem]`
                        //          and `MOVQ_RX/MOVD_RX RAX, xmm; MOV_MR64/32 [mem], RAX` -> `MOVSD_MX/MOVSS_MX [mem], xmm`
                        if (func_has_xmm && o0.r1 == RAX && (o1.flags & 0x30u) == 0u) {
                            if (op == IR_MOV_RM64 && o1.op == IR_MOVQ_XR && o1.r2 == RAX &&
                                gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i] = {IR_MOVSD_XM, o1.r1, o0.r2, o0.flags, 0, o0.imm};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                            if (op == IR_MOV_RM32 && o1.op == IR_MOVD_XR && o1.r2 == RAX &&
                                gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i] = {IR_MOVSS_XM, o1.r1, o0.r2, o0.flags, 0, o0.imm};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                            if (op == IR_MOVQ_RX && o1.op == IR_MOV_MR64 && o1.r2 == RAX && o1.r1 != RAX &&
                                gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i] = {IR_MOVSD_MX, o1.r1, o0.r2, o0.flags, 0, o1.imm};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                            if (op == IR_MOVD_RX && o1.op == IR_MOV_MR32 && o1.r2 == RAX && o1.r1 != RAX &&
                                gp_dead(RAX, (uint32_t)i1 + 1u)) {
                                ops[i] = {IR_MOVSS_MX, o1.r1, o0.r2, o0.flags, 0, o1.imm};
                                ops[i1].op = IR_NOP; my_chg = 1u;
                                break;
                            }
                        }
                        // P3a (remaining RAX producers -> MOV/MOVZX/MOVSX dst, RAX)
                        if (o0.r1 == RAX && (o1.flags & 0x30u) == 0u &&
                            (o1.op == IR_MOV_RR64 || o1.op == IR_MOV_RR32 || o1.op == IR_MOVSXD_RR ||
                             o1.op == IR_MOVZX_RR8 || o1.op == IR_MOVSX_RR8 ||
                             o1.op == IR_MOVZX_RR16 || o1.op == IR_MOVSX_RR16) &&
                            o1.r2 == RAX && is_work_gp(o1.r1) && gp_dead(RAX, (uint32_t)i1 + 1u)) {
                            uint8_t dst = o1.r1;
                            if ((op == IR_MOV_RM64 || op == IR_MOVSX_RM8 || op == IR_MOVSX_RM16 ||
                                 op == IR_LEA_SIB || op == IR_LEA_RIP_RELOC || op == IR_MOV_RIP_GOT ||
                                 op == IR_MOV_SYM_32S || op == IR_IMUL_RRI64 || op == IR_POPCNT64 ||
                                 op == IR_MOVQ_RX || op == IR_CVTTSD2SI64 || op == IR_CVTTSS2SI64) &&
                                o1.op == IR_MOV_RR64) {
                                ops[i].r1 = dst; ops[i1].op = IR_NOP; my_chg = 1u;
                            } else if ((op == IR_MOV_RM32 || op == IR_MOVZX_RM8 || op == IR_MOVZX_RM16 ||
                                        op == IR_IMUL_RRI32 || op == IR_POPCNT32 || op == IR_MOVD_RX) &&
                                       (o1.op == IR_MOV_RR32 || o1.op == IR_MOV_RR64)) {
                                ops[i].r1 = dst; ops[i1].op = IR_NOP; my_chg = 1u;
                            } else if (op == IR_MOVSXD_RM && (o1.op == IR_MOVSXD_RR || o1.op == IR_MOV_RR64)) {
                                ops[i].r1 = dst; ops[i1].op = IR_NOP; my_chg = 1u;
                            } else if ((op == IR_MOVZX_RM8  && (o1.op == IR_MOVZX_RR8 || o1.op == IR_MOVZX_RR16)) ||
                                       (op == IR_MOVZX_RM16 && o1.op == IR_MOVZX_RR16) ||
                                       (op == IR_MOVSX_RM8  && (o1.op == IR_MOVSX_RR8 || o1.op == IR_MOVSX_RR16)) ||
                                       (op == IR_MOVSX_RM16 && o1.op == IR_MOVSX_RR16)) {
                                ops[i].r1 = dst; ops[i1].op = IR_NOP; my_chg = 1u;
                            }
                        }
                    } else {
                        // XMM block (cold __noinline__ helper — zero I-cache impact on integer code!)
                        int32_t xres = s3_peephole_xmm(ops, ws, i, i1, o0, o1, c_s, c_e, shift, lane, live_out_gpxmm);
                        if (xres != -2) {
                            my_chg = 1u;
                            if (xres >= 0) dirty_to = xres;
                        }
                    }
                } while (0);

                // Single inline liveness refresh block into 20-cycle SMEM (skip dead refreshes when dirty_to <= i+1!)
                if (dirty_to > (int32_t)i + 1) {
                    uint32_t last_i = (uint32_t)dirty_to;
                    uint32_t cur_m = s3_eval_live_gpxmm(ws, last_i, c_s, shift, lane, live_out_gpxmm);
                    uint8_t  cur_f = s3_eval_live_fl(ws, last_i, c_s, shift, lane, live_out_fl);
                    for (uint32_t m = last_i; m > i + 1u; m--) {
                        const IrOp om = ops[m];
                        if (om.op != IR_NOP) {
                            uint16_t gu, gd, xu, xd; bool wf, rf;
                            regalloc_op_effects(om, gu, gd, xu, xd, wf, rf);
                            uint32_t um = (uint32_t)gu | ((uint32_t)xu << 16);
                            uint32_t dm = (uint32_t)gd | ((uint32_t)xd << 16);
                            cur_m = (cur_m & ~dm) | um;
                            if (wf) cur_f = 0u;
                            if (rf) cur_f = 1u;
                        }
                        uint32_t midx = ((m - 1u - c_s) << shift) | lane;
                        ws.s3_u[midx]  = cur_m;
                        ws.s3_k[midx]  = 0xFFFFFFFFu;
                        ws.s3_fl[midx] = (uint8_t)(cur_f | 2u);
                    }
                }
                if (ops[i].op != IR_NOP) prev_o = ops[i];
            }

            #undef next_op
            #undef gp_dead
            #undef xmm_dead
            #undef fl_dead

            if (__any_sync(0xFFFFFFFFu, my_chg != 0u) == 0 && (pass >= 1 || tile_len < 64u)) break;
            __syncwarp();
        }
        __syncwarp();
    }
}

__device__ __forceinline__ uint8_t ra_classify_clean_mask(uint16_t am, bool allow_sse, bool allow_mixed3264) {
    uint16_t gp64_m = (uint16_t)(am & (RA_ACC_RM64 | RA_ACC_MR64));
    uint16_t gp32_m = (uint16_t)(am & (RA_ACC_RM32 | RA_ACC_SX32 | RA_ACC_MR32));
    uint16_t gp16_m = (uint16_t)(am & (RA_ACC_ZX16 | RA_ACC_SX16 | RA_ACC_MR16));
    uint16_t gp8_m  = (uint16_t)(am & (RA_ACC_ZX8  | RA_ACC_SX8  | RA_ACC_MR8));
    uint16_t f64_m  = (uint16_t)(am & RA_ACC_F64);
    uint16_t f32_m  = (uint16_t)(am & RA_ACC_F32);

    if (f64_m != 0u) {
        if ((gp32_m | gp16_m | gp8_m | f32_m) != 0u || !allow_sse) return 0u;
        return (gp64_m != 0u) ? 13u : 5u;
    }
    if (f32_m != 0u) {
        if ((gp64_m | gp16_m | gp8_m | f64_m) != 0u || !allow_sse) return 0u;
        if (gp32_m == 0u) return 6u;
        return ((gp32_m & RA_ACC_SX32) == 0u) ? 15u : 0u;
    }
    if (gp8_m != 0u) {
        if ((gp64_m | gp32_m | gp16_m) != 0u) return 0u;
        if ((gp8_m & (RA_ACC_ZX8 | RA_ACC_SX8)) == 0u) return 0u;
        if ((gp8_m & RA_ACC_SX8) == 0u) return 7u;
        if ((gp8_m & RA_ACC_ZX8) == 0u) return 8u;
        return 11u;
    }
    if (gp16_m != 0u) {
        if ((gp64_m | gp32_m) != 0u) return 0u;
        if ((gp16_m & (RA_ACC_ZX16 | RA_ACC_SX16)) == 0u) return 0u;
        if ((gp16_m & RA_ACC_SX16) == 0u) return 9u;
        if ((gp16_m & RA_ACC_ZX16) == 0u) return 10u;
        return 12u;
    }
    if (gp64_m != 0u && gp32_m == 0u) {
        return ((gp64_m & RA_ACC_RM64) != 0u) ? 1u : 0u;
    }
    if (gp32_m != 0u && gp64_m == 0u) {
        if ((gp32_m & (RA_ACC_RM32 | RA_ACC_SX32)) == 0u) return 0u;
        if ((gp32_m & RA_ACC_RM32) == 0u) return 2u;
        if ((gp32_m & RA_ACC_SX32) == 0u) return 3u;
        return 4u;
    }
    if (gp64_m != 0u && gp32_m != 0u && allow_mixed3264 && (am & RA_ACC_MIX3264_BAD) == 0u) {
        if (((gp64_m | gp32_m) & (RA_ACC_RM64 | RA_ACC_RM32 | RA_ACC_SX32)) == 0u) return 0u;
        return 4u;
    }
    return 0u;
}

__device__ __forceinline__ bool ra_op_rbp_acc(const IrOp& o, int32_t cd, uint16_t& acc_bit, bool& is_store) {
    if ((o.flags & 0x30u) != 0u || (int32_t)(int64_t)o.imm != cd) return false;
    uint8_t op = o.op;
    if (o.r2 == RBP) {
        is_store = false;
        if      (op == IR_MOV_RM64)   { acc_bit = RA_ACC_RM64; return true; }
        else if (op == IR_MOVSXD_RM)  { acc_bit = RA_ACC_SX32; return true; }
        else if (op == IR_MOV_RM32)   { acc_bit = RA_ACC_RM32; return true; }
        else if (op == IR_MOVZX_RM8)  { acc_bit = RA_ACC_ZX8;  return true; }
        else if (op == IR_MOVSX_RM8)  { acc_bit = RA_ACC_SX8;  return true; }
        else if (op == IR_MOVZX_RM16) { acc_bit = RA_ACC_ZX16; return true; }
        else if (op == IR_MOVSX_RM16) { acc_bit = RA_ACC_SX16; return true; }
        else if (op == IR_MOVSD_XM)   { acc_bit = RA_ACC_F64;  return true; }
        else if (op == IR_MOVSS_XM)   { acc_bit = RA_ACC_F32;  return true; }
    }
    if (o.r1 == RBP) {
        is_store = true;
        if      (op == IR_MOV_MR64)   { acc_bit = RA_ACC_MR64; return true; }
        else if (op == IR_MOV_MR32)   { acc_bit = RA_ACC_MR32; return true; }
        else if (op == IR_MOV_MR8)    { acc_bit = RA_ACC_MR8;  return true; }
        else if (op == IR_MOV_MR16)   { acc_bit = RA_ACC_MR16; return true; }
        else if (op == IR_MOVSD_MX)   { acc_bit = RA_ACC_F64;  return true; }
        else if (op == IR_MOVSS_MX)   { acc_bit = RA_ACC_F32;  return true; }
    }
    return false;
}

__device__ __forceinline__ bool ra_store_matches_kind(uint8_t op, uint8_t ck) {
    if (ck == 1u || ck == 4u) return op == IR_MOV_MR64;
    if (ck == 2u || ck == 3u) return op == IR_MOV_MR32;
    if (ck == 5u) return op == IR_MOVSD_MX;
    if (ck == 6u) return op == IR_MOVSS_MX;
    if (ck == 7u || ck == 8u || ck == 11u) return op == IR_MOV_MR8;
    if (ck == 9u || ck == 10u || ck == 12u) return op == IR_MOV_MR16;
    if (ck == 13u || ck == 14u) return op == IR_MOV_MR64 || op == IR_MOVSD_MX;
    if (ck == 15u || ck == 16u) return op == IR_MOV_MR32 || op == IR_MOVSS_MX;
    return false;
}

__device__ __forceinline__ uint8_t ra_acc_width_class(uint16_t am) {
    if (am & (RA_ACC_RM64 | RA_ACC_MR64)) return 1u;
    if (am & (RA_ACC_RM32 | RA_ACC_SX32 | RA_ACC_MR32)) return 2u;
    if (am & (RA_ACC_ZX16 | RA_ACC_SX16 | RA_ACC_MR16)) return 3u;
    if (am & (RA_ACC_ZX8  | RA_ACC_SX8  | RA_ACC_MR8))  return 4u;
    if (am & RA_ACC_F64) return 5u;
    if (am & RA_ACC_F32) return 6u;
    return 0u;
}

// Step 2E-O2 (__noinline__, 0 spills!): 32-lane chunk-parallel Intra-BB Store-to-Load & Redundant-Load Forwarding
// for remaining unpromoted non-escaped/non-volatile/non-overlapping [rbp - d] stack slots!
__device__ __noinline__ void opt_regalloc_step2e_fwd(
    IrOp* __restrict__ ops,
    uint32_t n,
    uint32_t lane,
    const RegAllocWarpScratch& gws,
    uint32_t ht_mask,
    uint32_t ht_probe)
{
    uint32_t c_s = 0u, c_e = 0u;
    if (n < 64u) {
        if (lane == 0u) { c_s = 0u; c_e = n; }
    } else {
        uint32_t ch = (n + 31u) >> 5;
        c_s = lane * ch;
        if (c_s > n) c_s = n;
        c_e = (c_s + ch < n) ? (c_s + ch) : n;
    }

    auto is_clean_slot = [&](int32_t d) -> bool {
        if (d >= 0) return false;
        uint32_t h = ((uint32_t)(-d) * 2654435761u) & ht_mask;
        for (uint32_t step = 0u; step < ht_probe; step++) {
            uint32_t p = (h + step) & ht_mask;
            int32_t v = gws.ht_disp[p];
            if (v == d) return (gws.ht_mask[p] & RA_ACC_BAD) == 0u;
            if (v == 0) return false;
        }
        return false;
    };

    int32_t d0 = 0, d1 = 0;
    int32_t st0 = -1, st1 = -1;
    uint8_t op0 = 0u, op1 = 0u, r0 = 0u, r1 = 0u;

    auto st_width = [](uint8_t sop) -> uint8_t {
        if (sop == IR_MOV_MR64 || sop == IR_MOVSD_MX) return 8u;
        if (sop == IR_MOV_MR32 || sop == IR_MOVSS_MX) return 4u;
        if (sop == IR_MOV_MR16) return 2u;
        if (sop == IR_MOV_MR8)  return 1u;
        return 0u;
    };

    for (uint32_t i = c_s; i < c_e; i++) {
        IrOp o = ops[i];
        if ((o.flags & 1u) != 0u) { d0 = 0; d1 = 0; st0 = -1; st1 = -1; }
        uint8_t op = o.op;
        if (op == IR_NOP) continue;
        if ((o.flags & 0x30u) != 0u || is_ctrl_flow_op(op) ||
            op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_LEA_TLS) {
            d0 = 0; d1 = 0; st0 = -1; st1 = -1;
            continue;
        }

        // 1. Check load from [rbp + d] against 2-entry intra-BB cache
        bool is_ld = ((op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                       op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16 ||
                       op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP);
        if (is_ld) {
            int32_t d = (int32_t)(int64_t)o.imm;
            bool hit = false;
            uint8_t cop = 0u, cr = 0u;
            if (d < 0) {
                if (d == d0)      { hit = true; cop = op0; cr = r0; st0 = -1; }
                else if (d == d1) { hit = true; cop = op1; cr = r1; st1 = -1; }
            }
            bool forwarded = false;
            if (hit) {
                if (cop == IR_MOV_MR64 && op == IR_MOV_RM64) {
                    ops[i] = (o.r1 == cr) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                          : IrOp{IR_MOV_RR64, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR32 && op == IR_MOV_RM32) {
                    ops[i] = {IR_MOV_RR32, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR32 && op == IR_MOVSXD_RM) {
                    ops[i] = {IR_MOVSXD_RR, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR16 && op == IR_MOVZX_RM16) {
                    ops[i] = {IR_MOVZX_RR16, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR16 && op == IR_MOVSX_RM16) {
                    ops[i] = {IR_MOVSX_RR16, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR8 && op == IR_MOVZX_RM8) {
                    ops[i] = {IR_MOVZX_RR8, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR8 && op == IR_MOVSX_RM8) {
                    ops[i] = {IR_MOVSX_RR8, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOVSD_MX && op == IR_MOVSD_XM) {
                    ops[i] = (o.r1 == cr) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                          : IrOp{IR_MOVSD_RR, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOVSS_MX && op == IR_MOVSS_XM) {
                    ops[i] = (o.r1 == cr) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                          : IrOp{IR_MOVSS_RR, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR64 && op == IR_MOVSD_XM) {
                    ops[i] = {IR_MOVQ_XR, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOVSD_MX && op == IR_MOV_RM64) {
                    ops[i] = {IR_MOVQ_RX, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOV_MR32 && op == IR_MOVSS_XM) {
                    ops[i] = {IR_MOVD_XR, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                } else if (cop == IR_MOVSS_MX && op == IR_MOV_RM32) {
                    ops[i] = {IR_MOVD_RX, o.r1, cr, o.flags, 0, 0};
                    forwarded = true;
                }
            }
            // Invalidate any cache entry whose holding register is overwritten by this op
            const IrOp cur = ops[i];
            if (cur.op != IR_NOP) {
                uint16_t gu, gd, xu, xd; bool wf, rf;
                regalloc_op_effects(cur, gu, gd, xu, xd, wf, rf);
                if (d0 != 0) {
                    bool is_x = (op0 == IR_MOVSD_MX || op0 == IR_MOVSS_MX);
                    if (((is_x ? xd : gd) & (1u << r0)) != 0u) { d0 = 0; st0 = -1; }
                }
                if (d1 != 0) {
                    bool is_x = (op1 == IR_MOVSD_MX || op1 == IR_MOVSS_MX);
                    if (((is_x ? xd : gd) & (1u << r1)) != 0u) { d1 = 0; st1 = -1; }
                }
            }
            // On miss from a clean slot, cache the loaded register for subsequent loads in the same BB!
            if (!forwarded && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && is_clean_slot(d)) {
                uint8_t eq_st = (op == IR_MOV_RM64) ? IR_MOV_MR64 :
                                ((op == IR_MOV_RM32 || op == IR_MOVSXD_RM) ? IR_MOV_MR32 :
                                ((op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16) ? IR_MOV_MR16 :
                                ((op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8) ? IR_MOV_MR8 :
                                ((op == IR_MOVSD_XM) ? IR_MOVSD_MX : IR_MOVSS_MX))));
                if (d == d0) { op0 = eq_st; r0 = o.r1; st0 = -1; }
                else {
                    if (d != d1) { d1 = d0; op1 = op0; r1 = r0; st1 = st0; }
                    d0 = d; op0 = eq_st; r0 = o.r1; st0 = -1;
                }
            }
            continue;
        }

        // 2. Store to [rbp + d]: kill dead prior unread store to same clean slot & update cache!
        bool is_st = ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                       op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP);
        if (is_st) {
            int32_t d = (int32_t)(int64_t)o.imm;
            uint8_t nw = st_width(op);
            if (d < 0 && d == d0) {
                if (st0 >= 0 && nw >= st_width(op0)) ops[st0].op = IR_NOP;
                d0 = 0; st0 = -1;
            }
            if (d < 0 && d == d1) {
                if (st1 >= 0 && nw >= st_width(op1)) ops[st1].op = IR_NOP;
                d1 = 0; st1 = -1;
            }
            if (o.r2 < 16u && o.r2 != RSP && o.r2 != RBP && is_clean_slot(d)) {
                d1 = d0; op1 = op0; r1 = r0; st1 = st0;
                d0 = d;  op0 = op;  r0 = o.r2; st0 = (int32_t)i;
            }
            continue;
        }

        // 3. Any other op: invalidate cache entries whose register is defined
        if (d0 != 0 || d1 != 0) {
            uint16_t gu, gd, xu, xd; bool wf, rf;
            regalloc_op_effects(o, gu, gd, xu, xd, wf, rf);
            if (d0 != 0) {
                bool is_x = (op0 == IR_MOVSD_MX || op0 == IR_MOVSS_MX);
                if (((is_x ? xd : gd) & (1u << r0)) != 0u) { d0 = 0; st0 = -1; }
            }
            if (d1 != 0) {
                bool is_x = (op1 == IR_MOVSD_MX || op1 == IR_MOVSS_MX);
                if (((is_x ? xd : gd) & (1u << r1)) != 0u) { d1 = 0; st1 = -1; }
            }
        }
    }
    __syncwarp();
}

__device__ __noinline__ void opt_regalloc_pack_fast(
    uint32_t lane,
    uint32_t ncand,
    uint32_t bshift,
    int32_t prologue_sub_idx,
    uint16_t banned_gp,
    uint16_t func_raw_gp,
    bool allow_sse,
    OptWarpSmem& ws,
    RegAllocWarpScratch& gws,
    IrOp* __restrict__ ops,
    IrFuncMeta& fm,
    uint32_t& out_any_promoted,
    uint32_t& out_prom_gp_mask,
    bool& out_used_xmm_spill)
{
    uint16_t* s_ord = ws.pack.s_ord;
    // Pre-pack ALL candidate metadata in sorted order into sequential 16-byte uint4 entries (1 LDG.E.128 per cand!)
    for (uint32_t oi = lane; oi < ncand; oi += 32u) {
        uint32_t c = (uint32_t)s_ord[oi];
        uint32_t lh = (gws.cand_hi[c] << 16) | (gws.cand_lo[c] & 0xFFFFu);
        ws.pack.fast_pk.sm_lohi[c] = lh;
        uint32_t by = ((uint32_t)gws.cand_busy_xmm[c] << 16) | (uint32_t)gws.cand_busy_gp[c];
        uint32_t bz = (uint32_t)gws.cand_kind[c] |
                      ((uint32_t)gws.cand_has_call[c] << 8) |
                      ((uint32_t)gws.cand_self_reg[c] << 16) |
                      ((uint32_t)gws.cand_single_entry[c] << 24);
        uint32_t csc = gws.cand_score[c];
        uint32_t fl  = (gws.cand_is_const[c] ? 1u : 0u) |
                       ((csc >= 3u)  ? 2u : 0u) |
                       ((csc >= 4u)  ? 4u : 0u) |
                       ((csc >= 16u) ? 8u : 0u);
        uint32_t bw = c | ((uint32_t)gws.cand_slot[c] << 10) | (fl << 22);
        gws.pack_meta[oi] = make_uint4(lh, by, bz, bw);
    }
    __syncwarp();

    // 27-lane warp-parallel packing with 512-bit occupancy bitmaps, 2-phase short-circuit & uint4 flat L1 scans!
    static const uint8_t LANE_REG[32] = {
        RCX, RDX, RSI, RDI, R8, R9, R10, R11,
        RBX, R12, R13, R14, R15,
        XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
        XMM2, XMM3, XMM4,  XMM5,  XMM6,  XMM7,
        255u, 255u, 255u, 255u, 255u
    };
    const uint8_t my_reg = LANE_REG[lane];
    const uint8_t my_cls = (lane < 8u) ? 0u : ((lane < 13u) ? 1u : ((lane < 27u) ? 2u : 3u));
    const uint16_t my_rbit = (my_cls < 3u) ? (uint16_t)(1u << my_reg) : 0u;
    uint32_t* my_flat = (lane < 27u) ? gws.reg_intv[lane] : nullptr;

    if (lane < 16u) gws.uniform_pk[lane] = 0u;

    uint64_t my_any[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t my_ful[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint32_t my_lo_b = 0xFFFFFFFFu, my_hi_b = 0u, my_cnt_b = 0u;
    int16_t  my_hd   = -1;
    uint8_t  my_pk   = 0u;

    uint8_t callee_mask = 0u;
    int ncallee_used = 0;
    uint32_t any_promoted = 0u;
    uint32_t used_xmm_spill = 0u;

    // 2x finer occupancy granularity (512 bits = 32 ops/bit for bshift=6, 64 ops/bit for bshift=7!)
    const uint32_t pk_shift = (bshift > 0u) ? (bshift - 1u) : 0u;
    const uint32_t pk_bmask = (1u << pk_shift) - 1u;

    auto word_mask = [](int32_t a, int32_t b, int32_t base) -> uint64_t {
        if (a > b || b < base || a >= base + 64) return 0ULL;
        uint32_t s = (a > base) ? (uint32_t)(a - base) : 0u;
        uint32_t e = (b < base + 63) ? (uint32_t)(b - base) : 63u;
        uint64_t hi_m = (e == 63u) ? ~0ULL : ((1ULL << (e + 1u)) - 1ULL);
        uint64_t lo_m = (1ULL << s) - 1ULL;
        return hi_m & ~lo_m;
    };

    auto link_slot_l0 = [&](uint32_t c, uint16_t sl) {
        gws.cand_next_slot[c] = -1;
        if (gws.ht_prom_idx[sl] == 0xFFFFu) {
            gws.ht_prom_idx[sl]  = (uint16_t)c;
            gws.ht_prom_tail[sl] = (uint16_t)c;
        } else {
            uint16_t tail = gws.ht_prom_tail[sl];
            gws.cand_next_slot[tail] = (int16_t)c;
            gws.ht_prom_tail[sl]     = (uint16_t)c;
        }
    };

    for (uint32_t oi = 0u; oi < ncand; oi++) {
        uint4 pm       = gws.pack_meta[oi];
        uint8_t ck     = (uint8_t)(pm.z & 0xFFu);
        if (ck == 17u) continue;
        uint32_t c     = pm.w & 0x3FFu;
        uint16_t sl    = (uint16_t)((pm.w >> 10) & 0xFFFu);
        uint32_t fl    = pm.w >> 22;
        if ((fl & 1u) != 0u) {
            if (lane == 0u) {
                gws.cand_reg[c] = 254u;
                link_slot_l0(c, sl);
            }
            any_promoted = 1u;
            continue;
        }

        uint32_t lo      = pm.x & 0xFFFFu;
        uint32_t hi      = pm.x >> 16;
        uint8_t  has_c   = (uint8_t)((pm.z >> 8) & 0xFFu);
        uint8_t  sr      = (uint8_t)((pm.z >> 16) & 0xFFu);
        uint8_t  se      = (uint8_t)(pm.z >> 24);
        uint16_t busy_gp = (uint16_t)((pm.y & 0xFFFFu) | banned_gp);
        uint16_t busy_x  = (uint16_t)(pm.y >> 16);
        bool is_xmm_cand = (ck == 5u || ck == 6u || ck == 13u || ck == 15u);
        bool csc_ge3     = ((fl & 2u) != 0u);
        bool csc_ge4     = ((fl & 4u) != 0u);
        bool csc_ge16    = ((fl & 8u) != 0u);

        int32_t b0 = (int32_t)(lo >> pk_shift);
        int32_t b1 = (int32_t)(hi >> pk_shift);
        uint64_t q[8];
        #pragma unroll
        for (int w = 0; w < 8; w++) q[w] = word_mask(b0, b1, w * 64);

        bool gp_fallback = is_xmm_cand && (ck == 13u || ck == 15u) && has_c && csc_ge16;
        bool can_xmm_spill = !is_xmm_cand && !has_c && allow_sse && csc_ge4 &&
                             (ck == 1u || ck == 3u ||
                              ((ck == 2u || ck == 7u || ck == 9u) && (se & 4u) != 0u));

        bool elig = false;
        if (is_xmm_cand) {
            if (!has_c && my_cls == 2u) {
                elig = (my_reg == sr) || ((busy_x & my_rbit) == 0u);
            } else if (gp_fallback && my_cls == 1u && prologue_sub_idx >= 0) {
                elig = ((busy_gp & my_rbit) == 0u);
            }
        } else {
            if (my_cls == 0u) {
                elig = !has_c && (((my_reg == sr) && ((banned_gp & my_rbit) == 0u)) ||
                                  ((busy_gp & my_rbit) == 0u));
            } else if (my_cls == 1u) {
                elig = (prologue_sub_idx >= 0) && ((busy_gp & my_rbit) == 0u);
            } else if (my_cls == 2u) {
                elig = can_xmm_spill && ((busy_x & my_rbit) == 0u);
            }
        }

        // Phase 1: O(1) 512-bit bitmask test on ALL 27 lanes
        bool fast_yes = false, fast_no = false;
        if (elig) {
            if (my_cnt_b == 0u || hi < my_lo_b || lo > my_hi_b) {
                fast_yes = true;
            } else if (my_cnt_b == 1u) {
                fast_no = true;
            } else {
                uint64_t hit_any = 0ULL, hit_ful = 0ULL;
                #pragma unroll
                for (int w = 0; w < 8; w++) {
                    hit_any |= (my_any[w] & q[w]);
                    hit_ful |= (my_ful[w] & q[w]);
                }
                if (hit_any == 0ULL) fast_yes = true;
                else if (hit_ful != 0ULL) fast_no = true;
            }
        }
        bool unc = elig && !fast_yes && !fast_no;
        uint32_t yes_m = __ballot_sync(0xFFFFFFFFu, fast_yes);
        uint32_t unc_m = __ballot_sync(0xFFFFFFFFu, unc);
        if ((yes_m | unc_m) == 0u) continue;

        uint32_t sr_bit_m = __ballot_sync(0xFFFFFFFFu, elig && (sr != 255u) && (my_reg == sr) &&
                                          (is_xmm_cand ? (my_cls == 2u) : (my_cls == 0u)));

        // Phase 2: Short-circuit — ONLY scan uint4 flat L1 arrays for lanes that can beat `yes_m`!
        uint32_t fit_mask = yes_m;
        if (unc_m != 0u) {
            uint32_t need_mask = 0u;
            if (is_xmm_cand) {
                if (!has_c) {
                    if ((yes_m & sr_bit_m) == 0u) {
                        need_mask |= (unc_m & sr_bit_m);
                        uint32_t xm_yes = yes_m & (0x3FFFu << 13);
                        if (xm_yes != 0u) {
                            uint32_t fy = (uint32_t)(__ffs((int)xm_yes) - 1);
                            need_mask |= (unc_m & (0x3FFFu << 13) & ((1u << fy) - 1u));
                        } else {
                            need_mask |= (unc_m & (0x3FFFu << 13));
                        }
                    }
                } else if (gp_fallback && prologue_sub_idx >= 0) {
                    uint32_t cs_yes_used = ((yes_m >> 8) & 0x1Fu) & callee_mask;
                    if (cs_yes_used != 0u) {
                        uint32_t fy = (uint32_t)(__ffs((int)cs_yes_used) - 1);
                        need_mask |= (unc_m & (((uint32_t)callee_mask & ((1u << fy) - 1u)) << 8));
                    } else {
                        need_mask |= (unc_m & ((uint32_t)callee_mask << 8));
                        if (csc_ge3) {
                            uint32_t new_cm = (~(uint32_t)callee_mask) & 0x1Fu;
                            uint32_t cs_yes_new = ((yes_m >> 8) & 0x1Fu) & new_cm;
                            if (cs_yes_new != 0u) {
                                uint32_t fy = (uint32_t)(__ffs((int)cs_yes_new) - 1);
                                need_mask |= (unc_m & ((new_cm & ((1u << fy) - 1u)) << 8));
                            } else {
                                need_mask |= (unc_m & (new_cm << 8));
                            }
                        }
                    }
                }
            } else {
                bool decided = false;
                if (!has_c && sr_bit_m != 0u) {
                    if ((yes_m & sr_bit_m) != 0u) decided = true;
                    else need_mask |= (unc_m & sr_bit_m);
                }
                if (!decided && !has_c) {
                    uint32_t c_yes = yes_m & 0xFFu;
                    if (c_yes != 0u) {
                        uint32_t fy = (uint32_t)(__ffs((int)c_yes) - 1);
                        need_mask |= (unc_m & ((1u << fy) - 1u));
                        decided = true;
                    } else {
                        need_mask |= (unc_m & 0xFFu);
                    }
                }
                if (!decided && prologue_sub_idx >= 0) {
                    uint32_t cs_yes_used = ((yes_m >> 8) & 0x1Fu) & callee_mask;
                    if (cs_yes_used != 0u) {
                        uint32_t fy = (uint32_t)(__ffs((int)cs_yes_used) - 1);
                        need_mask |= (unc_m & (((uint32_t)callee_mask & ((1u << fy) - 1u)) << 8));
                        decided = true;
                    } else {
                        need_mask |= (unc_m & ((uint32_t)callee_mask << 8));
                        if (csc_ge3) {
                            uint32_t new_cm = (~(uint32_t)callee_mask) & 0x1Fu;
                            uint32_t cs_yes_new = ((yes_m >> 8) & 0x1Fu) & new_cm;
                            if (cs_yes_new != 0u) {
                                uint32_t fy = (uint32_t)(__ffs((int)cs_yes_new) - 1);
                                need_mask |= (unc_m & ((new_cm & ((1u << fy) - 1u)) << 8));
                                decided = true;
                            } else {
                                need_mask |= (unc_m & (new_cm << 8));
                            }
                        }
                    }
                }
                if (!decided && can_xmm_spill) {
                    uint32_t xm_yes = yes_m & (0x3FFFu << 13);
                    if (xm_yes != 0u) {
                        uint32_t fy = (uint32_t)(__ffs((int)xm_yes) - 1);
                        need_mask |= (unc_m & (0x3FFFu << 13) & ((1u << fy) - 1u));
                    } else {
                        need_mask |= (unc_m & (0x3FFFu << 13));
                    }
                }
            }
            if (need_mask != 0u) {
                bool walk_ok = false;
                if ((need_mask & (1u << lane)) != 0u) {
                    walk_ok = true;
                    if (my_cnt_b <= RA_PK_FLAT) {
                        // Vectorized 128-bit uint4 flat L1 scan — 4 intervals per single LDG.E.128!
                        const uint4* vflat = reinterpret_cast<const uint4*>(my_flat);
                        uint32_t nvec = my_cnt_b >> 2;
                        for (uint32_t vi = 0u; vi < nvec; vi++) {
                            uint4 v = vflat[vi];
                            if ((lo <= (v.x >> 16) && hi >= (v.x & 0xFFFFu)) ||
                                (lo <= (v.y >> 16) && hi >= (v.y & 0xFFFFu)) ||
                                (lo <= (v.z >> 16) && hi >= (v.z & 0xFFFFu)) ||
                                (lo <= (v.w >> 16) && hi >= (v.w & 0xFFFFu))) {
                                walk_ok = false;
                                break;
                            }
                        }
                        if (walk_ok) {
                            for (uint32_t i = nvec << 2; i < my_cnt_b; i++) {
                                uint32_t lh = my_flat[i];
                                if (lo <= (lh >> 16) && hi >= (lh & 0xFFFFu)) { walk_ok = false; break; }
                            }
                        }
                    } else {
                        for (int16_t p = my_hd; p >= 0; p = ws.pack.fast_pk.sm_next_reg[p]) {
                            uint32_t lh = ws.pack.fast_pk.sm_lohi[p];
                            if (lo <= (lh >> 16) && hi >= (lh & 0xFFFFu)) { walk_ok = false; break; }
                        }
                    }
                }
                fit_mask |= __ballot_sync(0xFFFFFFFFu, walk_ok);
            }
        }
        if (fit_mask == 0u) continue;

        uint32_t sr_hit = fit_mask & sr_bit_m;

        int win_lane = -1;
        uint8_t final_ck = ck;
        bool is_spill_xmm = false;

        if (is_xmm_cand) {
            if (!has_c) {
                if (sr_hit != 0u) {
                    win_lane = __ffs((int)sr_hit) - 1;
                } else {
                    uint32_t xm_m = fit_mask & (0x3FFFu << 13);
                    if (xm_m != 0u) win_lane = __ffs((int)xm_m) - 1;
                }
            } else if (gp_fallback && prologue_sub_idx >= 0) {
                uint32_t cs_m = (fit_mask >> 8) & 0x1Fu;
                uint32_t used_m = cs_m & callee_mask;
                if (used_m != 0u) {
                    win_lane = 8 + __ffs((int)used_m) - 1;
                    final_ck = (ck == 13u) ? 14u : 16u;
                } else if (csc_ge3) {
                    uint32_t new_m = cs_m & (~callee_mask & 0x1Fu);
                    if (new_m != 0u) {
                        win_lane = 8 + __ffs((int)new_m) - 1;
                        final_ck = (ck == 13u) ? 14u : 16u;
                    }
                }
            }
        } else {
            if (!has_c && sr_hit != 0u) {
                win_lane = __ffs((int)sr_hit) - 1;
            } else if (!has_c && (fit_mask & 0xFFu) != 0u) {
                win_lane = __ffs((int)(fit_mask & 0xFFu)) - 1;
            } else if (prologue_sub_idx >= 0) {
                uint32_t cs_m = (fit_mask >> 8) & 0x1Fu;
                uint32_t used_m = cs_m & callee_mask;
                if (used_m != 0u) {
                    win_lane = 8 + __ffs((int)used_m) - 1;
                } else if (csc_ge3) {
                    uint32_t new_m = cs_m & (~callee_mask & 0x1Fu);
                    if (new_m != 0u) win_lane = 8 + __ffs((int)new_m) - 1;
                }
            }
            if (win_lane < 0 && can_xmm_spill) {
                uint32_t xm_m = fit_mask & (0x3FFFu << 13);
                if (xm_m != 0u) {
                    win_lane = __ffs((int)xm_m) - 1;
                    final_ck = (ck == 1u || ck == 2u) ? 13u : 15u;
                    is_spill_xmm = true;
                }
            }
        }

        if (win_lane < 0) continue;

        if (win_lane >= 8 && win_lane < 13) {
            uint8_t cbit = (uint8_t)(1u << (win_lane - 8));
            if ((callee_mask & cbit) == 0u) {
                callee_mask |= cbit;
                ncallee_used++;
            }
        }
        if (is_spill_xmm) used_xmm_spill = 1u;
        any_promoted = 1u;

        if (lane == 0u) link_slot_l0(c, sl);

        if ((int)lane == win_lane) {
            if (final_ck != ck) gws.cand_kind[c] = final_ck;
            gws.cand_reg[c]      = my_reg;
            ws.pack.fast_pk.sm_next_reg[c] = my_hd;
            my_hd                = (int16_t)c;
            if (my_cnt_b < RA_PK_FLAT) my_flat[my_cnt_b] = pm.x;
            if (lo < my_lo_b) my_lo_b = lo;
            if (hi > my_hi_b) my_hi_b = hi;
            my_cnt_b++;
            #pragma unroll
            for (int w = 0; w < 8; w++) my_any[w] |= q[w];
            int32_t f0 = b0 + (((lo & pk_bmask) == 0u) ? 0 : 1);
            int32_t f1 = b1 - ((((hi + 1u) & pk_bmask) == 0u) ? 0 : 1);
            if (f0 <= f1) {
                #pragma unroll
                for (int w = 0; w < 8; w++) my_ful[w] |= word_mask(f0, f1, w * 64);
            }
            if (my_cls <= 1u) {
                uint8_t eff_pk = (final_ck == 7u || final_ck == 9u || final_ck == 16u) ? 3u :
                                 ((final_ck == 8u || final_ck == 10u || final_ck == 14u) ? 1u : final_ck);
                if (eff_pk >= 1u && eff_pk <= 3u && (func_raw_gp & my_rbit) == 0u) {
                    if (my_pk == 0u) my_pk = eff_pk;
                    else if (my_pk != eff_pk) my_pk = 255u;
                } else {
                    my_pk = 255u;
                }
            }
        }
    }

    if (lane == 0u) {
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
    }
    uint32_t my_pbit = 0u;
    if (my_cls <= 1u && my_pk >= 1u && my_pk <= 3u) {
        gws.uniform_pk[my_reg] = my_pk;
        my_pbit = (uint32_t)my_rbit;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        my_pbit |= __shfl_xor_sync(0xFFFFFFFFu, my_pbit, off);
    }
    out_any_promoted = any_promoted;
    out_prom_gp_mask = my_pbit;
    out_used_xmm_spill = (used_xmm_spill != 0u);
    __syncwarp();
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
    OptTraceRec* __restrict__ d_opt_tr = nullptr,
    RaSubTrace* __restrict__ d_sub_tr = nullptr,
    uint32_t ra_flags = RA_FL_FAST,
    DbgLocalVar* __restrict__ d_dbg_vars = nullptr,
    const DbgFuncMetaGPU* __restrict__ d_dbg_func_meta = nullptr)
{
    (void)d_src;
    (void)ra_flags;
    if (d_jobs[jid].func_flags & 512u) return; // FJ_ICF_DUP: canonical representative optimizes shared IR
    uint64_t t_all = ((d_opt_tr || d_sub_tr) && lane == 0) ? clock64() : 0ULL;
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

    // Step 0a+0b FUSED (32-lane coalesced): clear flags, detect asm/setjmp/calls, collect CFG edges & diff-array loop depth in ONE pass!
    constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
    constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
    constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
    uint32_t my_asm = 0u, my_sj = 0u, my_call = 0u, my_jt = 0u, my_cg_lea = 0u, my_cg_jmp = 0u;
    uint32_t my_cg_jmp_min = 0xFFFFFFFFu, my_cg_jmp_max = 0u;
    uint32_t nsyms = env.num_syms;

    auto record_cfg_edge = [&](uint32_t src_pc, uint32_t tgt_pc) {
        if (tgt_pc >= n) return;
        if (is_o2) {
            uint32_t ji = atomicAdd(&ws.n_jmps, 1u);
            if (ji < RA_JMP_MAX) {
                gws.jmp_src[ji] = src_pc;
                gws.jmp_tgt[ji] = tgt_pc;
            } else {
                atomicOr(&ws.jmp_ovf, 1u);
            }
        }
        if (tgt_pc <= src_pc) {
            if (is_o2) {
                uint32_t bi = atomicAdd(&ws.n_back, 1u);
                if (bi < RA_BACK_MAX) {
                    gws.back_lo[bi] = tgt_pc;
                    gws.back_hi[bi] = src_pc;
                } else {
                    atomicOr(&ws.back_ovf, 1u);
                    atomicMin(&ws.ovf_back_lo, tgt_pc);
                    atomicMax(&ws.ovf_back_hi, src_pc);
                }
                if (tgt_pc < src_pc && src_pc - tgt_pc <= 32768u) {
                    uint32_t b0 = tgt_pc >> lshift;
                    uint32_t b1 = src_pc >> lshift;
                    if (b0 < 512u) {
                        if (b1 >= 512u) b1 = 511u;
                        atomicAdd(&ws.loop_arr[b0], 1u);
                        if (b1 + 1u < 512u) atomicAdd(&ws.loop_arr[b1 + 1u], 0xFFFFFFFFu);
                    }
                }
            } else if (tgt_pc < src_pc && src_pc - tgt_pc <= 2048u) {
                uint32_t b0 = tgt_pc >> 6;
                uint32_t b1 = src_pc >> 6;
                if (b1 >= 2048u) b1 = 2047u;
                for (uint32_t b = b0; b <= b1; b++) {
                    atomicOr(&ws.loop_arr[b >> 5], 1u << (b & 31u));
                }
            }
        }
    };

    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if ((o.flags & ~0x30u) != 0u) ops[i].flags = (uint8_t)(o.flags & 0x30u); // preserve segment prefix bits (4..5)
        if (op == IR_JMP || op == IR_JCC) {
            record_cfg_edge(i, (uint32_t)o.imm);
        } else if (op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
            if (!is_pure_nop_asm(o, env)) {
                my_asm = 1u;
                my_call = 1u;
            }
        } else if (op == IR_ASM_BARRIER) {
            // Pure 0-byte compiler barrier (`asm volatile("" ::: "memory")` / `__atomic_signal_fence`):
            // preserves EF_CF barrier in Step 2E/Step 3 without disabling register allocation!
        } else if (op == IR_LEA_TLS) {
            my_call = 1u;
        } else if (op == IR_LEA && o.r2 == 255u) {
            my_cg_lea = 1u;
        } else if (op == IR_CALL_R64 && o.r2 == 1u) {
            my_cg_jmp = 1u;
            if (i < my_cg_jmp_min) my_cg_jmp_min = i;
            if (i > my_cg_jmp_max) my_cg_jmp_max = i;
        } else if (op == IR_CALL_R64) {
            my_call = 1u;
        } else if (op == IR_CALL_SYM) {
            my_call = 1u;
            uint32_t sid = (uint32_t)o.imm;
            if (sid < nsyms) {
                uint64_t nh = env.syms[sid].name_hash;
                if (nh == H_SETJMP || nh == H__SETJMP || nh == H_SIGSETJMP) my_sj = 1u;
            }
        } else if (op == IR_JTABLE_JMP || op == IR_JTABLE_TARGET) {
            my_jt = 1u;
        }
    }
    bool has_asm           = (__any_sync(0xFFFFFFFFu, my_asm) != 0);
    bool has_setjmp        = (__any_sync(0xFFFFFFFFu, my_sj) != 0);
    bool has_call_or_asm   = (__any_sync(0xFFFFFFFFu, my_call) != 0);
    bool has_jtable        = (__any_sync(0xFFFFFFFFu, my_jt) != 0);
    bool has_cg_lea        = (__any_sync(0xFFFFFFFFu, my_cg_lea) != 0);
    bool has_cg_jmp        = (__any_sync(0xFFFFFFFFu, my_cg_jmp) != 0);
    bool has_computed_goto = has_cg_lea || has_cg_jmp;
    uint32_t cg_jmp_min    = my_cg_jmp_min;
    uint32_t cg_jmp_max    = my_cg_jmp_max;
    uint32_t cg_tgt_min    = 0xFFFFFFFFu;
    if (has_cg_jmp) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t omn = __shfl_xor_sync(0xFFFFFFFFu, cg_jmp_min, off);
            uint32_t omx = __shfl_xor_sync(0xFFFFFFFFu, cg_jmp_max, off);
            if (omn < cg_jmp_min) cg_jmp_min = omn;
            if (omx > cg_jmp_max) cg_jmp_max = omx;
        }
    }
    __syncwarp();

    // Mark branch target flags BEFORE returning on has_asm (so inline-asm functions retain .Lir_* labels!)
    if (is_o2 && ws.jmp_ovf == 0u && !has_setjmp && !has_jtable && !has_asm && !has_computed_goto) {
        uint32_t nj = ws.n_jmps;
        for (uint32_t ji = lane; ji < nj; ji += 32u) {
            uint32_t tgt = gws.jmp_tgt[ji];
            if (tgt < n) ops[tgt].flags |= 1u;
        }
    } else {
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t tgt = (uint32_t)ops[i].imm;
                if (tgt < n) ops[tgt].flags |= 1u;
            } else if (op == IR_LEA && ops[i].r2 == 255u) {
                uint32_t tgt = (uint32_t)ops[i].imm;
                if (tgt < n) ops[tgt].flags |= 1u;
            } else if (op == IR_JTABLE_JMP) {
                uint32_t tbl = (uint32_t)ops[i].imm;
                uint32_t cnt = ops[i].aux;
                if (tbl < n) ops[tbl].flags |= 1u;
                if (is_o2 && !has_setjmp && !has_asm && tbl < n) {
                    uint32_t end = (tbl + cnt <= n) ? (tbl + cnt) : n;
                    for (uint32_t k = tbl; k < end; k++) {
                        if (ops[k].op == IR_JTABLE_TARGET) {
                            uint32_t tgt = (uint32_t)ops[k].imm;
                            if (tgt < n) {
                                ops[tgt].flags |= 1u;
                                record_cfg_edge(i, tgt);
                            }
                        }
                    }
                }
            } else if (op == IR_JTABLE_TARGET) {
                uint32_t tgt = (uint32_t)ops[i].imm;
                if (tgt < n) ops[tgt].flags |= 1u;
            }
        }
    }
    __syncwarp();
    if (has_computed_goto) {
        uint32_t my_tmin = 0xFFFFFFFFu;
        for (uint32_t i = lane; i < n; i += 32u) {
            uint8_t op = ops[i].op;
            if (op == IR_LEA && ops[i].r2 == 255u) {
                uint32_t tgt = (uint32_t)ops[i].imm;
                if (tgt < n) {
                    ops[tgt].flags |= 3u;
                    if (tgt < my_tmin) my_tmin = tgt;
                }
            } else if (has_cg_jmp && !has_cg_lea && op == IR_CLABEL) {
                ops[i].flags |= 3u;
                if (i < my_tmin) my_tmin = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t omn = __shfl_xor_sync(0xFFFFFFFFu, my_tmin, off);
            if (omn < my_tmin) my_tmin = omn;
        }
        cg_tgt_min = my_tmin;
        if (is_o2 && !has_setjmp && !has_asm && has_cg_jmp && lane == 0u && cg_tgt_min < cg_jmp_max) {
            // Direct-threaded interpreter loop spans [cg_tgt_min .. cg_jmp_max] via indirect jumps
            uint32_t b0 = cg_tgt_min >> lshift;
            uint32_t b1 = cg_jmp_max >> lshift;
            if (b0 < 512u) {
                if (b1 >= 512u) b1 = 511u;
                ws.loop_arr[b0] += 1u;
                if (b1 + 1u < 512u) ws.loop_arr[b1 + 1u] += 0xFFFFFFFFu;
            }
        }
        __syncwarp();

        // Constant-Boolean Jump Threading for computed-goto functions (skipped by ir_opt_cfg):
        // Threads `test RAX,RAX; je (mov 0; test; je dst)` and `mov 0/1; jmp (test; jcc)` -> exact CFG!
        if (is_o2 && !has_setjmp && !has_asm) {
            auto eflags_dead_at = [&](uint32_t pos) -> bool {
                uint32_t lim = (pos + 8u < n) ? (pos + 8u) : n;
                for (uint32_t k = pos; k < lim; k++) {
                    const IrOp ok = ops[k];
                    uint8_t kop = ok.op;
                    if (kop == IR_NOP) continue;
                    uint16_t d = c_op_eff.t[kop];
                    if ((d & EF_RF) != 0u) return false;
                    if ((d & EF_WF) != 0u || ((d & EF_WF_ZIMM) != 0u && ok.imm == 0ULL)) return true;
                    if (kop == IR_JMP || kop == IR_RET || kop == IR_LEAVE ||
                        kop == IR_CALL_SYM || kop == IR_CALL_R64 || kop == IR_UD2) return true;
                    if ((d & (EF_CF | EF_ALL)) != 0u) return false;
                }
                return false;
            };
            uint32_t any_thr = 0u;
            for (int tpass = 0; tpass < 3; tpass++) {
                uint32_t my_thr = 0u;
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    if (o.op == IR_JCC && o.r1 == CC_E && i > 0u) {
                        const IrOp opv = ops[i - 1u];
                        if ((opv.op == IR_TEST_RR64 || opv.op == IR_TEST_RR32) &&
                            opv.r1 == RAX && opv.r2 == RAX) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t + 2u < n &&
                                (ops[t].op == IR_MOV_RI64 || ops[t].op == IR_MOV_RI32) &&
                                ops[t].r1 == RAX && ops[t].imm == 0ULL &&
                                (ops[t + 1u].op == IR_TEST_RR64 || ops[t + 1u].op == IR_TEST_RR32) &&
                                ops[t + 1u].r1 == RAX && ops[t + 1u].r2 == RAX &&
                                ops[t + 2u].op == IR_JCC && ops[t + 2u].r1 == CC_E &&
                                ops[t + 2u].imm < n && (uint32_t)ops[t + 2u].imm != t) {
                                ops[i].imm = ops[t + 2u].imm;
                                my_thr = 1u;
                            }
                        }
                    } else if (o.op == IR_JMP && i > 0u && (o.flags & 1u) == 0u) {
                        const IrOp opv = ops[i - 1u];
                        if ((opv.op == IR_MOV_RI64 || opv.op == IR_MOV_RI32) && opv.r1 == RAX) {
                            uint32_t t = (uint32_t)o.imm;
                            if (t + 1u < n &&
                                (ops[t].op == IR_TEST_RR64 || ops[t].op == IR_TEST_RR32) &&
                                ops[t].r1 == RAX && ops[t].r2 == RAX &&
                                ops[t + 1u].op == IR_JCC &&
                                (ops[t + 1u].r1 == CC_E || ops[t + 1u].r1 == CC_NE) &&
                                ops[t + 1u].imm < n) {
                                bool is_z = (opv.op == IR_MOV_RI32) ? ((uint32_t)opv.imm == 0u) : (opv.imm == 0ULL);
                                bool taken = is_z ? (ops[t + 1u].r1 == CC_E) : (ops[t + 1u].r1 == CC_NE);
                                uint32_t ntgt = taken ? (uint32_t)ops[t + 1u].imm : (t + 2u);
                                if (ntgt < n && ntgt != t && eflags_dead_at(ntgt)) {
                                    ops[i].imm = ntgt;
                                    my_thr = 1u;
                                }
                            } else if (t < n && ops[t].op == IR_JMP && ops[t].imm < n && (uint32_t)ops[t].imm != t) {
                                ops[i].imm = ops[t].imm;
                                my_thr = 1u;
                            }
                        }
                    }
                }
                uint32_t p_thr = __any_sync(0xFFFFFFFFu, my_thr);
                any_thr |= p_thr;
                __syncwarp();
                if (p_thr == 0u) break;
            }
            if (any_thr != 0u) {
                // Re-mark exact branch targets, fold dead `mov 0; test; je` -> `jmp`, & rebuild CFG edge tables!
                for (uint32_t i = lane; i < n; i += 32u) ops[i].flags &= 0x30u;
                for (uint32_t s = lane; s < 512u; s += 32u) ws.loop_arr[s] = 0u;
                if (lane == 0u) {
                    ws.n_jmps = 0u; ws.jmp_ovf = 0u;
                    ws.n_back = 0u; ws.back_ovf = 0u; ws.ovf_back_lo = 0xFFFFFFFFu; ws.ovf_back_hi = 0u;
                }
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        uint32_t tgt = (uint32_t)ops[i].imm;
                        if (tgt < n) ops[tgt].flags |= 1u;
                    } else if (op == IR_LEA && ops[i].r2 == 255u) {
                        uint32_t tgt = (uint32_t)ops[i].imm;
                        if (tgt < n) ops[tgt].flags |= 1u;
                    } else if (op == IR_JTABLE_JMP) {
                        uint32_t tbl = (uint32_t)ops[i].imm;
                        if (tbl < n) ops[tbl].flags |= 1u;
                    } else if (op == IR_JTABLE_TARGET) {
                        uint32_t tgt = (uint32_t)ops[i].imm;
                        if (tgt < n) ops[tgt].flags |= 1u;
                    }
                }
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_LEA && ops[i].r2 == 255u) {
                        uint32_t tgt = (uint32_t)ops[i].imm;
                        if (tgt < n) ops[tgt].flags |= 3u;
                    } else if (has_cg_jmp && !has_cg_lea && op == IR_CLABEL) {
                        ops[i].flags |= 3u;
                    }
                }
                __syncwarp();
                // Rule A3: `mov RAX, 0; test RAX, RAX (no tgt); je dst (no tgt)` -> unconditional `jmp dst` (preserves RAX & EFLAGS!)
                for (uint32_t i = lane; i + 2u < n; i += 32u) {
                    if ((ops[i].op == IR_MOV_RI64 || ops[i].op == IR_MOV_RI32) &&
                        ops[i].r1 == RAX && ops[i].imm == 0ULL &&
                        (ops[i + 1u].flags & 1u) == 0u &&
                        (ops[i + 1u].op == IR_TEST_RR64 || ops[i + 1u].op == IR_TEST_RR32) &&
                        ops[i + 1u].r1 == RAX && ops[i + 1u].r2 == RAX &&
                        (ops[i + 2u].flags & 1u) == 0u &&
                        ops[i + 2u].op == IR_JCC && ops[i + 2u].r1 == CC_E &&
                        ops[i + 2u].imm < n) {
                        ops[i + 2u] = {IR_JMP, 0, 0, 0, 0, ops[i + 2u].imm};
                    }
                }
                __syncwarp();
                for (uint32_t i = lane; i < n; i += 32u) {
                    uint8_t op = ops[i].op;
                    if (op == IR_JMP || op == IR_JCC) {
                        record_cfg_edge(i, (uint32_t)ops[i].imm);
                    } else if (op == IR_JTABLE_JMP) {
                        uint32_t tbl = (uint32_t)ops[i].imm;
                        uint32_t cnt = ops[i].aux;
                        if (tbl < n) {
                            uint32_t end = (tbl + cnt <= n) ? (tbl + cnt) : n;
                            for (uint32_t k = tbl; k < end; k++) {
                                if (ops[k].op == IR_JTABLE_TARGET) record_cfg_edge(i, (uint32_t)ops[k].imm);
                            }
                        }
                    }
                }
                __syncwarp();
                if (has_cg_jmp && lane == 0u && cg_tgt_min < cg_jmp_max) {
                    uint32_t b0 = cg_tgt_min >> lshift;
                    uint32_t b1 = cg_jmp_max >> lshift;
                    if (b0 < 512u) {
                        if (b1 >= 512u) b1 = 511u;
                        ws.loop_arr[b0] += 1u;
                        if (b1 + 1u < 512u) ws.loop_arr[b1 + 1u] += 0xFFFFFFFFu;
                    }
                }
                __syncwarp();
            }
        }
    }
    if (has_asm) return;
    if (is_o2 && !has_setjmp) {
        // 32-lane warp prefix sum over 512-entry difference array ws.loop_arr (20 cycles!)
        uint32_t base = lane * 16u;
        uint32_t run = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; k++) {
            run += ws.loop_arr[base + k];
            ws.loop_arr[base + k] = run;
        }
        uint32_t lane_tot = run;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xFFFFFFFFu, lane_tot, off);
            if (lane >= (uint32_t)off) lane_tot += prev;
        }
        uint32_t excl = __shfl_up_sync(0xFFFFFFFFu, lane_tot, 1);
        if (lane > 0u && excl != 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < 16u; k++) {
                ws.loop_arr[base + k] += excl;
            }
        }
        __syncwarp();
    }

    auto is_tgt_c = [&](uint32_t idx) -> bool { return (ops[idx].flags & 1u) != 0; };
    uint64_t t_s1 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    // Step 1 (100% COALESCED 32-lane ballot): Zero-overhead parallel 1A + L1-hot sparse 1B/1C/1D!
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t idx = base + lane;
        bool multi_hit = false;
        if (idx < n) {
            const IrOp o = ops[idx];
            uint8_t op = o.op;
            if ((o.flags & 0x30u) == 0u) {
                // 1A (32-lane parallel!): Eliminate ADD_RI64/SUB_RI64 r, 0 and MOV_RR64 r, r
                if (((op == IR_ADD_RI64 || op == IR_SUB_RI64) && o.imm == 0ULL) ||
                    (op == IR_MOV_RR64 && o.r1 == o.r2)) {
                    ops[idx].op = IR_NOP;
                } else if ((op == IR_LEA && o.r1 == RAX && o.r2 == RBP) ||
                           (op == IR_PUSH && o.r1 == RAX) ||
                           (op == IR_SUB_RI64 && o.r1 == RSP && o.imm == 8ULL) ||
                           op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) {
                    multi_hit = true;
                }
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, multi_hit);
        if (m != 0u && lane == 0u) {
            while (m != 0u) {
                uint32_t bit = (uint32_t)(__ffs(m) - 1);
                m &= (m - 1u);
                uint32_t i = base + bit;
                uint8_t op = ops[i].op;
                if (op == IR_NOP || (ops[i].flags & 0x30u) != 0u) continue;

                // 1B: Direct Local Assignment Fusion
                if (op == IR_LEA && ops[i].r1 == RAX && ops[i].r2 == RBP && i + 4u < n &&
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
                if (op == IR_PUSH && ops[i].r1 == RAX && i + 3u < n &&
                    !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
                    ops[i+2].op == IR_POP && ops[i+2].r1 == RCX)
                {
                    uint8_t mp = ops[i+1].op;
                    bool simple_load = (mp == IR_MOV_RI64 || mp == IR_MOV_RI32 ||
                                        ((mp == IR_MOV_RM64 || mp == IR_MOV_RM32 || mp == IR_MOVSXD_RM ||
                                          mp == IR_MOVSX_RM8 || mp == IR_MOVZX_RM8 || mp == IR_MOVSX_RM16 || mp == IR_MOVZX_RM16) &&
                                         ops[i+1].r2 == RBP && (ops[i+1].flags & 0x30u) == 0));
                    uint8_t alu = ops[i+3].op;
                    if (simple_load && ops[i+1].r1 == RAX) {
                        uint8_t fl3 = ops[i+3].flags;
                        ops[i] = {IR_MOV_RR64, RCX, RAX, ops[i].flags, 0, 0};
                        ops[i+2].op = IR_NOP;
                        if ((mp == IR_MOV_RI64 || mp == IR_MOV_RI32) &&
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
                                       i + 4u < n && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR64 &&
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
                                       i + 4u < n && !is_tgt_c(i+4) && ops[i+4].op == IR_MOV_RR32 &&
                                       ops[i+4].r1 == RAX && ops[i+4].r2 == RCX) {
                                ops[i].op = IR_NOP; ops[i+1].op = IR_NOP; ops[i+4].op = IR_NOP;
                                ops[i+3] = {IR_SUB_RI32, RAX, 0, fl3, 0, imm};
                            } else if (imm < 64 && alu == IR_MOV_RR64 && ops[i+3].r1 == RDX && ops[i+3].r2 == RAX &&
                                       i + 6u < n && !is_tgt_c(i+4) && !is_tgt_c(i+5) && !is_tgt_c(i+6) &&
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

                // 1E: SSE Binary Push/Pop Elimination (`sub $8, %rsp; movsd/ss %xmm0, (%rsp); <load xmm0>; movsd/ss (%rsp), %xmm1; add $8, %rsp; <fp binop>`)
                if (op == IR_SUB_RI64 && ops[i].r1 == RSP && ops[i].imm == 8ULL && i + 5u < n &&
                    !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) && !is_tgt_c(i+4) && !is_tgt_c(i+5) &&
                    (ops[i+1].flags & 0x30u) == 0u && (ops[i+2].flags & 0x30u) == 0u &&
                    (ops[i+3].flags & 0x30u) == 0u && (ops[i+4].flags & 0x30u) == 0u &&
                    ops[i+4].op == IR_ADD_RI64 && ops[i+4].r1 == RSP && ops[i+4].imm == 8ULL)
                {
                    bool is_sd = (ops[i+1].op == IR_MOVSD_MX && ops[i+1].r1 == RSP && ops[i+1].r2 == XMM0 && ops[i+1].imm == 0ULL &&
                                  ops[i+3].op == IR_MOVSD_XM && ops[i+3].r1 == XMM1 && ops[i+3].r2 == RSP && ops[i+3].imm == 0ULL &&
                                  (is_sd_binop(ops[i+5].op) || ops[i+5].op == IR_UCOMISD));
                    bool is_ss = (ops[i+1].op == IR_MOVSS_MX && ops[i+1].r1 == RSP && ops[i+1].r2 == XMM0 && ops[i+1].imm == 0ULL &&
                                  ops[i+3].op == IR_MOVSS_XM && ops[i+3].r1 == XMM1 && ops[i+3].r2 == RSP && ops[i+3].imm == 0ULL &&
                                  (is_ss_binop(ops[i+5].op) || ops[i+5].op == IR_UCOMISS));
                    if (is_sd || is_ss) {
                        const IrOp& o2 = ops[i+2];
                        bool safe_ld = ((o2.op == (is_sd ? IR_MOVSD_XM : IR_MOVSS_XM) && o2.r1 == XMM0 && o2.r2 == RBP) ||
                                        (o2.op == (is_sd ? IR_MOVSD_RR : IR_MOVSS_RR) && o2.r1 == XMM0 && o2.r2 != XMM1));
                        if (safe_ld) {
                            ops[i] = {is_sd ? IR_MOVSD_RR : IR_MOVSS_RR, XMM1, XMM0, ops[i].flags, 0, 0};
                            ops[i+1].op = IR_NOP;
                            ops[i+3].op = IR_NOP;
                            ops[i+4].op = IR_NOP;
                            continue;
                        }
                    }
                }

                // 1D: Compare + SetCC + Test + JCC Branch Fusion (4 ops -> 2 ops)
                if ((op == IR_CMP_RR64 || op == IR_CMP_RR32 || op == IR_CMP_RI64 || op == IR_CMP_RI32) &&
                    i + 3u < n && !is_tgt_c(i+1) && !is_tgt_c(i+2) && !is_tgt_c(i+3) &&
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
    }

    static const uint8_t CALLEE_REGS[5] = {RBX, R12, R13, R14, R15};
    static const uint32_t W_TBL[7] = {1u, 16u, 128u, 1024u, 4096u, 16384u, 65536u};

    // =========================================================================
    // -O1 PATH: 100% UNCHANGED ORIGINAL TOP-5 CALLEE-SAVED PROMOTION & STEP 3
    // =========================================================================
    if (!is_o2) {
        if (has_setjmp || has_computed_goto) return;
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
        if (lane == 0u && d_dbg_vars && d_dbg_func_meta) {
            const DbgFuncMetaGPU& dm = d_dbg_func_meta[jid];
            for (uint32_t v = 0u; v < dm.var_count; v++) {
                DbgLocalVar& dv = d_dbg_vars[dm.var_start + v];
                if (dv.kind != DBG_VAR_STACK_LOCAL && dv.kind != DBG_VAR_PARAM) continue;
                for (int r = 0; r < nprom; r++) {
                    if (prom_disp[r] == dv.rbp_off) {
                        dv.reg_dwarf = x86_reg_to_dwarf_reg(CALLEE_REGS[r], false);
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
        uint32_t lane_chunk  = (n < 256u) ? n : ((n <= 2048u) ? 64u : 32u);
        uint32_t tile_stride = (n < 256u) ? n : (32u * lane_chunk);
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
    bool func_has_xmm = true;
    if (lane < 16u) gws.uniform_pk[lane] = 0u;
    __syncwarp();

    // Run live-interval register allocation when no setjmp/computed-goto and n <= 65536
    if (!has_setjmp && n <= 65536u) {
        // Dynamic hash table capacity scaled to function size (zero overhead on small funcs, mega-func ready!)
        const uint32_t ht_cap = (n <= 512u) ? 256u : ((n <= 2048u) ? 512u : ((n <= 8192u) ? 1024u : RA_HT_MAX));
        const uint32_t ht_mask = ht_cap - 1u;
        const uint32_t ht_probe = (ht_cap <= 512u) ? 32u : 128u;

        // Dynamic bucket shift keeping num_bkts <= 256 so hot bucket arrays live 100% in 20-cycle SMEM!
        uint32_t bshift = 0u;
        if (n > 256u) {
            bshift = 3u;
            while (((n - 1u) >> bshift) >= 256u) bshift++;
        }
        const uint32_t num_bkts = ((n - 1u) >> bshift) + 1u;

        // 64-bit phase occupancy shift (>= 64 ops/bit for n >= 512 -> zero false-positive gap scans on ChaCha20!)
        uint32_t pshift = (n >= 512u) ? 6u : 5u;
        while (((n - 1u) >> pshift) >= 64u) pshift++;

        for (uint32_t s = lane; s < ht_cap; s += 32u) {
            gws.ht_disp[s]       = 0;
            gws.ht_mask[s]       = 0u;
            gws.ht_score[s]      = 0u;
            gws.ht_lea_span[s]   = 0;
            gws.ht_span[s]       = 0u;
            gws.ht_first_pc[s]   = 0xFFFFFFFFu;
            gws.ht_last_pc[s]    = 0u;
            gws.ht_def_cnt[s]    = 0u;
            gws.ht_touch_mask[s] = 0ULL;
            gws.ht_def_mask[s]   = 0ULL;
            gws.ht_prom_idx[s]   = 0xFFFFu;
        }
        __syncwarp();

        auto ght_find_or_add = [&](int32_t d) -> int {
            uint32_t h = ((uint32_t)(-d) * 2654435761u) & ht_mask;
            for (uint32_t step = 0u; step < ht_probe; step++) {
                uint32_t p = (h + step) & ht_mask;
                int32_t cur = gws.ht_disp[p];
                if (cur == d) return (int)p;
                if (cur != 0) continue;
                int32_t prev = atomicCAS(&gws.ht_disp[p], 0, d);
                if (prev == 0) { atomicAdd(&ws.ht_count, 1u); return (int)p; }
                if (prev == d) return (int)p;
            }
            return -1;
        };
        auto ght_find = [&](int32_t d) -> int {
            uint32_t h = ((uint32_t)(-d) * 2654435761u) & ht_mask;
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

            uint16_t req_m = 0u;
            int32_t lea_sp = 0;
            uint32_t acc_span = 0u;
            if (op == IR_LEA && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                lea_sp = o.aux ? (int32_t)o.aux : 1024;
            } else if (op == IR_LEA_SIB && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                lea_sp = -d;
            } else if (op == IR_MOV_RM64 && o.r2 == RBP)   { req_m = RA_ACC_RM64; acc_span = 8u; }
            else if (op == IR_MOV_MR64 && o.r1 == RBP)     { req_m = RA_ACC_MR64; acc_span = 8u; }
            else if (op == IR_MOVSXD_RM && o.r2 == RBP)    { req_m = RA_ACC_SX32; acc_span = 4u; }
            else if (op == IR_MOV_RM32 && o.r2 == RBP)     { req_m = RA_ACC_RM32; acc_span = 4u; }
            else if (op == IR_MOV_MR32 && o.r1 == RBP)     { req_m = RA_ACC_MR32; acc_span = 4u; }
            else if (op == IR_MOVZX_RM8 && o.r2 == RBP)    { req_m = RA_ACC_ZX8;  acc_span = 1u; }
            else if (op == IR_MOVSX_RM8 && o.r2 == RBP)    { req_m = RA_ACC_SX8;  acc_span = 1u; }
            else if (op == IR_MOV_MR8 && o.r1 == RBP)      { req_m = RA_ACC_MR8;  acc_span = 1u; }
            else if (op == IR_MOVZX_RM16 && o.r2 == RBP)   { req_m = RA_ACC_ZX16; acc_span = 2u; }
            else if (op == IR_MOVSX_RM16 && o.r2 == RBP)   { req_m = RA_ACC_SX16; acc_span = 2u; }
            else if (op == IR_MOV_MR16 && o.r1 == RBP)     { req_m = RA_ACC_MR16; acc_span = 2u; }
            else if (op == IR_MOVSD_XM && o.r2 == RBP)     { req_m = RA_ACC_F64;  acc_span = 8u; }
            else if (op == IR_MOVSS_XM && o.r2 == RBP)     { req_m = RA_ACC_F32;  acc_span = 4u; }
            else if (op == IR_MOVSD_MX && o.r1 == RBP)     { req_m = RA_ACC_F64;  acc_span = 8u; }
            else if (op == IR_MOVSS_MX && o.r1 == RBP)     { req_m = RA_ACC_F32;  acc_span = 4u; }
            else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                req_m = RA_ACC_BAD;
                acc_span = o.aux ? (uint32_t)o.aux : 8u;
            }
            else continue;

            int slot = ght_find_or_add(d);
            if (lea_sp > 0) {
                if (slot >= 0) {
                    if (gws.ht_lea_span[slot] < lea_sp) atomicMax(&gws.ht_lea_span[slot], lea_sp);
                    if ((gws.ht_mask[slot] & RA_ACC_BAD) == 0u) atomicOr(&gws.ht_mask[slot], (uint32_t)RA_ACC_BAD);
                } else {
                    atomicOr(&ws.lea_ovf, 1u);
                }
                continue;
            }
            if (slot < 0) {
                atomicOr(&ws.ht_ovf, 1u);
                continue;
            }
            if (gws.ht_span[slot] < acc_span) atomicMax(&gws.ht_span[slot], acc_span);
            if (gws.ht_first_pc[slot] > i) atomicMin(&gws.ht_first_pc[slot], i);
            if (gws.ht_last_pc[slot] < i) atomicMax(&gws.ht_last_pc[slot], i);
            uint64_t pbit = 1ULL << (i >> pshift);
            if ((gws.ht_touch_mask[slot] & pbit) == 0ULL) {
                atomicOr((unsigned long long*)&gws.ht_touch_mask[slot], (unsigned long long)pbit);
            }
            if (op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                op == IR_MOVSD_MX || op == IR_MOVSS_MX) {
                atomicAdd(&gws.ht_def_cnt[slot], 1u);
                if ((gws.ht_def_mask[slot] & pbit) == 0ULL) {
                    atomicOr((unsigned long long*)&gws.ht_def_mask[slot], (unsigned long long)pbit);
                }
            }

            uint32_t cm = gws.ht_mask[slot];
            if ((cm & req_m) != req_m) {
                atomicOr(&gws.ht_mask[slot], (uint32_t)req_m);
                cm |= (uint32_t)req_m;
            }
            if ((cm & RA_ACC_BAD) == 0u && gws.ht_score[slot] < u_cap) {
                uint32_t lb = i >> lshift;
                uint32_t ld = (lb < 512u) ? ws.loop_arr[lb] : 0u;
                if (ld > 6u) ld = 6u;
                atomicAdd(&gws.ht_score[slot], W_TBL[ld]);
            }
        }
        __syncwarp();

        t_s2lea = ((d_opt_tr || d_sub_tr) && lane == 0) ? clock64() : 0ULL;
        uint64_t st_2ca = t_s2lea, st_2ca2 = t_s2lea, st_2cb = t_s2lea, st_2cb2 = t_s2lea, st_2cb2_csr = t_s2lea;
        uint64_t st_2cc = t_s2lea, st_sort = t_s2lea, st_pack = t_s2lea, st_2e = t_s2lea;
        uint32_t tr_n_used = 0u, tr_n_jmps = 0u, tr_n_back = 0u, tr_ncand_init = 0u, tr_ncand_final = 0u, tr_tot_acc = 0u;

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
                        if (gws.ht_mask[s] & RA_ACC_BAD) continue;
                        int32_t cd = gws.ht_disp[s];
                        int32_t cspan = gws.ht_span[s] ? (int32_t)gws.ht_span[s] : 8;
                        for (uint32_t l = 0u; l < nleas; l++) {
                            if (cd < gws.lea_disp[l] + gws.lea_span[l] && cd + cspan > gws.lea_disp[l]) {
                                gws.ht_mask[s] |= RA_ACC_BAD;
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
                                    atomicOr(&gws.ht_mask[s], (uint32_t)RA_ACC_BAD);
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();

            // Pairwise overlap check over compacted non-empty slots: O(U log U) sorted SMEM in fast mode!
            const bool use_fast_o2 = ((ra_flags & RA_FL_FAST) != 0u);
            const bool use_ovl_smem = use_fast_o2 && (n_used <= 1024u) && (n_used > 1u);
            uint32_t max_osp_all = 0u;
            if (use_ovl_smem) {
                uint32_t l_max_sp = 0u;
                for (uint32_t ui = lane; ui < n_used; ui += 32u) {
                    uint32_t s = gws.used_slots[ui];
                    ws.ovl.s_od[ui] = gws.ht_disp[s];
                    uint32_t sp = gws.ht_span[s];
                    if (sp > l_max_sp) l_max_sp = sp;
                    ws.ovl.s_osp[ui] = (uint8_t)((sp > 255u) ? 255u : sp);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, l_max_sp, off);
                    if (o > l_max_sp) l_max_sp = o;
                }
                max_osp_all = l_max_sp;
                __syncwarp();

                // 32-lane warp-parallel Batcher Odd-Even Mergesort on (s_od, s_osp) by s_od ascending!
                if (n_used >= 32u && max_osp_all <= 255u) {
                    uint32_t P = 1u;
                    while (P < n_used) P <<= 1;
                    for (uint32_t logp = 0u; (1u << logp) < P; logp++) {
                        uint32_t p = 1u << logp;
                        uint32_t nblk = P >> (logp + 1u);
                        for (int32_t logk = (int32_t)logp; logk >= 0; logk--) {
                            uint32_t k = 1u << (uint32_t)logk;
                            uint32_t total_pairs = (k == p) ? (P >> 1) : (nblk * ((p >> (uint32_t)logk) - 1u) * k);
                            uint32_t g_per_blk = (k == p) ? 0u : ((p >> (uint32_t)logk) - 1u);
                            for (uint32_t t = lane; t < total_pairs; t += 32u) {
                                uint32_t a;
                                if (k == p) {
                                    uint32_t blk = t >> logp;
                                    uint32_t u   = t & (p - 1u);
                                    a = (blk << (logp + 1u)) + u;
                                } else {
                                    uint32_t grp = t >> (uint32_t)logk;
                                    uint32_t ii  = t & (k - 1u);
                                    uint32_t blk = grp / g_per_blk;
                                    uint32_t g   = grp - blk * g_per_blk;
                                    a = (blk << (logp + 1u)) + ((2u * g + 1u) << (uint32_t)logk) + ii;
                                }
                                uint32_t b = a + k;
                                if (b < n_used) {
                                    int32_t da = ws.ovl.s_od[a], db = ws.ovl.s_od[b];
                                    if (db < da) {
                                        ws.ovl.s_od[a] = db; ws.ovl.s_od[b] = da;
                                        uint8_t sa = ws.ovl.s_osp[a];
                                        ws.ovl.s_osp[a] = ws.ovl.s_osp[b];
                                        ws.ovl.s_osp[b] = sa;
                                    }
                                }
                            }
                            __syncwarp();
                        }
                    }
                }
            }
            const bool use_ovl_sorted = use_ovl_smem && (n_used >= 32u) && (max_osp_all <= 255u);
            for (uint32_t ui = lane; ui < n_used; ui += 32u) {
                uint32_t s = gws.used_slots[ui];
                uint16_t am = (uint16_t)gws.ht_mask[s];
                if (am & RA_ACC_BAD) continue;
                int32_t cd = gws.ht_disp[s];
                int32_t cspan = gws.ht_span[s] ? (int32_t)gws.ht_span[s] : 8;
                bool bad = false;
                if (use_ovl_sorted) {
                    // Binary search exact position of cd in sorted s_od[0..n_used-1] -> O(log U) + O(1) neighbor check!
                    uint32_t lo_s = 0u, hi_s = n_used;
                    while (lo_s < hi_s) {
                        uint32_t mid = (lo_s + hi_s) >> 1;
                        if (ws.ovl.s_od[mid] < cd) lo_s = mid + 1u;
                        else hi_s = mid;
                    }
                    int32_t pos = (int32_t)lo_s;
                    for (int32_t j = pos - 1; j >= 0; j--) {
                        int32_t od = ws.ovl.s_od[j];
                        if (od + (int32_t)max_osp_all <= cd) break;
                        int32_t ospan = (int32_t)ws.ovl.s_osp[j];
                        if (ospan > 0 && cd < od + ospan) { bad = true; break; }
                    }
                    if (!bad) {
                        for (uint32_t j = (uint32_t)(pos + 1); j < n_used; j++) {
                            int32_t od = ws.ovl.s_od[j];
                            if (od >= cd + cspan) break;
                            if (ws.ovl.s_osp[j] > 0u) { bad = true; break; }
                        }
                    }
                } else if (use_ovl_smem && max_osp_all <= 255u) {
                    for (uint32_t uj = 0u; uj < n_used; uj++) {
                        if (uj == ui) continue;
                        int32_t ospan = (int32_t)ws.ovl.s_osp[uj];
                        if (ospan > 0) {
                            int32_t od = ws.ovl.s_od[uj];
                            if (cd < od + ospan && od < cd + cspan) {
                                bad = true;
                                break;
                            }
                        }
                    }
                } else {
                    for (uint32_t uj = 0u; uj < n_used; uj++) {
                        if (uj == ui) continue;
                        uint32_t t = gws.used_slots[uj];
                        int32_t od = gws.ht_disp[t];
                        int32_t ospan = (int32_t)gws.ht_span[t];
                        if (ospan > 0 && cd < od + ospan && od < cd + cspan) {
                            bad = true;
                            break;
                        }
                    }
                }
                if (bad) {
                    gws.ht_mask[s] |= RA_ACC_BAD;
                    continue;
                }
                // 32-lane parallel mixed-width (MR32 + RM64) soundness verification (sets RA_ACC_MIX3264_BAD, NOT RA_ACC_BAD, so dead-gap splitting & Step 2E still work!)
                if ((am & RA_ACC_MR32) != 0u && (am & RA_ACC_RM64) != 0u) {
                    uint32_t fpc = gws.ht_first_pc[s];
                    uint32_t lpc = gws.ht_last_pc[s];
                    bool mix_bad = false;
                    if (lpc - fpc > 2048u) {
                        mix_bad = true;
                    } else {
                        bool last_mr64 = false;
                        const uint64_t tmask_2b = gws.ht_touch_mask[s];
                        const uint32_t pmask_2b = (1u << pshift) - 1u;
                        for (uint32_t k = fpc; k <= lpc && k < n; k++) {
                            if (use_fast_o2 && !last_mr64 && (k & pmask_2b) == 0u &&
                                ((tmask_2b >> (k >> pshift)) & 1ULL) == 0ULL) {
                                k += pmask_2b;
                                continue;
                            }
                            const IrOp& ok = ops[k];
                            if ((ok.flags & 1u) != 0u) last_mr64 = false;
                            if (ok.op == IR_NOP || (ok.flags & 0x30u) != 0u) continue;
                            if (ok.op == IR_MOV_MR64 && ok.r1 == RBP && (int32_t)(int64_t)ok.imm == cd) {
                                last_mr64 = true;
                            } else if (ok.op == IR_MOV_MR32 && ok.r1 == RBP && (int32_t)(int64_t)ok.imm == cd) {
                                last_mr64 = false;
                            } else if (ok.op == IR_MOV_RM64 && ok.r2 == RBP && (int32_t)(int64_t)ok.imm == cd) {
                                if (!last_mr64) { mix_bad = true; break; }
                            }
                        }
                    }
                    if (mix_bad) gws.ht_mask[s] |= RA_ACC_MIX3264_BAD;
                }
            }
            __syncwarp();

            // Step 2C-O2a (32-lane parallel): Compute exact intra-BB bucket transfer summaries ONCE!
            if (d_sub_tr && lane == 0) { st_2ca = clock64(); tr_n_used = n_used; }
            // Uses intra-BB `bb_def` masking so local scratch temps NEVER leak into `bkt_bwd_use` or `bkt_live_bwd`,
            // PLUS exact `bkt_fall_kill` & `bkt_bwd_kill` even inside buckets containing branches!
            constexpr uint32_t CALL_KILL_MASK =
                ((1u << RAX) | (1u << RCX) | (1u << RDX) | (1u << RSI) | (1u << RDI) |
                 (1u << R8)  | (1u << R9)  | (1u << R10) | (1u << R11)) | (0xFFFFu << 16);
            const bool use_sb = use_fast_o2 && (bshift >= 5u);
            const bool sb_16  = use_sb && (bshift >= 7u);
            const uint32_t sbshift = sb_16 ? (bshift - 4u) : ((bshift >= 5u) ? (bshift - 3u) : 0u);
            if (bshift >= 5u) {
                for (uint32_t b = 0u; b < num_bkts; b++) {
                    uint32_t bs = b << bshift;
                    uint32_t be = bs + (1u << bshift);
                    if (be > n) be = n;
                    uint32_t blen = be - bs;
                    uint32_t sub = use_sb ? (1u << (bshift - 5u)) : ((blen + 31u) >> 5);
                    uint32_t s_s = bs + lane * sub;
                    if (s_s > be) s_s = be;
                    uint32_t s_e = (s_s + sub < be) ? (s_s + sub) : be;

                    uint32_t l_touch = 0u, l_use_pre = 0u, l_use_post = 0u, l_def = 0u;
                    uint32_t l_def_cf = 0u, l_fgen = 0u, l_fkill = 0u, l_fgen_raw = 0u;
                    uint32_t l_bf = 0u, l_has_rst = 0u, l_has_cf = 0u, l_last_nn = 0u;
                    uint32_t l_sb_u = 0u, l_sb_k = 0u, l_sb_ur = 0u, l_sb_fl = 0u;
                    for (uint32_t i = s_s; i < s_e; i++) {
                        const IrOp o = ops[i];
                        if ((o.flags & 1u) != 0u) {
                            l_bf |= 4u;
                            if (i > bs) {
                                l_bf |= 32u;
                                l_has_rst = 1u;
                                l_has_cf = 1u;
                                l_def = 0u;
                            }
                        }
                        if ((o.flags & 2u) != 0u) l_bf |= 64u;
                        uint8_t op = o.op;
                        if (op == IR_NOP) continue;
                        bool is_cg_ind = (op == IR_CALL_R64 && o.r2 == 1u);
                        if (is_cg_ind) l_bf |= 128u;
                        bool is_uncond = (op == IR_JMP || op == IR_RET || op == IR_LEAVE || op == IR_UD2 || op == IR_JTABLE_JMP || is_cg_ind);
                        l_last_nn = ((i + 1u) << 1) | (is_uncond ? 1u : 0u);
                        if (is_uncond || op == IR_JCC || op == IR_JTABLE_TARGET) {
                            l_bf |= 8u;
                            l_has_cf = 1u;
                        }
                        bool is_call_like = (op == IR_CALL_SYM || (op == IR_CALL_R64 && o.r2 == 0u) || op == IR_LEA_TLS ||
                            ((op == IR_INLINE_ASM || op == IR_RAW_BYTES) && !is_pure_nop_asm(o, env)));
                        if (is_call_like) l_bf |= 1u;
                        if (op == IR_RET || op == IR_LEAVE) l_bf |= 2u;

                        RaOpEff ef = regalloc_op_effects_exact(o, env, func_ret_rdx, func_ret_xmm1);
                        uint32_t um = (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                        uint32_t dm = (uint32_t)ef.gd | ((uint32_t)ef.xd << 16);
                        uint32_t km = (op == IR_SETCC) ? 0u : dm;
                        l_touch |= (um | dm);
                        if (use_sb) {
                            l_sb_ur |= um;
                            l_sb_u  |= (um & ~l_sb_k);
                            l_sb_k  |= km;
                            if (is_call_like) l_sb_fl |= 1u;
                            if (op == IR_JMP || op == IR_JCC) l_sb_fl |= 2u;
                            if (op == IR_CALL_SYM || op == IR_CALL_R64) l_sb_fl |= 4u;
                        }
                        if (!l_has_rst) l_use_pre  |= (um & ~l_def);
                        else            l_use_post |= (um & ~l_def);
                        l_def |= km;
                        if (!l_has_cf) l_def_cf |= km;
                        if (is_uncond) { l_has_rst = 1u; l_def = 0u; }

                        if (op == IR_CALL_SYM || (op == IR_CALL_R64 && o.r2 == 0u)) {
                            uint32_t ret_m = (uint32_t)ef.crg | ((uint32_t)ef.crx << 16);
                            l_fgen_raw |= ret_m;
                            l_fkill = (CALL_KILL_MASK & ~ret_m);
                            l_fgen  = (l_fgen & ~CALL_KILL_MASK) | ret_m;
                        } else {
                            l_fgen_raw |= dm;
                            l_fgen     |= dm;
                            l_fkill    &= ~dm;
                        }
                    }

                    if (use_sb) {
                        uint32_t su = l_sb_u, sk = l_sb_k;
                        uint32_t pu = __shfl_up_sync(0xFFFFFFFFu, su, 1);
                        uint32_t pk = __shfl_up_sync(0xFFFFFFFFu, sk, 1);
                        if (sb_16) {
                            if ((lane & 1u) != 0u) { su = pu | (su & ~pk); sk = pk | sk; }
                            uint32_t st = l_touch | __shfl_xor_sync(0xFFFFFFFFu, l_touch, 1);
                            uint32_t sur = l_sb_ur | __shfl_xor_sync(0xFFFFFFFFu, l_sb_ur, 1);
                            uint32_t sfl = l_sb_fl | __shfl_xor_sync(0xFFFFFFFFu, l_sb_fl, 1);
                            if ((lane & 1u) == 1u) {
                                uint32_t sb = (b << 4) | (lane >> 1);
                                gws.sb_touch[sb]    = st;
                                gws.sb_use[sb]      = sur;
                                gws.sb_bwd_use[sb]  = su;
                                gws.sb_bwd_kill[sb] = sk;
                                gws.sb_flags[sb]    = (uint8_t)sfl;
                            }
                        } else {
                            if ((lane & 3u) >= 1u) { su = pu | (su & ~pk); sk = pk | sk; }
                            pu = __shfl_up_sync(0xFFFFFFFFu, su, 2);
                            pk = __shfl_up_sync(0xFFFFFFFFu, sk, 2);
                            if ((lane & 3u) >= 2u) { su = pu | (su & ~pk); sk = pk | sk; }
                            uint32_t st = l_touch, sur = l_sb_ur, sfl = l_sb_fl;
                            st  |= __shfl_xor_sync(0xFFFFFFFFu, st,  1);
                            st  |= __shfl_xor_sync(0xFFFFFFFFu, st,  2);
                            sur |= __shfl_xor_sync(0xFFFFFFFFu, sur, 1);
                            sur |= __shfl_xor_sync(0xFFFFFFFFu, sur, 2);
                            sfl |= __shfl_xor_sync(0xFFFFFFFFu, sfl, 1);
                            sfl |= __shfl_xor_sync(0xFFFFFFFFu, sfl, 2);
                            if ((lane & 3u) == 3u) {
                                uint32_t sb = (b << 3) | (lane >> 2);
                                gws.sb_touch[sb]    = st;
                                gws.sb_use[sb]      = sur;
                                gws.sb_bwd_use[sb]  = su;
                                gws.sb_bwd_kill[sb] = sk;
                                gws.sb_flags[sb]    = (uint8_t)sfl;
                            }
                        }
                    }

                    // 5-step warp prefix scan for exact intra-BB `in_def`, `fall_kill`, `bwd_kill`, & straight `fwd_gen/kill`
                    uint32_t p_def = l_def, p_rst = l_has_rst;
                    uint32_t p_bk  = l_def_cf, p_cf = l_has_cf;
                    uint32_t p_fg  = l_fgen, p_fk = l_fkill;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t prev_d  = __shfl_up_sync(0xFFFFFFFFu, p_def, off);
                        uint32_t prev_r  = __shfl_up_sync(0xFFFFFFFFu, p_rst, off);
                        uint32_t prev_bk = __shfl_up_sync(0xFFFFFFFFu, p_bk,  off);
                        uint32_t prev_cf = __shfl_up_sync(0xFFFFFFFFu, p_cf,  off);
                        uint32_t prev_fg = __shfl_up_sync(0xFFFFFFFFu, p_fg,  off);
                        uint32_t prev_fk = __shfl_up_sync(0xFFFFFFFFu, p_fk,  off);
                        if (lane >= (uint32_t)off) {
                            p_def = p_rst ? p_def : (prev_d | p_def);
                            p_rst = prev_r | p_rst;
                            p_bk  = prev_cf ? prev_bk : (prev_bk | p_bk);
                            p_cf  = prev_cf | p_cf;
                            p_fg  = p_fg | (prev_fg & ~p_fk);
                            p_fk  = p_fk | prev_fk;
                        }
                    }
                    uint32_t in_def = __shfl_up_sync(0xFFFFFFFFu, p_def, 1);
                    if (lane == 0u) in_def = 0u;
                    uint32_t bwd_use = (l_use_pre & ~in_def) | l_use_post;
                    uint32_t bf_all = l_bf, touch = l_touch, fgen_raw = l_fgen_raw, max_nn = l_last_nn;
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        bf_all   |= __shfl_xor_sync(0xFFFFFFFFu, bf_all, off);
                        touch    |= __shfl_xor_sync(0xFFFFFFFFu, touch, off);
                        bwd_use  |= __shfl_xor_sync(0xFFFFFFFFu, bwd_use, off);
                        fgen_raw |= __shfl_xor_sync(0xFFFFFFFFu, fgen_raw, off);
                        uint32_t o_nn = __shfl_xor_sync(0xFFFFFFFFu, max_nn, off);
                        if (o_nn > max_nn) max_nn = o_nn;
                    }
                    uint32_t end_def   = __shfl_sync(0xFFFFFFFFu, p_def, 31);
                    uint32_t end_bk    = __shfl_sync(0xFFFFFFFFu, p_bk,  31);
                    uint32_t end_fgen  = __shfl_sync(0xFFFFFFFFu, p_fg,  31);
                    uint32_t end_fkill = __shfl_sync(0xFFFFFFFFu, p_fk,  31);

                    if (lane == 0u) {
                        uint8_t bf = (uint8_t)(bf_all & (15u | 64u | 128u));
                        if ((max_nn & 1u) != 0u && (bf & 4u) == 0u) bf |= 16u;
                        bool straight_fwd = ((bf_all & (4u | 8u)) == 0u);
                        ws.bkt_touch[b]       = touch;
                        ws.bkt_bwd_use[b]     = bwd_use;
                        gws.bkt_bwd_kill[b]   = ((bf_all & 32u) != 0u) ? 0u : end_bk;
                        gws.bkt_fall_kill[b]  = ((max_nn & 1u) != 0u) ? 0u : end_def;
                        gws.bkt_fwd_gen[b]    = straight_fwd ? end_fgen : fgen_raw;
                        gws.bkt_fwd_kill[b]   = straight_fwd ? end_fkill : 0u;
                        gws.bkt_flags[b]      = bf;
                        ws.bkt_live_bwd[b]    = bwd_use;
                        ws.bkt_live_out[b]    = 0u;
                        ws.bkt_def_fwd[b]     = 0u;
                        gws.bkt_in_min_src[b] = 0xFFFFFFFFu;
                        gws.bkt_in_max_src[b] = 0u;
                    }
                }
            } else {
                for (uint32_t b = lane; b < num_bkts; b += 32u) {
                    uint32_t bs = b << bshift;
                    uint32_t be = bs + (1u << bshift);
                    if (be > n) be = n;
                    uint32_t touch = 0u, bwd_use = 0u, bwd_kill = 0u, bb_def = 0u;
                    uint32_t fwd_gen = 0u, fwd_kill = 0u;
                    uint8_t  bf = 0u; // bit0=call, bit1=ret/leave, bit2=has_tgt, bit3=has_cf, bit4=no_fall, bit5=internal_tgt, bit6=cg_tgt, bit7=cg_jmp
                    bool before_first_cf = true;
                    bool last_no_fall = false;
                    for (uint32_t i = bs; i < be; i++) {
                        const IrOp& o = ops[i];
                        if ((o.flags & 1u) != 0u) {
                            bf |= 4u;
                            if (i > bs) { bf |= 32u; before_first_cf = false; bb_def = 0u; fwd_kill = 0u; }
                        }
                        if ((o.flags & 2u) != 0u) bf |= 64u;
                        uint8_t op = o.op;
                        if (op == IR_NOP) continue;
                        bool is_cg_ind = (op == IR_CALL_R64 && o.r2 == 1u);
                        if (is_cg_ind) bf |= 128u;
                        bool is_uncond = (op == IR_JMP || op == IR_RET || op == IR_LEAVE || op == IR_UD2 || op == IR_JTABLE_JMP || is_cg_ind);
                        last_no_fall = is_uncond;
                        if (is_uncond || op == IR_JCC || op == IR_JTABLE_TARGET) {
                            bf |= 8u;
                            before_first_cf = false;
                        }
                        if (op == IR_CALL_SYM || (op == IR_CALL_R64 && o.r2 == 0u) || op == IR_LEA_TLS ||
                            ((op == IR_INLINE_ASM || op == IR_RAW_BYTES) && !is_pure_nop_asm(o, env))) bf |= 1u;
                        if (op == IR_RET || op == IR_LEAVE) bf |= 2u;

                        RaOpEff ef = regalloc_op_effects_exact(o, env, func_ret_rdx, func_ret_xmm1);
                        uint32_t um = (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                        uint32_t dm = (uint32_t)ef.gd | ((uint32_t)ef.xd << 16);
                        uint32_t km = (op == IR_SETCC) ? 0u : dm;
                        touch   |= (um | dm);
                        bwd_use |= (um & ~bb_def);
                        bb_def  |= km;
                        if (before_first_cf) bwd_kill |= km;
                        if (is_uncond) bb_def = 0u;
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
                    if ((bf & 32u) != 0u) bwd_kill = 0u;
                    if (last_no_fall && (bf & 4u) == 0u) bf |= 16u;
                    ws.bkt_touch[b]       = touch;
                    ws.bkt_bwd_use[b]     = bwd_use;
                    gws.bkt_bwd_kill[b]   = bwd_kill;
                    gws.bkt_fall_kill[b]  = last_no_fall ? 0u : bb_def;
                    gws.bkt_fwd_gen[b]    = fwd_gen;
                    gws.bkt_fwd_kill[b]   = fwd_kill;
                    gws.bkt_flags[b]      = (uint8_t)(bf & (31u | 64u | 128u));
                    ws.bkt_live_bwd[b]    = bwd_use;
                    ws.bkt_live_out[b]    = 0u;
                    ws.bkt_def_fwd[b]     = 0u;
                    gws.bkt_in_min_src[b] = 0xFFFFFFFFu;
                    gws.bkt_in_max_src[b] = 0u;
                }
            }
            __syncwarp();

            // Step 2C-O2a2: Detect prologue region, banned GP mask (RCX UNBANNED -> 13 GP regs!),
            if (d_sub_tr && lane == 0) st_2ca2 = clock64();
            //               populate bkt_in_min/max_src, and run 32-lane parallel SMEM fixed-point!
            uint32_t prologue_end = 0u;
            int32_t  prologue_sub_idx = -1;
            uint16_t banned_gp = (uint16_t)((1u << RAX) | (1u << RSP) | (1u << RBP));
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
            }
            prologue_end     = __shfl_sync(0xFFFFFFFFu, prologue_end, 0);
            prologue_sub_idx = __shfl_sync(0xFFFFFFFFu, prologue_sub_idx, 0);
            banned_gp        = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)banned_gp, 0);
            func_entry_gp    = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)func_entry_gp, 0);
            func_entry_xmm   = (uint16_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)func_entry_xmm, 0);
            __syncwarp();

            uint32_t n_jmps_df = ws.n_jmps;
            if (n_jmps_df > RA_JMP_MAX) n_jmps_df = RA_JMP_MAX;
            bool jmp_ovf_df = (ws.jmp_ovf != 0u);
            if (jmp_ovf_df) {
                for (uint32_t b = lane; b < num_bkts; b += 32u) {
                    ws.bkt_live_bwd[b] = 0xFFFFFFFFu;
                    ws.bkt_def_fwd[b]  = 0xFFFFFFFFu;
                }
            } else {
                // Build O(1) per-bucket incoming jump source bounds in 32-lane parallel
                for (uint32_t ji = lane; ji < n_jmps_df; ji += 32u) {
                    uint32_t tb = gws.jmp_tgt[ji] >> bshift;
                    uint32_t js = gws.jmp_src[ji];
                    atomicMin(&gws.bkt_in_min_src[tb], js);
                    atomicMax(&gws.bkt_in_max_src[tb], js);
                }
                __syncwarp();

                const uint32_t b_chunk = (num_bkts + 31u) >> 5;
                const uint32_t bs_l = lane * b_chunk;
                const uint32_t be_l = (bs_l + b_chunk < num_bkts) ? (bs_l + b_chunk) : num_bkts;

                // 32-lane parallel SMEM bucket-level backward liveness fixed-point
                bool bwd_conv = false;
                for (int it = 0; it < 16; it++) {
                    for (uint32_t ji = lane; ji < n_jmps_df; ji += 32u) {
                        uint32_t sb  = gws.jmp_src[ji] >> bshift;
                        uint32_t tb  = gws.jmp_tgt[ji] >> bshift;
                        uint32_t add = ws.bkt_live_bwd[tb];
                        if ((ws.bkt_live_out[sb] & add) != add) atomicOr(&ws.bkt_live_out[sb], add);
                    }
                    if (has_cg_jmp) {
                        uint32_t cg_live_l = 0u;
                        for (uint32_t b = lane; b < num_bkts; b += 32u) {
                            if ((gws.bkt_flags[b] & 64u) != 0u) cg_live_l |= ws.bkt_live_bwd[b];
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            cg_live_l |= __shfl_xor_sync(0xFFFFFFFFu, cg_live_l, off);
                        }
                        if (cg_live_l != 0u) {
                            for (uint32_t b = lane; b < num_bkts; b += 32u) {
                                if ((gws.bkt_flags[b] & 128u) != 0u && (ws.bkt_live_out[b] & cg_live_l) != cg_live_l) {
                                    atomicOr(&ws.bkt_live_out[b], cg_live_l);
                                }
                            }
                        }
                    }
                    __syncwarp();

                    uint32_t U = 0u, K = 0u;
                    if (bs_l < be_l) {
                        for (int32_t b = (int32_t)be_l - 1; b >= (int32_t)bs_l; b--) {
                            if ((gws.bkt_flags[b] & 16u) != 0u) {
                                U = 0u; K = 0xFFFFFFFFu;
                            } else {
                                uint32_t fk = gws.bkt_fall_kill[b];
                                U &= ~fk;
                                K |= fk;
                            }
                            U |= ws.bkt_live_out[b];
                            uint32_t bk = gws.bkt_bwd_kill[b];
                            U = ws.bkt_bwd_use[b] | (U & ~bk);
                            K |= bk;
                        }
                    }
                    uint32_t cU = U, cK = K;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t nU = __shfl_down_sync(0xFFFFFFFFu, cU, off);
                        uint32_t nK = __shfl_down_sync(0xFFFFFFFFu, cK, off);
                        if (lane + (uint32_t)off < 32u) {
                            cU = cU | (nU & ~cK);
                            cK = cK | nK;
                        }
                    }
                    uint32_t next_in = __shfl_down_sync(0xFFFFFFFFu, cU, 1);
                    uint32_t cur = (lane < 31u) ? next_in : 0u;
                    uint32_t my_chg = 0u;
                    if (bs_l < be_l) {
                        for (int32_t b = (int32_t)be_l - 1; b >= (int32_t)bs_l; b--) {
                            uint32_t fall = ((gws.bkt_flags[b] & 16u) == 0u) ? (cur & ~gws.bkt_fall_kill[b]) : 0u;
                            uint32_t out  = ws.bkt_live_out[b] | fall;
                            uint32_t in   = ws.bkt_bwd_use[b] | (out & ~gws.bkt_bwd_kill[b]);
                            uint32_t prev = ws.bkt_live_bwd[b];
                            uint32_t nxt  = prev | in;
                            if (nxt != prev) { ws.bkt_live_bwd[b] = nxt; my_chg = 1u; }
                            cur = nxt;
                        }
                    }
                    if ((n_jmps_df == 0u && !has_cg_jmp) || __any_sync(0xFFFFFFFFu, my_chg) == 0) { bwd_conv = true; break; }
                    __syncwarp();
                }
                __syncwarp();
                if (!bwd_conv) {
                    for (uint32_t b = lane; b < num_bkts; b += 32u) ws.bkt_live_bwd[b] = 0xFFFFFFFFu;
                }

                // 32-lane parallel SMEM bucket-level forward may-be-defined fixed-point
                if (lane == 0u) {
                    ws.bkt_def_fwd[0] = (uint32_t)func_entry_gp | ((uint32_t)func_entry_xmm << 16);
                }
                __syncwarp();
                bool fwd_conv = false;
                for (int it = 0; it < 16; it++) {
                    uint32_t G = 0u, K = 0u;
                    for (uint32_t b = bs_l; b < be_l; b++) {
                        G |= ws.bkt_def_fwd[b];
                        uint32_t fk = gws.bkt_fwd_kill[b];
                        G = gws.bkt_fwd_gen[b] | (G & ~fk);
                        K |= fk;
                        if ((gws.bkt_flags[b] & 16u) != 0u) { G = 0u; K = 0xFFFFFFFFu; }
                    }
                    uint32_t cG = G, cK = K;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        uint32_t pG = __shfl_up_sync(0xFFFFFFFFu, cG, off);
                        uint32_t pK = __shfl_up_sync(0xFFFFFFFFu, cK, off);
                        if (lane >= (uint32_t)off) {
                            cG = cG | (pG & ~cK);
                            cK = cK | pK;
                        }
                    }
                    uint32_t prev_out = __shfl_up_sync(0xFFFFFFFFu, cG, 1);
                    uint32_t cur = (lane > 0u) ? prev_out : 0u;
                    uint32_t my_chg = 0u;
                    for (uint32_t b = bs_l; b < be_l; b++) {
                        uint32_t in  = cur | ws.bkt_def_fwd[b];
                        uint32_t out = gws.bkt_fwd_gen[b] | (in & ~gws.bkt_fwd_kill[b]);
                        uint32_t nxt = in | out;
                        if (nxt != ws.bkt_def_fwd[b]) { ws.bkt_def_fwd[b] = nxt; my_chg = 1u; }
                        cur = ((gws.bkt_flags[b] & 16u) == 0u) ? out : 0u;
                    }
                    __syncwarp();
                    for (uint32_t ji = lane; ji < n_jmps_df; ji += 32u) {
                        uint32_t sb  = gws.jmp_src[ji] >> bshift;
                        uint32_t tb  = gws.jmp_tgt[ji] >> bshift;
                        uint32_t add = ws.bkt_def_fwd[sb];
                        if ((ws.bkt_def_fwd[tb] & add) != add) {
                            atomicOr(&ws.bkt_def_fwd[tb], add);
                            my_chg = 1u;
                        }
                    }
                    if (has_cg_jmp) {
                        __syncwarp();
                        uint32_t cg_def_l = 0u;
                        for (uint32_t b = lane; b < num_bkts; b += 32u) {
                            if ((gws.bkt_flags[b] & 128u) != 0u) cg_def_l |= ws.bkt_def_fwd[b];
                        }
                        #pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            cg_def_l |= __shfl_xor_sync(0xFFFFFFFFu, cg_def_l, off);
                        }
                        if (cg_def_l != 0u) {
                            for (uint32_t b = lane; b < num_bkts; b += 32u) {
                                if ((gws.bkt_flags[b] & 64u) != 0u && (ws.bkt_def_fwd[b] & cg_def_l) != cg_def_l) {
                                    ws.bkt_def_fwd[b] |= cg_def_l;
                                    my_chg = 1u;
                                }
                            }
                        }
                    }
                    if ((n_jmps_df == 0u && !has_cg_jmp) || __any_sync(0xFFFFFFFFu, my_chg) == 0) { fwd_conv = true; break; }
                    __syncwarp();
                }
                __syncwarp();
                if (!fwd_conv) {
                    for (uint32_t b = lane; b < num_bkts; b += 32u) ws.bkt_def_fwd[b] = 0xFFFFFFFFu;
                }
            }
            __syncwarp();

            // Step 2C-O2b: Collect up to RA_CAND_MAX (512) valid GP/XMM/narrow/reused-scope candidates
            if (d_sub_tr && lane == 0) { st_2cb = clock64(); tr_n_jmps = n_jmps_df; tr_n_back = ws.n_back; }
            // Also eliminate dead stores to clean unescaped write-only [RBP-d] slots (zero loads anywhere in function!)
            uint32_t ncand = 0u;
            uint32_t n_gp_cands = 0u, n_fp_cands = 0u, n_split_req = 0u;
            uint32_t has_dead_wo = 0u;
            const bool allow_sse = ((env.compile_flags & CF_NO_SSE) == 0u);
            if (lane == 0u) {
                static constexpr uint16_t RA_ACC_ALL_ST =
                    RA_ACC_MR64 | RA_ACC_MR32 | RA_ACC_MR16 | RA_ACC_MR8;
                uint32_t min_sc = 0xFFFFFFFFu;
                uint32_t min_i  = 0u;
                for (uint32_t ui = 0u; ui < n_used; ui++) {
                    uint32_t s = gws.used_slots[ui];
                    uint16_t am = (uint16_t)gws.ht_mask[s];
                    if ((am & RA_ACC_BAD) == 0u && am != 0u && (am & ~RA_ACC_ALL_ST) == 0u &&
                        ws.lea_ovf == 0u && ws.ht_ovf == 0u && gws.ht_first_pc[s] >= prologue_end) {
                        gws.ht_prom_idx[s] = 0xFFFEu;
                        has_dead_wo = 1u;
                        continue;
                    }
                    uint32_t sc = gws.ht_score[s];
                    if (sc > u_cap) sc = u_cap;
                    if ((am & RA_ACC_BAD) != 0u || sc < 2u) continue;
                    uint32_t fpc = gws.ht_first_pc[s];
                    uint32_t lpc = gws.ht_last_pc[s];
                    if (fpc > lpc || lpc >= n) continue;

                    uint8_t kind = ra_classify_clean_mask(am, allow_sse, true);
                    if (kind == 0u) {
                        // Mixed-width reused-scope local (e.g. switch case arms / block scopes): admit as must-split (17)!
                        if (!jmp_ovf_df && gws.ht_def_cnt[s] >= 2u && gws.ht_def_cnt[s] <= 1024u) {
                            kind = 17u;
                            n_split_req++;
                        } else {
                            continue;
                        }
                    } else if (kind == 5u || kind == 6u || kind == 13u || kind == 15u) {
                        n_fp_cands++;
                    } else {
                        n_gp_cands++;
                    }

                    uint32_t dst_c = ncand;
                    if (ncand < RA_CAND_MAX) {
                        if (sc < min_sc) { min_sc = sc; min_i = ncand; }
                        ncand++;
                    } else {
                        if (sc <= min_sc) continue;
                        dst_c = min_i;
                    }
                    gws.cand_score[dst_c]        = sc;
                    gws.cand_lo[dst_c]           = fpc;
                    gws.cand_hi[dst_c]           = lpc;
                    gws.cand_first[dst_c]        = fpc;
                    gws.cand_disp[dst_c]         = gws.ht_disp[s];
                    gws.cand_slot[dst_c]         = (uint16_t)s;
                    gws.cand_kind[dst_c]         = kind;
                    gws.cand_reg[dst_c]          = 255u;
                    gws.cand_self_reg[dst_c]     = 255u;
                    gws.cand_has_call[dst_c]     = 0u;
                    gws.cand_is_const[dst_c]     = 0u;
                    gws.cand_single_entry[dst_c] = 0u;
                    gws.cand_next_slot[dst_c]    = -1;
                    if (ncand == RA_CAND_MAX && dst_c == min_i) {
                        min_sc = 0xFFFFFFFFu;
                        for (uint32_t c = 0u; c < RA_CAND_MAX; c++) {
                            if (gws.cand_score[c] < min_sc) { min_sc = gws.cand_score[c]; min_i = c; }
                        }
                    }
                }
                ws.n_cand_extra = 0u;
            }
            ncand       = __shfl_sync(0xFFFFFFFFu, ncand, 0);
            n_gp_cands  = __shfl_sync(0xFFFFFFFFu, n_gp_cands, 0);
            n_fp_cands  = __shfl_sync(0xFFFFFFFFu, n_fp_cands, 0);
            n_split_req = __shfl_sync(0xFFFFFFFFu, n_split_req, 0);
            has_dead_wo = __shfl_sync(0xFFFFFFFFu, has_dead_wo, 0);
            __syncwarp();

            if (has_dead_wo != 0u) {
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    uint8_t op = o.op;
                    if ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8) &&
                        o.r1 == RBP && (o.flags & 0x30u) == 0u) {
                        int32_t d = (int32_t)(int64_t)o.imm;
                        if (d < 0) {
                            int sl = ght_find(d);
                            if (sl >= 0 && gws.ht_prom_idx[sl] == 0xFFFEu) {
                                ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0, 0};
                            }
                        }
                    }
                }
                __syncwarp();
            }

            if (ncand > 0u) {
                uint32_t n_back = ws.n_back;
                if (n_back > RA_BACK_MAX) n_back = RA_BACK_MAX;
                bool back_ovf = (ws.back_ovf != 0u);
                uint32_t ovf_lo = ws.ovf_back_lo;
                uint32_t ovf_hi = ws.ovf_back_hi;
                uint32_t n_jmps = n_jmps_df;
                bool jmp_ovf = jmp_ovf_df;
                const bool use_fast = ((ra_flags & RA_FL_FAST) != 0u);
                const bool use_sjmp = use_fast && !jmp_ovf && (n_jmps > 0u);
                const bool use_tgt_bits = use_fast && (bshift >= 3u);

                auto has_bit_in_range = [](const uint32_t* bits, uint32_t a, uint32_t b) -> bool {
                    if (a > b) return false;
                    uint32_t w0 = a >> 5;
                    uint32_t w1 = b >> 5;
                    uint32_t m0 = 0xFFFFFFFFu << (a & 31u);
                    uint32_t m1 = 0xFFFFFFFFu >> (31u - (b & 31u));
                    if (w0 == w1) return (bits[w0] & m0 & m1) != 0u;
                    if ((bits[w0] & m0) != 0u) return true;
                    for (uint32_t w = w0 + 1u; w < w1; w++) {
                        if (bits[w] != 0u) return true;
                    }
                    return (bits[w1] & m1) != 0u;
                };

                if (use_fast) {
                    if (use_tgt_bits) {
                        uint32_t nw = (n + 31u) >> 5;
                        for (uint32_t w = 0u; w < nw; w++) {
                            uint32_t idx = (w << 5) + lane;
                            bool is_t1 = false, is_t2 = false, is_dp = false;
                            if (idx < n) {
                                const IrOp o = ops[idx];
                                is_t1 = ((o.flags & 1u) != 0u);
                                if (has_cg_jmp) {
                                    is_t2 = ((o.flags & 2u) != 0u);
                                    is_dp = is_t2 || (o.op == IR_CALL_R64 && o.r2 == 1u);
                                }
                            }
                            uint32_t b1 = __ballot_sync(0xFFFFFFFFu, is_t1);
                            uint32_t b2 = has_cg_jmp ? __ballot_sync(0xFFFFFFFFu, is_t2) : 0u;
                            uint32_t bd = has_cg_jmp ? __ballot_sync(0xFFFFFFFFu, is_dp) : 0u;
                            if (lane == 0u) {
                                gws.tgt_bits[w] = b1;
                                if (has_cg_jmp) {
                                    gws.cg_tgt_bits[w] = b2;
                                    gws.disp_bits[w]   = bd;
                                }
                            }
                        }
                    }
                    if (use_sjmp) {
                        for (uint32_t b = lane; b <= num_bkts; b += 32u) gws.bkt_jmp_cnt[b] = 0u;
                        __syncwarp();
                        for (uint32_t ji = lane; ji < n_jmps; ji += 32u) {
                            uint32_t tb = gws.jmp_tgt[ji] >> bshift;
                            atomicAdd(&gws.bkt_jmp_cnt[tb], 1u);
                        }
                        __syncwarp();
                        if (lane == 0u) {
                            uint32_t acc = 0u;
                            for (uint32_t b = 0u; b < num_bkts; b++) {
                                gws.bkt_jmp_off[b] = (uint16_t)acc;
                                uint32_t cnt = gws.bkt_jmp_cnt[b];
                                gws.bkt_jmp_cnt[b] = acc;
                                acc += cnt;
                            }
                            gws.bkt_jmp_off[num_bkts] = (uint16_t)acc;
                        }
                        __syncwarp();
                        for (uint32_t ji = lane; ji < n_jmps; ji += 32u) {
                            uint32_t jt = gws.jmp_tgt[ji];
                            uint32_t js = gws.jmp_src[ji];
                            uint32_t pos = atomicAdd(&gws.bkt_jmp_cnt[jt >> bshift], 1u);
                            gws.sjmp[pos] = (jt << 16) | js;
                        }
                    }
                    if (lane == 0u) {
                        uint16_t cp = 0u, dp = 0u;
                        uint8_t dmask = has_cg_jmp ? (uint8_t)(64u | 128u) : (uint8_t)4u;
                        for (uint32_t b = 0u; b < num_bkts; b++) {
                            gws.bkt_call_pfx[b] = cp;
                            gws.bkt_disp_pfx[b] = dp;
                            uint8_t bf = gws.bkt_flags[b];
                            if ((bf & 1u) != 0u) cp++;
                            if ((bf & dmask) != 0u) dp++;
                        }
                        gws.bkt_call_pfx[num_bkts] = cp;
                        gws.bkt_disp_pfx[num_bkts] = dp;
                    }
                    __syncwarp();
                }

                // O(1)-pruned Single-Entry Region checker: returns true iff NO jump from outside [lo, hi] enters (lo, hi]
                auto is_single_entry_region = [&](uint32_t lo, uint32_t hi) -> bool {
                    if (lo >= hi) return true;
                    uint32_t tb0 = (lo + 1u) >> bshift;
                    uint32_t tb1 = hi >> bshift;
                    if (has_cg_jmp && (lo > cg_jmp_min || hi < cg_jmp_max)) {
                        if (use_tgt_bits) {
                            if (has_bit_in_range(gws.cg_tgt_bits, lo + 1u, hi)) return false;
                        } else {
                            for (uint32_t tb = tb0; tb <= tb1; tb++) {
                                if ((gws.bkt_flags[tb] & 64u) == 0u) continue;
                                if (tb > tb0 && tb < tb1) return false;
                                uint32_t s = (tb == tb0) ? (lo + 1u) : (tb << bshift);
                                uint32_t e = (tb == tb1) ? hi : (((tb + 1u) << bshift) - 1u);
                                for (uint32_t k = s; k <= e; k++) {
                                    if ((ops[k].flags & 2u) != 0u) return false;
                                }
                            }
                        }
                    }
                    bool need_b0 = false, need_b1 = false;
                    for (uint32_t tb = tb0; tb <= tb1; tb++) {
                        if ((gws.bkt_flags[tb] & 4u) == 0u) continue;
                        if (jmp_ovf) {
                            uint32_t s = (tb == tb0) ? (lo + 1u) : (tb << bshift);
                            uint32_t e = (tb == tb1) ? hi : (((tb + 1u) << bshift) - 1u);
                            if (use_tgt_bits) {
                                if (has_bit_in_range(gws.tgt_bits, s, e)) return false;
                            } else {
                                for (uint32_t k = s; k <= e; k++) {
                                    if ((ops[k].flags & 1u) != 0u) return false;
                                }
                            }
                            continue;
                        }
                        uint32_t mn = gws.bkt_in_min_src[tb];
                        uint32_t mx = gws.bkt_in_max_src[tb];
                        if (mn == 0xFFFFFFFFu) {
                            // Flag set without jump edge -> conservative
                            if (tb > tb0 && tb < tb1) return false;
                            if (tb == tb0) need_b0 = true;
                            if (tb == tb1) need_b1 = true;
                            continue;
                        }
                        if (mn >= lo && mx <= hi) continue;
                        if (tb > tb0 && tb < tb1) return false;
                        if (tb == tb0) need_b0 = true;
                        if (tb == tb1) need_b1 = true;
                    }
                    if (!need_b0 && !need_b1) return true;
                    bool edge_tgt = false;
                    if (need_b0) {
                        uint32_t e0 = ((tb0 + 1u) << bshift) - 1u;
                        if (e0 > hi) e0 = hi;
                        if (use_tgt_bits) {
                            edge_tgt = has_bit_in_range(gws.tgt_bits, lo + 1u, e0);
                        } else {
                            for (uint32_t k = lo + 1u; k <= e0; k++) {
                                if ((ops[k].flags & 1u) != 0u) { edge_tgt = true; break; }
                            }
                        }
                    }
                    if (!edge_tgt && need_b1 && tb1 > tb0) {
                        uint32_t s1 = tb1 << bshift;
                        if (use_tgt_bits) {
                            edge_tgt = has_bit_in_range(gws.tgt_bits, s1, hi);
                        } else {
                            for (uint32_t k = s1; k <= hi; k++) {
                                if ((ops[k].flags & 1u) != 0u) { edge_tgt = true; break; }
                            }
                        }
                    }
                    if (!edge_tgt) return true;
                    if (jmp_ovf) return false;
                    if (use_sjmp) {
                        if (need_b0) {
                            uint32_t j0 = gws.bkt_jmp_off[tb0];
                            uint32_t j1 = gws.bkt_jmp_off[tb0 + 1u];
                            for (uint32_t ji = j0; ji < j1; ji++) {
                                uint32_t pk = gws.sjmp[ji];
                                uint32_t jt = pk >> 16;
                                if (jt > lo && jt <= hi) {
                                    uint32_t js = pk & 0xFFFFu;
                                    if (js < lo || js > hi) return false;
                                }
                            }
                        }
                        if (need_b1 && tb1 > tb0) {
                            uint32_t j0 = gws.bkt_jmp_off[tb1];
                            uint32_t j1 = gws.bkt_jmp_off[tb1 + 1u];
                            for (uint32_t ji = j0; ji < j1; ji++) {
                                uint32_t pk = gws.sjmp[ji];
                                uint32_t jt = pk >> 16;
                                if (jt > lo && jt <= hi) {
                                    uint32_t js = pk & 0xFFFFu;
                                    if (js < lo || js > hi) return false;
                                }
                            }
                        }
                        return true;
                    }
                    for (uint32_t ji = 0u; ji < n_jmps; ji++) {
                        uint32_t jt = gws.jmp_tgt[ji];
                        if (jt > lo && jt <= hi) {
                            uint32_t js = gws.jmp_src[ji];
                            if (js < lo || js > hi) return false;
                        }
                    }
                    return true;
                };

                auto is_full_store_for = [](const IrOp& o, int32_t cd, uint8_t ck) -> bool {
                    if ((o.flags & 0x30u) != 0u || o.r1 != RBP || (int32_t)(int64_t)o.imm != cd) return false;
                    return ra_store_matches_kind(o.op, ck);
                };

                // Exact Inner-Loop Single-Entry Closure: extends ONLY `hi` (up to `max_hi`) to include
                // inner loop back-edges targeting `(lo, hi]`, WITHOUT expanding `lo` into outer call-containing loops!
                auto close_single_entry_hi = [&](uint32_t lo, uint32_t& hi, uint32_t max_hi) -> bool {
                    if (is_single_entry_region(lo, hi)) return true;
                    if (jmp_ovf) return false;
                    uint32_t h = hi;
                    for (int iter = 0; iter < 8; iter++) {
                        uint32_t tb0 = (lo + 1u) >> bshift;
                        uint32_t tb1 = h >> bshift;
                        bool any_ext = false;
                        for (uint32_t tb = tb0; tb <= tb1; tb++) {
                            if ((gws.bkt_flags[tb] & 4u) == 0u) continue;
                            uint32_t mn = gws.bkt_in_min_src[tb];
                            uint32_t mx = gws.bkt_in_max_src[tb];
                            if (mn == 0xFFFFFFFFu) { any_ext = true; break; }
                            if (mn < lo || mx > h) { any_ext = true; break; }
                        }
                        if (!any_ext) { hi = h; return true; }
                        uint32_t nh = h;
                        if (has_cg_jmp && (lo > cg_jmp_min || h < cg_jmp_max)) {
                            bool hit_cg_tgt = false;
                            if (use_tgt_bits) {
                                hit_cg_tgt = has_bit_in_range(gws.cg_tgt_bits, lo + 1u, h);
                            } else {
                                for (uint32_t tb = tb0; tb <= tb1; tb++) {
                                    if ((gws.bkt_flags[tb] & 64u) == 0u) continue;
                                    if (tb > tb0 && tb < tb1) { hit_cg_tgt = true; break; }
                                    uint32_t s = (tb == tb0) ? (lo + 1u) : (tb << bshift);
                                    uint32_t e = (tb == tb1) ? h : (((tb + 1u) << bshift) - 1u);
                                    for (uint32_t k = s; k <= e; k++) {
                                        if ((ops[k].flags & 2u) != 0u) { hit_cg_tgt = true; break; }
                                    }
                                    if (hit_cg_tgt) break;
                                }
                            }
                            if (hit_cg_tgt) {
                                if (lo > cg_jmp_min || cg_jmp_max > max_hi) return false;
                                if (cg_jmp_max > nh) nh = cg_jmp_max;
                            }
                        }
                        if (use_sjmp) {
                            for (uint32_t tb = tb0; tb <= tb1; tb++) {
                                if ((gws.bkt_flags[tb] & 4u) == 0u) continue;
                                uint32_t mn = gws.bkt_in_min_src[tb];
                                if (mn == 0xFFFFFFFFu) continue;
                                uint32_t mx = gws.bkt_in_max_src[tb];
                                if (mn >= lo && mx <= h) continue;
                                // O(1) Interior-Bucket Theorem: every jump targeting tb0 < tb < tb1 has jt in (lo, h]!
                                if (tb > tb0 && tb < tb1) {
                                    if (mn < lo || mx > max_hi) return false;
                                    if (mx > nh) nh = mx;
                                    continue;
                                }
                                uint32_t j0 = gws.bkt_jmp_off[tb];
                                uint32_t j1 = gws.bkt_jmp_off[tb + 1u];
                                for (uint32_t ji = j0; ji < j1; ji++) {
                                    uint32_t pk = gws.sjmp[ji];
                                    uint32_t jt = pk >> 16;
                                    if (jt > lo && jt <= h) {
                                        uint32_t js = pk & 0xFFFFu;
                                        if (js < lo || js > max_hi) return false;
                                        if (js > nh) nh = js;
                                    }
                                }
                            }
                        } else {
                            for (uint32_t ji = 0u; ji < n_jmps; ji++) {
                                uint32_t jt = gws.jmp_tgt[ji];
                                if (jt > lo && jt <= h) {
                                    uint32_t js = gws.jmp_src[ji];
                                    if (js < lo || js > max_hi) return false;
                                    if (js > nh) nh = js;
                                }
                            }
                        }
                        if (nh == h) {
                            // Verify no untargeted label flag exists inside (lo, h]
                            if (is_single_entry_region(lo, h)) { hi = h; return true; }
                            return false;
                        }
                        h = nh;
                    }
                    if (is_single_entry_region(lo, h)) { hi = h; return true; }
                    return false;
                };

                // Step 2C-O2b2 (32-lane parallel, unlimited streaming partition verification + top-24 extraction!):
                if (d_sub_tr && lane == 0) { st_2cb2 = clock64(); tr_ncand_init = ncand; }
                // Zero-Copy Dead-Gap Sub-Range Live-Interval Splitting (including 8/16-bit, mix3264, FP, mega-switches & reused scopes!)
                if (!jmp_ovf && (has_call_or_asm || has_cg_jmp || n_gp_cands > 13u || n_fp_cands > 14u || n_split_req > 0u)) {
                    const uint32_t ncand_init = ncand;

                    // Fast path: 1 coalesced 32-lane pass builds CSR cand_acc[] for ALL splittable candidates!
                    bool use_acc_csr = false;
                    if (use_fast) {
                        for (uint32_t s = lane; s < ht_cap; s += 32u) gws.ht_split_cand[s] = 0xFFFFu;
                        for (uint32_t c = lane; c <= ncand_init; c += 32u) gws.cand_acc_cnt[c] = 0u;
                        __syncwarp();

                        uint32_t any_elig = 0u;
                        for (uint32_t c = lane; c < ncand_init; c += 32u) {
                            uint8_t ck = gws.cand_kind[c];
                            uint16_t sl = gws.cand_slot[c];
                            uint32_t dcnt = gws.ht_def_cnt[sl];
                            if (dcnt < 2u || dcnt > 1024u) continue;
                            uint32_t fpc = gws.cand_lo[c];
                            uint32_t lpc = gws.cand_hi[c];
                            if (lpc <= fpc) continue;
                            bool is_retype = (ck == 4u || ck == 17u);
                            if (!is_retype && !has_call_or_asm && !has_cg_jmp && lpc - fpc < 24u) continue;
                            uint64_t tmask = gws.ht_touch_mask[sl];
                            uint64_t dmask = gws.ht_def_mask[sl];
                            if (dmask == 0ULL) continue;
                            uint32_t pb0 = fpc >> pshift;
                            uint32_t last_db = 63u - (uint32_t)__clzll((long long)dmask);
                            if (!is_retype && last_db <= pb0 && !has_call_or_asm && !has_cg_jmp) continue;
                            uint64_t hi_m = (last_db >= 63u) ? ~0ULL : ((2ULL << last_db) - 1ULL);
                            uint64_t lo_m = (1ULL << pb0) - 1ULL;
                            uint64_t def_span_m = hi_m & ~lo_m;
                            bool has_phase_gap = ((tmask & def_span_m) != def_span_m);
                            if (!is_retype && !has_phase_gap && !has_call_or_asm && !has_cg_jmp) continue;
                            int32_t cd = gws.cand_disp[c];
                            uint16_t bit0 = 0u;
                            bool is_st0 = false;
                            if (!ra_op_rbp_acc(ops[fpc], cd, bit0, is_st0) || !is_st0) continue;
                            if (!is_retype && !ra_store_matches_kind(ops[fpc].op, ck)) continue;
                            gws.ht_split_cand[sl] = (uint16_t)c;
                            any_elig = 1u;
                        }
                        any_elig = __any_sync(0xFFFFFFFFu, any_elig);
                        __syncwarp();

                        if (any_elig != 0u) {
                            uint32_t tot_acc = 0u;
                            for (uint32_t base = 0u; base < n; base += 32u) {
                                uint32_t i = base + lane;
                                bool hit = false;
                                uint32_t packed = 0u;
                                if (i < n) {
                                    const IrOp o = ops[i];
                                    uint8_t op = o.op;
                                    if (op != IR_NOP && (o.flags & 0x30u) == 0u) {
                                        uint8_t code = 255u;
                                        if (o.r2 == RBP) {
                                            if      (op == IR_MOV_RM64)   code = 0u;
                                            else if (op == IR_MOVSXD_RM)  code = 1u;
                                            else if (op == IR_MOV_RM32)   code = 2u;
                                            else if (op == IR_MOVZX_RM8)  code = 3u;
                                            else if (op == IR_MOVSX_RM8)  code = 4u;
                                            else if (op == IR_MOVZX_RM16) code = 5u;
                                            else if (op == IR_MOVSX_RM16) code = 6u;
                                            else if (op == IR_MOVSD_XM)   code = 7u;
                                            else if (op == IR_MOVSS_XM)   code = 8u;
                                        }
                                        if (code == 255u && o.r1 == RBP) {
                                            if      (op == IR_MOV_MR64)   code = 9u;
                                            else if (op == IR_MOV_MR32)   code = 10u;
                                            else if (op == IR_MOV_MR8)    code = 11u;
                                            else if (op == IR_MOV_MR16)   code = 12u;
                                            else if (op == IR_MOVSD_MX)   code = 13u;
                                            else if (op == IR_MOVSS_MX)   code = 14u;
                                        }
                                        if (code != 255u) {
                                            int32_t d = (int32_t)(int64_t)o.imm;
                                            if (d < 0) {
                                                int sl = ght_find(d);
                                                if (sl >= 0) {
                                                    uint16_t cid = gws.ht_split_cand[sl];
                                                    if (cid != 0xFFFFu) {
                                                        hit = true;
                                                        packed = ((uint32_t)cid << 20) | ((uint32_t)code << 16) | i;
                                                        atomicAdd(&gws.cand_acc_cnt[cid], 1u);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                uint32_t bmask = __ballot_sync(0xFFFFFFFFu, hit);
                                if (bmask != 0u) {
                                    uint32_t pos = tot_acc + (uint32_t)__popc(bmask & ((1u << lane) - 1u));
                                    tot_acc += (uint32_t)__popc(bmask);
                                    if (hit && pos < RA_ACC_MAX) gws.tmp_acc[pos] = packed;
                                }
                            }
                            __syncwarp();
                            if (d_sub_tr && lane == 0) tr_tot_acc = tot_acc;
                            if (tot_acc <= RA_ACC_MAX) {
                                if (lane == 0u) {
                                    uint32_t off = 0u;
                                    for (uint32_t c = 0u; c < ncand_init; c++) {
                                        gws.cand_acc_off[c] = (uint16_t)off;
                                        uint32_t cnt = gws.cand_acc_cnt[c];
                                        gws.cand_acc_cnt[c] = off;
                                        off += cnt;
                                    }
                                    gws.cand_acc_off[ncand_init] = (uint16_t)off;
                                }
                                __syncwarp();
                                for (uint32_t base = 0u; base < tot_acc; base += 32u) {
                                    uint32_t idx = base + lane;
                                    bool act = (idx < tot_acc);
                                    uint32_t active_mask = __ballot_sync(0xFFFFFFFFu, act);
                                    if (act) {
                                        uint32_t raw    = gws.tmp_acc[idx];
                                        uint32_t cid    = raw >> 20;
                                        uint32_t val    = raw & 0xFFFFFu;
                                        uint32_t peers  = __match_any_sync(active_mask, cid);
                                        uint32_t leader = (uint32_t)(__ffs((int)peers) - 1);
                                        uint32_t rank   = (uint32_t)__popc(peers & ((1u << lane) - 1u));
                                        uint32_t dst_b  = 0u;
                                        if (lane == leader) {
                                            dst_b = gws.cand_acc_cnt[cid];
                                            gws.cand_acc_cnt[cid] = dst_b + (uint32_t)__popc(peers);
                                        }
                                        dst_b = __shfl_sync(active_mask, dst_b, (int)leader);
                                        gws.cand_acc[dst_b + rank] = val;
                                    }
                                    __syncwarp();
                                }
                                use_acc_csr = true;
                            }
                        } else {
                            // Zero candidates passed the splitting pre-filter!
                            use_acc_csr = true;
                            for (uint32_t c = lane; c <= ncand_init; c += 32u) gws.cand_acc_off[c] = 0u;
                            __syncwarp();
                        }
                    }
                    if (d_sub_tr && lane == 0) st_2cb2_csr = clock64();

                    for (uint32_t c = lane; c < ncand_init; c += 32u) {
                        uint8_t ck = gws.cand_kind[c];
                        uint16_t sl = gws.cand_slot[c];
                        if (use_acc_csr && gws.ht_split_cand[sl] != (uint16_t)c) continue;
                        uint32_t dcnt = gws.ht_def_cnt[sl];
                        if (dcnt < 2u || dcnt > 1024u) continue;
                        uint32_t fpc = gws.cand_lo[c];
                        uint32_t lpc = gws.cand_hi[c];
                        if (lpc <= fpc) continue;
                        bool is_retype = (ck == 4u || ck == 17u);
                        if (!is_retype && !has_call_or_asm && !has_cg_jmp && lpc - fpc < 24u) continue;
                        uint64_t tmask = gws.ht_touch_mask[sl];
                        uint64_t dmask = gws.ht_def_mask[sl];
                        if (dmask == 0ULL) continue;
                        uint32_t pb0 = fpc >> pshift;
                        uint32_t last_db = 63u - (uint32_t)__clzll((long long)dmask);
                        if (!is_retype && last_db <= pb0 && !has_call_or_asm && !has_cg_jmp) continue;
                        uint64_t hi_m = (last_db >= 63u) ? ~0ULL : ((2ULL << last_db) - 1ULL);
                        uint64_t lo_m = (1ULL << pb0) - 1ULL;
                        uint64_t def_span_m = hi_m & ~lo_m;
                        bool has_phase_gap = ((tmask & def_span_m) != def_span_m);
                        if (!is_retype && !has_phase_gap && !has_call_or_asm && !has_cg_jmp) continue;
                        int32_t cd = gws.cand_disp[c];
                        uint16_t bit0 = 0u;
                        bool is_st0 = false;
                        if (!ra_op_rbp_acc(ops[fpc], cd, bit0, is_st0) || !is_st0) continue;
                        if (!is_retype && !ra_store_matches_kind(ops[fpc].op, ck)) continue;

                        auto op_weight = [&](uint32_t pc) -> uint32_t {
                            uint32_t lb = pc >> lshift;
                            uint32_t ld = (lb < 512u) ? ws.loop_arr[lb] : 0u;
                            return W_TBL[(ld > 6u) ? 6u : ld];
                        };
                        auto gap_has_call = [&](uint32_t a, uint32_t b) -> bool {
                            uint32_t ba = a >> bshift;
                            uint32_t bb = b >> bshift;
                            if (use_fast) {
                                return gws.bkt_call_pfx[bb + 1u] != gws.bkt_call_pfx[ba];
                            }
                            for (uint32_t bkt = ba; bkt <= bb; bkt++) {
                                if ((gws.bkt_flags[bkt] & 1u) != 0u) return true;
                            }
                            return false;
                        };
                        auto gap_has_dispatch = [&](uint32_t a, uint32_t b) -> bool {
                            if (!has_cg_jmp && !has_jtable) return false;
                            if (b <= a) return false;
                            uint32_t ba = a >> bshift;
                            uint32_t bb = b >> bshift;
                            uint8_t mask = has_cg_jmp ? (uint8_t)(64u | 128u) : (uint8_t)4u;
                            if (use_fast) {
                                if (gws.bkt_disp_pfx[bb + 1u] == gws.bkt_disp_pfx[ba]) return false;
                                if (bb > ba + 1u && gws.bkt_disp_pfx[bb] != gws.bkt_disp_pfx[ba + 1u]) return true;
                                if (use_tgt_bits) {
                                    return has_bit_in_range(has_cg_jmp ? gws.disp_bits : gws.tgt_bits, a + 1u, b);
                                }
                                if ((gws.bkt_flags[ba] & mask) != 0u) {
                                    uint32_t e = (ba == bb) ? b : (((ba + 1u) << bshift) - 1u);
                                    for (uint32_t q = a + 1u; q <= e; q++) {
                                        if (has_cg_jmp) {
                                            if ((ops[q].flags & 2u) != 0u || (ops[q].op == IR_CALL_R64 && ops[q].r2 == 1u)) return true;
                                        } else if ((ops[q].flags & 1u) != 0u) {
                                            return true;
                                        }
                                    }
                                }
                                if (bb > ba && (gws.bkt_flags[bb] & mask) != 0u) {
                                    uint32_t s = bb << bshift;
                                    for (uint32_t q = s; q <= b; q++) {
                                        if (has_cg_jmp) {
                                            if ((ops[q].flags & 2u) != 0u || (ops[q].op == IR_CALL_R64 && ops[q].r2 == 1u)) return true;
                                        } else if ((ops[q].flags & 1u) != 0u) {
                                            return true;
                                        }
                                    }
                                }
                                return false;
                            }
                            for (uint32_t bkt = ba; bkt <= bb; bkt++) {
                                if ((gws.bkt_flags[bkt] & mask) == 0u) continue;
                                if (bkt > ba && bkt < bb) return true;
                                uint32_t s = (bkt == ba) ? (a + 1u) : (bkt << bshift);
                                uint32_t e = (bkt == bb) ? b : (((bkt + 1u) << bshift) - 1u);
                                for (uint32_t q = s; q <= e; q++) {
                                    if (has_cg_jmp) {
                                        if ((ops[q].flags & 2u) != 0u || (ops[q].op == IR_CALL_R64 && ops[q].r2 == 1u)) return true;
                                    } else if ((ops[q].flags & 1u) != 0u) {
                                        return true;
                                    }
                                }
                            }
                            return false;
                        };
                        auto max_read_width = [](uint16_t smk) -> uint8_t {
                            if (smk & (RA_ACC_RM64 | RA_ACC_F64)) return 8u;
                            if (smk & (RA_ACC_RM32 | RA_ACC_SX32 | RA_ACC_F32)) return 4u;
                            if (smk & (RA_ACC_ZX16 | RA_ACC_SX16)) return 2u;
                            return 1u;
                        };
                        auto st_op_width = [](uint8_t sop) -> uint8_t {
                            if (sop == IR_MOV_MR64 || sop == IR_MOVSD_MX) return 8u;
                            if (sop == IR_MOV_MR32 || sop == IR_MOVSS_MX) return 4u;
                            if (sop == IR_MOV_MR16) return 2u;
                            if (sop == IR_MOV_MR8)  return 1u;
                            return 0u;
                        };
                        auto seg_kills_reads = [&](uint32_t slo, uint16_t sus, uint16_t smk) -> bool {
                            if (sus == 0u) return true;
                            return st_op_width(ops[slo].op) >= max_read_width(smk);
                        };
                        auto seg_prom_kind = [&](uint16_t sus, uint16_t smk) -> uint8_t {
                            if (sus == 0u) return 0u;
                            if (!is_retype) return ck;
                            bool allow_mix = ((smk & RA_ACC_MR32) == 0u) || ((smk & RA_ACC_RM64) == 0u);
                            uint8_t sk = ra_classify_clean_mask(smk, allow_sse, allow_mix);
                            if (sk == 0u) return 0u;
                            // Verify a full store matching `sk` exists in `smk`
                            if (sk == 1u) return (smk & RA_ACC_MR64) ? 1u : 0u;
                            if (sk == 2u || sk == 3u) return (smk & RA_ACC_MR32) ? sk : 0u;
                            if (sk == 4u) return (((smk & RA_ACC_RM64) == 0u) ? ((smk & RA_ACC_MR32) != 0u) : ((smk & RA_ACC_MR64) != 0u)) ? 4u : 0u;
                            if (sk == 5u) return (smk & RA_ACC_F64) ? 5u : 0u;
                            if (sk == 6u) return (smk & RA_ACC_F32) ? 6u : 0u;
                            if (sk == 7u || sk == 8u || sk == 11u) return (smk & RA_ACC_MR8) ? sk : 0u;
                            if (sk == 9u || sk == 10u || sk == 12u) return (smk & RA_ACC_MR16) ? sk : 0u;
                            if (sk == 13u || sk == 14u) return (smk & (RA_ACC_MR64 | RA_ACC_F64)) ? sk : 0u;
                            if (sk == 15u || sk == 16u) return (smk & (RA_ACC_MR32 | RA_ACC_F32)) ? sk : 0u;
                            return 0u;
                        };
                        // Bounded Backward-Entry Must-Def Closure (<= 192-op exact 3x64-bit forward dataflow proof):
                        // Handles `if (c1) x = a; else if (c2) x = b; else goto skip; use(x);` diamonds cleanly & 100% soundly!
                        auto close_must_def_region = [&](uint32_t& io_lo, uint32_t& io_hi, uint32_t min_lo, uint32_t max_hi, uint16_t sus, uint16_t smk) -> bool {
                            if (sus == 0u || io_lo <= min_lo || io_hi - io_lo >= 176u) return false;
                            uint32_t floor_lo = (io_lo > 64u) ? (io_lo - 64u) : 0u;
                            if (floor_lo < min_lo) floor_lo = min_lo;
                            uint32_t tlo = io_lo, thi = io_hi;
                            for (int iter = 0; iter < 8; iter++) {
                                if (is_single_entry_region(tlo, thi)) break;
                                uint32_t ntlo = tlo, nthi = thi;
                                if (use_sjmp) {
                                    uint32_t tb0 = (tlo + 1u) >> bshift;
                                    uint32_t tb1 = thi >> bshift;
                                    for (uint32_t tb = tb0; tb <= tb1; tb++) {
                                        if ((gws.bkt_flags[tb] & 4u) == 0u) continue;
                                        uint32_t mn = gws.bkt_in_min_src[tb];
                                        if (mn == 0xFFFFFFFFu) continue;
                                        uint32_t mx = gws.bkt_in_max_src[tb];
                                        if (mn >= tlo && mx <= thi) continue;
                                        // O(1) Interior-Bucket Theorem: every jump targeting tb0 < tb < tb1 has jt in (tlo, thi]!
                                        if (tb > tb0 && tb < tb1) {
                                            if (mn < floor_lo || mx > max_hi) return false;
                                            if (mn < ntlo) ntlo = mn;
                                            if (mx > nthi) nthi = mx;
                                            continue;
                                        }
                                        uint32_t j0 = gws.bkt_jmp_off[tb];
                                        uint32_t j1 = gws.bkt_jmp_off[tb + 1u];
                                        for (uint32_t ji = j0; ji < j1; ji++) {
                                            uint32_t pk = gws.sjmp[ji];
                                            uint32_t jt = pk >> 16;
                                            if (jt > tlo && jt <= thi) {
                                                uint32_t js = pk & 0xFFFFu;
                                                if (js < floor_lo || js > max_hi) return false;
                                                if (js < ntlo) ntlo = js;
                                                if (js > nthi) nthi = js;
                                            }
                                        }
                                    }
                                } else {
                                    for (uint32_t ji = 0u; ji < n_jmps; ji++) {
                                        uint32_t jt = gws.jmp_tgt[ji];
                                        if (jt > tlo && jt <= thi) {
                                            uint32_t js = gws.jmp_src[ji];
                                            if (js < floor_lo || js > max_hi) return false;
                                            if (js < ntlo) ntlo = js;
                                            if (js > nthi) nthi = js;
                                        }
                                    }
                                }
                                if (nthi - ntlo >= 192u) return false;
                                if (ntlo == tlo && nthi == thi) break;
                                tlo = ntlo; thi = nthi;
                            }
                            if (tlo == io_lo || thi - tlo >= 192u || !is_single_entry_region(tlo, thi)) return false;
                            // Verify ZERO accesses to `cd` in [tlo, io_lo)
                            for (uint32_t q = tlo; q < io_lo; q++) {
                                uint16_t qb = 0u; bool qst = false;
                                if (ra_op_rbp_acc(ops[q], cd, qb, qst)) return false;
                            }
                            uint8_t mrw = max_read_width(smk);
                            uint32_t len = thi - tlo + 1u;
                            uint64_t u0 = 1ULL, u1 = 0ULL, u2 = 0ULL;
                            auto get_u = [&](uint32_t b) -> bool {
                                if (b < 64u) return ((u0 >> b) & 1ULL) != 0ULL;
                                if (b < 128u) return ((u1 >> (b - 64u)) & 1ULL) != 0ULL;
                                return ((u2 >> (b - 128u)) & 1ULL) != 0ULL;
                            };
                            auto set_u = [&](uint32_t b) {
                                if (b < 64u) u0 |= (1ULL << b);
                                else if (b < 128u) u1 |= (1ULL << (b - 64u));
                                else u2 |= (1ULL << (b - 128u));
                            };
                            for (int it = 0; it < 8; it++) {
                                uint64_t p0 = u0, p1 = u1, p2 = u2;
                                for (uint32_t d = 0u; d < len; d++) {
                                    if (!get_u(d)) continue;
                                    const IrOp& oq = ops[tlo + d];
                                    uint16_t qb = 0u; bool qst = false;
                                    if (ra_op_rbp_acc(oq, cd, qb, qst)) {
                                        if (!qst) return false; // An undef path reached a read of `cd`!
                                        if (st_op_width(oq.op) >= mrw) continue; // Full store kills `undef` on this path!
                                    }
                                    uint8_t qop = oq.op;
                                    if (qop == IR_JMP) {
                                        uint32_t jt = (uint32_t)oq.imm;
                                        if (jt >= tlo && jt <= thi) set_u(jt - tlo);
                                    } else if (qop == IR_JCC) {
                                        uint32_t jt = (uint32_t)oq.imm;
                                        if (jt >= tlo && jt <= thi) set_u(jt - tlo);
                                        if (d + 1u < len) set_u(d + 1u);
                                    } else if (qop == IR_RET || qop == IR_LEAVE || qop == IR_UD2 ||
                                               (qop == IR_CALL_R64 && oq.r2 == 1u)) {
                                        // Exits region cleanly
                                    } else if (qop == IR_INLINE_ASM || qop == IR_RAW_BYTES ||
                                               qop == IR_JTABLE_JMP || qop == IR_JTABLE_TARGET) {
                                        return false;
                                    } else {
                                        if (d + 1u < len) set_u(d + 1u);
                                    }
                                }
                                if (u0 == p0 && u1 == p1 && u2 == p2) break;
                            }
                            io_lo = tlo; io_hi = thi;
                            return true;
                        };

                        // Streaming partition verification: supports unlimited segments (e.g. 83+ vmcase / switch arms!)
                        // while storing top RA_SPLIT_MAX (96) highest-value promotable segments in gws.split_*[][lane]!
                        int ntop = 0;
                        int tot_valid_segs = 0;
                        auto push_top = [&](uint32_t slo, uint32_t shi, uint32_t ssc, uint16_t sus, uint16_t sdf, uint16_t smk) {
                            tot_valid_segs++;
                            if (sus == 0u || ssc < 2u) return;
                            if (seg_prom_kind(sus, smk) == 0u) return;
                            // Give call-free segments a priority boost in top-K selection so cold call-crossing arms never evict hot call-free arms!
                            uint32_t pri = ssc | (gap_has_call(slo, shi) ? 0u : 0x80000000u);
                            int dst = ntop;
                            if (ntop < (int)RA_SPLIT_MAX) {
                                ntop++;
                            } else {
                                uint32_t worst_p = 0xFFFFFFFFu;
                                int worst_i = -1;
                                for (int s = 0; s < (int)RA_SPLIT_MAX; s++) {
                                    uint32_t sp = use_fast ? gws.split_sc[s][lane] :
                                                  (gws.split_sc[s][lane] |
                                                   (gap_has_call(gws.split_lo[s][lane], gws.split_hi[s][lane]) ? 0u : 0x80000000u));
                                    if (sp < worst_p) { worst_p = sp; worst_i = s; }
                                }
                                if (worst_i < 0 || pri <= worst_p) return;
                                dst = worst_i;
                            }
                            gws.split_lo[dst][lane] = slo;
                            gws.split_hi[dst][lane] = shi;
                            gws.split_sc[dst][lane] = use_fast ? pri : ssc;
                            gws.split_us[dst][lane] = sus;
                            gws.split_df[dst][lane] = sdf;
                            gws.split_mk[dst][lane] = smk;
                        };

                        bool has_prev = false;
                        uint32_t p_lo = 0u, p_hi = 0u, p_sc = 0u;
                        uint16_t p_us = 0u, p_df = 0u, p_mk = 0u;
                        uint32_t last_flushed_hi = 0u;

                        uint32_t cur_lo = fpc, cur_hi = fpc, cur_sc = op_weight(fpc);
                        uint16_t cur_us = 0u, cur_df = 1u, cur_mk = bit0;
                        const uint32_t pmask = (1u << pshift) - 1u;

                        auto process_acc = [&](uint32_t k, uint16_t abit, bool is_st) {
                            if (!is_st) {
                                cur_hi = k;
                                cur_us++;
                                cur_mk |= abit;
                                uint32_t w = op_weight(k);
                                cur_sc = (cur_sc + w > 0x00F00000u) ? 0x00F00000u : (cur_sc + w);
                            } else {
                                uint32_t w = op_weight(k);
                                bool wchg  = is_retype && (ra_acc_width_class(cur_mk) != ra_acc_width_class(abit));
                                bool disp_gap = (has_cg_jmp || (has_jtable && k - cur_hi >= 4u)) && gap_has_dispatch(cur_hi, k);
                                // Don't split a zero-use store inside the same handler (preserves multi-way if/else-if/else diamonds!)
                                bool worth = wchg || disp_gap ||
                                             (cur_us > 0u && ((k - cur_hi >= 24u) || (has_call_or_asm && gap_has_call(cur_hi, k))));
                                if (worth) {
                                    uint32_t try_lo = cur_lo, try_hi = cur_hi;
                                    uint32_t min_c_lo = has_prev ? (p_hi + 1u) : last_flushed_hi;
                                    bool seg_ok = (close_single_entry_hi(try_lo, try_hi, k - 1u) &&
                                                   seg_kills_reads(try_lo, cur_us, cur_mk)) ||
                                                  close_must_def_region(try_lo, try_hi, min_c_lo, k - 1u, cur_us, cur_mk);
                                    if (seg_ok) {
                                        if (has_prev) {
                                            push_top(p_lo, p_hi, p_sc, p_us, p_df, p_mk);
                                            if (p_hi + 1u > last_flushed_hi) last_flushed_hi = p_hi + 1u;
                                        }
                                        p_lo = try_lo; p_hi = try_hi; p_sc = cur_sc;
                                        p_us = cur_us; p_df = cur_df; p_mk = cur_mk;
                                        has_prev = true;
                                        cur_lo = k; cur_hi = k; cur_sc = w; cur_us = 0u; cur_df = 1u; cur_mk = abit;
                                        return;
                                    }
                                    // Couldn't close `cur` cleanly: merge `prev` into `cur` (if available) and retry!
                                    if (has_prev) {
                                        uint32_t m_lo = p_lo, m_hi = cur_hi;
                                        uint16_t m_us = (uint16_t)(p_us + cur_us);
                                        uint16_t m_df = (uint16_t)(p_df + cur_df);
                                        uint16_t m_mk = (uint16_t)(p_mk | cur_mk);
                                        uint32_t m_sc = (p_sc + cur_sc > 0x00F00000u) ? 0x00F00000u : (p_sc + cur_sc);
                                        bool m_ok = (close_single_entry_hi(m_lo, m_hi, k - 1u) &&
                                                     seg_kills_reads(m_lo, m_us, m_mk)) ||
                                                    close_must_def_region(m_lo, m_hi, last_flushed_hi, k - 1u, m_us, m_mk);
                                        if (m_ok) {
                                            p_lo = m_lo; p_hi = m_hi; p_sc = m_sc;
                                            p_us = m_us; p_df = m_df; p_mk = m_mk;
                                            cur_lo = k; cur_hi = k; cur_sc = w; cur_us = 0u; cur_df = 1u; cur_mk = abit;
                                            return;
                                        }
                                        // Keep merged into `cur`, clear `prev`
                                        cur_lo = m_lo; cur_us = m_us; cur_df = m_df; cur_mk = m_mk; cur_sc = m_sc;
                                        has_prev = false;
                                    }
                                }
                                cur_hi = k;
                                cur_df++;
                                cur_mk |= abit;
                                cur_sc = (cur_sc + w > 0x00F00000u) ? 0x00F00000u : (cur_sc + w);
                            }
                        };

                        if (use_acc_csr) {
                            uint32_t a_beg = gws.cand_acc_off[c];
                            uint32_t a_end = gws.cand_acc_off[c + 1u];
                            for (uint32_t ai = a_beg; ai < a_end; ai++) {
                                uint32_t ev = gws.cand_acc[ai];
                                uint32_t k  = ev & 0xFFFFu;
                                if (k <= fpc || k > lpc) continue;
                                uint8_t code = (uint8_t)(ev >> 16);
                                process_acc(k, c_ra_code_to_bit[code], (code >= 9u));
                            }
                        } else {
                            for (uint32_t k = fpc + 1u; k <= lpc; k++) {
                                if ((k & pmask) == 0u && ((tmask >> (k >> pshift)) & 1ULL) == 0ULL) {
                                    k += pmask;
                                    continue;
                                }
                                const IrOp ok = ops[k];
                                uint16_t abit = 0u;
                                bool is_st = false;
                                if (!ra_op_rbp_acc(ok, cd, abit, is_st)) continue;
                                process_acc(k, abit, is_st);
                            }
                        }

                        // Finalize tail segment (merging into `prev` if needed!)
                        bool split_ok = false;
                        uint32_t fin_lo = cur_lo, fin_hi = cur_hi;
                        uint32_t min_f_lo = has_prev ? (p_hi + 1u) : last_flushed_hi;
                        if ((close_single_entry_hi(fin_lo, fin_hi, n - 1u) &&
                             seg_kills_reads(fin_lo, cur_us, cur_mk)) ||
                            close_must_def_region(fin_lo, fin_hi, min_f_lo, n - 1u, cur_us, cur_mk)) {
                            if (has_prev) push_top(p_lo, p_hi, p_sc, p_us, p_df, p_mk);
                            push_top(fin_lo, fin_hi, cur_sc, cur_us, cur_df, cur_mk);
                            split_ok = (tot_valid_segs >= 2);
                        } else if (has_prev) {
                            uint32_t m_lo = p_lo, m_hi = cur_hi;
                            uint16_t m_us = (uint16_t)(p_us + cur_us);
                            uint16_t m_df = (uint16_t)(p_df + cur_df);
                            uint16_t m_mk = (uint16_t)(p_mk | cur_mk);
                            uint32_t m_sc = (p_sc + cur_sc > 0x00F00000u) ? 0x00F00000u : (p_sc + cur_sc);
                            if ((close_single_entry_hi(m_lo, m_hi, n - 1u) &&
                                 seg_kills_reads(m_lo, m_us, m_mk)) ||
                                close_must_def_region(m_lo, m_hi, last_flushed_hi, n - 1u, m_us, m_mk)) {
                                push_top(m_lo, m_hi, m_sc, m_us, m_df, m_mk);
                                split_ok = (tot_valid_segs >= 2);
                            }
                        }

                        if (split_ok && ntop >= 1) {
                            bool first_written = false;
                            for (int s = 0; s < ntop; s++) {
                                uint32_t slo = gws.split_lo[s][lane];
                                uint32_t shi = gws.split_hi[s][lane];
                                uint32_t ssc = gws.split_sc[s][lane] & 0x7FFFFFFFu;
                                uint16_t sus = gws.split_us[s][lane];
                                uint8_t sk = seg_prom_kind(sus, gws.split_mk[s][lane]);
                                if (sus == 0u || ssc < 2u || sk == 0u) continue;
                                uint8_t se_fl = (uint8_t)(1u | ((gws.split_df[s][lane] == 1u) ? 2u : 0u));
                                if (!first_written) {
                                    gws.cand_score[c]        = ssc;
                                    gws.cand_lo[c]           = slo;
                                    gws.cand_hi[c]           = shi;
                                    gws.cand_first[c]        = slo;
                                    gws.cand_kind[c]         = sk;
                                    gws.cand_single_entry[c] = se_fl;
                                    first_written = true;
                                } else {
                                    uint32_t nc = ncand_init + atomicAdd(&ws.n_cand_extra, 1u);
                                    if (nc < RA_CAND_MAX) {
                                        gws.cand_score[nc]        = ssc;
                                        gws.cand_lo[nc]           = slo;
                                        gws.cand_hi[nc]           = shi;
                                        gws.cand_first[nc]        = slo;
                                        gws.cand_disp[nc]         = cd;
                                        gws.cand_slot[nc]         = sl;
                                        gws.cand_kind[nc]         = sk;
                                        gws.cand_reg[nc]          = 255u;
                                        gws.cand_self_reg[nc]     = 255u;
                                        gws.cand_has_call[nc]     = 0u;
                                        gws.cand_is_const[nc]     = 0u;
                                        gws.cand_single_entry[nc] = se_fl;
                                        gws.cand_next_slot[nc]    = -1;
                                    }
                                }
                            }
                        }
                    }
                    __syncwarp();
                    uint32_t tot_c = ncand_init + ws.n_cand_extra;
                    ncand = (tot_c < RA_CAND_MAX) ? tot_c : RA_CAND_MAX;
                }

                // Step 2C-O2c (32-lane parallel): Close intervals, detect constant rematerialization,
                if (d_sub_tr && lane == 0) { st_2cc = clock64(); tr_ncand_final = ncand; }
                // ws.loop_arr[512] is 100% dead after Step 2C-O2b2 -> cache packed back-edges (bhi<<16)|blo in 20-cycle SMEM!
                if (use_fast && n_back > 0u) {
                    for (uint32_t bi = lane; bi < n_back; bi += 32u) {
                        ws.loop_arr[bi] = (gws.back_hi[bi] << 16) | (gws.back_lo[bi] & 0xFFFFu);
                    }
                    __syncwarp();
                }
                //                                 compute busy GP/XMM masks & self-bind (including RCX & 8/16-bit!)
                // Runs BEFORE SMEM sort so ws.bkt_live_out[] stays 100% pristine for the b_lo == b_hi check!
                for (uint32_t c = lane; c < ncand; c += 32u) {
                    uint8_t  ck = gws.cand_kind[c];
                    if (ck == 17u) { gws.cand_reg[c] = 255u; continue; }
                    uint32_t lo = gws.cand_lo[c];
                    uint32_t hi = gws.cand_hi[c];
                    int32_t  cd = gws.cand_disp[c];
                    uint8_t  se = gws.cand_single_entry[c];

                    bool single_entry_def = ((se & 1u) != 0u);
                    if (!single_entry_def && is_full_store_for(ops[lo], cd, ck)) {
                        single_entry_def = close_single_entry_hi(lo, hi, n - 1u);
                    }

                    // Constant-Valued Single-Def Slot Rematerialization (0 registers used, flag-safe K != 0!)
                    if (single_entry_def && ((ck >= 1u && ck <= 3u) || (ck >= 7u && ck <= 10u)) &&
                        lo > 0u && !is_tgt_c(lo) && is_full_store_for(ops[lo], cd, ck)) {
                        bool is_single_def = ((se & 2u) != 0u) ||
                                             (((se & 1u) == 0u) && gws.ht_def_cnt[gws.cand_slot[c]] == 1u);
                        if (is_single_def) {
                            uint8_t r_src = ops[lo].r2;
                            int32_t prev = -1;
                            uint32_t back_lim = (lo > 4u) ? (lo - 4u) : 0u;
                            for (int32_t k = (int32_t)lo - 1; k >= (int32_t)back_lim; k--) {
                                if (ops[k].op != IR_NOP) { prev = k; break; }
                                if (is_tgt_c((uint32_t)k)) break;
                            }
                            if (prev >= 0 && (ops[prev].flags & 0x30u) == 0u &&
                                (ops[prev].op == IR_MOV_RI64 || ops[prev].op == IR_MOV_RI32) &&
                                ops[prev].r1 == r_src) {
                                uint64_t K = 0ULL;
                                if      (ck == 1u)  K = (ops[prev].op == IR_MOV_RI32) ? (uint64_t)(uint32_t)ops[prev].imm : ops[prev].imm;
                                else if (ck == 2u)  K = (uint64_t)(int64_t)(int32_t)ops[prev].imm;
                                else if (ck == 3u)  K = (uint64_t)(uint32_t)ops[prev].imm;
                                else if (ck == 7u)  K = (uint64_t)(uint8_t)ops[prev].imm;
                                else if (ck == 8u)  K = (uint64_t)(int64_t)(int8_t)ops[prev].imm;
                                else if (ck == 9u)  K = (uint64_t)(uint16_t)ops[prev].imm;
                                else                K = (uint64_t)(int64_t)(int16_t)ops[prev].imm;
                                // Non-zero immediate never lowers to `xor` -> 100% EFLAGS-preserving!
                                if (K != 0ULL && (ck == 1u || ck == 8u || ck == 10u || (uint32_t)K != 0u)) {
                                    gws.cand_is_const[c]  = 1u;
                                    gws.cand_const_imm[c] = K;
                                    gws.cand_busy_gp[c]   = 0u;
                                    gws.cand_busy_xmm[c]  = 0u;
                                    gws.cand_has_call[c]  = 0u;
                                    gws.cand_self_reg[c]  = 255u;
                                    continue;
                                }
                            }
                        }
                    }

                    // If NOT a single-entry store-headed region, close transitively against all backward edges!
                    if (!single_entry_def) {
                        bool ext = true;
                        while (ext) {
                            ext = false;
                            if (use_fast) {
                                for (uint32_t bi = 0u; bi < n_back; bi++) {
                                    uint32_t bp  = ws.loop_arr[bi];
                                    uint32_t blo = bp & 0xFFFFu;
                                    uint32_t bhi = bp >> 16;
                                    if (lo <= bhi && hi >= blo) {
                                        if (blo < lo) { lo = blo; ext = true; }
                                        if (bhi > hi) { hi = bhi; ext = true; }
                                    }
                                }
                            } else {
                                for (uint32_t bi = 0u; bi < n_back; bi++) {
                                    uint32_t blo = gws.back_lo[bi];
                                    uint32_t bhi = gws.back_hi[bi];
                                    if (lo <= bhi && hi >= blo) {
                                        if (blo < lo) { lo = blo; ext = true; }
                                        if (bhi > hi) { hi = bhi; ext = true; }
                                    }
                                }
                            }
                            if (back_ovf && lo <= ovf_hi && hi >= ovf_lo) {
                                if (ovf_lo < lo) { lo = ovf_lo; ext = true; }
                                if (ovf_hi > hi) { hi = ovf_hi; ext = true; }
                            }
                            if (has_cg_jmp && cg_tgt_min <= cg_jmp_max && lo <= cg_jmp_max && hi >= cg_tgt_min) {
                                if (cg_tgt_min < lo) { lo = cg_tgt_min; ext = true; }
                                if (cg_jmp_max > hi) { hi = cg_jmp_max; ext = true; }
                            }
                        }
                    }
                    gws.cand_lo[c] = lo;
                    gws.cand_hi[c] = hi;

                    // Compute exact per-interval busy_gp, busy_xmm, has_call (skipping redundant edge scans!)
                    uint32_t b_lo = lo >> bshift;
                    uint32_t b_hi = hi >> bshift;
                    uint32_t busy_m = 0u;
                    uint8_t  has_c  = 0u;

                    for (uint32_t b = b_lo; b <= b_hi; b++) {
                        busy_m |= (ws.bkt_live_bwd[b] & ws.bkt_def_fwd[b]);
                    }
                    for (uint32_t b = b_lo + 1u; b < b_hi; b++) {
                        busy_m |= ws.bkt_touch[b];
                        if ((gws.bkt_flags[b] & 1u) != 0u) has_c = 1u;
                    }
                    auto scan_busy_range = [&](uint32_t rlo, uint32_t rhi) {
                        if (rlo > rhi) return;
                        if (!use_sb) {
                            for (uint32_t k = rlo; k <= rhi; k++) {
                                const IrOp& ok = ops[k];
                                if (ok.op == IR_NOP) continue;
                                RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                busy_m |= (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                if (ok.op == IR_CALL_SYM || (ok.op == IR_CALL_R64 && ok.r2 == 0u) || ok.op == IR_LEA_TLS ||
                                    ((ok.op == IR_INLINE_ASM || ok.op == IR_RAW_BYTES) && !is_pure_nop_asm(ok, env))) {
                                    has_c = 1u;
                                }
                            }
                            return;
                        }
                        uint32_t sb0 = rlo >> sbshift;
                        uint32_t sb1 = rhi >> sbshift;
                        uint32_t sb_mask = (1u << sbshift) - 1u;
                        for (uint32_t sb = sb0 + 1u; sb < sb1; sb++) {
                            busy_m |= gws.sb_touch[sb];
                            if ((gws.sb_flags[sb] & 1u) != 0u) has_c = 1u;
                        }
                        // Head sub-bucket sb0
                        uint32_t sb0_e = ((sb0 + 1u) << sbshift) - 1u;
                        uint32_t h_end = (rhi < sb0_e) ? rhi : sb0_e;
                        if ((rlo & sb_mask) == 0u && (h_end == sb0_e || h_end == n - 1u)) {
                            busy_m |= gws.sb_touch[sb0];
                            if ((gws.sb_flags[sb0] & 1u) != 0u) has_c = 1u;
                        } else if (((gws.sb_touch[sb0] & ~busy_m) != 0u) ||
                                   (((gws.sb_flags[sb0] & 1u) != 0u) && has_c == 0u)) {
                            for (uint32_t k = rlo; k <= h_end; k++) {
                                const IrOp& ok = ops[k];
                                if (ok.op == IR_NOP) continue;
                                RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                busy_m |= (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                if (ok.op == IR_CALL_SYM || (ok.op == IR_CALL_R64 && ok.r2 == 0u) || ok.op == IR_LEA_TLS ||
                                    ((ok.op == IR_INLINE_ASM || ok.op == IR_RAW_BYTES) && !is_pure_nop_asm(ok, env))) {
                                    has_c = 1u;
                                }
                            }
                        }
                        // Tail sub-bucket sb1 (if distinct)
                        if (sb1 > sb0) {
                            uint32_t sb1_s = sb1 << sbshift;
                            uint32_t sb1_e = ((sb1 + 1u) << sbshift) - 1u;
                            if (rhi >= sb1_e || rhi == n - 1u) {
                                busy_m |= gws.sb_touch[sb1];
                                if ((gws.sb_flags[sb1] & 1u) != 0u) has_c = 1u;
                            } else if (((gws.sb_touch[sb1] & ~busy_m) != 0u) ||
                                       (((gws.sb_flags[sb1] & 1u) != 0u) && has_c == 0u)) {
                                for (uint32_t k = sb1_s; k <= rhi; k++) {
                                    const IrOp& ok = ops[k];
                                    if (ok.op == IR_NOP) continue;
                                    RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                    busy_m |= (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                    if (ok.op == IR_CALL_SYM || (ok.op == IR_CALL_R64 && ok.r2 == 0u) || ok.op == IR_LEA_TLS ||
                                        ((ok.op == IR_INLINE_ASM || ok.op == IR_RAW_BYTES) && !is_pure_nop_asm(ok, env))) {
                                        has_c = 1u;
                                    }
                                }
                            }
                        }
                    };

                    uint32_t e0 = ((b_lo + 1u) << bshift) - 1u;
                    if (e0 > hi) e0 = hi;
                    if (((ws.bkt_touch[b_lo] & ~busy_m) != 0u) ||
                        (((gws.bkt_flags[b_lo] & 1u) != 0u) && has_c == 0u)) {
                        scan_busy_range(lo, e0);
                    }
                    if (b_lo == b_hi) {
                        // Intra-bucket sub-interval [lo, hi]: capture registers defined before `lo`
                        // (in prior buckets or [bs, lo)) and still live after `hi` (in (hi, be) or live-out of `b_lo`)!
                        uint32_t bs = b_lo << bshift;
                        uint32_t be = (b_lo + 1u) << bshift;
                        if (be > n) be = n;
                        uint32_t live_out_b = ws.bkt_live_out[b_lo] |
                            (((gws.bkt_flags[b_lo] & 16u) == 0u && (b_lo + 1u) < num_bkts) ? ws.bkt_live_bwd[b_lo + 1u] : 0u);
                        if (((ws.bkt_touch[b_lo] | live_out_b) & ~busy_m) != 0u) {
                            // `ws.bkt_def_fwd[b_lo]` is `in | out` of bucket `b_lo`; refine exact `def_pre` up to `lo`
                            // and `live_post` after `hi` within bucket `b_lo`!
                            uint32_t use_pre = ws.bkt_live_bwd[b_lo];
                            bool straight_post = ((gws.bkt_flags[b_lo] & (4u | 8u)) == 0u);
                            if (!straight_post) {
                                // Only need use_pre when !straight_post (branches inside bucket)
                                if (use_sb && lo > bs) {
                                    uint32_t sb_bs = bs >> sbshift;
                                    uint32_t sb_lo = lo >> sbshift;
                                    for (uint32_t sb = sb_bs; sb < sb_lo; sb++) use_pre |= gws.sb_use[sb];
                                    uint32_t ps = sb_lo << sbshift;
                                    if (ps < lo && (gws.sb_use[sb_lo] & ~use_pre) != 0u) {
                                        for (uint32_t k = ps; k < lo; k++) {
                                            const IrOp& ok = ops[k];
                                            if (ok.op == IR_NOP) continue;
                                            RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                            use_pre |= (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                                        }
                                    }
                                } else {
                                    for (uint32_t k = bs; k < lo; k++) {
                                        const IrOp& ok = ops[k];
                                        if (ok.op == IR_NOP) continue;
                                        RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                        use_pre |= (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                                    }
                                }
                            }
                            uint32_t live_post = live_out_b;
                            if (use_sb && hi + 1u < be) {
                                uint32_t sb_hi  = hi >> sbshift;
                                uint32_t sb_end = (be - 1u) >> sbshift;
                                for (int32_t sb = (int32_t)sb_end; sb >= (int32_t)sb_hi; sb--) {
                                    uint32_t sb_s = (uint32_t)sb << sbshift;
                                    uint32_t sb_e = (((uint32_t)sb + 1u) << sbshift) - 1u;
                                    if (sb_e >= be) sb_e = be - 1u;
                                    if ((uint32_t)sb > sb_hi) {
                                        if (straight_post) {
                                            live_post = gws.sb_bwd_use[sb] | (live_post & ~gws.sb_bwd_kill[sb]);
                                            continue;
                                        } else if ((gws.sb_flags[sb] & 2u) == 0u) {
                                            live_post |= gws.sb_use[sb];
                                            continue;
                                        }
                                    }
                                    uint32_t lim = (sb_s > hi + 1u) ? sb_s : (hi + 1u);
                                    for (int32_t k = (int32_t)sb_e; k >= (int32_t)lim; k--) {
                                        const IrOp& ok = ops[k];
                                        if (ok.op == IR_NOP) continue;
                                        if (!straight_post && (ok.op == IR_JMP || ok.op == IR_JCC) &&
                                            (uint32_t)ok.imm >= bs && (uint32_t)ok.imm <= lo) {
                                            live_post |= use_pre;
                                        }
                                        RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                        uint32_t um = (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                                        uint32_t dm = (uint32_t)ef.gd | ((uint32_t)ef.xd << 16);
                                        if (straight_post) {
                                            uint32_t km = (ok.op == IR_SETCC) ? 0u : dm;
                                            live_post = um | (live_post & ~km);
                                        } else {
                                            live_post |= um;
                                        }
                                    }
                                }
                            } else {
                                for (int32_t k = (int32_t)be - 1; k > (int32_t)hi; k--) {
                                    const IrOp& ok = ops[k];
                                    if (ok.op == IR_NOP) continue;
                                    if (!straight_post && (ok.op == IR_JMP || ok.op == IR_JCC) &&
                                        (uint32_t)ok.imm >= bs && (uint32_t)ok.imm <= lo) {
                                        live_post |= use_pre;
                                    }
                                    RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                    uint32_t um = (uint32_t)ef.gu | ((uint32_t)ef.xu << 16);
                                    uint32_t dm = (uint32_t)ef.gd | ((uint32_t)ef.xd << 16);
                                    if (straight_post) {
                                        uint32_t km = (ok.op == IR_SETCC) ? 0u : dm;
                                        live_post = um | (live_post & ~km);
                                    } else {
                                        live_post |= um;
                                    }
                                }
                            }
                            busy_m |= (ws.bkt_def_fwd[b_lo] & live_post);
                        }
                    } else if (
                        (((ws.bkt_touch[b_hi] & ~busy_m) != 0u) ||
                         (((gws.bkt_flags[b_hi] & 1u) != 0u) && has_c == 0u))) {
                        uint32_t s1 = b_hi << bshift;
                        if (s1 < lo) s1 = lo;
                        scan_busy_range(s1, hi);
                    }

                    gws.cand_busy_gp[c]  = (uint16_t)(busy_m & 0xFFFFu);
                    gws.cand_busy_xmm[c] = (uint16_t)(busy_m >> 16);
                    gws.cand_has_call[c] = has_c;

                    // Prove clean-extended stores for call-free s32/u8/u16 GP-to-XMM spill promotion (bit 2 of cand_single_entry)
                    if (!has_c && allow_sse && (ck == 2u || ck == 7u || ck == 9u) &&
                        gws.cand_score[c] >= 4u && (hi - lo <= 1024u)) {
                        bool all_clean = true;
                        uint32_t n_st = 0u;
                        const uint16_t csl = gws.cand_slot[c];
                        const uint64_t dmask_c = gws.ht_def_mask[csl];
                        const uint32_t pmask_c = (1u << pshift) - 1u;
                        const bool one_def_at_lo = use_fast &&
                            (((se & 2u) != 0u) || (((se & 1u) == 0u) && gws.ht_def_cnt[csl] == 1u)) &&
                            is_full_store_for(ops[lo], cd, ck);
                        const uint32_t stop_nst = (use_fast && lo == gws.ht_first_pc[csl] && hi == gws.ht_last_pc[csl])
                            ? gws.ht_def_cnt[csl] : 0xFFFFFFFFu;
                        const uint32_t k_end_clean = one_def_at_lo ? lo : hi;
                        for (uint32_t k = lo; k <= k_end_clean; k++) {
                            if (use_fast && (k & pmask_c) == 0u && ((dmask_c >> (k >> pshift)) & 1ULL) == 0ULL) {
                                k += pmask_c;
                                continue;
                            }
                            const IrOp& ok = ops[k];
                            if ((ok.flags & 0x30u) != 0u || ok.r1 != RBP || (int32_t)(int64_t)ok.imm != cd) continue;
                            bool match_st = (ck == 2u && ok.op == IR_MOV_MR32) ||
                                            (ck == 7u && ok.op == IR_MOV_MR8)  ||
                                            (ck == 9u && ok.op == IR_MOV_MR16);
                            if (!match_st) continue;
                            n_st++;
                            if (k == 0u || is_tgt_c(k)) { all_clean = false; break; }
                            uint8_t r_src = ok.r2;
                            int32_t prev = -1;
                            uint32_t blim = (k > 4u) ? (k - 4u) : 0u;
                            for (int32_t p = (int32_t)k - 1; p >= (int32_t)blim; p--) {
                                if (ops[p].op != IR_NOP) { prev = p; break; }
                                if (is_tgt_c((uint32_t)p)) break;
                            }
                            if (prev < 0 || (ops[prev].flags & 0x30u) != 0u) { all_clean = false; break; }
                            const IrOp& po = ops[prev];
                            uint8_t pop = po.op;
                            bool ok_ext = false;
                            if (ck == 7u) {
                                ok_ext = ((pop == IR_MOVZX_RM8 || pop == IR_MOVZX_RR8) && po.r1 == r_src) ||
                                         (pop == IR_SETCC && po.r2 == r_src) ||
                                         ((pop == IR_AND_RI32 || pop == IR_AND_RI64) && po.r1 == r_src && po.imm <= 0xFFULL) ||
                                         ((pop == IR_MOV_RI32 || pop == IR_MOV_RI64) && po.r1 == r_src && po.imm <= 0xFFULL) ||
                                         (pop == IR_SHR_I32 && po.r1 == r_src && po.r2 >= 24u);
                            } else if (ck == 9u) {
                                ok_ext = ((pop == IR_MOVZX_RM16 || pop == IR_MOVZX_RR16 || pop == IR_MOVZX_RM8 || pop == IR_MOVZX_RR8) && po.r1 == r_src) ||
                                         (pop == IR_SETCC && po.r2 == r_src) ||
                                         ((pop == IR_AND_RI32 || pop == IR_AND_RI64) && po.r1 == r_src && po.imm <= 0xFFFFULL) ||
                                         ((pop == IR_MOV_RI32 || pop == IR_MOV_RI64) && po.r1 == r_src && po.imm <= 0xFFFFULL) ||
                                         (pop == IR_SHR_I32 && po.r1 == r_src && po.r2 >= 16u);
                            } else {
                                uint8_t ndst = 0u;
                                ok_ext = ((pop == IR_MOVSXD_RM || pop == IR_MOVSXD_RR ||
                                           pop == IR_MOVSX_RM8 || pop == IR_MOVSX_RR8 ||
                                           pop == IR_MOVSX_RM16 || pop == IR_MOVSX_RR16) && po.r1 == r_src) ||
                                         (is_nonneg_i32_producer(po, ndst) && ndst == r_src) ||
                                         (pop == IR_MOV_RI64 && po.r1 == r_src &&
                                          (int64_t)po.imm >= -2147483648LL && (int64_t)po.imm <= 2147483647LL);
                            }
                            if (!ok_ext) { all_clean = false; break; }
                            if (n_st >= stop_nst) break;
                        }
                        if (all_clean && n_st > 0u) gws.cand_single_entry[c] |= 4u;
                    }

                    // Check zero-move self-binding for prologue incoming parameter homing store (NOW INCLUDES RCX!)
                    uint8_t self_r = 255u;
                    if (!has_c && lo == gws.cand_first[c] && lo >= 3u && lo < prologue_end) {
                        const IrOp& ol = ops[lo];
                        if ((ol.flags & 0x30u) == 0u && ol.r1 == RBP && (int32_t)(int64_t)ol.imm == cd) {
                            uint8_t try_r = 255u;
                            bool is_fp_self = false;
                            if (((ck <= 4u && (ol.op == IR_MOV_MR64 || ol.op == IR_MOV_MR32)) ||
                                 ((ck == 7u || ck == 8u || ck == 11u) && ol.op == IR_MOV_MR8) ||
                                 ((ck == 9u || ck == 10u || ck == 12u) && ol.op == IR_MOV_MR16)) &&
                                (ol.r2 == RDI || ol.r2 == RSI || ol.r2 == RDX || ol.r2 == RCX || ol.r2 == R8 || ol.r2 == R9)) {
                                try_r = ol.r2;
                            } else if (((ck == 5u || ck == 13u) && ol.op == IR_MOVSD_MX) ||
                                       ((ck == 6u || ck == 15u) && ol.op == IR_MOVSS_MX)) {
                                if (ol.r2 >= 2u && ol.r2 < 8u) { try_r = ol.r2; is_fp_self = true; }
                            }
                            if (try_r != 255u) {
                                uint32_t rbit = is_fp_self ? (1u << (16u + try_r)) : (1u << try_r);
                                bool conflict = false;
                                for (uint32_t b = b_lo + 1u; b <= b_hi; b++) {
                                    uint32_t bm = ws.bkt_live_bwd[b] & ws.bkt_def_fwd[b];
                                    if (b < b_hi) bm |= ws.bkt_touch[b];
                                    if ((bm & rbit) != 0u) { conflict = true; break; }
                                }
                                if (!conflict && b_lo == b_hi && (b_lo + 1u) < num_bkts) {
                                    if (((ws.bkt_live_bwd[b_lo + 1u] & ws.bkt_def_fwd[b_lo + 1u]) & rbit) != 0u) {
                                        conflict = true;
                                    }
                                }
                                uint32_t end_blo = ((b_lo + 1u) << bshift) - 1u;
                                if (end_blo >= n) end_blo = n - 1u;
                                uint32_t scan_e = (b_lo == b_hi) ? end_blo : ((e0 < n) ? e0 : (n - 1u));
                                if (!conflict) {
                                    if (use_sb && lo + 1u <= scan_e) {
                                        uint32_t sb0 = (lo + 1u) >> sbshift;
                                        uint32_t sb1 = scan_e >> sbshift;
                                        for (uint32_t sb = sb0; sb <= sb1 && !conflict; sb++) {
                                            uint32_t sb_s = sb << sbshift;
                                            uint32_t sb_e = ((sb + 1u) << sbshift) - 1u;
                                            uint32_t ks = (sb_s > lo + 1u) ? sb_s : (lo + 1u);
                                            uint32_t ke = (sb_e < scan_e) ? sb_e : scan_e;
                                            bool full_sb = (ks == sb_s) && (ke == sb_e || ke == n - 1u);
                                            if (full_sb) {
                                                if ((gws.sb_touch[sb] & rbit) != 0u) { conflict = true; break; }
                                                if (sb_s > hi && (gws.sb_flags[sb] & 6u) != 0u) { conflict = true; break; }
                                                if (sb_e <= hi || (gws.sb_flags[sb] & 6u) == 0u) continue;
                                            } else if ((gws.sb_touch[sb] & rbit) == 0u &&
                                                       (ke <= hi || (gws.sb_flags[sb] & 6u) == 0u)) {
                                                continue;
                                            }
                                            for (uint32_t k = ks; k <= ke; k++) {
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
                                    } else {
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
                                }
                                if (!conflict && b_hi > b_lo) {
                                    uint32_t s1 = b_hi << bshift;
                                    if (use_sb) {
                                        uint32_t sb0 = s1 >> sbshift;
                                        uint32_t sb1 = hi >> sbshift;
                                        for (uint32_t sb = sb0; sb <= sb1 && !conflict; sb++) {
                                            uint32_t sb_s = sb << sbshift;
                                            uint32_t sb_e = ((sb + 1u) << sbshift) - 1u;
                                            if (sb < sb1 || hi >= sb_e || hi == n - 1u) {
                                                if ((gws.sb_touch[sb] & rbit) != 0u) { conflict = true; break; }
                                                continue;
                                            }
                                            if ((gws.sb_touch[sb] & rbit) == 0u) continue;
                                            for (uint32_t k = sb_s; k <= hi; k++) {
                                                const IrOp& ok = ops[k];
                                                if (ok.op == IR_NOP) continue;
                                                RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                                uint32_t bm = (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                                if ((bm & rbit) != 0u) { conflict = true; break; }
                                            }
                                        }
                                    } else {
                                        for (uint32_t k = s1; k <= hi; k++) {
                                            const IrOp& ok = ops[k];
                                            if (ok.op == IR_NOP) continue;
                                            RaOpEff ef = regalloc_op_effects_exact(ok, env, func_ret_rdx, func_ret_xmm1);
                                            uint32_t bm = (uint32_t)(ef.gu | ef.gd) | ((uint32_t)(ef.xu | ef.xd) << 16);
                                            if ((bm & rbit) != 0u) { conflict = true; break; }
                                        }
                                    }
                                }
                                if (!conflict) self_r = try_r;
                            }
                        }
                    }
                    gws.cand_self_reg[c] = self_r;
                }
                __syncwarp();

                // Compute function-wide raw GP & XMM touch masks in 32-lane parallel from SMEM!
                uint32_t raw_touch_l = 0u;
                for (uint32_t b = lane; b < num_bkts; b += 32u) {
                    raw_touch_l |= ws.bkt_touch[b];
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    raw_touch_l |= __shfl_xor_sync(0xFFFFFFFFu, raw_touch_l, off);
                }
                const uint16_t func_raw_gp = (uint16_t)(raw_touch_l & 0xFFFFu);
                func_has_xmm = ((raw_touch_l >> 16) != 0u);
                __syncwarp();

                // 20-cycle SMEM index sort over final closed spans (ALL bkt_* & loop_arr are now dead!)
                if (d_sub_tr && lane == 0) st_sort = clock64();
                uint32_t* s_sc   = ws.pack.s_sc;
                uint16_t* s_ord  = ws.pack.s_ord;
                uint16_t* s_span = ws.pack.s_span;
                for (uint32_t c = lane; c < ncand; c += 32u) {
                    s_sc[c]   = gws.cand_score[c];
                    s_ord[c]  = (uint16_t)c;
                    uint32_t sp = gws.cand_hi[c] - gws.cand_lo[c];
                    s_span[c] = (sp > 0xFFFFu) ? (uint16_t)0xFFFFu : (uint16_t)sp;
                }
                __syncwarp();
                if (use_fast && ncand > 1u) {
                    // 32-lane warp-parallel Batcher Odd-Even Mergesort in SMEM (0 extra SMEM, exact deterministic order!)
                    uint32_t P = 1u;
                    while (P < ncand) P <<= 1;
                    for (uint32_t logp = 0u; (1u << logp) < P; logp++) {
                        uint32_t p = 1u << logp;
                        uint32_t nblk = P >> (logp + 1u);
                        for (int32_t logk = (int32_t)logp; logk >= 0; logk--) {
                            uint32_t k = 1u << (uint32_t)logk;
                            uint32_t total_pairs = (k == p) ? (P >> 1) : (nblk * ((p >> (uint32_t)logk) - 1u) * k);
                            uint32_t g_per_blk = (k == p) ? 0u : ((p >> (uint32_t)logk) - 1u);
                            for (uint32_t t = lane; t < total_pairs; t += 32u) {
                                uint32_t a;
                                if (k == p) {
                                    uint32_t blk = t >> logp;
                                    uint32_t u   = t & (p - 1u);
                                    a = (blk << (logp + 1u)) + u;
                                } else {
                                    uint32_t grp = t >> (uint32_t)logk;
                                    uint32_t ii  = t & (k - 1u);
                                    uint32_t blk = grp / g_per_blk;
                                    uint32_t g   = grp - blk * g_per_blk;
                                    a = (blk << (logp + 1u)) + ((2u * g + 1u) << (uint32_t)logk) + ii;
                                }
                                uint32_t b = a + k;
                                if (b < ncand) {
                                    uint32_t sa = s_sc[a], sb = s_sc[b];
                                    uint16_t spa = s_span[a], spb = s_span[b];
                                    uint16_t oa = s_ord[a], ob = s_ord[b];
                                    bool swap_ab = (sb > sa) ||
                                                   (sb == sa && (spb < spa || (spb == spa && ob < oa)));
                                    if (swap_ab) {
                                        s_sc[a] = sb; s_sc[b] = sa;
                                        s_span[a] = spb; s_span[b] = spa;
                                        s_ord[a] = ob; s_ord[b] = oa;
                                    }
                                }
                            }
                            __syncwarp();
                        }
                    }
                } else if (lane == 0u) {
                    for (uint32_t gap = ncand >> 1; gap > 0u; gap >>= 1) {
                        for (uint32_t i = gap; i < ncand; i++) {
                            uint32_t ts  = s_sc[i];
                            uint16_t to  = s_ord[i];
                            uint16_t tsp = s_span[i];
                            uint32_t j = i;
                            while (j >= gap) {
                                uint32_t ps = s_sc[j - gap];
                                if (ts < ps || (ts == ps && tsp >= s_span[j - gap])) break;
                                s_sc[j]   = ps;
                                s_ord[j]  = s_ord[j - gap];
                                s_span[j] = s_span[j - gap];
                                j -= gap;
                            }
                            s_sc[j]   = ts;
                            s_ord[j]  = to;
                            s_span[j] = tsp;
                        }
                    }
                }
                __syncwarp();

                // Step 2C-O2d: Greedy Priority-Ordered Live-Interval Packing across 13 GP + 14 XMM regs!
                if (d_sub_tr && lane == 0) st_pack = clock64();
                uint32_t any_promoted = 0u;
                uint32_t used_xmm_spill = 0u;

                if (use_fast) {
                    bool used_xm_f = false;
                    opt_regalloc_pack_fast(
                        lane, ncand, bshift, prologue_sub_idx, banned_gp, func_raw_gp, allow_sse,
                        ws, gws, ops, fm, any_promoted, prom_gp_mask, used_xm_f);
                    if (used_xm_f) func_has_xmm = true;
                } else {
                if (lane == 0u) {
                    // Constrained-first legacy GP order: packs clean intervals onto 1-byte-shorter RCX/RDX/RSI/RDI first,
                    // keeping R8..R11 free for intervals that touch RCX/RDX/RSI/RDI!
                    static const uint8_t CALLER_POOL[8] = {RCX, RDX, RSI, RDI, R8, R9, R10, R11};
                    static const uint8_t XMM_POOL[14]   = {
                        XMM8, XMM9, XMM10, XMM11, XMM12, XMM13, XMM14, XMM15,
                        XMM2, XMM3, XMM4,  XMM5,  XMM6,  XMM7
                    };

                    uint32_t* gp_lo_b  = ws.pack.gp_lo_b;
                    uint32_t* gp_hi_b  = ws.pack.gp_hi_b;
                    uint32_t* gp_cnt_b = ws.pack.gp_cnt_b;
                    uint32_t* xm_lo_b  = ws.pack.xm_lo_b;
                    uint32_t* xm_hi_b  = ws.pack.xm_hi_b;
                    uint32_t* xm_cnt_b = ws.pack.xm_cnt_b;
                    int16_t*  gp_hd    = ws.pack.gp_hd;
                    int16_t*  xm_hd    = ws.pack.xm_hd;
                    uint8_t*  gp_pk    = ws.pack.gp_pk;

                    #pragma unroll
                    for (int r = 0; r < 16; r++) {
                        gp_hd[r] = -1;
                        xm_hd[r] = -1;
                        gp_pk[r] = 0u;
                        gws.uniform_pk[r] = 0u;
                        gp_lo_b[r] = 0xFFFFFFFFu; gp_hi_b[r] = 0u; gp_cnt_b[r] = 0u;
                        xm_lo_b[r] = 0xFFFFFFFFu; xm_hi_b[r] = 0u; xm_cnt_b[r] = 0u;
                    }

                    auto fits_on = [&](const int16_t* heads, const uint32_t* lo_b, const uint32_t* hi_b,
                                       const uint32_t* cnt_b, uint8_t r, uint32_t lo, uint32_t hi) -> bool {
                        uint32_t cnt = cnt_b[r];
                        if (cnt == 0u) return true;
                        if (hi < lo_b[r] || lo > hi_b[r]) return true;
                        if (cnt == 1u) return false;
                        for (int16_t p = heads[r]; p >= 0; p = gws.cand_next_reg[p]) {
                            if (lo <= gws.cand_hi[p] && hi >= gws.cand_lo[p]) return false;
                        }
                        return true;
                    };

                    auto link_slot = [&](uint32_t c) {
                        uint16_t sl = gws.cand_slot[c];
                        gws.cand_next_slot[c] = (gws.ht_prom_idx[sl] == 0xFFFFu) ? (int16_t)-1 : (int16_t)gws.ht_prom_idx[sl];
                        gws.ht_prom_idx[sl]   = (uint16_t)c;
                        any_promoted = 1u;
                    };

                    uint8_t callee_mask = 0u;
                    int ncallee_used = 0;

                    for (uint32_t oi = 0u; oi < ncand; oi++) {
                        uint32_t c = (uint32_t)s_ord[oi];
                        uint8_t ck = gws.cand_kind[c];
                        if (ck == 17u) continue;
                        if (gws.cand_is_const[c] != 0u) {
                            gws.cand_reg[c] = 254u;
                            link_slot(c);
                            continue;
                        }

                        uint32_t lo    = gws.cand_lo[c];
                        uint32_t hi    = gws.cand_hi[c];
                        uint8_t  has_c = gws.cand_has_call[c];
                        uint8_t  sr    = gws.cand_self_reg[c];
                        bool is_xmm_cand = (ck == 5u || ck == 6u || ck == 13u || ck == 15u);

                        if (is_xmm_cand) {
                            uint8_t chosen = 255u;
                            if (!has_c) {
                                uint16_t busy_x = gws.cand_busy_xmm[c];
                                if (sr != 255u && fits_on(xm_hd, xm_lo_b, xm_hi_b, xm_cnt_b, sr, lo, hi)) {
                                    chosen = sr;
                                }
                                if (chosen == 255u) {
                                    for (int k = 0; k < 14; k++) {
                                        uint8_t xr = XMM_POOL[k];
                                        if ((busy_x & (1u << xr)) == 0u && fits_on(xm_hd, xm_lo_b, xm_hi_b, xm_cnt_b, xr, lo, hi)) {
                                            chosen = xr;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (chosen != 255u) {
                                gws.cand_reg[c]      = chosen;
                                gws.cand_next_reg[c] = xm_hd[chosen];
                                xm_hd[chosen]        = (int16_t)c;
                                if (lo < xm_lo_b[chosen]) xm_lo_b[chosen] = lo;
                                if (hi > xm_hi_b[chosen]) xm_hi_b[chosen] = hi;
                                xm_cnt_b[chosen]++;
                                link_slot(c);
                                continue;
                            }
                            // For loop-hot call-crossing f64+gp64 (13) or f32+gp32 (15), allow GP fallback (14/16)!
                            if ((ck == 13u || ck == 15u) && has_c && gws.cand_score[c] >= 16u) {
                                ck = (ck == 13u) ? 14u : 16u;
                                sr = 255u;
                            } else {
                                continue;
                            }
                        }

                        // GP allocation (kinds 1..4, 7..12, 14, 16)
                        uint16_t busy = (uint16_t)(gws.cand_busy_gp[c] | banned_gp);
                        uint8_t chosen = 255u;

                        if (!has_c && sr != 255u && ((banned_gp & (1u << sr)) == 0u) &&
                            fits_on(gp_hd, gp_lo_b, gp_hi_b, gp_cnt_b, sr, lo, hi)) {
                            chosen = sr;
                        }
                        if (chosen == 255u && !has_c) {
                            for (int k = 0; k < 8; k++) {
                                uint8_t r = CALLER_POOL[k];
                                if ((busy & (1u << r)) == 0u && fits_on(gp_hd, gp_lo_b, gp_hi_b, gp_cnt_b, r, lo, hi)) {
                                    chosen = r;
                                    break;
                                }
                            }
                        }
                        if (chosen == 255u && prologue_sub_idx >= 0) {
                            uint32_t csc = gws.cand_score[c];
                            for (int pass_cs = 0; pass_cs < 2 && chosen == 255u; pass_cs++) {
                                if (pass_cs == 1 && csc < 3u) break; // don't pay 2 stack save/restore ops for 2 cold accesses
                                for (int k = 0; k < 5; k++) {
                                    bool already = (callee_mask & (1u << k)) != 0u;
                                    if ((pass_cs == 0) != already) continue;
                                    uint8_t r = CALLEE_REGS[k];
                                    if ((busy & (1u << r)) == 0u && fits_on(gp_hd, gp_lo_b, gp_hi_b, gp_cnt_b, r, lo, hi)) {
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
                            gws.cand_kind[c]     = ck;
                            gws.cand_reg[c]      = chosen;
                            gws.cand_next_reg[c] = gp_hd[chosen];
                            gp_hd[chosen]        = (int16_t)c;
                            if (lo < gp_lo_b[chosen]) gp_lo_b[chosen] = lo;
                            if (hi > gp_hi_b[chosen]) gp_hi_b[chosen] = hi;
                            gp_cnt_b[chosen]++;
                            link_slot(c);
                            uint8_t eff_pk = (ck == 7u || ck == 9u || ck == 16u) ? 3u : ((ck == 8u || ck == 10u || ck == 14u) ? 1u : ck);
                            if (eff_pk >= 1u && eff_pk <= 3u && (func_raw_gp & (1u << chosen)) == 0u) {
                                if (gp_pk[chosen] == 0u) gp_pk[chosen] = eff_pk;
                                else if (gp_pk[chosen] != eff_pk) gp_pk[chosen] = 255u;
                            } else {
                                gp_pk[chosen] = 255u;
                            }
                        } else if (!has_c && allow_sse && gws.cand_score[c] >= 4u &&
                                   (ck == 1u || ck == 3u ||
                                    ((ck == 2u || ck == 7u || ck == 9u) && (gws.cand_single_entry[c] & 4u) != 0u))) {
                            // GP-to-XMM Scalar Spill Promotion: use idle XMM2..XMM15 (1-cycle MOVQ/MOVD) instead of L1 stack!
                            uint16_t busy_x = gws.cand_busy_xmm[c];
                            for (int k = 0; k < 14; k++) {
                                uint8_t xr = XMM_POOL[k];
                                if ((busy_x & (1u << xr)) == 0u && fits_on(xm_hd, xm_lo_b, xm_hi_b, xm_cnt_b, xr, lo, hi)) {
                                    gws.cand_kind[c]     = (ck == 1u || ck == 2u) ? 13u : 15u;
                                    gws.cand_reg[c]      = xr;
                                    gws.cand_next_reg[c] = xm_hd[xr];
                                    xm_hd[xr]            = (int16_t)c;
                                    if (lo < xm_lo_b[xr]) xm_lo_b[xr] = lo;
                                    if (hi > xm_hi_b[xr]) xm_hi_b[xr] = hi;
                                    xm_cnt_b[xr]++;
                                    used_xmm_spill = 1u;
                                    link_slot(c);
                                    break;
                                }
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
                        if (gp_pk[r] >= 1u && gp_pk[r] <= 3u) {
                            gws.uniform_pk[r] = gp_pk[r];
                            prom_gp_mask |= (1u << r);
                        }
                    }
                }

                any_promoted = __shfl_sync(0xFFFFFFFFu, any_promoted, 0);
                prom_gp_mask = __shfl_sync(0xFFFFFFFFu, prom_gp_mask, 0);
                if (__shfl_sync(0xFFFFFFFFu, used_xmm_spill, 0) != 0u) func_has_xmm = true;
                }
                __syncwarp();

                t_s2rew = ((d_opt_tr || d_sub_tr) && lane == 0) ? clock64() : 0ULL;

                // Step 2D-O2 (32-lane coalesced, O(1) hash+range rewrite of ALL promoted & const-remat accesses!)
                if (any_promoted != 0u) {
                    if (lane == 0u && d_dbg_vars && d_dbg_func_meta) {
                        const DbgFuncMetaGPU& dm = d_dbg_func_meta[jid];
                        for (uint32_t v = 0u; v < dm.var_count; v++) {
                            DbgLocalVar& dv = d_dbg_vars[dm.var_start + v];
                            if (dv.kind != DBG_VAR_STACK_LOCAL && dv.kind != DBG_VAR_PARAM) continue;
                            if (dv.rbp_off >= 0) continue;
                            int sl = ght_find(dv.rbp_off);
                            if (sl < 0) continue;
                            uint16_t head = gws.ht_prom_idx[sl];
                            if (head == 0xFFFFu || gws.cand_next_slot[head] >= 0) continue;
                            uint8_t preg = gws.cand_reg[head];
                            if (preg == 254u && gws.cand_is_const[head] != 0u) {
                                dv.kind      = (uint8_t)DBG_VAR_CONST_VAL;
                                dv.const_val = (int64_t)gws.cand_const_imm[head];
                                dv.reg_dwarf = 0xFFu;
                            } else if (preg < 16u) {
                                uint8_t pk = gws.cand_kind[head];
                                bool is_xmm = (pk == 5u || pk == 6u || pk == 13u || pk == 15u);
                                dv.reg_dwarf = x86_reg_to_dwarf_reg(preg, is_xmm);
                            }
                        }
                    }
                    if (use_fast) {
                        for (uint32_t c = lane; c < ncand; c += 32u) {
                            ws.rew.sm_lohi[c] = (gws.cand_hi[c] << 16) | (gws.cand_lo[c] & 0xFFFFu);
                            ws.rew.sm_nxt[c]  = gws.cand_next_slot[c];
                        }
                        __syncwarp();
                    }
                    int last_sl0 = -1, last_p0 = -1, last_sl1 = -1, last_p1 = -1;
                    uint32_t last_lo0 = 0u, last_hi0 = 0u, last_lo1 = 0u, last_hi1 = 0u;
                    auto find_prom_cand = [&](int sl, uint32_t pc) -> int {
                        if (use_fast) {
                            if (sl == last_sl0 && pc >= last_lo0 && pc <= last_hi0) return last_p0;
                            if (sl == last_sl1 && pc >= last_lo1 && pc <= last_hi1) return last_p1;
                        }
                        uint16_t head = gws.ht_prom_idx[sl];
                        if (head == 0xFFFFu) return -1;
                        if (use_fast) {
                            for (int16_t p = (int16_t)head; p >= 0; p = ws.rew.sm_nxt[p]) {
                                uint32_t lh = ws.rew.sm_lohi[p];
                                uint32_t lo = lh & 0xFFFFu, hi = lh >> 16;
                                if (pc >= lo && pc <= hi) {
                                    if (sl != last_sl0) {
                                        last_sl1 = last_sl0; last_p1 = last_p0; last_lo1 = last_lo0; last_hi1 = last_hi0;
                                    }
                                    last_sl0 = sl; last_p0 = (int)p; last_lo0 = lo; last_hi0 = hi;
                                    return (int)p;
                                }
                            }
                            return -1;
                        }
                        if (gws.cand_next_slot[head] < 0) {
                            return (pc >= gws.cand_lo[head] && pc <= gws.cand_hi[head]) ? (int)head : -1;
                        }
                        for (int16_t p = (int16_t)head; p >= 0; p = gws.cand_next_slot[p]) {
                            if (pc >= gws.cand_lo[p] && pc <= gws.cand_hi[p]) return (int)p;
                        }
                        return -1;
                    };

                    for (uint32_t i = lane; i < n; i += 32u) {
                        IrOp o = ops[i];
                        uint8_t op = o.op;
                        if (op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                        if ((op == IR_MOV_RM64 || op == IR_MOVSXD_RM || op == IR_MOV_RM32 ||
                             op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8 || op == IR_MOVZX_RM16 || op == IR_MOVSX_RM16) &&
                            o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    int pidx = find_prom_cand(sl, i);
                                    if (pidx >= 0) {
                                        uint8_t preg = gws.cand_reg[pidx];
                                        if (preg == 254u) {
                                            uint64_t K = gws.cand_const_imm[pidx];
                                            if (op == IR_MOV_RM64) {
                                                ops[i] = {IR_MOV_RI64, o.r1, 0, o.flags, 0, K};
                                            } else if (op == IR_MOVSXD_RM) {
                                                ops[i] = {IR_MOV_RI64, o.r1, 0, o.flags, 0, (uint64_t)(int64_t)(int32_t)K};
                                            } else if (op == IR_MOV_RM32) {
                                                ops[i] = {IR_MOV_RI32, o.r1, 0, o.flags, 0, (uint64_t)(uint32_t)K};
                                            } else if (op == IR_MOVZX_RM8) {
                                                ops[i] = {IR_MOV_RI32, o.r1, 0, o.flags, 0, (uint64_t)(uint8_t)K};
                                            } else if (op == IR_MOVSX_RM8) {
                                                ops[i] = {IR_MOV_RI64, o.r1, 0, o.flags, 0, (uint64_t)(int64_t)(int8_t)K};
                                            } else if (op == IR_MOVZX_RM16) {
                                                ops[i] = {IR_MOV_RI32, o.r1, 0, o.flags, 0, (uint64_t)(uint16_t)K};
                                            } else {
                                                ops[i] = {IR_MOV_RI64, o.r1, 0, o.flags, 0, (uint64_t)(int64_t)(int16_t)K};
                                            }
                                        } else {
                                            uint8_t pk = gws.cand_kind[pidx];
                                            if (op == IR_MOV_RM64) {
                                                if (pk == 13u) {
                                                    ops[i] = {IR_MOVQ_RX, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOVSXD_RM) {
                                                if (pk == 13u) {
                                                    ops[i] = {IR_MOVQ_RX, o.r1, preg, o.flags, 0, 0};
                                                } else if (pk == 2u) {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOVSXD_RR, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOV_RM32) {
                                                if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_RX, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOVZX_RM8) {
                                                if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_RX, o.r1, preg, o.flags, 0, 0};
                                                } else if (pk == 7u) {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOVZX_RR8, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOVSX_RM8) {
                                                if (pk == 8u) {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOVSX_RR8, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOVZX_RM16) {
                                                if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_RX, o.r1, preg, o.flags, 0, 0};
                                                } else if (pk == 9u) {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR32, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOVZX_RR16, o.r1, preg, o.flags, 0, 0};
                                                }
                                            } else {
                                                // IR_MOVSX_RM16
                                                if (pk == 10u) {
                                                    ops[i] = (o.r1 == preg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR64, o.r1, preg, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOVSX_RR16, o.r1, preg, o.flags, 0, 0};
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8) &&
                                   o.r1 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    int pidx = find_prom_cand(sl, i);
                                    if (pidx >= 0) {
                                        uint8_t preg = gws.cand_reg[pidx];
                                        if (preg == 254u) {
                                            ops[i] = {IR_NOP, 0, 0, o.flags, 0, 0};
                                        } else {
                                            uint8_t pk = gws.cand_kind[pidx];
                                            if (op == IR_MOV_MR64) {
                                                if (pk == 13u) {
                                                    ops[i] = {IR_MOVQ_XR, preg, o.r2, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = (preg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR64, preg, o.r2, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOV_MR32) {
                                                if (pk == 13u) {
                                                    ops[i] = {IR_MOVQ_XR, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_XR, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 2u) {
                                                    ops[i] = {IR_MOVSXD_RR, preg, o.r2, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = {IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                                                }
                                            } else if (op == IR_MOV_MR8) {
                                                if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_XR, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 7u) {
                                                    ops[i] = {IR_MOVZX_RR8, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 8u) {
                                                    ops[i] = {IR_MOVSX_RR8, preg, o.r2, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = (preg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                                                }
                                            } else {
                                                // IR_MOV_MR16
                                                if (pk == 15u) {
                                                    ops[i] = {IR_MOVD_XR, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 9u) {
                                                    ops[i] = {IR_MOVZX_RR16, preg, o.r2, o.flags, 0, 0};
                                                } else if (pk == 10u) {
                                                    ops[i] = {IR_MOVSX_RR16, preg, o.r2, o.flags, 0, 0};
                                                } else {
                                                    ops[i] = (preg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                            : IrOp{IR_MOV_RR32, preg, o.r2, o.flags, 0, 0};
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        } else if ((op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    int pidx = find_prom_cand(sl, i);
                                    if (pidx >= 0) {
                                        uint8_t xreg = gws.cand_reg[pidx];
                                        uint8_t pk   = gws.cand_kind[pidx];
                                        if (pk == 14u) {
                                            ops[i] = {IR_MOVQ_XR, o.r1, xreg, o.flags, 0, 0};
                                        } else if (pk == 16u) {
                                            ops[i] = {IR_MOVD_XR, o.r1, xreg, o.flags, 0, 0};
                                        } else {
                                            uint8_t mop = (op == IR_MOVSD_XM) ? IR_MOVSD_RR : IR_MOVSS_RR;
                                            ops[i] = (o.r1 == xreg) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                    : IrOp{mop, o.r1, xreg, o.flags, 0, 0};
                                        }
                                    }
                                }
                            }
                        } else if ((op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            if (d < 0) {
                                int sl = ght_find(d);
                                if (sl >= 0) {
                                    int pidx = find_prom_cand(sl, i);
                                    if (pidx >= 0) {
                                        uint8_t xreg = gws.cand_reg[pidx];
                                        uint8_t pk   = gws.cand_kind[pidx];
                                        if (pk == 14u) {
                                            ops[i] = {IR_MOVQ_RX, xreg, o.r2, o.flags, 0, 0};
                                        } else if (pk == 16u) {
                                            ops[i] = {IR_MOVD_RX, xreg, o.r2, o.flags, 0, 0};
                                        } else {
                                            uint8_t mop = (op == IR_MOVSD_MX) ? IR_MOVSD_RR : IR_MOVSS_RR;
                                            ops[i] = (xreg == o.r2) ? IrOp{IR_NOP, 0, 0, o.flags, 0, 0}
                                                                    : IrOp{mop, xreg, o.r2, o.flags, 0, 0};
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncwarp();
                }
            }
            // Step 2E-O2: Intra-BB store-to-load & redundant-load forwarding for remaining clean unpromoted slots!
            if (d_sub_tr && lane == 0) st_2e = clock64();
            opt_regalloc_step2e_fwd(ops, n, lane, gws, ht_mask, ht_probe);
        }
        if (d_sub_tr && lane == 0) {
            uint64_t t_s3_pre = clock64();
            uint32_t kclk = (uint32_t)((t_s3_pre - t_all) >> 10);
            if (kclk > atomicMax(&d_sub_tr->max_kclk, kclk)) {
                d_sub_tr->ir_len = n;
                d_sub_tr->n_used = tr_n_used;
                d_sub_tr->n_jmps = tr_n_jmps;
                d_sub_tr->n_back = tr_n_back;
                d_sub_tr->ncand_init = tr_ncand_init;
                d_sub_tr->ncand_final = tr_ncand_final;
                d_sub_tr->bshift = bshift;
                d_sub_tr->num_bkts = num_bkts;
                d_sub_tr->tot_acc = tr_tot_acc;
                d_sub_tr->k_2b   = (uint32_t)((st_2ca  - t_s2lea) >> 10);
                d_sub_tr->k_2ca  = (uint32_t)((st_2ca2 - st_2ca)  >> 10);
                d_sub_tr->k_2ca2 = (uint32_t)((st_2cb  - st_2ca2) >> 10);
                d_sub_tr->k_2cb  = (uint32_t)((st_2cb2 - st_2cb)  >> 10);
                d_sub_tr->k_2cb2_csr = (uint32_t)((st_2cb2_csr - st_2cb2) >> 10);
                d_sub_tr->k_2cb2 = (uint32_t)((st_2cc  - st_2cb2) >> 10);
                d_sub_tr->k_2cc  = (uint32_t)((st_sort - st_2cc)  >> 10);
                d_sub_tr->k_sort = (uint32_t)((st_pack - st_sort) >> 10);
                d_sub_tr->k_pack = (uint32_t)((t_s2rew - st_pack) >> 10);
                d_sub_tr->k_2d   = (uint32_t)((st_2e   - t_s2rew) >> 10);
                d_sub_tr->k_2e   = (uint32_t)((t_s3_pre - st_2e)  >> 10);
                d_sub_tr->k_s3   = 0u;
            }
        }
    }

    uint64_t t_s3 = (d_opt_tr && lane == 0) ? clock64() : 0ULL;

    opt_regalloc_step3_o2(ops, n, lane, ws, gws, func_ret_rdx, func_ret_xmm1, func_has_xmm);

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
    RegAllocWarpScratch* __restrict__ d_warp_scr,
    RaSubTrace* __restrict__ d_sub_tr,
    uint32_t ra_flags,
    DbgLocalVar* __restrict__ d_dbg_vars,
    const DbgFuncMetaGPU* __restrict__ d_dbg_func_meta)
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
        opt_regalloc_warp(jid, lane, ws, gws, d_jobs, d_envs, d_src, d_ir_arena, d_meta, d_opt_tr, d_sub_tr, ra_flags,
                          d_dbg_vars, d_dbg_func_meta);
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
    OptTraceRec* d_opt_tr,
    DbgLocalVar* d_dbg_vars,
    const DbgFuncMetaGPU* d_dbg_func_meta)
{
    if (num_jobs == 0u) return;
    uint32_t blocks = warp_blocks;
    uint32_t max_needed = (num_jobs + 3u) / 4u;
    if (blocks > max_needed) blocks = max_needed;
    if (blocks > 246u) blocks = 246u;
    if (blocks < 1u) blocks = 1u;

    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        cudaMemPool_t pool = nullptr;
        if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool) {
            uint64_t thresh = UINT64_MAX;
            cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
        }
        cudaFuncSetAttribute(k_arch_d_opt_regalloc, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });

    const bool trace_ra = (std::getenv("GPUCC_TRACE_RA") != nullptr);
    const uint32_t ra_flags = (std::getenv("GPUCC_NO_O3_FAST") != nullptr) ? 0u : RA_FL_FAST;

    RaSubTrace* d_sub_tr = nullptr;
    if (trace_ra) {
        CUDA_CHECK(cudaMallocAsync(&d_sub_tr, sizeof(RaSubTrace), 0));
        CUDA_CHECK(cudaMemsetAsync(d_sub_tr, 0, sizeof(RaSubTrace), 0));
    }

    RegAllocWarpScratch* d_scr = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_scr, (size_t)blocks * 4ULL * sizeof(RegAllocWarpScratch), 0));
    k_arch_d_opt_regalloc<<<blocks, 128>>>(
        d_jobs, d_sorted_job_idx, d_envs, d_src, num_jobs, d_next_job, d_ir_arena, d_meta, d_opt_tr, d_scr,
        d_sub_tr, ra_flags, d_dbg_vars, d_dbg_func_meta);
    if (trace_ra) {
        RaSubTrace st{};
        CUDA_CHECK(cudaMemcpy(&st, d_sub_tr, sizeof(RaSubTrace), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFreeAsync(d_sub_tr, 0));
        std::fprintf(stderr,
            "[RA-SUB] fast=%u max=%uK ir=%u used=%u jmps=%u back=%u cand=%u->%u bkt=%u(sh=%u) acc=%u | "
            "2b=%uK 2ca=%uK 2ca2=%uK 2cb=%uK 2cb2=%uK(csr=%uK) 2cc=%uK sort=%uK pack=%uK | 2d=%uK 2e=%uK\n",
            (ra_flags & RA_FL_FAST) ? 1u : 0u, st.max_kclk, st.ir_len, st.n_used, st.n_jmps, st.n_back,
            st.ncand_init, st.ncand_final, st.num_bkts, st.bshift, st.tot_acc,
            st.k_2b, st.k_2ca, st.k_2ca2, st.k_2cb, st.k_2cb2, st.k_2cb2_csr, st.k_2cc, st.k_sort, st.k_pack,
            st.k_2d, st.k_2e);
    }
    CUDA_CHECK(cudaFreeAsync(d_scr, 0));
}

} // namespace arch_d
