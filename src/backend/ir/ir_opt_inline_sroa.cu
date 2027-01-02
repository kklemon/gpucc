#include "backend/ir/ir_opt_inline_sroa.hpp"
#include "backend/ir/ir_loc_util.cuh"
#include "core/x86_defs.hpp"
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace {

static constexpr uint32_t MAX_OPT_IR_OPS        = 20480u;
static constexpr uint32_t MAX_CALLEE_OPS        = 7680u;
static constexpr uint32_t MAX_LIV_BBS           = 256u;
static constexpr uint32_t MAX_WSC_LIV_BBS       = 1024u;
static constexpr uint32_t WARPS_PER_BLOCK       = 4u;
static constexpr uint32_t BLOCK_THREADS         = WARPS_PER_BLOCK * 32u;
static constexpr uint32_t SLOT_HT_CAP           = 256u;
static constexpr uint32_t MAX_CLEAN_SLOTS       = 192u;
static constexpr uint32_t MAX_INLINE_SITES      = 256u;
static constexpr uint32_t MAX_DAG_INLINE_ROUNDS = 6u;

static_assert(MAX_OPT_IR_OPS <= 32000u, "MAX_OPT_IR_OPS must fit int16_t sv_pend_store");

__device__ __forceinline__ uint32_t callee_max_ops_dev(
    uint32_t cfl, const SymRec& sym, uint32_t ccnt, bool nonleaf)
{
    if (cf_is_opt_size(cfl)) {
        return nonleaf ? 32u : 48u;
    }
    uint32_t opt_lvl = cf_opt_level(cfl);
    bool has_always = (sym.pad_sym[0] & SYMF2_ALWAYS_INLINE) != 0u;
    bool has_inl    = (sym.sym_flags & SYMF_INLINE) != 0u;
    if (has_always) {
        return MAX_CALLEE_OPS; // up to 4608 ops (leaf & non-leaf at -O2 and -O3)
    }
    if (opt_lvl >= 3u) {
        // Single-caller LINK_STATIC (`ccnt == 1`): zero .text bloat! Inlines `sqlite3Parser`,
        // `ZSTD_encodeSequences_default`, `ZSTD_compressBlock_doubleFast_*`, `XXH3_*`, etc.
        if (sym.linkage == LINK_STATIC && ccnt == 1u) return 3072u;
        if (has_inl) {
            if (ccnt <= 4u) return 3072u;
            if (ccnt <= 7u) return nonleaf ? 768u : 1280u;
            return nonleaf ? 384u : 640u; // high-fanout helpers (inlines ZSTD_count while staying compact on sqlite3.c)
        }
        // Plain LINK_STATIC (e.g. xxHash under `-DXXH_NO_INLINE_HINTS`)
        if (sym.linkage == LINK_STATIC) {
            if (ccnt <= 2u) return 1536u;
            if (ccnt <= 4u) return 640u;
            return nonleaf ? 160u : 384u;
        }
        return (ccnt <= 2u) ? (nonleaf ? 128u : 192u) : (nonleaf ? 64u : 128u);
    }
    if (has_inl) return nonleaf ? 256u : 512u;
    return nonleaf ? 128u : 192u;
}

static constexpr uint64_t H_MAIN      = fnv1a_cstr("main");
static constexpr uint64_t H_SETJMP    = fnv1a_cstr("setjmp");
static constexpr uint64_t H__SETJMP   = fnv1a_cstr("_setjmp");
static constexpr uint64_t H_SIGSETJMP = fnv1a_cstr("__sigsetjmp");
static constexpr uint64_t H_LONGJMP   = fnv1a_cstr("longjmp");
static constexpr uint64_t H__LONGJMP  = fnv1a_cstr("_longjmp");
static constexpr uint64_t H_SIGLONGJMP= fnv1a_cstr("siglongjmp");
static constexpr uint64_t H_VFORK     = fnv1a_cstr("vfork");
static constexpr uint64_t H_ALLOCA    = fnv1a_cstr("alloca");
static constexpr uint64_t H_BALLOCA   = fnv1a_cstr("__builtin_alloca");
static constexpr uint64_t H_MEMCPY    = fnv1a_cstr("memcpy");
static constexpr uint64_t H_MEMSET    = fnv1a_cstr("memset");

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

__device__ __forceinline__ const char* sym_name_ptr(const TuEnv& env, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names ? (env.synth_names + (off & 0x7FFFFFFFu)) : nullptr;
    if (off & 0x40000000u) return env.pch_src ? (env.pch_src + (off & 0x3FFFFFFFu)) : nullptr;
    return env.wave_src ? (env.wave_src + off) : nullptr;
}

__device__ inline bool sym_names_equal(
    const TuEnv& e1, const SymRec& s1, const TuEnv& e2, const SymRec& s2)
{
    if (s1.name_hash != s2.name_hash || s1.name_len != s2.name_len || s1.name_len == 0u) return false;
    const char* p1 = sym_name_ptr(e1, s1.name_off);
    const char* p2 = sym_name_ptr(e2, s2.name_off);
    if (!p1 || !p2) return false;
    for (uint32_t i = 0u; i < s1.name_len; i++) {
        if (p1[i] != p2[i]) return false;
    }
    return true;
}

__device__ inline int32_t icf_remap_sym_dev(
    const TuEnv& src_env, const TuEnv& dst_env, uint32_t src_sid)
{
    if (src_sid >= src_env.num_syms || !dst_env.sym_hash) return -1;
    const SymRec& ss = src_env.syms[src_sid];
    if (ss.name_len == 0u) return -1;
    uint32_t bkt = (uint32_t)(ss.name_hash & (TU_SYM_HASH_CAP - 1u));
    int32_t cur = dst_env.sym_hash[bkt];
    int steps = 0;
    while (cur >= 0 && (uint32_t)cur < dst_env.num_syms && steps < 64) {
        const SymRec& ds = dst_env.syms[cur];
        if (ds.kind == ss.kind && sym_names_equal(src_env, ss, dst_env, ds)) {
            return cur;
        }
        cur = ds.next_hash;
        steps++;
    }
    return -1;
}

__device__ inline bool lto_type_compat(
    const TuEnv& e1, uint32_t t1, const TuEnv& e2, uint32_t t2, bool is_param)
{
    if (t1 >= e1.max_types || t2 >= e2.max_types) return false;
    const TypeRec& a = e1.types[t1];
    const TypeRec& b = e2.types[t2];
    uint8_t ka = a.kind, kb = b.kind;
    if (is_param) {
        if (ka == TY_ARRAY) ka = TY_PTR;
        if (kb == TY_ARRAY) kb = TY_PTR;
    }
    if (ka == TY_VOID || kb == TY_VOID) return ka == kb;
    if (ka == TY_BOOL || kb == TY_BOOL) return ka == kb;
    if (ka == TY_PTR || kb == TY_PTR)   return ka == kb;
    if (ka == TY_F32 || kb == TY_F32)   return ka == kb;
    if (ka == TY_F64 || kb == TY_F64)   return ka == kb;
    bool a_int = (ka >= TY_I8 && ka <= TY_U64) || ka == TY_ENUM;
    bool b_int = (kb >= TY_I8 && kb <= TY_U64) || kb == TY_ENUM;
    if (a_int && b_int) {
        return a.size == b.size && a.is_unsigned == b.is_unsigned;
    }
    return false;
}

__device__ inline bool lto_sigs_compatible(
    const TuEnv& e1, const SymRec& s1, const TuEnv& e2, const FuncJob& fj2, const SymRec& s2)
{
    if (s1.type_id >= e1.max_types) return false;
    uint32_t t2 = (fj2.type_id != 0u && fj2.type_id < e2.max_types) ? fj2.type_id : s2.type_id;
    if (t2 >= e2.max_types) return false;
    const TypeRec& f1 = e1.types[s1.type_id];
    const TypeRec& f2 = e2.types[t2];
    if (f1.kind != TY_FUNC || f2.kind != TY_FUNC) return false;
    if (f1.is_variadic != 0u || f2.is_variadic != 0u) return false;
    if ((s1.sym_flags & SYMF_HAS_PROTO) == 0u && f1.members_count == 0u) return false;
    if (f1.members_count != f2.members_count) return false;
    if (!lto_type_compat(e1, f1.base, e2, f2.base, false)) return false;
    for (uint32_t i = 0u; i < f1.members_count; i++) {
        if (f1.members_start + i >= e1.max_params || f2.members_start + i >= e2.max_params) return false;
        if (!lto_type_compat(e1, e1.params[f1.members_start + i].type_id,
                             e2, e2.params[f2.members_start + i].type_id, true)) {
            return false;
        }
    }
    return true;
}

struct alignas(16) CalleeInfo {
    uint32_t ir_off;
    uint32_t ir_len;
    uint32_t frame_size;
    int32_t  max_param_end;
    uint8_t  eligible;
    uint8_t  r11_old_rbp;
    uint8_t  has_reloc;
    uint8_t  is_inline_attr;
};

struct CallSiteMatch {
    uint32_t wrap_start;    // `k+0`: `MOV_RR64 R11, RSP`
    uint32_t setup_start;   // first arg-setup instruction (`k+4` if stack_bytes==0 else `k+5`)
    uint32_t call_idx;      // `IR_CALL_SYM`
    uint32_t call_end;      // instruction right after `MOV_RM64 RSP, [RSP+0]`
    int32_t  stack_bytes;   // 0 if register-only call, else >0 (16B-aligned)
    uint32_t callee_jid;
    int32_t  local_base;    // allocated caller frame base for callee `[RBP - d]` -> `[RBP - (local_base + d)]`
    int32_t  arg_base;      // allocated caller frame base for `[RSP + off]` -> `[RBP + (-arg_base + off)]`
};

struct RegPtrProv {
    int32_t  disp;
    uint32_t aux;
    uint8_t  valid;
};

struct PushPtrEntry {
    int32_t  disp;
    uint32_t aux;
    uint32_t push_idx;
    uint8_t  is_ptr;
};

struct FpPushFrame {
    uint32_t sub_idx;
    uint32_t st_idx;
    uint8_t  is_f32;
    int32_t  gp_sp_delta;
    uint16_t xmm_clobbered;
    uint8_t  valid;
};

struct alignas(16) WorkerScratch {
    IrOp          buf[MAX_OPT_IR_OPS];
    uint16_t      idx_map[MAX_OPT_IR_OPS + 1u];
    uint16_t      live_gp[MAX_OPT_IR_OPS + 1u];
    uint16_t      live_xmm[MAX_OPT_IR_OPS + 1u];
    uint8_t       live_fl[MAX_OPT_IR_OPS + 1u];
    uint16_t      op_gu[MAX_OPT_IR_OPS];
    uint16_t      op_gd[MAX_OPT_IR_OPS];
    uint16_t      op_xu[MAX_OPT_IR_OPS];
    uint16_t      op_xd[MAX_OPT_IR_OPS];
    uint8_t       op_fl[MAX_OPT_IR_OPS]; // bit0=writes_flags, bit1=reads_flags, bit2=is_pure_reg_def
    uint16_t      bb_of[MAX_OPT_IR_OPS];
    CallSiteMatch sites[MAX_INLINE_SITES];

    // Wide BB-summary liveness arrays for functions with 256 < num_bbs <= 1024 (avoids 16x serial per-op fallback!)
    uint16_t      wliv_bb_start[MAX_WSC_LIV_BBS];
    uint16_t      wliv_use_gp[MAX_WSC_LIV_BBS];
    uint16_t      wliv_def_gp[MAX_WSC_LIV_BBS];
    uint16_t      wliv_in_gp[MAX_WSC_LIV_BBS];
    uint16_t      wliv_use_xmm[MAX_WSC_LIV_BBS];
    uint16_t      wliv_def_xmm[MAX_WSC_LIV_BBS];
    uint16_t      wliv_in_xmm[MAX_WSC_LIV_BBS];
    uint16_t      wliv_succ0[MAX_WSC_LIV_BBS];
    uint16_t      wliv_succ1[MAX_WSC_LIV_BBS];
    uint8_t       wliv_exit_fl[MAX_WSC_LIV_BBS];
    uint8_t       wliv_fl_bits[MAX_WSC_LIV_BBS];

    // 32-chunk parallel giant-BB backward liveness scratch
    uint16_t      ck_ug[32];
    uint16_t      ck_dg[32];
    uint16_t      ck_ux[32];
    uint16_t      ck_dx[32];
    uint8_t       ck_uf[32];
    uint8_t       ck_df[32];

    // Zero-stack per-warp scratch for S1/S2/S2b/S3 (eliminates 768B thread-local DRAM stack spills!)
    RegPtrProv    reg_p[16];
    PushPtrEntry  pstk[32];
    FpPushFrame   fstk[4];
    uint16_t      cur_reg_gen[32];
    int16_t       reg_slot[32];
    uint16_t      reg_slot_gen[32];
    uint8_t       sv_width[SLOT_HT_CAP];

    // CFG-aware stack-slot backward liveness & DSE bitmasks (192 clean slots = 3 x uint64_t per BB)
    uint64_t      slot_use[MAX_LIV_BBS][3];
    uint64_t      slot_def[MAX_LIV_BBS][3];
    uint64_t      slot_in[MAX_LIV_BBS][3];
    uint64_t      slot_out[MAX_LIV_BBS][3];
    uint8_t       ht_idx_of[SLOT_HT_CAP];
    uint8_t       ht_max_w[SLOT_HT_CAP];
    uint8_t       ht_max_load_w[SLOT_HT_CAP];
    uint32_t      ht_ptr_aux[SLOT_HT_CAP];
    uint64_t      ht_cval[SLOT_HT_CAP];
    uint8_t       ht_cval_ok[SLOT_HT_CAP];
    uint16_t      ht_bb_ep[SLOT_HT_CAP];
    uint8_t       ht_bb_kind[SLOT_HT_CAP];   // 1=ptr, 2=const64, 3=const32
    int32_t       ht_bb_disp[SLOT_HT_CAP];
    uint32_t      ht_bb_aux[SLOT_HT_CAP];
    uint64_t      ht_bb_cval[SLOT_HT_CAP];

    // Local single-BB XMM promotion tracking (192 slots)
    uint16_t      loc_st_idx[MAX_CLEAN_SLOTS];
    uint16_t      loc_min_ld[MAX_CLEAN_SLOTS];
    uint16_t      loc_max_ld[MAX_CLEAN_SLOTS];
    uint8_t       loc_bb[MAX_CLEAN_SLOTS];
    uint8_t       loc_ok[MAX_CLEAN_SLOTS];

    // Step S2d/S2e shadow-slot scalarization scratch (zero GPU stack spills!)
    int32_t       win_disp[32];
    int32_t       win_shadow[32];
    uint16_t      win_cnt[32];
    uint16_t      win_first_lea[32];
    uint8_t       win_w[32];
    uint8_t       win_st[32];
    int32_t       win_lea_d[32];
    int32_t       win_lea_s[32];
    int32_t       win_lea_min_b[32];
    int32_t       win_lea_max_b[32];
    uint8_t       win_lea_tight_ok[32];
    int32_t       iv_rk_lo[16];
    int32_t       iv_rk_hi[16];
    uint8_t       iv_rk_kind[16]; // 0=unknown, 1=range, 2=lea_ptr
    uint8_t       iv_rk_lea[16];
};

// Disjoint-lifetime SMEM overlay for S3 intra-block forwarding state (~3.84 KB/warp, fits under LivBbSmem's 4.6 KB!)
struct SroaFwdSmem {
    uint16_t sv_bb_epoch[SLOT_HT_CAP];
    uint16_t sv_write_gen[SLOT_HT_CAP];
    uint16_t sv_reg_gen[SLOT_HT_CAP];
    uint16_t sv_alias_gen[SLOT_HT_CAP];
    int16_t  sv_alias_slot[SLOT_HT_CAP];
    int16_t  sv_pend_store[SLOT_HT_CAP];
    int8_t   sv_reg[SLOT_HT_CAP];
    uint8_t  sv_width[SLOT_HT_CAP];
    uint16_t cur_reg_gen[32];
    int16_t  reg_slot[32];
    uint16_t reg_slot_gen[32];
    uint16_t gp_xmm_gen[16];
    int8_t   gp_xmm_src[16];
    uint8_t  gp_xmm_w[16];
};

// Disjoint-lifetime SMEM overlay for S2 pointer provenance (~912 B/warp, zero extra SMEM!)
struct SroaPtrSmem {
    uint64_t     reg_cval[16];
    RegPtrProv   reg_p[16];
    PushPtrEntry pstk[32];
    int32_t      reg_b_disp[16];
    uint8_t      reg_b_base[16];
};

// Disjoint-lifetime SMEM overlay for 32-lane BB-summary backward liveness (~4.6 KB/warp)
struct LivBbSmem {
    uint16_t bb_start[MAX_LIV_BBS];
    uint16_t use_gp[MAX_LIV_BBS];
    uint16_t def_gp[MAX_LIV_BBS];
    uint16_t in_gp[MAX_LIV_BBS];
    uint16_t use_xmm[MAX_LIV_BBS];
    uint16_t def_xmm[MAX_LIV_BBS];
    uint16_t in_xmm[MAX_LIV_BBS];
    uint8_t  succ0[MAX_LIV_BBS];
    uint8_t  succ1[MAX_LIV_BBS];
    uint8_t  exit_fl[MAX_LIV_BBS]; // bit0=has_s0, bit1=has_s1, bit2=ret_exit, bit3=all_live_exit
    uint8_t  fl_bits[MAX_LIV_BBS]; // bit0=use_fl, bit1=def_fl, bit2=in_fl
};

// Per-warp SMEM table (~11.4 KB/warp -> ~45.8 KB/block at 4 warps/block -> zero local-memory spills!)
struct SroaWarpSmem {
    int32_t  ht_disp[SLOT_HT_CAP];      // 0 = empty, <0 = negative RBP displacement
    int32_t  ht_ptr_tgt[SLOT_HT_CAP];   // single-write RBP+disp pointer provenance (INT32_MIN = none/invalid)
    uint32_t ht_ls[SLOT_HT_CAP];        // low 16b = load count, high 16b = store count (32-lane atomicAdd!)
    uint32_t ht_meta[SLOT_HT_CAP];      // 32-lane atomicOr: bits0..7=flags, bits8..11=wmask, bits12..15=lwmask
    uint32_t ht_weight[SLOT_HT_CAP];    // loop-weighted score for XMM promotion (32-lane atomicAdd!)
    uint8_t  ht_width[SLOT_HT_CAP];     // 1/2/4/8 consistent width, 255 = mixed/invalid
    uint8_t  ht_flags[SLOT_HT_CAP];     // bit0=escaped/LEA/overlap, bit1=has_load, bit2=has_store, bit3=has_fp, bit4=multi_store
    uint8_t  ht_used[MAX_CLEAN_SLOTS];  // compact list of occupied slot indices (for O(ht_count^2) overlap check)
    int32_t  lea_disp[128];
    int32_t  lea_span[128];
    uint32_t n_leas;
    uint32_t lea_ovf;
    uint32_t ht_count;
    uint32_t ht_ovf;
    uint32_t liv_num_bbs;
    const TuEnv* cur_env;
    union {
        SroaFwdSmem sv;
        SroaPtrSmem ptr;
        LivBbSmem   liv;
    };

    __device__ __forceinline__ uint16_t loads(uint32_t s)  const { return (uint16_t)(ht_ls[s] & 0xFFFFu); }
    __device__ __forceinline__ uint16_t stores(uint32_t s) const { return (uint16_t)(ht_ls[s] >> 16); }
};

static_assert(sizeof(SroaWarpSmem) * WARPS_PER_BLOCK <= 48000u, "SroaWarpSmem must fit 48KB static SMEM");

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
                // NEVER delete ParseIR's volatile/_Atomic sentinel `IR_LEA R11, RBP, slot, size`!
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
                e.gu = 0xFFFFu;
                e.xu = 0xFFFFu;
                e.fl = 2u;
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
            e.gu = 0xFFFFu;
            e.xu = 0xFFFFu;
            e.fl = 3u;
            break;
    }
    return e;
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
    OpEffects e = ir_op_reg_effects_pod(o);
    gp_use          = e.gu;
    gp_def          = e.gd;
    xmm_use         = e.xu;
    xmm_def         = e.xd;
    writes_flags    = (e.fl & 1u) != 0u;
    reads_flags     = (e.fl & 2u) != 0u;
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

__device__ inline uint16_t sroa_call_arg_gp_mask(const TuEnv& env, uint32_t sym_id) {
    static constexpr uint16_t ALL_GP = (uint16_t)((1u << RAX) | (1u << RDI) | (1u << RSI) |
        (1u << RDX) | (1u << RCX) | (1u << R8) | (1u << R9) | (1u << RSP));
    static constexpr uint8_t GP_ARGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
    if (sym_id >= env.num_syms) return ALL_GP;
    const SymRec& sym = env.syms[sym_id];
    if ((sym.sym_flags & SYMF_KR_EMPTY) != 0u || (sym.sym_flags & SYMF_HAS_PROTO) == 0u) return ALL_GP;
    uint32_t tid = sym.type_id;
    if (tid >= env.num_types) return ALL_GP;
    const TypeRec& ft = env.types[tid];
    if (ft.kind != TY_FUNC || ft.is_variadic) return ALL_GP;
    if (ft.members_count > 0u && (env.params == nullptr || ft.members_start + ft.members_count > env.num_params)) {
        return ALL_GP;
    }
    bool has_sret = false;
    if (ft.base < env.num_types) {
        const TypeRec& rt = env.types[ft.base];
        if ((rt.kind == TY_STRUCT || rt.kind == TY_UNION) && rt.size > 16u) has_sret = true;
    }
    uint32_t ngp = has_sret ? 1u : 0u;
    for (uint32_t p = 0u; p < ft.members_count && ngp < 6u; p++) {
        uint32_t ptid = env.params[ft.members_start + p].type_id;
        if (ptid >= env.num_types) return ALL_GP;
        uint8_t pk = env.types[ptid].kind;
        if (pk == TY_VOID || pk == TY_F32 || pk == TY_F64) continue;
        if (pk == TY_STRUCT || pk == TY_UNION || pk == TY_VA_LIST || pk == TY_F80 || pk == TY_I128 || pk == TY_U128) {
            ngp += 2u;
        } else {
            ngp++;
        }
    }
    if (ngp > 6u) ngp = 6u;
    uint16_t m = (uint16_t)(1u << RSP);
    for (uint32_t k = 0u; k < ngp; k++) m |= (uint16_t)(1u << GP_ARGS[k]);
    return m;
}

// Compute exact fixed-point backward liveness `live_in[0..n]`:
// 32-lane parallel Basic-Block Summary Backward Liveness in SMEM (num_bbs <= 256),
// with automatic fallback to per-instruction fixed-point if num_bbs > 256!
// Produces 100% identical per-instruction `wscr.live_gp/xmm/fl[0..n]` masks!
__device__ __noinline__ void compute_exact_liveness(
    const IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr)
{
    static constexpr uint16_t RET_GP =
        (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                   (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
    static constexpr uint16_t RET_XMM = (uint16_t)((1u << XMM0) | (1u << XMM1));

    if (lane == 0u) {
        wscr.live_gp[n]  = RET_GP;
        wscr.live_xmm[n] = RET_XMM;
        wscr.live_fl[n]  = 0u;
    }
    if (n == 0u) {
        __syncwarp();
        return;
    }

    // Step 1: 32-lane parallel per-op register/flag masks + clear temporary BB leader markers (`wscr.live_fl[0..n)`)
    const TuEnv* cenv = sm.cur_env;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        OpEffects ef = ir_op_reg_effects_pod(o);
        if (o.op == IR_CALL_SYM && cenv != nullptr) {
            ef.gu = sroa_call_arg_gp_mask(*cenv, (uint32_t)o.imm);
        }
        wscr.op_gu[i]   = ef.gu;
        wscr.op_gd[i]   = ef.gd;
        wscr.op_xu[i]   = ef.xu;
        wscr.op_xd[i]   = ef.xd;
        wscr.op_fl[i]   = ef.fl;
        wscr.live_fl[i] = (i == 0u) ? 1u : 0u;
    }
    __syncwarp();

    // Step 2: 32-lane parallel BB leader discovery directly from CFG control-flow opcodes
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

    // Step 3: 32-lane warp-ballot BB construction (`bb_start` + `wscr.bb_of[0..n)`)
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
    if (lane == 0u) sm.liv_num_bbs = (num_bbs <= MAX_LIV_BBS) ? num_bbs : 0u;
    __syncwarp();

    if (num_bbs > 0u && num_bbs <= MAX_LIV_BBS) {
        // Step 4: 32-lane parallel per-BB `use`/`def` bitmask summaries + successor edges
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
                    ug |= (uint16_t)(gu & ~dg);
                    dg |= gd;
                    ux |= (uint16_t)(xu & ~dx);
                    dx |= xd;
                    if ((flm & 2u) && !df) uf = 1u;
                    if (flm & 1u) df = 1u;
                }
                sm.liv.use_gp[b]  = ug;
                sm.liv.def_gp[b]  = dg;
                sm.liv.in_gp[b]   = ug;
                sm.liv.use_xmm[b] = ux;
                sm.liv.def_xmm[b] = dx;
                sm.liv.in_xmm[b]  = ux;
                sm.liv.fl_bits[b] = (uint8_t)(uf | (df << 1) | (uf << 2));
            }

            const IrOp lo = ops[be - 1u];
            uint8_t lop = lo.op;
            uint8_t efl = 0u;
            uint8_t s0 = 0u, s1 = 0u;
            if (lop == IR_RET || lop == IR_LEAVE || lop == IR_UD2) {
                efl = 4u;
            } else if (lop == IR_JMP) {
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) { efl = 1u; s0 = (uint8_t)wscr.bb_of[t]; }
                else       { efl = 4u; }
            } else if (lop == IR_JCC) {
                if (b + 1u < num_bbs) { efl |= 1u; s0 = (uint8_t)(b + 1u); }
                else                  { efl |= 4u; }
                uint32_t t = (uint32_t)lo.imm;
                if (t < n) {
                    uint8_t bt = (uint8_t)wscr.bb_of[t];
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
            for (uint32_t b = 0u; b < num_bbs; b++) {
                uint32_t bs = (uint32_t)sm.liv.bb_start[b];
                uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
                if (be - bs <= 128u) continue;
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

        // Step 5: Ultra-fast SMEM-only backward fixed-point over `num_bbs <= 256` basic blocks!
        uint32_t converged_flag = 0u;
        if (lane == 0u) {
            for (uint32_t iter = 0u; iter < 32u; iter++) {
                bool changed = false;
                for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                    uint32_t b = (uint32_t)bi;
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint16_t og = 0u, ox = 0u;
                    uint8_t  of = 0u;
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
                    uint16_t ig = (uint16_t)(sm.liv.use_gp[b]  | (og & ~sm.liv.def_gp[b]));
                    uint16_t ix = (uint16_t)(sm.liv.use_xmm[b] | (ox & ~sm.liv.def_xmm[b]));
                    uint8_t  fb = sm.liv.fl_bits[b];
                    uint8_t  if_ = (uint8_t)((fb & 1u) | ((fb & 2u) ? 0u : of));
                    uint8_t  nfb = (uint8_t)((fb & 3u) | (if_ << 2));
                    if (ig != sm.liv.in_gp[b] || ix != sm.liv.in_xmm[b] || nfb != fb) {
                        sm.liv.in_gp[b]   = ig;
                        sm.liv.in_xmm[b]  = ix;
                        sm.liv.fl_bits[b] = nfb;
                        changed = true;
                    }
                }
                if (!changed) { converged_flag = 1u; break; }
            }
        }
        converged_flag = __shfl_sync(0xFFFFFFFFu, converged_flag, 0);

        // Step 6: Single 32-lane parallel per-BB backward pass to populate exact `wscr.live_*[0..n)`!
        if (!converged_flag) {
            for (uint32_t i = lane; i < n; i += 32u) {
                wscr.live_gp[i]  = 0xFFFFu;
                wscr.live_xmm[i] = 0xFFFFu;
                wscr.live_fl[i]  = 1u;
            }
            if (lane == 0u) {
                wscr.live_gp[n]  = 0xFFFFu;
                wscr.live_xmm[n] = 0xFFFFu;
                wscr.live_fl[n]  = 1u;
            }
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
                for (uint32_t b = 0u; b < num_bbs; b++) {
                    uint32_t bs = (uint32_t)sm.liv.bb_start[b];
                    uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
                    if (be - bs <= 128u) continue;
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
                    // Suffix composition across lanes [lane+1 .. 31] gives exact live-out of chunk `lane`!
                    wscr.ck_ug[lane] = (uint16_t)ug; wscr.ck_dg[lane] = (uint16_t)dg;
                    wscr.ck_ux[lane] = (uint16_t)ux; wscr.ck_dx[lane] = (uint16_t)dx;
                    wscr.ck_uf[lane] = (uint8_t)uf;  wscr.ck_df[lane] = (uint8_t)df;
                    __syncwarp();
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint16_t lg = 0u, lx = 0u; uint8_t lf = 0u;
                    if (efl & 8u) { lg = 0xFFFFu; lx = 0xFFFFu; lf = 1u; }
                    else {
                        if (efl & 4u) { lg = RET_GP; lx = RET_XMM; }
                        if (efl & 1u) { uint8_t s0 = sm.liv.succ0[b]; lg |= sm.liv.in_gp[s0]; lx |= sm.liv.in_xmm[s0]; lf |= (uint8_t)((sm.liv.fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint8_t s1 = sm.liv.succ1[b]; lg |= sm.liv.in_gp[s1]; lx |= sm.liv.in_xmm[s1]; lf |= (uint8_t)((sm.liv.fl_bits[s1] >> 2) & 1u); }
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

    // Wide BB-summary backward liveness (`256 < num_bbs <= 1024`) in `wscr` — 32-lane parallel, avoids 16x serial per-op fallback!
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
            uint8_t efl = 0u;
            uint16_t s0 = 0u, s1 = 0u;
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
            wscr.wliv_exit_fl[b] = efl;
            wscr.wliv_succ0[b]   = s0;
            wscr.wliv_succ1[b]   = s1;
        }
        __syncwarp();
        uint32_t converged_flag = 0u;
        if (lane == 0u) {
            for (uint32_t iter = 0u; iter < 24u; iter++) {
                bool changed = false;
                for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                    uint32_t b = (uint32_t)bi;
                    uint8_t efl = wscr.wliv_exit_fl[b];
                    uint16_t og = 0u, ox = 0u; uint8_t of = 0u;
                    if (efl & 8u) { og = 0xFFFFu; ox = 0xFFFFu; of = 1u; }
                    else {
                        if (efl & 4u) { og = RET_GP; ox = RET_XMM; }
                        if (efl & 1u) { uint16_t s0 = wscr.wliv_succ0[b]; og |= wscr.wliv_in_gp[s0]; ox |= wscr.wliv_in_xmm[s0]; of |= (uint8_t)((wscr.wliv_fl_bits[s0] >> 2) & 1u); }
                        if (efl & 2u) { uint16_t s1 = wscr.wliv_succ1[b]; og |= wscr.wliv_in_gp[s1]; ox |= wscr.wliv_in_xmm[s1]; of |= (uint8_t)((wscr.wliv_fl_bits[s1] >> 2) & 1u); }
                    }
                    uint16_t ig = (uint16_t)(wscr.wliv_use_gp[b]  | (og & ~wscr.wliv_def_gp[b]));
                    uint16_t ix = (uint16_t)(wscr.wliv_use_xmm[b] | (ox & ~wscr.wliv_def_xmm[b]));
                    uint8_t  fb = wscr.wliv_fl_bits[b];
                    uint8_t  if_ = (uint8_t)((fb & 1u) | ((fb & 2u) ? 0u : of));
                    uint8_t  nfb = (uint8_t)((fb & 3u) | (if_ << 2));
                    if (ig != wscr.wliv_in_gp[b] || ix != wscr.wliv_in_xmm[b] || nfb != fb) {
                        wscr.wliv_in_gp[b] = ig; wscr.wliv_in_xmm[b] = ix; wscr.wliv_fl_bits[b] = nfb;
                        changed = true;
                    }
                }
                if (!changed) { converged_flag = 1u; break; }
            }
        }
        converged_flag = __shfl_sync(0xFFFFFFFFu, converged_flag, 0);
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
                    if (efl & 4u) { lg = RET_GP; lx = RET_XMM; }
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

    // Fallback when `num_bbs > MAX_WSC_LIV_BBS` (ultra-rare >1024 BBs): conservative all-live!
    for (uint32_t i = lane; i < n; i += 32u) {
        wscr.live_gp[i]  = 0xFFFFu;
        wscr.live_xmm[i] = 0xFFFFu;
        wscr.live_fl[i]  = 1u;
    }
    if (lane == 0u) {
        wscr.live_gp[n]  = 0xFFFFu;
        wscr.live_xmm[n] = 0xFFFFu;
        wscr.live_fl[n]  = 1u;
    }
    __syncwarp();
}

__device__ __forceinline__ void get_live_out(
    const IrOp* ops, uint32_t i, uint32_t n, const WorkerScratch& wscr,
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
        out_gp  = (t < n) ? wscr.live_gp[t]  : RET_GP;
        out_xmm = (t < n) ? wscr.live_xmm[t] : RET_XMM;
        out_fl  = (t < n) ? wscr.live_fl[t]  : 0u;
    } else if (op == IR_JCC) {
        uint32_t t = (uint32_t)o.imm;
        out_gp  = wscr.live_gp[i + 1u]  | ((t < n) ? wscr.live_gp[t]  : RET_GP);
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

// ============================================================
// Build Negative-[RBP + disp] Slot Table & Exact Byte-Overlap Classification
// ============================================================
__device__ inline int slot_ht_find(const SroaWarpSmem& sm, int32_t d) {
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

__device__ __forceinline__ int slot_ht_find_or_add_parallel(SroaWarpSmem& sm, WorkerScratch& wscr, int32_t d) {
    if (d >= 0) return -1;
    uint32_t h = (((uint32_t)(-d) >> 2) * 2654435761u) & (SLOT_HT_CAP - 1u);
    for (uint32_t step = 0u; step < 32u; step++) {
        uint32_t p = (h + step) & (SLOT_HT_CAP - 1u);
        int32_t cur = sm.ht_disp[p];
        if (cur == d) return (int)p;
        if (cur == 0) {
            int32_t prev = atomicCAS(&sm.ht_disp[p], 0, d);
            if (prev == d) return (int)p;
            if (prev == 0) {
                uint32_t idx = atomicAdd(&sm.ht_count, 1u);
                if (idx < MAX_CLEAN_SLOTS) {
                    sm.ht_used[idx] = (uint8_t)p;
                    wscr.ht_idx_of[p] = (uint8_t)idx;
                } else {
                    atomicOr(&sm.ht_ovf, 1u);
                }
                return (int)p;
            }
        }
    }
    atomicOr(&sm.ht_ovf, 1u);
    return -1;
}

__device__ __noinline__ void classify_rbp_slots(
    const IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr,
    bool compute_loop_weights = false, uint8_t* loop_depth_scr = nullptr)
{
    for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
        sm.ht_disp[s]         = 0;
        sm.ht_ls[s]           = 0u;
        sm.ht_meta[s]         = 0u;
        sm.ht_weight[s]       = 0u;
        sm.ht_ptr_tgt[s]      = (-2147483647 - 1);
        wscr.ht_ptr_aux[s]    = 0u;
        wscr.ht_cval_ok[s]    = 0u;
        wscr.ht_bb_ep[s]      = 0u;
        wscr.ht_idx_of[s]     = 255u;
    }
    if (compute_loop_weights && loop_depth_scr) {
        for (uint32_t i = lane; i < n; i += 32u) loop_depth_scr[i] = 0u;
    }
    if (lane == 0u) {
        sm.n_leas   = 0u;
        sm.lea_ovf  = 0u;
        sm.ht_count = 0u;
        sm.ht_ovf   = 0u;
    }
    __syncwarp();

    if (compute_loop_weights && loop_depth_scr && lane == 0u) {
        for (uint32_t i = 0u; i < n; i++) {
            uint8_t op = ops[i].op;
            if (op == IR_JMP || op == IR_JCC) {
                uint32_t tgt = (uint32_t)ops[i].imm;
                if (tgt <= i && i < MAX_OPT_IR_OPS) {
                    for (uint32_t k = tgt; k <= i; k++) {
                        if (loop_depth_scr[k] < 4u) loop_depth_scr[k]++;
                    }
                }
            }
        }
    }
    __syncwarp();

    // Full 32-lane SMEM-parallel slot classification (eliminates lane-0 serial hash probing!)
    for (uint32_t base = 0u; base < n; base += 32u) {
        uint32_t i = base + lane;
        bool is_lea = false;
        if (i < n) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (op != IR_NOP && (o.flags & 0x30u) == 0u &&
                (o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) {
                int32_t d = (int32_t)(int64_t)o.imm;
                if (op == IR_LEA && o.r2 == RBP) {
                    is_lea = true;
                } else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) {
                    int s = slot_ht_find_or_add_parallel(sm, wscr, d);
                    if (s >= 0) atomicOr(&sm.ht_meta[s], 1u | 2u | 4u | (15u << 8) | (8u << 12));
                } else {
                    uint8_t w = 0u; bool is_xmm = false;
                    if (o.r2 == RBP && is_mem_load_op(op, w, is_xmm)) {
                        int s = slot_ht_find_or_add_parallel(sm, wscr, d);
                        if (s >= 0) {
                            uint32_t wbit = (w == 8u) ? 8u : (w == 4u ? 4u : (w == 2u ? 2u : 1u));
                            atomicOr(&sm.ht_meta[s], 2u | (is_xmm ? 8u : 0u) | (wbit << 8) | (wbit << 12));
                            atomicAdd(&sm.ht_ls[s], 1u);
                            if (compute_loop_weights) {
                                uint8_t ld = loop_depth_scr ? loop_depth_scr[i] : 0u;
                                uint32_t inc = (ld >= 2u) ? 256u : (ld == 1u ? 16u : 1u);
                                atomicAdd(&sm.ht_weight[s], inc);
                            }
                        }
                    } else if (o.r1 == RBP && is_mem_store_op(op, w, is_xmm)) {
                        int s = slot_ht_find_or_add_parallel(sm, wscr, d);
                        if (s >= 0) {
                            uint32_t wbit = (w == 8u) ? 8u : (w == 4u ? 4u : (w == 2u ? 2u : 1u));
                            atomicOr(&sm.ht_meta[s], 4u | (is_xmm ? 8u : 0u) | (wbit << 8));
                            atomicAdd(&sm.ht_ls[s], 1u << 16);
                            if (compute_loop_weights) {
                                uint8_t ld = loop_depth_scr ? loop_depth_scr[i] : 0u;
                                uint32_t inc = (ld >= 2u) ? 256u : (ld == 1u ? 16u : 1u);
                                atomicAdd(&sm.ht_weight[s], inc);
                            }
                        }
                    }
                }
            }
        }
        uint32_t m_lea = __ballot_sync(0xFFFFFFFFu, is_lea);
        if (m_lea != 0u && lane == 0u) {
            while (m_lea) {
                int b = __ffs(m_lea) - 1;
                m_lea &= (m_lea - 1u);
                const IrOp o = ops[base + (uint32_t)b];
                int32_t d  = (int32_t)(int64_t)o.imm;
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
            }
        }
    }
    __syncwarp();
    if (lane == 0u && sm.ht_count > MAX_CLEAN_SLOTS) {
        sm.ht_count = MAX_CLEAN_SLOTS;
        sm.ht_ovf = 1u;
    }
    __syncwarp();

    // Decode packed `ht_meta` into `ht_width`, `ht_flags`, `ht_max_w`, `ht_max_load_w` in 32-lane parallel
    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        uint32_t meta = sm.ht_meta[s];
        uint32_t wmask = (meta >> 8) & 15u;
        uint32_t lmask = (meta >> 12) & 15u;
        uint8_t fl = (uint8_t)(meta & 15u);
        if ((sm.ht_ls[s] >> 16) >= 2u) fl |= 16u;
        uint8_t wd = 0u, max_w = 8u, max_lw = 0u;
        if (wmask != 0u) {
            if ((wmask & (wmask - 1u)) == 0u) {
                wd = (uint8_t)(1u << (__ffs((int)wmask) - 1));
                max_w = wd;
            } else {
                wd = 255u;
                fl |= 32u;
                max_w = (uint8_t)(1u << (31 - __clz(wmask)));
            }
        }
        if (lmask != 0u) max_lw = (uint8_t)(1u << (31 - __clz(lmask)));
        if (fl & 1u) { wd = 255u; max_w = 8u; max_lw = 8u; sm.ht_ls[s] = 0xFFFFFFFFu; }
        sm.ht_width[s]        = wd;
        sm.ht_flags[s]        = fl;
        wscr.ht_max_w[s]      = max_w;
        wscr.ht_max_load_w[s] = max_lw;
    }
    __syncwarp();

    // 32-lane parallel byte-interval overlap check against ALL LEAs & ALL other accessed stack slots (`O(ht_count^2)`)!
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        int32_t cd = sm.ht_disp[s];
        if (cd >= 0) continue;
        int32_t cw = (wscr.ht_max_w[s] >= 1u && wscr.ht_max_w[s] <= 8u) ? (int32_t)wscr.ht_max_w[s] : 8;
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
                int32_t ow = (wscr.ht_max_w[t] >= 1u && wscr.ht_max_w[t] <= 8u) ? (int32_t)wscr.ht_max_w[t] : 8;
                if (cd < od + ow && od < cd + cw) { esc = true; break; }
            }
        }
        if (esc) sm.ht_flags[s] |= 1u;
    }
    __syncwarp();
}

// Fast 32-lane parallel SMEM recount of `ht_ls` (loads/stores) for existing RBP slots without rebuilding hash table or O(N^2) overlap!
__device__ __noinline__ void recount_rbp_slot_uses(
    const IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm)
{
    if (sm.ht_ovf != 0u || sm.ht_count == 0u) return;
    uint32_t hc = sm.ht_count;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        if ((sm.ht_flags[s] & 1u) == 0u) sm.ht_ls[s] = 0u;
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
            if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) atomicAdd(&sm.ht_ls[s], 1u);
        } else if (o.r1 == RBP && is_mem_store_op(o.op, w, is_xmm)) {
            int s = slot_ht_find(sm, d);
            if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) atomicAdd(&sm.ht_ls[s], 1u << 16);
        }
    }
    __syncwarp();
}

// ============================================================
// Step S2: Intra-Block Stack-Pointer Provenance + PUSH/POP Addr Stack + Single-Write `sret` Slot Forwarding
// ============================================================
__device__ __noinline__ bool run_step_s2_ptr_forward(
    IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr, bool& out_slots_fresh)
{
    uint32_t my_lea_rbp = 0u, my_lea_sib = 0u;
    uint32_t my_first_lea = n;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_LEA && o.r2 == RBP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r1 != R11) {
            my_lea_rbp = 1u;
            if (i < my_first_lea) my_first_lea = i;
        } else if (o.op == IR_LEA_SIB) {
            my_lea_sib = 1u;
        }
    }
    bool has_lea_rbp = (__any_sync(0xFFFFFFFFu, my_lea_rbp != 0u) != 0);
    bool has_lea_sib = (__any_sync(0xFFFFFFFFu, my_lea_sib != 0u) != 0);
    if (!has_lea_rbp && !has_lea_sib) { out_slots_fresh = false; return false; }

    for (int off = 16; off > 0; off >>= 1) {
        uint32_t other = __shfl_xor_sync(0xFFFFFFFFu, my_first_lea, off);
        if (other < my_first_lea) my_first_lea = other;
    }
    uint32_t scan_start = has_lea_sib ? 0u : my_first_lea;

    if (has_lea_rbp) {
        classify_rbp_slots(ops, n, lane, sm, wscr, false);
        out_slots_fresh = true;
    } else {
        out_slots_fresh = false;
    }

    uint32_t my_sret_cand = 0u;
    if (has_lea_rbp && sm.ht_ovf == 0u) {
        uint32_t hc = sm.ht_count;
        for (uint32_t idx = lane; idx < hc; idx += 32u) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            if ((sm.ht_flags[s] & (1u | 32u)) == 0u &&
                (sm.ht_width[s] == 8u || sm.ht_width[s] == 4u) && sm.stores(s) == 1u) {
                my_sret_cand = 1u;
                break;
            }
        }
    }
    bool has_sret_cand = (__any_sync(0xFFFFFFFFu, my_sret_cand != 0u) != 0);
    bool has_clean_slots = has_lea_rbp && sm.ht_ovf == 0u && sm.ht_count > 0u;
    if (has_clean_slots) scan_start = 0u;

    for (uint32_t i = scan_start + lane; i < n; i += 32u) {
        OpEffects ef = ir_op_reg_effects_pod(ops[i]);
        wscr.op_gu[i] = ef.gu;
        wscr.op_gd[i] = ef.gd;
    }

    uint32_t did_change = 0u;
    if (lane == 0u) {
        RegPtrProv* reg_p = sm.ptr.reg_p;
        uint16_t reg_p_mask = 0u;
        auto clear_regs = [&]() {
            if (reg_p_mask != 0u) {
                #pragma unroll
                for (int r = 0; r < 16; r++) reg_p[r].valid = 0u;
                reg_p_mask = 0u;
            }
        };
        #pragma unroll
        for (int r = 0; r < 16; r++) reg_p[r] = {0, 0u, 0u};

        auto derive_sub_aux = [](uint32_t base_aux, int32_t delta) -> uint32_t {
            if (base_aux == 0u || delta < 0) return 0u;
            return ((uint32_t)delta < base_aux) ? (base_aux - (uint32_t)delta) : 0u;
        };

        uint16_t found_sret_slot = 0u;
        uint16_t found_cval_slot = 0u;
        uint16_t bb_ep           = 1u;
        uint16_t bb_slot_active  = 0u;
        PushPtrEntry* pstk = sm.ptr.pstk;
        int psp = 0;
        clear_regs();

        // SMEM-resident constant-index & base-register pointer tracking (ZERO local-memory stack spills!)
        uint64_t* reg_cval   = sm.ptr.reg_cval;
        uint16_t  reg_cvalid = 0u;
        uint8_t*  reg_b_base = sm.ptr.reg_b_base;
        int32_t*  reg_b_disp = sm.ptr.reg_b_disp;
        uint16_t  reg_b_mask = 0u;

        auto kill_reg_bc = [&](uint8_t r) {
            uint16_t rb = (uint16_t)(1u << r);
            reg_cvalid &= (uint16_t)~rb;
            reg_b_mask &= (uint16_t)~rb;
            if (reg_b_mask != 0u) {
                uint16_t bm = reg_b_mask;
                while (bm != 0u) {
                    int k = __ffs((uint32_t)bm) - 1;
                    bm &= (uint16_t)(bm - 1u);
                    if (reg_b_base[k] == r) reg_b_mask &= (uint16_t)~(1u << k);
                }
            }
        };

        auto reset_bb = [&]() {
            clear_regs();
            psp = 0;
            reg_cvalid = 0u;
            reg_b_mask = 0u;
            if (bb_slot_active) {
                bb_slot_active = 0u;
                if (++bb_ep == 0u) {
                    for (uint32_t s = 0u; s < SLOT_HT_CAP; s++) wscr.ht_bb_ep[s] = 0u;
                    bb_ep = 1u;
                }
            }
        };

        for (uint32_t i = scan_start; i < n; i++) {
            IrOp o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) reset_bb();
            if (op == IR_NOP) continue;

            // Fast integer constant tracking for constant-index `IR_LEA_SIB` folding
            if ((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                kill_reg_bc(o.r1);
                reg_cval[o.r1] = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                reg_cvalid |= (uint16_t)(1u << o.r1);
                continue;
            }
            if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                kill_reg_bc(o.r1);
                reg_cval[o.r1] = 0ULL;
                reg_cvalid |= (uint16_t)(1u << o.r1);
                continue;
            }
            if ((op == IR_MOVSXD_RR || op == IR_MOVZX_RR8 || op == IR_MOVZX_RR16 ||
                 op == IR_MOVSX_RR8 || op == IR_MOVSX_RR16) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP &&
                (reg_cvalid & (1u << o.r2)) != 0u) {
                uint64_t cv = reg_cval[o.r2];
                if      (op == IR_MOVSXD_RR)   cv = (uint64_t)(int64_t)(int32_t)cv;
                else if (op == IR_MOVZX_RR8)   cv = (uint64_t)(uint8_t)cv;
                else if (op == IR_MOVZX_RR16)  cv = (uint64_t)(uint16_t)cv;
                else if (op == IR_MOVSX_RR8)   cv = (uint64_t)(int64_t)(int8_t)cv;
                else                           cv = (uint64_t)(int64_t)(int16_t)cv;
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                kill_reg_bc(o.r1);
                reg_cval[o.r1] = cv;
                reg_cvalid |= (uint16_t)(1u << o.r1);
                continue;
            }
            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64 || op == IR_SHL_I64 ||
                 op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_SHL_I32) &&
                o.r1 < 16u && o.r1 != RSP && o.r1 != RBP &&
                (reg_p_mask & (1u << o.r1)) == 0u && (reg_cvalid & (1u << o.r1)) != 0u) {
                uint64_t cv = reg_cval[o.r1];
                if      (op == IR_ADD_RI64) cv = cv + (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
                else if (op == IR_SUB_RI64) cv = cv - (uint64_t)(int64_t)(int32_t)(int64_t)o.imm;
                else if (op == IR_SHL_I64)  cv = cv << (o.r2 & 63u);
                else if (op == IR_ADD_RI32) cv = (uint64_t)(uint32_t)((uint32_t)cv + (uint32_t)o.imm);
                else if (op == IR_SUB_RI32) cv = (uint64_t)(uint32_t)((uint32_t)cv - (uint32_t)o.imm);
                else                        cv = (uint64_t)(uint32_t)((uint32_t)cv << (o.r2 & 31u));
                kill_reg_bc(o.r1);
                reg_cval[o.r1] = cv;
                reg_cvalid |= (uint16_t)(1u << o.r1);
                continue;
            }
            if ((op == IR_IMUL_RRI64 || op == IR_IMUL_RRI32) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP &&
                (reg_cvalid & (1u << o.r2)) != 0u) {
                uint64_t cv = (op == IR_IMUL_RRI64)
                    ? (uint64_t)((int64_t)reg_cval[o.r2] * (int64_t)(int32_t)(int64_t)o.imm)
                    : (uint64_t)(uint32_t)((int32_t)reg_cval[o.r2] * (int32_t)(int64_t)o.imm);
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                kill_reg_bc(o.r1);
                reg_cval[o.r1] = cv;
                reg_cvalid |= (uint16_t)(1u << o.r1);
                continue;
            }
            if ((op == IR_ADD_RR64 || op == IR_SUB_RR64) &&
                o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                bool r1p = (reg_p_mask & (1u << o.r1)) != 0u;
                bool r2p = (reg_p_mask & (1u << o.r2)) != 0u;
                bool r1c = (reg_cvalid & (1u << o.r1)) != 0u;
                bool r2c = (reg_cvalid & (1u << o.r2)) != 0u;
                if (r1p && r2c) {
                    int64_t delta = (op == IR_ADD_RR64) ? (int64_t)reg_cval[o.r2] : -(int64_t)reg_cval[o.r2];
                    int64_t nd64 = (int64_t)reg_p[o.r1].disp + delta;
                    if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                        uint32_t naux = (delta >= 0 && delta <= 0x40000000LL) ? derive_sub_aux(reg_p[o.r1].aux, (int32_t)delta) : 0u;
                        kill_reg_bc(o.r1);
                        if (o.r1 != R11) {
                            reg_p[o.r1] = {(int32_t)nd64, naux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                        } else {
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                        }
                        continue;
                    }
                } else if (op == IR_ADD_RR64 && r2p && r1c) {
                    int64_t delta = (int64_t)reg_cval[o.r1];
                    int64_t nd64 = (int64_t)reg_p[o.r2].disp + delta;
                    if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                        uint32_t naux = (delta >= 0 && delta <= 0x40000000LL) ? derive_sub_aux(reg_p[o.r2].aux, (int32_t)delta) : 0u;
                        kill_reg_bc(o.r1);
                        if (o.r1 != R11) {
                            reg_p[o.r1] = {(int32_t)nd64, naux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                        } else {
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                        }
                        continue;
                    }
                } else if (r1c && r2c) {
                    uint64_t cv = (op == IR_ADD_RR64) ? (reg_cval[o.r1] + reg_cval[o.r2]) : (reg_cval[o.r1] - reg_cval[o.r2]);
                    reg_p[o.r1].valid = 0u;
                    reg_p_mask &= (uint16_t)~(1u << o.r1);
                    kill_reg_bc(o.r1);
                    reg_cval[o.r1] = cv;
                    reg_cvalid |= (uint16_t)(1u << o.r1);
                    continue;
                }
            }

            // Fold `IR_LEA_SIB dst, [base + CONST*(1<<scale) + disp]` -> `IR_LEA dst, [base + off]`!
            if (op == IR_LEA_SIB && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP) {
                uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                uint8_t sc    = (uint8_t)((o.aux >> 8) & 3u);
                if (o.r2 < 16u && o.r2 != RSP && idx_r < 16u && (reg_cvalid & (1u << idx_r)) != 0u) {
                    int64_t off64 = (int64_t)(int32_t)(int64_t)o.imm + (int64_t)(reg_cval[idx_r] << sc);
                    uint8_t eff_base = o.r2;
                    uint32_t eff_aux = 0u;
                    if (eff_base != RBP && (reg_p_mask & (1u << eff_base)) != 0u) {
                        off64 += (int64_t)reg_p[eff_base].disp;
                        eff_aux = (off64 >= (int64_t)reg_p[eff_base].disp)
                                      ? derive_sub_aux(reg_p[eff_base].aux, (int32_t)(off64 - (int64_t)reg_p[eff_base].disp))
                                      : 0u;
                        eff_base = RBP;
                    } else if (eff_base != RBP && (reg_b_mask & (1u << eff_base)) != 0u) {
                        off64 += (int64_t)reg_b_disp[eff_base];
                        eff_base = reg_b_base[eff_base];
                    }
                    if (off64 >= -2147483648LL && off64 <= 2147483647LL) {
                        int32_t off32 = (int32_t)off64;
                        ops[i] = {IR_LEA, o.r1, eff_base, (uint8_t)(o.flags & 1u), eff_aux, (uint64_t)(int64_t)off32};
                        did_change = 1u;
                        kill_reg_bc(o.r1);
                        if (eff_base == RBP) {
                            if (o.r1 != R11) {
                                reg_p[o.r1] = {off32, eff_aux, 1u};
                                reg_p_mask |= (uint16_t)(1u << o.r1);
                            } else {
                                reg_p[o.r1].valid = 0u;
                                reg_p_mask &= (uint16_t)~(1u << o.r1);
                            }
                        } else {
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                            if (eff_base != o.r1) {
                                reg_b_base[o.r1] = eff_base;
                                reg_b_disp[o.r1] = off32;
                                reg_b_mask |= (uint16_t)(1u << o.r1);
                            }
                        }
                        continue;
                    }
                }
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                kill_reg_bc(o.r1);
                continue;
            }

            // Ultra-fast skip when NO register holds a stack/base pointer or constant, push stack is empty, and no slots tracked!
            if (reg_p_mask == 0u && reg_b_mask == 0u && psp == 0 && reg_cvalid == 0u && !found_sret_slot && !found_cval_slot && !bb_slot_active) {
                if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r2 != 255u) {
                    kill_reg_bc(o.r1);
                    if (o.r2 == RBP) {
                        if (o.r1 != R11) {
                            reg_p[o.r1] = {(int32_t)(int64_t)o.imm, o.aux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                        }
                    } else if (o.r2 < 16u && o.r2 != RSP && o.r2 != o.r1) {
                        reg_b_base[o.r1] = o.r2;
                        reg_b_disp[o.r1] = (int32_t)(int64_t)o.imm;
                        reg_b_mask |= (uint16_t)(1u << o.r1);
                    }
                }
                continue;
            }

            if (op == IR_PUSH && o.r1 < 16u) {
                if (o.r1 == RSP) {
                    psp = 0;
                    continue;
                }
                PushPtrEntry ent = (reg_p_mask & (1u << o.r1))
                    ? PushPtrEntry{reg_p[o.r1].disp, reg_p[o.r1].aux, i, 1u}
                    : PushPtrEntry{0, 0u, i, 0u};
                if (psp < 32) {
                    pstk[psp++] = ent;
                } else {
                    for (int k = 0; k < 31; k++) pstk[k] = pstk[k + 1];
                    pstk[31] = ent;
                }
                continue;
            }
            if (op == IR_POP && o.r1 < 16u) {
                if (o.r1 == RSP || o.r1 == RBP) {
                    psp = 0;
                    reg_p[o.r1].valid = 0u;
                    reg_p_mask &= (uint16_t)~(1u << o.r1);
                    kill_reg_bc(o.r1);
                    continue;
                }
                kill_reg_bc(o.r1);
                if (psp > 0) {
                    PushPtrEntry top = pstk[--psp];
                    if (top.is_ptr == 1u) {
                        ops[top.push_idx].op = IR_NOP;
                        ops[i] = {IR_LEA, o.r1, RBP, o.flags, top.aux, (uint64_t)(int64_t)top.disp};
                        reg_p[o.r1] = {top.disp, top.aux, 1u};
                        reg_p_mask |= (uint16_t)(1u << o.r1);
                        did_change = 1u;
                        continue;
                    }
                }
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                continue;
            }

            if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r2 != 255u) {
                if (o.r2 == RSP) psp = 0;
                if (o.r2 == RBP) {
                    kill_reg_bc(o.r1);
                    // Preserve ParseIR volatile/_Atomic sentinel `IR_LEA R11, RBP`
                    if (o.r1 != R11) {
                        reg_p[o.r1] = {(int32_t)(int64_t)o.imm, o.aux, 1u};
                        reg_p_mask |= (uint16_t)(1u << o.r1);
                    } else {
                        reg_p[o.r1].valid = 0u;
                        reg_p_mask &= (uint16_t)~(1u << o.r1);
                    }
                    continue;
                }
                if (o.r2 < 16u && (reg_p_mask & (1u << o.r2))) {
                    int32_t off = (int32_t)(int64_t)o.imm;
                    int64_t nd64 = (int64_t)reg_p[o.r2].disp + (int64_t)off;
                    if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                        int32_t nd = (int32_t)nd64;
                        uint32_t naux = o.aux ? o.aux : derive_sub_aux(reg_p[o.r2].aux, off);
                        if (o.r1 != R11 && nd < 0 && (off == 0 || naux > 0u)) {
                            o.r2  = RBP;
                            o.aux = naux;
                            o.imm = (uint64_t)(int64_t)nd;
                            ops[i] = o;
                            did_change = 1u;
                        }
                        kill_reg_bc(o.r1);
                        if (o.r1 != R11) {
                            reg_p[o.r1] = {nd, naux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                        } else {
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                        }
                        continue;
                    }
                }
                if (o.r2 < 16u && o.r2 != RSP) {
                    uint8_t eb = o.r2;
                    int64_t ed = (int64_t)(int32_t)(int64_t)o.imm;
                    if (reg_b_mask & (1u << o.r2)) {
                        ed += (int64_t)reg_b_disp[o.r2];
                        eb = reg_b_base[o.r2];
                    }
                    kill_reg_bc(o.r1);
                    reg_p[o.r1].valid = 0u;
                    reg_p_mask &= (uint16_t)~(1u << o.r1);
                    if (eb != o.r1 && ed >= -2147483648LL && ed <= 2147483647LL) {
                        reg_b_base[o.r1] = eb;
                        reg_b_disp[o.r1] = (int32_t)ed;
                        reg_b_mask |= (uint16_t)(1u << o.r1);
                    }
                    continue;
                }
                kill_reg_bc(o.r1);
                reg_p[o.r1].valid = 0u;
                reg_p_mask &= (uint16_t)~(1u << o.r1);
                continue;
            }

            if ((op == IR_MOV_RR64 || op == IR_MOV_RR32) && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                if (o.r2 == RSP) psp = 0;
                uint64_t cv = (op == IR_MOV_RR32) ? (uint64_t)(uint32_t)reg_cval[o.r2] : reg_cval[o.r2];
                bool cv_ok = (reg_cvalid & (1u << o.r2)) != 0u;
                uint8_t bb = reg_b_base[o.r2];
                int32_t bd = reg_b_disp[o.r2];
                bool bb_ok = (op == IR_MOV_RR64) && ((reg_b_mask & (1u << o.r2)) != 0u);
                kill_reg_bc(o.r1);
                if (cv_ok) { reg_cval[o.r1] = cv; reg_cvalid |= (uint16_t)(1u << o.r1); }
                if (bb_ok && bb != o.r1) { reg_b_base[o.r1] = bb; reg_b_disp[o.r1] = bd; reg_b_mask |= (uint16_t)(1u << o.r1); }
                if (op == IR_MOV_RR64) {
                    if ((reg_p_mask & (1u << o.r2)) != 0u && reg_p[o.r2].valid == 2u &&
                        reg_p[o.r2].disp < 0 && reg_p[o.r2].aux > 0u && o.r1 != R11) {
                        int32_t nd = reg_p[o.r2].disp;
                        uint32_t naux = reg_p[o.r2].aux;
                        ops[i] = {IR_LEA, o.r1, RBP, (uint8_t)(o.flags & 1u), naux, (uint64_t)(int64_t)nd};
                        reg_p[o.r1] = {nd, naux, 1u};
                        reg_p_mask |= (uint16_t)(1u << o.r1);
                        did_change = 1u;
                    } else {
                        reg_p[o.r1] = reg_p[o.r2];
                        if (reg_p_mask & (1u << o.r2)) reg_p_mask |= (uint16_t)(1u << o.r1);
                        else                           reg_p_mask &= (uint16_t)~(1u << o.r1);
                    }
                } else {
                    reg_p[o.r1].valid = 0u;
                    reg_p_mask &= (uint16_t)~(1u << o.r1);
                }
                continue;
            }

            if ((op == IR_ADD_RI64 || op == IR_SUB_RI64) && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && (reg_p_mask & (1u << o.r1))) {
                int64_t delta = (op == IR_ADD_RI64) ? (int64_t)(int32_t)(int64_t)o.imm : -(int64_t)(int32_t)(int64_t)o.imm;
                int64_t nd64 = (int64_t)reg_p[o.r1].disp + delta;
                if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                    int32_t nd = (int32_t)nd64;
                    uint32_t naux = (delta >= 0 && delta <= 0x40000000LL) ? derive_sub_aux(reg_p[o.r1].aux, (int32_t)delta) : 0u;
                    kill_reg_bc(o.r1);
                    reg_p[o.r1] = {nd, naux, (uint8_t)((delta != 0LL) ? 2u : (uint32_t)reg_p[o.r1].valid)};
                    continue;
                }
            }

            uint8_t mw = 0u;
            bool is_xmm = false;
            if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, is_xmm)) {
                if (op == IR_MOV_RM64 && o.r2 == RSP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && psp > 0) {
                    int64_t off64 = (int64_t)o.imm;
                    if (off64 >= 0 && (off64 & 7LL) == 0LL && (off64 >> 3) < (int64_t)psp) {
                        int idx = psp - 1 - (int)(off64 >> 3);
                        if (pstk[idx].is_ptr == 1u) {
                            ops[i] = {IR_LEA, o.r1, RBP, o.flags, pstk[idx].aux, (uint64_t)(int64_t)pstk[idx].disp};
                            kill_reg_bc(o.r1);
                            reg_p[o.r1] = {pstk[idx].disp, pstk[idx].aux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                            did_change = 1u;
                            continue;
                        }
                    }
                }
                if (o.r2 != RBP && o.r2 < 16u && (reg_p_mask & (1u << o.r2))) {
                    int32_t nd = reg_p[o.r2].disp + (int32_t)(int64_t)o.imm;
                    o.r2  = RBP;
                    o.imm = (uint64_t)(int64_t)nd;
                    ops[i] = o;
                    did_change = 1u;
                } else if (o.r2 != RBP && o.r2 < 16u && (reg_b_mask & (1u << o.r2))) {
                    int64_t nd64 = (int64_t)reg_b_disp[o.r2] + (int64_t)(int32_t)(int64_t)o.imm;
                    if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                        o.r2  = reg_b_base[o.r2];
                        o.imm = (uint64_t)(int64_t)(int32_t)nd64;
                        ops[i] = o;
                        did_change = 1u;
                    }
                }
                if (o.r2 == RSP || (!is_xmm && o.r1 == RSP)) {
                    psp = 0;
                }
                if (bb_slot_active && o.r2 == RBP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && sm.ht_ovf == 0u &&
                    (op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM)) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0 && wscr.ht_bb_ep[s] == bb_ep) {
                        uint8_t bk = wscr.ht_bb_kind[s];
                        if (bk == 1u && op == IR_MOV_RM64 && o.r1 != R11) {
                            int32_t td = wscr.ht_bb_disp[s];
                            uint32_t taux = wscr.ht_bb_aux[s];
                            ops[i] = {IR_LEA, o.r1, RBP, o.flags, taux, (uint64_t)(int64_t)td};
                            kill_reg_bc(o.r1);
                            reg_p[o.r1] = {td, taux, 1u};
                            reg_p_mask |= (uint16_t)(1u << o.r1);
                            did_change = 1u;
                            continue;
                        } else if ((bk == 2u && op == IR_MOV_RM64) ||
                                   (bk == 3u && (op == IR_MOV_RM32 || op == IR_MOVSXD_RM))) {
                            uint64_t cv = wscr.ht_bb_cval[s];
                            if (op == IR_MOVSXD_RM) cv = (uint64_t)(int64_t)(int32_t)cv;
                            uint8_t rop = (op == IR_MOV_RM32) ? IR_MOV_RI32 : IR_MOV_RI64;
                            ops[i] = {rop, o.r1, 0u, (uint8_t)(o.flags & 1u), 0u, cv};
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                            kill_reg_bc(o.r1);
                            reg_cval[o.r1] = cv;
                            reg_cvalid |= (uint16_t)(1u << o.r1);
                            did_change = 1u;
                            continue;
                        }
                    }
                }
                if (found_sret_slot && op == IR_MOV_RM64 && o.r2 == RBP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r1 != R11 && sm.ht_ovf == 0u) {
                    int32_t sd = (int32_t)(int64_t)o.imm;
                    int s = slot_ht_find(sm, sd);
                    if (s >= 0 && sm.ht_ptr_tgt[s] != (-2147483647 - 1)) {
                        int32_t td = sm.ht_ptr_tgt[s];
                        uint32_t taux = wscr.ht_ptr_aux[s];
                        ops[i] = {IR_LEA, o.r1, RBP, o.flags, taux, (uint64_t)(int64_t)td};
                        kill_reg_bc(o.r1);
                        reg_p[o.r1] = {td, taux, 1u};
                        reg_p_mask |= (uint16_t)(1u << o.r1);
                        did_change = 1u;
                        continue;
                    }
                }
                if (found_cval_slot && (op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM) &&
                    o.r2 == RBP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && sm.ht_ovf == 0u) {
                    int32_t sd = (int32_t)(int64_t)o.imm;
                    int s = slot_ht_find(sm, sd);
                    if (s >= 0 && wscr.ht_cval_ok[s] != 0u) {
                        uint8_t cw = wscr.ht_cval_ok[s];
                        if ((op == IR_MOV_RM64 && cw == 8u) ||
                            ((op == IR_MOV_RM32 || op == IR_MOVSXD_RM) && cw == 4u)) {
                            uint64_t cv = wscr.ht_cval[s];
                            if (op == IR_MOVSXD_RM) cv = (uint64_t)(int64_t)(int32_t)cv;
                            uint8_t rop = (op == IR_MOV_RM32) ? IR_MOV_RI32 : IR_MOV_RI64;
                            ops[i] = {rop, o.r1, 0u, (uint8_t)(o.flags & 1u), 0u, cv};
                            reg_p[o.r1].valid = 0u;
                            reg_p_mask &= (uint16_t)~(1u << o.r1);
                            kill_reg_bc(o.r1);
                            reg_cval[o.r1] = cv;
                            reg_cvalid |= (uint16_t)(1u << o.r1);
                            did_change = 1u;
                            continue;
                        }
                    }
                }
                if (!is_xmm && o.r1 < 16u) {
                    reg_p[o.r1].valid = 0u;
                    reg_p_mask &= (uint16_t)~(1u << o.r1);
                    kill_reg_bc(o.r1);
                }
                continue;
            }

            if ((o.flags & 0x30u) == 0u && is_mem_store_op(op, mw, is_xmm)) {
                if (has_clean_slots && o.r1 == RBP) {
                    int32_t sd = (int32_t)(int64_t)o.imm;
                    int s = slot_ht_find(sm, sd);
                    if (s >= 0) {
                        bool is_clean = ((sm.ht_flags[s] & (1u | 32u)) == 0u);
                        if (is_clean && op == IR_MOV_MR64 && sm.ht_width[s] == 8u &&
                            o.r2 < 16u && (reg_p_mask & (1u << o.r2)) != 0u && reg_p[o.r2].disp < 0) {
                            wscr.ht_bb_ep[s]   = bb_ep;
                            wscr.ht_bb_kind[s] = 1u;
                            wscr.ht_bb_disp[s] = reg_p[o.r2].disp;
                            wscr.ht_bb_aux[s]  = reg_p[o.r2].aux;
                            bb_slot_active     = 1u;
                            if (has_sret_cand && sm.stores(s) == 1u) {
                                sm.ht_ptr_tgt[s]   = reg_p[o.r2].disp;
                                wscr.ht_ptr_aux[s] = reg_p[o.r2].aux;
                                found_sret_slot    = 1u;
                            }
                        } else if (is_clean && (op == IR_MOV_MR64 || op == IR_MOV_MR32) &&
                                   o.r2 < 16u && (reg_cvalid & (1u << o.r2)) != 0u &&
                                   sm.ht_width[s] == ((op == IR_MOV_MR64) ? 8u : 4u)) {
                            uint8_t sw = (op == IR_MOV_MR64) ? 8u : 4u;
                            uint64_t cv = (sw == 4u) ? (uint64_t)(uint32_t)reg_cval[o.r2] : reg_cval[o.r2];
                            wscr.ht_bb_ep[s]   = bb_ep;
                            wscr.ht_bb_kind[s] = (sw == 8u) ? 2u : 3u;
                            wscr.ht_bb_cval[s] = cv;
                            bb_slot_active     = 1u;
                            if (has_sret_cand && sm.stores(s) == 1u) {
                                wscr.ht_cval[s]    = cv;
                                wscr.ht_cval_ok[s] = sw;
                                found_cval_slot    = 1u;
                            }
                        } else if (bb_slot_active) {
                            wscr.ht_bb_ep[s] = 0u;
                        }
                    }
                }
                if (o.r1 != RBP && o.r1 < 16u && (reg_p_mask & (1u << o.r1))) {
                    int32_t nd = reg_p[o.r1].disp + (int32_t)(int64_t)o.imm;
                    o.r1  = RBP;
                    o.imm = (uint64_t)(int64_t)nd;
                    ops[i] = o;
                    did_change = 1u;
                } else if (o.r1 != RBP && o.r1 < 16u && (reg_b_mask & (1u << o.r1))) {
                    int64_t nd64 = (int64_t)reg_b_disp[o.r1] + (int64_t)(int32_t)(int64_t)o.imm;
                    if (nd64 >= -2147483648LL && nd64 <= 2147483647LL) {
                        o.r1  = reg_b_base[o.r1];
                        o.imm = (uint64_t)(int64_t)(int32_t)nd64;
                        ops[i] = o;
                        did_change = 1u;
                    }
                }
                if (o.r1 == RSP || (!is_xmm && o.r2 == RSP)) psp = 0;
                continue;
            }

            if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && (o.flags & 0x30u) == 0u) {
                if (o.r2 != RBP && o.r2 < 16u && (reg_p_mask & (1u << o.r2))) {
                    int32_t nd = reg_p[o.r2].disp + (int32_t)(int64_t)o.imm;
                    o.r2  = RBP;
                    o.imm = (uint64_t)(int64_t)nd;
                    ops[i] = o;
                    did_change = 1u;
                }
                if (bb_slot_active && o.r2 == RBP && sm.ht_ovf == 0u) {
                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                    if (s >= 0) wscr.ht_bb_ep[s] = 0u;
                }
            }

            if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
                op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                reset_bb();
                continue;
            }

            uint16_t gu = wscr.op_gu[i];
            uint16_t gd = wscr.op_gd[i];
            if ((gu | gd) & (1u << RSP)) {
                psp = 0;
            }
            uint16_t kill_m = (uint16_t)(gd & reg_p_mask);
            reg_p_mask &= (uint16_t)~kill_m;
            while (kill_m != 0u) {
                int b = __ffs((uint32_t)kill_m) - 1;
                kill_m &= (uint16_t)(kill_m - 1u);
                reg_p[b].valid = 0u;
            }
            uint16_t kill_bc = gd;
            while (kill_bc != 0u) {
                int b = __ffs((uint32_t)kill_bc) - 1;
                kill_bc &= (uint16_t)(kill_bc - 1u);
                kill_reg_bc((uint8_t)b);
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, did_change, 0) != 0u);
}

// ============================================================
// Step S1: Unroll Small Fixed-Size `IR_REP_MOVSB` (1..64 bytes) -> Scalar 8/4/2/1-Byte Field Copies
// Rotates across up to 3 dead scratch regs ({R10, R9, R8}) so multi-field structs (e.g. 24B Vec3) stay live in regs for S3!
// ============================================================
__device__ inline uint32_t emit_scalar_copy_chunks(
    IrOp* dst_arr, uint32_t pos, uint8_t s_base, int32_t s_disp, uint8_t d_base, int32_t d_disp,
    uint32_t sz, uint8_t first_flags, uint16_t live_out_gp)
{
    uint8_t sc[3] = {R10, R10, R10};
    uint32_t n_sc = 0u;
    const uint8_t cands[8] = {R10, R11, R9, R8, RDX, RCX, RSI, RDI};
    for (int k = 0; k < 8 && n_sc < 3u; k++) {
        uint8_t r = cands[k];
        if (r != s_base && r != d_base && (live_out_gp & (1u << r)) == 0u) {
            sc[n_sc++] = r;
        }
    }
    if (n_sc == 0u) { sc[0] = R10; n_sc = 1u; }

    uint32_t off = 0u;
    uint32_t rem = sz;
    uint32_t ci  = 0u;
    uint8_t fl = first_flags & 1u;
    while (rem >= 8u) {
        uint8_t sr = sc[ci % n_sc]; ci++;
        dst_arr[pos++] = {IR_MOV_RM64, sr, s_base, fl, 0u, (uint64_t)(int64_t)(s_disp + (int32_t)off)};
        fl = 0u;
        dst_arr[pos++] = {IR_MOV_MR64, d_base, sr, 0u, 0u, (uint64_t)(int64_t)(d_disp + (int32_t)off)};
        off += 8u; rem -= 8u;
    }
    if (rem >= 4u) {
        uint8_t sr = sc[ci % n_sc]; ci++;
        dst_arr[pos++] = {IR_MOV_RM32, sr, s_base, fl, 0u, (uint64_t)(int64_t)(s_disp + (int32_t)off)};
        fl = 0u;
        dst_arr[pos++] = {IR_MOV_MR32, d_base, sr, 0u, 0u, (uint64_t)(int64_t)(d_disp + (int32_t)off)};
        off += 4u; rem -= 4u;
    }
    if (rem >= 2u) {
        uint8_t sr = sc[ci % n_sc]; ci++;
        dst_arr[pos++] = {IR_MOVZX_RM16, sr, s_base, fl, 0u, (uint64_t)(int64_t)(s_disp + (int32_t)off)};
        fl = 0u;
        dst_arr[pos++] = {IR_MOV_MR16, d_base, sr, 0u, 0u, (uint64_t)(int64_t)(d_disp + (int32_t)off)};
        off += 2u; rem -= 2u;
    }
    if (rem >= 1u) {
        uint8_t sr = sc[ci % n_sc];
        dst_arr[pos++] = {IR_MOVZX_RM8, sr, s_base, fl, 0u, (uint64_t)(int64_t)(s_disp + (int32_t)off)};
        fl = 0u;
        dst_arr[pos++] = {IR_MOV_MR8, d_base, sr, 0u, 0u, (uint64_t)(int64_t)(d_disp + (int32_t)off)};
    }
    return pos;
}

__device__ inline uint32_t count_copy_chunks(uint32_t sz) {
    return (sz >> 3) + ((sz >> 2) & 1u) + ((sz >> 1) & 1u) + (sz & 1u);
}

// Unrolls both 10-op `emit_store_slow` wrappers and unwrapped `IR_REP_MOVSB` (e.g. `sret` returns).
// Returns updated `n` (and may update `io_ops` & `fm` if arena expansion was needed for >5-chunk unwrapped copies).
__device__ __noinline__ uint32_t run_step_s1_unroll_rep_movsb(
    IrOp*& io_ops, uint32_t n, uint32_t lane,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, WorkerScratch& wscr, bool& out_changed,
    uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = fm.ir_off;
    uint32_t new_n = n;
    uint32_t did_expand = 0u;
    out_changed = false;

    if (lane == 0u) {
        RegPtrProv* reg_p = wscr.reg_p;
        int64_t     rcx_const = -1;
        auto clear_st = [&]() {
            #pragma unroll
            for (int r = 0; r < 16; r++) reg_p[r] = {0, 0u, 0u};
            rcx_const = -1;
        };
        clear_st();

        uint32_t out_p = 0u;
        bool overflow = false;
        IrOp* ops = io_ops;

        for (uint32_t i = 0u; i < n; ) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) clear_st();

            // 1. Check 10-op `emit_store_slow` wrapper:
            //    i+0: PUSH RDI; i+1: PUSH RSI; i+2: PUSH RCX; i+3: MOV_RR64 RSI, src_r;
            //    i+4: LEA RDI, dst_b, dst_d; i+5: MOV_RI64/32 RCX, sz; i+6: REP_MOVSB;
            //    i+7: POP RCX; i+8: POP RSI; i+9: POP RDI
            if (op == IR_PUSH && o.r1 == RDI && i + 9u < n &&
                !(ops[i+1].flags & 1u) && !(ops[i+2].flags & 1u) && !(ops[i+3].flags & 1u) &&
                !(ops[i+4].flags & 1u) && !(ops[i+5].flags & 1u) && !(ops[i+6].flags & 1u) &&
                !(ops[i+7].flags & 1u) && !(ops[i+8].flags & 1u) && !(ops[i+9].flags & 1u) &&
                ops[i+1].op == IR_PUSH && ops[i+1].r1 == RSI &&
                ops[i+2].op == IR_PUSH && ops[i+2].r1 == RCX &&
                ops[i+3].op == IR_MOV_RR64 && ops[i+3].r1 == RSI &&
                ops[i+4].op == IR_LEA && ops[i+4].r1 == RDI && ops[i+4].r2 != 255u &&
                (ops[i+5].op == IR_MOV_RI64 || ops[i+5].op == IR_MOV_RI32) && ops[i+5].r1 == RCX &&
                ops[i+6].op == IR_REP_MOVSB &&
                ops[i+7].op == IR_POP && ops[i+7].r1 == RCX &&
                ops[i+8].op == IR_POP && ops[i+8].r1 == RSI &&
                ops[i+9].op == IR_POP && ops[i+9].r1 == RDI)
            {
                uint8_t  src_r = ops[i+3].r2;
                uint8_t  dst_b = ops[i+4].r2;
                int32_t  dst_d = (int32_t)(int64_t)ops[i+4].imm;
                uint64_t sz64  = (ops[i+5].op == IR_MOV_RI32) ? (uint64_t)(uint32_t)ops[i+5].imm : ops[i+5].imm;
                uint16_t og9, ox9; uint8_t ofl9;
                get_live_out(ops, i + 9u, n, wscr, og9, ox9, ofl9);

                if (sz64 >= 1ULL && sz64 <= 64ULL &&
                    src_r < 16u && src_r != RSP &&
                    dst_b < 16u && dst_b != RSP && dst_b != RSI)
                {
                    uint32_t sz = (uint32_t)sz64;
                    bool src_rbp = (src_r == RBP) || (reg_p[src_r].valid != 0u);
                    int32_t s_disp = (src_r == RBP) ? 0 : (reg_p[src_r].valid ? reg_p[src_r].disp : 0);
                    bool dst_rbp = (dst_b == RBP) || (reg_p[dst_b].valid != 0u);
                    int32_t d_disp = (dst_b == RBP) ? dst_d : (reg_p[dst_b].valid ? (reg_p[dst_b].disp + dst_d) : dst_d);
                    uint8_t sb = src_rbp ? RBP : src_r;
                    uint8_t db = dst_rbp ? RBP : dst_b;

                    bool has_dead_sc = false;
                    const uint8_t cands[8] = {R10, R11, R9, R8, RDX, RCX, RSI, RDI};
                    for (int ck = 0; ck < 8; ck++) {
                        uint8_t r = cands[ck];
                        if (r != sb && r != db && (og9 & (1u << r)) == 0u) { has_dead_sc = true; break; }
                    }

                    // Local forward liveness fallback when global CFG liveness saturated (>1024 BBs, e.g. Lua `luaV_execute`!)
                    uint16_t eff_og9 = og9;
                    bool need_push_pop = false;
                    uint8_t pp_sr = R10;
                    if (!has_dead_sc && og9 == 0xFFFFu) {
                        static constexpr uint16_t RET_GP_LOC =
                            (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                                       (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
                        uint16_t seen_use = 0u, seen_def = 0u;
                        uint32_t lk = i + 10u, lsteps = 0u, lhops = 0u;
                        while (lk < n && lsteps < 96u) {
                            const IrOp ko = ops[lk];
                            if (ko.op == IR_NOP) { lk++; continue; }
                            if (ko.op == IR_JMP) {
                                uint32_t t = (uint32_t)ko.imm;
                                if (t < n && lhops < 2u) { lk = t; lhops++; continue; }
                                seen_use |= (uint16_t)~seen_def;
                                break;
                            }
                            if (ko.op == IR_RET || ko.op == IR_LEAVE || ko.op == IR_UD2) {
                                seen_use |= (uint16_t)(RET_GP_LOC & ~seen_def);
                                seen_def = 0xFFFFu;
                                break;
                            }
                            if (ko.op == IR_JCC || ko.op == IR_CALL_R64 || ko.op == IR_INLINE_ASM || ko.op == IR_RAW_BYTES) {
                                seen_use |= (uint16_t)~seen_def;
                                break;
                            }
                            seen_use |= (uint16_t)(wscr.op_gu[lk] & ~seen_def);
                            seen_def |= wscr.op_gd[lk];
                            lk++;
                            lsteps++;
                        }
                        uint16_t dead_m = (uint16_t)(seen_def & ~seen_use);
                        eff_og9 = (uint16_t)~dead_m;
                        for (int ck = 0; ck < 8; ck++) {
                            uint8_t r = cands[ck];
                            if (r != sb && r != db && (eff_og9 & (1u << r)) == 0u) { has_dead_sc = true; break; }
                        }
                        if (!has_dead_sc && sz <= 32u) {
                            for (int ck = 0; ck < 8; ck++) {
                                uint8_t r = cands[ck];
                                if (r != sb && r != db) { pp_sr = r; need_push_pop = true; has_dead_sc = true; break; }
                            }
                        }
                    }

                    bool ok_alias = false;
                    bool self_copy = false;
                    if (src_rbp && dst_rbp) {
                        if (s_disp == d_disp) { ok_alias = true; self_copy = true; }
                        else if (s_disp + (int32_t)sz <= d_disp || d_disp + (int32_t)sz <= s_disp) ok_alias = true;
                    } else {
                        // C99 §6.5.16.1p3: struct/union assignment is either disjoint or exact overlap (`src == dst`)!
                        ok_alias = true;
                    }

                    if (ok_alias && (self_copy || has_dead_sc)) {
                        uint32_t nops_emit = self_copy ? 0u : (2u * count_copy_chunks(sz) + (need_push_pop ? 2u : 0u));
                        if (out_p + (nops_emit > 0u ? nops_emit : 1u) < MAX_OPT_IR_OPS) {
                            for (uint32_t k = 0u; k < 10u; k++) wscr.idx_map[i + k] = (uint16_t)out_p;
                            if (self_copy) {
                                wscr.buf[out_p++] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            } else if (need_push_pop) {
                                int32_t sd = src_rbp ? s_disp : 0;
                                int32_t dd = d_disp;
                                wscr.buf[out_p++] = {IR_PUSH, pp_sr, 0u, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                                out_p = emit_scalar_copy_chunks(wscr.buf, out_p, sb, sd, db, dd, sz, 0u, (uint16_t)~(1u << pp_sr));
                                wscr.buf[out_p++] = {IR_POP, pp_sr, 0u, 0u, 0u, 0ULL};
                            } else {
                                int32_t sd = src_rbp ? s_disp : 0;
                                int32_t dd = d_disp;
                                if (nops_emit > 10u) did_expand = 1u;
                                out_p = emit_scalar_copy_chunks(wscr.buf, out_p, sb, sd, db, dd, sz, o.flags, eff_og9);
                            }
                            if (nops_emit != 10u) did_expand = 1u; // use remapped buffer whenever length changed!
                            i += 10u;
                            continue;
                        }
                    }
                }
            }

            // 2. Check unwrapped `IR_REP_MOVSB` (e.g. `sret` return copy or `fc_local_decl.cuh` struct init)
            if (op == IR_REP_MOVSB && rcx_const >= 1 && rcx_const <= 64) {
                uint16_t og, ox; uint8_t ofl;
                get_live_out(ops, i, n, wscr, og, ox, ofl);
                constexpr uint16_t DEAD_MASK = (uint16_t)((1u << RDI) | (1u << RSI) | (1u << RCX) | (1u << R10));
                if ((og & DEAD_MASK) == 0u) {
                    uint32_t sz = (uint32_t)rcx_const;
                    bool src_rbp = (reg_p[RSI].valid != 0u);
                    int32_t s_disp = src_rbp ? reg_p[RSI].disp : 0;
                    bool dst_rbp = (reg_p[RDI].valid != 0u);
                    int32_t d_disp = dst_rbp ? reg_p[RDI].disp : 0;

                    bool ok_alias = false;
                    bool self_copy = false;
                    if (src_rbp && dst_rbp) {
                        if (s_disp == d_disp) { ok_alias = true; self_copy = true; }
                        else if (s_disp + (int32_t)sz <= d_disp || d_disp + (int32_t)sz <= s_disp) ok_alias = true;
                    } else if (src_rbp || dst_rbp || sz <= 8u) {
                        ok_alias = true;
                    }

                    if (ok_alias) {
                        uint32_t nops_emit = self_copy ? 1u : (2u * count_copy_chunks(sz));
                        if (out_p + nops_emit < MAX_OPT_IR_OPS) {
                            wscr.idx_map[i] = (uint16_t)out_p;
                            if (self_copy) {
                                wscr.buf[out_p++] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            } else {
                                uint8_t sb = src_rbp ? RBP : RSI;
                                int32_t sd = src_rbp ? s_disp : 0;
                                uint8_t db = dst_rbp ? RBP : RDI;
                                int32_t dd = dst_rbp ? d_disp : 0;
                                out_p = emit_scalar_copy_chunks(wscr.buf, out_p, sb, sd, db, dd, sz, o.flags, og);
                            }
                            did_expand = 1u;
                            clear_st();
                            i++;
                            continue;
                        }
                    }
                }
            }

            // Normal instruction: maintain `reg_p` and `rcx_const`, copy 1-to-1 into `wscr.buf`
            if (out_p >= MAX_OPT_IR_OPS) { overflow = true; break; }
            wscr.idx_map[i] = (uint16_t)out_p;
            wscr.buf[out_p++] = o;

            if (op == IR_LEA && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r2 != 255u) {
                if (o.r2 == RBP && o.r1 != R11) reg_p[o.r1] = {(int32_t)(int64_t)o.imm, o.aux, 1u};
                else if (o.r2 < 16u && reg_p[o.r2].valid) reg_p[o.r1] = {reg_p[o.r2].disp + (int32_t)(int64_t)o.imm, 0u, 1u};
                else reg_p[o.r1].valid = 0u;
                if (o.r1 == RCX) rcx_const = -1;
            } else if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                reg_p[o.r1] = reg_p[o.r2];
                if (o.r1 == RCX && o.r2 != RCX) rcx_const = -1;
            } else if ((op == IR_MOV_RI64 || op == IR_MOV_RI32) && o.r1 == RCX) {
                reg_p[RCX].valid = 0u;
                uint64_t cv = (op == IR_MOV_RI32) ? (uint64_t)(uint32_t)o.imm : o.imm;
                rcx_const = (cv <= 4096ULL) ? (int64_t)cv : -1;
            } else if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
                       op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                clear_st();
            } else {
                uint16_t gd = wscr.op_gd[i];
                if (gd & (1u << RCX)) rcx_const = -1;
                while (gd != 0u) {
                    int b = __ffs((uint32_t)gd) - 1;
                    gd &= (uint16_t)(gd - 1u);
                    reg_p[b].valid = 0u;
                }
            }
            i++;
        }

        if (overflow) {
            did_expand = 0u;
        } else if (did_expand != 0u) {
            wscr.idx_map[n] = (uint16_t)out_p;
            // Remap all jump targets in `wscr.buf[0..out_p)`
            for (uint32_t k = 0u; k < out_p; k++) {
                uint8_t kop = wscr.buf[k].op;
                if (kop == IR_JMP || kop == IR_JCC || (kop == IR_LEA && wscr.buf[k].r2 == 255u)) {
                    uint32_t t = (uint32_t)wscr.buf[k].imm;
                    uint32_t nt = (t <= n) ? (uint32_t)wscr.idx_map[t] : out_p;
                    if (nt >= out_p) nt = out_p - 1u;
                    wscr.buf[k].imm = (uint64_t)nt;
                }
            }
            if (out_p <= n) {
                new_n = out_p;
            } else {
                uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
                if (alloc_off + out_p <= ir_arena_cap) {
                    fm.ir_off = alloc_off;
                    io_ops    = d_ir_arena + alloc_off;
                    new_n     = out_p;
                } else {
                    did_expand = 0u;
                }
            }
        }
    }

    did_expand = __shfl_sync(0xFFFFFFFFu, did_expand, 0);
    if (did_expand != 0u) {
        out_changed = true;
        new_n = __shfl_sync(0xFFFFFFFFu, new_n, 0);
        uintptr_t ptr_u = ((uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops >> 32), 0) << 32) |
                          (uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops & 0xFFFFFFFFULL), 0);
        io_ops = (IrOp*)ptr_u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            io_ops[k] = wscr.buf[k];
        }
        if (lane == 0u) fm.ir_len = new_n;
        __syncwarp();
        if (d_ir_loc) {
            uint32_t dst_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + dst_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_n, wscr.idx_map, lane);
        }
        return new_n;
    }
    return n;
}

// ============================================================
// Step S2b: Nested FP `[RSP]` Binary-Op Push/Pop Elimination (`SUB RSP,8; MOVSD_MX [RSP],xs ... MOVSD_XM xd,[RSP]; ADD RSP,8`)
// ============================================================
__device__ __noinline__ bool run_step_s2b_fp_rsp_elim(
    IrOp* ops, uint32_t n, uint32_t lane, WorkerScratch& wscr)
{
    uint32_t did_change = 0u;
    if (lane == 0u) {
        FpPushFrame* fstk = wscr.fstk;
        int fsp = 0;
        auto reset_fp = [&]() { fsp = 0; };

        for (uint32_t i = 0u; i < n; i++) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (o.flags & 1u) reset_fp();
            if (op == IR_NOP) continue;

            // Match `SUB_RI64 RSP, 8` immediately followed by `MOVSD_MX / MOVSS_MX [RSP + 0], xs`
            if (op == IR_SUB_RI64 && o.r1 == RSP && (int64_t)o.imm == 8LL &&
                i + 1u < n && !(ops[i + 1u].flags & 1u) && (ops[i + 1u].flags & 0x30u) == 0u &&
                (ops[i + 1u].op == IR_MOVSD_MX || ops[i + 1u].op == IR_MOVSS_MX) &&
                ops[i + 1u].r1 == RSP && (int64_t)ops[i + 1u].imm == 0LL)
            {
                if (fsp < 4) {
                    fstk[fsp++] = {i, i + 1u, (uint8_t)(ops[i + 1u].op == IR_MOVSS_MX ? 1u : 0u), 0, 0u, 1u};
                    i++; // skip st_idx
                    continue;
                } else {
                    reset_fp();
                    continue;
                }
            }

            // Match `MOVSD_XM / MOVSS_XM xd, [RSP + 0]` immediately followed by `ADD_RI64 RSP, 8`
            if (fsp > 0 && (o.flags & 0x30u) == 0u &&
                (op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RSP && (int64_t)o.imm == 0LL &&
                i + 1u < n && !(ops[i + 1u].flags & 1u) &&
                ops[i + 1u].op == IR_ADD_RI64 && ops[i + 1u].r1 == RSP && (int64_t)ops[i + 1u].imm == 8LL)
            {
                FpPushFrame fr = fstk[--fsp];
                uint8_t is_f32 = (op == IR_MOVSS_XM) ? 1u : 0u;
                uint16_t og, ox; uint8_t ofl;
                get_live_out(ops, i + 1u, n, wscr, og, ox, ofl);
                if (fr.valid && fr.gp_sp_delta == 0 && fr.is_f32 == is_f32 && ofl == 0u) {
                    uint8_t xs = ops[fr.st_idx].r2;
                    uint8_t xd = o.r1;
                    // Pick scratch XMM: prefer `xd` itself if `xd` was never touched inside `(st_idx, i)` and not live at `st_idx`!
                    uint16_t live_at_st = wscr.live_xmm[fr.st_idx + 1u];
                    int scratch_x = -1;
                    if ((fr.xmm_clobbered & (1u << xd)) == 0u && (live_at_st & (1u << xd)) == 0u) {
                        scratch_x = (int)xd;
                    } else {
                        for (int cand = (int)XMM2; cand <= (int)XMM7; cand++) {
                            if ((fr.xmm_clobbered & (1u << cand)) == 0u &&
                                (live_at_st & (1u << cand)) == 0u &&
                                (ox & (1u << cand)) == 0u) {
                                scratch_x = cand;
                                break;
                            }
                        }
                    }
                    if (scratch_x >= 0) {
                        uint8_t sx = (uint8_t)scratch_x;
                        uint8_t rr_op = is_f32 ? IR_MOVSS_RR : IR_MOVSD_RR;
                        // Preserve any branch-target bit from `sub_idx` on `st_idx`
                        uint8_t st_fl = (uint8_t)((ops[fr.sub_idx].flags & 1u) | (ops[fr.st_idx].flags & 1u));
                        ops[fr.sub_idx].op = IR_NOP;
                        ops[fr.sub_idx].flags &= ~1u;
                        ops[fr.st_idx] = {rr_op, sx, xs, st_fl, 0u, 0ULL};
                        if (sx == xd) {
                            ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        } else {
                            ops[i] = {rr_op, xd, sx, o.flags, 0u, 0ULL};
                        }
                        ops[i + 1u].op = IR_NOP;
                        did_change = 1u;
                        // Record `sx` and `xd` in any enclosing outer FP frames!
                        for (int k = 0; k < fsp; k++) {
                            fstk[k].xmm_clobbered |= (uint16_t)((1u << sx) | (1u << xd));
                        }
                        i++; // skip `ADD RSP, 8`
                        continue;
                    }
                }
                // Could not eliminate this level; invalidate enclosing levels that relied on RSP offset
                reset_fp();
                i++;
                continue;
            }

            if (fsp > 0) {
                if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
                    op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM || op == IR_RAW_BYTES) {
                    reset_fp();
                    continue;
                }
                uint16_t gu = wscr.op_gu[i];
                uint16_t gd = wscr.op_gd[i];
                uint16_t xu = wscr.op_xu[i];
                uint16_t xd = wscr.op_xd[i];
                if (op == IR_PUSH) {
                    fstk[fsp - 1].gp_sp_delta += 8;
                } else if (op == IR_POP) {
                    fstk[fsp - 1].gp_sp_delta -= 8;
                    if (fstk[fsp - 1].gp_sp_delta < 0) reset_fp();
                } else if ((gd & (1u << RSP)) || (gu & (1u << RSP))) {
                    // Any other RSP read/write invalidates active FP RSP frames
                    reset_fp();
                    continue;
                }
                uint16_t xtouch = (uint16_t)(xu | xd);
                for (int k = 0; k < fsp; k++) {
                    fstk[k].xmm_clobbered |= xtouch;
                }
            }
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, did_change, 0) != 0u);
}

// ============================================================
// Step S2c: General Intra-BB `PUSH / [RSP+off] PEEK / POP` Stack-to-Register Elimination
// Runs 3 inside-out passes: eliminates compound-assignment `PUSH &lhs; ...; PUSH rhs; MOV r,[RSP+8]; ...; POP; POP`!
// ============================================================
__device__ __noinline__ bool run_step_s2c_push_peek_pop_elim(
    IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr)
{
    uint32_t my_push = 0u;
    for (uint32_t i = 3u + lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_PUSH && o.r1 < 16u && o.r1 != RSP && (o.flags & 0x30u) == 0u) {
            my_push = 1u;
            break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_push != 0u)) return false;

    compute_exact_liveness(ops, n, lane, sm, wscr);

    uint32_t did_any = 0u;
    if (lane == 0u) {
        static constexpr uint16_t CALLER_SCRATCH =
            (uint16_t)((1u << R9) | (1u << R10) | (1u << R11) | (1u << R8) |
                       (1u << RDX) | (1u << RSI) | (1u << RDI) | (1u << RCX) | (1u << RAX));
        static constexpr uint8_t PREF_ORDER[9] = {R9, R10, R11, R8, RDX, RSI, RDI, RCX, RAX};

        for (int pass = 0; pass < 5; pass++) {
            bool pass_chg = false;
            for (uint32_t i = 3u; i < n; i++) {
                const IrOp pi = ops[i];
                if (pi.op != IR_PUSH || pi.r1 >= 16u || pi.r1 == RSP || (pi.flags & 0x30u) != 0u) continue;

                uint16_t mid_def = 0u;
                uint16_t mid_touch = 0u;
                uint32_t live_cnt = 0u;
                bool ok = true;
                uint32_t j = i + 1u;
                for (; j < n && live_cnt <= 160u; j++) {
                    const IrOp mj = ops[j];
                    if (mj.flags & 1u) { ok = false; break; }
                    if (mj.op == IR_NOP) continue;
                    if (mj.op == IR_POP && (mj.flags & 0x30u) == 0u) break;
                    if (mj.op == IR_PUSH || mj.op == IR_JMP || mj.op == IR_JCC || mj.op == IR_RET ||
                        mj.op == IR_LEAVE || mj.op == IR_UD2 || mj.op == IR_CALL_SYM || mj.op == IR_CALL_R64 ||
                        mj.op == IR_INLINE_ASM || mj.op == IR_ASM_BARRIER || mj.op == IR_RAW_BYTES ||
                        mj.op == IR_REP_MOVSB || mj.op == IR_REP_STOSB) {
                        ok = false; break;
                    }
                    uint16_t gu = wscr.op_gu[j];
                    uint16_t gd = wscr.op_gd[j];
                    if (gd & (1u << RSP)) { ok = false; break; }
                    if (gu & (1u << RSP)) {
                        if ((mj.flags & 0x30u) == 0u && mj.op == IR_MOV_RM64 && mj.r2 == RSP &&
                            mj.r1 < 16u && mj.r1 != RSP && mj.r1 != RBP &&
                            (int64_t)mj.imm >= 0LL && ((uint64_t)mj.imm & 7ULL) == 0ULL) {
                            // Valid `[RSP + 0]` peek of this slot or `[RSP + 8*k]` peek of outer slot
                        } else {
                            ok = false; break;
                        }
                    }
                    mid_def   |= gd;
                    mid_touch |= (uint16_t)(gu | gd);
                    live_cnt++;
                }
                if (!ok || j >= n || ops[j].op != IR_POP) continue;
                uint8_t r_src = pi.r1;
                uint8_t r_dst = ops[j].r1;
                if (r_dst >= 16u || r_dst == RSP || r_dst == RBP) continue;

                uint16_t og, ox; uint8_t ofl;
                get_live_out(ops, j, n, wscr, og, ox, ofl);
                uint16_t live_i1 = wscr.live_gp[i + 1u];

                int chosen = -1;
                if (r_src != RBP && (mid_def & (1u << r_src)) == 0u) {
                    // `r_src` is never overwritten in (i, j): reuse directly without allocating a scratch reg!
                    chosen = (int)r_src;
                } else if ((CALLER_SCRATCH & (1u << r_dst)) != 0u &&
                           (mid_touch & (1u << r_dst)) == 0u &&
                           (live_i1 & (1u << r_dst)) == 0u) {
                    chosen = (int)r_dst;
                } else {
                    for (int k = 0; k < 9; k++) {
                        uint8_t cand = PREF_ORDER[k];
                        uint16_t cb = (uint16_t)(1u << cand);
                        if ((mid_touch & cb) == 0u && (live_i1 & cb) == 0u && (og & cb) == 0u) {
                            chosen = (int)cand;
                            break;
                        }
                    }
                }
                if (chosen < 0) continue;

                uint8_t rt = (uint8_t)chosen;
                uint8_t fl_i = (uint8_t)(pi.flags & 1u);
                if (rt == r_src) {
                    ops[i] = {IR_NOP, 0, 0, fl_i, 0u, 0ULL};
                    wscr.op_gu[i] = 0u;
                    wscr.op_gd[i] = 0u;
                } else {
                    ops[i] = {IR_MOV_RR64, rt, r_src, fl_i, 0u, 0ULL};
                    wscr.op_gu[i] = (uint16_t)(1u << r_src);
                    wscr.op_gd[i] = (uint16_t)(1u << rt);
                }

                for (uint32_t k = i + 1u; k < j; k++) {
                    if (ops[k].op == IR_MOV_RM64 && ops[k].r2 == RSP && (ops[k].flags & 0x30u) == 0u) {
                        if ((int64_t)ops[k].imm == 0LL) {
                            uint8_t r_pk = ops[k].r1;
                            if (r_pk == rt) {
                                ops[k] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                wscr.op_gu[k] = 0u;
                                wscr.op_gd[k] = 0u;
                            } else {
                                ops[k] = {IR_MOV_RR64, r_pk, rt, 0u, 0u, 0ULL};
                                wscr.op_gu[k] = (uint16_t)(1u << rt);
                                wscr.op_gd[k] = (uint16_t)(1u << r_pk);
                            }
                        } else {
                            ops[k].imm -= 8ULL;
                        }
                    }
                }

                if (r_dst == rt) {
                    ops[j] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                    wscr.op_gu[j] = 0u;
                    wscr.op_gd[j] = 0u;
                } else {
                    ops[j] = {IR_MOV_RR64, r_dst, rt, 0u, 0u, 0ULL};
                    wscr.op_gu[j] = (uint16_t)(1u << rt);
                    wscr.op_gd[j] = (uint16_t)(1u << r_dst);
                }

                uint16_t rt_bit = (uint16_t)(1u << rt);
                for (uint32_t k = i + 1u; k <= j; k++) {
                    wscr.live_gp[k] |= rt_bit;
                }

                pass_chg = true;
                did_any  = 1u;
                i = j;
            }
            if (!pass_chg) break;
        }
    }
    return (__shfl_sync(0xFFFFFFFFu, did_any, 0) != 0u);
}

// ============================================================
// Step S2d: Call-Free Loop Local-Slot Window Scalarization (Shadow-Slot Promotion for Escaped Local Arrays/Structs)
// Promotes escaped `[RBP - d]` slots accessed directly at constant offsets inside an innermost call-free loop `L`
// (e.g. `chacha20_block` `working_state[0..15]`, `sha256` `local.temp1/temp2`) into fresh unescaped shadow slots!
// ============================================================
__device__ __noinline__ uint32_t run_step_s2d_loop_window_scalarize(
    IrOp*& io_ops, uint32_t n, uint32_t lane,
    const TuEnv& env,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, SroaWarpSmem& sm, WorkerScratch& wscr, bool& out_changed,
    uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = fm.ir_off;
    out_changed = false;
    if (n < 12u || n > 8192u) return n;

    // Quick 32-lane check: need at least one backward jump/branch AND valid standard prologue
    uint32_t my_back = 0u;
    for (uint32_t i = 3u + lane; i < n; i += 32u) {
        const IrOp o = io_ops[i];
        if ((o.op == IR_JMP || o.op == IR_JCC) && (uint32_t)o.imm < i && (uint32_t)o.imm >= 3u) {
            my_back = 1u;
            break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_back != 0u)) return n;

    uint32_t pro_ok = 0u;
    if (lane == 0u) {
        const IrOp* ops = io_ops;
        if (ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
            ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP &&
            ops[2].op == IR_PROLOGUE_SUB_RSP && ops[2].aux <= 16u &&
            (ops[2].imm & 15ULL) == 0ULL && ops[2].imm <= 0x10000000ULL) {
            pro_ok = 1u;
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, pro_ok, 0) == 0u) return n;

    classify_rbp_slots(io_ops, n, lane, sm, wscr, false);
    if (sm.ht_ovf != 0u || sm.ht_count == 0u || sm.n_leas == 0u || sm.lea_ovf != 0u) return n;

    // Check if there is at least one escaped `[RBP - d]` slot with >= 2 accesses
    uint32_t my_esc = 0u;
    for (uint32_t idx = lane; idx < sm.ht_count; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        if ((sm.ht_flags[s] & 1u) != 0u && sm.ht_disp[s] < 0) {
            my_esc = 1u;
            break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_esc != 0u)) return n;

    compute_exact_liveness(io_ops, n, lane, sm, wscr);

    uint32_t did_rewrite = 0u;
    uint32_t new_n = n;
    if (lane == 0u) {
        IrOp* ops = io_ops;
        uint32_t nsyms = env.num_syms;

        // Scan for the first qualifying innermost call-free loop `L = [hdr .. latch]`
        for (uint32_t latch = 4u; latch + 1u < n; latch++) {
            const IrOp lo = ops[latch];
            if (lo.op != IR_JMP && lo.op != IR_JCC) continue;
            uint32_t hdr = (uint32_t)lo.imm;
            if (hdr < 3u || hdr >= latch) continue;
            uint32_t exit_pc = latch + 1u;

            // Verify `hdr - 1` falls through cleanly into `hdr`
            uint8_t prev_op = ops[hdr - 1u].op;
            if (prev_op == IR_JMP || prev_op == IR_RET || prev_op == IR_LEAVE || prev_op == IR_UD2) continue;

            // Verify single-entry (`hdr` has no external jumps into `[hdr .. latch]`),
            // innermost (no inner back-edge), single exit target `exit_pc`, and call/hazard-free!
            bool loop_ok = true;
            bool has_ext_mem = false;
            uint32_t n_in_leas = 0u;
            for (uint32_t k = 3u; k < n && loop_ok; k++) {
                const IrOp ko = ops[k];
                uint8_t kop = ko.op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t t = (uint32_t)ko.imm;
                    if (k < hdr || k > latch) {
                        if (t >= hdr && t <= latch) { loop_ok = false; break; }
                    } else {
                        if (t < hdr || t > latch) {
                            if (t != exit_pc) { loop_ok = false; break; }
                        } else if (t <= k && k != latch) {
                            // Inner back-edge: skip outer loop, let innermost loop match instead!
                            loop_ok = false; break;
                        }
                    }
                }
            }
            if (!loop_ok) continue;

            // Find dead GP scratch registers at `hdr` and `exit_pc`
            // Prefer RAX/RCX/RDX (already clobbered by loop ALU ops) so R8..R11 stay free for regalloc!
            static constexpr uint8_t SC_CANDS[9] = {RAX, RCX, RDX, R10, R11, R9, R8, RSI, RDI};
            int sr_in = -1, sr_out = -1;
            uint16_t live_hdr  = wscr.live_gp[hdr];
            uint16_t live_exit = wscr.live_gp[exit_pc];
            for (int c = 0; c < 9; c++) {
                uint8_t r = SC_CANDS[c];
                if (sr_in  < 0 && (live_hdr  & (1u << r)) == 0u) sr_in  = (int)r;
                if (sr_out < 0 && (live_exit & (1u << r)) == 0u) sr_out = (int)r;
            }
            if (sr_in < 0 || sr_out < 0) continue;

            // Scan `[hdr .. latch]` for hazards, non-RBP memory ops, inside-loop LEAs, and escaped direct `[RBP - d]` slots!
            uint32_t nwin = 0u;
            int32_t min_rbp_disp = 0;
            for (uint32_t i = hdr; i <= latch; i++) {
                const IrOp o = ops[i];
                uint8_t op = o.op;
                if (op == IR_NOP) continue;
                if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM ||
                    op == IR_ASM_BARRIER || op == IR_RAW_BYTES || op == IR_REP_MOVSB ||
                    op == IR_REP_STOSB || op == IR_XCHG_MR || op == IR_LOCK_XADD_MR ||
                    op == IR_LOCK_CMPXCHG_MR || op == IR_RET || op == IR_LEAVE || op == IR_UD2 ||
                    (op == IR_LEA && o.r2 == 255u)) {
                    loop_ok = false; break;
                }
                if (op == IR_LEA && o.r2 == RBP) {
                    int32_t ld = (int32_t)(int64_t)o.imm;
                    int32_t ls = (o.aux > 0u && o.aux <= 0x40000000u) ? (int32_t)o.aux : 4096;
                    bool merged = false;
                    for (uint32_t l = 0u; l < n_in_leas; l++) {
                        if (wscr.win_lea_d[l] == ld) {
                            if (ls > wscr.win_lea_s[l]) wscr.win_lea_s[l] = ls;
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        if (n_in_leas < 32u) {
                            wscr.win_lea_d[n_in_leas] = ld;
                            wscr.win_lea_s[n_in_leas] = ls;
                            n_in_leas++;
                        } else {
                            loop_ok = false; break;
                        }
                    }
                    continue;
                }
                uint8_t mw = 0u; bool is_xmm = false;
                bool is_ld = is_mem_load_op(op, mw, is_xmm);
                bool is_st = !is_ld && is_mem_store_op(op, mw, is_xmm);
                if (is_ld || is_st) {
                    if ((o.flags & 0x30u) != 0u) { has_ext_mem = true; continue; }
                    uint8_t breg = is_ld ? o.r2 : o.r1;
                    if (breg != RBP) {
                        has_ext_mem = true;
                        continue;
                    }
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (d >= 0) continue;
                    int s = slot_ht_find(sm, d);
                    // Only consider slots currently marked ESCAPED (`ht_flags & 1`); unescaped ones are already scalarized!
                    if (s < 0 || (sm.ht_flags[s] & 1u) == 0u) continue;
                    int found = -1;
                    for (uint32_t c = 0u; c < nwin; c++) {
                        if (wscr.win_disp[c] == d) { found = (int)c; break; }
                    }
                    if (found >= 0) {
                        if (wscr.win_w[found] != mw) wscr.win_w[found] = 255u; // mixed width -> reject
                        if (wscr.win_cnt[found] < 65000u) wscr.win_cnt[found]++;
                        if (is_st) wscr.win_st[found] = 1u;
                    } else if (nwin < 32u) {
                        wscr.win_disp[nwin] = d;
                        wscr.win_w[nwin]    = mw;
                        wscr.win_cnt[nwin]  = 1u;
                        wscr.win_st[nwin]   = is_st ? 1u : 0u;
                        nwin++;
                    }
                }
            }
            if (!loop_ok || nwin == 0u) continue;

            // Exact induction-variable byte-range tightening for inside-loop `IR_LEA [RBP + ld]` accesses!
            // Proves e.g. `local.W[i+k]` in SHA-256 (`[-0x130, -0x30)`) and SHA-512 (`[-0x2d8, -0x58)`)
            // are 100% disjoint from `local.A[0..7]`, even though `ParseIR` set `aux = sizeof(local)`!
            if (n_in_leas > 0u) {
                // Verify straight-line loop body (only optional top exit guard + bottom latch)
                bool straight_body = true;
                uint32_t top_guard = UINT32_MAX;
                for (uint32_t k = hdr; k < latch; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop == IR_JMP) { straight_body = false; break; }
                    if (kop == IR_JCC) {
                        if (top_guard == UINT32_MAX && k <= hdr + 10u && (uint32_t)ops[k].imm == exit_pc) {
                            top_guard = k;
                        } else {
                            straight_body = false; break;
                        }
                    }
                }
                if (straight_body) {
                    int32_t iv_d = 0;
                    int32_t iv_bound = 0;
                    bool    iv_found = false;
                    // Helper: match `MOV_RM32/64 r, [RBP+iv_d]; CMP_RI32/64 r, bound; ...; JCC`
                    auto match_iv_guard = [&](uint32_t jcc_idx, bool expect_exit_on_ge) -> bool {
                        const IrOp jo = ops[jcc_idx];
                        if (jo.op != IR_JCC) return false;
                        uint32_t cmp_idx = UINT32_MAX;
                        bool cond_ok = false;
                        // Direct `CMP; JCC`
                        if (jcc_idx > hdr) {
                            uint8_t cc = jo.r1;
                            if ((expect_exit_on_ge && (cc == 13u || cc == 3u)) || // GE / AE
                                (!expect_exit_on_ge && (cc == 12u || cc == 2u))) { // L / B
                                uint32_t p = jcc_idx - 1u;
                                while (p > hdr && ops[p].op == IR_NOP) p--;
                                if (ops[p].op == IR_CMP_RI32 || ops[p].op == IR_CMP_RI64) {
                                    cmp_idx = p; cond_ok = true;
                                }
                            }
                        }
                        // `CMP; SETCC(L/B) r; TEST r, r; JCC(E/NE)`
                        if (!cond_ok && jcc_idx >= hdr + 3u) {
                            uint8_t cc = jo.r1;
                            if ((expect_exit_on_ge && cc == 4u) || (!expect_exit_on_ge && cc == 5u)) {
                                uint32_t p1 = jcc_idx - 1u;
                                while (p1 > hdr && ops[p1].op == IR_NOP) p1--;
                                if ((ops[p1].op == IR_TEST_RR64 || ops[p1].op == IR_TEST_RR32) && ops[p1].r1 == ops[p1].r2) {
                                    uint8_t tr = ops[p1].r1;
                                    uint32_t p2 = (p1 > hdr) ? (p1 - 1u) : hdr;
                                    while (p2 > hdr && ops[p2].op == IR_NOP) p2--;
                                    if (ops[p2].op == IR_SETCC && ops[p2].r2 == tr && (ops[p2].r1 == 12u || ops[p2].r1 == 2u)) {
                                        uint32_t p3 = (p2 > hdr) ? (p2 - 1u) : hdr;
                                        while (p3 > hdr && ops[p3].op == IR_NOP) p3--;
                                        if (ops[p3].op == IR_CMP_RI32 || ops[p3].op == IR_CMP_RI64) {
                                            cmp_idx = p3; cond_ok = true;
                                        }
                                    }
                                }
                            }
                        }
                        if (!cond_ok || cmp_idx == UINT32_MAX || cmp_idx <= hdr) return false;
                        int64_t b64 = (int64_t)(int32_t)(int64_t)ops[cmp_idx].imm;
                        if (b64 <= 0 || b64 > 65536) return false;
                        uint8_t cr = ops[cmp_idx].r1;
                        uint32_t ld_idx = cmp_idx - 1u;
                        for (int step_b = 0; step_b < 6 && ld_idx > hdr; step_b++) {
                            const IrOp bo = ops[ld_idx];
                            if (bo.op == IR_NOP) { ld_idx--; continue; }
                            if ((bo.op == IR_MOV_RR32 || bo.op == IR_MOV_RR64 || bo.op == IR_MOVSXD_RR) && bo.r1 == cr) {
                                cr = bo.r2;
                                ld_idx--;
                                continue;
                            }
                            break;
                        }
                        const IrOp ldo = ops[ld_idx];
                        bool is_iv_ld = (ldo.op == IR_MOV_RM32 || ldo.op == IR_MOV_RM64 || ldo.op == IR_MOVSXD_RM) &&
                                        ldo.r1 == cr && ldo.r2 == RBP && (ldo.flags & 0x30u) == 0u;
                        bool is_iv_st = (ldo.op == IR_MOV_MR32 || ldo.op == IR_MOV_MR64) &&
                                        ldo.r1 == RBP && ldo.r2 == cr && (ldo.flags & 0x30u) == 0u;
                        if (is_iv_ld || is_iv_st) {
                            int32_t d = (int32_t)(int64_t)ldo.imm;
                            int s = slot_ht_find(sm, d);
                            if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                                iv_d = d;
                                iv_bound = (int32_t)b64;
                                return true;
                            }
                        }
                        return false;
                    };

                    if (top_guard != UINT32_MAX) {
                        iv_found = match_iv_guard(top_guard, true);
                    } else if (ops[latch].op == IR_JCC && (uint32_t)ops[latch].imm == hdr) {
                        iv_found = match_iv_guard(latch, false);
                    }

                    int32_t iv_init = -1;
                    if (iv_found) {
                        // Scan backward up to 12 ops before `hdr` for constant init `iv_d = iv_init`
                        uint32_t slo = (hdr > 15u) ? (hdr - 12u) : 3u;
                        for (int32_t pp = (int32_t)hdr - 1; pp >= (int32_t)slo; pp--) {
                            uint32_t p = (uint32_t)pp;
                            const IrOp po = ops[p];
                            if (po.op == IR_JMP || po.op == IR_JCC || po.op == IR_CALL_SYM || po.op == IR_CALL_R64) break;
                            if ((po.op == IR_MOV_MR32 || po.op == IR_MOV_MR64) && po.r1 == RBP &&
                                (po.flags & 0x30u) == 0u && (int32_t)(int64_t)po.imm == iv_d) {
                                uint8_t sr = po.r2;
                                for (int32_t qq = pp - 1; qq >= (int32_t)slo && qq >= pp - 4; qq--) {
                                    const IrOp qo = ops[(uint32_t)qq];
                                    if (qo.op == IR_NOP) continue;
                                    if ((qo.op == IR_MOV_RR32 || qo.op == IR_MOV_RR64) && qo.r1 == sr) { sr = qo.r2; continue; }
                                    if ((qo.op == IR_MOV_RI32 || qo.op == IR_MOV_RI64) && qo.r1 == sr) {
                                        int64_t v = (qo.op == IR_MOV_RI32) ? (int64_t)(uint32_t)qo.imm : (int64_t)qo.imm;
                                        if (v >= 0 && v < (int64_t)iv_bound) iv_init = (int32_t)v;
                                        break;
                                    }
                                    if ((qo.op == IR_XOR_RR32 || qo.op == IR_XOR_RR64) && qo.r1 == sr && qo.r2 == sr) {
                                        iv_init = 0;
                                        break;
                                    }
                                    break;
                                }
                                break;
                            }
                            if (po.flags & 1u) break;
                        }
                    }

                    if (iv_found && iv_init >= 0) {
                        // Pass A: verify every store to `[RBP + iv_d]` in `[hdr..latch]` is `iv += c (c > 0)` and sum `total_step`
                        bool iv_step_ok = true;
                        int32_t total_step = 0;
                        #pragma unroll
                        for (int r = 0; r < 16; r++) { wscr.iv_rk_kind[r] = 0u; wscr.iv_rk_lo[r] = 0; }
                        for (uint32_t i = hdr; i <= latch && iv_step_ok; i++) {
                            const IrOp o = ops[i];
                            uint8_t op = o.op;
                            if (op == IR_NOP) continue;
                            if ((op == IR_MOV_RM32 || op == IR_MOV_RM64 || op == IR_MOVSXD_RM) &&
                                o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == iv_d && o.r1 < 16u) {
                                wscr.iv_rk_kind[o.r1] = 1u;
                                wscr.iv_rk_lo[o.r1]   = 0;
                                continue;
                            }
                            if ((op == IR_MOV_MR32 || op == IR_MOV_MR64) &&
                                o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == iv_d) {
                                if (o.r2 < 16u && wscr.iv_rk_kind[o.r2] == 1u && wscr.iv_rk_lo[o.r2] > 0 && wscr.iv_rk_lo[o.r2] <= 64) {
                                    total_step += wscr.iv_rk_lo[o.r2];
                                    // Updating iv invalidates any cached `iv + off` held in regs relative to old iv!
                                    #pragma unroll
                                    for (int r = 0; r < 16; r++) wscr.iv_rk_kind[r] = 0u;
                                } else {
                                    iv_step_ok = false;
                                }
                                continue;
                            }
                            if ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.r1 < 16u) {
                                int64_t v = (op == IR_MOV_RI32) ? (int64_t)(uint32_t)o.imm : (int64_t)o.imm;
                                if (v >= -64 && v <= 64) {
                                    wscr.iv_rk_kind[o.r1] = 3u;
                                    wscr.iv_rk_lo[o.r1]   = (int32_t)v;
                                } else {
                                    wscr.iv_rk_kind[o.r1] = 0u;
                                }
                                continue;
                            }
                            if ((op == IR_ADD_RI32 || op == IR_ADD_RI64) && o.r1 < 16u && wscr.iv_rk_kind[o.r1] == 1u) {
                                int32_t c = (int32_t)(int64_t)o.imm;
                                if (c >= -64 && c <= 64) wscr.iv_rk_lo[o.r1] += c;
                                else wscr.iv_rk_kind[o.r1] = 0u;
                                continue;
                            }
                            if ((op == IR_ADD_RR32 || op == IR_ADD_RR64) && o.r1 < 16u && o.r2 < 16u) {
                                uint8_t k1 = wscr.iv_rk_kind[o.r1], k2 = wscr.iv_rk_kind[o.r2];
                                if (k1 == 1u && k2 == 3u) {
                                    wscr.iv_rk_lo[o.r1] += wscr.iv_rk_lo[o.r2];
                                } else if (k2 == 1u && k1 == 3u) {
                                    wscr.iv_rk_kind[o.r1] = 1u;
                                    wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2] + wscr.iv_rk_lo[o.r1];
                                } else {
                                    wscr.iv_rk_kind[o.r1] = 0u;
                                }
                                continue;
                            }
                            if ((op == IR_MOV_RR32 || op == IR_MOV_RR64 || op == IR_MOVSXD_RR) && o.r1 < 16u && o.r2 < 16u) {
                                wscr.iv_rk_kind[o.r1] = wscr.iv_rk_kind[o.r2];
                                wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2];
                                continue;
                            }
                            uint16_t gd = wscr.op_gd[i];
                            while (gd != 0u) {
                                int b = __ffs((uint32_t)gd) - 1;
                                gd &= (uint16_t)(gd - 1u);
                                wscr.iv_rk_kind[b] = 0u;
                            }
                        }

                        if (iv_step_ok && total_step > 0) {
                            int32_t max_iv_hdr = iv_init + ((iv_bound - 1 - iv_init) / total_step) * total_step;
                            // Pass B: abstract interval interpretation for every inside-loop `IR_LEA [RBP + ld]`!
                            for (uint32_t l = 0u; l < n_in_leas; l++) {
                                wscr.win_lea_tight_ok[l] = 1u;
                                wscr.win_lea_min_b[l]    = 2147483647;
                                wscr.win_lea_max_b[l]    = -2147483647;
                            }
                            #pragma unroll
                            for (int r = 0; r < 16; r++) {
                                wscr.iv_rk_kind[r] = 0u;
                                wscr.iv_rk_lo[r]   = 0;
                                wscr.iv_rk_hi[r]   = 0;
                                wscr.iv_rk_lea[r]  = 0u;
                            }
                            int32_t cur_step = 0;
                            auto poison_ptrs_in = [&](uint16_t rmask) {
                                uint16_t m = rmask;
                                while (m != 0u) {
                                    int b = __ffs((uint32_t)m) - 1;
                                    m &= (uint16_t)(m - 1u);
                                    if (wscr.iv_rk_kind[b] == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[b]] = 0u;
                                }
                            };
                            for (uint32_t i = hdr; i <= latch; i++) {
                                const IrOp o = ops[i];
                                uint8_t op = o.op;
                                if (op == IR_NOP) continue;
                                if ((op == IR_MOV_RM32 || op == IR_MOV_RM64 || op == IR_MOVSXD_RM) &&
                                    o.r2 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == iv_d && o.r1 < 16u) {
                                    wscr.iv_rk_kind[o.r1] = 1u;
                                    wscr.iv_rk_lo[o.r1]   = iv_init + cur_step;
                                    wscr.iv_rk_hi[o.r1]   = max_iv_hdr + cur_step;
                                    continue;
                                }
                                if ((op == IR_MOV_MR32 || op == IR_MOV_MR64) &&
                                    o.r1 == RBP && (o.flags & 0x30u) == 0u && (int32_t)(int64_t)o.imm == iv_d) {
                                    if (o.r2 < 16u && wscr.iv_rk_kind[o.r2] == 1u) {
                                        cur_step = wscr.iv_rk_lo[o.r2] - iv_init;
                                    }
                                    continue;
                                }
                                if ((op == IR_MOV_RI32 || op == IR_MOV_RI64) && o.r1 < 16u) {
                                    int64_t v = (op == IR_MOV_RI32) ? (int64_t)(uint32_t)o.imm : (int64_t)o.imm;
                                    if (v >= -65536 && v <= 65536) {
                                        wscr.iv_rk_kind[o.r1] = 1u;
                                        wscr.iv_rk_lo[o.r1] = wscr.iv_rk_hi[o.r1] = (int32_t)v;
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if ((op == IR_XOR_RR32 || op == IR_XOR_RR64) && o.r1 == o.r2 && o.r1 < 16u) {
                                    wscr.iv_rk_kind[o.r1] = 1u;
                                    wscr.iv_rk_lo[o.r1] = wscr.iv_rk_hi[o.r1] = 0;
                                    continue;
                                }
                                if (op == IR_LEA && o.r2 == RBP && o.r1 < 16u) {
                                    int32_t ld = (int32_t)(int64_t)o.imm;
                                    wscr.iv_rk_kind[o.r1] = 0u;
                                    for (uint32_t l = 0u; l < n_in_leas; l++) {
                                        if (wscr.win_lea_d[l] == ld) {
                                            wscr.iv_rk_kind[o.r1] = 2u;
                                            wscr.iv_rk_lea[o.r1]  = (uint8_t)l;
                                            wscr.iv_rk_lo[o.r1]   = 0;
                                            wscr.iv_rk_hi[o.r1]   = 0;
                                            break;
                                        }
                                    }
                                    continue;
                                }
                                if (op == IR_LEA && o.r2 < 16u && o.r1 < 16u) {
                                    int32_t dd = (int32_t)(int64_t)o.imm;
                                    if (wscr.iv_rk_kind[o.r2] == 2u && dd >= -65536 && dd <= 65536) {
                                        wscr.iv_rk_kind[o.r1] = 2u;
                                        wscr.iv_rk_lea[o.r1]  = wscr.iv_rk_lea[o.r2];
                                        wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2] + dd;
                                        wscr.iv_rk_hi[o.r1]   = wscr.iv_rk_hi[o.r2] + dd;
                                    } else {
                                        if (wscr.iv_rk_kind[o.r2] == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r2]] = 0u;
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if (op == IR_LEA_SIB && o.r1 < 16u) {
                                    uint8_t idx_r = (uint8_t)(o.aux & 0xFFu);
                                    uint8_t sc    = (uint8_t)((o.aux >> 8) & 3u);
                                    int32_t dd    = (int32_t)(int64_t)o.imm;
                                    if (idx_r < 16u && wscr.iv_rk_kind[idx_r] == 2u) {
                                        wscr.win_lea_tight_ok[wscr.iv_rk_lea[idx_r]] = 0u;
                                    }
                                    if (o.r2 < 16u && wscr.iv_rk_kind[o.r2] == 2u) {
                                        uint8_t li = wscr.iv_rk_lea[o.r2];
                                        if (idx_r < 16u && wscr.iv_rk_kind[idx_r] == 1u &&
                                            wscr.iv_rk_lo[idx_r] >= -65536 && wscr.iv_rk_hi[idx_r] <= 65536 &&
                                            dd >= -65536 && dd <= 65536) {
                                            int32_t nlo = wscr.iv_rk_lo[o.r2] + (wscr.iv_rk_lo[idx_r] << sc) + dd;
                                            int32_t nhi = wscr.iv_rk_hi[o.r2] + (wscr.iv_rk_hi[idx_r] << sc) + dd;
                                            wscr.iv_rk_kind[o.r1] = 2u;
                                            wscr.iv_rk_lea[o.r1]  = li;
                                            wscr.iv_rk_lo[o.r1]   = nlo;
                                            wscr.iv_rk_hi[o.r1]   = nhi;
                                        } else {
                                            wscr.win_lea_tight_ok[li] = 0u;
                                            wscr.iv_rk_kind[o.r1] = 0u;
                                        }
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u) {
                                    wscr.iv_rk_kind[o.r1] = wscr.iv_rk_kind[o.r2];
                                    wscr.iv_rk_lea[o.r1]  = wscr.iv_rk_lea[o.r2];
                                    wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2];
                                    wscr.iv_rk_hi[o.r1]   = wscr.iv_rk_hi[o.r2];
                                    continue;
                                }
                                if ((op == IR_MOV_RR32 || op == IR_MOVSXD_RR) && o.r1 < 16u && o.r2 < 16u) {
                                    if (wscr.iv_rk_kind[o.r2] == 2u) {
                                        wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r2]] = 0u;
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    } else if (wscr.iv_rk_kind[o.r2] == 1u && wscr.iv_rk_lo[o.r2] >= 0 && wscr.iv_rk_hi[o.r2] <= 65536) {
                                        wscr.iv_rk_kind[o.r1] = 1u;
                                        wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2];
                                        wscr.iv_rk_hi[o.r1]   = wscr.iv_rk_hi[o.r2];
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if ((op == IR_ADD_RI32 || op == IR_SUB_RI32 || op == IR_ADD_RI64 || op == IR_SUB_RI64) && o.r1 < 16u) {
                                    int32_t c = (int32_t)(int64_t)o.imm;
                                    int32_t delta = (op == IR_SUB_RI32 || op == IR_SUB_RI64) ? -c : c;
                                    bool is64 = (op == IR_ADD_RI64 || op == IR_SUB_RI64);
                                    if (wscr.iv_rk_kind[o.r1] == 1u && c >= -65536 && c <= 65536) {
                                        int32_t nlo = wscr.iv_rk_lo[o.r1] + delta;
                                        int32_t nhi = wscr.iv_rk_hi[o.r1] + delta;
                                        if (is64 || (nlo >= 0 && nhi <= 65536)) {
                                            wscr.iv_rk_lo[o.r1] = nlo;
                                            wscr.iv_rk_hi[o.r1] = nhi;
                                        } else {
                                            wscr.iv_rk_kind[o.r1] = 0u;
                                        }
                                    } else if (wscr.iv_rk_kind[o.r1] == 2u) {
                                        if (is64 && c >= -65536 && c <= 65536) {
                                            wscr.iv_rk_lo[o.r1] += delta;
                                            wscr.iv_rk_hi[o.r1] += delta;
                                        } else {
                                            wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r1]] = 0u;
                                            wscr.iv_rk_kind[o.r1] = 0u;
                                        }
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if (op == IR_IMUL_RRI64 && o.r1 < 16u && o.r2 < 16u) {
                                    int32_t sc = (int32_t)(int64_t)o.imm;
                                    if (wscr.iv_rk_kind[o.r2] == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r2]] = 0u;
                                    if (wscr.iv_rk_kind[o.r2] == 1u && (sc == 1 || sc == 2 || sc == 4 || sc == 8) &&
                                        wscr.iv_rk_lo[o.r2] >= -65536 && wscr.iv_rk_hi[o.r2] <= 65536) {
                                        wscr.iv_rk_kind[o.r1] = 1u;
                                        wscr.iv_rk_lo[o.r1]   = wscr.iv_rk_lo[o.r2] * sc;
                                        wscr.iv_rk_hi[o.r1]   = wscr.iv_rk_hi[o.r2] * sc;
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if (op == IR_SHL_I64 && o.r1 < 16u) {
                                    uint8_t sh = o.r2 & 63u;
                                    if (wscr.iv_rk_kind[o.r1] == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r1]] = 0u;
                                    if (wscr.iv_rk_kind[o.r1] == 1u && sh >= 1u && sh <= 3u &&
                                        wscr.iv_rk_lo[o.r1] >= -65536 && wscr.iv_rk_hi[o.r1] <= 65536) {
                                        wscr.iv_rk_lo[o.r1] <<= sh;
                                        wscr.iv_rk_hi[o.r1] <<= sh;
                                    } else {
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                if ((op == IR_ADD_RR64 || op == IR_ADD_RR32) && o.r1 < 16u && o.r2 < 16u) {
                                    uint8_t k1 = wscr.iv_rk_kind[o.r1], k2 = wscr.iv_rk_kind[o.r2];
                                    if (op == IR_ADD_RR64 && k1 == 2u && k2 == 1u) {
                                        wscr.iv_rk_lo[o.r1] += wscr.iv_rk_lo[o.r2];
                                        wscr.iv_rk_hi[o.r1] += wscr.iv_rk_hi[o.r2];
                                    } else if (op == IR_ADD_RR64 && k2 == 2u && k1 == 1u) {
                                        int32_t nlo = wscr.iv_rk_lo[o.r2] + wscr.iv_rk_lo[o.r1];
                                        int32_t nhi = wscr.iv_rk_hi[o.r2] + wscr.iv_rk_hi[o.r1];
                                        wscr.iv_rk_kind[o.r1] = 2u;
                                        wscr.iv_rk_lea[o.r1]  = wscr.iv_rk_lea[o.r2];
                                        wscr.iv_rk_lo[o.r1]   = nlo;
                                        wscr.iv_rk_hi[o.r1]   = nhi;
                                    } else if (k1 == 1u && k2 == 1u) {
                                        int32_t nlo = wscr.iv_rk_lo[o.r1] + wscr.iv_rk_lo[o.r2];
                                        int32_t nhi = wscr.iv_rk_hi[o.r1] + wscr.iv_rk_hi[o.r2];
                                        if (nlo >= -65536 && nhi <= 65536 && (op == IR_ADD_RR64 || nlo >= 0)) {
                                            wscr.iv_rk_lo[o.r1] = nlo;
                                            wscr.iv_rk_hi[o.r1] = nhi;
                                        } else {
                                            wscr.iv_rk_kind[o.r1] = 0u;
                                        }
                                    } else {
                                        if (k1 == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r1]] = 0u;
                                        if (k2 == 2u) wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r2]] = 0u;
                                        wscr.iv_rk_kind[o.r1] = 0u;
                                    }
                                    continue;
                                }
                                uint8_t mw = 0u; bool ix = false;
                                if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, ix)) {
                                    if (o.r2 < 16u && wscr.iv_rk_kind[o.r2] == 2u) {
                                        uint8_t li = wscr.iv_rk_lea[o.r2];
                                        int32_t dd = (int32_t)(int64_t)o.imm;
                                        int32_t lo = wscr.iv_rk_lo[o.r2] + dd;
                                        int32_t hi = wscr.iv_rk_hi[o.r2] + dd + (int32_t)mw;
                                        if (lo < wscr.win_lea_min_b[li]) wscr.win_lea_min_b[li] = lo;
                                        if (hi > wscr.win_lea_max_b[li]) wscr.win_lea_max_b[li] = hi;
                                    }
                                    if (!ix && o.r1 < 16u) wscr.iv_rk_kind[o.r1] = 0u;
                                    continue;
                                }
                                if ((o.flags & 0x30u) == 0u && is_mem_store_op(op, mw, ix)) {
                                    if (!ix && o.r2 < 16u && wscr.iv_rk_kind[o.r2] == 2u) {
                                        wscr.win_lea_tight_ok[wscr.iv_rk_lea[o.r2]] = 0u;
                                    }
                                    if (o.r1 < 16u && wscr.iv_rk_kind[o.r1] == 2u) {
                                        uint8_t li = wscr.iv_rk_lea[o.r1];
                                        int32_t dd = (int32_t)(int64_t)o.imm;
                                        int32_t lo = wscr.iv_rk_lo[o.r1] + dd;
                                        int32_t hi = wscr.iv_rk_hi[o.r1] + dd + (int32_t)mw;
                                        if (lo < wscr.win_lea_min_b[li]) wscr.win_lea_min_b[li] = lo;
                                        if (hi > wscr.win_lea_max_b[li]) wscr.win_lea_max_b[li] = hi;
                                    }
                                    continue;
                                }
                                // Any other op using a PTR register poisons that LEA's tight bound
                                poison_ptrs_in(wscr.op_gu[i]);
                                uint16_t gd = wscr.op_gd[i];
                                while (gd != 0u) {
                                    int b = __ffs((uint32_t)gd) - 1;
                                    gd &= (uint16_t)(gd - 1u);
                                    wscr.iv_rk_kind[b] = 0u;
                                }
                            }
                            // Any PTR still live at `exit_pc` or `hdr` cannot be tightened
                            poison_ptrs_in((uint16_t)(wscr.live_gp[exit_pc] | wscr.live_gp[hdr]));
                            for (uint32_t l = 0u; l < n_in_leas; l++) {
                                if (wscr.win_lea_tight_ok[l] != 0u &&
                                    wscr.win_lea_min_b[l] >= 0 &&
                                    wscr.win_lea_max_b[l] > 0 &&
                                    wscr.win_lea_max_b[l] < wscr.win_lea_s[l]) {
                                    wscr.win_lea_s[l] = wscr.win_lea_max_b[l];
                                }
                            }
                        }
                    }
                }
            }

            // Filter out invalid/mixed-width, low-use (<2), inside-loop LEA-overlapping, or mutually-overlapping slots!
            // Also check overlap against ALL other direct [RBP - d] accessed inside L (even unescaped or overflowed)!
            uint32_t kept = 0u;
            for (uint32_t c = 0u; c < nwin; c++) {
                int32_t cd = wscr.win_disp[c];
                uint8_t cw = wscr.win_w[c];
                if (cw == 0u || cw == 255u || wscr.win_cnt[c] < 2u) continue;
                bool bad = false;
                for (uint32_t l = 0u; l < n_in_leas; l++) {
                    int32_t ld = wscr.win_lea_d[l], ls = wscr.win_lea_s[l];
                    if (cd < ld + ls && ld < cd + (int32_t)cw) { bad = true; break; }
                }
                if (!bad) {
                    // Check overlap against every direct [RBP - d2] accessed inside L
                    for (uint32_t i = hdr; i <= latch && !bad; i++) {
                        const IrOp o = ops[i];
                        if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                        uint8_t mw = 0u; bool ix = false;
                        if ((o.r2 == RBP && is_mem_load_op(o.op, mw, ix)) ||
                            (o.r1 == RBP && is_mem_store_op(o.op, mw, ix))) {
                            int32_t od = (int32_t)(int64_t)o.imm;
                            if (od != cd && cd < od + (int32_t)mw && od < cd + (int32_t)cw) {
                                bad = true;
                            }
                        }
                    }
                }
                // If `L` has non-RBP memory ops, prove every external `IR_LEA [RBP + ld]` overlapping `cd` cannot alias `cd` during `L`!
                if (!bad && has_ext_mem) {
                    for (uint32_t k = 3u; k < n && !bad; k++) {
                        if (k >= hdr && k <= latch) continue;
                        const IrOp ko = ops[k];
                        if (ko.op != IR_LEA || ko.r2 != RBP) continue;
                        int32_t ld = (int32_t)(int64_t)ko.imm;
                        int32_t ls = (ko.aux > 0u && ko.aux <= 0x40000000u) ? (int32_t)ko.aux : 4096;
                        if (!(cd < ld + ls && ld < cd + (int32_t)cw)) continue;

                        if (k > latch) {
                            // Strictly post-loop: safe iff NO branch at `>= k` jumps back to `<= latch`!
                            for (uint32_t p = k; p < n; p++) {
                                uint8_t pop = ops[p].op;
                                if ((pop == IR_JMP || pop == IR_JCC) && (uint32_t)ops[p].imm <= latch) {
                                    bad = true; break;
                                }
                            }
                            continue;
                        }

                        // `k < hdr`: prove derived pointer dies within the same BB without escaping to memory or capturing calls!
                        if (ko.r1 >= 16u || ko.r1 == RSP || ko.r1 == RBP || ko.r1 == R11) { bad = true; break; }
                        uint16_t pmask = (uint16_t)(1u << ko.r1);
                        uint16_t pstk_bits = 0u;
                        int      pstk_d = 0;
                        bool proved_local = false;
                        bool escaped = false;
                        for (uint32_t p = k + 1u; p < hdr; p++) {
                            pmask &= wscr.live_gp[p];
                            if (pmask == 0u && pstk_bits == 0u) { proved_local = true; break; }
                            const IrOp po = ops[p];
                            uint8_t pop = po.op;
                            if (po.flags & 1u) { escaped = true; break; }
                            if (pop == IR_NOP) continue;
                            if (pop == IR_JMP || pop == IR_JCC || pop == IR_RET || pop == IR_LEAVE ||
                                pop == IR_CALL_R64 || pop == IR_INLINE_ASM || pop == IR_RAW_BYTES || pop == IR_ASM_BARRIER) {
                                escaped = true; break;
                            }
                            if (pop == IR_PUSH && po.r1 < 16u && po.r1 != RSP) {
                                if (pstk_d >= 16) { escaped = true; break; }
                                if ((pmask & (1u << po.r1)) != 0u) pstk_bits |= (uint16_t)(1u << pstk_d);
                                else                               pstk_bits &= (uint16_t)~(1u << pstk_d);
                                pstk_d++;
                                continue;
                            }
                            if (pop == IR_POP && po.r1 < 16u && po.r1 != RSP && po.r1 != RBP) {
                                if (pstk_d <= 0) { escaped = true; break; }
                                pstk_d--;
                                uint16_t pb = (uint16_t)(1u << pstk_d);
                                if ((pstk_bits & pb) != 0u) pmask |= (uint16_t)(1u << po.r1);
                                else                        pmask &= (uint16_t)~(1u << po.r1);
                                pstk_bits &= (uint16_t)~pb;
                                continue;
                            }
                            if (pop == IR_CALL_SYM) {
                                if (pstk_bits != 0u) { escaped = true; break; }
                                uint32_t csid = (uint32_t)po.imm;
                                bool is_noncap = (csid < nsyms) &&
                                    (env.syms[csid].name_hash == H_MEMCPY || env.syms[csid].name_hash == H_MEMSET);
                                if (!is_noncap) { escaped = true; break; }
                                if ((wscr.live_gp[p + 1u] & (1u << RAX)) != 0u) { escaped = true; break; }
                                pmask &= (uint16_t)~wscr.op_gd[p];
                                continue;
                            }
                            uint16_t gu = wscr.op_gu[p];
                            uint16_t gd = wscr.op_gd[p];
                            if ((gu & pmask) == 0u) {
                                pmask &= (uint16_t)~gd;
                                continue;
                            }
                            uint8_t pw = 0u; bool px = false;
                            if (is_mem_load_op(pop, pw, px) && (po.flags & 0x30u) == 0u) {
                                pmask &= (uint16_t)~gd;
                                continue;
                            }
                            if (is_mem_store_op(pop, pw, px) && (po.flags & 0x30u) == 0u) {
                                if (!px && po.r2 < 16u && (pmask & (1u << po.r2)) != 0u) { escaped = true; break; }
                                continue;
                            }
                            if ((pop == IR_MOV_RR64 || pop == IR_LEA || pop == IR_LEA_SIB) &&
                                po.r1 < 16u && po.r1 != RSP && po.r1 != RBP) {
                                if (pop == IR_LEA_SIB && ((pmask & (1u << (po.aux & 0xFFu))) != 0u)) { escaped = true; break; }
                                pmask |= (uint16_t)(1u << po.r1);
                                continue;
                            }
                            if ((pop == IR_ADD_RI64 || pop == IR_SUB_RI64) && po.r1 < 16u && (pmask & (1u << po.r1)) != 0u) {
                                continue;
                            }
                            if (pop == IR_ADD_RR64 && po.r1 < 16u && po.r1 != RSP && po.r1 != RBP) {
                                pmask |= (uint16_t)(1u << po.r1);
                                continue;
                            }
                            escaped = true;
                            break;
                        }
                        if (!proved_local && !escaped && pstk_bits == 0u && (pmask & wscr.live_gp[hdr]) == 0u) {
                            proved_local = true;
                        }
                        if (!proved_local) bad = true;
                    }
                }
                if (!bad) {
                    wscr.win_disp[kept] = cd;
                    wscr.win_w[kept]    = cw;
                    wscr.win_cnt[kept]  = wscr.win_cnt[c];
                    wscr.win_st[kept]   = wscr.win_st[c];
                    kept++;
                }
            }
            if (kept == 0u) continue;

            // Compute safe frame base strictly below every existing local slot and `ops[2].imm`
            uint32_t cur_frame = (uint32_t)ops[2].imm;
            for (uint32_t i = 3u; i < n; i++) {
                const IrOp o = ops[i];
                if ((o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < min_rbp_disp) {
                    min_rbp_disp = (int32_t)(int64_t)o.imm;
                }
            }
            uint32_t need_base = (uint32_t)(-min_rbp_disp);
            if (need_base > cur_frame) cur_frame = need_base;
            cur_frame = (cur_frame + 15u) & ~15u;

            uint32_t n_copy_in = kept;
            uint32_t n_copy_out = 0u;
            for (uint32_t c = 0u; c < kept; c++) {
                wscr.win_shadow[c] = -(int32_t)(cur_frame + 8u * (c + 1u));
                if (wscr.win_st[c]) n_copy_out++;
            }
            uint32_t add_ops = 2u * (n_copy_in + n_copy_out);
            uint32_t est_n = n + add_ops;
            if (est_n > MAX_OPT_IR_OPS) continue;

            uint32_t new_frame = (cur_frame + 8u * kept + 15u) & ~15u;
            if (new_frame > 0x10000000u) continue;

            auto emit_slot_copy = [&](uint32_t& pos, uint8_t sr, uint8_t w, int32_t src_d, int32_t dst_d) {
                uint8_t lop = (w == 8u) ? IR_MOV_RM64 : (w == 4u ? IR_MOV_RM32 : (w == 2u ? IR_MOVZX_RM16 : IR_MOVZX_RM8));
                uint8_t sop = (w == 8u) ? IR_MOV_MR64 : (w == 4u ? IR_MOV_MR32 : (w == 2u ? IR_MOV_MR16   : IR_MOV_MR8));
                wscr.buf[pos++] = {lop, sr,  RBP, 0u, 0u, (uint64_t)(int64_t)src_d};
                wscr.buf[pos++] = {sop, RBP, sr,  0u, 0u, (uint64_t)(int64_t)dst_d};
            };

            // Build rewritten function in `wscr.buf[0..out_p)`
            uint32_t out_p = 0u;
            for (uint32_t i = 0u; i < hdr; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.buf[2].imm = (uint64_t)new_frame;

            // Preheader copy-in (`orig -> shadow`)
            for (uint32_t c = 0u; c < kept; c++) {
                emit_slot_copy(out_p, (uint8_t)sr_in, wscr.win_w[c], wscr.win_disp[c], wscr.win_shadow[c]);
            }

            // Loop body `[hdr .. latch]`: rewrite direct `[RBP + orig]` -> `[RBP + shadow]`
            for (uint32_t i = hdr; i <= latch; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                IrOp o = ops[i];
                if (o.op != IR_NOP && (o.flags & 0x30u) == 0u) {
                    uint8_t mw = 0u; bool ix = false;
                    if ((o.r2 == RBP && is_mem_load_op(o.op, mw, ix)) ||
                        (o.r1 == RBP && is_mem_store_op(o.op, mw, ix))) {
                        int32_t d = (int32_t)(int64_t)o.imm;
                        for (uint32_t c = 0u; c < kept; c++) {
                            if (wscr.win_disp[c] == d) {
                                o.imm = (uint64_t)(int64_t)wscr.win_shadow[c];
                                break;
                            }
                        }
                    }
                }
                wscr.buf[out_p++] = o;
            }

            // Loop exit copy-out (`shadow -> orig` for written slots)
            uint32_t new_exit_copyout = out_p;
            for (uint32_t c = 0u; c < kept; c++) {
                if (wscr.win_st[c]) {
                    emit_slot_copy(out_p, (uint8_t)sr_out, wscr.win_w[c], wscr.win_shadow[c], wscr.win_disp[c]);
                }
            }

            // Remainder `[exit_pc .. n - 1]`
            for (uint32_t i = exit_pc; i < n; i++) {
                wscr.idx_map[i] = (uint16_t)out_p;
                wscr.buf[out_p++] = ops[i];
            }
            wscr.idx_map[n] = (uint16_t)out_p;

            // Exact jump remapping:
            //  - Back-edges from `[hdr..latch]` to `hdr` -> `idx_map[hdr]` (after copy-in!)
            //  - Loop exits from `[hdr..latch]` to `exit_pc` -> `new_exit_copyout` (before copy-out!)
            //  - External jumps from outside `[hdr..latch]` to `exit_pc` -> `idx_map[exit_pc]` (after copy-out!)
            for (uint32_t orig_i = 0u; orig_i < n; orig_i++) {
                uint8_t kop = ops[orig_i].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                    uint32_t tgt   = (uint32_t)ops[orig_i].imm;
                    uint32_t nt;
                    if (orig_i >= hdr && orig_i <= latch && tgt == exit_pc) {
                        nt = new_exit_copyout;
                    } else {
                        nt = (tgt <= n) ? (uint32_t)wscr.idx_map[tgt] : out_p;
                    }
                    if (nt >= out_p) nt = out_p - 1u;
                    wscr.buf[out_k].imm = (uint64_t)nt;
                }
            }

            uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
            if (alloc_off + out_p <= ir_arena_cap) {
                fm.ir_off   = alloc_off;
                io_ops      = d_ir_arena + alloc_off;
                new_n       = out_p;
                did_rewrite = 1u;
            }
            break; // rewrite 1 loop per invocation (caller can run up to 2 passes!)
        }
    }

    did_rewrite = __shfl_sync(0xFFFFFFFFu, did_rewrite, 0);
    if (did_rewrite != 0u) {
        out_changed = true;
        new_n = __shfl_sync(0xFFFFFFFFu, new_n, 0);
        uintptr_t ptr_u = ((uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops >> 32), 0) << 32) |
                          (uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops & 0xFFFFFFFFULL), 0);
        io_ops = (IrOp*)ptr_u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            io_ops[k] = wscr.buf[k];
        }
        if (lane == 0u) fm.ir_len = new_n;
        __syncwarp();
        if (d_ir_loc) {
            uint32_t dst_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + dst_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_n, wscr.idx_map, lane);
        }
        return new_n;
    }
    return n;
}

// ============================================================
// Step S2e: Epilogue / Tail-Only Escape Un-Escaping (e.g. `mbedtls_platform_zeroize(&local, sizeof(local))`!)
// When ALL `IR_LEA [RBP - base]` overlapping a set of hot clean-width scalar `[RBP - d]` slots occur at `idx >= tail_idx`
// with NO backward jump from `[tail_idx .. n-1]` back into `[3 .. tail_idx-1]`, NO pointer to those slots can possibly
// exist before `tail_idx`! Rewriting `[RBP - d]` -> fresh unescaped shadow slots `[RBP - shadow_d]` in `[3 .. tail_idx-1]`
// and storing back right before `tail_idx` preserves epilogue `zeroize`/cleanup 100% bit-for-bit while letting S3 + regalloc
// promote ALL hot scalars into GP + XMM registers!
// ============================================================
__device__ __noinline__ uint32_t run_step_s2e_tail_escape_scalarize(
    IrOp*& io_ops, uint32_t n, uint32_t lane,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta& fm, SroaWarpSmem& sm, WorkerScratch& wscr, bool& out_changed,
    uint32_t* d_ir_loc = nullptr)
{
    uint32_t old_off = fm.ir_off;
    out_changed = false;
    if (n < 16u || n > 8192u) return n;

    uint32_t pro_ok = 0u;
    if (lane == 0u) {
        const IrOp* ops = io_ops;
        if (ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
            ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP &&
            ops[2].op == IR_PROLOGUE_SUB_RSP && ops[2].aux <= 16u &&
            (ops[2].imm & 15ULL) == 0ULL && ops[2].imm <= 0x10000000ULL &&
            ops[n - 2u].op == IR_LEAVE && ops[n - 1u].op == IR_RET) {
            pro_ok = 1u;
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, pro_ok, 0) == 0u) return n;

    classify_rbp_slots(io_ops, n, lane, sm, wscr, false);
    if (sm.ht_ovf != 0u || sm.ht_count == 0u || sm.n_leas == 0u || sm.lea_ovf != 0u) return n;

    uint32_t my_esc = 0u;
    for (uint32_t idx = lane; idx < sm.ht_count; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        uint8_t wd = sm.ht_width[s];
        if ((sm.ht_flags[s] & 1u) != 0u && sm.ht_disp[s] < 0 &&
            (wd == 1u || wd == 2u || wd == 4u || wd == 8u) &&
            ((uint32_t)sm.loads(s) + (uint32_t)sm.stores(s) >= 4u)) {
            my_esc = 1u;
            break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_esc != 0u)) return n;

    compute_exact_liveness(io_ops, n, lane, sm, wscr);

    uint32_t did_rewrite = 0u;
    uint32_t new_n = n;
    if (lane == 0u) {
        IrOp* ops = io_ops;
        uint32_t hc = sm.ht_count;

        // Collect all escaped clean-width direct slots that do NOT byte-overlap any other direct `[RBP - d]` slot,
        // and find each slot's earliest overlapping `IR_LEA [RBP + ld]` index!
        uint32_t ncand = 0u;
        uint16_t* cand_first_lea = wscr.win_first_lea;
        for (uint32_t idx = 0u; idx < hc; idx++) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            int32_t cd = sm.ht_disp[s];
            uint8_t cw = sm.ht_width[s];
            if (cd >= 0 || (sm.ht_flags[s] & (1u | 32u)) != 1u) continue;
            if (cw != 1u && cw != 2u && cw != 4u && cw != 8u) continue;
            uint32_t tot = (uint32_t)sm.loads(s) + (uint32_t)sm.stores(s);
            if (tot < 4u || sm.stores(s) == 0u) continue;

            // Reject if `cd` overlaps ANY other direct `[RBP - od]` slot in `sm`
            bool direct_ov = false;
            for (uint32_t j = 0u; j < hc; j++) {
                if (j == idx) continue;
                uint32_t t = (uint32_t)sm.ht_used[j];
                int32_t od = sm.ht_disp[t];
                int32_t ow = (wscr.ht_max_w[t] >= 1u && wscr.ht_max_w[t] <= 8u) ? (int32_t)wscr.ht_max_w[t] : 8;
                if (cd < od + ow && od < cd + (int32_t)cw) { direct_ov = true; break; }
            }
            if (direct_ov) continue;

            // Find earliest `IR_LEA [RBP + ld]` overlapping `[cd, cd + cw)`
            uint32_t first_lea = n;
            for (uint32_t k = 3u; k < n; k++) {
                const IrOp ko = ops[k];
                if (ko.op != IR_LEA || ko.r2 != RBP) continue;
                int32_t ld = (int32_t)(int64_t)ko.imm;
                int32_t ls = (ko.aux > 0u && ko.aux <= 0x40000000u) ? (int32_t)ko.aux : 4096;
                if (cd < ld + ls && ld < cd + (int32_t)cw) {
                    first_lea = k;
                    break;
                }
            }
            if (first_lea < 8u || first_lea >= n - 2u) continue;

            // Count accesses strictly before `first_lea` (must be >= 4 and include >= 1 store)
            uint32_t pre_cnt = 0u;
            bool pre_st = false;
            for (uint32_t k = 3u; k < first_lea; k++) {
                const IrOp ko = ops[k];
                if (ko.op == IR_NOP || (ko.flags & 0x30u) != 0u) continue;
                uint8_t mw = 0u; bool ix = false;
                if (ko.r2 == RBP && is_mem_load_op(ko.op, mw, ix) && (int32_t)(int64_t)ko.imm == cd) {
                    pre_cnt++;
                } else if (ko.r1 == RBP && is_mem_store_op(ko.op, mw, ix) && (int32_t)(int64_t)ko.imm == cd) {
                    pre_cnt++;
                    pre_st = true;
                }
            }
            if (pre_cnt < 4u || !pre_st) continue;

            // Keep top-32 hottest candidates
            if (ncand < 32u) {
                wscr.win_disp[ncand] = cd;
                wscr.win_w[ncand]    = cw;
                wscr.win_cnt[ncand]  = (uint16_t)(pre_cnt > 65000u ? 65000u : pre_cnt);
                wscr.win_st[ncand]   = 1u;
                cand_first_lea[ncand] = (uint16_t)first_lea;
                ncand++;
            } else {
                uint32_t min_i = 0u;
                for (uint32_t m = 1u; m < 32u; m++) {
                    if (wscr.win_cnt[m] < wscr.win_cnt[min_i]) min_i = m;
                }
                if (pre_cnt > (uint32_t)wscr.win_cnt[min_i]) {
                    wscr.win_disp[min_i] = cd;
                    wscr.win_w[min_i]    = cw;
                    wscr.win_cnt[min_i]  = (uint16_t)(pre_cnt > 65000u ? 65000u : pre_cnt);
                    wscr.win_st[min_i]   = 1u;
                    cand_first_lea[min_i] = (uint16_t)first_lea;
                }
            }
        }

        // Pick the best valid `tail_idx` among distinct `cand_first_lea[]` values
        uint32_t best_tail = 0u;
        uint32_t best_score = 0u;
        int      best_sr = -1;
        static constexpr uint8_t SC_CANDS[9] = {RAX, RCX, RDX, R10, R11, R9, R8, RSI, RDI};

        for (uint32_t c = 0u; c < ncand; c++) {
            uint32_t tidx = cand_first_lea[c];
            // Deduplicate
            bool seen = false;
            for (uint32_t p = 0u; p < c; p++) {
                if (cand_first_lea[p] == tidx) { seen = true; break; }
            }
            if (seen) continue;

            // Step back `tidx` past any immediately preceding `IR_MOV R11, RSP; SUB RSP; AND RSP; MOV [RSP], R11` call-wrapper
            // so we NEVER insert write-back stores inside a call-argument setup sequence!
            uint32_t ins_idx = tidx;
            for (int32_t bk = (int32_t)tidx - 1; bk >= 3 && bk >= (int32_t)tidx - 16; bk--) {
                const IrOp bo = ops[(uint32_t)bk];
                if (bo.op == IR_JMP || bo.op == IR_JCC || bo.op == IR_CALL_SYM || bo.op == IR_CALL_R64) break;
                if (bo.op == IR_MOV_RR64 && bo.r1 == R11 && bo.r2 == RSP &&
                    (uint32_t)bk + 3u < tidx &&
                    ops[(uint32_t)bk + 1u].op == IR_SUB_RI64 && ops[(uint32_t)bk + 1u].r1 == RSP &&
                    ops[(uint32_t)bk + 2u].op == IR_AND_RI64 && ops[(uint32_t)bk + 2u].r1 == RSP &&
                    ops[(uint32_t)bk + 3u].op == IR_MOV_MR64 && ops[(uint32_t)bk + 3u].r1 == RSP && ops[(uint32_t)bk + 3u].r2 == R11) {
                    ins_idx = (uint32_t)bk;
                    break;
                }
            }
            if (ins_idx < 8u) continue;

            // Safety 1: NO branch in `[ins_idx .. n-1]` may jump backward to `< ins_idx`
            bool cfg_ok = true;
            for (uint32_t k = ins_idx; k < n; k++) {
                uint8_t kop = ops[k].op;
                if ((kop == IR_JMP || kop == IR_JCC) && (uint32_t)ops[k].imm < ins_idx) {
                    cfg_ok = false; break;
                }
            }
            if (!cfg_ok) continue;

            // Safety 2: NO branch in `[3 .. ins_idx - 1]` may jump past `ins_idx` except directly to `n - 2u` (`IR_LEAVE; IR_RET`)!
            for (uint32_t k = 3u; k < ins_idx; k++) {
                uint8_t kop = ops[k].op;
                if (kop == IR_JMP || kop == IR_JCC) {
                    uint32_t t = (uint32_t)ops[k].imm;
                    if (t > ins_idx && t < n - 2u) { cfg_ok = false; break; }
                }
            }
            if (!cfg_ok) continue;

            // Safety 3: Must have a dead GP scratch register at `ins_idx`
            int sr = -1;
            uint16_t live_t = wscr.live_gp[ins_idx];
            for (int sc = 0; sc < 9; sc++) {
                uint8_t r = SC_CANDS[sc];
                if ((live_t & (1u << r)) == 0u) { sr = (int)r; break; }
            }
            if (sr < 0) continue;

            // Score = sum of touches of all candidates whose `first_lea >= ins_idx`
            uint32_t score = 0u;
            for (uint32_t j = 0u; j < ncand; j++) {
                if (cand_first_lea[j] >= ins_idx) score += (uint32_t)wscr.win_cnt[j];
            }
            if (score > best_score) {
                best_score = score;
                best_tail  = ins_idx;
                best_sr    = sr;
            }
        }

        if (best_tail >= 8u && best_sr >= 0 && best_score >= 6u) {
            uint32_t kept = 0u;
            for (uint32_t c = 0u; c < ncand; c++) {
                if (cand_first_lea[c] >= best_tail) {
                    wscr.win_disp[kept] = wscr.win_disp[c];
                    wscr.win_w[kept]    = wscr.win_w[c];
                    wscr.win_cnt[kept]  = wscr.win_cnt[c];
                    wscr.win_st[kept]   = 1u;
                    kept++;
                }
            }
            uint32_t add_ops = 2u * kept;
            if (kept > 0u && n + add_ops <= MAX_OPT_IR_OPS) {
                int32_t min_rbp_disp = 0;
                for (uint32_t i = 3u; i < n; i++) {
                    const IrOp o = ops[i];
                    if ((o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < min_rbp_disp) {
                        min_rbp_disp = (int32_t)(int64_t)o.imm;
                    }
                }
                uint32_t cur_frame = (uint32_t)ops[2].imm;
                uint32_t need_base = (uint32_t)(-min_rbp_disp);
                if (need_base > cur_frame) cur_frame = need_base;
                cur_frame = (cur_frame + 15u) & ~15u;
                for (uint32_t c = 0u; c < kept; c++) {
                    wscr.win_shadow[c] = -(int32_t)(cur_frame + 8u * (c + 1u));
                }
                uint32_t new_frame = (cur_frame + 8u * kept + 15u) & ~15u;
                if (new_frame <= 0x10000000u) {
                    uint32_t out_p = 0u;
                    for (uint32_t i = 0u; i < best_tail; i++) {
                        wscr.idx_map[i] = (uint16_t)out_p;
                        IrOp o = ops[i];
                        if (i >= 3u && o.op != IR_NOP && (o.flags & 0x30u) == 0u) {
                            uint8_t mw = 0u; bool ix = false;
                            if ((o.r2 == RBP && is_mem_load_op(o.op, mw, ix)) ||
                                (o.r1 == RBP && is_mem_store_op(o.op, mw, ix))) {
                                int32_t d = (int32_t)(int64_t)o.imm;
                                for (uint32_t c = 0u; c < kept; c++) {
                                    if (wscr.win_disp[c] == d) {
                                        o.imm = (uint64_t)(int64_t)wscr.win_shadow[c];
                                        break;
                                    }
                                }
                            }
                        }
                        wscr.buf[out_p++] = o;
                    }
                    wscr.buf[2].imm = (uint64_t)new_frame;

                    // Write back `shadow -> orig` right before `best_tail`
                    uint32_t wb_start = out_p;
                    for (uint32_t c = 0u; c < kept; c++) {
                        uint8_t w = wscr.win_w[c];
                        uint8_t lop = (w == 8u) ? IR_MOV_RM64 : (w == 4u ? IR_MOV_RM32 : (w == 2u ? IR_MOVZX_RM16 : IR_MOVZX_RM8));
                        uint8_t sop = (w == 8u) ? IR_MOV_MR64 : (w == 4u ? IR_MOV_MR32 : (w == 2u ? IR_MOV_MR16   : IR_MOV_MR8));
                        wscr.buf[out_p++] = {lop, (uint8_t)best_sr, RBP, 0u, 0u, (uint64_t)(int64_t)wscr.win_shadow[c]};
                        wscr.buf[out_p++] = {sop, RBP, (uint8_t)best_sr, 0u, 0u, (uint64_t)(int64_t)wscr.win_disp[c]};
                    }

                    for (uint32_t i = best_tail; i < n; i++) {
                        wscr.idx_map[i] = (uint16_t)out_p;
                        wscr.buf[out_p++] = ops[i];
                    }
                    wscr.idx_map[n] = (uint16_t)out_p;

                    // Remap jumps: jumps from `< best_tail` targeting `best_tail` land at `wb_start`!
                    for (uint32_t orig_i = 0u; orig_i < n; orig_i++) {
                        uint8_t kop = ops[orig_i].op;
                        if (kop == IR_JMP || kop == IR_JCC) {
                            uint32_t out_k = (uint32_t)wscr.idx_map[orig_i];
                            uint32_t tgt   = (uint32_t)ops[orig_i].imm;
                            uint32_t nt;
                            if (orig_i < best_tail && tgt == best_tail) {
                                nt = wb_start;
                            } else {
                                nt = (tgt <= n) ? (uint32_t)wscr.idx_map[tgt] : out_p;
                            }
                            if (nt >= out_p) nt = out_p - 1u;
                            wscr.buf[out_k].imm = (uint64_t)nt;
                        }
                    }

                    uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
                    if (alloc_off + out_p <= ir_arena_cap) {
                        fm.ir_off   = alloc_off;
                        io_ops      = d_ir_arena + alloc_off;
                        new_n       = out_p;
                        did_rewrite = 1u;
                    }
                }
            }
        }
    }

    did_rewrite = __shfl_sync(0xFFFFFFFFu, did_rewrite, 0);
    if (did_rewrite != 0u) {
        out_changed = true;
        new_n = __shfl_sync(0xFFFFFFFFu, new_n, 0);
        uintptr_t ptr_u = ((uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops >> 32), 0) << 32) |
                          (uint64_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)((uintptr_t)io_ops & 0xFFFFFFFFULL), 0);
        io_ops = (IrOp*)ptr_u;
        for (uint32_t k = lane; k < new_n; k += 32u) {
            io_ops[k] = wscr.buf[k];
        }
        if (lane == 0u) fm.ir_len = new_n;
        __syncwarp();
        if (d_ir_loc) {
            uint32_t dst_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            arch_d::ir_loc_remap_via_tmp(d_ir_loc + old_off, d_ir_loc + dst_off,
                                         reinterpret_cast<uint32_t*>(wscr.buf), n, new_n, wscr.idx_map, lane);
        }
        return new_n;
    }
    return n;
}

// ============================================================
// Step S3: Dead Pure-Def Elim + Clean-Slot Store-to-Load Forwarding (with Transitive Slot Aliasing!)
//          + Overwritten-Store DSE + Function-Wide 0-Load DSE
// ============================================================
struct SlotValTrack {
    int8_t   reg;        // >=0: live GP (0..15) or XMM (16..31) holding exact stored value; -1 = none
    int16_t  alias_slot; // >=0: slot index `root_s` in `sm` holding identical width-matched bytes; -1 = none
    int32_t  pend_store; // >=0: instruction index of dead-if-overwritten store in this basic block; -1 = none
};

__device__ inline void emit_forwarded_load(IrOp& o, uint8_t load_op, uint8_t src_reg_enc) {
    bool src_xmm = (src_reg_enc >= 16u);
    uint8_t sr = src_xmm ? (uint8_t)(src_reg_enc - 16u) : src_reg_enc;
    uint8_t dr = o.r1;
    uint8_t fl = (uint8_t)(o.flags & 1u);
    switch (load_op) {
        case IR_MOV_RM64:
            o = src_xmm ? IrOp{IR_MOVQ_RX, dr, sr, fl, 0u, 0ULL}
                        : IrOp{IR_MOV_RR64, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVSD_XM:
            o = src_xmm ? IrOp{IR_MOVSD_RR, dr, sr, fl, 0u, 0ULL}
                        : IrOp{IR_MOVQ_XR,  dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOV_RM32:
            o = src_xmm ? IrOp{IR_MOVD_RX,  dr, sr, fl, 0u, 0ULL}
                        : IrOp{IR_MOV_RR32, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVSXD_RM:
            // Only forward GP->GP (`IR_MOVSXD_RR`); for XMM->GP skip or keep load
            if (!src_xmm) o = {IR_MOVSXD_RR, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVSS_XM:
            o = src_xmm ? IrOp{IR_MOVSS_RR, dr, sr, fl, 0u, 0ULL}
                        : IrOp{IR_MOVD_XR,  dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVZX_RM16:
            if (!src_xmm) o = {IR_MOVZX_RR16, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVSX_RM16:
            if (!src_xmm) o = {IR_MOVSX_RR16, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVZX_RM8:
            if (!src_xmm) o = {IR_MOVZX_RR8, dr, sr, fl, 0u, 0ULL};
            break;
        case IR_MOVSX_RM8:
            if (!src_xmm) o = {IR_MOVSX_RR8, dr, sr, fl, 0u, 0ULL};
            break;
        default:
            break;
    }
}

__device__ inline bool sweep_dead_pure_defs(
    IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr,
    bool* out_killed_lea = nullptr)
{
    compute_exact_liveness(ops, n, lane, sm, wscr);
    uint32_t my_killed = 0u;
    uint32_t my_killed_lea = 0u;
    for (uint32_t i = lane; i < n; i += 32u) {
        IrOp& o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP) continue;

        // Trivial identity moves
        if ((op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 == o.r2) {
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
            my_killed = 1u;
            continue;
        }

        uint16_t gd  = wscr.op_gd[i];
        uint16_t xd  = wscr.op_xd[i];
        uint8_t  flm = wscr.op_fl[i];
        bool wf   = (flm & 1u) != 0u;
        bool pdef = (flm & 4u) != 0u;

        // Clean non-escaped `[RBP - d]` stack load into a dead destination register is also 100% pure!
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
        get_live_out(ops, i, n, wscr, og, ox, ofl);
        if ((gd & og) == 0u && (xd & ox) == 0u && (!wf || ofl == 0u)) {
            if (op == IR_LEA && o.r2 == RBP) my_killed_lea = 1u;
            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
            my_killed = 1u;
        }
    }
    if (out_killed_lea) *out_killed_lea = (__any_sync(0xFFFFFFFFu, my_killed_lea != 0u) != 0);
    return (__any_sync(0xFFFFFFFFu, my_killed != 0u) != 0);
}

// CFG-Aware Backward Clean Stack-Slot Liveness & Dead Store Elimination (32-lane parallel!)
// Eliminates dead stores to unescaped local `[RBP - d]` slots even when another lexical scope reuses the same offset!
__device__ __noinline__ bool run_cfg_slot_dse(
    IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr)
{
    if (sm.ht_ovf != 0u || sm.ht_count == 0u || sm.ht_count > MAX_CLEAN_SLOTS) return false;
    // Reuse `compute_exact_liveness`'s BB table in `sm.liv` (`liv_num_bbs <= 256`)!
    // If single-BB (`num_bbs <= 1`), intra-BB overwritten-store DSE + 0-load DSE already caught 100% of dead stores!
    uint32_t num_bbs = sm.liv_num_bbs;
    if (num_bbs < 2u || num_bbs > MAX_LIV_BBS) return false;

    // Fast 32-lane check: cross-BB dead store with live load requires at least 1 unescaped slot with stores >= 2 and loads >= 1!
    uint32_t hc = sm.ht_count;
    uint32_t my_has_cand = 0u;
    for (uint32_t idx = lane; idx < hc; idx += 32u) {
        uint32_t s = (uint32_t)sm.ht_used[idx];
        if ((sm.ht_flags[s] & 1u) == 0u && sm.stores(s) >= 2u && sm.loads(s) >= 1u) {
            my_has_cand = 1u;
            break;
        }
    }
    if (!__any_sync(0xFFFFFFFFu, my_has_cand != 0u)) return false;
    const bool wide_slots = (hc > 64u);

    // Step 1: 32-lane parallel per-BB slot `use`/`def` masks (fast 1-word path when `hc <= 64`!)
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = (uint32_t)sm.liv.bb_start[b];
        uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
        uint64_t u0 = 0ULL, u1 = 0ULL, u2 = 0ULL;
        uint64_t d0 = 0ULL, d1 = 0ULL, d2 = 0ULL;
        for (uint32_t i = bs; i < be; i++) {
            const IrOp o = ops[i];
            if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
            if (o.r1 != RBP && o.r2 != RBP) continue;
            uint8_t mw = 0u; bool is_xmm = false;
            if (is_mem_load_op(o.op, mw, is_xmm) && o.r2 == RBP) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                    uint8_t idx = wscr.ht_idx_of[s];
                    if (idx < MAX_CLEAN_SLOTS) {
                        uint64_t bit = 1ULL << (idx & 63u);
                        if      (idx < 64u)  u0 |= (bit & ~d0);
                        else if (idx < 128u) u1 |= (bit & ~d1);
                        else                 u2 |= (bit & ~d2);
                    }
                }
            } else if (is_mem_store_op(o.op, mw, is_xmm) && o.r1 == RBP) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && mw >= wscr.ht_max_load_w[s]) {
                    uint8_t idx = wscr.ht_idx_of[s];
                    if (idx < MAX_CLEAN_SLOTS) {
                        uint64_t bit = 1ULL << (idx & 63u);
                        if      (idx < 64u)  d0 |= bit;
                        else if (idx < 128u) d1 |= bit;
                        else                 d2 |= bit;
                    }
                }
            }
        }
        wscr.slot_use[b][0] = u0; wscr.slot_def[b][0] = d0; wscr.slot_in[b][0] = u0; wscr.slot_out[b][0] = 0ULL;
        if (wide_slots) {
            wscr.slot_use[b][1] = u1; wscr.slot_use[b][2] = u2;
            wscr.slot_def[b][1] = d1; wscr.slot_def[b][2] = d2;
            wscr.slot_in[b][1]  = u1; wscr.slot_in[b][2]  = u2;
            wscr.slot_out[b][1] = 0ULL; wscr.slot_out[b][2] = 0ULL;
        }
    }
    __syncwarp();

    // Step 2: Fast backward fixed-point over `num_bbs <= 256` BBs
    uint32_t converged = 0u;
    if (lane == 0u) {
        if (!wide_slots) {
            for (uint32_t iter = 0u; iter < 32u; iter++) {
                bool chg = false;
                for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                    uint32_t b = (uint32_t)bi;
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint64_t o0 = 0ULL;
                    if (efl & 8u) { o0 = ~0ULL; }
                    else {
                        if (efl & 1u) o0 |= wscr.slot_in[sm.liv.succ0[b]][0];
                        if (efl & 2u) o0 |= wscr.slot_in[sm.liv.succ1[b]][0];
                    }
                    wscr.slot_out[b][0] = o0;
                    uint64_t i0 = wscr.slot_use[b][0] | (o0 & ~wscr.slot_def[b][0]);
                    if (i0 != wscr.slot_in[b][0]) { wscr.slot_in[b][0] = i0; chg = true; }
                }
                if (!chg) { converged = 1u; break; }
            }
        } else {
            for (uint32_t iter = 0u; iter < 32u; iter++) {
                bool chg = false;
                for (int32_t bi = (int32_t)num_bbs - 1; bi >= 0; bi--) {
                    uint32_t b = (uint32_t)bi;
                    uint8_t efl = sm.liv.exit_fl[b];
                    uint64_t o0 = 0ULL, o1 = 0ULL, o2 = 0ULL;
                    if (efl & 8u) {
                        o0 = ~0ULL; o1 = ~0ULL; o2 = ~0ULL;
                    } else {
                        if (efl & 1u) {
                            uint8_t s0 = sm.liv.succ0[b];
                            o0 |= wscr.slot_in[s0][0]; o1 |= wscr.slot_in[s0][1]; o2 |= wscr.slot_in[s0][2];
                        }
                        if (efl & 2u) {
                            uint8_t s1 = sm.liv.succ1[b];
                            o0 |= wscr.slot_in[s1][0]; o1 |= wscr.slot_in[s1][1]; o2 |= wscr.slot_in[s1][2];
                        }
                    }
                    wscr.slot_out[b][0] = o0; wscr.slot_out[b][1] = o1; wscr.slot_out[b][2] = o2;
                    uint64_t i0 = wscr.slot_use[b][0] | (o0 & ~wscr.slot_def[b][0]);
                    uint64_t i1 = wscr.slot_use[b][1] | (o1 & ~wscr.slot_def[b][1]);
                    uint64_t i2 = wscr.slot_use[b][2] | (o2 & ~wscr.slot_def[b][2]);
                    if (i0 != wscr.slot_in[b][0] || i1 != wscr.slot_in[b][1] || i2 != wscr.slot_in[b][2]) {
                        wscr.slot_in[b][0] = i0; wscr.slot_in[b][1] = i1; wscr.slot_in[b][2] = i2;
                        chg = true;
                    }
                }
                if (!chg) { converged = 1u; break; }
            }
        }
    }
    if (__shfl_sync(0xFFFFFFFFu, converged, 0) == 0u) return false;

    // Step 3: 32-lane parallel per-BB backward sweep killing every dead store to an unescaped stack slot!
    uint32_t my_killed = 0u;
    for (uint32_t b = lane; b < num_bbs; b += 32u) {
        uint32_t bs = (uint32_t)sm.liv.bb_start[b];
        uint32_t be = (b + 1u < num_bbs) ? (uint32_t)sm.liv.bb_start[b + 1u] : n;
        uint64_t l0 = wscr.slot_out[b][0];
        uint64_t l1 = wide_slots ? wscr.slot_out[b][1] : 0ULL;
        uint64_t l2 = wide_slots ? wscr.slot_out[b][2] : 0ULL;
        for (int32_t ii = (int32_t)be - 1; ii >= (int32_t)bs; ii--) {
            uint32_t i = (uint32_t)ii;
            if (i < 3u) continue;
            IrOp& o = ops[i];
            if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
            if (o.r1 != RBP && o.r2 != RBP) continue;
            uint8_t mw = 0u; bool is_xmm = false;
            if (is_mem_store_op(o.op, mw, is_xmm) && o.r1 == RBP) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                    uint8_t idx = wscr.ht_idx_of[s];
                    if (idx < MAX_CLEAN_SLOTS) {
                        uint64_t bit = 1ULL << (idx & 63u);
                        bool is_live = (idx < 64u) ? ((l0 & bit) != 0ULL)
                                     : (idx < 128u ? ((l1 & bit) != 0ULL) : ((l2 & bit) != 0ULL));
                        if (!is_live) {
                            o = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                            my_killed = 1u;
                            continue;
                        }
                        if (mw >= wscr.ht_max_load_w[s]) {
                            if      (idx < 64u)  l0 &= ~bit;
                            else if (idx < 128u) l1 &= ~bit;
                            else                 l2 &= ~bit;
                        }
                    }
                }
            } else if (is_mem_load_op(o.op, mw, is_xmm) && o.r2 == RBP) {
                int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                    uint8_t idx = wscr.ht_idx_of[s];
                    if (idx < MAX_CLEAN_SLOTS) {
                        uint64_t bit = 1ULL << (idx & 63u);
                        if      (idx < 64u)  l0 |= bit;
                        else if (idx < 128u) l1 |= bit;
                        else                 l2 |= bit;
                    }
                }
            }
        }
    }
    return (__any_sync(0xFFFFFFFFu, my_killed != 0u) != 0);
}

__device__ __noinline__ bool run_step_s3_sroa_forward_dse(
    IrOp* ops, uint32_t n, uint32_t lane, SroaWarpSmem& sm, WorkerScratch& wscr, bool slots_fresh, bool allow_multi_pass)
{
    bool fresh = slots_fresh;
    bool need_full_reclass = false;
    bool op_ef_fresh = false;
    bool sm_liv_fresh = false;
    bool need_final_sweep = false;
    bool did_any_change = false;
    int max_s3_passes = (allow_multi_pass && n <= 2048u) ? 4 : 1;
    for (int pass = 0; pass < max_s3_passes; pass++) {
        if (!fresh) {
            if (pass == 0 || need_full_reclass) {
                classify_rbp_slots(ops, n, lane, sm, wscr, false);
                need_full_reclass = false;
            } else {
                recount_rbp_slot_uses(ops, n, lane, sm);
            }
            fresh = true;
        }
        if (sm.ht_ovf != 0u || sm.ht_count == 0u) break;

        // Fast 32-lane check: if ZERO unescaped slots have any store, forwarding & slot-DSE cannot do anything!
        uint32_t hc = sm.ht_count;
        uint32_t my_has_clean_st = 0u;
        for (uint32_t idx = lane; idx < hc; idx += 32u) {
            uint32_t s = (uint32_t)sm.ht_used[idx];
            if ((sm.ht_flags[s] & 1u) == 0u && sm.stores(s) >= 1u) { my_has_clean_st = 1u; break; }
        }
        if (!__any_sync(0xFFFFFFFFu, my_has_clean_st != 0u)) break;

        // Precompute `op_gd`/`op_xd` AND pre-classify clean RBP slot indices into `wscr.idx_map[i]` in 32-lane parallel!
        // Encoding in `wscr.idx_map[i]`:
        //   0x0000: pure non-RBP/non-move/non-barrier op (fast path skips all switches & slot_ht_find!)
        //   0x1000 | (mw_enc<<9) | (is_xmm<<8) | s : clean RBP store to slot s
        //   0x2000 | (mw_enc<<9) | (is_xmm<<8) | s : clean RBP load from slot s
        //   0x3000 : MOV_RR64 / MOVSD_RR / MOVSS_RR
        //   0x4000 : BB/call barrier
        //   0x8000 bit = (ops[i].flags & 1u) branch target!
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            uint16_t tag = (o.flags & 1u) ? 0x8000u : 0u;
            if (op == IR_NOP) {
                if (!op_ef_fresh) { wscr.op_gd[i] = 0u; wscr.op_xd[i] = 0u; }
                wscr.idx_map[i] = tag;
                continue;
            }
            if (!op_ef_fresh) {
                OpEffects ef = ir_op_reg_effects_pod(o);
                wscr.op_gd[i] = ef.gd;
                wscr.op_xd[i] = ef.xd;
            }
            uint8_t mw = 0u; bool is_xmm = false;
            if ((o.flags & 0x30u) == 0u && o.r1 == RBP && is_mem_store_op(op, mw, is_xmm)) {
                int32_t d = (int32_t)(int64_t)o.imm;
                if (d < 0) {
                    int s = slot_ht_find(sm, d);
                    if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                        uint16_t wenc = (mw == 8u) ? 3u : (mw == 4u ? 2u : (mw == 2u ? 1u : 0u));
                        tag |= (uint16_t)(0x1000u | (wenc << 9) | (is_xmm ? 0x0100u : 0u) | (uint16_t)s);
                    }
                }
            } else if ((o.flags & 0x30u) == 0u && o.r2 == RBP && is_mem_load_op(op, mw, is_xmm)) {
                int32_t d = (int32_t)(int64_t)o.imm;
                if (d < 0) {
                    int s = slot_ht_find(sm, d);
                    if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u) {
                        uint16_t wenc = (mw == 8u) ? 3u : (mw == 4u ? 2u : (mw == 2u ? 1u : 0u));
                        tag |= (uint16_t)(0x2000u | (wenc << 9) | (is_xmm ? 0x0100u : 0u) | (uint16_t)s);
                    }
                }
            } else if (op == IR_MOV_RR64 || op == IR_MOVSD_RR || op == IR_MOVSS_RR) {
                tag |= 0x3000u;
            } else if (op == IR_MOVQ_RX || op == IR_MOVD_RX ||
                       ((o.flags & 0x30u) == 0u && (op == IR_MOV_MR64 || op == IR_MOV_MR32))) {
                tag |= 0x5000u;
            } else if (op == IR_JMP || op == IR_JCC || op == IR_RET || op == IR_LEAVE ||
                       op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM || op == IR_RAW_BYTES ||
                       op == IR_REP_MOVSB || op == IR_REP_STOSB) {
                tag |= 0x4000u;
            }
            wscr.idx_map[i] = tag;
        }
        __syncwarp();
        op_ef_fresh = true;

        // O(1) SMEM-resident Generation-Indexed Intra-block Store-to-Load Forwarding + Transitive Aliasing + Overwritten-Store DSE
        // NOTE: `sm.sv` shares a union with `sm.liv`, so initializing `sm.sv` invalidates `sm.liv`!
        sm_liv_fresh = false;
        for (uint32_t s = lane; s < SLOT_HT_CAP; s += 32u) {
            sm.sv.sv_bb_epoch[s]   = 0u;
            sm.sv.sv_write_gen[s]  = 1u;
            sm.sv.sv_reg_gen[s]    = 0u;
            sm.sv.sv_alias_gen[s]  = 0u;
            sm.sv.sv_alias_slot[s] = -1;
            sm.sv.sv_pend_store[s] = -1;
            sm.sv.sv_reg[s]        = -1;
            sm.sv.sv_width[s]      = 0u;
        }
        if (lane < 32u) {
            sm.sv.cur_reg_gen[lane]  = 1u;
            sm.sv.reg_slot[lane]     = -1;
            sm.sv.reg_slot_gen[lane] = 0u;
        }
        if (lane < 16u) {
            sm.sv.gp_xmm_src[lane] = -1;
            sm.sv.gp_xmm_w[lane]   = 0u;
            sm.sv.gp_xmm_gen[lane] = 0u;
        }
        __syncwarp();

        uint32_t fwd_changed_u = 0u;
        if (lane == 0u) {
            uint16_t bb_epoch = 1u;
            uint32_t reg_slot_mask = 0u; // bit r = reg_slot[r] is active in this BB (O(1) reset_bb!)
            uint32_t live_reg_mask = 0u; // bit r = at least one slot/gp_xmm in this BB references cur_reg_gen[r]
            uint16_t gp_xmm_mask   = 0u; // bit r = GP reg r currently mirrors a live XMM reg in gp_xmm_src[r]
            uint16_t* cur_reg_gen  = sm.sv.cur_reg_gen;
            int16_t*  reg_slot     = sm.sv.reg_slot;
            uint16_t* reg_slot_gen = sm.sv.reg_slot_gen;

            auto reset_bb = [&]() {
                bb_epoch++; // max MAX_OPT_IR_OPS = 20480 < 65535 -> cannot wrap!
                reg_slot_mask = 0u;
                live_reg_mask = 0u;
                gp_xmm_mask   = 0u;
            };

            auto set_reg_slot = [&](uint8_t renc, int16_t sl, uint16_t gen) {
                if (sl >= 0) {
                    reg_slot[renc]     = sl;
                    reg_slot_gen[renc] = gen;
                    reg_slot_mask |= (1u << renc);
                } else {
                    reg_slot_mask &= ~(1u << renc);
                }
            };

            auto clobber_reg = [&](uint8_t renc) {
                uint32_t rbit = 1u << renc;
                reg_slot_mask &= ~rbit;
                if (renc < 16u) gp_xmm_mask &= (uint16_t)~rbit;
                if (live_reg_mask & rbit) {
                    cur_reg_gen[renc]++;
                    live_reg_mask &= ~rbit;
                }
            };

            auto set_gp_xmm = [&](uint8_t gr, uint8_t xr, uint8_t w) {
                if (gr < 16u && gr != RSP && gr != RBP && xr < 16u && (w == 8u || w == 4u)) {
                    uint8_t xenc = (uint8_t)(16u + xr);
                    sm.sv.gp_xmm_src[gr] = (int8_t)xr;
                    sm.sv.gp_xmm_w[gr]   = w;
                    sm.sv.gp_xmm_gen[gr] = cur_reg_gen[xenc];
                    gp_xmm_mask   |= (uint16_t)(1u << gr);
                    live_reg_mask |= (1u << xenc);
                }
            };

            auto get_gp_live_xmm = [&](uint8_t gr, uint8_t req_w) -> int8_t {
                if (gr >= 16u || (gp_xmm_mask & (1u << gr)) == 0u) return -1;
                int8_t xr = sm.sv.gp_xmm_src[gr];
                if (xr >= 0 && sm.sv.gp_xmm_w[gr] == req_w &&
                    sm.sv.gp_xmm_gen[gr] == cur_reg_gen[(uint8_t)(16u + (uint8_t)xr)]) {
                    return xr;
                }
                if (xr < 0 || sm.sv.gp_xmm_gen[gr] != cur_reg_gen[(uint8_t)(16u + (uint8_t)xr)]) {
                    gp_xmm_mask &= (uint16_t)~(1u << gr);
                }
                return -1;
            };

            auto get_valid_reg_slot = [&](uint8_t renc) -> int16_t {
                if ((reg_slot_mask & (1u << renc)) == 0u) return -1;
                int16_t rs = reg_slot[renc];
                if (rs >= 0 && reg_slot_gen[renc] == sm.sv.sv_write_gen[rs]) return rs;
                reg_slot_mask &= ~(1u << renc);
                return -1;
            };

            auto ensure_slot_bb = [&](int s) {
                if (sm.sv.sv_bb_epoch[s] != bb_epoch) {
                    sm.sv.sv_bb_epoch[s]   = bb_epoch;
                    sm.sv.sv_reg[s]        = -1;
                    sm.sv.sv_alias_slot[s] = -1;
                    sm.sv.sv_pend_store[s] = -1;
                    sm.sv.sv_width[s]      = 0u;
                }
            };

            auto get_slot_live_reg = [&](int s) -> int8_t {
                if (sm.sv.sv_bb_epoch[s] != bb_epoch) return -1;
                int8_t r = sm.sv.sv_reg[s];
                if (r >= 0 && sm.sv.sv_reg_gen[s] == cur_reg_gen[(uint8_t)r]) return r;
                sm.sv.sv_reg[s] = -1;
                return -1;
            };

            auto get_slot_live_alias = [&](int s) -> int16_t {
                if (sm.sv.sv_bb_epoch[s] != bb_epoch) return -1;
                int16_t a = sm.sv.sv_alias_slot[s];
                if (a >= 0 && sm.sv.sv_alias_gen[s] == sm.sv.sv_write_gen[a]) return a;
                sm.sv.sv_alias_slot[s] = -1;
                return -1;
            };

            for (uint32_t i = 0u; i < n; i++) {
                uint16_t tag = wscr.idx_map[i];
                if (tag & 0x8000u) reset_bb();
                uint16_t kind = tag & 0x7000u;

                // Ultra-fast path for ~65% of ops (ALU/shift/imm/non-RBP): ZERO ops[i] read, ZERO slot_ht_find!
                if (kind == 0u) {
                    uint32_t active = live_reg_mask | reg_slot_mask | (uint32_t)gp_xmm_mask;
                    if (active == 0u) continue;
                    uint32_t dmask = ((uint32_t)wscr.op_gd[i]) | ((uint32_t)wscr.op_xd[i] << 16);
                    uint32_t hit = dmask & active;
                    while (hit != 0u) {
                        int b = __ffs((int)hit) - 1;
                        hit &= (hit - 1u);
                        clobber_reg((uint8_t)b);
                    }
                    continue;
                }

                if (kind == 0x4000u) {
                    reset_bb();
                    continue;
                }

                IrOp o = ops[i];
                uint8_t op = o.op;

                // D. `MOVQ_RX`/`MOVD_RX` XMM->GP bit-copy tracking & non-RBP FP store zero-domain-crossing rewrite!
                if (kind == 0x5000u) {
                    if (op == IR_MOVQ_RX || op == IR_MOVD_RX) {
                        uint8_t sw = (op == IR_MOVQ_RX) ? 8u : 4u;
                        uint8_t xenc = (uint8_t)(16u + o.r2);
                        int16_t src_s = (o.r2 < 16u) ? get_valid_reg_slot(xenc) : -1;
                        uint16_t sg   = (src_s >= 0) ? reg_slot_gen[xenc] : 0u;
                        if (o.r1 < 16u) {
                            clobber_reg(o.r1);
                            set_gp_xmm(o.r1, o.r2, sw);
                            if (src_s >= 0 && sm.sv.sv_width[src_s] == sw) {
                                set_reg_slot(o.r1, src_s, sg);
                            }
                        }
                    } else if ((op == IR_MOV_MR64 || op == IR_MOV_MR32) && (o.flags & 0x30u) == 0u) {
                        uint8_t sw = (op == IR_MOV_MR64) ? 8u : 4u;
                        int8_t xs = get_gp_live_xmm(o.r2, sw);
                        if (xs >= 0) {
                            ops[i] = {(uint8_t)(sw == 8u ? IR_MOVSD_MX : IR_MOVSS_MX), o.r1, (uint8_t)xs, o.flags, 0u, o.imm};
                            fwd_changed_u = 1u;
                        }
                    }
                    continue;
                }

                // A. Pre-resolved Clean Memory Store to `[RBP + d]` (ZERO slot_ht_find!)
                if (kind == 0x1000u) {
                    int s = (int)(tag & 0xFFu);
                    bool is_xmm = (tag & 0x0100u) != 0u;
                    uint8_t mw = (uint8_t)(1u << ((tag >> 9) & 3u));
                    ensure_slot_bb(s);
                    if (sm.sv.sv_pend_store[s] >= 0 && mw >= sm.sv.sv_width[s]) {
                        uint32_t pi = (uint32_t)sm.sv.sv_pend_store[s];
                        ops[pi] = {IR_NOP, 0, 0, (uint8_t)(ops[pi].flags & 1u), 0u, 0ULL};
                        fwd_changed_u = 1u;
                    }
                    sm.sv.sv_write_gen[s]++;
                    if (sm.sv.sv_write_gen[s] == 0u) sm.sv.sv_write_gen[s] = 1u;

                    // Zero-domain-crossing rewrite: if storing GP reg `r2` that mirrors a live XMM reg `xs`,
                    // rewrite `MOV_MR64/32 [RBP+d], r2` -> `MOVSD_MX/MOVSS_MX [RBP+d], xs` directly!
                    uint8_t src_enc = (uint8_t)(is_xmm ? (16u + o.r2) : o.r2);
                    if (!is_xmm && (mw == 8u || mw == 4u) && o.r2 < 16u) {
                        int8_t xs = get_gp_live_xmm(o.r2, mw);
                        if (xs >= 0) {
                            o.op = (mw == 8u) ? IR_MOVSD_MX : IR_MOVSS_MX;
                            o.r2 = (uint8_t)xs;
                            ops[i] = o;
                            is_xmm = true;
                            src_enc = (uint8_t)(16u + (uint8_t)xs);
                            fwd_changed_u = 1u;
                        }
                    }

                    int16_t root_alias = -1;
                    int16_t rs_slot = (src_enc < 32u) ? get_valid_reg_slot(src_enc) : -1;
                    if (rs_slot >= 0 && rs_slot != (int16_t)s &&
                        (sm.ht_flags[rs_slot] & 1u) == 0u && sm.sv.sv_width[rs_slot] == mw) {
                        int16_t ra = get_slot_live_alias(rs_slot);
                        root_alias = (ra >= 0 && ra != (int16_t)s && sm.sv.sv_width[ra] == mw) ? ra : rs_slot;
                    }
                    sm.sv.sv_reg[s]        = (int8_t)src_enc;
                    sm.sv.sv_reg_gen[s]    = (src_enc < 32u) ? cur_reg_gen[src_enc] : 0u;
                    if (src_enc < 32u) live_reg_mask |= (1u << src_enc);
                    sm.sv.sv_alias_slot[s] = root_alias;
                    sm.sv.sv_alias_gen[s]  = (root_alias >= 0) ? sm.sv.sv_write_gen[root_alias] : 0u;
                    sm.sv.sv_pend_store[s] = (int16_t)i;
                    sm.sv.sv_width[s]      = mw;
                    if (src_enc < 32u) {
                        int16_t eff = (root_alias >= 0) ? root_alias : (int16_t)s;
                        set_reg_slot(src_enc, eff, sm.sv.sv_write_gen[eff]);
                    }
                    continue;
                }

                // B. Pre-resolved Clean Memory Load from `[RBP + d]` (ZERO slot_ht_find!)
                if (kind == 0x2000u) {
                    int s = (int)(tag & 0xFFu);
                    bool is_xmm = (tag & 0x0100u) != 0u;
                    uint8_t mw = (uint8_t)(1u << ((tag >> 9) & 3u));
                    ensure_slot_bb(s);
                    uint8_t dst_enc = (uint8_t)(is_xmm ? (16u + o.r1) : o.r1);
                    bool can_xmm_to_gp = !(op == IR_MOVSXD_RM || op == IR_MOVZX_RM16 ||
                                           op == IR_MOVSX_RM16 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM8);

                    bool width_ok = (sm.sv.sv_width[s] == mw);
                    int8_t  freg = width_ok ? get_slot_live_reg(s) : -1;
                    int16_t root = width_ok ? get_slot_live_alias(s) : -1;
                    if (freg < 0 && root >= 0 && root != (int16_t)s && sm.sv.sv_width[root] == mw) {
                        freg = get_slot_live_reg(root);
                    }
                    // Prefer same-domain XMM register over GP->XMM (`MOVQ_XR`) cross-domain transfer!
                    if (is_xmm && freg >= 0 && freg < 16) {
                        int8_t xs = get_gp_live_xmm((uint8_t)freg, mw);
                        if (xs >= 0) {
                            freg = (int8_t)(16 + xs);
                        } else if (root >= 0 && root != (int16_t)s && sm.sv.sv_width[root] == mw) {
                            int8_t rf = get_slot_live_reg(root);
                            if (rf >= 16) freg = rf;
                        }
                    }
                    // NEVER forward an XMM load (`MOVSD_XM`/`MOVSS_XM`) from a GP register (`freg < 16`):
                    // redirect to `root` (if aliased) or keep the FP load so `k_xmm_promote` promotes all
                    // fields (e.g. `Vec3.x/y/z`) cleanly into XMM registers with zero `MOVQ` domain crossings!
                    if (is_xmm && freg >= 0 && freg < 16) {
                        freg = -1;
                    }

                    if (freg >= 0 && (can_xmm_to_gp || freg < 16)) {
                        clobber_reg(dst_enc);
                        emit_forwarded_load(o, op, (uint8_t)freg);
                        ops[i] = o;
                        fwd_changed_u = 1u;
                        if (!is_xmm && freg >= 16 && (mw == 8u || mw == 4u)) {
                            set_gp_xmm(o.r1, (uint8_t)(freg - 16), mw);
                        }
                        int16_t eff_slot = (root >= 0) ? root : (int16_t)s;
                        set_reg_slot(dst_enc, eff_slot, sm.sv.sv_write_gen[eff_slot]);
                        if (get_slot_live_reg(s) < 0 || (is_xmm && get_slot_live_reg(s) < 16)) {
                            sm.sv.sv_reg[s]     = (int8_t)dst_enc;
                            sm.sv.sv_reg_gen[s] = cur_reg_gen[dst_enc];
                            live_reg_mask |= (1u << dst_enc);
                        }
                        continue;
                    }

                    if (root >= 0 && root != (int16_t)s && (sm.ht_flags[root] & 1u) == 0u && sm.sv.sv_width[root] == mw) {
                        ensure_slot_bb(root);
                        o.imm = (uint64_t)(int64_t)sm.ht_disp[root];
                        ops[i] = o;
                        fwd_changed_u = 1u;
                        sm.sv.sv_pend_store[root] = -1;
                        clobber_reg(dst_enc);
                        set_reg_slot(dst_enc, root, sm.sv.sv_write_gen[root]);
                        sm.sv.sv_reg[root]       = (int8_t)dst_enc;
                        sm.sv.sv_reg_gen[root]   = cur_reg_gen[dst_enc];
                        live_reg_mask |= (1u << dst_enc);
                        continue;
                    }

                    sm.sv.sv_pend_store[s]   = -1;
                    sm.sv.sv_width[s]        = mw;
                    clobber_reg(dst_enc);
                    set_reg_slot(dst_enc, (int16_t)s, sm.sv.sv_write_gen[s]);
                    sm.sv.sv_reg[s]          = (int8_t)dst_enc;
                    sm.sv.sv_reg_gen[s]      = cur_reg_gen[dst_enc];
                    live_reg_mask |= (1u << dst_enc);
                    continue;
                }

                // C. Register-to-register copy preserves `reg_slot` and `gp_xmm_src` provenance
                if (op == IR_MOV_RR64 && o.r1 < 16u && o.r2 < 16u && o.r1 != RSP && o.r1 != RBP) {
                    int16_t src_s = get_valid_reg_slot(o.r2);
                    uint16_t sg   = (src_s >= 0) ? reg_slot_gen[o.r2] : 0u;
                    int8_t  gx8   = get_gp_live_xmm(o.r2, 8u);
                    int8_t  gx4   = (gx8 < 0) ? get_gp_live_xmm(o.r2, 4u) : -1;
                    clobber_reg(o.r1);
                    set_reg_slot(o.r1, src_s, sg);
                    if (gx8 >= 0)      set_gp_xmm(o.r1, (uint8_t)gx8, 8u);
                    else if (gx4 >= 0) set_gp_xmm(o.r1, (uint8_t)gx4, 4u);
                    continue;
                }
                if ((op == IR_MOVSD_RR || op == IR_MOVSS_RR) && o.r1 < 16u && o.r2 < 16u) {
                    uint8_t d_enc = (uint8_t)(16u + o.r1);
                    uint8_t s_enc = (uint8_t)(16u + o.r2);
                    int16_t src_s = get_valid_reg_slot(s_enc);
                    uint16_t sg   = (src_s >= 0) ? reg_slot_gen[s_enc] : 0u;
                    clobber_reg(d_enc);
                    if (src_s >= 0 && sm.sv.sv_width[src_s] == (op == IR_MOVSD_RR ? 8u : 4u)) {
                        set_reg_slot(d_enc, src_s, sg);
                    }
                    continue;
                }
            }
        }
        bool fwd_changed = (__shfl_sync(0xFFFFFFFFu, fwd_changed_u, 0) != 0u);

        // Function-Wide Dead Stack Slot Store Elimination (unescaped slots with 0 remaining loads!)
        if (fwd_changed) {
            recount_rbp_slot_uses(ops, n, lane, sm);
            fresh = true;
            did_any_change = true;
        }
        bool dse_changed = false;
        if (sm.ht_ovf == 0u) {
            uint32_t my_dse = 0u;
            for (uint32_t i = lane; i < n; i += 32u) {
                IrOp o = ops[i];
                uint8_t mw = 0u; bool is_xmm = false;
                if ((o.flags & 0x30u) == 0u && o.r1 == RBP && is_mem_store_op(o.op, mw, is_xmm)) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    int s = slot_ht_find(sm, d);
                    if (s >= 0 && (sm.ht_flags[s] & 1u) == 0u && sm.loads(s) == 0u) {
                        ops[i] = {IR_NOP, 0, 0, (uint8_t)(o.flags & 1u), 0u, 0ULL};
                        my_dse = 1u;
                    }
                }
            }
            dse_changed = (__any_sync(0xFFFFFFFFu, my_dse != 0u) != 0);
            if (dse_changed) { fresh = false; did_any_change = true; }
        }

        if (!fwd_changed && !dse_changed) break;

        if (!fresh) { recount_rbp_slot_uses(ops, n, lane, sm); fresh = true; }
        bool killed_lea = false;
        if (sweep_dead_pure_defs(ops, n, lane, sm, wscr, &killed_lea)) {
            fresh = false;
            did_any_change = true;
            op_ef_fresh = false;
            if (killed_lea && pass == 0 && n <= 4096u) {
                need_full_reclass = true;
                max_s3_passes = 2;
            }
        } else {
            op_ef_fresh = true;
        }
        sm_liv_fresh = true;
        need_final_sweep = false;
        if (!fwd_changed && !need_full_reclass) break;
    }

    // Final dead-pure-def sweep + ONCE CFG-aware stack-slot DSE ONLY when changes occurred!
    if (did_any_change) {
        if (!fresh) { recount_rbp_slot_uses(ops, n, lane, sm); fresh = true; }
        if (need_final_sweep) {
            if (sweep_dead_pure_defs(ops, n, lane, sm, wscr)) {
                recount_rbp_slot_uses(ops, n, lane, sm);
            }
            sm_liv_fresh = true;
        }
        if (n <= 2560u && sm.ht_ovf == 0u && sm.ht_count > 0u && sm.ht_count <= MAX_CLEAN_SLOTS) {
            uint32_t hc = sm.ht_count;
            uint32_t my_cfg_cand = 0u;
            for (uint32_t idx = lane; idx < hc; idx += 32u) {
                uint32_t s = (uint32_t)sm.ht_used[idx];
                if ((sm.ht_flags[s] & 1u) == 0u && sm.stores(s) >= 2u && sm.loads(s) >= 1u) {
                    my_cfg_cand = 1u;
                    break;
                }
            }
            if (__any_sync(0xFFFFFFFFu, my_cfg_cand != 0u)) {
                if (!sm_liv_fresh) compute_exact_liveness(ops, n, lane, sm, wscr);
                if (run_cfg_slot_dse(ops, n, lane, sm, wscr)) {
                    recount_rbp_slot_uses(ops, n, lane, sm);
                    sweep_dead_pure_defs(ops, n, lane, sm, wscr);
                }
            }
        }
    }
    return did_any_change;
}

// ============================================================
// Fallthrough-Jump Elimination, Jump Threading & Exact `IR_NOP` Compaction (32-lane parallel!)
// (Always preserves `ops[2] = IR_PROLOGUE_SUB_RSP`!)
// ============================================================
__device__ __noinline__ uint32_t compact_nops_and_thread_jumps(
    IrOp* ops, uint32_t n, uint32_t lane, WorkerScratch& wscr, uint32_t* loc = nullptr)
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

// Check if function contains inline asm, barrier, raw bytes, computed goto, or setjmp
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

// Normalize `ParseLean` prologue (`ops[0]=PUSH RBP; ops[1]=MOV RBP,RSP; ops[2]=SUB_RI64 RSP,fsz | NOP`)
// to `IR_PROLOGUE_SUB_RSP` so both inlining frame growth and downstream `opt_regalloc` work uniformly!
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

// In-place small `IR_REP_MOVSB` (<= 40B) unroller for mega-functions (`n > MAX_OPT_IR_OPS`, e.g. SQLite `yy_reduce` / `sqlite3VdbeExec`!)
// Replaces 10-op `emit_store_slow` wrappers 100% in-place (ZERO `WorkerScratch` cap, ZERO jump-target remapping!)
__device__ __noinline__ void run_mega_rep_movsb_unroll(
    IrOp* ops, uint32_t n, uint32_t lane, const TuEnv& env)
{
    uint32_t my_haz = 0u, my_rep = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
            (op == IR_LEA && o.r2 == 255u) || (op == IR_CALL_R64 && o.r2 == 1u)) {
            my_haz = 1u;
        } else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)o.imm;
            if (sid < nsyms && is_hazard_callee_hash(env.syms[sid].name_hash)) my_haz = 1u;
        } else if (op == IR_REP_MOVSB) {
            my_rep = 1u;
        }
    }
    if (__any_sync(0xFFFFFFFFu, my_haz != 0u) || !__any_sync(0xFFFFFFFFu, my_rep != 0u)) return;

    refresh_branch_targets(ops, n, lane);

    if (lane == 0u) {
        static constexpr uint16_t RET_GP =
            (uint16_t)((1u << RAX) | (1u << RDX) | (1u << RBX) | (1u << RBP) |
                       (1u << RSP) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));
        static constexpr uint8_t CANDS[8] = {R10, R11, R9, R8, RDX, RCX, RSI, RDI};

        for (uint32_t i = 3u; i + 9u < n; i++) {
            const IrOp o = ops[i];
            if (o.op != IR_PUSH || o.r1 != RDI) continue;
            if ((ops[i+1].flags & 1u) || (ops[i+2].flags & 1u) || (ops[i+3].flags & 1u) ||
                (ops[i+4].flags & 1u) || (ops[i+5].flags & 1u) || (ops[i+6].flags & 1u) ||
                (ops[i+7].flags & 1u) || (ops[i+8].flags & 1u) || (ops[i+9].flags & 1u)) continue;
            if (ops[i+1].op != IR_PUSH || ops[i+1].r1 != RSI ||
                ops[i+2].op != IR_PUSH || ops[i+2].r1 != RCX ||
                ops[i+3].op != IR_MOV_RR64 || ops[i+3].r1 != RSI ||
                ops[i+4].op != IR_LEA || ops[i+4].r1 != RDI || ops[i+4].r2 == 255u ||
                (ops[i+5].op != IR_MOV_RI64 && ops[i+5].op != IR_MOV_RI32) || ops[i+5].r1 != RCX ||
                ops[i+6].op != IR_REP_MOVSB ||
                ops[i+7].op != IR_POP || ops[i+7].r1 != RCX ||
                ops[i+8].op != IR_POP || ops[i+8].r1 != RSI ||
                ops[i+9].op != IR_POP || ops[i+9].r1 != RDI) continue;

            uint8_t  src_r = ops[i+3].r2;
            uint8_t  dst_b = ops[i+4].r2;
            int32_t  dst_d = (int32_t)(int64_t)ops[i+4].imm;
            uint64_t sz64  = (ops[i+5].op == IR_MOV_RI32) ? (uint64_t)(uint32_t)ops[i+5].imm : ops[i+5].imm;
            if (sz64 < 1ULL || sz64 > 40ULL || src_r >= 16u || src_r == RSP ||
                dst_b >= 16u || dst_b == RSP || dst_b == RSI) continue;

            uint32_t sz = (uint32_t)sz64;
            uint32_t nchunks = count_copy_chunks(sz);
            if (nchunks == 0u || 2u * nchunks > 10u) continue;

            // Local forward liveness proof (following up to 2 unconditional IR_JMP hops)
            uint16_t seen_use = 0u, seen_def = 0u;
            uint32_t k = i + 10u;
            uint32_t steps = 0u, hops = 0u;
            while (k < n && steps < 96u) {
                const IrOp ko = ops[k];
                if (ko.op == IR_NOP) { k++; continue; }
                if (ko.op == IR_JMP) {
                    uint32_t t = (uint32_t)ko.imm;
                    if (t < n && hops < 2u) { k = t; hops++; continue; }
                    seen_use |= (uint16_t)~seen_def;
                    break;
                }
                if (ko.op == IR_RET || ko.op == IR_LEAVE || ko.op == IR_UD2) {
                    seen_use |= (uint16_t)(RET_GP & ~seen_def);
                    seen_def = 0xFFFFu;
                    break;
                }
                if (ko.op == IR_JCC || ko.op == IR_CALL_R64 || ko.op == IR_INLINE_ASM || ko.op == IR_RAW_BYTES) {
                    seen_use |= (uint16_t)~seen_def;
                    break;
                }
                OpEffects ef = ir_op_reg_effects_pod(ko);
                seen_use |= (uint16_t)(ef.gu & ~seen_def);
                seen_def |= ef.gd;
                k++;
                steps++;
            }
            uint16_t dead_mask = (uint16_t)(seen_def & ~seen_use);
            int dead_sr = -1;
            for (int ck = 0; ck < 8; ck++) {
                uint8_t r = CANDS[ck];
                if (r != src_r && r != dst_b && (dead_mask & (1u << r)) != 0u) {
                    dead_sr = (int)r;
                    break;
                }
            }

            bool need_push_pop = (dead_sr < 0);
            if (need_push_pop) {
                if (2u * nchunks + 2u > 10u) continue; // > 32B needs a dead reg to fit in 10 ops
                for (int ck = 0; ck < 8; ck++) {
                    uint8_t r = CANDS[ck];
                    if (r != src_r && r != dst_b) { dead_sr = (int)r; break; }
                }
                if (dead_sr < 0) continue;
            }

            uint8_t sr = (uint8_t)dead_sr;
            uint32_t pos = i;
            uint8_t fl = (uint8_t)(o.flags & 1u);
            if (need_push_pop) {
                ops[pos++] = {IR_PUSH, sr, 0u, fl, 0u, 0ULL};
                fl = 0u;
            }
            uint32_t off = 0u, rem = sz;
            while (rem >= 8u) {
                ops[pos++] = {IR_MOV_RM64, sr, src_r, fl, 0u, (uint64_t)(int64_t)off}; fl = 0u;
                ops[pos++] = {IR_MOV_MR64, dst_b, sr, 0u, 0u, (uint64_t)(int64_t)(dst_d + (int32_t)off)};
                off += 8u; rem -= 8u;
            }
            if (rem >= 4u) {
                ops[pos++] = {IR_MOV_RM32, sr, src_r, fl, 0u, (uint64_t)(int64_t)off}; fl = 0u;
                ops[pos++] = {IR_MOV_MR32, dst_b, sr, 0u, 0u, (uint64_t)(int64_t)(dst_d + (int32_t)off)};
                off += 4u; rem -= 4u;
            }
            if (rem >= 2u) {
                ops[pos++] = {IR_MOVZX_RM16, sr, src_r, fl, 0u, (uint64_t)(int64_t)off}; fl = 0u;
                ops[pos++] = {IR_MOV_MR16, dst_b, sr, 0u, 0u, (uint64_t)(int64_t)(dst_d + (int32_t)off)};
                off += 2u; rem -= 2u;
            }
            if (rem >= 1u) {
                ops[pos++] = {IR_MOVZX_RM8, sr, src_r, fl, 0u, (uint64_t)(int64_t)off}; fl = 0u;
                ops[pos++] = {IR_MOV_MR8, dst_b, sr, 0u, 0u, (uint64_t)(int64_t)(dst_d + (int32_t)off)};
            }
            if (need_push_pop) {
                ops[pos++] = {IR_POP, sr, 0u, 0u, 0u, 0ULL};
            }
            while (pos < i + 10u) {
                ops[pos++] = {IR_NOP, 0u, 0u, 0u, 0u, 0ULL};
            }
            i += 9u;
        }
    }
    __syncwarp();
}

// Full SROA + Pointer Forwarding + Small `rep movsb` Unrolling + Store-Load Forwarding + DSE + Compaction on 1 job
__device__ inline void run_sroa_clean_on_job(
    uint32_t jid,
    uint32_t lane,
    SroaWarpSmem& sm,
    WorkerScratch& wscr,
    const FuncJob* d_jobs,
    const TuEnv* d_envs,
    IrOp* d_ir_arena,
    uint32_t* d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* d_meta,
    uint32_t* d_ir_loc = nullptr)
{
    const FuncJob fj = d_jobs[jid];
    if (job_is_dead_or_dup(fj)) return;
    const TuEnv& env = d_envs[fj.tu_id];
    if (cf_opt_level(env.compile_flags) < 2u || (env.compile_flags & CF_SYNTAX_ONLY)) return;
    if (lane == 0u) sm.cur_env = &env;
    __syncwarp();

    IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    if (n < 4u) return;
    IrOp* ops = d_ir_arena + fm.ir_off;
    if (n > MAX_OPT_IR_OPS) {
        normalize_prologue_op(ops, n, lane);
        run_mega_rep_movsb_unroll(ops, n, lane, env);
        return;
    }

    // Combined 32-lane hazard + feature scan (zero extra pass!)
    uint32_t my_haz = 0u, my_rep = 0u, my_fp_rsp = 0u, my_lea_rbp = 0u, my_lea_sib = 0u, my_rbp_mem = 0u, my_nop = 0u, my_push = 0u, my_clabel = 0u;
    uint32_t nsyms = env.num_syms;
    for (uint32_t i = lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_NOP) {
            my_nop = 1u;
        } else if (op == IR_CLABEL) {
            my_clabel = 1u;
        } else if (op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES) {
            my_haz = 1u;
        } else if ((op == IR_LEA && o.r2 == 255u) || (op == IR_CALL_R64 && o.r2 == 1u)) {
            my_haz = 1u;
        } else if (op == IR_CALL_SYM) {
            uint32_t sid = (uint32_t)o.imm;
            if (sid < nsyms && is_hazard_callee_hash(env.syms[sid].name_hash)) my_haz = 1u;
        } else if (op == IR_REP_MOVSB) {
            if (i == 0u || (ops[i - 1u].op != IR_MOV_RI64 && ops[i - 1u].op != IR_MOV_RI32) || ops[i - 1u].imm <= 64ULL) {
                my_rep = 1u;
            }
        } else if ((op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RSP && (int64_t)o.imm == 0LL) {
            my_fp_rsp = 1u;
        } else if (op == IR_LEA && o.r2 == RBP && o.r1 < 16u && o.r1 != RSP && o.r1 != RBP && o.r1 != R11) {
            my_lea_rbp = 1u;
        } else if (op == IR_LEA_SIB) {
            my_lea_rbp = 1u;
            my_lea_sib = 1u;
        } else if (i >= 3u && (o.flags & 0x30u) == 0u &&
                   ((op == IR_PUSH && o.r1 < 16u && o.r1 != RSP) ||
                    (op == IR_MOV_RM64 && o.r2 == RSP && o.r1 < 16u && o.r1 != RSP &&
                     (int64_t)o.imm >= 0LL && ((uint64_t)o.imm & 7ULL) == 0ULL))) {
            my_push = 1u;
        }
        if ((o.r1 == RBP || o.r2 == RBP) && (int32_t)(int64_t)o.imm < 0) my_rbp_mem = 1u;
    }
    if (__any_sync(0xFFFFFFFFu, my_haz != 0u) != 0) return;
    bool has_rep_movsb   = (__any_sync(0xFFFFFFFFu, my_rep != 0u) != 0);
    bool has_fp_rsp_push = (__any_sync(0xFFFFFFFFu, my_fp_rsp != 0u) != 0);
    bool has_lea_rbp     = (__any_sync(0xFFFFFFFFu, my_lea_rbp != 0u) != 0);
    bool has_lea_sib     = (__any_sync(0xFFFFFFFFu, my_lea_sib != 0u) != 0);
    bool has_rbp_mem     = (__any_sync(0xFFFFFFFFu, my_rbp_mem != 0u) != 0);
    bool has_nop         = (__any_sync(0xFFFFFFFFu, my_nop != 0u) != 0);
    bool has_clabel      = (__any_sync(0xFFFFFFFFu, my_clabel != 0u) != 0);
    bool has_push        = (n <= 8192u) && (__any_sync(0xFFFFFFFFu, my_push != 0u) != 0);

    normalize_prologue_op(ops, n, lane);
    if (!has_rep_movsb && !has_fp_rsp_push && !has_lea_rbp && !has_rbp_mem && !has_nop && !has_push && !has_clabel) return;
    if (has_clabel) {
        // Non-hazard function (no inline asm / computed goto): IR_CLABEL emits 0 bytes -> turn into IR_NOP!
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op == IR_CLABEL) {
                ops[i] = {IR_NOP, 0, 0, (uint8_t)(ops[i].flags & 1u), 0u, 0ULL};
            }
        }
        has_nop = true;
        __syncwarp();
    }
    refresh_branch_targets(ops, n, lane);

    // Fold dead `do { ... } while (0)` branches (`MOV r, 0; TEST r, r; JNE/JE tgt`) BEFORE S2/S3/S2d!
    // Eliminates fake loop back-edges in mbedTLS SHA-256/512 `P(...)` macros & opens single-BB forwarding!
    {
        uint32_t my_dead_jcc = 0u;
        for (uint32_t i = 5u + lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            if (o.op == IR_JCC && !(o.flags & 1u) && (o.r1 == 4u || o.r1 == 5u)) {
                const IrOp p1 = ops[i - 1u];
                const IrOp p2 = ops[i - 2u];
                if (!(p1.flags & 1u) && (p1.op == IR_TEST_RR64 || p1.op == IR_TEST_RR32) &&
                    p1.r1 == p1.r2 && p1.r1 < 16u) {
                    bool is_zero = ((p2.op == IR_MOV_RI64 || p2.op == IR_MOV_RI32) && p2.r1 == p1.r1 && p2.imm == 0ULL) ||
                                   ((p2.op == IR_XOR_RR64 || p2.op == IR_XOR_RR32) && p2.r1 == p1.r1 && p2.r2 == p1.r1);
                    if (is_zero) {
                        if (o.r1 == 5u) ops[i] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                        else            ops[i] = {IR_JMP, 0, 0, 0u, 0u, o.imm};
                        my_dead_jcc = 1u;
                    }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_dead_jcc != 0u)) {
            has_nop = true;
            refresh_branch_targets(ops, n, lane);
        }
    }

    // S2 (Pass 1): resolve `PUSH ptr ... POP dst`, `sret` pointer slots & constant-index `IR_LEA_SIB`!
    bool s2_changed = false;
    bool slots_fresh = false;
    if (has_lea_rbp) {
        bool s2_cls_fresh = false;
        s2_changed = run_step_s2_ptr_forward(ops, n, lane, sm, wscr, s2_cls_fresh);
        if (s2_changed) {
            // Iteratively sweep dead `IR_LEA -> ADD -> MOV` address chains so S3/S2d see unescaped scalar slots!
            for (int sw = 0; sw < 3; sw++) {
                if (!sweep_dead_pure_defs(ops, n, lane, sm, wscr)) break;
            }
            slots_fresh = false;
        } else {
            slots_fresh = s2_cls_fresh;
        }
    }

    // S1: unroll small fixed-size `IR_REP_MOVSB` (<= 64 bytes) into scalar 8/4/2/1-byte copies (skip entirely if 0 REP_MOVSB!)
    bool s1_changed = false;
    if (has_rep_movsb) {
        compute_exact_liveness(ops, n, lane, sm, wscr);
        n = run_step_s1_unroll_rep_movsb(ops, n, lane, d_ir_arena, d_ir_bump, ir_arena_cap, fm, wscr, s1_changed, d_ir_loc);
        if (s1_changed) { refresh_branch_targets(ops, n, lane); slots_fresh = false; }
    }

    // S2b: eliminate up to 4-deep nested FP `[RSP]` expression push/pop pairs (skip entirely if 0 FP RSP pushes!)
    bool s2b_changed = false;
    if (has_fp_rsp_push) {
        compute_exact_liveness(ops, n, lane, sm, wscr);
        s2b_changed = run_step_s2b_fp_rsp_elim(ops, n, lane, wscr);
        if (s2b_changed) slots_fresh = false;
    }

    // S2 (Pass 2): ONLY re-run if S1 or S2b actually exposed new pointer patterns!
    if (s1_changed || s2b_changed) {
        bool s2_cls_fresh = false;
        bool s2b_fwd = run_step_s2_ptr_forward(ops, n, lane, sm, wscr, s2_cls_fresh);
        if (s2b_fwd) {
            for (int sw = 0; sw < 3; sw++) {
                if (!sweep_dead_pure_defs(ops, n, lane, sm, wscr)) break;
            }
            slots_fresh = false;
            s2_changed = true;
        } else {
            slots_fresh = s2_cls_fresh;
        }
    }

    // S2c: eliminate general & compound-assignment `PUSH / [RSP+off] PEEK / POP` into scratch regs!
    bool s2c_changed = false;
    if (has_push) {
        s2c_changed = run_step_s2c_push_peek_pop_elim(ops, n, lane, sm, wscr);
        if (s2c_changed) {
            if (has_lea_rbp) {
                bool s2c_cls_fresh = false;
                if (run_step_s2_ptr_forward(ops, n, lane, sm, wscr, s2c_cls_fresh)) {
                    s2_changed = true;
                }
            }
            for (int sw = 0; sw < 3; sw++) {
                if (!sweep_dead_pure_defs(ops, n, lane, sm, wscr)) break;
            }
            slots_fresh = false;
        }
    }

    // S3: SMEM-resident clean-slot store-to-load & transitive slot-copy forwarding + 0-load DSE + CFG slot DSE
    bool s3_changed = false;
    if (has_rbp_mem || s1_changed || s2_changed || s2b_changed) {
        s3_changed = run_step_s3_sroa_forward_dse(ops, n, lane, sm, wscr, slots_fresh, (s1_changed || s2_changed || s2b_changed));
    }
    // Post-S3 constant-index `IR_LEA_SIB` folding: only run if an `IR_LEA_SIB` actually has a nearby `MOV_RI`!
    if (s3_changed && has_lea_sib && n <= 2048u) {
        uint32_t my_const_sib = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op == IR_LEA_SIB) {
                uint32_t lo = (i >= 8u) ? (i - 8u) : 3u;
                for (uint32_t k = lo; k < i; k++) {
                    uint8_t kop = ops[k].op;
                    if (kop == IR_MOV_RI32 || kop == IR_MOV_RI64) { my_const_sib = 1u; break; }
                }
            }
        }
        if (__any_sync(0xFFFFFFFFu, my_const_sib != 0u)) {
            bool dummy_fresh = false;
            if (run_step_s2_ptr_forward(ops, n, lane, sm, wscr, dummy_fresh)) {
                s2_changed = true;
                sweep_dead_pure_defs(ops, n, lane, sm, wscr);
            }
        }
    } else if ((s2_changed || s2c_changed) && !s3_changed) {
        if (sweep_dead_pure_defs(ops, n, lane, sm, wscr)) s3_changed = true;
    }

    // S2d & S2e: Loop local-slot window scalarization + epilogue/tail-only escape un-escaping!
    // Runs AFTER S3 so dead inlined param-spill `IR_LEA`s are already eliminated, and re-runs S3 on unescaped shadow slots!
    bool s2d_changed = false;
    if (!cf_is_opt_size(env.compile_flags) && has_lea_rbp && n <= 8192u) {
        if (s1_changed || s2_changed || s2b_changed || s2c_changed || s3_changed || has_nop) {
            uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
            n = compact_nops_and_thread_jumps(ops, n, lane, wscr, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
            if (lane == 0u) fm.ir_len = n;
            __syncwarp();
        }
        // S2e first: whole-prefix un-escaping for epilogue-`zeroize(&local)` fields (e.g. `local.temp1`, `local.temp2`, or whole structs!)
        {
            bool echg = false;
            n = run_step_s2e_tail_escape_scalarize(
                ops, n, lane, d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wscr, echg, d_ir_loc);
            if (echg) {
                s2d_changed = true;
                refresh_branch_targets(ops, n, lane);
            }
        }
        // S2d: innermost call-free loop local-slot window scalarization (up to 4 hot loops, e.g. SHA-256 Loop 3+4 & SHA-512!)
        for (int wp = 0; wp < 4; wp++) {
            bool wchg = false;
            n = run_step_s2d_loop_window_scalarize(
                ops, n, lane, env, d_ir_arena, d_ir_bump, ir_arena_cap, fm, sm, wscr, wchg, d_ir_loc);
            if (!wchg) break;
            s2d_changed = true;
            refresh_branch_targets(ops, n, lane);
        }
        if (s2d_changed) {
            if (run_step_s3_sroa_forward_dse(ops, n, lane, sm, wscr, false, true)) {
                s3_changed = true;
            }
        }
    }

    // Compact `IR_NOP`s & thread jump chains ONLY if NOPs exist or IR was modified!
    if (s1_changed || s2_changed || s2b_changed || s2c_changed || s2d_changed || s3_changed || has_nop) {
        uint32_t cur_off = __shfl_sync(0xFFFFFFFFu, fm.ir_off, 0);
        uint32_t new_n = compact_nops_and_thread_jumps(ops, n, lane, wscr, d_ir_loc ? (d_ir_loc + cur_off) : nullptr);
        if (lane == 0u) {
            fm.ir_len = new_n;
            d_meta[jid] = fm;
        }
        __syncwarp();
    }
}

// ============================================================
// Kernels: Wave Check, Sym->Job Hash Table, SROA Clean, Callee Classifier, Inliner, XMM Promotion
// ============================================================
__global__ void k_check_any_opt2(const TuEnv* __restrict__ d_envs, uint32_t num_tus, uint32_t* __restrict__ d_any) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t fl = d_envs[tu].compile_flags;
    uint32_t ol = cf_opt_level(fl);
    if (ol >= 2u && (fl & CF_SYNTAX_ONLY) == 0u) {
        uint32_t bits = 1u;
        if (ol >= 3u && !cf_is_opt_size(fl) && (fl & CF_NO_INLINE) == 0u) bits |= 2u;
        atomicOr(d_any, bits);
    }
}

__global__ void k_build_sym_to_job_ht(
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_is_icf_canon,
    uint32_t num_jobs,
    uint64_t* __restrict__ d_ht_key,
    uint32_t* __restrict__ d_ht_jid,
    uint64_t* __restrict__ d_lto_hash,
    uint32_t* __restrict__ d_lto_jid,
    uint32_t ht_mask)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    const FuncJob fj = d_jobs[jid];
    if (d_icf_canon != nullptr && d_is_icf_canon != nullptr && (fj.func_flags & 512u) != 0u) {
        uint32_t c = d_icf_canon[jid];
        if (c < num_jobs) d_is_icf_canon[c] = 1u;
    }
    if (fj.func_flags & 64u) return;
    if ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) return;

    uint64_t key = ((uint64_t)fj.tu_id << 32) | (uint64_t)fj.sym_id;
    uint32_t h = (uint32_t)((key ^ (key >> 32)) * 2654435761ULL) & ht_mask;
    for (uint32_t step = 0u; step <= ht_mask; step++) {
        uint32_t p = (h + step) & ht_mask;
        uint64_t prev = atomicCAS((unsigned long long*)&d_ht_key[p], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)key);
        if (prev == 0xFFFFFFFFFFFFFFFFULL || prev == key) {
            d_ht_jid[p] = jid;
            break;
        }
    }

    // Cross-TU Same-Wave GPU LTO Table (defined, non-weak, non-alias, LINK_GLOBAL, non-noinline functions)
    if (d_lto_hash != nullptr && d_lto_jid != nullptr && (fj.func_flags & 512u) == 0u && fj.error_code == 0) {
        const TuEnv& env = d_envs[fj.tu_id];
        if (fj.sym_id < env.num_syms) {
            const SymRec& sym = env.syms[fj.sym_id];
            if (sym.is_defined && !sym.is_weak && !sym.is_alias &&
                sym.linkage == LINK_GLOBAL && (sym.sym_flags & SYMF_NOINLINE) == 0u &&
                sym.asm_name_len == 0u && sym.name_len > 0u &&
                sym.name_hash != H_MAIN && sym.name_hash != 0xFFFFFFFFFFFFFFFFULL &&
                !is_hazard_callee_hash(sym.name_hash))
            {
                uint64_t nh = sym.name_hash;
                uint32_t lh = (uint32_t)((nh ^ (nh >> 32)) * 2654435761ULL) & ht_mask;
                for (uint32_t step = 0u; step <= ht_mask; step++) {
                    uint32_t p = (lh + step) & ht_mask;
                    uint64_t prev = atomicCAS((unsigned long long*)&d_lto_hash[p], 0xFFFFFFFFFFFFFFFFULL, (unsigned long long)nh);
                    if (prev == 0xFFFFFFFFFFFFFFFFULL) {
                        atomicCAS(&d_lto_jid[p], UINT32_MAX, jid);
                        break;
                    }
                    if (prev == nh) {
                        // Duplicate hash/symbol across TUs -> mark ambiguous so we NEVER cross-TU inline it!
                        atomicExch(&d_lto_jid[p], UINT32_MAX - 1u);
                        break;
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t lookup_sym_job(
    const uint64_t* d_ht_key, const uint32_t* d_ht_jid, uint32_t ht_mask, uint32_t tu_id, uint32_t sym_id)
{
    uint64_t key = ((uint64_t)tu_id << 32) | (uint64_t)sym_id;
    uint32_t h = (uint32_t)((key ^ (key >> 32)) * 2654435761ULL) & ht_mask;
    for (uint32_t step = 0u; step < 64u; step++) {
        uint32_t p = (h + step) & ht_mask;
        uint64_t k = __ldg(&d_ht_key[p]);
        if (k == key) return __ldg(&d_ht_jid[p]);
        if (k == 0xFFFFFFFFFFFFFFFFULL) break;
    }
    return UINT32_MAX;
}

__device__ inline uint32_t lookup_lto_job(
    const uint64_t* d_lto_hash, const uint32_t* d_lto_jid, uint32_t ht_mask,
    const FuncJob* d_jobs, const TuEnv* d_envs, const TuEnv& caller_env, const SymRec& caller_sym)
{
    if (!d_lto_hash || !d_lto_jid) return UINT32_MAX;
    uint64_t nh = caller_sym.name_hash;
    if (nh == 0xFFFFFFFFFFFFFFFFULL || nh == H_MAIN || caller_sym.name_len == 0u) return UINT32_MAX;
    uint32_t lh = (uint32_t)((nh ^ (nh >> 32)) * 2654435761ULL) & ht_mask;
    for (uint32_t step = 0u; step < 64u; step++) {
        uint32_t p = (lh + step) & ht_mask;
        uint64_t k = __ldg(&d_lto_hash[p]);
        if (k == nh) {
            uint32_t cjid = __ldg(&d_lto_jid[p]);
            if (cjid == UINT32_MAX || cjid == UINT32_MAX - 1u) return UINT32_MAX;
            const FuncJob cfj = d_jobs[cjid];
            const TuEnv& cenv = d_envs[cfj.tu_id];
            if (cfj.sym_id < cenv.num_syms && sym_names_equal(caller_env, caller_sym, cenv, cenv.syms[cfj.sym_id])) {
                return cjid;
            }
            return UINT32_MAX;
        }
        if (k == 0xFFFFFFFFFFFFFFFFULL) break;
    }
    return UINT32_MAX;
}

__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_sroa_clean(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    WorkerScratch* __restrict__ d_wscratch,
    uint8_t* __restrict__ d_dirty_filter,
    uint32_t max_len_filter,
    const uint32_t* __restrict__ d_gate,
    const uint32_t* __restrict__ d_call_cnt = nullptr,
    uint8_t* __restrict__ d_defer_dirty = nullptr,
    uint32_t* __restrict__ d_defer_flag = nullptr,
    const uint8_t* __restrict__ d_is_icf_canon = nullptr,
    bool is_lto_wave = false,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    if (d_gate != nullptr && *d_gate == 0u) return;
    __shared__ SroaWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    SroaWarpSmem& sm   = s_smem[wid_blk];
    WorkerScratch& wsc = d_wscratch[g_wid];

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        if (d_dirty_filter) {
            uint32_t do_clean = 0u;
            uint32_t check_rep = 0u;
            if (lane == 0u) {
                if (d_dirty_filter[jid] != 0u && d_meta[jid].ir_len <= max_len_filter) {
                    bool skip_inter = false;
                    uint32_t flen = d_meta[jid].ir_len;
                    if (max_len_filter < UINT32_MAX) {
                        // Inter-round SROA: only clean dirty functions that can actually be inlined in the next round
                        // (plus any caller that just received `IR_REP_MOVSB` / inlined `sret` pointer stores!).
                        const FuncJob fj = d_jobs[jid];
                        const TuEnv& env = d_envs[fj.tu_id];
                        if (fj.sym_id < env.num_syms) {
                            const SymRec& sym = env.syms[fj.sym_id];
                            uint32_t ccnt = d_call_cnt ? d_call_cnt[jid] : 1u;
                            bool is_icf_c = (d_is_icf_canon != nullptr && d_is_icf_canon[jid] != 0u);
                            if ((sym.sym_flags & SYMF_NOINLINE) != 0u || sym.name_hash == H_MAIN) {
                                skip_inter = true;
                            } else if (d_call_cnt != nullptr && ccnt == 0u && !is_icf_c &&
                                       (!is_lto_wave || sym.linkage == LINK_STATIC)) {
                                skip_inter = true;
                            } else if (!is_icf_c) {
                                uint32_t c_lim = callee_max_ops_dev(env.compile_flags, sym, ccnt, false);
                                if (flen > c_lim * 2u) skip_inter = true;
                            }
                        }
                    }
                    if (!skip_inter) {
                        d_dirty_filter[jid] = 0u;
                        do_clean = 1u;
                    } else {
                        check_rep = 1u;
                    }
                }
            }
            if (__shfl_sync(0xFFFFFFFFu, check_rep, 0) != 0u) {
                const IrFuncMeta fm = d_meta[jid];
                const IrOp* ops = d_ir_arena + fm.ir_off;
                uint32_t n = fm.ir_len;
                uint32_t my_rep = 0u;
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    if (o.op == IR_REP_MOVSB) {
                        my_rep = 1u;
                        break;
                    }
                    if (o.op == IR_LEA && o.r1 == RDI && o.r2 == RBP) {
                        uint32_t lim = (i + 16u < n) ? (i + 16u) : n;
                        for (uint32_t k = i + 1u; k < lim; k++) {
                            const IrOp ko = ops[k];
                            if (ko.op == IR_CALL_SYM || ko.op == IR_CALL_R64 || ko.op == IR_JMP || ko.op == IR_JCC) break;
                            if (ko.op == IR_MOV_MR64 && ko.r1 == RBP && ko.r2 == RDI) {
                                my_rep = 1u;
                                break;
                            }
                        }
                        if (my_rep) break;
                    }
                }
                if (__any_sync(0xFFFFFFFFu, my_rep != 0u)) {
                    if (lane == 0u) { d_dirty_filter[jid] = 0u; do_clean = 1u; }
                }
            }
            if (__shfl_sync(0xFFFFFFFFu, do_clean, 0) == 0u) continue;
        } else if (d_defer_dirty && max_len_filter < UINT32_MAX) {
            // Init pass: defer mega-functions, `noinline`, `main`, and 0-caller functions to final SROA pass so they run ONCE!
            // Keep functions containing `IR_REP_MOVSB` (<= 1024 ops) in init so aggregate copies scalarize before inlining!
            uint32_t defer = 0u;
            uint32_t check_rep = 0u;
            if (lane == 0u) {
                const FuncJob fj = d_jobs[jid];
                uint32_t flen = d_meta[jid].ir_len;
                if (!job_is_dead_or_dup(fj) && flen >= 4u) {
                    const TuEnv& env = d_envs[fj.tu_id];
                    if (cf_opt_level(env.compile_flags) >= 2u && !(env.compile_flags & CF_SYNTAX_ONLY)) {
                        bool never_callee = (flen > max_len_filter);
                        if (!never_callee && fj.sym_id < env.num_syms) {
                            const SymRec& sym = env.syms[fj.sym_id];
                            uint32_t ccnt = d_call_cnt ? d_call_cnt[jid] : 1u;
                            bool is_icf_c = (d_is_icf_canon != nullptr && d_is_icf_canon[jid] != 0u);
                            if ((sym.sym_flags & SYMF_NOINLINE) != 0u || sym.name_hash == H_MAIN) {
                                never_callee = true;
                            } else if (d_call_cnt != nullptr && ccnt == 0u && !is_icf_c &&
                                       (!is_lto_wave || sym.linkage == LINK_STATIC)) {
                                never_callee = true;
                            } else if (!is_icf_c) {
                                uint32_t c_lim = callee_max_ops_dev(env.compile_flags, sym, ccnt, false);
                                if (flen > c_lim) never_callee = true;
                            }
                        }
                        if (never_callee) {
                            if (flen <= 1024u) check_rep = 1u;
                            else               defer = 1u;
                        }
                    }
                }
            }
            if (__shfl_sync(0xFFFFFFFFu, check_rep, 0) != 0u) {
                const IrFuncMeta fm = d_meta[jid];
                const IrOp* ops = d_ir_arena + fm.ir_off;
                uint32_t n = fm.ir_len;
                uint32_t my_rep = 0u;
                for (uint32_t i = lane; i < n; i += 32u) {
                    if (ops[i].op == IR_REP_MOVSB) { my_rep = 1u; break; }
                }
                if (!__any_sync(0xFFFFFFFFu, my_rep != 0u)) {
                    if (lane == 0u) defer = 1u;
                }
            }
            if (__shfl_sync(0xFFFFFFFFu, defer, 0) != 0u) {
                if (lane == 0u) {
                    d_defer_dirty[jid] = 1u;
                    if (d_defer_flag) *d_defer_flag = 1u;
                }
                IrFuncMeta fm = d_meta[jid];
                normalize_prologue_op(d_ir_arena + fm.ir_off, fm.ir_len, lane);
                continue;
            }
        }
        run_sroa_clean_on_job(jid, lane, sm, wsc, d_jobs, d_envs, d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_ir_loc);
    }
}

__global__ void k_sync_icf_dups(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    uint32_t num_jobs,
    IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_gate = nullptr)
{
    if (d_gate != nullptr && *d_gate == 0u) return;
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    if (!(d_jobs[jid].func_flags & 512u)) return; // only FJ_ICF_DUP
    uint32_t c = d_icf_canon[jid];
    if (c < num_jobs) {
        d_meta[jid] = d_meta[c];
    }
}

// Fast 32-lane-per-job call-site counter: enables GCC-style single/dual-caller `static` inlining (`call_cnt <= 2`)
// while preventing cold multi-caller `static` functions in huge amalgamations (like SQLite) from exploding compile time!
__global__ void k_count_call_sites(
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint64_t* __restrict__ d_ht_key,
    const uint32_t* __restrict__ d_ht_jid,
    uint32_t ht_mask,
    uint32_t* __restrict__ d_call_cnt)
{
    uint32_t jid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (jid >= num_jobs) return;
    const FuncJob fj = d_jobs[jid];
    if (job_is_dead_or_dup(fj)) return;
    const IrFuncMeta fm = d_meta[jid];
    uint32_t n = fm.ir_len;
    if (n < 4u) return;
    const IrOp* ops = d_ir_arena + fm.ir_off;
    for (uint32_t i = 3u + lane; i < n; i += 32u) {
        const IrOp o = ops[i];
        if (o.op == IR_CALL_SYM) {
            uint32_t csid = (uint32_t)o.imm;
            if (csid != fj.sym_id) {
                uint32_t cjid = lookup_sym_job(d_ht_key, d_ht_jid, ht_mask, fj.tu_id, csid);
                if (cjid < num_jobs && cjid != jid) {
                    atomicAdd(&d_call_cnt[cjid], 1u);
                }
            }
        }
    }
}

// Pre-pass: monotonically identify permanently non-inlineable callees in `d_perm_inelig[jid]`:
//   bit 0 (1u): permanently ineligible intra-TU
//   bit 1 (2u): permanently ineligible cross-TU LTO
//   bit 2 (4u): body contains at least one relocation / call (cannot inline into an ICF canonical caller!)
__global__ void k_init_perm_inelig(
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_call_cnt,
    const uint32_t* __restrict__ d_icf_canon,
    uint8_t* __restrict__ d_perm_inelig,
    const uint8_t* __restrict__ d_is_icf_canon = nullptr,
    bool is_lto_wave = false,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;

    const FuncJob fj = d_jobs[jid];
    const IrFuncMeta fm = d_meta[jid];
    if ((fj.func_flags & 64u) || ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) || fj.error_code != 0) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t cfl = env.compile_flags;
    uint32_t opt_lvl = cf_opt_level(cfl);
    if (opt_lvl < 2u || (cfl & (CF_NO_INLINE | CF_SYNTAX_ONLY)) != 0u ||
        fj.sym_id >= env.num_syms || fm.used_callee_mask != 0u) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    const SymRec& sym = env.syms[fj.sym_id];
    if (!sym.is_defined || sym.is_weak || sym.is_alias || (sym.sym_flags & SYMF_NOINLINE) != 0u) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    uint32_t ccnt = d_call_cnt ? d_call_cnt[jid] : 1u;
    bool is_icf_c = (d_is_icf_canon != nullptr && d_is_icf_canon[jid] != 0u);
    if (d_call_cnt != nullptr && ccnt == 0u && !is_icf_c && (!is_lto_wave || sym.linkage == LINK_STATIC)) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    bool has_inl_attr = (sym.sym_flags & SYMF_INLINE) != 0u;
    bool is_o3_full   = (opt_lvl >= 3u) && !cf_is_opt_size(cfl);
    bool is_global_o3 = is_o3_full && sym.linkage == LINK_GLOBAL &&
                        sym.asm_name_len == 0u && sym.name_hash != H_MAIN;
    if (sym.linkage != LINK_STATIC && !has_inl_attr && !is_global_o3) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    uint32_t tid = (fj.type_id != 0u && fj.type_id < env.max_types) ? fj.type_id : sym.type_id;
    if (tid >= env.max_types || env.types[tid].kind != TY_FUNC || env.types[tid].is_variadic != 0u) {
        d_perm_inelig[jid] = 3u;
        return;
    }

    uint32_t max_leaf = callee_max_ops_dev(cfl, sym, ccnt, false);
    uint32_t n = fm.ir_len;
    if (n < 5u || n > max_leaf) {
        d_perm_inelig[jid] = 3u;
        return;
    }

    const IrOp* ops = d_ir_arena + fm.ir_off;
    if (ops[0].op != IR_PUSH || ops[0].r1 != RBP ||
        ops[1].op != IR_MOV_RR64 || ops[1].r1 != RBP || ops[1].r2 != RSP ||
        ops[n - 2u].op != IR_LEAVE || ops[n - 2u].aux > 16u || ops[n - 1u].op != IR_RET) {
        d_perm_inelig[jid] = 3u;
        return;
    }
    if (ops[2].op == IR_PROLOGUE_SUB_RSP) {
        if (ops[2].aux > 16u || ops[2].r2 > 1u || (ops[2].imm & 15ULL) != 0ULL || ops[2].imm > 65536ULL) {
            d_perm_inelig[jid] = 3u; return;
        }
    } else if (ops[2].op == IR_SUB_RI64 && ops[2].r1 == RSP) {
        if ((int64_t)ops[2].imm < 0 || (ops[2].imm & 15ULL) != 0ULL || ops[2].imm > 65536ULL) {
            d_perm_inelig[jid] = 3u; return;
        }
    } else if (ops[2].op != IR_NOP) {
        d_perm_inelig[jid] = 3u;
        return;
    }

    // For `FJ_ICF_DUP`, IR symbol IDs belong to its canonical TU (`src_env`)!
    bool is_icf_dup = ((fj.func_flags & 512u) != 0u);
    uint32_t src_tu = fj.tu_id;
    uint32_t src_self_sid = fj.sym_id;
    if (is_icf_dup && d_icf_canon != nullptr) {
        uint32_t cid = d_icf_canon[jid];
        if (cid < num_jobs) {
            src_tu = d_jobs[cid].tu_id;
            src_self_sid = d_jobs[cid].sym_id;
        }
    }
    const TuEnv& src_env = d_envs[src_tu];

    uint32_t max_nonleaf = callee_max_ops_dev(cfl, sym, ccnt, true);
    uint32_t src_nsyms = src_env.num_syms;
    bool has_perm_reloc = false;
    for (uint32_t i = 3u; i < n - 2u; i++) {
        const IrOp o = ops[i];
        uint8_t op = o.op;
        if (op == IR_PROLOGUE_SUB_RSP || op == IR_INLINE_ASM || op == IR_ASM_BARRIER ||
            op == IR_RAW_BYTES || op == IR_CALL_R64 ||
            (op == IR_LEA && o.r2 == 255u)) {
            d_perm_inelig[jid] = 3u | (has_perm_reloc ? 4u : 0u);
            return;
        }
        if (op == IR_LEA_RIP_RELOC || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
            op == IR_LEA_TLS) {
            has_perm_reloc = true;
            if (is_icf_dup && op == IR_LEA_RIP_RELOC && o.r2 != REL_SYM) {
                d_perm_inelig[jid] = 7u;
                return;
            }
        }
        if (op == IR_CALL_SYM) {
            uint32_t csid = (uint32_t)o.imm;
            if (csid >= src_nsyms || csid == src_self_sid ||
                is_hazard_callee_hash(src_env.syms[csid].name_hash)) {
                d_perm_inelig[jid] = 7u;
                return;
            }
            // Only external undefined calls are permanently reloc-bearing before DAG inlining;
            // intra-TU calls to static/inline helpers vanish once inlined bottom-up!
            if (!is_lto_wave && !src_env.syms[csid].is_defined) {
                has_perm_reloc = true;
            }
        }
    }
    uint8_t bits = 0u;
    if (has_perm_reloc) bits |= 4u;
    if (!is_global_o3 || has_perm_reloc || is_icf_dup) bits |= 2u; // cannot be cross-TU LTO inlined
    d_perm_inelig[jid] = bits;
}

__global__ void k_merge_perm_inelig(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_icf_canon,
    const CalleeInfo* __restrict__ d_cinfo,
    uint32_t num_jobs,
    uint8_t* __restrict__ d_perm_inelig,
    uint8_t* __restrict__ d_perm_fail,
    const uint8_t* __restrict__ d_reclass,
    uint32_t* __restrict__ d_cur_chg,
    const uint32_t* __restrict__ d_gate = nullptr)
{
    if (d_gate != nullptr && *d_gate == 0u) return;
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    uint8_t pf = d_perm_fail[jid];
    if (pf != 0u) {
        d_perm_fail[jid] = 0u;
        if (d_reclass[jid] == 0u) {
            uint8_t old_v = d_perm_inelig[jid];
            uint8_t new_v = (uint8_t)(old_v | 3u | (pf & 4u));
            if (new_v != old_v) {
                d_perm_inelig[jid] = new_v;
                if (d_cur_chg) atomicAdd(d_cur_chg, 1u);
            }
        }
    }
    if (d_cinfo != nullptr && (d_cinfo[jid].eligible & 1u) != 0u && d_cinfo[jid].has_reloc != 0u) {
        bool mod = (d_reclass[jid] != 0u);
        if (!mod && d_icf_canon != nullptr && (d_jobs[jid].func_flags & 512u) != 0u) {
            uint32_t cid = d_icf_canon[jid];
            if (cid < num_jobs && d_reclass[cid] != 0u) mod = true;
        }
        if (!mod) {
            uint8_t old_v = d_perm_inelig[jid];
            if ((old_v & 4u) == 0u) {
                d_perm_inelig[jid] = (uint8_t)(old_v | 4u);
                if (d_cur_chg) atomicAdd(d_cur_chg, 1u);
            }
        }
    }
}

// Snapshot `d_meta` and classify all callees in parallel (4 threads/block, `exp_sp[MAX_CALLEE_OPS+4]` in SMEM -> 30.7KB, STACK: 0!)
// Supports multi-round bottom-up non-leaf DAG inlining + multi-TU ICF `REL_SYM` remapping!
__global__ __launch_bounds__(4, 2) void k_classify_callees(
    const FuncJob* __restrict__ d_jobs,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    IrFuncMeta* __restrict__ d_snap_meta,
    CalleeInfo* __restrict__ d_cinfo,
    uint32_t* __restrict__ d_elig_flags, // bit0=any_eligible_now, bit1=any_pending_nonleaf_candidate
    uint8_t* __restrict__ d_reclass,
    const uint32_t* __restrict__ d_call_cnt,
    const uint64_t* __restrict__ d_ht_key,
    const uint32_t* __restrict__ d_ht_jid,
    const uint64_t* __restrict__ d_lto_hash,
    const uint32_t* __restrict__ d_lto_jid,
    uint32_t ht_mask,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_perm_inelig,
    uint8_t* __restrict__ d_perm_fail,
    bool is_fallback_nonleaf,
    bool use_reclass_skip,
    const uint32_t* __restrict__ d_gate = nullptr,
    uint32_t gate_mask = 0xFFFFFFFFu,
    const uint8_t* __restrict__ d_is_icf_canon = nullptr,
    bool is_lto_wave = false,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    if (d_gate != nullptr && ((*d_gate) & gate_mask) == 0u) return;
    __shared__ int8_t s_exp_sp[4][MAX_CALLEE_OPS + 4u];
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= num_jobs) return;
    int8_t* exp_sp = s_exp_sp[threadIdx.x];

    const IrFuncMeta fm = d_meta[jid];
    d_snap_meta[jid] = fm;
    if (d_perm_inelig != nullptr && (d_perm_inelig[jid] & 1u) != 0u) {
        d_cinfo[jid] = {fm.ir_off, fm.ir_len, 0u, 0, 0u, 0u, 0u, 0u};
        return;
    }
    if (use_reclass_skip && d_reclass != nullptr) {
        uint8_t rc = d_reclass[jid];
        if (rc == 0u && d_cinfo[jid].ir_off == fm.ir_off && d_cinfo[jid].ir_len == fm.ir_len) {
            if (d_elig_flags && d_cinfo[jid].eligible) atomicOr(d_elig_flags, 1u);
            return;
        }
        if (rc != 0u) d_reclass[jid] = 0u;
    } else if (is_fallback_nonleaf) {
        // Fallback round: already-eligible callees don't need rescanning!
        if (d_cinfo[jid].eligible != 0u && d_cinfo[jid].ir_off == fm.ir_off && d_cinfo[jid].ir_len == fm.ir_len) {
            if (d_elig_flags) atomicOr(d_elig_flags, 1u);
            return;
        }
    }
    CalleeInfo ci{fm.ir_off, fm.ir_len, 0u, 0, 0u, 0u, 0u, 0u};
    auto fail_struct = [&](bool saw_reloc = false) {
        if (d_perm_fail) d_perm_fail[jid] = (uint8_t)(1u | (saw_reloc ? 4u : 0u));
        d_cinfo[jid] = ci;
    };

    const FuncJob fj = d_jobs[jid];
    if ((fj.func_flags & 64u) || ((fj.func_flags & 16u) && !(fj.func_flags & 1024u)) || fj.error_code != 0) {
        fail_struct();
        return;
    }

    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t cfl = env.compile_flags;
    uint32_t opt_lvl = cf_opt_level(cfl);
    if (opt_lvl < 2u || (cfl & (CF_NO_INLINE | CF_SYNTAX_ONLY)) != 0u) {
        fail_struct();
        return;
    }
    if (fj.sym_id >= env.num_syms || fm.used_callee_mask != 0u) {
        fail_struct();
        return;
    }

    const SymRec& sym = env.syms[fj.sym_id];
    if (!sym.is_defined || sym.is_weak || sym.is_alias || (sym.sym_flags & SYMF_NOINLINE) != 0u) {
        fail_struct();
        return;
    }
    uint32_t ccnt = d_call_cnt ? d_call_cnt[jid] : 1u;
    bool is_icf_c = (d_is_icf_canon != nullptr && d_is_icf_canon[jid] != 0u);
    if (d_call_cnt != nullptr && ccnt == 0u && !is_icf_c && (!is_lto_wave || sym.linkage == LINK_STATIC)) {
        fail_struct();
        return;
    }
    bool has_always_inl = (sym.pad_sym[0] & SYMF2_ALWAYS_INLINE) != 0u;
    bool has_inl_attr   = (sym.sym_flags & SYMF_INLINE) != 0u;
    bool is_static_inl  = (sym.linkage == LINK_STATIC) && has_inl_attr;
    bool is_o3_full     = (opt_lvl >= 3u) && !cf_is_opt_size(cfl);
    bool is_global_o3   = is_o3_full && sym.linkage == LINK_GLOBAL &&
                          sym.asm_name_len == 0u && sym.name_hash != H_MAIN;
    if (sym.linkage != LINK_STATIC && !has_inl_attr && !is_global_o3) {
        fail_struct();
        return;
    }
    uint32_t tid = (fj.type_id != 0u && fj.type_id < env.max_types) ? fj.type_id : sym.type_id;
    if (tid >= env.max_types || env.types[tid].kind != TY_FUNC || env.types[tid].is_variadic != 0u) {
        fail_struct();
        return;
    }

    uint32_t max_leaf_ops    = callee_max_ops_dev(cfl, sym, ccnt, false);
    uint32_t max_nonleaf_ops = callee_max_ops_dev(cfl, sym, ccnt, true);
    if (max_leaf_ops > MAX_CALLEE_OPS) max_leaf_ops = MAX_CALLEE_OPS;
    if (max_nonleaf_ops > MAX_CALLEE_OPS) max_nonleaf_ops = MAX_CALLEE_OPS;

    uint32_t n = fm.ir_len;
    if (n < 5u || n > max_leaf_ops) {
        fail_struct();
        return;
    }

    const IrOp* ops = d_ir_arena + fm.ir_off;
    // Exact standard prologue: `PUSH RBP; MOV RBP, RSP; PROLOGUE_SUB_RSP (aux<=16, r2<=1) | SUB_RI64 RSP, imm | NOP`
    if (ops[0].op != IR_PUSH || ops[0].r1 != RBP ||
        ops[1].op != IR_MOV_RR64 || ops[1].r1 != RBP || ops[1].r2 != RSP) {
        fail_struct();
        return;
    }
    uint32_t fsz = 0u;
    uint8_t r11_old = 0u;
    if (ops[2].op == IR_PROLOGUE_SUB_RSP) {
        if (ops[2].aux > 16u || ops[2].r2 > 1u || (ops[2].imm & 15ULL) != 0ULL || ops[2].imm > 65536ULL) {
            fail_struct(); return;
        }
        fsz = (uint32_t)ops[2].imm;
        r11_old = ops[2].r2;
    } else if (ops[2].op == IR_SUB_RI64 && ops[2].r1 == RSP) {
        if ((int64_t)ops[2].imm < 0 || (ops[2].imm & 15ULL) != 0ULL || ops[2].imm > 65536ULL) {
            fail_struct(); return;
        }
        fsz = (uint32_t)ops[2].imm;
    } else if (ops[2].op != IR_NOP) {
        fail_struct();
        return;
    }

    // Exact standard epilogue at `[n - 2, n - 1]`: `IR_LEAVE (aux <= 16); IR_RET`
    if (ops[n - 2u].op != IR_LEAVE || ops[n - 2u].aux > 16u || ops[n - 1u].op != IR_RET) {
        fail_struct();
        return;
    }

    // For `FJ_ICF_DUP`, IR symbol IDs live in canonical TU (`src_env`) and must remap cleanly into `env`!
    bool is_icf_dup = ((fj.func_flags & 512u) != 0u);
    uint32_t src_tu = fj.tu_id;
    if (is_icf_dup) {
        if (d_icf_canon == nullptr) { fail_struct(); return; }
        uint32_t cid = d_icf_canon[jid];
        if (cid >= num_jobs) { fail_struct(); return; }
        src_tu = d_jobs[cid].tu_id;
    }
    const TuEnv& src_env = d_envs[src_tu];
    bool need_icf_remap = is_icf_dup && (src_tu != fj.tu_id);

    // Scan callee body `[3 .. n - 3]` for calls, relocs, CFG-consistent stack balance, early returns, R11/RBP/callee-saved safety
    bool r11_is_param_base = (r11_old != 0u);
    bool has_reloc = false;
    int32_t max_param_end = 0;
    int32_t sp_depth = 0; // +8 per PUSH / SUB RSP,8; -8 per POP / ADD RSP,8
    bool in_call_wrap = false;
    int32_t wrap_saved_sp = 0;
    bool reachable = true;

    // `max_leaf_ops <= MAX_CALLEE_OPS`: exact multi-pass fixed-point over `exp_sp[]` (`-1` = unseen, `127` = forbidden RET)
    // Handles bottom-tested loops / switch dispatch blocks inside non-zero `sp_depth` expressions (e.g. `ZSTD_hashPtr` inside `doubleFast`!)
    for (uint32_t k = 0u; k <= n; k++) exp_sp[k] = -1;

    static constexpr uint16_t CALLEE_SAVED_MASK =
        (uint16_t)((1u << RBX) | (1u << R12) | (1u << R13) | (1u << R14) | (1u << R15));

    bool need_rescan = false;
    for (int sp_pass = 0; sp_pass < 4; sp_pass++) {
        need_rescan       = false;
        r11_is_param_base = (r11_old != 0u);
        sp_depth          = 0;
        in_call_wrap      = false;
        wrap_saved_sp     = 0;
        reachable         = true;

        for (uint32_t i = 3u; i < n - 2u; i++) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (op == IR_NOP) {
                if (exp_sp[i] >= 0) {
                    if (exp_sp[i] == 127) { fail_struct(has_reloc); return; }
                    if (reachable && sp_depth != (int32_t)exp_sp[i] * 8) { fail_struct(has_reloc); return; }
                    if (!reachable) { sp_depth = (int32_t)exp_sp[i] * 8; reachable = true; }
                }
                continue;
            }

            if ((o.flags & 1u) || exp_sp[i] >= 0) {
                r11_is_param_base = false;
                if (in_call_wrap || exp_sp[i] == 127) { fail_struct(has_reloc); return; }
                if (reachable) {
                    int32_t sq = sp_depth >> 3;
                    if (sq < 0 || sq > 64) { fail_struct(has_reloc); return; }
                    if (exp_sp[i] >= 0 && exp_sp[i] != (int8_t)sq) { fail_struct(has_reloc); return; }
                    exp_sp[i] = (int8_t)sq;
                } else if (exp_sp[i] >= 0) {
                    sp_depth  = (int32_t)exp_sp[i] * 8;
                    reachable = true;
                }
                // Else (`!reachable && exp_sp[i] < 0`): wait for a backward branch to populate `exp_sp[i]` and trigger `need_rescan`!
            }
            if (!reachable) continue;

        // Accept internal early `return`s: `IR_LEAVE (aux <= 16); IR_RET` at balanced `sp_depth == 0`!
        if (op == IR_LEAVE && o.aux <= 16u && i + 1u < n - 2u &&
            ops[i + 1u].op == IR_RET && !(ops[i + 1u].flags & 1u) &&
            exp_sp[i + 1u] < 0 && sp_depth == 0 && !in_call_wrap) {
            exp_sp[i]      = 0;   // any later backward jump to `i` must have sp_depth == 0
            exp_sp[i + 1u] = 127; // forbid any later backward jump directly to `IR_RET`
            reachable = false;
            i++; // skip paired `IR_RET`
            continue;
        }

        // Reject stray internal LEAVE / RET / inline asm / computed goto / barriers (IR_CLABEL is a 0-byte label -> allowed!)
        if (op == IR_LEAVE || op == IR_RET || op == IR_PROLOGUE_SUB_RSP ||
            op == IR_INLINE_ASM || op == IR_ASM_BARRIER || op == IR_RAW_BYTES ||
            (op == IR_LEA && o.r2 == 255u) || (op == IR_CALL_R64)) {
            fail_struct(has_reloc);
            return;
        }

        if (op == IR_LEA_RIP_RELOC || op == IR_MOV_RIP_GOT || op == IR_MOV_SYM_32S ||
            op == IR_LEA_TLS || op == IR_CALL_SYM) {
            has_reloc = true;
            if (need_icf_remap) {
                if (op == IR_LEA_RIP_RELOC && o.r2 != REL_SYM) {
                    fail_struct(true);
                    return;
                }
                if (icf_remap_sym_dev(src_env, env, (uint32_t)o.imm) < 0) {
                    fail_struct(true);
                    return;
                }
            }
        }

        if (op == IR_CALL_SYM) {
            if (n > max_nonleaf_ops) { fail_struct(true); return; }
            uint32_t csid = (uint32_t)o.imm;
            if (need_icf_remap) {
                int32_t rsid = icf_remap_sym_dev(src_env, env, csid);
                if (rsid < 0) { fail_struct(true); return; }
                csid = (uint32_t)rsid;
            }
            if (csid >= env.num_syms || csid == fj.sym_id) { fail_struct(true); return; }
            const SymRec& csym = env.syms[csid];
            if (is_hazard_callee_hash(csym.name_hash)) { fail_struct(true); return; }

            // Check whether `csid` is a permanently non-inlineable hard sink (100% acyclic in DAG rounds!)
            uint32_t cjid = lookup_sym_job(d_ht_key, d_ht_jid, ht_mask, fj.tu_id, csid);
            bool is_hard_sink = false;
            if (cjid == UINT32_MAX) {
                is_hard_sink = true;
                if (is_lto_wave && !csym.is_defined && csym.kind == SYM_FUNC && !csym.is_weak && !csym.is_alias &&
                    (csym.sym_flags & SYMF_NOINLINE) == 0u && csym.asm_name_len == 0u) {
                    uint32_t ljid = lookup_lto_job(d_lto_hash, d_lto_jid, ht_mask, d_jobs, d_envs, env, csym);
                    if (ljid != UINT32_MAX && ljid != jid &&
                        (d_perm_inelig == nullptr || (d_perm_inelig[ljid] & 2u) == 0u)) {
                        is_hard_sink = false;
                        cjid = ljid;
                    }
                }
            } else if (cjid == jid) {
                fail_struct(true);
                return;
            } else {
                uint8_t cpi = d_perm_inelig ? d_perm_inelig[cjid] : 0u;
                // Also treat a reloc-bearing callee as a hard sink when THIS job is an ICF canonical or ICF dup
                // (ICF canonical callers never absorb reloc-bearing callees, so waiting would deadlock!)
                if ((cpi & 1u) != 0u || ((is_icf_c || is_icf_dup) && (cpi & 4u) != 0u)) {
                    is_hard_sink = true;
                }
            }

            if (!is_hard_sink) {
                if (!is_fallback_nonleaf) {
                    // Wait for inlineable child `cjid` to inline bottom-up first; mark pending for fallback round!
                    if (d_elig_flags) atomicOr(d_elig_flags, 2u);
                    if (d_reclass) d_reclass[jid] = 1u;
                    d_cinfo[jid] = ci;
                    return;
                }
                // Single frozen-snapshot final round: allow `always_inline` / `static inline` / `static ccnt<=2` at -O3 or strictly smaller->larger acyclic edge!
                if (!has_always_inl && !(is_o3_full && (is_static_inl || (sym.linkage == LINK_STATIC && ccnt <= 2u)))) {
                    uint32_t clen = (cjid != UINT32_MAX) ? d_meta[cjid].ir_len : UINT32_MAX;
                    if (clen < n || (clen == n && cjid < jid)) {
                        d_cinfo[jid] = ci;
                        return;
                    }
                }
            }
        }

        if (op == IR_JMP || op == IR_JCC) {
            r11_is_param_base = false;
            uint32_t tgt = (uint32_t)o.imm;
            if (tgt < 3u || tgt > n - 2u || in_call_wrap) { fail_struct(has_reloc); return; }
            int32_t sq = sp_depth >> 3;
            if (sq < 0 || sq > 64 || (sp_depth & 7) != 0) { fail_struct(has_reloc); return; }
            // Jumping to epilogue (`n - 2`) MUST have `sp_depth == 0`!
            if (tgt == n - 2u && sq != 0) { fail_struct(has_reloc); return; }
            if (exp_sp[tgt] >= 0) {
                if (exp_sp[tgt] != (int8_t)sq) { fail_struct(has_reloc); return; }
            } else {
                exp_sp[tgt] = (int8_t)sq;
                if (tgt <= i) need_rescan = true;
            }
            if (op == IR_JMP) reachable = false;
            continue;
        }

        uint16_t gu, gd, xu, xd;
        bool wf, rf, pdef;
        ir_op_reg_effects(o, gu, gd, xu, xd, wf, rf, pdef);
        if ((gd & CALLEE_SAVED_MASK) != 0u || (gd & (1u << RBP)) != 0u) {
            fail_struct(has_reloc);
            return;
        }

        // Check `R11` incoming stack-parameter accesses while `r11_is_param_base` is active
        if (r11_is_param_base && (gu & (1u << R11)) != 0u) {
            int32_t d = (int32_t)(int64_t)o.imm;
            if (op == IR_MOV_RM64 && o.r2 == R11 && (o.flags & 0x30u) == 0u && d >= 16 && d <= 4096) {
                int32_t pe = (d - 16) + 8;
                if (pe > max_param_end) max_param_end = pe;
            } else if (op == IR_LEA && o.r2 == R11 && d >= 16 && d <= 4096) {
                int32_t sp = (o.aux > 0u && o.aux <= 4096u) ? (int32_t)o.aux : 64;
                int32_t pe = (d - 16) + sp;
                if (pe > max_param_end) max_param_end = pe;
            } else {
                fail_struct(has_reloc);
                return;
            }
        }
        if (gd & (1u << R11)) {
            r11_is_param_base = false;
        }

        // Check `RBP` accesses: allow `[RBP - d]` (`-fsz <= -d < 0`) and `[RBP + 16 + off]` (`ParseLean` stack params);
        // reject `[RBP + 0..15]` (`__builtin_return_address`) and direct non-memory reads (`__builtin_frame_address`)!
        if (gu & (1u << RBP)) {
            int32_t d = (int32_t)(int64_t)o.imm;
            uint8_t mw = 0u; bool is_xmm = false;
            bool ok_rbp = false;
            if (op == IR_LEA && o.r2 == RBP) {
                if (d < 0 && (uint32_t)(-d) <= fsz) ok_rbp = true;
                else if (d >= 16 && d <= 4096) {
                    int32_t sp = (o.aux > 0u && o.aux <= 4096u) ? (int32_t)o.aux : 64;
                    if ((d - 16) + sp > max_param_end) max_param_end = (d - 16) + sp;
                    ok_rbp = true;
                }
            } else if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, is_xmm) && o.r2 == RBP) {
                if (d < 0 && (uint32_t)(-d) <= fsz) ok_rbp = true;
                else if (d >= 16 && d <= 4096) {
                    if ((d - 16) + (int32_t)mw > max_param_end) max_param_end = (d - 16) + (int32_t)mw;
                    ok_rbp = true;
                }
            } else if ((o.flags & 0x30u) == 0u && is_mem_store_op(op, mw, is_xmm) && o.r1 == RBP) {
                if (d < 0 && (uint32_t)(-d) <= fsz) ok_rbp = true;
                else if (d >= 16 && d <= 4096) {
                    if ((d - 16) + (int32_t)mw > max_param_end) max_param_end = (d - 16) + (int32_t)mw;
                    ok_rbp = true;
                }
            } else if ((op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) &&
                       (o.flags & 0x30u) == 0u && o.r2 == RBP && d < 0 && (uint32_t)(-d) <= fsz) {
                ok_rbp = true;
            }
            if (!ok_rbp) { fail_struct(has_reloc); return; }
        }

        // Track `RSP` balance (allow compound-assignment `[RSP + off]` peeks/stores within live `sp_depth`!)
        if ((gu | gd) & (1u << RSP)) {
            uint8_t mw = 0u; bool is_xmm = false;
            if (in_call_wrap) {
                if (op == IR_MOV_RM64 && o.r1 == RSP && o.r2 == RSP && (int64_t)o.imm == 0LL) {
                    in_call_wrap = false;
                    sp_depth = wrap_saved_sp;
                } else if (op == IR_MOV_RR64 && o.r1 == R11 && o.r2 == RSP &&
                           i + 3u < n - 2u &&
                           ops[i+1].op == IR_SUB_RI64 && ops[i+1].r1 == RSP &&
                           ops[i+2].op == IR_AND_RI64 && ops[i+2].r1 == RSP &&
                           ops[i+3].op == IR_MOV_MR64 && ops[i+3].r1 == RSP && ops[i+3].r2 == R11 && ops[i+3].imm == 0ULL) {
                    fail_struct(has_reloc);
                    return;
                }
            } else if (op == IR_MOV_RR64 && o.r1 == R11 && o.r2 == RSP && n <= max_nonleaf_ops &&
                       i + 3u < n - 2u &&
                       ops[i+1].op == IR_SUB_RI64 && ops[i+1].r1 == RSP &&
                       ops[i+2].op == IR_AND_RI64 && ops[i+2].r1 == RSP &&
                       ops[i+3].op == IR_MOV_MR64 && ops[i+3].r1 == RSP && ops[i+3].r2 == R11 && ops[i+3].imm == 0ULL) {
                in_call_wrap = true;
                wrap_saved_sp = sp_depth;
            } else if (op == IR_PUSH && o.r1 != RSP) {
                sp_depth += 8;
                if (sp_depth > 512) { fail_struct(has_reloc); return; }
            } else if (op == IR_POP && o.r1 != RSP) {
                sp_depth -= 8;
                if (sp_depth < 0) { fail_struct(has_reloc); return; }
            } else if (op == IR_SUB_RI64 && o.r1 == RSP &&
                       (int64_t)o.imm > 0 && (int64_t)o.imm <= 64 && ((uint64_t)o.imm & 7ULL) == 0ULL) {
                sp_depth += (int32_t)(int64_t)o.imm;
                if (sp_depth > 512) { fail_struct(has_reloc); return; }
            } else if (op == IR_ADD_RI64 && o.r1 == RSP &&
                       (int64_t)o.imm > 0 && (int64_t)o.imm <= 64 && ((uint64_t)o.imm & 7ULL) == 0ULL) {
                sp_depth -= (int32_t)(int64_t)o.imm;
                if (sp_depth < 0) { fail_struct(has_reloc); return; }
            } else if ((o.flags & 0x30u) == 0u && is_mem_load_op(op, mw, is_xmm) &&
                       o.r2 == RSP && (is_xmm || o.r1 != RSP) &&
                       (int64_t)o.imm >= 0LL && (int64_t)o.imm + (int64_t)mw <= (int64_t)sp_depth) {
                // Balanced `[RSP + off]` stack peek (e.g., compound-assignment `&arr[i]`, FP `[RSP+0]` load)
            } else if ((o.flags & 0x30u) == 0u && is_mem_store_op(op, mw, is_xmm) &&
                       o.r1 == RSP && (is_xmm || o.r2 != RSP) &&
                       (int64_t)o.imm >= 0LL && (int64_t)o.imm + (int64_t)mw <= (int64_t)sp_depth) {
                // Balanced `[RSP + off]` stack store (e.g., FP `[RSP+0]` store, temp slot write)
            } else {
                fail_struct(has_reloc);
                return;
            }
        }
        } // end body loop
        if ((reachable && sp_depth != 0) || in_call_wrap || (exp_sp[n - 2u] > 0)) {
            fail_struct(has_reloc);
            return;
        }
        if (!need_rescan) break;
    } // end sp_pass loop
    if (need_rescan) {
        fail_struct(has_reloc);
        return;
    }

    uint8_t elig_bits = 1u; // bit 0: intra-TU eligible (including `FJ_ICF_DUP` with verified `REL_SYM` remap!)
    if (is_global_o3 && !has_reloc && !is_icf_dup) {
        elig_bits |= 2u; // bit 1: cross-TU same-wave GPU LTO eligible (pure relocation-free global!)
    }

    uint8_t inl_tier_bits = (has_inl_attr ? 1u : 0u) |
                            (has_always_inl ? 2u : 0u) |
                            ((sym.linkage == LINK_STATIC && ccnt == 1u) ? 4u : 0u) |
                            ((sym.linkage == LINK_STATIC && ccnt <= 2u) ? 8u : 0u) |
                            (is_static_inl ? 16u : 0u);

    ci.frame_size     = fsz;
    ci.max_param_end  = max_param_end;
    ci.eligible       = elig_bits;
    ci.r11_old_rbp    = r11_old;
    ci.has_reloc      = has_reloc ? 1u : 0u;
    ci.is_inline_attr = inl_tier_bits;
    d_cinfo[jid]      = ci;
    if (d_elig_flags) atomicOr(d_elig_flags, 1u);
}

// Match exact `ParseIR` / `ParseLean` call-site wrapper around `call_idx` (`ops[call_idx].op == IR_CALL_SYM`)
__device__ inline bool try_match_call_wrapper(
    const IrOp* ops, uint32_t n, uint32_t min_start, uint32_t call_idx,
    int32_t max_param_end, CallSiteMatch& out_m)
{
    if (call_idx < 4u || call_idx + 1u >= n) return false;

    auto next_non_nop = [&](uint32_t idx) -> uint32_t {
        while (idx < n && ops[idx].op == IR_NOP && !(ops[idx].flags & 1u)) idx++;
        return idx;
    };

    // Locate `MOV_RM64 RSP, [RSP + 0]` after `call_idx` (optionally after `ADD RSP, stk_bytes` and/or `IR_NOP`s)
    int32_t stk_bytes = 0;
    uint32_t call_end = 0u;
    uint32_t p1 = next_non_nop(call_idx + 1u);
    if (p1 < n && !(ops[p1].flags & 1u) &&
        ops[p1].op == IR_MOV_RM64 && ops[p1].r1 == RSP &&
        ops[p1].r2 == RSP && (int64_t)ops[p1].imm == 0LL)
    {
        stk_bytes = 0;
        call_end  = p1 + 1u;
    } else if (p1 < n && !(ops[p1].flags & 1u) &&
               ops[p1].op == IR_ADD_RI64 && ops[p1].r1 == RSP &&
               (int64_t)ops[p1].imm > 0 && (int64_t)ops[p1].imm <= 4096)
    {
        uint32_t p2 = next_non_nop(p1 + 1u);
        if (p2 >= n || (ops[p2].flags & 1u) ||
            ops[p2].op != IR_MOV_RM64 || ops[p2].r1 != RSP ||
            ops[p2].r2 != RSP || (int64_t)ops[p2].imm != 0LL) {
            return false;
        }
        stk_bytes = (int32_t)(int64_t)ops[p1].imm;
        call_end  = p2 + 1u;
    } else {
        return false;
    }

    if (stk_bytes < max_param_end) return false;

    // Scan backward from `call_idx - 1` (up to 512 ops, staying >= `min_start`) to find `MOV R11, RSP; SUB RSP, al; AND RSP, -al; MOV [RSP], R11`
    uint32_t scan_lo = (call_idx > 512u) ? (call_idx - 512u) : 3u;
    if (scan_lo < min_start) scan_lo = min_start;

    uint32_t wrap_s = UINT32_MAX;
    for (int32_t kk = (int32_t)call_idx - 4; kk >= (int32_t)scan_lo; kk--) {
        uint32_t k = (uint32_t)kk;
        if (ops[k].op == IR_MOV_RR64 && ops[k].r1 == R11 && ops[k].r2 == RSP &&
            ops[k+1].op == IR_SUB_RI64 && ops[k+1].r1 == RSP &&
            ops[k+2].op == IR_AND_RI64 && ops[k+2].r1 == RSP &&
            ops[k+3].op == IR_MOV_MR64 && ops[k+3].r1 == RSP && ops[k+3].r2 == R11 &&
            (int64_t)ops[k+3].imm == 0LL)
        {
            wrap_s = k;
            break;
        }
        // Stop immediately if we cross another call or branch target
        if ((ops[k].flags & 1u) || ops[k].op == IR_CALL_SYM || ops[k].op == IR_CALL_R64 ||
            ops[k].op == IR_JMP || ops[k].op == IR_JCC) {
            break;
        }
    }
    if (wrap_s == UINT32_MAX) return false;

    uint32_t setup_s = wrap_s + 4u;
    if (stk_bytes > 0) {
        while (setup_s < call_idx && ops[setup_s].op == IR_NOP && !(ops[setup_s].flags & 1u)) setup_s++;
        if (setup_s >= call_idx ||
            ops[setup_s].op != IR_SUB_RI64 || ops[setup_s].r1 != RSP ||
            (int64_t)ops[setup_s].imm != (int64_t)stk_bytes) {
            return false;
        }
        setup_s++;
    }

    // Verify no branch targets inside `(wrap_s .. call_idx]`, no branches/calls/raw_bytes, and only valid `[RSP + off]` accesses!
    int32_t sp_d = 0;
    for (uint32_t p = wrap_s + 1u; p <= call_idx; p++) {
        if (ops[p].flags & 1u) return false;
        if (p < setup_s || p == call_idx) continue;
        const IrOp po = ops[p];
        uint8_t pop = po.op;
        if (pop == IR_NOP) continue;
        if (pop == IR_JMP || pop == IR_JCC || pop == IR_CALL_SYM || pop == IR_CALL_R64 ||
            pop == IR_LEAVE || pop == IR_RET ||
            pop == IR_INLINE_ASM || pop == IR_RAW_BYTES || pop == IR_ASM_BARRIER) {
            return false;
        }
        if (stk_bytes == 0) {
            if (pop == IR_PUSH && po.r1 != RSP) {
                sp_d += 8;
                if (sp_d > 256) return false;
                continue;
            }
            if (pop == IR_POP && po.r1 != RSP && po.r1 != RBP) {
                sp_d -= 8;
                if (sp_d < 0) return false;
                continue;
            }
        } else if (pop == IR_PUSH || pop == IR_POP) {
            return false;
        }
        uint16_t gu, gd, xu, xd;
        bool wf, rf, pdef;
        ir_op_reg_effects(po, gu, gd, xu, xd, wf, rf, pdef);
        if (gd & (1u << RSP)) return false;
        if (gu & (1u << RSP)) {
            uint8_t mw = 0u; bool is_xmm = false;
            int64_t off64 = (int64_t)po.imm;
            if (stk_bytes == 0) {
                if ((po.flags & 0x30u) == 0u && is_mem_load_op(pop, mw, is_xmm) &&
                    po.r2 == RSP && (is_xmm || po.r1 != RSP) &&
                    off64 >= 0LL && off64 + (int64_t)mw <= (int64_t)sp_d) {
                    // Balanced stack peek inside register-arg setup
                } else if ((po.flags & 0x30u) == 0u && is_mem_store_op(pop, mw, is_xmm) &&
                           po.r1 == RSP && (is_xmm || po.r2 != RSP) &&
                           off64 >= 0LL && off64 + (int64_t)mw <= (int64_t)sp_d) {
                    // Balanced stack store inside register-arg setup
                } else {
                    return false;
                }
            } else {
                if ((po.flags & 0x30u) == 0u && is_mem_store_op(pop, mw, is_xmm) &&
                    po.r1 == RSP && (is_xmm || po.r2 != RSP) &&
                    off64 >= 0LL && off64 + (int64_t)mw <= (int64_t)stk_bytes) {
                    // Valid stack argument store (64/32/16/8-bit GP or XMM)
                } else if (pop == IR_LEA && po.r2 == RSP && po.r1 != RSP &&
                           off64 >= 0LL && off64 <= (int64_t)stk_bytes) {
                    // Valid >64B aggregate stack argument destination LEA (`REP_MOVSB`)
                } else {
                    return false;
                }
            }
        }
    }
    if (sp_d != 0) return false;

    out_m.wrap_start  = wrap_s;
    out_m.setup_start = setup_s;
    out_m.call_idx    = call_idx;
    out_m.call_end    = call_end;
    out_m.stack_bytes = stk_bytes;
    return true;
}

__global__ __launch_bounds__(BLOCK_THREADS, 4) void k_inline_round(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_tus,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    const uint64_t* __restrict__ d_ht_key,
    const uint32_t* __restrict__ d_ht_jid,
    const uint64_t* __restrict__ d_lto_hash,
    const uint32_t* __restrict__ d_lto_jid,
    uint32_t ht_mask,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_is_icf_canon,
    const IrFuncMeta* __restrict__ d_snap_meta,
    const CalleeInfo* __restrict__ d_cinfo,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    WorkerScratch* __restrict__ d_wscratch,
    uint8_t* __restrict__ d_dirty,
    uint8_t* __restrict__ d_reclass,
    uint8_t* __restrict__ d_has_call,
    const uint32_t* __restrict__ d_call_cnt,
    uint8_t* __restrict__ d_perm_inelig,
    uint32_t* __restrict__ d_changed,
    uint32_t* __restrict__ d_any_inlined,
    const uint32_t* __restrict__ d_gate,
    uint32_t gate_mask = 0xFFFFFFFFu,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    if (d_gate != nullptr && ((*d_gate) & gate_mask) == 0u) return;
    uint32_t lane  = threadIdx.x & 31u;
    uint32_t g_wid = blockIdx.x * WARPS_PER_BLOCK + (threadIdx.x >> 5);

    WorkerScratch& wsc = d_wscratch[g_wid];

    while (true) {
        uint32_t idx = 0u;
        if (lane == 0u) idx = atomicAdd(d_work_cursor, 1u);
        idx = __shfl_sync(0xFFFFFFFFu, idx, 0);
        if (idx >= num_jobs) break;

        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[idx] : idx;
        if (d_has_call && d_has_call[jid] == 0u) continue;
        const FuncJob fj = d_jobs[jid];
        if (job_is_dead_or_dup(fj)) continue;

        const TuEnv& env = d_envs[fj.tu_id];
        uint32_t cfl = env.compile_flags;
        uint32_t opt_lvl = cf_opt_level(cfl);
        if (opt_lvl < 2u || (cfl & (CF_NO_INLINE | CF_SYNTAX_ONLY)) != 0u) continue;
        bool allow_lto = (num_tus > 1u) && (opt_lvl >= 3u) && !cf_is_opt_size(cfl) && (d_lto_hash != nullptr);

        const IrFuncMeta fm = d_snap_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 5u || n >= MAX_OPT_IR_OPS) continue;
        const IrOp* ops = d_ir_arena + fm.ir_off;

        if (func_has_opt_hazards(ops, n, env, lane)) {
            if (d_has_call && lane == 0u) d_has_call[jid] = 0u;
            continue;
        }

        // Quick 32-lane check: does caller contain ANY internal (or cross-TU LTO) `IR_CALL_SYM` AND any currently eligible callee?
        uint32_t my_has_int_call = 0u, my_has_elig = 0u, my_self_rec = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            if (ops[i].op == IR_CALL_SYM) {
                uint32_t csid = (uint32_t)ops[i].imm;
                if (csid == fj.sym_id) {
                    my_self_rec = 1u;
                } else {
                    uint32_t cjid = lookup_sym_job(d_ht_key, d_ht_jid, ht_mask, fj.tu_id, csid);
                    if (cjid != UINT32_MAX && cjid != jid) {
                        my_has_int_call = 1u;
                        if (d_cinfo[cjid].eligible & 1u) my_has_elig = 1u;
                    } else if (allow_lto && csid < env.num_syms) {
                        const SymRec& csym = env.syms[csid];
                        if (!csym.is_defined && csym.kind == SYM_FUNC && !csym.is_weak && !csym.is_alias &&
                            (csym.sym_flags & SYMF_NOINLINE) == 0u && csym.asm_name_len == 0u &&
                            !is_hazard_callee_hash(csym.name_hash)) {
                            uint32_t ljid = lookup_lto_job(d_lto_hash, d_lto_jid, ht_mask, d_jobs, d_envs, env, csym);
                            if (ljid != UINT32_MAX && ljid != jid) {
                                my_has_int_call = 1u;
                                if ((d_cinfo[ljid].eligible & 2u) != 0u && d_cinfo[ljid].has_reloc == 0u) {
                                    my_has_elig = 1u;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!__any_sync(0xFFFFFFFFu, my_has_int_call != 0u)) {
            if (d_has_call && lane == 0u) d_has_call[jid] = 0u;
            continue;
        }
        if (!__any_sync(0xFFFFFFFFu, my_has_elig != 0u)) continue;
        bool caller_is_self_rec = (__any_sync(0xFFFFFFFFu, my_self_rec != 0u) != 0);

        uint32_t did_inline = 0u;
        uint32_t new_off    = 0u;
        uint32_t new_len    = 0u;

        if (lane == 0u) {
            // Caller must have standard `PUSH RBP; MOV RBP, RSP; PROLOGUE_SUB_RSP (aux<=16)` prologue
            if (ops[0].op == IR_PUSH && ops[0].r1 == RBP &&
                ops[1].op == IR_MOV_RR64 && ops[1].r1 == RBP && ops[1].r2 == RSP &&
                ops[2].op == IR_PROLOGUE_SUB_RSP && ops[2].aux <= 16u &&
                (ops[2].imm & 15ULL) == 0ULL && ops[2].imm <= 0x20000000ULL)
            {
                int32_t cur_frame = (int32_t)(uint32_t)ops[2].imm;
                // Exact ICF canonical check: only block reloc-bearing callees if ICF is active and THIS job has ICF duplicates!
                bool caller_is_icf_canon = (d_is_icf_canon != nullptr) && (d_is_icf_canon[jid] != 0u);

                CallSiteMatch* sites = wsc.sites;
                uint32_t nsites = 0u;
                uint32_t est_len = n;
                uint32_t min_start = 3u;

                for (uint32_t i = 3u; i < n && nsites < MAX_INLINE_SITES; i++) {
                    if (ops[i].op != IR_CALL_SYM) continue;
                    uint32_t callee_sid = (uint32_t)ops[i].imm;
                    if (callee_sid == fj.sym_id) continue; // direct self-recursion guard
                    uint32_t cjid = lookup_sym_job(d_ht_key, d_ht_jid, ht_mask, fj.tu_id, callee_sid);
                    bool is_cross_tu = false;
                    if (cjid == UINT32_MAX && allow_lto && callee_sid < env.num_syms) {
                        const SymRec& csym = env.syms[callee_sid];
                        if (!csym.is_defined && csym.kind == SYM_FUNC && !csym.is_weak && !csym.is_alias &&
                            (csym.sym_flags & SYMF_NOINLINE) == 0u && csym.asm_name_len == 0u &&
                            !is_hazard_callee_hash(csym.name_hash)) {
                            uint32_t ljid = lookup_lto_job(d_lto_hash, d_lto_jid, ht_mask, d_jobs, d_envs, env, csym);
                            if (ljid != UINT32_MAX && ljid != jid) {
                                const FuncJob lfj = d_jobs[ljid];
                                const TuEnv& lenv = d_envs[lfj.tu_id];
                                if (lfj.sym_id < lenv.num_syms &&
                                    lto_sigs_compatible(env, csym, lenv, lfj, lenv.syms[lfj.sym_id])) {
                                    cjid = ljid;
                                    is_cross_tu = true;
                                }
                            }
                        }
                    }
                    if (cjid == UINT32_MAX || cjid == jid) continue;

                    const CalleeInfo ci = d_cinfo[cjid];
                    if (is_cross_tu) {
                        if ((ci.eligible & 2u) == 0u || ci.has_reloc != 0u) continue;
                    } else {
                        if ((ci.eligible & 1u) == 0u) continue;
                        if (caller_is_icf_canon && ci.has_reloc) continue;
                    }
                    // Avoid bloating a directly self-recursive caller's stack frame & register pressure with large non-inline callees
                    if (caller_is_self_rec && (ci.is_inline_attr & 3u) == 0u && ci.ir_len > 128u) continue;

                    uint32_t site_caller_cap = 0u;
                    if (cf_is_opt_size(cfl)) {
                        site_caller_cap = 2048u;
                    } else if ((ci.is_inline_attr & 2u) != 0u) {
                        site_caller_cap = MAX_OPT_IR_OPS; // 20,480 ops for explicit SYMF2_ALWAYS_INLINE
                    } else if (opt_lvl >= 3u) {
                        if ((ci.is_inline_attr & 4u) != 0u) {
                            // Single-caller LINK_STATIC (`ccnt == 1`): zero .text bloat!
                            site_caller_cap = (n > 9216u) ? 16384u : 12288u;
                        } else if (n > 9216u) {
                            // Mega-caller guard (`sqlite3VdbeExec`, `luaV_execute`): only compact helpers for multi-caller (ccnt >= 3)
                            if ((ci.is_inline_attr & 8u) != 0u) {
                                if (ci.ir_len > 768u) continue;
                                site_caller_cap = 16384u;
                            } else if ((ci.is_inline_attr & 16u) != 0u) {
                                if (ci.ir_len > 512u) continue;
                                site_caller_cap = 16384u;
                            } else {
                                if (ci.ir_len > 192u) continue;
                                site_caller_cap = 12288u;
                            }
                        } else {
                            if ((ci.is_inline_attr & (16u | 8u)) != 0u) site_caller_cap = 12288u;
                            else                                        site_caller_cap = (num_jobs > 256u) ? 8192u : 9216u;
                        }
                    } else {
                        site_caller_cap = ((ci.is_inline_attr & 1u) != 0u) ? 6144u : 4096u;
                    }
                    if (site_caller_cap > MAX_OPT_IR_OPS) site_caller_cap = MAX_OPT_IR_OPS;

                    // Callee adds `(ci.ir_len - 2)` net ops at `call_idx` (replaces 1 `IR_CALL_SYM` with `ci.ir_len - 1` ops)
                    uint32_t added_ops = (ci.ir_len >= 2u) ? (ci.ir_len - 2u) : 0u;
                    if (est_len + added_ops > site_caller_cap) continue;

                    CallSiteMatch m{};
                    if (!try_match_call_wrapper(ops, n, min_start, i, ci.max_param_end, m)) continue;

                    int32_t next_frame = (cur_frame + 15) & ~15;
                    int32_t loc_base = next_frame;
                    next_frame += (int32_t)((ci.frame_size + 15u) & ~15u);
                    int32_t arg_base = 0;
                    if (m.stack_bytes > 0) {
                        int32_t abytes = (m.stack_bytes + 15) & ~15;
                        next_frame += abytes;
                        arg_base = next_frame; // `[RSP + off]` maps to `[RBP + (-arg_base + off)]`!
                    }
                    if (next_frame > 0x10000000) continue;

                    m.callee_jid = cjid;
                    m.local_base = loc_base;
                    m.arg_base   = arg_base;
                    sites[nsites++] = m;
                    cur_frame = next_frame;
                    est_len  += added_ops;
                    min_start = m.call_end;
                    i         = m.call_end - 1u;
                }

                if (nsites > 0u && est_len <= MAX_OPT_IR_OPS) {
                    uint32_t out_p = 0u;
                    uint32_t si = 0u;
                    for (uint32_t i = 0u; i < n; ) {
                        if (si < nsites && i == sites[si].wrap_start) {
                            const CallSiteMatch& m = sites[si];
                            const CalleeInfo ci    = d_cinfo[m.callee_jid];
                            const IrOp* cops       = d_ir_arena + ci.ir_off;
                            const FuncJob cfj      = d_jobs[m.callee_jid];
                            bool callee_icf_remap  = false;
                            uint32_t callee_src_tu = cfj.tu_id;
                            if ((cfj.func_flags & 512u) != 0u && d_icf_canon != nullptr) {
                                uint32_t cid = d_icf_canon[m.callee_jid];
                                if (cid < num_jobs && d_jobs[cid].tu_id != fj.tu_id) {
                                    callee_src_tu = d_jobs[cid].tu_id;
                                    callee_icf_remap = true;
                                }
                            }
                            const TuEnv& callee_src_env = d_envs[callee_src_tu];

                            // 1. NOP out `[wrap_start .. setup_start - 1]`, preserving `flags & 1` on `wrap_start`
                            for (uint32_t p = m.wrap_start; p < m.setup_start; p++) {
                                wsc.idx_map[p] = (uint16_t)out_p;
                                wsc.buf[out_p++] = {IR_NOP, 0, 0, (uint8_t)(p == m.wrap_start ? (ops[p].flags & 1u) : 0u), 0u, 0ULL};
                            }

                            // 2. Emit `[setup_start .. call_idx - 1]`, rewriting `[RSP + off]` -> `[RBP + (-arg_base + off)]`
                            for (uint32_t p = m.setup_start; p < m.call_idx; p++) {
                                wsc.idx_map[p] = (uint16_t)out_p;
                                IrOp po = ops[p];
                                if (m.stack_bytes > 0) {
                                    int32_t off = (int32_t)(int64_t)po.imm;
                                    uint8_t mw = 0u; bool is_xmm = false;
                                    if ((po.flags & 0x30u) == 0u && is_mem_store_op(po.op, mw, is_xmm) && po.r1 == RSP) {
                                        po.r1  = RBP;
                                        po.imm = (uint64_t)(int64_t)(-m.arg_base + off);
                                    } else if (po.op == IR_LEA && po.r2 == RSP) {
                                        po.r2  = RBP;
                                        po.imm = (uint64_t)(int64_t)(-m.arg_base + off);
                                    }
                                }
                                wsc.buf[out_p++] = po;
                            }

                            // 3. Splice callee `[0 .. ci.ir_len - 2]` at `splice_pos = out_p`!
                            uint32_t splice_pos = out_p;
                            wsc.idx_map[m.call_idx] = (uint16_t)splice_pos;
                            uint32_t c_epi = ci.ir_len - 2u;
                            uint32_t splice_after = splice_pos + (ci.ir_len - 1u);

                            // c = 0..2 (callee prologue) -> NOPs
                            wsc.buf[out_p++] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wsc.buf[out_p++] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            wsc.buf[out_p++] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};

                            bool r11_param = (ci.r11_old_rbp != 0u);
                            for (uint32_t c = 3u; c < c_epi; c++) {
                                IrOp co = cops[c];
                                uint8_t cop = co.op;
                                if (co.flags & 1u) r11_param = false;

                                // Internal early return `IR_LEAVE; IR_RET` -> `IR_NOP (preserves flags&1); IR_JMP splice_after`!
                                if (cop == IR_LEAVE && c + 1u < c_epi && cops[c + 1u].op == IR_RET) {
                                    wsc.buf[out_p++] = {IR_NOP, 0, 0, (uint8_t)(co.flags & 1u), 0u, 0ULL};
                                    wsc.buf[out_p++] = {IR_JMP, 0, 0, 0u, 0u, (uint64_t)splice_after};
                                    c++;
                                    continue;
                                }
                                if (cop == IR_LEAVE || cop == IR_RET || cop == IR_CLABEL) {
                                    // Unreachable stray epilogue op or 0-byte C goto label -> neutralize cleanly
                                    wsc.buf[out_p++] = {IR_NOP, 0, 0, (uint8_t)(co.flags & 1u), 0u, 0ULL};
                                    continue;
                                }

                                if (cop == IR_JMP || cop == IR_JCC) {
                                    r11_param = false;
                                    uint32_t ct = (uint32_t)co.imm;
                                    if (ct > c_epi) ct = c_epi;
                                    co.imm = (uint64_t)(splice_pos + ct);
                                } else {
                                    if (callee_icf_remap &&
                                        (cop == IR_CALL_SYM || cop == IR_MOV_RIP_GOT || cop == IR_MOV_SYM_32S ||
                                         cop == IR_LEA_TLS || (cop == IR_LEA_RIP_RELOC && co.r2 == REL_SYM))) {
                                        int32_t rsid = icf_remap_sym_dev(callee_src_env, env, (uint32_t)co.imm);
                                        if (rsid >= 0) co.imm = (uint64_t)(uint32_t)rsid;
                                    }
                                    // Remap `R11` stack parameter reads (`[R11 + 16 + off]` -> `[RBP + (-arg_base + off)]`)
                                    bool did_r11 = false;
                                    if (r11_param) {
                                        int32_t cd = (int32_t)(int64_t)co.imm;
                                        if (cop == IR_MOV_RM64 && co.r2 == R11 && (co.flags & 0x30u) == 0u && cd >= 16) {
                                            co.r2  = RBP;
                                            co.imm = (uint64_t)(int64_t)(-m.arg_base + (cd - 16));
                                            did_r11 = true;
                                        } else if (cop == IR_LEA && co.r2 == R11 && cd >= 16) {
                                            co.r2  = RBP;
                                            co.imm = (uint64_t)(int64_t)(-m.arg_base + (cd - 16));
                                            did_r11 = true;
                                        }
                                        uint16_t gu, gd, xu, xd;
                                        bool wf, rf, pdef;
                                        ir_op_reg_effects(cops[c], gu, gd, xu, xd, wf, rf, pdef);
                                        if (gd & (1u << R11)) r11_param = false;
                                    }

                                    // Remap `RBP` local accesses (`[RBP - d]` -> `[RBP - (local_base + d)]`)
                                    // and `ParseLean` stack params (`[RBP + 16 + off]` -> `[RBP + (-arg_base + off)]`)
                                    if (!did_r11) {
                                        int32_t cd = (int32_t)(int64_t)co.imm;
                                        auto remap_rbp_disp = [&](int32_t old_d) -> uint64_t {
                                            if (old_d < 0) return (uint64_t)(int64_t)(old_d - m.local_base);
                                            return (uint64_t)(int64_t)(-m.arg_base + (old_d - 16));
                                        };
                                        uint8_t mw = 0u; bool is_xmm = false;
                                        if (cop == IR_LEA && co.r2 == RBP) {
                                            co.imm = remap_rbp_disp(cd);
                                        } else if ((co.flags & 0x30u) == 0u && is_mem_load_op(cop, mw, is_xmm) && co.r2 == RBP) {
                                            co.imm = remap_rbp_disp(cd);
                                        } else if ((co.flags & 0x30u) == 0u && is_mem_store_op(cop, mw, is_xmm) && co.r1 == RBP) {
                                            co.imm = remap_rbp_disp(cd);
                                        } else if ((cop == IR_XCHG_MR || cop == IR_LOCK_XADD_MR || cop == IR_LOCK_CMPXCHG_MR) &&
                                                   (co.flags & 0x30u) == 0u && co.r2 == RBP) {
                                            co.imm = remap_rbp_disp(cd);
                                        }
                                    }
                                }
                                wsc.buf[out_p++] = co;
                            }

                            // c = c_epi (replaces `IR_LEAVE; IR_RET`): jump to `splice_after`
                            wsc.buf[out_p++] = {IR_JMP, 0, 0, (uint8_t)(cops[c_epi].flags & 1u), 0u, (uint64_t)splice_after};

                            // 4. NOP out `[call_idx + 1 .. call_end - 1]` (`ADD RSP` + `MOV RSP, [RSP+0]`)
                            for (uint32_t p = m.call_idx + 1u; p < m.call_end; p++) {
                                wsc.idx_map[p] = (uint16_t)out_p;
                                wsc.buf[out_p++] = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                            }

                            i = m.call_end;
                            si++;
                            continue;
                        }

                        wsc.idx_map[i] = (uint16_t)out_p;
                        wsc.buf[out_p++] = ops[i];
                        i++;
                    }
                    wsc.idx_map[n] = (uint16_t)out_p;

                    // Update caller's `IR_PROLOGUE_SUB_RSP` frame size (`wsc.buf[2]`)
                    uint32_t aligned_frame = ((uint32_t)cur_frame + 15u) & ~15u;
                    wsc.buf[2].imm = (uint64_t)aligned_frame;

                    // Remap caller's original `IR_JMP` / `IR_JCC` targets (skipping spliced callee ranges!)
                    si = 0u;
                    for (uint32_t orig_i = 0u; orig_i < n; orig_i++) {
                        if (si < nsites && orig_i == sites[si].call_idx) {
                            si++;
                            continue; // spliced callee jumps were already mapped to `splice_pos + ct`!
                        }
                        uint8_t kop = ops[orig_i].op;
                        if (kop == IR_JMP || kop == IR_JCC) {
                            uint32_t out_k = (uint32_t)wsc.idx_map[orig_i];
                            uint32_t tgt   = (uint32_t)ops[orig_i].imm;
                            uint32_t nt    = (tgt <= n) ? (uint32_t)wsc.idx_map[tgt] : out_p;
                            if (nt >= out_p) nt = out_p - 1u;
                            wsc.buf[out_k].imm = (uint64_t)nt;
                        }
                    }

                    // Allocate fresh slice in `d_ir_arena` (NEVER overwrite `d_snap_meta` slice in-place during round!)
                    uint32_t alloc_off = atomicAdd(d_ir_bump, out_p);
                    if (alloc_off + out_p <= ir_arena_cap) {
                        did_inline = 1u;
                        new_off    = alloc_off;
                        new_len    = out_p;
                    }
                }
            }
        }

        did_inline = __shfl_sync(0xFFFFFFFFu, did_inline, 0);
        if (did_inline != 0u) {
            new_off = __shfl_sync(0xFFFFFFFFu, new_off, 0);
            new_len = __shfl_sync(0xFFFFFFFFu, new_len, 0);
            IrOp* dst = d_ir_arena + new_off;
            for (uint32_t k = lane; k < new_len; k += 32u) {
                dst[k] = wsc.buf[k];
            }
            __syncwarp();
            if (d_ir_loc) {
                arch_d::ir_loc_remap_via_tmp(
                    d_ir_loc + fm.ir_off, d_ir_loc + new_off,
                    reinterpret_cast<uint32_t*>(wsc.buf), n, new_len, wsc.idx_map, lane);
            }
            if (lane == 0u) {
                d_meta[jid].ir_off = new_off;
                d_meta[jid].ir_len = new_len;
                d_dirty[jid]       = 1u;
                if (d_reclass) d_reclass[jid] = 1u;
                if (d_perm_inelig && fj.sym_id < env.num_syms) {
                    uint32_t my_ccnt = d_call_cnt ? d_call_cnt[jid] : 1u;
                    if (new_len > 2u * callee_max_ops_dev(cfl, env.syms[fj.sym_id], my_ccnt, false)) {
                        d_perm_inelig[jid] |= 3u;
                    }
                }
                atomicAdd(d_changed, 1u);
                if (d_any_inlined) atomicOr(d_any_inlined, 1u);
            }
        }
    }
}

// ============================================================
// Step S4: Call-Free Function `XMM6..XMM15` Scalar Register Promotion + `MOVQ`/`MOVD` Peephole
// ============================================================
__global__ __launch_bounds__(BLOCK_THREADS, 2) void k_xmm_promote(
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const TuEnv* __restrict__ d_envs,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_work_cursor,
    IrOp* __restrict__ d_ir_arena,
    IrFuncMeta* __restrict__ d_meta,
    WorkerScratch* __restrict__ d_wscratch,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    __shared__ SroaWarpSmem s_smem[WARPS_PER_BLOCK];
    uint32_t lane    = threadIdx.x & 31u;
    uint32_t wid_blk = threadIdx.x >> 5;
    uint32_t g_wid   = blockIdx.x * WARPS_PER_BLOCK + wid_blk;

    SroaWarpSmem& sm   = s_smem[wid_blk];
    WorkerScratch& wsc = d_wscratch[g_wid];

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
        if (lane == 0u) sm.cur_env = &env;
        __syncwarp();

        IrFuncMeta fm = d_meta[jid];
        uint32_t n = fm.ir_len;
        if (n < 4u || n > MAX_OPT_IR_OPS) continue;
        IrOp* ops = d_ir_arena + fm.ir_off;

        // Fast opcode-only prefilter: require ZERO calls/hazards AND >= 1 SSE FP mem or MOVQ/MOVD op!
        uint32_t my_bad = 0u, my_fp = 0u, my_movq = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            const IrOp o = ops[i];
            uint8_t op = o.op;
            if (op == IR_CALL_SYM || op == IR_CALL_R64 || op == IR_INLINE_ASM ||
                op == IR_ASM_BARRIER || op == IR_RAW_BYTES || (op == IR_LEA && o.r2 == 255u)) {
                my_bad = 1u;
            } else if (op == IR_MOVSD_XM || op == IR_MOVSD_MX || op == IR_MOVSS_XM || op == IR_MOVSS_MX) {
                my_fp = 1u;
            } else if (op == IR_MOVQ_RX || op == IR_MOVQ_XR || op == IR_MOVD_RX || op == IR_MOVD_XR) {
                my_movq = 1u;
            }
        }
        bool has_fp   = (__any_sync(0xFFFFFFFFu, my_fp != 0u) != 0);
        bool has_movq = (__any_sync(0xFFFFFFFFu, my_movq != 0u) != 0);
        if (__any_sync(0xFFFFFFFFu, my_bad != 0u) || (!has_fp && !has_movq)) continue;

        uint32_t my_xmm_used = 0u;
        for (uint32_t i = lane; i < n; i += 32u) {
            OpEffects ef = ir_op_reg_effects_pod(ops[i]);
            my_xmm_used |= (uint32_t)(ef.xu | ef.xd);
        }

        for (int off = 16; off > 0; off >>= 1) {
            my_xmm_used |= __shfl_xor_sync(0xFFFFFFFFu, my_xmm_used, off);
        }
        // Unused registers among XMM6..XMM15 (`0xFFC0u`)
        uint32_t avail_xmm_mask = (~my_xmm_used) & 0xFFC0u;

        uint32_t my_need_peep = has_movq ? 1u : 0u;
        uint32_t loc_did_any  = 0u;

        if (has_fp && avail_xmm_mask != 0u) {
            classify_rbp_slots(ops, n, lane, sm, wsc, true, wsc.live_fl);
            if (sm.ht_ovf == 0u) {
                // Verify candidate FP-touched slots only use width-compatible promoting opcodes!
                for (uint32_t i = lane; i < n; i += 32u) {
                    const IrOp o = ops[i];
                    uint8_t mw = 0u; bool is_xmm = false;
                    if ((o.flags & 0x30u) == 0u && is_mem_load_op(o.op, mw, is_xmm) && o.r2 == RBP) {
                        int32_t d = (int32_t)(int64_t)o.imm;
                        int s = slot_ht_find(sm, d);
                        if (s >= 0 && o.op != IR_MOVSD_XM && o.op != IR_MOV_RM64 && o.op != IR_MOVSS_XM && o.op != IR_MOV_RM32) {
                            atomicOr((uint32_t*)((uintptr_t)&sm.ht_flags[s] & ~3ULL),
                                     1u << ((((uintptr_t)&sm.ht_flags[s]) & 3u) * 8u));
                        }
                    }
                }
                __syncwarp();

                // Pre-identify single-BB short-lived `st==1, ld>=1` FP temps so whole-function `XMM6..XMM15`
                // are reserved FIRST for cross-BB / loop-carried / multi-store FP variables!
                uint32_t hc = sm.ht_count;
                uint32_t my_has_loc_cand = 0u;
                for (uint32_t idx_s = lane; idx_s < hc; idx_s += 32u) {
                    uint32_t s = (uint32_t)sm.ht_used[idx_s];
                    uint8_t fl = sm.ht_flags[s];
                    uint8_t wd = sm.ht_width[s];
                    bool cand = ((fl & (1u | 32u)) == 0u) && ((fl & 8u) != 0u) &&
                                (wd == 8u || wd == 4u) && sm.stores(s) == 1u && sm.loads(s) >= 1u;
                    wsc.loc_ok[idx_s]     = cand ? 1u : 0u;
                    wsc.loc_st_idx[idx_s] = 65535u;
                    wsc.loc_min_ld[idx_s] = 65535u;
                    wsc.loc_max_ld[idx_s] = 0u;
                    wsc.loc_bb[idx_s]     = 255u;
                    if (cand) my_has_loc_cand = 1u;
                }
                bool has_loc_cand = (__any_sync(0xFFFFFFFFu, my_has_loc_cand != 0u) != 0);
                bool liv_ready = false;
                if (has_loc_cand) {
                    refresh_branch_targets(ops, n, lane);
                    compute_exact_liveness(ops, n, lane, sm, wsc);
                    if (sm.liv_num_bbs > 0u && sm.liv_num_bbs <= MAX_LIV_BBS) {
                        liv_ready = true;
                        if (lane == 0u) {
                            for (uint32_t i = 3u; i < n; i++) {
                                const IrOp o = ops[i];
                                if (o.op == IR_NOP || (o.flags & 0x30u) != 0u) continue;
                                uint8_t op = o.op;
                                if ((op == IR_MOVSD_MX || op == IR_MOV_MR64 || op == IR_MOVSS_MX || op == IR_MOV_MR32) && o.r1 == RBP) {
                                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                                    if (s >= 0) {
                                        uint8_t idx_s = wsc.ht_idx_of[s];
                                        if (idx_s < hc && wsc.loc_ok[idx_s]) {
                                            wsc.loc_st_idx[idx_s] = (uint16_t)i;
                                            wsc.loc_bb[idx_s]     = wsc.bb_of[i];
                                        }
                                    }
                                } else if ((op == IR_MOVSD_XM || op == IR_MOV_RM64 || op == IR_MOVSS_XM || op == IR_MOV_RM32) && o.r2 == RBP) {
                                    int s = slot_ht_find(sm, (int32_t)(int64_t)o.imm);
                                    if (s >= 0) {
                                        uint8_t idx_s = wsc.ht_idx_of[s];
                                        if (idx_s < hc && wsc.loc_ok[idx_s]) {
                                            uint8_t b = wsc.bb_of[i];
                                            if (wsc.loc_st_idx[idx_s] == 65535u || wsc.loc_bb[idx_s] != b || i <= wsc.loc_st_idx[idx_s]) {
                                                wsc.loc_ok[idx_s] = 0u;
                                            } else {
                                                if (i < wsc.loc_min_ld[idx_s]) wsc.loc_min_ld[idx_s] = (uint16_t)i;
                                                if (i > wsc.loc_max_ld[idx_s]) wsc.loc_max_ld[idx_s] = (uint16_t)i;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        __syncwarp();
                    } else {
                        for (uint32_t idx_s = lane; idx_s < hc; idx_s += 32u) wsc.loc_ok[idx_s] = 0u;
                        __syncwarp();
                    }
                }

                // Step S4: Promote cross-BB / multi-store FP variables FIRST into `XMM6..XMM15`!
                int32_t prom_disp[10];
                uint8_t prom_xreg[10];
                uint8_t prom_width[10];
                uint32_t nprom = 0u;

                if (lane == 0u) {
                    uint32_t rem_mask = avail_xmm_mask;
                    // Pass 0: cross-BB / multi-store slots (`!loc_ok`); Pass 1: only if `!liv_ready`
                    int max_tier = liv_ready ? 1 : 2;
                    for (int tier = 0; tier < max_tier && rem_mask != 0u && nprom < 10u; tier++) {
                        while (rem_mask != 0u && nprom < 10u) {
                            int best_s = -1;
                            uint32_t best_w = 0u;
                            for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                                if (tier == 0 && wsc.loc_ok[idx_s] != 0u) continue;
                                uint32_t s = (uint32_t)sm.ht_used[idx_s];
                                if (sm.ht_disp[s] >= 0) continue;
                                uint8_t fl = sm.ht_flags[s];
                                uint8_t wd = sm.ht_width[s];
                                if ((fl & (1u | 32u)) != 0u || (fl & 8u) == 0u || (wd != 8u && wd != 4u)) continue;
                                if ((uint32_t)sm.loads(s) + (uint32_t)sm.stores(s) < 2u) continue;
                                if (sm.ht_weight[s] > best_w) {
                                    best_w = sm.ht_weight[s];
                                    best_s = (int)s;
                                }
                            }
                            if (best_s < 0) break;
                            int xb = __ffs(rem_mask) - 1;
                            rem_mask &= (rem_mask - 1u);
                            prom_disp[nprom]  = sm.ht_disp[best_s];
                            prom_xreg[nprom]  = (uint8_t)xb;
                            prom_width[nprom] = sm.ht_width[best_s];
                            sm.ht_flags[best_s] |= 1u; // mark claimed
                            nprom++;
                        }
                    }
                }
                nprom = __shfl_sync(0xFFFFFFFFu, nprom, 0);

                if (nprom > 0u) {
                    for (uint32_t r = 0u; r < nprom; r++) {
                        prom_disp[r]  = __shfl_sync(0xFFFFFFFFu, prom_disp[r], 0);
                        prom_xreg[r]  = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)prom_xreg[r], 0);
                        prom_width[r] = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)prom_width[r], 0);
                    }
                    for (uint32_t i = lane; i < n; i += 32u) {
                        IrOp o = ops[i];
                        if ((o.flags & 0x30u) != 0u) continue;
                        uint8_t op = o.op;
                        uint8_t fl = (uint8_t)(o.flags & 1u);
                        if ((op == IR_MOVSD_XM || op == IR_MOV_RM64 || op == IR_MOVSS_XM || op == IR_MOV_RM32) && o.r2 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            for (uint32_t r = 0u; r < nprom; r++) {
                                if (prom_disp[r] == d) {
                                    uint8_t xr = prom_xreg[r];
                                    if (prom_width[r] == 8u) {
                                        if (op == IR_MOVSD_XM) {
                                            ops[i] = {IR_MOVSD_RR, o.r1, xr, fl, 0u, 0ULL};
                                            if (o.r1 == xr) my_need_peep = 1u;
                                        } else {
                                            ops[i] = {IR_MOVQ_RX, o.r1, xr, fl, 0u, 0ULL};
                                            my_need_peep = 1u;
                                        }
                                    } else {
                                        if (op == IR_MOVSS_XM) {
                                            ops[i] = {IR_MOVSS_RR, o.r1, xr, fl, 0u, 0ULL};
                                            if (o.r1 == xr) my_need_peep = 1u;
                                        } else {
                                            ops[i] = {IR_MOVD_RX, o.r1, xr, fl, 0u, 0ULL};
                                            my_need_peep = 1u;
                                        }
                                    }
                                    break;
                                }
                            }
                        } else if ((op == IR_MOVSD_MX || op == IR_MOV_MR64 || op == IR_MOVSS_MX || op == IR_MOV_MR32) && o.r1 == RBP) {
                            int32_t d = (int32_t)(int64_t)o.imm;
                            for (uint32_t r = 0u; r < nprom; r++) {
                                if (prom_disp[r] == d) {
                                    uint8_t xr = prom_xreg[r];
                                    if (prom_width[r] == 8u) {
                                        if (op == IR_MOVSD_MX) {
                                            ops[i] = {IR_MOVSD_RR, xr, o.r2, fl, 0u, 0ULL};
                                            if (xr == o.r2) my_need_peep = 1u;
                                        } else {
                                            ops[i] = {IR_MOVQ_XR, xr, o.r2, fl, 0u, 0ULL};
                                            my_need_peep = 1u;
                                        }
                                    } else {
                                        if (op == IR_MOVSS_MX) {
                                            ops[i] = {IR_MOVSS_RR, xr, o.r2, fl, 0u, 0ULL};
                                            if (xr == o.r2) my_need_peep = 1u;
                                        } else {
                                            ops[i] = {IR_MOVD_XR, xr, o.r2, fl, 0u, 0ULL};
                                            my_need_peep = 1u;
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                    }
                    __syncwarp();
                    my_need_peep = 1u;
                }

                // Step S4b: Local Single-BB Short-Lived XMM Temp Promotion (eliminates ALL `st=1, ld>=1` FP stack temps!)
                // Recomputes exact liveness if S4 claimed any `XMM6..XMM15` so S4b sees them as busy and reuses `XMM0..XMM5` + remaining `XMM6..XMM15`!
                if (liv_ready) {
                    if (nprom > 0u) {
                        compute_exact_liveness(ops, n, lane, sm, wsc);
                    }
                    uint32_t loc_did = 0u;
                    if (lane == 0u) {
                        for (uint32_t idx_s = 0u; idx_s < hc; idx_s++) {
                            if (!wsc.loc_ok[idx_s]) continue;
                            uint32_t s = (uint32_t)sm.ht_used[idx_s];
                            if (sm.ht_flags[s] & 1u) continue;
                            uint32_t st_i = wsc.loc_st_idx[idx_s];
                            uint32_t ml_i = wsc.loc_max_ld[idx_s];
                            if (st_i >= n || ml_i >= n || st_i >= ml_i) continue;
                            int32_t disp = sm.ht_disp[s];
                            uint8_t wd   = sm.ht_width[s];

                            uint16_t busy_xmm = 0u;
                            for (uint32_t k = st_i + 1u; k < ml_i; k++) {
                                busy_xmm |= (uint16_t)(wsc.live_xmm[k] | wsc.op_xu[k] | wsc.op_xd[k]);
                            }
                            busy_xmm |= (uint16_t)(wsc.live_xmm[ml_i] | wsc.op_xu[ml_i]);
                            int chosen = -1;
                            if (sm.loads(s) == 1u &&
                                (ops[ml_i].op == IR_MOVSD_XM || ops[ml_i].op == IR_MOVSS_XM) &&
                                ops[ml_i].r1 < 16u && (busy_xmm & (1u << ops[ml_i].r1)) == 0u) {
                                chosen = (int)ops[ml_i].r1;
                            } else {
                                // Prefer XMM2..XMM15, then XMM0..XMM1
                                uint16_t free_hi = (uint16_t)((~busy_xmm) & 0xFFFCu);
                                uint16_t free_lo = (uint16_t)((~busy_xmm) & 0x0003u);
                                if (free_hi != 0u) chosen = __ffs((uint32_t)free_hi) - 1;
                                else if (free_lo != 0u) chosen = __ffs((uint32_t)free_lo) - 1;
                            }
                            if (chosen < 0) continue;

                            uint8_t xr = (uint8_t)chosen;
                            {
                                IrOp& so = ops[st_i];
                                uint8_t fl = (uint8_t)(so.flags & 1u);
                                if (wd == 8u) {
                                    if (so.op == IR_MOVSD_MX) so = (xr == so.r2) ? IrOp{IR_NOP, 0, 0, fl, 0u, 0ULL} : IrOp{IR_MOVSD_RR, xr, so.r2, fl, 0u, 0ULL};
                                    else                      so = {IR_MOVQ_XR, xr, so.r2, fl, 0u, 0ULL};
                                } else {
                                    if (so.op == IR_MOVSS_MX) so = (xr == so.r2) ? IrOp{IR_NOP, 0, 0, fl, 0u, 0ULL} : IrOp{IR_MOVSS_RR, xr, so.r2, fl, 0u, 0ULL};
                                    else                      so = {IR_MOVD_XR, xr, so.r2, fl, 0u, 0ULL};
                                }
                            }
                            for (uint32_t k = wsc.loc_min_ld[idx_s]; k <= ml_i; k++) {
                                IrOp& lo = ops[k];
                                if ((lo.flags & 0x30u) != 0u || lo.r2 != RBP || (int32_t)(int64_t)lo.imm != disp) continue;
                                uint8_t fl = (uint8_t)(lo.flags & 1u);
                                if (wd == 8u) {
                                    if (lo.op == IR_MOVSD_XM) lo = (lo.r1 == xr) ? IrOp{IR_NOP, 0, 0, fl, 0u, 0ULL} : IrOp{IR_MOVSD_RR, lo.r1, xr, fl, 0u, 0ULL};
                                    else if (lo.op == IR_MOV_RM64) lo = {IR_MOVQ_RX, lo.r1, xr, fl, 0u, 0ULL};
                                } else {
                                    if (lo.op == IR_MOVSS_XM) lo = (lo.r1 == xr) ? IrOp{IR_NOP, 0, 0, fl, 0u, 0ULL} : IrOp{IR_MOVSS_RR, lo.r1, xr, fl, 0u, 0ULL};
                                    else if (lo.op == IR_MOV_RM32) lo = {IR_MOVD_RX, lo.r1, xr, fl, 0u, 0ULL};
                                }
                            }
                            uint16_t xbit = (uint16_t)(1u << xr);
                            for (uint32_t k = st_i + 1u; k <= ml_i; k++) {
                                wsc.live_xmm[k] |= xbit;
                            }
                            wsc.op_xd[st_i] |= xbit;
                            wsc.op_xu[ml_i] |= xbit;
                            loc_did = 1u;
                        }
                    }
                    if (__shfl_sync(0xFFFFFFFFu, loc_did, 0) != 0u) {
                        my_need_peep = 1u;
                        loc_did_any = 1u;
                    }
                }
            }
        }
        bool need_peep = (__any_sync(0xFFFFFFFFu, my_need_peep != 0u) != 0);

        if (need_peep) {
            // Non-adjacent intra-BB GP<->XMM fusion peephole (skips IR_NOPs and scans up to 16 ops forward!):
            //   1. `MOVQ_RX/D rt, xs` ... `MOVQ_XR/D xd, rt` -> `MOVSD/SS_RR xd, xs`
            //   2. `MOV_RM64/32 rt, [m]` ... `MOVQ_XR/D xd, rt` (rt dead) -> `MOVSD/SS_XM xd, [m]`
            //   3. `MOVQ_RX/D rt, xs` ... `MOV_MR64/32 [m], rt` (rt dead) -> `MOVSD/SS_MX [m], xs`
            refresh_branch_targets(ops, n, lane);
            compute_exact_liveness(ops, n, lane, sm, wsc);
            uint32_t peep_changed = 0u;
            if (lane == 0u) {
                for (uint32_t i = 0u; i < n; i++) {
                    IrOp& a = ops[i];
                    uint8_t aop = a.op;
                    if (aop == IR_NOP) continue;
                    if ((aop == IR_MOVSD_RR || aop == IR_MOVSS_RR) && a.r1 == a.r2) {
                        a = {IR_NOP, 0, 0, (uint8_t)(a.flags & 1u), 0u, 0ULL};
                        peep_changed = 1u;
                        continue;
                    }

                    // Case 1 & 3: `a` is `MOVQ_RX rt, xs` or `MOVD_RX rt, xs`
                    if (aop == IR_MOVQ_RX || aop == IR_MOVD_RX) {
                        bool is64 = (aop == IR_MOVQ_RX);
                        uint8_t rt = a.r1, xs = a.r2;
                        uint16_t rt_bit = (uint16_t)(1u << rt);
                        uint16_t xs_bit = (uint16_t)(1u << xs);
                        uint32_t lim = (i + 33u < n) ? (i + 33u) : n;
                        for (uint32_t j = i + 1u; j < lim; j++) {
                            IrOp& b = ops[j];
                            if (b.flags & 1u) break;
                            uint8_t bop = b.op;
                            if (bop == IR_NOP) continue;
                            if (bop == IR_JMP || bop == IR_JCC || bop == IR_RET || bop == IR_LEAVE ||
                                bop == IR_CALL_SYM || bop == IR_CALL_R64 || bop == IR_INLINE_ASM || bop == IR_RAW_BYTES) {
                                break;
                            }
                            if ((is64 && bop == IR_MOVQ_XR && b.r2 == rt) ||
                                (!is64 && bop == IR_MOVD_XR && b.r2 == rt)) {
                                uint8_t xd = b.r1;
                                uint8_t bfl = (uint8_t)(b.flags & 1u);
                                if (xd == xs) {
                                    b = {IR_NOP, 0, 0, bfl, 0u, 0ULL};
                                    wsc.op_gu[j] = 0u; wsc.op_xu[j] = 0u; wsc.op_xd[j] = 0u;
                                } else {
                                    b = {(uint8_t)(is64 ? IR_MOVSD_RR : IR_MOVSS_RR), xd, xs, bfl, 0u, 0ULL};
                                    wsc.op_gu[j] = 0u; wsc.op_xu[j] = xs_bit; wsc.op_xd[j] = (uint16_t)(1u << xd);
                                }
                                peep_changed = 1u;
                                if (xd == xs) continue;
                                if ((wsc.op_xd[j] & xs_bit) != 0u) break;
                                continue;
                            }
                            if ((b.flags & 0x30u) == 0u &&
                                ((is64 && bop == IR_MOV_MR64) || (!is64 && bop == IR_MOV_MR32)) &&
                                b.r2 == rt && b.r1 != rt) {
                                b = {(uint8_t)(is64 ? IR_MOVSD_MX : IR_MOVSS_MX), b.r1, xs, b.flags, 0u, b.imm};
                                wsc.op_gu[j] = (uint16_t)(1u << b.r1);
                                wsc.op_xu[j] = xs_bit;
                                peep_changed = 1u;
                                continue;
                            }
                            if ((wsc.op_gd[j] & rt_bit) != 0u || (wsc.op_xd[j] & xs_bit) != 0u) break;
                        }
                        continue;
                    }

                    // Case 2: `a` is `MOV_RM64/32 rt, [base + disp]` ... `b` is `MOVQ_XR/MOVD_XR xd, rt`
                    if ((aop == IR_MOV_RM64 || aop == IR_MOV_RM32) && (a.flags & 0x30u) == 0u &&
                        a.r1 < 16u && a.r1 != RSP && a.r1 != RBP) {
                        bool is64 = (aop == IR_MOV_RM64);
                        uint8_t rt = a.r1;
                        uint16_t rt_bit = (uint16_t)(1u << rt);
                        uint16_t touched_xmm = 0u;
                        uint32_t lim = (i + 33u < n) ? (i + 33u) : n;
                        for (uint32_t j = i + 1u; j < lim; j++) {
                            IrOp& b = ops[j];
                            if (b.flags & 1u) break;
                            uint8_t bop = b.op;
                            if (bop == IR_NOP) continue;
                            if (bop == IR_JMP || bop == IR_JCC || bop == IR_RET || bop == IR_LEAVE ||
                                bop == IR_CALL_SYM || bop == IR_CALL_R64 || bop == IR_INLINE_ASM || bop == IR_RAW_BYTES) {
                                break;
                            }
                            if ((is64 && bop == IR_MOVQ_XR && b.r2 == rt) ||
                                (!is64 && bop == IR_MOVD_XR && b.r2 == rt)) {
                                uint8_t xd = b.r1;
                                uint16_t og, ox; uint8_t ofl;
                                get_live_out(ops, j, n, wsc, og, ox, ofl);
                                if ((og & rt_bit) == 0u && (touched_xmm & (1u << xd)) == 0u) {
                                    a = {(uint8_t)(is64 ? IR_MOVSD_XM : IR_MOVSS_XM), xd, a.r2, (uint8_t)(a.flags & 1u), 0u, a.imm};
                                    b = {IR_NOP, 0, 0, 0u, 0u, 0ULL};
                                    wsc.op_gd[i] = 0u; wsc.op_xd[i] = (uint16_t)(1u << xd);
                                    wsc.op_gu[j] = 0u; wsc.op_xd[j] = 0u;
                                    peep_changed = 1u;
                                }
                                break;
                            }
                            if ((wsc.op_gu[j] & rt_bit) != 0u || (wsc.op_gd[j] & rt_bit) != 0u) break;
                            touched_xmm |= (uint16_t)(wsc.op_xu[j] | wsc.op_xd[j]);
                        }
                    }
                }
            }
            bool any_peep = (__shfl_sync(0xFFFFFFFFu, peep_changed, 0) != 0u);
            bool any_dead = false;
            if (any_peep || loc_did_any != 0u) {
                any_dead = sweep_dead_pure_defs(ops, n, lane, sm, wsc);
            }
            if (any_peep || any_dead || loc_did_any != 0u) {
                uint32_t new_n = compact_nops_and_thread_jumps(ops, n, lane, wsc, d_ir_loc ? (d_ir_loc + fm.ir_off) : nullptr);
                if (lane == 0u && new_n != n) {
                    d_meta[jid].ir_len = new_n;
                }
                __syncwarp();
            }
        }
    }
}

} // namespace

namespace arch_d {

void launch_ir_opt_inline_sroa(
    uint32_t warp_blocks,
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
    const uint32_t* d_icf_canon,
    uint32_t* d_ir_loc)
{
    (void)d_tus;
    if (num_jobs == 0u || num_tus == 0u) return;

    // 1. Check opt level directly from `wave_compile_flags` (ZERO blocking D2H probe sync!)
    bool is_o3_inline = false;
    bool allow_inline = true;
    if (wave_compile_flags != 0u) {
        uint32_t ol = cf_opt_level(wave_compile_flags);
        if (ol < 2u || (wave_compile_flags & CF_SYNTAX_ONLY) != 0u) return;
        is_o3_inline = (ol >= 3u) && !cf_is_opt_size(wave_compile_flags) && ((wave_compile_flags & CF_NO_INLINE) == 0u);
        allow_inline = ((wave_compile_flags & CF_NO_INLINE) == 0u);
    } else {
        uint32_t* d_ctrl_probe = scratch_buf.ensure<uint32_t>(16u);
        CUDA_CHECK(cudaMemsetAsync(d_ctrl_probe, 0, sizeof(uint32_t)));
        k_check_any_opt2<<<(num_tus + 127u) / 128u, 128u>>>(d_envs, num_tus, d_ctrl_probe);
        uint32_t h_any_opt2 = 0u;
        CUDA_CHECK(cudaMemcpy(&h_any_opt2, d_ctrl_probe, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_any_opt2 == 0u) return;
        is_o3_inline = (h_any_opt2 & 2u) != 0u;
    }

    // 2. Partition `scratch_buf` for hash table, snapshot meta, callee classification, dirty flags & worker warps
    uint32_t ht_cap = 64u;
    while (ht_cap < num_jobs * 4u && ht_cap < (1u << 22)) ht_cap <<= 1;
    uint32_t ht_mask = ht_cap - 1u;

    uint32_t sm_cnt = (uint32_t)gpu_dev_info().sm_count;
    uint32_t max_work_warps = sm_cnt * WARPS_PER_BLOCK;
    if (max_work_warps < 32u) max_work_warps = 32u;
    uint32_t active_warps = (num_jobs < max_work_warps) ? num_jobs : max_work_warps;
    if (active_warps < 1u) active_warps = 1u;
    uint32_t work_blocks = (active_warps + WARPS_PER_BLOCK - 1u) / WARPS_PER_BLOCK;
    if (warp_blocks > 0u && work_blocks > warp_blocks) work_blocks = warp_blocks;
    if (work_blocks < 1u) work_blocks = 1u;

    auto align16 = [](size_t x) -> size_t { return (x + 15ULL) & ~15ULL; };
    bool use_lto = allow_inline && is_o3_inline && (num_tus > 1u) && (num_jobs > 1u);
    size_t off_ctrl       = 0ULL;
    size_t off_ht_key     = align16(off_ctrl       + 40ULL * sizeof(uint32_t));
    size_t off_ht_jid     = align16(off_ht_key     + (size_t)ht_cap * sizeof(uint64_t));
    size_t off_lto_hash   = align16(off_ht_jid     + (size_t)ht_cap * sizeof(uint32_t));
    size_t off_lto_jid    = align16(off_lto_hash   + (use_lto ? ((size_t)ht_cap * sizeof(uint64_t)) : 0ULL));
    size_t off_snap       = align16(off_lto_jid    + (use_lto ? ((size_t)ht_cap * sizeof(uint32_t)) : 0ULL));
    size_t off_cinfo      = align16(off_snap       + (size_t)num_jobs * sizeof(IrFuncMeta));
    size_t off_dirty      = align16(off_cinfo      + (size_t)num_jobs * sizeof(CalleeInfo));
    size_t off_reclass    = align16(off_dirty      + (size_t)num_jobs * sizeof(uint8_t));
    size_t off_hcall      = align16(off_reclass    + (size_t)num_jobs * sizeof(uint8_t));
    size_t off_perm_inel  = align16(off_hcall      + (size_t)num_jobs * sizeof(uint8_t));
    size_t off_perm_fail  = align16(off_perm_inel  + (size_t)num_jobs * sizeof(uint8_t));
    size_t off_call_cnt   = align16(off_perm_fail  + (size_t)num_jobs * sizeof(uint8_t));
    size_t off_icf_canon  = align16(off_call_cnt   + (size_t)num_jobs * sizeof(uint32_t));
    size_t off_wscr       = align16(off_icf_canon  + (d_icf_canon ? ((size_t)num_jobs * sizeof(uint8_t)) : 0ULL));
    size_t total_sz       = align16(off_wscr       + (size_t)(work_blocks * WARPS_PER_BLOCK) * sizeof(WorkerScratch));

    uint8_t* base            = scratch_buf.ensure<uint8_t>(total_sz);
    uint32_t* d_ctrl         = reinterpret_cast<uint32_t*>(base + off_ctrl);
    uint64_t* d_ht_key       = reinterpret_cast<uint64_t*>(base + off_ht_key);
    uint32_t* d_ht_jid       = reinterpret_cast<uint32_t*>(base + off_ht_jid);
    uint64_t* d_lto_hash     = use_lto ? reinterpret_cast<uint64_t*>(base + off_lto_hash) : nullptr;
    uint32_t* d_lto_jid      = use_lto ? reinterpret_cast<uint32_t*>(base + off_lto_jid)  : nullptr;
    IrFuncMeta* d_snap       = reinterpret_cast<IrFuncMeta*>(base + off_snap);
    CalleeInfo* d_cinfo      = reinterpret_cast<CalleeInfo*>(base + off_cinfo);
    uint8_t* d_dirty         = reinterpret_cast<uint8_t*>(base + off_dirty);
    uint8_t* d_reclass       = reinterpret_cast<uint8_t*>(base + off_reclass);
    uint8_t* d_has_call      = reinterpret_cast<uint8_t*>(base + off_hcall);
    uint8_t* d_perm_inelig   = reinterpret_cast<uint8_t*>(base + off_perm_inel);
    uint8_t* d_perm_fail     = reinterpret_cast<uint8_t*>(base + off_perm_fail);
    uint32_t* d_call_cnt     = reinterpret_cast<uint32_t*>(base + off_call_cnt);
    uint8_t* d_is_icf_canon  = d_icf_canon ? reinterpret_cast<uint8_t*>(base + off_icf_canon) : nullptr;
    WorkerScratch* d_wsc     = reinterpret_cast<WorkerScratch*>(base + off_wscr);

    static std::once_flag s_sroa_once;
    std::call_once(s_sroa_once, []() {
        gpu_prefer_max_l1(k_sroa_clean);
        gpu_prefer_max_l1(k_inline_round);
        gpu_prefer_max_l1(k_xmm_promote);
    });

    // 3. Build call-graph hash table & call-site counts BEFORE init SROA so 0-caller functions run SROA ONCE (in fin)!
    //    Single batched memset for ALL 40 control/cursor words (ZERO blocking D2H syncs across the entire inliner!)
    //    d_ctrl layout:
    //      [0]=any_inlined_or_deferred, [1]=elig_accum (bit1=pending_nonleaf_cand),
    //      [2..7]=chg[0..5], [8..13]=inl_cur[0..5], [14..19]=sroa_cur[0..5],
    //      [20]=sink_chg, [21]=sink_cur, [22]=fin_cur, [23]=xmm_cur, [24]=init_cur
    bool will_inline = allow_inline && num_jobs > 1u;
    CUDA_CHECK(cudaMemsetAsync(d_ctrl, 0, 40u * sizeof(uint32_t)));
    if (will_inline) {
        CUDA_CHECK(cudaMemsetAsync(d_dirty, 0, (size_t)num_jobs * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemsetAsync(d_perm_fail, 0, (size_t)num_jobs * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemsetAsync(d_ht_key, 0xFF, (size_t)ht_cap * sizeof(uint64_t)));
        if (use_lto) {
            CUDA_CHECK(cudaMemsetAsync(d_lto_hash, 0xFF, (size_t)ht_cap * sizeof(uint64_t)));
            CUDA_CHECK(cudaMemsetAsync(d_lto_jid,  0xFF, (size_t)ht_cap * sizeof(uint32_t)));
        }
        if (d_is_icf_canon != nullptr) {
            CUDA_CHECK(cudaMemsetAsync(d_is_icf_canon, 0, (size_t)num_jobs * sizeof(uint8_t)));
        }
        k_build_sym_to_job_ht<<<(num_jobs + 255u) / 256u, 256u>>>(
            d_jobs, d_envs, d_icf_canon, d_is_icf_canon, num_jobs,
            d_ht_key, d_ht_jid, d_lto_hash, d_lto_jid, ht_mask);
        CUDA_CHECK(cudaMemsetAsync(d_call_cnt, 0, (size_t)num_jobs * sizeof(uint32_t)));
        k_count_call_sites<<<(num_jobs + 3u) / 4u, 128u>>>(
            d_jobs, d_envs, num_jobs, d_ir_arena, d_meta, d_ht_key, d_ht_jid, ht_mask, d_call_cnt);
    }

    // Initial SROA + `rep movsb` unrolling + stack-pointer forwarding + store-load forwarding + CFG DSE
    k_sroa_clean<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl + 24u,
        d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc, nullptr,
        will_inline ? MAX_CALLEE_OPS : UINT32_MAX, nullptr,
        will_inline ? d_call_cnt : nullptr,
        will_inline ? d_dirty : nullptr,
        will_inline ? d_ctrl : nullptr,
        will_inline ? d_is_icf_canon : nullptr,
        use_lto, d_ir_loc);

    // Sync ICF duplicate metadata in O(1) before inlining so callers in dup TUs see updated canonical slices!
    if (d_icf_canon != nullptr && will_inline) {
        k_sync_icf_dups<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta);
    }

    // 4. Multi-Round Snapshot-Isolated Bottom-Up Non-Leaf DAG GPU Function Inlining (100% Async Device-Gated!)
    if (will_inline) {
        CUDA_CHECK(cudaMemsetAsync(d_reclass, 0, (size_t)num_jobs * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemsetAsync(d_has_call, 1, (size_t)num_jobs * sizeof(uint8_t)));

        k_init_perm_inelig<<<(num_jobs + 127u) / 128u, 128u>>>(
            d_jobs, d_envs, num_jobs, d_ir_arena, d_meta, d_call_cnt, d_icf_canon,
            d_perm_inelig, d_is_icf_canon, use_lto);

        const uint32_t dag_rounds = MAX_DAG_INLINE_ROUNDS;
        const uint32_t inter_sroa_lim = MAX_CALLEE_OPS * 2u;
        const uint32_t cls_blocks = (num_jobs + 3u) / 4u;

        for (uint32_t r = 0u; r < dag_rounds; r++) {
            const uint32_t* prev_chg = (r == 0u) ? nullptr : (d_ctrl + 2u + (r - 1u));
            uint32_t*       cur_chg  = d_ctrl + 2u + r;
            uint32_t*       inl_cur  = d_ctrl + 8u + r;
            uint32_t*       sroa_cur = d_ctrl + 14u + r;

            k_classify_callees<<<cls_blocks, 4u>>>(
                d_jobs, d_envs, num_jobs, d_ir_arena, d_meta, d_snap, d_cinfo, d_ctrl + 1u,
                d_reclass, d_call_cnt,
                d_ht_key, d_ht_jid, d_lto_hash, d_lto_jid, ht_mask,
                d_icf_canon, d_perm_inelig, d_perm_fail, false, (r > 0u), prev_chg, 0xFFFFFFFFu, d_is_icf_canon, use_lto);
            k_inline_round<<<work_blocks, BLOCK_THREADS>>>(
                d_jobs, d_sorted_job_idx, d_envs, num_tus, num_jobs, inl_cur,
                d_ht_key, d_ht_jid, d_lto_hash, d_lto_jid, ht_mask, d_icf_canon, d_is_icf_canon, d_snap, d_cinfo,
                d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc, d_dirty, d_reclass, d_has_call,
                d_call_cnt, d_perm_inelig, cur_chg, d_ctrl, prev_chg, 0xFFFFFFFFu, d_ir_loc);
            k_merge_perm_inelig<<<(num_jobs + 255u) / 256u, 256u>>>(
                d_jobs, d_icf_canon, d_cinfo, num_jobs, d_perm_inelig, d_perm_fail, d_reclass, cur_chg, prev_chg);
            k_sroa_clean<<<work_blocks, BLOCK_THREADS>>>(
                d_jobs, d_sorted_job_idx, d_envs, num_jobs, sroa_cur,
                d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc, d_dirty, inter_sroa_lim, cur_chg, d_call_cnt,
                nullptr, nullptr, d_is_icf_canon, use_lto, d_ir_loc);
            if (d_icf_canon != nullptr) {
                k_sync_icf_dups<<<(num_jobs + 255u) / 256u, 256u>>>(d_jobs, d_icf_canon, num_jobs, d_meta, cur_chg);
            }
        }

        // Acyclic fallback non-leaf final round (device-gated on bit 1 of `d_ctrl[1]` — ZERO host sync!)
        k_classify_callees<<<cls_blocks, 4u>>>(
            d_jobs, d_envs, num_jobs, d_ir_arena, d_meta, d_snap, d_cinfo, d_ctrl + 1u,
            nullptr, d_call_cnt,
            d_ht_key, d_ht_jid, d_lto_hash, d_lto_jid, ht_mask,
            d_icf_canon, d_perm_inelig, nullptr, true, false, d_ctrl + 1u, 2u, d_is_icf_canon, use_lto);
        k_inline_round<<<work_blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_tus, num_jobs, d_ctrl + 21u,
            d_ht_key, d_ht_jid, d_lto_hash, d_lto_jid, ht_mask, d_icf_canon, d_is_icf_canon, d_snap, d_cinfo,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc, d_dirty, d_reclass, d_has_call,
            d_call_cnt, d_perm_inelig, d_ctrl + 20u, d_ctrl, d_ctrl + 1u, 2u, d_ir_loc);

        // Single final device-gated SROA clean across ALL remaining dirty/deferred callers (`d_dirty[jid] == 1`)!
        k_sroa_clean<<<work_blocks, BLOCK_THREADS>>>(
            d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl + 22u,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, d_wsc, d_dirty, UINT32_MAX, d_ctrl,
            nullptr, nullptr, nullptr, nullptr, false, d_ir_loc);
    }

    // 5. Step S4: Promote hot scalarized FP locals into unused `XMM6..XMM15` + Local Single-BB XMM Temps!
    k_xmm_promote<<<work_blocks, BLOCK_THREADS>>>(
        d_jobs, d_sorted_job_idx, d_envs, num_jobs, d_ctrl + 23u, d_ir_arena, d_meta, d_wsc, d_ir_loc);
    // Note: downstream passes (`loop_tco`, `unroll`, `cfg`, `cmov`, `regalloc`, `post_ra_finish`, `simd`)
    // all skip `FJ_ICF_DUP` (512u), and `post_ra_finish` / `simd` sync ICF duplicates once at the end!
}

} // namespace arch_d
