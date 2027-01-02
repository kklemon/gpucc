#pragma once
#include "core/dbg_ir.hpp"
#include "backend/decl/decl_types.hpp"
#include <cstdint>

static constexpr uint32_t FC_MAX_LOCALS   = 2048;
static constexpr uint32_t FC_MAX_SCOPES   = 64;
static constexpr uint32_t FC_MAX_BREAKS   = 1024;
static constexpr uint32_t FC_MAX_CONTS    = 512;
static constexpr uint32_t FC_MAX_CASES    = 1024;
static constexpr uint32_t FC_MAX_SWITCHES = 32;
static constexpr uint32_t FC_MAX_LOOPS    = 64;
static constexpr uint32_t FC_MAX_LABELS   = 512;
static constexpr uint32_t FC_MAX_GOTOS    = 1024;
static constexpr uint32_t FC_MAX_RETS     = 512;
static constexpr uint32_t FC_MAX_LTAGS    = 64;
static constexpr uint32_t FC_MAX_BIN_FRAMES = 512;
static constexpr uint32_t FC_MAX_CALL_ARGS  = 512;

struct LocalTagEntry {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t type_id;
    uint8_t  kind; // TY_STRUCT, TY_UNION, TY_ENUM
    uint8_t  pad[3];
};

struct BinFrame {
    uint8_t  kind;   // 0 = pending binary op (prec >= 3), 1 = opened non-cast '('
    uint8_t  op;     // kind==0: binary op
    uint8_t  prec;   // kind==0: operator precedence
    uint8_t  flags;  // kind==0: bit0=lfloat, bit1=lhs_in_imm; kind==1: saved a.overflow
    uint32_t u0;     // kind==0: decayed ltid;     kind==1: saved cur.end
    uint32_t u1;     // kind==0: push_ir_pos;      kind==1: outer_rp
    uint32_t u2;     // kind==0: after_push_pos;   kind==1: in_s
    uint32_t u3;     // kind==0: push_rel_s;       kind==1: ir_s
    uint32_t op_tok; // kind==0: token index of binary operator for diagnostics
    uint8_t  lhs_cm; // kind==0: decayed LHS const_mask
    uint8_t  pad_bf[3];
    int64_t  imm;    // kind==0: constant LHS val; kind==1: (save_la << 32) | rel_s
};

struct CallArgSlot {
    uint32_t tid;
    int32_t  rbp_off;
    uint8_t  cls_lo;
    uint8_t  cls_hi;
    uint8_t  n_eb;
    uint8_t  flags;  // bit 0 = is_agg_mem, bit 1 = on_stack
};

struct SwitchCaseRec {
    int64_t  val;
    uint32_t target_pos;
    uint8_t  is_default;
};

struct SwitchFrame {
    uint32_t dispatch_jmp;
    uint32_t case_start;
    uint32_t case_count;
    int32_t  default_pos;
    uint32_t break_start;
    uint32_t expr_tid;
    int32_t  expr_slot;
};

struct LoopFrame {
    uint32_t break_start;
    uint32_t cont_start;
    bool     is_switch;
    uint32_t local_base;
    uint32_t scope_depth;
};

struct LabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t code_pos;
    uint32_t inline_id;
};

struct GotoPatch {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t jmp_disp_at;
    uint32_t inline_id;
};

static constexpr uint32_t FC_MAX_LOCAL_LABELS = 32;

struct LocalLabelRec {
    uint64_t hash;
    uint32_t off;
    uint32_t len;
    uint32_t scope_depth;
    uint32_t label_id;
};

struct FuncProf {
    uint64_t clk_const;
    uint64_t clk_inval;
    uint64_t clk_inline;
    uint64_t clk_asm;
    uint64_t clk_assign_rw;
    uint64_t clk_decl;
    uint64_t clk_sym;
    uint64_t clk_type_probe;
    uint64_t clk_sassert;
    uint64_t clk_generic;
    uint64_t clk_typeof;
    uint64_t clk_call;
    uint32_t cnt_const;
    uint32_t cnt_inval;
    uint32_t toks_inval;
    uint32_t cnt_inl1;
    uint32_t cnt_inl4;
    uint32_t toks_inl;
    uint32_t cnt_asm;
    uint32_t cnt_assign_rw;
    uint32_t cnt_decl;
    uint32_t cnt_sym;
    uint32_t cnt_type_probe;
    uint32_t cnt_sassert;
    uint32_t cnt_generic;
    uint32_t cnt_typeof;
    uint32_t cnt_call;
    uint32_t in_const_depth;
};

struct ConstMemoEntry {
    uint32_t s;
    uint32_t e;
    uint32_t epoch;
    uint8_t  status;
    uint8_t  is_bool_expr;
    uint16_t pad;
    int64_t  val;
};

struct FieldCacheEntry {
    uint32_t agg_tid;
    uint32_t name_len;
    uint32_t extra_off;
    uint32_t pad;
    uint64_t name_hash;
    FieldRec field;
};

struct SymCacheEntry {
    uint64_t name_hash;
    uint32_t name_len;
    int32_t  sid;
    uint32_t epoch;
    uint32_t pad;
};

struct FuncScratch {
    // Hot per-function prefix (~6 KB contiguous -> L1D/L2 resident for 99% of functions!)
    int16_t           local_hash[256];
    uint32_t          scope_base[FC_MAX_SCOPES];
    uint32_t          ltypedef_base[FC_MAX_SCOPES];
    int32_t           scope_frame_base[FC_MAX_SCOPES];
    uint32_t          scope_label_base[FC_MAX_SCOPES];
    uint16_t          const_local_list[64];
    uint32_t          if_jmp_sp;
    uint32_t          memo_epoch;
    uint32_t          cache_epoch;
    FieldCacheEntry   field_cache[64];
    SymCacheEntry     sym_cache[64];
    SymCacheEntry     tag_cache[16];
    LocalVar          locals[FC_MAX_LOCALS];
    // Cold / large-function-only arrays
    LocalTypedefEntry ltypedefs[128];
    uint32_t          break_patches[FC_MAX_BREAKS];
    uint32_t          cont_patches[FC_MAX_CONTS];
    SwitchCaseRec     cases[FC_MAX_CASES];
    SwitchFrame       switches[FC_MAX_SWITCHES];
    LoopFrame         loops[FC_MAX_LOOPS];
    LabelRec          labels[FC_MAX_LABELS];
    GotoPatch         gotos[FC_MAX_GOTOS];
    uint32_t          ret_patches[FC_MAX_RETS];
    uint32_t          if_end_jmps[512];
    ConstMemoEntry    const_memo[256];
    char              asm_tpl[4096];
    char              asm_inst[8192];
    DeclScratch       dscr;
    FuncProf          prof_buf;
    // Block-scoped tags, qualifier masks for _Generic, & off-stack expression/call frames
    uint32_t          ltag_base[FC_MAX_SCOPES];
    LocalTagEntry     ltags[FC_MAX_LTAGS];
    uint8_t           local_const_mask[FC_MAX_LOCALS]; // bits 0..5: const at ptr depth 0..5; bits 6..7: 1=signed char, 2=plain char, 3=uchar
    uint8_t           local_vol_mask[FC_MAX_LOCALS];   // bits 0..5: volatile at ptr depth 0..5
    uint8_t           local_flags[FC_MAX_LOCALS];      // LvalFlags (LVF_REGISTER, LVF_PARAM, LVF_LONG, LVF_LLONG)
    uint32_t          bin_sp;
    uint32_t          call_arg_sp;
    BinFrame          bin_stk[FC_MAX_BIN_FRAMES];
    CallArgSlot       call_args[FC_MAX_CALL_ARGS];
    // VLA stack restoration tracking (scope exit, break/continue, backward goto!)
    int32_t           vla_sp_slots[32];
    uint32_t          vla_scope[32];
    uint32_t          label_vla_cnt[FC_MAX_LABELS];
    // GNU block-scoped `__label__` declarations
    LocalLabelRec     local_labels[FC_MAX_LOCAL_LABELS];
    // Debug local-variable capture (populated ONLY when cf_has_full_debug(compile_flags)!)
    static constexpr uint32_t FC_MAX_DBG_VARS = 256;
    DbgLocalVar       dbg_vars[FC_MAX_DBG_VARS];
    uint32_t          num_dbg_vars;
};

enum LvalFlags : uint8_t {
    LVF_NONE       = 0,
    LVF_REGISTER   = 1u << 0,
    LVF_PARAM      = 1u << 1,
    LVF_MEMBER     = 1u << 2,
    LVF_DEREF      = 1u << 3,
    LVF_NULL_CONST = 1u << 4,
    LVF_CONSTEXPR  = 1u << 5,
    LVF_LONG       = 1u << 6,
    LVF_LLONG      = 1u << 7,
};

// Expression result metadata (12 bytes = 3x 32-bit PTX registers, zero stack-return ABI spills!)
struct ExprVal {
    uint32_t type_id;
    int32_t  vla_stride_slot; // non-zero: stack slot holding 2D VLA row byte-stride!
    uint32_t is_lval    : 1;
    uint32_t bit_off    : 6;
    uint32_t bit_width  : 7;
    uint32_t addr_space : 2;  // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint32_t const_mask : 6;  // bits 0..5: const at pointer depth 0..5
    uint32_t lval_flags : 6;  // LvalFlags
    uint32_t _pad_ev    : 4;

    __host__ __device__ constexpr ExprVal(
        uint32_t tid = 0,
        bool lval = false,
        uint32_t boff = 0,
        uint32_t bwid = 0,
        uint32_t as = 0,
        int32_t vla_s = 0,
        uint32_t cm = 0,
        uint32_t lfl = 0,
        uint32_t /*ltok*/ = UINT32_MAX)
        : type_id(tid),
          vla_stride_slot(vla_s),
          is_lval(lval ? 1u : 0u),
          bit_off(boff & 0x3Fu),
          bit_width(bwid & 0x7Fu),
          addr_space(as & 0x3u),
          const_mask(cm & 0x3Fu),
          lval_flags(lfl & 0x3Fu),
          _pad_ev(0u) {}
};

static_assert(sizeof(ExprVal) == 12, "ExprVal must remain 12 bytes (3 PTX registers)!");

static constexpr uint32_t PAR_MAX_FUNCS           = 1024;
static constexpr uint32_t PAR_MAX_CHUNKS_PER_FUNC = 32;
static constexpr uint32_t PAR_MIN_FUNC_TOKS       = 1000;
static constexpr uint32_t PAR_MIN_REGION_TOKS     = 600;
static constexpr uint32_t PAR_TARGET_CHUNK_TOKS   = 600;
static constexpr uint32_t DEF_STATIC_CAP          = 256;
static constexpr uint32_t SOLO_MAX_ITEMS          = PAR_MAX_FUNCS;
static constexpr uint32_t PAR_SCHED_FB_OFF        = 2u;
static constexpr uint32_t PAR_SCHED_MASK_OFF      = 4u;
static constexpr uint32_t PAR_SCHED_MASK_WORDS    = PAR_MAX_FUNCS >> 5;
static constexpr uint32_t PAR_SCHED_HDR           = 64u;

struct DeferredLocalStaticInit {
    uint32_t tu_id;
    uint32_t doff;
    uint32_t decl_tid;
    uint32_t brace_pos;
    uint32_t rb_pos;
    uint32_t arr_len;
    uint8_t  in_pch;
    uint8_t  ssec;
    uint16_t pad;
};

enum ParSplitMode : uint8_t {
    PAR_NONE    = 0,
    PAR_SWITCH  = 1,
    PAR_IFCHAIN = 2,
    PAR_SEQ     = 3,
};

struct ParChunkResult {
    uint32_t par_fid;
    uint32_t chunk_idx;
    uint32_t tok_start;
    uint32_t tok_end;
    uint32_t ir_off;
    uint32_t ir_len;
    int32_t  frame_used;
    int32_t  escaped_frame_hwm;
    int32_t  default_pos;
    uint32_t num_cases;
    uint32_t num_breaks;
    uint32_t num_exits;
    uint32_t num_conts;
    uint32_t num_rets;
    uint32_t num_labels;
    uint32_t num_gotos;
    uint32_t abort_flag;
    int32_t  err_code;
    uint32_t ended_dead;

    SwitchCaseRec cases[256];
    uint32_t      break_patches[256];
    uint32_t      exit_patches[128];
    uint32_t      cont_patches[128];
    uint32_t      ret_patches[128];
    LabelRec      labels[128];
    GotoPatch     gotos[256];
};

struct ParFuncDesc {
    uint32_t jid;
    uint8_t  mode;
    uint8_t  has_outer_loop;
    uint8_t  has_const_local;
    uint8_t  pad0;
    uint32_t split_lbrace;
    uint32_t split_rbrace;
    uint32_t seq_start_tok;
    uint32_t seq_end_tok;
    uint32_t num_chunks;
    uint32_t chunk_base;
    uint32_t chunk_start[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t chunk_end[PAR_MAX_CHUNKS_PER_FUNC];

    // Filled by Skeleton Pass:
    uint32_t skel_ok;
    uint32_t skel_ir_off;
    uint32_t skel_ir_len;
    uint32_t hole_ir_pos;
    uint32_t suffix_skel_pos;
    uint32_t frame_imm_at;
    uint32_t sw_j_disp;
    int32_t  sw_expr_slot;
    uint32_t sw_expr_tid;
    int32_t  skel_frame_used;
    uint32_t skel_epi_pos;
    uint32_t skel_cont_pos;
    uint32_t skel_brk_pos;
    uint32_t skel_num_labels;
    uint32_t skel_num_gotos;
    uint32_t ret_tid;
    int32_t  sret_rbp_off;
    int32_t  rsa_rbp_off;
    uint32_t va_gp_start;
    uint32_t va_fp_start;
    int32_t  va_overflow_off;
    uint32_t snap_num_locals;
    uint32_t snap_num_ltypedefs;
    uint32_t snap_scope_depth;
    uint32_t snap_num_const_locals;
    int32_t  snap_branch_depth;

    LocalVar          snap_locals[FC_MAX_LOCALS];
    uint8_t           snap_local_const_mask[FC_MAX_LOCALS];
    uint8_t           snap_local_vol_mask[FC_MAX_LOCALS];
    uint8_t           snap_local_flags[FC_MAX_LOCALS];
    int16_t           snap_local_hash[256];
    LocalTypedefEntry snap_ltypedefs[128];
    uint32_t          snap_scope_base[FC_MAX_SCOPES];
    uint32_t          snap_ltypedef_base[FC_MAX_SCOPES];
    uint16_t          snap_const_local_list[64];
    LabelRec          skel_labels[FC_MAX_LABELS];
    GotoPatch         skel_gotos[FC_MAX_GOTOS];
};

struct ParseSlowJob {
    uint32_t kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t tok_len;
    uint32_t ir_len;
    uint8_t  phase;    // 0=bulk/main, 1=skel, 2=chunk, 3=fb, 4=heavy
    uint8_t  rej_code; // d_lean_rej[jid]
    uint16_t pad;
};

struct ParseInlHot {
    uint64_t name_hash;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t calls;
    uint32_t toks;
    uint64_t kclk;
};

static constexpr uint32_t PARSE_REJ_BUCKETS = 24u;
static constexpr uint32_t PARSE_SZ_BUCKETS  = 8u;
static constexpr uint32_t PARSE_SLOW_CAP    = 256u;
static constexpr uint32_t PARSE_INL_HT_CAP  = 256u;

struct ParseTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t tok_len;
    uint32_t ir_len;
    uint32_t slow_cnt;
    uint8_t* d_lean_rej;
    uint64_t sum_kclk_all;
    uint32_t total_jobs_parsed;
    uint32_t total_chunks_parsed;
    uint64_t sum_kclk_phase[6];
    uint32_t cnt_phase[6];
    FuncProf prof;
    FuncProf sum_prof;
    uint32_t sz_cnt[PARSE_SZ_BUCKETS];
    uint64_t sz_toks[PARSE_SZ_BUCKETS];
    uint64_t sz_kclk[PARSE_SZ_BUCKETS];
    uint32_t sz_max_kclk[PARSE_SZ_BUCKETS];
    uint32_t rej_cnt[PARSE_REJ_BUCKETS];
    uint64_t rej_toks[PARSE_REJ_BUCKETS];
    uint64_t rej_kclk[PARSE_REJ_BUCKETS];
    uint32_t rej_max_kclk[PARSE_REJ_BUCKETS];
    ParseSlowJob slow_jobs[PARSE_SLOW_CAP];
    ParseInlHot  inl_ht[PARSE_INL_HT_CAP];
};
