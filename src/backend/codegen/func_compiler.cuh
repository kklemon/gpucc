#pragma once
#include "core/dev_utils.cuh"
#include "backend/shared/global_init.cuh"
#include "backend/codegen/codegen_types.hpp"

// ============================================================
// Massively Parallel Function-Per-Thread C99 Compiler
// (Template class declaration; member definitions live in fc_*.cuh)
// ============================================================

template <typename AsmT = X64Asm, bool ENABLE_INLINE_ASM = false, bool KERNEL_MODEL = true>
struct FuncCompilerT {
    TokCursor    cur;
    const TokenStreamSoA* wave_ts;
    const TokenStreamSoA* pch_ts;
    TuEnv*       env;
    AsmT         a;
    FuncScratch* sc;
    int16_t*         local_hash_ptr;
    SymCacheEntry*   sym_cache_ptr;
    SymCacheEntry*   tag_cache_ptr;
    FieldCacheEntry* field_cache_ptr;
    uint32_t         sym_cache_mask;
    uint32_t         tag_cache_mask;
    uint32_t         field_cache_mask;
    uint32_t         func_sym_id;
    uint32_t     func_type_id;
    uint32_t     ret_tid;
    int32_t      sret_rbp_off;   // non-zero if returning >16B struct via hidden RDI ptr
    int32_t      rsa_rbp_off;    // non-zero if variadic (176-byte Reg Save Area at [rbp + rsa_rbp_off])
    uint32_t     va_gp_start;
    uint32_t     va_fp_start;
    int32_t      va_overflow_off;

    int32_t      frame_used;     // positive bytes allocated below rbp
    int32_t      max_frame_used; // peak frame_used across scope/call slot reuse
    int32_t      escaped_frame_hwm; // high-water mark of escaped/aggregate slots (never rewind below at -O2+)
    uint32_t     max_frame_align;// max alignment of any stack local (16 default, up to 4096)
    uint32_t     num_locals;
    uint32_t     num_ltypedefs;
    uint32_t     num_ltags;
    uint32_t     scope_depth;
    uint32_t     num_breaks;
    uint32_t     num_conts;
    uint32_t     num_cases;
    uint32_t     switch_depth;
    uint32_t     loop_depth;
    uint32_t     num_labels;
    uint32_t     num_gotos;
    uint32_t     num_rets;
    uint32_t     num_vla_sp;
    uint32_t     num_local_labels;
    uint32_t     next_local_lbl_id;
    uint32_t     static_seq;
    uint32_t     asm_seq;
    uint32_t     inline_depth;
    uint32_t     inline_seq;     // monotonic unique ID per inlined helper call (disambiguates C labels in asm goto!)
    uint32_t     cur_inline_id;  // 0 = top-level function, >0 = active inlined helper instance
    uint32_t     fn_local_base;  // local base of current function / inlined helper (for return cleanups)
    int32_t      branch_depth;
    bool         stmt_terminated;
    bool         has_any_const_local; // O(1) guard for invalidate_mutated_locals!
    bool         has_any_cleanup;     // O(1) guard for has_cleanup_in!
    uint32_t     num_const_locals;    // tracked known_kind==1 locals in sc->const_local_list
    uint64_t     const_local_bloom;   // 64-bit bloom filter of known_kind==1 local name_hashes!
    uint32_t     tu_id;
    uint32_t     const_local_gen;     // bumped when a new known_kind==1 local is added
    uint32_t     last_inval_gen;      // const_local_gen at last scan
    uint32_t     last_inval_end;      // exclusive token end already scanned for last_inval_gen
    uint32_t     const_memo_epoch;    // bumped whenever cur.ts or any known_kind==1 local changes
    uint32_t     cache_epoch;         // epoch for field_cache & sym_cache (zero per-func clears!)
    int32_t      err_code;
    FuncProf*    prof;
    ParseTraceRec* d_trace_ptr;
    ParFuncDesc*             par_desc;
    ParChunkResult*          par_chunk_res;
    DeferredLocalStaticInit* d_def_static;
    uint32_t*                d_def_static_cnt;
    uint32_t                 par_root_scope_depth;
    bool                     par_in_chunk;
    bool                     par_chunk_abort;
    bool                     par_ifchain_top;
    bool                     par_ifchain_has_more;
    uint8_t                  diag_suppress;
    uint32_t                 last_member_tok;
    uint32_t                 discard_call_tok;
    int32_t                  lv_addr_slots[4];
    uint8_t                  lv_addr_depth;
    bool                     func_has_volatile;
    uint32_t                 dbg_decl_loc;
    uint8_t                  exp_flags;


    __device__ __forceinline__ bool is_kernel_model() const;
    __device__ __forceinline__ uint8_t decay_const_mask(uint32_t orig_tid, uint8_t cm) const;
    __device__ __noinline__ void emit_err_at(uint32_t tok_pos, const char* msg);
    __device__ __noinline__ void emit_err_slice_at(uint32_t tok_pos, const char* pre, const char* s, uint32_t len, const char* suf);
    __device__ __noinline__ void emit_err_slice_at_off(uint32_t pp_off, uint32_t tok_len, const char* pre, const char* s, uint32_t len, const char* suf);
    __device__ __noinline__ bool expect_tok(uint8_t want, const char* msg);
    __device__ __noinline__ bool ty_has_const_member(uint32_t tid, int depth = 0) const;
    __device__ __noinline__ void check_readonly_lval(const ExprVal& lv, uint32_t op_tok);
    __device__ __noinline__ void check_scalar_cond(uint32_t tid, uint32_t err_tok);
    __device__ __noinline__ bool check_ptr_arith_pointee(uint32_t ptr_tid, uint32_t op_tok);
    __device__ __noinline__ bool check_assign_compat(uint32_t ltid, uint8_t lcm, const ExprVal& rhs, uint32_t err_tok, bool is_return = false, bool is_param_arg = false);
    __device__ __noinline__ bool check_binop_types(uint8_t op, uint32_t ltid, uint32_t rtid, uint32_t op_tok, uint8_t l_lfl = 0, uint8_t r_lfl = 0);
    __device__ __noinline__ uint8_t find_typedef_const_mask(uint32_t ts, uint32_t te) const;
    __device__ __noinline__ bool check_dup_local(uint32_t name_tok, bool is_extern = false);
    __device__ __noinline__ bool eval_strict_int_const_expr(uint32_t s, uint32_t e, int64_t& out_val);
    __device__ __noinline__ bool try_eval_types_compat_fast(uint32_t s, uint32_t e, int64_t& out_val);
    __device__ __noinline__ bool read_constexpr_scalar_from_bytes(uint32_t tid, const uint8_t* base, uint32_t cap, uint32_t off, int64_t& out_val) const;
    __device__ __noinline__ bool eval_c23_const_expr(uint32_t s, uint32_t e, int64_t& out_val, int depth = 0);
    __device__ __noinline__ uint32_t resolve_typeof_type(TokCursor& c, bool strip_quals, int depth, uint8_t* out_cm = nullptr);
    __device__ __noinline__ uint32_t parse_local_type_name(TokCursor& c, int depth, LocalTypedefTable* lt, uint8_t* out_cm = nullptr);
    __device__ __forceinline__ uint32_t memo_idx(uint32_t s, uint32_t e) const;
    __device__ __forceinline__ void bump_const_memo();
    __device__ __forceinline__ void register_const_local(uint32_t idx);
    __device__ __noinline__ void invalidate_mutated_locals(uint32_t s, uint32_t e);
    __device__ inline int32_t alloc_stack(uint32_t size, uint32_t align);
    __device__ inline int32_t alloc_stack_escaped(uint32_t size, uint32_t align);
    __device__ inline bool    local_addr_taken_ahead(uint32_t start_p, uint64_t nh, uint32_t nl) const;
    __device__ inline uint32_t tag_cur_off(uint32_t off) const;
    __device__ inline void add_local(uint64_t nh, uint32_t no, uint32_t nl, uint32_t tid, int32_t rbp_off, uint8_t kind, int64_t eval = 0, uint8_t known_kind = 0, int32_t known_sym_id = -1);
    __device__ inline bool has_cleanup_in(uint32_t target) const;
    __device__ __noinline__ void emit_cleanups_down_to(uint32_t target);
    __device__ inline void emit_vla_restore_down_to_scope(uint32_t target_scope);
    __device__ inline void push_scope();
    __device__ inline void pop_scope(bool run_cleanups = true, bool reclaim_frame = true);
    __device__ inline void declare_local_label(uint64_t h, uint32_t off, uint32_t len);
    __device__ inline uint32_t resolve_label_scope_id(uint64_t h, const char* nm, uint32_t len) const;
    __device__ inline LocalTypedefTable get_ltabs() const;
    __device__ inline int32_t find_local_tag(uint64_t h, const char* nm, uint32_t len) const;
    __device__ inline void add_local_tag(uint64_t h, uint32_t off, uint32_t len, uint32_t tid, uint8_t kind);
    __device__ inline int32_t find_local(uint64_t h, const char* /*nm*/, uint32_t len) const;
    __device__ __forceinline__ int32_t find_global_sym_cached(uint64_t h, const char* nm, uint32_t nl) const;
    __device__ __forceinline__ int32_t find_global_tag_cached(uint64_t h, const char* nm, uint32_t nl) const;
    __device__ __forceinline__ bool find_field_cached(uint32_t agg_tid, uint64_t h, const char* nm, uint32_t nl,
                                                      FieldRec& out_f, uint32_t& out_ex) const;
    __device__ inline bool is_local_or_global_type_start() const;

    // ---- Strict Compile-Time Integer Constant Checker & Dead-Branch Skippers ----
    struct ConstProfGuard {
        FuncProf* p;
        uint64_t  t0;
        __device__ __forceinline__ ConstProfGuard(FuncProf* pf)
            : p((pf && pf->in_const_depth == 0) ? pf : nullptr), t0(0) {
            if (p) { p->in_const_depth++; t0 = clock64(); }
        }
        __device__ __forceinline__ ~ConstProfGuard() {
            if (p) { p->in_const_depth--; p->clk_const += (clock64() - t0); p->cnt_const++; }
        }
    };

    __device__ __forceinline__ void peel_outer_parens(uint32_t& s, uint32_t& e) const;
    __device__ __noinline__ int try_eval_fast_const(uint32_t s, uint32_t e, int64_t& out_val) const;
    __device__ __noinline__ bool is_range_pure_const(uint32_t s, uint32_t e, int64_t& out_val, int pdep = 0);
    __device__ __forceinline__ bool amp_follows_cast(uint32_t s, uint32_t p) const {
        if (p <= s || cur.kinds[p - 1] != TK_RPAREN) return false;
        LocalTypedefTable lt = get_ltabs();
        return follows_cast(cur, *env, &lt, s, p);
    }
    __device__ __noinline__ bool range_may_have_se(uint32_t a, uint32_t b);
    __device__ __noinline__ bool is_range_const_bool(uint32_t s, uint32_t e, int64_t& out_val, int bdep = 0, bool* out_has_se = nullptr);
    __device__ __noinline__ bool range_has_label(uint32_t s, uint32_t e) const;
    __device__ __noinline__ void skip_dead_stmt(int depth = 0);
    __device__ __noinline__ void skip_dead_expr(uint8_t stop1, uint8_t stop2 = TK_EOF);
    __device__ __noinline__ int32_t find_or_add_extern_func(const char* cname, uint32_t clen, uint32_t ret_t, bool is_var = false);
    __device__ __noinline__ void emit_load_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0);
    __device__ __forceinline__ void emit_load(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0);
    __device__ __noinline__ void emit_store_slow(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0);
    __device__ __forceinline__ void emit_store(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t seg = 0);
    __device__ __forceinline__ uint32_t bitfield_promoted_tid(uint32_t tid, uint8_t bw) const;
    __device__ __noinline__ void emit_load_raw_nbytes(uint8_t dst, uint8_t breg, int32_t disp, uint32_t nbytes, uint8_t seg, uint8_t tmp);
    __device__ __noinline__ void emit_store_raw_nbytes(uint8_t src, uint8_t breg, int32_t disp, uint32_t nbytes, uint8_t seg, uint8_t tmp);
    __device__ __noinline__ void emit_bitfield_extract(uint32_t tid, uint8_t bit_off, uint8_t bit_width);
    __device__ __noinline__ void emit_bitfield_load_mem(uint32_t tid, uint8_t base_reg, int32_t disp, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0);
    __device__ __noinline__ void emit_bitfield_store(uint32_t tid, uint8_t dst_reg, uint8_t bit_off, uint8_t bit_width, uint8_t seg = 0);
    __device__ __forceinline__ void emit_mfence();
    __device__ __forceinline__ void emit_xchg_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg);
    __device__ __forceinline__ void emit_lock_xadd_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg);
    __device__ __forceinline__ void emit_lock_cmpxchg_mr(uint8_t w, uint8_t base, int32_t disp, uint8_t reg);
    __device__ __forceinline__ void emit_lea_tls(uint8_t dst_reg, uint8_t is_ie, uint32_t sym_id, int32_t addend = 0);
    __device__ __noinline__ void emit_atomic_store_val(uint32_t lv_tid, uint8_t base_reg, uint8_t seg = 0);
    __device__ __noinline__ uint32_t emit_atomic_rmw(uint8_t binop, uint32_t lv_tid, uint32_t rhs_tid, bool is_post_inc_dec, int64_t inc_dec_step = 0);
    __device__ __forceinline__ uint32_t char_lit_type(uint16_t fl) const;
    __device__ __noinline__ uint16_t scan_str_concat_kind(uint32_t start_pos) const;
    __device__ __noinline__ uint32_t emit_wide_str_rodata(uint32_t& out_len);
    __device__ __noinline__ uint32_t emit_utf16_str_rodata(uint32_t& out_len);
    __device__ __noinline__ uint32_t emit_utf8_str_rodata(uint32_t& out_len);
    __device__ __noinline__ ExprVal emit_str_lit_expr();
    __device__ __forceinline__ void emit_cast(uint32_t from_tid, uint32_t to_tid);
    __device__ __noinline__ void emit_cast_slow(uint32_t from_tid, uint32_t to_tid);
    __device__ __noinline__ uint32_t emit_branch_cond_slow(uint32_t tid, bool jump_if_zero);
    __device__ __forceinline__ uint32_t emit_branch_cond(uint32_t tid, bool jump_if_zero);
    __device__ __noinline__ void emit_sym_addr(uint8_t dst_reg, uint32_t sid);
    __device__ __noinline__ void emit_float_imm(uint64_t dbl_bits, bool is_f32);
    __device__ __noinline__ bool try_extract_global_sym_expr(
        uint32_t es, uint32_t ee, bool allow_deref, uint32_t& out_sid, int64_t& out_add);
    __device__ __noinline__ bool try_gen_call_inline(int32_t direct_sym, int depth, ExprVal& out_val);
    __device__ __noinline__ ExprVal gen_call(uint32_t fn_tid, int32_t direct_sym, int depth, uint32_t call_tok = UINT32_MAX);
    __device__ __noinline__ ExprVal gen_addr(int depth);
    __device__ __noinline__ ExprVal gen_primary_addr(int depth);
    __device__ __noinline__ ExprVal gen_postfix_addr(ExprVal v, int depth);
    __device__ __noinline__ ExprVal gen_primary(int depth);
    __device__ __noinline__ ExprVal gen_primary_stmt_expr(int depth);
    __device__ __noinline__ bool try_gen_primary_complit(int depth, ExprVal& out);
    __device__ __noinline__ ExprVal gen_primary_builtin(uint8_t k, int depth);
    __device__ __noinline__ int64_t classify_type_gcc(uint32_t tid) const;
    __device__ __noinline__ bool resolve_generic_selection(int depth, uint32_t& out_win_s, uint32_t& out_win_e, uint32_t& out_after);
    __device__ __noinline__ bool try_gen_atomic_builtin(const char* nm, uint32_t nl, int depth, ExprVal& out_val);
    __device__ __noinline__ bool try_gen_named_builtin(uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out_val);
    __device__ __noinline__ uint8_t detect_mem_wrapper_func(int32_t sym_id, uint32_t& out_ret_tid) const;
    __device__ __noinline__ bool try_inline_mem_builtin(uint8_t mem_op, uint32_t ret_tid_override, uint32_t call_tok, int depth, ExprVal& out_val);
    __device__ __noinline__ ExprVal gen_postfix(int depth);
    __device__ __noinline__ ExprVal gen_unary(int depth);
    __device__ __noinline__ uint32_t emit_binary_op(uint8_t op, uint32_t ltid, uint32_t rtid);
    __device__ __forceinline__ int binop_prec_of(uint8_t op) const;
    __device__ __forceinline__ uint32_t int_lit_type(uint64_t val, uint16_t fl) const;
    __device__ __noinline__ bool try_peek_imm_leaf_slow(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const;
    __device__ __forceinline__ bool try_peek_imm_leaf(uint32_t& out_next, int64_t& out_val, uint32_t& out_tid) const;
    __device__ __noinline__ bool try_peek_local_scalar_leaf_slow(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid, int32_t* out_li = nullptr) const;
    __device__ __forceinline__ bool try_peek_local_scalar_leaf(uint32_t& out_next, int32_t& out_slot, uint32_t& out_tid, int32_t* out_li = nullptr) const;
    __device__ __noinline__ bool try_fold_int_const(uint8_t op, uint32_t ltid, int64_t lv, uint32_t rtid, int64_t rv,
                                                    int64_t& out_v, uint32_t& out_tid) const;
    __device__ __forceinline__ bool try_emit_binary_op_imm(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid);
    __device__ __forceinline__ uint32_t emit_binary_op_fast(uint8_t op, uint32_t ltid, uint32_t rtid);
    __device__ __noinline__ bool try_emit_binary_op_imm_ni(uint8_t op, uint32_t ltid, int64_t rval, uint32_t rtid, uint32_t& out_tid);
    __device__ __noinline__ uint32_t emit_binary_op_fast_ni(uint8_t op, uint32_t ltid, uint32_t rtid);
    __device__ __noinline__ bool try_gen_binop_arr_leaf(ExprVal& out_lhs);
    __device__ __noinline__ void skip_logical_rhs(uint8_t stop_op);

    __device__ __noinline__ ExprVal gen_binop(int min_prec, int depth);
    __device__ __noinline__ ExprVal gen_cond_tail(ExprVal c, uint32_t cond_s, uint32_t ir_s, uint32_t rel_s, bool ovf_s, int depth);
    __device__ __forceinline__ ExprVal gen_cond(int depth);
    __device__ __noinline__ ExprVal gen_assign(int depth);
    __device__ __forceinline__ ExprVal gen_expr(int depth);
    __device__ __noinline__ void emit_zero_stack(int32_t rbp_off, uint32_t sz);
    __device__ __noinline__ void gen_local_init(uint32_t tid, int32_t base_rbp_off, bool zero_done, int depth);
    __device__ __noinline__ bool try_count_static_int_array_fast(uint32_t& out_cnt) const;
    __device__ __noinline__ bool try_eval_fast_const_fp(uint32_t s, uint32_t e, double& out_d) const;
    __device__ __noinline__ bool try_emit_static_int_array_fast(uint32_t doff, uint32_t decl_tid);
    __device__ __noinline__ bool eval_constexpr_init_bytes(uint32_t tid, uint8_t* dst, uint32_t max_sz, uint32_t base_off, int depth);
    __device__ __noinline__ void gen_local_decl(int depth);
    __device__ __noinline__ void gen_static_assert();
    __device__ __noinline__ void gen_inline_asm(int depth);
    __device__ __forceinline__ bool if_cond_maybe_const(uint32_t cs, uint32_t ce) const;
    __device__ __noinline__ void gen_stmt_switch(int depth);
    __device__ __forceinline__ void gen_stmt_compound(int depth);
    __device__ __forceinline__ void gen_stmt_labels(int depth);
    __device__ __forceinline__ void gen_stmt_if(int depth);
    __device__ __forceinline__ void gen_stmt_while(int depth);
    __device__ __forceinline__ void gen_stmt_do(int depth);
    __device__ __forceinline__ void gen_stmt_for(int depth);
    __device__ __forceinline__ void gen_stmt_return(int depth);
    __device__ __noinline__ void gen_stmt(int depth);
    __device__ __noinline__ void compile_function();
    __device__ __noinline__ void snapshot_par_state(ParFuncDesc& pd);
    __device__ __noinline__ void compile_par_chunk(const ParFuncDesc& pd, ParChunkResult& res);
};

#include "backend/codegen/fc_scope_const.cuh"
#include "backend/codegen/fc_emit_helpers.cuh"
#include "backend/codegen/fc_builtins.cuh"
#include "backend/codegen/fc_expr_primary.cuh"
#include "backend/codegen/fc_expr_binop.cuh"
#include "backend/codegen/fc_local_decl.cuh"
#include "backend/codegen/fc_inline_asm.cuh"
#include "backend/codegen/fc_stmt.cuh"
