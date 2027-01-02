#pragma once
#include "core/types.hpp"
#include "backend/decl/decl_types.hpp"
#include <cstdint>

namespace arch_d {

void launch_extract_tu_toks(
    const TuDesc* d_tus, uint32_t num_tus,
    uint32_t* d_keys, uint32_t* d_vals);

void launch_tag_pch_env_offsets(
    TuEnv* d_pch_envs, FuncJob* d_pch_raw_jobs,
    const uint32_t* d_pch_fcnt, uint32_t num_pchs, uint32_t pch_max_jobs);

void launch_clone_pch_envs(
    const TuEnv* d_pch_envs, const FuncJob* d_pch_raw_jobs,
    const uint32_t* d_pch_fcnt, uint32_t pch_max_jobs,
    const int8_t* d_tu_pch_id, TuEnv* d_envs,
    FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu,
    uint32_t* d_tu_func_counts, uint32_t num_tus,
    uint32_t* d_pch_order_scratch = nullptr);

void launch_select_giant_tus(
    const uint32_t* d_sorted_toks, const uint32_t* d_sorted_tus,
    uint32_t num_tus, uint32_t giant_thresh, uint32_t top_n,
    uint32_t* d_giant_tus, int32_t* d_tu_giant_idx, uint32_t* d_n_giant);

void launch_decl_prescan_giant(
    TokenStreamSoA ts, const TuDesc* d_tus,
    const uint32_t* d_giant_tus, uint32_t max_giant,
    const uint32_t* d_n_giant,
    PreDeclItem* d_pre_items, uint32_t* d_pre_cnts,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    uint32_t decl_exp_flags = 0u);

void launch_decl_pass(
    uint32_t workers,
    TokenStreamSoA ts, TuDesc* d_tus, const uint32_t* d_tu_order,
    uint32_t num_tus, uint32_t* d_next_tu, TuEnv* d_envs,
    FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu,
    uint32_t* d_tu_func_counts, DeclScratch* d_decl_scratches,
    DeferredFuncDecl* d_deferred, uint32_t* d_deferred_cnt, uint32_t max_deferred,
    DeferredStructDef* d_def_structs, uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_trace = nullptr,
    DeferredGlobalInit* d_def_inits = nullptr, uint32_t* d_def_init_cnt = nullptr, uint32_t max_def_inits = 0,
    const int32_t* d_tu_giant_idx = nullptr, const PreDeclItem* d_pre_items = nullptr,
    const uint32_t* d_pre_cnts = nullptr,
    uint32_t* d_tu_prof = nullptr,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    uint32_t decl_exp_flags = 0u);

void launch_decl_deferred_structs_fast(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_slow_structs, uint32_t* d_slow_cnt,
    uint32_t* d_pend_out = nullptr, uint32_t* d_pend_cnt = nullptr);

void launch_decl_deferred_structs_slow(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_slow_structs, uint32_t n_slow,
    uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_next_struct, TuEnv* d_envs, DeclScratch* d_decl_scratches);

void launch_decl_deferred_structs(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_next_struct, TuEnv* d_envs, DeclScratch* d_decl_scratches);

void launch_layout_deferred_structs(
    uint32_t blocks,
    DeferredStructDef* d_def_structs,
    const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t pass_tag, uint32_t force_complete,
    uint32_t* d_pend_out = nullptr, uint32_t* d_pend_cnt = nullptr);

void launch_layout_deferred_structs_list(
    uint32_t blocks,
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t pass_tag, uint32_t force_complete,
    uint32_t* d_pend_out, uint32_t* d_pend_cnt);

void launch_layout_deferred_structs_pass0_compact(
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in,
    uint32_t orig_n, const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_pend_out, uint32_t* d_pend_cnt);

void launch_layout_deferred_structs_pass0_fast(
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in,
    uint32_t orig_n, const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_pend_out, uint32_t* d_pend_cnt);

void launch_layout_deferred_structs_list_fast(
    uint32_t blocks,
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t pass_tag, uint32_t force_complete,
    uint32_t* d_pend_out, uint32_t* d_pend_cnt);

void launch_finalize_deferred_var_allocs(
    TokenStreamSoA ts, DeferredGlobalInit* d_inits,
    uint32_t n_inits, TuEnv* d_envs);

void launch_decl_deferred_funcs(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    const uint32_t* d_deferred_cnt, uint32_t max_deferred,
    TuEnv* d_envs, FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu);

void launch_decl_deferred_funcs_lazy(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    const uint32_t* d_live_def_idx, uint32_t n_live_def, uint32_t max_deferred,
    TuEnv* d_envs, FuncJob* d_flat_raw, const uint32_t* d_foff);

void launch_check_func_redecls(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    uint32_t n_def, TuEnv* d_envs);

void launch_check_func_redecls_fast(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    uint32_t n_def, TuEnv* d_envs);

void launch_expand_big_inits(
    TokenStreamSoA ts, DeferredGlobalInit* d_inits,
    uint32_t orig_n, uint32_t* d_init_cnt, uint32_t max_def_inits,
    const TuEnv* d_envs);

void launch_extract_init_lens(
    const DeferredGlobalInit* d_inits, uint32_t n,
    uint32_t* d_keys, uint32_t* d_vals);

void launch_decl_deferred_inits(
    uint32_t blocks,
    TokenStreamSoA ts, const DeferredGlobalInit* d_def_inits,
    const uint32_t* d_init_order, const uint32_t* d_def_init_cnt, uint32_t max_def_inits,
    uint32_t* d_next_init, TuEnv* d_envs,
    DeferredFuncDecl* d_deferred = nullptr, uint32_t* d_init_trace = nullptr);

void launch_clear_sym_hash_ro(TuEnv* d_envs, uint32_t num_tus);

} // namespace arch_d
