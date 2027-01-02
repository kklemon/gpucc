#pragma once
#include "core/types.hpp"
#include "core/c_types.hpp"
#include "core/dbg_ir.hpp"
#include "core/ir_op.hpp"
#include "backend/codegen/codegen_types.hpp"
#include <cstdint>

namespace arch_d {

void configure_parse_ir_carveout(int carveout);
int  parse_ir_max_occ_blocks(bool kern_model);

void launch_match_func_parens(
    uint32_t warp_blocks,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const TuEnv* d_envs, const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx, const uint32_t* d_job_par_id,
    uint32_t num_jobs, uint32_t* d_next_job, uint32_t* d_wave_has_asm);

void launch_match_inline_helper_parens(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    uint32_t bfs_alive, uint32_t* d_wave_has_asm);

void launch_par_plan_splits(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_jobs, const uint32_t* d_sorted_job_idx,
    uint32_t cand_n, uint32_t par_min_toks, uint32_t par_min_region,
    ParFuncDesc* d_par_funcs, ParChunkResult* d_par_chunks, uint32_t max_par_chunks,
    uint32_t* d_job_par_id, uint32_t* d_solo_ids, uint32_t* d_solo_toks,
    uint32_t* d_par_toks, uint32_t* d_par_ctrl);

void launch_par_sort_sched(
    uint32_t* d_skel_order, uint32_t* d_solo_ids, const uint32_t* d_solo_toks,
    const uint32_t* d_par_ctrl);

void launch_build_tu_order(
    const FuncJob* d_jobs, const int8_t* d_tu_pch_id, const uint32_t* d_job_par_id,
    uint32_t total_funcs, uint32_t* d_keys_in, uint32_t* d_vals_in);

void launch_parse_to_ir(
    bool kern_model,
    uint32_t grid_n, uint32_t bdim,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    TuEnv* d_envs, FuncJob* d_jobs, const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs, uint32_t* d_next_job, FuncScratch* d_scratches,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap, IrFuncMeta* d_meta,
    uint32_t sm_cnt, uint32_t* d_sm_heavy, uint32_t* d_heavy_armed, uint32_t par_phase,
    ParFuncDesc* d_par_funcs, uint32_t n_par_funcs,
    ParChunkResult* d_par_chunks, uint32_t n_par_chunks,
    uint32_t* d_job_par_id, const uint32_t* d_solo_ids,
    uint32_t n_solo_total, uint32_t n_solo_cap, uint32_t solo_drain_lim,
    const uint32_t* d_fallback_jids, uint32_t n_fallback,
    uint32_t* d_par_sched, DeferredLocalStaticInit* d_def_static,
    uint32_t* d_def_static_cnt, uint32_t lpw = 1u, uint32_t use_cas_claim = 0u,
    ParseTraceRec* d_trace = nullptr,
    uint32_t* d_ir_loc = nullptr,
    DbgFuncMetaGPU* d_dbg_func_meta = nullptr,
    DbgLocalVar* d_dbg_vars = nullptr,
    uint32_t* d_dbg_var_bump = nullptr,
    uint32_t dbg_var_cap = 0u,
    uint32_t exp_flags = 0u);

void launch_par_stitch(
    const char* d_src, const TuEnv* d_envs, FuncJob* d_jobs,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta* d_meta, const ParFuncDesc* d_par_funcs, uint32_t n_par_funcs,
    const ParChunkResult* d_par_chunks, uint32_t* d_fallback_jids,
    uint32_t* d_fallback_cnt,
    uint32_t* d_ir_loc = nullptr);

void launch_par_local_static_init(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    TuEnv* d_envs, const DeferredLocalStaticInit* d_items, uint32_t n_items);

void launch_post_ir_seed(
    const char* d_src, const TuDesc* d_tus, TuEnv* d_envs,
    FuncJob* d_jobs, uint32_t num_tus);

void launch_post_ir_scan(
    uint32_t warp_blocks,
    const char* d_src, TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs,
    const IrOp* d_ir_arena, const IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok, uint32_t total_funcs,
    const uint32_t* d_gate = nullptr);

void launch_post_ir_mark(
    const TuEnv* d_envs, FuncJob* d_jobs, uint32_t total_funcs, uint32_t* d_changed,
    const uint32_t* d_gate = nullptr);

void launch_post_ir_finalize(
    const TuDesc* d_tus, TuEnv* d_envs, FuncJob* d_jobs,
    IrFuncMeta* d_meta, uint32_t num_tus);

} // namespace arch_d
