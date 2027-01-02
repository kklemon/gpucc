#pragma once
#include "core/types.hpp"
#include "core/c_types.hpp"
#include <cstdint>

struct PchClsMemo {
    uint32_t key_bs;   // fj.body_start + 1u (0 = empty)
    uint32_t key_be;   // fj.body_end
    uint32_t res_kind; // 0 = non-const, 2 = is_inline_asm == 2
    uint32_t val_lo;
    uint32_t val_hi;
    uint32_t pad;
};
static constexpr uint32_t PCH_CLS_MEMO_CAP = 16384u;

namespace arch_d {

void launch_compact_and_seed_d(
    const FuncJob* d_raw_jobs, const uint32_t* d_tu_counts, const uint32_t* d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu, uint32_t max_syms_tu,
    TuDesc* d_tus, const TuEnv* d_envs, FuncJob* d_flat_jobs,
    uint32_t* d_sym_to_job, uint32_t* d_job_alive,
    uint32_t* d_bfs_queue, uint32_t* d_q_tail);

void launch_reach_expand_block(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, TuEnv* d_envs,
    const uint32_t* d_sym_to_job, uint32_t max_syms_tu,
    const uint32_t* d_front_curr, uint32_t front_cnt,
    uint32_t* d_job_alive, uint32_t* d_bfs_queue, uint32_t* d_q_tail,
    uint32_t* d_def_claimed, uint32_t* d_live_def_idx,
    uint32_t* d_live_def_cnt, uint32_t max_deferred);

bool launch_reach_expand_coop(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, TuEnv* d_envs,
    const uint32_t* d_sym_to_job, uint32_t max_syms_tu,
    uint32_t raw_total, uint32_t init_q_head, uint32_t max_iters,
    uint32_t* d_job_alive, uint32_t* d_bfs_queue, uint32_t* d_q_tail,
    uint32_t* d_def_claimed, uint32_t* d_live_def_idx,
    uint32_t* d_live_def_cnt, uint32_t max_deferred,
    uint32_t* d_bfs_ring, uint32_t* d_iters_out = nullptr);

void launch_classify_trivial(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs);

void launch_classify_filter(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs,
    uint32_t* d_const_cands, uint32_t* d_cand_slots, uint32_t* d_cand_cnt,
    PchClsMemo* d_pch_memo, uint32_t* d_pch_dups, uint32_t* d_pch_dup_slots,
    uint32_t* d_dup_cnt, uint32_t pass1_only_calls_inline2);

void launch_match_cand_parens(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_const_cands, uint32_t n_cands);

void launch_classify_const_eval(
    uint32_t workers,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_const_cands,
    const uint32_t* d_cand_slots, uint32_t n_cands,
    uint32_t* d_next_cand, TuEnv* d_envs, PchClsMemo* d_pch_memo,
    uint32_t* d_found_cnt, uint32_t* d_slow_trace = nullptr);

void launch_classify_scatter_pch(
    const FuncJob* d_flat_raw, const uint32_t* d_pch_dups,
    const uint32_t* d_pch_dup_slots, uint32_t n_dups,
    const PchClsMemo* d_pch_memo, TuEnv* d_envs);

void launch_classify_inline4(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs);

void launch_reach_prune_and_count(
    const FuncJob* d_flat_raw, const uint32_t* d_raw_tu_off, const uint32_t* d_raw_tu_cnt,
    uint32_t num_tus, TuEnv* d_envs, uint32_t* d_job_alive, uint32_t* d_live_tu_cnt);

void launch_reach_compact_live(
    const FuncJob* d_flat_raw, const uint32_t* d_raw_tu_off, const uint32_t* d_raw_tu_cnt,
    const uint32_t* d_live_tu_off, const uint32_t* d_live_tu_cnt,
    uint32_t num_tus, const uint32_t* d_job_alive, TuDesc* d_tus,
    FuncJob* d_live_jobs, uint32_t* d_sort_keys, uint32_t* d_sort_vals);

} // namespace arch_d
