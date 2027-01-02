#pragma once
#include "core/c_types.hpp"
#include "core/dev_utils.cuh"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include <cstdint>

namespace arch_d {

void launch_ir_opt_cmov_select(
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
    uint32_t* d_ir_loc = nullptr);

void launch_ir_opt_post_ra_finish(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    uint32_t num_jobs,
    IrOp* d_ir_arena,
    IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon = nullptr,
    uint32_t* d_ir_loc = nullptr);

} // namespace arch_d
