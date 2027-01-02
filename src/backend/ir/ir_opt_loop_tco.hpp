#pragma once
#include "core/c_types.hpp"
#include "core/dev_utils.cuh"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include <cstdint>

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
    uint32_t wave_compile_flags = 0u,
    uint32_t* d_ir_loc = nullptr);

} // namespace arch_d
