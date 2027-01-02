#pragma once
#include "core/c_types.hpp"
#include "core/dbg_ir.hpp"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace arch_d {

static constexpr uint32_t LEAN_MAX_TOKS_DEFAULT = 2048u;

size_t lean_warp_buf_size();

void launch_parse_lean(
    uint32_t lean_blocks,
    cudaStream_t stream,
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* d_envs,
    FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* d_next_lean,
    uint32_t* d_job_par_id,
    void* d_lean_bufs,
    IrOp* d_ir_arena,
    uint32_t* d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* d_meta,
    uint32_t lpw,
    uint32_t* d_lean_stats,
    uint32_t max_toks = LEAN_MAX_TOKS_DEFAULT,
    uint32_t dual_mode = 0u,
    const uint32_t* d_front_cursor = nullptr,
    uint32_t* d_lean_bail = nullptr,
    uint32_t* d_lean_bail_cnt = nullptr,
    uint32_t* d_ir_loc = nullptr,
    DbgFuncMetaGPU* d_dbg_func_meta = nullptr,
    DbgLocalVar* d_dbg_vars = nullptr,
    uint32_t* d_dbg_var_bump = nullptr,
    uint32_t dbg_var_cap = 0u,
    uint8_t* d_lean_rej = nullptr,
    uint32_t ext_flags = 0u);

} // namespace arch_d
