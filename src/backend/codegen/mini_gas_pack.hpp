#pragma once
#include "core/c_types.hpp"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include "host/asm/gas_serialize.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace arch_d {

struct MiniTuCounts {
    uint32_t n_funcs;
    uint32_t n_aliases;
    uint32_t n_ops;
    uint32_t n_str_bytes;
    uint32_t n_asm_bytes;
    uint32_t n_top_asm_bytes;
    uint32_t compile_flags;
    uint32_t has_real_asm;
};

void launch_check_real_asm(
    const TuEnv* d_envs,
    uint32_t num_tus,
    uint32_t* d_flags,
    cudaStream_t stream = 0);

void launch_mini_gas_count(
    const char* d_src,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t num_tus,
    uint32_t* d_asm_cnts,
    MiniTuCounts* d_cnts,
    cudaStream_t stream = 0);

void launch_mini_gas_pack(
    const char* d_src,
    const TuDesc* d_tus,
    const TuEnv* d_envs,
    const FuncJob* d_jobs,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t num_tus,
    const MiniTuCounts* d_cnts,
    const MiniTuCounts* d_offs,
    host_asm::MiniFuncDesc* d_funcs,
    host_asm::MiniAliasDesc* d_aliases,
    IrOp* d_ops,
    char* d_strs,
    char* d_asms,
    cudaStream_t stream = 0);

} // namespace arch_d
