#pragma once
#include "core/c_types.hpp"
#include "core/dbg_ir.hpp"
#include "core/ir_op.hpp"
#include "core/types.hpp"
#include "core/x86_defs.hpp"
#include <cstdint>

struct OptTraceRec {
    uint32_t max_kclk;
    uint32_t tu_id;
    uint32_t sym_id;
    uint32_t ir_len;
    uint32_t s0_kclk;
    uint32_t s1_kclk;
    uint32_t s2_setjmp_kclk;
    uint32_t s2_cand_kclk;
    uint32_t s2_lea_kclk;
    uint32_t s2_rew_kclk;
    uint32_t s3_kclk;
    uint32_t nc;
};

namespace arch_d {

void launch_opt_regalloc(
    uint32_t warp_blocks,
    const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    const TuEnv* d_envs,
    const char* d_src,
    uint32_t num_jobs,
    uint32_t* d_next_job,
    IrOp* d_ir_arena,
    IrFuncMeta* d_meta,
    OptTraceRec* d_opt_tr = nullptr,
    DbgLocalVar* d_dbg_vars = nullptr,
    const DbgFuncMetaGPU* d_dbg_func_meta = nullptr);

void launch_lower_x86(
    uint32_t warp_blocks,
    FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* d_next_job,
    const IrOp* d_ir_arena,
    const IrFuncMeta* d_meta,
    uint32_t* d_ir_to_byte,
    uint8_t* d_code_arena,
    uint32_t* d_code_bump,
    uint32_t code_arena_cap,
    RelocRec* d_reloc_arena,
    uint32_t* d_reloc_bump,
    uint32_t reloc_arena_cap,
    bool record_ir_to_byte = false);

void launch_compact_func_line_samples(
    uint32_t num_jobs,
    const FuncJob* d_jobs,
    const IrFuncMeta* d_meta,
    const uint32_t* d_ir_loc,
    const uint32_t* d_ir_to_byte,
    const uint8_t* d_code_arena,
    DbgFuncMetaGPU* d_dbg_func_meta,
    GpuLineSample* d_line_samples,
    uint32_t* d_line_bump,
    uint32_t line_cap);

} // namespace arch_d
