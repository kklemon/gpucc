#pragma once
#include "core/types.hpp"
#include "core/c_types.hpp"
#include "core/ir_op.hpp"
#include <cstdint>

struct IcfHtEntry {
    uint64_t key_lo; // 0 = empty (always OR'd with 1ULL for non-PCH, or (bs+1)<<32 for PCH)
    uint64_t key_hi; // bit 63 = 1 for PCH, 0 for non-PCH
    uint32_t canon_jid;
    uint32_t pad;
};
static constexpr uint32_t ICF_HT_CAP = 262144u; // power of 2 (6 MB in VRAM)

namespace arch_d {

void launch_icf_claim(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const TuEnv* d_envs, const TuEnv* d_pch_envs, const int8_t* d_tu_pch_id,
    const FuncJob* d_jobs, uint32_t total_funcs,
    IcfHtEntry* d_ht, uint64_t* d_job_keys,
    uint64_t* d_pch_type_hash = nullptr, uint32_t num_pchs = 0u, uint32_t pch_type_stride = 0u);

void launch_icf_assign(
    FuncJob* d_jobs, const int8_t* d_tu_pch_id, uint32_t total_funcs,
    const IcfHtEntry* d_ht, const uint64_t* d_job_keys,
    uint32_t* d_job_par_id, uint32_t* d_icf_canon,
    uint8_t* d_icf_has_dup, uint32_t* d_icf_stats);

void launch_icf_verify_canons(
    uint32_t warp_blocks,
    const TuEnv* d_envs, const TuEnv* d_pch_envs, const int8_t* d_tu_pch_id,
    const FuncJob* d_jobs, const IrOp* d_ir_arena, const IrFuncMeta* d_meta,
    const uint8_t* d_icf_has_dup, uint8_t* d_icf_ok, uint32_t total_funcs);

void launch_icf_resolve_dups(
    const char* d_src, const TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs,
    const IrOp* d_ir_arena, IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok,
    uint32_t* d_icf_fb, uint32_t* d_icf_fb_cnt, uint32_t total_funcs,
    uint32_t* d_icf_fb_keys = nullptr);

void launch_icf_mark_keep(
    FuncJob* d_jobs, const uint32_t* d_icf_canon, uint32_t total_funcs);

void launch_icf_scatter_code(
    const char* d_src, const TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs, IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok,
    RelocRec* d_reloc_arena, uint32_t* d_reloc_bump, uint32_t reloc_arena_cap,
    uint32_t total_funcs);

void launch_icf_clear_dead_canons(
    FuncJob* d_jobs, IrFuncMeta* d_meta, uint32_t total_funcs);

} // namespace arch_d
