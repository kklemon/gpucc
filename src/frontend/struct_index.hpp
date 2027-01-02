#pragma once
#include "core/types.hpp"
#include "core/diag.hpp"
#include <cstdint>

void run_gpu_structural_indexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_ms,
    const GpuDiagArena* diag = nullptr);

void run_gpu_structural_indexer_from_braces(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    const uint32_t* d_eof_idx,
    const void* d_keys_in,
    const uint32_t* d_vals_in,
    uint32_t num_braces,
    bool use_u32_keys,
    double& out_ms,
    const GpuDiagArena* diag = nullptr);

void idx_release_cache();
