#pragma once
#include "core/types.hpp"
#include "core/diag.hpp"
#include <cstdint>

struct PpChunkLexInput;

void run_gpu_data_parallel_lexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_dfa_ms, double& out_tok_ms,
    const GpuDiagArena* diag = nullptr,
    uint32_t compile_flags = 0);

// Shared pre-lexed chunk token cache + fused structural indexing (GPUCC_EXPERIMENTS=headers).
// Returns true if handled completely (populating ts + d_tus + d_depth + d_match);
// returns false if any chunk requires safe fallback to reference Lexer + StructIndex.
bool run_gpu_cached_lex_and_idx(
    const PpChunkLexInput& inp,
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_dfa_ms, double& out_tok_ms, double& out_idx_ms,
    const GpuDiagArena* diag = nullptr,
    uint32_t compile_flags = 0);

void lex_release_cache();
