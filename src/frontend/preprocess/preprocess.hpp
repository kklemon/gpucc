#pragma once
#include "core/types.hpp"
#include "core/diag.hpp"
#include "frontend/preprocess/pp_types.cuh"
#include <cstdint>
#include <string>
#include <vector>

struct PpSourceMapSnapshot {
    uint32_t num_tus = 0;
    uint32_t total_chunks = 0;
    std::vector<uint32_t>     tu_coff;     // [num_tus + 1]
    std::vector<PpChunk>      flat_chunks; // [total_chunks]
    std::vector<uint32_t>     cout_off;    // [total_chunks + 1]
    std::vector<uint32_t>     cout_len;    // [total_chunks]
    std::vector<PpVFileEntry> vfiles;      // [num_vfiles]
    std::vector<char>         vfile_text;  // [vfile_text_used]
};

struct PpDepCapture {
    bool                  record_includes    = false;
    bool                  keep_macros_for_dM = false;
    uint32_t              inc_words_per_tu   = 0;
    std::vector<uint32_t> tu_inc_bits; // [num_tus * inc_words_per_tu]
};

bool pp_fetch_source_map_snapshot(PpSourceMapSnapshot& out);
bool pp_dump_live_macros(uint32_t tu_idx, std::string& out_text);

void pp_invalidate_cache();
void pp_release_cache();

void run_gpu_preprocessor(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool save_as_pchs = false,
    const int8_t* d_tu_pch_id = nullptr,
    const GpuDiagArena* diag = nullptr,
    uint32_t compile_flags = 0,
    PpDepCapture* dep_cap = nullptr);

void run_gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    double& out_ms);

bool pp_try_load_persistent_pass0_and_pchs(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    double& out_ms);

void pp_save_persistent_pass0_and_pchs(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi);

void pp_save_persistent_hdr_caches(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi);
