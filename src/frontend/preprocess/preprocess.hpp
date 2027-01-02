#pragma once
#include "core/types.hpp"
#include "core/diag.hpp"
#include "frontend/preprocess/pp_types.cuh"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

inline bool gpucc_exp_headers_enabled() {
    const char* e = getenv("GPUCC_EXPERIMENTS");
    if (!e || !e[0]) return false;
    if (strcmp(e, "none") == 0) return false;
    const char* p = e;
    bool found = false;
    while (*p) {
        while (*p == ',' || *p == ' ' || *p == '\t') p++;
        const char* s = p;
        while (*p && *p != ',' && *p != ' ' && *p != '\t') p++;
        size_t len = (size_t)(p - s);
        if (len == 4 && memcmp(s, "none", 4) == 0) return false;
        if (len == 7 && memcmp(s, "headers", 7) == 0) found = true;
    }
    return found;
}

struct PpChunkLexInput {
    const char*     vfs_data       = nullptr;
    const char*     hcache_buf     = nullptr;
    uint32_t        hcache_gen     = 0;
    int32_t         hc_hdr_off_bias = 0;
    uint32_t        hc_skip_fid0   = 0;
    uint32_t        num_tus        = 0;
    uint32_t        total_chunks   = 0;
    bool            heavy_hdrs     = false;
    const PpChunk*  d_flat_chunks  = nullptr;
    const uint32_t* d_cout_off     = nullptr;
    const uint32_t* d_cout_len     = nullptr;
    const uint64_t* d_stage_off    = nullptr;
    const uint32_t* d_tu_coff      = nullptr;
    const uint32_t* d_tu_ccnt      = nullptr;
};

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
bool pp_obs_get_last_stage_off(std::vector<uint64_t>& out);
bool pp_get_chunk_lex_input(PpChunkLexInput& out);
void pp_release_transient_after_lex();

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
