#pragma once
#include "types.hpp"
#include "diag.hpp"
#include <vector>
#include <string>
#include <functional>
#include <memory>

struct VramLinkArena;
struct WaveDebugSnapshot;

struct OutputSink {
    std::vector<std::string> paths;     // full output paths
    std::vector<std::string> rel_names; // basenames for openat() and GNU ar member names
    int dir_fd = -1;                    // >= 0 when writing into --outdir via openat()
    std::string archive_path;           // non-empty when --emit-archive <file.a> is used
};

struct CompiledObjResult {
    std::vector<uint8_t> elf_buf;
    uint8_t* pinned_buf = nullptr;   // optional caller-owned cudaMallocHost buffer
    size_t   pinned_cap = 0;
    uint32_t total_bytes = 0;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint32_t> tu_text_size;
    std::function<void()> start_bg_pin;
    std::function<void(uint8_t*& pinned_buf, size_t& pinned_cap)> ensure_pinned_ready;
    std::function<bool(const OutputSink&, bool /*append_archive*/)> async_finalize_and_write;

    // Zero-D2H In-VRAM Link Mode: finalized host RAM objects for ONLY hybrid Mini-GAS / Full-GAS TUs
    struct HybridRamObj {
        uint32_t             tu_id    = 0;
        uint32_t             orig_idx = 0;
        uint8_t              origin   = 1; // 1=Mini-GAS, 2=Full-GAS
        std::vector<uint8_t> elf_bytes;
    };
    std::function<bool(std::vector<HybridRamObj>&)> async_finalize_hybrid_to_ram;
};

struct GpuPchContext {
    uint32_t num_pchs      = 0;
    uint32_t pch_max_jobs  = 0;
    uint32_t max_pch_syms  = 0;
    TokenStreamSoA pch_ts{};
    void*    d_pch_envs    = nullptr; // TuEnv[num_pchs]
    void*    d_pch_raw_jobs = nullptr; // FuncJob[num_pchs * pch_max_jobs]
    uint32_t* d_pch_fcnt   = nullptr; // uint32_t[num_pchs]
    // Owned backing slabs freed by gpu_release_multi_pch
    void*    d_slab_types  = nullptr;
    void*    d_slab_fields = nullptr;
    void*    d_slab_params = nullptr;
    void*    d_slab_syms   = nullptr;
    void*    d_slab_shash  = nullptr;
    void*    d_slab_thash  = nullptr;
    void*    d_slab_rodata = nullptr;
    void*    d_slab_data   = nullptr;
    void*    d_slab_drelocs = nullptr;
    void*    d_slab_synth  = nullptr;
    void*    d_slab_csecs  = nullptr;
    void*    d_slab_cdata  = nullptr;
    void*    d_slab_asmtxt = nullptr;
    std::vector<char> h_pch_src;      // Host copy of pch_ts.d_src for rare FullGAS fallback
};

void gpu_arch_d_release_pool();
void gpu_arch_d_preload_parse_ir();
void gpu_frontend_release_cache();
void gpu_frontend_invalidate_pp_cache();

// Frontend orchestration
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id = nullptr,
    const GpuDiagArena* diag = nullptr,
    uint32_t compile_flags = 0);

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms,
    uint32_t compile_flags = 0);

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms);

// Multi-PCH + Backend IR Pipeline (Arch D)
void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms);

void gpu_release_multi_pch(GpuPchContext& pch);

struct BackendOpts {
    bool           dump_ir       = false;
    bool           skip_elf      = false;
    bool           verify_ir     = false;
    bool           verify_elf    = false;
    bool           verify_failed = false;
    bool           has_errors    = false;
    GpuDiagArena   diag{};
    // Zero-D2H In-VRAM Compile->Link mode:
    // When non-null, pure-GPU TUs stay in GPU VRAM via D2D into vram_link_arena (0 D2H!),
    // and only hybrid Mini-GAS/Full-GAS TUs are finalized in RAM + uploaded via 1 packed H2D.
    VramLinkArena*                  vram_link_arena   = nullptr;
    const uint32_t*                 wave_orig_indices = nullptr;
    const std::vector<std::string>* input_names       = nullptr;
    const GpuVfs*                   vfs               = nullptr;
    std::shared_ptr<WaveDebugSnapshot> debug_snap; // populated by gpu_run_backend_arch_d when CF_DEBUG_INFO is set
    const int8_t*                   wave_pch_ids      = nullptr;
    uint32_t                        diag_cnt_out      = 0;
    bool                            diag_cnt_valid    = false;
};

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags = 0,
    const GpuPchContext* pch = nullptr,
    const int8_t* d_tu_pch_id = nullptr,
    BackendOpts* bopt = nullptr);
