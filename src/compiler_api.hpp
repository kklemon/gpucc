#pragma once
#include "common.cuh"
#include <vector>
#include <string>
#include <functional>
#include <fcntl.h>
#include <unistd.h>
#include "gnu_ar.hpp"

// Modular compilation unit API so each GPU architecture builds independently in ~15s!

struct OutputSink {
    std::vector<std::string> paths;     // full output paths
    std::vector<std::string> rel_names; // basenames for openat() and GNU ar member names
    int dir_fd = -1;                    // >= 0 when writing into --outdir via openat()
    std::string archive_path;           // non-empty when --emit-archive <file.a> is used
};

struct CompiledObjResult {
    std::vector<uint8_t> elf_buf;
    uint8_t* pinned_buf = nullptr;   // optional caller-owned cudaMallocHost buffer!
    size_t   pinned_cap = 0;
    uint32_t total_bytes = 0;
    std::vector<uint32_t> tu_off;
    std::vector<uint32_t> tu_size;
    std::vector<uint32_t> tu_text_size;
    // Optional callbacks: start_bg_pin invoked AFTER ArchDPool cudaMallocs (zero driver-lock contention!),
    // ensure_pinned_ready invoked right before D2H to join & populate pinned_buf/pinned_cap!
    std::function<void()> start_bg_pin;
    std::function<void(uint8_t*& pinned_buf, size_t& pinned_cap)> ensure_pinned_ready;
    // Optional wave-overlapped async finalizer (runs hybrid in-process + Mini-GAS + ELF64 merge + disk/archive write!)
    std::function<bool(const OutputSink&, bool /*append_archive*/)> async_finalize_and_write;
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
void gpu_frontend_release_cache();
void gpu_frontend_invalidate_pp_cache();

// frontend.cu
void gpu_run_frontend(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    CompileProfile& prof,
    const int8_t* d_tu_pch_id = nullptr);

void gpu_run_frontend_pchs(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    TokenStreamSoA& pch_ts,
    double& out_ms);

void gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    double& out_ms);

// arch_c.cu (Data-Parallel Frontend + Length-Sorted Function-Parallel Direct x86-64 Codegen)
void gpu_run_backend_arch_c(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_ab.cu (Arch A: 1-TU-per-thread naive SIMT; Arch B: 1-TU-per-warp cooperative)
void gpu_run_backend_arch_a(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

void gpu_run_backend_arch_b(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out);

// arch_d.cu (Decoupled Multi-Kernel GPU IR Pipeline: Parse->3AC IR, GPU Opt+RegAlloc, Parallel x86 Lowering, Parallel ELF)
void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms);

void gpu_release_multi_pch(GpuPchContext& pch);

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags = 0,
    const GpuPchContext* pch = nullptr,
    const int8_t* d_tu_pch_id = nullptr);
