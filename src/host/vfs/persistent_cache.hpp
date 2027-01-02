#pragma once
#include "core/compiler_api.hpp"
#include "host/vfs/vfs_builder.hpp"
#include "host/vfs/vfs_cache.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace gpucc {
namespace cache {

// ============================================================================
// Self-contained FIPS 180-4 SHA-256 (ported from gpuvm apex_jit_cache.hpp)
// ============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen;
    uint8_t  buf[64];
    size_t   buflen;

    void init();
    void transform(const uint8_t block[64]);
    void update(const void* data, size_t len);
    void update_u32(uint32_t v);
    void update_u64(uint64_t v);
    std::array<uint8_t, 32> final();
};

std::string to_hex(const std::array<uint8_t, 32>& h);

// Environment switches:
//   GPUCC_NO_CACHE=1   : disable persistent cache reads & writes
//   GPUCC_COLD_CACHE=1 : bypass persistent cache reads (still populates L1)
//   GPUCC_CACHE_DIR    : override L1 dir (default /dev/shm/gpucc_cache); disables L2
bool is_cache_enabled();
bool is_cold_cache();
std::string get_l1_cache_dir();
std::string get_l2_cache_dir();
bool ensure_dir_exists(const std::string& path);

// ============================================================================
// Parallel Write-Combined Pinned GDDR6X DMA Engine (ported from gpuvm cow_block.hpp)
// ============================================================================
struct VramExtent {
    uint64_t file_off = 0;
    uint8_t* d_dst    = nullptr;
    size_t   len      = 0;
};

// Pre-initialize persistent WC-pinned H2D pool (safe to call inside cold cuda_init_thr or daemon init_once)
void warm_wc_h2d_pool();

// Parallel multi-stream pread() -> WC-pinned double buffer -> cudaMemcpyAsync(H2D)
bool pread_to_vram_parallel(int fd, const std::vector<VramExtent>& extents, uint64_t file_total_size);

// Parallel multi-stream host-memory -> WC-pinned double buffer -> cudaMemcpyAsync(H2D)
bool mem_to_vram_parallel(const void* src, uint8_t* d_dst, size_t bytes);

// Parallel multi-stream cudaMemcpyAsync(D2H) -> cached pinned double buffer -> pwrite()
bool vram_to_file_parallel(int fd, const std::vector<VramExtent>& extents);

// ============================================================================
// Two-Tier Persistent Validated VFS Snapshot Cache (L1 /dev/shm + L2 /var/tmp)
// ============================================================================
struct PersistentVfsHandle {
    int      fd = -1;
    bool     from_l2 = false;
    std::string hex_key;
    std::string l2_path;

    // Decoded header & metadata (populated in Phase A before GPU upload)
    uint32_t data_size = 0;
    uint32_t paths_size = 0;
    uint32_t num_files = 0;
    uint32_t hash_cap = 0;
    uint32_t num_inc_dirs = 0;
    uint32_t predefs_len = 0;
    uint32_t num_force_inc = 0;
    int32_t  force_inc_fids[8] = {};
    uint64_t off_paths = 0, off_files = 0, off_hash = 0, off_inc_off = 0, off_inc_len = 0, off_predefs = 0;
    uint64_t upload_total_bytes = 0;
    uint64_t slab_file_off = 0;
    uint64_t total_file_size = 0;
    uint64_t pch_sig_lo = 0;
    uint64_t pch_sig_hi = 0;

    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    std::vector<uint32_t>       dir_file_order;
    std::vector<VfsValWorkUnit> val_units;
    std::vector<int32_t>        all_tu_fids;
    std::vector<uint64_t>       tu_tail_weights;
    std::vector<TuDepInfo>      tu_deps;
    MultiPchPlan                pch_plan;
    std::vector<PchClosureSig>  pch_closure_sigs;

    ~PersistentVfsHandle();
    PersistentVfsHandle() = default;
    PersistentVfsHandle(const PersistentVfsHandle&) = delete;
    PersistentVfsHandle& operator=(const PersistentVfsHandle&) = delete;
    void close_fd();
};

// Phase A: Look up & disk-validate cached VFS snapshot (pure CPU, safe before CUDA init!)
bool try_open_and_validate_persistent_vfs(
    const std::string& req_key,
    PersistentVfsHandle& out_handle);

// Phase B: Upload validated VFS slab straight from file to GPU VRAM via WC-pinned DMA
bool upload_persistent_vfs(
    PersistentVfsHandle& handle,
    GpuVfs& out_vfs,
    PersistentVfsSlab* slab);

// Persist newly built VFS snapshot + pre-packed upload slab atomically to L1 (+ L2)
void save_persistent_vfs(
    const std::string& req_key,
    const HostVfsBuilder& vfs_b,
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>&  tracked_dirs,
    const std::vector<int32_t>&        all_tu_fids,
    const std::vector<uint64_t>&       tu_tail_weights,
    const MultiPchPlan&                pch_plan,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    const std::vector<PchClosureSig>* pch_closure_sigs = nullptr,
    const std::vector<TuDepInfo>* tu_deps = nullptr);

// ============================================================================
// Two-Tier Persistent Multi-PCH Cache (L1 /dev/shm + L2 /var/tmp)
// ============================================================================
struct PersistentPchLoadJob {
    int         fd = -1;
    bool        from_l2 = false;
    std::string hex_key;
    std::string l2_path;
    uint64_t    total_file_size = 0;
    std::vector<VramExtent> extents;
    cudaEvent_t memset_done_ev = nullptr;

    ~PersistentPchLoadJob();
    PersistentPchLoadJob() = default;
    PersistentPchLoadJob(const PersistentPchLoadJob&) = delete;
    PersistentPchLoadJob& operator=(const PersistentPchLoadJob&) = delete;
    void cleanup();
};

// Step 1 (main thread): Lookup header, allocate out_pch VRAM, zero slab, rebase TuEnvs
bool prepare_persistent_pch_load(
    uint32_t compile_flags,
    uint32_t num_pchs,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    GpuPchContext& out_pch,
    PersistentPchLoadJob& out_job);

// Step 2 (can run in background std::thread overlapped with gpu_pp_refresh_pch_states!):
bool execute_persistent_pch_dma(PersistentPchLoadJob& job);

// Save newly built GpuPchContext (sparse-compacted d_slab + pch_ts) atomically to L1 (+ L2)
void save_persistent_pch(
    uint32_t compile_flags,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    const GpuPchContext& pch);

// Shared two-tier cache helpers (used by Pass-0 + PCH PpTuState persistent cache)
std::string make_pp0_hex_key(
    uint32_t compile_flags,
    uint32_t num_pchs,
    uint32_t num_files,
    uint32_t data_size,
    uint32_t predefs_len,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi);

int open_two_tier_read(const std::string& fname, bool& out_from_l2, std::string& out_l2_path);
void promote_l2_to_l1(const std::string& l2_path, const std::string& fname);
bool write_two_tier_vram_file(
    const std::string& fname,
    const void* header_bytes,
    size_t header_len,
    const std::vector<VramExtent>& extents,
    uint64_t total_file_size);
bool pread_exact(int fd, void* dst, size_t len, uint64_t off);

} // namespace cache
} // namespace gpucc
