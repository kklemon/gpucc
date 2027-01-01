#include "daemon/daemon_state.hpp"
#include "core/dev_utils.cuh"
#include "host/vfs/persistent_cache.hpp"
#include "host/vfs/thread_pool.hpp"

void DaemonState::clear_active_pp() {
    active_pp_vfs_data  = nullptr;
    active_pp_pch_count = 0;
    active_pp_pch_flags = 0;
    active_pp_pch_lo    = 0;
    active_pp_pch_hi    = 0;
}

bool DaemonState::active_pp_pch_matches(
    const char* vfs_data, uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi) const
{
    return vfs_data != nullptr &&
           active_pp_vfs_data == vfs_data &&
           active_pp_pch_count == npchs &&
           active_pp_pch_flags == cflags &&
           active_pp_pch_lo == lo &&
           active_pp_pch_hi == hi;
}

void DaemonState::set_active_pp_pch(
    const char* vfs_data, uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi)
{
    active_pp_vfs_data  = vfs_data;
    active_pp_pch_count = npchs;
    active_pp_pch_flags = cflags;
    active_pp_pch_lo    = lo;
    active_pp_pch_hi    = hi;
}

DaemonVfsSnapshot* DaemonState::find_vfs_slot(uint64_t req_key_hash, const std::string& req_key) {
    for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
        auto& s = vfs_snaps[i];
        if (s.valid && s.req_key_hash == req_key_hash && s.req_key == req_key) {
            return &s;
        }
    }
    return nullptr;
}

DaemonVfsSnapshot* DaemonState::pick_vfs_victim() {
    for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
        if (!vfs_snaps[i].valid) return &vfs_snaps[i];
    }
    size_t best = 0;
    for (size_t i = 1; i < VFS_LRU_SLOTS; i++) {
        if (vfs_snaps[i].last_used < vfs_snaps[best].last_used) best = i;
    }
    return &vfs_snaps[best];
}

DaemonPchSlot* DaemonState::find_pch_slot(uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi) {
    for (size_t i = 0; i < PCH_LRU_SLOTS; i++) {
        auto& s = pch_slots[i];
        if (s.valid && s.ctx.num_pchs == npchs && s.compile_flags == cflags &&
            s.sig_lo == lo && s.sig_hi == hi) {
            return &s;
        }
    }
    return nullptr;
}

DaemonPchSlot* DaemonState::pick_pch_victim() {
    for (size_t i = 0; i < PCH_LRU_SLOTS; i++) {
        if (!pch_slots[i].valid) return &pch_slots[i];
    }
    size_t best = 0;
    for (size_t i = 1; i < PCH_LRU_SLOTS; i++) {
        if (pch_slots[i].last_used < pch_slots[best].last_used) best = i;
    }
    pch_slots[best].release();
    return &pch_slots[best];
}

void DaemonState::invalidate_vram_caches() {
    for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
        vfs_snaps[i].invalidate(true);
    }
    for (size_t i = 0; i < PCH_LRU_SLOTS; i++) {
        pch_slots[i].release();
    }
    clear_active_pp();
    link_arena.release_all();
    link_cache.release_all();
}

static size_t resolve_cuda_stack_size() {
    const char* s = getenv("GPUCC_STACK_SIZE");
    if (s && s[0]) {
        unsigned long v = strtoul(s, nullptr, 10);
        if (v >= 4096ul && v <= 131072ul) return (size_t)v;
    }
    return 28672u;
}

void DaemonState::init_once() {
    cudaFree(0);
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, resolve_cuda_stack_size()));
    (void)gpu_dev_info();
    bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
    h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
    CUDA_CHECK(cudaMallocHost(&h_pinned[0], h_pinned_cap));
    CUDA_CHECK(cudaMallocHost(&h_pinned[1], h_pinned_cap));
    // Pre-size default VramLinkArena slab for multi-wave daemon builds (lazy allocated on first link)
    link_arena.default_slab_bytes = high_vram ? (128ULL * 1024 * 1024) : (32ULL * 1024 * 1024);
    // Pre-allocate pinned host upload buffer (64MB) for 24 GB/s VFS H2D
    vfs_cache.ensure_pinned_upload(64ULL * 1024 * 1024);
    // Pre-initialize persistent WC-pinned H2D DMA pool (0ms first-hit persistent cache load!)
    gpucc::cache::warm_wc_h2d_pool();
    // Pre-warm host VFS thread pool
    global_vfs_pool().parallel_for(16, [](size_t){}, 1);
}

void DaemonState::release_big_gpu_pools_if_low_vram(size_t num_tus, uint64_t req_key_hash) {
    // Ultra-fast steady-state path: exact same repeated request needs zero cudaMemGetInfo()!
    if (req_key_hash != 0 && req_key_hash == last_req_key_hash) {
        if (num_tus >= 256) last_big_tus = num_tus;
        return;
    }
    last_req_key_hash = req_key_hash;

    if (num_tus < 256 && last_big_tus < 256) return;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;

    // When returning to a giant target (>= 256 TUs) after compiling other targets, ensure full
    // VRAM headroom for Arch-D IR_ARENA by evicting non-matching LRU slots + stale pools!
    if (num_tus >= 256) {
        uint64_t keep_pch_lo = 0, keep_pch_hi = 0;
        for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
            if (vfs_snaps[i].valid && vfs_snaps[i].req_key_hash == req_key_hash) {
                keep_pch_lo = vfs_snaps[i].pch_sig_lo;
                keep_pch_hi = vfs_snaps[i].pch_sig_hi;
                break;
            }
        }
        if (free_b < (10ULL << 30)) {
            for (size_t i = 0; i < PCH_LRU_SLOTS; i++) {
                if (pch_slots[i].valid &&
                    !(pch_slots[i].sig_lo == keep_pch_lo && pch_slots[i].sig_hi == keep_pch_hi)) {
                    pch_slots[i].release();
                }
            }
            for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
                if (vfs_snaps[i].valid && vfs_snaps[i].req_key_hash != req_key_hash) {
                    if (active_pp_vfs_data == vfs_snaps[i].cached_vfs.d_data) clear_active_pp();
                    vfs_snaps[i].invalidate(true);
                }
            }
            cudaMemGetInfo(&free_b, &total_b);
        }
        bool switching_giant = (last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
        bool critical_low    = (free_b < (6ULL << 30));
        if (switching_giant || critical_low) {
            // Release big transient wave pools while preserving matching VFS & PCH LRU slots if possible!
            if (ts.d_src) cudaFree(ts.d_src);
            if (ts.d_kind) {
                cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
                cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
                if (ts.d_line) cudaFree(ts.d_line);
            }
            ts = {};
            gpu_arch_d_release_pool();
            gpu_frontend_release_cache();
            clear_active_pp();
            cudaMemGetInfo(&free_b, &total_b);
            if (free_b < (4ULL << 30)) {
                invalidate_vram_caches();
            }
        }
        last_big_tus = num_tus;
        return;
    }

    // Small target (< 256 TUs) running after a giant target: preserve giant VFS & PCH LRU slots
    // unless free VRAM is critically low (< 1.5 GiB)!
    if (free_b < (1536ULL << 20)) {
        if (ts.d_src) cudaFree(ts.d_src);
        if (ts.d_kind) {
            cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
            cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
            if (ts.d_line) cudaFree(ts.d_line);
        }
        ts = {};
        gpu_arch_d_release_pool();
        cudaMemGetInfo(&free_b, &total_b);
        if (free_b < (512ULL << 20)) {
            invalidate_vram_caches();
            gpu_frontend_release_cache();
        }
    }
}

TuDesc* DaemonState::ensure_d_tus(size_t n) {
    if (n > d_tus_cap) {
        if (d_tus) CUDA_CHECK(cudaFree(d_tus));
        CUDA_CHECK(cudaMalloc(&d_tus, sizeof(TuDesc) * n));
        d_tus_cap = n;
    }
    return d_tus;
}

int8_t* DaemonState::ensure_d_pch_id(size_t n) {
    if (n > d_pch_id_cap) {
        if (d_tu_pch_id) CUDA_CHECK(cudaFree(d_tu_pch_id));
        CUDA_CHECK(cudaMalloc(&d_tu_pch_id, n));
        d_pch_id_cap = n;
    }
    return d_tu_pch_id;
}

GpuDiagArena DaemonState::ensure_diag_arena() {
    if (!d_diag_recs) {
        CUDA_CHECK(cudaMalloc(&d_diag_recs, sizeof(GpuDiagRec) * GPU_MAX_DIAGS));
        CUDA_CHECK(cudaMemsetAsync(d_diag_recs, 0, sizeof(GpuDiagRec) * GPU_MAX_DIAGS));
    }
    if (!d_diag_cnt) {
        CUDA_CHECK(cudaMalloc(&d_diag_cnt, sizeof(uint32_t)));
    }
    return GpuDiagArena{d_diag_recs, d_diag_cnt, GPU_MAX_DIAGS};
}
