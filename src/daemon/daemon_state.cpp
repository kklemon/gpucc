#include "daemon/daemon_state.hpp"
#include "core/dev_utils.cuh"
#include "host/vfs/thread_pool.hpp"

void DaemonState::invalidate_vram_caches() {
    vfs_snap.invalidate();
    if (cached_pch_valid) {
        gpu_release_multi_pch(cached_pch);
        cached_pch_valid = false;
        cached_pch_sig_lo = 0;
        cached_pch_sig_hi = 0;
    }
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
    // Pre-warm host VFS thread pool
    global_vfs_pool().parallel_for(16, [](size_t){}, 1);
}

void DaemonState::release_big_gpu_pools_if_low_vram(size_t num_tus) {
    if (num_tus < 256 && last_big_tus < 256) return;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return;
    bool same_giant = (num_tus >= 256 && num_tus == last_big_tus);
    bool switching_giant = (num_tus >= 256 && last_big_tus >= 256 && num_tus != last_big_tus && free_b < (12ULL << 30));
    bool critical_low = (!same_giant && num_tus >= 256 && free_b < (4ULL << 30)) ||
                        (!same_giant && free_b < (512ULL << 20));
    if (switching_giant || critical_low) {
        if (ts.d_src) cudaFree(ts.d_src);
        if (ts.d_kind) {
            cudaFree(ts.d_kind); cudaFree(ts.d_off); cudaFree(ts.d_len); cudaFree(ts.d_val);
            cudaFree(ts.d_flags); cudaFree(ts.d_match); cudaFree(ts.d_depth);
            if (ts.d_line) cudaFree(ts.d_line);
        }
        ts = {};
        invalidate_vram_caches();
        gpu_arch_d_release_pool();
        gpu_frontend_release_cache();
    }
    if (num_tus >= 256) last_big_tus = num_tus;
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
