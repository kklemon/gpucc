#include "daemon/daemon_state.hpp"
#include "core/dev_utils.cuh"
#include "driver/experiments_i.hpp"
#include "driver/startup_trace.hpp"
#include "driver/tu_elf_cache.hpp"
#include "host/vfs/persistent_cache.hpp"
#include "host/vfs/thread_pool.hpp"
#include <cstdlib>
#include <sys/mman.h>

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

gpucc::manifest::CompileManifest* DaemonState::find_manifest_slot(
    uint64_t full_req_hash, const std::string& full_req_key)
{
    for (size_t i = 0; i < MANIFEST_LRU_SLOTS; i++) {
        auto& m = compile_manifests[i];
        if (m.valid && m.full_req_hash == full_req_hash && m.full_req_key == full_req_key) {
            return &m;
        }
    }
    return nullptr;
}

gpucc::manifest::CompileManifest* DaemonState::pick_manifest_slot(
    uint64_t full_req_hash, const std::string& full_req_key)
{
    if (auto* hit = find_manifest_slot(full_req_hash, full_req_key)) return hit;
    for (size_t i = 0; i < MANIFEST_LRU_SLOTS; i++) {
        if (!compile_manifests[i].valid) return &compile_manifests[i];
    }
    size_t best = 0;
    for (size_t i = 1; i < MANIFEST_LRU_SLOTS; i++) {
        if (compile_manifests[i].last_used < compile_manifests[best].last_used) best = i;
    }
    return &compile_manifests[best];
}

void DaemonState::invalidate_vram_caches() {
    for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
        vfs_snaps[i].invalidate(true);
        vfs_slot_gen[i] = 0;
    }
    for (size_t i = 0; i < PCH_LRU_SLOTS; i++) {
        pch_slots[i].release();
    }
    clear_active_pp();
    for (size_t i = 0; i < MANIFEST_LRU_SLOTS; i++) {
        compile_manifests[i].invalidate();
    }
    last_manifest_slot = nullptr;
    last_validated_compile.invalidate();
    link_arena.release_all();
    link_cache.release_all();
    image_replay_cache.clear();
    gpucc::tucache::release_tu_elf_cache();
}

void DaemonState::init_once() {
    auto step = [](const char* name, auto&& fn) {
        auto t0 = gpucc::strace::Clock::now();
        fn();
        if (gpucc::strace::enabled()) {
            double dt = std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t0).count();
            gpucc::strace::log(name, dt);
        }
    };
    step("daemon.cudaFree0", []() { cudaFree(0); });
    step("daemon.stack16k", []() { ensure_cuda_stack_size(16384u); });
    bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
    h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
    step("daemon.cudaMallocHost_h_pinned01", [&]() {
        CUDA_CHECK(cudaMallocHost(&h_pinned[0], h_pinned_cap));
        CUDA_CHECK(cudaMallocHost(&h_pinned[1], h_pinned_cap));
    });
    // Pre-size default VramLinkArena slab for multi-wave daemon builds (lazy allocated on first link)
    link_arena.default_slab_bytes = high_vram ? (128ULL * 1024 * 1024) : (32ULL * 1024 * 1024);
    // Pre-allocate pinned host upload buffer (64MB) for 24 GB/s VFS H2D
    step("daemon.vfs_pinned_upload64m", [&]() {
        vfs_cache.ensure_pinned_upload(64ULL * 1024 * 1024);
    });
    // Pre-initialize persistent WC-pinned H2D DMA pool (0ms first-hit persistent cache load!)
    step("daemon.warm_wc_h2d_pool", []() {
        gpucc::cache::warm_wc_h2d_pool();
    });
    // Pre-warm host VFS thread pool
    step("daemon.warm_vfs_pool", []() {
        global_vfs_pool().parallel_for(16, [](size_t){}, 1);
    });
    cuda_ready = true;
}

void DaemonState::start_init_async() {
    if (cuda_ready || bg_init_thr.joinable()) return;
    bg_init_thr = std::thread([this]() {
        auto step = [](const char* name, auto&& fn) {
            auto t0 = gpucc::strace::Clock::now();
            fn();
            if (gpucc::strace::enabled()) {
                double dt = std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t0).count();
                gpucc::strace::log(name, dt);
            }
        };
        step("daemon_async.cudaFree0", []() { cudaFree(0); });
        step("daemon_async.stack57k", [this]() {
            size_t want = 57344u;
            if (const char* s = getenv("GPUCC_STACK_SIZE"); s && s[0]) {
                unsigned long v = strtoul(s, nullptr, 10);
                if (v >= 4096ul && v <= 131072ul) want = (size_t)v;
            }
            size_t mf0 = 0, mf1 = 0, mt = 0;
            cudaMemGetInfo(&mf0, &mt);
            cudaError_t err = cudaDeviceSetLimit(cudaLimitStackSize, want);
            if (err != cudaSuccess) {
                cudaGetLastError(); // clear sticky error; retry after brief yield if prior daemon is tearing down
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                cudaMemGetInfo(&mf0, &mt);
                err = cudaDeviceSetLimit(cudaLimitStackSize, want);
                if (err != cudaSuccess) {
                    cudaGetLastError();
                    ensure_cuda_stack_size(16384u);
                }
            }
            if (err == cudaSuccess && cudaMemGetInfo(&mf1, &mt) == cudaSuccess && mf0 > mf1) {
                stack_prepaid_vram = mf0 - mf1;
            }
        });
        bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
        link_arena.default_slab_bytes = high_vram ? (128ULL * 1024 * 1024) : (32ULL * 1024 * 1024);
        step("daemon_async.warm_wc_h2d_pool", []() {
            gpucc::cache::warm_wc_h2d_pool();
        });
    });
}

void DaemonState::ensure_cuda_ready() {
    if (cuda_ready) return;
    if (bg_init_thr.joinable()) {
        auto tj0 = gpucc::strace::Clock::now();
        bg_init_thr.join();
        cudaSetDevice(0);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("daemon_async.join_wait",
                std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - tj0).count());
        }
        cuda_ready = true;
    } else {
        init_once();
    }
}

void DaemonState::ensure_h_pinned() {
    if (h_pinned[0] && h_pinned[1]) return;
    ensure_cuda_ready();
    auto t0 = gpucc::strace::Clock::now();
    bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
    h_pinned_cap = high_vram ? (160ULL * 1024 * 1024) : (64ULL * 1024 * 1024);
    bool thp_ok = true;
    for (int s = 0; s < 2; s++) {
        void* p = nullptr;
        size_t thp_sz = (h_pinned_cap + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
            ::madvise(p, thp_sz, MADV_HUGEPAGE);
            volatile char* vp = static_cast<volatile char*>(p);
            for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
            if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                h_pinned[s] = static_cast<uint8_t*>(p);
                h_pinned_cap = thp_sz;
                continue;
            }
            std::free(p);
        }
        thp_ok = false;
        CUDA_CHECK(cudaMallocHost(&h_pinned[s], h_pinned_cap));
    }
    h_pinned_thp = thp_ok;
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("daemon.lazy_h_pinned01",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t0).count(),
            "thp=%d mb=%zu", thp_ok ? 1 : 0, (h_pinned_cap * 2) >> 20);
    }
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
                    gpu_frontend_invalidate_pp_cache();
                    vfs_snaps[i].invalidate(true);
                }
            }
            cudaMemGetInfo(&free_b, &total_b);
        }
        bool switching_giant = (last_big_tus >= 256 && num_tus != last_big_tus && free_b < (16ULL << 30));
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

    // Small target (< 256 TUs) running after a giant target or many accumulated VFS slots:
    // preserve giant VFS & PCH LRU slots unless free VRAM is tight!
    if (free_b < (3ULL << 30)) {
        // Evict oldest non-matching VFS slots first when wider 24-slot LRU accumulates large trees
        for (size_t i = 0; i < VFS_LRU_SLOTS; i++) {
            if (vfs_snaps[i].valid && vfs_snaps[i].req_key_hash != req_key_hash &&
                vfs_snaps[i].slab.cap >= (16ULL << 20)) {
                if (active_pp_vfs_data == vfs_snaps[i].cached_vfs.d_data) clear_active_pp();
                gpu_frontend_invalidate_pp_cache();
                vfs_snaps[i].invalidate(true);
            }
        }
        cudaMemGetInfo(&free_b, &total_b);
    }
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
