#pragma once
#include <cuda_runtime.h>
#include <linux/futex.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <thread>
#include <vector>

namespace gpucc::klink {

// ============================================================
// Lock-Free Futex + Spin Worker Thread Pool (~5 us dispatch!)
// Zero mutex convoy on wakeup across 32-64 cores.
// ============================================================
class FastThreadPool {
public:
    explicit FastThreadPool(int nthreads = 0) {
        int hw = (int)std::thread::hardware_concurrency();
        if (nthreads <= 0) nthreads = std::min(32, std::max(1, hw));
        nworkers_ = std::max(1, nthreads);
        workers_.reserve((size_t)(nworkers_ - 1));
        for (int t = 1; t < nworkers_; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~FastThreadPool() {
        stop_.store(1, std::memory_order_release);
        gen_.fetch_add(1, std::memory_order_acq_rel);
        syscall(SYS_futex, reinterpret_cast<uint32_t*>(&gen_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
        for (auto& w : workers_) if (w.joinable()) w.join();
    }

    int num_threads() const { return nworkers_; }

    template <typename Fn>
    void parallel_for(size_t count, int max_threads, Fn&& fn) {
        if (count == 0) return;
        int nt = (max_threads > 0) ? std::min(max_threads, nworkers_) : nworkers_;
        nt = std::min<int>(nt, (int)count);
        if (nt <= 1 || count < 16) {
            fn(0, count, 0);
            return;
        }

        if (in_pool_call_.exchange(true, std::memory_order_acquire)) {
            fn(0, count, 0);
            return;
        }

        active_nt_ = nt;
        cur_count_ = count;
        cur_fn_ = [&](size_t b, size_t e, int tid) { fn(b, e, tid); };
        remaining_.store(nt - 1, std::memory_order_release);

        gen_.fetch_add(1, std::memory_order_acq_rel);
        if (sleeping_.load(std::memory_order_acquire) > 0) {
            syscall(SYS_futex, reinterpret_cast<uint32_t*>(&gen_), FUTEX_WAKE_PRIVATE, INT32_MAX, nullptr, nullptr, 0);
        }

        size_t e0 = count / (size_t)nt;
        fn(0, e0, 0);

        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) > 0) {
            if (++spins < 20000) {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            } else {
                std::this_thread::yield();
            }
        }
        cur_fn_ = nullptr;
        in_pool_call_.store(false, std::memory_order_release);
    }

    static FastThreadPool& instance() {
        static FastThreadPool pool;
        return pool;
    }

private:
    void worker_loop(int tid) {
        uint32_t my_gen = 0;
        while (true) {
            uint32_t g = gen_.load(std::memory_order_acquire);
            if (g == my_gen) {
                // Spin ~3 ms between consecutive stages of a single link before sleeping on lock-free futex
                for (int s = 0; s < 150000; ++s) {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                    g = gen_.load(std::memory_order_acquire);
                    if (g != my_gen || stop_.load(std::memory_order_acquire)) break;
                }
            }
            while (g == my_gen && !stop_.load(std::memory_order_acquire)) {
                sleeping_.fetch_add(1, std::memory_order_acq_rel);
                syscall(SYS_futex, reinterpret_cast<uint32_t*>(&gen_), FUTEX_WAIT_PRIVATE, my_gen, nullptr, nullptr, 0);
                sleeping_.fetch_sub(1, std::memory_order_release);
                g = gen_.load(std::memory_order_acquire);
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = g;
            int nt = active_nt_;
            if (tid < nt) {
                size_t cnt = cur_count_;
                size_t b = (cnt * (size_t)tid) / (size_t)nt;
                size_t e = (cnt * (size_t)(tid + 1)) / (size_t)nt;
                cur_fn_(b, e, tid);
                remaining_.fetch_sub(1, std::memory_order_release);
            }
        }
    }

    int nworkers_ = 1;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<int> stop_{0};
    alignas(64) std::atomic<int> remaining_{0};
    std::atomic<bool> in_pool_call_{false};
    int active_nt_ = 1;
    size_t cur_count_ = 0;
    std::function<void(size_t, size_t, int)> cur_fn_;
};

// ============================================================
// Persistent Reusable GPU & Pinned-Host Buffer Pool
// ============================================================
inline void klink_init_mempool() {
    static bool inited = false;
    if (inited) return;
    inited = true;
    cudaMemPool_t mp = nullptr;
    if (cudaDeviceGetDefaultMemPool(&mp, 0) == cudaSuccess && mp) {
        uint64_t thresh = UINT64_MAX;
        cudaMemPoolSetAttribute(mp, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
}

struct PooledDevBuf {
    void* ptr = nullptr;
    size_t cap = 0;

    ~PooledDevBuf() { if (ptr) cudaFree(ptr); }

    template <typename T>
    T* ensure(size_t count, cudaStream_t stream = 0) {
        size_t need = count * sizeof(T);
        if (need == 0) need = 64;
        if (need > cap) {
            klink_init_mempool();
            if (ptr) {
                if (cudaFreeAsync(ptr, stream) != cudaSuccess) cudaFree(ptr);
                ptr = nullptr;
                cap = 0;
            }
            size_t alloc_sz = need + (need >> 3) + 4096;
            cudaError_t err = cudaMallocAsync(&ptr, alloc_sz, stream);
            if (err != cudaSuccess) {
                err = cudaMalloc(&ptr, alloc_sz);
            }
            if (err != cudaSuccess) {
                ptr = nullptr; cap = 0; return nullptr;
            }
            cap = alloc_sz;
        }
        return static_cast<T*>(ptr);
    }
};

struct PooledPinnedBuf {
    void* ptr = nullptr;
    size_t cap = 0;
    unsigned alloc_flags = cudaHostAllocDefault;
    bool is_thp_reg = false;

    void release() {
        if (!ptr) return;
        if (is_thp_reg) {
            cudaHostUnregister(ptr);
            std::free(ptr);
        } else {
            cudaFreeHost(ptr);
        }
        ptr = nullptr;
        cap = 0;
        is_thp_reg = false;
    }

    ~PooledPinnedBuf() { release(); }

    template <typename T>
    T* ensure(size_t count, unsigned flags = cudaHostAllocDefault) {
        size_t need = count * sizeof(T);
        if (need == 0) need = 64;
        if (need > cap || (ptr && !is_thp_reg && alloc_flags != flags)) {
            release();
            size_t alloc_sz = need + (need >> 3) + 4096;
            // For >= 2 MB buffers, 2 MB Transparent Huge Pages + cudaHostRegister is ~6-8x faster
            // on cold start than cudaHostAlloc (20 huge-page pins vs 10,000+ 4KB page pins)
            // while achieving identical full-speed ~21-25 GB/s pinned async DMA!
            if (alloc_sz >= (2ULL << 20)) {
                size_t thp_sz = (alloc_sz + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
                void* p = nullptr;
                if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
                    ::madvise(p, thp_sz, MADV_HUGEPAGE);
                    volatile char* vp = static_cast<volatile char*>(p);
                    for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
                    if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                        ptr = p;
                        cap = thp_sz;
                        alloc_flags = flags;
                        is_thp_reg = true;
                        return static_cast<T*>(ptr);
                    }
                    std::free(p);
                }
            }
            if (cudaHostAlloc(&ptr, alloc_sz, flags) != cudaSuccess) {
                ptr = nullptr; cap = 0; return nullptr;
            }
            cap = alloc_sz;
            alloc_flags = flags;
            is_thp_reg = false;
        }
        return static_cast<T*>(ptr);
    }
};

struct DevArena {
    PooledDevBuf backing;
    size_t used = 0;

    void reset(size_t total_reserve_bytes) {
        backing.ensure<uint8_t>(total_reserve_bytes);
        used = 0;
    }

    template <typename T>
    T* alloc(size_t count) {
        size_t aligned = (used + 255u) & ~size_t(255u);
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        uint8_t* base = static_cast<uint8_t*>(backing.ptr);
        used = aligned + bytes;
        return reinterpret_cast<T*>(base + aligned);
    }
};

struct KernelLinkPool {
    PooledDevBuf d_out_img;
    PooledDevBuf d_comp_out_img; // Dedicated output buffer for compact_skip_section (preserves d_out_img!)
    PooledDevBuf d_stage;
    PooledDevBuf d_small_copy;
    PooledDevBuf d_large_copy;
    PooledDevBuf d_fills;
    PooledDevBuf d_relas;
    PooledDevBuf d_err;

    // GPU bzImage stored-gzip + CRC32 buffers
    PooledDevBuf d_bz_body;
    PooledDevBuf d_bz_crcs;

    PooledPinnedBuf h_stage;
    PooledPinnedBuf h_relas;
    PooledPinnedBuf h_out_img;
    PooledPinnedBuf h_ks_syms;
    PooledPinnedBuf h_ks_blob;
    PooledPinnedBuf h_bz_img;
    PooledPinnedBuf h_bz_crcs;

    DevArena ks_arena;
    DevArena st_arena;

    cudaStream_t stream_vmlinux = nullptr;
    cudaStream_t stream_bzimage = nullptr;
    cudaEvent_t  ev_vmlinux_ready = nullptr;
    cudaEvent_t  ev_vmlinux_d2h   = nullptr;
    cudaEvent_t  ev_bz_crcs       = nullptr;
    static constexpr int kBzD2hChunks = 4;
    cudaEvent_t  ev_bz_chunk[kBzD2hChunks] = {nullptr, nullptr, nullptr, nullptr};
    cudaEvent_t  ev_bz_comp[kBzD2hChunks]  = {nullptr, nullptr, nullptr, nullptr};

    void ensure_streams() {
        if (!stream_vmlinux)   cudaStreamCreateWithFlags(&stream_vmlinux, cudaStreamNonBlocking);
        if (!stream_bzimage)   cudaStreamCreateWithFlags(&stream_bzimage, cudaStreamNonBlocking);
        if (!ev_vmlinux_ready) cudaEventCreateWithFlags(&ev_vmlinux_ready, cudaEventDisableTiming);
        if (!ev_vmlinux_d2h)   cudaEventCreateWithFlags(&ev_vmlinux_d2h,   cudaEventDisableTiming);
        if (!ev_bz_crcs)       cudaEventCreateWithFlags(&ev_bz_crcs,       cudaEventDisableTiming);
        for (int i = 0; i < kBzD2hChunks; ++i) {
            if (!ev_bz_chunk[i]) cudaEventCreateWithFlags(&ev_bz_chunk[i], cudaEventDisableTiming);
            if (!ev_bz_comp[i])  cudaEventCreateWithFlags(&ev_bz_comp[i],  cudaEventDisableTiming);
        }
    }

    ~KernelLinkPool() {
        for (int i = 0; i < kBzD2hChunks; ++i) {
            if (ev_bz_chunk[i]) cudaEventDestroy(ev_bz_chunk[i]);
            if (ev_bz_comp[i])  cudaEventDestroy(ev_bz_comp[i]);
        }
        if (ev_vmlinux_ready) cudaEventDestroy(ev_vmlinux_ready);
        if (ev_vmlinux_d2h)   cudaEventDestroy(ev_vmlinux_d2h);
        if (ev_bz_crcs)       cudaEventDestroy(ev_bz_crcs);
        if (stream_vmlinux)   cudaStreamDestroy(stream_vmlinux);
        if (stream_bzimage)   cudaStreamDestroy(stream_bzimage);
    }

    static KernelLinkPool& instance() {
        static KernelLinkPool pool;
        return pool;
    }
};

} // namespace gpucc::klink
