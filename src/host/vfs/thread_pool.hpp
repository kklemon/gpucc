#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

struct MultiPchPlan {
    std::vector<int32_t> anchor_fids;
    std::vector<std::vector<int32_t>> anchor_groups;
    std::vector<int32_t> synth_fids;
    std::vector<int8_t>  tu_pch_id;
};

// Lightweight Reusable Host Thread Pool (zero per-level spawn overhead)
struct VfsThreadPool {
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(size_t, size_t)> cur_range_fn;
    std::atomic<size_t> next_idx{0};
    size_t total_items = 0;
    size_t chunk_size = 1;
    size_t gen = 0;
    size_t active_workers = 0;
    bool stop = false;

    static unsigned default_threads() {
        unsigned n = std::thread::hardware_concurrency();
        if (n > 16) n = 16;
        if (n < 2) n = 2;
        return n;
    }

    explicit VfsThreadPool(unsigned nthr = default_threads()) {
        workers.reserve(nthr);
        for (unsigned t = 0; t < nthr; t++) {
            workers.emplace_back([this]() {
                size_t my_gen = 0;
                while (true) {
                    std::function<void(size_t, size_t)> fn;
                    size_t n = 0;
                    size_t ch = 1;
                    {
                        std::unique_lock<std::mutex> lk(mtx);
                        cv_work.wait(lk, [&]() { return stop || gen != my_gen; });
                        if (stop) return;
                        my_gen = gen;
                        fn = cur_range_fn;
                        n = total_items;
                        ch = chunk_size;
                    }
                    while (true) {
                        size_t lo = next_idx.fetch_add(ch, std::memory_order_relaxed);
                        if (lo >= n) break;
                        size_t hi = lo + ch;
                        if (hi > n) hi = n;
                        fn(lo, hi);
                    }
                    {
                        std::lock_guard<std::mutex> lk(mtx);
                        if (--active_workers == 0) cv_done.notify_one();
                    }
                }
            });
        }
    }

    ~VfsThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    template <typename Fn>
    void parallel_for_chunks(size_t n, size_t ch, Fn&& fn, size_t min_par = 8) {
        if (n == 0) return;
        if (ch == 0) ch = 1;
        if (n < min_par || workers.size() <= 1) {
            fn(0, n);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            cur_range_fn = fn;
            total_items = n;
            chunk_size = ch;
            next_idx.store(0, std::memory_order_relaxed);
            active_workers = workers.size();
            gen++;
        }
        cv_work.notify_all();
        std::unique_lock<std::mutex> lk(mtx);
        cv_done.wait(lk, [&]() { return active_workers == 0; });
        cur_range_fn = nullptr;
    }

    template <typename Fn>
    void parallel_for(size_t n, Fn&& fn, size_t min_par = 8) {
        if (n == 0) return;
        if (n < min_par || workers.size() <= 1) {
            for (size_t i = 0; i < n; i++) fn(i);
            return;
        }
        size_t ch = n / (workers.size() * 8u);
        if (ch < 1) ch = 1;
        if (ch > 64) ch = 64;
        parallel_for_chunks(n, ch, [&](size_t lo, size_t hi) {
            for (size_t i = lo; i < hi; i++) fn(i);
        }, min_par);
    }
};

inline VfsThreadPool& global_vfs_pool() {
    static VfsThreadPool* pool = new VfsThreadPool();
    return *pool;
}

// Uninitialized-Alloc Raw Byte Buffer (avoids zero-fill before read/memcpy)
struct RawByteVec {
    std::unique_ptr<char[]> ptr;
    size_t sz = 0;
    size_t cap = 0;

    void alloc_uninit(size_t n) {
        if (n > cap) {
            size_t nc = (n + 63u) & ~size_t(63u);
            ptr.reset(new char[nc]);
            cap = nc;
        }
        sz = n;
    }
    char* data() { return ptr.get(); }
    const char* data() const { return ptr.get(); }
    size_t size() const { return sz; }
    bool empty() const { return sz == 0; }
};

struct VfsIncReq {
    bool is_quoted;
    bool is_next;
    bool pre_def;
    std::string rel;
};
