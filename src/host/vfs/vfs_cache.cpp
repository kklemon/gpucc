#include "host/vfs/vfs_cache.hpp"
#include "core/dev_utils.cuh"
#include <atomic>
#include <cstring>

static inline bool has_path_prefix(const std::string& p, const char* pfx, size_t plen) {
    if (p.size() < plen || memcmp(p.data(), pfx, plen) != 0) return false;
    return p.size() == plen || p[plen] == '/';
}

bool is_immutable_sys_path(const std::string& p, const std::string& builtin_inc_dir) {
    if (p.empty() || p[0] != '/') return false;
    if (has_path_prefix(p, "/usr/include", 12)) return true;
    if (has_path_prefix(p, "/usr/lib/gcc", 12)) return true;
    if (!builtin_inc_dir.empty() &&
        has_path_prefix(p, builtin_inc_dir.data(), builtin_inc_dir.size())) {
        return true;
    }
    return false;
}

DaemonVfsCache::~DaemonVfsCache() {
    if (pinned_upload_ptr) {
        cudaFreeHost(pinned_upload_ptr);
        pinned_upload_ptr = nullptr;
    }
}

char* DaemonVfsCache::ensure_pinned_upload(size_t bytes) {
    if (bytes > pinned_upload_cap) {
        if (pinned_upload_ptr) cudaFreeHost(pinned_upload_ptr);
        size_t nc = (bytes < 64ULL * 1024 * 1024)
                        ? (64ULL * 1024 * 1024)
                        : ((bytes + (bytes >> 2) + 4095u) & ~size_t(4095u));
        if (cudaMallocHost(&pinned_upload_ptr, nc) != cudaSuccess) {
            pinned_upload_ptr = nullptr;
            pinned_upload_cap = 0;
            return nullptr;
        }
        pinned_upload_cap = nc;
    }
    return pinned_upload_ptr;
}

size_t DaemonVfsCache::shard_of(const std::string& s) {
    return (size_t)(fnv1a_hash(s.data(), (uint32_t)s.size()) & (NUM_SHARDS - 1));
}

std::shared_ptr<DaemonCachedFile> DaemonVfsCache::find_file(const std::string& np) {
    auto& sh = fshards[shard_of(np)];
    std::lock_guard<std::mutex> lk(sh.mtx);
    auto it = sh.map.find(np);
    return (it != sh.map.end()) ? it->second : nullptr;
}

void DaemonVfsCache::put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf) {
    auto& sh = fshards[shard_of(np)];
    std::lock_guard<std::mutex> lk(sh.mtx);
    sh.map[np] = std::move(cf);
}

bool DaemonVfsCache::find_missing(const std::string& np, DaemonMissingEntry& out) {
    auto& sh = mshards[shard_of(np)];
    std::lock_guard<std::mutex> lk(sh.mtx);
    auto it = sh.map.find(np);
    if (it == sh.map.end()) return false;
    out = it->second;
    return true;
}

void DaemonVfsCache::put_missing(const std::string& np, const DaemonMissingEntry& e) {
    auto& sh = mshards[shard_of(np)];
    std::lock_guard<std::mutex> lk(sh.mtx);
    sh.map[np] = e;
}

void DaemonVfsCache::erase_missing(const std::string& np) {
    auto& sh = mshards[shard_of(np)];
    std::lock_guard<std::mutex> lk(sh.mtx);
    sh.map.erase(np);
}

char* PersistentVfsSlab::ensure(size_t bytes) {
    size_t need = bytes + 1024;
    if (need > cap) {
        if (d_base) CUDA_CHECK(cudaFree(d_base));
        size_t alloc_sz = (need < 64ULL * 1024 * 1024) ? (64ULL * 1024 * 1024) : (need + (need >> 2));
        CUDA_CHECK(cudaMalloc(&d_base, alloc_sz));
        cap = alloc_sz;
    }
    gen++;
    return d_base + ((size_t)(gen & 15u) * 64u);
}

void PersistentVfsSlab::release() {
    if (d_base) {
        cudaFree(d_base);
        d_base = nullptr;
        cap = 0;
    }
}

void DaemonVfsSnapshot::invalidate() {
    valid = false;
    req_key.clear();
    tracked_files.clear();
    tracked_dirs.clear();
    cached_tu_fids.clear();
    cached_tu_weights.clear();
    cached_pch_plan = {};
    memset(&cached_vfs, 0, sizeof(cached_vfs));
    pch_sig_lo = 0;
    pch_sig_hi = 0;
}

bool DaemonVfsSnapshot::validate_disk_unchanged() const {
    if (!valid || !cached_vfs.d_data) return false;
    const size_t nf = tracked_files.size();
    const size_t nd = tracked_dirs.size();
    const size_t total = nf + nd;
    auto check_one = [&](size_t idx) -> bool {
        if (idx < nf) {
            const auto& tf = tracked_files[idx];
            struct stat st{};
            if (::stat(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                st.st_size != tf.st_size ||
                st.st_mtim.tv_sec != tf.mtime_sec || st.st_mtim.tv_nsec != tf.mtime_nsec) {
                return false;
            }
            return true;
        }
        const auto& td = tracked_dirs[idx - nf];
        struct stat st{};
        bool ex = (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        if (ex != td.exists) return false;
        if (ex && (st.st_mtim.tv_sec != td.mtime_sec || st.st_mtim.tv_nsec != td.mtime_nsec)) {
            return false;
        }
        return true;
    };
    if (total <= 32) {
        for (size_t idx = 0; idx < total; idx++) {
            if (!check_one(idx)) return false;
        }
        return true;
    }
    std::atomic<bool> ok{true};
    global_vfs_pool().parallel_for(total, [&](size_t idx) {
        if (!ok.load(std::memory_order_relaxed)) return;
        if (!check_one(idx)) ok.store(false, std::memory_order_relaxed);
    }, 16);
    return ok.load(std::memory_order_relaxed);
}
