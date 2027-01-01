#include "host/vfs/vfs_cache.hpp"
#include "core/dev_utils.cuh"
#include <atomic>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <sys/inotify.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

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

char* PersistentVfsSlab::ensure(size_t bytes, bool bump_gen) {
    size_t need = bytes + 1024;
    if (need > cap) {
        if (d_base) CUDA_CHECK(cudaFree(d_base));
        size_t alloc_sz = (need < 4ULL * 1024 * 1024)
                              ? (4ULL * 1024 * 1024)
                              : ((need + (need >> 2) + 4095u) & ~size_t(4095u));
        CUDA_CHECK(cudaMalloc(&d_base, alloc_sz));
        cap = alloc_sz;
    }
    if (bump_gen) gen++;
    return d_base + ((size_t)(gen & 15u) * 64u);
}

void PersistentVfsSlab::release() {
    if (d_base) {
        cudaFree(d_base);
        d_base = nullptr;
        cap = 0;
    }
}

void build_tracked_validation_plan(
    std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>& tracked_dirs,
    std::vector<uint32_t>& out_file_order,
    std::vector<VfsValWorkUnit>& out_units)
{
    out_file_order.clear();
    out_units.clear();
    const size_t nf = tracked_files.size();
    const size_t nd = tracked_dirs.size();

    std::unordered_map<std::string_view, int32_t> dir_map;
    dir_map.reserve(nd * 2u + 16u);
    for (size_t d = 0; d < nd; d++) {
        dir_map.emplace(tracked_dirs[d].path, (int32_t)d);
    }

    std::vector<uint32_t> dir_counts(nd, 0u);
    std::vector<uint32_t> orphan_files;
    for (size_t i = 0; i < nf; i++) {
        auto& tf = tracked_files[i];
        size_t slash = tf.path.find_last_of('/');
        int32_t did = -1;
        if (slash != std::string::npos && slash + 1 < tf.path.size()) {
            std::string_view dsv = (slash == 0) ? std::string_view("/") : std::string_view(tf.path.data(), slash);
            auto it = dir_map.find(dsv);
            if (it != dir_map.end() && tracked_dirs[(size_t)it->second].exists) {
                did = it->second;
                tf.basename.assign(tf.path.data() + slash + 1, tf.path.size() - slash - 1);
            }
        }
        tf.dir_idx = did;
        if (did >= 0) dir_counts[(size_t)did]++;
        else orphan_files.push_back((uint32_t)i);
    }

    std::vector<uint32_t> dir_off(nd + 1u, 0u);
    for (size_t d = 0; d < nd; d++) dir_off[d + 1u] = dir_off[d] + dir_counts[d];
    out_file_order.resize(nf);
    std::vector<uint32_t> cur = dir_off;
    for (size_t i = 0; i < nf; i++) {
        int32_t did = tracked_files[i].dir_idx;
        if (did >= 0) out_file_order[cur[(size_t)did]++] = (uint32_t)i;
    }
    uint32_t orphan_lo = dir_off[nd];
    for (uint32_t fi : orphan_files) out_file_order[orphan_lo++] = fi;

    // Emit directory-grouped work units capped at 64 files/unit for perfect 16-thread load balance
    static constexpr uint32_t MAX_FILES_PER_UNIT = 64u;
    out_units.reserve(nd + nf / MAX_FILES_PER_UNIT + 8u);
    for (size_t d = 0; d < nd; d++) {
        uint32_t lo = dir_off[d];
        uint32_t hi = dir_off[d + 1u];
        if (lo == hi) {
            out_units.push_back({(int32_t)d, lo, hi, true});
        } else {
            bool first = true;
            for (uint32_t p = lo; p < hi; p += MAX_FILES_PER_UNIT) {
                uint32_t e = (p + MAX_FILES_PER_UNIT < hi) ? (p + MAX_FILES_PER_UNIT) : hi;
                out_units.push_back({(int32_t)d, p, e, first});
                first = false;
            }
        }
    }
    uint32_t orph_start = dir_off[nd];
    for (uint32_t p = orph_start; p < (uint32_t)nf; p += MAX_FILES_PER_UNIT) {
        uint32_t e = (p + MAX_FILES_PER_UNIT < (uint32_t)nf) ? (p + MAX_FILES_PER_UNIT) : (uint32_t)nf;
        out_units.push_back({-1, p, e, false});
    }
}

bool validate_tracked_disk_unchanged(
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>&  tracked_dirs,
    const std::vector<uint32_t>&       dir_file_order,
    const std::vector<VfsValWorkUnit>& val_units)
{
    if (val_units.empty()) {
        // Fallback if plan wasn't pre-built
        for (const auto& tf : tracked_files) {
            struct stat st{};
            if (::stat(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                st.st_size != tf.st_size ||
                st.st_mtim.tv_sec != tf.mtime_sec || st.st_mtim.tv_nsec != tf.mtime_nsec) {
                return false;
            }
        }
        for (const auto& td : tracked_dirs) {
            struct stat st{};
            bool ex = (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
            if (ex != td.exists) return false;
            if (ex && (st.st_dev != td.st_dev || st.st_ino != td.st_ino ||
                       st.st_mtim.tv_sec != td.mtime_sec || st.st_mtim.tv_nsec != td.mtime_nsec)) {
                return false;
            }
        }
        return true;
    }

    auto check_unit = [&](const VfsValWorkUnit& u) -> bool {
        if (u.dir_idx < 0) {
            for (uint32_t p = u.file_lo; p < u.file_hi; p++) {
                const auto& tf = tracked_files[dir_file_order[p]];
                struct stat st{};
                if (::stat(tf.path.c_str(), &st) != 0 || !S_ISREG(st.st_mode) ||
                    st.st_dev != tf.st_dev || st.st_ino != tf.st_ino ||
                    st.st_size != tf.st_size ||
                    st.st_mtim.tv_sec != tf.mtime_sec || st.st_mtim.tv_nsec != tf.mtime_nsec) {
                    return false;
                }
            }
            return true;
        }

        const auto& td = tracked_dirs[(size_t)u.dir_idx];
        const uint32_t nfiles = u.file_hi - u.file_lo;
        if (!td.exists) {
            struct stat st{};
            bool ex = (::stat(td.path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
            return !ex;
        }

        if (nfiles == 0u) {
            struct stat st{};
            if (::stat(td.path.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) return false;
            if (td.st_ino != 0 && (st.st_dev != td.st_dev || st.st_ino != td.st_ino)) return false;
            if (st.st_mtim.tv_sec != td.mtime_sec || st.st_mtim.tv_nsec != td.mtime_nsec) return false;
            return true;
        }

        if (nfiles == 1u) {
            if (u.check_dir) {
                struct stat dst{};
                if (::stat(td.path.c_str(), &dst) != 0 || !S_ISDIR(dst.st_mode)) return false;
                if (td.st_ino != 0 && (dst.st_dev != td.st_dev || dst.st_ino != td.st_ino)) return false;
                if (dst.st_mtim.tv_sec != td.mtime_sec || dst.st_mtim.tv_nsec != td.mtime_nsec) return false;
            }
            const auto& tf = tracked_files[dir_file_order[u.file_lo]];
            struct stat fst{};
            if (::stat(tf.path.c_str(), &fst) != 0 || !S_ISREG(fst.st_mode) ||
                fst.st_dev != tf.st_dev || fst.st_ino != tf.st_ino ||
                fst.st_size != tf.st_size ||
                fst.st_mtim.tv_sec != tf.mtime_sec || fst.st_mtim.tv_nsec != tf.mtime_nsec) {
                return false;
            }
            return true;
        }

        // Open parent directory once via O_PATH and fstatat() all children (skips ancestor path walks!)
        int dfd = ::open(td.path.c_str(), O_PATH | O_DIRECTORY | O_CLOEXEC);
        if (dfd < 0) return false;
        if (u.check_dir) {
            struct stat dst{};
            if (::fstat(dfd, &dst) != 0 || !S_ISDIR(dst.st_mode) ||
                (td.st_ino != 0 && (dst.st_dev != td.st_dev || dst.st_ino != td.st_ino)) ||
                dst.st_mtim.tv_sec != td.mtime_sec || dst.st_mtim.tv_nsec != td.mtime_nsec) {
                ::close(dfd);
                return false;
            }
        }
        bool all_ok = true;
        for (uint32_t p = u.file_lo; p < u.file_hi; p++) {
            const auto& tf = tracked_files[dir_file_order[p]];
            struct stat fst{};
            if (::fstatat(dfd, tf.basename.c_str(), &fst, 0) != 0 || !S_ISREG(fst.st_mode) ||
                fst.st_dev != tf.st_dev || fst.st_ino != tf.st_ino ||
                fst.st_size != tf.st_size ||
                fst.st_mtim.tv_sec != tf.mtime_sec || fst.st_mtim.tv_nsec != tf.mtime_nsec) {
                all_ok = false;
                break;
            }
        }
        ::close(dfd);
        return all_ok;
    };

    const size_t nu = val_units.size();
    if (nu <= 8 && tracked_files.size() <= 32) {
        for (size_t i = 0; i < nu; i++) {
            if (!check_unit(val_units[i])) return false;
        }
        return true;
    }

    std::atomic<bool> ok{true};
    size_t chunk = (nu >= 256) ? 4u : 1u;
    global_vfs_pool().parallel_for_chunks(nu, chunk, [&](size_t lo, size_t hi) {
        for (size_t i = lo; i < hi; i++) {
            if (!ok.load(std::memory_order_relaxed)) return;
            if (!check_unit(val_units[i])) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
    }, 4);
    return ok.load(std::memory_order_relaxed);
}

DaemonVfsSnapshot::~DaemonVfsSnapshot() {
    close_inotify();
}

void DaemonVfsSnapshot::close_inotify() const {
    if (inotify_fd >= 0) {
        ::close(inotify_fd);
        inotify_fd = -1;
    }
    inotify_armed = false;
}

void DaemonVfsSnapshot::arm_inotify() {
    close_inotify();
    if (tracked_dirs.empty() && tracked_files.empty()) return;
    if (tracked_dirs.size() > 2048u) return;

    int ifd = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (ifd < 0) return;

    const uint32_t mask = IN_MODIFY | IN_ATTRIB | IN_CLOSE_WRITE |
                          IN_MOVED_FROM | IN_MOVED_TO | IN_CREATE | IN_DELETE |
                          IN_DELETE_SELF | IN_MOVE_SELF;

    std::unordered_set<std::string> watch_dirs;
    watch_dirs.reserve(tracked_dirs.size() * 2u + 16u);
    auto add_ancestors_or_self = [&](const std::string& p, bool exists) {
        if (exists) {
            watch_dirs.insert(p);
        } else {
            // For a non-existent directory, watch its nearest existing ancestor so creation triggers an event!
            std::string cur = p;
            while (cur.size() > 1) {
                size_t sl = cur.find_last_of('/');
                if (sl == std::string::npos) break;
                cur = (sl == 0) ? "/" : cur.substr(0, sl);
                struct stat st{};
                if (::stat(cur.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
                    watch_dirs.insert(cur);
                    break;
                }
            }
        }
    };

    for (const auto& td : tracked_dirs) {
        add_ancestors_or_self(td.path, td.exists);
    }
    for (const auto& tf : tracked_files) {
        if (tf.dir_idx < 0) {
            size_t sl = tf.path.find_last_of('/');
            if (sl != std::string::npos) {
                watch_dirs.insert((sl == 0) ? "/" : tf.path.substr(0, sl));
            }
        }
    }

    bool all_ok = true;
    for (const auto& d : watch_dirs) {
        if (::inotify_add_watch(ifd, d.c_str(), mask) < 0) {
            all_ok = false;
            break;
        }
    }
    if (!all_ok) {
        ::close(ifd);
        return;
    }

    inotify_fd = ifd;
    inotify_armed = true;
}

void DaemonVfsSnapshot::build_validation_plan() {
    build_tracked_validation_plan(tracked_files, tracked_dirs, dir_file_order, val_units);
    arm_inotify();
}

void DaemonVfsSnapshot::invalidate(bool release_slab) {
    close_inotify();
    valid = false;
    req_key_hash = 0;
    vfs_stat_hash = 0;
    req_key.clear();
    tracked_files.clear();
    tracked_dirs.clear();
    dir_file_order.clear();
    val_units.clear();
    cached_tu_fids.clear();
    cached_tu_weights.clear();
    cached_pch_plan = {};
    memset(&cached_vfs, 0, sizeof(cached_vfs));
    pch_sig_lo = 0;
    pch_sig_hi = 0;
    if (release_slab) slab.release();
}

bool DaemonVfsSnapshot::validate_disk_unchanged() const {
    if (!valid || !cached_vfs.d_data) return false;
    if (inotify_armed && inotify_fd >= 0) {
        alignas(struct inotify_event) char evbuf[4096];
        ssize_t r = ::read(inotify_fd, evbuf, sizeof(evbuf));
        if (r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            // Zero kernel filesystem events on any watched directory -> 100% unchanged (~1 us)!
            return true;
        }
        bool need_disarm = (r <= 0 && errno != EINTR);
        while (r > 0) {
            ssize_t pos = 0;
            while (pos + (ssize_t)sizeof(struct inotify_event) <= r) {
                const auto* ev = reinterpret_cast<const struct inotify_event*>(evbuf + pos);
                if (ev->mask & (IN_Q_OVERFLOW | IN_IGNORED | IN_DELETE_SELF | IN_MOVE_SELF | IN_UNMOUNT)) {
                    need_disarm = true;
                }
                pos += (ssize_t)sizeof(struct inotify_event) + (ssize_t)ev->len;
            }
            r = ::read(inotify_fd, evbuf, sizeof(evbuf));
        }
        if (need_disarm) close_inotify();
        // An event occurred (possibly an edit or an unrelated file in the dir): verify with full parallel stat!
    }
    return validate_tracked_disk_unchanged(tracked_files, tracked_dirs, dir_file_order, val_units);
}
