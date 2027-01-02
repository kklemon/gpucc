#pragma once
#include "core/types.hpp"
#include "host/vfs/thread_pool.hpp"
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <vector>

// Returns true ONLY for immutable OS/toolchain system header paths (/usr/include, /usr/lib/gcc, builtin_inc_dir).
// NEVER returns true for user source/header directories, /tmp, /dev/shm, or project trees.
bool is_immutable_sys_path(const std::string& p, const std::string& builtin_inc_dir);

struct PchClosureSig {
    uint64_t lo = 0;
    uint64_t hi = 0;
    bool operator==(const PchClosureSig& o) const { return lo == o.lo && hi == o.hi; }
    bool operator!=(const PchClosureSig& o) const { return !(*this == o); }
};

struct TuDepInfo {
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
    bool     has_volatile_builtin = false;
    bool     has_dynamic_include  = false;
    bool operator==(const TuDepInfo& o) const {
        return hash_lo == o.hash_lo && hash_hi == o.hash_hi &&
               has_volatile_builtin == o.has_volatile_builtin &&
               has_dynamic_include == o.has_dynamic_include;
    }
    bool operator!=(const TuDepInfo& o) const { return !(*this == o); }
};

struct VfsValidationReport {
    bool unchanged = false;
    bool uncertain_coverage = false;
    std::vector<uint32_t> changed_file_indices;
    std::vector<uint32_t> changed_dir_indices;
    std::vector<std::string> inotify_touched_paths;
};

// 64-Way Sharded mtime+size+ino Validated File, Missing-Probe & Dir Cache (--daemon)
struct DaemonCachedFile {
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
    uint64_t content_hash = 0;
    bool     has_volatile_builtin = false;
    bool     has_dynamic_include = false;
    RawByteVec data; // len = rd + 2 (ends with '\n', '\0')
    uint32_t rd_len = 0;
    uint64_t g_hash = 0;
    std::string g_name;
    bool     guard_checked = false;
    std::vector<VfsIncReq> incs;
};

struct DaemonDirPreload {
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
    bool   too_large = false;
    std::vector<std::string> files;
};

struct DaemonMissingEntry {
    time_t dir_mtime_sec = 0;
    long   dir_mtime_nsec = 0;
    bool   dir_absent = false;
};

struct DaemonVfsCache {
    static constexpr size_t NUM_SHARDS = 64;
    struct FileShard {
        std::mutex mtx;
        std::unordered_map<std::string, std::shared_ptr<DaemonCachedFile>> map;
    };
    struct MissShard {
        std::mutex mtx;
        std::unordered_map<std::string, DaemonMissingEntry> map;
    };
    FileShard fshards[NUM_SHARDS];
    MissShard mshards[NUM_SHARDS];

    std::mutex dir_mtx;
    std::unordered_map<std::string, DaemonDirPreload> preload_dirs;

    // Persistent PINNED pre-faulted host staging buffer for zero-page-fault assembly + 24 GB/s H2D
    char*  pinned_upload_ptr = nullptr;
    size_t pinned_upload_cap = 0;
    bool   pinned_upload_thp = false;

    ~DaemonVfsCache();

    char* ensure_pinned_upload(size_t bytes);
    static size_t shard_of(const std::string& s);

    std::shared_ptr<DaemonCachedFile> find_file(const std::string& np);
    void put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf);
    void erase_file(const std::string& np);

    bool find_missing(const std::string& np, DaemonMissingEntry& out);
    void put_missing(const std::string& np, const DaemonMissingEntry& e);
    void erase_missing(const std::string& np);
};

// Persistent single-slab GPU VFS allocation (reused across daemon compiles with ZERO cudaMalloc)
struct PersistentVfsSlab {
    char*    d_base = nullptr;
    size_t   cap = 0;
    uint32_t gen = 0;

    char* ensure(size_t bytes, bool bump_gen = true);
    void release();
};

// 100%-sound mtime+size+ino+dir-validated VRAM VFS + Pass0 + Multi-PCH Snapshot for --daemon
struct VfsTrackedFile {
    std::string path;
    std::string basename;
    int32_t  dir_idx = -1;
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
    uint64_t content_hash = 0;
    bool     has_volatile_builtin = false;
    bool     has_dynamic_include = false;
};

struct VfsTrackedDir {
    std::string path;
    bool   exists = false;
    dev_t  st_dev = 0;
    ino_t  st_ino = 0;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct VfsValWorkUnit {
    int32_t  dir_idx = -1;  // >= 0 => tracked_dirs[dir_idx] + fstatat for file_indices[lo..hi)
    uint32_t file_lo = 0;
    uint32_t file_hi = 0;
    bool     check_dir = true;
};

struct DaemonVfsSnapshot {
    bool valid = false;
    uint64_t req_key_hash = 0;
    uint64_t vfs_stat_hash = 0;
    uint64_t vfs_generation = 0;
    uint64_t last_used = 0;
    std::string req_key;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    std::vector<uint32_t>       dir_file_order;
    std::vector<VfsValWorkUnit> val_units;
    PersistentVfsSlab           slab;
    GpuVfs cached_vfs{};
    std::vector<int32_t> cached_tu_fids;
    std::vector<uint64_t> cached_tu_weights;
    std::vector<TuDepInfo> cached_tu_deps;
    MultiPchPlan cached_pch_plan;
    std::vector<PchClosureSig> pch_closure_sigs;
    uint64_t pch_sig_lo = 0;
    uint64_t pch_sig_hi = 0;

    // Zero-syscall Linux inotify watcher over tracked dirs (1 us check, instant fallback to parallel stat!)
    mutable int  inotify_fd    = -1;
    mutable bool inotify_armed = false;
    mutable std::unordered_map<int, std::string> inotify_wd_to_dir;

    DaemonVfsSnapshot() = default;
    ~DaemonVfsSnapshot();
    DaemonVfsSnapshot(const DaemonVfsSnapshot&) = delete;
    DaemonVfsSnapshot& operator=(const DaemonVfsSnapshot&) = delete;

    void arm_inotify();
    void close_inotify() const;
    void build_validation_plan();
    void invalidate(bool release_slab = false);
    bool validate_disk_unchanged() const;
    bool validate_disk_detailed(VfsValidationReport& out_report) const;
};

// Standalone helper: validate tracked files/dirs without needing cached_vfs.d_data
bool validate_tracked_disk_unchanged(
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>&  tracked_dirs,
    const std::vector<uint32_t>&       dir_file_order,
    const std::vector<VfsValWorkUnit>& val_units);

void build_tracked_validation_plan(
    std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>& tracked_dirs,
    std::vector<uint32_t>& out_file_order,
    std::vector<VfsValWorkUnit>& out_units);
