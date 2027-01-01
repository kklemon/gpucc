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

// 64-Way Sharded mtime+size+ino Validated File, Missing-Probe & Dir Cache (--daemon)
struct DaemonCachedFile {
    dev_t    st_dev = 0;
    ino_t    st_ino = 0;
    off_t    st_size = 0;
    time_t   mtime_sec = 0;
    long     mtime_nsec = 0;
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

    ~DaemonVfsCache();

    char* ensure_pinned_upload(size_t bytes);
    static size_t shard_of(const std::string& s);

    std::shared_ptr<DaemonCachedFile> find_file(const std::string& np);
    void put_file(const std::string& np, std::shared_ptr<DaemonCachedFile> cf);

    bool find_missing(const std::string& np, DaemonMissingEntry& out);
    void put_missing(const std::string& np, const DaemonMissingEntry& e);
    void erase_missing(const std::string& np);
};

// Persistent single-slab GPU VFS allocation (reused across daemon compiles with ZERO cudaMalloc)
struct PersistentVfsSlab {
    char*    d_base = nullptr;
    size_t   cap = 0;
    uint32_t gen = 0;

    char* ensure(size_t bytes);
    void release();
};

// 100%-sound mtime+size+ino+dir-validated VRAM VFS + Pass0 + Multi-PCH Snapshot for --daemon
struct VfsTrackedFile {
    std::string path;
    dev_t  st_dev = 0;
    ino_t  st_ino = 0;
    off_t  st_size = 0;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct VfsTrackedDir {
    std::string path;
    bool   exists = false;
    time_t mtime_sec = 0;
    long   mtime_nsec = 0;
};

struct DaemonVfsSnapshot {
    bool valid = false;
    std::string req_key;
    std::vector<VfsTrackedFile> tracked_files;
    std::vector<VfsTrackedDir>  tracked_dirs;
    GpuVfs cached_vfs{};
    std::vector<int32_t> cached_tu_fids;
    std::vector<uint64_t> cached_tu_weights;
    MultiPchPlan cached_pch_plan;
    uint64_t pch_sig_lo = 0;
    uint64_t pch_sig_hi = 0;

    void invalidate();
    bool validate_disk_unchanged() const;
};
