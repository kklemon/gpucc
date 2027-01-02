#pragma once
#include "core/types.hpp"
#include "host/vfs/thread_pool.hpp"
#include "host/vfs/vfs_cache.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

struct HostVfsBuilder {
    std::vector<std::string> inc_dirs;
    std::vector<int>         inc_dir_fds;
    std::vector<std::string> iquote_dirs;
    std::vector<int>         iquote_dir_fds;
    std::vector<std::pair<std::string, int32_t>> iquote_aliases;
    std::unordered_set<std::string> iquote_alias_keys;
    std::string predefs;
    std::string cached_cwd;
    std::string cached_builtin_inc_dir;

    std::string paths_buf;
    std::vector<VfsFileEntry> files;

    // Deferred zero-copy file payloads assembled in parallel at end of build_host
    struct FilePayload {
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec owned_bytes;
        std::string virt_bytes;
        std::vector<VfsIncReq> owned_incs;
        const char* ptr = nullptr;
        size_t len = 0;
        const std::vector<VfsIncReq>* incs_ptr = nullptr;
        dev_t    st_dev = 0;
        ino_t    st_ino = 0;
        off_t    st_size = 0;
        time_t   mtime_sec = 0;
        long     mtime_nsec = 0;
        uint64_t content_hash = 0;
        bool     has_volatile_builtin = false;
        bool     has_dynamic_include = false;
        bool     has_stat = false;
    };
    std::vector<FilePayload> payloads;
    uint32_t cur_data_off = 0;

    std::vector<std::vector<int32_t>> file_direct_incs;
    std::vector<std::vector<int32_t>> file_pre_def_incs;
    std::unordered_map<std::string, int32_t> path_to_id;
    std::unordered_set<std::string> missing_paths;
    std::unordered_map<std::string, int32_t> angle_inc_cache;

    // Per-run directory mtime cache (for 100%-sound negative probe caching in daemon mode)
    struct DirStatInfo {
        bool   exists = false;
        dev_t  st_dev = 0;
        ino_t  st_ino = 0;
        time_t mtime_sec = 0;
        long   mtime_nsec = 0;
    };
    static constexpr size_t DIR_SHARDS = 16;
    struct DirStatShard {
        std::mutex mtx;
        std::unordered_map<std::string, DirStatInfo> map;
    };
    DirStatShard dir_stat_shards[DIR_SHARDS];

    // Built in build_host(), uploaded in upload_to_gpu()
    std::vector<VfsLookupSlot> built_htab;
    uint32_t built_hash_cap = 0;
    std::vector<uint32_t> built_inc_off;
    std::vector<uint32_t> built_inc_len;
    std::vector<int32_t>  built_force_fids;

    // Contiguous packed upload buffer (either local owned or daemon pinned upload buffer)
    RawByteVec local_upload_buf;
    char*  upload_ptr = nullptr;
    size_t upload_total_bytes = 0;
    uint32_t raw_data_size = 0;
    size_t off_paths = 0, off_files = 0, off_hash = 0, off_inc_off = 0, off_inc_len = 0, off_predefs = 0;

    DaemonVfsCache* daemon_cache = nullptr;

    struct RawFileBuf {
        std::string np;
        std::shared_ptr<DaemonCachedFile> cached;
        RawByteVec  data;
        uint32_t    rd_len = 0;
        uint64_t    g_hash = 0;
        std::string g_name;
        std::vector<VfsIncReq> incs;
        int32_t     inc_dir_id = -1;
        bool        ok = false;
        dev_t       st_dev = 0;
        ino_t       st_ino = 0;
        off_t       st_size = 0;
        time_t      mtime_sec = 0;
        long        mtime_nsec = 0;
        uint64_t    content_hash = 0;
        bool        has_volatile_builtin = false;
        bool        has_dynamic_include = false;
        bool        has_stat = false;

        const char* bytes() const { return cached ? cached->data.data() : data.data(); }
        size_t      bytes_len() const { return cached ? cached->data.size() : data.size(); }
        uint32_t    raw_rd() const { return cached ? cached->rd_len : rd_len; }
        uint64_t    guard_hash() const { return cached ? cached->g_hash : g_hash; }
        const std::string& guard_name() const { return cached ? cached->g_name : g_name; }
    };

    ~HostVfsBuilder();

    void close_inc_dir_fds();
    DirStatInfo get_dir_stat(const std::string& dir);

    static std::string norm_path(const std::string& p);
    static std::string dirname_of(const std::string& p);
    std::string make_abs(const std::string& p) const;

    static void scan_cr_and_includes_avx2(
        char* buf, size_t rd, std::vector<VfsIncReq>& reqs,
        bool* out_has_dynamic_include = nullptr);
    static void detect_include_guard(const char* s, size_t len, uint64_t& out_hash, std::string& out_name);
    static bool scan_dir_headers_posix(const std::string& root, std::vector<std::string>& found, size_t limit);

    RawFileBuf read_and_guard_file(
        const std::string& np, int32_t inc_dir_id, bool detect_guard,
        int dir_fd = -1, const char* rel_name = nullptr);
    int32_t commit_raw_file(RawFileBuf& rf, std::queue<int32_t>& bfs);
    const std::vector<VfsIncReq>& get_file_incs(int32_t fid) const;
    int32_t load_file(const std::string& raw_path, int32_t inc_dir_id, std::queue<int32_t>& bfs, bool is_root_tu = false);
    std::vector<int32_t> load_files_parallel(
        const std::vector<std::pair<std::string, int32_t>>& raw_items,
        bool is_root_tu,
        std::queue<int32_t>& bfs);
    int32_t add_virtual_file(const std::string& vpath, const std::string& content);
    void process_bfs_level(const std::vector<int32_t>& level, std::queue<int32_t>& bfs);
    void preload_project_headers(const std::vector<std::string>& dirs, int32_t base_inc_idx, std::queue<int32_t>& bfs);

    // Multi-PCH discovery (implemented in pch_planner.cpp)
    void plan_multi_pch(
        const std::vector<int32_t>& tu_fids,
        const std::vector<int32_t>& force_fids,
        uint32_t max_pchs,
        MultiPchPlan& plan);

    // Phase 0A: Pure CPU/Disk discovery & upload slab assembly (implemented in vfs_scanner.cpp)
    std::vector<int32_t> build_host(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0,
        DaemonVfsCache* dcache = nullptr,
        const std::vector<std::string>& iquote_dirs_in = {},
        const std::vector<std::string>& isystem_dirs_in = {},
        const std::vector<std::string>& idirafter_dirs_in = {},
        const std::vector<std::pair<bool, std::string>>& macro_ops_in = {});

    // Phase 0B & helpers (implemented in vfs_upload.cpp)
    void upload_to_gpu(GpuVfs& out_vfs, PersistentVfsSlab* slab = nullptr);
    std::vector<int32_t> build_and_upload(
        const std::vector<std::string>& tu_paths,
        const std::vector<std::string>& user_inc_dirs,
        const std::string& builtin_inc_dir,
        const std::vector<std::string>& cli_defines,
        GpuVfs& out_vfs,
        const std::vector<std::string>& force_includes = {},
        bool nostdinc = false,
        uint32_t compile_flags = 0,
        bool is_c11 = false,
        MultiPchPlan* out_pch_plan = nullptr,
        uint32_t max_pchs = 0);
    static void free_gpu(GpuVfs& v);

    void compute_tu_tail_weights(const std::vector<int32_t>& tu_fids, std::vector<uint64_t>& out_w) const;
    bool collect_tracking_and_pch_sig(
        const std::string& env_key,
        const MultiPchPlan& plan,
        std::vector<VfsTrackedFile>& out_files,
        std::vector<VfsTrackedDir>& out_dirs,
        uint64_t& out_pch_sig_lo,
        uint64_t& out_pch_sig_hi,
        std::vector<PchClosureSig>* out_pch_closure_sigs = nullptr,
        const std::vector<int32_t>* tu_fids = nullptr,
        std::vector<TuDepInfo>* out_tu_deps = nullptr);

private:
    static std::string build_predefs_string(
        const std::vector<std::string>& cli_defines,
        uint32_t compile_flags,
        bool is_c11,
        const std::vector<std::pair<bool, std::string>>& macro_ops = {});
    void assemble_upload_slab();
};
