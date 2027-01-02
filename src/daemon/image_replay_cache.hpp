#pragma once
#include "driver/cli.hpp"
#include "host/elf/ar_reader.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <vector>

struct DaemonLinkCache;
struct DaemonVfsSnapshot;

namespace gpucc::replay {

// ============================================================
// Experiment Switch Parsing (GPUCC_EXPERIMENTS)
// ============================================================
struct ExperimentFlags {
    bool replay = false;
    bool patch  = false;
    std::string effective_str;
};

ExperimentFlags get_experiment_flags();
bool is_replay_enabled();
bool is_patch_enabled();
bool is_force_no_reflink();

// ============================================================
// Self-Contained SHA-256 Digest
// ============================================================
struct Digest256 {
    std::array<uint8_t, 32> bytes{};

    bool operator==(const Digest256& o) const { return bytes == o.bytes; }
    bool operator!=(const Digest256& o) const { return bytes != o.bytes; }
    bool is_zero() const {
        for (uint8_t b : bytes) if (b != 0) return false;
        return true;
    }
    std::string to_hex() const;
};

struct Digest256Hash {
    size_t operator()(const Digest256& d) const noexcept {
        size_t h = 0;
        for (size_t i = 0; i < 8; ++i) {
            h = (h << 8) | d.bytes[i];
        }
        return h;
    }
};

class Sha256Hasher {
public:
    Sha256Hasher();
    void update(const void* data, size_t len);
    void update_u32(uint32_t v);
    void update_u64(uint64_t v);
    void update_bool(bool v);
    void update_str(const std::string& s);
    void update_digest(const Digest256& d);
    Digest256 finish();

private:
    void transform(const uint8_t block[64]);
    uint32_t state_[8];
    uint64_t bitlen_ = 0;
    uint8_t buf_[64];
    size_t buflen_ = 0;
};

// ============================================================
// Immutable Retained Output File Backing (FICLONE + Checked Copy)
// ============================================================
struct RetainedFile {
    size_t byte_size = 0;
    int reflink_fd = -1;       // Private unlinked regular file fd on reflink_dev
    dev_t reflink_dev = 0;
    std::vector<uint8_t> mem_bytes; // Populated when FICLONE capture is unsupported or disabled

    RetainedFile() = default;
    ~RetainedFile();
    RetainedFile(const RetainedFile&) = delete;
    RetainedFile& operator=(const RetainedFile&) = delete;
    RetainedFile(RetainedFile&& o) noexcept;
    RetainedFile& operator=(RetainedFile&& o) noexcept;

    void release();
    bool valid() const { return reflink_fd >= 0 || !mem_bytes.empty() || byte_size == 0; }
    size_t ram_bytes() const { return mem_bytes.size(); }
    size_t disk_bytes() const { return (reflink_fd >= 0) ? byte_size : 0; }

    // Snapshot an immutable copy right after a successful build writes `published_path`.
    // Uses zero-copy CoW ioctl(FICLONE) into an unlinked private fd when supported,
    // falling back to an immutable in-memory buffer otherwise.
    bool capture_from_file(
        const std::string& published_path,
        const uint8_t* opt_mem,
        size_t opt_len,
        std::string& err);

    // Capture directly from an in-memory buffer (also attempts unlinked same-FS fd in hint_dir).
    bool capture_from_memory(
        const uint8_t* data,
        size_t len,
        const std::string& hint_dir,
        std::string& err);

    // Stage into a unique sibling temp file in dir(dst_path) with exact `mode`.
    bool stage_to_temp(
        const std::string& dst_path,
        mode_t mode,
        std::string& tmp_path_out,
        uint64_t& bytes_cloned,
        uint64_t& bytes_copied,
        std::string& err) const;
};

// Atomically stage and publish vmlinux (0755) + optional bzImage (0644).
// Stages BOTH temp files completely before renaming either, cleaning up cleanly on any failure.
bool publish_artifact_pair(
    const RetainedFile& vmlinux_file,
    const std::string& vmlinux_dst,
    const RetainedFile* bzimage_file,
    const std::string& bzimage_dst,
    uint64_t& bytes_cloned,
    uint64_t& bytes_copied,
    std::string& err);

// ============================================================
// Validated File Digest Helper (with Racy-Clean Content Check)
// ============================================================
struct ValidatedFileDigestCache {
    struct Entry {
        std::string canonical_path;
        host_elf::FileStatSig sig;
        time_t ctime_sec = 0;
        long ctime_nsec = 0;
        Digest256 sha256;
    };
    std::mutex mu;
    std::unordered_map<std::string, Entry> entries;

    bool get_digest(const std::string& path, Digest256& out_sha256, std::string& err);
    void clear();
};

// ============================================================
// Completed-Image Replay Cache (Pre-Compile + Post-Compile Keys)
// ============================================================
struct ReplayCacheStats {
    uint64_t pre_hits = 0;
    uint64_t post_hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t pub_failures = 0;
    uint64_t bytes_cloned = 0;
    uint64_t bytes_copied = 0;
};

struct ReplayArtifactEntry {
    Digest256 post_key;
    RetainedFile vmlinux;
    bool has_bzimage = false;
    RetainedFile bzimage;
    uint64_t last_used = 0;
    uint32_t total_tus = 0;
    uint64_t total_tokens = 0;
    uint64_t total_funcs = 0;
    uint64_t total_code_bytes = 0;
};

struct PreReplayRacyFile {
    std::string path;
    off_t size = 0;
    uint64_t hash_lo = 0;
    uint64_t hash_hi = 0;
};

struct PreReplayAlias {
    Digest256 post_key;
    uint64_t vfs_gen = 0;
    std::vector<PreReplayRacyFile> racy_checks;
};

class ImageReplayCache {
public:
    static constexpr size_t kMaxEntries      = 4;
    static constexpr size_t kMaxRamBytes     = 256ULL * 1024 * 1024;
    static constexpr size_t kMaxReflinkBytes = 512ULL * 1024 * 1024;

    // Hash all semantic link flags, linker script content, boot tree stamp, and compiler/env settings
    // (EXCLUDING output destination paths -o and --emit-bzimage so path changes still replay!).
    bool hash_common_link_identity(
        const CliOpts& opt,
        const std::string& linux_tree,
        bool need_bzimage,
        Sha256Hasher& h,
        std::string& err);

    // Compute Level-1 Pre-Compile request key using a validated DaemonVfsSnapshot + external link inputs.
    bool compute_pre_compile_key(
        const CliOpts& opt,
        const std::string& req_key,
        const DaemonVfsSnapshot& vfs_snap,
        uint64_t vfs_gen,
        DaemonLinkCache* link_cache,
        const std::string& linux_tree,
        Digest256& out_key,
        std::string& err);

    // Try Level-1 Pre-Compile Replay (skips PP, compile, staging, linking, and packaging!).
    // Returns: 1 = hit & published, 0 = miss (proceed normally), -1 = hit but publication error (fail request!).
    int try_pre_compile_replay(
        const Digest256& pre_key,
        const DaemonVfsSnapshot& vfs_snap,
        uint64_t vfs_gen,
        bool vfs_inotify_clean,
        const std::string& vmlinux_dst,
        const std::string& bzimage_dst,
        ReplayArtifactEntry* meta_out,
        double& publish_ms_out,
        uint64_t& cloned_out,
        uint64_t& copied_out,
        std::string& err);

    // Try Level-2 Post-Compile Replay (skips GPU kernel link + bzImage packaging).
    // Returns: 1 = hit & published, 0 = miss, -1 = hit but publication error.
    int try_post_compile_replay(
        const Digest256& post_key,
        const std::string& vmlinux_dst,
        const std::string& bzimage_dst,
        double& publish_ms_out,
        uint64_t& cloned_out,
        uint64_t& copied_out,
        std::string& err);

    // Store an immutable completed output pair under post_key (and optional pre_key alias).
    bool store_completed_pair(
        const Digest256& post_key,
        const Digest256* opt_pre_key,
        const DaemonVfsSnapshot* opt_vfs_snap,
        uint64_t opt_vfs_gen,
        const std::string& vmlinux_published_path,
        const uint8_t* opt_vmlinux_mem,
        size_t opt_vmlinux_len,
        const std::string& bzimage_published_path,
        const uint8_t* opt_bzimage_mem,
        size_t opt_bzimage_len,
        uint32_t total_tus,
        uint64_t total_tokens,
        uint64_t total_funcs,
        uint64_t total_code_bytes,
        std::string& err);

    // Register a pre_key -> post_key alias for an already-stored entry.
    void bind_pre_key(
        const Digest256& pre_key,
        const Digest256& post_key,
        const DaemonVfsSnapshot* vfs_snap,
        uint64_t vfs_gen);

    void clear();
    ReplayCacheStats stats() const;
    size_t entry_count() const;
    size_t current_ram_bytes() const;
    size_t current_reflink_bytes() const;

private:
    void enforce_budget_locked();
    void evict_one_locked();
    bool verify_racy_files(const std::vector<PreReplayRacyFile>& checks) const;
    std::vector<PreReplayRacyFile> capture_racy_files(const DaemonVfsSnapshot* vfs_snap) const;

    mutable std::mutex mu_;
    ValidatedFileDigestCache file_digests_;
    std::unordered_map<Digest256, std::shared_ptr<ReplayArtifactEntry>, Digest256Hash> entries_;
    std::unordered_map<Digest256, PreReplayAlias, Digest256Hash> pre_to_post_;
    uint64_t lru_clock_ = 0;
    size_t total_ram_bytes_ = 0;
    size_t total_reflink_bytes_ = 0;
    ReplayCacheStats stats_{};
};

} // namespace gpucc::replay
