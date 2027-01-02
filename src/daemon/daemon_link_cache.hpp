#pragma once
#include "host/elf/ar_reader.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct CachedLinkMember {
    std::string    name;
    std::string    basename;
    uint8_t*       d_ptr    = nullptr;
    const uint8_t* h_ptr    = nullptr;
    uint32_t       size     = 0;
    bool           is_elf64 = false;
};

struct CachedLinkInput {
    std::string                       canonical_path;
    host_elf::FileStatSig             file_sig;
    std::vector<host_elf::FileStatSig> thin_member_sigs; // Non-empty for thin ("!<thin>\n") archives
    bool                              is_archive      = false;
    bool                              is_thin_archive = false;
    bool                              is_elf64        = false;
    uint64_t                          content_hash_lo = 0;
    uint64_t                          content_hash_hi = 0;
    uint8_t*                          d_slab          = nullptr;
    size_t                            slab_bytes      = 0;
    std::vector<uint8_t>              h_slab;         // Host mirror for zero-D2H / zero-disk kernel linking
    std::vector<CachedLinkMember>     members;
    std::vector<host_elf::ArSymEntry> ar_symtab;

    ~CachedLinkInput();
    CachedLinkInput() = default;
    CachedLinkInput(const CachedLinkInput&) = delete;
    CachedLinkInput& operator=(const CachedLinkInput&) = delete;

    void release_vram();
    bool validate_unchanged() const;
};

// Persistent Daemon VRAM Cache for external .o, .a (normal & thin), and .so link inputs.
// Keyed by canonical path and soundly validated via (dev, ino, size, mtime_sec, mtime_nsec)
// on both the file itself AND every referenced .o member of a thin archive!
struct DaemonLinkCache {
    std::unordered_map<std::string, std::unique_ptr<CachedLinkInput>> entries;

    uint64_t cache_hits       = 0;
    uint64_t cache_misses     = 0;
    uint64_t disk_reads       = 0;
    uint64_t total_h2d_bytes  = 0;
    uint64_t total_vram_bytes = 0;

    ~DaemonLinkCache() { release_all(); }
    DaemonLinkCache() = default;
    DaemonLinkCache(const DaemonLinkCache&) = delete;
    DaemonLinkCache& operator=(const DaemonLinkCache&) = delete;

    // Look up or load+upload an external .o / .a / .so into persistent GPU VRAM.
    // On a warm cache hit, performs 0 disk reads and 0 H2D uploads (only stat() validation).
    const CachedLinkInput* get_or_load(
        const std::string& path,
        bool& out_hit,
        std::string* err_out = nullptr);

    void invalidate_path(const std::string& path);
    void release_all();
};
