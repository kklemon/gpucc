#pragma once
#include "core/types.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <utility>
#include <vector>

namespace gpucc {
namespace tucache {

struct TuDigest256 {
    uint64_t w[4] = {0, 0, 0, 0};

    bool operator==(const TuDigest256& o) const {
        return w[0] == o.w[0] && w[1] == o.w[1] && w[2] == o.w[2] && w[3] == o.w[3];
    }
};

struct TuDigestHash {
    size_t operator()(const TuDigest256& d) const noexcept {
        return (size_t)(d.w[0] ^ (d.w[1] * 0x9e3779b97f4a7c15ULL) ^ d.w[2] ^ d.w[3]);
    }
};

struct TuCacheEntry {
    TuDigest256    digest{};
    uint8_t*       d_ptr      = nullptr; // 16B-aligned persistent GPU VRAM pointer
    const uint8_t* h_ptr      = nullptr; // 16B-aligned persistent Host RAM mirror
    uint32_t       elf_size   = 0;
    uint32_t       text_size  = 0;
    uint32_t       tok_count  = 0;
    uint32_t       func_count = 0;
    uint8_t        origin     = 0;       // 0=pure GPU, 1=Mini-GAS, 2=Full-GAS
};

struct TuStoreInput {
    TuDigest256    digest{};
    const uint8_t* h_ptr      = nullptr; // Host ELF bytes (optional if d_ptr is set)
    const uint8_t* d_ptr      = nullptr; // Device ELF bytes (optional if h_ptr is set)
    uint32_t       elf_size   = 0;
    uint32_t       text_size  = 0;
    uint32_t       tok_count  = 0;
    uint32_t       func_count = 0;
    uint8_t        origin     = 0;
};

struct TuCacheLease {
    uint64_t generation = 0;
    std::vector<std::shared_ptr<void>> pinned_slabs; // keeps backing DualSlab VRAM + Host RAM alive across eviction!
    std::vector<TuCacheEntry> entries;               // metadata + pointers (valid while pinned_slabs is held)

    bool empty() const { return entries.empty(); }
    void reset() {
        generation = 0;
        pinned_slabs.clear();
        entries.clear();
    }
};

// GPU kernel launcher (defined in tu_elf_cache_gpu.cu):
// Computes 256-bit Merkle-SHA256 content digests over preprocessed ts.d_src[tu.pp_off..+tu.pp_len]
// + compiler binary ABI salt + compile_flags + PCH closure signature.
void launch_merkle_sha256_pp_tus(
    const char* d_src,
    const TuDesc* d_tus,
    const int8_t* d_tu_pch_id,
    uint32_t num_tus,
    uint64_t salt0, uint64_t salt1, uint64_t salt2, uint64_t salt3,
    uint64_t pch_sig_lo, uint64_t pch_sig_hi,
    TuDigest256* d_out_digests,
    const uint64_t* d_pch_closure_sigs = nullptr,
    uint32_t num_pch_closure_sigs = 0u);

// Compute 256-bit digests for all TUs in the current wave on GPU (~0.3ms for 1,473 Linux TUs).
// When per_pch_sigs != nullptr, each PCH-backed TU hashes its own slot-independent closure signature
// instead of the aggregate multi-PCH signature.
void compute_wave_tu_digests(
    const char* d_src,
    const TuDesc* d_tus,
    const int8_t* d_tu_pch_id,
    uint32_t num_tus,
    uint32_t compile_flags,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    std::vector<TuDigest256>& out_digests,
    const std::pair<uint64_t, uint64_t>* per_pch_sigs = nullptr,
    uint32_t num_pch_sigs = 0u,
    uint64_t extra_wave_salt = 0ULL);

// Monotonic TU cache generation (incremented on every eviction/reset)
uint64_t current_tu_cache_generation();

// Reacquire & pin an ordered set of TU objects by 256-bit digest with an owning slab lease.
// Safe across concurrent eviction / release_tu_elf_cache()!
uint32_t acquire_tu_cache_lease(
    const std::vector<TuDigest256>& digests,
    bool allow_persistent_load,
    TuCacheLease& out_lease,
    std::vector<uint8_t>* out_hit_mask = nullptr);

// Look up digests in VRAM/RAM cache (transparently loading matching two-tier /dev/shm or /var/tmp
// persistent packs via multi-stream WC-pinned DMA on cold misses). Returns number of hits.
// If out_restored_disk is non-null, stores the number of hits restored from persistent disk packs.
uint32_t lookup_wave_tu_cache(
    const std::vector<TuDigest256>& digests,
    std::vector<const TuCacheEntry*>& out_hits,
    uint32_t* out_restored_disk = nullptr);

// Store newly compiled wave/sub-wave ELF64 objects into VRAM + Host RAM slabs, optionally
// persisting substantial packs to /dev/shm (+ /var/tmp), and returning live cache pointers.
bool store_wave_tu_cache(
    const std::vector<TuStoreInput>& inputs,
    bool persist_to_disk,
    std::vector<const TuCacheEntry*>& out_entries);

// True when in-memory cache or L1 /dev/shm cache already holds at least one .gtup pack
bool has_any_tu_cache_data();

// Release all cached VRAM + Host slabs (called on daemon cache invalidation or clean exit)
void release_tu_elf_cache();

// Returns a globally unique monotonic non-zero immutable ID if h_ptr resides in a live
// immutable TuCache DualSlab (used by gpu_kernel_link to bypass 128-bit ELF re-hashing).
uint64_t immutable_id_for_hptr(const uint8_t* h_ptr);

// Snapshot of active DualSlab host address ranges so callers can resolve immutable IDs
// for thousands of objects with a single mutex lock instead of locking per object.
struct TuSlabRange {
    uintptr_t h_base  = 0;
    size_t    used    = 0;
    uint64_t  slab_id = 0;
};

std::vector<TuSlabRange> snapshot_slab_ranges();

inline uint64_t lookup_immutable_id(const std::vector<TuSlabRange>& ranges, const uint8_t* h_ptr) noexcept {
    if (!h_ptr) return 0u;
    const uintptr_t p = reinterpret_cast<uintptr_t>(h_ptr);
    for (const auto& r : ranges) {
        if (p >= r.h_base && (p - r.h_base) < r.used) {
            return (r.slab_id << 32) | static_cast<uint64_t>(static_cast<uint32_t>(p - r.h_base));
        }
    }
    return 0u;
}

} // namespace tucache
} // namespace gpucc
