#pragma once
#include "core/compiler_api.hpp"
#include "daemon/compile_manifest.hpp"
#include "daemon/daemon_link_cache.hpp"
#include "daemon/image_replay_cache.hpp"
#include "driver/gpu_link_bridge.hpp"
#include "host/vfs/vfs_cache.hpp"
#include <cstddef>
#include <cstdint>
#include <thread>

struct DaemonPchSlot {
    bool          valid         = false;
    uint32_t      compile_flags = 0;
    uint64_t      sig_lo        = 0;
    uint64_t      sig_hi        = 0;
    uint64_t      last_used     = 0;
    GpuPchContext ctx{};

    void release() {
        if (valid) {
            gpu_release_multi_pch(ctx);
            valid = false;
            compile_flags = 0;
            sig_lo = 0;
            sig_hi = 0;
            last_used = 0;
        }
    }
};

// Persistent GPU + Host State for Resident Daemon Mode
struct DaemonState {
    static constexpr size_t VFS_LRU_SLOTS      = 24;
    static constexpr size_t PCH_LRU_SLOTS      = 4;
    static constexpr size_t MANIFEST_LRU_SLOTS = 64;

    DaemonVfsCache    vfs_cache;
    DaemonVfsSnapshot vfs_snaps[VFS_LRU_SLOTS];
    DaemonPchSlot     pch_slots[PCH_LRU_SLOTS];
    uint64_t          lru_clock = 0;
    uint64_t          vfs_gen_clock = 0;
    uint64_t          manifest_gen_clock = 0;

    // Tracks which VFS + Multi-PCH states currently reside inside global g_pp_cache
    const char*       active_pp_vfs_data  = nullptr;
    uint32_t          active_pp_pch_count = 0;
    uint32_t          active_pp_pch_flags = 0;
    uint64_t          active_pp_pch_lo    = 0;
    uint64_t          active_pp_pch_hi    = 0;

    TokenStreamSoA    ts{};
    TuDesc*           d_tus = nullptr;
    size_t            d_tus_cap = 0;
    int8_t*           d_tu_pch_id = nullptr;
    size_t            d_pch_id_cap = 0;
    uint8_t*          h_pinned[2] = {nullptr, nullptr};
    size_t            h_pinned_cap = 0;
    bool              h_pinned_thp = false;
    size_t            stack_prepaid_vram = 0;
    std::thread       bg_init_thr;
    bool              cuda_ready = false;
    size_t            last_big_tus = 0;
    uint64_t          last_req_key_hash = 0;
    GpuDiagRec*       d_diag_recs = nullptr;
    uint32_t*         d_diag_cnt = nullptr;

    // Persistent In-VRAM Compile->Link Arena & External Object/Archive VRAM Cache
    VramLinkArena     link_arena;
    DaemonLinkCache   link_cache;

    // Pre-PP Compile Manifest LRU Table & Validated Request Generation (consumed by incremental link / replay)
    gpucc::manifest::CompileManifest        compile_manifests[MANIFEST_LRU_SLOTS];
    gpucc::manifest::CompileManifest*       last_manifest_slot = nullptr;
    gpucc::manifest::ValidatedCompileResult last_validated_compile;

    // Persistent Completed-Image Replay Cache (GPUCC_EXPERIMENTS=manifest,replay) + VFS slot generations
    gpucc::replay::ImageReplayCache image_replay_cache;
    uint64_t          vfs_slot_gen[VFS_LRU_SLOTS] = {};

    size_t vfs_slot_index(const DaemonVfsSnapshot* s) const {
        if (!s || s < &vfs_snaps[0] || s >= &vfs_snaps[VFS_LRU_SLOTS]) return VFS_LRU_SLOTS;
        return (size_t)(s - &vfs_snaps[0]);
    }
    uint64_t get_vfs_slot_gen(const DaemonVfsSnapshot* s) const {
        size_t idx = vfs_slot_index(s);
        return (idx < VFS_LRU_SLOTS) ? vfs_slot_gen[idx] : 0;
    }
    uint64_t bump_vfs_slot_gen(const DaemonVfsSnapshot* s) {
        size_t idx = vfs_slot_index(s);
        if (idx < VFS_LRU_SLOTS) {
            vfs_slot_gen[idx] = ++vfs_gen_clock;
            return vfs_slot_gen[idx];
        }
        return 0;
    }

    void clear_active_pp();
    bool active_pp_pch_matches(const char* vfs_data, uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi) const;
    void set_active_pp_pch(const char* vfs_data, uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi);

    DaemonVfsSnapshot* find_vfs_slot(uint64_t req_key_hash, const std::string& req_key);
    DaemonVfsSnapshot* pick_vfs_victim();

    DaemonPchSlot* find_pch_slot(uint32_t npchs, uint32_t cflags, uint64_t lo, uint64_t hi);
    DaemonPchSlot* pick_pch_victim();

    gpucc::manifest::CompileManifest* find_manifest_slot(uint64_t full_req_hash, const std::string& full_req_key);
    gpucc::manifest::CompileManifest* pick_manifest_slot(uint64_t full_req_hash, const std::string& full_req_key);

    void invalidate_vram_caches();
    void init_once();
    void start_init_async();
    void ensure_cuda_ready();
    void ensure_h_pinned();
    void release_big_gpu_pools_if_low_vram(size_t num_tus, uint64_t req_key_hash = 0);
    TuDesc* ensure_d_tus(size_t n);
    int8_t* ensure_d_pch_id(size_t n);
    GpuDiagArena ensure_diag_arena();
};
