#pragma once
#include "driver/cli.hpp"
#include "driver/tu_elf_cache.hpp"
#include "host/vfs/vfs_cache.hpp"
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace gpucc {
namespace manifest {

enum class ManifestMode : uint8_t {
    Off    = 0,
    Shadow = 1,
    Active = 2,
};

enum class ManifestFallbackReason : uint8_t {
    None             = 0,
    Disabled         = 1,
    UnsupportedMode  = 2,
    NoPriorManifest  = 3,
    EnvMismatch      = 4,
    InputListChanged = 5,
    VolatileBuiltin  = 6,
    CrossTuOpt       = 7,
    VfsChanged       = 8,
    VfsUncertain     = 9,
    CacheEvicted     = 10,
    DiagPresent      = 11,
    PartialFallback  = 12,
    Count            = 13,
};

ManifestMode get_manifest_mode();
const char* manifest_mode_name(ManifestMode m);
const char* manifest_fallback_name(ManifestFallbackReason r);

struct ManifestTuRecord {
    uint32_t                    orig_idx   = 0;
    std::string                 input_path;
    int8_t                      pch_id     = -1;
    PchClosureSig               pch_sig{};
    TuDepInfo                   dep{};
    gpucc::tucache::TuDigest256 digest{};
    uint32_t                    tok_count  = 0;
    uint32_t                    func_count = 0;
    uint32_t                    text_size  = 0;
    uint32_t                    pp_bytes   = 0;
    uint8_t                     origin     = 0;
};

struct ManifestRunCounters {
    uint32_t               requested          = 0;
    uint32_t               dirty              = 0;
    uint32_t               preprocessed       = 0;
    uint32_t               pp_visits          = 0;
    uint32_t               compiled           = 0;
    uint32_t               reused             = 0;
    uint32_t               shadow_checked     = 0;
    uint32_t               shadow_false_hits  = 0;
    uint32_t               shadow_missed_opps = 0;
    bool                   exact_hit          = false;
    bool                   partial_hit        = false;
    ManifestFallbackReason fallback           = ManifestFallbackReason::None;
};

// Persistent last-successful compile manifest attached to DaemonState.
// NEVER holds raw VRAM/host slab pointers; stores only 256-bit digests and reacquires
// an owning TuCacheLease on reuse!
struct CompileManifest {
    bool                                     valid                = false;
    uint64_t                                 generation           = 0;
    uint64_t                                 last_used            = 0;
    std::string                              env_key;
    std::string                              full_req_key;
    uint64_t                                 full_req_hash        = 0;
    uint64_t                                 vfs_stat_hash        = 0;
    uint64_t                                 vfs_generation       = 0;
    uint64_t                                 tu_cache_gen_at_save = 0;
    bool                                     any_volatile_builtin = false;
    bool                                     had_any_diagnostics  = false;
    std::vector<ManifestTuRecord>            tus;
    std::vector<gpucc::tucache::TuDigest256> ordered_digests;
    std::vector<PchClosureSig>               pch_closure_sigs;

    // Cumulative daemon-lifetime telemetry
    uint64_t total_exact_hits        = 0;
    uint64_t total_partial_hits      = 0;
    uint64_t total_shadow_runs       = 0;
    uint64_t total_shadow_false_hits = 0;
    std::array<uint64_t, (size_t)ManifestFallbackReason::Count> fallback_counts{};

    void invalidate();
    void record_fallback(ManifestFallbackReason r);
};

// Validated compile output contract published on DaemonState for Agent C
// (image replay & incremental kernel linker).
struct ValidatedCompileResult {
    bool                                     valid                 = false;
    uint64_t                                 request_generation    = 0;
    uint64_t                                 request_identity_hash = 0;
    uint64_t                                 vfs_generation        = 0;
    bool                                     exact_manifest_hit    = false;
    std::vector<uint32_t>                    dirty_tu_indices;
    std::vector<gpucc::tucache::TuDigest256> ordered_tu_digests;
    gpucc::tucache::TuCacheLease             owned_obj_lease;

    void invalidate();
};

struct ManifestPlan {
    bool                         exact_hit           = false;
    bool                         partial_hit         = false;
    bool                         cross_tu_opt_active = false;
    ManifestFallbackReason       fallback            = ManifestFallbackReason::None;
    std::vector<uint32_t>        clean_tu_indices;
    std::vector<uint32_t>        dirty_tu_indices;
    gpucc::tucache::TuCacheLease clean_lease; // 1-to-1 with clean_tu_indices (or all N on exact_hit)

    // Stage 1 shadow validation predictions (indexed by original input index [0..N-1])
    std::vector<uint8_t>                     shadow_pred_hit;
    std::vector<gpucc::tucache::TuDigest256> shadow_pred_digest;
};

// Build canonical manifest environment key (ABI version, cwd, target/compile flags,
// defines, includes, force-includes, PCH settings, and codegen-affecting env vars).
std::string build_manifest_env_key(
    const CliOpts& opt,
    bool enable_pch,
    uint32_t max_pchs);

// Build full ordered request key (env_key + exact ordered input paths for __GPUCC_STEM__ & link order).
std::string build_manifest_request_key(
    const std::string& env_key,
    const std::vector<std::string>& inputs);

// Plan pre-PP manifest reuse (exact repeat, partial dirty-set, shadow prediction, or safe fallback).
ManifestPlan plan_compile_manifest(
    ManifestMode mode,
    const CompileManifest& prev,
    const CliOpts& opt,
    const std::string& cur_env_key,
    const std::string& cur_full_req_key,
    bool vfs_tier1_hit,
    uint64_t vfs_stat_hash,
    uint64_t vfs_generation,
    const VfsValidationReport& vfs_report,
    const MultiPchPlan& cur_pch_plan,
    const std::vector<PchClosureSig>& cur_pch_closure_sigs,
    const std::vector<TuDepInfo>& cur_tu_deps,
    bool use_tu_cache,
    bool allow_partial_reuse);

// Publish a newly validated manifest + Agent-C ValidatedCompileResult after a 100% successful compile.
void publish_compile_manifest(
    CompileManifest& manifest,
    ValidatedCompileResult& out_validated,
    const std::string& env_key,
    const std::string& full_req_key,
    uint64_t full_req_hash,
    uint64_t vfs_stat_hash,
    uint64_t vfs_generation,
    bool exact_manifest_hit,
    bool had_any_diagnostics,
    const std::vector<uint32_t>& dirty_tu_indices,
    const std::vector<ManifestTuRecord>& records,
    const std::vector<PchClosureSig>& pch_closure_sigs,
    const gpucc::tucache::TuCacheLease* optional_lease = nullptr);

// Persistent pre-VFS disk-mode compile manifest (/dev/shm L1 cache) for cross-daemon instant repeats.
// Validates every tracked file (dev/ino/size/mtime + content_hash for recently-modified files) and
// every watched include directory before touching VFS or GPU!
bool try_validate_persistent_manifest(
    const std::string& full_req_key,
    uint32_t expected_tus,
    std::vector<gpucc::tucache::TuDigest256>& out_digests);

void save_persistent_manifest(
    const std::string& full_req_key,
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>& tracked_dirs,
    const std::vector<gpucc::tucache::TuDigest256>& ordered_digests,
    bool any_volatile_builtin);

} // namespace manifest
} // namespace gpucc
