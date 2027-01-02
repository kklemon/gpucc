#include "daemon/compile_manifest.hpp"
#include "core/c_types.hpp"
#include "core/experiments.hpp"
#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>

namespace gpucc {
namespace manifest {

namespace {

static constexpr uint32_t MANIFEST_ABI_VERSION = 1u;

std::string get_compiler_abi_tag() {
    static std::string tag = []() {
        uint64_t exe_size = 0, m_sec = 0, m_nsec = 0;
        char exe[4096];
        ssize_t n = ::readlink("/proc/self/exe", exe, sizeof(exe) - 1);
        if (n > 0) {
            exe[n] = '\0';
            struct stat st{};
            if (::stat(exe, &st) == 0) {
                exe_size = (uint64_t)st.st_size;
                m_sec    = (uint64_t)st.st_mtim.tv_sec;
                m_nsec   = (uint64_t)st.st_mtim.tv_nsec;
            }
        }
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099511628211ULL; };
        mix(MANIFEST_ABI_VERSION);
        mix(sizeof(TuEnv));
        mix(sizeof(TypeRec));
        mix(sizeof(FieldRec));
        mix(sizeof(FuncParamRec));
        mix(sizeof(SymRec));
        mix(sizeof(RelocRec));
        mix(sizeof(CustomSecRec));
        mix(sizeof(CustomDataItem));
        mix(sizeof(FuncJob));
        mix(exe_size);
        mix(m_sec);
        mix(m_nsec);
        char buf[64];
        std::snprintf(buf, sizeof(buf), "MABI%u:%016llx",
                      MANIFEST_ABI_VERSION, (unsigned long long)h);
        return std::string(buf);
    }();
    return tag;
}

bool env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

} // namespace

ManifestMode get_manifest_mode() {
    const auto cfg = gpucc::experiments::current_config();
    if (cfg.explicit_none) {
        return ManifestMode::Off;
    }
    if (gpucc::experiments::env_flag_enabled("GPUCC_MANIFEST_SHADOW")) {
        return ManifestMode::Shadow;
    }
    if (cfg.has(gpucc::experiments::Experiment::Manifest)) {
        return ManifestMode::Active;
    }
    return ManifestMode::Off;
}

const char* manifest_mode_name(ManifestMode m) {
    switch (m) {
        case ManifestMode::Off:    return "off";
        case ManifestMode::Shadow: return "shadow";
        case ManifestMode::Active: return "active";
    }
    return "off";
}

const char* manifest_fallback_name(ManifestFallbackReason r) {
    switch (r) {
        case ManifestFallbackReason::None:             return "none";
        case ManifestFallbackReason::Disabled:         return "disabled";
        case ManifestFallbackReason::UnsupportedMode:  return "unsupported_mode";
        case ManifestFallbackReason::NoPriorManifest:  return "no_prior_manifest";
        case ManifestFallbackReason::EnvMismatch:      return "env_mismatch";
        case ManifestFallbackReason::InputListChanged: return "input_list_changed";
        case ManifestFallbackReason::VolatileBuiltin:  return "volatile_builtin";
        case ManifestFallbackReason::CrossTuOpt:       return "cross_tu_opt";
        case ManifestFallbackReason::VfsChanged:       return "vfs_changed";
        case ManifestFallbackReason::VfsUncertain:     return "vfs_uncertain";
        case ManifestFallbackReason::CacheEvicted:     return "cache_evicted";
        case ManifestFallbackReason::DiagPresent:      return "diag_present";
        case ManifestFallbackReason::PartialFallback:  return "partial_fallback";
        case ManifestFallbackReason::Count:            break;
    }
    return "unknown";
}

void CompileManifest::invalidate() {
    valid                = false;
    env_key.clear();
    full_req_key.clear();
    full_req_hash        = 0;
    vfs_stat_hash        = 0;
    vfs_generation       = 0;
    tu_cache_gen_at_save = 0;
    any_volatile_builtin = false;
    had_any_diagnostics  = false;
    tus.clear();
    ordered_digests.clear();
    pch_closure_sigs.clear();
}

void CompileManifest::record_fallback(ManifestFallbackReason r) {
    size_t idx = (size_t)r;
    if (idx < fallback_counts.size()) {
        fallback_counts[idx]++;
    }
}

void ValidatedCompileResult::invalidate() {
    valid                 = false;
    request_generation    = 0;
    request_identity_hash = 0;
    vfs_generation        = 0;
    exact_manifest_hit    = false;
    dirty_tu_indices.clear();
    ordered_tu_digests.clear();
    owned_obj_lease.reset();
}

std::string build_manifest_env_key(
    const CliOpts& opt,
    bool enable_pch,
    uint32_t max_pchs)
{
    char cwdbuf[4096];
    std::string cwd = ::getcwd(cwdbuf, sizeof(cwdbuf)) ? cwdbuf : ".";

    std::string key;
    key.reserve(1024);
    key.append(get_compiler_abi_tag()); key.push_back('\0');
    key.append(cwd); key.push_back('\0');
    key.append(std::to_string(opt.compile_flags)); key.push_back('\0');
    key.push_back(opt.is_c11 ? '1' : '0');
    key.push_back(opt.nostdinc ? '1' : '0');
    key.push_back(enable_pch ? 'P' : 'N');
    key.push_back('\0');
    key.append(std::to_string(max_pchs)); key.push_back('\0');
    key.append(opt.builtin_inc); key.push_back('\0');
    if (cf_opt_level(opt.compile_flags) >= 2u) {
        // Under -O2/-O3 cross-TU optimization, wave batching can affect cross-TU inlining
        key.append("B:"); key.append(std::to_string(opt.batch_size)); key.push_back('\0');
    }
    for (const auto& s : opt.inc_dirs)       { key.append("I:"); key.append(s); key.push_back('\0'); }
    for (const auto& s : opt.defines)        { key.append("D:"); key.append(s); key.push_back('\0'); }
    for (const auto& s : opt.force_includes) { key.append("F:"); key.append(s); key.push_back('\0'); }

    // Include codegen / PCH / assembler env variables that can affect emitted object bytes
    static const char* const kRelevantEnvs[] = {
        "GPUCC_NO_PCH",
        "GPUCC_NO_COMP_PCH",
        "GPUCC_PCH_MAX_MB",
        "GPUCC_PCH_MAX_ANCHORS",
        "GPUCC_NO_LEAN",
        "GPUCC_ENABLE_LEAN",
        "GPUCC_DUAL_LEAN",
        "GPUCC_DUAL_LEAN_TOKS",
        "GPUCC_LEAN_LPW",
        "GPUCC_NO_ICF",
        "GPUCC_NO_PAR_SPLIT",
        "GPUCC_NO_INPROC_ASM",
        "GPUCC_NO_MINIGAS_CACHE",
        "GPUCC_NO_TAIL_SCHED",
    };
    for (const char* ek : kRelevantEnvs) {
        if (const char* ev = std::getenv(ek)) {
            key.append("E:");
            key.append(ek);
            key.push_back('=');
            key.append(ev);
            key.push_back('\0');
        }
    }
    key.append("EXP:");
    key.append(gpucc::experiments::current_config().to_canonical_string());
    key.push_back('\0');
    return key;
}

std::string build_manifest_request_key(
    const std::string& env_key,
    const std::vector<std::string>& inputs)
{
    std::string req;
    req.reserve(env_key.size() + inputs.size() * 64u + 32u);
    req.append(env_key);
    req.append("N:");
    req.append(std::to_string(inputs.size()));
    req.push_back('\0');
    for (const auto& inp : inputs) {
        req.append(inp);
        req.push_back('\0');
    }
    return req;
}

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
    bool allow_partial_reuse)
{
    ManifestPlan plan;
    const uint32_t n = (uint32_t)opt.inputs.size();
    plan.cross_tu_opt_active = (cf_opt_level(opt.compile_flags) >= 2u && n > 1u);

    auto mark_all_dirty = [&](ManifestFallbackReason reason) -> ManifestPlan {
        plan.exact_hit   = false;
        plan.partial_hit = false;
        plan.fallback    = reason;
        plan.clean_tu_indices.clear();
        plan.clean_lease.reset();
        plan.dirty_tu_indices.resize(n);
        for (uint32_t i = 0; i < n; i++) plan.dirty_tu_indices[i] = i;
        return plan;
    };

    if (mode == ManifestMode::Off) {
        return mark_all_dirty(ManifestFallbackReason::Disabled);
    }
    if (!use_tu_cache || n == 0u) {
        return mark_all_dirty(ManifestFallbackReason::UnsupportedMode);
    }
    if (!prev.valid) {
        return mark_all_dirty(ManifestFallbackReason::NoPriorManifest);
    }
    if (prev.had_any_diagnostics) {
        return mark_all_dirty(ManifestFallbackReason::DiagPresent);
    }
    if (prev.env_key != cur_env_key) {
        return mark_all_dirty(ManifestFallbackReason::EnvMismatch);
    }
    if (prev.full_req_key != cur_full_req_key || prev.tus.size() != n || prev.ordered_digests.size() != n) {
        return mark_all_dirty(ManifestFallbackReason::InputListChanged);
    }

    // Check explicit forced uncertain watcher coverage (for regression testing conservative fallback)
    const bool force_uncertain = env_truthy("GPUCC_MANIFEST_FORCE_UNCERTAIN");
    if (force_uncertain) {
        return mark_all_dirty(ManifestFallbackReason::VfsUncertain);
    }

    // =========================================================================
    // Fast Path 1: Validated Exact Repeat (Tier-1 VFS unchanged!)
    // =========================================================================
    if (vfs_tier1_hit &&
        !vfs_report.uncertain_coverage &&
        prev.vfs_stat_hash != 0ULL &&
        prev.vfs_stat_hash == vfs_stat_hash &&
        prev.vfs_generation != 0ULL &&
        prev.vfs_generation == vfs_generation)
    {
        if (prev.any_volatile_builtin) {
            return mark_all_dirty(ManifestFallbackReason::VolatileBuiltin);
        }

        gpucc::tucache::TuCacheLease lease;
        std::vector<uint8_t> hit_mask;
        uint32_t n_hits = gpucc::tucache::acquire_tu_cache_lease(
            prev.ordered_digests, /*allow_persistent_load=*/true, lease, &hit_mask);

        if (n_hits == n) {
            if (mode == ManifestMode::Shadow) {
                plan.shadow_pred_hit.assign(n, 1u);
                plan.shadow_pred_digest = prev.ordered_digests;
                plan.fallback = ManifestFallbackReason::None;
                plan.dirty_tu_indices.resize(n);
                for (uint32_t i = 0; i < n; i++) plan.dirty_tu_indices[i] = i;
                return plan;
            }
            plan.exact_hit = true;
            plan.fallback  = ManifestFallbackReason::None;
            plan.clean_tu_indices.resize(n);
            for (uint32_t i = 0; i < n; i++) plan.clean_tu_indices[i] = i;
            plan.clean_lease = std::move(lease);
            return plan;
        }

        // Some entries were evicted from VRAM & could not be reloaded -> safe fallback!
        return mark_all_dirty(ManifestFallbackReason::CacheEvicted);
    }

    // =========================================================================
    // Fast Path 2: Incremental Edit -> Per-TU Dependency & Per-PCH-Closure Filter
    // =========================================================================
    if (plan.cross_tu_opt_active) {
        // Under -O2/-O3 cross-TU optimization, editing ANY TU (e.g. a callee) can change
        // codegen in caller TUs in the same wave -> rebuild whole wave conservatively!
        return mark_all_dirty(ManifestFallbackReason::CrossTuOpt);
    }
    if (!allow_partial_reuse || cur_tu_deps.size() != n) {
        return mark_all_dirty(ManifestFallbackReason::VfsChanged);
    }

    std::vector<uint32_t> cand_clean;
    std::vector<gpucc::tucache::TuDigest256> cand_digests;
    std::vector<uint32_t> dirty;
    cand_clean.reserve(n);
    cand_digests.reserve(n);
    dirty.reserve(n);

    for (uint32_t i = 0; i < n; i++) {
        const ManifestTuRecord& old_rec = prev.tus[i];
        const TuDepInfo& cur_dep        = cur_tu_deps[i];
        bool is_clean = true;
        if (cur_dep.has_volatile_builtin || old_rec.dep.has_volatile_builtin) {
            is_clean = false;
        } else if (cur_dep.has_dynamic_include || old_rec.dep.has_dynamic_include) {
            // Macro-computed #include cannot be statically tracked across edits
            is_clean = false;
        } else if (cur_dep.hash_lo == 0ULL || cur_dep != old_rec.dep) {
            is_clean = false;
        } else {
            // Check slot-independent per-PCH-closure signature!
            int8_t cur_pid = (i < cur_pch_plan.tu_pch_id.size()) ? cur_pch_plan.tu_pch_id[i] : int8_t(-1);
            int8_t old_pid = old_rec.pch_id;
            if (cur_pid < 0 && old_pid < 0) {
                // Both non-PCH -> clean!
            } else if (cur_pid >= 0 && old_pid >= 0 &&
                       (size_t)cur_pid < cur_pch_closure_sigs.size() &&
                       cur_pch_closure_sigs[(size_t)cur_pid] == old_rec.pch_sig) {
                // Identical PCH closure (even if slot numbering changed!) -> clean!
            } else {
                is_clean = false;
            }
        }

        if (is_clean) {
            cand_clean.push_back(i);
            cand_digests.push_back(old_rec.digest);
        } else {
            dirty.push_back(i);
        }
    }

    if (cand_clean.empty()) {
        return mark_all_dirty(ManifestFallbackReason::VfsChanged);
    }

    gpucc::tucache::TuCacheLease raw_lease;
    std::vector<uint8_t> hit_mask;
    uint32_t n_hits = gpucc::tucache::acquire_tu_cache_lease(
        cand_digests, /*allow_persistent_load=*/true, raw_lease, &hit_mask);

    if (n_hits == 0u) {
        return mark_all_dirty(ManifestFallbackReason::CacheEvicted);
    }

    // Compact lease to only entries that actually hit; promote any evicted clean TU to dirty!
    gpucc::tucache::TuCacheLease compacted;
    compacted.generation   = raw_lease.generation;
    compacted.pinned_slabs = std::move(raw_lease.pinned_slabs);
    compacted.entries.reserve(n_hits);

    std::vector<uint32_t> final_clean;
    final_clean.reserve(n_hits);
    for (size_t k = 0; k < cand_clean.size(); k++) {
        if (hit_mask[k]) {
            final_clean.push_back(cand_clean[k]);
            compacted.entries.push_back(raw_lease.entries[k]);
        } else {
            dirty.push_back(cand_clean[k]);
        }
    }
    std::sort(dirty.begin(), dirty.end());

    if (mode == ManifestMode::Shadow) {
        plan.shadow_pred_hit.assign(n, 0u);
        plan.shadow_pred_digest.resize(n);
        for (size_t k = 0; k < final_clean.size(); k++) {
            uint32_t oi = final_clean[k];
            plan.shadow_pred_hit[oi]    = 1u;
            plan.shadow_pred_digest[oi] = prev.ordered_digests[oi];
        }
        plan.fallback = ManifestFallbackReason::None;
        plan.dirty_tu_indices.resize(n);
        for (uint32_t i = 0; i < n; i++) plan.dirty_tu_indices[i] = i;
        return plan;
    }

    if (dirty.empty() && final_clean.size() == n) {
        // Every single TU's transitive closure + PCH closure is unchanged despite a VFS rescan
        // (e.g. an unrelated file in a watched directory was modified)!
        plan.exact_hit        = true;
        plan.fallback         = ManifestFallbackReason::None;
        plan.clean_tu_indices = std::move(final_clean);
        plan.clean_lease      = std::move(compacted);
        return plan;
    }

    plan.partial_hit      = true;
    plan.fallback         = ManifestFallbackReason::None;
    plan.clean_tu_indices = std::move(final_clean);
    plan.dirty_tu_indices = std::move(dirty);
    plan.clean_lease      = std::move(compacted);
    return plan;
}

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
    const gpucc::tucache::TuCacheLease* optional_lease)
{
    const uint64_t next_gen = manifest.generation + 1ULL;
    manifest.generation           = next_gen;
    manifest.valid                = !had_any_diagnostics && !records.empty();
    manifest.env_key              = env_key;
    manifest.full_req_key         = full_req_key;
    manifest.full_req_hash        = full_req_hash;
    manifest.vfs_stat_hash        = vfs_stat_hash;
    manifest.vfs_generation       = vfs_generation;
    manifest.tu_cache_gen_at_save = gpucc::tucache::current_tu_cache_generation();
    manifest.had_any_diagnostics  = had_any_diagnostics;
    manifest.tus                  = records;
    manifest.pch_closure_sigs     = pch_closure_sigs;

    bool any_vol = false;
    manifest.ordered_digests.resize(records.size());
    for (size_t i = 0; i < records.size(); i++) {
        manifest.ordered_digests[i] = records[i].digest;
        if (records[i].dep.has_volatile_builtin) any_vol = true;
    }
    manifest.any_volatile_builtin = any_vol;

    out_validated.valid                 = manifest.valid;
    out_validated.request_generation    = next_gen;
    out_validated.request_identity_hash = full_req_hash;
    out_validated.vfs_generation        = vfs_generation;
    out_validated.exact_manifest_hit    = exact_manifest_hit;
    out_validated.dirty_tu_indices      = dirty_tu_indices;
    out_validated.ordered_tu_digests    = manifest.ordered_digests;
    out_validated.owned_obj_lease.reset();
    if (optional_lease != nullptr) {
        out_validated.owned_obj_lease = *optional_lease;
    }
}

} // namespace manifest
} // namespace gpucc
