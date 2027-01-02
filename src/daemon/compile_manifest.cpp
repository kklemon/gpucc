#include "daemon/compile_manifest.hpp"
#include "core/c_types.hpp"
#include "core/experiments.hpp"
#include "host/vfs/persistent_cache.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <errno.h>
#include <fcntl.h>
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
    last_used            = 0;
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
    for (const auto& s : opt.iquote_dirs)    { key.append("Q:"); key.append(s); key.push_back('\0'); }
    for (const auto& s : opt.isystem_dirs)   { key.append("S:"); key.append(s); key.push_back('\0'); }
    for (const auto& s : opt.idirafter_dirs) { key.append("A:"); key.append(s); key.push_back('\0'); }
    if (!opt.macro_ops.empty()) {
        for (const auto& op : opt.macro_ops) {
            key.append(op.is_undef ? "U:" : "D:");
            key.append(op.spec);
            key.push_back('\0');
        }
    } else {
        for (const auto& s : opt.defines)    { key.append("D:"); key.append(s); key.push_back('\0'); }
    }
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
        "GPUCC_NO_O3_FAST",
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
    if (!use_tu_cache || n == 0u || opt.dep_gen || opt.dep_only || opt.dump_pp || opt.dump_macros_dM) {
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
    // Fast Path 1: Validated Exact Repeat (Tier-1 VFS unchanged, or VFS LRU miss
    // with identical full stat hash + identical per-TU & per-PCH content closures!)
    // =========================================================================
    bool exact_vfs_unchanged = false;
    if (!vfs_report.uncertain_coverage &&
        prev.vfs_stat_hash != 0ULL &&
        prev.vfs_stat_hash == vfs_stat_hash)
    {
        if (vfs_tier1_hit &&
            prev.vfs_generation != 0ULL &&
            prev.vfs_generation == vfs_generation)
        {
            exact_vfs_unchanged = true;
        } else if (!vfs_tier1_hit &&
                   vfs_report.changed_file_indices.empty() &&
                   vfs_report.inotify_touched_paths.empty() &&
                   prev.pch_closure_sigs == cur_pch_closure_sigs &&
                   cur_tu_deps.size() == n &&
                   !env_truthy("GPUCC_NO_O3_FAST"))
        {
            bool all_deps_eq = true;
            for (uint32_t i = 0; i < n; i++) {
                if (cur_tu_deps[i].hash_lo == 0ULL || cur_tu_deps[i] != prev.tus[i].dep) {
                    all_deps_eq = false;
                    break;
                }
            }
            if (all_deps_eq) {
                exact_vfs_unchanged = true;
            }
        }
    }

    if (exact_vfs_unchanged)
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

namespace {

static constexpr uint32_t PMF_MAGIC   = 0x464D5047u; // "GPMF"
static constexpr uint32_t PMF_VERSION = 1u;

struct PmfHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_tus;
    uint32_t num_files;
    uint32_t num_dirs;
    uint32_t req_key_len;
    uint64_t total_file_size;
};

struct PmfFileMeta {
    uint64_t st_dev;
    uint64_t st_ino;
    int64_t  st_size;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    uint64_t content_hash;
    uint32_t path_len;
    uint32_t pad;
};

struct PmfDirMeta {
    uint64_t st_dev;
    uint64_t st_ino;
    int64_t  mtime_sec;
    int64_t  mtime_nsec;
    uint32_t path_len;
    uint8_t  exists;
    uint8_t  pad[3];
};

inline uint64_t pmf_content_hash64(const char* data, size_t len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        std::memcpy(&w, data + i, 8);
        h ^= w;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= (h >> 31);
    }
    for (; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

std::string make_pmf_filename(const std::string& full_req_key) {
    gpucc::cache::Sha256 ctx;
    ctx.init();
    static const char kDom[] = "GPUCC_PERSIST_MANIFEST_V1";
    ctx.update(kDom, sizeof(kDom) - 1);
    ctx.update_u64((uint64_t)full_req_key.size());
    ctx.update(full_req_key.data(), full_req_key.size());
    return "mf_" + gpucc::cache::to_hex(ctx.final()) + ".gmf";
}

bool pmf_write_all(int fd, const void* src, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < len) {
        ssize_t w = ::write(fd, p + done, len - done);
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += (size_t)w;
    }
    return true;
}

} // namespace

bool try_validate_persistent_manifest(
    const std::string& full_req_key,
    uint32_t expected_tus,
    std::vector<gpucc::tucache::TuDigest256>& out_digests)
{
    out_digests.clear();
    if (full_req_key.empty() || expected_tus == 0u) return false;
    if (!gpucc::cache::is_cache_enabled() || gpucc::cache::is_cold_cache()) return false;
    if (env_truthy("GPUCC_NO_TU_CACHE") || env_truthy("GPUCC_NO_O3_FAST") ||
        env_truthy("GPUCC_MANIFEST_FORCE_UNCERTAIN")) {
        return false;
    }
    if (gpucc::experiments::current_config().explicit_none) return false;

    std::string l1_dir = gpucc::cache::get_l1_cache_dir();
    if (l1_dir.empty()) return false;
    std::string fpath = l1_dir + "/" + make_pmf_filename(full_req_key);

    int fd = ::open(fpath.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat fst{};
    if (::fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) ||
        (uint64_t)fst.st_size < sizeof(PmfHeader) ||
        (uint64_t)fst.st_size > (16ULL << 20)) {
        ::close(fd);
        return false;
    }
    std::vector<uint8_t> buf((size_t)fst.st_size);
    bool rd_ok = gpucc::cache::pread_exact(fd, buf.data(), buf.size(), 0);
    ::close(fd);
    if (!rd_ok) return false;

    size_t pos = 0;
    auto read_pod = [&](auto& dst) -> bool {
        if (pos + sizeof(dst) > buf.size()) return false;
        std::memcpy(&dst, buf.data() + pos, sizeof(dst));
        pos += sizeof(dst);
        return true;
    };

    PmfHeader hdr{};
    if (!read_pod(hdr) ||
        hdr.magic != PMF_MAGIC ||
        hdr.version != PMF_VERSION ||
        hdr.num_tus != expected_tus ||
        hdr.req_key_len != full_req_key.size() ||
        hdr.total_file_size != (uint64_t)buf.size() ||
        hdr.num_files > 65536u || hdr.num_dirs > 16384u) {
        return false;
    }

    if (pos + hdr.req_key_len > buf.size() ||
        std::memcmp(buf.data() + pos, full_req_key.data(), hdr.req_key_len) != 0) {
        return false;
    }
    pos += hdr.req_key_len;

    size_t dig_bytes = (size_t)hdr.num_tus * sizeof(gpucc::tucache::TuDigest256);
    if (pos + dig_bytes > buf.size()) return false;
    out_digests.resize(hdr.num_tus);
    std::memcpy(out_digests.data(), buf.data() + pos, dig_bytes);
    pos += dig_bytes;

    // Validate all watched directories (detects newly created/removed shadowing headers)
    std::string tmp_path;
    tmp_path.reserve(512);
    for (uint32_t i = 0; i < hdr.num_dirs; i++) {
        PmfDirMeta dm{};
        if (!read_pod(dm) || dm.path_len == 0u || pos + dm.path_len > buf.size()) return false;
        tmp_path.assign(reinterpret_cast<const char*>(buf.data() + pos), dm.path_len);
        pos += dm.path_len;
        struct stat st{};
        bool ex = (::stat(tmp_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode));
        if (ex != (dm.exists != 0u)) return false;
        if (ex) {
            if ((uint64_t)st.st_dev != dm.st_dev ||
                (uint64_t)st.st_ino != dm.st_ino ||
                (int64_t)st.st_mtim.tv_sec != dm.mtime_sec ||
                (int64_t)st.st_mtim.tv_nsec != dm.mtime_nsec) {
                return false;
            }
        }
    }

    // Validate all tracked files (dev/ino/size/mtime + content_hash for recently-modified files!)
    const int64_t now_sec = (int64_t)::time(nullptr);
    std::vector<char> cbuf;
    for (uint32_t i = 0; i < hdr.num_files; i++) {
        PmfFileMeta fm{};
        if (!read_pod(fm) || fm.path_len == 0u || pos + fm.path_len > buf.size()) return false;
        tmp_path.assign(reinterpret_cast<const char*>(buf.data() + pos), fm.path_len);
        pos += fm.path_len;
        struct stat st{};
        if (::stat(tmp_path.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) return false;
        if ((uint64_t)st.st_dev != fm.st_dev ||
            (uint64_t)st.st_ino != fm.st_ino ||
            (int64_t)st.st_size != fm.st_size ||
            (int64_t)st.st_mtim.tv_sec != fm.mtime_sec ||
            (int64_t)st.st_mtim.tv_nsec != fm.mtime_nsec) {
            return false;
        }
        // Immunity against sub-tick same-size in-place edits when no inotify watcher was active!
        if (fm.mtime_sec >= now_sec - 2 && fm.mtime_sec <= now_sec + 2) {
            if (fm.content_hash == 0ULL || fm.st_size < 0 || fm.st_size > (16LL << 20)) return false;
            int cfd = ::open(tmp_path.c_str(), O_RDONLY | O_CLOEXEC);
            if (cfd < 0) return false;
            cbuf.resize((size_t)fm.st_size);
            bool cok = (fm.st_size == 0) || gpucc::cache::pread_exact(cfd, cbuf.data(), (size_t)fm.st_size, 0);
            ::close(cfd);
            if (!cok) return false;
            if (pmf_content_hash64(cbuf.data(), cbuf.size()) != fm.content_hash) return false;
        }
    }

    return (pos == buf.size());
}

void save_persistent_manifest(
    const std::string& full_req_key,
    const std::vector<VfsTrackedFile>& tracked_files,
    const std::vector<VfsTrackedDir>& tracked_dirs,
    const std::vector<gpucc::tucache::TuDigest256>& ordered_digests,
    bool any_volatile_builtin)
{
    if (any_volatile_builtin || full_req_key.empty() || ordered_digests.empty() || tracked_files.empty()) return;
    if (!gpucc::cache::is_cache_enabled() || env_truthy("GPUCC_NO_TU_CACHE") || env_truthy("GPUCC_NO_O3_FAST")) return;
    if (gpucc::experiments::current_config().explicit_none) return;
    // Reject only volatile time builtins (__DATE__/__TIME__/__TIMESTAMP__); macro-computed
    // #include directives are 100% deterministic on exact-repeat when all files, dirs & -D flags match!
    for (const auto& f : tracked_files) {
        if (f.has_volatile_builtin) return;
    }

    std::string l1_dir = gpucc::cache::get_l1_cache_dir();
    if (l1_dir.empty() || !gpucc::cache::ensure_dir_exists(l1_dir)) return;

    std::vector<uint8_t> out;
    out.reserve(sizeof(PmfHeader) + full_req_key.size() +
                ordered_digests.size() * sizeof(gpucc::tucache::TuDigest256) +
                tracked_files.size() * 96u + tracked_dirs.size() * 64u);
    auto append_raw = [&](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        out.insert(out.end(), b, b + n);
    };

    PmfHeader hdr{};
    hdr.magic       = PMF_MAGIC;
    hdr.version     = PMF_VERSION;
    hdr.num_tus     = (uint32_t)ordered_digests.size();
    hdr.num_files   = (uint32_t)tracked_files.size();
    hdr.num_dirs    = (uint32_t)tracked_dirs.size();
    hdr.req_key_len = (uint32_t)full_req_key.size();
    append_raw(&hdr, sizeof(hdr));
    append_raw(full_req_key.data(), full_req_key.size());
    append_raw(ordered_digests.data(), ordered_digests.size() * sizeof(gpucc::tucache::TuDigest256));

    for (const auto& d : tracked_dirs) {
        PmfDirMeta dm{};
        dm.st_dev     = (uint64_t)d.st_dev;
        dm.st_ino     = (uint64_t)d.st_ino;
        dm.mtime_sec  = (int64_t)d.mtime_sec;
        dm.mtime_nsec = (int64_t)d.mtime_nsec;
        dm.path_len   = (uint32_t)d.path.size();
        dm.exists     = d.exists ? 1u : 0u;
        append_raw(&dm, sizeof(dm));
        append_raw(d.path.data(), d.path.size());
    }
    for (const auto& f : tracked_files) {
        PmfFileMeta fm{};
        fm.st_dev       = (uint64_t)f.st_dev;
        fm.st_ino       = (uint64_t)f.st_ino;
        fm.st_size      = (int64_t)f.st_size;
        fm.mtime_sec    = (int64_t)f.mtime_sec;
        fm.mtime_nsec   = (int64_t)f.mtime_nsec;
        fm.content_hash = f.content_hash;
        fm.path_len     = (uint32_t)f.path.size();
        append_raw(&fm, sizeof(fm));
        append_raw(f.path.data(), f.path.size());
    }

    hdr.total_file_size = (uint64_t)out.size();
    std::memcpy(out.data(), &hdr, sizeof(hdr));

    std::string fname   = make_pmf_filename(full_req_key);
    std::string final_p = l1_dir + "/" + fname;
    static std::atomic<uint64_t> s_pmf_seq{0};
    uint64_t seq = s_pmf_seq.fetch_add(1, std::memory_order_relaxed);
    std::string tmp_p = l1_dir + "/.tmp." + fname + "." +
                        std::to_string((long long)::getpid()) + "." +
                        std::to_string((unsigned long long)seq);
    int fd = ::open(tmp_p.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return;
    bool ok = pmf_write_all(fd, out.data(), out.size());
    if (::close(fd) != 0) ok = false;
    if (ok) {
        if (::rename(tmp_p.c_str(), final_p.c_str()) != 0) ::unlink(tmp_p.c_str());
    } else {
        ::unlink(tmp_p.c_str());
    }
}

} // namespace manifest
} // namespace gpucc
