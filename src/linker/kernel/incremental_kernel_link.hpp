#pragma once
#include "linker/kernel/fast_bzimage.hpp"
#include "linker/kernel/gpu_kernel_link.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <vector>

namespace gpucc::klink {

// ============================================================
// Persistent Incremental Kernel Linker (Section 3.3, GPUCC_EXPERIMENTS=patch)
// ============================================================

struct RetainedSecRecord {
    uint32_t sec_idx = 0;
    std::string name;
    uint32_t sh_type = 0;
    uint64_t sh_flags = 0;
    uint64_t size = 0;
    uint64_t align = 1;
    bool discarded = false;
    int32_t out_sec_idx = -1;
    uint64_t out_vma = 0;
    uint64_t out_file_off = 0;
    bool out_is_nobits = false;
    bool out_is_skipped = false;
};

struct RetainedObjRecord {
    std::string name;
    bool whole_archive = true;
    int group_id = -1;
    bool included = false;

    size_t obj_size = 0;
    uint64_t obj_hash_lo = 0;
    uint64_t obj_hash_hi = 0;
    size_t rela_count = 0;
    bool has_input_build_id = false;
    bool touches_sorttable = false;

    uint32_t global_defs_count = 0;
    uint64_t global_defs_hash_lo = 0;
    uint64_t global_defs_hash_hi = 0;

    uint32_t ksym_cands_count = 0;
    uint64_t ksym_cands_hash_lo = 0;
    uint64_t ksym_cands_hash_hi = 0;

    std::vector<RetainedSecRecord> alloc_secs;
};

struct IncrementalLinkPlan {
    bool valid = false;
    uint64_t generation = 0;

    // Link options fingerprint
    uint64_t lds_hash_lo = 0;
    uint64_t lds_hash_hi = 0;
    uint64_t max_page_size = 0;
    bool is_pie = false;
    bool build_id_sha1 = true;
    bool enable_kallsyms = true;
    bool kallsyms_all_symbols = false;
    TriState kallsyms_absolute_percpu = TriState::Auto;
    bool enable_sorttable = true;
    bool emit_symtab = false;
    bool strip_debug = false;
    bool strip_all = false;
    bool do_kallsyms = false;
    bool has_lazy_archives = false;

    uint32_t included_obj_count = 0;
    size_t total_r_hint = 0;
    bool has_synthesized_build_id = false;
    uint64_t build_id_file_off = 0;

    uint64_t entry_vaddr = 0;
    uint64_t load_img_end = 0;
    uint64_t total_elf_size = 0;

    std::vector<RetainedObjRecord> objs;
    std::unordered_map<std::string, uint64_t> global_sym_vma;
    std::vector<KernelLinkResult::OutSecInfo> out_sections;
    std::unordered_map<std::string, uint64_t> exported_symbols;

    // Immutable base output bytes + CoW reflink fds (never mutated in place before commit!)
    std::vector<uint8_t> base_vmlinux;
    int base_vmlinux_fd = -1;
    dev_t base_vmlinux_dev = 0;

    bool has_bzimage = false;
    BzImagePackedLayout bz_layout;
    int base_bzimage_fd = -1;
    dev_t base_bzimage_dev = 0;

    IncrementalLinkPlan() = default;
    ~IncrementalLinkPlan();
    IncrementalLinkPlan(const IncrementalLinkPlan&) = delete;
    IncrementalLinkPlan& operator=(const IncrementalLinkPlan&) = delete;
    IncrementalLinkPlan(IncrementalLinkPlan&& o) noexcept;
    IncrementalLinkPlan& operator=(IncrementalLinkPlan&& o) noexcept;

    void release_fds();
    void clear();
};

enum class PatchOutcome : uint8_t {
    Patched = 0,     // Fixed-layout incremental patch succeeded & published!
    Fallback = 1,    // Safely fell back to full GPU linker (see fallback_reason)
    LinkError = 2,   // Real link/ELF/undefined-symbol/output error (do not fallback, preserve base plan!)
};

struct IncrementalPatchReport {
    PatchOutcome outcome = PatchOutcome::Fallback;
    std::string fallback_reason;
    uint32_t dirty_objs = 0;
    uint32_t dirty_sections = 0;
    uint32_t relocs_applied = 0;
    uint64_t bytes_patched = 0;
    uint32_t crc_blocks_rebuilt = 0;
    uint64_t bytes_cloned = 0;
    uint64_t bytes_copied = 0;
    double detect_ms = 0.0;
    double patch_ms = 0.0;
    double publish_ms = 0.0;
    double total_ms = 0.0;
};

struct IncrementalLinkStats {
    uint64_t patch_hits = 0;
    uint64_t full_fallbacks = 0;
    uint64_t link_errors = 0;
    uint64_t total_dirty_objs = 0;
    uint64_t total_bytes_patched = 0;
    uint64_t total_crc_blocks_rebuilt = 0;
    std::unordered_map<std::string, uint64_t> fallbacks_by_reason;
};

// Shared hash helper used by both gpu_kernel_link.cu and incremental_kernel_link.cpp
void klink_hash_bytes_128(const uint8_t* p, size_t sz, uint64_t& lo, uint64_t& hi);
void klink_hash_lds_128(const KernelLinkOptions& opts, uint64_t& lo, uint64_t& hi, bool& ok);
std::vector<uint8_t> klink_make_build_id_note(size_t num_objs, size_t num_relas, uint64_t seed);

// Persistent daemon/process-level incremental kernel link cache (holds last known-good plan).
class IncrementalLinkCache {
public:
    static IncrementalLinkCache& instance();

    // Try fixed-layout incremental kernel link + optional incremental bzImage patch + atomic publication.
    // On PatchOutcome::Patched: both outputs are atomically published and the retained plan is updated.
    // On PatchOutcome::Fallback: outputs are NOT touched and retained plan is untouched; caller runs full link.
    // On PatchOutcome::LinkError: err is populated and retained plan is strictly preserved.
    PatchOutcome try_patch_and_publish(
        const KernelLinkOptions& opts,
        const std::string& vmlinux_dst,
        const std::string& linux_tree,
        const std::string& bzimage_dst,
        IncrementalPatchReport& report,
        std::string& err);

    // Commit a newly captured plan from a successful full gpu_kernel_link + optional bzImage build.
    void store_full_plan(
        IncrementalLinkPlan&& plan,
        const std::string& vmlinux_published_path,
        const uint8_t* vmlinux_mem,
        size_t vmlinux_sz,
        const std::string& bzimage_published_path,
        const BzImagePackedLayout* bz_layout);

    void clear();
    IncrementalLinkStats stats() const;
    bool has_plan() const;

private:
    mutable std::mutex mu_;
    IncrementalLinkPlan plan_;
    IncrementalLinkStats stats_;
};

} // namespace gpucc::klink
