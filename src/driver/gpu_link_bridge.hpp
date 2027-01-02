#pragma once
#include "driver/cli.hpp"
#include "driver/vram_obj_view.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#ifndef GPUCC_HAS_GPU_LINKER
#define GPUCC_HAS_GPU_LINKER 0
#endif

struct DaemonLinkCache;
namespace gpucc::replay {
struct Digest256;
class ImageReplayCache;
}

// Link timing & telemetry (kept outside core/types.hpp CompileProfile to avoid
// triggering a parse_ir.cu rebuild!)
struct LinkProfile {
    double   vram_d2d_ms        = 0.0; // Pure-GPU TU D2D retention into VramLinkArena
    double   hybrid_reup_ms     = 0.0; // Selective Mini/Full-GAS finalize + packed H2D
    double   cache_load_ms      = 0.0; // External .o/.a stat validation + cache lookup/upload
    double   gpu_link_ms        = 0.0; // GPU linker (or host fallback) execution time
    double   bzimage_ms         = 0.0; // Optional --emit-bzimage packaging time
    double   total_link_ms      = 0.0; // Total link phase wall time
    uint64_t pure_gpu_tus       = 0;
    uint64_t hybrid_tus         = 0;
    uint64_t pure_gpu_d2h_bytes = 0;   // Guaranteed 0 in Zero-D2H in-VRAM link mode
    uint64_t hybrid_d2h_bytes   = 0;
    uint64_t d2d_bytes          = 0;
    uint64_t h2d_bytes          = 0;
    uint64_t cache_hits         = 0;
    uint64_t cache_misses       = 0;
    uint64_t non_c_objs         = 0;
    uint64_t link_executions    = 0;
    bool     used_gpu_linker    = false;
    std::string              link_mode = "none";
    std::vector<std::string> fallbacks;
};

// Descriptor for a single ELF64 ET_REL object (or direct VramObjView) residing in GPU VRAM
struct VramObjDesc {
    uint8_t*           d_ptr         = nullptr;    // Device pointer in VramLinkArena or DaemonLinkCache
    const uint8_t*     h_ptr         = nullptr;    // Optional host mirror in DaemonLinkCache
    const VramObjView* view          = nullptr;    // Optional direct VramObjView (owned by VramLinkArena::view_slabs)
    uint32_t           size          = 0;          // Exact ELF64 object byte size
    uint32_t           tu_index      = UINT32_MAX; // Index into CliOpts::inputs, or UINT32_MAX if external
    uint8_t            origin        = 0;          // 0=pure GPU TU, 1=Mini-GAS TU, 2=Full-GAS TU, 3=ext .o, 4=ext .a member
    bool               whole_archive = false;      // Active --whole-archive modifier
    bool               is_elf64      = true;       // True if magic is ELF64
    std::string        name;                       // Source/object path or "archive.a(member.o)"
    std::string        obj_basename;               // Normalized .o basename (e.g. "cmdline.o")
};

struct VramSlab {
    uint8_t* d_base = nullptr;
    size_t   cap    = 0;
    size_t   used   = 0;
};

// Persistent / per-invocation GPU VRAM bump arena for compiled ET_REL objects.
// Slabs are never relocated while active so every VramObjDesc::d_ptr stays stable!
struct VramLinkArena {
    std::vector<VramSlab>                           slabs;
    std::vector<std::vector<uint8_t>>               host_slabs;        // Retains packed host mirrors for zero-copy kernel link
    std::vector<std::vector<uint8_t>>               hybrid_owned_objs; // Zero-copy moved HybridRamObj buffers in kernel link mode
    std::vector<std::shared_ptr<void>>              pinned_tu_slabs;   // Owning leases keeping TuCache DualSlabs alive through link!
    std::vector<std::unique_ptr<VramViewWaveSlab>>  view_slabs;        // Per-wave VramObjView host metadata slabs (stable across waves!)
    std::vector<void*>                              view_ready_events; // Reusable cudaEvent_t pool for wave completion events
    size_t                                          view_ready_used = 0;
    std::vector<VramObjDesc>                        compiled_tu_objs;  // Indexed by original TU index [0..num_inputs-1]
    uint8_t* pinned_host_buf       = nullptr; // Persistent pinned host mirror owned across compile->link
    size_t   pinned_host_cap       = 0;
    uint8_t* view_pinned_host_buf  = nullptr; // Reusable pinned host staging for compact VramObjView metadata D2H
    size_t   view_pinned_host_cap  = 0;
    size_t   view_pinned_host_used = 0;
    uint32_t generation            = 1u;      // Bumped on every reset() to validate view lifetimes
    size_t   default_slab_bytes    = 64ULL * 1024 * 1024;
    bool     skip_hybrid_h2d       = false;   // True when kernel linker consumes host mirrors directly

    // Telemetry verified by unit tests & --profile
    uint64_t pure_gpu_tus       = 0;
    uint64_t hybrid_tus         = 0;
    uint64_t pure_gpu_d2h_bytes = 0; // Guaranteed 0 during wave compile in VRAM link mode
    uint64_t hybrid_d2h_bytes   = 0;
    uint64_t d2d_bytes          = 0;
    uint64_t h2d_bytes          = 0;
    uint64_t view_meta_d2h_bytes = 0;
    uint64_t view_payload_bytes  = 0;
    uint64_t view_elided_elf_bytes = 0;
    double   vram_d2d_ms        = 0.0;
    double   hybrid_reup_ms     = 0.0;

    VramLinkArena() = default;
    ~VramLinkArena() { release_all(); }
    VramLinkArena(const VramLinkArena&) = delete;
    VramLinkArena& operator=(const VramLinkArena&) = delete;

    void reset(size_t num_compiled_tus = 0);
    void release_device_slabs();
    void release_all();
    uint8_t* ensure_pinned_host(size_t bytes);
    uint8_t* alloc_view_pinned_host(size_t bytes, size_t align = 16);
    void*    record_view_ready_event();

    // Allocate aligned device memory from slabs (never invalidating prior d_ptr)
    uint8_t* alloc_device(size_t bytes, size_t align = 16);

    // Copy a pure-GPU slice Device-to-Device (0 bytes D2H!)
    uint8_t* append_d2d(const uint8_t* d_src, size_t bytes, size_t align = 16);

    // Upload a packed host buffer Host-to-Device (used for finalized hybrid TUs / cold ext objs)
    uint8_t* append_h2d(const uint8_t* h_src, size_t bytes, size_t align = 16);

    size_t total_allocated_bytes() const;
    size_t total_used_bytes() const;
};

// Resolved positional link input (compiled TU, external .o, .a, .so, -l, or group/archive modifier)
struct ResolvedLinkInput {
    LinkInputKind kind            = LinkInputKind::ObjectFile;
    std::string   path;               // Path or library name
    uint32_t      tu_index        = UINT32_MAX; // When kind == CompiledTu
    bool          whole_archive   = false;
    bool          in_group        = false;
    bool          is_archive      = false;
    bool          is_thin_archive = false;
    bool          from_cache      = false;

    // VRAM object descriptors:
    // - CompiledTu: 1 entry copied from arena->compiled_tu_objs[tu_index]
    // - ObjectFile: 1 entry (pointing into DaemonLinkCache or arena)
    // - ArchiveFile: N non-excluded members in archive order (pointing into DaemonLinkCache or arena)
    std::vector<VramObjDesc> vram_objs;

    struct ArSym {
        std::string name;
        uint32_t    member_idx = 0; // Index into vram_objs
    };
    std::vector<ArSym> ar_symtab;
};

// Matcher for --exclude-archive-objs and automatic compiled-TU deduplication
struct ArchiveExcludeMatcher {
    std::unordered_set<std::string> exact_rel_paths;    // e.g. "arch/x86/lib/cmdline.o"
    std::unordered_set<std::string> basenames;          // e.g. "cmdline.o" (matched when member has no '/')
    std::unordered_set<std::string> explicit_basenames; // explicitly requested bare basenames (matched anywhere)

    void clear();
    void add_source_or_obj(const std::string& path, bool is_explicit = false);
    void populate(const CliOpts& opt);
    bool is_excluded(const std::string& member_name) const;
};

// Complete self-contained link specification handed to Subagents 5B (user-space) & 5C (kernel)
struct LinkInvocationSpec {
    const CliOpts*   opt        = nullptr;
    VramLinkArena*   arena      = nullptr; // Holds all compiled_tu_objs in VRAM
    DaemonLinkCache* link_cache = nullptr; // Optional persistent daemon external-object VRAM cache
    gpucc::replay::ImageReplayCache* replay_cache = nullptr; // Optional completed-image replay cache
    gpucc::replay::Digest256* post_replay_key_out = nullptr; // Optional out-param for post-compile replay key
    bool*            post_replay_stored_out = nullptr;       // True if stored/hit in replay_cache
    uint32_t         stat_total_tus = 0;
    uint64_t         stat_total_tokens = 0;
    uint64_t         stat_total_funcs = 0;
    uint64_t         stat_total_code_bytes = 0;

    std::string output_path;         // Final output ELF path ("a.out" / "vmlinux" / -o <file>)
    std::string linker_script;       // -T <script>
    std::string entry_symbol;        // -e <entry>
    std::string emit_bzimage;        // --emit-bzimage <path>
    std::string linux_tree;          // --linux-tree <dir> (or inferred from linker_script)
    std::string build_id;            // --build-id[=<style>]
    std::string orphan_handling;     // --orphan-handling=<mode>
    std::string ld_emulation;        // -m elf_x86_64 / elf_i386

    bool gpu_kallsyms         = false;
    bool gpu_sorttable        = false;
    bool nostdlib             = false;
    bool nolibc               = false;
    bool nodefaultlibs        = false;
    bool is_static            = false;
    bool no_pie               = false;
    bool is_pie               = false;
    bool is_shared            = false;
    bool is_relocatable       = false;
    bool is_rdynamic          = false;
    bool is_pthread           = false;
    bool no_dynamic_linker    = false;
    bool no_warn_rwx_segments = false;
    bool force_host_ld        = false;

    std::vector<std::string>       lib_dirs;
    std::vector<std::string>       z_options;
    std::vector<std::string>       extra_wl_flags;
    ArchiveExcludeMatcher          exclude_matcher;
    std::vector<ResolvedLinkInput> resolved_inputs;
};

// Infer Linux kernel tree root from -T <tree>/arch/x86/kernel/vmlinux.lds when --linux-tree is omitted
std::string infer_linux_tree_from_opts(const CliOpts& opt);

// Decide whether to route through GPU linker vs host cc fallback
bool should_use_gpu_linker(const CliOpts& opt);

// Build LinkInvocationSpec from CliOpts + VramLinkArena + optional DaemonLinkCache.
// When resolve_external_to_vram == true, loads/caches external .o/.a inputs into VRAM
// and applies ArchiveExcludeMatcher (skipping stale archive members superseded by compiled TUs).
bool build_link_invocation_spec(
    const CliOpts& opt,
    VramLinkArena& arena,
    DaemonLinkCache* link_cache,
    bool resolve_external_to_vram,
    LinkInvocationSpec& out_spec,
    LinkProfile& prof);

// Pluggable GPU linker bridge (hooks Subagents 5B & 5C when GPUCC_HAS_GPU_LINKER == 1;
// falls back cleanly to /dev/shm tmpfs + run_host_linker when GPUCC_HAS_GPU_LINKER == 0).
int run_gpu_or_fallback_link(
    LinkInvocationSpec& spec,
    LinkProfile& prof);
