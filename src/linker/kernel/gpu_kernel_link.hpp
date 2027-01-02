#pragma once
#include "driver/vram_obj_view.hpp"
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpucc::klink {

// Parse comma-separated GPUCC_EXPERIMENTS env var.
// Returns true iff `name` appears as an exact token and "none" is not present.
inline bool gpucc_experiment_enabled(const char* name) {
    if (!name || !name[0]) return false;
    const char* env = std::getenv("GPUCC_EXPERIMENTS");
    if (!env || !env[0]) return false;
    const size_t name_len = std::strlen(name);
    bool matched = false;
    const char* p = env;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',') ++p;
        const char* end = p;
        while (end > start && (end[-1] == ' ' || end[-1] == '\t')) --end;
        const size_t len = static_cast<size_t>(end - start);
        if (len == 4 && std::memcmp(start, "none", 4) == 0) return false;
        if (len == name_len && std::memcmp(start, name, len) == 0) matched = true;
    }
    return matched;
}

struct IncrementalLinkPlan;

// ============================================================
// GPU-Native Linux Kernel Linker Engine
// ============================================================

struct MemoryObject {
    std::string name;
    const uint8_t* data = nullptr;
    size_t size = 0;
    bool whole_archive = true;
    int group_id = -1;
    const uint8_t* dev_data = nullptr;      // Optional VRAM pointer for zero-bounce VRAM-direct scatter!
    const VramObjView* view = nullptr;      // Optional direct VramObjView (bypasses ELF64 hash + CPU parse!)
    uint64_t immutable_id = 0;              // Optional validated immutable cache ID (bypasses 128-bit ELF hash!)
    bool is_transient = false;              // True for per-invocation transient host buffers (skips parse-cache churn!)
};

struct InputFileSpec {
    std::string path;
    bool whole_archive = false;
    int group_id = -1; // >= 0 inside --start-group ... --end-group
};

enum class TriState : uint8_t { Auto = 0, Off = 1, On = 2 };

struct KernelLinkOptions {
    std::string lds_path;
    std::string lds_text; // optional: if non-empty, overrides lds_path

    std::vector<InputFileSpec> input_files;
    std::vector<MemoryObject> memory_objects;

    uint64_t max_page_size = 0x200000;
    bool is_pie = false;               // ET_DYN instead of ET_EXEC (for compressed/vmlinux)
    bool build_id_sha1 = true;         // Synthesize .note.gnu.build-id if not present
    bool enable_kallsyms = true;
    bool kallsyms_all_symbols = false;
    TriState kallsyms_absolute_percpu = TriState::Auto;
    bool enable_sorttable = true;
    bool emit_symtab = false;          // false = stripped ELF ready for vmlinux.bin / fast_bzimage
    bool strip_debug = false;          // true = omit .debug_* sections (-S / --strip-debug)
    bool strip_all = false;            // true = omit .debug_* and .symtab/-strtab (-s / --strip-all)
    bool reuse_pinned_out = false;     // true = zero-copy result in persistent pinned host buffer (res.elf_ptr/elf_size)
    bool keep_vmlinux_in_vram = false; // true = patch ELF headers/shdrs in d_out_img + async D2H for GPU bzImage
    bool skip_host_vmlinux_d2h = false;// true = keep complete ELF in VRAM only (skip redundant load-region D2H; host writes vmlinux via bzImage stored-DEFLATE writev)
    // Optional: keep exact VMA layout for this output section, but skip allocating/copying its file bytes
    // (used by fast_bzimage to link compressed/vmlinux in <0.5ms without copying 40MB .rodata..compressed!)
    std::string compact_skip_section;
    IncrementalLinkPlan* capture_plan_out = nullptr; // Optional: populate plan for GPUCC_EXPERIMENTS=patch
    bool verbose = false;
    int num_threads = 0;               // 0 = auto
};

struct KernelLinkTimings {
    double mmap_ms = 0.0;
    double parse_ms = 0.0;
    double layout_ms = 0.0;
    double stage_h2d_ms = 0.0;
    double gpu_reloc_ms = 0.0;
    double gpu_kallsyms_ms = 0.0;
    double gpu_sorttable_ms = 0.0;
    double d2h_finalize_ms = 0.0;
    double total_ms = 0.0;
};

enum class HostElfState : uint8_t {
    Ready = 0,          // res.elf_ptr[0..elf_size) is completely populated on host
    AsyncD2hPending = 1,// baseline: async D2H running on stream_vmlinux (synchronize ev_vmlinux_d2h)
    VramOnly = 2        // writev path: complete ELF is in d_elf_ptr[0..elf_size) only; res.elf_ptr == nullptr
};

struct KernelLinkResult {
    std::vector<uint8_t> elf_bytes;
    // Valid pointer/size to output ELF when host_elf_state != VramOnly (nullptr when VramOnly!)
    const uint8_t* elf_ptr = nullptr;
    size_t elf_size = 0;
    // Valid device pointer to complete ELF in VRAM when keep_vmlinux_in_vram=true
    const uint8_t* d_elf_ptr = nullptr;
    bool d2h_async_pending = false;
    bool host_elf_materialized = true;
    HostElfState host_elf_state = HostElfState::Ready;
    uint64_t vmlinux_d2h_bytes = 0; // Exact D2H bytes transferred for vmlinux by gpu_kernel_link

    std::unordered_map<std::string, uint64_t> symbols;
    struct OutSecInfo {
        std::string name;
        uint32_t sh_type = 0;
        uint64_t sh_flags = 0;
        uint64_t vaddr = 0;
        uint64_t lma = 0;
        uint64_t file_off = 0;
        uint64_t size = 0;
        bool skipped_payload = false;
    };
    std::vector<OutSecInfo> out_sections;
    uint64_t entry_vaddr = 0;
    uint32_t num_objects = 0;
    uint32_t num_input_sections = 0;
    uint32_t num_relocs = 0;
    uint32_t num_kallsyms = 0;
    KernelLinkTimings timings;
};

// Warm up CUDA context & persistent linker memory pools once (optional; called automatically on first link)
void gpu_kernel_link_warmup();

bool gpu_kernel_link(const KernelLinkOptions& opts, KernelLinkResult& res, std::string& err);

// Synchronously materialize d_elf_ptr[0..elf_size) into host pinned memory if host_elf_state != Ready.
// Safe fallback helper so callers never dereference a null/incomplete res.elf_ptr.
bool materialize_vmlinux_to_host(KernelLinkResult& res, std::string& err);

// Differential parity verifier: normalizes a VramObjView and an emitted ELF64 ET_REL blob into
// ordered tuples of sections, symbols, relocations, and section payload bytes; returns false on
// any mismatch with a detailed diagnostic in err.
bool verify_vram_view_against_elf64(
    const VramObjView& view,
    const uint8_t* elf_data,
    size_t elf_size,
    const std::string& obj_name,
    bool check_gpu_payloads,
    std::string& err);

// Expand archive/object file list into flat (path, whole_archive, group_id) or inline memory blobs (helper for benchmarks)
bool expand_link_inputs_to_memory(
    const std::vector<InputFileSpec>& files,
    std::vector<std::vector<uint8_t>>& owned_bufs,
    std::vector<MemoryObject>& out_objs,
    std::string& err);

} // namespace gpucc::klink
