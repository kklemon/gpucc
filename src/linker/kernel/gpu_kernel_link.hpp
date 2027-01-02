#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace gpucc::klink {

// ============================================================
// GPU-Native Linux Kernel Linker Engine
// ============================================================

struct MemoryObject {
    std::string name;
    const uint8_t* data = nullptr;
    size_t size = 0;
    bool whole_archive = true;
    int group_id = -1;
    const uint8_t* dev_data = nullptr; // Optional VRAM pointer for zero-bounce VRAM-direct scatter!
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
    // Optional: keep exact VMA layout for this output section, but skip allocating/copying its file bytes
    // (used by fast_bzimage to link compressed/vmlinux in <0.5ms without copying 40MB .rodata..compressed!)
    std::string compact_skip_section;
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

struct KernelLinkResult {
    std::vector<uint8_t> elf_bytes;
    // Always valid pointer/size to output ELF (points to pinned pool when reuse_pinned_out=true, else elf_bytes)
    const uint8_t* elf_ptr = nullptr;
    size_t elf_size = 0;
    // Valid device pointer to complete ELF in VRAM when keep_vmlinux_in_vram=true
    const uint8_t* d_elf_ptr = nullptr;
    bool d2h_async_pending = false;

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

// Expand archive/object file list into flat (path, whole_archive, group_id) or inline memory blobs (helper for benchmarks)
bool expand_link_inputs_to_memory(
    const std::vector<InputFileSpec>& files,
    std::vector<std::vector<uint8_t>>& owned_bufs,
    std::vector<MemoryObject>& out_objs,
    std::string& err);

} // namespace gpucc::klink
