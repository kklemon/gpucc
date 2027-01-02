#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

// ============================================================
// Versioned Direct Compiler-to-Linker VRAM Object View (Task G)
// ============================================================
// Pure-data, zero-dependency ABI shared between GPU ELF/View emission
// (elf_emit.cu / arch_d_driver.cpp), VramLinkArena (gpu_link_bridge.hpp /
// linker.cpp), and gpu_kernel_link (gpu_kernel_link.hpp / .cu).

static constexpr uint32_t VRAM_OBJ_VIEW_VERSION = 1u;

struct VramViewSecDesc {
    uint32_t       name_off    = 0;       // Byte offset in VramObjView::shstrtab (NUL-terminated)
    uint32_t       name_len    = 0;       // Exact byte length excluding NUL
    uint32_t       sh_type     = 0;       // ELF SHT_* (SHT_PROGBITS=1, SHT_NOBITS=8, SHT_INIT_ARRAY=14, ...)
    uint32_t       pad         = 0;
    uint64_t       sh_flags    = 0;       // ELF SHF_* (SHF_ALLOC, SHF_WRITE, SHF_EXECINSTR, SHF_TLS)
    uint64_t       sh_size     = 0;       // Exact section byte size (including SHT_NOBITS .bss)
    uint64_t       sh_align    = 1;       // Power-of-two section alignment
    uint64_t       payload_off = 0;       // Offset into TU's VRAM payload slice (0 for SHT_NOBITS)
    const uint8_t* d_ptr       = nullptr; // Direct VRAM pointer to section payload (nullptr for SHT_NOBITS or size==0)
};
static_assert(sizeof(VramViewSecDesc) == 56, "VramViewSecDesc layout");

struct VramViewSymDesc {
    uint32_t name_off = 0;   // Byte offset in VramObjView::strtab (NUL-terminated)
    uint32_t name_len = 0;   // Exact byte length excluding NUL
    uint16_t shndx    = 0;   // 0=SHN_UNDEF, 1..num_secs-1, 0xfff1=SHN_ABS, 0xfff2=SHN_COMMON
    uint8_t  bind     = 0;   // STB_LOCAL=0, STB_GLOBAL=1, STB_WEAK=2
    uint8_t  type     = 0;   // STT_NOTYPE=0, STT_OBJECT=1, STT_FUNC=2, STT_SECTION=3, STT_TLS=6
    uint8_t  other    = 0;   // STV_DEFAULT=0, STV_INTERNAL=1, STV_HIDDEN=2, STV_PROTECTED=3
    uint8_t  pad[3]   = {};
    uint64_t value    = 0;   // Section-relative offset (or alignment for SHN_COMMON, abs value for SHN_ABS)
    uint64_t size     = 0;   // Symbol byte size
};
static_assert(sizeof(VramViewSymDesc) == 32, "VramViewSymDesc layout");

struct VramViewRelaDesc {
    uint32_t target_sec = 0; // Target section ordinal in VramObjView::secs (1..num_secs-1)
    uint32_t sym_idx    = 0; // Symbol ordinal in VramObjView::syms (exact STB_LOCAL-before-global index)
    uint32_t r_type     = 0; // R_X86_64_* relocation type
    uint32_t pad        = 0;
    uint64_t r_offset   = 0; // Byte offset within target_sec
    int64_t  r_addend   = 0; // Signed addend (e.g. -4 for PC32/PLT32)
};
static_assert(sizeof(VramViewRelaDesc) == 32, "VramViewRelaDesc layout");

// Versioned structured view of one pure-GPU compiled object whose section payloads
// reside directly in VramLinkArena VRAM slabs (zero payload D2H, zero ELF re-parsing).
struct VramObjView {
    uint32_t                version         = VRAM_OBJ_VIEW_VERSION;
    uint32_t                tu_index        = UINT32_MAX;
    uint64_t                view_id         = 0;       // Monotonic immutable ID unique per emitted view
    uint32_t                slab_generation = 0;       // VramLinkArena generation for lifetime validation
    uint32_t                num_secs        = 0;       // Including sec 0 (SHT_NULL); 1..num_secs-1 are alloc sections
    uint32_t                num_syms        = 0;       // Including sym 0 (STN_UNDEF)
    uint32_t                sym_local_cnt   = 0;       // First non-local symbol index (matches ELF sh_info)
    uint32_t                num_relas       = 0;       // Total relocations across all SHF_ALLOC sections
    uint32_t                shstrtab_sz     = 0;
    uint32_t                strtab_sz       = 0;
    uint32_t                elf_size        = 0;       // Equivalent ELF64 byte size (or backing ELF size if emitted)
    const VramViewSecDesc*  secs            = nullptr;
    const VramViewSymDesc*  syms            = nullptr;
    const VramViewRelaDesc* relas           = nullptr;
    const char*             shstrtab        = nullptr;
    const char*             strtab          = nullptr;
    const uint8_t*          d_elf_base      = nullptr; // Optional backing ELF64 slice in VRAM (verify/materialize)
    void*                   ready_event     = nullptr; // Optional opaque cudaEvent_t for producer completion
    bool                    valid           = false;
};

// Wave-owned host backing store for all VramObjViews emitted in one wave.
// Stored inside VramLinkArena::view_slabs so pointers stay stable across waves until arena.reset().
struct VramViewWaveSlab {
    std::vector<uint8_t>     meta_blob;          // Single contiguous host metadata buffer (secs+syms+relas+shstr+str)
    uint8_t*                 pinned_meta    = nullptr; // Non-null if backed by arena pinned host slice
    size_t                   pinned_meta_sz = 0;
    std::vector<VramObjView> views;              // Stable once wave emission finishes (no further push_back)
    uint64_t                 d2h_meta_bytes     = 0;
    uint64_t                 vram_payload_bytes = 0;
    uint64_t                 elided_elf_bytes   = 0;
};

// Parse GPUCC_EXPERIMENTS for canonical token "views".
// Returns false when unset, empty, or containing "none".
inline bool gpucc_exp_views_enabled() {
    const char* env = std::getenv("GPUCC_EXPERIMENTS");
    if (!env || !env[0]) return false;
    bool has_views = false;
    const char* p = env;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (!*p) break;
        const char* start = p;
        while (*p && *p != ',' && *p != ' ' && *p != '\t') ++p;
        size_t len = (size_t)(p - start);
        if (len == 4 && std::memcmp(start, "none", 4) == 0) return false;
        if (len == 5 && std::memcmp(start, "views", 5) == 0) has_views = true;
    }
    return has_views;
}

inline bool gpucc_views_verify_enabled() {
    const char* env = std::getenv("GPUCC_VIEWS_VERIFY");
    return (env && env[0] && !(env[0] == '0' && env[1] == '\0'));
}

inline bool gpucc_views_poison_scratch_enabled() {
    const char* env = std::getenv("GPUCC_VIEWS_POISON_SCRATCH");
    return (env && env[0] && !(env[0] == '0' && env[1] == '\0'));
}
