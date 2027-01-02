#pragma once
#include "core/elf_format.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace gpu_linker {

// ============================================================
// Extended ELF64 Structures & Constants (Program Headers, Dynamic, Relocations)
// ============================================================

#pragma pack(push, 1)
struct Elf64_Phdr {
    uint32_t p_type;
    uint32_t p_flags;
    uint64_t p_offset;
    uint64_t p_vaddr;
    uint64_t p_paddr;
    uint64_t p_filesz;
    uint64_t p_memsz;
    uint64_t p_align;
};

struct Elf64_Dyn {
    int64_t  d_tag;
    uint64_t d_val;
};
#pragma pack(pop)

// ELF file types
static constexpr uint16_t ET_NONE = 0;
static constexpr uint16_t ET_REL  = 1;
static constexpr uint16_t ET_EXEC = 2;
static constexpr uint16_t ET_DYN  = 3;

// Section header types (extending elf64::SHT_*)
static constexpr uint32_t SHT_HASH          = 5;
static constexpr uint32_t SHT_DYNAMIC       = 6;
static constexpr uint32_t SHT_NOTE          = 7;
static constexpr uint32_t SHT_DYNSYM        = 11;
static constexpr uint32_t SHT_INIT_ARRAY    = 14;
static constexpr uint32_t SHT_FINI_ARRAY    = 15;
static constexpr uint32_t SHT_PREINIT_ARRAY = 16;
static constexpr uint32_t SHT_GROUP         = 17;
static constexpr uint32_t SHT_SYMTAB_SHNDX  = 18;
static constexpr uint32_t SHT_GNU_HASH      = 0x6ffffff6u;
static constexpr uint32_t SHT_GNU_VERSYM    = 0x6fffffffu;
static constexpr uint32_t SHT_X86_64_UNWIND = 0x70000001u;

// Section flags (extending elf64::SHF_*)
static constexpr uint64_t SHF_MERGE      = 0x10;
static constexpr uint64_t SHF_STRINGS    = 0x20;
static constexpr uint64_t SHF_GROUP      = 0x200;
static constexpr uint64_t SHF_COMPRESSED = 0x800;

// Special section indices
static constexpr uint16_t SHN_ABS    = 0xfff1;
static constexpr uint16_t SHN_COMMON = 0xfff2;
static constexpr uint16_t SHN_XINDEX = 0xffff;

// Symbol types / visibilities
static constexpr uint8_t STT_FILE      = 4;
static constexpr uint8_t STT_COMMON    = 5;
static constexpr uint8_t STT_GNU_IFUNC = 10;

static constexpr uint8_t STV_DEFAULT   = 0;
static constexpr uint8_t STV_INTERNAL  = 1;
static constexpr uint8_t STV_HIDDEN    = 2;
static constexpr uint8_t STV_PROTECTED = 3;

// Program header types
static constexpr uint32_t PT_NULL      = 0;
static constexpr uint32_t PT_LOAD      = 1;
static constexpr uint32_t PT_DYNAMIC   = 2;
static constexpr uint32_t PT_INTERP    = 3;
static constexpr uint32_t PT_NOTE      = 4;
static constexpr uint32_t PT_PHDR      = 6;
static constexpr uint32_t PT_TLS       = 7;
static constexpr uint32_t PT_GNU_STACK = 0x6474e551u;
static constexpr uint32_t PT_GNU_RELRO = 0x6474e552u;

// Program header flags
static constexpr uint32_t PF_X = 0x1;
static constexpr uint32_t PF_W = 0x2;
static constexpr uint32_t PF_R = 0x4;

// Dynamic tags
static constexpr int64_t DT_NULL         = 0;
static constexpr int64_t DT_NEEDED       = 1;
static constexpr int64_t DT_PLTRELSZ     = 2;
static constexpr int64_t DT_PLTGOT       = 3;
static constexpr int64_t DT_HASH         = 4;
static constexpr int64_t DT_STRTAB       = 5;
static constexpr int64_t DT_SYMTAB       = 6;
static constexpr int64_t DT_RELA         = 7;
static constexpr int64_t DT_RELASZ       = 8;
static constexpr int64_t DT_RELAENT      = 9;
static constexpr int64_t DT_STRSZ        = 10;
static constexpr int64_t DT_SYMENT       = 11;
static constexpr int64_t DT_INIT         = 12;
static constexpr int64_t DT_FINI         = 13;
static constexpr int64_t DT_SONAME       = 14;
static constexpr int64_t DT_RPATH        = 15;
static constexpr int64_t DT_PLTREL       = 20;
static constexpr int64_t DT_DEBUG        = 21;
static constexpr int64_t DT_TEXTREL      = 22;
static constexpr int64_t DT_JMPREL       = 23;
static constexpr int64_t DT_INIT_ARRAY   = 25;
static constexpr int64_t DT_FINI_ARRAY   = 26;
static constexpr int64_t DT_INIT_ARRAYSZ = 27;
static constexpr int64_t DT_FINI_ARRAYSZ = 28;
static constexpr int64_t DT_RUNPATH      = 29;
static constexpr int64_t DT_FLAGS        = 30;
static constexpr int64_t DT_PREINIT_ARRAY   = 32;
static constexpr int64_t DT_PREINIT_ARRAYSZ = 33;
static constexpr int64_t DT_GNU_HASH     = 0x6ffffef5LL;

static constexpr uint64_t DF_TEXTREL     = 0x4ULL;

// x86_64 relocation types
static constexpr uint32_t R_X86_64_NONE          = 0;
static constexpr uint32_t R_X86_64_64            = 1;
static constexpr uint32_t R_X86_64_PC32          = 2;
static constexpr uint32_t R_X86_64_GOT32         = 3;
static constexpr uint32_t R_X86_64_PLT32         = 4;
static constexpr uint32_t R_X86_64_COPY          = 5;
static constexpr uint32_t R_X86_64_GLOB_DAT      = 6;
static constexpr uint32_t R_X86_64_JUMP_SLOT     = 7;
static constexpr uint32_t R_X86_64_RELATIVE      = 8;
static constexpr uint32_t R_X86_64_GOTPCREL      = 9;
static constexpr uint32_t R_X86_64_32            = 10;
static constexpr uint32_t R_X86_64_32S           = 11;
static constexpr uint32_t R_X86_64_16            = 12;
static constexpr uint32_t R_X86_64_PC16          = 13;
static constexpr uint32_t R_X86_64_8             = 14;
static constexpr uint32_t R_X86_64_PC8           = 15;
static constexpr uint32_t R_X86_64_DTPMOD64      = 16;
static constexpr uint32_t R_X86_64_DTPOFF64      = 17;
static constexpr uint32_t R_X86_64_TPOFF64       = 18;
static constexpr uint32_t R_X86_64_TLSGD         = 19;
static constexpr uint32_t R_X86_64_TLSLD         = 20;
static constexpr uint32_t R_X86_64_DTPOFF32      = 21;
static constexpr uint32_t R_X86_64_GOTTPOFF      = 22;
static constexpr uint32_t R_X86_64_TPOFF32       = 23;
static constexpr uint32_t R_X86_64_PC64          = 24;
static constexpr uint32_t R_X86_64_GOTOFF64      = 25;
static constexpr uint32_t R_X86_64_GOTPC32       = 26;
static constexpr uint32_t R_X86_64_GOT64         = 27;
static constexpr uint32_t R_X86_64_GOTPCREL64    = 28;
static constexpr uint32_t R_X86_64_GOTPC64       = 29;
static constexpr uint32_t R_X86_64_PLTOFF64      = 31;
static constexpr uint32_t R_X86_64_SIZE32        = 32;
static constexpr uint32_t R_X86_64_SIZE64        = 33;
static constexpr uint32_t R_X86_64_IRELATIVE     = 37;
static constexpr uint32_t R_X86_64_GOTPCRELX     = 41;
static constexpr uint32_t R_X86_64_REX_GOTPCRELX = 42;

static constexpr uint32_t GRP_COMDAT = 0x1;

// ============================================================
// Public Host-Side Request / Result / Diagnostics Types
// ============================================================

struct GpuLinkInputObj {
    std::string    name;
    const uint8_t* d_elf_bytes = nullptr; // Already in GPU VRAM (zero-copy!)
    const uint8_t* h_elf_bytes = nullptr; // In host memory
    size_t         size        = 0;
};

struct GpuLinkArg {
    enum Kind : uint8_t {
        OBJ_MEM = 0,       // index into req.in_mem_objs
        FILE_PATH,         // .o, .a, .so, or GNU ld script on disk
        LIB_NAME,          // -l<name>
        WHOLE_ARCHIVE_ON,  // --whole-archive
        WHOLE_ARCHIVE_OFF, // --no-whole-archive
        START_GROUP,       // --start-group / -(
        END_GROUP,         // --end-group / -)
        AS_NEEDED_ON,      // --as-needed
        AS_NEEDED_OFF,     // --no-as-needed
    };
    Kind        kind        = FILE_PATH;
    std::string value;
    uint32_t    mem_obj_idx = 0;
};

struct GpuLinkRequest {
    std::vector<GpuLinkInputObj> in_mem_objs;
    std::vector<GpuLinkArg>      args;          // Ordered command line (if non-empty, used in order)
    std::vector<std::string>     input_paths;   // Convenience: appended if args is empty
    std::vector<std::string>     library_paths; // -L directories
    std::vector<std::string>     libs;          // -l names (appended if args is empty)
    std::vector<std::string>     rpaths;        // -rpath directories
    std::vector<std::string>     rpath_links;   // -rpath-link directories
    std::vector<std::string>     undef_syms;    // -u <sym>
    std::string                  output_path;
    std::string                  soname;        // -soname / -h
    std::string                  entry_symbol   = "_start";
    std::string                  dynamic_linker; // Auto-detected if empty
    uint64_t                     base_vaddr     = 0x400000ULL;
    bool                         is_static      = false;
    bool                         is_shared      = false;
    bool                         is_pie         = false;
    bool                         export_dynamic = false;
    bool                         bsymbolic      = false;
    bool                         bsymbolic_functions = false;
    bool                         use_dt_rpath   = false;
    bool                         no_undefined   = false;
    bool                         entry_explicit = false;
    bool                         nostdlib       = false;
    bool                         nostartfiles   = false;
    bool                         nodefaultlibs  = false;
    bool                         relocatable    = false;
    bool                         relax_got      = true;
    bool                         emit_symtab    = true;
    bool                         strip_debug    = false;
    bool                         strip_all      = false;
    bool                         verbose        = false;
};

struct GpuLinkDiag {
    enum Level : uint8_t { NOTE = 0, WARNING = 1, ERROR = 2 };
    Level       level = ERROR;
    std::string message;
    std::string obj_name;
    std::string sec_name;
    uint64_t    offset = 0;
    std::string symbol_name;
};

struct GpuLinkStats {
    uint32_t num_input_objs              = 0;
    uint32_t num_archive_members_pulled  = 0;
    uint32_t num_shared_libs_needed      = 0;
    uint32_t num_input_sections          = 0;
    uint32_t num_merged_sections         = 0;
    uint32_t num_global_syms             = 0;
    uint32_t num_dynamic_syms            = 0;
    uint32_t num_plt_entries             = 0;
    uint32_t num_got_entries             = 0;
    uint32_t num_copy_relocs             = 0;
    uint32_t num_relocs_patched          = 0;
    uint32_t num_got_relaxations         = 0;
    uint64_t output_bytes                = 0;
    double   ms_load_inputs              = 0.0;
    double   ms_gpu_upload               = 0.0;
    double   ms_gpu_index                = 0.0;
    double   ms_gpu_sym_resolve          = 0.0;
    double   ms_layout                   = 0.0;
    double   ms_gpu_scatter_reloc        = 0.0;
    double   ms_write_file               = 0.0;
    double   ms_total                    = 0.0;
};

struct GpuLinkResult {
    bool                     ok = false;
    std::vector<GpuLinkDiag> diagnostics;
    GpuLinkStats             stats;
    uint64_t                 entry_vaddr = 0;
};

// ============================================================
// GPU / Host Shared POD Structs (uploaded to / read from VRAM)
// ============================================================

static constexpr uint32_t INVALID_U32 = 0xFFFFFFFFu;
static constexpr uint64_t INVALID_U64 = 0xFFFFFFFFFFFFFFFFULL;

struct GpuObjMeta {
    uint64_t buf_off;        // 16B-aligned offset inside d_obj_blob
    uint64_t buf_size;       // exact byte size of ET_REL object
    uint32_t sec_base;       // base index in d_in_secs[]
    uint32_t num_secs;
    uint32_t sym_base;       // base index in d_in_syms[]
    uint32_t num_syms;
    uint32_t reloc_base;     // base index in d_relocs[]
    uint32_t num_relocs;
    uint32_t symtab_shndx;
    uint32_t strtab_shndx;
    uint32_t shstr_shndx;
    uint32_t shndx_ext_shndx; // SHT_SYMTAB_SHNDX if present, else INVALID_U32
    uint64_t symtab_off;
    uint64_t strtab_off;
    uint64_t strtab_size;
    uint64_t shstr_off;
    uint64_t shstr_size;
    uint64_t shndx_ext_off;
};

struct GpuInSec {
    uint32_t obj_idx;
    uint32_t shndx;
    uint32_t sh_type;
    uint32_t name_off;       // offset in obj's shstrtab
    uint32_t name_len;
    uint32_t merged_sec_idx; // index into d_merged_secs[], or INVALID_U32 if discarded/non-alloc
    uint64_t sh_flags;
    uint64_t sh_offset;      // offset within object buffer
    uint64_t sh_size;
    uint64_t sh_addralign;
    uint64_t out_sec_offset; // byte offset inside merged section
    uint64_t out_vaddr;      // final virtual address
    uint64_t out_file_off;   // final file offset in d_out_image, or INVALID_U64 for NOBITS
};

enum GpuSegKind : uint32_t {
    SEG_RO_META = 0, // .interp, .hash, .dynsym, .dynstr, .rela.dyn, .rela.plt, .rela.iplt
    SEG_RX_CODE = 1, // .init, .plt, .iplt, .text, custom RX, .fini
    SEG_RO_DATA = 2, // .rodata, .eh_frame, custom RO
    SEG_RW_TLS  = 3, // .tdata, .tbss
    SEG_RW_DATA = 4, // .preinit_array, .init_array, .fini_array, .dynamic, .got, .got.plt, .data, custom RW PROGBITS
    SEG_RW_BSS  = 5, // .dynbss, .bss, custom RW NOBITS
    SEG_NON_ALLOC = 6, // Non-SHF_ALLOC sections (.debug_*, etc.) placed outside PT_LOAD with vaddr = 0
};

struct GpuMergedSec {
    uint32_t id;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t vaddr;
    uint64_t file_off;
    uint64_t size;
    uint64_t align;
    uint32_t seg_kind;
    uint32_t pad;
};

struct GpuInSym {
    uint32_t obj_idx;
    uint32_t sym_idx;        // index within object's .symtab
    uint32_t name_off;       // offset within object's .strtab
    uint32_t name_len;
    uint64_t name_hash;      // FNV-1a 64-bit hash (nonzero)
    uint64_t st_value;
    uint64_t st_size;
    uint32_t st_shndx_full;  // resolved section index (including SHN_XINDEX)
    uint8_t  st_bind;
    uint8_t  st_type;
    uint8_t  st_other;
    uint8_t  local_flags;    // bit0: needs_got, bit1: needs_gottpoff
    int32_t  global_sym_idx; // index in d_global_syms[], or -1 if STB_LOCAL
    uint32_t pad;
    uint64_t local_got_vaddr;      // GOT slot if local symbol referenced by GOT reloc
    uint64_t local_gottpoff_vaddr; // GOTTPOFF slot if local TLS symbol referenced by GOTTPOFF
};

enum GpuSymState : uint8_t {
    SYM_UNDEF      = 0,
    SYM_WEAK_UNDEF = 1,
    SYM_DYNAMIC    = 2,
    SYM_COMMON     = 3,
    SYM_WEAK_DEF   = 4,
    SYM_STRONG_DEF = 5,
    SYM_SYNTHETIC  = 6,
};

// Bit flags in GpuGlobalSym::flags
static constexpr uint8_t GSYM_REFERENCED  = (1u << 0);
static constexpr uint8_t GSYM_NEEDS_PLT   = (1u << 1);
static constexpr uint8_t GSYM_NEEDS_GOT   = (1u << 2);
static constexpr uint8_t GSYM_NEEDS_COPY  = (1u << 3);
static constexpr uint8_t GSYM_NEEDS_GOTTPOFF = (1u << 4);
static constexpr uint8_t GSYM_IS_TLS      = (1u << 5);
static constexpr uint8_t GSYM_IS_IFUNC    = (1u << 6);
static constexpr uint8_t GSYM_ADDR_TAKEN  = (1u << 7);

struct GpuGlobalSym {
    uint64_t name_hash;
    uint32_t name_obj_idx;       // object owning name string (or INVALID_U32 if synthetic)
    uint32_t name_off;           // byte offset in obj's .strtab
    uint32_t name_len;
    uint32_t def_obj_idx;        // defining object index (or INVALID_U32)
    uint32_t def_in_sec_idx;     // flat index in d_in_secs[] (or INVALID_U32)
    uint32_t def_sym_idx;        // flat index in d_in_syms[] (or INVALID_U32)
    uint64_t st_value;           // symbol value (or alignment for SHN_COMMON)
    uint64_t st_size;
    uint64_t resolved_vaddr;     // final virtual address (or TLS template vaddr, or 0 for weak undef)
    uint64_t plt_vaddr;          // PLT / IPLT entry vaddr (0 if none)
    uint64_t got_vaddr;          // GOT entry vaddr (0 if none)
    uint64_t gottpoff_vaddr;     // GOTTPOFF GOT entry vaddr (0 if none)
    uint64_t copy_vaddr;         // .dynbss copy-reloc vaddr (0 if none)
    uint32_t dynsym_idx;         // index in .dynsym (0 if none)
    uint32_t dso_idx;            // index of defining .so (or INVALID_U32)
    uint32_t dup_obj_idx;        // second defining obj if multiple strong defs (else INVALID_U32)
    uint32_t first_ref_reloc_idx;// first live reloc referencing this sym (else INVALID_U32)
    uint8_t  state;              // GpuSymState
    uint8_t  st_type;
    uint8_t  st_bind;
    uint8_t  flags;              // GSYM_* bitmask
    uint8_t  is_abs;             // 1 if SHN_ABS
    uint8_t  st_other;           // merged ELF symbol visibility (STV_*)
    uint8_t  is_preemptible;     // 1 if defined symbol is preemptible in -shared
    uint8_t  pad;
};

struct GpuRelocWork {
    uint32_t obj_idx;
    uint32_t target_in_sec_idx; // flat index into d_in_secs[]
    uint32_t in_sym_idx;        // flat index into d_in_syms[]
    uint32_t r_type;
    uint64_t r_offset;          // offset within target_in_sec
    int64_t  r_addend;
};

enum GpuRelocErrKind : uint32_t {
    RELOC_ERR_NONE            = 0,
    RELOC_ERR_UNDEF_SYM       = 1,
    RELOC_ERR_OVERFLOW_32     = 2,
    RELOC_ERR_OVERFLOW_32S    = 3,
    RELOC_ERR_OVERFLOW_PC32   = 4,
    RELOC_ERR_OVERFLOW_16     = 5,
    RELOC_ERR_OVERFLOW_8      = 6,
    RELOC_ERR_UNSUPPORTED     = 7,
    RELOC_ERR_MISSING_GOT     = 8,
    RELOC_ERR_MISSING_PLT     = 9,
    RELOC_ERR_MISSING_TLS     = 10,
    RELOC_ERR_OOB_OFFSET      = 11,
};

struct GpuRelocErr {
    uint32_t reloc_idx;
    uint32_t err_kind;
    uint64_t computed_val;
    uint64_t site_vaddr;
};

struct GpuPatchParams {
    uint64_t base_vaddr;
    uint64_t got_base_vaddr;    // _GLOBAL_OFFSET_TABLE_ vaddr
    uint64_t tls_vaddr;         // PT_TLS p_vaddr
    uint64_t tls_block_size;    // align_up(PT_TLS p_memsz, PT_TLS p_align)
    uint64_t out_image_size;    // total file-backed bytes in d_out_image
    uint32_t relax_got;         // 1 to enable R_X86_64_GOTPCRELX / REX_GOTPCRELX mov->lea
    uint32_t is_et_dyn;         // 1 for -shared / -pie (ET_DYN)
    uint32_t skip_relocs;       // 1 for -r (ET_REL scatter-only mode)
    uint32_t pad;
};

} // namespace gpu_linker
