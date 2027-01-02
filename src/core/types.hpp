#pragma once
#include <stdint.h>
#include <stddef.h>

// Codegen / ABI compile flags (passed via CLI -> TuEnv::compile_flags)
enum CompileFlags : uint32_t {
    CF_NONE            = 0,
    CF_KERNEL_MODEL    = 1u << 0, // -mcmodel=kernel / -fno-PIE: direct RIP-rel PC32 (no GOTPCREL)
    CF_NO_SSE          = 1u << 1, // -mno-sse / -mno-sse2: never save XMM regs in variadic prologues!
    CF_UNSIGNED_CHAR   = 1u << 2, // -funsigned-char: plain `char` is unsigned
    CF_STRICT_C99      = 1u << 3, // -std=c99 / -std=c11 / -std=c17 / -std=c23 / -ansi (strict ISO C, non-GNU)
    CF_PEDANTIC_ERRORS = 1u << 4, // -pedantic-errors: ISO C constraint extensions become hard errors
    CF_WERROR          = 1u << 5, // -Werror: warnings promoted to errors
    CF_SYNTAX_ONLY     = 1u << 6, // -fsyntax-only: run frontend + decl + codegen checks, skip ELF/link
    CF_STD_C11         = 1u << 7, // -std=c11 / -std=gnu11 (__STDC_VERSION__ == 201112L)
    CF_STD_C17         = 1u << 8, // -std=c17 / -std=gnu17 (__STDC_VERSION__ == 201710L)
    CF_STD_C23            = 1u << 9, // -std=c23 / -std=gnu23 (__STDC_VERSION__ == 202311L + C23 keywords)
    CF_STD_C89            = 1u << 10,// -std=c89 / -std=c90 / -ansi (omit __STDC_VERSION__)
    CF_STD_MASK           = CF_STD_C11 | CF_STD_C17 | CF_STD_C23 | CF_STD_C89,

    // Optimization level & codegen control flags
    CF_OPT_EXPLICIT       = 1u << 11,// explicit -O* flag was passed on CLI
    CF_OPT_L0             = 0u,      // -O0 (when CF_OPT_EXPLICIT is set)
    CF_OPT_L1             = 1u << 12,// -O, -O1, -Og
    CF_OPT_L2             = 2u << 12,// -O2, -Os, -Oz
    CF_OPT_L3             = 3u << 12,// -O3, -O4, -Ofast
    CF_OPT_LEVEL_SHIFT    = 12,
    CF_OPT_LEVEL_MASK     = 3u << 12,
    CF_OPT_SIZE           = 1u << 14,// -Os, -Oz
    CF_FAST_MATH          = 1u << 15,// -Ofast, -ffast-math
    CF_WRAPV              = 1u << 16,// -fwrapv (cleared by -fno-wrapv)
    CF_NO_STRICT_ALIASING = 1u << 17,// -fno-strict-aliasing (cleared by -fstrict-aliasing)
    CF_NO_INLINE          = 1u << 18,// -fno-inline (cleared by -finline-functions / -finline)
    CF_NO_UNROLL_LOOPS    = 1u << 19,// -fno-unroll-loops (cleared by -funroll-loops)
    CF_NO_VECTORIZE       = 1u << 20,// -fno-tree-vectorize / -fno-vectorize (cleared by -ftree-vectorize / -fvectorize)
    CF_OMIT_FRAME_PTR     = 1u << 21,// -fomit-frame-pointer (cleared by -fno-omit-frame-pointer)
    CF_DEBUG_INFO         = 1u << 22,// -g / -g2 / -g3 / -ggdb / -gdwarf*
    CF_DEBUG_LINE_ONLY    = 1u << 23,// -g1 / -ggdb1 / -gline-tables-only (used together with CF_DEBUG_INFO)
    CF_PIC                = 1u << 24,// -fPIC / -fpic (shared-library PIC: default-vis globals interposable via GOT)
    CF_PIE                = 1u << 25,// -fPIE / -fpie (PIE executable: defines __PIE__/__PIC__)
    CF_VISIBILITY_HIDDEN  = 1u << 26,// -fvisibility=hidden / -fvisibility=internal
    CF_VISIBILITY_PROTECTED = 1u << 27,// -fvisibility=protected
    CF_VISIBILITY_MASK    = CF_VISIBILITY_HIDDEN | CF_VISIBILITY_PROTECTED,
    CF_COMMON             = 1u << 28,// -fcommon (emit tentative global definitions as SHN_COMMON; cleared by -fno-common)
};

#ifdef __CUDACC__
#define GPUCC_CF_HD __host__ __device__
#else
#define GPUCC_CF_HD
#endif
GPUCC_CF_HD constexpr inline bool cf_is_c11_plus(uint32_t fl) { return (fl & (CF_STD_C11 | CF_STD_C17 | CF_STD_C23)) != 0u; }
GPUCC_CF_HD constexpr inline bool cf_is_c17_plus(uint32_t fl) { return (fl & (CF_STD_C17 | CF_STD_C23)) != 0u; }
GPUCC_CF_HD constexpr inline bool cf_is_c23(uint32_t fl)      { return (fl & CF_STD_C23) != 0u; }
GPUCC_CF_HD constexpr inline uint32_t cf_opt_level(uint32_t fl) {
    return (fl & CF_OPT_EXPLICIT) == 0u ? 1u : ((fl >> CF_OPT_LEVEL_SHIFT) & 3u);
}
GPUCC_CF_HD constexpr inline bool cf_is_opt_o0(uint32_t fl) {
    return (fl & CF_OPT_EXPLICIT) != 0u && ((fl & CF_OPT_LEVEL_MASK) == 0u);
}
GPUCC_CF_HD constexpr inline bool cf_is_opt_size(uint32_t fl) {
    return (fl & CF_OPT_SIZE) != 0u;
}
GPUCC_CF_HD constexpr inline bool cf_has_debug(uint32_t flags) {
    return (flags & CF_DEBUG_INFO) != 0u;
}
GPUCC_CF_HD constexpr inline bool cf_has_full_debug(uint32_t flags) {
    return (flags & (CF_DEBUG_INFO | CF_DEBUG_LINE_ONLY)) == CF_DEBUG_INFO;
}
GPUCC_CF_HD constexpr inline bool cf_is_pic(uint32_t flags) {
    return (flags & (CF_PIC | CF_PIE)) != 0u;
}
GPUCC_CF_HD constexpr inline bool cf_is_shared_pic(uint32_t flags) {
    return (flags & CF_PIC) != 0u;
}
// Returns ELF STV_* default visibility (0 = STV_DEFAULT, 2 = STV_HIDDEN, 3 = STV_PROTECTED)
GPUCC_CF_HD constexpr inline uint8_t cf_default_stv(uint32_t flags) {
    if ((flags & CF_VISIBILITY_HIDDEN) != 0u) return 2u;
    if ((flags & CF_VISIBILITY_PROTECTED) != 0u) return 3u;
    return 0u;
}

// ============================================================
// Token Kinds (C99 + essential glibc/GNU compatibility tokens)
// ============================================================
enum TokKind : uint8_t {
    TK_EOF = 0,
    TK_IDENT,
    TK_INT,
    TK_FLOAT,
    TK_STR,
    TK_CHAR,

    // C99 Keywords
    TK_AUTO,
    TK_BOOL,        // _Bool
    TK_BREAK,
    TK_CASE,
    TK_CHAR_KW,
    TK_COMPLEX,     // _Complex
    TK_CONST,
    TK_CONTINUE,
    TK_DEFAULT,
    TK_DO,
    TK_DOUBLE,
    TK_ELSE,
    TK_ENUM,
    TK_EXTERN,
    TK_FLOAT_KW,
    TK_FOR,
    TK_GOTO,
    TK_IF,
    TK_INLINE,
    TK_INT_KW,
    TK_LONG,
    TK_REGISTER,
    TK_RESTRICT,
    TK_RETURN,
    TK_SHORT,
    TK_SIGNED,
    TK_SIZEOF,
    TK_STATIC,
    TK_STRUCT,
    TK_SWITCH,
    TK_TYPEDEF,
    TK_UNION,
    TK_UNSIGNED,
    TK_VOID,
    TK_VOLATILE,
    TK_WHILE,

    // Essential GNU / C11 / glibc keywords
    TK_ATTRIBUTE,      // __attribute__
    TK_EXTENSION,      // __extension__
    TK_ASM,            // __asm__ / __asm / asm
    TK_TYPEOF,         // __typeof__ / typeof
    TK_ALIGNOF,        // __alignof__ / _Alignof
    TK_ALIGNAS,        // _Alignas
    TK_STATIC_ASSERT,  // _Static_assert
    TK_NORETURN,       // _Noreturn
    TK_THREAD,         // __thread / _Thread_local
    TK_BUILTIN_VA_LIST,
    TK_BUILTIN_VA_START,
    TK_BUILTIN_VA_ARG,
    TK_BUILTIN_VA_END,
    TK_BUILTIN_VA_COPY,
    TK_BUILTIN_OFFSETOF,
    TK_BUILTIN_EXPECT,
    TK_BUILTIN_CONSTANT_P,
    TK_BUILTIN_UNREACHABLE,
    TK_BUILTIN_BSWAP16,
    TK_BUILTIN_BSWAP32,
    TK_BUILTIN_BSWAP64,
    TK_BUILTIN_CLZ,
    TK_BUILTIN_CLZLL,
    TK_BUILTIN_CTZ,
    TK_BUILTIN_CTZLL,
    TK_BUILTIN_POPCOUNT,
    TK_BUILTIN_POPCOUNTLL,
    TK_BUILTIN_INF,
    TK_BUILTIN_NAN,
    TK_GENERIC,             // _Generic
    TK_AUTO_TYPE,           // __auto_type
    TK_BUILTIN_CHOOSE_EXPR, // __builtin_choose_expr
    TK_BUILTIN_TYPES_COMPAT,// __builtin_types_compatible_p
    TK_BUILTIN_TRAP,        // __builtin_trap
    TK_BUILTIN_PREFETCH,    // __builtin_prefetch
    TK_BUILTIN_EXTRACT_RET, // __builtin_extract_return_addr
    TK_BUILTIN_FFS,         // __builtin_ffs
    TK_BUILTIN_FFSLL,       // __builtin_ffsl / __builtin_ffsll
    TK_BUILTIN_OBJ_SIZE,    // __builtin_object_size / __builtin_dynamic_object_size
    TK_BUILTIN_RET_ADDR,    // __builtin_return_address
    TK_BUILTIN_FRAME_ADDR,  // __builtin_frame_address
    TK_BUILTIN_MEMCPY,      // __builtin_memcpy
    TK_BUILTIN_MEMSET,      // __builtin_memset
    TK_BUILTIN_MEMMOVE,     // __builtin_memmove
    TK_BUILTIN_MEMCMP,      // __builtin_memcmp
    TK_BUILTIN_STRLEN,      // __builtin_strlen
    TK_BUILTIN_ADD_OVF,     // __builtin_add_overflow
    TK_BUILTIN_SUB_OVF,     // __builtin_sub_overflow
    TK_BUILTIN_MUL_OVF,     // __builtin_mul_overflow
    TK_BUILTIN_ALLOCA,      // __builtin_alloca / __builtin_alloca_uninitialized
    TK_INT128,         // __int128
    TK_FLOAT32,        // _Float32
    TK_FLOAT64,        // _Float64
    TK_FLOAT32X,       // _Float32x
    TK_FLOAT64X,       // _Float64x

    // C11 / C23 Keywords
    TK_ATOMIC,         // _Atomic
    TK_TYPEOF_UNQUAL,  // typeof_unqual / __typeof_unqual__
    TK_NULLPTR,        // nullptr (C23) / __nullptr
    TK_CONSTEXPR,      // constexpr (C23)
    TK_TRUE,           // true (C23)
    TK_FALSE,          // false (C23)

    // Punctuators & Operators
    TK_LPAREN,      // (
    TK_RPAREN,      // )
    TK_LBRACK,      // [
    TK_RBRACK,      // ]
    TK_LBRACE,      // {
    TK_RBRACE,      // }
    TK_DOT,         // .
    TK_ARROW,       // ->
    TK_INC,         // ++
    TK_DEC,         // --
    TK_AMP,         // &
    TK_STAR,        // *
    TK_PLUS,        // +
    TK_MINUS,       // -
    TK_TILDE,       // ~
    TK_BANG,        // !
    TK_SLASH,       // /
    TK_PERCENT,     // %
    TK_SHL,         // <<
    TK_SHR,         // >>
    TK_LT,          // <
    TK_GT,          // >
    TK_LE,          // <=
    TK_GE,          // >=
    TK_EQ,          // ==
    TK_NE,          // !=
    TK_CARET,       // ^
    TK_PIPE,        // |
    TK_LAND,        // &&
    TK_LOR,         // ||
    TK_QUEST,       // ?
    TK_COLON,       // :
    TK_SEMI,        // ;
    TK_ELLIPSIS,    // ...
    TK_ASSIGN,      // =
    TK_MUL_ASSIGN,  // *=
    TK_DIV_ASSIGN,  // /=
    TK_MOD_ASSIGN,  // %=
    TK_ADD_ASSIGN,  // +=
    TK_SUB_ASSIGN,  // -=
    TK_SHL_ASSIGN,  // <<=
    TK_SHR_ASSIGN,  // >>=
    TK_AND_ASSIGN,  // &=
    TK_XOR_ASSIGN,  // ^=
    TK_OR_ASSIGN,   // |=
    TK_COMMA,       // ,
    TK_HASH,        // #
    TK_HASHHASH,    // ##
    TK_INVALID,     // invalid / stray lexical token (diagnostic already emitted by lexer)

    TK_COUNT
};

// Token flags
enum TokFlags : uint16_t {
    TF_NONE     = 0,
    TF_UNSIGNED = 1 << 0,
    TF_LONG     = 1 << 1,
    TF_LLONG    = 1 << 2,
    TF_FLOAT32  = 1 << 3,
    TF_LDOUBLE  = 1 << 4,
    TF_WIDE     = 1 << 5, // L"..." / L'c' (wchar_t = int32_t)
    TF_HEX      = 1 << 6,
    TF_UTF8     = 1 << 7, // u8"..." / u8'c'
    TF_CHAR16   = 1 << 8, // u"..." / u'c' (char16_t = uint16_t)
    TF_CHAR32   = 1 << 9, // U"..." / U'c' (char32_t = uint32_t)
    TF_BINARY   = 1 << 10,// 0b... / 0B... binary integer literal
};

// ============================================================
// GPU-Resident Virtual File System (VFS)
// ============================================================
struct VfsFileEntry {
    uint32_t path_off;      // offset in vfs_paths
    uint32_t path_len;
    uint32_t dir_off;       // parent directory offset in vfs_paths
    uint32_t dir_len;
    uint32_t data_off;      // offset in vfs_data (NUL-terminated)
    uint32_t data_len;
    uint64_t path_hash;     // hash of canonical path
    int32_t  include_dir_id;// which -I index it came from (-1 if local)
    uint64_t guard_hash;    // 0 if no simple #ifndef GUARD, else FNV-1a of GUARD macro
    uint32_t guard_off;     // offset in vfs_paths
    uint32_t guard_len;
};

struct VfsLookupSlot {
    uint64_t key_hash;      // hash of lookup key (full path or "dir_idx:rel_path")
    uint32_t key_off;       // offset in vfs_keys
    uint32_t key_len;
    int32_t  file_id;       // -1 if empty
};

struct GpuVfs {
    char*          d_data;          // all unique file contents concatenated
    uint32_t       data_size;
    char*          d_paths;         // all file paths
    uint32_t       paths_size;
    VfsFileEntry*  d_files;
    uint32_t       num_files;

    // Open-addressing hash table mapping canonical path -> file_id
    VfsLookupSlot* d_hash;
    char*          d_keys;
    uint32_t       hash_cap;        // power of 2

    // Search paths (in priority order: -I dirs, builtin include/, /usr/include/x86_64-linux-gnu, /usr/include)
    uint32_t*      d_inc_off;
    uint32_t*      d_inc_len;
    uint32_t       num_inc_dirs;

    // CLI -D predefined macros buffer (already formatted as "#define NAME VAL\n")
    char*          d_predefs;
    uint32_t       predefs_len;

    // CLI -include forced header file IDs (processed before every TU)
    int32_t        force_inc_fids[8];
    uint32_t       num_force_inc;
};

// ============================================================
// Translation Unit (TU) Descriptor & SoA Token Stream
// ============================================================
struct TuDesc {
    uint32_t tu_id;
    int32_t  vfs_file_id;
    uint32_t pp_off;        // offset in d_pp_buf
    uint32_t pp_len;        // preprocessed byte length
    uint32_t tok_start;     // start index in global SoA token arrays
    uint32_t tok_count;     // number of tokens in this TU (including trailing TK_EOF)
    uint32_t func_start;    // start index in global function job list
    uint32_t func_count;    // number of defined functions in this TU
    int32_t  error_code;    // 0 if ok
    uint32_t error_line;
    char     error_msg[128];
};

struct TokenStreamSoA {
    char*     d_src;        // contiguous preprocessed source buffer for all TUs
    uint32_t  src_size;
    uint32_t  src_cap;
    uint8_t*  d_kind;       // [total_tokens]
    uint32_t* d_off;        // [total_tokens] byte offset in d_src
    uint32_t* d_len;        // [total_tokens] byte length
    uint64_t* d_val;        // [total_tokens] hash / int val / double bits
    uint16_t* d_flags;      // [total_tokens]
    uint32_t* d_match;      // [total_tokens] matching brace/paren/bracket index (UINT32_MAX if none)
    int32_t*  d_depth;      // [total_tokens] brace depth
    uint32_t* d_line;       // [total_tokens] line number within TU
    uint32_t  total_tokens;
    uint32_t  cap_tokens;
};

// ============================================================
// Function Compilation Job (Phase 3 -> Phase 4/5)
// ============================================================
struct FuncJob {
    uint32_t tu_id;
    uint32_t sym_id;        // symbol index in TU's symbol table
    uint32_t type_id;       // function TypeId in TU's type pool
    uint32_t body_start;    // global token index of '{'
    uint32_t body_end;      // global token index of matching '}'
    uint32_t tok_len;       // body_end - body_start + 1 (used for length-sorted scheduling!)
    uint32_t code_off;      // byte offset in function code arena
    uint32_t code_len;      // generated x86-64 machine code bytes
    uint32_t reloc_off;     // start index in reloc arena
    uint32_t reloc_count;   // number of relocations emitted
    uint32_t text_sec_off;  // final offset inside TU's .text section (after prefix sum)
    int32_t  error_code;
    uint32_t func_flags;    // bit 0: static inline candidate for dead-function elimination
};

// ============================================================
// Per-Stage Timing Profile
// ============================================================
struct CompileProfile {
    double host_vfs_ms;
    double h2d_ms;
    double gpu_preprocess_ms;
    double gpu_lex_dfa_ms;
    double gpu_lex_tok_ms;
    double gpu_struct_idx_ms;
    double gpu_decl_pass_ms;
    double gpu_func_sort_ms;
    double gpu_func_parse_ir_ms;
    double gpu_ir_opt_regalloc_ms;
    double gpu_x86_lower_ms;
    double gpu_elf_build_ms;
    double d2h_ms;
    double host_write_ms;
    double total_wall_ms;
    uint32_t total_tus;
    uint32_t total_funcs;
    uint32_t total_tokens;
    uint64_t total_pp_bytes;
    uint64_t total_code_bytes;
};

// ============================================================
// Shared 9-State Lexical DFA States (used by Preprocessor & Lexer)
// ============================================================
enum LexDfaState : uint8_t {
    S_CODE  = 0,
    S_LCOM  = 1,
    S_BCOM  = 2,
    S_STR   = 3,
    S_STR_E = 4,
    S_CHR   = 5,
    S_CHR_E = 6,
    S_SLASH = 7,
    S_BSTAR = 8
};

static constexpr uint64_t DFA_IDENTITY = 0x0876543210ULL;
