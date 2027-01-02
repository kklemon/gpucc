#pragma once
#include "x86_defs.hpp"
#include "types.hpp"
#include "diag.hpp"
#include <stdint.h>

// ============================================================
// Pure POD C99 Type System, Symbol Table & TU Environment Layout
// (Shared between GPU device kernels and host C++ code)
// ============================================================

enum TypeKind : uint8_t {
    TY_VOID = 0,
    TY_BOOL,
    TY_I8,
    TY_U8,
    TY_I16,
    TY_U16,
    TY_I32,
    TY_U32,
    TY_I64,
    TY_U64,
    TY_F32,
    TY_F64,
    TY_F80,     // long double (16-byte LP64 storage, computed via double)
    TY_PTR,
    TY_ARRAY,
    TY_FUNC,
    TY_STRUCT,
    TY_UNION,
    TY_ENUM,
    TY_VA_LIST, // __builtin_va_list (24-byte SysV struct[1] array!)
    TY_I128,    // __int128 (16-byte SysV SYSV_INT+SYSV_INT)
    TY_U128,    // unsigned __int128 / __uint128_t (16-byte SysV SYSV_INT+SYSV_INT)
    TY_NULLPTR  // C23 nullptr_t (8-byte pointer-aligned scalar, distinct from void*)
};

enum BuiltinTypeId : uint32_t {
    TID_VOID    = 0,
    TID_BOOL    = 1,
    TID_I8      = 2,
    TID_U8      = 3,
    TID_I16     = 4,
    TID_U16     = 5,
    TID_I32     = 6,
    TID_U32     = 7,
    TID_I64     = 8,
    TID_U64     = 9,
    TID_F32     = 10,
    TID_F64     = 11,
    TID_F80     = 12,
    TID_VOIDPTR = 13,
    TID_CHARPTR = 14,
    TID_VA_LIST = 15,
    TID_I128    = 16,
    TID_U128    = 17,
    TID_NULLPTR = 18,
    TID_FIRST_CUSTOM = 19
};

struct TypeRec {
    uint8_t  kind;
    uint8_t  is_unsigned;
    uint8_t  is_variadic;    // for TY_FUNC
    uint8_t  is_complete;    // for TY_STRUCT / TY_UNION / TY_ARRAY
    uint8_t  is_packed;      // __attribute__((packed))
    uint8_t  is_vla : 2;     // C99 VLA
    uint8_t  is_atomic : 1;  // C11 _Atomic type
    uint8_t  has_fixed_enum_base : 1; // C23 `enum E : T` fixed underlying type
    uint8_t  addr_space : 4; // 0=normal, 1=__seg_gs, 2=__seg_fs
    uint16_t align;
    uint32_t size;
    uint32_t base;           // pointee / element / return type
    uint32_t array_len;      // for TY_ARRAY
    uint32_t members_start;  // start in FieldRec[] (structs/unions) or ParamRec[] (funcs)
    uint32_t members_count;
    uint32_t ptr_tid;        // cached pointer-to-this type ID (UINT32_MAX if none)
};

struct FieldRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint32_t offset;         // byte offset in struct/union
    uint8_t  bit_offset;     // bit offset within storage unit (0..63)
    uint8_t  bit_width;      // 0 = normal field, >0 = bitfield width in bits
    uint8_t  is_anon    : 2;
    uint8_t  const_mask : 6; // bits 0..5: const at pointer depth 0..5 (0 bytes added!)
    uint8_t  pad;            // bit 0 stashes per-field SF_PACKED until layout
};

static_assert(sizeof(FieldRec) == 32, "FieldRec must remain 32 bytes");

struct FuncParamRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  const_mask;     // bits 0..5: const at pointer depth 0..5
    uint8_t  pad[3];
};

static_assert(sizeof(FuncParamRec) == 24, "FuncParamRec must remain 24 bytes");

enum SymKind : uint8_t {
    SYM_VAR     = 0,
    SYM_FUNC    = 1,
    SYM_TYPEDEF = 2,
    SYM_ENUMVAL = 3,
    SYM_TAG     = 4
};

enum SymLinkage : uint8_t {
    LINK_EXTERN = 0,
    LINK_GLOBAL = 1,
    LINK_STATIC = 2,
    LINK_LOCAL  = 3
};

enum SymSection : uint8_t {
    SEC_UNDEF  = 0,
    SEC_TEXT   = 1,
    SEC_RODATA = 2,
    SEC_DATA   = 3,
    SEC_BSS    = 4,
    SEC_FIRST_CUSTOM = 5, // 5..68 map to env.custom_secs[sec - 5]
    SEC_COMMON = 254,     // -fcommon tentative global definition (ELF SHN_COMMON = 0xfff2, val = alignment)
    SEC_REGVAR = 255      // global register variable (`register T x asm("rsp")`), no storage!
};

static constexpr uint32_t MAX_CUSTOM_SECS_TU = 64;
static constexpr uint32_t MAX_CDATA_ITEMS_TU = 512;

GPUCC_CF_HD constexpr inline bool sec_is_custom(uint8_t sec) {
    return sec >= SEC_FIRST_CUSTOM && sec < (uint8_t)(SEC_FIRST_CUSTOM + MAX_CUSTOM_SECS_TU);
}

struct CustomSecRec {
    uint64_t name_hash;
    uint32_t name_off;   // byte offset in d_src (unquoted) or 0x80000000u|synth_off
    uint32_t name_len;
    uint8_t  is_exec;    // SHF_ALLOC | SHF_EXECINSTR
    uint8_t  is_write;   // SHF_WRITE (0 => read-only SHF_ALLOC)
    uint8_t  is_nobits;  // SHT_NOBITS (.bss* / .tbss*)
    uint8_t  is_tls;     // SHF_TLS (.tdata* / .tbss*)
    uint32_t align;
    uint32_t size;
    uint32_t reloc_cnt;
};

struct CustomDataItem {
    uint32_t sym_id;
    uint32_t data_off;   // source offset in env.data (UINT32_MAX if nobits/zero)
    uint32_t size;
    uint32_t align;
    uint32_t sec_off;
    uint8_t  sec_idx;
    uint8_t  pad[3];
};

enum SymExtraFlags : uint8_t {
    SYMF_NONE      = 0,
    SYMF_HAS_PROTO = 1u << 0, // declared with explicit parameter prototype (including `(void)`)
    SYMF_KR_EMPTY  = 1u << 1, // declared with unprototyped `()`
    // (1u << 2) reserved for SYMF_GNU_EXT_INLINE in decl_top_fast.cuh
    SYMF_TLS       = 1u << 3, // _Thread_local / thread_local / __thread
    SYMF_CONSTEXPR = 1u << 4, // C23 constexpr object
    SYMF_ATOMIC    = 1u << 5, // C11 _Atomic object or typedef
    SYMF_NOINLINE  = 1u << 6, // __attribute__((noinline)) / [[gnu::noinline]]
    SYMF_INLINE    = 1u << 7, // inline / __inline__ / __attribute__((always_inline))
};

enum SymExtraFlags2 : uint8_t {
    SYMF2_NONE          = 0,
    // bits 0..1 reserved for PENDF_CTOR / PENDF_DTOR in decl_top_fast.cuh
    SYMF2_ALWAYS_INLINE = 1u << 2, // __attribute__((always_inline)) / __always_inline__ / [[gnu::always_inline]]
    SYMF2_VIS_SHIFT     = 3,
    SYMF2_VIS_MASK      = 3u << 3, // ELF STV_* visibility (0=DEFAULT, 1=INTERNAL, 2=HIDDEN, 3=PROTECTED)
    SYMF2_VIS_EXPLICIT  = 1u << 5, // explicit __attribute__((visibility(...))) / [[gnu::visibility(...)]] / #pragma GCC visibility
};

struct SymRec {
    uint64_t name_hash;
    uint32_t name_off;
    uint32_t name_len;
    uint32_t type_id;
    uint8_t  kind;          // SymKind
    uint8_t  linkage;       // SymLinkage
    uint8_t  section;       // SymSection (0..4 standard, >=5 custom)
    uint8_t  is_defined;
    uint8_t  is_referenced;
    uint8_t  is_weak;
    uint8_t  is_alias;
    uint8_t  is_inline_asm;
    uint8_t  const_mask;    // bits 0..5: const at ptr depth 0..5 (SYM_VAR / SYM_TYPEDEF)
    uint8_t  sym_flags;     // SymExtraFlags
    uint8_t  pad_sym[2];
    int64_t  val;
    int32_t  next_hash;
    uint32_t asm_name_off;
    uint32_t asm_name_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t body_start;
    uint32_t body_end;
};

static constexpr uint32_t TU_SYM_HASH_CAP = 16384;
static constexpr uint32_t DHC_SYM_CAP = 256;
static constexpr uint32_t DHC_TAG_CAP = 128;

struct DeclHotCache {
    uint64_t sym_h[DHC_SYM_CAP];
    uint32_t sym_meta[DHC_SYM_CAP];
    int32_t  sym_id[DHC_SYM_CAP];
    uint32_t sym_tid[DHC_SYM_CAP];

    uint64_t tag_h[DHC_TAG_CAP];
    uint32_t tag_len[DHC_TAG_CAP];
    int32_t  tag_id[DHC_TAG_CAP];
    uint32_t tag_tid[DHC_TAG_CAP];

    int64_t  ce_vals[64];
    uint8_t  ce_ops[64];
    uint8_t  ce_vct[64];
};

struct TuEnv {
    TypeRec*      types;
    uint32_t      num_types;
    uint32_t      max_types;

    FieldRec*     fields;
    uint32_t      num_fields;
    uint32_t      max_fields;

    FuncParamRec* params;
    uint32_t      num_params;
    uint32_t      max_params;

    SymRec*       syms;
    uint32_t      num_syms;
    uint32_t      max_syms;
    int32_t*      sym_hash;
    int32_t*      tag_hash;

    uint8_t*      rodata;
    uint32_t      rodata_size;
    uint32_t      rodata_cap;

    uint8_t*      data;
    uint32_t      data_size;
    uint32_t      data_cap;

    uint32_t      bss_size;

    RelocRec*     data_relocs;
    uint32_t      num_data_relocs;
    uint32_t      max_data_relocs;

    char*         synth_names;
    uint32_t      synth_used;
    uint32_t      synth_cap;

    uint32_t      single_threaded;
    uint32_t      sym_hash_ro;
    uint32_t      compile_flags;

    CustomSecRec*   custom_secs;
    uint32_t        num_custom_secs;
    uint32_t        max_custom_secs;
    CustomDataItem* cdata_items;
    uint32_t        num_cdata_items;
    uint32_t        max_cdata_items;

    char*           asm_text;
    uint32_t        asm_text_used;
    uint32_t        asm_text_cap;
    uint32_t        top_asm_offs[64];
    uint32_t        top_asm_lens[64];
    uint32_t        num_top_asms;
    uint32_t        has_real_asm;
    DeclHotCache*   hot_cache;
    const char*     wave_src;
    const char*     pch_src;
    uint8_t         pack_align;
    uint8_t         pack_sp;
    uint8_t         pack_stk[8];
    uint8_t         vis_sp;
    uint8_t         vis_stk[8];
    uint32_t        tu_id;
    GpuDiagRec*     diags;
    uint32_t*       diag_cnt;
    uint32_t        diag_cap;
};

#ifdef __CUDACC__
__host__ __device__ inline uint8_t sym_vis_rank(uint8_t stv) {
    // ELF visibility constraint precedence: STV_DEFAULT(0) < STV_PROTECTED(3) < STV_HIDDEN(2) < STV_INTERNAL(1)
    switch (stv & 3u) {
        case 1u: return 3u; // STV_INTERNAL
        case 2u: return 2u; // STV_HIDDEN
        case 3u: return 1u; // STV_PROTECTED
        default: return 0u; // STV_DEFAULT
    }
}

__host__ __device__ inline void sym_vis_apply(uint8_t& pad0, uint8_t vis, uint8_t has_vis) {
    if (!has_vis) return;
    uint8_t nv = vis & 3u;
    if ((pad0 & SYMF2_VIS_EXPLICIT) == 0u) {
        pad0 = (uint8_t)((pad0 & ~SYMF2_VIS_MASK) | (nv << SYMF2_VIS_SHIFT) | SYMF2_VIS_EXPLICIT);
    } else {
        uint8_t cur_v = (uint8_t)((pad0 >> SYMF2_VIS_SHIFT) & 3u);
        if (sym_vis_rank(nv) > sym_vis_rank(cur_v)) {
            pad0 = (uint8_t)((pad0 & ~SYMF2_VIS_MASK) | (nv << SYMF2_VIS_SHIFT));
        }
    }
}

__host__ __device__ inline uint8_t sym_vis_effective_stv(const SymRec& s, uint32_t compile_flags) {
    if (s.linkage == LINK_STATIC || s.linkage == LINK_LOCAL) return 0u;
    if ((s.pad_sym[0] & SYMF2_VIS_EXPLICIT) != 0u) {
        return (uint8_t)((s.pad_sym[0] >> SYMF2_VIS_SHIFT) & 3u);
    }
    if (s.is_defined != 0u) {
        return cf_default_stv(compile_flags);
    }
    return 0u;
}

__host__ __device__ inline bool sym_is_pic_preemptible(const SymRec& s, uint32_t compile_flags) {
    if (!cf_is_shared_pic(compile_flags)) return false;
    if (s.linkage == LINK_STATIC || s.linkage == LINK_LOCAL) return false;
    if (s.is_defined != 0u && s.section != SEC_UNDEF && sym_vis_effective_stv(s, compile_flags) != 0u) {
        return false;
    }
    return true;
}

__device__ __forceinline__ bool tu_is_pedantic_err(const TuEnv& env) {
    return (env.compile_flags & (3u << 4)) != 0u; // CF_PEDANTIC_ERRORS | CF_WERROR
}

__device__ __forceinline__ bool tu_is_strict_c99(const TuEnv& env) {
    return (env.compile_flags & ((1u << 3) | (1u << 4) | (1u << 5))) != 0u; // CF_STRICT_C99 | CF_PEDANTIC_ERRORS | CF_WERROR
}

__device__ inline void tu_emit_diag(
    const TuEnv& env, uint8_t sev, uint8_t stage,
    uint32_t pp_off, uint32_t tok_len, const char* msg)
{
    diag_emit_tok(env.diags, env.diag_cnt, env.diag_cap, env.tu_id, sev, stage, pp_off, tok_len, msg);
}

__device__ inline void tu_emit_diag_slice(
    const TuEnv& env, uint8_t sev, uint8_t stage,
    uint32_t pp_off, uint32_t tok_len,
    const char* prefix, const char* slice_ptr, uint32_t slice_len, const char* suffix)
{
    diag_emit_tok_slice(env.diags, env.diag_cnt, env.diag_cap, env.tu_id, sev, stage,
                        pp_off, tok_len, prefix, slice_ptr, slice_len, suffix);
}

// Compute 6-bit const qualifier mask across declaration token range [tok_s, tok_e):
// bit 0 = declared object/typedef itself is const; bit d (1..5) = pointee at depth d is const.
__device__ inline uint8_t compute_decl_const_mask(
    const uint8_t* kinds, uint32_t tok_s, uint32_t tok_e, uint8_t base_td_cm = 0u)
{
    bool base_c = (base_td_cm & 1u) != 0u;
    int  nstars = 0;
    uint8_t p_const[6] = {0, 0, 0, 0, 0, 0};
    int pdep = 0, bdep = 0;
    for (uint32_t p = tok_s; p < tok_e; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ATTRIBUTE || k == TK_TYPEOF || k == TK_TYPEOF_UNQUAL || k == TK_ATOMIC || k == TK_ALIGNAS) {
            if (p + 1u < tok_e && __ldg(kinds + p + 1u) == TK_LPAREN) {
                int ad = 1;
                p += 2u;
                while (p < tok_e && ad > 0) {
                    uint8_t ak = __ldg(kinds + p);
                    if (ak == TK_LPAREN) ad++;
                    else if (ak == TK_RPAREN) ad--;
                    p++;
                }
                p--;
            }
            continue;
        }
        if (k == TK_LPAREN) { pdep++; continue; }
        if (k == TK_RPAREN) { if (pdep > 0) pdep--; continue; }
        if (k == TK_LBRACK) { bdep++; continue; }
        if (k == TK_RBRACK) { if (bdep > 0) bdep--; continue; }
        if (bdep > 0 || pdep > 1) continue;
        if (k == TK_ASSIGN || k == TK_COMMA || k == TK_SEMI || k == TK_LBRACE) break;
        if (k == TK_STAR) {
            nstars++;
        } else if (k == TK_CONST) {
            if (nstars == 0) base_c = true;
            else if (nstars <= 6) p_const[nstars - 1] = 1u;
        }
    }
    uint8_t cm = (nstars < 6) ? (uint8_t)((base_td_cm << nstars) & 0x3Fu) : 0u;
    if (base_c && nstars < 6) cm |= (uint8_t)(1u << nstars);
    for (int si = 0; si < nstars && si < 6; si++) {
        int depth_from_top = nstars - 1 - si;
        if (p_const[si] && depth_from_top >= 0 && depth_from_top < 6) {
            cm |= (uint8_t)(1u << depth_from_top);
        }
    }
    return (uint8_t)(cm & 0x3Fu);
}

// C99 §6.2.7 structural type compatibility check (within a single TU's TypeRec pool)
__device__ inline bool ty_c99_types_compatible(
    const TuEnv& env, uint32_t t1, uint32_t t2, int depth = 0)
{
    if (t1 == t2) return true;
    if (depth > 8 || t1 >= env.max_types || t2 >= env.max_types) return t1 == t2;
    const TypeRec& a = env.types[t1];
    const TypeRec& b = env.types[t2];
    if (a.is_atomic != b.is_atomic) return false;
    if (a.kind == TY_ENUM && (b.kind >= TY_BOOL && b.kind <= TY_U64)) {
        return a.size == b.size && a.is_unsigned == b.is_unsigned;
    }
    if (b.kind == TY_ENUM && (a.kind >= TY_BOOL && a.kind <= TY_U64)) {
        return a.size == b.size && a.is_unsigned == b.is_unsigned;
    }
    if (a.kind != b.kind) return false;
    switch (a.kind) {
        case TY_VOID:
        case TY_BOOL:
        case TY_F32:
        case TY_F64:
        case TY_F80:
        case TY_VA_LIST:
        case TY_NULLPTR:
            return a.is_atomic == b.is_atomic;
        case TY_I8: case TY_U8:
        case TY_I16: case TY_U16:
        case TY_I32: case TY_U32:
        case TY_I64: case TY_U64:
        case TY_I128: case TY_U128:
            return a.size == b.size && a.is_unsigned == b.is_unsigned;
        case TY_STRUCT:
        case TY_UNION:
        case TY_ENUM: {
            uint32_t ca = (a.array_len != 0u && a.array_len < env.max_types) ? a.array_len : t1;
            uint32_t cb = (b.array_len != 0u && b.array_len < env.max_types) ? b.array_len : t2;
            return ca == cb;
        }
        case TY_PTR:
            return ty_c99_types_compatible(env, a.base, b.base, depth + 1);
        case TY_ARRAY:
            if (!ty_c99_types_compatible(env, a.base, b.base, depth + 1)) return false;
            if (!a.is_complete || !b.is_complete || a.is_vla || b.is_vla) return true;
            return a.array_len == b.array_len;
        case TY_FUNC: {
            if (!ty_c99_types_compatible(env, a.base, b.base, depth + 1)) return false;
            // If either is an unprototyped K&R declaration (0 params & non-variadic handled via SYMF_HAS_PROTO by caller),
            // structural TY_FUNC check compares parameter lists when both have prototypes:
            if (a.is_variadic != b.is_variadic) return false;
            if (a.members_count != b.members_count) return false;
            for (uint32_t i = 0; i < a.members_count; i++) {
                if (a.members_start + i >= env.max_params || b.members_start + i >= env.max_params) break;
                uint32_t pa = env.params[a.members_start + i].type_id;
                uint32_t pb = env.params[b.members_start + i].type_id;
                // Array/function decay on parameter types if not already decayed
                if (pa < env.max_types && env.types[pa].kind == TY_ARRAY) {
                    uint32_t eb = env.types[pa].base;
                    if (pb < env.max_types && env.types[pb].kind == TY_PTR) {
                        if (!ty_c99_types_compatible(env, eb, env.types[pb].base, depth + 1)) return false;
                        continue;
                    }
                }
                if (pb < env.max_types && env.types[pb].kind == TY_ARRAY) {
                    uint32_t eb = env.types[pb].base;
                    if (pa < env.max_types && env.types[pa].kind == TY_PTR) {
                        if (!ty_c99_types_compatible(env, env.types[pa].base, eb, depth + 1)) return false;
                        continue;
                    }
                }
                if (!ty_c99_types_compatible(env, pa, pb, depth + 1)) return false;
            }
            return true;
        }
        default:
            return t1 == t2;
    }
}
#endif
