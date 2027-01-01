#pragma once
#include "core/dev_utils.cuh"
#include "core/c_types.hpp"

// ============================================================
// Type Pool & C99 Type Rule Helpers (__device__)
// ============================================================
__device__ inline void tu_init_builtin_types(TuEnv& env) {
    auto set = [&](uint32_t id, uint8_t k, uint8_t u, uint32_t sz, uint16_t al, uint32_t base = 0) {
        TypeRec& t = env.types[id];
        t.kind = k; t.is_unsigned = u; t.is_variadic = 0; t.is_complete = (k != TY_VOID);
        t.is_packed = 0; t.is_vla = 0; t.is_atomic = 0; t.has_fixed_enum_base = 0; t.addr_space = 0;
        t.align = al; t.size = sz; t.base = base;
        t.array_len = 0; t.members_start = 0; t.members_count = 0; t.ptr_tid = UINT32_MAX;
    };
    set(TID_VOID,    TY_VOID,  0, 0,  1);
    set(TID_BOOL,    TY_BOOL,  1, 1,  1);
    set(TID_I8,      TY_I8,    0, 1,  1);
    set(TID_U8,      TY_U8,    1, 1,  1);
    set(TID_I16,     TY_I16,   0, 2,  2);
    set(TID_U16,     TY_U16,   1, 2,  2);
    set(TID_I32,     TY_I32,   0, 4,  4);
    set(TID_U32,     TY_U32,   1, 4,  4);
    set(TID_I64,     TY_I64,   0, 8,  8);
    set(TID_U64,     TY_U64,   1, 8,  8);
    set(TID_F32,     TY_F32,   0, 4,  4);
    set(TID_F64,     TY_F64,   0, 8,  8);
    set(TID_F80,     TY_F80,   0, 16, 16);
    set(TID_VOIDPTR, TY_PTR,   1, 8,  8, TID_VOID);
    set(TID_CHARPTR, TY_PTR,   1, 8,  8, TID_I8);
    set(TID_VA_LIST, TY_VA_LIST, 0, 24, 8); // SysV __va_list_tag[1] = 24 bytes!
    set(TID_I128,    TY_I128,    0, 16, 16);
    set(TID_U128,    TY_U128,    1, 16, 16);
    set(TID_NULLPTR, TY_NULLPTR, 1, 8,  8); // C23 nullptr_t = 8-byte scalar!
    env.types[TID_VOID].ptr_tid = TID_VOIDPTR;
    env.types[TID_I8].ptr_tid   = TID_CHARPTR;
    env.num_types = TID_FIRST_CUSTOM;
}

__device__ __forceinline__ uint32_t tu_alloc_type(TuEnv& env, TypeRec tr) {
    tr.ptr_tid = UINT32_MAX;
    uint32_t id = env.single_threaded ? (env.num_types++) : atomicAdd(&env.num_types, 1u);
    if (id < env.max_types) {
        env.types[id] = tr;
        return id;
    }
    return TID_I32;
}

__device__ __forceinline__ uint32_t tu_make_ptr(TuEnv& env, uint32_t base) {
    if (base == TID_VOID) return TID_VOIDPTR;
    if (base == TID_I8)   return TID_CHARPTR;
    if (base < env.max_types) {
        uint32_t cached = env.single_threaded ? env.types[base].ptr_tid
                                              : *((const volatile uint32_t*)&env.types[base].ptr_tid);
        if (cached != UINT32_MAX && cached < env.max_types) return cached;
    }
    TypeRec t{};
    t.kind = TY_PTR; t.is_unsigned = 1; t.is_complete = 1; t.size = 8; t.align = 8; t.base = base;
    uint32_t id = tu_alloc_type(env, t);
    if (base < env.max_types && id != TID_I32) {
        if (env.single_threaded) {
            env.types[base].ptr_tid = id;
        } else {
            __threadfence();
            uint32_t prev = atomicCAS(&env.types[base].ptr_tid, UINT32_MAX, id);
            if (prev != UINT32_MAX && prev < env.max_types) return prev;
        }
    }
    return id;
}

__device__ __forceinline__ uint32_t tu_make_addr_space(TuEnv& env, uint32_t tid, uint8_t as) {
    if (as == 0 || tid >= env.max_types) return tid;
    if (env.types[tid].addr_space == as) return tid;
    TypeRec tr = env.types[tid];
    tr.addr_space = as;
    tr.ptr_tid = UINT32_MAX;
    if ((tr.kind == TY_STRUCT || tr.kind == TY_UNION || tr.kind == TY_ENUM) && tr.array_len == 0u) {
        tr.array_len = tid;
    }
    return tu_alloc_type(env, tr);
}

__device__ __forceinline__ uint32_t tu_make_array(TuEnv& env, uint32_t elem, uint32_t len, bool complete) {
    const TypeRec& et = env.types[elem];
    TypeRec t{};
    t.kind = TY_ARRAY; t.is_complete = complete ? 1 : 0;
    t.align = et.align ? et.align : 1;
    t.size  = complete ? (et.size * len) : 0;
    t.base  = elem;
    t.array_len = len;
    return tu_alloc_type(env, t);
}

__device__ __forceinline__ bool ty_is_int(const TypeRec& t) {
    return (t.kind >= TY_BOOL && t.kind <= TY_U64) || t.kind == TY_ENUM;
}
__device__ __forceinline__ bool ty_is_float(const TypeRec& t) {
    return t.kind == TY_F32 || t.kind == TY_F64 || t.kind == TY_F80;
}
__device__ __forceinline__ bool ty_is_arith(const TypeRec& t) {
    return ty_is_int(t) || ty_is_float(t);
}
__device__ __forceinline__ bool ty_is_ptr(const TypeRec& t) {
    return t.kind == TY_PTR;
}
__device__ __forceinline__ bool ty_is_scalar(const TypeRec& t) {
    return ty_is_arith(t) || t.kind == TY_PTR || t.kind == TY_NULLPTR;
}

__device__ __forceinline__ uint32_t tu_make_atomic(TuEnv& env, uint32_t tid) {
    if (tid >= env.max_types || env.types[tid].is_atomic) return tid;
    TypeRec tr = env.types[tid];
    tr.is_atomic = 1;
    tr.ptr_tid = UINT32_MAX;
    if (tr.kind != TY_ARRAY) tr.array_len = tid;
    // SysV AMD64 / ISO C11 lock-free atomic alignment: power-of-2 sizes <= 16 bytes align to their size!
    if ((tr.size == 1u || tr.size == 2u || tr.size == 4u || tr.size == 8u || tr.size == 16u) && tr.align < tr.size) {
        tr.align = (uint16_t)tr.size;
    }
    return tu_alloc_type(env, tr);
}

__device__ __forceinline__ uint32_t tu_strip_atomic(TuEnv& env, uint32_t tid) {
    if (tid >= env.max_types || !env.types[tid].is_atomic) return tid;
    const TypeRec& cur_t = env.types[tid];
    if (cur_t.kind != TY_ARRAY && cur_t.array_len < env.max_types) {
        const TypeRec& orig_t = env.types[cur_t.array_len];
        if (!orig_t.is_atomic && orig_t.kind == cur_t.kind &&
            orig_t.size == cur_t.size && orig_t.members_start == cur_t.members_start) {
            return cur_t.array_len;
        }
    }
    TypeRec tr = cur_t;
    tr.is_atomic = 0;
    tr.ptr_tid = UINT32_MAX;
    return tu_alloc_type(env, tr);
}
__device__ __forceinline__ bool ty_is_agg(const TypeRec& t) {
    return t.kind == TY_STRUCT || t.kind == TY_UNION || t.kind == TY_I128 || t.kind == TY_U128;
}
__device__ __forceinline__ bool field_is_unnamed_bitfield(const TuEnv& env, const FieldRec& f) {
    return (f.is_anon || f.name_len == 0) && f.type_id < env.max_types &&
           env.types[f.type_id].kind != TY_STRUCT && env.types[f.type_id].kind != TY_UNION;
}

// C99 Integer Promotion
__device__ __forceinline__ uint32_t ty_int_promote(const TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_BOOL || k == TY_I8 || k == TY_U8 || k == TY_I16 || k == TY_U16) return TID_I32;
    if (k == TY_ENUM) return env.types[tid].is_unsigned ? TID_U32 : TID_I32;
    return tid;
}

// C99 Usual Arithmetic Conversions
__device__ __forceinline__ uint32_t ty_usual_arith(const TuEnv& env, uint32_t t1, uint32_t t2) {
    uint8_t k1 = env.types[t1].kind, k2 = env.types[t2].kind;
    if (k1 == TY_F80 || k2 == TY_F80) return TID_F80;
    if (k1 == TY_F64 || k2 == TY_F64) return TID_F64;
    if (k1 == TY_F32 || k2 == TY_F32) return TID_F32;
    t1 = ty_int_promote(env, t1);
    t2 = ty_int_promote(env, t2);
    k1 = env.types[t1].kind; k2 = env.types[t2].kind;
    if (k1 == TY_U64 || k2 == TY_U64) return TID_U64;
    if (k1 == TY_I64 || k2 == TY_I64) return TID_I64;
    if (k1 == TY_U32 || k2 == TY_U32) return TID_U32;
    return TID_I32;
}

// Array/Function decay to pointer
__device__ __forceinline__ uint32_t ty_decay(TuEnv& env, uint32_t tid) {
    uint8_t k = env.types[tid].kind;
    if (k == TY_ARRAY) return tu_make_ptr(env, env.types[tid].base);
    if (k == TY_FUNC)  return tu_make_ptr(env, tid);
    if (k == TY_VA_LIST) return TID_VOIDPTR;
    return tid;
}

// ============================================================
// SysV AMD64 ABI Struct Passing/Return Classifier
// ============================================================
enum SysvEightbyte : uint8_t {
    SYSV_NO_CLASS = 0,
    SYSV_INT      = 1,
    SYSV_SSE      = 2,
    SYSV_MEM      = 3
};

struct SysvClass {
    uint8_t lo; // bytes [0..7]
    uint8_t hi; // bytes [8..15]
    uint8_t n_eightbytes; // 0 if MEM, 1 if <=8B, 2 if 9..16B
};

__device__ inline void sysv_merge_field(const TuEnv& env, uint32_t tid, uint32_t base_off, uint8_t cls[2], int depth = 0) {
    if (depth > 8 || tid >= env.max_types) return;
    const TypeRec& t = env.types[tid];
    if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
        for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
            const FieldRec& f = env.fields[t.members_start + i];
            if (field_is_unnamed_bitfield(env, f) && f.bit_width == 0) continue;
            if (f.bit_width > 0) {
                uint32_t bit_start = (base_off + f.offset) * 8u + f.bit_offset;
                uint32_t bit_end   = bit_start + f.bit_width;
                if (bit_start < 64u && cls[0] != SYSV_MEM) cls[0] = SYSV_INT;
                if (bit_end > 64u && bit_start < 128u && cls[1] != SYSV_MEM) cls[1] = SYSV_INT;
                continue;
            }
            sysv_merge_field(env, f.type_id, base_off + f.offset, cls, depth + 1);
        }
        return;
    }
    if (t.kind == TY_ARRAY) {
        const TypeRec& et = env.types[t.base];
        for (uint32_t i = 0; i < t.array_len && i < 16; i++) {
            sysv_merge_field(env, t.base, base_off + i * et.size, cls, depth + 1);
        }
        return;
    }
    uint8_t c = (t.kind == TY_F32 || t.kind == TY_F64) ? SYSV_SSE : SYSV_INT;
    if (t.kind == TY_F80) c = SYSV_MEM;
    uint32_t req_align = t.align ? t.align : 1u;
    if ((base_off % req_align) != 0u) {
        cls[0] = SYSV_MEM;
        cls[1] = SYSV_MEM;
        return;
    }
    uint32_t sz = t.size ? t.size : 1u;
    uint32_t eb0 = base_off / 8u;
    uint32_t eb1 = (base_off + sz - 1u) / 8u;
    for (uint32_t eb = eb0; eb <= eb1 && eb < 2u; eb++) {
        if (cls[eb] == SYSV_NO_CLASS) cls[eb] = c;
        else if (cls[eb] != c) {
            if (cls[eb] == SYSV_MEM || c == SYSV_MEM) cls[eb] = SYSV_MEM;
            else cls[eb] = SYSV_INT;
        }
    }
}

__device__ inline SysvClass classify_sysv_agg(const TuEnv& env, uint32_t tid) {
    const TypeRec& t = env.types[tid];
    if (t.size == 0) return {SYSV_NO_CLASS, SYSV_NO_CLASS, 0};
    if (t.size > 16) return {SYSV_MEM, SYSV_MEM, 0};
    uint8_t cls[2] = {SYSV_NO_CLASS, SYSV_NO_CLASS};
    sysv_merge_field(env, tid, 0, cls);
    if (cls[0] == SYSV_MEM || cls[1] == SYSV_MEM) return {SYSV_MEM, SYSV_MEM, 0};
    if (cls[0] == SYSV_NO_CLASS) cls[0] = SYSV_INT;
    uint8_t n = (t.size > 8) ? 2 : 1;
    if (n == 2 && cls[1] == SYSV_NO_CLASS) cls[1] = SYSV_INT;
    return {cls[0], cls[1], n};
}

// ============================================================
// Struct / Union Field Lookup (including recursive anonymous structs/unions!)
// ============================================================
__device__ __forceinline__ const char* tu_str_ptr(const TuEnv& env, const char* d_src, uint32_t off) {
    if (off & 0x80000000u) return env.synth_names + (off & 0x3FFFFFFFu);
    if (off & 0x40000000u) return env.pch_src + (off & 0x3FFFFFFFu);
    return (env.wave_src ? env.wave_src : d_src) + off;
}

__device__ inline bool tu_find_field(
    const TuEnv& env, const char* src, uint32_t agg_tid,
    uint64_t name_hash, const char* name, uint32_t name_len,
    FieldRec& out_field, uint32_t& out_extra_offset, int depth = 0)
{
    if (depth > 12 || agg_tid >= env.max_types) return false;
    const TypeRec& t = env.types[agg_tid];
    if (t.kind != TY_STRUCT && t.kind != TY_UNION) return false;
    for (uint32_t i = 0; i < t.members_count && t.members_start + i < env.max_fields; i++) {
        const FieldRec& f = env.fields[t.members_start + i];
        if (!f.is_anon && f.name_hash == name_hash && f.name_len == name_len &&
            dev_streq(tu_str_ptr(env, src, f.name_off), f.name_len, name, name_len)) {
            out_field = f;
            out_extra_offset = 0;
            return true;
        }
        if (f.is_anon && f.type_id < env.max_types &&
            (env.types[f.type_id].kind == TY_STRUCT || env.types[f.type_id].kind == TY_UNION)) {
            FieldRec sub{};
            uint32_t sub_off = 0;
            if (tu_find_field(env, src, f.type_id, name_hash, name, name_len, sub, sub_off, depth + 1)) {
                out_field = sub;
                out_extra_offset = f.offset + sub_off;
                return true;
            }
        }
    }
    return false;
}

// ============================================================
// Top-Level Symbol Table Lookup & Insert
// ============================================================
// Read-only / single-threaded fast lookup (full L1D caching, zero volatile!)
__device__ __forceinline__ int32_t tu_find_sym_ro(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    int32_t idx = htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))];
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = s.next_hash;
    }
    return -1;
}

__device__ __forceinline__ void tu_hot_update_sym(
    TuEnv& env, uint64_t h, uint32_t len, int32_t sid, uint8_t kind, uint32_t tid)
{
    DeclHotCache* hc = env.hot_cache;
    if (env.single_threaded && hc && len > 0) {
        uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
        hc->sym_h[cs]    = h;
        hc->sym_meta[cs] = (len << 8) | (uint32_t)kind;
        hc->sym_id[cs]   = sid;
        hc->sym_tid[cs]  = tid;
    }
}

__device__ inline int32_t tu_find_sym(
    const TuEnv& env, const char* src, const int32_t* htab,
    uint64_t h, const char* name, uint32_t len)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == h && (meta >> 8) == len) return hc->sym_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->sym_h[cs]    = h;
                hc->sym_meta[cs] = (len << 8) | (res >= 0 ? (uint32_t)env.syms[res].kind : 0xFFu);
                hc->sym_id[cs]   = res;
                hc->sym_tid[cs]  = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
                if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) return hc->tag_id[cs];
                int32_t res = tu_find_sym_ro(env, src, htab, h, name, len);
                hc->tag_h[cs]   = h;
                hc->tag_len[cs] = len;
                hc->tag_id[cs]  = res;
                hc->tag_tid[cs] = (res >= 0) ? env.syms[res].type_id : 0u;
                return res;
            }
        }
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    if (env.sym_hash_ro && htab == env.sym_hash) {
        return tu_find_sym_ro(env, src, htab, h, name, len);
    }
    // Fast L1-cached lookup first: symbols inserted in Decl pass are immutable and never deleted!
    // Only fall back to volatile (L1-bypass) if not found (rare implicit extern added concurrently during ParseIR).
    int32_t ro_hit = tu_find_sym_ro(env, src, htab, h, name, len);
    if (ro_hit >= 0) return ro_hit;
    int32_t idx = *((const volatile int32_t*)&htab[(uint32_t)(h & (TU_SYM_HASH_CAP - 1))]);
    int steps = 0;
    while (idx >= 0 && (uint32_t)idx < env.max_syms && steps++ < 4096) {
        const SymRec& s = env.syms[idx];
        if (s.name_hash == h && s.name_len == len &&
            dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, name, len)) {
            return idx;
        }
        idx = *((const volatile int32_t*)&s.next_hash);
    }
    return -1;
}

// Zero-GDDR6-load typedef lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_typedef_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) {
                    out_tid = hc->sym_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | kd;
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = td;
            if (kd == SYM_TYPEDEF) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

// Lookup typedef type_id AND its 6-bit const_mask (additive helper, preserves hot-cache speed)
__device__ __forceinline__ bool tu_lookup_typedef_tid_cm(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len,
    uint32_t& out_tid, uint8_t& out_cm)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_SYM_CAP - 1u));
            uint32_t meta = hc->sym_meta[cs];
            if (hc->sym_h[cs] == h && (meta >> 8) == len) {
                if ((meta & 0xFFu) == SYM_TYPEDEF) {
                    out_tid = hc->sym_tid[cs];
                    int32_t sid = hc->sym_id[cs];
                    out_cm = (sid >= 0 && (uint32_t)sid < env.max_syms) ? env.syms[sid].const_mask : 0u;
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.sym_hash, h, name, len);
            uint32_t kd = (res >= 0) ? (uint32_t)env.syms[res].kind : 0xFFu;
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->sym_h[cs]    = h;
            hc->sym_meta[cs] = (len << 8) | kd;
            hc->sym_id[cs]   = res;
            hc->sym_tid[cs]  = td;
            if (kd == SYM_TYPEDEF) {
                out_tid = td;
                out_cm  = env.syms[res].const_mask;
                return true;
            }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.sym_hash, h, name, len);
    if (sid >= 0 && env.syms[sid].kind == SYM_TYPEDEF) {
        out_tid = env.syms[sid].type_id;
        out_cm  = env.syms[sid].const_mask;
        return true;
    }
    return false;
}

// Zero-GDDR6-load struct/union/enum tag lookup on SMEM hot-cache hit!
__device__ __forceinline__ bool tu_lookup_tag_tid(
    const TuEnv& env, const char* src, uint64_t h, const char* name, uint32_t len, uint32_t& out_tid)
{
    if (env.single_threaded) {
        DeclHotCache* hc = env.hot_cache;
        if (hc && len > 0) {
            uint32_t cs = (uint32_t)(h & (DHC_TAG_CAP - 1u));
            if (hc->tag_h[cs] == h && hc->tag_len[cs] == len) {
                if (hc->tag_id[cs] >= 0) {
                    out_tid = hc->tag_tid[cs];
                    return true;
                }
                return false;
            }
            int32_t res = tu_find_sym_ro(env, src, env.tag_hash, h, name, len);
            uint32_t td = (res >= 0) ? env.syms[res].type_id : 0u;
            hc->tag_h[cs]   = h;
            hc->tag_len[cs] = len;
            hc->tag_id[cs]  = res;
            hc->tag_tid[cs] = td;
            if (res >= 0) { out_tid = td; return true; }
            return false;
        }
    }
    int32_t sid = tu_find_sym(env, src, env.tag_hash, h, name, len);
    if (sid >= 0) {
        out_tid = env.syms[sid].type_id;
        return true;
    }
    return false;
}

__device__ inline int32_t tu_add_sym(
    TuEnv& env, int32_t* htab, const SymRec& rec)
{
    if (env.single_threaded) {
        uint32_t idx = env.num_syms++;
        if (idx >= env.max_syms) return -1;
        uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
        env.syms[idx] = rec;
        env.syms[idx].next_hash = htab[slot];
        htab[slot] = (int32_t)idx;
        DeclHotCache* hc = env.hot_cache;
        if (hc && rec.name_len > 0) {
            if (htab == env.sym_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_SYM_CAP - 1u));
                hc->sym_h[cs]    = rec.name_hash;
                hc->sym_meta[cs] = (rec.name_len << 8) | (uint32_t)rec.kind;
                hc->sym_id[cs]   = (int32_t)idx;
                hc->sym_tid[cs]  = rec.type_id;
            } else if (htab == env.tag_hash) {
                uint32_t cs = (uint32_t)(rec.name_hash & (DHC_TAG_CAP - 1u));
                hc->tag_h[cs]   = rec.name_hash;
                hc->tag_len[cs] = rec.name_len;
                hc->tag_id[cs]  = (int32_t)idx;
                hc->tag_tid[cs] = rec.type_id;
            }
        }
        return (int32_t)idx;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return -1;
    env.syms[idx] = rec;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(rec.name_hash & (TU_SYM_HASH_CAP - 1));
    // Proper lock-free CAS prepend with threadfence so readers NEVER see uninitialized next_hash!
    int32_t old = *((volatile int32_t*)&htab[slot]);
    for (int tries = 0; tries < 64; tries++) {
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&htab[slot], old, (int32_t)idx);
        if (prev == old) break;
        old = prev;
    }
    return (int32_t)idx;
}

// Race-free struct/union/enum tag lookup-or-create (prevents parallel Phase 3B-Func duplicate tag TypeRecs!)
__device__ inline uint32_t tu_get_or_add_tag_tid(
    TuEnv& env, const char* src, uint64_t h, uint32_t off, uint32_t len, uint8_t ty_kind)
{
    uint32_t tid = 0u;
    if (tu_lookup_tag_tid(env, src, h, src + off, len, tid)) return tid;
    bool is_enum = (ty_kind == TY_ENUM);
    TypeRec tr{};
    tr.kind        = ty_kind;
    tr.is_complete = is_enum ? 1 : 0;
    tr.align       = is_enum ? 4 : 1;
    tr.size        = is_enum ? 4 : 0;
    tid = tu_alloc_type(env, tr);
    uint32_t pch_tag = (src == env.pch_src && env.pch_src != env.wave_src) ? 0x40000000u : 0u;
    SymRec sr{};
    sr.name_hash  = h;
    sr.name_off   = (off & 0x80000000u) ? off : (off | pch_tag);
    sr.name_len   = len;
    sr.type_id    = tid;
    sr.kind       = SYM_TAG;
    sr.is_defined = is_enum ? 1 : 0;
    if (env.single_threaded) {
        tu_add_sym(env, env.tag_hash, sr);
        return tid;
    }
    uint32_t idx = atomicAdd(&env.num_syms, 1u);
    if (idx >= env.max_syms) return tid;
    env.syms[idx] = sr;
    env.syms[idx].next_hash = -1;
    uint32_t slot = (uint32_t)(h & (TU_SYM_HASH_CAP - 1));
    const char* nm = src + off;
    int32_t old = *((volatile int32_t*)&env.tag_hash[slot]);
    for (int tries = 0; tries < 64; tries++) {
        int32_t cur_i = old;
        int steps = 0;
        while (cur_i >= 0 && (uint32_t)cur_i < env.max_syms && steps++ < 4096) {
            const SymRec& s = env.syms[cur_i];
            if (s.name_hash == h && s.name_len == len &&
                dev_streq(tu_str_ptr(env, src, s.name_off), s.name_len, nm, len)) {
                return s.type_id;
            }
            cur_i = *((const volatile int32_t*)&s.next_hash);
        }
        env.syms[idx].next_hash = old;
        __threadfence();
        int32_t prev = atomicCAS(&env.tag_hash[slot], old, (int32_t)idx);
        if (prev == old) return tid;
        old = prev;
    }
    return tid;
}

// L2-coherent read helpers (bypass L1D across cooperative grid.sync() passes!)
__device__ __forceinline__ uint8_t dev_ld_cg_u8(const uint8_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint8_t)v;
}

__device__ __forceinline__ uint16_t dev_ld_cg_u16(const uint16_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=r"(v) : "l"(p));
    return (uint16_t)v;
}

__device__ __forceinline__ uint32_t dev_ld_cg_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Fast 64-bit aligned byte zeroing for lazy .data / .rodata allocation
__device__ __forceinline__ void tu_zero_bytes(uint8_t* buf, uint32_t s, uint32_t e, uint32_t cap) {
    if (!buf) return;
    if (e > cap) e = cap;
    if (s >= e) return;
    uint32_t p = s;
    if (e - s >= 16u) {
        uintptr_t base = (uintptr_t)buf;
        while (p < e && ((base + p) & 7u) != 0u) buf[p++] = 0u;
        uint64_t* p64 = (uint64_t*)(buf + p);
        uint32_t n64 = (e - p) >> 3;
        for (uint32_t i = 0u; i < n64; i++) p64[i] = 0ULL;
        p += (n64 << 3);
    }
    while (p < e) buf[p++] = 0u;
}

// Allocate aligned bytes in TU's .rodata / .data / .bss (aligns BOTH start offset AND size!)
// Lazily zeroes [old_size, off + padded) (including alignment padding!) when buf != nullptr.
__device__ inline uint32_t tu_alloc_aligned(
    uint32_t* size_ptr, uint32_t cap, uint32_t bytes, uint32_t align, bool single_threaded,
    uint8_t* buf = nullptr)
{
    if (align == 0) align = 1u;
    uint32_t padded = (bytes + align - 1u) & ~(align - 1u);
    if (padded == 0) padded = align;
    uint32_t old = 0u, off = 0u, nxt = 0u;
    if (single_threaded) {
        old = *size_ptr;
        off = (old + align - 1u) & ~(align - 1u);
        nxt = off + padded;
        if (nxt > cap) return 0u;
        *size_ptr = nxt;
    } else if (align <= 1u) {
        old = atomicAdd(size_ptr, padded);
        off = old;
        nxt = off + padded;
        if (nxt > cap) return 0u;
    } else {
        old = *size_ptr;
        while (true) {
            off = (old + align - 1u) & ~(align - 1u);
            nxt = off + padded;
            if (nxt > cap) return 0u;
            uint32_t prev = atomicCAS(size_ptr, old, nxt);
            if (prev == old) break;
            old = prev;
        }
    }
    if (buf) tu_zero_bytes(buf, old, nxt, cap);
    return off;
}

__device__ inline uint32_t tu_alloc_rodata(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.rodata_size, env.rodata_cap, bytes, align, env.single_threaded != 0, env.rodata);
}

__device__ inline uint32_t tu_alloc_data(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.data_size, env.data_cap, bytes, align, env.single_threaded != 0, env.data);
}

__device__ inline uint32_t tu_alloc_bss(TuEnv& env, uint32_t bytes, uint32_t align) {
    return tu_alloc_aligned(&env.bss_size, 0x7FFFFFFFu, bytes, align, env.single_threaded != 0);
}

__device__ inline uint32_t tu_alloc_asm_text(TuEnv& env, uint32_t bytes) {
    if (!env.asm_text || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.asm_text_used += bytes, env.asm_text_used - bytes)
                                       : atomicAdd(&env.asm_text_used, bytes);
    if (off + bytes > env.asm_text_cap) return UINT32_MAX;
    return off;
}

__device__ inline uint32_t tu_alloc_synth(TuEnv& env, uint32_t bytes) {
    if (!env.synth_names || bytes == 0) return UINT32_MAX;
    uint32_t off = env.single_threaded ? (env.synth_used += bytes, env.synth_used - bytes)
                                       : atomicAdd(&env.synth_used, bytes);
    if (off + bytes > env.synth_cap) return UINT32_MAX;
    return off;
}

// Register or find custom ELF section (__attribute__((section("...")))) -> returns SymSection (1..4 or >=5)
__device__ inline uint8_t tu_get_or_add_custom_sec(
    TuEnv& env, const char* src, uint32_t name_off, uint32_t name_len,
    bool is_exec, bool is_const, bool is_nobits, uint32_t align)
{
    if (name_len == 0) return is_exec ? SEC_TEXT : (is_nobits ? SEC_BSS : SEC_DATA);
    const char* nm = tu_str_ptr(env, src, name_off);
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".text")) return SEC_TEXT;
    if (name_len == 7 && dev_streq_cstr(nm, 7, ".rodata")) return SEC_RODATA;
    if (name_len == 5 && dev_streq_cstr(nm, 5, ".data")) return SEC_DATA;
    if (name_len == 4 && dev_streq_cstr(nm, 4, ".bss")) return SEC_BSS;
    if (!env.custom_secs || env.max_custom_secs == 0) return is_exec ? SEC_TEXT : SEC_DATA;

    uint64_t h = fnv1a_hash(nm, name_len);
    // Determine write flag: writable unless exec or const-without-.data-prefix
    bool force_write = (name_len >= 5 && dev_streq_cstr(nm, 5, ".data")) ||
                       (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss")) ||
                       (name_len >= 10 && dev_streq_cstr(nm, 10, ".init.data")) ||
                       (name_len >= 11 && dev_streq_cstr(nm, 11, ".init.setup")) ||
                       (name_len >= 8 && dev_streq_cstr(nm, 8, ".discard"));
    bool force_nobits = is_nobits && (name_len >= 4 && dev_streq_cstr(nm, 4, ".bss"));
    bool want_write = !is_exec && (force_write || !is_const);

    uint32_t cur_n = env.single_threaded ? env.num_custom_secs : *((volatile uint32_t*)&env.num_custom_secs);
    for (uint32_t i = 0; i < cur_n && i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        const char* cnm = tu_str_ptr(env, src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == name_len && dev_streq(cnm, cs.name_len, nm, name_len)) {
            if (is_exec) cs.is_exec = 1;
            if (want_write) cs.is_write = 1;
            if (!force_nobits) cs.is_nobits = 0;
            if (align > cs.align) cs.align = align;
            return (uint8_t)(SEC_FIRST_CUSTOM + i);
        }
    }
    uint32_t idx = env.single_threaded ? (env.num_custom_secs++) : atomicAdd(&env.num_custom_secs, 1u);
    if (idx >= env.max_custom_secs) return is_exec ? SEC_TEXT : SEC_DATA;
    CustomSecRec& cs = env.custom_secs[idx];
    cs.name_hash = h;
    cs.name_off  = name_off;
    cs.name_len  = name_len;
    cs.is_exec   = is_exec ? 1 : 0;
    cs.is_write  = want_write ? 1 : 0;
    cs.is_nobits = force_nobits ? 1 : 0;
    cs.is_tls    = 0;
    cs.align     = align ? align : 1;
    cs.size      = 0;
    cs.reloc_cnt = 0;
    return (uint8_t)(SEC_FIRST_CUSTOM + idx);
}

// Register or find ELF TLS section (.tdata for initialized TLS, .tbss for zero-initialized TLS)
__device__ inline uint8_t tu_get_or_add_tls_sec(
    TuEnv& env, const char* src, bool is_nobits, uint32_t align)
{
    if (!env.custom_secs || env.max_custom_secs == 0) return is_nobits ? SEC_BSS : SEC_DATA;
    const char* want_nm = is_nobits ? ".tbss" : ".tdata";
    uint32_t    want_ln = is_nobits ? 5u : 6u;
    uint64_t    h       = fnv1a_hash(want_nm, want_ln);
    uint32_t cur_n = env.single_threaded ? env.num_custom_secs : *((volatile uint32_t*)&env.num_custom_secs);
    for (uint32_t i = 0; i < cur_n && i < env.max_custom_secs; i++) {
        CustomSecRec& cs = env.custom_secs[i];
        const char* cnm = tu_str_ptr(env, src, cs.name_off);
        if (cs.name_hash == h && cs.name_len == want_ln && dev_streq(cnm, cs.name_len, want_nm, want_ln)) {
            cs.is_tls = 1;
            if (align > cs.align) cs.align = align;
            return (uint8_t)(SEC_FIRST_CUSTOM + i);
        }
    }
    uint32_t soff = tu_alloc_synth(env, want_ln + 1u);
    if (soff == UINT32_MAX) return is_nobits ? SEC_BSS : SEC_DATA;
    for (uint32_t k = 0; k < want_ln; k++) env.synth_names[soff + k] = want_nm[k];
    env.synth_names[soff + want_ln] = '\0';
    uint32_t idx = env.single_threaded ? (env.num_custom_secs++) : atomicAdd(&env.num_custom_secs, 1u);
    if (idx >= env.max_custom_secs) return is_nobits ? SEC_BSS : SEC_DATA;
    CustomSecRec& cs = env.custom_secs[idx];
    cs.name_hash = h;
    cs.name_off  = 0x80000000u | soff;
    cs.name_len  = want_ln;
    cs.is_exec   = 0;
    cs.is_write  = 1;
    cs.is_nobits = is_nobits ? 1 : 0;
    cs.is_tls    = 1;
    cs.align     = align ? align : 1;
    cs.size      = 0;
    cs.reloc_cnt = 0;
    return (uint8_t)(SEC_FIRST_CUSTOM + idx);
}

// Structural type compatibility check (for C11 _Generic and __builtin_types_compatible_p)
__device__ inline bool ty_are_compatible(const TuEnv& env, uint32_t t1, uint32_t t2, int depth = 0) {
    if (t1 == t2) return true;
    if (depth > 8 || t1 >= env.max_types || t2 >= env.max_types) return false;
    const TypeRec& a = env.types[t1];
    const TypeRec& b = env.types[t2];
    auto enum_underlying_kind = [](const TypeRec& e) -> uint8_t {
        if (e.size == 1) return e.is_unsigned ? TY_U8 : TY_I8;
        if (e.size == 2) return e.is_unsigned ? TY_U16 : TY_I16;
        if (e.size == 8) return e.is_unsigned ? TY_U64 : TY_I64;
        return e.is_unsigned ? TY_U32 : TY_I32;
    };
    if (a.kind == TY_ENUM && b.kind == enum_underlying_kind(a)) return true;
    if (b.kind == TY_ENUM && a.kind == enum_underlying_kind(b)) return true;
    if (a.kind != b.kind) return false;
    if (a.kind == TY_PTR) return ty_are_compatible(env, a.base, b.base, depth + 1);
    if (a.kind == TY_ARRAY) {
        if (a.is_complete && b.is_complete && a.array_len != b.array_len) return false;
        return ty_are_compatible(env, a.base, b.base, depth + 1);
    }
    if (a.kind == TY_STRUCT || a.kind == TY_UNION || a.kind == TY_ENUM) {
        uint32_t ca = (a.array_len != 0u && a.array_len < env.max_types) ? a.array_len : t1;
        uint32_t cb = (b.array_len != 0u && b.array_len < env.max_types) ? b.array_len : t2;
        return ca == cb;
    }
    if (a.kind == TY_FUNC) return ty_are_compatible(env, a.base, b.base, depth + 1) && a.members_count == b.members_count;
    return a.size == b.size && a.is_unsigned == b.is_unsigned;
}

// Remap a canonical TU's SymRec id into a duplicate TU's SymRec id by symbol name hash.
__device__ __forceinline__ int32_t icf_remap_sym(
    const TuEnv& canon_env, const TuEnv& dup_env, const char* d_src, uint32_t csid)
{
    if (csid >= canon_env.num_syms) return -1;
    const SymRec& csr = canon_env.syms[csid];
    if (csr.name_len == 0) return -1;
    const char* nm = tu_str_ptr(canon_env, d_src, csr.name_off);
    return tu_find_sym_ro(dup_env, d_src, dup_env.sym_hash, csr.name_hash, nm, csr.name_len);
}
