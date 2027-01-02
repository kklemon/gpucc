#pragma once
#include "core/dev_utils.cuh"
#include "backend/shared/type_pool.cuh"
#include "backend/shared/x86_enc_dev.cuh"
#include "backend/decl/decl_types.hpp"

// Deduplicated GNU __attribute__ FNV-1a hashes (shared across attribute parser & warp scanners)
namespace decl_attr_hash {
static constexpr uint64_t H_PACKED   = fnv1a_cstr("packed");
static constexpr uint64_t H_PPACKED  = fnv1a_cstr("__packed__");
static constexpr uint64_t H_USED     = fnv1a_cstr("used");
static constexpr uint64_t H_PUSED    = fnv1a_cstr("__used__");
static constexpr uint64_t H_CTOR     = fnv1a_cstr("constructor");
static constexpr uint64_t H_PCTOR    = fnv1a_cstr("__constructor__");
static constexpr uint64_t H_DTOR     = fnv1a_cstr("destructor");
static constexpr uint64_t H_PDTOR    = fnv1a_cstr("__destructor__");
static constexpr uint64_t H_ALIGNED  = fnv1a_cstr("aligned");
static constexpr uint64_t H_PALIGNED = fnv1a_cstr("__aligned__");
static constexpr uint64_t H_WEAK     = fnv1a_cstr("weak");
static constexpr uint64_t H_PWEAK    = fnv1a_cstr("__weak__");
static constexpr uint64_t H_SECTION  = fnv1a_cstr("section");
static constexpr uint64_t H_PSECTION = fnv1a_cstr("__section__");
static constexpr uint64_t H_ALIAS    = fnv1a_cstr("alias");
static constexpr uint64_t H_PALIAS   = fnv1a_cstr("__alias__");
static constexpr uint64_t H_MODE     = fnv1a_cstr("mode");
static constexpr uint64_t H_PMODE    = fnv1a_cstr("__mode__");
static constexpr uint64_t H_CLEANUP  = fnv1a_cstr("cleanup");
static constexpr uint64_t H_PCLEANUP = fnv1a_cstr("__cleanup__");
static constexpr uint64_t H_SEG_GS   = fnv1a_cstr("__seg_gs");
static constexpr uint64_t H_SEG_FS   = fnv1a_cstr("__seg_fs");
static constexpr uint64_t H_TRANSP_UNION  = fnv1a_cstr("transparent_union");
static constexpr uint64_t H_PTRANSP_UNION = fnv1a_cstr("__transparent_union__");
static constexpr uint64_t H_VISIBILITY    = fnv1a_cstr("visibility");
static constexpr uint64_t H_PVISIBILITY   = fnv1a_cstr("__visibility__");
} // namespace decl_attr_hash

__device__ __forceinline__ bool parse_vis_str_dev(const char* s, uint32_t len, uint8_t& out_vis) {
    if (len < 2u || s[0] != '"' || s[len - 1u] != '"') return false;
    const char* p = s + 1u;
    uint32_t n = len - 2u;
    if (n == 7u && dev_streq_cstr(p, 7u, "default"))   { out_vis = 0u; return true; }
    if (n == 8u && dev_streq_cstr(p, 8u, "internal"))  { out_vis = 1u; return true; }
    if (n == 6u && dev_streq_cstr(p, 6u, "hidden"))    { out_vis = 2u; return true; }
    if (n == 9u && dev_streq_cstr(p, 9u, "protected")) { out_vis = 3u; return true; }
    return false;
}

struct TokCursor {
    const TokenStreamSoA* ts;
    const uint8_t*  kinds;
    const uint32_t* offs;
    const uint32_t* lens;
    const uint64_t* vals;
    const char*     src;
    uint32_t pos;
    uint32_t end;
    void*    dscr;

    __device__ __forceinline__ TokCursor()
        : ts(nullptr), kinds(nullptr), offs(nullptr), lens(nullptr), vals(nullptr), src(nullptr), pos(0), end(0), dscr(nullptr) {}
    __device__ __forceinline__ TokCursor(const TokenStreamSoA* ts_, uint32_t pos_, uint32_t end_, void* dscr_ = nullptr)
        : ts(ts_), kinds(ts_->d_kind), offs(ts_->d_off), lens(ts_->d_len), vals(ts_->d_val), src(ts_->d_src),
          pos(pos_), end(end_), dscr(dscr_) {}

    __device__ __forceinline__ uint8_t kind(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(kinds + i) : TK_EOF;
    }
    __device__ __forceinline__ uint32_t tok_off(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(offs + i) : 0;
    }
    __device__ __forceinline__ uint32_t tok_len(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(lens + i) : 0;
    }
    __device__ __forceinline__ uint64_t tok_val(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(vals + i) : 0;
    }
    __device__ __forceinline__ uint16_t tok_flags(uint32_t off = 0) const {
        uint32_t i = pos + off;
        return (i < end) ? __ldg(ts->d_flags + i) : 0;
    }
    __device__ __forceinline__ const char* tok_str(uint32_t off = 0) const {
        return src + tok_off(off);
    }
    __device__ __forceinline__ bool match(uint8_t k) {
        if (kind() == k) { pos++; return true; }
        return false;
    }
    __device__ __forceinline__ void skip_balanced(uint8_t open_k, uint8_t close_k) {
        if (kind() != open_k) return;
        if (open_k == TK_LBRACE) {
            uint32_t m = __ldg(ts->d_match + pos);
            if (m != UINT32_MAX && m < end) { pos = m + 1; return; }
        }
        int d = 1;
        pos++;
        while (pos < end && d > 0) {
            uint8_t k = __ldg(kinds + pos);
            pos++;
            if (k == open_k) d++;
            else if (k == close_k) d--;
        }
    }
};

// Parsed storage class & specifiers flags
enum SpecFlags : uint16_t {
    SF_NONE      = 0,
    SF_TYPEDEF   = 1 << 0,
    SF_EXTERN    = 1 << 1,
    SF_STATIC    = 1 << 2,
    SF_INLINE    = 1 << 3,
    SF_REGISTER  = 1 << 4,
    SF_PACKED    = 1 << 5,
    SF_USED      = 1 << 6,
    SF_CONST     = 1 << 7,
    SF_WEAK      = 1 << 8,
    SF_VOLATILE  = 1 << 9,
    SF_SEG_GS    = 1 << 10,
    SF_SEG_FS    = 1 << 11,
    SF_THREAD    = 1 << 12,
    SF_CONSTEXPR = 1 << 13,
    SF_ATOMIC    = 1 << 14,
    SF_ALIGNAS   = 1 << 15,
};

struct DeclAttrInfo {
    uint32_t sec_off;
    uint32_t sec_len;
    uint32_t alias_off;
    uint32_t alias_len;
    uint32_t asm_off;
    uint32_t asm_len;
    uint64_t cleanup_hash;
    uint32_t cleanup_off;
    uint32_t cleanup_len;
    uint8_t  mode_bytes; // 0 = none, 1=QI, 2=HI, 4=SI, 8=DI, 16=TI
    uint8_t  is_transparent_union;
    uint8_t  vis;        // ELF STV_* (0=default, 1=internal, 2=hidden, 3=protected)
    uint8_t  has_vis;    // 1 if explicit visibility(...) attribute seen
};

// Apply GNU `__attribute__((mode(QI/HI/SI/DI/TI)))` (including trailing attrs after declarator name)
__device__ inline uint32_t apply_mode_bytes_attr(const TuEnv& env, uint32_t tid, uint8_t mode_bytes) {
    if (mode_bytes == 0u || tid >= env.max_types) return tid;
    uint8_t k = env.types[tid].kind;
    bool is_u = (k == TY_U8 || k == TY_U16 || k == TY_U32 || k == TY_U64 || k == TY_U128);
    bool is_s = (k == TY_I8 || k == TY_I16 || k == TY_I32 || k == TY_I64 || k == TY_I128);
    if (!is_u && !is_s) return tid;
    if (mode_bytes == 1u)  return is_u ? TID_U8   : TID_I8;
    if (mode_bytes == 2u)  return is_u ? TID_U16  : TID_I16;
    if (mode_bytes == 4u)  return is_u ? TID_U32  : TID_I32;
    if (mode_bytes == 8u)  return is_u ? TID_U64  : TID_I64;
    if (mode_bytes == 16u) return is_u ? TID_U128 : TID_I128;
    return tid;
}

struct ParsedDecl {
    uint32_t type_id;
    uint32_t name_tok;   // UINT32_MAX if abstract / unnamed
    uint32_t asm_off;
    uint32_t asm_len;
    uint16_t align_override;
    uint16_t flags;
};


struct LocalTypedefTable {
    const LocalTypedefEntry* entries;
    uint32_t count;
    const LocalVar* locals = nullptr;
    const int16_t*  local_hash = nullptr;
    const TuEnv*    env = nullptr;

    __device__ inline int32_t find(const char* src, uint64_t h, const char* nm, uint32_t len) const {
        if (!entries) return -1;
        for (int32_t i = (int32_t)count - 1; i >= 0; i--) {
            const char* p = env ? tu_str_ptr(*env, src, entries[i].off) : (src + entries[i].off);
            if (entries[i].hash == h && entries[i].len == len &&
                dev_streq(p, entries[i].len, nm, len)) {
                return (int32_t)entries[i].type_id;
            }
        }
        return -1;
    }

    __device__ inline int32_t find_local_var(const char* src, uint64_t h, const char* nm, uint32_t len) const {
        if (!locals || !local_hash) return -1;
        int32_t i = (int32_t)local_hash[(uint32_t)(h & 255u)];
        while (i >= 0) {
            const LocalVar& lv = locals[i];
            const char* p = env ? tu_str_ptr(*env, src, lv.name_off) : (src + lv.name_off);
            if (lv.name_hash == h && lv.name_len == len &&
                dev_streq(p, lv.name_len, nm, len)) {
                return i;
            }
            i = (int32_t)lv.prev_local;
        }
        return -1;
    }
};

// Forward declarations for mutual recursion (bounded depth)
static __device__ __noinline__ uint32_t parse_type_specifiers(
    TokCursor& cur, TuEnv& env, uint16_t& out_flags, uint16_t& out_align, int depth,
    const LocalTypedefTable* ltabs = nullptr, DeclAttrInfo* attr = nullptr);
static __device__ __noinline__ uint32_t parse_declarator(
    TokCursor& cur, TuEnv& env, uint32_t base_tid, uint32_t& out_name_tok, bool allow_abstract, int depth,
    const LocalTypedefTable* ltabs = nullptr,
    uint16_t* io_flags = nullptr, uint16_t* io_align = nullptr, DeclAttrInfo* io_attr = nullptr);
static __device__ __noinline__ uint32_t parse_type_name(TokCursor& cur, TuEnv& env, int depth,
    const LocalTypedefTable* ltabs = nullptr);
static __device__ __noinline__ int64_t  parse_const_expr(TokCursor& cur, TuEnv& env, int depth);
static __device__ __noinline__ int64_t  parse_const_expr_checked(
    TokCursor& cur, TuEnv& env, int depth, bool& out_failed, const LocalTypedefTable* ltabs = nullptr);
static __device__ __noinline__ void     ensure_type_complete(TuEnv& env, const TokenStreamSoA* ts, uint32_t tid, void* dscr, int depth = 0);

// Byte length of string literal prefix including opening '"' (1 for "...", 2 for L/u/U"...", 3 for u8"...")
__device__ __forceinline__ uint32_t str_lit_prefix_len(const char* s, uint32_t l, uint16_t fl) {
    if ((fl & TF_UTF8) && l >= 3u && s[0] == 'u' && s[1] == '8' && s[2] == '"') return 3u;
    if ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) && l >= 2u && s[1] == '"') return 2u;
    if (l >= 1u && s[0] == '"') return 1u;
    if (l >= 2u && s[1] == '"') return 2u;
    if (l >= 3u && s[2] == '"') return 3u;
    return 1u;
}

// Scan pointer-pointee const/volatile qualifier bitmask for _Generic and __builtin_types_compatible_p
// (top-level qualifiers at pointer depth 0 are ignored; depths 1..3 are preserved).
__device__ inline uint8_t scan_type_ptr_quals(const TokCursor& cur, uint32_t ts, uint32_t te) {
    uint8_t base_q = 0u;
    uint8_t p_q[4] = {0, 0, 0, 0};
    int nstars = 0, pd = 0, brd = 0;
    for (uint32_t p = ts; p < te; p++) {
        uint8_t tk = __ldg(cur.kinds + p);
        if (tk == TK_LPAREN) { pd++; continue; }
        if (tk == TK_RPAREN) { if (pd > 0) pd--; continue; }
        if (tk == TK_LBRACK) { brd++; continue; }
        if (tk == TK_RBRACK) { if (brd > 0) brd--; continue; }
        if (pd > 0 || brd > 0) continue;
        if (tk == TK_STAR) { if (nstars < 4) nstars++; }
        else if (tk == TK_CONST) {
            if (nstars == 0) base_q |= 1u;
            else if (nstars <= 4) p_q[nstars - 1] |= 1u;
        } else if (tk == TK_VOLATILE) {
            if (nstars == 0) base_q |= 2u;
            else if (nstars <= 4) p_q[nstars - 1] |= 2u;
        }
    }
    uint8_t qm = 0u;
    if (nstars >= 1 && nstars <= 3) qm |= (uint8_t)(base_q << (2 * (nstars - 1)));
    for (int si = 0; si < nstars; si++) {
        int depth_from_top = nstars - 1 - si;
        if (depth_from_top >= 1 && depth_from_top <= 3) {
            qm |= (uint8_t)(p_q[si] << (2 * (depth_from_top - 1)));
        }
    }
    return qm;
}

// Scan top-level (depth 0) const/volatile/restrict qualifier bits on a type-name [ts, te).
__device__ inline uint8_t scan_type_top_quals(const TokCursor& cur, uint32_t ts, uint32_t te) {
    uint8_t base_q = 0u;
    uint8_t top_q = 0u;
    int nstars = 0, pd = 0, brd = 0;
    for (uint32_t p = ts; p < te; p++) {
        uint8_t tk = __ldg(cur.kinds + p);
        if (tk == TK_LPAREN) { pd++; continue; }
        if (tk == TK_RPAREN) { if (pd > 0) pd--; continue; }
        if (tk == TK_LBRACK) { brd++; continue; }
        if (tk == TK_RBRACK) { if (brd > 0) brd--; continue; }
        if (pd > 0 || brd > 0) continue;
        if (tk == TK_STAR) { nstars++; top_q = 0u; }
        else if (tk == TK_CONST) {
            if (nstars == 0) base_q |= 1u;
            else top_q |= 1u;
        } else if (tk == TK_VOLATILE) {
            if (nstars == 0) base_q |= 2u;
            else top_q |= 2u;
        } else if (tk == TK_RESTRICT) {
            if (nstars > 0) top_q |= 4u;
        }
    }
    return (nstars == 0) ? base_q : top_q;
}

__device__ __forceinline__ void tu_upsert_cdata_item(
    TuEnv& env, uint32_t sid, uint32_t doff, uint32_t sz, uint32_t al, uint8_t vsec, bool is_new = false)
{
    if (vsec < SEC_FIRST_CUSTOM || !env.cdata_items) return;
    if (!is_new) {
        for (uint32_t ck = 0; ck < env.num_cdata_items; ck++) {
            if (env.cdata_items[ck].sym_id == sid) {
                env.cdata_items[ck] = {sid, doff, sz, al, 0, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
                return;
            }
        }
    }
    if (env.num_cdata_items < env.max_cdata_items) {
        env.cdata_items[env.num_cdata_items++] = {sid, doff, sz, al, 0, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
    }
}


__device__ inline bool is_type_start(const TokCursor& cur, const TuEnv& env, const LocalTypedefTable* ltabs = nullptr);

// Skip GNU __attribute__((...)), __extension__, __asm__(...), _Alignas(...)
__device__ inline void skip_gnu_attrs(
    TokCursor& cur, TuEnv& env, uint16_t& flags, uint16_t& align_ov,
    uint32_t* asm_off = nullptr, uint32_t* asm_len = nullptr, DeclAttrInfo* attr = nullptr,
    const LocalTypedefTable* ltabs = nullptr)
{
    using namespace decl_attr_hash;

    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_EXTENSION || k == TK_NORETURN) {
            cur.pos++;
            continue;
        }
        if (k == TK_THREAD) {
            flags |= SF_THREAD;
            cur.pos++;
            continue;
        }
        if (k == TK_ATTRIBUTE) {
            cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                uint32_t scan = cur.pos;
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                // Hash-filtered scan: 99.9% of attributes reject in 1 register compare (0 d_src loads!)
                for (uint32_t i = scan; i < cur.pos; i++) {
                    if (cur.ts->d_kind[i] == TK_IDENT) {
                        uint64_t h = cur.ts->d_val[i];
                        if (h == H_PACKED || h == H_PPACKED) {
                            flags |= SF_PACKED;
                        } else if (h == H_USED || h == H_PUSED || h == H_CTOR || h == H_PCTOR || h == H_DTOR || h == H_PDTOR) {
                            flags |= SF_USED;
                        } else if (h == H_WEAK || h == H_PWEAK) {
                            flags |= SF_WEAK;
                        } else if (attr && (h == H_TRANSP_UNION || h == H_PTRANSP_UNION)) {
                            attr->is_transparent_union = 1;
                        } else if ((h == H_SECTION || h == H_PSECTION) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_STR) {
                            if (i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_STR && env.synth_names) {
                                // Concatenate adjacent string literals: e.g. section("__" "fair" "_sched_class") or ".vvar_" "pvclock_page"!
                                uint32_t j = i + 2, tot = 0;
                                while (j < cur.pos && cur.ts->d_kind[j] == TK_STR) {
                                    uint32_t sl = cur.ts->d_len[j];
                                    if (sl >= 2) tot += sl - 2;
                                    j++;
                                }
                                uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                                if (tot > 0 && dst_off != UINT32_MAX) {
                                    uint32_t wp = dst_off;
                                    for (uint32_t k = i + 2; k < j; k++) {
                                        uint32_t so = cur.ts->d_off[k], sl = cur.ts->d_len[k];
                                        if (sl >= 2) {
                                            for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                        }
                                    }
                                    env.synth_names[wp] = '\0';
                                    attr->sec_off = 0x80000000u | dst_off;
                                    attr->sec_len = tot;
                                }
                                i = j - 1;
                            } else {
                                uint32_t so = cur.ts->d_off[i+2], sl = cur.ts->d_len[i+2];
                                if (sl >= 2) { attr->sec_off = so + 1; attr->sec_len = sl - 2; }
                            }
                        } else if ((h == H_ALIAS || h == H_PALIAS) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_STR) {
                            if (i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_STR && env.synth_names) {
                                uint32_t j = i + 2, tot = 0;
                                while (j < cur.pos && cur.ts->d_kind[j] == TK_STR) {
                                    uint32_t sl = cur.ts->d_len[j];
                                    if (sl >= 2) tot += sl - 2;
                                    j++;
                                }
                                uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                                if (tot > 0 && dst_off != UINT32_MAX) {
                                    uint32_t wp = dst_off;
                                    for (uint32_t k = i + 2; k < j; k++) {
                                        uint32_t so = cur.ts->d_off[k], sl = cur.ts->d_len[k];
                                        if (sl >= 2) {
                                            for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                        }
                                    }
                                    env.synth_names[wp] = '\0';
                                    attr->alias_off = 0x80000000u | dst_off;
                                    attr->alias_len = tot;
                                }
                                i = j - 1;
                            } else {
                                uint32_t so = cur.ts->d_off[i+2], sl = cur.ts->d_len[i+2];
                                if (sl >= 2) { attr->alias_off = so + 1; attr->alias_len = sl - 2; }
                            }
                        } else if ((h == H_CLEANUP || h == H_PCLEANUP) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_IDENT) {
                            attr->cleanup_hash = cur.ts->d_val[i+2];
                            attr->cleanup_off  = cur.ts->d_off[i+2];
                            attr->cleanup_len  = cur.ts->d_len[i+2];
                        } else if ((h == H_MODE || h == H_PMODE) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_IDENT) {
                            uint64_t mh = cur.ts->d_val[i+2];
                            if (mh == fnv1a_cstr("QI") || mh == fnv1a_cstr("__QI__")) attr->mode_bytes = 1;
                            else if (mh == fnv1a_cstr("HI") || mh == fnv1a_cstr("__HI__")) attr->mode_bytes = 2;
                            else if (mh == fnv1a_cstr("SI") || mh == fnv1a_cstr("__SI__")) attr->mode_bytes = 4;
                            else if (mh == fnv1a_cstr("DI") || mh == fnv1a_cstr("__DI__") || mh == fnv1a_cstr("word") || mh == fnv1a_cstr("__word__")) attr->mode_bytes = 8;
                            else if (mh == fnv1a_cstr("TI") || mh == fnv1a_cstr("__TI__")) attr->mode_bytes = 16;
                        } else if ((h == H_VISIBILITY || h == H_PVISIBILITY) && attr &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN && cur.ts->d_kind[i+2] == TK_STR) {
                            uint8_t v = 0u;
                            if (parse_vis_str_dev(cur.ts->d_src + cur.ts->d_off[i+2], cur.ts->d_len[i+2], v)) {
                                attr->vis = v;
                                attr->has_vis = 1u;
                            }
                        } else if ((h == H_ALIGNED || h == H_PALIGNED) &&
                                   i + 2 < cur.pos && cur.ts->d_kind[i+1] == TK_LPAREN) {
                            if (cur.ts->d_kind[i+2] == TK_INT && i + 3 < cur.pos && cur.ts->d_kind[i+3] == TK_RPAREN) {
                                uint16_t al = (uint16_t)cur.ts->d_val[i+2];
                                if (al > align_ov) align_ov = al;
                            } else {
                                TokCursor ac{cur.ts, i + 2, cur.pos, cur.dscr};
                                int64_t av = parse_const_expr(ac, env, 0);
                                if (av > 0 && av <= 4096 && (uint16_t)av > align_ov) align_ov = (uint16_t)av;
                            }
                        }
                    }
                }
            }
            continue;
        }
        if (k == TK_ALIGNAS) {
            uint32_t al_tok = cur.pos;
            flags |= SF_ALIGNAS;
            cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                cur.pos++;
                int64_t av = 0;
                if (is_type_start(cur, env, ltabs)) {
                    uint32_t atid = parse_type_name(cur, env, 0, ltabs);
                    ensure_type_complete(env, cur.ts, atid, cur.dscr, 0);
                    if (atid < env.max_types) {
                        const TypeRec& at = env.types[atid];
                        if (env.diags && (at.kind == TY_VOID || at.kind == TY_FUNC)) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[al_tok], cur.lens[al_tok],
                                         "invalid application of '_Alignas' to incomplete or function type");
                        }
                        av = at.align ? (int64_t)at.align : 1LL;
                    }
                } else {
                    uint32_t expr_tok = cur.pos;
                    bool ce_fail = false;
                    av = parse_const_expr_checked(cur, env, 0, ce_fail, ltabs);
                    if (ce_fail) {
                        if (env.diags) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[expr_tok], cur.lens[expr_tok],
                                         "requested alignment is not an integer constant");
                        }
                        av = 0;
                    } else if (av < 0) {
                        if (env.diags) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[expr_tok], cur.lens[expr_tok],
                                         "requested alignment is negative (not a positive power of 2)");
                        }
                        av = 0;
                    } else if (av > 0 && (((uint64_t)av & ((uint64_t)av - 1ULL)) != 0ULL)) {
                        if (env.diags) {
                            tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[expr_tok], cur.lens[expr_tok],
                                         "requested alignment is not a power of 2");
                        }
                        av = 0;
                    }
                }
                if (av > 0) {
                    uint16_t al = (av > 65535LL) ? 65535u : (uint16_t)av;
                    if (al > align_ov) align_ov = al;
                }
                if (!cur.match(TK_RPAREN)) {
                    int pd = 1;
                    while (cur.pos < cur.end && pd > 0) {
                        uint8_t pk = cur.kind();
                        if (pk == TK_LPAREN) pd++;
                        else if (pk == TK_RPAREN) pd--;
                        cur.pos++;
                    }
                }
            }
            continue;
        }
        if (k == TK_ASM) {
            cur.pos++;
            while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
            if (cur.kind() == TK_LPAREN) {
                if (cur.kind(1) == TK_STR) {
                    if (cur.kind(2) == TK_STR && env.synth_names) {
                        // Concatenate adjacent string literals: e.g. `asm("%" _ASM_DX)` -> `"%rdx"` (Linux get_user/put_user!)
                        uint32_t j = cur.pos + 1, tot = 0;
                        while (j < cur.end && cur.ts->d_kind[j] == TK_STR) {
                            uint32_t sl = cur.ts->d_len[j];
                            if (sl >= 2) tot += sl - 2;
                            j++;
                        }
                        uint32_t dst_off = tu_alloc_synth(env, tot + 1);
                        if (tot > 0 && dst_off != UINT32_MAX) {
                            uint32_t wp = dst_off;
                            for (uint32_t m = cur.pos + 1; m < j; m++) {
                                uint32_t so = cur.ts->d_off[m], sl = cur.ts->d_len[m];
                                if (sl >= 2) {
                                    for (uint32_t c = 0; c < sl - 2; c++) env.synth_names[wp++] = cur.ts->d_src[so + 1 + c];
                                }
                            }
                            env.synth_names[wp] = '\0';
                            uint32_t enc = 0x80000000u | dst_off;
                            if (asm_off && asm_len) { *asm_off = enc; *asm_len = tot; }
                            if (attr) { attr->asm_off = enc; attr->asm_len = tot; }
                        }
                    } else {
                        uint32_t soff = cur.tok_off(1);
                        uint32_t slen = cur.tok_len(1);
                        if (slen >= 2) {
                            if (asm_off && asm_len) { *asm_off = soff + 1; *asm_len = slen - 2; }
                            if (attr) { attr->asm_off = soff + 1; attr->asm_len = slen - 2; }
                        }
                    }
                }
                cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            }
            continue;
        }
        break;
    }
}

// Check if current token starts a type specifier / qualifier / storage class
__device__ inline bool is_type_start(const TokCursor& cur, const TuEnv& env, const LocalTypedefTable* ltabs) {
    uint8_t k = cur.kind();
    switch (k) {
        case TK_VOID: case TK_BOOL: case TK_CHAR_KW: case TK_SHORT: case TK_INT_KW:
        case TK_LONG: case TK_FLOAT_KW: case TK_DOUBLE: case TK_SIGNED: case TK_UNSIGNED:
        case TK_STRUCT: case TK_UNION: case TK_ENUM: case TK_CONST: case TK_VOLATILE:
        case TK_RESTRICT: case TK_STATIC: case TK_EXTERN: case TK_TYPEDEF: case TK_AUTO:
        case TK_REGISTER: case TK_INLINE: case TK_ATTRIBUTE:
        case TK_TYPEOF: case TK_TYPEOF_UNQUAL: case TK_ATOMIC: case TK_CONSTEXPR:
        case TK_AUTO_TYPE: case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_INT128: case TK_FLOAT32: case TK_FLOAT64:
        case TK_FLOAT32X: case TK_FLOAT64X: case TK_COMPLEX:
            return true;
        case TK_EXTENSION: {
            // `__extension__` may prefix either a type/decl or an expression
            // (e.g., glibc `(__extension__ ({ ... }))` in <ctype.h>). Only treat
            // it as a type-start when followed by a type/decl token!
            TokCursor nx{cur.ts, cur.pos + 1u, cur.end, cur.dscr};
            while (nx.pos < nx.end && nx.kind() == TK_EXTENSION) nx.pos++;
            return (nx.pos < nx.end) ? is_type_start(nx, env, ltabs) : false;
        }
        case TK_IDENT: {
            uint64_t ih = cur.tok_val();
            if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return true;
            if (ltabs && ltabs->find(cur.ts->d_src, ih, cur.tok_str(), cur.tok_len()) >= 0) return true;
            uint32_t td_tid = 0;
            return tu_lookup_typedef_tid(env, cur.ts->d_src, ih, cur.tok_str(), cur.tok_len(), td_tid);
        }
        default:
            return false;
    }
}

static __device__ __noinline__ int64_t eval_const_expr_lt(
    TokCursor& cur, TuEnv& env, const LocalTypedefTable* ltabs, int depth);

static __device__ __noinline__ uint32_t resolve_expr_type_id(
    TokCursor tc, TuEnv& env, const LocalTypedefTable* ltabs, int depth, uint8_t* out_cm = nullptr);

// C99/C11 §6.3.2.3p3 / §6.5.15p6: check if a `void *` expression is a null pointer constant
// (e.g. `(void *)0` is NPC, whereas Linux `__is_constexpr(x)` uses `(void *)((long)(x) * 0l)` which is NOT NPC for non-const x!)
static __device__ __noinline__ bool is_void_ptr_null_const_expr(
    TokCursor sub, TuEnv& env, const LocalTypedefTable* ltabs, int depth)
{
    if (depth > 24 || sub.pos >= sub.end) return false;
    auto peel = [&]() {
        while (sub.pos + 1u < sub.end && __ldg(sub.kinds + sub.pos) == TK_LPAREN &&
               __ldg(sub.kinds + sub.end - 1u) == TK_RPAREN) {
            int pd = 0; bool wraps = true;
            for (uint32_t p = sub.pos; p + 1u < sub.end; p++) {
                uint8_t k = __ldg(sub.kinds + p);
                if (k == TK_LPAREN) pd++;
                else if (k == TK_RPAREN) { pd--; if (pd == 0) { wraps = false; break; } }
            }
            if (!wraps) break;
            sub.pos++; sub.end--;
        }
    };
    peel();
    if (sub.pos < sub.end && __ldg(sub.kinds + sub.pos) == TK_LPAREN) {
        TokCursor pr{sub.ts, sub.pos + 1u, sub.end, sub.dscr};
        if (is_type_start(pr, env, ltabs)) {
            uint32_t ctid = parse_type_name(pr, env, depth + 1, ltabs);
            if (pr.match(TK_RPAREN) && ctid < env.max_types &&
                env.types[ctid].kind == TY_PTR && env.types[ctid].base == TID_VOID) {
                sub.pos = pr.pos;
                peel();
            } else {
                return false;
            }
        }
    }
    if (sub.pos >= sub.end) return false;
    bool failed = false;
    int64_t val = parse_const_expr_checked(sub, env, depth + 1, failed, ltabs);
    return (!failed && sub.pos == sub.end && val == 0);
}

// Shared C11 §6.5.1.1 `_Generic(ctrl, T1: e1, ..., default: ed)` branch resolver & validator
// Cursor `tc` must be positioned AT `TK_GENERIC`; advances `tc.pos` past the closing `)`.
static __device__ __noinline__ bool resolve_generic_branch(
    TokCursor& tc, TuEnv& env, const LocalTypedefTable* ltabs, int depth,
    uint32_t& out_s, uint32_t& out_e)
{
    out_s = UINT32_MAX;
    out_e = UINT32_MAX;
    uint32_t gen_tok = tc.pos;
    tc.pos++; // consume _Generic
    if (!tc.match(TK_LPAREN)) return false;

    uint32_t ctrl_s = tc.pos;
    int pd = 0, bd = 0, brd = 0;
    while (tc.pos < tc.end) {
        uint8_t k = tc.kind();
        if (k == TK_LPAREN) pd++;
        else if (k == TK_RPAREN) { if (pd == 0) break; pd--; }
        else if (k == TK_LBRACE) bd++;
        else if (k == TK_RBRACE) { if (bd > 0) bd--; }
        else if (k == TK_LBRACK) brd++;
        else if (k == TK_RBRACK) { if (brd > 0) brd--; }
        else if (k == TK_COMMA && pd == 0 && bd == 0 && brd == 0) break;
        tc.pos++;
    }
    uint32_t ctrl_e = tc.pos;
    TokCursor csub{tc.ts, ctrl_s, ctrl_e, tc.dscr};
    uint8_t ctrl_cm = 0u;
    uint32_t ctrl_tid = resolve_expr_type_id(csub, env, ltabs, depth + 1, &ctrl_cm);
    if (ctrl_tid != UINT32_MAX) {
        // C11 §6.5.1.1: lvalue conversion strips top-level _Atomic & const, decays array/function to pointer (NO integer promotion!)
        ctrl_tid = tu_strip_atomic(env, ctrl_tid);
        uint8_t orig_k = env.types[ctrl_tid].kind;
        ctrl_tid = ty_decay(env, ctrl_tid);
        if (orig_k == TY_ARRAY) ctrl_cm = (uint8_t)((ctrl_cm << 1) & 0x3Fu);
        ctrl_cm &= (uint8_t)~1u;
    }
    // Map pointee const bits (1,2,3 in ctrl_cm) to scan_type_ptr_quals const bits (0,2,4)
    uint8_t ctrl_pq = (uint8_t)(((ctrl_cm >> 1) & 1u) | (((ctrl_cm >> 2) & 1u) << 2) | (((ctrl_cm >> 3) & 1u) << 4));
    auto ptr_atom_mask = [&](uint32_t t) -> uint8_t {
        uint8_t m = 0u;
        int d = 0;
        while (d < 6 && t < env.max_types && env.types[t].kind == TY_PTR) {
            t = env.types[t].base;
            d++;
            if (t < env.max_types && env.types[t].is_atomic) m |= (uint8_t)(1u << d);
        }
        return m;
    };
    uint8_t ctrl_pam = (ctrl_tid != UINT32_MAX) ? ptr_atom_mask(ctrl_tid) : 0u;

    tc.match(TK_COMMA);
    uint32_t matched_s = UINT32_MAX, matched_e = UINT32_MAX;
    uint32_t def_s = UINT32_MAX, def_e = UINT32_MAX;
    uint32_t seen_tid[16];
    uint8_t  seen_pq[16];
    uint8_t  seen_tq[16];
    uint8_t  seen_at[16];
    uint8_t  seen_pam[16];
    uint8_t  seen_ck[16];
    int n_seen = 0;
    int def_cnt = 0;

    auto scan_char_kind = [&](uint32_t ts_p, uint32_t te_p) -> uint8_t {
        bool has_c = false, has_s = false, has_u = false, has_d = false;
        int nlong = 0, pd = 0, brd = 0;
        for (uint32_t p = ts_p; p < te_p; p++) {
            uint8_t tk = __ldg(tc.kinds + p);
            if (tk == TK_LPAREN) { pd++; continue; }
            if (tk == TK_RPAREN) { if (pd > 0) pd--; continue; }
            if (tk == TK_LBRACK) { brd++; continue; }
            if (tk == TK_RBRACK) { if (brd > 0) brd--; continue; }
            if (pd > 0 || brd > 0) continue;
            if (tk == TK_CHAR_KW) has_c = true;
            else if (tk == TK_SIGNED) has_s = true;
            else if (tk == TK_UNSIGNED) has_u = true;
            else if (tk == TK_LONG) nlong++;
            else if (tk == TK_DOUBLE) has_d = true;
        }
        if (has_c) return has_s ? 1u : (has_u ? 3u : 2u);
        if (nlong >= 2 && !has_d) return 5u;
        if (nlong == 1 && !has_d) return 4u;
        return 0u;
    };

    while (tc.pos < tc.end && tc.kind() != TK_RPAREN) {
        uint32_t assoc_tok = tc.pos;
        bool is_def = tc.match(TK_DEFAULT);
        uint32_t cand_tid = TID_VOID;
        uint8_t  cand_pq = 0u, cand_tq = 0u, cand_at = 0u, cand_pam = 0u, cand_ck = 0u;
        if (!is_def) {
            uint32_t ts_p = tc.pos;
            cand_tid = parse_type_name(tc, env, depth + 1, ltabs);
            uint32_t te_p = tc.pos;
            cand_pq  = scan_type_ptr_quals(tc, ts_p, te_p);
            cand_tq  = scan_type_top_quals(tc, ts_p, te_p);
            cand_at  = (cand_tid < env.max_types && env.types[cand_tid].is_atomic) ? 1u : 0u;
            cand_pam = ptr_atom_mask(cand_tid);
            cand_ck  = scan_char_kind(ts_p, te_p);
            bool dup_type = false;
            for (int si = 0; si < n_seen; si++) {
                if (seen_pq[si] == cand_pq && seen_tq[si] == cand_tq && seen_at[si] == cand_at &&
                    seen_pam[si] == cand_pam && ty_are_compatible(env, seen_tid[si], cand_tid) &&
                    (seen_ck[si] == 0u || cand_ck == 0u || seen_ck[si] == cand_ck)) {
                    dup_type = true;
                    break;
                }
            }
            if (dup_type && env.diags) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, tc.offs[assoc_tok], tc.lens[assoc_tok],
                             "type in _Generic association is compatible with previously specified type");
            }
            if (n_seen < 16) {
                seen_tid[n_seen] = cand_tid;
                seen_pq[n_seen]  = cand_pq;
                seen_tq[n_seen]  = cand_tq;
                seen_at[n_seen]  = cand_at;
                seen_pam[n_seen] = cand_pam;
                seen_ck[n_seen]  = cand_ck;
                n_seen++;
            }
        } else {
            def_cnt++;
            if (def_cnt > 1 && env.diags) {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, tc.offs[assoc_tok], tc.lens[assoc_tok],
                             "duplicate 'default' generic association");
            }
        }
        tc.match(TK_COLON);
        uint32_t es = tc.pos;
        pd = 0; bd = 0; brd = 0;
        while (tc.pos < tc.end) {
            uint8_t k = tc.kind();
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd == 0) break; pd--; }
            else if (k == TK_LBRACE) bd++;
            else if (k == TK_RBRACE) { if (bd > 0) bd--; }
            else if (k == TK_LBRACK) brd++;
            else if (k == TK_RBRACK) { if (brd > 0) brd--; }
            else if (k == TK_COMMA && pd == 0 && bd == 0 && brd == 0) break;
            tc.pos++;
        }
        uint32_t ee = tc.pos;
        if (is_def) {
            if (def_s == UINT32_MAX) { def_s = es; def_e = ee; }
        } else if (matched_s == UINT32_MAX && ctrl_tid != UINT32_MAX && cand_tq == 0u && cand_at == 0u &&
                   cand_pam == ctrl_pam) {
            bool type_ok = ty_are_compatible(env, ctrl_tid, cand_tid);
            bool qual_ok = (env.types[ctrl_tid].kind != TY_PTR) ||
                           ((cand_pq & 0x15u) == ctrl_pq && (cand_pq & 0x2Au) == 0u);
            if (type_ok && qual_ok) {
                matched_s = es; matched_e = ee;
            }
        }
        if (!tc.match(TK_COMMA)) break;
    }
    tc.match(TK_RPAREN);

    if (matched_s != UINT32_MAX) { out_s = matched_s; out_e = matched_e; return true; }
    if (def_s != UINT32_MAX) { out_s = def_s; out_e = def_e; return true; }
    if (env.diags) {
        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, tc.offs[gen_tok], tc.lens[gen_tok],
                     "controlling expression type not compatible with any generic association type");
    }
    return false;
}

// Resolve the type of a C expression inside typeof(expr) / typeof_unqual(expr) / sizeof(expr) / alignof(expr)
static __device__ __noinline__ uint32_t resolve_expr_type_id(
    TokCursor tc, TuEnv& env, const LocalTypedefTable* ltabs, int depth, uint8_t* out_cm)
{
    if (out_cm) *out_cm = 0u;
    if (depth > 24) return UINT32_MAX;
    uint32_t end_p = tc.end;
    if (is_type_start(tc, env, ltabs)) {
        uint32_t save_p = tc.pos;
        uint32_t ptid = parse_type_name(tc, env, depth + 1, ltabs);
        if (tc.pos == end_p) {
            if (out_cm) {
                // Compute const_mask including typedef base const_mask if first non-qual token is a typedef
                uint8_t base_td_cm = 0u;
                for (uint32_t p = save_p; p < end_p; p++) {
                    uint8_t pk = __ldg(tc.kinds + p);
                    if (pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) { p++; continue; }
                    if (pk == TK_IDENT) {
                        uint32_t td_tid = 0u;
                        if (tu_lookup_typedef_tid_cm(env, tc.src, __ldg(tc.vals + p),
                                                     tc.src + __ldg(tc.offs + p), __ldg(tc.lens + p),
                                                     td_tid, base_td_cm)) break;
                    }
                    if (pk == TK_STAR || pk == TK_LPAREN || pk == TK_LBRACK) break;
                }
                *out_cm = compute_decl_const_mask(tc.kinds, save_p, end_p, base_td_cm);
            }
            return ptid;
        }
        tc.pos = save_p;
    }
    // Handle top-level ternary `cond ? e1 : e2` (e.g. `COMPAT_FLAGS(msg)` in Linux `net/socket.c` `__put_user`!)
    {
        int pd = 0, bd = 0, bkd = 0;
        uint32_t q_pos = UINT32_MAX, c_pos = UINT32_MAX;
        int q_nest = 0;
        for (uint32_t p = tc.pos; p < end_p; p++) {
            uint8_t k = __ldg(tc.kinds + p);
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; }
            else if (k == TK_LBRACE) bd++;
            else if (k == TK_RBRACE) { if (bd > 0) bd--; }
            else if (k == TK_LBRACK) bkd++;
            else if (k == TK_RBRACK) { if (bkd > 0) bkd--; }
            else if (pd == 0 && bd == 0 && bkd == 0) {
                if (k == TK_QUEST) {
                    if (q_pos == UINT32_MAX) q_pos = p;
                    else q_nest++;
                } else if (k == TK_COLON && q_pos != UINT32_MAX) {
                    if (q_nest == 0) { c_pos = p; break; }
                    q_nest--;
                }
            }
        }
        if (q_pos != UINT32_MAX && c_pos != UINT32_MAX) {
            TokCursor b1{tc.ts, (q_pos + 1 < c_pos) ? (q_pos + 1) : tc.pos,
                                (q_pos + 1 < c_pos) ? c_pos : q_pos, tc.dscr};
            TokCursor b2{tc.ts, c_pos + 1, end_p, tc.dscr};
            uint32_t t1 = resolve_expr_type_id(b1, env, ltabs, depth + 1);
            uint32_t t2 = resolve_expr_type_id(b2, env, ltabs, depth + 1);
            if (t1 == UINT32_MAX) return t2;
            if (t2 == UINT32_MAX) return t1;
            const TypeRec& r1 = env.types[t1];
            const TypeRec& r2 = env.types[t2];
            if (r1.kind == TY_PTR && r2.kind != TY_PTR) return t1;
            if (r2.kind == TY_PTR && r1.kind != TY_PTR) return t2;
            if (r1.kind == TY_PTR && r2.kind == TY_PTR) {
                if (env.types[r1.base].kind == TY_VOID) {
                    return is_void_ptr_null_const_expr(b1, env, ltabs, depth + 1) ? t2 : t1;
                }
                if (env.types[r2.base].kind == TY_VOID) {
                    return is_void_ptr_null_const_expr(b2, env, ltabs, depth + 1) ? t1 : t2;
                }
                return t1;
            }
            if (r2.size > r1.size) return t2;
            if (r1.size > r2.size) return t1;
            if (r2.is_unsigned && !r1.is_unsigned) return t2;
            return t1;
        }
    }
    uint8_t uop_stk[16]; // 0 = '*', 1 = '&' (applied right-to-left after postfix!)
    int uop_sp = 0;
    uint32_t res_tid = UINT32_MAX;
    uint8_t  res_cm  = 0u;
    while (tc.pos < end_p) {
        if (tc.kind() == TK_BUILTIN_CHOOSE_EXPR) {
            tc.pos++;
            if (tc.match(TK_LPAREN)) {
                int64_t cond = eval_const_expr_lt(tc, env, ltabs, depth + 1);
                tc.match(TK_COMMA);
                uint32_t e1_s = tc.pos;
                int pd = 0, bd = 0;
                while (tc.pos < end_p) {
                    uint8_t k = tc.kind();
                    if (k == TK_LPAREN) pd++;
                    else if (k == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (k == TK_LBRACE) bd++;
                    else if (k == TK_RBRACE) { if (bd > 0) bd--; }
                    else if (k == TK_COMMA && pd == 0 && bd == 0) break;
                    tc.pos++;
                }
                uint32_t e1_e = tc.pos;
                tc.match(TK_COMMA);
                uint32_t e2_s = tc.pos;
                pd = 0; bd = 0;
                while (tc.pos < end_p) {
                    uint8_t k = tc.kind();
                    if (k == TK_LPAREN) pd++;
                    else if (k == TK_RPAREN) { if (pd == 0) break; pd--; }
                    else if (k == TK_LBRACE) bd++;
                    else if (k == TK_RBRACE) { if (bd > 0) bd--; }
                    tc.pos++;
                }
                uint32_t e2_e = tc.pos;
                TokCursor sub{tc.ts, cond ? e1_s : e2_s, cond ? e1_e : e2_e, tc.dscr};
                res_tid = resolve_expr_type_id(sub, env, ltabs, depth + 1, &res_cm);
            }
            break;
        }
        if (tc.kind() == TK_GENERIC) {
            // C11 `_Generic(ctrl, T1: e1, ..., default: ed)` -> resolve type of matching branch
            uint32_t ps = UINT32_MAX, pe = UINT32_MAX;
            if (resolve_generic_branch(tc, env, ltabs, depth + 1, ps, pe) && ps < pe) {
                TokCursor bsub{tc.ts, ps, pe, tc.dscr};
                res_tid = resolve_expr_type_id(bsub, env, ltabs, depth + 1, &res_cm);
            }
            break;
        }
        if (tc.kind() == TK_LPAREN) {
            if (tc.kind(1) == TK_LBRACE) {
                // GNU statement expression `({ stmt1; ...; last_expr; })` -> type of last top-level expression statement!
                uint32_t lp = tc.pos;
                tc.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t rp = (tc.pos > lp) ? (tc.pos - 1u) : lp;
                if (lp + 2u < rp && __ldg(tc.kinds + rp - 1u) == TK_RBRACE) {
                    uint32_t bs = lp + 2u, be = rp - 1u;
                    // Find the start of the last non-empty top-level statement before `be`
                    uint32_t last_s = bs, last_e = be;
                    while (last_e > bs && __ldg(tc.kinds + last_e - 1u) == TK_SEMI) last_e--;
                    int pd = 0, bd = 0, bkd = 0;
                    uint32_t stmt_s = bs;
                    for (uint32_t p = bs; p < last_e; p++) {
                        uint8_t pk = __ldg(tc.kinds + p);
                        if (pk == TK_LPAREN) pd++;
                        else if (pk == TK_RPAREN) { if (pd > 0) pd--; }
                        else if (pk == TK_LBRACE) bd++;
                        else if (pk == TK_RBRACE) {
                            if (bd > 0) {
                                bd--;
                                if (bd == 0 && pd == 0 && bkd == 0 && p + 1u < last_e &&
                                    __ldg(tc.kinds + p + 1u) != TK_SEMI && __ldg(tc.kinds + p + 1u) != TK_WHILE) {
                                    stmt_s = p + 1u;
                                }
                            }
                        } else if (pk == TK_LBRACK) bkd++;
                        else if (pk == TK_RBRACK) { if (bkd > 0) bkd--; }
                        else if (pk == TK_SEMI && pd == 0 && bd == 0 && bkd == 0) {
                            stmt_s = p + 1u;
                        }
                    }
                    last_s = stmt_s;
                    if (last_s < last_e) {
                        TokCursor ssub{tc.ts, last_s, last_e, tc.dscr};
                        res_tid = resolve_expr_type_id(ssub, env, ltabs, depth + 1, &res_cm);
                    }
                }
                break;
            }
            TokCursor pr{tc.ts, tc.pos + 1, end_p, tc.dscr};
            if (is_type_start(pr, env, ltabs)) {
                uint32_t c_s = tc.pos + 1;
                tc.pos++;
                res_tid = parse_type_name(tc, env, depth + 1, ltabs);
                uint32_t c_e = tc.pos;
                res_cm = compute_decl_const_mask(tc.kinds, c_s, c_e, 0u);
                tc.match(TK_RPAREN);
                // Handle compound literal `(T){ ... }` or cast `(T)expr`
                if (tc.pos < end_p && tc.kind() == TK_LBRACE) {
                    tc.skip_balanced(TK_LBRACE, TK_RBRACE);
                } else {
                    break;
                }
            } else {
                // Grouping parens `(subexpr)`: recursively resolve inner type FIRST so inner `&`/`*` bind to inner expr,
                // NOT outer postfix `->field` (fixes `typeof((&(p)->thread_info)->cpu)` in Linux `set_task_cpu`!)
                uint32_t sub_s = tc.pos + 1;
                tc.skip_balanced(TK_LPAREN, TK_RPAREN);
                uint32_t sub_e = (tc.pos > sub_s) ? (tc.pos - 1) : sub_s;
                TokCursor gsub{tc.ts, sub_s, sub_e, tc.dscr};
                res_tid = resolve_expr_type_id(gsub, env, ltabs, depth + 1, &res_cm);
            }
            break;
        }
        if (tc.kind() == TK_STAR) { if (uop_sp < 16) uop_stk[uop_sp++] = 0; tc.pos++; continue; }
        if (tc.kind() == TK_AMP)  { if (uop_sp < 16) uop_stk[uop_sp++] = 1; tc.pos++; continue; }
        if (tc.kind() == TK_EXTENSION || tc.kind() == TK_PLUS || tc.kind() == TK_MINUS || tc.kind() == TK_TILDE) {
            tc.pos++; continue;
        }
        if (tc.kind() == TK_IDENT) {
            uint64_t h = tc.tok_val();
            const char* nm = tc.tok_str();
            uint32_t nl = tc.tok_len();
            tc.pos++;
            if (ltabs) {
                int32_t li = ltabs->find_local_var(tc.src, h, nm, nl);
                if (li >= 0) res_tid = ltabs->locals[li].type_id;
            }
            if (res_tid == UINT32_MAX) {
                int32_t sid = tu_find_sym(env, tc.src, env.sym_hash, h, nm, nl);
                if (sid >= 0) {
                    res_tid = env.syms[sid].type_id;
                    res_cm  = env.syms[sid].const_mask;
                    if (res_tid == UINT32_MAX && env.syms[sid].kind == SYM_FUNC && tc.dscr) {
                        DeclScratchHdr* dsh = (DeclScratchHdr*)tc.dscr;
                        if (dsh->deferred_arr) {
                            uint32_t didx = (uint32_t)env.syms[sid].val;
                            const DeferredFuncDecl& df = dsh->deferred_arr[didx];
                            FuncParamRec local_fp[24];
                            DeclScratchHdr fdsh{};
                            fdsh.pbuf         = dsh->pbuf ? dsh->pbuf : local_fp;
                            fdsh.param_cap    = dsh->pbuf ? dsh->param_cap : 24u;
                            fdsh.param_sp     = dsh->pbuf ? dsh->param_sp : 0u;
                            fdsh.fbuf         = dsh->fbuf;
                            fdsh.field_cap    = dsh->field_cap;
                            fdsh.field_sp     = dsh->field_sp;
                            fdsh.deferred_arr = dsh->deferred_arr;
                            fdsh.deferred_structs     = dsh->deferred_structs;
                            fdsh.deferred_struct_cnt  = dsh->deferred_struct_cnt;
                            fdsh.max_deferred_structs = dsh->max_deferred_structs;
                            fdsh.cur_tu_id    = dsh->cur_tu_id;
                            fdsh.is_hdr_only  = 1u;
                            TokCursor fcur{tc.ts, df.start_pos, df.end_pos, &fdsh};
                            uint16_t ff = 0, fa = 0;
                            DeclAttrInfo fa_info{};
                            uint32_t fbase = parse_type_specifiers(fcur, env, ff, fa, depth + 1, nullptr, &fa_info);
                            uint32_t fnt = UINT32_MAX;
                            uint32_t ftid = parse_declarator(fcur, env, fbase, fnt, false, depth + 1);
                            env.syms[sid].type_id = ftid;
                            tu_hot_update_sym(env, env.syms[sid].name_hash, env.syms[sid].name_len, sid, SYM_FUNC, ftid);
                            res_tid = ftid;
                        }
                    }
                }
            }
            break;
        }
        if (tc.kind() == TK_TRUE || tc.kind() == TK_FALSE) { res_tid = TID_BOOL; tc.pos++; break; }
        if (tc.kind() == TK_NULLPTR) { res_tid = TID_NULLPTR; tc.pos++; break; }
        if (tc.kind() == TK_FLOAT) {
            uint16_t fl = tc.tok_flags();
            res_tid = (fl & TF_FLOAT32) ? TID_F32 : ((fl & TF_LDOUBLE) ? TID_F80 : TID_F64);
            tc.pos++;
            break;
        }
        if (tc.kind() == TK_INT) {
            uint16_t fl = tc.tok_flags();
            res_tid = (fl & (TF_LONG | TF_LLONG)) ? ((fl & TF_UNSIGNED) ? TID_U64 : TID_I64)
                                                  : ((fl & TF_UNSIGNED) ? TID_U32 : TID_I32);
            tc.pos++;
            break;
        }
        if (tc.kind() == TK_CHAR) {
            uint16_t fl = tc.tok_flags();
            if (fl & TF_CHAR16) res_tid = TID_U16;
            else if (fl & TF_CHAR32) res_tid = TID_U32;
            else if (fl & TF_UTF8) res_tid = TID_U8;
            else res_tid = TID_I32;
            tc.pos++;
            break;
        }
        if (tc.kind() == TK_STR) {
            uint32_t save_sp = tc.pos;
            bool is_w = false, is_u16 = false, is_u32 = false, is_u8 = false;
            while (tc.pos < end_p && tc.kind() == TK_STR) {
                uint16_t sf = tc.tok_flags();
                if (sf & TF_CHAR32) is_u32 = true;
                else if (sf & TF_WIDE) is_w = true;
                else if (sf & TF_CHAR16) is_u16 = true;
                else if (sf & TF_UTF8) is_u8 = true;
                tc.pos++;
            }
            tc.pos = save_sp;
            uint32_t sz = 1;
            while (tc.pos < end_p && tc.kind() == TK_STR) {
                const char* s = tc.tok_str();
                uint32_t l = tc.tok_len();
                uint32_t i = str_lit_prefix_len(s, l, tc.tok_flags());
                uint32_t e = (l > 0) ? (l - 1) : 0;
                while (i < e) {
                    if (is_u16) {
                        uint32_t cp = (uint32_t)decode_utf8_or_escape(s, i, e, true);
                        sz += (cp > 0xFFFFu) ? 2u : 1u;
                    } else if (is_w || is_u32) {
                        decode_utf8_or_escape(s, i, e, true);
                        sz++;
                    } else {
                        if (s[i] == '\\') {
                            i++;
                            if (i < e && (s[i] == 'u' || s[i] == 'U')) {
                                uint32_t cp = (uint32_t)decode_escape_char(s, i, e);
                                sz += (cp <= 0x7Fu) ? 1u : ((cp <= 0x7FFu) ? 2u : ((cp <= 0xFFFFu) ? 3u : 4u));
                            } else {
                                decode_escape_char(s, i, e);
                                sz++;
                            }
                        } else {
                            i++;
                            sz++;
                        }
                    }
                }
                tc.pos++;
            }
            uint32_t elem_tid = is_u32 ? TID_U32 : (is_w ? TID_I32 : (is_u16 ? TID_U16 :
                                ((is_u8 && cf_is_c23(env.compile_flags)) ? TID_U8 : TID_I8)));
            res_tid = tu_make_array(env, elem_tid, sz, true);
            break;
        }
        break;
    }
    // Shared postfix chain (`.`, `->`, `[]`, `()`) applied to primary (ident, grouped expr, compound literal, etc.)
    while (res_tid != UINT32_MAX && tc.pos < end_p) {
        if (tc.kind() == TK_DOT || tc.kind() == TK_ARROW) {
            bool is_arr = (tc.kind() == TK_ARROW);
            tc.pos++;
            if (is_arr && (env.types[res_tid].kind == TY_PTR || env.types[res_tid].kind == TY_ARRAY)) {
                res_tid = env.types[res_tid].base;
                res_cm >>= 1;
            }
            if (tc.kind() == TK_IDENT) {
                ensure_type_complete(env, tc.ts, res_tid, tc.dscr, 0);
                FieldRec f{}; uint32_t ex = 0;
                if (tu_find_field(env, tc.src, res_tid, tc.tok_val(), tc.tok_str(), tc.tok_len(), f, ex)) {
                    res_tid = f.type_id;
                    res_cm = (uint8_t)(f.const_mask | (res_cm & 1u));
                }
                tc.pos++;
            }
        } else if (tc.kind() == TK_LBRACK) {
            tc.skip_balanced(TK_LBRACK, TK_RBRACK);
            if (env.types[res_tid].kind == TY_PTR || env.types[res_tid].kind == TY_ARRAY) {
                res_tid = env.types[res_tid].base;
                res_cm >>= 1;
            }
        } else if (tc.kind() == TK_LPAREN) {
            tc.skip_balanced(TK_LPAREN, TK_RPAREN);
            if (env.types[res_tid].kind == TY_PTR && env.types[env.types[res_tid].base].kind == TY_FUNC) {
                res_tid = env.types[env.types[res_tid].base].base;
            } else if (env.types[res_tid].kind == TY_FUNC) {
                res_tid = env.types[res_tid].base;
            }
            res_cm = 0u;
        } else break;
    }
    if (res_tid == UINT32_MAX) return UINT32_MAX;
    for (int u = uop_sp - 1; u >= 0; u--) {
        if (uop_stk[u] == 0) {
            if (env.types[res_tid].kind == TY_PTR || env.types[res_tid].kind == TY_ARRAY) {
                res_tid = env.types[res_tid].base;
                res_cm >>= 1;
            }
        } else {
            res_tid = tu_make_ptr(env, res_tid);
            res_cm = (uint8_t)((res_cm << 1) & 0x3Fu);
        }
    }
    // Array-to-pointer decay on pointer arithmetic (e.g. `__typeof__((mib->mibs) + 0)` in Linux `SNMP_UPD_PO_STATS`!)
    if (tc.pos < end_p && (tc.kind() == TK_PLUS || tc.kind() == TK_MINUS) && env.types[res_tid].kind == TY_ARRAY) {
        res_tid = tu_make_ptr(env, env.types[res_tid].base);
        res_cm = (uint8_t)((res_cm << 1) & 0x3Fu);
    }
    if (out_cm) *out_cm = res_cm;
    return res_tid;
}

