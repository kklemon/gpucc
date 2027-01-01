#pragma once
#include "frontend/preprocess/pp_vfs_lookup.cuh"

struct PpSpanSkip {
    uint32_t s;
    uint32_t e;
};

__device__ __forceinline__ int hideset_index(const int32_t* hs, int hs_len, int32_t mid) {
    for (int i = 0; i < hs_len; i++) if (hs[i] == mid) return i;
    return -1;
}

__device__ __forceinline__ bool hideset_contains(const int32_t* hs, int hs_len, int32_t mid) {
    return hideset_index(hs, hs_len, mid) >= 0;
}

// 256-byte character class LUT in constant cache (1-cycle L1C hit vs 15 serial branches!)
// 0=PASS (emit verbatim), 1=IDENT_START (a-zA-Z_$), 2=DIGIT (0-9), 3=SPECIAL (\0,\n,\\,/,\",')
static __device__ __constant__ const uint8_t PP_CC[256] = {
    3,0,0,0,0,0,0,0, 0,0,3,0,0,0,0,0, // 0x00..0x0F (\0=3, \n=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,3,0,1,0,0,3, 0,0,0,0,0,0,0,3, // 0x20..0x2F ("=3, $=1, '=3, /=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,3,0,0,1, // 0x50..0x5F (P-Z=1, \=3, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// 256-byte LUT for pp_collect_func_args: 0=plain char (skip in tight loop), 1=special (\n, ", ', (, ), ,, /, \)
static __device__ __constant__ const uint8_t PP_ARG_CC[256] = {
    0,0,0,0,0,0,0,0, 0,0,1,0,0,0,0,0, // 0x00..0x0F (\n=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    0,0,1,0,0,0,0,1, 1,1,0,0,1,0,0,1, // 0x20..0x2F ("=1, '=1, (=1, )=1, ,=1, /=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x30..0x3F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x40..0x4F
    0,0,0,0,0,0,0,0, 0,0,0,0,1,0,0,0, // 0x50..0x5F (\=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x60..0x6F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x70..0x7F
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

// Cross-frame per-worker 64-entry hideset-independent call memoization cache for Pass 2 stragglers
// (works BOTH in root_out_buf AND inside sub_buf via 16KB per-worker text pool -> collapses mm/debug.c gfpflag_names,

__device__ __forceinline__ void pp_exp_bloom_set(uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    eb[b1 >> 6] |= (1ULL << (b1 & 63u));
    eb[b2 >> 6] |= (1ULL << (b2 & 63u));
}

__device__ __forceinline__ bool pp_exp_bloom_test(const uint64_t eb[4], int32_t mid) {
    uint32_t m = (uint32_t)mid;
    uint32_t b1 = m & 255u;
    uint32_t b2 = ((m * 2654435761u) >> 24) & 255u;
    return (((eb[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0ULL) &&
           (((eb[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0ULL);
}

inline __device__ __noinline__ bool pp_ccache_lookup(
    const PpCallCache* cc, const char* cc_text, const char* root_out,
    uint32_t def_id, const char* a, uint32_t alen,
    const int32_t* eff_hs, int eff_hs_len,
    uint64_t& out_h1, uint64_t& out_h2, uint32_t& out_slot,
    const char*& out_ptr, uint32_t& out_len)
{
    uint32_t a1 = 2166136261u, a2 = 5381u ^ alen;
    uint32_t b1 = 0x9e3779b9u ^ def_id, b2 = 0x85ebca6bu ^ (alen * 2654435761u);
    if (a && alen != UINT32_MAX) {
        for (uint32_t q = 0; q < alen; q++) {
            uint32_t ch = (uint32_t)(unsigned char)__ldg(a + q);
            a1 = (a1 ^ ch) * 16777619u;
            a2 = ((a2 << 5) + a2) ^ ch;
            b1 = ch + (b1 << 6) + (b1 << 16) - b1;
            b2 = (b2 ^ (ch * 0x27d4eb2du)) * 2246822519u;
        }
    }
    uint64_t h1 = ((uint64_t)a1 << 32) | (uint64_t)a2;
    uint64_t h2 = ((uint64_t)b1 << 32) | (uint64_t)b2;
    uint32_t slot = (a1 ^ a2 ^ (def_id * 2654435761u)) & PP_CCACHE_MASK;
    out_h1 = h1; out_h2 = h2; out_slot = slot;
    const PpCallCacheEntry& ce = cc->entries[slot];
    if (ce.tag != cc->seq || ce.def_id != def_id || ce.arg_len != alen || ce.h1 != h1 || ce.h2 != h2) {
        return false;
    }
    if (eff_hs_len > 0) {
        // 100% sound hideset-independence check: verify NO macro in caller's hideset was expanded inside cached call!
        for (int k = 0; k < eff_hs_len; k++) {
            if (pp_exp_bloom_test(ce.exp_bloom, eff_hs[k])) return false;
        }
    }
    if (ce.out_off & 0x80000000u) {
        if (!root_out) return false;
        out_ptr = root_out + (ce.out_off & 0x7FFFFFFFu);
    } else {
        if (!cc_text) return false;
        out_ptr = cc_text + ce.out_off;
    }
    out_len = ce.out_len;
    return true;
}

inline __device__ __noinline__ void pp_ccache_store(
    PpCallCache* cc, char* cc_text, const char* root_out,
    uint32_t slot, uint64_t h1, uint64_t h2, const uint64_t exp_bloom[4],
    uint32_t def_id, uint32_t arg_len, const char* src_buf, uint32_t src_off, uint32_t out_len)
{
    uint32_t stored_off = 0u;
    if (cc_text && out_len <= 1024u && cc->text_pos + out_len <= PP_CCACHE_TEXT_CAP) {
        uint32_t tp = cc->text_pos;
        const char* sp = src_buf + src_off;
        char* dp = cc_text + tp;
        for (uint32_t k = 0; k < out_len; k++) dp[k] = sp[k];
        cc->text_pos = (tp + out_len + 3u) & ~3u;
        stored_off = tp;
    } else if (root_out && src_buf == root_out && src_off < 0x80000000u) {
        stored_off = src_off | 0x80000000u;
    } else {
        return;
    }
    PpCallCacheEntry& ce = cc->entries[slot];
    ce.h1 = h1; ce.h2 = h2;
    ce.exp_bloom[0] = exp_bloom[0]; ce.exp_bloom[1] = exp_bloom[1];
    ce.exp_bloom[2] = exp_bloom[2]; ce.exp_bloom[3] = exp_bloom[3];
    ce.def_id = def_id; ce.arg_len = arg_len; ce.out_off = stored_off; ce.out_len = out_len;
    ce.tag = cc->seq; ce._pad = 0u;
}

// Packed invariant context for pp_expand_buffer & pp_substitute_and_expand
// (1 register instead of 28 ABI parameter registers -> slashes recursive stack spills!)
struct PpExpCtx {
    const PpTuState*   st;
    const PpVfsShared* sh;
    const GpuVfs*      vfs;
    const uint32_t*    bloom;
    PpScratch*         scr;
    PpDepLog*          deps;
    const uint32_t*    gbloom;
    const uint32_t*    mut_bloom;
    bool*              hit_mut;
    int32_t            file_id;
    uint32_t           epoch;
    bool               for_if_expr;
    bool               used_dynamic_builtin;
    PpCallCache*       ccache;
    char*              cc_text;
    const char*        root_out_buf;
    int                min_hs_hit;
    uint64_t           call_exp_bloom[4];
    uint32_t           tu_id = 0u;
    uint32_t           chunk_src_off = UINT32_MAX;
    uint32_t           root_call_off = UINT32_MAX;
};

// Forward declaration

// Verify an already-expanded parameter slice (>=128B) is balanced & safe to skip during rescanning
inline __device__ __noinline__ bool pp_is_clean_span(const char* s, uint32_t len) {
    if (len < 128u) return false;
    uint32_t e = len;
    while (e > 0 && is_space_ch((unsigned char)s[e - 1])) e--;
    if (e == 0 || is_ident_cont_ch((unsigned char)s[e - 1])) return false;
    int pd = 0;
    uint32_t i = 0;
    while (i < e) {
        char c = s[i];
        if (c == '(') { pd++; i++; }
        else if (c == ')') { if (--pd < 0) return false; i++; }
        else if (c == '"' || (c == '\'' && !pp_is_digit_sep_quote(s, i, 0u))) {
            char q = c; i++;
            while (i < e && s[i] != q) {
                if (s[i] == '\\') { if (i + 1 >= e) return false; i += 2; }
                else i++;
            }
            if (i >= e) return false;
            i++;
        } else if (c == '\\') {
            return false;
        } else if (c == '/' && i + 1 < e && (s[i + 1] == '/' || s[i + 1] == '*')) {
            return false;
        } else {
            i++;
        }
    }
    return (pd == 0);
}

__device__ __forceinline__ bool pp_is_special_builtin_mut(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (pp_is_special_builtin(s, ilen)) return true;
    if (ilen == 13u) return dev_streq_cstr(s, 13, "__has_include");
    if (ilen == 17u) return dev_streq_cstr(s, 17, "__INCLUDE_LEVEL__");
    if (ilen == 18u) return dev_streq_cstr(s, 18, "__has_include_next");
    return false;
}

// Fast numeric-literal-aware + Bloom-filtered check whether a slice needs macro expansion!
template <bool TRACK_MUT = false>
__device__ __forceinline__ bool pp_slice_needs_expand(
    const char* s, uint32_t len,
    const uint32_t* bloom, const uint32_t* gbloom,
    bool for_if_expr, const uint32_t* mut_bloom, bool* hit_mut,
    PpDepLog* deps = nullptr)
{
    uint32_t k = 0;
    while (k < len) {
        unsigned char c = (unsigned char)s[k];
        if (c == '/' || c == '\\') return true;
        if (c == '"' || (c == '\'' && !pp_is_digit_sep_quote(s, k, 0u))) {
            char q = (char)c; k++;
            while (k < len && s[k] != q) {
                if (s[k] == '\\' && k + 1 < len) { if (s[k + 1] == '\n') return true; k += 2; }
                else k++;
            }
            if (k < len) k++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && k + 1 < len && (s[k + 1] == 'x' || s[k + 1] == 'X'));
            k++;
            while (k < len) {
                unsigned char nc = (unsigned char)s[k];
                if (nc == '\'' && k + 1 < len && is_ident_cont_ch((unsigned char)s[k + 1])) {
                    k += 2;
                    continue;
                }
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        k++;
                        if (k < len && (s[k] == '+' || s[k] == '-')) k++;
                        continue;
                    }
                    k++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = k + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                ih ^= (unsigned char)s[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - k;
            if (j < len && s[j] == '\\') return true;
            if (j < len && pp_is_lit_prefix_for_quote(s + k, ilen, s[j])) {
                char q = s[j++];
                while (j < len && s[j] != q) {
                    if (s[j] == '\\' && j + 1 < len) { if (s[j + 1] == '\n') return true; j += 2; }
                    else j++;
                }
                if (j < len) j++;
                k = j;
                continue;
            }
            if (c == '_' && ilen >= 8 && s[k + 1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (pp_is_special_builtin_mut(s + k, ilen)) {
                        if (hit_mut) *hit_mut = true;
                        return true;
                    }
                    if (for_if_expr && pp_has_pred_kind(s + k, ilen) != 0u) return true;
                } else {
                    if (pp_is_special_builtin(s + k, ilen)) return true;
                    if (for_if_expr && pp_has_pred_kind(s + k, ilen) != 0u) return true;
                }
            }
            if (for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(s + k, 7, "defined")) return true;
            if constexpr (TRACK_MUT) {
                if (mut_bloom && bloom_test_ldg(mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (hit_mut) *hit_mut = true;
                    return true;
                }
            }
            bool in_gb = (!gbloom || bloom_test_ldg(gbloom, PP_GBLOOM_MASK, ih));
            if (in_gb) {
                if (bloom_test(bloom, PP_BLOOM_MASK, ih)) return true;
                if (deps) deps->record(ih, UINT32_MAX);
            }
            k = j;
            continue;
        }
        k++;
    }
    return false;
}

inline __device__ __noinline__ void pp_emit_arg_stringified(
    const char* arg_buf, uint32_t aoff, uint32_t alen, bool valid, PpOutBuf& dst)
{
    dst.putc('"');
    if (valid) {
        const char* a = arg_buf + aoff;
        uint32_t al = alen;
        bool in_str = false, in_chr = false;
        bool emitted_any = false, pending_sp = false;
        for (uint32_t k = 0; k < al; ) {
            uint32_t spl = pp_line_splice_len(a, k, al);
            if (spl) { k += spl; continue; }
            char ch = a[k];
            if (!in_str && !in_chr) {
                if (is_space_ch((unsigned char)ch)) {
                    if (emitted_any) pending_sp = true;
                    k++; continue;
                }
                if (ch == '/' && k + 1 < al && a[k + 1] == '*') {
                    k += 2;
                    while (k < al) {
                        uint32_t cspl = pp_line_splice_len(a, k, al);
                        if (cspl) { k += cspl; continue; }
                        if (a[k] == '*' && k + 1 < al && a[k + 1] == '/') { k += 2; break; }
                        k++;
                    }
                    if (emitted_any) pending_sp = true;
                    continue;
                }
                if (ch == '/' && k + 1 < al && a[k + 1] == '/') {
                    k += 2;
                    while (k < al && a[k] != '\n') {
                        uint32_t lspl = pp_line_splice_len(a, k, al);
                        if (lspl) k += lspl;
                        else k++;
                    }
                    if (emitted_any) pending_sp = true;
                    continue;
                }
                if (pending_sp) { dst.putc(' '); pending_sp = false; }
            }
            emitted_any = true;
            if (ch == '"' && !in_chr) {
                in_str = !in_str;
                dst.putc('\\'); dst.putc('"');
                k++;
            } else if (ch == '\\') {
                dst.putc('\\');
                if (in_str || in_chr) dst.putc('\\');
                k++;
                if (k < al && (in_str || in_chr)) {
                    while (k < al) {
                        uint32_t es = pp_line_splice_len(a, k, al);
                        if (es) k += es;
                        else break;
                    }
                    if (k < al) {
                        if (a[k] == '"' || a[k] == '\\') dst.putc('\\');
                        dst.putc(a[k]);
                        k++;
                    }
                }
            } else {
                if (ch == '\'' && !in_str) in_chr = !in_chr;
                dst.putc(ch);
                k++;
            }
        }
    }
    dst.putc('"');
}

__device__ __forceinline__ int pp_find_param_idx(
    const VfsMacroDef& m, const PpVfsShared& sh,
    const char* id, uint32_t ilen, uint64_t ih)
{
    if (m.num_params < 0) return -1;
    if (m.is_variadic && !m.has_named_va && ilen == 11 && id[0] == '_' && dev_streq_cstr(id, 11, "__VA_ARGS__")) {
        return m.num_params;
    }
    int tot = m.num_params + (m.has_named_va ? 1 : 0);
    for (int k = 0; k < tot; k++) {
        const VfsMacroParam& pr = sh.params[m.param_start + k];
        if (pr.hash == ih && pr.len == ilen && dev_streq(sh.text + pr.off, pr.len, id, ilen)) {
            return k;
        }
    }
    return -1;
}

// Lean standalone template expander for VMD_FUNC_NO_RESCAN with pre-compiled VfsNrSeg segments
// (extracted out of pp_substitute_and_expand to eliminate 140B of stack arrays from every recursive frame!)

// Cold helper: collect function-like macro argument slices (extracted to keep pp_expand_buffer stack tiny!)
inline __device__ __noinline__ int pp_collect_func_args(
    const char* in, uint32_t in_len, uint32_t& k,
    const VfsMacroDef& m,
    uint32_t* arg_off, uint32_t* arg_len, int max_args,
    uint32_t& out_lines,
    int* out_total_nargs = nullptr)
{
    int nargs = 0, total_nargs = 0, pdepth = 1;
    uint32_t cur_as = k, arg_lines = 0;
    while (k < in_len && pdepth > 0) {
        while (k < in_len && PP_ARG_CC[(unsigned char)__ldg(in + k)] == 0) k++;
        if (k >= in_len) break;
        char ac = __ldg(in + k);
        if (ac == '\n') { arg_lines++; k++; continue; }
        uint32_t spl = pp_line_splice_len(in, k, in_len);
        if (spl) { arg_lines++; k += spl; continue; }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
        }
        if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
            k += 2;
            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                if (in[k] == '\n') arg_lines++;
                k++;
            }
            if (k + 1 < in_len) k += 2;
            continue;
        }
        if (ac == '"' || (ac == '\'' && !pp_is_digit_sep_quote(in, k, cur_as))) {
            char q = ac; k++;
            while (k < in_len && in[k] != q) {
                if (in[k] == '\\' && k + 1 < in_len) k += 2;
                else k++;
            }
            if (k < in_len) k++;
            continue;
        }
        if (ac == '(') { pdepth++; k++; continue; }
        if (ac == ')') {
            pdepth--;
            if (pdepth == 0) {
                bool omit_empty_zero = false;
                if (total_nargs == 0 && m.num_params == 0 && !m.is_variadic) {
                    omit_empty_zero = true;
                    uint32_t q = cur_as;
                    while (q < k) {
                        char qc = in[q];
                        if (is_space_ch((unsigned char)qc)) { q++; continue; }
                        if (qc == '/' && q + 1 < k && in[q + 1] == '/') {
                            q += 2; while (q < k && in[q] != '\n') q++; continue;
                        }
                        if (qc == '/' && q + 1 < k && in[q + 1] == '*') {
                            q += 2; while (q + 1 < k && !(in[q] == '*' && in[q + 1] == '/')) q++;
                            if (q + 1 < k) q += 2;
                            continue;
                        }
                        omit_empty_zero = false;
                        break;
                    }
                }
                if (!omit_empty_zero) {
                    if (nargs < max_args) {
                        arg_off[nargs] = cur_as;
                        arg_len[nargs] = k - cur_as;
                        nargs++;
                    }
                    total_nargs++;
                }
                k++; break;
            }
            k++; continue;
        }
        if (ac == ',' && pdepth == 1) {
            if (!m.is_variadic || nargs < m.num_params) {
                if (nargs < max_args) {
                    arg_off[nargs] = cur_as;
                    arg_len[nargs] = k - cur_as;
                    nargs++;
                }
                total_nargs++;
                cur_as = k + 1;
            }
            k++; continue;
        }
        k++;
    }
    out_lines = arg_lines;
    if (out_total_nargs) *out_total_nargs = total_nargs;
    return nargs;
}

// Cold helper: follow C99 object-like macro alias chains (extracted to remove hop_hs[16] from pp_expand_buffer!)
template <bool TRACK_MUT>
__device__ __noinline__ void pp_follow_obj_alias(
    PpExpCtx& ctx, const char* in, uint32_t in_len, uint32_t j,
    int32_t& mid, int32_t* hop_hs, int& eff_hs_len)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    const uint32_t* gbloom = ctx.gbloom;
    const uint32_t* mut_bloom = ctx.mut_bloom;
    bool* hit_mut = ctx.hit_mut;
    int hop = 0;
    while (hop < 8 && sh.defs[st.macros[mid].def_id].num_params < 0) {
        const VfsMacroDef& om = sh.defs[st.macros[mid].def_id];
        const char* ob = sh.text + om.body_off;
        uint32_t ol = om.body_len;
        while (ol > 0 && is_space_ch((unsigned char)*ob)) { ob++; ol--; }
        while (ol > 0 && is_space_ch((unsigned char)ob[ol - 1])) ol--;
        if (ol > 0 && is_ident_start_ch((unsigned char)ob[0])) {
            uint32_t q = 1;
            while (q < ol && is_ident_cont_ch((unsigned char)ob[q])) q++;
            if (q == ol) {
                uint64_t nh = fnv1a_hash(ob, ol);
                if constexpr (TRACK_MUT) {
                    if (mut_bloom && bloom_test_ldg(mut_bloom, PP_GBLOOM_MASK, nh)) {
                        if (hit_mut) *hit_mut = true;
                        return;
                    }
                }
                int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, nh) &&
                                st.hash_head[(uint32_t)(nh & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                               ? pp_find_macro_epoch(st, sh, ob, ol, nh, epoch) : -1;
                if (deps) {
                    if (nmid >= 0) deps->record(nh, st.macros[nmid].def_id);
                    else if (gbloom && bloom_test_ldg(gbloom, PP_GBLOOM_MASK, nh)) deps->record(nh, UINT32_MAX);
                }
                if (nmid >= 0 && nmid != mid && !hideset_contains(hop_hs, eff_hs_len, nmid)) {
                    if (sh.defs[st.macros[nmid].def_id].num_params >= 0) {
                        uint32_t pk = j;
                        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
                        if (pk >= in_len || in[pk] != '(') break;
                    }
                    if (eff_hs_len < PP_MAX_HIDESET) hop_hs[eff_hs_len++] = mid;
                    mid = nmid;
                    hop++;
                    continue;
                }
            }
        }
        break;
    }
}

// 256-byte LUT for ITF_SUBST when has_hash==true: 0=safe batch copy (punctuation), 1=ident, 2=digit, 3=ws/quote/#
static __device__ __constant__ const uint8_t PP_CC_SUB[256] = {
    0,0,0,0,0,0,0,0, 0,3,3,0,0,3,0,0, // 0x00..0x0F (\t,\n,\r=3)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, // 0x10..0x1F
    3,0,3,3,1,0,0,3, 0,0,0,0,0,0,0,0, // 0x20..0x2F (' '=3, "=3, #=3, $=1, '=3)
    2,2,2,2,2,2,2,2, 2,2,0,0,0,0,0,0, // 0x30..0x3F (0-9=2)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x40..0x4F (A-O=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,1, // 0x50..0x5F (P-Z=1, _=1)
    0,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1, // 0x60..0x6F (a-o=1)
    1,1,1,1,1,1,1,1, 1,1,1,0,0,0,0,0, // 0x70..0x7F (p-z=1)
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,
};

inline __device__ __noinline__ void pp_out_puts_ni(PpOutBuf& out, const char* s, uint32_t n) {
    out.puts(s, n);
}

// Parse `__VA_OPT__(...)` starting at index `j` (just after `__VA_OPT__`).
// Returns: 0 = ok (opt_s..opt_e trimmed content, after_opt past ')'), 1 = missing '(', 2 = unterminated '('
inline __device__ __noinline__ int pp_parse_va_opt_ni(
    const char* body, uint32_t blen, uint32_t j,
    uint32_t& opt_s, uint32_t& opt_e, uint32_t& after_opt)
{
    uint32_t q = j;
    while (q < blen && is_space_ch((unsigned char)body[q])) q++;
    if (q >= blen || body[q] != '(') {
        opt_s = j; opt_e = j; after_opt = j;
        return 1;
    }
    uint32_t inner_s = q + 1u;
    q = inner_s;
    int pd = 1;
    while (q < blen && pd > 0) {
        char ch = body[q];
        if (ch == '"' || (ch == '\'' && !pp_is_digit_sep_quote(body, q, inner_s))) {
            q++;
            while (q < blen && body[q] != ch) {
                if (body[q] == '\\' && q + 1u < blen) q += 2u;
                else q++;
            }
            if (q < blen) q++;
            continue;
        }
        if (ch == '/' && q + 1u < blen && body[q + 1u] == '*') {
            q += 2u;
            while (q + 1u < blen && !(body[q] == '*' && body[q + 1u] == '/')) q++;
            if (q + 1u < blen) q += 2u;
            continue;
        }
        if (ch == '/' && q + 1u < blen && body[q + 1u] == '/') {
            q += 2u;
            while (q < blen && body[q] != '\n') q++;
            continue;
        }
        if (ch == '(') pd++;
        else if (ch == ')') {
            pd--;
            if (pd == 0) {
                uint32_t s = inner_s, e = q;
                while (s < e && is_space_ch((unsigned char)body[s])) s++;
                while (e > s && is_space_ch((unsigned char)body[e - 1u])) e--;
                opt_s = s; opt_e = e; after_opt = q + 1u;
                return 0;
            }
        }
        q++;
    }
    opt_s = inner_s; opt_e = blen; after_opt = blen;
    return 2;
}

inline __device__ __noinline__ bool pp_slice_has_tokens_ni(const char* s, uint32_t len) {
    uint32_t k = 0;
    while (k < len) {
        uint32_t spl = pp_line_splice_len(s, k, len);
        if (spl) { k += spl; continue; }
        unsigned char c = (unsigned char)s[k];
        if (is_space_ch(c)) { k++; continue; }
        if (c == '/' && k + 1u < len && s[k + 1u] == '*') {
            k += 2u;
            while (k + 1u < len && !(s[k] == '*' && s[k + 1u] == '/')) k++;
            if (k + 1u < len) k += 2u;
            else return false;
            continue;
        }
        if (c == '/' && k + 1u < len && s[k + 1u] == '/') {
            k += 2u;
            while (k < len && s[k] != '\n') k++;
            continue;
        }
        return true;
    }
    return false;
}

inline __device__ __noinline__ void pp_emit_va_opt_diag_ni(
    const PpExpCtx& ctx, uint32_t cur_line, int err_code)
{
    if (!ctx.sh || !ctx.sh->diag.d_recs) return;
    if (ctx.deps) ctx.deps->overflow = true;
    uint32_t off = (ctx.chunk_src_off != UINT32_MAX && ctx.root_call_off != UINT32_MAX)
                       ? (ctx.chunk_src_off + ctx.root_call_off) : 0u;
    const char* msg = (err_code == 1) ? "'__VA_OPT__' must be followed by '('"
                                      : "unterminated '__VA_OPT__' argument";
    diag_emit_raw(ctx.sh->diag.d_recs, ctx.sh->diag.d_cnt, ctx.sh->diag.cap,
                  ctx.tu_id, DIAG_ERROR, DSTG_PP_RAW, ctx.file_id, off, 10u, cur_line, 0u, msg);
}


