#pragma once
#include "frontend/preprocess/pp_types.cuh"

// ============================================================
inline __device__ __noinline__ uint32_t dev_norm_join_path(
    const char* dir, uint32_t dir_len,
    const char* rel, uint32_t rel_len,
    char* out, uint32_t out_cap)
{
    char tmp[384];
    uint32_t tlen = 0;
    if (rel_len > 0 && rel[0] == '/') {
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    } else {
        for (uint32_t i = 0; i < dir_len && tlen + 1 < 384; i++) tmp[tlen++] = dir[i];
        if (tlen > 0 && tmp[tlen - 1] != '/' && tlen + 1 < 384) tmp[tlen++] = '/';
        for (uint32_t i = 0; i < rel_len && tlen + 1 < 384; i++) tmp[tlen++] = rel[i];
    }

    uint16_t seg_s[32], seg_l[32];
    int nseg = 0;
    bool abs = (tlen > 0 && tmp[0] == '/');
    uint32_t i = 0;
    while (i < tlen) {
        while (i < tlen && tmp[i] == '/') i++;
        uint32_t j = i;
        while (j < tlen && tmp[j] != '/') j++;
        uint32_t sl = j - i;
        if (sl > 0) {
            if (sl == 1 && tmp[i] == '.') {
            } else if (sl == 2 && tmp[i] == '.' && tmp[i+1] == '.') {
                if (nseg > 0) nseg--;
            } else if (nseg < 32) {
                seg_s[nseg] = (uint16_t)i;
                seg_l[nseg] = (uint16_t)sl;
                nseg++;
            }
        }
        i = j;
    }

    uint32_t o = 0;
    if (abs && o < out_cap) out[o++] = '/';
    for (int k = 0; k < nseg; k++) {
        if (k > 0 && o < out_cap) out[o++] = '/';
        for (uint32_t c = 0; c < seg_l[k] && o < out_cap; c++) out[o++] = tmp[seg_s[k] + c];
    }
    return o;
}

inline __device__ __noinline__ int32_t vfs_lookup_path(const GpuVfs& vfs, const char* path, uint32_t len) {
    uint64_t h = fnv1a_hash(path, len);
    uint32_t mask = vfs.hash_cap - 1;
    uint32_t slot = (uint32_t)(h & mask);
    for (uint32_t probe = 0; probe < vfs.hash_cap; probe++) {
        const VfsLookupSlot& s = vfs.d_hash[slot];
        if (s.file_id < 0) return -1;
        if (s.key_hash == h && s.key_len == len &&
            dev_streq(vfs.d_paths + s.key_off, s.key_len, path, len)) {
            return s.file_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

inline __device__ __noinline__ int32_t vfs_resolve_include(
    const GpuVfs& vfs, int32_t cur_file_id,
    const char* rel, uint32_t rel_len,
    bool is_quoted, bool is_next)
{
    char cand[384];
    int32_t cur_inc_dir = (cur_file_id >= 0) ? vfs.d_files[cur_file_id].include_dir_id : -1;

    if (is_quoted && !is_next && cur_file_id >= 0) {
        const VfsFileEntry& cf = vfs.d_files[cur_file_id];
        uint32_t clen = dev_norm_join_path(vfs.d_paths + cf.dir_off, cf.dir_len, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }

    int start_dir = is_next ? (cur_inc_dir + 1) : 0;
    if (start_dir < 0) start_dir = 0;
    for (int d = start_dir; d < (int)vfs.num_inc_dirs; d++) {
        const char* idir = vfs.d_paths + vfs.d_inc_off[d];
        uint32_t ilen = vfs.d_inc_len[d];
        uint32_t clen = dev_norm_join_path(idir, ilen, rel, rel_len, cand, 384);
        int32_t id = vfs_lookup_path(vfs, cand, clen);
        if (id >= 0) return id;
    }
    return -1;
}

// ============================================================
// Macro Table Operations (Epoch-Aware, Compact Shared VfsMacroDef)
// ============================================================
// Strictly in-bounds 4-byte read-only global string compare (ZERO out-of-bounds/uninit loads!)
__device__ __forceinline__ bool pp_streq_global(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u && (((uintptr_t)a | (uintptr_t)b) & 3u) == 0u) {
        uint32_t end4 = len & ~3u;
        for (; i < end4; i += 4u) {
            if (__ldg((const uint32_t*)(a + i)) != __ldg((const uint32_t*)(b + i))) return false;
        }
    }
    for (; i < len; i++) {
        if (__ldg(&a[i]) != __ldg(&b[i])) return false;
    }
    return true;
}

// Strictly in-bounds 4-byte generic string compare (works on global & local/stack pointers, initcheck-clean!)
__device__ __forceinline__ bool pp_streq_fast(const char* a, const char* b, uint32_t len) {
    uint32_t i = 0;
    if (len >= 4u && (((uintptr_t)a | (uintptr_t)b) & 3u) == 0u) {
        uint32_t end4 = len & ~3u;
        for (; i < end4; i += 4u) {
            if (*(const uint32_t*)(a + i) != *(const uint32_t*)(b + i)) return false;
        }
    }
    for (; i < len; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

inline __device__ __noinline__ int32_t pp_find_macro_epoch(
    const PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h, uint32_t query_epoch)
{
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    if (cur == PP_HASH_EMPTY) return -1;
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        const PpMacroVer& mv = st.macros[cur];
        if (mv.tag16 == tag && mv.def_epoch <= query_epoch && query_epoch < mv.undef_epoch) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                return (int32_t)cur;
            }
        }
        cur = mv.next;
    }
    return -1;
}

__device__ __forceinline__ void pp_undef_macro(
    PpTuState& st, const PpVfsShared& sh,
    const char* name, uint32_t len, uint64_t h)
{
    if (!bloom_test(st.bloom, PP_BLOOM_MASK, h)) return; // O(1) Bloom short-circuit!
    uint16_t cur = st.hash_head[(uint32_t)(h & (st.hash_cap - 1u))];
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == h && hd.name_len == len &&
                pp_streq_fast(sh.text + hd.name_off, name, len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                return;
            }
        }
        cur = mv.next;
    }
}

__device__ __forceinline__ void pp_install_macro_def(
    PpTuState& st, const PpVfsShared& sh, uint32_t def_id, uint64_t pre_nh = 0ULL)
{
    if (st.num_macros >= st.max_macros || st.num_macros >= 65534u) { st.err_code = -11; return; }
    uint64_t nh = pre_nh ? pre_nh : sh.defs[def_id].name_hash;
    uint16_t tag = (uint16_t)(nh >> 32);
    uint32_t b = (uint32_t)(nh & (st.hash_cap - 1u));
    uint16_t head = st.hash_head[b];
    if (head == PP_HASH_EMPTY || !bloom_test(st.bloom, PP_BLOOM_MASK, nh)) {
        // Guaranteed brand-new macro -> ZERO chain walk, ZERO sh.defs/sh.text reads, single 128-bit STG.128!
        uint32_t ep = ++st.epoch;
        uint32_t mid = st.num_macros++;
        *(uint4*)&st.macros[mid] = make_uint4(def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
        st.hash_head[b] = (uint16_t)mid;
        bloom_set(st.bloom, PP_BLOOM_MASK, nh);
        return;
    }
    const VfsMacroDef& nd = sh.defs[def_id];
    uint16_t cur = head;
    while (cur != PP_HASH_EMPTY) {
        PpMacroVer& mv = st.macros[cur];
        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag) {
            if (mv.def_id == def_id) return; // Identical active def -> skip redundant install!
            const VfsMacroDef& hd = sh.defs[mv.def_id];
            if (hd.name_hash == nh && hd.name_len == nd.name_len &&
                pp_streq_global(sh.text + hd.name_off, sh.text + nd.name_off, nd.name_len)) {
                st.epoch++;
                mv.undef_epoch = st.epoch;
                uint32_t mid = st.num_macros++;
                st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
                st.hash_head[b] = (uint16_t)mid;
                return;
            }
        }
        cur = mv.next;
    }
    st.epoch++;
    uint32_t mid = st.num_macros++;
    st.macros[mid] = {def_id, st.epoch, UINT32_MAX, head, tag};
    st.hash_head[b] = (uint16_t)mid;
    bloom_set(st.bloom, PP_BLOOM_MASK, nh);
}

// ============================================================
// Output Buffer Helper (Always Tracks Exact Required Length!)
// ============================================================
inline __device__ __noinline__ void pp_copy_long(char* d, const char* s, uint32_t take) {
    uint32_t i = 0;
    while (i < take && (((uintptr_t)(d + i)) & 3u) != 0u) { d[i] = s[i]; i++; }
    uint32_t rem = take - i;
    if (rem >= 4u) {
        uint32_t s_mis = (uint32_t)(((uintptr_t)(s + i)) & 3u);
        if (s_mis == 0u) {
            uint32_t end4 = i + (rem & ~3u);
            for (; i < end4; i += 4u) *(uint32_t*)(d + i) = *(const uint32_t*)(s + i);
        } else {
            // Ensure aligned-down source word starts >= s and last loaded word ends < s + take!
            if (i < s_mis && i + 4u <= take) {
                for (uint32_t q = 0; q < 4u; q++) d[i + q] = s[i + q];
                i += 4u;
            }
            if (i >= s_mis) {
                uint32_t avail_s = take - (i - s_mis);
                uint32_t n_words = avail_s >> 2;
                if (n_words >= 2u) {
                    uint32_t n4 = n_words - 1u;
                    const uint32_t* sp = (const uint32_t*)(((uintptr_t)(s + i)) & ~uintptr_t(3u));
                    uint32_t sh = s_mis << 3;
                    uint32_t w0 = *sp++;
                    for (uint32_t j = 0; j < n4; j++, i += 4u) {
                        uint32_t w1 = *sp++;
                        *(uint32_t*)(d + i) = __funnelshift_r(w0, w1, sh);
                        w0 = w1;
                    }
                }
            }
        }
    }
    for (; i < take; i++) d[i] = s[i];
}

struct PpOutBuf {
    char*    buf;
    uint32_t cap;
    uint32_t len;
    bool     overflow;

    __device__ __forceinline__ void putc(char c) {
        if (len < cap) buf[len] = c;
        else overflow = true;
        len++;
    }
    __device__ __forceinline__ void puts(const char* s, uint32_t n) {
        uint32_t avail = (len < cap) ? (cap - len) : 0u;
        uint32_t take  = (n < avail) ? n : avail;
        char* d = buf + len;
        if (take >= 16u) {
            pp_copy_long(d, s, take);
        } else {
            for (uint32_t i = 0; i < take; i++) d[i] = s[i];
        }
        if (take < n) overflow = true;
        len += n;
    }
    __device__ __forceinline__ void put_uint(uint32_t v) {
        char tmp[16];
        int k = 0;
        if (v == 0) tmp[k++] = '0';
        else { while (v > 0) { tmp[k++] = '0' + (v % 10); v /= 10; } }
        for (int i = k - 1; i >= 0; i--) putc(tmp[i]);
    }
};


inline __device__ __noinline__ bool pp_verify_dep_list_serial(
    const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        return false;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}


struct PpIfVal {
    int64_t val;
    bool    is_u;
};

// Parse a C99/C11/C23 character constant ('...', L'...', u'...', U'...', u8'...') starting at s[p].
// Advances p past the closing '\'' and returns true on success.
// Narrow '...' preserves 8-bit char semantics; wide L'...' / u'...' / U'...' decodes full 32-bit
// escapes (\400 -> 256, \x..., \uXXXX, \UXXXXXXXX) and UTF-8 codepoints without 8-bit truncation.
__device__ __forceinline__ bool pp_parse_char_lit(
    const char* s, uint32_t& p, uint32_t end, PpIfVal& out)
{
    uint32_t cur = p;
    bool is_wide = false;
    bool is_u16 = false;
    bool is_unsigned = false;
    if (cur < end && s[cur] == '\'') {
        cur++;
    } else if (cur + 1u < end && s[cur + 1u] == '\'' &&
               (s[cur] == 'L' || s[cur] == 'u' || s[cur] == 'U')) {
        is_wide = true;
        is_u16 = (s[cur] == 'u');
        is_unsigned = (s[cur] == 'u' || s[cur] == 'U');
        cur += 2u;
    } else if (cur + 2u < end && s[cur] == 'u' && s[cur + 1u] == '8' && s[cur + 2u] == '\'') {
        is_wide = false;
        is_unsigned = true;
        cur += 3u;
    } else {
        return false;
    }

    if (cur >= end || s[cur] == '\'') return false;

    int64_t cv = 0;
    if (is_wide) {
        int32_t cp = 0;
        while (cur < end && s[cur] != '\'') {
            cp = decode_utf8_or_escape(s, cur, end, true);
        }
        if (is_u16) cv = (int64_t)(uint16_t)cp;
        else if (is_unsigned) cv = (int64_t)(uint32_t)cp;
        else cv = (int64_t)cp;
    } else {
        while (cur < end && s[cur] != '\'') {
            int32_t ch = decode_utf8_or_escape(s, cur, end, false);
            cv = (cv << 8) | (int64_t)(ch & 0xFF);
        }
    }
    if (cur >= end || s[cur] != '\'') return false;
    cur++;
    p = cur;
    out = {cv, is_unsigned};
    return true;
}

inline __device__ __noinline__ bool pp_parse_simple_int_lit(const char* s, uint32_t n, PpIfVal& out) {
    uint32_t p = 0, e = n;
    while (p < e && is_space_ch((unsigned char)s[p])) p++;
    while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    while (p < e && s[p] == '(' && s[e - 1] == ')') {
        p++; e--;
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
        while (e > p && is_space_ch((unsigned char)s[e - 1])) e--;
    }
    char uop = 0;
    if (p < e && (s[p] == '+' || s[p] == '-' || s[p] == '~')) {
        uop = s[p++];
        while (p < e && is_space_ch((unsigned char)s[p])) p++;
    }
    if (p >= e) return false;
    {
        PpIfVal cv_lit{0, false};
        uint32_t cp = p;
        if (pp_parse_char_lit(s, cp, e, cv_lit) && cp == e) {
            int64_t iv = cv_lit.val;
            if (uop == '-') iv = -iv;
            else if (uop == '~') iv = ~iv;
            out = {iv, cv_lit.is_u};
            return true;
        }
    }
    if (!is_digit_ch((unsigned char)s[p])) return false;
    uint64_t v = 0; bool is_u = false;
    if (s[p] == '0' && p + 1 < e && (s[p+1] == 'x' || s[p+1] == 'X')) {
        p += 2;
        while (p < e) {
            if (s[p] == '\'' && p + 1 < e && is_xdigit_ch((unsigned char)s[p + 1])) { p++; continue; }
            if (!is_xdigit_ch((unsigned char)s[p])) break;
            char c = s[p++];
            uint64_t d = (c >= '0' && c <= '9') ? (c - '0') : (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
            v = (v << 4) | d;
        }
    } else if (s[p] == '0' && p + 1 < e && (s[p+1] == 'b' || s[p+1] == 'B')) {
        p += 2;
        while (p < e) {
            if (s[p] == '\'' && p + 1 < e && (s[p + 1] == '0' || s[p + 1] == '1')) { p++; continue; }
            if (s[p] != '0' && s[p] != '1') break;
            v = (v << 1) | (s[p++] - '0');
        }
    } else if (s[p] == '0') {
        p++;
        while (p < e) {
            if (s[p] == '\'' && p + 1 < e && s[p + 1] >= '0' && s[p + 1] <= '7') { p++; continue; }
            if (s[p] < '0' || s[p] > '7') break;
            v = (v << 3) | (s[p++] - '0');
        }
    } else {
        while (p < e) {
            if (s[p] == '\'' && p + 1 < e && is_digit_ch((unsigned char)s[p + 1])) { p++; continue; }
            if (!is_digit_ch((unsigned char)s[p])) break;
            v = v * 10ULL + (s[p++] - '0');
        }
    }
    while (p < e) {
        if (s[p] == 'u' || s[p] == 'U') { is_u = true; p++; }
        else if (s[p] == 'l' || s[p] == 'L') { p++; }
        else if (p + 1 < e && ((s[p] == 'w' && s[p + 1] == 'b') || (s[p] == 'W' && s[p + 1] == 'B'))) { p += 2; }
        else break;
    }
    if (p != e) return false;
    if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
    int64_t iv = (int64_t)v;
    if (uop == '-') iv = -iv;
    else if (uop == '~') iv = ~iv;
    out = {iv, is_u};
    return true;
}

// Evaluate C23 __has_c_attribute(attr) / __has_c_attribute(gnu::attr)
inline __device__ __noinline__ int64_t pp_eval_has_c_attribute(const char* s, uint32_t len) {
    uint32_t a = 0u, b = len;
    while (a < b && is_space_ch((unsigned char)s[a])) a++;
    while (b > a && is_space_ch((unsigned char)s[b - 1u])) b--;
    if (a >= b) return 0;

    auto strip_dunder = [](const char*& p, uint32_t& l) {
        if (l >= 4u && p[0] == '_' && p[1] == '_' && p[l - 2u] == '_' && p[l - 1u] == '_') {
            p += 2u; l -= 4u;
        }
    };

    // Check for scope::attr
    uint32_t col = b;
    for (uint32_t q = a; q + 1u < b; q++) {
        if (s[q] == ':' && s[q + 1u] == ':') { col = q; break; }
    }
    if (col < b) {
        uint32_t ps = a, pe = col;
        while (pe > ps && is_space_ch((unsigned char)s[pe - 1u])) pe--;
        uint32_t as = col + 2u, ae = b;
        while (as < ae && is_space_ch((unsigned char)s[as])) as++;
        const char* pp = s + ps; uint32_t pl = pe - ps;
        const char* ap = s + as; uint32_t al = ae - as;
        strip_dunder(pp, pl);
        strip_dunder(ap, al);
        if (pl == 3u && dev_streq_cstr(pp, 3u, "gnu")) {
            if (dev_streq_cstr(ap, al, "aligned") ||
                dev_streq_cstr(ap, al, "packed") ||
                dev_streq_cstr(ap, al, "unused") ||
                dev_streq_cstr(ap, al, "weak") ||
                dev_streq_cstr(ap, al, "section") ||
                dev_streq_cstr(ap, al, "always_inline") ||
                dev_streq_cstr(ap, al, "noinline") ||
                dev_streq_cstr(ap, al, "noreturn") ||
                dev_streq_cstr(ap, al, "format") ||
                dev_streq_cstr(ap, al, "deprecated") ||
                dev_streq_cstr(ap, al, "fallthrough") ||
                dev_streq_cstr(ap, al, "warn_unused_result") ||
                dev_streq_cstr(ap, al, "visibility") ||
                dev_streq_cstr(ap, al, "constructor") ||
                dev_streq_cstr(ap, al, "destructor") ||
                dev_streq_cstr(ap, al, "cleanup") ||
                dev_streq_cstr(ap, al, "may_alias") ||
                dev_streq_cstr(ap, al, "pure") ||
                dev_streq_cstr(ap, al, "const") ||
                dev_streq_cstr(ap, al, "used")) {
                return 1;
            }
        }
        return 0;
    }

    const char* ap = s + a;
    uint32_t al = b - a;
    strip_dunder(ap, al);
    if (dev_streq_cstr(ap, al, "deprecated") ||
        dev_streq_cstr(ap, al, "fallthrough") ||
        dev_streq_cstr(ap, al, "maybe_unused") ||
        dev_streq_cstr(ap, al, "nodiscard")) {
        return 202003LL;
    }
    if (dev_streq_cstr(ap, al, "noreturn") || dev_streq_cstr(ap, al, "_Noreturn")) {
        return 202202LL;
    }
    if (dev_streq_cstr(ap, al, "unsequenced") || dev_streq_cstr(ap, al, "reproducible")) {
        return 202207LL;
    }
    return 0;
}

// Classify preprocessor predicate operators:
//   0 = none, 1 = __has_c_attribute, 2 = __has_builtin, 3 = __has_attribute
__device__ __forceinline__ uint8_t pp_has_pred_kind(const char* s, uint32_t len) {
    if (len < 13u || s[0] != '_' || s[1] != '_') return 0u;
    if (len == 13u && dev_streq_cstr(s, 13u, "__has_builtin")) return 2u;
    if (len == 15u && dev_streq_cstr(s, 15u, "__has_attribute")) return 3u;
    if (len == 17u && dev_streq_cstr(s, 17u, "__has_c_attribute")) return 1u;
    return 0u;
}

// Evaluate GNU/Clang __has_builtin(name) — returns 1 ONLY for builtins genuinely implemented in lexer.cu / fc_builtins.cuh!
inline __device__ __noinline__ int64_t pp_eval_has_builtin(const char* s, uint32_t len) {
    uint32_t a = 0u, b = len;
    while (a < b && is_space_ch((unsigned char)s[a])) a++;
    while (b > a && is_space_ch((unsigned char)s[b - 1u])) b--;
    uint32_t l = b - a;
    if (l <= 10u) return 0;
    const char* p = s + a;
    if (!dev_streq_cstr(p, 10u, "__builtin_")) return 0;
    const char* c = p + 10u;
    uint32_t cl = l - 10u;
    switch (c[0]) {
        case 'a':
            if (dev_streq_cstr(c, cl, "abs") ||
                dev_streq_cstr(c, cl, "add_overflow") ||
                dev_streq_cstr(c, cl, "alloca") ||
                dev_streq_cstr(c, cl, "alloca_with_align") ||
                dev_streq_cstr(c, cl, "alloca_uninitialized") ||
                dev_streq_cstr(c, cl, "assume") ||
                dev_streq_cstr(c, cl, "assume_aligned")) return 1;
            return 0;
        case 'b':
            if (dev_streq_cstr(c, cl, "bswap16") ||
                dev_streq_cstr(c, cl, "bswap32") ||
                dev_streq_cstr(c, cl, "bswap64") ||
                dev_streq_cstr(c, cl, "bzero")) return 1;
            return 0;
        case 'c':
            if (dev_streq_cstr(c, cl, "clz") ||
                dev_streq_cstr(c, cl, "clzl") ||
                dev_streq_cstr(c, cl, "clzll") ||
                dev_streq_cstr(c, cl, "ctz") ||
                dev_streq_cstr(c, cl, "ctzl") ||
                dev_streq_cstr(c, cl, "ctzll") ||
                dev_streq_cstr(c, cl, "clrsb") ||
                dev_streq_cstr(c, cl, "clrsbl") ||
                dev_streq_cstr(c, cl, "clrsbll") ||
                dev_streq_cstr(c, cl, "constant_p") ||
                dev_streq_cstr(c, cl, "choose_expr") ||
                dev_streq_cstr(c, cl, "classify_type") ||
                dev_streq_cstr(c, cl, "copysign") ||
                dev_streq_cstr(c, cl, "copysignf") ||
                dev_streq_cstr(c, cl, "copysignl") ||
                dev_streq_cstr(c, cl, "clear_cache")) return 1;
            return 0;
        case 'd':
            if (dev_streq_cstr(c, cl, "dynamic_object_size")) return 1;
            return 0;
        case 'e':
            if (dev_streq_cstr(c, cl, "expect") ||
                dev_streq_cstr(c, cl, "expect_with_probability") ||
                dev_streq_cstr(c, cl, "extract_return_addr")) return 1;
            return 0;
        case 'f':
            if (dev_streq_cstr(c, cl, "ffs") ||
                dev_streq_cstr(c, cl, "ffsl") ||
                dev_streq_cstr(c, cl, "ffsll") ||
                dev_streq_cstr(c, cl, "fabs") ||
                dev_streq_cstr(c, cl, "fabsf") ||
                dev_streq_cstr(c, cl, "fabsl") ||
                dev_streq_cstr(c, cl, "finite") ||
                dev_streq_cstr(c, cl, "finitef") ||
                dev_streq_cstr(c, cl, "finitel") ||
                dev_streq_cstr(c, cl, "frame_address")) return 1;
            return 0;
        case 'h':
            if (dev_streq_cstr(c, cl, "huge_val") ||
                dev_streq_cstr(c, cl, "huge_valf") ||
                dev_streq_cstr(c, cl, "huge_vall")) return 1;
            return 0;
        case 'i':
            if (dev_streq_cstr(c, cl, "inf") ||
                dev_streq_cstr(c, cl, "inff") ||
                dev_streq_cstr(c, cl, "infl") ||
                dev_streq_cstr(c, cl, "isnan") ||
                dev_streq_cstr(c, cl, "isnanf") ||
                dev_streq_cstr(c, cl, "isnanl") ||
                dev_streq_cstr(c, cl, "isinf") ||
                dev_streq_cstr(c, cl, "isinff") ||
                dev_streq_cstr(c, cl, "isinfl") ||
                dev_streq_cstr(c, cl, "isinf_sign") ||
                dev_streq_cstr(c, cl, "isfinite") ||
                dev_streq_cstr(c, cl, "isnormal") ||
                dev_streq_cstr(c, cl, "isunordered") ||
                dev_streq_cstr(c, cl, "isgreater") ||
                dev_streq_cstr(c, cl, "isgreaterequal") ||
                dev_streq_cstr(c, cl, "isless") ||
                dev_streq_cstr(c, cl, "islessequal") ||
                dev_streq_cstr(c, cl, "islessgreater") ||
                dev_streq_cstr(c, cl, "imaxabs")) return 1;
            return 0;
        case 'l':
            if (dev_streq_cstr(c, cl, "labs") ||
                dev_streq_cstr(c, cl, "llabs")) return 1;
            return 0;
        case 'm':
            if (dev_streq_cstr(c, cl, "memcpy") ||
                dev_streq_cstr(c, cl, "memset") ||
                dev_streq_cstr(c, cl, "memmove") ||
                dev_streq_cstr(c, cl, "memcmp") ||
                dev_streq_cstr(c, cl, "mul_overflow")) return 1;
            return 0;
        case 'n':
            if (dev_streq_cstr(c, cl, "nan") ||
                dev_streq_cstr(c, cl, "nanf") ||
                dev_streq_cstr(c, cl, "nanl") ||
                dev_streq_cstr(c, cl, "nans") ||
                dev_streq_cstr(c, cl, "nansf") ||
                dev_streq_cstr(c, cl, "nansl")) return 1;
            return 0;
        case 'o':
            if (dev_streq_cstr(c, cl, "offsetof") ||
                dev_streq_cstr(c, cl, "object_size")) return 1;
            return 0;
        case 'p':
            if (dev_streq_cstr(c, cl, "popcount") ||
                dev_streq_cstr(c, cl, "popcountl") ||
                dev_streq_cstr(c, cl, "popcountll") ||
                dev_streq_cstr(c, cl, "parity") ||
                dev_streq_cstr(c, cl, "parityl") ||
                dev_streq_cstr(c, cl, "parityll") ||
                dev_streq_cstr(c, cl, "prefetch")) return 1;
            return 0;
        case 'r':
            if (dev_streq_cstr(c, cl, "return_address")) return 1;
            return 0;
        case 's':
            if (dev_streq_cstr(c, cl, "sub_overflow") ||
                dev_streq_cstr(c, cl, "strlen") ||
                dev_streq_cstr(c, cl, "signbit") ||
                dev_streq_cstr(c, cl, "signbitf") ||
                dev_streq_cstr(c, cl, "signbitl")) return 1;
            return 0;
        case 't':
            if (dev_streq_cstr(c, cl, "trap") ||
                dev_streq_cstr(c, cl, "types_compatible_p")) return 1;
            return 0;
        case 'u':
            if (dev_streq_cstr(c, cl, "unreachable")) return 1;
            return 0;
        case 'v':
            if (dev_streq_cstr(c, cl, "va_start") ||
                dev_streq_cstr(c, cl, "va_arg") ||
                dev_streq_cstr(c, cl, "va_end") ||
                dev_streq_cstr(c, cl, "va_copy")) return 1;
            return 0;
        case '_':
            if (dev_streq_cstr(c, cl, "__clear_cache")) return 1;
            return 0;
        default:
            return 0;
    }
}

// Evaluate GNU/Clang __has_attribute(attr)
inline __device__ __noinline__ int64_t pp_eval_has_attribute(const char* s, uint32_t len) {
    uint32_t a = 0u, b = len;
    while (a < b && is_space_ch((unsigned char)s[a])) a++;
    while (b > a && is_space_ch((unsigned char)s[b - 1u])) b--;
    if (a >= b) return 0;
    const char* ap = s + a;
    uint32_t al = b - a;
    if (al >= 4u && ap[0] == '_' && ap[1] == '_' && ap[al - 2u] == '_' && ap[al - 1u] == '_') {
        ap += 2u; al -= 4u;
    }
    if (dev_streq_cstr(ap, al, "aligned") ||
        dev_streq_cstr(ap, al, "packed") ||
        dev_streq_cstr(ap, al, "unused") ||
        dev_streq_cstr(ap, al, "used") ||
        dev_streq_cstr(ap, al, "weak") ||
        dev_streq_cstr(ap, al, "section") ||
        dev_streq_cstr(ap, al, "alias") ||
        dev_streq_cstr(ap, al, "mode") ||
        dev_streq_cstr(ap, al, "cleanup") ||
        dev_streq_cstr(ap, al, "transparent_union") ||
        dev_streq_cstr(ap, al, "always_inline") ||
        dev_streq_cstr(ap, al, "noinline") ||
        dev_streq_cstr(ap, al, "noipa") ||
        dev_streq_cstr(ap, al, "noreturn") ||
        dev_streq_cstr(ap, al, "format") ||
        dev_streq_cstr(ap, al, "format_arg") ||
        dev_streq_cstr(ap, al, "deprecated") ||
        dev_streq_cstr(ap, al, "fallthrough") ||
        dev_streq_cstr(ap, al, "warn_unused_result") ||
        dev_streq_cstr(ap, al, "visibility") ||
        dev_streq_cstr(ap, al, "constructor") ||
        dev_streq_cstr(ap, al, "destructor") ||
        dev_streq_cstr(ap, al, "may_alias") ||
        dev_streq_cstr(ap, al, "pure") ||
        dev_streq_cstr(ap, al, "const") ||
        dev_streq_cstr(ap, al, "cold") ||
        dev_streq_cstr(ap, al, "hot") ||
        dev_streq_cstr(ap, al, "nonnull") ||
        dev_streq_cstr(ap, al, "returns_nonnull") ||
        dev_streq_cstr(ap, al, "malloc") ||
        dev_streq_cstr(ap, al, "gnu_inline") ||
        dev_streq_cstr(ap, al, "nothrow") ||
        dev_streq_cstr(ap, al, "artificial")) {
        return 1;
    }
    return 0;
}

__device__ __forceinline__ int64_t pp_eval_has_pred(uint8_t kind, const char* s, uint32_t len) {
    if (kind == 1u) return pp_eval_has_c_attribute(s, len);
    if (kind == 2u) return pp_eval_has_builtin(s, len);
    if (kind == 3u) return pp_eval_has_attribute(s, len);
    return 0;
}

