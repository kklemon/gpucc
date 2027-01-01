#include "frontend/preprocess/pp_stages.hpp"
#include "frontend/preprocess/pp_vfs_lookup.cuh"

namespace {

// Coalesced 16KB SMEM DFA reduction (64 threads x 256B = 16KB/block, idempotent default skip!)
__global__ void k_vfs_dfa_reduce(
    const char* __restrict__ data, uint32_t n,
    uint64_t* __restrict__ chunk_trans,
    uint32_t* __restrict__ chunk_nl,
    uint32_t num_chunks)
{
    __shared__ uint32_t s_buf[4096]; // 16 KB = 64 * 256 bytes
    uint32_t block_byte0 = (blockIdx.x * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    const uint32_t* src32 = (const uint32_t*)(data + block_byte0);
    for (uint32_t w = threadIdx.x; w < full_words; w += 64u) {
        s_buf[w] = src32[w];
    }
    if (threadIdx.x == 0 && (rem & 3u)) {
        uint32_t tail = 0;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(unsigned char)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * 64u + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= n) ? VFS_DFA_CHUNK : (n - s);
    const unsigned char* chunk = (const unsigned char*)s_buf + threadIdx.x * VFS_DFA_CHUNK;
    DfaComposeOp op;
    uint64_t acc = DFA_IDENTITY;
    uint32_t nl = 0;
    bool prev_def = false;
    for (uint32_t i = 0; i < len; i++) {
        unsigned char c = chunk[i];
        if (c > '\\' || (c != '/' && c != '*' && c != '"' && c != '\'' && c != '\\' && c != '\n' && c != '\0')) {
            if (!prev_def) {
                acc = op(acc, dfa_char_trans(c));
                prev_def = true;
            }
        } else {
            acc = op(acc, pp_dfa_trans_at(data, s + i, c));
            prev_def = false;
            if (c == '\n') nl++;
        }
    }
    chunk_trans[cid] = acc;
    chunk_nl[cid] = nl;
}

__device__ __forceinline__ uint32_t vfs_scan_chunk_dirs(
    const char* __restrict__ data, uint32_t n,
    uint32_t cid, uint8_t entry_st, uint32_t entry_nl,
    bool emit, uint32_t out_base,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t e = s + VFS_DFA_CHUNK;
    if (e > n) e = n;

    uint8_t st = entry_st;
    uint32_t nl = entry_nl;
    uint32_t cnt = 0;

    for (uint32_t i = s; i < e; i++) {
        unsigned char c = (unsigned char)data[i];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = i;
            bool ok = true;
            while (ls > 0) {
                char prev = data[ls - 1];
                if (prev == '\n' || prev == '\0') break;
                if (prev != ' ' && prev != '\t') { ok = false; break; }
                ls--;
            }
            if (ok && ((ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') ||
                       (ls >= 3 && data[ls - 1] == '\n' && data[ls - 2] == '\r' && data[ls - 3] == '\\'))) ok = false;
            if (ok) {
                if (emit) {
                    uint32_t end_p = i + 1;
                    uint32_t end_nl = nl;
                    bool in_bcom = false, in_str = false, in_chr = false;
                    while (end_p < n && data[end_p] != '\0') {
                        char ch = data[end_p];
                        if (in_bcom) {
                            if (ch == '\n') end_nl++;
                            if (ch == '*' && end_p + 1 < n && data[end_p + 1] == '/') { in_bcom = false; end_p += 2; continue; }
                            end_p++; continue;
                        }
                        uint32_t spl = pp_line_splice_len(data, end_p, n);
                        if (spl) { end_nl++; end_p += spl; continue; }
                        if (ch == '\n') { end_nl++; end_p++; break; }
                        if (!in_str && !in_chr) {
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '*') { in_bcom = true; end_p += 2; continue; }
                            if (ch == '/' && end_p + 1 < n && data[end_p + 1] == '/') {
                                end_p += 2;
                                while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                                    uint32_t lspl = pp_line_splice_len(data, end_p, n);
                                    if (lspl) { end_nl++; end_p += lspl; }
                                    else end_p++;
                                }
                                if (end_p < n && data[end_p] == '\n') { end_nl++; end_p++; }
                                break;
                            }
                            if (ch == '"') in_str = true;
                            else if (ch == '\'' && !pp_is_digit_sep_quote(data, end_p, 0u)) in_chr = true;
                        } else if (in_str) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '"') in_str = false;
                        } else if (in_chr) {
                            if (ch == '\\' && end_p + 1 < n) { end_p += 2; continue; }
                            if (ch == '\'') in_chr = false;
                        }
                        end_p++;
                    }
                    uint32_t idx = out_base + cnt;
                    VfsDirEntry d{};
                    d.global_start = ls;
                    d.global_hash  = i;
                    d.global_end   = end_p;
                    d.global_nl    = nl;
                    d.end_global_nl = end_nl;
                    d.resolved_fid = -1;
                    d.macro_def_id = UINT32_MAX;
                    out_dirs[idx] = d;
                    out_keys[idx] = ls;
                }
                cnt++;
            }
        }
        st = dfa_apply(pp_dfa_trans_at(data, i, c), st);
        if (c == '\n') nl++;
    }
    return cnt;
}

__global__ void k_vfs_dir_count(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    uint32_t* __restrict__ chunk_dcnt,
    uint8_t* __restrict__ chunk_st_out,
    uint32_t num_chunks)
{
    __shared__ uint32_t s_buf[4096]; // 16 KB = 64 * 256 bytes
    uint32_t block_byte0 = (blockIdx.x * 64u) * VFS_DFA_CHUNK;
    uint32_t rem = (block_byte0 < n) ? (n - block_byte0) : 0u;
    if (rem > 16384u) rem = 16384u;
    uint32_t full_words = rem >> 2;
    const uint32_t* src32 = (const uint32_t*)(data + block_byte0);
    for (uint32_t w = threadIdx.x; w < full_words; w += 64u) {
        s_buf[w] = src32[w];
    }
    if (threadIdx.x == 0 && (rem & 3u)) {
        uint32_t tail = 0;
        uint32_t base = full_words << 2;
        for (uint32_t k = 0; k < (rem & 3u); k++) {
            tail |= ((uint32_t)(unsigned char)data[block_byte0 + base + k]) << (k * 8u);
        }
        s_buf[full_words] = tail;
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * 64u + threadIdx.x;
    if (cid >= num_chunks) return;
    uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
    chunk_st_out[cid] = st;

    uint32_t s = cid * VFS_DFA_CHUNK;
    uint32_t len = (s + VFS_DFA_CHUNK <= n) ? VFS_DFA_CHUNK : (n - s);
    // 8-byte SWAR quick-reject: ~95% of 256-byte chunks contain ZERO '#' bytes -> 0 DFA work!
    if (len == VFS_DFA_CHUNK) {
        const uint64_t* w64 = (const uint64_t*)(s_buf + threadIdx.x * 64u);
        uint64_t has_h = 0ULL;
        for (uint32_t k = 0; k < 32u; k++) {
            uint64_t x = w64[k] ^ 0x2323232323232323ULL; // '#'
            has_h |= (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
        }
        if (has_h == 0ULL) {
            chunk_dcnt[cid] = 0u;
            return;
        }
    }
    const unsigned char* chunk = (const unsigned char*)s_buf + threadIdx.x * VFS_DFA_CHUNK;
    uint32_t cnt = 0;
    for (uint32_t off = 0; off < len; off++) {
        unsigned char c = chunk[off];
        if (c == '#' && st == S_CODE) {
            uint32_t ls = s + off;
            bool ok = true;
            while (ls > 0) {
                char prev = (ls > s) ? (char)chunk[ls - 1u - s] : data[ls - 1u];
                if (prev == '\n' || prev == '\0') break;
                if (prev != ' ' && prev != '\t') { ok = false; break; }
                ls--;
            }
            if (ok && ((ls >= 2 && data[ls - 1] == '\n' && data[ls - 2] == '\\') ||
                       (ls >= 3 && data[ls - 1] == '\n' && data[ls - 2] == '\r' && data[ls - 3] == '\\'))) ok = false;
            if (ok) cnt++;
        }
        st = dfa_apply(pp_dfa_trans_at(data, s + off, c), st);
    }
    chunk_dcnt[cid] = cnt;
}

__global__ void k_vfs_dir_emit(
    const char* __restrict__ data, uint32_t n,
    const uint64_t* __restrict__ chunk_dfa_pre,
    const uint32_t* __restrict__ chunk_nl_pre,
    const uint32_t* __restrict__ chunk_dcnt,
    const uint32_t* __restrict__ chunk_doff,
    uint32_t num_chunks,
    VfsDirEntry* __restrict__ out_dirs,
    uint32_t* __restrict__ out_keys)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks || chunk_dcnt[cid] == 0u) return; // Skip ~95% of chunks in 1 instruction!
    uint8_t st = dfa_apply(chunk_dfa_pre[cid], S_CODE);
    vfs_scan_chunk_dirs(data, n, cid, st, chunk_nl_pre[cid], true, chunk_doff[cid], out_dirs, out_keys);
}

__global__ void k_vfs_map_file_dirs(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    const uint32_t* __restrict__ chunk_nl_pre,
    const char* __restrict__ data,
    uint32_t* __restrict__ file_dir_start,
    uint32_t* __restrict__ file_dir_end,
    uint32_t* __restrict__ file_base_nl)
{
    uint32_t fid = blockIdx.x * blockDim.x + threadIdx.x;
    if (fid >= num_files) return;
    uint32_t lo_off = files[fid].data_off;
    uint32_t hi_off = lo_off + files[fid].data_len;

    uint32_t l = 0, r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < lo_off) l = m + 1; else r = m; }
    uint32_t ds = l;
    r = total_dirs;
    while (l < r) { uint32_t m = (l + r) >> 1; if (dir_keys[m] < hi_off) l = m + 1; else r = m; }
    file_dir_start[fid] = ds;
    file_dir_end[fid]   = l;

    uint32_t cid = lo_off / VFS_DFA_CHUNK;
    uint32_t nl = chunk_nl_pre[cid];
    for (uint32_t i = cid * VFS_DFA_CHUNK; i < lo_off; i++) if (data[i] == '\n') nl++;
    file_base_nl[fid] = nl;
}

__global__ void k_vfs_dir_owner(
    const VfsFileEntry* __restrict__ files, uint32_t num_files,
    const uint32_t* __restrict__ dir_keys, uint32_t total_dirs,
    int32_t* __restrict__ dir_owner_fid)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    uint32_t key = dir_keys[did];
    uint32_t l = 0, r = num_files;
    while (l < r) {
        uint32_t m = (l + r) >> 1;
        if (files[m].data_off + files[m].data_len <= key) l = m + 1;
        else r = m;
    }
    int32_t fid = -1;
    if (l < num_files && key >= files[l].data_off && key < files[l].data_off + files[l].data_len) {
        fid = (int32_t)l;
    }
    dir_owner_fid[did] = fid;
}

// Parse one #define line into the shared VfsMacroDef pool (stack-lean, thread-safe!)
__device__ __noinline__ uint32_t vfs_parse_define_shared(
    const char* raw, uint32_t rlen,
    VfsMacroDef* d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t* d_num_params, uint32_t max_params,
    char* d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* d_global_macro_bloom)
{
    // Fast-path: 92% of #defines have no '/' or '\' -> parse directly out of `raw` (ZERO local stack copy!)
    bool need_strip = false;
    for (uint32_t i = 0; i < rlen; i++) {
        char ch = raw[i];
        if (ch == '/' || ch == '\\') { need_strip = true; break; }
    }
    const char* clean = raw;
    uint32_t clen = rlen;
    uint32_t tmp_dtext_off = UINT32_MAX;
    char small_clean[256];
    if (!need_strip) {
        while (clen > 0 && (clean[clen - 1] == ' ' || clean[clen - 1] == '\t' || clean[clen - 1] == '\n' || clean[clen - 1] == '\r')) clen--;
    } else {
        char* dst = small_clean;
        uint32_t dcap = sizeof(small_clean);
        if (rlen + 16 > dcap) {
            uint32_t tmp_off = atomicAdd(d_text_used, rlen + 16);
            if (tmp_off + rlen + 16 <= max_text) {
                dst = d_text + tmp_off;
                dcap = rlen + 16;
                tmp_dtext_off = tmp_off;
            }
        }
        pp_strip_comments_and_splice(raw, rlen, dst, dcap, clen, true);
        clean = dst;
    }

    uint32_t p = 0;
    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    if (p >= clen || !is_ident_start_ch((unsigned char)clean[p])) return UINT32_MAX;
    uint32_t ns = p;
    while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
    uint32_t nlen = p - ns;

    int16_t num_params = -1;
    uint8_t is_variadic = 0, has_named_va = 0;
    int pcnt = 0;
    uint32_t params_txt_bytes = 0;
    uint32_t plist_start = p;

    // Pass A over param list: count params & text bytes with ZERO local stack arrays!
    if (p < clen && clean[p] == '(') {
        num_params = 0;
        p++;
        while (p < clen) {
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ')') { p++; break; }
            if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                is_variadic = 1; p += 3;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (p < clen && clean[p] == ')') p++;
                break;
            }
            if (p < clen && is_ident_start_ch((unsigned char)clean[p])) {
                uint32_t ps = p;
                while (p < clen && is_ident_cont_ch((unsigned char)clean[p])) p++;
                uint32_t pl = p - ps;
                while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                if (p + 2 < clen && clean[p] == '.' && clean[p+1] == '.' && clean[p+2] == '.') {
                    is_variadic = 1; has_named_va = 1;
                    if (pcnt < (int)PP_MAX_PARAMS) { params_txt_bytes += pl + 1u; pcnt++; }
                    p += 3;
                    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
                    if (p < clen && clean[p] == ')') p++;
                    break;
                }
                if (pcnt < (int)PP_MAX_PARAMS) { params_txt_bytes += pl + 1u; pcnt++; num_params++; }
            }
            while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
            if (p < clen && clean[p] == ',') { p++; continue; }
            if (p < clen && clean[p] == ')') { p++; break; }
            break;
        }
    }

    while (p < clen && (clean[p] == ' ' || clean[p] == '\t')) p++;
    uint32_t blen = (p < clen) ? (clen - p) : 0;

    uint32_t def_id = atomicAdd(d_num_defs, 1u);
    if (def_id >= max_defs) return UINT32_MAX;

    bool reuse_body = (tmp_dtext_off != UINT32_MAX && blen > 0);
    uint32_t total_txt = (nlen + 1u) + ((blen > 0 && !reuse_body) ? (blen + 1u) : 0u) + params_txt_bytes;
    uint32_t tbase = atomicAdd(d_text_used, total_txt);
    uint32_t tcur = tbase;
    bool txt_ok = (tbase + total_txt <= max_text);

    auto copy_txt = [&](const char* src, uint32_t l) -> uint32_t {
        if (!txt_ok) return 0u;
        uint32_t off = tcur;
        for (uint32_t i = 0; i < l; i++) d_text[off + i] = src[i];
        d_text[off + l] = '\0';
        tcur += l + 1u;
        return off;
    };

    uint64_t nh = fnv1a_hash(clean + ns, nlen);
    VfsMacroDef d{};
    d.name_hash    = nh;
    d.name_off     = copy_txt(clean + ns, nlen);
    d.name_len     = nlen;
    if (reuse_body) {
        d_text[tmp_dtext_off + clen] = '\0';
        d.body_off = tmp_dtext_off + p;
    } else {
        d.body_off = (blen > 0) ? copy_txt(clean + p, blen) : 0u;
    }
    d.body_len     = blen;
    d.num_params   = num_params;
    d.is_variadic  = is_variadic;
    d.has_named_va = has_named_va;
    d.flags        = (num_params < 0 && blen == 0) ? VMD_EMPTY : 0;

    // Validate C99 6.10.3.3: '##' cannot appear at either end of a macro replacement list
    if (blen >= 2u) {
        const char* bptr = clean + p;
        if (bptr[0] == '#' && bptr[1] == '#') {
            d.extra_flags |= VMDX_ERR_PASTE_EDGE;
        } else if (bptr[blen - 1u] == '#' && bptr[blen - 2u] == '#') {
            bool last_is_hh = false;
            uint32_t bi = 0u;
            while (bi < blen) {
                char bc = bptr[bi];
                if (bc == ' ' || bc == '\t') { bi++; continue; }
                if (bc == '"' || bc == '\'') {
                    last_is_hh = false;
                    char q = bc; bi++;
                    while (bi < blen && bptr[bi] != q) {
                        if (bptr[bi] == '\\' && bi + 1u < blen) bi += 2u;
                        else bi++;
                    }
                    if (bi < blen) bi++;
                    continue;
                }
                if (bc == '#' && bi + 1u < blen && bptr[bi + 1u] == '#') {
                    last_is_hh = true;
                    bi += 2u;
                    continue;
                }
                last_is_hh = false;
                bi++;
            }
            if (last_is_hh) d.extra_flags |= VMDX_ERR_PASTE_EDGE;
        }
    }

    // Pass B over param list (only when pcnt > 0): emit directly into d_params!
    if (pcnt > 0) {
        uint32_t pstart = atomicAdd(d_num_params, (uint32_t)pcnt);
        if (pstart + (uint32_t)pcnt <= max_params) {
            d.param_start = pstart;
            uint32_t q = plist_start + 1u;
            int k = 0;
            while (q < clen && k < pcnt) {
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ')') break;
                if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                if (q < clen && is_ident_start_ch((unsigned char)clean[q])) {
                    uint32_t ps = q;
                    while (q < clen && is_ident_cont_ch((unsigned char)clean[q])) q++;
                    uint32_t pl = q - ps;
                    uint64_t ph = fnv1a_hash(clean + ps, pl);
                    for (int j = 0; j < k; j++) {
                        const VfsMacroParam& prev = d_params[pstart + j];
                        if (prev.hash == ph && prev.len == pl && dev_streq(d_text + prev.off, prev.len, clean + ps, pl)) {
                            d.extra_flags |= VMDX_ERR_DUP_PARAM;
                            break;
                        }
                    }
                    d_params[pstart + k] = {ph, copy_txt(clean + ps, pl), pl};
                    k++;
                    while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                    if (q + 2 < clen && clean[q] == '.' && clean[q+1] == '.' && clean[q+2] == '.') break;
                }
                while (q < clen && (clean[q] == ' ' || clean[q] == '\t')) q++;
                if (q < clen && clean[q] == ',') { q++; continue; }
                break;
            }
        }
    }
    d_defs[def_id] = d;
    bloom_set_atomic(d_global_macro_bloom, PP_GBLOOM_MASK, nh);
    return def_id;
}

// Pre-decode ONE directive (shared by full Pass 0b and incremental fid=0 Pass 0!)
__device__ __forceinline__ void vfs_predecode_one_dir(
    const GpuVfs& vfs,
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t did,
    int32_t fid,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_global_undef_bloom)
{
    VfsDirEntry& d = d_dirs[did];
    const char* data = vfs.d_data;
    uint32_t file_end = (fid >= 0) ? (vfs.d_files[fid].data_off + vfs.d_files[fid].data_len) : vfs.data_size;
    uint32_t g_end = (d.global_end > file_end) ? file_end : d.global_end;

    uint32_t dp = d.global_hash + 1;
    while (dp < g_end) {
        if (data[dp] == ' ' || data[dp] == '\t') { dp++; continue; }
        uint32_t spl = pp_line_splice_len(data, dp, g_end);
        if (spl) { dp += spl; continue; }
        break;
    }
    uint32_t kw_s = dp;
    while (dp < g_end && is_ident_cont_ch((unsigned char)data[dp])) dp++;
    const char* kw_ptr = data + kw_s;
    uint32_t kw_l = dp - kw_s;
    char kw_buf[24];
    if (dp < g_end && data[dp] == '\\' && pp_line_splice_len(data, dp, g_end) > 0u) {
        uint32_t kl = 0;
        for (uint32_t q = kw_s; q < dp && kl < sizeof(kw_buf); q++) kw_buf[kl++] = data[q];
        while (dp < g_end) {
            uint32_t spl = pp_line_splice_len(data, dp, g_end);
            if (spl) { dp += spl; continue; }
            if (is_ident_cont_ch((unsigned char)data[dp])) {
                if (kl < sizeof(kw_buf)) kw_buf[kl++] = data[dp];
                dp++;
                continue;
            }
            break;
        }
        kw_ptr = kw_buf;
        kw_l = kl;
    }
    uint32_t rest_s = dp, rest_e = g_end;
    if (rest_e > rest_s && data[rest_e - 1] == '\n') rest_e--;
    uint32_t rlen = (rest_e > rest_s) ? (rest_e - rest_s) : 0;

    if (kw_l == 6 && dev_streq_cstr(kw_ptr, 6, "define")) {
        // Ignore glibc <sys/cdefs.h>'s `!defined(__GNUC__)` fallback `#define __attribute__(xyz) /* Ignore */`
        // so native TK_ATTRIBUTE (__attribute__((noinline|always_inline|aligned|packed|...))) survives
        // after `#include <stdio.h>` / `<stdint.h>` in user TUs!
        if (fid >= 0 && vfs.d_files[fid].path_len >= 12u &&
            dev_streq_cstr(vfs.d_paths + vfs.d_files[fid].path_off + vfs.d_files[fid].path_len - 12u, 12, "/sys/cdefs.h")) {
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            if (rest_e - k >= 14u && dev_streq_cstr(data + k, 14, "__attribute__(")) {
                return;
            }
        }
        d.kind = DIR_DEFINE;
        uint32_t did_m = vfs_parse_define_shared(
            data + rest_s, rlen,
            d_defs, d_num_defs, max_defs,
            d_params, d_num_params, max_params,
            d_text, d_text_used, max_text,
            d_global_macro_bloom);
        d.macro_def_id = did_m;
        if (did_m != UINT32_MAX) {
            d.arg_hash = d_defs[did_m].name_hash;
            if (d_defs[did_m].extra_flags & (VMDX_ERR_PASTE_EDGE | VMDX_ERR_DUP_PARAM)) {
                d._pad[1] |= DIR_ERR_DEFINE_BAD;
            }
        }
    } else if (kw_l == 5 && dev_streq_cstr(kw_ptr, 5, "undef")) {
        d.kind = DIR_UNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) {
            d.arg_off  = ns;
            d.arg_len  = k - ns;
            d.arg_hash = fnv1a_hash(data + ns, k - ns);
            bloom_set_atomic(d_global_undef_bloom, PP_UBLOOM_MASK, d.arg_hash);
        }
    } else if (kw_l == 5 && dev_streq_cstr(kw_ptr, 5, "ifdef")) {
        d.kind = DIR_IFDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 6 && dev_streq_cstr(kw_ptr, 6, "ifndef")) {
        d.kind = DIR_IFNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        uint32_t ns = k;
        while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
        if (k > ns) { d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns); }
    } else if (kw_l == 2 && dev_streq_cstr(kw_ptr, 2, "if")) {
        d.kind = DIR_IF;
        // Fast-fold simple `#if 0`, `#if 1`, `#if defined(X)`, `#if !defined(X)`!
        char cl[256]; uint32_t cln = 0;
        if (rlen < 240) {
            pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
            uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (cln - k == 1 && cl[k] == '0') { d.kind = DIR_IF_0; return; }
            if (cln - k == 1 && cl[k] == '1') { d.kind = DIR_IF_1; return; }
            bool neg = false;
            if (k < cln && cl[k] == '!') { neg = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
            if (cln - k >= 8 && dev_streq_cstr(cl + k, 7, "defined") &&
                !is_ident_cont_ch((unsigned char)cl[k + 7])) {
                k += 7;
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                bool par = false;
                if (k < cln && cl[k] == '(') { par = true; k++; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; }
                uint32_t ns = k;
                while (k < cln && is_ident_cont_ch((unsigned char)cl[k])) k++;
                uint32_t ne = k;
                if (par) { while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++; if (k < cln && cl[k] == ')') k++; }
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (k == cln && ne > ns) {
                    // Locate exact identifier substring in raw vfs.d_data (if simple)
                    uint32_t rk = rest_s;
                    while (rk + (ne - ns) <= rest_e) {
                        if (dev_streq(data + rk, ne - ns, cl + ns, ne - ns) &&
                            (rk == rest_s || !is_ident_cont_ch((unsigned char)data[rk - 1])) &&
                            (rk + (ne - ns) == rest_e || !is_ident_cont_ch((unsigned char)data[rk + (ne - ns)]))) {
                            d.kind = neg ? DIR_IFNDEF : DIR_IFDEF;
                            d.arg_off  = rk;
                            d.arg_len  = ne - ns;
                            d.arg_hash = fnv1a_hash(data + rk, ne - ns);
                            break;
                        }
                        rk++;
                    }
                }
            }
        }
        if (d.kind == DIR_IF) {
            bool clean_expr = true;
            for (uint32_t q = rest_s; q < rest_e; q++) {
                if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
            }
            d._pad[0] = clean_expr ? 1 : 0;
            d.arg_off = rest_s;
            d.arg_len = rlen;
        }
    } else if (kw_l == 4 && dev_streq_cstr(kw_ptr, 4, "elif")) {
        d.kind = DIR_ELIF;
        bool clean_expr = true;
        for (uint32_t q = rest_s; q < rest_e; q++) {
            if (data[q] == '/' || data[q] == '\\') { clean_expr = false; break; }
        }
        if (clean_expr) {
            uint32_t k = rest_s;
            while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
            uint32_t ke = rest_e;
            while (ke > k && (data[ke - 1] == ' ' || data[ke - 1] == '\t' || data[ke - 1] == '\r')) ke--;
            if (ke - k == 1 && data[k] == '0') { d.kind = DIR_ELIF_0; return; }
            if (ke - k == 1 && data[k] == '1') { d.kind = DIR_ELIF_1; return; }
        }
        d._pad[0] = clean_expr ? 1 : 0;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 7 && dev_streq_cstr(kw_ptr, 7, "elifdef")) {
        d.kind = DIR_ELIFDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        if (k < rest_e && is_ident_start_ch((unsigned char)data[k])) {
            uint32_t ns = k;
            while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
            d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns);
        }
    } else if (kw_l == 8 && dev_streq_cstr(kw_ptr, 8, "elifndef")) {
        d.kind = DIR_ELIFNDEF;
        uint32_t k = rest_s;
        while (k < rest_e && (data[k] == ' ' || data[k] == '\t')) k++;
        if (k < rest_e && is_ident_start_ch((unsigned char)data[k])) {
            uint32_t ns = k;
            while (k < rest_e && is_ident_cont_ch((unsigned char)data[k])) k++;
            d.arg_off = ns; d.arg_len = k - ns; d.arg_hash = fnv1a_hash(data + ns, k - ns);
        }
    } else if (kw_l == 4 && dev_streq_cstr(kw_ptr, 4, "else")) {
        d.kind = DIR_ELSE;
    } else if (kw_l == 5 && dev_streq_cstr(kw_ptr, 5, "endif")) {
        d.kind = DIR_ENDIF;
    } else if ((kw_l == 7 && dev_streq_cstr(kw_ptr, 7, "include")) ||
               (kw_l == 12 && dev_streq_cstr(kw_ptr, 12, "include_next"))) {
        bool is_next = (kw_l == 12);
        d.kind = is_next ? DIR_INCLUDE_NEXT : DIR_INCLUDE;
        d.arg_off = rest_s;
        d.arg_len = rlen;
        char cl[384]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (k < cln && (cl[k] == '"' || cl[k] == '<')) {
            bool quoted = (cl[k] == '"');
            char close = quoted ? '"' : '>';
            uint32_t e = k + 1;
            while (e < cln && cl[e] != close) e++;
            if (e > k + 1 && e < cln) {
                d.resolved_fid = vfs_resolve_include(vfs, fid, cl + k + 1, e - (k + 1), quoted, is_next);
            } else {
                d.resolved_fid = -1;
            }
        } else {
            d.resolved_fid = -2; // computed `#include MACRO`
        }
    } else if (kw_l == 5 && dev_streq_cstr(kw_ptr, 5, "error")) {
        d.kind = DIR_ERROR;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 7 && dev_streq_cstr(kw_ptr, 7, "warning")) {
        d.kind = DIR_WARNING;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 4 && dev_streq_cstr(kw_ptr, 4, "line")) {
        d.kind = DIR_LINE;
        d.arg_off = rest_s;
        d.arg_len = rlen;
    } else if (kw_l == 6 && dev_streq_cstr(kw_ptr, 6, "pragma")) {
        char cl[128]; uint32_t cln = 0;
        pp_strip_comments_and_splice(data + rest_s, rlen, cl, sizeof(cl), cln);
        uint32_t k = 0; while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
        if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "once")) d.kind = DIR_PRAGMA_ONCE;
        else if (cln - k >= 4 && dev_streq_cstr(cl + k, 4, "pack") &&
                 (cln - k == 4 || !is_ident_cont_ch((unsigned char)cl[k + 4]))) d.kind = DIR_PRAGMA_PACK;
        else if ((cln - k >= 10 && dev_streq_cstr(cl + k, 10, "push_macro") &&
                  (cln - k == 10 || !is_ident_cont_ch((unsigned char)cl[k + 10]))) ||
                 (cln - k >= 9 && dev_streq_cstr(cl + k, 9, "pop_macro") &&
                  (cln - k == 9 || !is_ident_cont_ch((unsigned char)cl[k + 9])))) {
            bool is_push = (cl[k + 1] == 'u');
            k += is_push ? 10u : 9u;
            while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
            if (k < cln && cl[k] == '(') {
                k++;
                while (k < cln && (cl[k] == ' ' || cl[k] == '\t')) k++;
                if (k < cln && cl[k] == '"') {
                    uint32_t ms = ++k;
                    while (k < cln && cl[k] != '"') k++;
                    uint32_t ml = k - ms;
                    if (k < cln && ml > 0) {
                        uint32_t rk = rest_s;
                        while (rk + ml <= rest_e) {
                            if (rk > rest_s && data[rk - 1] == '"' && dev_streq(data + rk, ml, cl + ms, ml) &&
                                rk + ml < rest_e && data[rk + ml] == '"') {
                                d.kind     = is_push ? DIR_PRAGMA_PUSH_MACRO : DIR_PRAGMA_POP_MACRO;
                                d.arg_off  = rk;
                                d.arg_len  = ml;
                                d.arg_hash = fnv1a_hash(data + rk, ml);
                                if (!is_push) bloom_set_atomic(d_global_undef_bloom, PP_UBLOOM_MASK, d.arg_hash);
                                break;
                            }
                            rk++;
                        }
                    }
                }
            }
        }
    }
}

// Parallel Pass 0b: Pre-decode EVERY directive across the entire VFS in parallel!
__global__ void k_vfs_predecode_dirs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_global_undef_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    vfs_predecode_one_dir(vfs, d_dirs, did, d_owner_fid[did],
                          d_defs, d_num_defs, max_defs,
                          d_params, d_num_params, max_params,
                          d_text, d_text_used, max_text,
                          d_global_macro_bloom, d_global_undef_bloom);
}

// Parse CLI -D predefs into shared VfsMacroDef pool in parallel (256 threads, exact line order preserved!)
__global__ void k_vfs_parse_predefs(
    const char* __restrict__ d_predefs, uint32_t predefs_len,
    VfsMacroDef* __restrict__ d_defs, uint32_t* d_num_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t* d_num_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t* d_text_used, uint32_t max_text,
    uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_predef_ids, uint32_t* d_num_predefs, uint32_t max_predefs)
{
    __shared__ uint32_t s_ls[512];
    __shared__ uint32_t s_le[512];
    __shared__ uint32_t s_ids[512];
    __shared__ uint32_t s_n;
    __shared__ uint32_t s_pos;
    __shared__ uint32_t s_out_cnt;

    if (threadIdx.x == 0) { s_pos = 0u; s_out_cnt = 0u; }
    __syncthreads();

    while (true) {
        if (threadIdx.x == 0) {
            uint32_t p = s_pos;
            uint32_t n = 0u;
            while (p < predefs_len && n < 512u) {
                uint32_t ls = p;
                while (p < predefs_len && d_predefs[p] != '\n') p++;
                uint32_t le = p;
                if (p < predefs_len) p++;
                if (le - ls > 8u && dev_streq_cstr(d_predefs + ls, 8u, "#define ")) {
                    s_ls[n] = ls + 8u;
                    s_le[n] = le;
                    n++;
                }
            }
            s_pos = p;
            s_n = n;
        }
        __syncthreads();
        uint32_t n = s_n;
        if (n == 0u) break;

        for (uint32_t k = threadIdx.x; k < n; k += blockDim.x) {
            uint32_t ls = s_ls[k], le = s_le[k];
            s_ids[k] = vfs_parse_define_shared(
                d_predefs + ls, le - ls,
                d_defs, d_num_defs, max_defs,
                d_params, d_num_params, max_params,
                d_text, d_text_used, max_text,
                d_global_macro_bloom);
        }
        __syncthreads();

        if (threadIdx.x == 0) {
            uint32_t cnt = s_out_cnt;
            for (uint32_t k = 0; k < n; k++) {
                uint32_t id = s_ids[k];
                if (id != UINT32_MAX && cnt < max_predefs) d_predef_ids[cnt++] = id;
            }
            s_out_cnt = cnt;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) *d_num_predefs = s_out_cnt;
}

// Classify ONE macro def (shared by full Pass 0 and incremental fid=0 Pass 0!)
__device__ __forceinline__ void vfs_classify_one_macro(
    VfsMacroDef* __restrict__ d_defs, uint32_t id,
    const VfsMacroParam* __restrict__ d_params,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_heavy_bloom,
    VfsNrSeg* __restrict__ d_nr_segs,
    uint32_t* __restrict__ d_num_nr_segs,
    uint32_t max_nr_segs,
    uint32_t* __restrict__ d_sheavy_bloom)
{
    VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0) {
        if (m.num_params >= 0) m.flags |= VMD_FUNC_NO_RESCAN | VMD_FUNC_CONST;
        return;
    }
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    bool has_hash = false;
    bool simple = (m.num_params < 0);
    bool func_nr = (m.num_params >= 0);
    bool uses_param = false;
    bool is_repeater = false;
    uint64_t call_h[4] = {0, 0, 0, 0};
    int n_call_h = 0;
    int tot_p = (m.num_params >= 0) ? (m.num_params + (m.has_named_va ? 1 : 0)) : 0;

    uint32_t i = 0;
    while (i < bl) {
        if (!simple && !func_nr && bl >= 384u) {
            if (!has_hash) {
                while (i < bl) {
                    if (b[i] == '#') { has_hash = true; break; }
                    i++;
                }
            }
            break;
        }
        unsigned char c = (unsigned char)b[i];
        if (c == '#') { has_hash = true; simple = false; func_nr = false; i++; continue; }
        if (c == '\\' || (c == '/' && i + 1 < bl && (b[i+1] == '/' || b[i+1] == '*'))) {
            simple = false; func_nr = false; i++; continue;
        }
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++;
            continue;
        }
        if (is_digit_ch(c)) {
            bool hex = (c == '0' && i + 1 < bl && (b[i + 1] == 'x' || b[i + 1] == 'X'));
            i++;
            while (i < bl) {
                unsigned char nc = (unsigned char)b[i];
                if (nc == '\'' && i + 1 < bl && is_ident_cont_ch((unsigned char)b[i + 1])) {
                    i += 2;
                    continue;
                }
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < bl && (b[i] == '+' || b[i] == '-')) i++;
                        continue;
                    }
                    i++;
                } else break;
            }
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            if (j < bl && pp_is_lit_prefix_for_quote(b + i, ilen, b[j])) {
                char q = b[j++];
                while (j < bl && b[j] != q) { if (b[j] == '\\' && j + 1 < bl) j += 2; else j++; }
                if (j < bl) j++;
                i = j; continue;
            }
            bool is_spec = pp_is_special_builtin(b + i, ilen);
            bool in_gb = bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h);
            if (simple && (is_spec || in_gb)) {
                simple = false;
            }
            if (m.num_params >= 0) {
                if (m.is_variadic && ilen == 10 && dev_streq_cstr(b + i, 10, "__VA_OPT__")) {
                    uses_param = true;
                    func_nr = false;
                    i = j; continue;
                }
                bool is_param = false;
                if (func_nr || !is_repeater) {
                    is_param = (m.is_variadic && !m.has_named_va && ilen == 11 && dev_streq_cstr(b + i, 11, "__VA_ARGS__"));
                    for (int k = 0; !is_param && k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + i, ilen)) {
                            is_param = true;
                        }
                    }
                }
                if (is_param) {
                    uses_param = true;
                    uint32_t q = j;
                    while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                    if (q < bl && b[q] == '(') func_nr = false;
                } else {
                    if (is_spec || in_gb) {
                        func_nr = false;
                        // Detect multiplicative/repeater macros (e.g. CORE4 -> 2x CORE2, LUT8 -> 2x LUT4, UNI -> 3x FIELD_PREP)!
                        if (!is_repeater && in_gb) {
                            uint32_t q = j;
                            while (q < bl && (b[q] == ' ' || b[q] == '\t')) q++;
                            if (q < bl && b[q] == '(') {
                                bool seen = false;
                                for (int k = 0; k < n_call_h; k++) if (call_h[k] == h) { seen = true; break; }
                                if (seen) is_repeater = true;
                                else if (n_call_h < 4) call_h[n_call_h++] = h;
                            }
                        }
                    }
                }
            }
            i = j; continue;
        }
        i++;
    }
    if (simple) {
        m.flags |= VMD_SIMPLE_LIT;
        // Detect trimmed literal "1" for Linux kconfig IS_ENABLED/IS_BUILTIN fast-path
        {
            uint32_t bs = 0, be = bl;
            while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
            while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
            if (be - bs == 1u && b[bs] == '1') m.extra_flags |= VMDX_IS_LIT_ONE;
        }
        // Pre-parse single (optionally parenthesized) integer literal -> VMD_SIMPLE_INT + simple_int_val!
        PpIfVal sv{0, false};
        if (pp_parse_simple_int_lit(b, bl, sv)) {
            m.flags |= VMD_SIMPLE_INT;
            m.simple_int_val = sv.val;
            if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
        }
    }
    if (has_hash) m.flags |= VMD_HAS_HASH;
    if (m.num_params < 0 && !simple && !has_hash && bl > 0) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (bs < be && is_ident_start_ch((unsigned char)b[bs])) {
            uint32_t q = bs + 1u;
            while (q < be && is_ident_cont_ch((unsigned char)b[q])) q++;
            if (q == be) m.extra_flags |= VMDX_SINGLE_IDENT;
        }
    }
    if (func_nr) {
        m.flags |= VMD_FUNC_NO_RESCAN;
        if (!uses_param) {
            m.flags |= VMD_FUNC_CONST;
            PpIfVal sv{0, false};
            if (pp_parse_simple_int_lit(b, bl, sv)) {
                m.simple_int_val = sv.val;
                m.extra_flags |= VMDX_FUNC_CONST_INT;
                if (sv.is_u) m.extra_flags |= VMDX_INT_UNSIGNED;
            }
        } else if (!m.is_variadic && m.num_params >= 1 && m.num_params <= 8 && bl >= 1u && bl <= 1024u) {
            // Detect VMDX_PAREN_ARG: trimmed body is literally `param_k` or `(param_k)` (e.g. AV_LE2NEC(s, x) -> (x)!)
            if (bl < 64u) {
                uint32_t ps = 0, pe = bl;
                while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                bool has_par = false;
                if (pe - ps >= 3u && b[ps] == '(' && b[pe - 1] == ')') {
                    has_par = true; ps++; pe--;
                    while (ps < pe && is_space_ch((unsigned char)b[ps])) ps++;
                    while (pe > ps && is_space_ch((unsigned char)b[pe - 1])) pe--;
                }
                if (ps < pe && is_ident_start_ch((unsigned char)b[ps])) {
                    uint32_t q = ps + 1u;
                    while (q < pe && is_ident_cont_ch((unsigned char)b[q])) q++;
                    if (q == pe) {
                        uint32_t il = pe - ps;
                        uint64_t ih = fnv1a_hash(b + ps, il);
                        for (int k = 0; k < tot_p; k++) {
                            const VfsMacroParam& pr = d_params[m.param_start + k];
                            if (pr.hash == ih && pr.len == il && dev_streq(d_text + pr.off, pr.len, b + ps, il)) {
                                m.extra_flags |= VMDX_PAREN_ARG;
                                m.paste_sfx_off = (uint8_t)k;
                                m.paste_sfx_len = has_par ? 1u : 0u;
                                break;
                            }
                        }
                    }
                }
            }
            if (d_nr_segs && d_num_nr_segs && bl >= 3u) {
            // Pre-compile literal+param template segments so Pass 2 expands xda_le/xda_be/ENTRY in bulk 4B puts!
            VfsNrSeg segs[48];
            uint32_t nsegs = 0;
            uint32_t lit_s = 0;
            uint32_t p = 0;
            bool ok_seg = true;
            while (p < bl) {
                unsigned char c = (unsigned char)b[p];
                if (c == '"' || c == '\'') {
                    char q = (char)c; p++;
                    while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                    if (p < bl) p++;
                    continue;
                }
                if (is_digit_ch(c)) {
                    bool hex = (c == '0' && p + 1 < bl && (b[p + 1] == 'x' || b[p + 1] == 'X'));
                    p++;
                    while (p < bl) {
                        unsigned char nc = (unsigned char)b[p];
                        if (is_ident_cont_ch(nc) || nc == '.') {
                            if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                                p++;
                                if (p < bl && (b[p] == '+' || b[p] == '-')) p++;
                                continue;
                            }
                            p++;
                        } else break;
                    }
                    continue;
                }
                if (is_ident_start_ch(c)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= c; h *= 1099511628211ULL;
                    uint32_t j = p + 1;
                    while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                        h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
                    }
                    uint32_t ilen = j - p;
                    if (j < bl && pp_is_lit_prefix_for_quote(b + p, ilen, b[j])) {
                        char q = b[j++];
                        while (j < bl && b[j] != q) { if (b[j] == '\\' && j + 1 < bl) j += 2; else j++; }
                        if (j < bl) j++;
                        p = j; continue;
                    }
                    int pidx = -1;
                    for (int k = 0; k < tot_p; k++) {
                        const VfsMacroParam& pr = d_params[m.param_start + k];
                        if (pr.hash == h && pr.len == ilen && dev_streq(d_text + pr.off, pr.len, b + p, ilen)) {
                            pidx = k; break;
                        }
                    }
                    if (pidx >= 0) {
                        if (nsegs >= 47u) { ok_seg = false; break; }
                        segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(p - lit_s), (int16_t)pidx, 0u};
                        lit_s = j;
                    }
                    p = j; continue;
                }
                p++;
            }
            if (ok_seg && nsegs > 0) {
                if (lit_s < bl) segs[nsegs++] = {(uint16_t)lit_s, (uint16_t)(bl - lit_s), (int16_t)-1, 0u};
                uint32_t soff = atomicAdd(d_num_nr_segs, nsegs);
                if (soff + nsegs <= max_nr_segs) {
                    for (uint32_t s = 0; s < nsegs; s++) d_nr_segs[soff + s] = segs[s];
                    m.nr_seg_off = soff;
                    m.nr_seg_cnt = (uint16_t)nsegs;
                }
            }
            }
        }
    }
    if (d_heavy_bloom && (is_repeater ||
                          (m.num_params >= 0 && !func_nr && bl >= 140u) ||
                          (m.num_params >= 5 && !func_nr && bl >= 48u) ||
                          (m.num_params >= 0 && bl >= 384u) ||
                          (m.num_params < 0 && !simple && bl >= 384u))) {
        bloom_set_atomic(d_heavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }
    if (d_sheavy_bloom && ((m.num_params >= 3 && !func_nr && bl >= 380u) ||
                           (m.num_params >= 0 && !func_nr && bl >= 512u) ||
                           (m.num_params < 0 && !simple && bl >= 1024u))) {
        bloom_set_atomic(d_sheavy_bloom, PP_HBLOOM_MASK, m.name_hash);
    }

    // Detect VMDX_SIMPLE_PASTE: 1-param template with single `PFX##P` or `P##SFX` and ZERO other macros/params!
    // (Crushes FFmpeg mov_chan.c `ID(_0) {.id = c_##_0}` & Linux `X86_FEATURE_##x` / `CONFIG_##x`!)
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl > 2u && bl < 128u && m.nr_seg_cnt == 0u) {
        const VfsMacroParam& pr = d_params[m.param_start];
        int hh_cnt = 0;
        uint32_t hh_pos = 0u;
        bool bad_sp = false;
        for (uint32_t p = 0; p < bl && !bad_sp; ) {
            unsigned char ch = (unsigned char)b[p];
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                if (p < bl) p++;
                continue;
            }
            if (ch == '\\' || (ch == '/' && p + 1 < bl && (b[p + 1] == '/' || b[p + 1] == '*'))) {
                bad_sp = true; break;
            }
            if (ch == '#') {
                if (p + 1 < bl && b[p + 1] == '#') {
                    hh_pos = p; hh_cnt++; p += 2;
                    if (hh_cnt > 1) { bad_sp = true; break; }
                    continue;
                }
                bad_sp = true; break;
            }
            p++;
        }
        if (!bad_sp && hh_cnt == 1) {
            uint32_t le = hh_pos;
            while (le > 0 && (b[le - 1] == ' ' || b[le - 1] == '\t')) le--;
            uint32_t ls = le;
            while (ls > 0 && is_ident_cont_ch((unsigned char)b[ls - 1])) ls--;
            uint32_t rs = hh_pos + 2u;
            while (rs < bl && (b[rs] == ' ' || b[rs] == '\t')) rs++;
            uint32_t re = rs;
            while (re < bl && is_ident_cont_ch((unsigned char)b[re])) re++;
            uint32_t ll = le - ls, rl = re - rs;
            bool l_is_p = (ll == pr.len && dev_streq(d_text + pr.off, pr.len, b + ls, ll));
            bool r_is_p = (rl == pr.len && dev_streq(d_text + pr.off, pr.len, b + rs, rl));
            if ((l_is_p ^ r_is_p) && ll > 0 && rl > 0 && (r_is_p ? is_ident_start_ch((unsigned char)b[ls]) : true)) {
                // Verify NO other identifiers in body are param_0, special builtins, or global macros!
                bool ok_rest = true;
                for (uint32_t p = 0; p < bl && ok_rest; ) {
                    if (p == ls) { p = re; continue; }
                    unsigned char ch = (unsigned char)b[p];
                    if (ch == '"' || ch == '\'') {
                        char q = (char)ch; p++;
                        while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                        if (p < bl) p++;
                        continue;
                    }
                    if (is_digit_ch(ch)) {
                        p++;
                        while (p < bl && (is_ident_cont_ch((unsigned char)b[p]) || b[p] == '.')) p++;
                        continue;
                    }
                    if (is_ident_start_ch(ch)) {
                        uint64_t ih = 14695981039346656037ULL;
                        ih ^= ch; ih *= 1099511628211ULL;
                        uint32_t j = p + 1u;
                        while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                            ih ^= (unsigned char)b[j++]; ih *= 1099511628211ULL;
                        }
                        uint32_t il = j - p;
                        if (j < bl && pp_is_lit_prefix_for_quote(b + p, il, b[j])) {
                            char q = b[j++];
                            while (j < bl && b[j] != q) { if (b[j] == '\\' && j + 1 < bl) j += 2; else j++; }
                            if (j < bl) j++;
                            p = j; continue;
                        }
                        if ((il == pr.len && ih == pr.hash && dev_streq(d_text + pr.off, pr.len, b + p, il)) ||
                            pp_is_special_builtin(b + p, il) ||
                            bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ih)) {
                            ok_rest = false; break;
                        }
                        p = j; continue;
                    }
                    p++;
                }
                if (ok_rest) {
                    uint32_t pre_len  = r_is_p ? le : ls;
                    uint32_t post_off = r_is_p ? re : rs;
                    uint32_t tok_off  = r_is_p ? ls : re;
                    uint32_t is_pfx   = r_is_p ? 1u : 0u;
                    m.extra_flags |= VMDX_SIMPLE_PASTE;
                    m.nr_seg_off = pre_len | (post_off << 8) | (tok_off << 16) | (is_pfx << 24);
                }
            }
        }
    }

    // Detect 1-param `P ## SFX` (UINT64_C) AND `PFX ## P` (__GLIBC_USE) + kconfig/glibc #if fast-eval tags!
    if (has_hash && m.num_params == 1 && !m.is_variadic && bl < 200u) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        uint32_t ns = p;
        while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
        uint32_t nl = p - ns;
        const VfsMacroParam& pr = d_params[m.param_start];
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p + 1 < bl && b[p] == '#' && b[p + 1] == '#') {
            p += 2;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            uint32_t ss = p;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) p++;
            uint32_t sl = p - ss;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (p == bl) {
                if (nl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ns, nl) && sl > 0 && sl < 64u && ss < 255u) {
                    m.flags |= VMD_PASTE_SUFFIX;
                    m.paste_sfx_off = (uint8_t)ss;
                    m.paste_sfx_len = (uint8_t)sl;
                } else if (sl == pr.len && dev_streq(d_text + pr.off, pr.len, b + ss, sl) && nl > 0 && nl < 64u && ns < 255u) {
                    m.if_kind = IFK_PREFIX_PASTE;
                    m.paste_sfx_off = (uint8_t)ns;
                    m.paste_sfx_len = (uint8_t)nl;
                }
            }
        }
    }
    // Tag exact Linux kconfig.h & glibc features.h #if macros (100% body-verified!)
    if (m.if_kind == IFK_NONE && m.num_params == 1 && !m.is_variadic) {
        const char* nm = d_text + m.name_off;
        if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_ENABLED") &&
            bl == 43 && dev_streq_cstr(b, 43, "__or(IS_BUILTIN(option), IS_MODULE(option))")) {
            m.if_kind = IFK_IS_ENABLED;
        } else if (m.name_len == 10 && dev_streq_cstr(nm, 10, "IS_BUILTIN") &&
                   bl == 20 && dev_streq_cstr(b, 20, "__is_defined(option)")) {
            m.if_kind = IFK_IS_BUILTIN;
        } else if (m.name_len == 9 && dev_streq_cstr(nm, 9, "IS_MODULE") &&
                   bl == 29 && dev_streq_cstr(b, 29, "__is_defined(option##_MODULE)")) {
            m.if_kind = IFK_IS_MODULE;
        } else if (m.name_len == 12 && dev_streq_cstr(nm, 12, "IS_REACHABLE") &&
                   bl >= 60 && dev_streq_cstr(b, 24, "__or(IS_BUILTIN(option),") &&
                   dev_streq_cstr(b + bl - 22, 22, "__is_defined(MODULE)))")) {
            m.if_kind = IFK_IS_REACHABLE;
        }
    } else if (m.if_kind == IFK_NONE && m.num_params == 2 && !m.is_variadic &&
               m.name_len == 13 && dev_streq_cstr(d_text + m.name_off, 13, "__GNUC_PREREQ")) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (be - bs == 60 && dev_streq_cstr(b + bs, 60, "((__GNUC__ << 16) + __GNUC_MINOR__ >= ((maj) << 16) + (min))")) {
            m.if_kind = IFK_GNUC_PREREQ;
        }
    } else if (m.if_kind == IFK_NONE && m.num_params == 2 && !m.is_variadic &&
               m.name_len == 14 && dev_streq_cstr(d_text + m.name_off, 14, "__GLIBC_PREREQ")) {
        uint32_t bs = 0, be = bl;
        while (bs < be && is_space_ch((unsigned char)b[bs])) bs++;
        while (be > bs && is_space_ch((unsigned char)b[be - 1])) be--;
        if (be - bs == 62 && dev_streq_cstr(b + bs, 62, "((__GLIBC__ << 16) + __GLIBC_MINOR__ >= ((maj) << 16) + (min))")) {
            m.if_kind = IFK_GLIBC_PREREQ;
        }
    }

    // Detect VMD_CALL_WRAPPER: function-like macro whose entire body is strictly `CALLEE(...)`
    // (collapses BUILD_BUG_ON -> BUILD_BUG_ON_MSG -> compiletime_assert -> _compiletime_assert -> __compiletime_assert!)
    if (m.num_params >= 0 && bl < 512u && !(m.flags & (VMD_FUNC_CONST | VMD_PASTE_SUFFIX)) && m.if_kind != IFK_PREFIX_PASTE) {
        uint32_t p = 0;
        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
        if (p < bl && p < 255u && is_ident_start_ch((unsigned char)b[p])) {
            uint32_t cs = p;
            uint64_t ch = 14695981039346656037ULL;
            while (p < bl && is_ident_cont_ch((unsigned char)b[p])) {
                ch ^= (unsigned char)b[p++]; ch *= 1099511628211ULL;
            }
            uint32_t cl = p - cs;
            while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
            if (cl > 0 && cl < 64u && p < bl && b[p] == '(' &&
                ch != m.name_hash && bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, ch)) {
                bool is_p = (m.is_variadic && !m.has_named_va && cl == 11 && dev_streq_cstr(b + cs, 11, "__VA_ARGS__"));
                for (int k = 0; !is_p && k < tot_p; k++) {
                    const VfsMacroParam& pr = d_params[m.param_start + k];
                    if (pr.hash == ch && pr.len == cl && dev_streq(d_text + pr.off, pr.len, b + cs, cl)) is_p = true;
                }
                if (!is_p) {
                    int pd = 1;
                    p++;
                    uint32_t a0_start = p;
                    while (p < bl && pd > 0) {
                        char ac = b[p];
                        if (ac == '"' || ac == '\'') {
                            char q = ac; p++;
                            while (p < bl && b[p] != q) { if (b[p] == '\\' && p + 1 < bl) p += 2; else p++; }
                            if (p < bl) p++; continue;
                        }
                        if (ac == '(') pd++;
                        else if (ac == ')') pd--;
                        p++;
                    }
                    if (pd == 0) {
                        uint32_t a_end = p - 1u;
                        while (p < bl && (b[p] == ' ' || b[p] == '\t')) p++;
                        if (p == bl) {
                            m.flags |= VMD_CALL_WRAPPER;
                            m.paste_sfx_off = (uint8_t)cs;
                            m.paste_sfx_len = (uint8_t)cl;
                            // For 1-param wrappers (e.g. AV_LE2NE64C(x) -> AV_LE2NEC(64, x)), check if arg K is literally p0!
                            if (m.num_params == 1 && !m.is_variadic && !has_hash) {
                                const VfsMacroParam& p0 = d_params[m.param_start];
                                uint32_t ap = a0_start;
                                int aidx = 0, apd = 0;
                                uint32_t cur_s = ap;
                                while (ap <= a_end) {
                                    bool at_end = (ap == a_end);
                                    char ac = at_end ? ',' : b[ap];
                                    if (!at_end && ac == '(') { apd++; ap++; continue; }
                                    if (!at_end && ac == ')') { apd--; ap++; continue; }
                                    if (ac == ',' && apd == 0) {
                                        uint32_t ts = cur_s, te = ap;
                                        while (ts < te && is_space_ch((unsigned char)b[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)b[te - 1])) te--;
                                        if (te - ts == p0.len && dev_streq(d_text + p0.off, p0.len, b + ts, p0.len)) {
                                            if (aidx < 8) m._pad_vmd = (uint8_t)(aidx + 1);
                                            break;
                                        }
                                        aidx++;
                                        cur_s = ap + 1u;
                                    }
                                    ap++;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

__global__ void k_vfs_classify_macros(
    VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const VfsMacroParam* __restrict__ d_params,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_global_macro_bloom,
    uint32_t* __restrict__ d_heavy_bloom,
    VfsNrSeg* __restrict__ d_nr_segs = nullptr,
    uint32_t* __restrict__ d_num_nr_segs = nullptr,
    uint32_t max_nr_segs = 0u,
    uint32_t* __restrict__ d_sheavy_bloom = nullptr)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    vfs_classify_one_macro(d_defs, id, d_params, d_text, d_global_macro_bloom,
                           d_heavy_bloom, d_nr_segs, d_num_nr_segs, max_nr_segs, d_sheavy_bloom);
}

// Propagate heavy-macro Bloom 1 hop (catches wrappers like raw_cpu_inc -> raw_cpu_add -> percpu_add_op!)
__global__ void k_vfs_propagate_heavy_macros(
    const VfsMacroDef* __restrict__ d_defs, uint32_t num_defs,
    const char* __restrict__ d_text,
    const uint32_t* __restrict__ d_hbloom_in,
    uint32_t* __restrict__ d_hbloom_out)
{
    uint32_t id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= num_defs) return;
    const VfsMacroDef& m = d_defs[id];
    if (m.body_len == 0 || (m.flags & (VMD_EMPTY | VMD_SIMPLE_LIT | VMD_FUNC_NO_RESCAN))) return;
    if (m.num_params < 0 && m.body_len < 48u) return;
    if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, m.name_hash)) return;
    const char* b = d_text + m.body_off;
    uint32_t bl = m.body_len;
    uint32_t i = 0;
    while (i < bl) {
        unsigned char c = (unsigned char)b[i];
        if (c == '"' || c == '\'') {
            char q = (char)c; i++;
            while (i < bl && b[i] != q) { if (b[i] == '\\' && i + 1 < bl) i += 2; else i++; }
            if (i < bl) i++; continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < bl && is_ident_cont_ch((unsigned char)b[j])) {
                h ^= (unsigned char)b[j++]; h *= 1099511628211ULL;
            }
            if (j < bl && pp_is_lit_prefix_for_quote(b + i, j - i, b[j])) {
                char q = b[j++];
                while (j < bl && b[j] != q) { if (b[j] == '\\' && j + 1 < bl) j += 2; else j++; }
                if (j < bl) j++;
                i = j; continue;
            }
            if (bloom_test_ldg(d_hbloom_in, PP_HBLOOM_MASK, h)) {
                bloom_set_atomic(d_hbloom_out, PP_HBLOOM_MASK, m.name_hash);
                return;
            }
            i = j; continue;
        }
        i++;
    }
}

// Classify ONE directive gap (shared by full Pass 0 and incremental fid=0 Pass 0!)
__device__ __forceinline__ void vfs_classify_one_gap(
    const GpuVfs& vfs,
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t did,
    int32_t fid,
    uint32_t ds,
    const uint32_t* __restrict__ d_global_macro_bloom,
    const uint32_t* __restrict__ d_heavy_bloom)
{
    const char* data = vfs.d_data;
    uint32_t gs = (did == ds) ? vfs.d_files[fid].data_off : d_dirs[did - 1].global_end;
    uint32_t ge = d_dirs[did].global_start;
    uint8_t gf = 0;
    uint32_t glen = (ge > gs) ? (ge - gs) : 0u;
    if (glen == 0) {
        gf = GAP_WS_ONLY | GAP_RAW_COPY_SAFE;
    } else if (glen <= 4096u) {
        bool ws_only = true;
        bool raw_safe = true;
        bool has_heavy = false;
        int  pbal = 0;
        uint32_t p = gs;
        while (p < ge) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                raw_safe = false; p += 2;
                while (p < ge && data[p] != '\n') p++;
                continue;
            }
            if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                raw_safe = false; p += 2;
                while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < ge) p += 2;
                continue;
            }
            ws_only = false;
            if (c == '(') { pbal++; p++; continue; }
            if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
            uint32_t spl = pp_line_splice_len(data, p, ge);
            if (spl) { raw_safe = false; p += spl; continue; }
            if (c == '"' || c == '\'') {
                char q = (char)c; p++;
                while (p < ge && data[p] != q) {
                    uint32_t qspl = pp_line_splice_len(data, p, ge);
                    if (qspl) { raw_safe = false; p += qspl; continue; }
                    if (data[p] == '\\' && p + 1 < ge) {
                        p += 2;
                    } else p++;
                }
                if (p < ge) p++;
                continue;
            }
            if ((raw_safe || !has_heavy) && is_ident_start_ch(c)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= c; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < ge && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (j < ge && pp_is_lit_prefix_for_quote(data + p, j - p, data[j])) {
                    char q = data[j++];
                    while (j < ge && data[j] != q) {
                        uint32_t qspl = pp_line_splice_len(data, j, ge);
                        if (qspl) { raw_safe = false; j += qspl; continue; }
                        if (data[j] == '\\' && j + 1 < ge) j += 2;
                        else j++;
                    }
                    if (j < ge) j++;
                    p = j; continue;
                }
                if (raw_safe && (pp_is_special_builtin(data + p, j - p) ||
                                 bloom_test_ldg(d_global_macro_bloom, PP_GBLOOM_MASK, h))) {
                    raw_safe = false;
                }
                if (!has_heavy && d_heavy_bloom && bloom_test_ldg(d_heavy_bloom, PP_HBLOOM_MASK, h)) {
                    has_heavy = true;
                }
                p = j; continue;
            }
            p++;
        }
        if (ws_only) gf |= GAP_WS_ONLY;
        if (raw_safe) gf |= GAP_RAW_COPY_SAFE;
        if (pbal > 0) {
            gf |= GAP_UNBAL_OPEN_PAREN;
            uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
            gf |= (uint8_t)(cl << 4);
        }
        if (has_heavy) gf |= GAP_HAS_HEAVY;
    } else if (glen <= 8192u) {
        uint8_t dk = d_dirs[did].kind;
        bool is_cond = pp_is_cond_dir(dk);
        if (is_cond) {
            int pbal = 0;
            uint32_t p = gs;
            while (p < ge) {
                unsigned char c = (unsigned char)data[p];
                if (c == '(') { pbal++; p++; continue; }
                if (c == ')') { if (pbal > 0) pbal--; p++; continue; }
                if (c == '/' && p + 1 < ge && data[p+1] == '/') {
                    p += 2; while (p < ge && data[p] != '\n') p++; continue;
                }
                if (c == '/' && p + 1 < ge && data[p+1] == '*') {
                    p += 2; while (p + 1 < ge && !(data[p] == '*' && data[p+1] == '/')) p++;
                    if (p + 1 < ge) p += 2; continue;
                }
                if (c == '"' || (c == '\'' && !pp_is_digit_sep_quote(data, p, gs))) {
                    char q = (char)c; p++;
                    while (p < ge && data[p] != q) { if (data[p] == '\\' && p + 1 < ge) p += 2; else p++; }
                    if (p < ge) p++; continue;
                }
                p++;
            }
            if (pbal > 0) {
                gf |= GAP_UNBAL_OPEN_PAREN;
                uint8_t cl = (pbal < 15) ? (uint8_t)pbal : (uint8_t)15u;
                gf |= (uint8_t)(cl << 4);
            }
        }
    }
    d_dirs[did].gap_flags = gf;
}

__global__ void k_vfs_classify_gaps(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_global_macro_bloom,
    const uint32_t* __restrict__ d_heavy_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    vfs_classify_one_gap(vfs, d_dirs, did, fid, d_fdir_s[fid], d_global_macro_bloom, d_heavy_bloom);
}

// Per-file warp-cooperative kernel: 32-lane parallel kind prefetch + O(1) #if/#elif/#else/#endif linking + pure guard detection!
__global__ void k_vfs_link_if_and_guards(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_global_undef_bloom,
    uint8_t* __restrict__ d_file_pure_guard)
{
    uint32_t tid  = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t fid  = tid >> 5;
    uint32_t lane = tid & 31u;
    if (fid >= vfs.num_files) return;

    uint32_t ds = d_fdir_s[fid];
    uint32_t de = d_fdir_e[fid];

    // 1. Link #if/#ifdef/#ifndef -> matching #elif/#else/#endif (32 lanes prefetch .kind in parallel!)
    uint32_t stk_open[PP_MAX_IF_DEPTH];
    uint32_t stk_prev[PP_MAX_IF_DEPTH];
    uint8_t  stk_saw_else[PP_MAX_IF_DEPTH];
    int sp = 0;

    for (uint32_t base = ds; base < de; base += 32u) {
        uint32_t idx = base + lane;
        uint8_t k_lane = (idx < de) ? __ldg(&d_dirs[idx].kind) : 0u;
        bool is_c = (idx < de) && pp_is_cond_dir(k_lane);
        uint32_t cmask = __ballot_sync(0xFFFFFFFFu, is_c);
        while (cmask) {
            uint32_t off = (uint32_t)(__ffs(cmask) - 1);
            cmask &= cmask - 1u;
            uint8_t k = (uint8_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)k_lane, (int)off);
            if (lane == 0u) {
                uint32_t i = base + off;
                d_dirs[i].alt_dir_idx   = de;
                d_dirs[i].endif_dir_idx = de;
                if (k == DIR_IF || k == DIR_IF_0 || k == DIR_IF_1 || k == DIR_IFDEF || k == DIR_IFNDEF) {
                    if (sp < (int)PP_MAX_IF_DEPTH) {
                        stk_open[sp] = i;
                        stk_prev[sp] = i;
                        stk_saw_else[sp] = 0;
                        sp++;
                    }
                } else if (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELIFDEF || k == DIR_ELIFNDEF || k == DIR_ELSE) {
                    if (sp > 0) {
                        if (stk_saw_else[sp - 1]) {
                            d_dirs[i]._pad[1] |= (k == DIR_ELSE) ? DIR_ERR_ELSE_AFTER_ELSE : DIR_ERR_ELIF_AFTER_ELSE;
                            d_dirs[stk_open[sp - 1]]._pad[1] |= DIR_ERR_HAS_BAD_ELSE;
                        } else if (k == DIR_ELSE) {
                            stk_saw_else[sp - 1] = 1;
                        }
                        uint32_t prev = stk_prev[sp - 1];
                        d_dirs[prev].alt_dir_idx = i;
                        stk_prev[sp - 1] = i;
                    }
                } else if (k == DIR_ENDIF) {
                    if (sp > 0) {
                        sp--;
                        uint32_t prev = stk_prev[sp];
                        d_dirs[prev].alt_dir_idx = i;
                        uint32_t cur = stk_open[sp];
                        int guard = 0;
                        while (cur < i && guard++ < 256) {
                            d_dirs[cur].endif_dir_idx = i;
                            uint32_t nx = d_dirs[cur].alt_dir_idx;
                            if (nx <= cur || nx >= i) break;
                            cur = nx;
                        }
                    }
                }
            }
        }
    }

    if (lane != 0u) return;

    const VfsFileEntry& f = vfs.d_files[fid];
    const char* data = vfs.d_data;

    // 2. Detect pure whole-file include guards (promotable to 1-bit SMEM bitset in Pass 1 + d_dir_cache!)
    uint8_t pure = 0;
    if (de > ds && d_dirs[ds].kind == DIR_PRAGMA_ONCE && (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        pure = 1;
    } else if (de > ds + 1 && d_dirs[ds].kind == DIR_IFNDEF && d_dirs[ds].endif_dir_idx == de - 1 &&
        (d_dirs[ds].gap_flags & GAP_WS_ONLY)) {
        bool trail_ws = true;
        uint32_t p = d_dirs[de - 1].global_end;
        uint32_t fend = f.data_off + f.data_len;
        while (p < fend) {
            unsigned char c = (unsigned char)data[p];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '/') { while (p < fend && data[p] != '\n') p++; continue; }
            if (c == '/' && p + 1 < fend && data[p+1] == '*') {
                p += 2; while (p + 1 < fend && !(data[p] == '*' && data[p+1] == '/')) p++;
                if (p + 1 < fend) p += 2; continue;
            }
            trail_ws = false; break;
        }
        if (trail_ws && d_dirs[ds].arg_hash != 0 &&
            !bloom_test(d_global_undef_bloom, PP_UBLOOM_MASK, d_dirs[ds].arg_hash)) {
            pure = 1;
        }
    }
    d_file_pure_guard[fid] = pure;
}


__global__ void k_vfs_mark_mutable_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const PpTuState* __restrict__ d_tmpl_state,
    uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_reinc_tmpl)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    bool in_tmpl = (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) != 0;
    if (in_tmpl) return;

    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if ((d.kind == DIR_UNDEF || d.kind == DIR_PRAGMA_POP_MACRO) && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    } else if ((d.kind == DIR_INCLUDE || d.kind == DIR_INCLUDE_NEXT) && d.resolved_fid >= 0) {
        uint32_t tf = (uint32_t)d.resolved_fid;
        if ((d_tmpl_fids[tf >> 5] & (1u << (tf & 31))) &&
            !(d_tmpl_state[0].pragma_once[tf >> 5] & (1u << (tf & 31)))) {
            atomicOr(d_reinc_tmpl + (tf >> 5), 1u << (tf & 31));
        }
    }
}

__global__ void k_vfs_mark_reinc_tmpl_macros(
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const VfsMacroDef* __restrict__ d_defs,
    const uint32_t* __restrict__ d_reinc_tmpl,
    uint32_t* __restrict__ d_mut_bloom)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (!(d_reinc_tmpl[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31)))) return;
    const VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d_defs[d.macro_def_id].name_hash);
    } else if ((d.kind == DIR_UNDEF || d.kind == DIR_PRAGMA_POP_MACRO) && d.arg_len > 0) {
        bloom_set_atomic(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash);
    }
}

// Pass 0.5b: Parallel fold of DIR_IFDEF / DIR_IFNDEF whose symbol is immutable across all non-template files!
__global__ void k_vfs_fold_tmpl_ifdefs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_tmpl_fids,
    const uint32_t* __restrict__ d_mut_bloom,
    uint32_t* __restrict__ d_if_list,
    uint32_t* __restrict__ d_num_ifs,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t did = blockIdx.x * blockDim.x + threadIdx.x;
    if (did >= total_dirs) return;
    int32_t fid = d_owner_fid[did];
    if (fid < 0) return;
    if (d_tmpl_fids[(uint32_t)fid >> 5] & (1u << ((uint32_t)fid & 31))) return;

    VfsDirEntry& d = d_dirs[did];
    if (d.kind == DIR_IFDEF || d.kind == DIR_IFNDEF) {
        if (d.arg_len > 0 && !bloom_test_ldg(d_mut_bloom, PP_GBLOOM_MASK, d.arg_hash)) {
            const PpTuState& ts = d_tmpl_state[0];
            bool is_def = (bloom_test(ts.bloom, PP_BLOOM_MASK, d.arg_hash) &&
                           pp_find_macro_epoch(ts, sh, vfs.d_data + d.arg_off, d.arg_len, d.arg_hash, ts.epoch) >= 0) ||
                          (pp_has_pred_kind(vfs.d_data + d.arg_off, d.arg_len) != 0u);
            bool cond = (d.kind == DIR_IFDEF) ? is_def : !is_def;
            d.kind = cond ? DIR_IF_1 : DIR_IF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    } else if (d.kind == DIR_IF || d.kind == DIR_ELIF) {
        uint32_t pos = atomicAdd(d_num_ifs, 1u);
        d_if_list[pos] = did;
    }
}


// Pass 0.5d: Parallel #if/#elif -> 16-byte Bytecode Compiler (runs ONCE across 82 SMs in <0.2ms!)
struct IfBcCompiler {
    const char* data;
    uint32_t    p;
    uint32_t    end;
    IfBcInst*   out;
    uint32_t    cnt;
    uint32_t    cap;
    bool        ok;

    __device__ void skip_ws() {
        while (p < end) {
            char c = data[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { p++; continue; }
            if (c == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
            if (c == '/' && p + 1 < end && data[p + 1] == '/') { p = end; break; }
            if (c == '/' && p + 1 < end && data[p + 1] == '*') {
                p += 2;
                while (p + 1 < end && !(data[p] == '*' && data[p + 1] == '/')) p++;
                if (p + 1 < end) p += 2;
                else { ok = false; break; }
                continue;
            }
            break;
        }
    }

    __device__ uint32_t emit(uint8_t op, uint8_t flags = 0, uint64_t val = 0, uint32_t aux = 0, uint16_t len = 0) {
        if (cnt >= cap) { ok = false; return 0; }
        uint32_t idx = cnt++;
        out[idx] = {val, aux, len, op, flags};
        return idx;
    }

    __device__ bool match_op(const char* op, uint32_t olen) {
        skip_ws();
        if (p + olen > end) return false;
        for (uint32_t i = 0; i < olen; i++) if (data[p + i] != op[i]) return false;
        if (olen == 1u) {
            char c = op[0], nx = (p + 1 < end) ? data[p + 1] : 0;
            if ((c == '<' || c == '>') && (nx == c || nx == '=')) return false;
            if ((c == '&' || c == '|') && nx == c) return false;
            if ((c == '=' || c == '!') && nx == '=') return false;
        }
        p += olen;
        return true;
    }

    __device__ void parse_expr(int depth) {
        if (!ok || depth > 12) { ok = false; return; }
        parse_ternary(depth);
    }

    __device__ void parse_primary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        unsigned char c = (unsigned char)data[p];
        if (c == '(') {
            p++;
            parse_expr(depth + 1);
            skip_ws();
            if (p >= end || data[p] != ')') { ok = false; return; }
            p++;
            return;
        }
        {
            PpIfVal cv_lit{0, false};
            if (pp_parse_char_lit(data, p, end, cv_lit)) {
                emit(IBC_PUSH_INT, cv_lit.is_u ? 1u : 0u, (uint64_t)cv_lit.val);
                return;
            }
        }
        if (is_digit_ch(c)) {
            uint64_t v = 0; bool is_u = false;
            if (c == '0' && p + 1 < end && (data[p + 1] == 'x' || data[p + 1] == 'X')) {
                p += 2;
                while (p < end) {
                    if (data[p] == '\'' && p + 1 < end && is_xdigit_ch((unsigned char)data[p + 1])) { p++; continue; }
                    if (!is_xdigit_ch((unsigned char)data[p])) break;
                    char ch = data[p++];
                    uint64_t d = (ch >= '0' && ch <= '9') ? (ch - '0') : (ch >= 'a' && ch <= 'f') ? (ch - 'a' + 10) : (ch - 'A' + 10);
                    v = (v << 4) | d;
                }
            } else if (c == '0' && p + 1 < end && (data[p + 1] == 'b' || data[p + 1] == 'B')) {
                p += 2;
                while (p < end) {
                    if (data[p] == '\'' && p + 1 < end && (data[p + 1] == '0' || data[p + 1] == '1')) { p++; continue; }
                    if (data[p] != '0' && data[p] != '1') break;
                    v = (v << 1) | (data[p++] - '0');
                }
            } else if (c == '0') {
                p++;
                while (p < end) {
                    if (data[p] == '\'' && p + 1 < end && data[p + 1] >= '0' && data[p + 1] <= '7') { p++; continue; }
                    if (data[p] < '0' || data[p] > '7') break;
                    v = (v << 3) | (data[p++] - '0');
                }
            } else {
                while (p < end) {
                    if (data[p] == '\'' && p + 1 < end && is_digit_ch((unsigned char)data[p + 1])) { p++; continue; }
                    if (!is_digit_ch((unsigned char)data[p])) break;
                    v = v * 10ULL + (data[p++] - '0');
                }
            }
            while (p < end) {
                if (data[p] == 'u' || data[p] == 'U') { is_u = true; p++; }
                else if (data[p] == 'l' || data[p] == 'L') { p++; }
                else if (p + 1 < end && ((data[p] == 'w' && data[p + 1] == 'b') || (data[p] == 'W' && data[p + 1] == 'B'))) { p += 2; }
                else break;
            }
            if (p < end && (is_ident_cont_ch((unsigned char)data[p]) || data[p] == '\'')) { ok = false; return; }
            if (!is_u && v > 0x7fffffffffffffffULL) is_u = true;
            emit(IBC_PUSH_INT, is_u ? 1u : 0u, v);
            return;
        }
        if (is_ident_start_ch(c)) {
            uint32_t ns = p;
            uint64_t h = 14695981039346656037ULL;
            while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                h ^= (unsigned char)data[p++]; h *= 1099511628211ULL;
            }
            if (p < end && data[p] == '\\') { ok = false; return; } // line-spliced ident
            uint32_t nl = p - ns;
            if (nl > 65535u) { ok = false; return; }
            if (nl == 7u && c == 'd' && dev_streq_cstr(data + ns, 7u, "defined")) {
                skip_ws();
                bool par = false;
                if (p < end && data[p] == '(') { par = true; p++; skip_ws(); }
                if (p >= end || !is_ident_start_ch((unsigned char)data[p])) { ok = false; return; }
                uint32_t ms = p;
                uint64_t mh = 14695981039346656037ULL;
                while (p < end && is_ident_cont_ch((unsigned char)data[p])) {
                    mh ^= (unsigned char)data[p++]; mh *= 1099511628211ULL;
                }
                if (p < end && data[p] == '\\') { ok = false; return; }
                uint32_t ml = p - ms;
                if (par) { skip_ws(); if (p >= end || data[p] != ')') { ok = false; return; } p++; }
                if (ml == 0 || ml > 65535u) { ok = false; return; }
                emit(IBC_PUSH_DEFINED, 0u, mh, ms, (uint16_t)ml);
                return;
            }
            if (c == '_' && nl >= 8u && data[ns + 1] == '_' &&
                ((nl == 8u && (dev_streq_cstr(data + ns, 8u, "__LINE__") || dev_streq_cstr(data + ns, 8u, "__FILE__"))) ||
                 (nl == 11u && dev_streq_cstr(data + ns, 11u, "__COUNTER__")) ||
                 (nl == 13u && dev_streq_cstr(data + ns, 13u, "__has_include")) ||
                 (nl == 18u && dev_streq_cstr(data + ns, 18u, "__has_include_next")))) {
                ok = false; return;
            }
            uint8_t hpk = (c == '_') ? pp_has_pred_kind(data + ns, nl) : 0u;
            skip_ws();
            if (hpk != 0u && !(p < end && data[p] == '(')) {
                ok = false; return;
            }
            if (p < end && data[p] == '(') {
                uint32_t arg_s = ++p;
                int pd = 1;
                while (p < end && pd > 0) {
                    char ch = data[p];
                    if (ch == '\\' && p + 1 < end && data[p + 1] == '\n') { p += 2; continue; }
                    if (ch == '"' || ch == '\'' || ch == '\\' || ch == '/') { ok = false; return; }
                    if (ch == '(') pd++;
                    else if (ch == ')') pd--;
                    p++;
                }
                if (pd != 0) { ok = false; return; }
                uint32_t arg_e = p - 1u;

                // 0) __has_builtin(ID), __has_attribute(ID), __has_c_attribute(ID)
                if (hpk != 0u) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t ah = 14695981039346656037ULL;
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            ah ^= ch; ah *= 1099511628211ULL;
                        }
                        if (all_id) {
                            int64_t pres = pp_eval_has_pred(hpk, data + as, al);
                            if (pres == 0 || pres == 1) {
                                emit(IBC_CALL_HAS_PRED, (uint8_t)pres, ah, as, (uint16_t)al);
                                return;
                            }
                        }
                    }
                    ok = false; return;
                }

                // 1) __GNUC_PREREQ(maj, min) and __GLIBC_PREREQ(maj, min)
                if ((nl == 13u && dev_streq_cstr(data + ns, 13u, "__GNUC_PREREQ")) ||
                    (nl == 14u && dev_streq_cstr(data + ns, 14u, "__GLIBC_PREREQ"))) {
                    uint8_t is_glibc = (nl == 14u) ? 1u : 0u;
                    uint32_t comma = arg_e;
                    for (uint32_t q = arg_s; q < arg_e; q++) if (data[q] == ',') { comma = q; break; }
                    if (comma < arg_e) {
                        PpIfVal majv, minv;
                        if (pp_parse_simple_int_lit(data + arg_s, comma - arg_s, majv) &&
                            pp_parse_simple_int_lit(data + comma + 1u, arg_e - (comma + 1u), minv)) {
                            uint64_t ver = (uint64_t)((majv.val << 16) + minv.val);
                            emit(IBC_CALL_GNUC_PRQ, is_glibc, ver);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 2) Linux kconfig IS_ENABLED / IS_BUILTIN / IS_MODULE / IS_REACHABLE(OPT)
                uint8_t kcfg = 0;
                if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_ENABLED")) kcfg = IFK_IS_ENABLED;
                else if (nl == 10u && dev_streq_cstr(data + ns, 10u, "IS_BUILTIN")) kcfg = IFK_IS_BUILTIN;
                else if (nl == 9u && dev_streq_cstr(data + ns, 9u, "IS_MODULE")) kcfg = IFK_IS_MODULE;
                else if (nl == 12u && dev_streq_cstr(data + ns, 12u, "IS_REACHABLE")) kcfg = IFK_IS_REACHABLE;
                if (kcfg) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t oh = 14695981039346656037ULL;
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            oh ^= ch; oh *= 1099511628211ULL;
                        }
                        if (all_id) {
                            uint64_t mh = oh;
                            const char sfx[7] = {'_','M','O','D','U','L','E'};
                            for (int q = 0; q < 7; q++) { mh ^= (unsigned char)sfx[q]; mh *= 1099511628211ULL; }
                            emit(IBC_CALL_KCFG, kcfg, oh, as, (uint16_t)al);
                            emit(IBC_ARG_HASH2, 0u, mh);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 3) glibc __GLIBC_USE(F)
                if (nl == 11u && dev_streq_cstr(data + ns, 11u, "__GLIBC_USE")) {
                    uint32_t as = arg_s, ae = arg_e;
                    while (as < ae && is_space_ch((unsigned char)data[as])) as++;
                    while (ae > as && is_space_ch((unsigned char)data[ae - 1])) ae--;
                    uint32_t al = ae - as;
                    if (al > 0 && al <= 112u && is_ident_start_ch((unsigned char)data[as])) {
                        bool all_id = true;
                        uint64_t ph = 14695981039346656037ULL;
                        const char pfx[12] = {'_','_','G','L','I','B','C','_','U','S','E','_'};
                        for (int q = 0; q < 12; q++) { ph ^= (unsigned char)pfx[q]; ph *= 1099511628211ULL; }
                        for (uint32_t q = as; q < ae; q++) {
                            unsigned char ch = (unsigned char)data[q];
                            if (!is_ident_cont_ch(ch)) { all_id = false; break; }
                            ph ^= ch; ph *= 1099511628211ULL;
                        }
                        if (all_id) {
                            emit(IBC_CALL_PFX_PASTE, 0u, ph, as, (uint16_t)al);
                            return;
                        }
                    }
                    ok = false; return;
                }
                // 4) Other function-like call (e.g. __glibc_has_attribute(...), __glibc_clang_prereq(...), __has_builtin(...)):
                // emits IBC_CALL_UNDEF_CHK -> resolves in O(1) if undefined or VMDX_FUNC_CONST_INT, else clean fallback!
                emit(IBC_CALL_UNDEF_CHK, 0u, h, ns, (uint16_t)nl);
                return;
            }
            emit(IBC_PUSH_IDENT, 0u, h, ns, (uint16_t)nl);
            return;
        }
        ok = false;
    }

    __device__ void parse_unary(int depth) {
        skip_ws();
        if (!ok || p >= end) { ok = false; return; }
        char c = data[p];
        if (c == '+') { p++; parse_unary(depth + 1); return; }
        if (c == '-') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 1u); return; }
        if (c == '~') { p++; parse_unary(depth + 1); emit(IBC_UNARY, 2u); return; }
        if (c == '!' && (p + 1 >= end || data[p + 1] != '=')) {
            p++;
            uint32_t before = cnt;
            parse_unary(depth + 1);
            // Fuse `!defined(X)` into single IBC_PUSH_DEFINED(flags^1)!
            if (ok && cnt == before + 1u && out[before].op == IBC_PUSH_DEFINED) {
                out[before].flags ^= 1u;
            } else {
                emit(IBC_UNARY, 3u);
            }
            return;
        }
        parse_primary(depth);
    }
    __device__ void parse_mul(int d) {
        parse_unary(d);
        while (ok) {
            if (match_op("*", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MUL); }
            else if (match_op("/", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_DIV); }
            else if (match_op("%", 1)) { parse_unary(d); emit(IBC_BINOP, IOP_MOD); }
            else break;
        }
    }
    __device__ void parse_add(int d) {
        parse_mul(d);
        while (ok) {
            if (match_op("+", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_ADD); }
            else if (match_op("-", 1)) { parse_mul(d); emit(IBC_BINOP, IOP_SUB); }
            else break;
        }
    }
    __device__ void parse_shift(int d) {
        parse_add(d);
        while (ok) {
            if (match_op("<<", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHL); }
            else if (match_op(">>", 2)) { parse_add(d); emit(IBC_BINOP, IOP_SHR); }
            else break;
        }
    }
    __device__ void parse_rel(int d) {
        parse_shift(d);
        while (ok) {
            if (match_op("<=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_LE); }
            else if (match_op(">=", 2)) { parse_shift(d); emit(IBC_BINOP, IOP_GE); }
            else if (match_op("<", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_LT); }
            else if (match_op(">", 1)) { parse_shift(d); emit(IBC_BINOP, IOP_GT); }
            else break;
        }
    }
    __device__ void parse_eq(int d) {
        parse_rel(d);
        while (ok) {
            if (match_op("==", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_EQ); }
            else if (match_op("!=", 2)) { parse_rel(d); emit(IBC_BINOP, IOP_NE); }
            else break;
        }
    }
    __device__ void parse_bitand(int d) { parse_eq(d); while (ok && match_op("&", 1)) { parse_eq(d); emit(IBC_BINOP, IOP_BAND); } }
    __device__ void parse_bitxor(int d) { parse_bitand(d); while (ok && match_op("^", 1)) { parse_bitand(d); emit(IBC_BINOP, IOP_BXOR); } }
    __device__ void parse_bitor(int d)  { parse_bitxor(d); while (ok && match_op("|", 1)) { parse_bitxor(d); emit(IBC_BINOP, IOP_BOR); } }
    __device__ void parse_land(int d) {
        parse_bitor(d);
        while (ok && match_op("&&", 2)) {
            uint32_t jz = emit(IBC_JZ_KEEP);
            parse_bitor(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jz].aux = cnt;
        }
    }
    __device__ void parse_lor(int d) {
        parse_land(d);
        while (ok && match_op("||", 2)) {
            uint32_t jnz = emit(IBC_JNZ_KEEP);
            parse_land(d);
            emit(IBC_TO_BOOL);
            if (ok) out[jnz].aux = cnt;
        }
    }
    __device__ void parse_ternary(int d) {
        parse_lor(d);
        if (ok && match_op("?", 1)) {
            uint32_t jz = emit(IBC_TERN_JZ);
            parse_expr(d + 1);
            if (!ok || !match_op(":", 1)) { ok = false; return; }
            uint32_t jmp = emit(IBC_JMP);
            if (ok) out[jz].aux = cnt;
            parse_ternary(d + 1);
            if (ok) out[jmp].aux = cnt;
        }
    }
};

__device__ __forceinline__ void vfs_compile_one_if(
    const GpuVfs& vfs,
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t did,
    IfBcInst* __restrict__ d_if_bc,
    uint32_t* __restrict__ d_bc_bump,
    uint32_t max_if_bc)
{
    VfsDirEntry& d = d_dirs[did];
    if (d.kind != DIR_IF && d.kind != DIR_ELIF) return;
    if (d.arg_len == 0 || d.arg_off + d.arg_len > vfs.data_size) return;

    IfBcInst tmp[48];
    IfBcCompiler comp{vfs.d_data, d.arg_off, d.arg_off + d.arg_len, tmp, 0u, 47u, true};
    comp.parse_expr(0);
    comp.skip_ws();
    if (!comp.ok || comp.p != comp.end || comp.cnt == 0) return;
    tmp[comp.cnt++] = {0ULL, 0u, 0u, IBC_END, 0u};

    uint32_t base = atomicAdd(d_bc_bump, comp.cnt);
    if (base + comp.cnt > max_if_bc) return;
    for (uint32_t k = 0; k < comp.cnt; k++) d_if_bc[base + k] = tmp[k];
    d.macro_def_id = base;
}

__global__ void k_vfs_compile_ifs(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    IfBcInst* __restrict__ d_if_bc,
    uint32_t* __restrict__ d_bc_bump,
    uint32_t max_if_bc)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_ifs) return;
    vfs_compile_one_if(vfs, d_dirs, d_if_list[idx], d_if_bc, d_bc_bump, max_if_bc);
}

// ============================================================
// Incremental Header-Suffix Pass-0 Snapshot, Probe, fid=0 Scan, & Header Rebase
// ============================================================
__device__ __forceinline__ void vfs_hash_tail_block(
    const char* __restrict__ data,
    uint32_t off1, uint32_t tail_len,
    uint32_t blk,
    uint64_t* s_h0, uint64_t* s_h1,
    uint64_t& out_h0, uint64_t& out_h1)
{
    uint32_t stride = (tail_len + 31u) >> 5;
    uint32_t s = blk * stride;
    uint32_t e = s + stride;
    if (s > tail_len) s = tail_len;
    if (e > tail_len) e = tail_len;

    uint64_t h0 = 14695981039346656037ULL ^ ((uint64_t)blk * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)threadIdx.x * 0xbf58476d1ce4e5b9ULL);
    uint64_t h1 = 0x517cc1b727220a95ULL ^ ((uint64_t)tail_len * 0x94d049bb133111ebULL) ^ (uint64_t)threadIdx.x;
    const char* base = data + off1;
    for (uint32_t p = s + threadIdx.x * 4u; p < e; p += 256u * 4u) {
        uint32_t w = 0u;
        if (p + 4u <= e) {
            w = (uint32_t)(unsigned char)base[p] |
                ((uint32_t)(unsigned char)base[p + 1u] << 8) |
                ((uint32_t)(unsigned char)base[p + 2u] << 16) |
                ((uint32_t)(unsigned char)base[p + 3u] << 24);
        } else {
            for (uint32_t k = 0u; p + k < e; k++) {
                w |= ((uint32_t)(unsigned char)base[p + k]) << (k * 8u);
            }
        }
        h0 ^= (uint64_t)w;
        h0 *= 1099511628211ULL;
        h1 = (h1 ^ ((uint64_t)w + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2))) * 0xbf58476d1ce4e5b9ULL;
    }
    s_h0[threadIdx.x] = h0;
    s_h1[threadIdx.x] = h1;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint64_t a0 = 14695981039346656037ULL;
        uint64_t a1 = 0x2545f4914f6cdd1dULL;
        for (uint32_t i = 0u; i < 256u; i++) {
            a0 ^= s_h0[i]; a0 *= 1099511628211ULL;
            a1 = (a1 ^ (s_h1[i] + 0x9e3779b97f4a7c15ULL + (a1 << 6) + (a1 >> 2))) * 0xbf58476d1ce4e5b9ULL;
        }
        out_h0 = a0;
        out_h1 = a1;
    }
}

__global__ void k_vfs_capture_hdr_snap(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    uint32_t raw_total_dirs,
    VfsFileEntry* __restrict__ d_hdr_files,
    char* __restrict__ d_hdr_predefs,
    char* __restrict__ d_hdr_inc_buf,
    uint32_t inc_buf_cap,
    uint64_t* __restrict__ d_hdr_block_hashes,
    uint32_t* __restrict__ d_out_res) // [0]=base_ok, [1]=hdr_dir_start, [2]=off1, [3]=fbase_nl1, [4]=inc_bytes, [5]=tail_len
{
    __shared__ uint64_t s_h0[256];
    __shared__ uint64_t s_h1[256];
    uint32_t off1 = (vfs.num_files >= 2u) ? vfs.d_files[1].data_off : vfs.data_size;
    uint32_t tail_len = (off1 < vfs.data_size) ? (vfs.data_size - off1) : 0u;

    uint64_t bh0 = 0ULL, bh1 = 0ULL;
    vfs_hash_tail_block(vfs.d_data, off1, tail_len, blockIdx.x, s_h0, s_h1, bh0, bh1);
    if (threadIdx.x == 0u) {
        d_hdr_block_hashes[blockIdx.x * 2u + 0u] = bh0;
        d_hdr_block_hashes[blockIdx.x * 2u + 1u] = bh1;
    }

    if (blockIdx.x == 0u) {
        for (uint32_t i = threadIdx.x; i < vfs.num_files; i += blockDim.x) {
            d_hdr_files[i] = vfs.d_files[i];
        }
        for (uint32_t i = threadIdx.x; i < vfs.predefs_len; i += blockDim.x) {
            d_hdr_predefs[i] = vfs.d_predefs[i];
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            bool ok = (vfs.num_files >= 2u && vfs.d_files[0].data_off == 0u && off1 < vfs.data_size);
            uint32_t d0s = d_fdir_s[0];
            uint32_t d0e = d_fdir_e[0];
            uint32_t d1s = d_fdir_s[1];
            if (d0s != 0u || d0e != d1s || d1s > raw_total_dirs) ok = false;

            // Verify fid=0 has no macro mutation or computed include at/before its last #include
            if (ok) {
                int32_t last_inc = -1;
                for (uint32_t i = d0s; i < d0e; i++) {
                    uint8_t k = d_dirs[i].kind;
                    if (k == DIR_INCLUDE || k == DIR_INCLUDE_NEXT) {
                        if (d_dirs[i].resolved_fid == -2) { ok = false; break; }
                        last_inc = (int32_t)i;
                    }
                }
                if (ok && last_inc >= 0) {
                    for (uint32_t i = d0s; i <= (uint32_t)last_inc; i++) {
                        uint8_t k = d_dirs[i].kind;
                        if (k == DIR_DEFINE || k == DIR_UNDEF ||
                            k == DIR_PRAGMA_PUSH_MACRO || k == DIR_PRAGMA_POP_MACRO) {
                            ok = false; break;
                        }
                    }
                }
            }
            // Verify no header fid=1..N-1 #includes fid=0
            if (ok) {
                for (uint32_t i = d1s; i < raw_total_dirs; i++) {
                    uint8_t k = d_dirs[i].kind;
                    if ((k == DIR_INCLUDE || k == DIR_INCLUDE_NEXT) && d_dirs[i].resolved_fid == 0) {
                        ok = false; break;
                    }
                }
            }
            // Pack inc_dirs strings into d_hdr_inc_buf
            uint32_t ib = 0u;
            if (ok) {
                for (uint32_t k = 0u; k < vfs.num_inc_dirs; k++) {
                    uint32_t ilen = vfs.d_inc_len[k];
                    uint32_t ioff = vfs.d_inc_off[k];
                    if (ib + ilen + 1u > inc_buf_cap) { ok = false; break; }
                    for (uint32_t j = 0u; j < ilen; j++) d_hdr_inc_buf[ib + j] = vfs.d_paths[ioff + j];
                    d_hdr_inc_buf[ib + ilen] = '\0';
                    ib += ilen + 1u;
                }
            }
            d_out_res[0] = ok ? 1u : 0u;
            d_out_res[1] = d1s;
            d_out_res[2] = off1;
            d_out_res[3] = d_fbase_nl[1];
            d_out_res[4] = ib;
            d_out_res[5] = tail_len;
        }
    }
}

__global__ void k_vfs_inc_probe_and_scan_fid0(
    GpuVfs vfs,
    const VfsFileEntry* __restrict__ d_hdr_files,
    const char* __restrict__ d_hdr_predefs,
    const char* __restrict__ d_hdr_inc_buf,
    uint32_t base_inc_bytes,
    const uint64_t* __restrict__ d_hdr_block_hashes,
    uint32_t base_hdr_data_off,
    uint32_t base_hdr_tail_len,
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t fid0_dir_base,
    uint32_t fid0_dir_cap,
    uint32_t* __restrict__ d_out_res) // [0]=mismatch, [1]=new_d0, [2]=nl_in_fid0, [3]=cur_off1, [4]=cur_len0
{
    __shared__ union {
        struct { uint64_t h0[256]; uint64_t h1[256]; } hash;
        struct {
            uint64_t tr[1024];
            uint32_t nl[1024];
            uint32_t dcnt[1025];
            uint8_t  st[1024];
        } scan;
    } sm;

    uint32_t cur_off0 = vfs.d_files[0].data_off;
    uint32_t cur_len0 = vfs.d_files[0].data_len;
    uint32_t cur_off1 = vfs.d_files[1].data_off;
    uint32_t tail_len = (cur_off1 < vfs.data_size) ? (vfs.data_size - cur_off1) : 0u;

    if (blockIdx.x < 32u) {
        if (cur_off0 != 0u || tail_len != base_hdr_tail_len) {
            if (blockIdx.x == 0u && threadIdx.x == 0u) atomicOr(&d_out_res[0], 1u);
            return;
        }
        uint64_t bh0 = 0ULL, bh1 = 0ULL;
        vfs_hash_tail_block(vfs.d_data, cur_off1, tail_len, blockIdx.x, sm.hash.h0, sm.hash.h1, bh0, bh1);
        if (threadIdx.x == 0u) {
            if (bh0 != d_hdr_block_hashes[blockIdx.x * 2u + 0u] ||
                bh1 != d_hdr_block_hashes[blockIdx.x * 2u + 1u]) {
                atomicOr(&d_out_res[0], 1u);
            }
        }
        if (blockIdx.x == 0u) {
            bool bad = false;
            for (uint32_t i = threadIdx.x; i < vfs.predefs_len; i += blockDim.x) {
                if (vfs.d_predefs[i] != d_hdr_predefs[i]) { bad = true; break; }
            }
            for (uint32_t f = 1u + threadIdx.x; f < vfs.num_files && !bad; f += blockDim.x) {
                const VfsFileEntry cf = vfs.d_files[f];
                const VfsFileEntry bf = d_hdr_files[f];
                if (cf.path_hash != bf.path_hash ||
                    cf.path_len  != bf.path_len  ||
                    cf.data_len  != bf.data_len  ||
                    cf.include_dir_id != bf.include_dir_id ||
                    cf.guard_hash != bf.guard_hash ||
                    (cf.data_off - cur_off1) != (bf.data_off - base_hdr_data_off)) {
                    bad = true;
                }
            }
            if (threadIdx.x == 0u && !bad) {
                uint32_t pos = 0u;
                for (uint32_t k = 0u; k < vfs.num_inc_dirs; k++) {
                    uint32_t ilen = vfs.d_inc_len[k];
                    uint32_t ioff = vfs.d_inc_off[k];
                    if (pos + ilen + 1u > base_inc_bytes) { bad = true; break; }
                    for (uint32_t j = 0u; j < ilen; j++) {
                        if (vfs.d_paths[ioff + j] != d_hdr_inc_buf[pos + j]) { bad = true; break; }
                    }
                    if (bad || d_hdr_inc_buf[pos + ilen] != '\0') { bad = true; break; }
                    pos += ilen + 1u;
                }
                if (pos != base_inc_bytes) bad = true;
            }
            if (bad) atomicOr(&d_out_res[0], 1u);
        }
        return;
    }

    // Block 32 (256 threads parallel): 64-byte chunked DFA scan + # directive emit for fid=0 (<= 64 KB)
    if (blockIdx.x == 32u) {
        if (threadIdx.x == 0u) {
            d_out_res[3] = cur_off1;
            d_out_res[4] = cur_len0;
        }
        if (cur_off0 != 0u || cur_len0 > 65536u) {
            if (threadIdx.x == 0u) {
                d_out_res[1] = fid0_dir_cap + 1u;
                d_out_res[2] = 0u;
                atomicOr(&d_out_res[0], 1u);
            }
            return;
        }
        const char* data = vfs.d_data;
        uint32_t n = cur_len0;
        uint32_t nc = (n + 63u) >> 6;
        if (nc == 0u) {
            if (threadIdx.x == 0u) { d_out_res[1] = 0u; d_out_res[2] = 0u; }
            return;
        }
        // Step 1: Parallel 64-byte DFA reduction + newline count (with idempotent default skip!)
        DfaComposeOp op;
        for (uint32_t c = threadIdx.x; c < nc; c += blockDim.x) {
            uint32_t s = c << 6;
            uint32_t e = (s + 64u < n) ? (s + 64u) : n;
            uint64_t tr = DFA_IDENTITY;
            uint32_t nl = 0u;
            bool prev_def = false;
            for (uint32_t i = s; i < e; i++) {
                unsigned char ch = (unsigned char)data[i];
                if (ch > '\\' || (ch != '/' && ch != '*' && ch != '"' && ch != '\'' && ch != '\\' && ch != '\n' && ch != '\0')) {
                    if (!prev_def) { tr = op(tr, dfa_char_trans(ch)); prev_def = true; }
                } else {
                    tr = op(tr, pp_dfa_trans_at(data, i, ch));
                    prev_def = false;
                    if (ch == '\n') nl++;
                }
            }
            sm.scan.tr[c] = tr;
            sm.scan.nl[c] = nl;
        }
        __syncthreads();
        // Step 2: Fast exclusive prefix scan of DFA state & newlines (nc <= 1024, typically ~64)
        if (threadIdx.x == 0u) {
            uint8_t st = S_CODE;
            uint32_t acc_nl = 0u;
            for (uint32_t c = 0u; c < nc; c++) {
                sm.scan.st[c] = st;
                uint32_t cnl = sm.scan.nl[c];
                sm.scan.nl[c] = acc_nl;
                st = dfa_apply(sm.scan.tr[c], st);
                acc_nl += cnl;
            }
            d_out_res[2] = acc_nl;
        }
        __syncthreads();
        // Step 3: Parallel count of valid '#' directives per 64-byte chunk
        for (uint32_t c = threadIdx.x; c < nc; c += blockDim.x) {
            uint32_t s = c << 6;
            uint32_t e = (s + 64u < n) ? (s + 64u) : n;
            uint8_t st = sm.scan.st[c];
            uint32_t dcnt = 0u;
            for (uint32_t i = s; i < e; i++) {
                unsigned char ch = (unsigned char)data[i];
                if (ch == '#' && st == S_CODE) {
                    uint32_t ls = i;
                    bool ok = true;
                    while (ls > 0u) {
                        char prev = data[ls - 1u];
                        if (prev == '\n' || prev == '\0') break;
                        if (prev != ' ' && prev != '\t') { ok = false; break; }
                        ls--;
                    }
                    if (ok && ((ls >= 2u && data[ls - 1u] == '\n' && data[ls - 2u] == '\\') ||
                               (ls >= 3u && data[ls - 1u] == '\n' && data[ls - 2u] == '\r' && data[ls - 3u] == '\\'))) {
                        ok = false;
                    }
                    if (ok) dcnt++;
                }
                st = dfa_apply(pp_dfa_trans_at(data, i, ch), st);
            }
            sm.scan.dcnt[c] = dcnt;
        }
        __syncthreads();
        // Step 4: Exclusive prefix scan of directive counts (store total in SMEM sentinel dcnt[nc]!)
        if (threadIdx.x == 0u) {
            uint32_t acc = 0u;
            for (uint32_t c = 0u; c < nc; c++) {
                uint32_t v = sm.scan.dcnt[c];
                sm.scan.dcnt[c] = acc;
                acc += v;
            }
            sm.scan.dcnt[nc] = acc;
            d_out_res[1] = acc;
        }
        __syncthreads();
        uint32_t total_d0 = sm.scan.dcnt[nc];
        if (total_d0 == 0u || total_d0 > fid0_dir_cap) return;
        // Step 5: Parallel emit of VfsDirEntry into d_dirs[fid0_dir_base..]
        for (uint32_t c = threadIdx.x; c < nc; c += blockDim.x) {
            uint32_t base_off = sm.scan.dcnt[c];
            uint32_t next_off = sm.scan.dcnt[c + 1u];
            if (base_off == next_off) continue;
            uint32_t s = c << 6;
            uint32_t e = (s + 64u < n) ? (s + 64u) : n;
            uint8_t st = sm.scan.st[c];
            uint32_t nl = sm.scan.nl[c];
            uint32_t out_i = base_off;
            for (uint32_t i = s; i < e; i++) {
                unsigned char ch = (unsigned char)data[i];
                if (ch == '#' && st == S_CODE) {
                    uint32_t ls = i;
                    bool ok = true;
                    while (ls > 0u) {
                        char prev = data[ls - 1u];
                        if (prev == '\n' || prev == '\0') break;
                        if (prev != ' ' && prev != '\t') { ok = false; break; }
                        ls--;
                    }
                    if (ok && ((ls >= 2u && data[ls - 1u] == '\n' && data[ls - 2u] == '\\') ||
                               (ls >= 3u && data[ls - 1u] == '\n' && data[ls - 2u] == '\r' && data[ls - 3u] == '\\'))) {
                        ok = false;
                    }
                    if (ok) {
                        uint32_t end_p = i + 1u;
                        uint32_t end_nl = nl;
                        bool in_bcom = false, in_str = false, in_chr = false;
                        while (end_p < n && data[end_p] != '\0') {
                            char ec = data[end_p];
                            if (in_bcom) {
                                if (ec == '\n') end_nl++;
                                if (ec == '*' && end_p + 1u < n && data[end_p + 1u] == '/') { in_bcom = false; end_p += 2u; continue; }
                                end_p++; continue;
                            }
                            uint32_t spl = pp_line_splice_len(data, end_p, n);
                            if (spl) { end_nl++; end_p += spl; continue; }
                            if (ec == '\n') { end_nl++; end_p++; break; }
                            if (!in_str && !in_chr) {
                                if (ec == '/' && end_p + 1u < n && data[end_p + 1u] == '*') { in_bcom = true; end_p += 2u; continue; }
                                if (ec == '/' && end_p + 1u < n && data[end_p + 1u] == '/') {
                                    end_p += 2u;
                                    while (end_p < n && data[end_p] != '\n' && data[end_p] != '\0') {
                                        uint32_t lspl = pp_line_splice_len(data, end_p, n);
                                        if (lspl) { end_nl++; end_p += lspl; }
                                        else end_p++;
                                    }
                                    if (end_p < n && data[end_p] == '\n') { end_nl++; end_p++; }
                                    break;
                                }
                                if (ec == '"') in_str = true;
                                else if (ec == '\'' && !pp_is_digit_sep_quote(data, end_p, 0u)) in_chr = true;
                            } else if (in_str) {
                                if (ec == '\\' && end_p + 1u < n) { end_p += 2u; continue; }
                                if (ec == '"') in_str = false;
                            } else if (in_chr) {
                                if (ec == '\\' && end_p + 1u < n) { end_p += 2u; continue; }
                                if (ec == '\'') in_chr = false;
                            }
                            end_p++;
                        }
                        VfsDirEntry d{};
                        d.global_start  = ls;
                        d.global_hash   = i;
                        d.global_end    = end_p;
                        d.global_nl     = nl;
                        d.end_global_nl = end_nl;
                        d.resolved_fid  = -1;
                        d.macro_def_id  = UINT32_MAX;
                        d_dirs[fid0_dir_base + out_i] = d;
                        out_i++;
                    }
                }
                st = dfa_apply(pp_dfa_trans_at(data, i, ch), st);
                if (ch == '\n') nl++;
            }
        }
    }
}

__global__ void k_vfs_inc_restore_blooms(
    const uint32_t* __restrict__ d_res,
    uint32_t fid0_dir_cap,
    uint32_t* __restrict__ d_gbloom,  const uint32_t* __restrict__ d_hdr_gbloom,
    uint32_t* __restrict__ d_ubloom,  const uint32_t* __restrict__ d_hdr_ubloom,
    uint32_t* __restrict__ d_hbloom,  const uint32_t* __restrict__ d_hdr_hbloom,
    uint32_t* __restrict__ d_shbloom, const uint32_t* __restrict__ d_hdr_shbloom)
{
    if (d_res[0] != 0u || d_res[4] > 65536u || d_res[1] > fid0_dir_cap) return;
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = tid; i < PP_GBLOOM_WORDS; i += stride) d_gbloom[i] = d_hdr_gbloom[i];
    for (uint32_t i = tid; i < PP_UBLOOM_WORDS; i += stride) d_ubloom[i] = d_hdr_ubloom[i];
    for (uint32_t i = tid; i < PP_HBLOOM_WORDS; i += stride) {
        d_hbloom[i]  = d_hdr_hbloom[i];
        d_shbloom[i] = d_hdr_shbloom[i];
    }
}

__global__ void k_vfs_inc_process_fid0(
    GpuVfs vfs,
    VfsDirEntry* __restrict__ d_dirs,
    int32_t* __restrict__ d_owner_fid,
    uint32_t* __restrict__ d_fdir_s,
    uint32_t* __restrict__ d_fdir_e,
    uint32_t* __restrict__ d_fbase_nl,
    uint8_t* __restrict__ d_pure_g,
    uint32_t* __restrict__ d_p1_hdr_state,
    uint32_t* __restrict__ d_if_fb_state,
    uint32_t fid0_dir_base,
    uint32_t fid0_dir_cap,
    const uint32_t* __restrict__ d_res,
    VfsMacroDef* __restrict__ d_defs, uint32_t max_defs,
    VfsMacroParam* __restrict__ d_params, uint32_t max_params,
    char* __restrict__ d_text, uint32_t max_text,
    VfsNrSeg* __restrict__ d_nr_segs, uint32_t max_nr_segs,
    IfBcInst* __restrict__ d_if_bc, uint32_t max_if_bc,
    uint32_t* __restrict__ d_gbloom,
    uint32_t* __restrict__ d_ubloom,
    uint32_t* __restrict__ d_hbloom,
    uint32_t* __restrict__ d_shbloom,
    uint32_t base_num_defs,
    uint32_t* __restrict__ d_cnts, // [0]=defs, [1]=params, [2]=text, [3]=nr_segs, [4]=if_bc
    uint32_t* __restrict__ d_abort_flag)
{
    if (d_res[0] != 0u || d_res[4] > 65536u || d_res[1] > fid0_dir_cap) return;
    uint32_t new_d0 = d_res[1];
    __shared__ uint32_t s_abort;
    if (threadIdx.x == 0u) s_abort = 0u;
    __syncthreads();

    // 1. Predecode all fid=0 directives in parallel
    for (uint32_t i = threadIdx.x; i < new_d0; i += blockDim.x) {
        uint32_t did = fid0_dir_base + i;
        d_owner_fid[did] = 0;
        vfs_predecode_one_dir(vfs, d_dirs, did, 0,
                              d_defs, d_cnts + 0, max_defs,
                              d_params, d_cnts + 1, max_params,
                              d_text, d_cnts + 2, max_text,
                              d_gbloom, d_ubloom);
    }
    __syncthreads();

    // 2. Thread 0 checks overflow and pre-include mutations in fid=0
    if (threadIdx.x == 0u) {
        bool abort = (d_cnts[0] >= max_defs || d_cnts[1] >= max_params || d_cnts[2] >= max_text);
        if (!abort) {
            int32_t last_inc = -1;
            for (uint32_t i = 0u; i < new_d0; i++) {
                const VfsDirEntry& d = d_dirs[fid0_dir_base + i];
                if (d.kind == DIR_INCLUDE || d.kind == DIR_INCLUDE_NEXT) {
                    if (d.resolved_fid == -2) { abort = true; break; }
                    last_inc = (int32_t)i;
                }
            }
            if (!abort && last_inc >= 0) {
                for (uint32_t i = 0u; i <= (uint32_t)last_inc; i++) {
                    uint8_t k = d_dirs[fid0_dir_base + i].kind;
                    if (k == DIR_DEFINE || k == DIR_UNDEF ||
                        k == DIR_PRAGMA_PUSH_MACRO || k == DIR_PRAGMA_POP_MACRO) {
                        abort = true; break;
                    }
                }
            }
        }
        if (abort) {
            s_abort = 1u;
            *d_abort_flag = 1u;
        }
    }
    __syncthreads();
    if (s_abort != 0u) return;

    // 3. Classify newly added fid=0 macros
    uint32_t new_num_defs = d_cnts[0];
    for (uint32_t id = base_num_defs + threadIdx.x; id < new_num_defs; id += blockDim.x) {
        vfs_classify_one_macro(d_defs, id, d_params, d_text, d_gbloom, d_hbloom,
                               d_nr_segs, d_cnts + 3, max_nr_segs, d_shbloom);
    }
    __syncthreads();

    // 4. Classify fid=0 directive gaps + compile fid=0 #if/#elif + reset if_fb_state for fid=0
    for (uint32_t i = threadIdx.x; i < new_d0; i += blockDim.x) {
        uint32_t did = fid0_dir_base + i;
        vfs_classify_one_gap(vfs, d_dirs, did, 0, fid0_dir_base, d_gbloom, d_hbloom);
        vfs_compile_one_if(vfs, d_dirs, did, d_if_bc, d_cnts + 4, max_if_bc);
        if (d_if_fb_state) {
            d_if_fb_state[did * 2u + 0u] = 0u;
            d_if_fb_state[did * 2u + 1u] = 0u;
        }
    }
    __syncthreads();

    // 5. Thread 0 links #if/#elif/#else/#endif for fid=0 and updates fid=0 metadata
    if (threadIdx.x == 0u) {
        if (d_cnts[3] >= max_nr_segs || d_cnts[4] >= max_if_bc) {
            *d_abort_flag = 1u;
            return;
        }
        uint32_t ds = fid0_dir_base;
        uint32_t de = fid0_dir_base + new_d0;
        uint32_t stk_open[PP_MAX_IF_DEPTH];
        uint32_t stk_prev[PP_MAX_IF_DEPTH];
        uint8_t  stk_saw_else[PP_MAX_IF_DEPTH];
        int sp = 0;
        for (uint32_t i = ds; i < de; i++) {
            uint8_t k = d_dirs[i].kind;
            if (!pp_is_cond_dir(k)) continue;
            d_dirs[i].alt_dir_idx   = de;
            d_dirs[i].endif_dir_idx = de;
            if (k == DIR_IF || k == DIR_IF_0 || k == DIR_IF_1 || k == DIR_IFDEF || k == DIR_IFNDEF) {
                if (sp < (int)PP_MAX_IF_DEPTH) {
                    stk_open[sp] = i;
                    stk_prev[sp] = i;
                    stk_saw_else[sp] = 0u;
                    sp++;
                }
            } else if (k == DIR_ELIF || k == DIR_ELIF_0 || k == DIR_ELIF_1 || k == DIR_ELIFDEF || k == DIR_ELIFNDEF || k == DIR_ELSE) {
                if (sp > 0) {
                    if (stk_saw_else[sp - 1]) {
                        d_dirs[i]._pad[1] |= (k == DIR_ELSE) ? DIR_ERR_ELSE_AFTER_ELSE : DIR_ERR_ELIF_AFTER_ELSE;
                        d_dirs[stk_open[sp - 1]]._pad[1] |= DIR_ERR_HAS_BAD_ELSE;
                    } else if (k == DIR_ELSE) {
                        stk_saw_else[sp - 1] = 1u;
                    }
                    uint32_t prev = stk_prev[sp - 1];
                    d_dirs[prev].alt_dir_idx = i;
                    stk_prev[sp - 1] = i;
                }
            } else if (k == DIR_ENDIF) {
                if (sp > 0) {
                    sp--;
                    uint32_t prev = stk_prev[sp];
                    d_dirs[prev].alt_dir_idx = i;
                    uint32_t cur = stk_open[sp];
                    int guard = 0;
                    while (cur < i && guard++ < 256) {
                        d_dirs[cur].endif_dir_idx = i;
                        uint32_t nx = d_dirs[cur].alt_dir_idx;
                        if (nx <= cur || nx >= i) break;
                        cur = nx;
                    }
                }
            }
        }
        d_fdir_s[0] = ds;
        d_fdir_e[0] = de;
        d_fbase_nl[0] = 0u;
        d_pure_g[0] = 0u;
        if (d_p1_hdr_state) { d_p1_hdr_state[0] = 0u; d_p1_hdr_state[1] = 0u; }
    }
}

__global__ void k_vfs_inc_rebase_headers(
    VfsDirEntry* __restrict__ d_dirs,
    uint32_t hdr_dir_start, uint32_t hdr_dir_end,
    uint32_t* __restrict__ d_fbase_nl, uint32_t num_files,
    VfsSubChunk* __restrict__ d_vsub, uint32_t base_total_vfs_sub,
    IfBcInst* __restrict__ d_if_bc, uint32_t base_if_bc_used,
    PpP1Act* __restrict__ d_p1_acts, const uint32_t* __restrict__ d_p1_bumps, uint32_t p1_acts_cap,
    const uint32_t* __restrict__ d_res,
    uint32_t fid0_dir_cap,
    uint32_t prev_hdr_data_off, uint32_t prev_hdr_fbase_nl1)
{
    if (d_res[0] != 0u || d_res[5] != 0u || d_res[4] > 65536u || d_res[1] > fid0_dir_cap) return;
    int32_t data_delta = (int32_t)d_res[3] - (int32_t)prev_hdr_data_off;
    int32_t nl_delta   = (int32_t)d_res[2] - (int32_t)prev_hdr_fbase_nl1;
    if (data_delta == 0 && nl_delta == 0) return;

    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;

    // 1. Rebase header VfsDirEntry offsets & newlines
    for (uint32_t did = hdr_dir_start + tid; did < hdr_dir_end; did += stride) {
        VfsDirEntry& d = d_dirs[did];
        if (data_delta != 0) {
            d.global_start = (uint32_t)((int32_t)d.global_start + data_delta);
            d.global_hash  = (uint32_t)((int32_t)d.global_hash  + data_delta);
            d.global_end   = (uint32_t)((int32_t)d.global_end   + data_delta);
            if (d.arg_len > 0u) d.arg_off = (uint32_t)((int32_t)d.arg_off + data_delta);
        }
        if (nl_delta != 0) {
            d.global_nl     = (uint32_t)((int32_t)d.global_nl     + nl_delta);
            d.end_global_nl = (uint32_t)((int32_t)d.end_global_nl + nl_delta);
        }
    }

    // 2. Rebase header fbase_nl[1 .. num_files - 1]
    if (nl_delta != 0) {
        for (uint32_t fid = 1u + tid; fid < num_files; fid += stride) {
            d_fbase_nl[fid] = (uint32_t)((int32_t)d_fbase_nl[fid] + nl_delta);
        }
    }

    if (data_delta == 0) return;

    // 3. Rebase header VfsSubChunk src_off
    for (uint32_t i = tid; i < base_total_vfs_sub; i += stride) {
        d_vsub[i].src_off = (uint32_t)((int32_t)d_vsub[i].src_off + data_delta);
    }

    // 4. Rebase header IfBcInst vfs.d_data offsets
    for (uint32_t i = tid; i < base_if_bc_used; i += stride) {
        uint8_t op = d_if_bc[i].op;
        if (op == IBC_PUSH_DEFINED || op == IBC_PUSH_IDENT ||
            op == IBC_CALL_KCFG || op == IBC_CALL_PFX_PASTE || op == IBC_CALL_UNDEF_CHK) {
            d_if_bc[i].aux = (uint32_t)((int32_t)d_if_bc[i].aux + data_delta);
        }
    }

    // 5. Rebase cached p1_hdr_acts vfs.d_data offsets (dir_id & def_id are 100% invariant!)
    if (d_p1_acts && d_p1_bumps) {
        uint32_t n_acts = d_p1_bumps[0];
        if (n_acts > p1_acts_cap) n_acts = p1_acts_cap;
        for (uint32_t i = tid; i < n_acts; i += stride) {
            uint32_t w2 = d_p1_acts[i].w2;
            uint8_t ak = (uint8_t)(w2 >> 28);
            if (ak == P1ACT_CHUNK) {
                uint8_t cfl = (uint8_t)((w2 >> 24) & 0xFu);
                if (!(cfl & (CHK_TMPL_BLOB | CHK_TU_END))) {
                    uint64_t w0 = d_p1_acts[i].w0;
                    uint32_t soff = (uint32_t)((int32_t)(uint32_t)(w0 & 0xFFFFFFFFULL) + data_delta);
                    d_p1_acts[i].w0 = (w0 & 0xFFFFFFFF00000000ULL) | (uint64_t)soff;
                }
            } else if (ak == P1ACT_PRAGMA_PACK) {
                uint64_t w0 = d_p1_acts[i].w0;
                uint32_t soff = (uint32_t)((int32_t)(uint32_t)(w0 & 0xFFFFFFFFULL) + data_delta);
                d_p1_acts[i].w0 = (w0 & 0xFFFFFFFF00000000ULL) | (uint64_t)soff;
            } else if (ak == P1ACT_UNDEF) {
                d_p1_acts[i].w1 = (uint32_t)((int32_t)d_p1_acts[i].w1 + data_delta);
            }
        }
    }
}


} // namespace

namespace pp {

void launch_vfs_dfa_reduce(uint32_t vgrid64, const char* data, uint32_t n, uint64_t* chunk_trans, uint32_t* chunk_nl, uint32_t num_chunks) {
    k_vfs_dfa_reduce<<<vgrid64, 64>>>(data, n, chunk_trans, chunk_nl, num_chunks);
}

void launch_vfs_dir_count(uint32_t vgrid64, const char* data, uint32_t n, const uint64_t* chunk_prefix, const uint32_t* chunk_nl_pre, uint32_t* dir_counts, uint8_t* chunk_st, uint32_t num_chunks) {
    k_vfs_dir_count<<<vgrid64, 64>>>(data, n, chunk_prefix, chunk_nl_pre, dir_counts, chunk_st, num_chunks);
}

void launch_vfs_dir_emit(uint32_t vgrid, const char* data, uint32_t n, const uint64_t* chunk_prefix, const uint32_t* chunk_nl_pre, const uint32_t* dir_counts, const uint32_t* dir_offsets, uint32_t num_chunks, VfsDirEntry* dirs, uint32_t* dir_keys) {
    k_vfs_dir_emit<<<vgrid, 256>>>(data, n, chunk_prefix, chunk_nl_pre, dir_counts, dir_offsets, num_chunks, dirs, dir_keys);
}

void launch_vfs_map_file_dirs(uint32_t num_files, const VfsFileEntry* d_files, const uint32_t* d_dir_keys, uint32_t total_dirs, const uint32_t* d_chunk_nl_pre, const char* d_data, uint32_t* d_fdir_s, uint32_t* d_fdir_e, uint32_t* d_fbase_nl) {
    k_vfs_map_file_dirs<<<(num_files + 255) / 256, 256>>>(d_files, num_files, d_dir_keys, total_dirs, d_chunk_nl_pre, d_data, d_fdir_s, d_fdir_e, d_fbase_nl);
}

void launch_vfs_dir_owner(uint32_t total_dirs, const VfsFileEntry* d_files, uint32_t num_files, const uint32_t* d_dir_keys, int32_t* d_owner_fid) {
    k_vfs_dir_owner<<<(total_dirs + 255) / 256, 256>>>(d_files, num_files, d_dir_keys, total_dirs, d_owner_fid);
}

void launch_vfs_predecode_dirs(uint32_t total_dirs, GpuVfs vfs, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, VfsMacroDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, VfsMacroParam* d_params, uint32_t* d_param_cnt, uint32_t max_params, char* d_text, uint32_t* d_text_cnt, uint32_t max_text, uint32_t* d_gbloom, uint32_t* d_ubloom) {
    k_vfs_predecode_dirs<<<(total_dirs + 255) / 256, 256>>>(
        vfs, d_dirs, d_owner_fid, total_dirs, d_defs, d_def_cnt, max_defs,
        d_params, d_param_cnt, max_params, d_text, d_text_cnt, max_text, d_gbloom, d_ubloom);
}

void launch_vfs_parse_predefs(const char* d_predefs, uint32_t predefs_len, VfsMacroDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, VfsMacroParam* d_params, uint32_t* d_param_cnt, uint32_t max_params, char* d_text, uint32_t* d_text_cnt, uint32_t max_text, uint32_t* d_gbloom, uint32_t* d_pids, uint32_t* d_num_pids, uint32_t max_pids) {
    k_vfs_parse_predefs<<<1, 256>>>(
        d_predefs, predefs_len, d_defs, d_def_cnt, max_defs,
        d_params, d_param_cnt, max_params, d_text, d_text_cnt, max_text,
        d_gbloom, d_pids, d_num_pids, max_pids);
}

void launch_vfs_classify_macros(uint32_t num_defs, VfsMacroDef* d_defs, const VfsMacroParam* d_params, const char* d_text, const uint32_t* d_gbloom, uint32_t* d_hbloom, VfsNrSeg* d_nr_segs, uint32_t* d_nr_cnt, uint32_t max_nr_segs, uint32_t* d_shbloom) {
    uint32_t mgrid = (num_defs + 255) / 256;
    k_vfs_classify_macros<<<mgrid, 256>>>(d_defs, num_defs, d_params, d_text, d_gbloom, d_hbloom, d_nr_segs, d_nr_cnt, max_nr_segs, d_shbloom);
}

void launch_vfs_propagate_heavy_macros(uint32_t num_defs, const VfsMacroDef* d_defs, const char* d_text, const uint32_t* d_hbloom_in, uint32_t* d_hbloom_out) {
    uint32_t mgrid = (num_defs + 255) / 256;
    k_vfs_propagate_heavy_macros<<<mgrid, 256>>>(d_defs, num_defs, d_text, d_hbloom_in, d_hbloom_out);
}

void launch_vfs_classify_gaps(uint32_t total_dirs, GpuVfs vfs, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_gbloom, const uint32_t* d_hbloom) {
    k_vfs_classify_gaps<<<(total_dirs + 255) / 256, 256>>>(vfs, d_dirs, d_owner_fid, d_fdir_s, total_dirs, d_gbloom, d_hbloom);
}

void launch_vfs_link_if_and_guards(uint32_t num_files, GpuVfs vfs, VfsDirEntry* d_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_ubloom, uint8_t* d_pure_g) {
    k_vfs_link_if_and_guards<<<(num_files + 7u) / 8u, 256>>>(vfs, d_dirs, d_fdir_s, d_fdir_e, d_ubloom, d_pure_g);
}

void launch_vfs_mark_mutable_macros(uint32_t total_dirs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const VfsMacroDef* d_defs, const uint32_t* d_tmpl_fids, const PpTuState* d_tmpl_state, uint32_t* d_mut_bloom, uint32_t* d_reinc_tmpl) {
    k_vfs_mark_mutable_macros<<<(total_dirs + 255) / 256, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_tmpl_fids, d_tmpl_state, d_mut_bloom, d_reinc_tmpl);
}

void launch_vfs_mark_reinc_tmpl_macros(uint32_t total_dirs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const VfsMacroDef* d_defs, const uint32_t* d_reinc_tmpl, uint32_t* d_mut_bloom) {
    k_vfs_mark_reinc_tmpl_macros<<<(total_dirs + 255) / 256, 256>>>(d_dirs, d_owner_fid, total_dirs, d_defs, d_reinc_tmpl, d_mut_bloom);
}

void launch_vfs_fold_tmpl_ifdefs(uint32_t total_dirs, GpuVfs vfs, PpVfsShared sh, const PpTuState* d_tmpl_state, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_tmpl_fids, const uint32_t* d_mut_bloom, uint32_t* d_if_list, uint32_t* d_num_ifs, uint32_t* d_folded_cnt) {
    k_vfs_fold_tmpl_ifdefs<<<(total_dirs + 255) / 256, 256>>>(vfs, sh, d_tmpl_state, d_dirs, d_owner_fid, total_dirs, d_tmpl_fids, d_mut_bloom, d_if_list, d_num_ifs, d_folded_cnt);
}

void launch_vfs_compile_ifs(uint32_t num_ifs, GpuVfs vfs, VfsDirEntry* d_dirs, const uint32_t* d_if_list, IfBcInst* d_if_bc, uint32_t* d_bc_bump, uint32_t max_if_bc) {
    k_vfs_compile_ifs<<<(num_ifs + 127u) / 128u, 128u>>>(vfs, d_dirs, d_if_list, num_ifs, d_if_bc, d_bc_bump, max_if_bc);
}

void launch_vfs_capture_hdr_snap(
    GpuVfs vfs, const VfsDirEntry* d_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e,
    const uint32_t* d_fbase_nl, uint32_t raw_total_dirs,
    VfsFileEntry* d_hdr_files, char* d_hdr_predefs, char* d_hdr_inc_buf, uint32_t inc_buf_cap,
    uint64_t* d_hdr_block_hashes, uint32_t* d_out_res)
{
    k_vfs_capture_hdr_snap<<<32u, 256u>>>(
        vfs, d_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, raw_total_dirs,
        d_hdr_files, d_hdr_predefs, d_hdr_inc_buf, inc_buf_cap, d_hdr_block_hashes, d_out_res);
}

void launch_vfs_inc_probe_and_scan_fid0(
    GpuVfs vfs, const VfsFileEntry* d_hdr_files, const char* d_hdr_predefs,
    const char* d_hdr_inc_buf, uint32_t base_inc_bytes,
    const uint64_t* d_hdr_block_hashes, uint32_t base_hdr_data_off, uint32_t base_hdr_tail_len,
    VfsDirEntry* d_dirs, uint32_t fid0_dir_base, uint32_t fid0_dir_cap,
    uint32_t* d_out_res)
{
    k_vfs_inc_probe_and_scan_fid0<<<33u, 256u>>>(
        vfs, d_hdr_files, d_hdr_predefs, d_hdr_inc_buf, base_inc_bytes,
        d_hdr_block_hashes, base_hdr_data_off, base_hdr_tail_len,
        d_dirs, fid0_dir_base, fid0_dir_cap, d_out_res);
}

void launch_vfs_inc_restore_blooms(
    const uint32_t* d_res, uint32_t fid0_dir_cap,
    uint32_t* d_gbloom, const uint32_t* d_hdr_gbloom,
    uint32_t* d_ubloom, const uint32_t* d_hdr_ubloom,
    uint32_t* d_hbloom, const uint32_t* d_hdr_hbloom,
    uint32_t* d_shbloom, const uint32_t* d_hdr_shbloom)
{
    k_vfs_inc_restore_blooms<<<32u, 256u>>>(
        d_res, fid0_dir_cap, d_gbloom, d_hdr_gbloom, d_ubloom, d_hdr_ubloom,
        d_hbloom, d_hdr_hbloom, d_shbloom, d_hdr_shbloom);
}

void launch_vfs_inc_process_fid0(
    GpuVfs vfs, VfsDirEntry* d_dirs, int32_t* d_owner_fid,
    uint32_t* d_fdir_s, uint32_t* d_fdir_e, uint32_t* d_fbase_nl, uint8_t* d_pure_g,
    uint32_t* d_p1_hdr_state, uint32_t* d_if_fb_state,
    uint32_t fid0_dir_base, uint32_t fid0_dir_cap, const uint32_t* d_res,
    VfsMacroDef* d_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t max_params,
    char* d_text, uint32_t max_text,
    VfsNrSeg* d_nr_segs, uint32_t max_nr_segs,
    IfBcInst* d_if_bc, uint32_t max_if_bc,
    uint32_t* d_gbloom, uint32_t* d_ubloom, uint32_t* d_hbloom, uint32_t* d_shbloom,
    uint32_t base_num_defs, uint32_t* d_cnts, uint32_t* d_abort_flag)
{
    k_vfs_inc_process_fid0<<<1u, 256u>>>(
        vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_p1_hdr_state, d_if_fb_state, fid0_dir_base, fid0_dir_cap, d_res,
        d_defs, max_defs, d_params, max_params, d_text, max_text,
        d_nr_segs, max_nr_segs, d_if_bc, max_if_bc,
        d_gbloom, d_ubloom, d_hbloom, d_shbloom, base_num_defs, d_cnts, d_abort_flag);
}

void launch_vfs_inc_rebase_headers(
    VfsDirEntry* d_dirs, uint32_t hdr_dir_start, uint32_t hdr_dir_end,
    uint32_t* d_fbase_nl, uint32_t num_files,
    VfsSubChunk* d_vsub, uint32_t base_total_vfs_sub,
    IfBcInst* d_if_bc, uint32_t base_if_bc_used,
    PpP1Act* d_p1_acts, const uint32_t* d_p1_bumps, uint32_t p1_acts_cap,
    const uint32_t* d_res, uint32_t fid0_dir_cap,
    uint32_t prev_hdr_data_off, uint32_t prev_hdr_fbase_nl1)
{
    k_vfs_inc_rebase_headers<<<32u, 256u>>>(
        d_dirs, hdr_dir_start, hdr_dir_end, d_fbase_nl, num_files,
        d_vsub, base_total_vfs_sub, d_if_bc, base_if_bc_used,
        d_p1_acts, d_p1_bumps, p1_acts_cap, d_res, fid0_dir_cap,
        prev_hdr_data_off, prev_hdr_fbase_nl1);
}

} // namespace pp
