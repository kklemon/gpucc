#include "frontend/preprocess/pp_stages.hpp"
#include "frontend/preprocess/pp_types.cuh"

namespace {

__device__ __forceinline__ uint32_t pp_vfs_line_at(
    const char* data, const uint32_t* d_chunk_nl, uint32_t file_base_nl, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint32_t nl = d_chunk_nl[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) if (data[p] == '\n') nl++;
    return (nl - file_base_nl) + 1u;
}

__device__ __forceinline__ uint8_t pp_vfs_dfa_state_at(
    const char* data, const uint8_t* d_chunk_st, uint32_t g_off)
{
    uint32_t cid = g_off >> 8;
    uint8_t st = d_chunk_st[cid];
    uint32_t base = cid << 8;
    for (uint32_t p = base; p < g_off; p++) st = dfa_apply(pp_dfa_trans_at(data, p, (unsigned char)data[p]), st);
    return st;
}

__device__ __forceinline__ bool pp_subchunk_is_raw_safe(
    const char* data, uint32_t s, uint32_t e, const uint32_t* d_gbloom)
{
    uint32_t p = s;
    while (p < e) {
        unsigned char c = (unsigned char)data[p];
        if (c == '/' || c == '\\') return false;
        if (c == '"' || c == '\'') {
            char q = (char)c; p++;
            while (p < e && data[p] != q) {
                if (data[p] == '\\' && p + 1 < e) {
                    if (data[p + 1] == '\n') return false;
                    p += 2;
                } else p++;
            }
            if (p < e) p++;
            continue;
        }
        if (is_ident_start_ch(c)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= c; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < e && is_ident_cont_ch((unsigned char)data[j])) {
                h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
            }
            if (pp_is_special_builtin(data + p, j - p) ||
                bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h)) {
                return false;
            }
            p = j; continue;
        }
        p++;
    }
    return true;
}

__device__ __forceinline__ void vfs_gap_bounds(
    const GpuVfs& vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl,
    uint32_t total_dirs, uint32_t gid,
    int32_t& out_fid, uint32_t& out_gs, uint32_t& out_ge, uint32_t& out_line0, uint8_t& out_gflags)
{
    if (gid < total_dirs) {
        int32_t fid = d_owner_fid[gid];
        out_fid = fid;
        if (fid < 0) { out_gs = out_ge = 0; out_line0 = 1; out_gflags = GAP_WS_ONLY; return; }
        uint32_t ds = d_fdir_s[fid];
        if (gid == ds) {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        } else {
            out_gs    = d_dirs[gid - 1u].global_end;
            out_line0 = (d_dirs[gid - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        }
        out_ge     = d_dirs[gid].global_start;
        out_gflags = d_dirs[gid].gap_flags;
    } else {
        int32_t fid = (int32_t)(gid - total_dirs);
        out_fid = fid;
        uint32_t ds = d_fdir_s[fid];
        uint32_t de = d_fdir_e[fid];
        if (de > ds) {
            out_gs    = d_dirs[de - 1u].global_end;
            out_line0 = (d_dirs[de - 1u].end_global_nl - d_fbase_nl[fid]) + 1u;
        } else {
            out_gs    = vfs.d_files[fid].data_off;
            out_line0 = 1u;
        }
        out_ge     = vfs.d_files[fid].data_off + vfs.d_files[fid].data_len;
        out_gflags = 0;
    }
}

__device__ __noinline__ uint32_t pp_vfs_split_small_scan(
    const char* data, const uint32_t* d_hbloom,
    uint32_t gs, uint32_t len, uint32_t line0, uint32_t norm_tgt,
    bool known_heavy, bool init_heavy,
    bool emit, VfsSubChunk* out, uint32_t out_base, uint32_t max_emit = UINT32_MAX)
{
    if (len <= 24u) {
        if (emit && max_emit >= 1u) out[out_base] = {gs, len, line0, CHK_NORMAL | ((known_heavy && init_heavy) ? CHK_HEAVY : 0u)};
        return 1u;
    }
    const char* s = data + gs;

    bool saw_heavy = known_heavy ? init_heavy : false;
    if (!known_heavy && len <= norm_tgt) {
        uint32_t p = 0;
        while (p < len) {
            unsigned char ch = (unsigned char)s[p];
            if (ch == '/' && p + 1 < len && s[p + 1] == '/') { p += 2; while (p < len && s[p] != '\n') p++; continue; }
            if (ch == '/' && p + 1 < len && s[p + 1] == '*') {
                p += 2; while (p + 1 < len && !(s[p] == '*' && s[p + 1] == '/')) p++;
                if (p + 1 < len) p += 2; continue;
            }
            if (ch == '"' || ch == '\'') {
                char q = (char)ch; p++;
                while (p < len && s[p] != q) { if (s[p] == '\\' && p + 1 < len) p += 2; else p++; }
                if (p < len) p++; continue;
            }
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1;
                while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                    h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) { saw_heavy = true; break; }
                p = j; continue;
            }
            p++;
        }
        if (!saw_heavy) {
            if (emit && max_emit >= 1u) out[out_base] = {gs, len, line0, CHK_NORMAL};
            return 1u;
        }
    }
    if (known_heavy && !saw_heavy && len <= norm_tgt) {
        if (emit && max_emit >= 1u) out[out_base] = {gs, len, line0, CHK_NORMAL};
        return 1u;
    }

    uint32_t cnt = 0;
    uint32_t cur = 0;
    uint32_t cur_line = line0;
    uint32_t lines_since_cur = 0;
    int pdepth = 0;
    bool in_bcom = false, in_lcom = false, in_str = false, in_chr = false;
    bool check_heavy = (!known_heavy || init_heavy);
    bool cur_has_heavy = false;
    char last_non_ws = 0;
    uint32_t p = 0;

    auto emit_piece = [&](uint32_t piece_end) {
        uint32_t plen = piece_end - cur;
        if (plen == 0) return;
        if (emit && cnt < max_emit) out[out_base + cnt] = {gs + cur, plen, cur_line, CHK_NORMAL | (cur_has_heavy ? CHK_HEAVY : 0u)};
        cnt++;
        cur_line += lines_since_cur;
        lines_since_cur = 0;
        cur = piece_end;
        cur_has_heavy = false;
    };

    while (p < len) {
        unsigned char ch = (unsigned char)s[p];
        if (in_lcom) {
            if (ch == '\n') { in_lcom = false; lines_since_cur++; }
            p++; continue;
        }
        if (in_bcom) {
            if (ch == '\n') lines_since_cur++;
            if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p += 2; continue; }
            p++; continue;
        }
        if (in_str || in_chr) {
            uint32_t qspl = pp_line_splice_len(s, p, len);
            if (qspl) { lines_since_cur++; p += qspl; continue; }
            if (ch == '\\' && p + 1 < len) {
                p += 2; continue;
            }
            if (ch == '\n') lines_since_cur++;
            if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
            p++; continue;
        }
        uint32_t spl = pp_line_splice_len(s, p, len);
        if (spl) { lines_since_cur++; p += spl; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p += 2; continue; }
        if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p += 2; continue; }
        if (ch == '"') { in_str = true; last_non_ws = '"'; p++; continue; }
        if (ch == '\'') { in_chr = true; last_non_ws = '\''; p++; continue; }
        if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
        if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }

        if (check_heavy && !cur_has_heavy && is_ident_start_ch(ch)) {
            uint64_t h = 14695981039346656037ULL;
            h ^= ch; h *= 1099511628211ULL;
            uint32_t j = p + 1;
            while (j < len && is_ident_cont_ch((unsigned char)s[j])) {
                h ^= (unsigned char)s[j++]; h *= 1099511628211ULL;
            }
            if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_has_heavy = true;
            last_non_ws = s[j - 1];
            p = j; continue;
        }

        if (ch == ',' && cur_has_heavy && pdepth == 0 && last_non_ws == ')' && p + 1 < len) {
            emit_piece(p + 1);
            last_non_ws = ',';
            p++; continue;
        }

        if (ch == '\n') {
            lines_since_cur++;
            bool heavy_end = cur_has_heavy && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
            if (pdepth == 0 && (heavy_end || (p + 1 - cur >= norm_tgt && last_non_ws != 0 &&
                                              !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                emit_piece(p + 1);
            }
            p++; continue;
        }
        if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
        p++;
    }
    if (cur < len) emit_piece(len);
    return (cnt > 0) ? cnt : 1u;
}

__global__ void k_vfs_presplit_small_count(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t* __restrict__ d_giant_gids,
    uint32_t* __restrict__ d_num_giants)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) { d_gap_sub_cnt[gid] = 0; return; }
    if (gflags & GAP_RAW_COPY_SAFE) { d_gap_sub_cnt[gid] = 1u; return; }
    uint32_t glen = ge - gs;
    if (glen > 4096u) {
        d_gap_sub_cnt[gid] = 0;
        d_giant_gids[atomicAdd(d_num_giants, 1u)] = gid;
        return;
    }
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_gap_sub_cnt[gid] = 1u;
        return;
    }
    d_gap_sub_cnt[gid] = pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h, false, nullptr, 0);
}

__global__ void k_vfs_presplit_small_emit(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t total_dirs, uint32_t num_gaps, uint32_t norm_tgt,
    const uint32_t* __restrict__ d_gap_sub_off,
    VfsSubChunk* __restrict__ d_subchunks)
{
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= num_gaps) return;
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    if (ge <= gs || (gflags & GAP_WS_ONLY)) return;
    uint32_t out_base = d_gap_sub_off[gid];
    if (gflags & GAP_RAW_COPY_SAFE) {
        d_subchunks[out_base] = {gs, ge - gs, line0, CHK_RAW_COPY_SAFE};
        return;
    }
    uint32_t glen = ge - gs;
    if (glen > 4096u) return;
    bool known_h = (gid < total_dirs);
    bool is_h    = (gflags & GAP_HAS_HEAVY) != 0;
    if (known_h && !is_h && glen <= norm_tgt) {
        d_subchunks[out_base] = {gs, glen, line0, CHK_NORMAL};
        return;
    }
    pp_vfs_split_small_scan(vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h, true, d_subchunks, out_base);
}

__global__ void k_vfs_giant_count_tiles(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_chunk_st,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_giant_gids,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gtile_cnt,
    GiantGapMeta* __restrict__ d_ggap_meta)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    int32_t fid; uint32_t gs, ge, line0; uint8_t gflags;
    vfs_gap_bounds(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, total_dirs, gid, fid, gs, ge, line0, gflags);
    uint32_t L = (ge > gs) ? (ge - gs) : 0u;
    bool dfa_ok = (L > 0u) && (pp_vfs_dfa_state_at(vfs.d_data, d_chunk_st, gs) == S_CODE);
    uint32_t nt = 1u;
    if (dfa_ok) {
        nt = (L + PP_GIANT_TILE_BYTES - 1u) / PP_GIANT_TILE_BYTES;
        if (nt < 1u) nt = 1u;
        if (nt > 256u) nt = 256u;
    }
    d_gtile_cnt[gi] = nt;
    d_ggap_meta[gi] = {gs, ge, line0, (fid >= 0) ? d_fbase_nl[fid] : 0u, 0u, dfa_ok ? 0u : 4u};
}

__global__ void k_vfs_giant_build_tiles(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_giants,
    GiantTileDesc* __restrict__ d_tiles)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t gid = d_giant_gids[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    uint32_t gs  = d_ggap_meta[gi].gs;
    uint32_t ge  = d_ggap_meta[gi].ge;
    uint32_t L   = ge - gs;
    uint32_t step = ((L + nt - 1u) / nt + 255u) & ~255u;
    if (step < 256u) step = 256u;
    for (uint32_t t = 0; t < nt; t++) {
        uint32_t ts = (t == 0u) ? gs : ((gs + t * step) & ~255u);
        if (ts < gs) ts = gs;
        if (ts > ge) ts = ge;
        uint32_t te = (t + 1u == nt) ? ge : ((gs + (t + 1u) * step) & ~255u);
        if (te < ts) te = ts;
        if (te > ge) te = ge;
        d_tiles[off + t] = {gi, gid, t, ts, te};
    }
}

// 1 block of 256 threads per 32KB tile (128 bytes/thread across ALL 82 SMs!)
__global__ void k_vfs_giant_tile_scan(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    uint32_t num_tiles,
    GiantTileScan* __restrict__ d_scans)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ uint32_t s_fl;

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    if (gm.flags & 4u) {
        if (tid == 0) d_scans[ti] = {0, 0, 4u};
        return;
    }
    if (tid == 0) s_fl = 0u;
    __syncthreads();

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t step = (L + 255u) >> 8;
    if (step < 256u) step = 256u;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    bool my_heavy = false;
    bool my_raw = (s_t >= e_t) || (entry_st == S_CODE);
    uint8_t st = entry_st;
    uint32_t p = s_t;
    while (p < e_t) {
        unsigned char ch = (unsigned char)data[p];
        if (st == S_CODE) {
            if (ch == '/' || ch == '\\') { my_raw = false; st = dfa_apply(pp_dfa_trans_at(data, p, ch), st); p++; continue; }
            if (ch == '(') { uo++; p++; continue; }
            if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
            if (ch == '"' || ch == '\'') { st = dfa_apply(pp_dfa_trans_at(data, p, ch), st); p++; continue; }
            if ((my_raw || !my_heavy) && is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                uint32_t j = p + 1u;
                while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                    h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                }
                if (my_raw && (pp_is_special_builtin(data + p, j - p) ||
                               bloom_test_ldg(d_gbloom, PP_GBLOOM_MASK, h))) {
                    my_raw = false;
                }
                if (!my_heavy && d_hbloom && bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) my_heavy = true;
                p = j; continue;
            }
            p++; continue;
        }
        if (ch == '\\' && p + 1u < e_t && data[p + 1u] == '\n') my_raw = false;
        st = dfa_apply(pp_dfa_trans_at(data, p, ch), st);
        p++;
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    uint32_t my_fl = (my_heavy ? 1u : 0u) | (!my_raw ? 2u : 0u);
    if (my_fl) atomicOr(&s_fl, my_fl);
    __syncthreads();

    if (tid == 0) {
        int t_uc = 0, t_uo = 0;
        for (int k = 0; k < 256; k++) {
            int m = (t_uo < s_uc[k]) ? t_uo : s_uc[k];
            t_uc += (s_uc[k] - m);
            t_uo = (t_uo - m) + s_uo[k];
        }
        d_scans[ti] = {t_uc, t_uo, s_fl};
    }
}

__global__ void k_vfs_giant_reduce(
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const GiantTileScan* __restrict__ d_scans,
    uint32_t num_giants, uint32_t norm_tgt,
    GiantGapMeta* __restrict__ d_ggap_meta,
    int* __restrict__ d_tile_pbal)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    GiantGapMeta gm = d_ggap_meta[gi];
    uint32_t nt  = d_gtile_cnt[gi];
    uint32_t off = d_gtile_off[gi];
    if (gm.flags & 4u) {
        d_tile_pbal[off] = 0;
        return;
    }
    int bal = 0;
    uint32_t or_fl = 0;
    for (uint32_t t = 0; t < nt; t++) {
        d_tile_pbal[off + t] = bal;
        GiantTileScan sc = d_scans[off + t];
        or_fl |= sc.flags;
        bal -= sc.uc;
        if (bal < 0) bal = 0;
        bal += sc.uo;
    }
    bool has_heavy = (or_fl & 1u) != 0u;
    bool all_raw   = (or_fl & 2u) == 0u;
    uint32_t L = gm.ge - gm.gs;
    uint32_t tgt = has_heavy ? 192u : norm_tgt;
    if (L / tgt > 1536u) tgt = (L / 1536u) + 1u;
    if (tgt < 192u) tgt = 192u;
    gm.target = tgt;
    gm.flags  = (all_raw ? 1u : 0u) | (has_heavy ? 2u : 0u);
    d_ggap_meta[gi] = gm;
}

__global__ void k_vfs_giant_tile_split(
    const char* __restrict__ data,
    const uint8_t* __restrict__ d_chunk_st,
    const uint32_t* __restrict__ d_hbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const int* __restrict__ d_tile_pbal,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_tile_cut_cnt,
    uint32_t* __restrict__ d_tile_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    __shared__ int      s_uc[256];
    __shared__ int      s_uo[256];
    __shared__ int      s_pbal[256];
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];

    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t tid = threadIdx.x;
    uint32_t* my_cuts_out = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;

    if (gm.flags & 4u) {
        if (tid == 0) d_tile_cut_cnt[ti] = 0u;
        return;
    }
    // Instant O(1) newline cut for all-raw data tables (metasound_data.h, twinvq_data.h, ralfdata.h, crc32.h!)
    if (gm.flags & 1u) {
        if (tid == 0) {
            if (td.tidx == 0u || td.ts >= gm.ge) {
                d_tile_cut_cnt[ti] = 0u;
            } else {
                uint32_t p = td.ts;
                uint32_t lim = p + 1024u;
                if (lim > td.te) lim = td.te;
                while (p < lim && data[p] != '\n') p++;
                if (p < td.te && data[p] == '\n' && p + 1u < gm.ge) {
                    my_cuts_out[0] = p + 1u;
                    d_tile_cut_cnt[ti] = 1u;
                } else {
                    d_tile_cut_cnt[ti] = 0u;
                }
            }
        }
        return;
    }

    uint32_t ts = td.ts, te = td.te;
    uint32_t L = (te > ts) ? (te - ts) : 0u;
    uint32_t target = gm.target;
    uint32_t step = (L + 255u) >> 8;
    if (step < target) step = target;
    step = (step + 255u) & ~255u;
    uint32_t s_t = (tid == 0u) ? ts : (((ts + tid * step) & ~255u));
    if (s_t < ts) s_t = ts;
    if (s_t > te) s_t = te;
    uint32_t e_t = (tid == 255u) ? te : (((ts + (tid + 1u) * step) & ~255u));
    if (e_t < s_t) e_t = s_t;
    if (e_t > te) e_t = te;

    uint8_t entry_st = (s_t == gm.gs) ? S_CODE : d_chunk_st[s_t >> 8];
    int uc = 0, uo = 0;
    {
        uint8_t st = entry_st;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { uo++; p++; continue; }
                if (ch == ')') { if (uo > 0) uo--; else uc++; p++; continue; }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    st = dfa_apply(pp_dfa_trans_at(data, p, ch), st);
                }
                p++; continue;
            }
            st = dfa_apply(pp_dfa_trans_at(data, p, ch), st);
            p++;
        }
    }
    s_uc[tid] = uc;
    s_uo[tid] = uo;
    __syncthreads();

    if (tid == 0) {
        int bal = d_tile_pbal[ti];
        for (int k = 0; k < 256; k++) {
            s_pbal[k] = bal;
            bal -= s_uc[k];
            if (bal < 0) bal = 0;
            bal += s_uo[k];
        }
    }
    __syncthreads();

    char init_non_ws = 0;
    if (s_t > gm.gs && s_t < gm.ge) {
        uint32_t q = s_t;
        uint32_t lim = (s_t > gm.gs + 32u) ? (s_t - 32u) : gm.gs;
        while (q > lim) {
            char pc = data[q - 1u];
            if (pc != ' ' && pc != '\t' && pc != '\r') { init_non_ws = pc; break; }
            q--;
        }
    }

    bool check_h = (gm.flags & 2u) != 0u && d_hbloom != nullptr;
    uint32_t my_sp[16];
    uint32_t my_cnt = 0u;
    if (s_t < e_t) {
        uint8_t st = entry_st;
        int pdepth = s_pbal[tid];
        uint32_t last_cut = s_t;
        bool allow_first = (s_t > gm.gs);
        bool cur_h = false;
        char last_non_ws = init_non_ws;
        uint32_t p = s_t;
        while (p < e_t) {
            unsigned char ch = (unsigned char)data[p];
            if (st == S_CODE) {
                if (ch == '(') { pdepth++; last_non_ws = '('; p++; continue; }
                if (ch == ')') { if (pdepth > 0) pdepth--; last_non_ws = ')'; p++; continue; }
                if (check_h && !cur_h && is_ident_start_ch(ch)) {
                    uint64_t h = 14695981039346656037ULL;
                    h ^= ch; h *= 1099511628211ULL;
                    uint32_t j = p + 1u;
                    while (j < e_t && is_ident_cont_ch((unsigned char)data[j])) {
                        h ^= (unsigned char)data[j++]; h *= 1099511628211ULL;
                    }
                    if (bloom_test_ldg(d_hbloom, PP_HBLOOM_MASK, h)) cur_h = true;
                    last_non_ws = data[j - 1u];
                    p = j; continue;
                }
                if (ch == '\n') {
                    bool heavy_end = cur_h && (last_non_ws == ';' || last_non_ws == ')' || last_non_ws == ',');
                    if (p + 1u < gm.ge && pdepth == 0 &&
                        (heavy_end || ((allow_first || (p + 1u - last_cut >= target)) &&
                                       last_non_ws != 0 && !is_ident_cont_ch((unsigned char)last_non_ws)))) {
                        if (my_cnt < 16u) my_sp[my_cnt] = (p + 1u) | (cur_h ? 0x80000000u : 0u);
                        my_cnt++;
                        last_cut = p + 1u;
                        allow_first = false;
                        cur_h = false;
                    }
                    p++; continue;
                }
                if (ch == '/' || ch == '\\' || ch == '"' || ch == '\'') {
                    if (ch != '/' && ch != '\\') last_non_ws = (char)ch;
                    st = dfa_apply(pp_dfa_trans_at(data, p, ch), st);
                    p++; continue;
                }
                if (ch != ' ' && ch != '\t' && ch != '\r') last_non_ws = (char)ch;
                p++; continue;
            }
            st = dfa_apply(pp_dfa_trans_at(data, p, ch), st);
            p++;
        }
    }
    if (my_cnt > 16u) my_cnt = 16u;
    s_cnt[tid] = my_cnt;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int k = 0; k < 256; k++) {
            s_off[k] = acc;
            acc += s_cnt[k];
        }
        if (acc > PP_MAX_TILE_CUTS) acc = PP_MAX_TILE_CUTS;
        d_tile_cut_cnt[ti] = acc;
    }
    __syncthreads();

    uint32_t wbase = s_off[tid];
    for (uint32_t k = 0; k < my_cnt; k++) {
        if (wbase + k < PP_MAX_TILE_CUTS) my_cuts_out[wbase + k] = my_sp[k];
    }
}

__global__ void k_vfs_giant_fill_gap_cnt(
    const uint32_t* __restrict__ d_giant_gids,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_off,
    uint32_t num_giants,
    uint32_t* __restrict__ d_gap_sub_cnt)
{
    uint32_t gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= num_giants) return;
    uint32_t t0 = d_gtile_off[gi];
    uint32_t t1 = t0 + d_gtile_cnt[gi];
    uint32_t ncuts = d_tile_cut_off[t1] - d_tile_cut_off[t0];
    d_gap_sub_cnt[d_giant_gids[gi]] = ncuts + 1u;
}

__global__ void k_vfs_giant_compact_cuts(
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_tile_cuts,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_flat_cuts)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    uint32_t cnt = d_tile_cut_cnt[ti];
    uint32_t dst = d_tile_cut_off[ti];
    const uint32_t* src = d_tile_cuts + (size_t)ti * PP_MAX_TILE_CUTS;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_cuts[dst + i] = src[i];
    }
}

// 1 block per giant tile -> emits ALL subchunks across ALL 82 SMs in parallel!
__global__ void k_vfs_giant_tile_emit(
    const char* __restrict__ data,
    const uint32_t* __restrict__ d_chunk_nl,
    const uint32_t* __restrict__ d_gbloom,
    const GiantTileDesc* __restrict__ d_tiles,
    const GiantGapMeta* __restrict__ d_ggap_meta,
    const uint32_t* __restrict__ d_gtile_cnt,
    const uint32_t* __restrict__ d_gtile_off,
    const uint32_t* __restrict__ d_tile_cut_cnt,
    const uint32_t* __restrict__ d_tile_cut_off,
    const uint32_t* __restrict__ d_flat_cuts,
    const uint32_t* __restrict__ d_gap_sub_off,
    uint32_t num_tiles,
    VfsSubChunk* __restrict__ d_subchunks)
{
    uint32_t ti = blockIdx.x;
    if (ti >= num_tiles) return;
    GiantTileDesc td = d_tiles[ti];
    GiantGapMeta  gm = d_ggap_meta[td.gi];
    uint32_t nt       = d_gtile_cnt[td.gi];
    uint32_t gap_t0   = d_gtile_off[td.gi];
    uint32_t gap_c0   = d_tile_cut_off[gap_t0];
    uint32_t gap_c1   = d_tile_cut_off[gap_t0 + nt];
    uint32_t total_c  = gap_c1 - gap_c0;
    uint32_t my_c0    = d_tile_cut_off[ti] - gap_c0;
    uint32_t my_cnt   = d_tile_cut_cnt[ti];
    bool is_last_tile = (td.tidx + 1u == nt);
    uint32_t emit_n   = my_cnt + (is_last_tile ? 1u : 0u);
    uint32_t out_base = d_gap_sub_off[td.gid];
    bool all_raw      = (gm.flags & 1u) != 0u;
    bool gap_heavy    = (gm.flags & 2u) != 0u;

    for (uint32_t j = threadIdx.x; j < emit_n; j += blockDim.x) {
        uint32_t k = my_c0 + j;
        uint32_t ss = (k == 0u) ? gm.gs : (d_flat_cuts[gap_c0 + k - 1u] & 0x7FFFFFFFu);
        uint32_t se = (k == total_c) ? gm.ge : (d_flat_cuts[gap_c0 + k] & 0x7FFFFFFFu);
        bool is_h   = (k == total_c) ? gap_heavy : ((d_flat_cuts[gap_c0 + k] & 0x80000000u) != 0u);
        uint32_t ls = (k == 0u) ? gm.line0 : pp_vfs_line_at(data, d_chunk_nl, gm.fbase, ss);
        bool is_raw = all_raw || pp_subchunk_is_raw_safe(data, ss, se, d_gbloom);
        uint32_t fl = is_raw ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | (is_h ? CHK_HEAVY : 0u));
        d_subchunks[out_base + k] = {ss, (se > ss) ? (se - ss) : 0u, ls, fl};
    }
}

__global__ void k_vfs_inc_presplit_fid0(
    GpuVfs vfs,
    const VfsDirEntry* __restrict__ d_dirs,
    const uint32_t* __restrict__ d_hbloom,
    uint32_t fid0_dir_base,
    uint32_t fid0_dir_cap,
    const uint32_t* __restrict__ d_res,
    uint32_t total_dirs,
    uint32_t norm_tgt,
    uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t* __restrict__ d_gap_sub_off,
    VfsSubChunk* __restrict__ d_vsub,
    uint32_t base_total_vfs_sub,
    uint32_t vsub_cap,
    uint32_t* __restrict__ d_abort_flag)
{
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;
    if (d_res[0] != 0u || d_res[4] > 65536u || d_res[1] > fid0_dir_cap || *d_abort_flag != 0u) return;
    uint32_t new_d0 = d_res[1];

    uint32_t sub_pos = base_total_vfs_sub;
    const VfsFileEntry f0 = vfs.d_files[0];

    for (uint32_t g = 0u; g <= new_d0; g++) {
        uint32_t gid = (g < new_d0) ? (fid0_dir_base + g) : total_dirs; // trailing gap of fid=0 is total_dirs + 0
        uint32_t gs = 0u, ge = 0u, line0 = 1u;
        uint8_t gflags = 0u;
        bool known_h = false, is_h = false;

        if (g < new_d0) {
            if (g == 0u) {
                gs = f0.data_off;
                line0 = 1u;
            } else {
                gs = d_dirs[fid0_dir_base + g - 1u].global_end;
                line0 = d_dirs[fid0_dir_base + g - 1u].end_global_nl + 1u;
            }
            ge = d_dirs[fid0_dir_base + g].global_start;
            gflags = d_dirs[fid0_dir_base + g].gap_flags;
            known_h = true;
            is_h = (gflags & GAP_HAS_HEAVY) != 0u;
        } else {
            if (new_d0 > 0u) {
                gs = d_dirs[fid0_dir_base + new_d0 - 1u].global_end;
                line0 = d_dirs[fid0_dir_base + new_d0 - 1u].end_global_nl + 1u;
            } else {
                gs = f0.data_off;
                line0 = 1u;
            }
            ge = f0.data_off + f0.data_len;
            gflags = 0u;
        }

        if (ge <= gs || (gflags & GAP_WS_ONLY)) {
            d_gap_sub_cnt[gid] = 0u;
            d_gap_sub_off[gid] = sub_pos;
            continue;
        }
        if (gflags & GAP_RAW_COPY_SAFE) {
            if (sub_pos + 1u > vsub_cap) { *d_abort_flag = 1u; return; }
            d_gap_sub_cnt[gid] = 1u;
            d_gap_sub_off[gid] = sub_pos;
            d_vsub[sub_pos++] = {gs, ge - gs, line0, CHK_RAW_COPY_SAFE};
            continue;
        }
        uint32_t glen = ge - gs;
        uint32_t rem = (sub_pos < vsub_cap) ? (vsub_cap - sub_pos) : 0u;
        uint32_t cnt = pp_vfs_split_small_scan(
            vfs.d_data, d_hbloom, gs, glen, line0, norm_tgt, known_h, is_h, true, d_vsub, sub_pos, rem);
        if (cnt > rem) { *d_abort_flag = 1u; return; }
        d_gap_sub_cnt[gid] = cnt;
        d_gap_sub_off[gid] = sub_pos;
        sub_pos += cnt;
    }
}

} // namespace

namespace pp {

void launch_vfs_presplit_small_count(uint32_t num_vfs_gaps, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint32_t* d_hbloom, uint32_t total_dirs, uint32_t norm_tgt, uint32_t* d_gcnt, uint32_t* d_ggid, uint32_t* d_ngiants) {
    uint32_t ggrid = (num_vfs_gaps + 255u) / 256u;
    k_vfs_presplit_small_count<<<ggrid, 256u>>>(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom, total_dirs, num_vfs_gaps, norm_tgt, d_gcnt, d_ggid, d_ngiants);
}

void launch_vfs_presplit_small_emit(uint32_t num_vfs_gaps, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint32_t* d_hbloom, uint32_t total_dirs, uint32_t norm_tgt, const uint32_t* d_goff, VfsSubChunk* d_vsub) {
    uint32_t ggrid = (num_vfs_gaps + 255u) / 256u;
    k_vfs_presplit_small_emit<<<ggrid, 256u>>>(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom, total_dirs, num_vfs_gaps, norm_tgt, d_goff, d_vsub);
}

void launch_vfs_giant_count_tiles(uint32_t num_vfs_giants, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_chunk_st, uint32_t total_dirs, const uint32_t* d_ggid, uint32_t* d_gt_cnt, GiantGapMeta* d_gg_meta) {
    uint32_t gng = (num_vfs_giants + 63u) / 64u;
    k_vfs_giant_count_tiles<<<gng, 64u>>>(vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_chunk_st, total_dirs, d_ggid, num_vfs_giants, d_gt_cnt, d_gg_meta);
}

void launch_vfs_giant_build_tiles(uint32_t num_vfs_giants, const uint32_t* d_ggid, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const GiantGapMeta* d_gg_meta, GiantTileDesc* d_gt_desc) {
    uint32_t gng = (num_vfs_giants + 63u) / 64u;
    k_vfs_giant_build_tiles<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gg_meta, num_vfs_giants, d_gt_desc);
}

void launch_vfs_giant_tile_scan(uint32_t total_gtiles, const char* d_data, const uint8_t* d_chunk_st, const uint32_t* d_gbloom, const uint32_t* d_hbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, GiantTileScan* d_gt_scan) {
    k_vfs_giant_tile_scan<<<total_gtiles, 256u>>>(d_data, d_chunk_st, d_gbloom, d_hbloom, d_gt_desc, d_gg_meta, total_gtiles, d_gt_scan);
}

void launch_vfs_giant_reduce(uint32_t num_vfs_giants, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const GiantTileScan* d_gt_scan, uint32_t norm_tgt, GiantGapMeta* d_gg_meta, int* d_gt_pbal) {
    uint32_t gng = (num_vfs_giants + 63u) / 64u;
    k_vfs_giant_reduce<<<gng, 64u>>>(d_gt_cnt, d_gt_off, d_gt_scan, num_vfs_giants, norm_tgt, d_gg_meta, d_gt_pbal);
}

void launch_vfs_giant_tile_split(uint32_t total_gtiles, const char* d_data, const uint8_t* d_chunk_st, const uint32_t* d_hbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, const int* d_gt_pbal, uint32_t* d_gt_ccnt, uint32_t* d_gt_cuts) {
    k_vfs_giant_tile_split<<<total_gtiles, 256u>>>(d_data, d_chunk_st, d_hbloom, d_gt_desc, d_gg_meta, d_gt_pbal, total_gtiles, d_gt_ccnt, d_gt_cuts);
}

void launch_vfs_giant_compact_cuts(uint32_t total_gtiles, const uint32_t* d_gt_ccnt, const uint32_t* d_gt_coff, const uint32_t* d_gt_cuts, uint32_t* d_gflat) {
    k_vfs_giant_compact_cuts<<<total_gtiles, 128u>>>(d_gt_ccnt, d_gt_coff, d_gt_cuts, total_gtiles, d_gflat);
}

void launch_vfs_giant_fill_gap_cnt(uint32_t num_vfs_giants, const uint32_t* d_ggid, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const uint32_t* d_gt_coff, uint32_t* d_gcnt) {
    uint32_t gng = (num_vfs_giants + 63u) / 64u;
    k_vfs_giant_fill_gap_cnt<<<gng, 64u>>>(d_ggid, d_gt_cnt, d_gt_off, d_gt_coff, num_vfs_giants, d_gcnt);
}

void launch_vfs_giant_tile_emit(uint32_t total_gtiles, const char* d_data, const uint32_t* d_vnl_pre, const uint32_t* d_gbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const uint32_t* d_gt_ccnt, const uint32_t* d_gt_coff, const uint32_t* d_gflat, const uint32_t* d_goff, VfsSubChunk* d_vsub) {
    k_vfs_giant_tile_emit<<<total_gtiles, 128u>>>(d_data, d_vnl_pre, d_gbloom, d_gt_desc, d_gg_meta, d_gt_cnt, d_gt_off, d_gt_ccnt, d_gt_coff, d_gflat, d_goff, total_gtiles, d_vsub);
}

void launch_vfs_inc_presplit_fid0(
    GpuVfs vfs, const VfsDirEntry* d_dirs, const uint32_t* d_hbloom,
    uint32_t fid0_dir_base, uint32_t fid0_dir_cap, const uint32_t* d_res, uint32_t total_dirs, uint32_t norm_tgt,
    uint32_t* d_gap_sub_cnt, uint32_t* d_gap_sub_off,
    VfsSubChunk* d_vsub, uint32_t base_total_vfs_sub, uint32_t vsub_cap,
    uint32_t* d_abort_flag)
{
    k_vfs_inc_presplit_fid0<<<1, 1>>>(
        vfs, d_dirs, d_hbloom, fid0_dir_base, fid0_dir_cap, d_res, total_dirs, norm_tgt,
        d_gap_sub_cnt, d_gap_sub_off, d_vsub, base_total_vfs_sub, vsub_cap, d_abort_flag);
}

} // namespace pp
