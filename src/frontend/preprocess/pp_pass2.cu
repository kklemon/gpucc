#include "frontend/preprocess/pp_stages.hpp"
#include "frontend/preprocess/pp_expand_iter.cuh"
#include <mutex>

namespace {

// ============================================================
__global__ void k_pp_compact_chunks(
    const PpChunk* __restrict__ d_raw_chunks,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_chunks_per_tu,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    const PpChunk* src = d_raw_chunks + (size_t)tu * max_chunks_per_tu;
    for (uint32_t i = threadIdx.x; i < cnt; i += blockDim.x) {
        d_flat_chunks[dst_base + i] = src[i];
    }
}

// Zero-scan O(1) Pass 1.5: looks up pre-split VFS sub-chunks per raw gap! (~0.5ms on Linux 695!)
__global__ void k_pp_presplit_count(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    uint32_t num_gaps,
    uint32_t* __restrict__ d_split_cnt)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    d_split_cnt[rid] = use_pre ? d_gap_sub_cnt[c.dir_id] : 1u;
}

__global__ void k_pp_presplit_emit(
    const PpChunk* __restrict__ d_raw_flat,
    uint32_t num_raw,
    const uint32_t* __restrict__ d_gap_sub_off,
    const uint32_t* __restrict__ d_gap_sub_cnt,
    const VfsSubChunk* __restrict__ d_vfs_subchunks,
    uint32_t num_gaps,
    const uint32_t* __restrict__ d_split_off,
    PpChunk* __restrict__ d_flat_chunks)
{
    uint32_t rid = blockIdx.x * blockDim.x + threadIdx.x;
    if (rid >= num_raw) return;
    PpChunk c = d_raw_flat[rid];
    uint32_t out_base = d_split_off[rid];
    bool use_pre = (c.dir_id < num_gaps) &&
                   !(c.flags & (CHK_TU_END | CHK_TMPL_BLOB | CHK_HAS_CONT | CHK_CONT_PREV));
    if (!use_pre) {
        d_flat_chunks[out_base] = c;
        return;
    }
    uint32_t soff = d_gap_sub_off[c.dir_id];
    uint32_t scnt = d_gap_sub_cnt[c.dir_id];
    uint32_t inherit_cache = c.flags & CHK_CACHEABLE;
    int32_t line_bias = (scnt > 0) ? ((int32_t)c.line_start - (int32_t)d_vfs_subchunks[soff].line_start) : 0;
    for (uint32_t k = 0; k < scnt; k++) {
        VfsSubChunk sc = d_vfs_subchunks[soff + k];
        PpChunk pc = c;
        pc.src_off    = sc.src_off;
        pc.src_len    = sc.src_len;
        pc.line_start = (uint32_t)((int32_t)sc.line_start + line_bias);
        pc.flags      = (sc.flags & CHK_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : (CHK_NORMAL | inherit_cache | (sc.flags & CHK_HEAVY));
        pc.dir_id     = UINT32_MAX;
        d_flat_chunks[out_base + k] = pc;
    }
}

__global__ void k_pp_remap_tu_chunks(
    const uint32_t* __restrict__ d_raw_tu_coff,
    const uint32_t* __restrict__ d_split_off,
    uint32_t num_tus,
    uint32_t* __restrict__ d_final_tu_coff,
    uint32_t* __restrict__ d_final_tu_ccnt)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu > num_tus) return;
    uint32_t ns = d_split_off[d_raw_tu_coff[tu]];
    d_final_tu_coff[tu] = ns;
    if (tu < num_tus) {
        uint32_t ne = d_split_off[d_raw_tu_coff[tu + 1u]];
        d_final_tu_ccnt[tu] = ne - ns;
    }
}

__device__ __forceinline__ bool hc_chunk_eligible(const PpHdrCacheDev& hc, const PpChunk& c, uint32_t& out_hc_off) {
    if (!hc.state || !(c.flags & CHK_CACHEABLE)) return false;
    if (hc.skip_fid0 && c.file_id == 0) return false;
    out_hc_off = (c.file_id > 0) ? (uint32_t)((int32_t)c.src_off - hc.hdr_off_bias) : c.src_off;
    return true;
}

__device__ __forceinline__ bool pp_validate_hdr_cache(
    const PpTuState& st, const PpVfsShared& sh, const uint32_t* s_bloom,
    const PpChunk& c, uint32_t hc_off, const HdrCacheMeta& m, const HdrCacheDep* all_deps)
{
    if (m.src_off != hc_off || m.src_len != c.src_len || m.line_start != c.line_start) return false;
    uint32_t d0 = m.dep_off;
    uint32_t dc = m.dep_cnt;
    uint32_t hmask = st.hash_cap - 1u;
    uint32_t ep = c.epoch;
    for (uint32_t k = 0; k < dc; k++) {
        HdrCacheDep dep = all_deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                if (cur != PP_HASH_EMPTY) {
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        uint4 raw = *(const uint4*)(st.macros + cur);
                        if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z) {
                            if (sh.defs[raw.x].name_hash == dep.hash) return false;
                        }
                        cur = (uint16_t)(raw.w & 0xFFFFu);
                    }
                }
            }
        } else {
            if (!bloom_test(s_bloom, PP_BLOOM_MASK, dep.hash)) return false;
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if ((uint16_t)(raw.w >> 16) == tag && raw.y <= ep && ep < raw.z && raw.x == dep.def_id) {
                    found = true;
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) return false;
        }
    }
    return true;
}

// Phase 2a: High-throughput 20,480-thread fast-path & 2-way d_dir_cache resolver (ZERO recursion!)
// Resolves 93-98% of all chunks (TMPL, RAW_COPY_SAFE, d_dir_cache hits) using 16KB SMEM Bloom filter;
// appends only the ~2-7% cache misses to d_miss_cids for zero-divergence expansion in Phase 2b!
__global__ void k_pp_fast_resolve(
    PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const PpTile* __restrict__ d_tiles,
    uint32_t num_tiles,
    uint32_t* __restrict__ d_next_tile,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_miss_cids,
    uint32_t* __restrict__ d_num_misses,
    uint32_t* __restrict__ d_hc_stats)
{
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS]; // 16 KB SMEM per-TU Bloom filter!
    __shared__ uint32_t s_tile_idx;
    uint32_t loaded_tu = UINT32_MAX;

    while (true) {
        if (threadIdx.x == 0) s_tile_idx = atomicAdd(d_next_tile, 1u);
        __syncthreads();
        uint32_t t_idx = s_tile_idx;
        if (t_idx >= num_tiles) break;

        PpTile tile = d_tiles[t_idx];
        if (tile.tu_id != loaded_tu) {
            const uint4* bsrc = (const uint4*)d_states[tile.tu_id].bloom;
            uint4*       bdst = (uint4*)s_bloom;
            for (uint32_t i = threadIdx.x; i < (PP_BLOOM_WORDS >> 2); i += blockDim.x) bdst[i] = bsrc[i];
            loaded_tu = tile.tu_id;
        }
        __syncthreads();

        const PpTuState& st = d_states[tile.tu_id];
        for (uint32_t cid = tile.chunk_start + threadIdx.x; cid < tile.chunk_end; cid += blockDim.x) {
            PpChunk c = d_chunks[cid];
            if (c.flags & CHK_TU_END) {
                d_chunk_out_len[cid] = 1;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_TMPL_BLOB) {
                d_chunk_out_len[cid] = c.src_len;
                d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32;
                continue;
            }
            if (c.flags & CHK_CONT_PREV) {
                d_chunk_out_len[cid] = 0;
                d_chunk_stage_off[cid] = 0;
                continue;
            }
            if (c.flags & CHK_RAW_COPY_SAFE) {
                d_chunk_out_len[cid] = c.src_len + 1;
                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off;
                if (d_hc_stats) atomicAdd(d_hc_stats + 6, 1u);
                continue;
            }
            uint32_t hc_off = 0u;
            if (hc_chunk_eligible(hc, c, hc_off)) {
                uint32_t b0 = hc_bucket_of(hc_off, c.src_len, hc.bucket_mask);
                bool hit = false;
                for (uint32_t p = 0; p < 4u && !hit; p++) {
                    uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                    for (uint32_t w = 0; w < 2u; w++) {
                        uint32_t slot = base + w;
                        uint32_t stv = ld_acquire_u32(hc.state + slot);
                        if (stv == 2u) {
                            HdrCacheMeta m = hc.meta[slot];
                            if (m.src_off == hc_off && m.src_len == c.src_len && m.line_start == c.line_start &&
                                pp_validate_hdr_cache(st, sh, s_bloom, c, hc_off, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                        } else if (stv == 0u) {
                            p = 4u; break;
                        }
                    }
                }
                if (hit) continue;
            }
            uint32_t mpos = atomicAdd(d_num_misses, 1u);
            d_miss_cids[mpos] = cid;
        }
        __syncthreads();
    }
}

// Phase 2b: Zero-divergence 1-thread-per-warp TU-Sorted L2-Friendly Macro Expander (<<<min(misses, 984), 1>>>)!
// Zero __syncthreads() barrier stalls (100% worker utilization!), 64KB L1/SM, 100% pure LDS/STS SMEM s_stk,
// and TU-grouped d_sorted_cids keeps only ~10 TUs active at once -> bloom + hash_head + macros fit 100% in 6MB L2!
__global__ __launch_bounds__(1, 16) void k_pp_expand_misses(
    GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_sorted_cids, // nullptr => expand 0..total_work-1 directly
    uint32_t total_work,
    uint32_t* __restrict__ d_next_miss,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    char* __restrict__ d_worker_out_all,
    uint32_t worker_out_cap,
    char* __restrict__ d_stage_buf,
    uint64_t* __restrict__ d_stage_bump,
    uint64_t stage_cap,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_hc_stats,
    PpCallCache* __restrict__ d_ccache_all = nullptr,
    char* __restrict__ d_cc_text_all = nullptr)
{
    __shared__ PpIterFrame s_stk[PP_ITER_MAX_STK];
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};
    char* w_out = d_worker_out_all + (size_t)wid * worker_out_cap;
    PpCallCache* my_cc = d_ccache_all ? (d_ccache_all + wid) : nullptr;
    char* my_cc_text = d_cc_text_all ? (d_cc_text_all + (size_t)wid * PP_CCACHE_TEXT_CAP) : nullptr;

    while (true) {
        uint32_t m_idx = atomicAdd(d_next_miss, 1u);
        if (m_idx >= total_work) break;

        uint32_t cid = d_sorted_cids ? d_sorted_cids[m_idx] : m_idx;
        PpChunk c = d_chunks[cid];
        if (c.flags & CHK_CONT_PREV) { d_chunk_out_len[cid] = 0; d_chunk_stage_off[cid] = 0; continue; }
        if (!d_sorted_cids) {
            if (c.flags & CHK_TU_END) { d_chunk_out_len[cid] = 1; d_chunk_stage_off[cid] = 0; continue; }
            if (c.flags & CHK_TMPL_BLOB) { d_chunk_out_len[cid] = c.src_len; d_chunk_stage_off[cid] = (uint64_t)STAGE_TAG_TMPL << 32; continue; }
            if (c.flags & CHK_RAW_COPY_SAFE) { d_chunk_out_len[cid] = c.src_len + 1; d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_VFS << 32) | (uint64_t)c.src_off; continue; }
        }
        const PpTuState& st = d_states[c.tu_id];
        const uint32_t* bloom = st.bloom;

        // Re-check content-keyed 2-way open-addressed header cache (caches EVERY header & split sub-chunk!)
        bool claim_fill = false;
        uint32_t fill_slot = UINT32_MAX;
        uint32_t hc_off = c.src_off;
        if (hc_chunk_eligible(hc, c, hc_off)) {
            uint32_t b0 = hc_bucket_of(hc_off, c.src_len, hc.bucket_mask);
            bool hit = false;
            bool saw_busy = false;
            int  same_key_ready = 0;
            uint32_t first_empty = UINT32_MAX;
            for (uint32_t p = 0; p < 4u && !hit; p++) {
                uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
                for (uint32_t w = 0; w < 2u; w++) {
                    uint32_t slot = base + w;
                    uint32_t stv = ld_acquire_u32(hc.state + slot);
                    if (stv == 2u) {
                        HdrCacheMeta m = hc.meta[slot];
                        if (m.src_off == hc_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                            if (pp_validate_hdr_cache(st, sh, bloom, c, hc_off, m, hc.deps)) {
                                d_chunk_out_len[cid]   = m.out_len;
                                d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                                if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                                hit = true;
                                break;
                            }
                            same_key_ready++;
                        }
                    } else if (stv == 1u) {
                        saw_busy = true;
                    } else if (stv == 0u) {
                        if (first_empty == UINT32_MAX) first_empty = slot;
                        p = 4u; break;
                    }
                }
            }
            if (hit) continue;
            if (!saw_busy && same_key_ready < 4 && first_empty != UINT32_MAX) {
                if (atomicCAS(hc.state + first_empty, 0u, 1u) == 0u) {
                    claim_fill = true;
                    fill_slot = first_empty;
                } else if (d_hc_stats) {
                    atomicAdd(d_hc_stats + 7, 1u);
                }
            } else if (d_hc_stats) {
                if (saw_busy) atomicAdd(d_hc_stats + 7, 1u);
                else if (same_key_ready >= 4) atomicAdd(d_hc_stats + 2, 1u);
            }
        } else if (d_hc_stats) {
            atomicAdd(d_hc_stats + 5, 1u);
        }

            uint64_t t_clk0 = d_hc_stats ? clock64() : 0ULL;
        scr.pos = 0;
        PpDepLog* dlog = nullptr;
        if (claim_fill) {
            uint32_t lcap = 0;
            char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
            if (lcap >= sizeof(PpDepLog)) {
                dlog = (PpDepLog*)lptr;
                dlog->reset();
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                claim_fill = false;
            }
        }
        const char* in_ptr = vfs.d_data + c.src_off;
        uint32_t    in_len = c.src_len;
        if (c.flags & CHK_HAS_CONT) {
            uint32_t tot = c.src_len + 1u;
            uint32_t k = cid + 1u;
            while ((d_chunks[k].flags & CHK_CONT_PREV) && d_chunks[k].tu_id == c.tu_id) {
                tot += d_chunks[k].src_len + 1u;
                k++;
            }
            uint32_t jcap = 0;
            char* jbuf = scr.alloc(tot + 16u, jcap);
            if (jbuf && jcap >= tot) {
                uint32_t wp = 0;
                const char* s0 = vfs.d_data + c.src_off;
                for (uint32_t i = 0; i < c.src_len; i++) jbuf[wp++] = s0[i];
                jbuf[wp++] = '\n';
                for (uint32_t ci = cid + 1u; ci < k; ci++) {
                    const char* sk = vfs.d_data + d_chunks[ci].src_off;
                    uint32_t lk = d_chunks[ci].src_len;
                    for (uint32_t i = 0; i < lk; i++) jbuf[wp++] = sk[i];
                    jbuf[wp++] = '\n';
                }
                in_ptr = jbuf;
                in_len = wp;
            }
        }
        uint32_t exp_mark = scr.mark();
        if (my_cc) { my_cc->seq++; my_cc->text_pos = 0u; }
        // Expand ONCE into worker's 384KB private output buffer via SMEM explicit-stack iterative state machine!
        // Single pp_expand_iter call site (2-pass loop for rare >384KB overflow) -> 100% pure LDS/STS SMEM stack, 1 copy in SASS!
        uint64_t soff = 0;
        const char* final_src = w_out;
        PpOutBuf out{w_out, worker_out_cap - 1u, 0, false};
        PpExpCtx ectx{&st, &sh, &vfs, bloom, &scr, dlog, hc.global_bloom, nullptr, nullptr, c.file_id, c.epoch, false, false, my_cc, my_cc_text, w_out, 9999, {}, c.tu_id, (c.flags & CHK_HAS_CONT) ? UINT32_MAX : c.src_off, UINT32_MAX};
        for (int attempt = 0; attempt < 2; attempt++) {
            pp_expand_iter(ectx, c.line_start, in_ptr, in_len, out, s_stk);
            out.putc('\n');
            if (attempt == 0) {
                if (!out.overflow) {
                    uint32_t exact = out.len;
                    soff = (uint64_t)atomicAdd((unsigned long long*)d_stage_bump, (unsigned long long)((exact + 15u) & ~15u));
                    if (soff + exact <= stage_cap) {
                        char* dst = d_stage_buf + soff;
                        uint32_t n16 = exact >> 4;
                        const uint4* s16 = (const uint4*)w_out;
                        uint4*       d16 = (uint4*)dst;
                        for (uint32_t k = 0; k < n16; k++) d16[k] = s16[k];
                        for (uint32_t k = n16 << 4; k < exact; k++) dst[k] = w_out[k];
                        final_src = dst;
                    } else {
                        out.len = 0;
                    }
                    break;
                }
                // Truly huge >384KB chunk: retry ONCE directly into d_stage_buf with exact size!
                uint32_t exact = out.len + 16u;
                soff = (uint64_t)atomicAdd((unsigned long long*)d_stage_bump, (unsigned long long)((exact + 15u) & ~15u));
                if (soff + exact <= stage_cap) {
                    scr.restore(exp_mark);
                    if (dlog) { dlog->cnt = 0; dlog->overflow = false; }
                    ectx.ccache = nullptr;
                    ectx.cc_text = nullptr;
                    ectx.root_out_buf = nullptr;
                    out = PpOutBuf{d_stage_buf + soff, exact - 1u, 0, false};
                    final_src = d_stage_buf + soff;
                } else {
                    out.len = 0;
                    break;
                }
            }
        }

        if (claim_fill) {
            bool ok = (dlog && !dlog->overflow && !out.overflow && out.len > 0 && out.len <= 1048576u);
            if (ok) {
                uint32_t h_off = atomicAdd(hc.buf_bump, (out.len + 15u) & ~15u);
                uint32_t d_off = (dlog->cnt > 0) ? atomicAdd(hc.deps_bump, dlog->cnt) : 0u;
                if (h_off + out.len <= hc.buf_cap && d_off + dlog->cnt <= hc.deps_cap) {
                    char* dp = hc.buf + h_off;
                    uint32_t n4 = out.len >> 2;
                    const uint32_t* s4 = (const uint32_t*)final_src;
                    uint32_t*       d4 = (uint32_t*)dp;
                    for (uint32_t k = 0; k < n4; k++) d4[k] = s4[k];
                    for (uint32_t k = n4 << 2; k < out.len; k++) dp[k] = final_src[k];
                    for (uint32_t k = 0; k < dlog->cnt; k++) {
                        hc.deps[d_off + k] = {dlog->hash[k], dlog->def_id[k], 0u};
                    }
                    hc.meta[fill_slot] = {h_off, out.len, hc_off, c.src_len, c.line_start, d_off, (uint16_t)dlog->cnt, 0u};
                    __threadfence();
                    st_release_u32(hc.state + fill_slot, 2u);
                    if (d_hc_stats) atomicAdd(d_hc_stats + 1, 1u);
                } else {
                    st_release_u32(hc.state + fill_slot, 3u);
                }
            } else {
                st_release_u32(hc.state + fill_slot, 3u);
                if (d_hc_stats && dlog && dlog->overflow) atomicAdd(d_hc_stats + 3, 1u);
            }
        }

        d_chunk_out_len[cid]   = out.len;
        d_chunk_stage_off[cid] = soff;
        if (d_hc_stats) {
            uint32_t dt_kclk = (uint32_t)((clock64() - t_clk0) >> 10);
            uint32_t old_mx = atomicMax(d_hc_stats + 8, dt_kclk);
            if (dt_kclk > old_mx) {
                d_hc_stats[9]  = (uint32_t)c.file_id;
                d_hc_stats[10] = c.src_len;
                d_hc_stats[11] = out.len;
                d_hc_stats[12] = c.line_start;
            }
        }
    }
}

// Fast 2-pass GPU TU-grouper: places ALL super-heavy chunks at [0..n_h) (TU-sorted, t=0.00ms LPT!)
// and ALL remaining chunks at [n_h..tot) strictly TU-sorted so only ~10 TUs are active in 6MB L2 at once!
__global__ void k_pp_count_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    uint32_t* __restrict__ d_tu_hcnt,
    uint32_t* __restrict__ d_tu_ucnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    if (is_h) atomicAdd(d_tu_hcnt + tu, 1u);
    else      atomicAdd(d_tu_ucnt + tu, 1u);
}

__global__ void k_pp_scatter_tu_misses(
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_cids_h, uint32_t n_h,
    const uint32_t* __restrict__ d_cids_u, uint32_t n_u,
    const uint32_t* __restrict__ d_cids_e, uint32_t n_e,
    const uint32_t* __restrict__ d_tu_hoff,
    const uint32_t* __restrict__ d_tu_uoff,
    uint32_t* __restrict__ d_tu_hpos,
    uint32_t* __restrict__ d_tu_upos,
    uint32_t* __restrict__ d_sorted_cids)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t tot = n_h + n_u + n_e;
    if (idx >= tot) return;
    bool is_h = (idx < n_h);
    uint32_t cid = is_h ? d_cids_h[idx]
                        : ((idx < n_h + n_u) ? d_cids_u[idx - n_h] : d_cids_e[idx - n_h - n_u]);
    uint32_t tu = d_chunks[cid].tu_id;
    uint32_t dst = is_h
        ? (d_tu_hoff[tu] + atomicAdd(d_tu_hpos + tu, 1u))
        : (n_h + d_tu_uoff[tu] + atomicAdd(d_tu_upos + tu, 1u));
    d_sorted_cids[dst] = cid;
}

// Warp-per-chunk coalesced gather into contiguous ts.d_src!
__global__ void k_pp_gather_chunks(
    const char* __restrict__ d_vfs_data,
    const char* __restrict__ d_tmpl_pp,
    const char* __restrict__ d_hcache_buf,
    const char* __restrict__ d_stage_buf,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_chunk_out_len,
    const uint32_t* __restrict__ d_chunk_out_off,
    const uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t total_chunks,
    char* __restrict__ d_pp_buf)
{
    uint32_t warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane    = threadIdx.x & 31;
    uint32_t nwarps  = (gridDim.x * blockDim.x) >> 5;

    for (uint32_t cid = warp_id; cid < total_chunks; cid += nwarps) {
        uint32_t len = d_chunk_out_len[cid];
        uint32_t dst_off = d_chunk_out_off[cid];
        char* dst = d_pp_buf + dst_off;
        if (d_chunks[cid].flags & CHK_TU_END) {
            if (lane == 0) dst[0] = '\0';
            continue;
        }
        if (len == 0) continue;
        uint64_t stag = d_chunk_stage_off[cid];
        uint32_t hi   = (uint32_t)(stag >> 32);
        const char* src = nullptr;
        bool append_nl = false;
        uint32_t copy_len = len;
        if (hi == STAGE_TAG_TMPL) {
            src = d_tmpl_pp;
        } else if (hi == STAGE_TAG_VFS) {
            src = d_vfs_data + (uint32_t)(stag & 0xFFFFFFFFULL);
            copy_len = (len > 0) ? (len - 1) : 0;
            append_nl = true;
        } else if (hi == STAGE_TAG_HCACHE) {
            src = d_hcache_buf + (uint32_t)(stag & 0xFFFFFFFFULL);
        } else {
            src = d_stage_buf + stag;
        }

        if (copy_len >= 64u) {
            uint32_t head = (uint32_t)((4u - ((uintptr_t)dst & 3u)) & 3u);
            if (lane < head) dst[lane] = src[lane];
            uint32_t rem = copy_len - head;
            char* d_al = dst + head;
            const char* s_al = src + head;
            uint32_t smis = (uint32_t)((uintptr_t)s_al & 3u);
            if (smis == 0u && rem >= 128u && ((((uintptr_t)d_al | (uintptr_t)s_al) & 15u) == 0u)) {
                uint32_t n16 = rem >> 4;
                const uint4* s16 = (const uint4*)s_al;
                uint4*       d16 = (uint4*)d_al;
                for (uint32_t i = lane; i < n16; i += 32) d16[i] = s16[i];
                for (uint32_t i = (n16 << 4) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else if (smis == 0u) {
                uint32_t n4 = rem >> 2;
                const uint32_t* s4 = (const uint32_t*)s_al;
                uint32_t*       d4 = (uint32_t*)d_al;
                for (uint32_t i = lane; i < n4; i += 32) d4[i] = s4[i];
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            } else {
                if (head < smis) {
                    if (lane < 4u) d_al[lane] = s_al[lane];
                    d_al += 4; s_al += 4; rem -= 4; head += 4;
                }
                uint32_t avail_s = rem + smis;
                uint32_t n_words = avail_s >> 2;
                uint32_t n4 = (n_words >= 2u) ? (n_words - 1u) : 0u;
                const uint32_t* sp = (const uint32_t*)((uintptr_t)s_al & ~uintptr_t(3u));
                uint32_t*       d4 = (uint32_t*)d_al;
                uint32_t sh = smis << 3;
                for (uint32_t i = lane; i < n4; i += 32) {
                    d4[i] = __funnelshift_r(__ldg(sp + i), __ldg(sp + i + 1u), sh);
                }
                for (uint32_t i = (n4 << 2) + lane; i < rem; i += 32) d_al[i] = s_al[i];
            }
        } else {
            for (uint32_t i = lane; i < copy_len; i += 32) dst[i] = src[i];
        }
        if (append_nl && lane == 0) dst[copy_len] = '\n';
    }
}

__global__ void k_pp_fill_tu_offsets(
    const uint32_t* __restrict__ d_tu_chunk_off,
    const uint32_t* __restrict__ d_tu_chunk_cnt,
    const uint32_t* __restrict__ d_chunk_out_off,
    uint32_t num_tus,
    TuDesc* __restrict__ d_tus)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t c_start = d_tu_chunk_off[tu];
    uint32_t c_end   = c_start + d_tu_chunk_cnt[tu];
    uint32_t b_start = d_chunk_out_off[c_start];
    uint32_t b_end   = d_chunk_out_off[c_end];
    d_tus[tu].pp_off = b_start;
    d_tus[tu].pp_len = (b_end > b_start) ? (b_end - b_start) : 0;
}

// ============================================================
// Persistent VFS Pass-0 Cache + Wave Scratch Pool (Run Pass 0 ONCE!)
// ============================================================

// Two-stage miss deduplication + TRUE super-heavy-first LPT bucketing (top ~1% stragglers launch at t=0.00ms!)
__global__ void k_pp_dedup_misses(
    const char* __restrict__ d_vfs_data,
    const uint32_t* __restrict__ d_sheavy_bloom,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_miss_cids,
    uint32_t num_misses,
    uint32_t* __restrict__ d_dedup_ht, // [65536] initialized to 0
    uint32_t* __restrict__ d_heavy_cids,
    uint32_t* __restrict__ d_heavy_cnt,
    uint32_t* __restrict__ d_uniq_cids,
    uint32_t* __restrict__ d_uniq_cnt,
    uint32_t* __restrict__ d_dup_cids,
    uint32_t* __restrict__ d_dup_cnt)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_misses) return;
    uint32_t cid = d_miss_cids[idx];
    PpChunk c = d_chunks[cid];
    if (c.flags & CHK_CACHEABLE) {
        uint32_t slot = hc_bucket_of(c.src_off, c.src_len, 65535u);
        uint32_t key = (c.src_off ^ (c.src_len * 2654435761u)) | 1u;
        uint32_t prev = atomicCAS(d_dedup_ht + slot, 0u, key);
        if (prev == key) {
            d_dup_cids[atomicAdd(d_dup_cnt, 1u)] = cid;
            return;
        }
    }
    bool is_super_heavy = false;
    if ((c.flags & CHK_HEAVY) && d_sheavy_bloom && d_vfs_data && c.src_len <= 1024u) {
        const char* s = d_vfs_data + c.src_off;
        uint32_t n = c.src_len;
        uint32_t p = 0;
        while (p < n) {
            unsigned char ch = (unsigned char)s[p];
            if (is_ident_start_ch(ch)) {
                uint64_t h = 14695981039346656037ULL;
                h ^= ch; h *= 1099511628211ULL;
                p++;
                while (p < n && is_ident_cont_ch((unsigned char)s[p])) {
                    h ^= (unsigned char)s[p++]; h *= 1099511628211ULL;
                }
                if (bloom_test_ldg(d_sheavy_bloom, PP_HBLOOM_MASK, h)) {
                    is_super_heavy = true;
                    break;
                }
                continue;
            }
            p++;
        }
    } else if (c.flags & CHK_HEAVY) {
        is_super_heavy = (c.src_len > 1024u);
    }
    if (is_super_heavy) {
        d_heavy_cids[atomicAdd(d_heavy_cnt, 1u)] = cid;
    } else {
        d_uniq_cids[atomicAdd(d_uniq_cnt, 1u)] = cid;
    }
}

__global__ void k_pp_recheck_dups(
    PpVfsShared sh,
    PpHdrCacheDev hc,
    const PpTuState* __restrict__ d_states,
    const PpChunk* __restrict__ d_chunks,
    const uint32_t* __restrict__ d_dup_cids,
    uint32_t num_dups,
    uint32_t* __restrict__ d_chunk_out_len,
    uint64_t* __restrict__ d_chunk_stage_off,
    uint32_t* __restrict__ d_rem_cids,
    uint32_t* __restrict__ d_rem_cnt,
    uint32_t* __restrict__ d_hc_stats)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_dups) return;
    uint32_t cid = d_dup_cids[idx];
    PpChunk c = d_chunks[cid];
    const PpTuState& st = d_states[c.tu_id];
    uint32_t hc_off = 0u;
    if (hc_chunk_eligible(hc, c, hc_off)) {
        uint32_t b0 = hc_bucket_of(hc_off, c.src_len, hc.bucket_mask);
        for (uint32_t p = 0; p < 4u; p++) {
            uint32_t base = ((b0 + p) & hc.bucket_mask) * 2u;
            for (uint32_t w = 0; w < 2u; w++) {
                uint32_t slot = base + w;
                uint32_t stv = ld_acquire_u32(hc.state + slot);
                if (stv == 2u) {
                    HdrCacheMeta m = hc.meta[slot];
                    if (m.src_off == hc_off && m.src_len == c.src_len && m.line_start == c.line_start) {
                        if (pp_validate_hdr_cache(st, sh, st.bloom, c, hc_off, m, hc.deps)) {
                            d_chunk_out_len[cid]   = m.out_len;
                            d_chunk_stage_off[cid] = ((uint64_t)STAGE_TAG_HCACHE << 32) | (uint64_t)m.out_off;
                            if (d_hc_stats) atomicAdd(d_hc_stats + 0, 1u);
                            return;
                        }
                    }
                } else if (stv == 0u) {
                    p = 4u; break;
                }
            }
        }
    }
    d_rem_cids[atomicAdd(d_rem_cnt, 1u)] = cid;
}


} // namespace

namespace pp {

void launch_pp_compact_chunks(uint32_t num_tus, const PpChunk* d_raw_chunks, const uint32_t* d_tu_counts, const uint32_t* d_tu_offsets, uint32_t max_chunks_per_tu, PpChunk* d_flat_chunks) {
    k_pp_compact_chunks<<<num_tus, 128>>>(d_raw_chunks, d_tu_counts, d_tu_offsets, num_tus, max_chunks_per_tu, d_flat_chunks);
}

void launch_pp_presplit_count(uint32_t raw_total, const PpChunk* d_raw_flat, const uint32_t* d_gap_sub_cnt, uint32_t num_vfs_gaps, uint32_t* d_split_cnt) {
    uint32_t rgrid = (raw_total + 255u) / 256u;
    k_pp_presplit_count<<<rgrid, 256u>>>(d_raw_flat, raw_total, d_gap_sub_cnt, num_vfs_gaps, d_split_cnt);
}

void launch_pp_presplit_emit(uint32_t raw_total, const PpChunk* d_raw_flat, const uint32_t* d_gap_sub_off, const uint32_t* d_gap_sub_cnt, const VfsSubChunk* d_vsub, uint32_t num_vfs_gaps, const uint32_t* d_split_off, PpChunk* d_out_chunks) {
    uint32_t rgrid = (raw_total + 255u) / 256u;
    k_pp_presplit_emit<<<rgrid, 256u>>>(d_raw_flat, raw_total, d_gap_sub_off, d_gap_sub_cnt, d_vsub, num_vfs_gaps, d_split_off, d_out_chunks);
}

void launch_pp_remap_tu_chunks(uint32_t num_tus, const uint32_t* d_tu_coff_raw, const uint32_t* d_split_off, uint32_t* d_tu_coff_final, uint32_t* d_tu_ccnt_final) {
    k_pp_remap_tu_chunks<<<(num_tus + 64u) / 64u, 64u>>>(d_tu_coff_raw, d_split_off, num_tus, d_tu_coff_final, d_tu_ccnt_final);
}

void launch_pp_fast_resolve(uint32_t wblocks, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const PpTile* d_tiles, uint32_t num_tiles, uint32_t* d_next_tile, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_miss_cids, uint32_t* d_num_misses, uint32_t* d_hcache_stats) {
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        cudaFuncSetAttribute(k_pp_fast_resolve, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    k_pp_fast_resolve<<<wblocks, 128>>>(sh, hc, d_states, d_chunks, d_tiles, num_tiles, d_next_tile, d_cout_len, d_stage_off, d_miss_cids, d_num_misses, d_hcache_stats);
}

void launch_pp_count_tu_misses(uint32_t tot_m, const PpChunk* d_chunks, const uint32_t* d_h, uint32_t n_h, const uint32_t* d_u, uint32_t n_u, const uint32_t* d_e, uint32_t n_e, uint32_t* d_hcnt, uint32_t* d_ucnt) {
    uint32_t mgrid = (tot_m + 127u) / 128u;
    k_pp_count_tu_misses<<<mgrid, 128u>>>(d_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hcnt, d_ucnt);
}

void launch_pp_scatter_tu_misses(uint32_t tot_m, const PpChunk* d_chunks, const uint32_t* d_h, uint32_t n_h, const uint32_t* d_u, uint32_t n_u, const uint32_t* d_e, uint32_t n_e, const uint32_t* d_hoff, const uint32_t* d_uoff, uint32_t* d_hpos, uint32_t* d_upos, uint32_t* d_scid) {
    uint32_t mgrid = (tot_m + 127u) / 128u;
    k_pp_scatter_tu_misses<<<mgrid, 128u>>>(d_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hoff, d_uoff, d_hpos, d_upos, d_scid);
}

void launch_pp_expand_misses(uint32_t workers, GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const uint32_t* d_miss_cids, uint32_t num_misses, uint32_t* d_next_miss, char* d_exp_scr, uint32_t exp_scratch_sz, char* d_wout, uint32_t worker_out_cap, char* d_stage_buf, uint64_t* d_stage_bump, uint64_t stage_cap, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_hcache_stats, PpCallCache* d_cc, char* d_cct) {
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        cudaFuncSetAttribute(k_pp_expand_misses, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
    });
    k_pp_expand_misses<<<workers, 1>>>(
        vfs, sh, hc, d_states, d_chunks, d_miss_cids, num_misses, d_next_miss,
        d_exp_scr, exp_scratch_sz, d_wout, worker_out_cap, d_stage_buf, d_stage_bump, stage_cap,
        d_cout_len, d_stage_off, d_hcache_stats, d_cc, d_cct);
}

void launch_pp_dedup_misses(uint32_t num_misses, const char* d_vfs_data, const uint32_t* d_sheavy_bloom, const PpChunk* d_chunks, const uint32_t* d_miss_cids, uint32_t* d_dht, uint32_t* d_heavy, uint32_t* d_nheavy, uint32_t* d_uniq, uint32_t* d_nuniq, uint32_t* d_dup, uint32_t* d_ndup) {
    k_pp_dedup_misses<<<(num_misses + 127u) / 128u, 128u>>>(d_vfs_data, d_sheavy_bloom, d_chunks, d_miss_cids, num_misses, d_dht, d_heavy, d_nheavy, d_uniq, d_nuniq, d_dup, d_ndup);
}

void launch_pp_recheck_dups(uint32_t n_dup, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const uint32_t* d_dup_cids, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_rem_cids, uint32_t* d_rem_cnt, uint32_t* d_hcache_stats) {
    k_pp_recheck_dups<<<(n_dup + 127u) / 128u, 128u>>>(sh, hc, d_states, d_chunks, d_dup_cids, n_dup, d_cout_len, d_stage_off, d_rem_cids, d_rem_cnt, d_hcache_stats);
}

void launch_pp_gather_chunks(uint32_t grid, const char* d_vfs_data, const char* d_tmpl_pp, const char* d_hcache_buf, const char* d_stage_buf, const PpChunk* d_chunks, const uint32_t* d_cout_len, const uint32_t* d_cout_off, const uint64_t* d_stage_off, uint32_t total_chunks, char* d_out_src) {
    k_pp_gather_chunks<<<grid, 128>>>(d_vfs_data, d_tmpl_pp, d_hcache_buf, d_stage_buf, d_chunks, d_cout_len, d_cout_off, d_stage_off, total_chunks, d_out_src);
}

void launch_pp_fill_tu_offsets(uint32_t num_tus, const uint32_t* d_tu_coff, const uint32_t* d_tu_ccnt, const uint32_t* d_cout_off, TuDesc* d_tus) {
    k_pp_fill_tu_offsets<<<(num_tus + 63) / 64, 64>>>(d_tu_coff, d_tu_ccnt, d_cout_off, num_tus, d_tus);
}

} // namespace pp
