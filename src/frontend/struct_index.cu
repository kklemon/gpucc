#include "frontend/struct_index.hpp"
#include "core/dev_utils.cuh"
#include "core/gpu_primitives.hpp"
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

// ============================================================
// Vectorized 2-Pass Data-Parallel GPU Structural Indexer
// ============================================================
static constexpr uint32_t IDX_THREADS = 256;
static constexpr uint32_t IDX_EPT     = 16;
static constexpr uint32_t IDX_TILE    = IDX_THREADS * IDX_EPT; // 4096 tokens/block

namespace {

__global__ void k_idx_block_reduce(
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    int32_t* __restrict__ d_blk_delta,
    uint32_t* __restrict__ d_blk_bcnt,
    uint32_t* __restrict__ d_eof_idx,
    uint32_t* __restrict__ d_num_eofs,
    uint32_t eof_cap)
{
    using BlockReduceI = cub::BlockReduce<int32_t, IDX_THREADS>;
    using BlockReduceU = cub::BlockReduce<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockReduceI::TempStorage ri;
        typename BlockReduceU::TempStorage ru;
    } s_tmp;

    uint32_t bid = blockIdx.x;
    uint32_t base = bid * IDX_TILE + threadIdx.x * IDX_EPT;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;

    if (base + IDX_EPT <= total_tokens) {
        uint4 v = *(const uint4*)(d_kind + base);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) {
                    uint32_t pos = atomicAdd(d_num_eofs, 1u);
                    if (pos < eof_cap) d_eof_idx[pos] = base + wi * 4u + (uint32_t)b;
                }
            }
        }
    } else if (base < total_tokens) {
        uint32_t lim = total_tokens - base;
        for (uint32_t b = 0; b < lim; b++) {
            uint8_t k = d_kind[base + b];
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) {
                uint32_t pos = atomicAdd(d_num_eofs, 1u);
                if (pos < eof_cap) d_eof_idx[pos] = base + b;
            }
        }
    }

    int32_t blk_delta = BlockReduceI(s_tmp.ri).Sum(my_delta);
    __syncthreads();
    uint32_t blk_bcnt = BlockReduceU(s_tmp.ru).Sum(my_bcnt);
    if (threadIdx.x == 0) {
        d_blk_delta[bid] = blk_delta;
        d_blk_bcnt[bid]  = blk_bcnt;
    }
}

__global__ void k_idx_fill_tu_and_base_depth(
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t num_tus,
    uint32_t total_tokens,
    const uint8_t* __restrict__ d_kind,
    const int32_t* __restrict__ d_blk_delta_pre,
    TuDesc* __restrict__ d_tus,
    int32_t* __restrict__ d_tu_base_depth)
{
    uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tus) return;
    uint32_t start = (t == 0) ? 0u : (d_eof_idx[t - 1u] + 1u);
    uint32_t end   = d_eof_idx[t];
    d_tus[t].tok_start = start;
    d_tus[t].tok_count = (end >= start) ? (end - start + 1u) : 0u;

    int32_t d = 0;
    if (start < total_tokens) {
        uint32_t bid = start >> 12;
        d = d_blk_delta_pre[bid];
        uint32_t b0 = bid << 12;
        for (uint32_t i = b0; i < start; i++) {
            uint8_t k = d_kind[i];
            if (k == TK_LBRACE) d++;
            else if (k == TK_RBRACE) d--;
        }
    }
    d_tu_base_depth[t] = d;
}

template <typename KeyT>
__global__ void k_idx_fused_emit(
    const uint8_t* __restrict__ d_kind,
    uint32_t total_tokens,
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t total_eofs,
    uint32_t num_tus,
    const int32_t* __restrict__ d_blk_delta_pre,
    const uint32_t* __restrict__ d_blk_bcnt_pre,
    const int32_t* __restrict__ d_tu_base_depth,
    int32_t* __restrict__ d_depth,
    uint32_t* __restrict__ d_match,
    KeyT* __restrict__ d_keys_in,
    uint32_t* __restrict__ d_vals_in)
{
    using BlockScanI = cub::BlockScan<int32_t, IDX_THREADS>;
    using BlockScanU = cub::BlockScan<uint32_t, IDX_THREADS>;
    __shared__ union {
        typename BlockScanI::TempStorage si;
        typename BlockScanU::TempStorage su;
    } s_tmp;
    __shared__ int32_t  s_depth[IDX_TILE];
    __shared__ uint32_t s_tu0;
    __shared__ uint32_t s_has_eof;
    __shared__ int32_t  s_blk_d0;
    __shared__ uint32_t s_blk_b0;
    __shared__ int32_t  s_tu_bdepth0;

    uint32_t bid = blockIdx.x;
    uint32_t block_base = bid * IDX_TILE;
    if (block_base >= total_tokens) return;
    uint32_t block_end = block_base + IDX_TILE;
    if (block_end > total_tokens) block_end = total_tokens;
    uint32_t block_len = block_end - block_base;

    if (threadIdx.x == 0) {
        uint32_t lo = 0, hi = total_eofs;
        while (lo < hi) {
            uint32_t mid = (lo + hi) >> 1;
            if (d_eof_idx[mid] < block_base) lo = mid + 1u;
            else hi = mid;
        }
        s_tu0 = lo;
        s_has_eof = (lo < total_eofs && d_eof_idx[lo] < block_end) ? 1u : 0u;
        s_blk_d0 = d_blk_delta_pre[bid];
        s_blk_b0 = d_blk_bcnt_pre[bid];
        s_tu_bdepth0 = (lo < num_tus) ? d_tu_base_depth[lo] : 0;
    }
    __syncthreads();

    uint32_t tbase = block_base + threadIdx.x * IDX_EPT;
    uint8_t  ks[IDX_EPT];
    uint32_t tcnt = 0;
    int32_t  my_delta = 0;
    uint32_t my_bcnt  = 0;
    uint32_t my_eofs  = 0;

    if (tbase + IDX_EPT <= total_tokens) {
        tcnt = IDX_EPT;
        uint4 v = *(const uint4*)(d_kind + tbase);
        uint32_t w[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int wi = 0; wi < 4; wi++) {
            uint32_t word = w[wi];
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                uint8_t k = (uint8_t)(word >> (b * 8));
                ks[wi * 4 + b] = k;
                if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
                else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
                else if (k == TK_EOF) { my_eofs++; }
            }
        }
    } else if (tbase < total_tokens) {
        tcnt = total_tokens - tbase;
        for (uint32_t b = 0; b < tcnt; b++) {
            uint8_t k = d_kind[tbase + b];
            ks[b] = k;
            if (k == TK_LBRACE) { my_delta++; my_bcnt++; }
            else if (k == TK_RBRACE) { my_delta--; my_bcnt++; }
            else if (k == TK_EOF) { my_eofs++; }
        }
    }

    int32_t  t_d_off = 0;
    uint32_t t_b_off = 0;
    uint32_t t_e_off = 0;
    BlockScanI(s_tmp.si).ExclusiveSum(my_delta, t_d_off);
    __syncthreads();
    BlockScanU(s_tmp.su).ExclusiveSum(my_bcnt, t_b_off);
    if (s_has_eof) {
        __syncthreads();
        BlockScanU(s_tmp.su).ExclusiveSum(my_eofs, t_e_off);
    }

    int32_t  raw_d = s_blk_d0 + t_d_off;
    uint32_t bpos  = s_blk_b0 + t_b_off;
    uint32_t cur_tu = s_tu0 + t_e_off;
    int32_t  tu_bd  = s_has_eof ? ((cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0) : s_tu_bdepth0;
    uint32_t lbase  = threadIdx.x * IDX_EPT;

    for (uint32_t b = 0; b < tcnt; b++) {
        uint8_t k = ks[b];
        int32_t norm_d = raw_d - tu_bd;
        s_depth[lbase + b] = norm_d;
        if (k == TK_LBRACE || k == TK_RBRACE) {
            int32_t kd = (k == TK_RBRACE) ? (norm_d - 1) : norm_d;
            if (kd < 0) kd = 0;
            if constexpr (sizeof(KeyT) == 4) {
                d_keys_in[bpos] = ((uint32_t)cur_tu << 16) | ((uint32_t)kd & 0xFFFFu);
            } else {
                d_keys_in[bpos] = ((uint64_t)cur_tu << 24) | (uint64_t)(uint32_t)kd;
            }
            d_vals_in[bpos] = tbase + b;
            bpos++;
            raw_d += (k == TK_LBRACE) ? 1 : -1;
        } else if (k == TK_EOF && s_has_eof) {
            cur_tu++;
            tu_bd = (cur_tu < num_tus) ? d_tu_base_depth[cur_tu] : 0;
        }
    }
    __syncthreads();

    uint32_t n4 = block_len >> 2;
    const int4* sd4 = (const int4*)s_depth;
    int4*       gd4 = (int4*)(d_depth + block_base);
    uint4*      gm4 = (uint4*)(d_match + block_base);
    uint4       ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = threadIdx.x; i < n4; i += IDX_THREADS) {
        gd4[i] = sd4[i];
        gm4[i] = ff4;
    }
    for (uint32_t i = (n4 << 2) + threadIdx.x; i < block_len; i += IDX_THREADS) {
        d_depth[block_base + i] = s_depth[i];
        d_match[block_base + i] = UINT32_MAX;
    }
}

template <typename KeyT>
__global__ void k_link_matched_braces(
    const KeyT* __restrict__ d_sorted_keys,
    const uint32_t* __restrict__ d_sorted_vals,
    uint32_t num_braces,
    const uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_match)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 >= num_braces) return;
    if (d_sorted_keys[i] == d_sorted_keys[i + 1]) {
        uint32_t a = d_sorted_vals[i];
        uint32_t b = d_sorted_vals[i + 1];
        if (d_kind[a] == TK_LBRACE && d_kind[b] == TK_RBRACE) {
            d_match[a] = b;
            d_match[b] = a;
        }
    }
}

__global__ void k_idx_check_unmatched_braces(
    const uint32_t* __restrict__ d_brace_toks,
    uint32_t num_braces,
    const uint8_t* __restrict__ d_kind,
    const uint32_t* __restrict__ d_match,
    const uint32_t* __restrict__ d_eof_idx,
    uint32_t total_eofs,
    uint32_t num_tus,
    uint32_t* __restrict__ d_tu_bad_brace)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_braces) return;
    uint32_t g = d_brace_toks[i];
    if (d_match[g] != UINT32_MAX) return; // 100% happy-path fast exit!

    // Cold error path: find owning TU via binary search over sorted TK_EOF indices
    uint32_t lo = 0u, hi = total_eofs;
    while (lo < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (d_eof_idx[mid] < g) lo = mid + 1u;
        else hi = mid;
    }
    if (lo >= num_tus) return;
    if (d_kind[g] == TK_RBRACE) {
        atomicMin(&d_tu_bad_brace[lo], g);
    } else {
        atomicMin(&d_tu_bad_brace[num_tus + lo], g);
    }
}

__global__ void k_idx_emit_brace_diags(
    const uint32_t* __restrict__ d_tu_bad_brace,
    uint32_t num_tus,
    const TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_off,
    uint32_t total_tokens,
    GpuDiagArena diag)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    uint32_t rb = d_tu_bad_brace[tu];
    uint32_t lb = d_tu_bad_brace[num_tus + tu];
    if (rb == UINT32_MAX && lb == UINT32_MAX) return;

    if (rb != UINT32_MAX && rb < total_tokens) {
        diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_BRACE,
                      d_off[rb], 1u,
                      "expected identifier or '(' before '}' token: extraneous closing brace");
    } else if (lb != UINT32_MAX) {
        uint32_t ts_s = d_tus[tu].tok_start;
        uint32_t ts_c = d_tus[tu].tok_count;
        uint32_t eof_g = (ts_c > 0u && ts_s + ts_c - 1u < total_tokens) ? (ts_s + ts_c - 1u) : lb;
        uint32_t eof_off = (eof_g < total_tokens) ? d_off[eof_g] : 0u;
        diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_BRACE,
                      eof_off, 1u,
                      "expected '}' at end of input");
    }
}

struct GpuIdxCache {
    DevBuf blk_delta, blk_delta_pre, blk_bcnt, blk_bcnt_pre;
    DevBuf eof_raw, eof_sorted, num_eofs, tu_base_depth, cub_tmp;
    DevBuf keys_in, keys_out, vals_in, vals_out, sort_tmp, tu_bad_brace;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    void init_events() {
        if (!e0) CUDA_CHECK(cudaEventCreate(&e0));
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }
    void release_all() {
        blk_delta.release(); blk_delta_pre.release(); blk_bcnt.release(); blk_bcnt_pre.release();
        eof_raw.release(); eof_sorted.release(); num_eofs.release(); tu_base_depth.release(); cub_tmp.release();
        keys_in.release(); keys_out.release(); vals_in.release(); vals_out.release(); sort_tmp.release();
        tu_bad_brace.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};

GpuIdxCache g_idx_cache;

} // namespace

void idx_release_cache() {
    g_idx_cache.release_all();
}

void run_gpu_structural_indexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_ms,
    const GpuDiagArena* diag)
{
    uint32_t N = ts.total_tokens;
    if (N == 0) { out_ms = 0; return; }

    GpuIdxCache& I = g_idx_cache;
    I.init_events();

    uint32_t num_blocks = (N + IDX_TILE - 1u) / IDX_TILE;
    uint32_t eof_cap    = num_tus + 4096u;

    int32_t*  d_blk_delta     = I.blk_delta.ensure<int32_t>(num_blocks + 1u);
    int32_t*  d_blk_delta_pre = I.blk_delta_pre.ensure<int32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt      = I.blk_bcnt.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_blk_bcnt_pre  = I.blk_bcnt_pre.ensure<uint32_t>(num_blocks + 1u);
    uint32_t* d_eof_raw       = I.eof_raw.ensure<uint32_t>(eof_cap);
    uint32_t* d_eof_sorted    = I.eof_sorted.ensure<uint32_t>(eof_cap);
    uint32_t* d_num_eofs      = I.num_eofs.ensure<uint32_t>(2u);
    int32_t*  d_tu_base_depth = I.tu_base_depth.ensure<int32_t>(num_tus + 1u);

    size_t tb1 = 0, tb2 = 0, tb3 = 0;
    gpu_prim::exclusive_sum_i32(nullptr, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u);
    gpu_prim::exclusive_sum_u32(nullptr, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u);
    gpu_prim::sort_keys_u32(nullptr, tb3, d_eof_raw, d_eof_sorted, eof_cap);
    size_t tb = tb1;
    if (tb2 > tb) tb = tb2;
    if (tb3 > tb) tb = tb3;
    void* d_temp = I.cub_tmp.ensure<uint8_t>(tb + 16u);

    bool obs_idx = (getenv("GPUCC_OBS_FRONTEND") != nullptr);
    cudaEvent_t oi[6]{};
    if (obs_idx) { for (int i = 0; i < 6; i++) CUDA_CHECK(cudaEventCreate(&oi[i])); }

    CUDA_CHECK(cudaEventRecord(I.e0));
    CUDA_CHECK(cudaMemsetAsync(d_num_eofs, 0, sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_blk_delta + num_blocks, 0, sizeof(int32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_blk_bcnt  + num_blocks, 0, sizeof(uint32_t), 0));

    k_idx_block_reduce<<<num_blocks, IDX_THREADS>>>(
        ts.d_kind, N, d_blk_delta, d_blk_bcnt, d_eof_raw, d_num_eofs, eof_cap);
    if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[0]));

    gpu_prim::exclusive_sum_i32(d_temp, tb1, d_blk_delta, d_blk_delta_pre, num_blocks + 1u);
    gpu_prim::exclusive_sum_u32(d_temp, tb2, d_blk_bcnt,  d_blk_bcnt_pre,  num_blocks + 1u);

    uint32_t total_eofs = 0, num_braces = 0;
    CUDA_CHECK(cudaMemcpy(&total_eofs, d_num_eofs, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&num_braces, d_blk_bcnt_pre + num_blocks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (total_eofs > eof_cap) total_eofs = eof_cap;
    if (getenv("GPUCC_TRACE") && total_eofs != num_tus) {
        fprintf(stderr, "[TRACE-IDX-WARN] total_eofs=%u != num_tus=%u (N=%u)\n", total_eofs, num_tus, N);
        fflush(stderr);
    }

    uint32_t* d_eofs_final = d_eof_sorted;
    if (total_eofs > 1u) {
        size_t tb_es = tb;
        gpu_prim::sort_keys_u32(d_temp, tb_es, d_eof_raw, d_eof_sorted, total_eofs);
    } else if (total_eofs == 1u) {
        d_eofs_final = d_eof_raw;
    } else {
        CUDA_CHECK(cudaMemset(d_eof_sorted, 0, sizeof(uint32_t) * (num_tus + 1u)));
    }
    if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[1]));

    k_idx_fill_tu_and_base_depth<<<(num_tus + 63u) / 64u, 64u>>>(
        d_eofs_final, num_tus, N, ts.d_kind, d_blk_delta_pre, d_tus, d_tu_base_depth);
    if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[2]));

    bool use_u32_keys = (num_tus < 65536u && total_eofs < 65536u);
    uint32_t* d_vals_in  = I.vals_in.ensure<uint32_t>(num_braces ? num_braces : 1u);
    uint32_t* d_vals_out = I.vals_out.ensure<uint32_t>(num_braces ? num_braces : 1u);

    if (use_u32_keys) {
        uint32_t* d_keys_in  = I.keys_in.ensure<uint32_t>(num_braces ? num_braces : 1u);
        uint32_t* d_keys_out = I.keys_out.ensure<uint32_t>(num_braces ? num_braces : 1u);
        k_idx_fused_emit<uint32_t><<<num_blocks, IDX_THREADS>>>(
            ts.d_kind, N, d_eofs_final, total_eofs, num_tus,
            d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
            ts.d_depth, ts.d_match, d_keys_in, d_vals_in);
        if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[3]));
        if (num_braces >= 2u) {
            int tu_bits = 1;
            uint32_t max_tu = (total_eofs > num_tus) ? total_eofs : num_tus;
            while ((1u << tu_bits) <= max_tu && tu_bits < 16) tu_bits++;
            int end_bit = 16 + tu_bits;
            size_t tb_sort = 0;
            gpu_prim::sort_pairs_u32(nullptr, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, end_bit);
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            gpu_prim::sort_pairs_u32(d_sort_tmp, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, end_bit);
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[4]));
            k_link_matched_braces<uint32_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        } else {
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[4]));
        }
    } else {
        uint64_t* d_keys_in  = I.keys_in.ensure<uint64_t>(num_braces ? num_braces : 1u);
        uint64_t* d_keys_out = I.keys_out.ensure<uint64_t>(num_braces ? num_braces : 1u);
        k_idx_fused_emit<uint64_t><<<num_blocks, IDX_THREADS>>>(
            ts.d_kind, N, d_eofs_final, total_eofs, num_tus,
            d_blk_delta_pre, d_blk_bcnt_pre, d_tu_base_depth,
            ts.d_depth, ts.d_match, d_keys_in, d_vals_in);
        if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[3]));
        if (num_braces >= 2u) {
            size_t tb_sort = 0;
            gpu_prim::sort_pairs_u64(nullptr, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces);
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            gpu_prim::sort_pairs_u64(d_sort_tmp, tb_sort, d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces);
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[4]));
            k_link_matched_braces<uint64_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        } else {
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[4]));
        }
    }
    if (obs_idx) CUDA_CHECK(cudaEventRecord(oi[5]));

    if (diag && diag->d_recs && num_braces > 0u && num_tus > 0u) {
        uint32_t* d_tu_bad = I.tu_bad_brace.ensure<uint32_t>(num_tus * 2u);
        CUDA_CHECK(cudaMemsetAsync(d_tu_bad, 0xFF, sizeof(uint32_t) * num_tus * 2u));
        k_idx_check_unmatched_braces<<<(num_braces + 255u) / 256u, 256u>>>(
            d_vals_in, num_braces, ts.d_kind, ts.d_match, d_eofs_final, total_eofs, num_tus, d_tu_bad);
        k_idx_emit_brace_diags<<<(num_tus + 63u) / 64u, 64u>>>(
            d_tu_bad, num_tus, d_tus, ts.d_off, N, *diag);
    }

    CUDA_CHECK(cudaEventRecord(I.e1));
    CUDA_CHECK(cudaEventSynchronize(I.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.e0, I.e1));
    if (obs_idx) {
        float t_red=0, t_sc=0, t_ft=0, t_em=0, t_bs=0, t_lk=0, t_dg=0;
        cudaEventElapsedTime(&t_red, I.e0, oi[0]);
        cudaEventElapsedTime(&t_sc,  oi[0], oi[1]);
        cudaEventElapsedTime(&t_ft,  oi[1], oi[2]);
        cudaEventElapsedTime(&t_em,  oi[2], oi[3]);
        cudaEventElapsedTime(&t_bs,  oi[3], oi[4]);
        cudaEventElapsedTime(&t_lk,  oi[4], oi[5]);
        cudaEventElapsedTime(&t_dg,  oi[5], I.e1);
        fprintf(stderr, "[OBS-IDX] toks=%u braces=%u eofs=%u | red=%.2fms scan+eof=%.2fms fill_tu=%.2fms emit=%.2fms bsort=%.2fms link=%.2fms diag=%.2fms | tot=%.2fms\n",
                N, num_braces, total_eofs, t_red, t_sc, t_ft, t_em, t_bs, t_lk, t_dg, ms);
        fflush(stderr);
        for (int i = 0; i < 6; i++) cudaEventDestroy(oi[i]);
    }
    out_ms = ms;
}

void run_gpu_structural_indexer_from_braces(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    const uint32_t* d_eof_idx,
    const void* d_keys_in,
    const uint32_t* d_vals_in,
    uint32_t num_braces,
    bool use_u32_keys,
    double& out_ms,
    const GpuDiagArena* diag)
{
    uint32_t N = ts.total_tokens;
    if (N == 0 || num_braces == 0u) { out_ms = 0.0; return; }

    GpuIdxCache& I = g_idx_cache;
    I.init_events();

    bool obs_idx = (getenv("GPUCC_OBS_FRONTEND") != nullptr);
    cudaEvent_t oi_bs = nullptr, oi_lk = nullptr;
    if (obs_idx) { CUDA_CHECK(cudaEventCreate(&oi_bs)); CUDA_CHECK(cudaEventCreate(&oi_lk)); }

    CUDA_CHECK(cudaEventRecord(I.e0));
    uint32_t* d_vals_out = I.vals_out.ensure<uint32_t>(num_braces);

    if (use_u32_keys) {
        if (num_braces >= 2u) {
            uint32_t* d_keys_out = I.keys_out.ensure<uint32_t>(num_braces);
            int tu_bits = 1;
            while ((1u << tu_bits) <= num_tus && tu_bits < 16) tu_bits++;
            int end_bit = 16 + tu_bits;
            size_t tb_sort = 0;
            gpu_prim::sort_pairs_u32(nullptr, tb_sort, (const uint32_t*)d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, end_bit);
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            gpu_prim::sort_pairs_u32(d_sort_tmp, tb_sort, (const uint32_t*)d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces, end_bit);
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi_bs));
            k_link_matched_braces<uint32_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        } else if (obs_idx) {
            CUDA_CHECK(cudaEventRecord(oi_bs));
        }
    } else {
        if (num_braces >= 2u) {
            uint64_t* d_keys_out = I.keys_out.ensure<uint64_t>(num_braces);
            size_t tb_sort = 0;
            gpu_prim::sort_pairs_u64(nullptr, tb_sort, (const uint64_t*)d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces);
            void* d_sort_tmp = I.sort_tmp.ensure<uint8_t>(tb_sort + 16u);
            gpu_prim::sort_pairs_u64(d_sort_tmp, tb_sort, (const uint64_t*)d_keys_in, d_keys_out, d_vals_in, d_vals_out, num_braces);
            if (obs_idx) CUDA_CHECK(cudaEventRecord(oi_bs));
            k_link_matched_braces<uint64_t><<<(num_braces + 255u) / 256u, 256u>>>(
                d_keys_out, d_vals_out, num_braces, ts.d_kind, ts.d_match);
        } else if (obs_idx) {
            CUDA_CHECK(cudaEventRecord(oi_bs));
        }
    }
    if (obs_idx) CUDA_CHECK(cudaEventRecord(oi_lk));

    if (diag && diag->d_recs && num_braces > 0u && num_tus > 0u) {
        uint32_t* d_tu_bad = I.tu_bad_brace.ensure<uint32_t>(num_tus * 2u);
        CUDA_CHECK(cudaMemsetAsync(d_tu_bad, 0xFF, sizeof(uint32_t) * num_tus * 2u));
        k_idx_check_unmatched_braces<<<(num_braces + 255u) / 256u, 256u>>>(
            d_vals_in, num_braces, ts.d_kind, ts.d_match, d_eof_idx, num_tus, num_tus, d_tu_bad);
        k_idx_emit_brace_diags<<<(num_tus + 63u) / 64u, 64u>>>(
            d_tu_bad, num_tus, d_tus, ts.d_off, N, *diag);
    }

    CUDA_CHECK(cudaEventRecord(I.e1));
    CUDA_CHECK(cudaEventSynchronize(I.e1));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, I.e0, I.e1));
    if (obs_idx) {
        float tbs=0, tlk=0, tdg=0;
        cudaEventElapsedTime(&tbs, I.e0, oi_bs);
        cudaEventElapsedTime(&tlk, oi_bs, oi_lk);
        cudaEventElapsedTime(&tdg, oi_lk, I.e1);
        fprintf(stderr, "[OBS-IDX-FUSED] toks=%u braces=%u | bsort=%.2fms link=%.2fms diag=%.2fms | tot=%.2fms\n",
                N, num_braces, tbs, tlk, tdg, ms);
        fflush(stderr);
        cudaEventDestroy(oi_bs); cudaEventDestroy(oi_lk);
    }
    out_ms = ms;
}
