#include "driver/tu_elf_cache.hpp"
#include "core/dev_utils.cuh"
#include <cuda_runtime.h>

namespace gpucc {
namespace tucache {

namespace {

__device__ __constant__ uint32_t c_sha256_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

__device__ __forceinline__ uint32_t rotr32(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ void sha256_compress_words(uint32_t st[8], uint32_t w[16]) {
    uint32_t a = st[0], b = st[1], c = st[2], d = st[3];
    uint32_t e = st[4], f = st[5], g = st[6], h = st[7];

    #pragma unroll
    for (int i = 0; i < 64; i++) {
        uint32_t wi;
        if (i < 16) {
            wi = w[i];
        } else {
            uint32_t w15 = w[(i - 15) & 15];
            uint32_t w2  = w[(i - 2) & 15];
            uint32_t s0  = rotr32(w15, 7) ^ rotr32(w15, 18) ^ (w15 >> 3);
            uint32_t s1  = rotr32(w2, 17) ^ rotr32(w2, 19) ^ (w2 >> 10);
            wi = w[i & 15] + s0 + w[(i - 7) & 15] + s1;
            w[i & 15] = wi;
        }
        uint32_t S1  = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch  = (e & f) ^ ((~e) & g);
        uint32_t t1  = h + S1 + ch + c_sha256_k[i] + wi;
        uint32_t S0  = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t t2  = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    st[0] += a; st[1] += b; st[2] += c; st[3] += d;
    st[4] += e; st[5] += f; st[6] += g; st[7] += h;
}

// 256-thread Bank-Conflict-Free SMEM-Coalesced Parallel Merkle-SHA256 per TU:
// - Coalesced stage: all 256 threads load 16 KB tiles via aligned 32-bit global loads (1 L2 line/warp!)
//   into 17-stride padded SMEM (`s_tile[256 * 17]` -> 0% bank conflicts!)
// - Level 0 (256 threads): strided 64-byte FIPS SHA-256 over ts.d_src[pp_off .. + pp_len]
// - Level 1 (32 threads):  each lane hashes 8 child 256-bit digests (256 bytes = 4 blocks)
// - Level 2 (1 thread):    hashes 32 group digests (1,024 bytes = 16 blocks) + 64-byte metadata block
__global__ __launch_bounds__(256, 3) void k_merkle_sha256_pp_tus(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t num_tus,
    uint64_t salt0, uint64_t salt1, uint64_t salt2, uint64_t salt3,
    uint64_t pch_sig_lo, uint64_t pch_sig_hi,
    const uint64_t* __restrict__ d_pch_closure_sigs,
    uint32_t num_pch_closure_sigs,
    TuDigest256* __restrict__ d_out_digests)
{
    // Reuse single 17.4 KB SMEM union across tile staging and Merkle tree reduction!
    __shared__ uint32_t s_tile[256 * 17];

    uint32_t tu_idx = blockIdx.x;
    if (tu_idx >= num_tus) return;
    uint32_t tid = threadIdx.x;

    const TuDesc td = d_tus[tu_idx];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(d_src) + td.pp_off;
    const uint32_t len  = td.pp_len;
    const uint32_t n_full_blks = len >> 6;
    const uint32_t tail_rem    = len & 63u;

    uint32_t st[8] = {
        0x6a09e667u ^ (tid * 0x9e3779b1u),
        0xbb67ae85u,
        0x3c6ef372u,
        0xa54ff53au,
        0x510e527fu,
        0x9b05688cu,
        0x1f83d9abu,
        0x5be0cd19u ^ tid
    };

    const uintptr_t ubase = reinterpret_cast<uintptr_t>(base);
    const uint32_t mis = (uint32_t)(ubase & 3u);
    const uint32_t* aligned4 = reinterpret_cast<const uint32_t*>(ubase & ~uintptr_t(3u));
    const uint32_t shift_bits = mis << 3;

    uint64_t lane_bytes = 0;
    for (uint32_t b0 = 0; b0 < n_full_blks; b0 += 256u) {
        uint32_t blks_in_tile = n_full_blks - b0;
        if (blks_in_tile > 256u) blks_in_tile = 256u;
        uint32_t words_in_tile = blks_in_tile << 4; // 16 words per 64B block
        uint32_t w_base = b0 << 4;

        // 100% coalesced aligned 32-bit global loads across all 256 threads!
        if (mis == 0u) {
            for (uint32_t idx = tid; idx < words_in_tile; idx += 256u) {
                uint32_t v = __ldg(aligned4 + w_base + idx);
                s_tile[(idx >> 4) * 17u + (idx & 15u)] = __byte_perm(v, 0u, 0x0123u);
            }
        } else {
            for (uint32_t idx = tid; idx < words_in_tile; idx += 256u) {
                uint32_t lo = __ldg(aligned4 + w_base + idx);
                uint32_t hi = __ldg(aligned4 + w_base + idx + 1u);
                uint32_t v  = __funnelshift_r(lo, hi, shift_bits);
                s_tile[(idx >> 4) * 17u + (idx & 15u)] = __byte_perm(v, 0u, 0x0123u);
            }
        }
        __syncthreads();

        if (tid < blks_in_tile) {
            uint32_t w[16];
            const uint32_t* sp = s_tile + tid * 17u;
            #pragma unroll
            for (int j = 0; j < 16; j++) w[j] = sp[j];
            sha256_compress_words(st, w);
            lane_bytes += 64ULL;
        }
        __syncthreads();
    }

    uint32_t wpad[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) wpad[j] = 0u;

    if (tid == (n_full_blks & 255u) && tail_rem > 0u) {
        const uint8_t* tp = base + ((size_t)n_full_blks << 6);
        for (uint32_t r = 0; r < tail_rem; r++) {
            wpad[r >> 2] |= ((uint32_t)__ldg(tp + r)) << (24u - ((r & 3u) << 3));
        }
        wpad[tail_rem >> 2] |= 0x80u << (24u - ((tail_rem & 3u) << 3));
        lane_bytes += tail_rem;
        if (tail_rem >= 56u) {
            sha256_compress_words(st, wpad);
            #pragma unroll
            for (int j = 0; j < 16; j++) wpad[j] = 0u;
        }
    } else {
        wpad[0] = 0x80000000u;
    }
    uint64_t bitlen = lane_bytes << 3;
    wpad[14] = (uint32_t)(bitlen >> 32);
    wpad[15] = (uint32_t)(bitlen & 0xFFFFFFFFu);
    sha256_compress_words(st, wpad);

    // Reuse s_tile[0..2047] for Level 0 digests and s_tile[2048..2303] for Level 1 digests!
    uint32_t* s_l0 = s_tile;
    uint32_t* s_l1 = s_tile + 2048u;
    #pragma unroll
    for (int j = 0; j < 8; j++) s_l0[tid * 8u + j] = st[j];
    __syncthreads();

    if (tid < 32u) {
        uint32_t mst[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        const uint32_t* src_w = s_l0 + tid * 64u;
        #pragma unroll
        for (int blk = 0; blk < 4; blk++) {
            uint32_t w[16];
            #pragma unroll
            for (int j = 0; j < 16; j++) w[j] = src_w[blk * 16 + j];
            sha256_compress_words(mst, w);
        }
        #pragma unroll
        for (int j = 0; j < 8; j++) s_l1[tid * 8u + j] = mst[j];
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t rst[8] = {
            0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
            0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
        };
        #pragma unroll
        for (int blk = 0; blk < 16; blk++) {
            uint32_t w[16];
            #pragma unroll
            for (int j = 0; j < 16; j++) w[j] = s_l1[blk * 16 + j];
            sha256_compress_words(rst, w);
        }

        int32_t pid = d_tu_pch_id ? (int32_t)d_tu_pch_id[tu_idx] : -1;
        uint64_t plo = 0ULL;
        uint64_t phi = 0ULL;
        uint32_t pid_tag = (uint32_t)pid;
        if (pid >= 0) {
            if (d_pch_closure_sigs != nullptr && (uint32_t)pid < num_pch_closure_sigs) {
                plo = d_pch_closure_sigs[(uint32_t)pid * 2u + 0u];
                phi = d_pch_closure_sigs[(uint32_t)pid * 2u + 1u];
                pid_tag = 0x50434832u; // "PCH2": slot-independent per-PCH-closure signature domain
            } else {
                plo = pch_sig_lo;
                phi = pch_sig_hi;
            }
        }

        uint32_t mw[16];
        mw[0]  = (uint32_t)(salt0 >> 32); mw[1]  = (uint32_t)salt0;
        mw[2]  = (uint32_t)(salt1 >> 32); mw[3]  = (uint32_t)salt1;
        mw[4]  = (uint32_t)(salt2 >> 32); mw[5]  = (uint32_t)salt2;
        mw[6]  = (uint32_t)(salt3 >> 32); mw[7]  = (uint32_t)salt3;
        mw[8]  = (uint32_t)(plo   >> 32); mw[9]  = (uint32_t)plo;
        mw[10] = (uint32_t)(phi   >> 32); mw[11] = (uint32_t)phi;
        mw[12] = pid_tag;
        mw[13] = len;
        mw[14] = 0x80000000u;
        mw[15] = (uint32_t)((1024u + 56u) * 8u);
        sha256_compress_words(rst, mw);

        TuDigest256 out;
        out.w[0] = ((uint64_t)rst[0] << 32) | rst[1];
        out.w[1] = ((uint64_t)rst[2] << 32) | rst[3];
        out.w[2] = ((uint64_t)rst[4] << 32) | rst[5];
        out.w[3] = ((uint64_t)rst[6] << 32) | rst[7];
        d_out_digests[tu_idx] = out;
    }
}

} // namespace

void launch_merkle_sha256_pp_tus(
    const char* d_src,
    const TuDesc* d_tus,
    const int8_t* d_tu_pch_id,
    uint32_t num_tus,
    uint64_t salt0, uint64_t salt1, uint64_t salt2, uint64_t salt3,
    uint64_t pch_sig_lo, uint64_t pch_sig_hi,
    TuDigest256* d_out_digests,
    const uint64_t* d_pch_closure_sigs,
    uint32_t num_pch_closure_sigs)
{
    if (num_tus == 0u || !d_out_digests) return;
    static bool s_carveout_set = false;
    if (!s_carveout_set) {
        s_carveout_set = true;
        cudaFuncSetAttribute(k_merkle_sha256_pp_tus, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    }
    k_merkle_sha256_pp_tus<<<num_tus, 256>>>(
        d_src, d_tus, d_tu_pch_id, num_tus,
        salt0, salt1, salt2, salt3, pch_sig_lo, pch_sig_hi,
        d_pch_closure_sigs, num_pch_closure_sigs, d_out_digests);
}

} // namespace tucache
} // namespace gpucc
