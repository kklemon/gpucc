#include <metal_stdlib>
using namespace metal;

#define GPUCC_METAL_SHADER
#define __device__
#define __host__
#define __noinline__ inline
#define __forceinline__ inline
#define __ldg(p) (*(p))
#include "../gpu_lexer.cuh"

// The input contract is normal -E output, after comment removal and line
// splicing. Each 32-byte tile owns the first safe cut in it, if any, up to
// the next tile with a cut. A token may span arbitrarily many tiles.
constant uint tile = 32;

// At a tile boundary, encode the effect on the current quote as a
// composition of small lookup tables. A line marker is opaque until EOL.
// States: 0 code, 1 single, 2 double, 3 escaped single, 4 escaped double,
// 5 directive. Values are packed into six 4-bit nibbles.
inline uint compose(uint f, uint g) {
    uint r = 0;
    #pragma unroll
    for (uint j = 0; j < 6; ++j) r |= ((g >> (((f >> (j*4)) & 15)*4)) & 15) << (j*4);
    return r;
}

inline uint trans(uchar c, bool bol) {
    if (c == '\n' || !c) return 0;
    if (c == '#' && bol) return 0x555555;
    if (c == '"') return 0x521012;
    if (c == '\'') return 0x521201;
    if (c == '\\') return 0x521430;
    return 0x521210;
}

inline uint scan_dfa(uint f, uint lane) {
    for (ushort step = 1; step < 32; step *= 2) {
        uint a = simd_shuffle_up(f, step);
        if (lane >= step) f = compose(a, f);
    }
    return f;
}

kernel void reduce_tiles(device const char* src [[buffer(0)]],
                         device uint* dfa [[buffer(1)]],
                         constant uint& n [[buffer(2)]],
                         uint i [[thread_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    uint f = 0x543210;
    uint start = i*tile, limit = min(n,start+tile);
    bool bol = !start || start >= n || src[start-1] == '\n' || !src[start-1];
    for (uint j = start; j < limit; ++j) {
        uchar c = src[j];
        uint g = trans(c, bol);
        f = compose(f,g);
        bol = c == '\n' || !c;
    }
    dfa[i] = scan_dfa(f, lane);
}

// Every 32nd entry is a carry. Scan those in place, then every 1024th,
// and so on. This bounds the work for megabyte-sized lines and literals.
kernel void carry_dfa(device uint* dfa [[buffer(0)]],
                      constant uint& stride [[buffer(1)]],
                      uint i [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint j = (i+1)*stride - 1;
    dfa[j] = scan_dfa(dfa[j], lane);
}

kernel void snap(device const char* src [[buffer(0)]],
                 device uint* starts [[buffer(1)]],
                 constant uint& n [[buffer(2)]],
                 device const uint* dfa [[buffer(3)]],
                 uint i [[thread_position_in_grid]]) {
    uint base = i, f = 0x543210;
    for (uint mask = 31; base && f != (f & 15)*0x111111; mask <<= 5) {
        if (base & mask) {
            f = compose(dfa[base-1], f);
            base &= ~mask;
        }
    }
    uint st = f & 15;
    uint start = i*tile, limit = min(n,start+tile);
    bool bol = !start || start >= n || src[start-1] == '\n' || !src[start-1];
    uint p = start;
    while (p < limit) {
        uchar c = src[p];
        if (bol || (!st && (lex_is_space(c) || c == ',' || c == ';' ||
                           c == '(' || c == ')' || c == '{' || c == '}'))) break;
        st = (trans(c,bol) >> (st*4)) & 15;
        bol = c == '\n' || !c;
        ++p;
    }
    starts[i] = p < limit ? p : n;
}

kernel void count_tokens(device const char* src [[buffer(0)]],
                         device uint2* ranges [[buffer(1)]],
                         device uint* counts [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         device uint* ol [[buffer(4)]],
                         device ushort* kf [[buffer(5)]],
                         device const uint* starts [[buffer(6)]],
                         uint i [[thread_position_in_grid]]) {
    uint a = starts[i];
    uint b = n;
    if (a < n) {
        uint j = i+1;
        while (j*tile < n) {
            if (starts[j] < n) { b = starts[j]; break; }
            ++j;
        }
    }
    ranges[i] = uint2(a,b);
    // Use the same packed scratch format as the CUDA shared-memory path.
    // Rare intervals exceeding its 16-bit lengths are re-lexed in compact.
    counts[i] = b-a <= 65535
        ? tokenize_range<true, true>(src, n, a, b, a, nullptr, nullptr, nullptr, nullptr, nullptr, a, ol, kf)
        : tokenize_range<false>(src, n, a, b, 0, nullptr, nullptr, nullptr, nullptr, nullptr);
}

// Exclusive scan in 256-thread groups. Each group writes one carry to
// the next level; the host encodes all levels into one command buffer.
template<typename T>
inline void scan_block(device T* values, device T* totals, uint n, uint i, uint lane,
                       uint simd, uint block, threadgroup T* sums) {
    T x = i < n ? values[i] : T(0);
    T p = simd_prefix_exclusive_sum(x);
    if (lane == 31) sums[simd] = p + x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        T s = lane < 8 ? sums[lane] : T(0);
        T before = simd_prefix_exclusive_sum(s);
        if (lane < 8) sums[lane] = before;
        if (lane == 7) totals[block] = before + s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (i < n) values[i] = p + sums[simd];
}

kernel void prefix(device uint* values [[buffer(0)]],
                   device uint* totals [[buffer(1)]],
                   constant uint& n [[buffer(2)]],
                   uint i [[thread_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint simd [[simdgroup_index_in_threadgroup]],
                   uint block [[threadgroup_position_in_grid]]) {
    threadgroup uint sums[8];
    scan_block(values, totals, n, i, lane, simd, block, sums);
}

kernel void add_prefix(device uint* values [[buffer(0)]],
                       device const uint* totals [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    values[i] += totals[i/256];
}

kernel void prefix_pair(device uint2* values [[buffer(0)]],
                        device uint2* totals [[buffer(1)]],
                        constant uint& n [[buffer(2)]],
                        uint i [[thread_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint block [[threadgroup_position_in_grid]]) {
    threadgroup uint2 sums[8];
    scan_block(values, totals, n, i, lane, simd, block, sums);
}

kernel void add_prefix_pair(device uint2* values [[buffer(0)]],
                            device const uint2* totals [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    values[i] += totals[i/256];
}

kernel void compact(device const char* src [[buffer(0)]],
                    device const uint2* ranges [[buffer(1)]],
                    device const uint* bases [[buffer(2)]],
                    constant uint& n [[buffer(3)]],
                    device uchar* kind [[buffer(4)]],
                    device uint* off [[buffer(5)]],
                    device uint* len [[buffer(6)]],
                    device ushort* flags [[buffer(7)]],
                    device const uint* ol [[buffer(8)]],
                    device const ushort* kf [[buffer(9)]],
                    device ulong* val [[buffer(10)]],
                    device const uint* total [[buffer(11)]],
                    uint tid [[thread_position_in_grid]]) {
    uint i = tid / 32, lane = tid % 32;
    uint2 r = ranges[i];
    uint base = bases[i];
    uint end = (i+1)*tile < n ? bases[i+1] : *total;
    if (r.y - r.x > 65535) {
        if (lane == 0) tokenize_range<true>(src, n, r.x, r.y, base, kind, off, len, nullptr, flags);
        simdgroup_barrier(mem_flags::mem_device);
    }
    for (uint j = base + lane; j < end; j += 32) {
        uint pos, length;
        uchar k;
        if (r.y-r.x > 65535) {
            pos = off[j]; length = len[j]; k = kind[j];
        } else {
            uint index = r.x + (j-base);
            uint packed = ol[index];
            ushort token = kf[index];
            pos = r.x + (packed >> 16);
            length = packed & 0xffff;
            k = uchar(token);
            off[j] = pos;
            len[j] = length;
            flags[j] = token >> 8;
        }
        if (k == TK_IDENT) {
            device const char* s = src + pos;
            ulong h = 14695981039346656037ULL;
            for (uint l = 0; l < length; ++l) h = (h ^ uchar(s[l])) * 1099511628211ULL;
            if (!h) h = 1;
            k = classify_keyword_hash_fast(s[0], h, length);
            val[j] = h;
        } else {
            val[j] = 0;
        }
        kind[j] = k;
    }
}

#include "index.metal"
#include "codegen.metal"
#include "preprocess.metal"
