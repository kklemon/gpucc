#include <metal_stdlib>
using namespace metal;

#define GPUCC_METAL_SHADER
#define __device__
#define __host__
#define __noinline__ inline
#define __forceinline__ inline
#define __ldg(p) (*(p))
#include "../gpu_lexer.cuh"
#include "preprocess.hpp"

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

// A file name only suggests a candidate. Compare the expanded bytes
// before changing any lexer ranges, including after a same-size edit.
constant uint replay = 0x80000000u;
kernel void check_prefix(device PpSkip* skips, device const uint* offsets,
                         device const uchar* src, uint tid [[thread_position_in_grid]]) {
    device PpSkip& s = skips[tid/REPLAY_WIDTH];
    uint begin = offsets[s.piece];
    device const uchar* expected = reinterpret_cast<device const uchar*>(s.data+s.tokens);
    for (uint i = tid%REPLAY_WIDTH; i < s.length; i += REPLAY_WIDTH) {
        if (src[begin+i] != expected[i]) {
            atomic_store_explicit(&s.mismatch, 1, memory_order_relaxed);
            break;
        }
    }
}

// Reserve space in the scan for a verified, balanced header. At most
// one token starts per byte, so 64 entries per 32-byte tile also cover
// the partial tiles at both ends of a prefix of at least 256 KiB.
kernel void reserve_prefix(device PpSkip* skips, device const uint* offsets,
                           device uint* starts, device uint* ol,
                           uint tid [[thread_position_in_grid]]) {
    device PpSkip& s = skips[tid/REPLAY_WIDTH];
    if (atomic_load_explicit(&s.mismatch, memory_order_relaxed)) return;
    uint lane = tid%REPLAY_WIDTH;
    uint begin = offsets[s.piece], end = begin + s.length;
    uint first = (begin+tile-1)/tile, last = end/tile;
    // The preceding tile can cut at the start of this TU (after NUL).
    // Resume at a top-level token boundary in the final partial tile.
    for (uint j = first + lane; j < last; j += REPLAY_WIDTH) {
        starts[j] = replay | begin;
        ol[j*TILE_TOKENS] = min(64u, s.tokens - min(s.tokens, (j-first)*64));
    }
    if (!lane) starts[last] = end;
}

kernel void restore_prefix(device PpSkip* skips, device const uint* offsets,
                           device const uint* bases, device uchar* kind, device uint* off,
                           device uint* len, device ushort* flags, device ulong* val,
                           device uint* links, constant uint& capacity [[buffer(12)]],
                           uint tid [[thread_position_in_grid]]) {
    device PpSkip& s = skips[tid/REPLAY_WIDTH];
    if (atomic_load_explicit(&s.mismatch, memory_order_relaxed)) return;
    uint begin = offsets[s.piece], base = bases[(begin+tile-1)/tile];
    if (base + s.tokens > capacity) return;
    for (uint i = tid%REPLAY_WIDTH; i < s.tokens; i += REPLAY_WIDTH) {
        SavedToken t = s.data[i];
        kind[base+i] = t.kind;
        off[base+i] = t.off + begin;
        len[base+i] = t.len;
        flags[base+i] = t.flags;
        val[base+i] = t.value;
        links[base+i] = t.match == 0xffffffffu ? t.match : t.match+base;
    }
}

kernel void count_tokens(device const char* src [[buffer(0)]],
                         device uint2* ranges [[buffer(1)]],
                         device uint* counts [[buffer(2)]],
                         constant uint& n [[buffer(3)]],
                         device uint* ol [[buffer(4)]],
                         device const uint* starts [[buffer(5)]],
                         constant uint& unicode [[buffer(6)]],
                         uint i [[thread_position_in_grid]]) {
    uint a = starts[i];
    if (a & replay) {
        ranges[i] = uint2(a, a);
        counts[i] = ol[i*TILE_TOKENS];
        return;
    }
    uint b = n;
    if (a < n) {
        uint j = i+1;
        while (j*tile < n) {
            uint next = starts[j] & ~replay;
            if (next < n) { b = next; break; }
            ++j;
        }
    }
    ranges[i] = uint2(a,b);
    // Four bytes per cached token: relative offset, length, flags, kind.
    // Dense tiles still return their full count. Compact re-lexes those
    // tiles and intervals too long for 8-bit positions.
    counts[i] = b-a <= 255
        ? tokenize_range<true, false, TILE_TOKENS>(src, n, a, b, i*TILE_TOKENS, nullptr, nullptr, nullptr, nullptr, nullptr, a, ol, nullptr, unicode)
        : tokenize_range<false>(src, n, a, b, 0, nullptr, nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, unicode);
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
                    device ulong* val [[buffer(9)]],
                    device const uint* total [[buffer(10)]],
                    constant uint& unicode [[buffer(11)]],
                    constant uint& capacity [[buffer(12)]],
                    uint tid [[thread_position_in_grid]]) {
    if (*total > capacity) return;
    uint i = tid / COMPACT_LANES, lane = tid % COMPACT_LANES;
    uint2 r = ranges[i];
    uint base = bases[i];
    uint end = (i+1)*tile < n ? bases[i+1] : *total;
    if (r.x & replay) {
        // A balanced prefix has no links to the suffix. Neutral entries
        // keep the indexer and the host's TU offset search independent.
        for (uint j = base + lane; j < end; j += COMPACT_LANES) {
            kind[j] = TK_IDENT;
            off[j] = r.x & ~replay;
        }
        return;
    }
    bool fallback = r.y - r.x > 255 || end - base > TILE_TOKENS;
    if (fallback) {
        // One lane writes and classifies the fallback tile. Other tiles
        // in this SIMD group may still be using the packed path.
        if (lane) return;
        tokenize_range<true>(src, n, r.x, r.y, base, kind, off, len, nullptr, flags, 0, nullptr, nullptr, unicode);
    }
    for (uint j = base + lane; j < end; j += fallback ? 1 : COMPACT_LANES) {
        uint pos, length;
        uchar k;
        if (fallback) {
            pos = off[j]; length = len[j]; k = kind[j];
        } else {
            uint index = i*TILE_TOKENS + (j-base);
            uint packed = ol[index];
            pos = r.x + (packed >> 24);
            length = uchar(packed >> 16);
            k = uchar(packed);
            off[j] = pos;
            len[j] = length;
            flags[j] = uchar(packed >> 8);
        }
        if (k == TK_IDENT) {
            device const char* s = src + pos;
            ulong h = 14695981039346656037ULL;
            for (uint l = 0; l < length; ++l) h = (h ^ uchar(s[l])) * 1099511628211ULL;
            if (!h) h = 1;
            k = classify_keyword_hash_fast(s[0], h, length);
            val[j] = h;
        } else if (k == TK_INT || k == TK_CHAR) {
            // A short decimal needs no suffix, base or FP handling. Use
            // one marker for the host's remaining sparse literal work.
            bool decimal = k == TK_INT && length <= 9 && (length == 1 || src[pos] != '0');
            uint v = 0;
            if (decimal) {
                for (uint l = 0; l < length; ++l) {
                    uint digit = uint(src[pos+l]) - '0';
                    if (digit > 9) { decimal = false; break; }
                    v = v * 10 + digit;
                }
            }
            val[j] = decimal ? v : uint(k);
            if (!decimal) k = PENDING_LITERAL;
        } else {
            val[j] = 0;
        }
        kind[j] = k;
    }
}

#include "index.metal"
#include "codegen.metal"
#include "preprocess.metal"
#include "arm64.hpp"
#include "arm64_writer.metal"
