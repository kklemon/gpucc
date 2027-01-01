#pragma once
#include "macros.hpp"
#include "types.hpp"
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%d)\n", __FILE__, __LINE__, cudaGetErrorString(_err), (int)_err); \
        exit(1); \
    } \
} while (0)

static constexpr size_t GPUCC_FE_STACK_SIZE    = 10240u;
static constexpr size_t GPUCC_DECL_STACK_SIZE  = 20480u;
static constexpr size_t GPUCC_PARSE_STACK_SIZE = 36864u;

inline void ensure_cuda_stack_size(size_t min_bytes) {
    if (const char* s = getenv("GPUCC_STACK_SIZE"); s && s[0]) {
        unsigned long v = strtoul(s, nullptr, 10);
        if (v >= 4096ul && v <= 131072ul) min_bytes = (size_t)v;
    }
    size_t cur = 0;
    if (cudaDeviceGetLimit(&cur, cudaLimitStackSize) == cudaSuccess && cur >= min_bytes) {
        return;
    }
    CUDA_CHECK(cudaDeviceSetLimit(cudaLimitStackSize, min_bytes));
}

struct GpuDevInfo {
    int    sm_count;
    int    cc_major;
    int    cc_minor;
    size_t vram_bytes;
};

inline const GpuDevInfo& gpu_dev_info() {
    static GpuDevInfo info = []() {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, dev);
        return GpuDevInfo{
            p.multiProcessorCount > 0 ? p.multiProcessorCount : 40,
            p.major,
            p.minor,
            p.totalGlobalMem
        };
    }();
    return info;
}

template <typename KernelT>
inline void gpu_prefer_max_l1(KernelT kernel) {
    if (gpu_dev_info().cc_major >= 7) {
        cudaFuncSetAttribute((const void*)kernel,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxL1);
    }
}

// Unified grow-on-demand VRAM buffer (replaces DevBuf / LexDevBuf / PpDevBuf / IdxDevBuf!)
struct DevBuf {
    void*  ptr = nullptr;
    size_t cap = 0;

    template <typename T>
    T* ensure(size_t count) {
        size_t bytes = count * sizeof(T);
        if (bytes == 0) bytes = 16;
        if (bytes > cap) {
            if (ptr) CUDA_CHECK(cudaFree(ptr));
            CUDA_CHECK(cudaMalloc(&ptr, bytes));
            cap = bytes;
        }
        return (T*)ptr;
    }

    void release() {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
            cap = 0;
        }
    }
};

// ============================================================
// Host + Device String / Character / Hash Utilities
// ============================================================
GPUCC_HD constexpr uint64_t fnv1a_cstr(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (unsigned char)*s++;
        h *= 1099511628211ULL;
    }
    return h;
}

GPUCC_HD uint64_t fnv1a_hash(const char* s, uint32_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (uint32_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

GPUCC_HD bool dev_streq(const char* a, uint32_t alen, const char* b, uint32_t blen) {
    if (alen != blen) return false;
    for (uint32_t i = 0; i < alen; i++) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

GPUCC_HD bool dev_streq_cstr(const char* a, uint32_t alen, const char* cstr) {
    uint32_t i = 0;
    for (; i < alen; i++) {
        if (cstr[i] == '\0' || a[i] != cstr[i]) return false;
    }
    return cstr[i] == '\0';
}

GPUCC_HD uint32_t dev_strlen(const char* s) {
    uint32_t n = 0;
    while (s[n]) n++;
    return n;
}

GPUCC_HD bool is_ident_start_ch(unsigned char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' || c == '$';
}

GPUCC_HD bool is_ident_cont_ch(unsigned char c) {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}

GPUCC_HD bool is_digit_ch(unsigned char c) {
    return (c >= '0' && c <= '9');
}

GPUCC_HD bool is_xdigit_ch(unsigned char c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

GPUCC_HD bool is_space_ch(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\f' || c == '\v';
}

GPUCC_HD int decode_escape_char(const char* s, uint32_t& i, uint32_t end) {
    if (i >= end) return 0;
    char c = s[i++];
    switch (c) {
        case 'a': return '\a';
        case 'b': return '\b';
        case 'f': return '\f';
        case 'n': return '\n';
        case 'r': return '\r';
        case 't': return '\t';
        case 'v': return '\v';
        case '\\': return '\\';
        case '\'': return '\'';
        case '"': return '"';
        case '?': return '?';
        case 'e': return 27;
        case 'x': {
            int val = 0;
            while (i < end && is_xdigit_ch((unsigned char)s[i])) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        case 'u': {
            int val = 0;
            for (int k = 0; k < 4 && i < end && is_xdigit_ch((unsigned char)s[i]); k++) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        case 'U': {
            int val = 0;
            for (int k = 0; k < 8 && i < end && is_xdigit_ch((unsigned char)s[i]); k++) {
                char d = s[i++];
                int v = (d >= '0' && d <= '9') ? (d - '0') :
                        (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10);
                val = (val << 4) | v;
            }
            return val;
        }
        default:
            if (c >= '0' && c <= '7') {
                int val = c - '0';
                for (int k = 0; k < 2 && i < end && s[i] >= '0' && s[i] <= '7'; k++) {
                    val = (val << 3) | (s[i++] - '0');
                }
                return val;
            }
            return (unsigned char)c;
    }
}

GPUCC_HD int32_t decode_utf8_or_escape(const char* s, uint32_t& i, uint32_t end, bool is_wide) {
    if (i >= end) return 0;
    if (s[i] == '\\') {
        i++;
        int val = decode_escape_char(s, i, end);
        return is_wide ? (int32_t)val : (int32_t)(val & 0xFF);
    }
    unsigned char b0 = (unsigned char)s[i++];
    if (!is_wide || b0 < 0x80u) return (int32_t)b0;
    if ((b0 & 0xE0u) == 0xC0u && i < end) {
        unsigned char b1 = (unsigned char)s[i];
        if ((b1 & 0xC0u) == 0x80u) {
            i++;
            return (int32_t)(((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu));
        }
    } else if ((b0 & 0xF0u) == 0xE0u && i + 1u < end) {
        unsigned char b1 = (unsigned char)s[i];
        unsigned char b2 = (unsigned char)s[i + 1u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            i += 2u;
            return (int32_t)(((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu));
        }
    } else if ((b0 & 0xF8u) == 0xF0u && i + 2u < end) {
        unsigned char b1 = (unsigned char)s[i];
        unsigned char b2 = (unsigned char)s[i + 1u];
        unsigned char b3 = (unsigned char)s[i + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            i += 3u;
            return (int32_t)(((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                             ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu));
        }
    }
    return (int32_t)b0;
}

// ============================================================
// Shared 9-State Lexical DFA Monoid (used by Preprocessor & Lexer)
// ============================================================
#ifdef __CUDACC__
__device__ __forceinline__ uint64_t dfa_pack(
    uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
    uint64_t s4, uint64_t s5, uint64_t s6, uint64_t s7, uint64_t s8)
{
    return (s0) | (s1<<4) | (s2<<8) | (s3<<12) | (s4<<16) | (s5<<20) | (s6<<24) | (s7<<28) | (s8<<32);
}

__device__ __forceinline__ uint64_t dfa_char_trans(unsigned char c) {
    switch (c) {
        case '/':  return dfa_pack(S_SLASH, S_LCOM, S_BCOM, S_STR, S_STR, S_CHR, S_CHR, S_LCOM, S_CODE);
        case '*':  return dfa_pack(S_CODE,  S_LCOM, S_BSTAR, S_STR, S_STR, S_CHR, S_CHR, S_BCOM, S_BSTAR);
        case '"':  return dfa_pack(S_STR,   S_LCOM, S_BCOM, S_CODE, S_STR, S_CHR, S_CHR, S_STR,  S_BCOM);
        case '\'': return dfa_pack(S_CHR,   S_LCOM, S_BCOM, S_STR,  S_STR, S_CODE, S_CHR, S_CHR, S_BCOM);
        case '\\': return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR_E, S_STR, S_CHR_E, S_CHR, S_CODE, S_BCOM);
        case '\n': return dfa_pack(S_CODE,  S_CODE, S_BCOM, S_CODE, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
        case '\0': return dfa_pack(S_CODE,  S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE, S_CODE);
        default:   return dfa_pack(S_CODE,  S_LCOM, S_BCOM, S_STR,  S_STR, S_CHR,  S_CHR, S_CODE, S_BCOM);
    }
}

struct DfaComposeOp {
    __device__ __forceinline__ uint64_t operator()(const uint64_t& f, const uint64_t& g) const {
        uint64_t r = 0;
        #pragma unroll
        for (int s = 0; s < 9; s++) {
            uint32_t mid = (uint32_t)((f >> (s * 4)) & 0xFULL);
            uint64_t dst = (g >> (mid * 4)) & 0xFULL;
            r |= (dst << (s * 4));
        }
        return r;
    }
};

__device__ __forceinline__ uint8_t dfa_apply(uint64_t f, uint8_t st) {
    return (uint8_t)((f >> (st * 4)) & 0xFULL);
}
#endif
