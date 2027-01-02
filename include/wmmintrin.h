// AES and carry-less multiplication intrinsics
#ifndef _GPUCC_WMMINTRIN_H
#define _GPUCC_WMMINTRIN_H

#include <emmintrin.h>

__GPUCC_SSE __m128i _mm_aesenc_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6601dc, __a, __b); }
__GPUCC_SSE __m128i _mm_aesenclast_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6601dd, __a, __b); }
__GPUCC_SSE __m128i _mm_aesdec_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6601de, __a, __b); }
__GPUCC_SSE __m128i _mm_aesdeclast_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6601df, __a, __b); }
__GPUCC_SSE __m128i _mm_aesimc_si128(__m128i __a) { return __builtin_gpucc_sse(0x6661db, __a); }
#define _mm_aeskeygenassist_si128(a, n) __builtin_gpucc_sse(0x6662df, (__m128i)(a), (n) & 255)
#define _mm_clmulepi64_si128(a, b, n) __builtin_gpucc_sse(0x660244, (__m128i)(a), (__m128i)(b), (n) & 255)

#endif
