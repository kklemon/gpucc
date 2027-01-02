// SSSE3 intrinsics
#ifndef _GPUCC_TMMINTRIN_H
#define _GPUCC_TMMINTRIN_H

#include <pmmintrin.h>

__GPUCC_SSE __m128i _mm_shuffle_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660100, __a, __b); }
__GPUCC_SSE __m128i _mm_hadd_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660101, __a, __b); }
__GPUCC_SSE __m128i _mm_hadd_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660102, __a, __b); }
__GPUCC_SSE __m128i _mm_hadds_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660103, __a, __b); }
__GPUCC_SSE __m128i _mm_maddubs_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660104, __a, __b); }
__GPUCC_SSE __m128i _mm_hsub_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660105, __a, __b); }
__GPUCC_SSE __m128i _mm_hsub_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660106, __a, __b); }
__GPUCC_SSE __m128i _mm_hsubs_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660107, __a, __b); }
__GPUCC_SSE __m128i _mm_sign_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660108, __a, __b); }
__GPUCC_SSE __m128i _mm_sign_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660109, __a, __b); }
__GPUCC_SSE __m128i _mm_sign_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66010a, __a, __b); }
__GPUCC_SSE __m128i _mm_mulhrs_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66010b, __a, __b); }
__GPUCC_SSE __m128i _mm_abs_epi8(__m128i __a) { return __builtin_gpucc_sse(0x66611c, __a); }
__GPUCC_SSE __m128i _mm_abs_epi16(__m128i __a) { return __builtin_gpucc_sse(0x66611d, __a); }
__GPUCC_SSE __m128i _mm_abs_epi32(__m128i __a) { return __builtin_gpucc_sse(0x66611e, __a); }
#define _mm_alignr_epi8(a, b, n) __builtin_gpucc_sse(0x66020f, (__m128i)(a), (__m128i)(b), (n) & 255)

#endif
