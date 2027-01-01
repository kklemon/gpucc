// SSE4.1 intrinsics
#ifndef _GPUCC_SMMINTRIN_H
#define _GPUCC_SMMINTRIN_H

#include <tmmintrin.h>

#define _MM_FROUND_TO_NEAREST_INT 0x00
#define _MM_FROUND_TO_NEG_INF     0x01
#define _MM_FROUND_TO_POS_INF     0x02
#define _MM_FROUND_TO_ZERO        0x03
#define _MM_FROUND_CUR_DIRECTION  0x04
#define _MM_FROUND_RAISE_EXC      0x00
#define _MM_FROUND_NO_EXC         0x08
#define _MM_FROUND_NINT           0x00
#define _MM_FROUND_FLOOR          0x01
#define _MM_FROUND_CEIL           0x02
#define _MM_FROUND_TRUNC          0x03
#define _MM_FROUND_RINT           0x04
#define _MM_FROUND_NEARBYINT      0x0c

__GPUCC_SSE __m128i _mm_cmpeq_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660129, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660138, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013c, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013a, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013e, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660139, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013d, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epu32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013b, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epu32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66013f, __a, __b); }
__GPUCC_SSE __m128i _mm_mullo_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660140, __a, __b); }
__GPUCC_SSE __m128i _mm_mul_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660128, __a, __b); }
__GPUCC_SSE __m128i _mm_packus_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66012b, __a, __b); }
__GPUCC_SSE __m128i _mm_minpos_epu16(__m128i __a) { return __builtin_gpucc_sse(0x666141, __a); }
__GPUCC_SSE __m128i _mm_cvtepi8_epi16(__m128i __a) { return __builtin_gpucc_sse(0x666120, __a); }
__GPUCC_SSE __m128i _mm_cvtepu8_epi16(__m128i __a) { return __builtin_gpucc_sse(0x666130, __a); }
__GPUCC_SSE __m128i _mm_cvtepi8_epi32(__m128i __a) { return __builtin_gpucc_sse(0x666121, __a); }
__GPUCC_SSE __m128i _mm_cvtepu8_epi32(__m128i __a) { return __builtin_gpucc_sse(0x666131, __a); }
__GPUCC_SSE __m128i _mm_cvtepi8_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666122, __a); }
__GPUCC_SSE __m128i _mm_cvtepu8_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666132, __a); }
__GPUCC_SSE __m128i _mm_cvtepi16_epi32(__m128i __a) { return __builtin_gpucc_sse(0x666123, __a); }
__GPUCC_SSE __m128i _mm_cvtepu16_epi32(__m128i __a) { return __builtin_gpucc_sse(0x666133, __a); }
__GPUCC_SSE __m128i _mm_cvtepi16_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666124, __a); }
__GPUCC_SSE __m128i _mm_cvtepu16_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666134, __a); }
__GPUCC_SSE __m128i _mm_cvtepi32_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666125, __a); }
__GPUCC_SSE __m128i _mm_cvtepu32_epi64(__m128i __a) { return __builtin_gpucc_sse(0x666135, __a); }
__GPUCC_SSE __m128i _mm_stream_load_si128(__m128i *__p) { return *__p; }
__GPUCC_SSE __m128i _mm_blendv_epi8(__m128i __a, __m128i __b, __m128i __m) { return (__b & (__m128i)((__v16qs)__m < 0)) | (__a & ~(__m128i)((__v16qs)__m < 0)); }
__GPUCC_SSE __m128 _mm_blendv_ps(__m128 __a, __m128 __b, __m128 __m) { return (__m128)(((__v4si)__b & ((__v4si)__m < 0)) | ((__v4si)__a & ~((__v4si)__m < 0))); }
__GPUCC_SSE __m128d _mm_blendv_pd(__m128d __a, __m128d __b, __m128d __m) { return (__m128d)(((__v2di)__b & ((__v2di)__m < 0)) | ((__v2di)__a & ~((__v2di)__m < 0))); }
#define _mm_blend_epi16(a, b, n) __builtin_gpucc_sse(0x66020e, (__m128i)(a), (__m128i)(b), (n) & 255)
#define _mm_blend_ps(a, b, n) __builtin_gpucc_sse(0x66020c, (__m128)(a), (__m128)(b), (n) & 255)
#define _mm_blend_pd(a, b, n) __builtin_gpucc_sse(0x66020d, (__m128d)(a), (__m128d)(b), (n) & 255)
#define _mm_dp_ps(a, b, n) __builtin_gpucc_sse(0x660240, (__m128)(a), (__m128)(b), (n) & 255)
#define _mm_dp_pd(a, b, n) __builtin_gpucc_sse(0x660241, (__m128d)(a), (__m128d)(b), (n) & 255)
#define _mm_mpsadbw_epu8(a, b, n) __builtin_gpucc_sse(0x660242, (__m128i)(a), (__m128i)(b), (n) & 255)
#define _mm_insert_ps(a, b, n) __builtin_gpucc_sse(0x660221, (__m128)(a), (__m128)(b), (n) & 255)
#define _mm_round_ps(a, n) __builtin_gpucc_sse(0x666208, (__m128)(a), (n) & 255)
#define _mm_round_pd(a, n) __builtin_gpucc_sse(0x666209, (__m128d)(a), (n) & 255)
#define _mm_round_ss(a, b, n) __builtin_gpucc_sse(0x66020a, (__m128)(a), (__m128)(b), (n) & 255)
#define _mm_round_sd(a, b, n) __builtin_gpucc_sse(0x66020b, (__m128d)(a), (__m128d)(b), (n) & 255)
#define _mm_floor_ps(a) _mm_round_ps(a, _MM_FROUND_FLOOR)
#define _mm_floor_pd(a) _mm_round_pd(a, _MM_FROUND_FLOOR)
#define _mm_floor_ss(a, b) _mm_round_ss(a, b, _MM_FROUND_FLOOR)
#define _mm_floor_sd(a, b) _mm_round_sd(a, b, _MM_FROUND_FLOOR)
#define _mm_ceil_ps(a) _mm_round_ps(a, _MM_FROUND_CEIL)
#define _mm_ceil_pd(a) _mm_round_pd(a, _MM_FROUND_CEIL)
#define _mm_ceil_ss(a, b) _mm_round_ss(a, b, _MM_FROUND_CEIL)
#define _mm_ceil_sd(a, b) _mm_round_sd(a, b, _MM_FROUND_CEIL)
__GPUCC_SSE int _mm_testz_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x663117, __a, __b, 4); }
__GPUCC_SSE int _mm_testc_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x663117, __a, __b, 2); }
__GPUCC_SSE int _mm_testnzc_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x663117, __a, __b, 7); }
#define _mm_test_all_zeros(a, m) _mm_testz_si128(a, m)
#define _mm_test_mix_ones_zeros(a, m) _mm_testnzc_si128(a, m)
__GPUCC_SSE int _mm_test_all_ones(__m128i __a) { return __builtin_gpucc_sse(0x663117, __a, (__m128i){ -1, -1 }, 2); }
#define _mm_extract_epi8(a, n) ((int)((__v16qu)(__m128i)(a))[(n) & 15])
#define _mm_extract_epi32(a, n) (((__v4si)(__m128i)(a))[(n) & 3] + 0)
#define _mm_extract_epi64(a, n) (((__v2di)(__m128i)(a))[(n) & 1] + 0)
#define _mm_extract_ps(a, n) (((__v4si)(__m128)(a))[(n) & 3] + 0)
#define _MM_EXTRACT_FLOAT(d, a, n) ((d) = (a)[(n) & 3])
#define _MM_MK_INSERTPS_NDX(s, d, m) (((s) << 6) | ((d) << 4) | (m))
#define _mm_insert_epi8(a, x, n) __builtin_gpucc_sse(0x662220, (__m128i)(a), (int)(x), (n) & 15)
#define _mm_insert_epi32(a, x, n) __builtin_gpucc_sse(0x662222, (__m128i)(a), (int)(x), (n) & 3)
#define _mm_insert_epi64(a, x, n) __builtin_gpucc_sse(0x662622, (__m128i)(a), (long long)(x), (n) & 1)

#endif
