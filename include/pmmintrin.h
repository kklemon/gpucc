// SSE3 intrinsics
#ifndef _GPUCC_PMMINTRIN_H
#define _GPUCC_PMMINTRIN_H

#include <emmintrin.h>

#define _MM_DENORMALS_ZERO_MASK 0x0040
#define _MM_DENORMALS_ZERO_ON   0x0040
#define _MM_DENORMALS_ZERO_OFF  0x0000
#define _MM_GET_DENORMALS_ZERO_MODE() (_mm_getcsr() & _MM_DENORMALS_ZERO_MASK)
#define _MM_SET_DENORMALS_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_DENORMALS_ZERO_MASK) | (m))

__GPUCC_SSE __m128 _mm_addsub_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf200d0, __a, __b); }
__GPUCC_SSE __m128d _mm_addsub_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600d0, __a, __b); }
__GPUCC_SSE __m128 _mm_hadd_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf2007c, __a, __b); }
__GPUCC_SSE __m128d _mm_hadd_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66007c, __a, __b); }
__GPUCC_SSE __m128 _mm_hsub_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf2007d, __a, __b); }
__GPUCC_SSE __m128d _mm_hsub_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66007d, __a, __b); }
__GPUCC_SSE __m128 _mm_movehdup_ps(__m128 __a) { return __builtin_gpucc_sse(0xf36016, __a); }
__GPUCC_SSE __m128 _mm_moveldup_ps(__m128 __a) { return __builtin_gpucc_sse(0xf36012, __a); }
__GPUCC_SSE __m128d _mm_movedup_pd(__m128d __a) { return __builtin_gpucc_sse(0xf26012, __a); }
__GPUCC_SSE __m128d _mm_loaddup_pd(const double *__p) { return (__m128d){ *__p, *__p }; }
__GPUCC_SSE __m128i _mm_lddqu_si128(const __m128i *__p) { return *__p; }

#endif
