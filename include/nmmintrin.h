// SSE4.2 intrinsics, without the string comparisons
#ifndef _GPUCC_NMMINTRIN_H
#define _GPUCC_NMMINTRIN_H

#include <smmintrin.h>
#include <popcntintrin.h>

__GPUCC_SSE __m128i _mm_cmpgt_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660137, __a, __b); }
__GPUCC_SSE unsigned _mm_crc32_u8(unsigned __c, unsigned char __v) { return __builtin_gpucc_sse(0xf271f0, __c, __v); }
__GPUCC_SSE unsigned _mm_crc32_u16(unsigned __c, unsigned short __v) { return _mm_crc32_u8(_mm_crc32_u8(__c, __v & 255), __v >> 8); }
__GPUCC_SSE unsigned _mm_crc32_u32(unsigned __c, unsigned __v) { return __builtin_gpucc_sse(0xf271f1, __c, __v); }
__GPUCC_SSE unsigned long long _mm_crc32_u64(unsigned long long __c, unsigned long long __v) { return __builtin_gpucc_sse(0xf275f1, __c, __v); }

#endif
