// MMX intrinsics on SSE registers
#ifndef _GPUCC_MMINTRIN_H
#define _GPUCC_MMINTRIN_H

typedef int __m64 __attribute__((__vector_size__(8), __may_alias__));
typedef int __v2si __attribute__((__vector_size__(8)));
typedef short __v4hi __attribute__((__vector_size__(8)));
typedef signed char __v8qi __attribute__((__vector_size__(8)));
typedef unsigned short __v4hu __attribute__((__vector_size__(8)));
typedef long long __v1di __attribute__((__vector_size__(8)));

#define __GPUCC_SSE static __inline__ __attribute__((__always_inline__, __unused__))

__GPUCC_SSE void _mm_empty(void) { (void)0; }
__GPUCC_SSE __m64 _mm_cvtsi32_si64(int __i) { return (__m64){ __i, 0 }; }
__GPUCC_SSE int _mm_cvtsi64_si32(__m64 __a) { return __a[0]; }
__GPUCC_SSE __m64 _mm_cvtsi64_m64(long long __i) { return (__m64)__i; }
__GPUCC_SSE long long _mm_cvtm64_si64(__m64 __a) { return (long long)__a; }
__GPUCC_SSE __m64 _mm_cvtsi64x_si64(long long __i) { return (__m64)__i; }
__GPUCC_SSE long long _mm_cvtsi64_si64x(__m64 __a) { return (long long)__a; }
__GPUCC_SSE __m64 _mm_setzero_si64(void) { return (__m64){ 0, 0 }; }
__GPUCC_SSE __m64 _mm_set_pi32(int __b, int __a) { return (__m64){ __a, __b }; }
__GPUCC_SSE __m64 _mm_set_pi16(short __d, short __c, short __b, short __a) { return (__m64)(__v4hi){ __a, __b, __c, __d }; }
__GPUCC_SSE __m64 _mm_set1_pi32(int __a) { return (__m64){ __a, __a }; }
__GPUCC_SSE __m64 _mm_set1_pi16(short __a) { return (__m64)(__v4hi){ __a, __a, __a, __a }; }
__GPUCC_SSE __m64 _mm_set1_pi8(char __a) { return (__m64)(__v8qi){ __a, __a, __a, __a, __a, __a, __a, __a }; }
__GPUCC_SSE __m64 _mm_add_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600fc, __a, __b); }
__GPUCC_SSE __m64 _mm_add_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600fd, __a, __b); }
__GPUCC_SSE __m64 _mm_add_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600fe, __a, __b); }
__GPUCC_SSE __m64 _mm_add_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d4, __a, __b); }
__GPUCC_SSE __m64 _mm_adds_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600ec, __a, __b); }
__GPUCC_SSE __m64 _mm_adds_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600ed, __a, __b); }
__GPUCC_SSE __m64 _mm_adds_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600dc, __a, __b); }
__GPUCC_SSE __m64 _mm_adds_pu16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600dd, __a, __b); }
__GPUCC_SSE __m64 _mm_sub_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f8, __a, __b); }
__GPUCC_SSE __m64 _mm_sub_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f9, __a, __b); }
__GPUCC_SSE __m64 _mm_sub_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600fa, __a, __b); }
__GPUCC_SSE __m64 _mm_sub_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600fb, __a, __b); }
__GPUCC_SSE __m64 _mm_subs_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e8, __a, __b); }
__GPUCC_SSE __m64 _mm_subs_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e9, __a, __b); }
__GPUCC_SSE __m64 _mm_subs_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d8, __a, __b); }
__GPUCC_SSE __m64 _mm_subs_pu16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d9, __a, __b); }
__GPUCC_SSE __m64 _mm_madd_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f5, __a, __b); }
__GPUCC_SSE __m64 _mm_mulhi_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e5, __a, __b); }
__GPUCC_SSE __m64 _mm_mullo_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d5, __a, __b); }
__GPUCC_SSE __m64 _mm_and_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600db, __a, __b); }
__GPUCC_SSE __m64 _mm_andnot_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600df, __a, __b); }
__GPUCC_SSE __m64 _mm_or_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600eb, __a, __b); }
__GPUCC_SSE __m64 _mm_xor_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600ef, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpeq_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660074, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpeq_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660075, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpeq_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660076, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpgt_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660064, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpgt_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660065, __a, __b); }
__GPUCC_SSE __m64 _mm_cmpgt_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660066, __a, __b); }
__GPUCC_SSE __m64 _mm_unpacklo_pi8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660060, __a, __b); }
__GPUCC_SSE __m64 _mm_unpacklo_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660061, __a, __b); }
__GPUCC_SSE __m64 _mm_unpacklo_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x660062, __a, __b); }
__GPUCC_SSE __m64 _mm_sll_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f1, __a, __b); }
__GPUCC_SSE __m64 _mm_sll_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f2, __a, __b); }
__GPUCC_SSE __m64 _mm_sll_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f3, __a, __b); }
__GPUCC_SSE __m64 _mm_srl_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d1, __a, __b); }
__GPUCC_SSE __m64 _mm_srl_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d2, __a, __b); }
__GPUCC_SSE __m64 _mm_srl_si64(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600d3, __a, __b); }
__GPUCC_SSE __m64 _mm_sra_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e1, __a, __b); }
__GPUCC_SSE __m64 _mm_sra_pi32(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e2, __a, __b); }
__GPUCC_SSE __m64 _mm_slli_pi16(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600f1, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_slli_pi32(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600f2, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_slli_si64(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600f3, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_srli_pi16(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600d1, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_srli_pi32(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600d2, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_srli_si64(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600d3, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_srai_pi16(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600e1, __a, (__m64){ __n, 0 }); }
__GPUCC_SSE __m64 _mm_srai_pi32(__m64 __a, int __n) { return __builtin_gpucc_sse(0x6600e2, __a, (__m64){ __n, 0 }); }

#endif
