// SSE2 intrinsics
#ifndef _GPUCC_EMMINTRIN_H
#define _GPUCC_EMMINTRIN_H

#include <xmmintrin.h>

typedef double __m128d __attribute__((__vector_size__(16), __may_alias__));
typedef long long __m128i __attribute__((__vector_size__(16), __may_alias__));
typedef double __m128d_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef long long __m128i_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef double __v2df __attribute__((__vector_size__(16)));
typedef long long __v2di __attribute__((__vector_size__(16)));
typedef unsigned long long __v2du __attribute__((__vector_size__(16)));
typedef unsigned __v4su __attribute__((__vector_size__(16)));
typedef short __v8hi __attribute__((__vector_size__(16)));
typedef unsigned short __v8hu __attribute__((__vector_size__(16)));
typedef char __v16qi __attribute__((__vector_size__(16)));
typedef signed char __v16qs __attribute__((__vector_size__(16)));
typedef unsigned char __v16qu __attribute__((__vector_size__(16)));

#define _MM_SHUFFLE2(b, a) (((b) << 1) | (a))

__GPUCC_SSE __m128 _mm_castpd_ps(__m128d __a) { return (__m128)__a; }
__GPUCC_SSE __m128i _mm_castpd_si128(__m128d __a) { return (__m128i)__a; }
__GPUCC_SSE __m128d _mm_castps_pd(__m128 __a) { return (__m128d)__a; }
__GPUCC_SSE __m128i _mm_castps_si128(__m128 __a) { return (__m128i)__a; }
__GPUCC_SSE __m128d _mm_castsi128_pd(__m128i __a) { return (__m128d)__a; }
__GPUCC_SSE __m128 _mm_castsi128_ps(__m128i __a) { return (__m128)__a; }
__GPUCC_SSE __m128d _mm_set_pd(double __b, double __a) { return (__m128d){ __a, __b }; }
__GPUCC_SSE __m128d _mm_setr_pd(double __a, double __b) { return (__m128d){ __a, __b }; }
__GPUCC_SSE __m128d _mm_set1_pd(double __a) { return (__m128d){ __a, __a }; }
__GPUCC_SSE __m128d _mm_set_pd1(double __a) { return (__m128d){ __a, __a }; }
__GPUCC_SSE __m128d _mm_setzero_pd(void) { return (__m128d){ 0 }; }
__GPUCC_SSE __m128d _mm_undefined_pd(void) { return (__m128d){ 0 }; }
__GPUCC_SSE __m128d _mm_set_sd(double __a) { return (__m128d){ __a }; }
__GPUCC_SSE __m128d _mm_load_pd(const double *__p) { return *(const __m128d *)__p; }
__GPUCC_SSE __m128d _mm_loadu_pd(const double *__p) { return *(const __m128d_u *)__p; }
__GPUCC_SSE __m128d _mm_load1_pd(const double *__p) { return (__m128d){ *__p, *__p }; }
__GPUCC_SSE __m128d _mm_load_pd1(const double *__p) { return (__m128d){ *__p, *__p }; }
__GPUCC_SSE __m128d _mm_load_sd(const double *__p) { return (__m128d){ *__p }; }
__GPUCC_SSE __m128d _mm_loadr_pd(const double *__p) { return (__m128d){ __p[1], __p[0] }; }
__GPUCC_SSE __m128d _mm_loadl_pd(__m128d __a, const double *__p) { return (__m128d){ *__p, __a[1] }; }
__GPUCC_SSE __m128d _mm_loadh_pd(__m128d __a, const double *__p) { return (__m128d){ __a[0], *__p }; }
__GPUCC_SSE void _mm_store_pd(double *__p, __m128d __a) { *(__m128d *)__p = __a; }
__GPUCC_SSE void _mm_storeu_pd(double *__p, __m128d __a) { *(__m128d_u *)__p = __a; }
__GPUCC_SSE void _mm_stream_pd(double *__p, __m128d __a) { *(__m128d *)__p = __a; }
__GPUCC_SSE void _mm_store_sd(double *__p, __m128d __a) { *__p = __a[0]; }
__GPUCC_SSE void _mm_storel_pd(double *__p, __m128d __a) { *__p = __a[0]; }
__GPUCC_SSE void _mm_storeh_pd(double *__p, __m128d __a) { *__p = __a[1]; }
__GPUCC_SSE void _mm_store1_pd(double *__p, __m128d __a) { *(__m128d *)__p = (__m128d){ __a[0], __a[0] }; }
__GPUCC_SSE void _mm_store_pd1(double *__p, __m128d __a) { *(__m128d *)__p = (__m128d){ __a[0], __a[0] }; }
__GPUCC_SSE void _mm_storer_pd(double *__p, __m128d __a) { *(__m128d *)__p = (__m128d){ __a[1], __a[0] }; }
__GPUCC_SSE double _mm_cvtsd_f64(__m128d __a) { return __a[0]; }

__GPUCC_SSE __m128d _mm_add_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660058, __a, __b); }
__GPUCC_SSE __m128d _mm_add_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20058, __a, __b); }
__GPUCC_SSE __m128d _mm_sub_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66005c, __a, __b); }
__GPUCC_SSE __m128d _mm_sub_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf2005c, __a, __b); }
__GPUCC_SSE __m128d _mm_mul_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660059, __a, __b); }
__GPUCC_SSE __m128d _mm_mul_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20059, __a, __b); }
__GPUCC_SSE __m128d _mm_div_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66005e, __a, __b); }
__GPUCC_SSE __m128d _mm_div_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf2005e, __a, __b); }
__GPUCC_SSE __m128d _mm_min_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66005d, __a, __b); }
__GPUCC_SSE __m128d _mm_min_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf2005d, __a, __b); }
__GPUCC_SSE __m128d _mm_max_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x66005f, __a, __b); }
__GPUCC_SSE __m128d _mm_max_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf2005f, __a, __b); }
__GPUCC_SSE __m128d _mm_sqrt_pd(__m128d __a) { return __builtin_gpucc_sse(0x666051, __a); }
__GPUCC_SSE __m128d _mm_sqrt_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20051, __a, __b); }
__GPUCC_SSE __m128d _mm_and_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660054, __a, __b); }
__GPUCC_SSE __m128d _mm_andnot_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660055, __a, __b); }
__GPUCC_SSE __m128d _mm_or_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660056, __a, __b); }
__GPUCC_SSE __m128d _mm_xor_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660057, __a, __b); }
__GPUCC_SSE __m128d _mm_unpacklo_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660014, __a, __b); }
__GPUCC_SSE __m128d _mm_unpackhi_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x660015, __a, __b); }
__GPUCC_SSE __m128d _mm_cmpeq_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 0); }
__GPUCC_SSE __m128d _mm_cmpeq_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 0); }
__GPUCC_SSE __m128d _mm_cmplt_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 1); }
__GPUCC_SSE __m128d _mm_cmplt_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 1); }
__GPUCC_SSE __m128d _mm_cmple_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 2); }
__GPUCC_SSE __m128d _mm_cmple_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 2); }
__GPUCC_SSE __m128d _mm_cmpneq_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 4); }
__GPUCC_SSE __m128d _mm_cmpneq_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 4); }
__GPUCC_SSE __m128d _mm_cmpnlt_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 5); }
__GPUCC_SSE __m128d _mm_cmpnlt_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 5); }
__GPUCC_SSE __m128d _mm_cmpnle_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 6); }
__GPUCC_SSE __m128d _mm_cmpnle_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 6); }
__GPUCC_SSE __m128d _mm_cmpord_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 7); }
__GPUCC_SSE __m128d _mm_cmpord_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 7); }
__GPUCC_SSE __m128d _mm_cmpunord_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __a, __b, 3); }
__GPUCC_SSE __m128d _mm_cmpunord_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf200c2, __a, __b, 3); }
__GPUCC_SSE __m128d _mm_cmpgt_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __b, __a, 1); }
__GPUCC_SSE __m128d _mm_cmpgt_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20010, __a, __builtin_gpucc_sse(0xf200c2, __b, __a, 1)); }
__GPUCC_SSE __m128d _mm_cmpge_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __b, __a, 2); }
__GPUCC_SSE __m128d _mm_cmpge_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20010, __a, __builtin_gpucc_sse(0xf200c2, __b, __a, 2)); }
__GPUCC_SSE __m128d _mm_cmpngt_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __b, __a, 5); }
__GPUCC_SSE __m128d _mm_cmpngt_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20010, __a, __builtin_gpucc_sse(0xf200c2, __b, __a, 5)); }
__GPUCC_SSE __m128d _mm_cmpnge_pd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0x6600c2, __b, __a, 6); }
__GPUCC_SSE __m128d _mm_cmpnge_sd(__m128d __a, __m128d __b) { return __builtin_gpucc_sse(0xf20010, __a, __builtin_gpucc_sse(0xf200c2, __b, __a, 6)); }
__GPUCC_SSE int _mm_comieq_sd(__m128d __a, __m128d __b) { return __a[0] == __b[0]; }
__GPUCC_SSE int _mm_ucomieq_sd(__m128d __a, __m128d __b) { return __a[0] == __b[0]; }
__GPUCC_SSE int _mm_comilt_sd(__m128d __a, __m128d __b) { return __a[0] < __b[0]; }
__GPUCC_SSE int _mm_ucomilt_sd(__m128d __a, __m128d __b) { return __a[0] < __b[0]; }
__GPUCC_SSE int _mm_comile_sd(__m128d __a, __m128d __b) { return __a[0] <= __b[0]; }
__GPUCC_SSE int _mm_ucomile_sd(__m128d __a, __m128d __b) { return __a[0] <= __b[0]; }
__GPUCC_SSE int _mm_comigt_sd(__m128d __a, __m128d __b) { return __a[0] > __b[0]; }
__GPUCC_SSE int _mm_ucomigt_sd(__m128d __a, __m128d __b) { return __a[0] > __b[0]; }
__GPUCC_SSE int _mm_comige_sd(__m128d __a, __m128d __b) { return __a[0] >= __b[0]; }
__GPUCC_SSE int _mm_ucomige_sd(__m128d __a, __m128d __b) { return __a[0] >= __b[0]; }
__GPUCC_SSE int _mm_comineq_sd(__m128d __a, __m128d __b) { return __a[0] != __b[0]; }
__GPUCC_SSE int _mm_ucomineq_sd(__m128d __a, __m128d __b) { return __a[0] != __b[0]; }
__GPUCC_SSE __m128d _mm_move_sd(__m128d __a, __m128d __b) { return (__m128d){ __b[0], __a[1] }; }
__GPUCC_SSE int _mm_movemask_pd(__m128d __a) { return __builtin_gpucc_sse(0x661050, __a); }
#define _mm_shuffle_pd(a, b, n) __builtin_gpucc_sse(0x6600c6, (__m128d)(a), (__m128d)(b), (n) & 255)

__GPUCC_SSE __m128d _mm_cvtepi32_pd(__m128i __a) { return (__m128d)__builtin_gpucc_sse(0xf360e6, __a); }
__GPUCC_SSE __m128 _mm_cvtepi32_ps(__m128i __a) { return (__m128)__builtin_gpucc_sse(0x00605b, __a); }
__GPUCC_SSE __m128i _mm_cvtpd_epi32(__m128d __a) { return (__m128i)__builtin_gpucc_sse(0xf260e6, __a); }
__GPUCC_SSE __m128 _mm_cvtpd_ps(__m128d __a) { return (__m128)__builtin_gpucc_sse(0x66605a, __a); }
__GPUCC_SSE __m128i _mm_cvtps_epi32(__m128 __a) { return (__m128i)__builtin_gpucc_sse(0x66605b, __a); }
__GPUCC_SSE __m128d _mm_cvtps_pd(__m128 __a) { return (__m128d)__builtin_gpucc_sse(0x00605a, __a); }
__GPUCC_SSE __m128i _mm_cvttpd_epi32(__m128d __a) { return (__m128i)__builtin_gpucc_sse(0x6660e6, __a); }
__GPUCC_SSE __m128i _mm_cvttps_epi32(__m128 __a) { return (__m128i)__builtin_gpucc_sse(0xf3605b, __a); }
__GPUCC_SSE int _mm_cvtsd_si32(__m128d __a) { return __builtin_gpucc_sse(0xf2102d, __a); }
__GPUCC_SSE int _mm_cvttsd_si32(__m128d __a) { return __builtin_gpucc_sse(0xf2102c, __a); }
__GPUCC_SSE long long _mm_cvtsd_si64(__m128d __a) { return __builtin_gpucc_sse(0xf2142d, __a); }
__GPUCC_SSE long long _mm_cvttsd_si64(__m128d __a) { return __builtin_gpucc_sse(0xf2142c, __a); }
__GPUCC_SSE long long _mm_cvtsd_si64x(__m128d __a) { return __builtin_gpucc_sse(0xf2142d, __a); }
__GPUCC_SSE long long _mm_cvttsd_si64x(__m128d __a) { return __builtin_gpucc_sse(0xf2142c, __a); }
__GPUCC_SSE __m128 _mm_cvtsd_ss(__m128 __a, __m128d __b) { return __builtin_gpucc_sse(0xf2005a, __a, __b); }
__GPUCC_SSE __m128d _mm_cvtss_sd(__m128d __a, __m128 __b) { return __builtin_gpucc_sse(0xf3005a, __a, __b); }
__GPUCC_SSE __m128d _mm_cvtsi32_sd(__m128d __a, int __b) { return __builtin_gpucc_sse(0xf2202a, __a, __b); }
__GPUCC_SSE __m128d _mm_cvtsi64_sd(__m128d __a, long long __b) { return __builtin_gpucc_sse(0xf2242a, __a, __b); }
__GPUCC_SSE __m128d _mm_cvtsi64x_sd(__m128d __a, long long __b) { return __builtin_gpucc_sse(0xf2242a, __a, __b); }

__GPUCC_SSE __m128i _mm_setzero_si128(void) { return (__m128i){ 0 }; }
__GPUCC_SSE __m128i _mm_undefined_si128(void) { return (__m128i){ 0 }; }
__GPUCC_SSE __m128i _mm_set_epi64x(long long __b, long long __a) { return (__m128i){ __a, __b }; }
__GPUCC_SSE __m128i _mm_set_epi64(__m64 __b, __m64 __a) { return (__m128i){ (long long)__a, (long long)__b }; }
__GPUCC_SSE __m128i _mm_set1_epi64x(long long __a) { return (__m128i){ __a, __a }; }
__GPUCC_SSE __m128i _mm_set1_epi64(__m64 __a) { return (__m128i){ (long long)__a, (long long)__a }; }
__GPUCC_SSE __m128i _mm_setr_epi64(__m64 __a, __m64 __b) { return (__m128i){ (long long)__a, (long long)__b }; }
__GPUCC_SSE __m128i _mm_set_epi32(int __e3, int __e2, int __e1, int __e0) { return (__m128i)(__v4si){ __e0, __e1, __e2, __e3 }; }
__GPUCC_SSE __m128i _mm_setr_epi32(int __e0, int __e1, int __e2, int __e3) { return (__m128i)(__v4si){ __e0, __e1, __e2, __e3 }; }
__GPUCC_SSE __m128i _mm_set1_epi32(int __a) { return (__m128i)(__v4si){ __a, __a, __a, __a }; }
__GPUCC_SSE __m128i _mm_set_epi16(short __e7, short __e6, short __e5, short __e4, short __e3, short __e2, short __e1, short __e0) { return (__m128i)(__v8hi){ __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7 }; }
__GPUCC_SSE __m128i _mm_setr_epi16(short __e0, short __e1, short __e2, short __e3, short __e4, short __e5, short __e6, short __e7) { return (__m128i)(__v8hi){ __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7 }; }
__GPUCC_SSE __m128i _mm_set1_epi16(short __a) { return (__m128i)(__v8hi){ __a, __a, __a, __a, __a, __a, __a, __a }; }
__GPUCC_SSE __m128i _mm_set_epi8(char __e15, char __e14, char __e13, char __e12, char __e11, char __e10, char __e9, char __e8, char __e7, char __e6, char __e5, char __e4, char __e3, char __e2, char __e1, char __e0) { return (__m128i)(__v16qi){ __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7, __e8, __e9, __e10, __e11, __e12, __e13, __e14, __e15 }; }
__GPUCC_SSE __m128i _mm_setr_epi8(char __e0, char __e1, char __e2, char __e3, char __e4, char __e5, char __e6, char __e7, char __e8, char __e9, char __e10, char __e11, char __e12, char __e13, char __e14, char __e15) { return (__m128i)(__v16qi){ __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7, __e8, __e9, __e10, __e11, __e12, __e13, __e14, __e15 }; }
__GPUCC_SSE __m128i _mm_set1_epi8(char __a) { return (__m128i)(__v16qi){ __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a, __a }; }
__GPUCC_SSE __m128i _mm_load_si128(const __m128i *__p) { return *__p; }
__GPUCC_SSE __m128i _mm_loadu_si128(const __m128i_u *__p) { return *__p; }
__GPUCC_SSE __m128i _mm_loadl_epi64(const __m128i_u *__p) { return (__m128i){ *(const long long *)__p, 0 }; }
__GPUCC_SSE __m128i _mm_loadu_si64(const void *__p) { return (__m128i){ *(const long long *)__p, 0 }; }
__GPUCC_SSE __m128i _mm_loadu_si32(const void *__p) { return (__m128i)(__v4si){ *(const int *)__p }; }
__GPUCC_SSE __m128i _mm_loadu_si16(const void *__p) { return (__m128i)(__v8hi){ *(const short *)__p }; }
__GPUCC_SSE void _mm_store_si128(__m128i *__p, __m128i __a) { *__p = __a; }
__GPUCC_SSE void _mm_storeu_si128(__m128i_u *__p, __m128i __a) { *__p = __a; }
__GPUCC_SSE void _mm_stream_si128(__m128i *__p, __m128i __a) { *__p = __a; }
__GPUCC_SSE void _mm_storel_epi64(__m128i_u *__p, __m128i __a) { *(long long *)__p = __a[0]; }
__GPUCC_SSE void _mm_storeu_si64(void *__p, __m128i __a) { *(long long *)__p = __a[0]; }
__GPUCC_SSE void _mm_storeu_si32(void *__p, __m128i __a) { *(int *)__p = ((__v4si)__a)[0]; }
__GPUCC_SSE void _mm_storeu_si16(void *__p, __m128i __a) { *(short *)__p = ((__v8hi)__a)[0]; }
__GPUCC_SSE void _mm_stream_si32(int *__p, int __a) { *__p = __a; }
__GPUCC_SSE void _mm_stream_si64(long long *__p, long long __a) { *__p = __a; }
__GPUCC_SSE void _mm_maskmoveu_si128(__m128i __a, __m128i __m, char *__p) { for (int __i = 0; __i < 16; __i++) if (((__v16qs)__m)[__i] < 0) __p[__i] = ((__v16qi)__a)[__i]; }
__GPUCC_SSE int _mm_cvtsi128_si32(__m128i __a) { return ((__v4si)__a)[0]; }
__GPUCC_SSE long long _mm_cvtsi128_si64(__m128i __a) { return __a[0]; }
__GPUCC_SSE long long _mm_cvtsi128_si64x(__m128i __a) { return __a[0]; }
__GPUCC_SSE __m128i _mm_cvtsi32_si128(int __a) { return (__m128i)(__v4si){ __a }; }
__GPUCC_SSE __m128i _mm_cvtsi64_si128(long long __a) { return (__m128i){ __a }; }
__GPUCC_SSE __m128i _mm_cvtsi64x_si128(long long __a) { return (__m128i){ __a }; }
__GPUCC_SSE __m128i _mm_move_epi64(__m128i __a) { return (__m128i){ __a[0] }; }
__GPUCC_SSE __m64 _mm_movepi64_pi64(__m128i __a) { return (__m64)__a[0]; }
__GPUCC_SSE __m128i _mm_movpi64_epi64(__m64 __a) { return (__m128i){ (long long)__a }; }

__GPUCC_SSE __m128i _mm_add_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600fc, __a, __b); }
__GPUCC_SSE __m128i _mm_add_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600fd, __a, __b); }
__GPUCC_SSE __m128i _mm_add_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600fe, __a, __b); }
__GPUCC_SSE __m128i _mm_add_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d4, __a, __b); }
__GPUCC_SSE __m128i _mm_sub_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f8, __a, __b); }
__GPUCC_SSE __m128i _mm_sub_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f9, __a, __b); }
__GPUCC_SSE __m128i _mm_sub_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600fa, __a, __b); }
__GPUCC_SSE __m128i _mm_sub_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600fb, __a, __b); }
__GPUCC_SSE __m128i _mm_adds_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600ec, __a, __b); }
__GPUCC_SSE __m128i _mm_adds_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600ed, __a, __b); }
__GPUCC_SSE __m128i _mm_adds_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600dc, __a, __b); }
__GPUCC_SSE __m128i _mm_adds_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600dd, __a, __b); }
__GPUCC_SSE __m128i _mm_subs_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e8, __a, __b); }
__GPUCC_SSE __m128i _mm_subs_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e9, __a, __b); }
__GPUCC_SSE __m128i _mm_subs_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d8, __a, __b); }
__GPUCC_SSE __m128i _mm_subs_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d9, __a, __b); }
__GPUCC_SSE __m128i _mm_madd_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f5, __a, __b); }
__GPUCC_SSE __m128i _mm_mulhi_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e5, __a, __b); }
__GPUCC_SSE __m128i _mm_mulhi_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e4, __a, __b); }
__GPUCC_SSE __m128i _mm_mullo_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d5, __a, __b); }
__GPUCC_SSE __m128i _mm_mul_epu32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f4, __a, __b); }
__GPUCC_SSE __m128i _mm_and_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600db, __a, __b); }
__GPUCC_SSE __m128i _mm_andnot_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600df, __a, __b); }
__GPUCC_SSE __m128i _mm_or_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600eb, __a, __b); }
__GPUCC_SSE __m128i _mm_xor_si128(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600ef, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpeq_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660074, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpeq_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660075, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpeq_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660076, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpgt_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660064, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpgt_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660065, __a, __b); }
__GPUCC_SSE __m128i _mm_cmpgt_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660066, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600ee, __a, __b); }
__GPUCC_SSE __m128i _mm_max_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600de, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600ea, __a, __b); }
__GPUCC_SSE __m128i _mm_min_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600da, __a, __b); }
__GPUCC_SSE __m128i _mm_avg_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e0, __a, __b); }
__GPUCC_SSE __m128i _mm_avg_epu16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e3, __a, __b); }
__GPUCC_SSE __m128i _mm_sad_epu8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f6, __a, __b); }
__GPUCC_SSE __m128i _mm_packs_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660063, __a, __b); }
__GPUCC_SSE __m128i _mm_packs_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66006b, __a, __b); }
__GPUCC_SSE __m128i _mm_packus_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660067, __a, __b); }
__GPUCC_SSE __m128i _mm_unpacklo_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660060, __a, __b); }
__GPUCC_SSE __m128i _mm_unpacklo_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660061, __a, __b); }
__GPUCC_SSE __m128i _mm_unpacklo_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660062, __a, __b); }
__GPUCC_SSE __m128i _mm_unpacklo_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66006c, __a, __b); }
__GPUCC_SSE __m128i _mm_unpackhi_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660068, __a, __b); }
__GPUCC_SSE __m128i _mm_unpackhi_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660069, __a, __b); }
__GPUCC_SSE __m128i _mm_unpackhi_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66006a, __a, __b); }
__GPUCC_SSE __m128i _mm_unpackhi_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x66006d, __a, __b); }
__GPUCC_SSE __m128i _mm_sll_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f1, __a, __b); }
__GPUCC_SSE __m128i _mm_sll_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f2, __a, __b); }
__GPUCC_SSE __m128i _mm_sll_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600f3, __a, __b); }
__GPUCC_SSE __m128i _mm_srl_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d1, __a, __b); }
__GPUCC_SSE __m128i _mm_srl_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d2, __a, __b); }
__GPUCC_SSE __m128i _mm_srl_epi64(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600d3, __a, __b); }
__GPUCC_SSE __m128i _mm_sra_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e1, __a, __b); }
__GPUCC_SSE __m128i _mm_sra_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x6600e2, __a, __b); }
__GPUCC_SSE __m128i _mm_cmplt_epi8(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660064, __b, __a); }
__GPUCC_SSE __m128i _mm_cmplt_epi16(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660065, __b, __a); }
__GPUCC_SSE __m128i _mm_cmplt_epi32(__m128i __a, __m128i __b) { return __builtin_gpucc_sse(0x660066, __b, __a); }
__GPUCC_SSE __m128i _mm_slli_epi16(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600f1, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_slli_epi32(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600f2, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_slli_epi64(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600f3, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_srli_epi16(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600d1, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_srli_epi32(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600d2, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_srli_epi64(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600d3, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_srai_epi16(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600e1, __a, (__m128i)(__v4si){ __n }); }
__GPUCC_SSE __m128i _mm_srai_epi32(__m128i __a, int __n) { return __builtin_gpucc_sse(0x6600e2, __a, (__m128i)(__v4si){ __n }); }
#define _mm_slli_si128(a, n) __builtin_gpucc_sse(0x07664073, (__m128i)(a), (n) & 255)
#define _mm_bslli_si128(a, n) __builtin_gpucc_sse(0x07664073, (__m128i)(a), (n) & 255)
#define _mm_srli_si128(a, n) __builtin_gpucc_sse(0x03664073, (__m128i)(a), (n) & 255)
#define _mm_bsrli_si128(a, n) __builtin_gpucc_sse(0x03664073, (__m128i)(a), (n) & 255)
#define _mm_shuffle_epi32(a, n) __builtin_gpucc_sse(0x666070, (__m128i)(a), (n) & 255)
#define _mm_shufflehi_epi16(a, n) __builtin_gpucc_sse(0xf36070, (__m128i)(a), (n) & 255)
#define _mm_shufflelo_epi16(a, n) __builtin_gpucc_sse(0xf26070, (__m128i)(a), (n) & 255)
#define _mm_extract_epi16(a, n) ((int)((__v8hu)(__m128i)(a))[(n) & 7])
#define _mm_insert_epi16(a, x, n) __builtin_gpucc_sse(0x6620c4, (__m128i)(a), (int)(x), (n) & 7)
__GPUCC_SSE int _mm_movemask_epi8(__m128i __a) { return __builtin_gpucc_sse(0x6610d7, __a); }
__GPUCC_SSE void _mm_clflush(const void *__p) { __asm__ volatile("clflush %0" : : "m"(*(const char *)__p)); }
__GPUCC_SSE void _mm_lfence(void) { __asm__ volatile("lfence" : : : "memory"); }
__GPUCC_SSE void _mm_mfence(void) { __asm__ volatile("mfence" : : : "memory"); }

#endif
