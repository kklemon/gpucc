// SSE intrinsics
#ifndef _GPUCC_XMMINTRIN_H
#define _GPUCC_XMMINTRIN_H

#include <mmintrin.h>
#include <mm_malloc.h>

typedef float __m128 __attribute__((__vector_size__(16), __may_alias__));
typedef float __m128_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef float __v4sf __attribute__((__vector_size__(16)));
typedef int __v4si __attribute__((__vector_size__(16)));

#define _MM_SHUFFLE(d, c, b, a) (((d) << 6) | ((c) << 4) | ((b) << 2) | (a))
#define _MM_EXCEPT_INVALID    0x0001
#define _MM_EXCEPT_DENORM     0x0002
#define _MM_EXCEPT_DIV_ZERO   0x0004
#define _MM_EXCEPT_OVERFLOW   0x0008
#define _MM_EXCEPT_UNDERFLOW  0x0010
#define _MM_EXCEPT_INEXACT    0x0020
#define _MM_EXCEPT_MASK       0x003f
#define _MM_MASK_INVALID      0x0080
#define _MM_MASK_DENORM       0x0100
#define _MM_MASK_DIV_ZERO     0x0200
#define _MM_MASK_OVERFLOW     0x0400
#define _MM_MASK_UNDERFLOW    0x0800
#define _MM_MASK_INEXACT      0x1000
#define _MM_MASK_MASK         0x1f80
#define _MM_ROUND_NEAREST     0x0000
#define _MM_ROUND_DOWN        0x2000
#define _MM_ROUND_UP          0x4000
#define _MM_ROUND_TOWARD_ZERO 0x6000
#define _MM_ROUND_MASK        0x6000
#define _MM_FLUSH_ZERO_ON     0x8000
#define _MM_FLUSH_ZERO_OFF    0x0000
#define _MM_FLUSH_ZERO_MASK   0x8000

enum _mm_hint { _MM_HINT_NTA = 0, _MM_HINT_T2 = 1, _MM_HINT_T1 = 2, _MM_HINT_T0 = 3 };
#define _mm_prefetch(p, hint) ((void)(p))

__GPUCC_SSE __m128 _mm_set_ps(float __d, float __c, float __b, float __a) { return (__m128){ __a, __b, __c, __d }; }
__GPUCC_SSE __m128 _mm_setr_ps(float __a, float __b, float __c, float __d) { return (__m128){ __a, __b, __c, __d }; }
__GPUCC_SSE __m128 _mm_set1_ps(float __a) { return (__m128){ __a, __a, __a, __a }; }
__GPUCC_SSE __m128 _mm_set_ps1(float __a) { return (__m128){ __a, __a, __a, __a }; }
__GPUCC_SSE __m128 _mm_setzero_ps(void) { return (__m128){ 0 }; }
__GPUCC_SSE __m128 _mm_undefined_ps(void) { return (__m128){ 0 }; }
__GPUCC_SSE __m128 _mm_set_ss(float __a) { return (__m128){ __a }; }
__GPUCC_SSE __m128 _mm_load_ps(const float *__p) { return *(const __m128 *)__p; }
__GPUCC_SSE __m128 _mm_loadu_ps(const float *__p) { return *(const __m128_u *)__p; }
__GPUCC_SSE __m128 _mm_load1_ps(const float *__p) { return (__m128){ *__p, *__p, *__p, *__p }; }
__GPUCC_SSE __m128 _mm_load_ps1(const float *__p) { return (__m128){ *__p, *__p, *__p, *__p }; }
__GPUCC_SSE __m128 _mm_load_ss(const float *__p) { return (__m128){ *__p }; }
__GPUCC_SSE __m128 _mm_loadr_ps(const float *__p) { return (__m128){ __p[3], __p[2], __p[1], __p[0] }; }
__GPUCC_SSE void _mm_store_ps(float *__p, __m128 __a) { *(__m128 *)__p = __a; }
__GPUCC_SSE void _mm_storeu_ps(float *__p, __m128 __a) { *(__m128_u *)__p = __a; }
__GPUCC_SSE void _mm_stream_ps(float *__p, __m128 __a) { *(__m128 *)__p = __a; }
__GPUCC_SSE void _mm_store_ss(float *__p, __m128 __a) { *__p = __a[0]; }
__GPUCC_SSE void _mm_store1_ps(float *__p, __m128 __a) { *(__m128 *)__p = (__m128){ __a[0], __a[0], __a[0], __a[0] }; }
__GPUCC_SSE void _mm_store_ps1(float *__p, __m128 __a) { *(__m128 *)__p = (__m128){ __a[0], __a[0], __a[0], __a[0] }; }
__GPUCC_SSE void _mm_storer_ps(float *__p, __m128 __a) { *(__m128 *)__p = (__m128){ __a[3], __a[2], __a[1], __a[0] }; }
__GPUCC_SSE __m128 _mm_loadl_pi(__m128 __a, const __m64 *__p) { return (__m128){ ((const float *)__p)[0], ((const float *)__p)[1], __a[2], __a[3] }; }
__GPUCC_SSE __m128 _mm_loadh_pi(__m128 __a, const __m64 *__p) { return (__m128){ __a[0], __a[1], ((const float *)__p)[0], ((const float *)__p)[1] }; }
__GPUCC_SSE void _mm_storel_pi(__m64 *__p, __m128 __a) { *__p = (__m64){ ((__v4si)__a)[0], ((__v4si)__a)[1] }; }
__GPUCC_SSE void _mm_storeh_pi(__m64 *__p, __m128 __a) { *__p = (__m64){ ((__v4si)__a)[2], ((__v4si)__a)[3] }; }
__GPUCC_SSE float _mm_cvtss_f32(__m128 __a) { return __a[0]; }

__GPUCC_SSE __m128 _mm_add_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000058, __a, __b); }
__GPUCC_SSE __m128 _mm_add_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30058, __a, __b); }
__GPUCC_SSE __m128 _mm_sub_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x00005c, __a, __b); }
__GPUCC_SSE __m128 _mm_sub_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf3005c, __a, __b); }
__GPUCC_SSE __m128 _mm_mul_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000059, __a, __b); }
__GPUCC_SSE __m128 _mm_mul_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30059, __a, __b); }
__GPUCC_SSE __m128 _mm_div_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x00005e, __a, __b); }
__GPUCC_SSE __m128 _mm_div_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf3005e, __a, __b); }
__GPUCC_SSE __m128 _mm_min_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x00005d, __a, __b); }
__GPUCC_SSE __m128 _mm_min_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf3005d, __a, __b); }
__GPUCC_SSE __m128 _mm_max_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x00005f, __a, __b); }
__GPUCC_SSE __m128 _mm_max_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf3005f, __a, __b); }
__GPUCC_SSE __m128 _mm_sqrt_ps(__m128 __a) { return __builtin_gpucc_sse(0x006051, __a); }
__GPUCC_SSE __m128 _mm_sqrt_ss(__m128 __a) { return __builtin_gpucc_sse(0xf36051, __a); }
__GPUCC_SSE __m128 _mm_rsqrt_ps(__m128 __a) { return __builtin_gpucc_sse(0x006052, __a); }
__GPUCC_SSE __m128 _mm_rsqrt_ss(__m128 __a) { return __builtin_gpucc_sse(0xf36052, __a); }
__GPUCC_SSE __m128 _mm_rcp_ps(__m128 __a) { return __builtin_gpucc_sse(0x006053, __a); }
__GPUCC_SSE __m128 _mm_rcp_ss(__m128 __a) { return __builtin_gpucc_sse(0xf36053, __a); }
__GPUCC_SSE __m128 _mm_and_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000054, __a, __b); }
__GPUCC_SSE __m128 _mm_andnot_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000055, __a, __b); }
__GPUCC_SSE __m128 _mm_or_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000056, __a, __b); }
__GPUCC_SSE __m128 _mm_xor_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000057, __a, __b); }
__GPUCC_SSE __m128 _mm_unpacklo_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000014, __a, __b); }
__GPUCC_SSE __m128 _mm_unpackhi_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000015, __a, __b); }
__GPUCC_SSE __m128 _mm_movehl_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000012, __a, __b); }
__GPUCC_SSE __m128 _mm_movelh_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x000016, __a, __b); }
__GPUCC_SSE __m128 _mm_cmpeq_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 0); }
__GPUCC_SSE __m128 _mm_cmpeq_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 0); }
__GPUCC_SSE __m128 _mm_cmplt_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 1); }
__GPUCC_SSE __m128 _mm_cmplt_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 1); }
__GPUCC_SSE __m128 _mm_cmple_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 2); }
__GPUCC_SSE __m128 _mm_cmple_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 2); }
__GPUCC_SSE __m128 _mm_cmpneq_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 4); }
__GPUCC_SSE __m128 _mm_cmpneq_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 4); }
__GPUCC_SSE __m128 _mm_cmpnlt_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 5); }
__GPUCC_SSE __m128 _mm_cmpnlt_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 5); }
__GPUCC_SSE __m128 _mm_cmpnle_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 6); }
__GPUCC_SSE __m128 _mm_cmpnle_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 6); }
__GPUCC_SSE __m128 _mm_cmpord_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 7); }
__GPUCC_SSE __m128 _mm_cmpord_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 7); }
__GPUCC_SSE __m128 _mm_cmpunord_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __a, __b, 3); }
__GPUCC_SSE __m128 _mm_cmpunord_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf300c2, __a, __b, 3); }
__GPUCC_SSE __m128 _mm_cmpgt_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __b, __a, 1); }
__GPUCC_SSE __m128 _mm_cmpgt_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30010, __a, __builtin_gpucc_sse(0xf300c2, __b, __a, 1)); }
__GPUCC_SSE __m128 _mm_cmpge_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __b, __a, 2); }
__GPUCC_SSE __m128 _mm_cmpge_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30010, __a, __builtin_gpucc_sse(0xf300c2, __b, __a, 2)); }
__GPUCC_SSE __m128 _mm_cmpngt_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __b, __a, 5); }
__GPUCC_SSE __m128 _mm_cmpngt_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30010, __a, __builtin_gpucc_sse(0xf300c2, __b, __a, 5)); }
__GPUCC_SSE __m128 _mm_cmpnge_ps(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0x0000c2, __b, __a, 6); }
__GPUCC_SSE __m128 _mm_cmpnge_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30010, __a, __builtin_gpucc_sse(0xf300c2, __b, __a, 6)); }
__GPUCC_SSE int _mm_comieq_ss(__m128 __a, __m128 __b) { return __a[0] == __b[0]; }
__GPUCC_SSE int _mm_ucomieq_ss(__m128 __a, __m128 __b) { return __a[0] == __b[0]; }
__GPUCC_SSE int _mm_comilt_ss(__m128 __a, __m128 __b) { return __a[0] < __b[0]; }
__GPUCC_SSE int _mm_ucomilt_ss(__m128 __a, __m128 __b) { return __a[0] < __b[0]; }
__GPUCC_SSE int _mm_comile_ss(__m128 __a, __m128 __b) { return __a[0] <= __b[0]; }
__GPUCC_SSE int _mm_ucomile_ss(__m128 __a, __m128 __b) { return __a[0] <= __b[0]; }
__GPUCC_SSE int _mm_comigt_ss(__m128 __a, __m128 __b) { return __a[0] > __b[0]; }
__GPUCC_SSE int _mm_ucomigt_ss(__m128 __a, __m128 __b) { return __a[0] > __b[0]; }
__GPUCC_SSE int _mm_comige_ss(__m128 __a, __m128 __b) { return __a[0] >= __b[0]; }
__GPUCC_SSE int _mm_ucomige_ss(__m128 __a, __m128 __b) { return __a[0] >= __b[0]; }
__GPUCC_SSE int _mm_comineq_ss(__m128 __a, __m128 __b) { return __a[0] != __b[0]; }
__GPUCC_SSE int _mm_ucomineq_ss(__m128 __a, __m128 __b) { return __a[0] != __b[0]; }
__GPUCC_SSE __m128 _mm_move_ss(__m128 __a, __m128 __b) { return __builtin_gpucc_sse(0xf30010, __a, __b); }
__GPUCC_SSE int _mm_movemask_ps(__m128 __a) { return __builtin_gpucc_sse(0x001050, __a); }
#define _mm_shuffle_ps(a, b, n) __builtin_gpucc_sse(0x0000c6, (__m128)(a), (__m128)(b), (n) & 255)
__GPUCC_SSE int _mm_cvtss_si32(__m128 __a) { return __builtin_gpucc_sse(0xf3102d, __a); }
__GPUCC_SSE int _mm_cvt_ss2si(__m128 __a) { return __builtin_gpucc_sse(0xf3102d, __a); }
__GPUCC_SSE int _mm_cvttss_si32(__m128 __a) { return __builtin_gpucc_sse(0xf3102c, __a); }
__GPUCC_SSE int _mm_cvtt_ss2si(__m128 __a) { return __builtin_gpucc_sse(0xf3102c, __a); }
__GPUCC_SSE long long _mm_cvtss_si64(__m128 __a) { return __builtin_gpucc_sse(0xf3142d, __a); }
__GPUCC_SSE long long _mm_cvttss_si64(__m128 __a) { return __builtin_gpucc_sse(0xf3142c, __a); }
__GPUCC_SSE __m128 _mm_cvtsi32_ss(__m128 __a, int __b) { return __builtin_gpucc_sse(0xf3202a, __a, __b); }
__GPUCC_SSE __m128 _mm_cvt_si2ss(__m128 __a, int __b) { return __builtin_gpucc_sse(0xf3202a, __a, __b); }
__GPUCC_SSE __m128 _mm_cvtsi64_ss(__m128 __a, long long __b) { return __builtin_gpucc_sse(0xf3242a, __a, __b); }
__GPUCC_SSE __m128 _mm_cvtpi32_ps(__m128 __a, __m64 __b) { return (__m128){ __b[0], __b[1], __a[2], __a[3] }; }
__GPUCC_SSE __m64 _mm_cvtps_pi32(__m128 __a) { return (__m64){ _mm_cvtss_si32(__a), _mm_cvtss_si32(_mm_shuffle_ps(__a, __a, 1)) }; }
__GPUCC_SSE __m64 _mm_cvttps_pi32(__m128 __a) { return (__m64){ (int)__a[0], (int)__a[1] }; }
__GPUCC_SSE __m64 _mm_max_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600ee, __a, __b); }
__GPUCC_SSE __m64 _mm_max_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600de, __a, __b); }
__GPUCC_SSE __m64 _mm_min_pi16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600ea, __a, __b); }
__GPUCC_SSE __m64 _mm_min_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600da, __a, __b); }
__GPUCC_SSE __m64 _mm_mulhi_pu16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e4, __a, __b); }
__GPUCC_SSE __m64 _mm_avg_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e0, __a, __b); }
__GPUCC_SSE __m64 _mm_avg_pu16(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600e3, __a, __b); }
__GPUCC_SSE __m64 _mm_sad_pu8(__m64 __a, __m64 __b) { return __builtin_gpucc_sse(0x6600f6, __a, __b); }
#define _mm_extract_pi16(a, n) ((int)((__v4hu)(a))[(n) & 3])
#define _MM_TRANSPOSE4_PS(r0, r1, r2, r3) do { \
        __m128 __t0 = _mm_unpacklo_ps(r0, r1), __t1 = _mm_unpacklo_ps(r2, r3); \
        __m128 __t2 = _mm_unpackhi_ps(r0, r1), __t3 = _mm_unpackhi_ps(r2, r3); \
        (r0) = _mm_movelh_ps(__t0, __t1); (r1) = _mm_movehl_ps(__t1, __t0); \
        (r2) = _mm_movelh_ps(__t2, __t3); (r3) = _mm_movehl_ps(__t3, __t2); \
    } while (0)

__GPUCC_SSE unsigned _mm_getcsr(void) { unsigned __c; __asm__ volatile("stmxcsr %0" : "=m"(__c)); return __c; }
__GPUCC_SSE void _mm_setcsr(unsigned __c) { __asm__ volatile("ldmxcsr %0" : : "m"(__c)); }
#define _MM_GET_EXCEPTION_STATE() (_mm_getcsr() & _MM_EXCEPT_MASK)
#define _MM_SET_EXCEPTION_STATE(m) _mm_setcsr((_mm_getcsr() & ~_MM_EXCEPT_MASK) | (m))
#define _MM_GET_EXCEPTION_MASK() (_mm_getcsr() & _MM_MASK_MASK)
#define _MM_SET_EXCEPTION_MASK(m) _mm_setcsr((_mm_getcsr() & ~_MM_MASK_MASK) | (m))
#define _MM_GET_ROUNDING_MODE() (_mm_getcsr() & _MM_ROUND_MASK)
#define _MM_SET_ROUNDING_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_ROUND_MASK) | (m))
#define _MM_GET_FLUSH_ZERO_MODE() (_mm_getcsr() & _MM_FLUSH_ZERO_MASK)
#define _MM_SET_FLUSH_ZERO_MODE(m) _mm_setcsr((_mm_getcsr() & ~_MM_FLUSH_ZERO_MASK) | (m))
__GPUCC_SSE void _mm_sfence(void) { __asm__ volatile("sfence" : : : "memory"); }
__GPUCC_SSE void _mm_pause(void) { __asm__ volatile("pause"); }

#include <emmintrin.h>

#endif
