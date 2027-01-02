// Typed prototypes for the GCC library builtins that are plain calls to the libc
// or libm function of the same name, and macros for the builtins that can be
// written in terms of what the compiler knows. host_vfs.hpp force-includes this
// file when a source uses one of the names below, so do not include it by hand.
#ifndef _GPUCC_BUILTINS_H
#define _GPUCC_BUILTINS_H

// stdlib
extern void __builtin_abort(void) __asm__("abort");
extern void __builtin_exit(int) __asm__("exit");
extern void __builtin__exit(int) __asm__("_exit");
extern void *__builtin_malloc(unsigned long) __asm__("malloc");
extern void *__builtin_calloc(unsigned long, unsigned long) __asm__("calloc");
extern void *__builtin_realloc(void *, unsigned long) __asm__("realloc");
extern void __builtin_free(void *) __asm__("free");
extern void *__builtin_aligned_alloc(unsigned long, unsigned long) __asm__("aligned_alloc");
extern int __builtin_abs(int) __asm__("abs");
extern long __builtin_labs(long) __asm__("labs");
extern long long __builtin_llabs(long long) __asm__("llabs");

// stdio (FILE * is void * here)
extern int __builtin_printf(const char *, ...) __asm__("printf");
extern int __builtin_fprintf(void *, const char *, ...) __asm__("fprintf");
extern int __builtin_sprintf(char *, const char *, ...) __asm__("sprintf");
extern int __builtin_snprintf(char *, unsigned long, const char *, ...) __asm__("snprintf");
extern int __builtin_vprintf(const char *, __builtin_va_list) __asm__("vprintf");
extern int __builtin_vfprintf(void *, const char *, __builtin_va_list) __asm__("vfprintf");
extern int __builtin_vsprintf(char *, const char *, __builtin_va_list) __asm__("vsprintf");
extern int __builtin_vsnprintf(char *, unsigned long, const char *, __builtin_va_list) __asm__("vsnprintf");
extern int __builtin_puts(const char *) __asm__("puts");
extern int __builtin_putchar(int) __asm__("putchar");
extern int __builtin_fputs(const char *, void *) __asm__("fputs");
extern int __builtin_fputc(int, void *) __asm__("fputc");
extern unsigned long __builtin_fwrite(const void *, unsigned long, unsigned long, void *) __asm__("fwrite");

// string (memcpy, memset, memmove, memcmp, strlen are compiler keywords)
extern void *__builtin_mempcpy(void *, const void *, unsigned long) __asm__("mempcpy");
extern void *__builtin_memchr(const void *, int, unsigned long) __asm__("memchr");
extern char *__builtin_strcpy(char *, const char *) __asm__("strcpy");
extern char *__builtin_strcat(char *, const char *) __asm__("strcat");
extern char *__builtin_stpcpy(char *, const char *) __asm__("stpcpy");
extern char *__builtin_strncpy(char *, const char *, unsigned long) __asm__("strncpy");
extern char *__builtin_strncat(char *, const char *, unsigned long) __asm__("strncat");
extern char *__builtin_stpncpy(char *, const char *, unsigned long) __asm__("stpncpy");
extern int __builtin_strcmp(const char *, const char *) __asm__("strcmp");
extern int __builtin_strncmp(const char *, const char *, unsigned long) __asm__("strncmp");
extern int __builtin_strcasecmp(const char *, const char *) __asm__("strcasecmp");
extern int __builtin_strncasecmp(const char *, const char *, unsigned long) __asm__("strncasecmp");
extern char *__builtin_strchr(const char *, int) __asm__("strchr");
extern char *__builtin_strrchr(const char *, int) __asm__("strrchr");
extern char *__builtin_index(const char *, int) __asm__("index");
extern char *__builtin_rindex(const char *, int) __asm__("rindex");
extern char *__builtin_strstr(const char *, const char *) __asm__("strstr");
extern char *__builtin_strpbrk(const char *, const char *) __asm__("strpbrk");
extern unsigned long __builtin_strspn(const char *, const char *) __asm__("strspn");
extern unsigned long __builtin_strcspn(const char *, const char *) __asm__("strcspn");
extern char *__builtin_strdup(const char *) __asm__("strdup");
extern char *__builtin_strndup(const char *, unsigned long) __asm__("strndup");
extern unsigned long __builtin_strnlen(const char *, unsigned long) __asm__("strnlen");

// math (link with -lm); long double variants need x87 passing, which gpucc lacks
extern double __builtin_fabs(double) __asm__("fabs");
extern double __builtin_sqrt(double) __asm__("sqrt");
extern double __builtin_cbrt(double) __asm__("cbrt");
extern double __builtin_sin(double) __asm__("sin");
extern double __builtin_cos(double) __asm__("cos");
extern double __builtin_tan(double) __asm__("tan");
extern double __builtin_asin(double) __asm__("asin");
extern double __builtin_acos(double) __asm__("acos");
extern double __builtin_atan(double) __asm__("atan");
extern double __builtin_sinh(double) __asm__("sinh");
extern double __builtin_cosh(double) __asm__("cosh");
extern double __builtin_tanh(double) __asm__("tanh");
extern double __builtin_exp(double) __asm__("exp");
extern double __builtin_exp2(double) __asm__("exp2");
extern double __builtin_log(double) __asm__("log");
extern double __builtin_log2(double) __asm__("log2");
extern double __builtin_log10(double) __asm__("log10");
extern double __builtin_log1p(double) __asm__("log1p");
extern double __builtin_expm1(double) __asm__("expm1");
extern double __builtin_floor(double) __asm__("floor");
extern double __builtin_ceil(double) __asm__("ceil");
extern double __builtin_round(double) __asm__("round");
extern double __builtin_trunc(double) __asm__("trunc");
extern double __builtin_rint(double) __asm__("rint");
extern double __builtin_nearbyint(double) __asm__("nearbyint");
extern double __builtin_fmin(double, double) __asm__("fmin");
extern double __builtin_fmax(double, double) __asm__("fmax");
extern double __builtin_fmod(double, double) __asm__("fmod");
extern double __builtin_pow(double, double) __asm__("pow");
extern double __builtin_atan2(double, double) __asm__("atan2");
extern double __builtin_hypot(double, double) __asm__("hypot");
extern double __builtin_copysign(double, double) __asm__("copysign");
extern double __builtin_nextafter(double, double) __asm__("nextafter");
extern double __builtin_fdim(double, double) __asm__("fdim");
extern double __builtin_remainder(double, double) __asm__("remainder");
extern double __builtin_fma(double, double, double) __asm__("fma");
extern double __builtin_ldexp(double, int) __asm__("ldexp");
extern double __builtin_scalbn(double, int) __asm__("scalbn");
extern double __builtin_frexp(double, int *) __asm__("frexp");
extern double __builtin_modf(double, double *) __asm__("modf");
extern long __builtin_lrint(double) __asm__("lrint");
extern long __builtin_lround(double) __asm__("lround");
extern int __builtin_isnan(double) __asm__("isnan");
extern int __builtin_isinf(double) __asm__("isinf");
extern int __builtin_isfinite(double) __asm__("finite");
extern int __builtin_signbit(double) __asm__("__signbit");
extern float __builtin_fabsf(float) __asm__("fabsf");
extern float __builtin_sqrtf(float) __asm__("sqrtf");
extern float __builtin_cbrtf(float) __asm__("cbrtf");
extern float __builtin_sinf(float) __asm__("sinf");
extern float __builtin_cosf(float) __asm__("cosf");
extern float __builtin_tanf(float) __asm__("tanf");
extern float __builtin_asinf(float) __asm__("asinf");
extern float __builtin_acosf(float) __asm__("acosf");
extern float __builtin_atanf(float) __asm__("atanf");
extern float __builtin_sinhf(float) __asm__("sinhf");
extern float __builtin_coshf(float) __asm__("coshf");
extern float __builtin_tanhf(float) __asm__("tanhf");
extern float __builtin_expf(float) __asm__("expf");
extern float __builtin_exp2f(float) __asm__("exp2f");
extern float __builtin_logf(float) __asm__("logf");
extern float __builtin_log2f(float) __asm__("log2f");
extern float __builtin_log10f(float) __asm__("log10f");
extern float __builtin_log1pf(float) __asm__("log1pf");
extern float __builtin_expm1f(float) __asm__("expm1f");
extern float __builtin_floorf(float) __asm__("floorf");
extern float __builtin_ceilf(float) __asm__("ceilf");
extern float __builtin_roundf(float) __asm__("roundf");
extern float __builtin_truncf(float) __asm__("truncf");
extern float __builtin_rintf(float) __asm__("rintf");
extern float __builtin_nearbyintf(float) __asm__("nearbyintf");
extern float __builtin_fminf(float, float) __asm__("fminf");
extern float __builtin_fmaxf(float, float) __asm__("fmaxf");
extern float __builtin_fmodf(float, float) __asm__("fmodf");
extern float __builtin_powf(float, float) __asm__("powf");
extern float __builtin_atan2f(float, float) __asm__("atan2f");
extern float __builtin_hypotf(float, float) __asm__("hypotf");
extern float __builtin_copysignf(float, float) __asm__("copysignf");
extern float __builtin_nextafterf(float, float) __asm__("nextafterf");
extern float __builtin_fdimf(float, float) __asm__("fdimf");
extern float __builtin_remainderf(float, float) __asm__("remainderf");
extern float __builtin_fmaf(float, float, float) __asm__("fmaf");
extern float __builtin_ldexpf(float, int) __asm__("ldexpf");
extern float __builtin_scalbnf(float, int) __asm__("scalbnf");
extern float __builtin_frexpf(float, int *) __asm__("frexpf");
extern float __builtin_modff(float, float *) __asm__("modff");
extern long __builtin_lrintf(float) __asm__("lrintf");
extern long __builtin_lroundf(float) __asm__("lroundf");
extern int __builtin_isnanf(float) __asm__("isnanf");
extern int __builtin_isinff(float) __asm__("isinff");
extern int __builtin_isfinitef(float) __asm__("finitef");
extern int __builtin_signbitf(float) __asm__("__signbitf");

// long double has the value range of double here
#define __builtin_isnanl(x) __builtin_isnan((double)(x))
#define __builtin_isinfl(x) __builtin_isinf((double)(x))
#define __builtin_isfinitel(x) __builtin_isfinite((double)(x))
#define __builtin_signbitl(x) __builtin_signbit((double)(x))
#define __builtin_finite(x) __builtin_isfinite(x)
extern int __gpucc_fpclassify(double) __asm__("__fpclassify");
extern int __gpucc_fpclassifyf(float) __asm__("__fpclassifyf");
#define __gpucc_fpclass(x) (sizeof(x) == sizeof(float) ? __gpucc_fpclassifyf(x) : __gpucc_fpclassify(x))
#define __builtin_isnormal(x) (__gpucc_fpclass(x) == 4)
#define __builtin_fpclassify(nan, inf, norm, sub, zero, x) __extension__({ int __c = __gpucc_fpclass(x); __c == 0 ? (nan) : __c == 1 ? (inf) : __c == 2 ? (zero) : __c == 3 ? (sub) : (norm); })
#define __builtin_finitef(x) __builtin_isfinitef(x)
#define __builtin_huge_valf() __builtin_inff()
#define __builtin_huge_vall() ((long double)__builtin_inf())
#define __builtin_infl() ((long double)__builtin_inf())
#define __builtin_nanl(s) ((long double)__builtin_nan(s))
#define __builtin_isunordered(x, y) ({ __typeof__(x) __ux = (x); __typeof__(y) __uy = (y); __ux != __ux || __uy != __uy; })
#define __builtin_isgreater(x, y) ((x) > (y))
#define __builtin_isgreaterequal(x, y) ((x) >= (y))
#define __builtin_isless(x, y) ((x) < (y))
#define __builtin_islessequal(x, y) ((x) <= (y))
#define __builtin_islessgreater(x, y) ({ __typeof__(x) __lx = (x); __typeof__(y) __ly = (y); __lx < __ly || __lx > __ly; })

// bits
#define __builtin_parity(x) (__builtin_popcount(x) & 1)
#define __builtin_parityl(x) (__builtin_popcountl(x) & 1)
#define __builtin_parityll(x) (__builtin_popcountll(x) & 1)
#define __builtin_clrsb(x) ({ int __bx = (x); __builtin_clz(((unsigned)(__bx ^ (__bx >> 31)) << 1) | 1u); })
#define __builtin_clrsbl(x) ({ long __bx = (x); __builtin_clzl(((unsigned long)(__bx ^ (__bx >> 63)) << 1) | 1ul); })
#define __builtin_clrsbll(x) ({ long long __bx = (x); __builtin_clzll(((unsigned long long)(__bx ^ (__bx >> 63)) << 1) | 1ull); })

// checked arithmetic
#define __builtin_add_overflow_p(a, b, c) ({ __typeof__(c) __or; __builtin_add_overflow(a, b, &__or); })
#define __builtin_sub_overflow_p(a, b, c) ({ __typeof__(c) __or; __builtin_sub_overflow(a, b, &__or); })
#define __builtin_mul_overflow_p(a, b, c) ({ __typeof__(c) __or; __builtin_mul_overflow(a, b, &__or); })
#define __builtin_sadd_overflow(a, b, r) __builtin_add_overflow((int)(a), (int)(b), (r))
#define __builtin_saddl_overflow(a, b, r) __builtin_add_overflow((long)(a), (long)(b), (r))
#define __builtin_saddll_overflow(a, b, r) __builtin_add_overflow((long long)(a), (long long)(b), (r))
#define __builtin_uadd_overflow(a, b, r) __builtin_add_overflow((unsigned)(a), (unsigned)(b), (r))
#define __builtin_uaddl_overflow(a, b, r) __builtin_add_overflow((unsigned long)(a), (unsigned long)(b), (r))
#define __builtin_uaddll_overflow(a, b, r) __builtin_add_overflow((unsigned long long)(a), (unsigned long long)(b), (r))
#define __builtin_ssub_overflow(a, b, r) __builtin_sub_overflow((int)(a), (int)(b), (r))
#define __builtin_ssubl_overflow(a, b, r) __builtin_sub_overflow((long)(a), (long)(b), (r))
#define __builtin_ssubll_overflow(a, b, r) __builtin_sub_overflow((long long)(a), (long long)(b), (r))
#define __builtin_usub_overflow(a, b, r) __builtin_sub_overflow((unsigned)(a), (unsigned)(b), (r))
#define __builtin_usubl_overflow(a, b, r) __builtin_sub_overflow((unsigned long)(a), (unsigned long)(b), (r))
#define __builtin_usubll_overflow(a, b, r) __builtin_sub_overflow((unsigned long long)(a), (unsigned long long)(b), (r))
#define __builtin_smul_overflow(a, b, r) __builtin_mul_overflow((int)(a), (int)(b), (r))
#define __builtin_smull_overflow(a, b, r) __builtin_mul_overflow((long)(a), (long)(b), (r))
#define __builtin_smulll_overflow(a, b, r) __builtin_mul_overflow((long long)(a), (long long)(b), (r))
#define __builtin_umul_overflow(a, b, r) __builtin_mul_overflow((unsigned)(a), (unsigned)(b), (r))
#define __builtin_umull_overflow(a, b, r) __builtin_mul_overflow((unsigned long)(a), (unsigned long)(b), (r))
#define __builtin_umulll_overflow(a, b, r) __builtin_mul_overflow((unsigned long long)(a), (unsigned long long)(b), (r))

// complex numbers
#define __builtin_creal(z) ((double)__real__(z))
#define __builtin_crealf(z) ((float)__real__(z))
#define __builtin_creall(z) ((long double)__real__(z))
#define __builtin_cimag(z) ((double)__imag__(z))
#define __builtin_cimagf(z) ((float)__imag__(z))
#define __builtin_cimagl(z) ((long double)__imag__(z))
#define __builtin_conj(z) (~(double _Complex)(z))
#define __builtin_conjf(z) (~(float _Complex)(z))
#define __builtin_conjl(z) (~(long double _Complex)(z))
extern double __builtin_cabs(double _Complex) __asm__("cabs");
extern float __builtin_cabsf(float _Complex) __asm__("cabsf");
extern double __builtin_carg(double _Complex) __asm__("carg");
extern float __builtin_cargf(float _Complex) __asm__("cargf");
extern double _Complex __builtin_cexp(double _Complex) __asm__("cexp");
extern float _Complex __builtin_cexpf(float _Complex) __asm__("cexpf");
extern double _Complex __builtin_csqrt(double _Complex) __asm__("csqrt");
extern float _Complex __builtin_csqrtf(float _Complex) __asm__("csqrtf");
extern double _Complex __builtin_cpow(double _Complex, double _Complex) __asm__("cpow");
extern float _Complex __builtin_cpowf(float _Complex, float _Complex) __asm__("cpowf");

// hints and barriers
#define __builtin_expect_with_probability(e, v, p) __builtin_expect(e, v)
#define __builtin_assume_aligned(p, ...) ((void *)(p))
#define __builtin_assoc_barrier(x) ({ __typeof__(x) __ab = (x); __ab; })
#define __builtin_speculation_safe_value(x, ...) (x)
#define __builtin___clear_cache(b, e) ((void)(b), (void)(e))
#define __builtin_unwind_init() __asm__ volatile("" : : : "rbx", "r12", "r13", "r14", "r15")
#define __builtin_ia32_pause() __asm__ volatile("pause")
#define __builtin_ia32_mfence() __asm__ volatile("mfence" : : : "memory")
#define __builtin_ia32_lfence() __asm__ volatile("lfence" : : : "memory")
#define __builtin_ia32_sfence() __asm__ volatile("sfence" : : : "memory")

// SSE. The code of __builtin_gpucc_sse is explained at gen_sse_builtin in gpu_func_codegen.cuh.
#define __builtin_ia32_emms() ((void)0)
#define __builtin_ia32_addps(a, b) __builtin_gpucc_sse(0x000058, a, b)
#define __builtin_ia32_subps(a, b) __builtin_gpucc_sse(0x00005c, a, b)
#define __builtin_ia32_mulps(a, b) __builtin_gpucc_sse(0x000059, a, b)
#define __builtin_ia32_divps(a, b) __builtin_gpucc_sse(0x00005e, a, b)
#define __builtin_ia32_minps(a, b) __builtin_gpucc_sse(0x00005d, a, b)
#define __builtin_ia32_maxps(a, b) __builtin_gpucc_sse(0x00005f, a, b)
#define __builtin_ia32_addss(a, b) __builtin_gpucc_sse(0xf30058, a, b)
#define __builtin_ia32_subss(a, b) __builtin_gpucc_sse(0xf3005c, a, b)
#define __builtin_ia32_mulss(a, b) __builtin_gpucc_sse(0xf30059, a, b)
#define __builtin_ia32_divss(a, b) __builtin_gpucc_sse(0xf3005e, a, b)
#define __builtin_ia32_minss(a, b) __builtin_gpucc_sse(0xf3005d, a, b)
#define __builtin_ia32_maxss(a, b) __builtin_gpucc_sse(0xf3005f, a, b)
#define __builtin_ia32_addpd(a, b) __builtin_gpucc_sse(0x660058, a, b)
#define __builtin_ia32_subpd(a, b) __builtin_gpucc_sse(0x66005c, a, b)
#define __builtin_ia32_mulpd(a, b) __builtin_gpucc_sse(0x660059, a, b)
#define __builtin_ia32_divpd(a, b) __builtin_gpucc_sse(0x66005e, a, b)
#define __builtin_ia32_minpd(a, b) __builtin_gpucc_sse(0x66005d, a, b)
#define __builtin_ia32_maxpd(a, b) __builtin_gpucc_sse(0x66005f, a, b)
#define __builtin_ia32_addsd(a, b) __builtin_gpucc_sse(0xf20058, a, b)
#define __builtin_ia32_subsd(a, b) __builtin_gpucc_sse(0xf2005c, a, b)
#define __builtin_ia32_mulsd(a, b) __builtin_gpucc_sse(0xf20059, a, b)
#define __builtin_ia32_divsd(a, b) __builtin_gpucc_sse(0xf2005e, a, b)
#define __builtin_ia32_minsd(a, b) __builtin_gpucc_sse(0xf2005d, a, b)
#define __builtin_ia32_maxsd(a, b) __builtin_gpucc_sse(0xf2005f, a, b)
#define __builtin_ia32_addsubps(a, b) __builtin_gpucc_sse(0xf200d0, a, b)
#define __builtin_ia32_addsubpd(a, b) __builtin_gpucc_sse(0x6600d0, a, b)
#define __builtin_ia32_haddps(a, b) __builtin_gpucc_sse(0xf2007c, a, b)
#define __builtin_ia32_haddpd(a, b) __builtin_gpucc_sse(0x66007c, a, b)
#define __builtin_ia32_hsubps(a, b) __builtin_gpucc_sse(0xf2007d, a, b)
#define __builtin_ia32_hsubpd(a, b) __builtin_gpucc_sse(0x66007d, a, b)
#define __builtin_ia32_paddb128(a, b) __builtin_gpucc_sse(0x6600fc, a, b)
#define __builtin_ia32_paddw128(a, b) __builtin_gpucc_sse(0x6600fd, a, b)
#define __builtin_ia32_paddd128(a, b) __builtin_gpucc_sse(0x6600fe, a, b)
#define __builtin_ia32_paddq128(a, b) __builtin_gpucc_sse(0x6600d4, a, b)
#define __builtin_ia32_psubb128(a, b) __builtin_gpucc_sse(0x6600f8, a, b)
#define __builtin_ia32_psubw128(a, b) __builtin_gpucc_sse(0x6600f9, a, b)
#define __builtin_ia32_psubd128(a, b) __builtin_gpucc_sse(0x6600fa, a, b)
#define __builtin_ia32_psubq128(a, b) __builtin_gpucc_sse(0x6600fb, a, b)
#define __builtin_ia32_paddb(a, b) __builtin_gpucc_sse(0x6600fc, a, b)
#define __builtin_ia32_paddw(a, b) __builtin_gpucc_sse(0x6600fd, a, b)
#define __builtin_ia32_paddd(a, b) __builtin_gpucc_sse(0x6600fe, a, b)
#define __builtin_ia32_pand128(a, b) __builtin_gpucc_sse(0x6600db, a, b)
#define __builtin_ia32_pandn128(a, b) __builtin_gpucc_sse(0x6600df, a, b)
#define __builtin_ia32_por128(a, b) __builtin_gpucc_sse(0x6600eb, a, b)
#define __builtin_ia32_pxor128(a, b) __builtin_gpucc_sse(0x6600ef, a, b)
#define __builtin_ia32_pmaddwd128(a, b) __builtin_gpucc_sse(0x6600f5, a, b)
#define __builtin_ia32_pmullw128(a, b) __builtin_gpucc_sse(0x6600d5, a, b)
#define __builtin_ia32_pmulhw128(a, b) __builtin_gpucc_sse(0x6600e5, a, b)
#define __builtin_ia32_pmulhuw128(a, b) __builtin_gpucc_sse(0x6600e4, a, b)
#define __builtin_ia32_paddsb128(a, b) __builtin_gpucc_sse(0x6600ec, a, b)
#define __builtin_ia32_paddsw128(a, b) __builtin_gpucc_sse(0x6600ed, a, b)
#define __builtin_ia32_paddusb128(a, b) __builtin_gpucc_sse(0x6600dc, a, b)
#define __builtin_ia32_paddusw128(a, b) __builtin_gpucc_sse(0x6600dd, a, b)
#define __builtin_ia32_psubsb128(a, b) __builtin_gpucc_sse(0x6600e8, a, b)
#define __builtin_ia32_psubsw128(a, b) __builtin_gpucc_sse(0x6600e9, a, b)
#define __builtin_ia32_psubusb128(a, b) __builtin_gpucc_sse(0x6600d8, a, b)
#define __builtin_ia32_psubusw128(a, b) __builtin_gpucc_sse(0x6600d9, a, b)
#define __builtin_ia32_pminub128(a, b) __builtin_gpucc_sse(0x6600da, a, b)
#define __builtin_ia32_pmaxub128(a, b) __builtin_gpucc_sse(0x6600de, a, b)
#define __builtin_ia32_pminsw128(a, b) __builtin_gpucc_sse(0x6600ea, a, b)
#define __builtin_ia32_pmaxsw128(a, b) __builtin_gpucc_sse(0x6600ee, a, b)
#define __builtin_ia32_pavgb128(a, b) __builtin_gpucc_sse(0x6600e0, a, b)
#define __builtin_ia32_pavgw128(a, b) __builtin_gpucc_sse(0x6600e3, a, b)
#define __builtin_ia32_psadbw128(a, b) __builtin_gpucc_sse(0x6600f6, a, b)
#define __builtin_ia32_pshufb128(a, b) __builtin_gpucc_sse(0x660100, a, b)
#define __builtin_ia32_pmulld128(a, b) __builtin_gpucc_sse(0x660140, a, b)
#define __builtin_ia32_packsswb128(a, b) __builtin_gpucc_sse(0x660063, a, b)
#define __builtin_ia32_packssdw128(a, b) __builtin_gpucc_sse(0x66006b, a, b)
#define __builtin_ia32_packuswb128(a, b) __builtin_gpucc_sse(0x660067, a, b)
#define __builtin_ia32_aesenc128(a, b) __builtin_gpucc_sse(0x6601dc, a, b)
#define __builtin_ia32_aesenclast128(a, b) __builtin_gpucc_sse(0x6601dd, a, b)
#define __builtin_ia32_aesdec128(a, b) __builtin_gpucc_sse(0x6601de, a, b)
#define __builtin_ia32_aesdeclast128(a, b) __builtin_gpucc_sse(0x6601df, a, b)
#define __builtin_ia32_cmpeqps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 0)
#define __builtin_ia32_cmpltps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 1)
#define __builtin_ia32_cmpleps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 2)
#define __builtin_ia32_cmpunordps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 3)
#define __builtin_ia32_cmpneqps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 4)
#define __builtin_ia32_cmpnltps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 5)
#define __builtin_ia32_cmpnleps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 6)
#define __builtin_ia32_cmpordps(a, b) __builtin_gpucc_sse(0x0000c2, a, b, 7)
#define __builtin_ia32_cmpgtps(a, b) __builtin_gpucc_sse(0x0000c2, b, a, 1)
#define __builtin_ia32_cmpgeps(a, b) __builtin_gpucc_sse(0x0000c2, b, a, 2)
#define __builtin_ia32_cmpeqpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 0)
#define __builtin_ia32_cmpltpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 1)
#define __builtin_ia32_cmplepd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 2)
#define __builtin_ia32_cmpunordpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 3)
#define __builtin_ia32_cmpneqpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 4)
#define __builtin_ia32_cmpnltpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 5)
#define __builtin_ia32_cmpnlepd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 6)
#define __builtin_ia32_cmpordpd(a, b) __builtin_gpucc_sse(0x6600c2, a, b, 7)
#define __builtin_ia32_cmpgtpd(a, b) __builtin_gpucc_sse(0x6600c2, b, a, 1)
#define __builtin_ia32_cmpgepd(a, b) __builtin_gpucc_sse(0x6600c2, b, a, 2)
#define __builtin_ia32_cmpeqss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 0)
#define __builtin_ia32_cmpltss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 1)
#define __builtin_ia32_cmpless(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 2)
#define __builtin_ia32_cmpunordss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 3)
#define __builtin_ia32_cmpneqss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 4)
#define __builtin_ia32_cmpnltss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 5)
#define __builtin_ia32_cmpnless(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 6)
#define __builtin_ia32_cmpordss(a, b) __builtin_gpucc_sse(0xf300c2, a, b, 7)
#define __builtin_ia32_cmpeqsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 0)
#define __builtin_ia32_cmpltsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 1)
#define __builtin_ia32_cmplesd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 2)
#define __builtin_ia32_cmpunordsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 3)
#define __builtin_ia32_cmpneqsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 4)
#define __builtin_ia32_cmpnltsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 5)
#define __builtin_ia32_cmpnlesd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 6)
#define __builtin_ia32_cmpordsd(a, b) __builtin_gpucc_sse(0xf200c2, a, b, 7)
#define __builtin_ia32_sqrtps(a) __builtin_gpucc_sse(0x006051, a)
#define __builtin_ia32_rsqrtps(a) __builtin_gpucc_sse(0x006052, a)
#define __builtin_ia32_rcpps(a) __builtin_gpucc_sse(0x006053, a)
#define __builtin_ia32_sqrtpd(a) __builtin_gpucc_sse(0x666051, a)
#define __builtin_ia32_sqrtss(a) __builtin_gpucc_sse(0xf36051, a)
#define __builtin_ia32_sqrtsd(a) __builtin_gpucc_sse(0xf26051, a)
#define __builtin_ia32_pabsb128(a) __builtin_gpucc_sse(0x66611c, a)
#define __builtin_ia32_pabsw128(a) __builtin_gpucc_sse(0x66611d, a)
#define __builtin_ia32_pabsd128(a) __builtin_gpucc_sse(0x66611e, a)
#define __builtin_ia32_aesimc128(a) __builtin_gpucc_sse(0x6661db, a)
#define __builtin_ia32_cvtdq2ps(a) ((float __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0x00605b, a))
#define __builtin_ia32_cvtps2dq(a) ((int __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0x66605b, a))
#define __builtin_ia32_cvttps2dq(a) ((int __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0xf3605b, a))
#define __builtin_ia32_cvtdq2pd(a) ((double __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0xf360e6, a))
#define __builtin_ia32_cvtpd2dq(a) ((int __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0xf260e6, a))
#define __builtin_ia32_cvtps2pd(a) ((double __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0x00605a, a))
#define __builtin_ia32_cvtpd2ps(a) ((float __attribute__((__vector_size__(16))))__builtin_gpucc_sse(0x66605a, a))
#define __builtin_ia32_cvtss2si(a) __builtin_gpucc_sse(0xf3102d, a)
#define __builtin_ia32_cvttss2si(a) __builtin_gpucc_sse(0xf3102c, a)
#define __builtin_ia32_cvtsd2si(a) __builtin_gpucc_sse(0xf2102d, a)
#define __builtin_ia32_cvttsd2si(a) __builtin_gpucc_sse(0xf2102c, a)
#define __builtin_ia32_cvtss2si64(a) __builtin_gpucc_sse(0xf3142d, a)
#define __builtin_ia32_cvtsd2si64(a) __builtin_gpucc_sse(0xf2142d, a)
#define __builtin_ia32_movmskps(a) __builtin_gpucc_sse(0x001050, a)
#define __builtin_ia32_movmskpd(a) __builtin_gpucc_sse(0x661050, a)
#define __builtin_ia32_pmovmskb128(a) __builtin_gpucc_sse(0x6610d7, a)
#define __builtin_ia32_pshufd(a, n) __builtin_gpucc_sse(0x666070, a, (n) & 255)
#define __builtin_ia32_pshufhw(a, n) __builtin_gpucc_sse(0xf36070, a, (n) & 255)
#define __builtin_ia32_pshuflw(a, n) __builtin_gpucc_sse(0xf26070, a, (n) & 255)
#define __builtin_ia32_roundps(a, n) __builtin_gpucc_sse(0x666208, a, (n) & 255)
#define __builtin_ia32_roundpd(a, n) __builtin_gpucc_sse(0x666209, a, (n) & 255)
#define __builtin_ia32_aeskeygenassist128(a, n) __builtin_gpucc_sse(0x6662df, a, (n) & 255)
#define __builtin_ia32_shufps(a, b, n) __builtin_gpucc_sse(0x0000c6, a, b, (n) & 255)
#define __builtin_ia32_shufpd(a, b, n) __builtin_gpucc_sse(0x6600c6, a, b, (n) & 255)
#define __builtin_ia32_blendps(a, b, n) __builtin_gpucc_sse(0x66020c, a, b, (n) & 255)
#define __builtin_ia32_blendpd(a, b, n) __builtin_gpucc_sse(0x66020d, a, b, (n) & 255)
#define __builtin_ia32_pblendw128(a, b, n) __builtin_gpucc_sse(0x66020e, a, b, (n) & 255)
#define __builtin_ia32_dpps(a, b, n) __builtin_gpucc_sse(0x660240, a, b, (n) & 255)
#define __builtin_ia32_dppd(a, b, n) __builtin_gpucc_sse(0x660241, a, b, (n) & 255)
#define __builtin_ia32_pclmulqdq128(a, b, n) __builtin_gpucc_sse(0x660244, a, b, (n) & 255)
#define __builtin_ia32_ptestz128(a, b) __builtin_gpucc_sse(0x663117, a, b, 4)
#define __builtin_ia32_ptestc128(a, b) __builtin_gpucc_sse(0x663117, a, b, 2)
#define __builtin_ia32_ptestnzc128(a, b) __builtin_gpucc_sse(0x663117, a, b, 7)
#define __builtin_ia32_crc32qi(c, x) __builtin_gpucc_sse(0xf271f0, (unsigned)(c), (unsigned char)(x))
#define __builtin_ia32_crc32si(c, x) __builtin_gpucc_sse(0xf271f1, (unsigned)(c), (unsigned)(x))
#define __builtin_ia32_crc32di(c, x) __builtin_gpucc_sse(0xf275f1, (unsigned long long)(c), (unsigned long long)(x))
#define __builtin_ia32_vec_init_v4hi(a, b, c, d) ((short __attribute__((__vector_size__(8)))){ a, b, c, d })
#define __builtin_ia32_vec_init_v2si(a, b) ((int __attribute__((__vector_size__(8)))){ a, b })

// Atomics. As in <stdatomic.h>: aligned loads are atomic, and every store and read-modify-write is a
// locked instruction, a full barrier, so the requested memory order is always satisfied. Arithmetic
// is done in unsigned long, which also gives pointers the byte-wise arithmetic GCC specifies.
#define __ATOMIC_RELAXED 0
#define __ATOMIC_CONSUME 1
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#define __ATOMIC_ACQ_REL 4
#define __ATOMIC_SEQ_CST 5
#define __gpucc_cas(p, e, d, okp) \
    ({ __typeof__(*(p)) __co = (e); __typeof__(*(p)) __cn = (d); unsigned char __cz; \
       __asm__ volatile("lock; cmpxchg %3, %1; sete %2" : "+a"(__co), "+m"(*(p)), "=q"(__cz) : "r"(__cn) : "memory", "cc"); \
       *(okp) = __cz; __co; })
#define __gpucc_rmw(p, expr, ret_new) \
    ({ __typeof__(*(p)) *__rp = (__typeof__(*(p)) *)(p); __typeof__(*(p)) __ro = *(volatile __typeof__(*(p)) *)__rp, __rn; \
       unsigned char __rk; \
       do { __typeof__(*(p)) __re = __ro; __rn = (__typeof__(*(p)))(expr); __ro = __gpucc_cas(__rp, __re, __rn, &__rk); } while (!__rk); \
       (ret_new) ? __rn : __ro; })
#define __gpucc_rmw_op(p, op, v, ret_new) \
    ({ unsigned long __rv = (unsigned long)(v); __gpucc_rmw(p, (unsigned long)__ro op __rv, ret_new); })
#define __gpucc_rmw_nand(p, v, ret_new) \
    ({ unsigned long __rv = (unsigned long)(v); __gpucc_rmw(p, ~((unsigned long)__ro & __rv), ret_new); })
#define __gpucc_xchg(p, v) \
    ({ __typeof__(*(p)) *__xp = (__typeof__(*(p)) *)(p); __typeof__(*(p)) __xv = (v); \
       __asm__ volatile("xchg %0, %1" : "+r"(__xv), "+m"(*__xp) : : "memory"); __xv; })
#define __atomic_load_n(p, o) \
    ({ __typeof__(*(p)) __lv = *(volatile __typeof__(*(p)) *)(p); __asm__ volatile("" : : : "memory"); __lv; })
#define __atomic_load(p, r, o) ((void)(*(r) = __atomic_load_n(p, o)))
#define __atomic_store_n(p, v, o) \
    ({ *(volatile __typeof__(*(p)) *)(p) = (v); __asm__ volatile("mfence" : : : "memory"); (void)0; })
#define __atomic_store(p, v, o) __atomic_store_n(p, *(v), o)
#define __atomic_exchange_n(p, v, o) __gpucc_xchg(p, v)
#define __atomic_exchange(p, v, r, o) ((void)(*(r) = __gpucc_xchg(p, *(v))))
#define __atomic_compare_exchange_n(p, e, d, w, s, f) \
    ({ __typeof__(*(p)) *__ap = (__typeof__(*(p)) *)(p); __typeof__(*(p)) *__ae = (__typeof__(*(p)) *)(e); unsigned char __ak; \
       __typeof__(*(p)) __av = __gpucc_cas(__ap, *__ae, d, &__ak); if (!__ak) *__ae = __av; (_Bool)__ak; })
#define __atomic_compare_exchange(p, e, d, w, s, f) __atomic_compare_exchange_n(p, e, *(d), w, s, f)
#define __atomic_fetch_add(p, v, o) __gpucc_rmw_op(p, +, v, 0)
#define __atomic_add_fetch(p, v, o) __gpucc_rmw_op(p, +, v, 1)
#define __atomic_fetch_sub(p, v, o) __gpucc_rmw_op(p, -, v, 0)
#define __atomic_sub_fetch(p, v, o) __gpucc_rmw_op(p, -, v, 1)
#define __atomic_fetch_and(p, v, o) __gpucc_rmw_op(p, &, v, 0)
#define __atomic_and_fetch(p, v, o) __gpucc_rmw_op(p, &, v, 1)
#define __atomic_fetch_or(p, v, o) __gpucc_rmw_op(p, |, v, 0)
#define __atomic_or_fetch(p, v, o) __gpucc_rmw_op(p, |, v, 1)
#define __atomic_fetch_xor(p, v, o) __gpucc_rmw_op(p, ^, v, 0)
#define __atomic_xor_fetch(p, v, o) __gpucc_rmw_op(p, ^, v, 1)
#define __atomic_fetch_nand(p, v, o) __gpucc_rmw_nand(p, v, 0)
#define __atomic_nand_fetch(p, v, o) __gpucc_rmw_nand(p, v, 1)
#define __atomic_test_and_set(p, o) ((_Bool)__gpucc_xchg((unsigned char *)(p), 1))
#define __atomic_clear(p, o) __atomic_store_n((unsigned char *)(p), 0, o)
#define __atomic_thread_fence(o) __asm__ volatile("mfence" : : : "memory")
#define __atomic_signal_fence(o) __asm__ volatile("" : : : "memory")
#define __atomic_always_lock_free(n, p) ((n) <= 8)
#define __atomic_is_lock_free(n, p) ((n) <= 8)
#define __sync_fetch_and_add(p, v, ...) __gpucc_rmw_op(p, +, v, 0)
#define __sync_add_and_fetch(p, v, ...) __gpucc_rmw_op(p, +, v, 1)
#define __sync_fetch_and_sub(p, v, ...) __gpucc_rmw_op(p, -, v, 0)
#define __sync_sub_and_fetch(p, v, ...) __gpucc_rmw_op(p, -, v, 1)
#define __sync_fetch_and_and(p, v, ...) __gpucc_rmw_op(p, &, v, 0)
#define __sync_and_and_fetch(p, v, ...) __gpucc_rmw_op(p, &, v, 1)
#define __sync_fetch_and_or(p, v, ...) __gpucc_rmw_op(p, |, v, 0)
#define __sync_or_and_fetch(p, v, ...) __gpucc_rmw_op(p, |, v, 1)
#define __sync_fetch_and_xor(p, v, ...) __gpucc_rmw_op(p, ^, v, 0)
#define __sync_xor_and_fetch(p, v, ...) __gpucc_rmw_op(p, ^, v, 1)
#define __sync_fetch_and_nand(p, v, ...) __gpucc_rmw_nand(p, v, 0)
#define __sync_nand_and_fetch(p, v, ...) __gpucc_rmw_nand(p, v, 1)
#define __sync_val_compare_and_swap(p, e, d, ...) ({ unsigned char __sk; __gpucc_cas((__typeof__(*(p)) *)(p), e, d, &__sk); })
#define __sync_bool_compare_and_swap(p, e, d, ...) ({ unsigned char __sk; __gpucc_cas((__typeof__(*(p)) *)(p), e, d, &__sk); (_Bool)__sk; })
#define __sync_lock_test_and_set(p, v, ...) __gpucc_xchg(p, v)
#define __sync_lock_release(p, ...) __atomic_store_n(p, 0, 3)
#define __sync_synchronize(...) __asm__ volatile("mfence" : : : "memory")

#endif
