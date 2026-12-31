// Typed prototypes for the GCC library builtins that are plain calls to the libc
// or libm function of the same name. host_vfs.hpp force-includes this file when
// a source uses one of the names below, so do not include it by hand.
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

#endif
