#ifndef __GPUCC_TGMATH_H
#define __GPUCC_TGMATH_H

#include <math.h>
#include <complex.h>

/* The system header implements selection using Clang overloadable
 * functions. Use gpucc's unevaluated _Generic expressions instead. The
 * Darwin arm64 backend represents long double with the double ABI.
 * Rank integer operands as double before combining generic arguments. */
#define __gpucc_rank(x) _Generic((x), float: 0.0f, \
    float _Complex: (float _Complex)0, double _Complex: (double _Complex)0, default: 0.0)
#define __gpucc_rc(t,r,c,args) _Generic((t), \
    float: r##f args, float _Complex: c##f args, double _Complex: c args, default: r args)
#define __gpucc_real(t,r,args) _Generic((t), float: r##f args, default: r args)
#define __gpucc_cx(x,c) _Generic((x), float: c##f(x), float _Complex: c##f(x), default: c(x))

#define acos(x) __gpucc_rc(x,acos,cacos,(x))
#define asin(x) __gpucc_rc(x,asin,casin,(x))
#define atan(x) __gpucc_rc(x,atan,catan,(x))
#define acosh(x) __gpucc_rc(x,acosh,cacosh,(x))
#define asinh(x) __gpucc_rc(x,asinh,casinh,(x))
#define atanh(x) __gpucc_rc(x,atanh,catanh,(x))
#define cos(x) __gpucc_rc(x,cos,ccos,(x))
#define sin(x) __gpucc_rc(x,sin,csin,(x))
#define tan(x) __gpucc_rc(x,tan,ctan,(x))
#define cosh(x) __gpucc_rc(x,cosh,ccosh,(x))
#define sinh(x) __gpucc_rc(x,sinh,csinh,(x))
#define tanh(x) __gpucc_rc(x,tanh,ctanh,(x))
#define exp(x) __gpucc_rc(x,exp,cexp,(x))
#define log(x) __gpucc_rc(x,log,clog,(x))
#define sqrt(x) __gpucc_rc(x,sqrt,csqrt,(x))
#define fabs(x) __gpucc_rc(x,fabs,cabs,(x))
#define pow(x,y) __gpucc_rc(__gpucc_rank(x)+__gpucc_rank(y),pow,cpow,((x),(y)))

#define cbrt(x) __gpucc_real(x,cbrt,(x))
#define ceil(x) __gpucc_real(x,ceil,(x))
#define erf(x) __gpucc_real(x,erf,(x))
#define erfc(x) __gpucc_real(x,erfc,(x))
#define exp2(x) __gpucc_real(x,exp2,(x))
#define expm1(x) __gpucc_real(x,expm1,(x))
#define floor(x) __gpucc_real(x,floor,(x))
#define ilogb(x) __gpucc_real(x,ilogb,(x))
#define lgamma(x) __gpucc_real(x,lgamma,(x))
#define llrint(x) __gpucc_real(x,llrint,(x))
#define llround(x) __gpucc_real(x,llround,(x))
#define log10(x) __gpucc_real(x,log10,(x))
#define log1p(x) __gpucc_real(x,log1p,(x))
#define log2(x) __gpucc_real(x,log2,(x))
#define logb(x) __gpucc_real(x,logb,(x))
#define lrint(x) __gpucc_real(x,lrint,(x))
#define lround(x) __gpucc_real(x,lround,(x))
#define nearbyint(x) __gpucc_real(x,nearbyint,(x))
#define rint(x) __gpucc_real(x,rint,(x))
#define round(x) __gpucc_real(x,round,(x))
#define tgamma(x) __gpucc_real(x,tgamma,(x))
#define trunc(x) __gpucc_real(x,trunc,(x))
#define frexp(x,y) __gpucc_real(x,frexp,((x),(y)))
#define ldexp(x,y) __gpucc_real(x,ldexp,((x),(y)))
#define scalbn(x,y) __gpucc_real(x,scalbn,((x),(y)))
#define scalbln(x,y) __gpucc_real(x,scalbln,((x),(y)))
#define nexttoward(x,y) __gpucc_real(x,nexttoward,((x),(y)))
#define atan2(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),atan2,((x),(y)))
#define copysign(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),copysign,((x),(y)))
#define fdim(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),fdim,((x),(y)))
#define fmax(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),fmax,((x),(y)))
#define fmin(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),fmin,((x),(y)))
#define fmod(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),fmod,((x),(y)))
#define hypot(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),hypot,((x),(y)))
#define nextafter(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),nextafter,((x),(y)))
#define remainder(x,y) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),remainder,((x),(y)))
#define remquo(x,y,p) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y),remquo,((x),(y),(p)))
#define fma(x,y,z) __gpucc_real(__gpucc_rank(x)+__gpucc_rank(y)+__gpucc_rank(z),fma,((x),(y),(z)))

#define carg(x) __gpucc_cx(x,carg)
#define cimag(x) __gpucc_cx(x,cimag)
#define conj(x) __gpucc_cx(x,conj)
#define cproj(x) __gpucc_cx(x,cproj)
#define creal(x) __gpucc_cx(x,creal)

#endif
