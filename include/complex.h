#ifndef _GPUCC_COMPLEX_H
#define _GPUCC_COMPLEX_H

#include_next <complex.h>

// glibc defines these only for GCC 4.7 and later
#ifndef CMPLX
#define CMPLX(x, y)  __builtin_complex((double)(x), (double)(y))
#define CMPLXF(x, y) __builtin_complex((float)(x), (float)(y))
#define CMPLXL(x, y) __builtin_complex((long double)(x), (long double)(y))
#endif

#endif
