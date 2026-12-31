// Opt-in ACLE subset for gpucc's ARM64 Darwin target.
#ifndef GPUCC_ARM_NEON_H
#define GPUCC_ARM_NEON_H
#include <stdint.h>

typedef _Float16 float16_t;
typedef float float32_t;
typedef double float64_t;

#define __GPUCC_TYPES(T,N) \
    typedef __attribute__((neon_vector_type(N))) T##_t T##x##N##_t; \
    typedef struct { T##x##N##_t val[2]; } T##x##N##x2_t; \
    typedef struct { T##x##N##_t val[3]; } T##x##N##x3_t; \
    typedef struct { T##x##N##_t val[4]; } T##x##N##x4_t;
#define __GPUCC_WIDTHS(T,N,M) __GPUCC_TYPES(T,N) __GPUCC_TYPES(T,M)
__GPUCC_WIDTHS(int8,8,16)
__GPUCC_WIDTHS(uint8,8,16)
__GPUCC_WIDTHS(int16,4,8)
__GPUCC_WIDTHS(uint16,4,8)
__GPUCC_WIDTHS(int32,2,4)
__GPUCC_WIDTHS(uint32,2,4)
__GPUCC_WIDTHS(int64,1,2)
__GPUCC_WIDTHS(uint64,1,2)
__GPUCC_WIDTHS(float16,4,8)
__GPUCC_WIDTHS(float32,2,4)
__GPUCC_WIDTHS(float64,1,2)
#undef __GPUCC_WIDTHS
#undef __GPUCC_TYPES

// The compiler specializes the typed intrinsic prototypes on first use.
typedef int __gpucc_neon_header;
#endif
