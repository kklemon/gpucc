// All intrinsics that gpucc has
#ifndef _GPUCC_X86INTRIN_H
#define _GPUCC_X86INTRIN_H

#include <immintrin.h>

static __inline__ unsigned long long __rdtsc(void) {
    unsigned lo, hi;
    __asm__ volatile("rdtsc" : "=a"(lo), "=d"(hi));
    return ((unsigned long long)hi << 32) | lo;
}

#endif
