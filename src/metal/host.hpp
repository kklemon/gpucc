#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "compiler.hpp"
#define __noinline__ __attribute__((noinline))
#define __ldg(p) (*(p))
#define __threadfence() ((void)0)
#define clock64() 0ULL
#define atomicOr(p, v) (*(p) |= (v))
#define __popc __builtin_popcount
#define __popcll __builtin_popcountll
#define __ffs __builtin_ffs
#define __ffsll __builtin_ffsll
#define __clz __builtin_clz
#define __clzll __builtin_clzll

// Each host worker has exclusive ownership of a translation unit.
template<class T, class U> inline T atomicAdd(T* p, U n) {
    T old = *p;
    *p += n;
    return old;
}
template<class T, class U, class V> inline T atomicCAS(T* p, U expected, V n) {
    T old = *p;
    if (old == expected) *p = n;
    return old;
}
#include "../gpu_lexer.cuh"
#include "../gpu_func_codegen.cuh"
#include "../gpu_elf.cuh"
