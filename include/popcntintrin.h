// POPCNT intrinsics
#ifndef _GPUCC_POPCNTINTRIN_H
#define _GPUCC_POPCNTINTRIN_H

static __inline__ int _mm_popcnt_u32(unsigned x) { return __builtin_popcount(x); }
static __inline__ long long _mm_popcnt_u64(unsigned long long x) { return __builtin_popcountll(x); }

#endif
