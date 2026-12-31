// Opt-in ACLE subset for gpucc's ARM64 Darwin target.
#ifndef GPUCC_ARM_NEON_H
#define GPUCC_ARM_NEON_H
#include <stdint.h>

typedef __attribute__((neon_vector_type(8))) uint8_t uint8x8_t;
typedef __attribute__((neon_vector_type(16))) uint8_t uint8x16_t;
typedef __attribute__((neon_vector_type(4))) int16_t int16x4_t;
typedef __attribute__((neon_vector_type(8))) int16_t int16x8_t;
typedef __attribute__((neon_vector_type(4))) uint16_t uint16x4_t;
typedef __attribute__((neon_vector_type(8))) uint16_t uint16x8_t;
typedef __attribute__((neon_vector_type(1))) uint64_t uint64x1_t;
typedef struct { uint16x8_t val[2]; } uint16x8x2_t;
typedef struct { uint8x16_t val[4]; } uint8x16x4_t;

#define vld1_u8 __builtin_gpucc_vld1_u8
uint8x8_t vld1_u8(const uint8_t*);
#define vld1q_u8 __builtin_gpucc_vld1q_u8
uint8x16_t vld1q_u8(const uint8_t*);
#define vst1_u8 __builtin_gpucc_vst1_u8
void vst1_u8(uint8_t*, uint8x8_t);
#define vst1q_u8 __builtin_gpucc_vst1q_u8
void vst1q_u8(uint8_t*, uint8x16_t);
#define vld2q_u16 __builtin_gpucc_vld2q_u16
uint16x8x2_t vld2q_u16(const uint16_t*);
#define vld4q_u8 __builtin_gpucc_vld4q_u8
uint8x16x4_t vld4q_u8(const uint8_t*);
#define vdupq_n_u8 __builtin_gpucc_vdupq_n_u8
uint8x16_t vdupq_n_u8(uint8_t);
#define vceqq_u8 __builtin_gpucc_vceqq_u8
uint8x16_t vceqq_u8(uint8x16_t, uint8x16_t);
#define vreinterpret_u64_u8 __builtin_gpucc_vreinterpret_u64_u8
uint64x1_t vreinterpret_u64_u8(uint8x8_t);
#define vreinterpretq_u16_u8 __builtin_gpucc_vreinterpretq_u16_u8
uint16x8_t vreinterpretq_u16_u8(uint8x16_t);
#define vreinterpretq_u8_u16 __builtin_gpucc_vreinterpretq_u8_u16
uint8x16_t vreinterpretq_u8_u16(uint16x8_t);
#define vget_lane_u64 __builtin_gpucc_vget_lane_u64
uint64_t vget_lane_u64(uint64x1_t, int);
#define vshrn_n_u16 __builtin_gpucc_vshrn_n_u16
uint8x8_t vshrn_n_u16(uint16x8_t, int);
#define vsli_n_u8 __builtin_gpucc_vsli_n_u8
uint8x8_t vsli_n_u8(uint8x8_t, uint8x8_t, int);
#define vsriq_n_u8 __builtin_gpucc_vsriq_n_u8
uint8x16_t vsriq_n_u8(uint8x16_t, uint8x16_t, int);

// The vector operators already lower to packed instructions. Cast each
// operand once and convert signed comparison masks to ACLE result types.
#define vadd_s16(a,b) ((int16x4_t)(a) + (int16x4_t)(b))
#define vaddq_s16(a,b) ((int16x8_t)(a) + (int16x8_t)(b))
#define vmul_s16(a,b) ((int16x4_t)(a) * (int16x4_t)(b))
#define vmulq_s16(a,b) ((int16x8_t)(a) * (int16x8_t)(b))
#define vneg_s16(a) (-(int16x4_t)(a))
#define vnegq_s16(a) (-(int16x8_t)(a))
#define vclt_s16(a,b) ((uint16x4_t)((int16x4_t)(a) < (int16x4_t)(b)))
#define vcltq_s16(a,b) ((uint16x8_t)((int16x8_t)(a) < (int16x8_t)(b)))
#define vceq_s16(a,b) ((uint16x4_t)((int16x4_t)(a) == (int16x4_t)(b)))
#define vceqq_s16(a,b) ((uint16x8_t)((int16x8_t)(a) == (int16x8_t)(b)))
#define vreinterpret_s16_u16(a) ((int16x4_t)(a))
#define vreinterpretq_s16_u16(a) ((int16x8_t)(a))
#define vreinterpret_u16_s16(a) ((uint16x4_t)(a))
#define vreinterpretq_u16_s16(a) ((uint16x8_t)(a))
#define vld1_s16 __builtin_gpucc_vld1_s16
int16x4_t vld1_s16(const int16_t*);
#define vld1q_s16 __builtin_gpucc_vld1q_s16
int16x8_t vld1q_s16(const int16_t*);
#define vst1_s16 __builtin_gpucc_vst1_s16
void vst1_s16(int16_t*, int16x4_t);
#define vst1q_s16 __builtin_gpucc_vst1q_s16
void vst1q_s16(int16_t*, int16x8_t);
#define vdup_n_s16 __builtin_gpucc_vdup_n_s16
int16x4_t vdup_n_s16(int16_t);
#define vdupq_n_s16 __builtin_gpucc_vdupq_n_s16
int16x8_t vdupq_n_s16(int16_t);
#define vbsl_s16 __builtin_gpucc_vbsl_s16
int16x4_t vbsl_s16(uint16x4_t, int16x4_t, int16x4_t);
#define vbslq_s16 __builtin_gpucc_vbslq_s16
int16x8_t vbslq_s16(uint16x8_t, int16x8_t, int16x8_t);
#define vget_high_s16 __builtin_gpucc_vget_high_s16
int16x4_t vget_high_s16(int16x8_t);
#endif
