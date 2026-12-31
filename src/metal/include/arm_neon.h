// Opt-in ACLE subset for gpucc's ARM64 Darwin target.
#ifndef GPUCC_ARM_NEON_H
#define GPUCC_ARM_NEON_H
#include <stdint.h>

typedef __attribute__((neon_vector_type(8))) uint8_t uint8x8_t;
typedef __attribute__((neon_vector_type(16))) uint8_t uint8x16_t;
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
#endif
