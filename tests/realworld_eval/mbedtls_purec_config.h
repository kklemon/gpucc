#ifndef GPUCC_MBEDTLS_PUREC_CONFIG_H
#define GPUCC_MBEDTLS_PUREC_CONFIG_H

/*
 * Standalone pure-C mbedTLS 2.28 configuration (no inline asm, AES-NI, or PadLock)
 * so all compilers (gpucc, gcc, clang) compile identical C code for fair codegen evaluation.
 */
#define MBEDTLS_AES_C
#define MBEDTLS_GCM_C
#define MBEDTLS_CIPHER_C
#define MBEDTLS_CHACHA20_C
#define MBEDTLS_POLY1305_C
#define MBEDTLS_CHACHAPOLY_C
#define MBEDTLS_SHA256_C
#define MBEDTLS_SHA512_C

#if defined(EVAL_MBEDTLS_BIGNUM)
#define MBEDTLS_BIGNUM_C
#endif

#include "mbedtls/check_config.h"

#endif /* GPUCC_MBEDTLS_PUREC_CONFIG_H */
