#include "eval_common.h"
#include "mbedtls/bignum.h"

static void fill_deterministic_mpi(mbedtls_mpi *x, size_t nbytes, uint64_t seed, int force_odd) {
    uint8_t buf[256];
    uint64_t rng = seed;
    for (size_t i = 0; i < nbytes; i++) {
        buf[i] = (uint8_t)(eval_xorshift64(&rng) & 0xFFu);
    }
    buf[0] |= 0xC0u; /* Ensure full bit-width */
    if (force_odd) buf[nbytes - 1] |= 0x01u;
    mbedtls_mpi_read_binary(x, buf, nbytes);
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int iters = eval_scale_iters(16, scale);

    mbedtls_mpi N1024, E1024, A1024, X1024, RR1024;
    mbedtls_mpi N2048, E2048, A2048, X2048, RR2048;
    mbedtls_mpi_init(&N1024); mbedtls_mpi_init(&E1024); mbedtls_mpi_init(&A1024);
    mbedtls_mpi_init(&X1024); mbedtls_mpi_init(&RR1024);
    mbedtls_mpi_init(&N2048); mbedtls_mpi_init(&E2048); mbedtls_mpi_init(&A2048);
    mbedtls_mpi_init(&X2048); mbedtls_mpi_init(&RR2048);

    /* 1024-bit odd modulus (128 bytes), 512-bit exponent (64 bytes) */
    fill_deterministic_mpi(&N1024, 128, 0x9e3779b97f4a7c15ULL, 1);
    fill_deterministic_mpi(&E1024, 64,  0xbf58476d1ce4e5b9ULL, 1);
    fill_deterministic_mpi(&A1024, 127, 0x94d049bb133111ebULL, 0);

    /* 2048-bit odd modulus (256 bytes), 512-bit exponent (64 bytes) */
    fill_deterministic_mpi(&N2048, 256, 0x243f6a8885a308d3ULL, 1);
    fill_deterministic_mpi(&E2048, 64,  0x13198a2e03707344ULL, 1);
    fill_deterministic_mpi(&A2048, 255, 0xa4093822299f31d0ULL, 0);

    /* Warm-up (also populates Montgomery R^2 mod N cache RR1024/RR2048) */
    if (mbedtls_mpi_exp_mod(&X1024, &A1024, &E1024, &N1024, &RR1024) != 0) return 3;
    if (mbedtls_mpi_exp_mod(&X2048, &A2048, &E2048, &N2048, &RR2048) != 0) return 4;

    uint8_t outbuf[256];
    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        for (int k = 0; k < 4; k++) {
            if (mbedtls_mpi_exp_mod(&X1024, &A1024, &E1024, &N1024, &RR1024) != 0) return 5;
            if (mbedtls_mpi_write_binary(&X1024, outbuf, 128) != 0) return 6;
            digest = eval_digest_bytes(digest, outbuf, 128);
            /* Feed result into next base (keep < N1024 by clearing top byte) */
            outbuf[0] &= 0x3Fu;
            outbuf[127] ^= (uint8_t)(it * 7 + k + 1);
            mbedtls_mpi_read_binary(&A1024, outbuf, 128);
        }
        if (mbedtls_mpi_exp_mod(&X2048, &A2048, &E2048, &N2048, &RR2048) != 0) return 7;
        if (mbedtls_mpi_write_binary(&X2048, outbuf, 256) != 0) return 8;
        digest = eval_digest_bytes(digest, outbuf, 256);
        outbuf[0] &= 0x3Fu;
        outbuf[255] ^= (uint8_t)(it * 13 + 3);
        mbedtls_mpi_read_binary(&A2048, outbuf, 256);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* Approximate 64-bit limb multiply-accumulate ops per iteration:
     * 4 * (512 * 1.25 * 16 * 16) + 1 * (512 * 1.25 * 32 * 32) = 1,310,720 limb-MACs/iter */
    double total_mops = (1.31072 * (double)iters);
    double mops_s = total_mops / (kernel_ms / 1000.0);

    eval_print_result("mbedtls_bignum_rsa2048", kernel_ms, mops_s, "Mops/s", digest);

    mbedtls_mpi_free(&N1024); mbedtls_mpi_free(&E1024); mbedtls_mpi_free(&A1024);
    mbedtls_mpi_free(&X1024); mbedtls_mpi_free(&RR1024);
    mbedtls_mpi_free(&N2048); mbedtls_mpi_free(&E2048); mbedtls_mpi_free(&A2048);
    mbedtls_mpi_free(&X2048); mbedtls_mpi_free(&RR2048);
    return 0;
}
