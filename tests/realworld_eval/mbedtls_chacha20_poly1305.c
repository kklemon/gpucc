#include "eval_common.h"
#include "mbedtls/chachapoly.h"

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t N = 256u * 1024u;
    const int iters = eval_scale_iters(56, scale);

    uint8_t *plain = (uint8_t *)malloc(N);
    uint8_t *cipher = (uint8_t *)malloc(N);
    uint8_t *dec = (uint8_t *)malloc(N);
    if (!plain || !cipher || !dec) return 2;

    uint64_t rng = 0xfeedfacecafebeefULL;
    for (size_t i = 0; i < N; i += 8) {
        uint64_t v = eval_xorshift64(&rng);
        memcpy(plain + i, &v, 8);
    }

    uint8_t key[32];
    uint8_t aad[64];
    uint8_t nonce[12];
    uint8_t tag[16];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(i * 23 + 11);
    for (int i = 0; i < 64; i++) aad[i] = (uint8_t)(i * 13 + 5);
    for (int i = 0; i < 12; i++) nonce[i] = (uint8_t)(i * 5 + 9);

    mbedtls_chachapoly_context ctx;
    mbedtls_chachapoly_init(&ctx);
    if (mbedtls_chachapoly_setkey(&ctx, key) != 0) return 3;

    /* Warm-up */
    if (mbedtls_chachapoly_encrypt_and_tag(&ctx, N, nonce, aad, sizeof(aad),
                                           plain, cipher, tag) != 0) return 4;
    if (mbedtls_chachapoly_auth_decrypt(&ctx, N, nonce, aad, sizeof(aad),
                                        tag, cipher, dec) != 0) return 5;
    if (memcmp(plain, dec, N) != 0) return 6;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        nonce[0] = (uint8_t)(it & 0xFF);
        nonce[1] = (uint8_t)((it >> 8) & 0xFF);
        aad[3] = (uint8_t)(it * 7);
        if (mbedtls_chachapoly_encrypt_and_tag(&ctx, N, nonce, aad, sizeof(aad),
                                               plain, cipher, tag) != 0) return 7;
        if (mbedtls_chachapoly_auth_decrypt(&ctx, N, nonce, aad, sizeof(aad),
                                            tag, cipher, dec) != 0) return 8;
        digest = eval_digest_bytes(digest, tag, sizeof(tag));
        digest = eval_digest_bytes(digest, cipher + ((size_t)(it * 131) & 4095u), 64);
        digest = eval_digest_bytes(digest, dec + (N - 64), 64);
    }
    uint64_t t1 = eval_now_ns();

    if (memcmp(plain, dec, N) != 0) return 9;

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(2ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("mbedtls_chacha20_poly1305", kernel_ms, mb_s, "MB/s", digest);
    mbedtls_chachapoly_free(&ctx);
    free(plain);
    free(cipher);
    free(dec);
    return 0;
}
