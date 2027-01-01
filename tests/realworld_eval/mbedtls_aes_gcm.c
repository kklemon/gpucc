#include "eval_common.h"
#include "mbedtls/gcm.h"

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t N = 256u * 1024u;
    const int iters = eval_scale_iters(28, scale);

    uint8_t *plain = (uint8_t *)malloc(N);
    uint8_t *cipher = (uint8_t *)malloc(N);
    uint8_t *dec = (uint8_t *)malloc(N);
    if (!plain || !cipher || !dec) return 2;

    uint64_t rng = 0x123456789abcdef0ULL;
    for (size_t i = 0; i < N; i += 8) {
        uint64_t v = eval_xorshift64(&rng);
        memcpy(plain + i, &v, 8);
    }

    uint8_t key[32];
    uint8_t aad[64];
    uint8_t iv[12];
    uint8_t tag[16];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(i * 19 + 7);
    for (int i = 0; i < 64; i++) aad[i] = (uint8_t)(i * 31 + 3);
    for (int i = 0; i < 12; i++) iv[i] = (uint8_t)(i * 7 + 1);

    mbedtls_gcm_context gcm;
    mbedtls_gcm_init(&gcm);
    if (mbedtls_gcm_setkey(&gcm, MBEDTLS_CIPHER_ID_AES, key, 256) != 0) return 3;

    /* Warm-up */
    if (mbedtls_gcm_crypt_and_tag(&gcm, MBEDTLS_GCM_ENCRYPT, N, iv, sizeof(iv),
                                  aad, sizeof(aad), plain, cipher, sizeof(tag), tag) != 0) return 4;
    if (mbedtls_gcm_auth_decrypt(&gcm, N, iv, sizeof(iv), aad, sizeof(aad),
                                 tag, sizeof(tag), cipher, dec) != 0) return 5;
    if (memcmp(plain, dec, N) != 0) return 6;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        iv[0] = (uint8_t)(it & 0xFF);
        iv[1] = (uint8_t)((it >> 8) & 0xFF);
        aad[0] = (uint8_t)(it ^ 0x5A);
        if (mbedtls_gcm_crypt_and_tag(&gcm, MBEDTLS_GCM_ENCRYPT, N, iv, sizeof(iv),
                                      aad, sizeof(aad), plain, cipher, sizeof(tag), tag) != 0) return 7;
        if (mbedtls_gcm_auth_decrypt(&gcm, N, iv, sizeof(iv), aad, sizeof(aad),
                                     tag, sizeof(tag), cipher, dec) != 0) return 8;
        digest = eval_digest_bytes(digest, tag, sizeof(tag));
        digest = eval_digest_bytes(digest, cipher + ((size_t)(it * 257) & 4095u), 64);
        digest = eval_digest_bytes(digest, dec + (N - 64), 64);
    }
    uint64_t t1 = eval_now_ns();

    if (memcmp(plain, dec, N) != 0) return 9;

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(2ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("mbedtls_aes_gcm", kernel_ms, mb_s, "MB/s", digest);
    mbedtls_gcm_free(&gcm);
    free(plain);
    free(cipher);
    free(dec);
    return 0;
}
