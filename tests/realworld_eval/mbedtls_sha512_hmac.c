#include "eval_common.h"
#include "mbedtls/sha512.h"
#include "mbedtls/sha256.h"

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t N = 1024u * 1024u;
    const int iters = eval_scale_iters(20, scale);

    uint8_t *buf = (uint8_t *)malloc(N);
    if (!buf) return 2;

    uint64_t rng = 0x3141592653589793ULL;
    for (size_t i = 0; i < N; i += 8) {
        uint64_t v = eval_xorshift64(&rng);
        memcpy(buf + i, &v, 8);
    }

    uint8_t h512[64];
    uint8_t h256[32];
    uint8_t hmac_block[128];

    /* Warm-up */
    if (mbedtls_sha512_ret(buf, N, h512, 0) != 0) return 3;
    if (mbedtls_sha256_ret(buf, N, h256, 0) != 0) return 4;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        buf[0] ^= (uint8_t)(it & 0xFF);
        buf[63] ^= (uint8_t)((it * 37) & 0xFF);
        if (mbedtls_sha512_ret(buf, N, h512, 0) != 0) return 5;
        if (mbedtls_sha256_ret(buf, N, h256, 0) != 0) return 6;

        /* HMAC-style outer hash pass over (key ^ opad) || inner_hash */
        for (int i = 0; i < 64; i++) {
            hmac_block[i] = (uint8_t)(0x5Cu ^ (uint8_t)(i * 11 + it));
            hmac_block[64 + i] = h512[i];
        }
        if (mbedtls_sha512_ret(hmac_block, sizeof(hmac_block), h512, 0) != 0) return 7;

        digest = eval_digest_bytes(digest, h512, sizeof(h512));
        digest = eval_digest_bytes(digest, h256, sizeof(h256));
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(2ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("mbedtls_sha512_hmac", kernel_ms, mb_s, "MB/s", digest);
    free(buf);
    return 0;
}
