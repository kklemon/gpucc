#include "eval_common.h"
#include "xxhash.h"

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t blk_sz = 64u * 1024u;
    const int num_keys = 256;
    const int iters = eval_scale_iters(800, scale);

    uint8_t *blk = (uint8_t *)malloc(blk_sz);
    uint8_t *key_arena = (uint8_t *)malloc((size_t)num_keys * 128u);
    size_t key_lens[256];
    if (!blk || !key_arena) return 2;

    uint64_t rng = 0xcafebabe01234567ULL;
    for (size_t i = 0; i < blk_sz; i += 8) {
        uint64_t v = eval_xorshift64(&rng);
        memcpy(blk + i, &v, 8);
    }
    size_t small_bytes_per_sweep = 0;
    for (int k = 0; k < num_keys; k++) {
        size_t len = 13u + (size_t)((k * 29) % 116); /* 13..128 bytes */
        key_lens[k] = len;
        small_bytes_per_sweep += len;
        uint8_t *kp = key_arena + (size_t)k * 128u;
        for (size_t j = 0; j < len; j++) {
            kp[j] = (uint8_t)(eval_xorshift64(&rng) & 0xFFu);
        }
    }

    /* Warm-up */
    volatile uint64_t warm = 0;
    warm ^= (uint64_t)XXH32(blk, blk_sz, 0x1234u);
    warm ^= (uint64_t)XXH64(blk, blk_sz, 0x12345678ULL);
    warm ^= (uint64_t)XXH3_64bits(blk, blk_sz);
    if (warm == 0xdeadbeefULL) return 3;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        uint32_t s32 = (uint32_t)(it * 2654435761u);
        uint64_t s64 = (uint64_t)it * 0x9e3779b97f4a7c15ULL;

        /* 1. Small-key burst: 256 keys x (XXH32 + XXH64 + XXH3_64bits) */
        uint64_t acc = 0;
        for (int k = 0; k < num_keys; k++) {
            const uint8_t *kp = key_arena + (size_t)k * 128u;
            size_t kl = key_lens[k];
            acc ^= (uint64_t)XXH32(kp, kl, s32);
            acc ^= (uint64_t)XXH64(kp, kl, s64);
            acc ^= (uint64_t)XXH3_64bits(kp, kl);
        }

        /* 2. Large-buffer stream: 4x 64KB x (XXH32 + XXH64 + XXH3_64bits) */
        for (int b = 0; b < 4; b++) {
            blk[(it + b * 17) & 4095] ^= (uint8_t)(it + b + 1);
            acc ^= (uint64_t)XXH32(blk, blk_sz, s32 + (uint32_t)b);
            acc ^= (uint64_t)XXH64(blk, blk_sz, s64 + (uint64_t)b);
            acc ^= (uint64_t)XXH3_64bits(blk, blk_sz);
        }
        digest = eval_digest_u64(digest, acc);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* Bytes hashed per outer iteration: 3 * (small_bytes_per_sweep + 4 * 64KB) */
    double bytes_per_iter = 3.0 * ((double)small_bytes_per_sweep + 4.0 * (double)blk_sz);
    double total_mb = (bytes_per_iter * (double)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("xxhash_xxh64_xxh3", kernel_ms, mb_s, "MB/s", digest);
    free(blk);
    free(key_arena);
    return 0;
}
