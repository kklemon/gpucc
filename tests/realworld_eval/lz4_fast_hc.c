#include "eval_common.h"
#include "lz4.h"
#include "lz4hc.h"

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int N = 512 * 1024;
    const int dst_cap = LZ4_compressBound(N) + 64;
    const int iters = eval_scale_iters(10, scale);

    uint8_t *src = (uint8_t *)malloc((size_t)N);
    uint8_t *dst = (uint8_t *)malloc((size_t)dst_cap);
    uint8_t *chk = (uint8_t *)malloc((size_t)N);
    if (!src || !dst || !chk) return 2;

    eval_fill_structured_corpus(src, (size_t)N);

    /* Warm-up */
    int c0 = LZ4_compress_default((const char *)src, (char *)dst, N, dst_cap);
    if (c0 <= 0) return 3;
    int d0 = LZ4_decompress_safe((const char *)dst, (char *)chk, c0, N);
    if (d0 != N || memcmp(src, chk, (size_t)N) != 0) return 4;
    int chc0 = LZ4_compress_HC((const char *)src, (char *)dst, N, dst_cap, 9);
    if (chc0 <= 0) return 5;
    int dhc0 = LZ4_decompress_safe((const char *)dst, (char *)chk, chc0, N);
    if (dhc0 != N || memcmp(src, chk, (size_t)N) != 0) return 6;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        /* 4 fast LZ4 compress+decompress rounds + 1 HC-9 compress+decompress round */
        for (int f = 0; f < 4; f++) {
            src[((it * 7 + f * 31) & 4095)] ^= (uint8_t)(it + f + 1);
            int csz = LZ4_compress_default((const char *)src, (char *)dst, N, dst_cap);
            if (csz <= 0) return 7;
            int dsz = LZ4_decompress_safe((const char *)dst, (char *)chk, csz, N);
            if (dsz != N) return 8;
            digest = eval_digest_u64(digest, (uint64_t)csz);
            digest = eval_digest_bytes(digest, dst, csz < 128 ? (size_t)csz : 128);
        }
        int hc_sz = LZ4_compress_HC((const char *)src, (char *)dst, N, dst_cap, 9);
        if (hc_sz <= 0) return 9;
        int hc_dsz = LZ4_decompress_safe((const char *)dst, (char *)chk, hc_sz, N);
        if (hc_dsz != N || memcmp(src, chk, (size_t)N) != 0) return 10;
        digest = eval_digest_u64(digest, (uint64_t)hc_sz);
        digest = eval_digest_bytes(digest, dst, hc_sz < 256 ? (size_t)hc_sz : 256);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* 5 compress + 5 decompress = 10 * N bytes per outer iteration */
    double total_mb = (double)(10ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("lz4_fast_hc", kernel_ms, mb_s, "MB/s", digest);
    free(src);
    free(dst);
    free(chk);
    return 0;
}
