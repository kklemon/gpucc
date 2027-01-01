#include "eval_common.h"
#include "zlib.h"

static int run_roundtrip(
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap,
    uint8_t *chk,
    int level,
    size_t *out_clen
) {
    uLongf dlen = (uLongf)dst_cap;
    if (compress2(dst, &dlen, src, (uLong)src_len, level) != Z_OK) return -1;
    uLongf clen = (uLongf)src_len;
    if (uncompress(chk, &clen, dst, dlen) != Z_OK) return -2;
    if ((size_t)clen != src_len || memcmp(src, chk, src_len) != 0) return -3;
    *out_clen = (size_t)dlen;
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t N = 512u * 1024u;
    const size_t dst_cap = (size_t)compressBound((uLong)N) + 64u;
    const int iters = eval_scale_iters(8, scale);

    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *dst = (uint8_t *)malloc(dst_cap);
    uint8_t *chk = (uint8_t *)malloc(N);
    if (!src || !dst || !chk) return 2;

    eval_fill_structured_corpus(src, N);

    /* Warm-up iteration (not timed) */
    size_t c1 = 0, c6 = 0;
    if (run_roundtrip(src, N, dst, dst_cap, chk, 1, &c1) != 0) return 3;
    if (run_roundtrip(src, N, dst, dst_cap, chk, 6, &c6) != 0) return 4;

    /* Steady-state timed kernel loop */
    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        size_t len1 = 0, len6 = 0;
        src[it & 1023] ^= (uint8_t)(it * 13 + 7);
        if (run_roundtrip(src, N, dst, dst_cap, chk, 1, &len1) != 0) return 5;
        digest = eval_digest_u64(digest, (uint64_t)len1);
        digest = eval_digest_bytes(digest, dst, len1 < 256 ? len1 : 256);

        if (run_roundtrip(src, N, dst, dst_cap, chk, 6, &len6) != 0) return 6;
        digest = eval_digest_u64(digest, (uint64_t)len6);
        digest = eval_digest_bytes(digest, dst, len6 < 256 ? len6 : 256);
        digest = eval_digest_bytes(digest, chk + (N - 256), 256);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(4ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("zlib_deflate_inflate", kernel_ms, mb_s, "MB/s", digest);
    free(src);
    free(dst);
    free(chk);
    return 0;
}
