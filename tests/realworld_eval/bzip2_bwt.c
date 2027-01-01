#include "eval_common.h"
#include "bzlib.h"

static int run_bz2_roundtrip(
    char *src,
    unsigned int src_len,
    char *dst,
    unsigned int dst_cap,
    char *chk,
    unsigned int *out_clen
) {
    unsigned int dlen = dst_cap;
    int rc = BZ2_bzBuffToBuffCompress(dst, &dlen, src, src_len, 3, 0, 30);
    if (rc != BZ_OK) return -1;
    unsigned int clen = src_len;
    rc = BZ2_bzBuffToBuffDecompress(chk, &clen, dst, dlen, 0, 0);
    if (rc != BZ_OK || clen != src_len) return -2;
    if (memcmp(src, chk, src_len) != 0) return -3;
    *out_clen = dlen;
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const unsigned int N = 256u * 1024u;
    const unsigned int dst_cap = N + (N / 16u) + 4096u;
    const int iters = eval_scale_iters(8, scale);

    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *dst = (uint8_t *)malloc(dst_cap);
    uint8_t *chk = (uint8_t *)malloc(N);
    if (!src || !dst || !chk) return 2;

    eval_fill_structured_corpus(src, N);

    /* Warm-up */
    unsigned int wlen = 0;
    if (run_bz2_roundtrip((char *)src, N, (char *)dst, dst_cap, (char *)chk, &wlen) != 0) return 3;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        unsigned int clen = 0;
        src[(it * 37) & 4095] ^= (uint8_t)(it * 11 + 5);
        if (run_bz2_roundtrip((char *)src, N, (char *)dst, dst_cap, (char *)chk, &clen) != 0) return 4;
        digest = eval_digest_u64(digest, (uint64_t)clen);
        digest = eval_digest_bytes(digest, dst, clen < 256 ? clen : 256);
        digest = eval_digest_bytes(digest, chk + (N - 256), 256);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(2ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("bzip2_bwt", kernel_ms, mb_s, "MB/s", digest);
    free(src);
    free(dst);
    free(chk);
    return 0;
}
