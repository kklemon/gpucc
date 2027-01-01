#include "eval_common.h"
#include "zstd.h"

static int run_zstd_pair(
    ZSTD_CCtx *cctx,
    ZSTD_DCtx *dctx,
    const uint8_t *src,
    size_t src_len,
    uint8_t *dst,
    size_t dst_cap,
    uint8_t *chk,
    int level,
    size_t *out_csz
) {
    size_t csz = ZSTD_compressCCtx(cctx, dst, dst_cap, src, src_len, level);
    if (ZSTD_isError(csz)) return -1;
    size_t dsz = ZSTD_decompressDCtx(dctx, chk, src_len, dst, csz);
    if (ZSTD_isError(dsz) || dsz != src_len) return -2;
    if (memcmp(src, chk, src_len) != 0) return -3;
    *out_csz = csz;
    return 0;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const size_t N = 512u * 1024u;
    const size_t dst_cap = ZSTD_compressBound(N) + 64u;
    const int iters = eval_scale_iters(16, scale);

    uint8_t *src = (uint8_t *)malloc(N);
    uint8_t *dst = (uint8_t *)malloc(dst_cap);
    uint8_t *chk = (uint8_t *)malloc(N);
    ZSTD_CCtx *cctx = ZSTD_createCCtx();
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    if (!src || !dst || !chk || !cctx || !dctx) return 2;

    eval_fill_structured_corpus(src, N);

    /* Warm-up iteration */
    size_t w1 = 0, w3 = 0;
    if (run_zstd_pair(cctx, dctx, src, N, dst, dst_cap, chk, 1, &w1) != 0) return 3;
    if (run_zstd_pair(cctx, dctx, src, N, dst, dst_cap, chk, 3, &w3) != 0) return 4;

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        size_t c1 = 0, c3 = 0;
        src[(it * 19) & 4095] ^= (uint8_t)(it * 29 + 3);
        if (run_zstd_pair(cctx, dctx, src, N, dst, dst_cap, chk, 1, &c1) != 0) return 5;
        digest = eval_digest_u64(digest, (uint64_t)c1);
        digest = eval_digest_bytes(digest, dst, c1 < 256 ? c1 : 256);

        if (run_zstd_pair(cctx, dctx, src, N, dst, dst_cap, chk, 3, &c3) != 0) return 6;
        digest = eval_digest_u64(digest, (uint64_t)c3);
        digest = eval_digest_bytes(digest, dst, c3 < 256 ? c3 : 256);
        digest = eval_digest_bytes(digest, chk + (N - 256), 256);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    double total_mb = (double)(4ULL * (uint64_t)N * (uint64_t)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("zstd_compress_decompress", kernel_ms, mb_s, "MB/s", digest);
    ZSTD_freeCCtx(cctx);
    ZSTD_freeDCtx(dctx);
    free(src);
    free(dst);
    free(chk);
    return 0;
}
