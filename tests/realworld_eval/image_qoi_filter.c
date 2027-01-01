#include "eval_common.h"

#define QOI_NO_STDIO
#define QOI_IMPLEMENTATION
#include "qoi.h"

/* Separable 5-tap integer Gaussian blur [1, 4, 6, 4, 1] / 16 on RGBA image */
static void filter_separable_5tap(
    const uint8_t *src,
    uint8_t *tmp,
    uint8_t *dst,
    int w,
    int h
) {
    /* Horizontal pass */
    for (int y = 0; y < h; y++) {
        const uint8_t *srow = src + (size_t)y * (size_t)w * 4u;
        uint8_t *trow = tmp + (size_t)y * (size_t)w * 4u;
        for (int x = 0; x < w; x++) {
            int xm2 = x - 2 < 0 ? 0 : x - 2;
            int xm1 = x - 1 < 0 ? 0 : x - 1;
            int xp1 = x + 1 >= w ? w - 1 : x + 1;
            int xp2 = x + 2 >= w ? w - 1 : x + 2;
            for (int c = 0; c < 4; c++) {
                int sum = (int)srow[xm2 * 4 + c]
                        + 4 * (int)srow[xm1 * 4 + c]
                        + 6 * (int)srow[x * 4 + c]
                        + 4 * (int)srow[xp1 * 4 + c]
                        + (int)srow[xp2 * 4 + c];
                trow[x * 4 + c] = (uint8_t)((sum + 8) >> 4);
            }
        }
    }
    /* Vertical pass */
    for (int y = 0; y < h; y++) {
        int ym2 = y - 2 < 0 ? 0 : y - 2;
        int ym1 = y - 1 < 0 ? 0 : y - 1;
        int yp1 = y + 1 >= h ? h - 1 : y + 1;
        int yp2 = y + 2 >= h ? h - 1 : y + 2;
        const uint8_t *r0 = tmp + (size_t)ym2 * (size_t)w * 4u;
        const uint8_t *r1 = tmp + (size_t)ym1 * (size_t)w * 4u;
        const uint8_t *r2 = tmp + (size_t)y   * (size_t)w * 4u;
        const uint8_t *r3 = tmp + (size_t)yp1 * (size_t)w * 4u;
        const uint8_t *r4 = tmp + (size_t)yp2 * (size_t)w * 4u;
        uint8_t *drow = dst + (size_t)y * (size_t)w * 4u;
        int row_bytes = w * 4;
        for (int i = 0; i < row_bytes; i++) {
            int sum = (int)r0[i] + 4 * (int)r1[i] + 6 * (int)r2[i] + 4 * (int)r3[i] + (int)r4[i];
            drow[i] = (uint8_t)((sum + 8) >> 4);
        }
    }
}

/* 3x3 Sobel luma edge sharpen blended into filtered RGBA image */
static void sobel_edge_blend(const uint8_t *src, uint8_t *dst, int w, int h) {
    memcpy(dst, src, (size_t)w * 4u);
    memcpy(dst + (size_t)(h - 1) * (size_t)w * 4u,
           src + (size_t)(h - 1) * (size_t)w * 4u,
           (size_t)w * 4u);
    for (int y = 1; y < h - 1; y++) {
        const uint8_t *rm = src + (size_t)(y - 1) * (size_t)w * 4u;
        const uint8_t *rc = src + (size_t)y * (size_t)w * 4u;
        const uint8_t *rp = src + (size_t)(y + 1) * (size_t)w * 4u;
        uint8_t *dr = dst + (size_t)y * (size_t)w * 4u;
        memcpy(dr, rc, 4);
        memcpy(dr + (size_t)(w - 1) * 4u, rc + (size_t)(w - 1) * 4u, 4);
        for (int x = 1; x < w - 1; x++) {
            int o = x * 4;
            int gx = -(int)rm[o - 4] + (int)rm[o + 4]
                     - 2 * (int)rc[o - 4] + 2 * (int)rc[o + 4]
                     - (int)rp[o - 4] + (int)rp[o + 4];
            int gy = -(int)rm[o - 4] - 2 * (int)rm[o] - (int)rm[o + 4]
                     + (int)rp[o - 4] + 2 * (int)rp[o] + (int)rp[o + 4];
            int mag = ((gx < 0 ? -gx : gx) + (gy < 0 ? -gy : gy)) >> 3;
            int r = (int)rc[o + 0] + mag;
            int g = (int)rc[o + 1] + (mag >> 1);
            int b = (int)rc[o + 2];
            dr[o + 0] = (uint8_t)(r > 255 ? 255 : r);
            dr[o + 1] = (uint8_t)(g > 255 ? 255 : g);
            dr[o + 2] = (uint8_t)b;
            dr[o + 3] = rc[o + 3];
        }
    }
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int W = 512, H = 512;
    const size_t img_bytes = (size_t)W * (size_t)H * 4u;
    const int iters = eval_scale_iters(10, scale);

    uint8_t *img = (uint8_t *)malloc(img_bytes);
    uint8_t *tmp = (uint8_t *)malloc(img_bytes);
    uint8_t *flt = (uint8_t *)malloc(img_bytes);
    uint8_t *edg = (uint8_t *)malloc(img_bytes);
    if (!img || !tmp || !flt || !edg) return 2;

    /* Procedural test image: sky gradient + solid rectangles + textured circles */
    uint64_t rng = 0x7777111199993333ULL;
    for (int y = 0; y < H; y++) {
        for (int x = 0; x < W; x++) {
            uint8_t r = (uint8_t)(y >> 1);
            uint8_t g = (uint8_t)((x + y) >> 2);
            uint8_t b = (uint8_t)(255 - (y >> 1));
            uint8_t a = 255;
            if (x >= 96 && x < 240 && y >= 80 && y < 224) {
                r = 40; g = 180; b = 220; /* Flat QOI run region */
            } else {
                int dx = x - 340, dy = y - 300;
                if (dx * dx + dy * dy < 95 * 95) {
                    uint64_t n = eval_xorshift64(&rng);
                    r = (uint8_t)(200 + (n & 31));
                    g = (uint8_t)(90 + ((n >> 5) & 31));
                    b = (uint8_t)(60 + ((n >> 10) & 31));
                }
            }
            size_t idx = ((size_t)y * (size_t)W + (size_t)x) * 4u;
            img[idx + 0] = r;
            img[idx + 1] = g;
            img[idx + 2] = b;
            img[idx + 3] = a;
        }
    }

    qoi_desc desc;
    desc.width = (unsigned int)W;
    desc.height = (unsigned int)H;
    desc.channels = 4;
    desc.colorspace = QOI_SRGB;

    /* Warm-up */
    filter_separable_5tap(img, tmp, flt, W, H);
    sobel_edge_blend(flt, edg, W, H);
    int qlen0 = 0;
    void *qbuf0 = qoi_encode(edg, &desc, &qlen0);
    if (!qbuf0 || qlen0 <= 0) return 3;
    qoi_desc ddesc;
    void *dec0 = qoi_decode(qbuf0, qlen0, &ddesc, 4);
    if (!dec0 || memcmp(edg, dec0, img_bytes) != 0) return 4;
    free(qbuf0);
    free(dec0);

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        img[((size_t)(it * 97) % img_bytes)] ^= (uint8_t)(it + 3);
        filter_separable_5tap(img, tmp, flt, W, H);
        sobel_edge_blend(flt, edg, W, H);

        int qlen = 0;
        void *qbuf = qoi_encode(edg, &desc, &qlen);
        if (!qbuf || qlen <= 0) return 5;
        qoi_desc out_desc;
        void *dec = qoi_decode(qbuf, qlen, &out_desc, 4);
        if (!dec || out_desc.width != (unsigned int)W || out_desc.height != (unsigned int)H) return 6;
        if (memcmp(edg, dec, img_bytes) != 0) return 7;

        digest = eval_digest_u64(digest, (uint64_t)qlen);
        digest = eval_digest_bytes(digest, (const uint8_t *)qbuf, qlen < 256 ? (size_t)qlen : 256);
        digest = eval_digest_bytes(digest, (const uint8_t *)dec + ((size_t)(it * 4093) % (img_bytes - 256)), 256);
        free(qbuf);
        free(dec);
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* 4 full RGBA image passes per iter: blur + sobel + qoi_encode + qoi_decode */
    double total_mb = (4.0 * (double)img_bytes * (double)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("image_qoi_filter", kernel_ms, mb_s, "MB/s", digest);
    free(img);
    free(tmp);
    free(flt);
    free(edg);
    return 0;
}
