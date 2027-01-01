#include "eval_common.h"
#include <stdarg.h>
#include "libavutil/log.h"
#include "libavutil/imgutils.h"
#include "libswscale/swscale.h"

/* Fallback for av_sscanf (avsscanf.c is excluded from libavutil pure-C list) */
int av_sscanf(const char *str, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsscanf(str, fmt, ap);
    va_end(ap);
    return r;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int src_w = 640, src_h = 360;
    const int dst_w = 960, dst_h = 540;
    const int iters = eval_scale_iters(16, scale);

    av_log_set_level(AV_LOG_QUIET);

    uint8_t *yuv_src_data[4] = {0};
    int yuv_src_linesize[4] = {0};
    uint8_t *rgba_data[4] = {0};
    int rgba_linesize[4] = {0};
    uint8_t *yuv_out_data[4] = {0};
    int yuv_out_linesize[4] = {0};

    if (av_image_alloc(yuv_src_data, yuv_src_linesize, src_w, src_h, AV_PIX_FMT_YUV420P, 32) < 0) return 2;
    if (av_image_alloc(rgba_data, rgba_linesize, dst_w, dst_h, AV_PIX_FMT_RGBA, 32) < 0) return 2;
    if (av_image_alloc(yuv_out_data, yuv_out_linesize, src_w, src_h, AV_PIX_FMT_YUV420P, 32) < 0) return 2;

    /* Populate deterministic synthetic video frame (gradients + edges + chroma waves) */
    for (int y = 0; y < src_h; y++) {
        uint8_t *row = yuv_src_data[0] + y * yuv_src_linesize[0];
        for (int x = 0; x < src_w; x++) {
            int checker = (((x >> 4) ^ (y >> 4)) & 1) ? 28 : 0;
            row[x] = (uint8_t)(16 + ((x * 179 + y * 97) / (src_w + src_h)) + checker);
        }
    }
    for (int y = 0; y < src_h / 2; y++) {
        uint8_t *u_row = yuv_src_data[1] + y * yuv_src_linesize[1];
        uint8_t *v_row = yuv_src_data[2] + y * yuv_src_linesize[2];
        for (int x = 0; x < src_w / 2; x++) {
            u_row[x] = (uint8_t)(64 + ((x * 3 + y * 5) & 127));
            v_row[x] = (uint8_t)(64 + ((x * 7 + y * 2) & 127));
        }
    }

    struct SwsContext *sws_fwd = sws_getContext(
        src_w, src_h, AV_PIX_FMT_YUV420P,
        dst_w, dst_h, AV_PIX_FMT_RGBA,
        SWS_BICUBIC, NULL, NULL, NULL
    );
    struct SwsContext *sws_rev = sws_getContext(
        dst_w, dst_h, AV_PIX_FMT_RGBA,
        src_w, src_h, AV_PIX_FMT_YUV420P,
        SWS_BILINEAR, NULL, NULL, NULL
    );
    if (!sws_fwd || !sws_rev) return 3;

    /* Warm-up */
    sws_scale(sws_fwd, (const uint8_t *const *)yuv_src_data, yuv_src_linesize,
              0, src_h, rgba_data, rgba_linesize);
    sws_scale(sws_rev, (const uint8_t *const *)rgba_data, rgba_linesize,
              0, dst_h, yuv_out_data, yuv_out_linesize);

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        /* Slight deterministic frame perturbation */
        yuv_src_data[0][(it * 17) % src_h * yuv_src_linesize[0] + ((it * 29) % src_w)] ^= (uint8_t)(it + 1);

        int h1 = sws_scale(sws_fwd, (const uint8_t *const *)yuv_src_data, yuv_src_linesize,
                           0, src_h, rgba_data, rgba_linesize);
        int h2 = sws_scale(sws_rev, (const uint8_t *const *)rgba_data, rgba_linesize,
                           0, dst_h, yuv_out_data, yuv_out_linesize);
        if (h1 != dst_h || h2 != src_h) return 4;

        /* Sample deterministic rows from RGBA and reconstructed YUV */
        int r_y = (it * 31) % dst_h;
        digest = eval_digest_bytes(digest, rgba_data[0] + r_y * rgba_linesize[0], (size_t)dst_w * 4u);
        int y_row = (it * 13) % src_h;
        digest = eval_digest_bytes(digest, yuv_out_data[0] + y_row * yuv_out_linesize[0], (size_t)src_w);
        digest = eval_digest_bytes(digest, yuv_out_data[1] + (y_row / 2) * yuv_out_linesize[1], (size_t)(src_w / 2));
        digest = eval_digest_bytes(digest, yuv_out_data[2] + (y_row / 2) * yuv_out_linesize[2], (size_t)(src_w / 2));
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* Pixel bytes read + written per iteration: 2 * (YUV420P + RGBA) */
    double yuv_bytes = (double)(src_w * src_h * 3) / 2.0;
    double rgba_bytes = (double)(dst_w * dst_h * 4);
    double total_mb = (2.0 * (yuv_bytes + rgba_bytes) * (double)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("ffmpeg_swscale_yuv_rgba", kernel_ms, mb_s, "MB/s", digest);

    sws_freeContext(sws_fwd);
    sws_freeContext(sws_rev);
    av_freep(&yuv_src_data[0]);
    av_freep(&rgba_data[0]);
    av_freep(&yuv_out_data[0]);
    return 0;
}
