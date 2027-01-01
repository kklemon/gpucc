#include "eval_common.h"
#include <math.h>
#include <stdarg.h>
#include "libavutil/log.h"
#include "libavutil/mem.h"
#include "libavutil/tx.h"
#include "libavutil/aes.h"
#include "libavutil/blowfish.h"
#include "libavutil/twofish.h"
#include "libavutil/camellia.h"
#include "libavutil/crc.h"
#include "libavutil/md5.h"
#include "libavutil/sha.h"

int av_sscanf(const char *str, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsscanf(str, fmt, ap);
    va_end(ap);
    return r;
}

int main(int argc, char **argv) {
    const double scale = eval_parse_scale(argc, argv, 1.0);
    const int fft_len = 1024;
    const size_t blk_bytes = 64u * 1024u; /* 64 KB per cipher/hash sweep */
    const int iters = eval_scale_iters(20, scale);

    av_log_set_level(AV_LOG_QUIET);

    /* 1. FFmpeg AVTX: 1024-pt complex float FFT + 1024-pt complex int32 FFT */
    AVTXContext *tx_f = NULL, *tx_i = NULL;
    av_tx_fn fn_f = NULL, fn_i = NULL;
    float scale_f = 1.0f;
    if (av_tx_init(&tx_f, &fn_f, AV_TX_FLOAT_FFT, 0, fft_len, &scale_f, 0) < 0) return 2;
    if (av_tx_init(&tx_i, &fn_i, AV_TX_INT32_FFT, 0, fft_len, NULL, 0) < 0) return 3;

    AVComplexFloat *fin = (AVComplexFloat *)av_mallocz((size_t)fft_len * sizeof(AVComplexFloat));
    AVComplexFloat *fout = (AVComplexFloat *)av_mallocz((size_t)fft_len * sizeof(AVComplexFloat));
    AVComplexInt32 *iin = (AVComplexInt32 *)av_mallocz((size_t)fft_len * sizeof(AVComplexInt32));
    AVComplexInt32 *iout = (AVComplexInt32 *)av_mallocz((size_t)fft_len * sizeof(AVComplexInt32));
    uint8_t *buf_a = (uint8_t *)av_malloc(blk_bytes);
    uint8_t *buf_b = (uint8_t *)av_malloc(blk_bytes);
    if (!fin || !fout || !iin || !iout || !buf_a || !buf_b) return 4;

    uint64_t rng = 0xa5a5a5a55a5a5a5aULL;
    for (int i = 0; i < fft_len; i++) {
        int32_t re_i = (int32_t)((eval_xorshift64(&rng) & 0xFFFFu) - 32768);
        int32_t im_i = (int32_t)((eval_xorshift64(&rng) & 0xFFFFu) - 32768);
        fin[i].re = (float)re_i * 0.0001f;
        fin[i].im = (float)im_i * 0.0001f;
        iin[i].re = re_i << 4;
        iin[i].im = im_i << 4;
    }
    for (size_t i = 0; i < blk_bytes; i += 8) {
        uint64_t v = eval_xorshift64(&rng);
        memcpy(buf_a + i, &v, 8);
    }

    /* 2. FFmpeg libavutil pure-C ciphers & hashes */
    struct AVAES *aes_enc = av_aes_alloc();
    struct AVAES *aes_dec = av_aes_alloc();
    struct AVBlowfish *bf = av_blowfish_alloc();
    struct AVTWOFISH *tf = av_twofish_alloc();
    struct AVCAMELLIA *cam = av_camellia_alloc();
    struct AVSHA *sha = av_sha_alloc();
    if (!aes_enc || !aes_dec || !bf || !tf || !cam || !sha) return 5;

    uint8_t key[32];
    for (int i = 0; i < 32; i++) key[i] = (uint8_t)(i * 17 + 9);
    av_aes_init(aes_enc, key, 256, 0);
    av_aes_init(aes_dec, key, 256, 1);
    av_blowfish_init(bf, key, 16);
    av_twofish_init(tf, key, 256);
    av_camellia_init(cam, key, 256);
    const AVCRC *crc_tab = av_crc_get_table(AV_CRC_32_IEEE_LE);
    if (!crc_tab) return 6;

    /* Warm-up */
    fn_f(tx_f, fout, fin, sizeof(AVComplexFloat));
    fn_i(tx_i, iout, iin, sizeof(AVComplexInt32));
    uint8_t iv[16] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
    av_aes_crypt(aes_enc, buf_b, buf_a, (int)(blk_bytes / 16), iv, 0);
    uint8_t md5_out[16], sha_out[32];
    av_md5_sum(md5_out, buf_b, blk_bytes);

    uint64_t digest = EVAL_FNV_OFFSET;
    uint64_t t0 = eval_now_ns();
    for (int it = 0; it < iters; it++) {
        /* 24x 1024-pt float FFT + 24x 1024-pt int32 FFT */
        for (int f = 0; f < 24; f++) {
            fin[f & 1023].re = (float)((it + f) & 15) * 0.125f;
            iin[f & 1023].re = (int32_t)(((it + f) & 255) << 8);
            fn_f(tx_f, fout, fin, sizeof(AVComplexFloat));
            fn_i(tx_i, iout, iin, sizeof(AVComplexInt32));
        }
        /* Quantize float FFT output to integer grid (safe against 1-ULP rounding) */
        for (int k = 0; k < fft_len; k += 16) {
            int64_t qr = (int64_t)llround((double)fout[k].re * 128.0);
            int64_t qi = (int64_t)llround((double)fout[k].im * 128.0);
            digest = eval_digest_u64(digest, (uint64_t)qr);
            digest = eval_digest_u64(digest, (uint64_t)qi);
            digest = eval_digest_u64(digest, (uint64_t)(uint32_t)iout[k].re);
            digest = eval_digest_u64(digest, (uint64_t)(uint32_t)iout[k].im);
        }

        /* AES-256 CBC encrypt + decrypt */
        uint8_t iv1[16], iv2[16];
        for (int i = 0; i < 16; i++) iv1[i] = iv2[i] = (uint8_t)(it + i * 3);
        av_aes_crypt(aes_enc, buf_b, buf_a, (int)(blk_bytes / 16), iv1, 0);
        av_aes_crypt(aes_dec, buf_a, buf_b, (int)(blk_bytes / 16), iv2, 1);

        /* Camellia + Twofish + Blowfish */
        uint8_t iv3[16];
        for (int i = 0; i < 16; i++) iv3[i] = (uint8_t)(it * 5 + i);
        av_camellia_crypt(cam, buf_b, buf_a, (int)(blk_bytes / 16), iv3, 0);
        av_twofish_crypt(tf, buf_b, buf_b, (int)(blk_bytes / 16), iv3, 0);
        uint8_t iv8[8] = {1,2,3,4,5,6,7,(uint8_t)it};
        av_blowfish_crypt(bf, buf_b, buf_b, (int)(blk_bytes / 8), iv8, 0);

        /* CRC32 + MD5 + SHA-256 */
        uint32_t c = av_crc(crc_tab, 0xFFFFFFFFu, buf_b, blk_bytes);
        av_md5_sum(md5_out, buf_b, blk_bytes);
        av_sha_init(sha, 256);
        av_sha_update(sha, buf_b, blk_bytes);
        av_sha_final(sha, sha_out);

        digest = eval_digest_u64(digest, (uint64_t)c);
        digest = eval_digest_bytes(digest, md5_out, sizeof(md5_out));
        digest = eval_digest_bytes(digest, sha_out, sizeof(sha_out));
    }
    uint64_t t1 = eval_now_ns();

    double kernel_ms = (double)(t1 - t0) / 1e6;
    /* Bytes processed per iter: 48 FFTs * 8KB + 5 cipher sweeps * 64KB + 3 hash sweeps * 64KB */
    double bytes_per_iter = 48.0 * (double)(fft_len * 8) + 8.0 * (double)blk_bytes;
    double total_mb = (bytes_per_iter * (double)iters) / (1024.0 * 1024.0);
    double mb_s = total_mb / (kernel_ms / 1000.0);

    eval_print_result("ffmpeg_avutil_dsp_codecs", kernel_ms, mb_s, "MB/s", digest);

    av_tx_uninit(&tx_f);
    av_tx_uninit(&tx_i);
    av_free(fin); av_free(fout); av_free(iin); av_free(iout);
    av_free(buf_a); av_free(buf_b);
    av_free(aes_enc); av_free(aes_dec);
    av_free(bf); av_free(tf); av_free(cam); av_free(sha);
    return 0;
}
