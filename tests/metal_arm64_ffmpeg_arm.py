"""Compare FFmpeg 7.1 AArch64 C paths with Clang and the Apple NEON header."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

if (len(sys.argv) not in (4, 5) or sys.argv[4:] not in ([], ["--native-pp"])
        or platform.machine() != "arm64" or sys.platform != "darwin"):
    raise SystemExit("usage on Apple Silicon: metal_arm64_ffmpeg_arm.py GPUCC SOURCE ARCHIVE_DIR [--native-pp]")

cc, root, archives = (Path(arg).resolve() for arg in sys.argv[1:4])
neon = Path(__file__).resolve().parents[1] / "src/metal/include"
include = ["-I"+str(root), "-I"+str(root/"compat/stdbit"), "-DHAVE_AV_CONFIG_H", "-DBUILDING_avcodec"]
clang = ["clang", "-target", "arm64-apple-macos11", "-O2", "-std=gnu17", *include]

# Include the original definitions so the small wrappers exercise exactly
# the same static functions even if Clang inlines the library's copies.
wrappers = r"""
#include "libavcodec/cabac_functions.h"
#include "libavcodec/neon/mpegvideo.c"
#if !ARCH_AARCH64 || !HAVE_INLINE_ASM || !HAVE_NEON || !defined(get_cabac_inline)
#error configure FFmpeg with NEON and inline assembly
#endif
int step(CABACContext *c,uint8_t *state) {
    return get_cabac_inline(c,state);
}
void unquantize(int scale,int add,int count,int16_t *block) {
    ff_dct_unquantize_h263_neon(scale,add,count,block);
}
unsigned long ticks(void) {
    unsigned long value;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(value) :: "memory");
    return value;
}
"""
driver = r"""
#include <stdio.h>
#include <string.h>
#include <math.h>
#include "libavcodec/cabac.h"
#include "libavutil/tx.h"
#include "libavutil/cpu.h"
int step(CABACContext *,uint8_t *), ref_step(CABACContext *,uint8_t *);
void unquantize(int,int,int,int16_t *), ref_unquantize(int,int,int,int16_t *);
unsigned long ticks(void), ref_ticks(void);
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"failure on line %d\n",__LINE__); return 1; } } while (0)
static unsigned next_value(void) {
    static unsigned n = 2731;
    n = n*1664525u + 1013904223u;
    return n;
}
int main(void) {
    CHECK(av_get_cpu_flags() & AV_CPU_FLAG_NEON);
    unsigned long t0=ref_ticks(), t1=ticks(), t2=ref_ticks();
    CHECK(t0 && t0<=t1 && t1<=t2);
    for (int k=0;k<256;k++) {
        uint8_t bytes[4096+64];
        for (int j=0;j<sizeof(bytes);j++) bytes[j]=next_value()>>24;
        bytes[k&1] &= 127;
        CABACContext a,b;
        CHECK(!ff_init_cabac_decoder(&a,bytes+(k&1),4096));
        b=a;
        uint8_t x=k%126, y=x;
        for (int j=0;j<1024;j++) {
            if (j%37==0) y=x=next_value()%126;
            int u=step(&a,&x), v=ref_step(&b,&y);
            CHECK(u==v && x==y && a.low==b.low && a.range==b.range);
            CHECK(a.bytestream==b.bytestream && a.bytestream<=a.bytestream_end);
        }
    }
    for (int n=1;n<=64;n++) for (int scale=1;scale<=31;scale++) {
        _Alignas(16) int16_t a[80], b[80];
        for (int j=0;j<80;j++) b[j]=a[j]=j%5 ? (int16_t)next_value() : 0;
        int add=(scale-1)|1;
        ref_unquantize(scale,add,n,b);
        unquantize(scale,add,n,a);
        CHECK(!memcmp(a,b,sizeof(a)));
    }
    for (int n=2;n<=1024;n*=2) for (int inv=0;inv<=1;inv++) {
        AVTXContext *ctx=NULL;
        av_tx_fn fn;
        _Alignas(64) AVComplexFloat in[1024]={0}, out[1024];
        in[1].re=1;
        CHECK(!av_tx_init(&ctx,&fn,AV_TX_FLOAT_FFT,inv,n,NULL,0));
        fn(ctx,out,in,sizeof(in[0]));
        for (int j=0;j<n;j++) {
            double theta=(inv?1:-1)*6.283185307179586*j/n;
            CHECK(fabs(out[j].re-cos(theta))<0.00001 && fabs(out[j].im-sin(theta))<0.00001);
        }
        av_tx_uninit(&ctx);
    }
    return 0;
}
"""
with tempfile.TemporaryDirectory() as tmp:
    cwd = Path(tmp)
    (cwd / "calls.c").write_text(wrappers)
    (cwd / "main.c").write_text(driver)
    def run(*args):
        return subprocess.check_output(args, cwd=cwd, text=True, timeout=150)
    run(*clang, "-Dstep=ref_step", "-Dunquantize=ref_unquantize", "-Dticks=ref_ticks",
        "-Dff_mpv_common_init_neon=ref_mpv_init", "-c", "calls.c", "-o", "ref.o")
    run(*clang, "-c", "main.c", "-o", "main.o")
    options = ["--target=arm64-darwin", "-std=gnu17", *sys.argv[4:], "-I"+str(neon), *include,
               "-Dff_mpv_common_init_neon=test_mpv_init", "calls.c", "-o", "calls.o"]
    run(cc, "--cpu", *options)
    baseline = (cwd / "calls.o").read_bytes()
    stats = dict(x.split("=", 1) for x in run(cc, "--check", *options).split() if "=" in x)
    assert baseline == (cwd / "calls.o").read_bytes()
    assert int(stats["functions"]) >= 3 and stats["functions"] == stats["gpu_parsed"]
    print("Metal wrapper translation unit functions", stats["gpu_parsed"], flush=True)
    for compiler in ("clang", "gpucc"):
        paths = [(root / lib if compiler == "clang" else archives) / (lib+".a")
                 for lib in ("libavcodec", "libavutil")]
        run(*clang, "-Wl,-dead_strip", "main.o", "ref.o", "calls.o", *paths, "-framework",
            "CoreFoundation", "-framework", "CoreVideo", "-framework", "CoreMedia", "-o", "check")
        run(cwd / "check")
        print(compiler, "libraries passed 262144 CABAC steps, 1984 H.263 blocks, 20 FFTs and timer checks")
