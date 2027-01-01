"""Build configured FFmpeg 7.1 utility, scaling and resampling modules on Apple Silicon."""
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile

pp = sys.argv[3:]
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_ffmpeg.py GPUCC FFMPEG_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
flags = ["-std=gnu17", "-I" + str(root), "-D_ISOC11_SOURCE", "-D_FILE_OFFSET_BITS=64",
         "-D_LARGEFILE_SOURCE", "-I" + str(root / "compat/dispatch_semaphore"), "-DPIC",
         "-I" + str(root / "compat/stdbit"), "-DHAVE_AV_CONFIG_H"]
clang = ["clang", "-target", "arm64-apple-macos11", "-O1"]

# Compare only visible pixels, excluding row padding and allocator slack.
fixture = r"""
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "libavutil/log.h"
#include "libavutil/imgutils.h"
#include "libswscale/swscale.h"

enum { stride=512, max_lines=128 };
static uint8_t input[4][stride*max_lines], output[4][stride*max_lines];
int main(void) {
    const uint8_t *src[4]={input[0],input[1],input[2],input[3]};
    uint8_t *dst[4]={output[0],output[1],output[2],output[3]};
    const int steps[4]={stride,stride,stride,stride};
    for(int i=0;i<4;i++)
        for(unsigned j=0;j<sizeof(input[0]);j++)
            input[i][j]=(j*517u+i*17u+(j>>5)*7u+(j>>11)*13u)&255;
    av_log_set_level(AV_LOG_ERROR);
    const int sizes[][4]={{64,48,64,48},{64,48,32,24},{32,24,96,72},{79,51,53,39}};
    const int fmt[][2]={{AV_PIX_FMT_GRAY8,AV_PIX_FMT_GRAY8},
                        {AV_PIX_FMT_YUV420P,AV_PIX_FMT_RGB24},
                        {AV_PIX_FMT_RGB24,AV_PIX_FMT_YUV420P},
                        {AV_PIX_FMT_RGBA,AV_PIX_FMT_BGRA},
                        {AV_PIX_FMT_YUV420P,AV_PIX_FMT_NV12},
                        {AV_PIX_FMT_RGB24,AV_PIX_FMT_GRAY8}};
    const int flags[]={SWS_POINT,SWS_BILINEAR,SWS_BICUBIC,SWS_AREA,SWS_LANCZOS};
    for(int j=0;j<4;j++) for(int k=0;k<6;k++) for(int h=0;h<5;h++) {
        const int *s=sizes[j];
        const int *f=fmt[k];
        int bits = flags[h] | SWS_BITEXACT | SWS_ACCURATE_RND;
        memset(output,0,sizeof(output));
        struct SwsContext *c=sws_getContext(s[0],s[1],f[0],s[2],s[3],f[1],bits,0,0,0);
        if(!c) return 10;
        if(sws_scale(c,src,steps,0,s[1],dst,steps)!=s[3]) return 11;
        uint8_t packed[4*stride*max_lines];
        int n=av_image_copy_to_buffer(packed,sizeof(packed),(const uint8_t *const *)dst,steps,f[1],s[2],s[3],1);
        if(n<=0 || fwrite(packed,1,n,stdout)!=(size_t)n) return 12;
        sws_freeContext(c);
    }
    return 0;
}
"""


def check_objects(lib, sources, out, objects):
    def build(*opts):
        cmd = [cc, "--target=arm64-darwin", *opts, *pp, *flags, "-DBUILDING_"+lib, *sources]
        result = subprocess.check_output(cmd, text=True, cwd=out, timeout=180)
        stats = dict(x.split("=",1) for x in result.split() if "=" in x)
        assert int(stats["units"]) == len(sources) and stats["asm_external_tus"] == "0"
        assert stats["pp"] == ("native" if pp else "clang")
        if "--check" in opts:
            print(result, end="", flush=True)
        return stats

    build("--cpu")
    baseline = [obj.read_bytes() for obj in objects]
    for options in [[], ["--arm-gpu-limit", "256"]]:
        stats = build("--check", *options)
        gpu = int(stats["gpu_parse_tokens"])
        total = int(stats["definition_tokens"])
        if options:
            assert 0 < gpu < total
        else:
            assert gpu == total and int(stats["functions"]) > 0
            assert stats["gpu_parsed"] == stats["functions"]
        for obj, expected in zip(objects, baseline):
            assert obj.read_bytes() == expected, obj


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    libraries = {}
    for lib, count in [("avutil", 87), ("swscale", 16), ("swresample", 9)]:
        name = "lib"+lib
        archive = root / name / (name+".a")
        # Use FFmpeg's built-in selection of objects for this configuration.
        members = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
        members = [m for m in members if not m.startswith("__.SYMDEF")]
        assert len(members) == len(set(members)) == count
        assert all(Path(m).name == m and m.endswith(".o") for m in members)
        sources = [(root / name / m).with_suffix(".c") for m in members]
        assert all(src.is_file() for src in sources)
        out = work / lib
        out.mkdir()
        objects = [out / m for m in members]
        libraries[lib] = ([archive], objects)

        check_objects(lib, sources, out, objects)

    (work / "scale.c").write_text(fixture)
    subprocess.run([*clang, "-I"+str(root), "-c", "scale.c"], cwd=work, check=True)
    reference = None
    for scale, util in [(0,0),(1,0),(0,1),(1,1)]:
        # The pure C headers define unused inline helpers referencing symbols
        # from libavcodec. Darwin's linker drops them with -dead_strip.
        subprocess.run([*clang, "-Wl,-dead_strip", "scale.o", *libraries["swscale"][scale],
                        *libraries["avutil"][util], "-o", "convert"], cwd=work, check=True)
        frames = subprocess.check_output([work / "convert"], cwd=work, timeout=60)
        assert len(frames) == 769605
        if reference is None:
            reference = frames
        assert frames == reference, (scale,util)
        print("120 conversions matched for", "gpucc" if scale else "Clang", "swscale and",
              "gpucc" if util else "Clang", "avutil", flush=True)

    # These programs link against the library without including its .c
    # implementations. Build and test all four caller/library combinations.
    names = ("adler32 avstring base64 channel_layout color_utils crc encryption_info "
             "eval fifo integer lfg lls murmur3 opt uuid").split()
    drivers = [root / "libavutil/tests" / (name + ".c") for name in names]
    output = work / "drivers"
    output.mkdir()
    check_objects("avutil", drivers, output, [output / (name + ".o") for name in names])
    # Match gpucc's separate multiply and add instructions for the ill-
    # conditioned first samples in the least-squares test.
    subprocess.run([*clang, "-O3", "-ffp-contract=off", *flags, "-DBUILDING_avutil", "-c",
                    root / "libavutil/lls.c", "-o", "unfused.o"], cwd=work, check=True)
    for name, driver in zip(names, drivers):
        subprocess.run([*clang, *flags, "-Wno-parentheses", "-Wno-pointer-sign",
                        "-DBUILDING_avutil", "-c", driver, "-o", "driver.o"], cwd=work, check=True)
        reference = None
        for caller, util in [(0,0),(1,0),(0,1),(1,1)]:
            obj = output / (name + ".o") if caller else "driver.o"
            override = ["unfused.o"] if name == "lls" and not util else []
            subprocess.run([*clang, "-Wl,-dead_strip", obj, *override, *libraries["avutil"][util],
                            "-o", "utility"], cwd=work, check=True)
            result = subprocess.run([work / "utility"], cwd=work, check=True, capture_output=True,
                                    stdin=subprocess.DEVNULL, timeout=30)
            stderr = re.sub(rb"\[Eval @ 0x[0-9a-fA-F]+\]", b"[Eval]", result.stderr)
            if reference is None:
                reference = (result.stdout, stderr)
            assert (result.stdout, stderr) == reference, (name,caller,util)
    print(len(names), "libavutil drivers matched across all four caller/library combinations")

    # The stock driver samples a deterministic set of format, channel
    # layout and rate combinations, and reports both conversion and flush.
    audio = root / "libswresample/tests/swresample.c"
    check_objects("swresample", [audio], work, [work / "swresample.o"])
    subprocess.run([*clang, "-ffp-contract=off", *flags, "-DBUILDING_swresample",
                    "-c", audio, "-o", "audio.o"], cwd=work, check=True)
    reference = None
    for caller in (0,1):
        for resample in (0,1):
            for util in (0,1):
                driver = "swresample.o" if caller else "audio.o"
                subprocess.run([*clang, "-Wl,-dead_strip", driver, *libraries["swresample"][resample],
                                *libraries["avutil"][util], "-o", "audio"], cwd=work, check=True)
                result = subprocess.run([work / "audio", "128"], cwd=work, capture_output=True,
                                        check=True, timeout=60)
                assert result.stderr.count(b"TEST: ") == 128
                if reference is None:
                    reference = (result.stdout, result.stderr)
                assert (result.stdout, result.stderr) == reference, (caller,resample,util)
    print("128 audio cases matched across all eight driver and library combinations")
