"""Compare all 32 non-legacy zstd 1.5.6 library modules with a separate Clang build."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
neon = '--neon' in pp
if neon:
    pp.remove('--neon')
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_zstd.py GPUCC ZSTD_SOURCE_DIR [--native-pp] [--neon]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve() / "lib"
modules = sorted(p for p in root.rglob("*.c") if "legacy" not in p.relative_to(root).parts)
assert len(modules) == len({p.stem for p in modules}) == 32
flags = ["-DZSTD_DISABLE_ASM", "-DXXH_NAMESPACE=ZSTD_",
         "-I" + str(root), "-I" + str(root / "common")]

# The reference always uses Clang's own arm_neon.h. Only gpucc uses
# the standalone header that declares the implemented intrinsic subset.
if not neon:
    flags.append("-DZSTD_NO_INTRINSICS")
includes = ["-I" + str(Path(__file__).resolve().parents[1] / "src/metal/include")] if neon else []

# Exchange frames between separate executables. The driver's size_t framing
# also catches differences in the stream boundaries emitted by either build.
fixture = r"""
#include "zstd.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char input[280000], compressed[300000], output[280000], dict[8192];

static void check(size_t result) {
    if (ZSTD_isError(result)) {
        fprintf(stderr, "%s\n", ZSTD_getErrorName(result));
        exit(1);
    }
}

int main(int argc, char **argv) {
    size_t lengths[] = {0, 1, 7, 16, 64, 127, 1024, 4097, 65536, 131071, 131072, 262149};
    int levels[] = {-3, 1, 3, 6, 12, 19};
    ZSTD_CCtx *c = ZSTD_createCCtx();
    ZSTD_DCtx *d = ZSTD_createDCtx();
    if (!c || !d || ZSTD_versionNumber() != 10506) return 2;
    uint32_t seed = 17;
    for (int pattern=0; pattern<3; ++pattern) {
        for (size_t i=0; i<sizeof(input); ++i) {
            seed = 1664525u * seed + 1013904223u;
            input[i] = pattern == 0 ? seed>>24 : pattern == 1 ? i%97 :
                       (i%701 < 623 ? (i/4 + i%31)%101 : seed>>26);
        }
        memcpy(dict, input+100, sizeof dict);
        for (int j=0; j<sizeof lengths/sizeof *lengths; ++j) {
            size_t n=lengths[j];
            for (int k=0; k<sizeof levels/sizeof *levels; ++k) {
                int level = levels[k], mode = (j+k)%3;
                size_t len=0;
                if (argc > 1) {
                    if (fread(&len,sizeof len,1,stdin)!=1 || len>sizeof compressed ||
                        fread(compressed,1,len,stdin)!=len) return 3;
                } else {
                    if (mode==0) {
                        len=ZSTD_compress(compressed,sizeof compressed,input,n,level);
                    } else if (mode==1) {
                        len=ZSTD_compress_usingDict(c,compressed,sizeof compressed,input,n,dict,sizeof dict,level);
                    } else {
                        check(ZSTD_CCtx_reset(c,ZSTD_reset_session_and_parameters));
                        check(ZSTD_CCtx_setParameter(c,ZSTD_c_compressionLevel,level));
                        check(ZSTD_CCtx_setParameter(c,ZSTD_c_checksumFlag,1));
                        ZSTD_inBuffer in={input,n/2,0};
                        ZSTD_outBuffer out={compressed,sizeof compressed,0};
                        while (in.pos<in.size) check(ZSTD_compressStream2(c,&out,&in,ZSTD_e_continue));
                        in.size=n;
                        size_t more;
                        do {
                            more=ZSTD_compressStream2(c,&out,&in,ZSTD_e_end);
                            check(more);
                        } while (more);
                        if (in.pos!=n) return 4;
                        len=out.pos;
                    }
                    check(len);
                    if (!len || len>sizeof compressed || fwrite(&len,sizeof len,1,stdout)!=1 ||
                        fwrite(compressed,1,len,stdout)!=len) return 5;
                }
                memset(output,0xff,sizeof output);
                size_t got;
                if (mode==1) {
                    got=ZSTD_decompress_usingDict(d,output,sizeof output,compressed,len,dict,sizeof dict);
                } else {
                    got=ZSTD_decompress(output,sizeof output,compressed,len);
                }
                check(got);
                if (got!=n || memcmp(input,output,n) || ZSTD_findFrameCompressedSize(compressed,len)!=len ||
                    !ZSTD_isError(ZSTD_decompress(output,sizeof output,compressed,len-1))) {
                    fprintf(stderr, "mismatch pattern=%d n=%zu level=%d\n",pattern,n,level);
                    return 6;
                }
            }
        }
    }
    check(ZSTD_freeCCtx(c));
    check(ZSTD_freeDCtx(d));
    return argc > 1 && fgetc(stdin)!=EOF;
}
"""

with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    ref = work / "ref"
    ref.mkdir()

    def run(*args, cwd=work, data=None):
        return subprocess.check_output(args, cwd=cwd, input=data, timeout=120)

    def compile_checked(*opts):
        report = run(cc, "--target=arm64-darwin", *pp, *opts, *includes, *flags, *modules).decode()
        print(report, end="", flush=True)
        stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
        if pp:
            assert stats["pp"] == "native"
        assert int(stats["units"]) == len(modules)
        return stats

    objects = [p.stem+".o" for p in modules]
    compile_checked("--cpu")
    expected = [(work / obj).read_bytes() for obj in objects]
    stats = compile_checked("--check")
    record_coverage(stats)
    assert int(stats["functions"]) > 5000 and stats["gpu_parsed"] == stats["functions"]
    assert stats["gpu_parse_tokens"] == stats["definition_tokens"]
    assert stats["asm_external_tus"] == "0"
    assert [(work / obj).read_bytes() for obj in objects] == expected
    mixed = compile_checked("--check", "--arm-gpu-limit", "256")
    assert 0 < int(mixed["gpu_parse_tokens"]) < int(mixed["definition_tokens"])
    for obj, want in zip(objects, expected):
        assert (work / obj).read_bytes() == want, obj

    # Keep the Clang library in a separate directory. Neither executable
    # uses a system copy of zstd.
    clang = ["clang", "-std=gnu99", "-target", "arm64-apple-macos11", "-O1", *flags]
    run(*clang, "-c", *modules, cwd=ref)
    (work / "driver.c").write_text(fixture)
    for path in (ref, work):
        run(*clang, work / "driver.c", *objects, "-o", "verify", cwd=path)
    oracle = run(ref / "verify")
    actual = run(work / "verify")
    run(ref / "verify", "decode", data=actual)
    run(work / "verify", "decode", data=oracle)
    assert actual == oracle
    print(f"zstd matched Clang on 216 frames ({len(actual)} bytes including lengths), decoded both ways")
