"""Compile all 15 library modules of zlib 1.3.1 and check Darwin code against Clang.

Run on Apple Silicon with paths to the gpucc executable and a zlib tree.
"""
from pathlib import Path
import gzip
import platform
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_zlib.py GPUCC ZLIB_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)

    def run(*args):
        return subprocess.check_output(args, cwd=work, text=True, timeout=90)

    modules = ("adler32 compress crc32 deflate gzclose gzlib gzread gzwrite "
               "infback inffast inflate inftrees trees uncompr zutil").split()
    flags = ["-DZ_HAVE_UNISTD_H", "-I" + str(root)]
    sources = [root / (name+".c") for name in modules]
    objects = [name+".o" for name in modules]
    run(cc, "--target=arm64-darwin", *pp, "--cpu", *flags, *sources)
    expected = [(work / obj).read_bytes() for obj in objects]
    report = run(cc, "--target=arm64-darwin", *pp, "--check", *flags, *sources)
    print(report, end="")
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    if pp:
        assert stats["pp"] == "native" and int(stats["pp_candidates"]) > 0
    assert int(stats["units"]) == len(modules)
    record_coverage(stats)
    assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) >= 140
    for obj, want in zip(objects, expected):
        assert (work / obj).read_bytes() == want, obj

    mixed = run(cc, "--target=arm64-darwin", *pp, "--check", "--arm-gpu-limit", "256", *flags, *sources)
    share = dict(x.split("=", 1) for x in mixed.split() if "=" in x)
    assert 0 < int(share["gpu_parse_tokens"]) < int(share["definition_tokens"])
    assert [(work / obj).read_bytes() for obj in objects] == expected

    # Link the original example against an indexed library too. The
    # system linker must extract transitive dependencies from the archive.
    run(cc, "--target=arm64-darwin", *pp, "--check", "--emit-archive", "libgpucc.a", *flags, *sources)

    # Z_PREFIX gives the independent Clang build its own namespace.
    # Link both full implementations without the system zlib.
    ref = work / "ref"
    ref.mkdir()
    subprocess.run(["clang", "-O2", *flags, "-DZ_PREFIX", "-Dz_errmsg=ref_errmsg",
                    "-c", *sources], cwd=ref, check=True, timeout=90)
    refs = [ref / obj for obj in objects]
    (work / "oracle.c").write_text(r"""
#include <stdio.h>
typedef unsigned long U;
typedef unsigned char B;
U z_adler32(U,const B*,unsigned), adler32(U,const B*,unsigned);
U z_adler32_z(U,const B*,U),adler32_z(U,const B*,U);
U z_adler32_combine(U,U,long),adler32_combine(U,U,long),adler32_combine64(U,U,long);
U crc32_z(U,const B*,U),z_crc32_z(U,const B*,U);
int main(void) {
    B buf[262144];
    unsigned v=991;
    for (int i=0;i<262144;i++){ v=v*13049u+663u; buf[i]=(B)(v>>16); }
    int tests=0;
    if (adler32_z(123,0,0)!=z_adler32_z(123,0,0))return 4;
    for(int i=0;i<65536;i+=i<11200?1:37){
        U seed=i*0x478533u;
        U expect=z_adler32_z(seed,buf,i),got=adler32_z(seed,buf,i);
        if(expect!=got){printf("n=%d expected %lu got %lu\n",i,expect,got); return 1;}
        if(z_adler32(1,buf,i)!=adler32(1,buf,i))return 2;
        long second=(i-1)*7123456789L;
        if(z_adler32_combine(expect,seed,second)!=adler32_combine(expect,seed,second) ||
           adler32_combine64(expect,seed,second)!=adler32_combine(expect,seed,second))return 3;
        tests++;
    }
    printf("matched Clang Adler-32 for all %d lengths\n",tests);
    int n=0;
    for (int i=0;i<262136;i+=i<300?1:251) {
        for (int off=0;off<8;off++) {
            U seed=i*9987u+off;
            if (crc32_z(seed,buf+off,i)!=z_crc32_z(seed,buf+off,i)) return 5;
            n++;
        }
    }
    printf("matched Clang CRC-32 on %d inputs\n",n);
}
""")
    run("clang", "-O2", "oracle.c", *refs, *objects, "-o", "oracle")
    print(run(work / "oracle"), end="")

    (work / "wrapper.c").write_text(r"""
#include "zlib.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
int z_compress2(Bytef *,uLongf *,const Bytef *,uLong,int);
int z_uncompress2(Bytef *,uLongf *,const Bytef *,uLong *);
uLong z_compressBound(uLong);
static unsigned char data[65536], out[70000], ref[70000], decoded[65536];
int main(void) {
    unsigned x=99;
    for(int i=0;i<65536;i++){x=x*87391u+3; data[i]=i%12 ? (x>>16) : 0;}
    int lengths[]={0,1,2,5,16,128,257,5552,8192,32767,65536}, n=0;
    for(unsigned j=0;j<sizeof lengths/sizeof *lengths;j++){
        unsigned count=lengths[j];
        if(compressBound(count)!=z_compressBound(count)) return 1;
        for(int level=-1;level<=9;level++){
            uLong a=sizeof(out), b=sizeof(ref), c=sizeof(decoded);
            int r=compress2(out,&a,data,count,level);
            int s=z_compress2(ref,&b,data,count,level);
            if(r!=Z_OK||s!=r||a!=b||memcmp(ref,out,b)) return 2;
            if(uncompress2(decoded,&c,out,&a)!=Z_OK || c!=count||a!=b||memcmp(data,decoded,count))return 3;
            c=sizeof(decoded);
            if(z_uncompress2(decoded,&c,out,&b)!=Z_OK || c!=count||a!=b||memcmp(data,decoded,count))return 4;
            n++;
        }
    }
    uLong l=1;
    if(compress(out,&l,data,65536)!=Z_BUF_ERROR)return 5;
    l=sizeof(decoded);
    if(uncompress(decoded,&l,data,1024)!=Z_DATA_ERROR)return 6;
    if(strcmp(zlibVersion(),ZLIB_VERSION) || strcmp(zError(Z_DATA_ERROR),"data error"))return 7;
    if(gzclose(NULL)!=Z_STREAM_ERROR)return 8;
    printf("matched Clang compression and decompression on %d cases\n",n);
}
""")
    run("clang", "-O2", *flags, "wrapper.c", *refs, *objects, "-o", "wrapper")
    print(run(work / "wrapper"), end="")
    (work / "gzip_test.c").write_text(r"""
#include "zlib.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
int main(void) {
    unsigned char in[70001], out[70001];
    for (int i=0;i<70001;i++) in[i]=(i*13 + i/7)&255;
    gzFile w=gzopen("data.gz","wb6");
    if (!w || gzbuffer(w,4096)!=0 || gzwrite(w,in,70001)!=70001) return 1;
    if (gzprintf(w,"%s-%d\n","marker",73)!=10 || gzclose(w)!=Z_OK) return 2;
    gzFile r=gzopen("data.gz","rb");
    if (!r || gzread(r,out,70001)!=70001 || memcmp(in,out,70001)) return 3;
    char s[32];
    if (!gzgets(r,s,sizeof(s)) || strcmp(s,"marker-73\n")) return 4;
    if (gzseek(r,301,SEEK_SET)!=301 || gzread(r,out,3500)!=3500 || memcmp(in+301,out,3500)) return 5;
    if (gzclose(r)!=Z_OK) return 6;
    printf("gzip round trip passed\n");
}
""")
    run("clang", "-O2", *flags, "gzip_test.c", *objects, "-o", "gztest")
    print(run(work / "gztest"), end="")
    payload = bytes((i*13+i//7) & 255 for i in range(70001)) + b"marker-73\n"
    assert gzip.decompress((work / "data.gz").read_bytes()) == payload

    example = root / "test/example.c"
    run("clang", "-O2", *flags, example, *objects, "-o", "example-clang")
    expected = run(work / "example-clang")
    report = run(cc, "--target=arm64-darwin", *pp, "--check", *flags, example)
    print(report, end="")
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    if pp:
        assert stats["pp"] == "native" and int(stats["pp_candidates"]) > 0
    assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) > 0
    run("clang", "example.o", "libgpucc.a", "-o", "example-gpucc")
    actual = run(work / "example-gpucc")
    assert actual == expected, actual
    print(actual, end="")
