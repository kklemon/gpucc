"""Compile zlib 1.3.1's adler32.c and check Darwin code against Clang.

Run on Apple Silicon with paths to the gpucc executable and a zlib tree.
"""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

if len(sys.argv) != 3 or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_zlib.py GPUCC ZLIB_SOURCE_DIR")

cc = Path(sys.argv[1]).resolve()
source = Path(sys.argv[2]).resolve() / "adler32.c"
with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)

    def run(*args):
        return subprocess.check_output(args, cwd=work, text=True, timeout=90)

    report = run(cc, "--target=arm64-darwin", "--check", source)
    print(report, end="")
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    # SDK versions may contribute additional static inline helpers.
    assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) >= 5
    obj = (work / "adler32.o").read_bytes()
    for suffix in ("", "_z", "_combine", "_combine64", "_combine_"):
        assert ("_adler32" + suffix).encode() + b"\0" in obj
    run(cc, "--target=arm64-darwin", "--cpu", source)
    assert (work / "adler32.o").read_bytes() == obj
    (work / "adler32.o").write_bytes(obj)
    run("clang", "-O2", "-c", source, "-Dadler32_z=ref_z", "-Dadler32=ref_adler",
        "-Dadler32_combine=ref_combine", "-Dadler32_combine64=ref_64", "-o", "ref.o")
    (work / "oracle.c").write_text(r"""
#include <stdio.h>
typedef unsigned long U;
typedef unsigned char B;
U ref_adler(U,const B*,unsigned), adler32(U,const B*,unsigned);
U ref_z(U,const B*,U),adler32_z(U,const B*,U);
U ref_combine(U,U,long),adler32_combine(U,U,long),adler32_combine64(U,U,long);
int main(void) {
    B buf[65536];
    unsigned v=991;
    for (int i=0;i<65536;i++){ v=v*13049u+663u; buf[i]=(B)(v>>16); }
    int tests=0;
    if (adler32_z(123,0,0)!=ref_z(123,0,0))return 4;
    for(int i=0;i<65536;i+=i<11200?1:37){
        U seed=i*0x478533u;
        U expect=ref_z(seed,buf,i),got=adler32_z(seed,buf,i);
        if(expect!=got){printf("n=%d expected %lu got %lu\n",i,expect,got); return 1;}
        if(ref_adler(1,buf,i)!=adler32(1,buf,i))return 2;
        long second=(i-1)*7123456789L;
        if(ref_combine(expect,seed,second)!=adler32_combine(expect,seed,second) ||
           adler32_combine64(expect,seed,second)!=adler32_combine(expect,seed,second))return 3;
        tests++;
    }
    printf("matched Clang for all %d lengths\n",tests);
}
""")
    run("clang", "-O2", "oracle.c", "ref.o", "adler32.o", "-o", "oracle")
    print(run(work / "oracle"), end="")

    # Build related units together to exercise per-unit layouts and
    # relocation offsets. Darwin's libz supplies the underlying codec.
    modules = ["compress", "uncompr", "gzclose", "gzlib", "gzread", "gzwrite", "zutil"]
    include = "-I" + str(source.parent)
    flags = ["-DZ_HAVE_UNISTD_H", include]
    sources = [source.with_name(name+".c") for name in modules]
    report = run(cc, "--target=arm64-darwin", "--check", *flags, *sources)
    print(report, end="")
    stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
    assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) > 0
    run("clang", "-O2", *flags, "-Dcompress=ref_compress", "-Dcompress2=ref_compress2",
        "-DcompressBound=ref_bound", "-c", sources[0], "-o", "c_ref.o")
    run("clang", "-O2", *flags, "-Duncompress=ref_uncompress", "-Duncompress2=ref_uncompress2",
        "-c", sources[1], "-o", "u_ref.o")
    (work / "wrapper.c").write_text(r"""
#include "zlib.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
int ref_compress2(Bytef *,uLongf *,const Bytef *,uLong,int);
int ref_uncompress2(Bytef *,uLongf *,const Bytef *,uLong *);
uLong ref_bound(uLong);
static unsigned char data[65536], out[70000], ref[70000], decoded[65536];
int main(void) {
    unsigned x=99;
    for(int i=0;i<65536;i++){x=x*87391u+3; data[i]=i%12 ? (x>>16) : 0;}
    int lengths[]={0,1,2,5,16,128,257,5552,8192,32767,65536}, n=0;
    for(unsigned j=0;j<sizeof lengths/sizeof *lengths;j++){
        unsigned count=lengths[j];
        if(compressBound(count)!=ref_bound(count)) return 1;
        for(int level=-1;level<=9;level++){
            uLong a=sizeof(out), b=sizeof(ref), c=sizeof(decoded);
            int r=compress2(out,&a,data,count,level);
            int s=ref_compress2(ref,&b,data,count,level);
            if(r!=Z_OK||s!=r||a!=b||memcmp(ref,out,b)) return 2;
            if(uncompress2(decoded,&c,out,&a)!=Z_OK || c!=count||a!=b||memcmp(data,decoded,count))return 3;
            c=sizeof(decoded);
            if(ref_uncompress2(decoded,&c,out,&b)!=Z_OK || c!=count||a!=b||memcmp(data,decoded,count))return 4;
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
    run("clang", "-O2", *flags, "wrapper.c", "c_ref.o", "u_ref.o", "compress.o", "uncompr.o",
        "gzclose.o", "zutil.o", "-lz", "-o", "wrapper")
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
    run("clang", "-O2", *flags, "gzip_test.c", "gzlib.o", "gzwrite.o", "gzread.o", "gzclose.o",
        "zutil.o", "adler32.o", "-lz", "-o", "gztest")
    print(run(work / "gztest"), end="")
