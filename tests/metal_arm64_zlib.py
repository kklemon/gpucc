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
