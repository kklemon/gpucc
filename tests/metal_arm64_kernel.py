"""Compare mixed generated/LLVM functions with an independent Clang binary."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

tools = Path(sys.argv[1]).resolve()
qemu = os.environ.get("QEMU_USER_AARCH64") or shutil.which("qemu-aarch64")
if not qemu:
    raise SystemExit("Set QEMU_USER_AARCH64 to qemu-aarch64")
cc = ["clang", "--target=aarch64-linux-gnu", "-fno-pic", "-ffreestanding",
      "-mgeneral-regs-only", "-fno-optimize-sibling-calls", "-O2"]

with tempfile.TemporaryDirectory() as d:
    tmp = Path(d)

    def run(*args):
        return subprocess.check_output(args, cwd=tmp)

    (tmp / "code.c").write_text(r"""
typedef unsigned long u64;
typedef unsigned int u32;
static u64 data[] = {2,17,39,13,7,59,67,91};
static volatile u64 sink;
__attribute__((noinline)) static u64 residual(u64 a, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap,a);
    u64 b=__builtin_va_arg(ap,u64);
    __builtin_va_end(ap);
    return (a*31) ^ b;
}
__attribute__((noinline)) static long step(long x, int b) {
    return (x/37) ^ (x%17) ^ (b>>3) ^ (b < -73 ? x:0);
}
__attribute__((noinline)) u64 mix(u64 x, u64 y, u64 n, u64 (*fn)(u64),
        int b, unsigned char c, u64 t, u64 f, int g, u64 i) {
    u64 a=x;
    for (int k=0;k<17;++k) {
        u64 next=y+(a>>7) + data[(x+k)&7];
        y=a;
        a=next;
    }
    u64 v=step((long)a,b)+__builtin_popcountl(y)+__builtin_clzl(a|1);
    v ^= __builtin_bswap64(x) + __builtin_ctzl(y|256);
    v += (x % (n|1)) + (y / (n|1)) + (u64)(u32)(b+g);
    v ^= residual(v,c+i);
    switch (n&7) {
        case 0: v^=t; break;
        case 1: v+=f; break;
        case 2: v=fn(v); break;
        case 3: v=(v<<17)|(v>>47); break;
        default: v^=x>>4;
    }
    sink=v;
    return sink;
}
""")
    (tmp / "entry.c").write_text(r"""
typedef unsigned long u64;
extern u64 mix(u64,u64,u64,u64(*)(u64),int,unsigned char,u64,u64,int,u64);
static u64 callback(u64 x) {return x*137+9;}
static u64 result[4096];
void _start(void) {
    u64 s=177013, x=1;
    for (int i=0;i<4096;i++) {
        s^=s<<13; s^=s>>7; s^=s<<17;
        x=mix(x,s,i,callback,(int)(s>>33)-30000,(unsigned char)s,27,79,i-2000,s>>2);
        result[i]=x;
    }
    register u64 fd asm("x0")=1, count asm("x2")=sizeof(result), nr asm("x8")=64;
    register void *p asm("x1")=result;
    asm volatile("svc 0" : "+r"(fd) : "r"(p),"r"(nr),"r"(count) : "memory");
    nr=93; fd=0;
    asm volatile("svc 0" :: "r"(nr), "r"(fd));
    __builtin_unreachable();
}
""")
    run(*cc, "-c", "entry.c", "-o", "entry.o")
    run(*cc, "-c", "code.c", "-o", "reference.o")
    run(*cc, "-emit-llvm", "-c", "code.c", "-o", "code.bc")
    run(tools/"import", "code.bc", "mixed")
    report = (tmp/"mixed.tsv").read_text()
    selected = {s.split("\t")[0] for s in report.splitlines() if "\tgpu\t" in s}
    assert "mix" in selected and "step" in selected and "residual" not in selected, report
    run("llc", "-filetype=obj", "mixed.bc", "-o", "host.o")
    run(tools/"gpucc-kernel-arm64", "--cpu", ".", "out")
    run("ld.lld", "-r", "host.o", "out/mixed.o", "-o", "mixed.o")
    run("llvm-objcopy", "--localize-symbols=mixed.local", "mixed.o")
    for case in ["reference", "mixed"]:
        run(*cc, "-static", "-nostdlib", "-fuse-ld=lld", "entry.o", case+".o", "-o", case)
    ref = run(qemu, "./reference")
    generated = run(qemu, "./mixed")
    assert len(ref)==4096*8 and ref==generated, next(
        (i//8 for i, (a,b) in enumerate(zip(ref,generated)) if a!=b), "length mismatch")
    print("ARM64 kernel IR mixed ABI and 4096 Clang differential results passed")
