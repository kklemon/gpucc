"""Cross-check freestanding Linux objects, optionally running a mixed Clang executable."""
from pathlib import Path
import os, shutil, subprocess, sys, tempfile

cc = Path(sys.argv[1]).resolve()
mode = sys.argv[2:] or ["--cpu"]
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp)
    def run(*args):
        return subprocess.check_output(args, cwd=path, text=True)
    (path / "kernel.c").write_text(r'''
#if !defined(__linux__) || !defined(__aarch64__) || defined(__APPLE__)
#error wrong platform
#endif
extern unsigned long external;
extern int more(int, ...);
static int local = 3;
static unsigned long *ptr = &external;
int scratch[4];
__attribute__((__section__(".data..cacheline_aligned"), aligned((1<<6)))) int hot = 8;
__attribute__((__section__(".init.text"), __no_instrument_function__))
int entry(int a,int b,int c,int d,int e,int f,int g,int h,int i,int j,int k)
{
    char v = -1;
    int x = (i++ ?: k);
    scratch[1] = i;
    return x + j + k + v + local + *ptr + hot + more(1,2,3,4,5,6,7,8,9,10);
}
extern typeof(entry) entry;
asm(".section \".export_symbol\",\"a\" ; __export_symbol_entry: ; .asciz \"GPL\" ; .asciz \"\" ; .balign 8 ; .quad entry ; .previous");
''')
    (path / "caller.c").write_text(r'''
unsigned long external = 7;
extern int scratch[4], hot;
extern int entry(int,int,int,int,int,int,int,int,int,int,int);
int more(int x, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, x);
    for(int i=2; i<=10; ++i)
        if (__builtin_va_arg(ap,int) != i) return -100;
    __builtin_va_end(ap);
    return x;
}
void _start(void) {
    int result = entry(1,2,3,4,5,6,7,8,9,10,11);
    int bad = result != 304 || scratch[1] != 10 || ((unsigned long)&hot & 63);
    bad |= entry(1,2,3,4,5,6,7,8,0,10,11) != 306 || scratch[1] != 1;
    register long status asm("x0") = bad;
    register long exit_nr asm("x8") = 93;
    asm volatile("svc 0" :: "r"(status), "r"(exit_nr) : "memory");
    __builtin_unreachable();
}
''')
    for prefix, extra in [("kernel", []), ("native", ["--native-pp"])]:
        result = run(cc, "--target=arm64-linux", *mode, "--check", *extra, "-c", "kernel.c", "-o", prefix+".o")
        assert "target=arm64-linux" in result, result
    obj = (path/"kernel.o").read_bytes()
    assert obj[:7] == b"\x7fELF\x02\x01\x01" and obj[16:20] == b"\1\0\xb7\0"
    assert obj == (path/"native.o").read_bytes()
    read = shutil.which("llvm-readelf") or shutil.which("readelf")
    if read:
        info = run(read,"-WSrs","kernel.o")
        for item in [".init.text",".data..cacheline_aligned",".export_symbol","R_AARCH64_ABS64",
                     "R_AARCH64_ADR_PREL_PG_HI21","R_AARCH64_ADD_ABS_LO12_NC","R_AARCH64_CALL26"]:
            assert item in info, info
    qemu = os.environ.get("QEMU_USER_AARCH64") or shutil.which("qemu-aarch64")
    if qemu:
        run("clang", "--target=aarch64-linux-gnu", "-ffreestanding", "-mgeneral-regs-only",
            "-fuse-ld=lld", "-static", "-nostdlib", "caller.c", "kernel.o", "-o", "test")
        run(qemu, "./test")
    print("ARM64 ELF, preprocessing, sections, exports" + (", mixed ABI passed" if qemu else " passed (no qemu-aarch64)"))
