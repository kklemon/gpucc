"""Validate Darwin objects on Linux and run them against Clang on Apple Silicon."""
from pathlib import Path
import os
import platform
import random
import struct
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
metal = sys.platform == "darwin"
target = "--target=arm64-darwin"


def run(*args, fail=False):
    result = subprocess.run([exe, target, *args], cwd=work, capture_output=True, text=True, timeout=90)
    if result.returncode != int(fail):
        raise AssertionError((args, result.returncode, result.stdout, result.stderr))
    return dict(x.split("=", 1) for x in result.stdout.split() if "=" in x)


with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    (work / "basic.c").write_text("""
        #if !defined(__arm64__) || !defined(__APPLE__)
        #error missing Darwin target
        #endif
        int add(int a, int b) { return a+b; }
        unsigned magic(void) { return MAGIC; }
        int last(int a, int b, int c, int d, int e, int f, int g, int h) { return h; }
        signed s(int x) { return (x / 3) + (x % 5) - (-x >> 2u) + (!x) + (x < 0); }
        int mixed(int a, unsigned b) { return a < b; }
    """)
    # Compare generated functions to the same expressions compiled into
    # the harness. Unsigned inputs keep wrapping arithmetic well defined.
    exprs = ["x", "y", "x - y - 3u", "~(+x) + -y * 6u", "x ^ y & 0xf0u | 010",
             "0b101u + (x >> (y & 31u))", "x << 3u", "x / (y | 1u)", "x % (y | 1u)",
             "x == y", "x != y", "x <= y", "x >= y", "x > y", "x < y", "!!x"]
    rng = random.Random(403)
    for _ in range(257):
        exp = "x"
        for _ in range(6):
            op = rng.choice(["+", "-", "*", "&", "|", "^"])
            exp = f"({exp} {op} (y + {rng.randrange(2**32)}u))"
        exprs.append(exp)
    (work / "expressions.i").write_text("".join(
        f"unsigned f{i}(unsigned x, unsigned y){{return {exp};}}\n" for i, exp in enumerate(exprs)))
    inputs = ["-DMAGIC=0xfedcab01u", "basic.c", "expressions.i"]
    run("--cpu", *inputs)
    expected = [(work / obj).read_bytes() for obj in ("basic.o", "expressions.o")]
    header = struct.unpack_from("<8I", expected[0])
    assert header[:5] == (0xfeedfacf, 0x100000c, 0, 1, 4)
    assert struct.unpack_from("<II", expected[0], 32 + header[5]) == (0x0b010000, 0xd65f03c0)
    assert b"_add\0" in expected[0] and b"_magic\0" in expected[0]
    for flags in (["--host-codegen"], []):
        stats = run("--check", *flags, *inputs)
        assert stats["target"] == "arm64-darwin" and int(stats["functions"]) == len(exprs)+5
        assert int(stats["gpu_parsed"]) == (len(exprs)+5 if metal and not flags else 0)
        assert expected == [(work / obj).read_bytes() for obj in ("basic.o", "expressions.o")]
    assert run("--bench", "2", "--copies", "3", "--check", "expressions.i")["units"] == "3"

    # Three distinct imports, two references to add, swapped operands,
    # zero arguments, and all eight incoming integer registers in use.
    (work / "calls.i").write_text("""
        extern int add(int, int);
        extern unsigned magic(void);
        extern int last(int,int,int,int,int,int,int,int);
        int plus(int a, int b) { return add(b + 3, (a * 2) - 1); }
        int twice(int x) { return add(x,x); }
        unsigned load(void) { return magic(); }
        int flip(int a,int b,int c,int d,int e,int f,int g,int h) { return last(h,g,f,e,d,c,b,a); }
    """)
    run("--check", "calls.i")
    calls = (work / "calls.o").read_bytes()
    reloc, count = struct.unpack_from("<II", calls, 32+72+56)
    assert count == 4
    entries = [struct.unpack_from("<II", calls, reloc+i*8) for i in range(count)]
    assert entries == sorted(entries, reverse=True)
    assert [e[1] for e in entries] == [0x2d000006, 0x2d000005, 0x2d000004, 0x2d000004]
    run("--cpu", "calls.i")
    assert (work / "calls.o").read_bytes() == calls
    run("--check", "calls.i")
    if metal and platform.machine() == "arm64":
        decls = "".join(f"unsigned f{i}(unsigned,unsigned);\n" for i in range(len(exprs)))
        checks = "".join(f"if(f{i}(x,y)!=({exp})) return 10;\n" for i, exp in enumerate(exprs))
        (work / "main.c").write_text(decls + """
            int add(int,int), s(int), mixed(int,unsigned);
            int last(int,int,int,int,int,int,int,int);
            unsigned magic(void);
            int plus(int,int), twice(int), flip(int,int,int,int,int,int,int,int);
            unsigned load(void);
            int main(void) {
                if (last(1,2,3,4,5,6,7,-8) != -8 || magic() != 0xfedcab01u) return 1;
                if (flip(8,7,6,5,4,3,2,1) != 8 || load() != magic()) return 4;
                for (int a = -1000; a <= 1000; a++) {
                    unsigned x = a * 0xd75da313u, y = a * 0x7231ae2bu;
                    if (add(a,4) != a+4 || mixed(a,y) != (a<y)) return 2;
                    if (plus(a,5) != 2*a+7 || twice(a) != 2*a) return 5;
                    if (s(a) != (a/3)+(a%5)-(-a>>2u)+(!a)+(a<0)) return 3;
        """ + checks + "}}")
        subprocess.run(["clang", "main.c", "basic.o", "calls.o", "expressions.o", "-o", "native"],
                       cwd=work, check=True)
        subprocess.run([work / "native"], check=True, timeout=10)
        (work / "entry.c").write_text("extern int add(int,int); int main(void){return add(43,-43);}")
        run("--check", "entry.c")
        subprocess.run(["clang", "entry.o", "basic.o", "-o", "direct"], cwd=work, check=True)
        subprocess.run([work / "direct"], check=True, timeout=10)

    # Unsupported syntax, ambiguous names, invalid constants and stack
    # limits must all decline before any object is published.
    for bad in ["", "int global;", "int f(int a, int a){return a;}",
                "int f(){return 1;} int f(){return 2;}", "int f(){return 1;} int g;",
                "int f(){return 2;} #pragma weak f", "int f(int *p){return *p;}",
                "int f(int a){if(a)return 1; return 0;}", "int f(){return foo();}",
                "extern int f(int); int g(void){return f();}",
                "extern int f(int); int g(void){return f(1)+2;}",
                "extern int f(int); int g(void){return f(1,2);}",
                "extern int f(int); int g(int f){return f(1);}",
                "extern int f(int); int g(void){return f(());}",
                "long f(){return 0;}", "int f(){return 1 + ;}",
                "int f(){return " + "(" * 26 + "1" + ")" * 26 + ";}",
                "int f(){return " + "+".join(["1"]*60) + ";}",
                *("int f(){return " + val + ";}" for val in
                  ["x", "08", "42garbage", "0xfffffffffU", "1L", "2147483648", "$4", "1.0"])]:
        (work / "bad.i").write_text(bad)
        run(*inputs, "bad.i", fail=True)
        assert not (work / "bad.o").exists()
    for opts in (["-mcmodel=kernel"], ["--native-pp"], ["--kernel-manifest", "wrong"],
                 ["-mno-sse"], ["--emit-archive", "x.a"]):
        run("expressions.i", *opts, fail=True)

    # Retained buffers and native mode must not leak into the default target.
    env = dict(os.environ, GPUCC_DAEMON_SOCK=str(work / "native.sock"), GPUCC_DAEMON_BIN=str(exe))
    def request(*args):
        return subprocess.check_output([exe.with_name("gpucc-client"), *args], cwd=work, env=env, timeout=90)
    try:
        request(target, "--check", *inputs)
        assert (work / "basic.o").read_bytes() == expected[0]
        (work / "simple.i").write_text("int main(void){return 0;}")
        request("simple.i")
        assert (work / "simple.o").read_bytes().startswith(b"\x7fELF")
        request(target, "--check", "simple.i")
        assert (work / "simple.o").read_bytes()[:4] == b"\xcf\xfa\xed\xfe"
    finally:
        request("--daemon-stop")
print("gpucc ARM64 Darwin tests passed")
