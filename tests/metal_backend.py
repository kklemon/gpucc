"""Integration checks for the optional Metal/host driver. No CUDA required."""
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import tempfile

EXE = Path(sys.argv[1]).resolve()
ROOT = Path(__file__).resolve().parents[1]
BACKEND = "--metal" if sys.platform == "darwin" else "--cpu"


def driver(*args, fail=False):
    cmd = [str(EXE), *args]
    result = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=90)
    if (result.returncode != 0) != fail or result.returncode < 0:
        raise AssertionError((cmd, result.returncode, result.stdout, result.stderr))
    return result.stdout


def elf_sections(path):
    data = path.read_bytes()
    offset, = struct.unpack_from("<Q", data, 40)
    stride, count, names = struct.unpack_from("<HHH", data, 58)
    entries = [struct.unpack_from("<IIQQQQIIQQ", data, offset + stride*i) for i in range(count)]
    base = entries[names][4]
    return {data[base+h[0]:].split(b"\0", 1)[0].decode(): h for h in entries}


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)

    # Exercise all tile alignments, line markers, TU ends, numeric suffixes,
    # escaped quotes, long runs without a line break, and the wide-token path.
    (work / "empty.i").touch()
    with (work / "edges.i").open("w") as f:
        f.write('# 42 "file with spaces.c" 1\n#pragma pack(push,1)\n')
        for pad in range(32):
            f.write(" " * pad)
            f.write(r"""x >>= 2; L"a \" b" '\'' 0x1.fp-4f .5e+6 13ULL 077 0b0101 a##b""" + "\n")
        f.write('"'+ "a ,() '\\t" * 12000 + '";\n')
        f.write("x=(a[i++]!=b && c->d<=-3) ? a : 0; " * 70000)
    assert "verified" in driver(BACKEND, "--lex-only", "--check", "empty.i", "edges.i", "empty.i")

    # Linux uses LONG_MAX as a switch label. Signed wraparound in the
    # case iterator used to fill the entire table with spurious cases.
    (work / "timeout.i").write_text("""
        int timeout(long t) {
            switch (t) {
                case ((long)(~0UL >> 1)): return 1;
                case 0: return 2;
                default: return 3;
            }
        }
    """)
    driver(BACKEND, "--check", "-mcmodel=kernel", "timeout.i")
    assert elf_sections(work / "timeout.o")[".text"][5] < 1024

    # Real multi-TU data, BSS, string, external, and function relocations.
    (work / "lib.c").write_text("""
        #if defined(__SSE2__) || defined(__SSE__) || defined(__MMX__)
        #error unsupported SIMD intrinsics exposed
        #endif
        #ifdef __has_builtin
        #if __has_builtin(__builtin_rotateleft32)
        #error unsupported Clang builtin exposed
        #endif
        #endif
        static int state;
        static int add(int x) { return x + N; }
        int (*fn)(int) = add;
        int answer(int n) { for (int i=0; i<n; ++i) state += fn(i); return state; }
    """)
    (work / "main.c").write_text("""
        extern int answer(int);
        extern int puts(const char *);
        int main(void) { if (answer(3) != 42) return 1; puts("ok"); return 0; }
    """)
    sources = ["-DN=13", "lib.c", "main.c"]
    driver("--cpu", *sources)
    expected = [(work / name).read_bytes() for name in ("lib.o", "main.o")]
    driver(BACKEND, "--check", *sources)
    for name, ref in zip(("lib.o", "main.o"), expected):
        data = (work / name).read_bytes()
        assert data == ref and data[:6] == b"\x7fELF\x02\x01"
        assert struct.unpack_from("<HH", data, 16) == (1, 62)
    assert "samples=3" in driver(BACKEND, "--bench", "3", "--copies", "4", "-j", "2", *sources)

    # A normal linker must pull only the needed member. Include an unused
    # object with an unsatisfied reference, plus long and spaced names.
    (work / "unused long member.i").write_text("extern int missing(void); int unused(void){return missing();}")
    (work / "a b.i").write_text("int n = 123;")
    pack = [BACKEND, "--check", "--emit-archive", "test.a", "-DN=13",
            "unused long member.i", "a b.i", "lib.c"]
    driver(*pack)
    archive = work / "test.a"
    orig = archive.read_bytes()
    assert orig.startswith(b"!<arch>\n/ ") and expected[0] in orig
    assert not (work / "a b.o").exists()
    driver(*pack)
    assert archive.read_bytes() == orig
    if sys.platform == "linux":
        names = subprocess.check_output(["ar", "t", archive], text=True).splitlines()
        assert names == ["unused long member.o", "a b.o", "lib.o"]
        assert subprocess.check_output(["ar", "p", archive, "lib.o"]) == expected[0]
        if platform.machine() == "x86_64":
            subprocess.run(["cc", "-no-pie", "main.o", "test.a", "-o", "from-ar"], cwd=work, check=True)
            assert subprocess.check_output([work / "from-ar"]) == b"ok\n"
    (work / "link.a").symlink_to(archive)
    for name in ("link.a", "lib.c", ".", ""):
        driver(BACKEND, "--emit-archive", name, "-DN=13", "lib.c", fail=True)
    for opts in (["--bench", "1"], ["--index-only"], ["--lex-only"], ["-o", "x.o"],
                 ["--emit-archive", "other.a"], ["lib.c"]):
        driver(*pack, *opts, fail=True)
    assert archive.read_bytes() == orig and not list(work.glob(".gpucc-*"))

    # Check the in-process preprocessor independently of its own reference
    # renderer. Compare the resulting objects with Clang -E on the same tree.
    (work / "first").mkdir()
    (work / "last").mkdir()
    (work / "first" / "choice.h").write_text("""
        #pragma once
        #if defined(SEEN)
        #error pragma once failed
        #endif
        #define SEEN
        #if !defined(__has_include) || !__has_include_next(<choice.h>)
        #error expected a second choice.h
        #endif
        #include_next <choice.h>
    """)
    (work / "last" / "choice.h").write_text("#define CHOICE 27\n")
    (work / "native.c").write_text(r'''
        #define HEADER <choice.h>
        #include HEADER
        #include <choice.h>
        #if 0
        #if 1
        #error nested inactive branches
        #endif
        #elif 0
        #error false condition
        #endif
        #define CAT(x, y) x ## y
        #define STR(x) #x
        #define EXPAND(x) STR(x)
        #define VERSION X.Y.Z
        #define X 1
        #define Y 5
        #define Z 6
        #define HERE(x, y) (x+y+__LINE__)
        #define ADD(x, ...) (x + __VA_ARGS__)
        #define ALIAS ADD
        #define U 99
        // Same 14-bit FNV bucket. Always compare the full spelling.
        #define NAME439 208
        #define NAME710 13
        int collisions[] = { NAME710, NAME439 };
        #undef NAME710
        int NAME710 = NAME439;
        #define VALUE 4
        int before = VALUE;
        #undef VALUE
        int VALUE = CHOICE;
        #define VALUE 7
        int after = VALUE;
        #if !defined(VALUE) || VALUE < 3
        #error wrong macro version
        #elif defined(CHOICE) && (CHOICE == 27) && !__has_include(<absent.h>)
        int CAT(hello, world) = 23U;
        #else
        #error conditional failed
        #endif
        const char* version = EXPAND(VERSION);
        const char* raw = "X // no \" /* comment */";
        const char* quoted = STR( X  /* collapsed */ Y );
        const char* file = __FILE__;
        int counters[] = { __COUNTER__, __COUNTER__ };
        int result(void) {
            /* #error */ return ALIAS(1, \
                2) + HERE(3,
                4) + CHOICE + VALUE;
        }
    ''')
    pp = ["-Ifirst", "-Ilast", "native.c"]
    driver("--cpu", *pp)
    ref = (work / "native.o").read_bytes()
    for backend in {"--cpu", BACKEND}:
        stats = driver(backend, "--native-pp", "--check", *pp)
        assert "pp=native" in stats and "pp_headers=2" in stats
        if backend == "--metal":
            assert "pp_fused=1" in stats and "metal_submits=2 " in stats
        assert int(stats.split("pp_candidates=")[1].split()[0]) > 0
        assert (work / "native.o").read_bytes() == ref
    stats = driver(BACKEND, "--native-pp", "--check", "--bench", "2", "--copies", "3",
                   "empty.i", *pp, "lib.c", "-DN=13")
    if BACKEND == "--metal":
        # One preprocessing submission, then warmup + two front/lower pairs.
        assert "pp_fused=0" in stats and "metal_submits=7 " in stats
    (work / "zero.c").touch()
    (work / "data.c").write_text("int data = 42;\n")
    stats = driver(BACKEND, "--native-pp", "--check", "zero.c", "data.c")
    if BACKEND == "--metal":
        assert "pp_fused=1" in stats and "metal_submits=1 " in stats
    # Restored names must be new versions. Earlier GPU pieces retain the
    # definition visible at their use, even if a header pops the macro.
    (work / "restore.h").write_text('#pragma pop_macro("A")\n')
    (work / "directives.c").write_text(r"""
        #define A 17
        #pragma push_macro("A")
        #pragma push_macro("ABSENT")
        #define ABSENT 123
        #undef A
        #define A 29
        int before_pop = A;
        #pragma push_macro ("A")
        #undef A
        #define A(x) ((x)+1)
        int call(int n) { return A(n); }
        #pragma pop_macro("A")
        int inner_pop = A;
        #pragma pop_macro("ABSENT")
        #ifdef ABSENT
        #error expected an undefined macro
        #endif
        #define LOCATION 777
        #line LOCATION "source with spaces.c"
        #if __LINE__ != 777
        #error incorrect logical line
        #endif
        #include "restore.h"
        int outer_pop = A;
        const char *filename = __FILE__;
        #line 19
        #define PLUS(a,b) a ## b+
        int location(void) { return __LINE__ PLUS(+,) 3; }
    """)
    driver("--cpu", "directives.c")
    reference = (work / "directives.o").read_bytes()
    for backend in {"--cpu", BACKEND}:
        driver(backend, "--native-pp", "--check", "directives.c")
        assert (work / "directives.o").read_bytes() == reference
    # Drive the variable-length expansion scan through three levels.
    (work / "scan.c").write_text("#define X 12345\n#define Y\n" + "Y X + " * 40000 + "0\n")
    stats = driver(BACKEND, "--native-pp", "--lex-only", "--check", "zero.c", "scan.c", "zero.c")
    if BACKEND == "--metal":
        assert "pp_fused=1" in stats and "metal_submits=1 " in stats
    # The function-like expansions exceed the old 4 KiB conditional buffer.
    (work / "large-if.c").write_text(
        "#define TERM(x) (((x) + 42) != 43) ||\n#define TERMS " + "TERM(1) " * 512 +
        "\n#if TERMS __COUNTER__ != 0\n#error expanded conditional\n#endif\n"
        "#if __COUNTER__ != 1\n#error repeated macro evaluation\n#endif\nint yes(void){return 1;}\n")
    driver(BACKEND, "--native-pp", "--check", "large-if.c")
    # Redefinition leaves a conservative bound far above the actual size.
    # Use the exact expansion length before allocating the lexer buffers.
    (work / "slack.c").write_text("#define X " + "1" * 15 + "\n#undef X\n#define X 1\n" +
                                 "X + " * 80000 + "0\n")
    stats = driver(BACKEND, "--native-pp", "--lex-only", "--check", "slack.c")
    if BACKEND == "--metal":
        assert "pp_fused=0" in stats and "metal_submits=2 " in stats
    for text in ("#include <missing.h>", "#if 1\n", "#else\n", "/*", "#error stop", "x\0y"):
        (work / "pp-error.c").write_text(text)
        driver(BACKEND, "--native-pp", "pp-error.c", fail=True)
        assert not (work / "pp-error.o").exists()

    # Force multiple prefix-scan levels for code and relocation offsets.
    # Alternate branches, back edges, floating point and external calls.
    with (work / "many.i").open("w") as f:
        f.write("extern double adjust(double);\n")
        for i in range(1024):
            f.write(f"""
                double fn{i}(double x, int n) {{
                    for (int j = 0; j < n; j++) {{
                        if (j & 1) x += adjust(x + {i}.25);
                        else x -= adjust(x * 1.5);
                    }}
                    return x;
                }}
            """)
    stats = driver(BACKEND, "--check", "many.i")
    expected_count = 1024 if BACKEND == "--metal" else 0
    assert f"gpu_functions={expected_count}" in stats.split() and "functions=1024" in stats.split()
    driver(BACKEND, "--host-codegen", "many.i", "-o", "direct.o")
    assert (work / "many.o").read_bytes() == (work / "direct.o").read_bytes()

    # Both register and immediate right operands, including casts,
    # signed/unsigned comparisons, variable shifts and negative constants.
    with (work / "ints.i").open("w") as f:
        for i, t in enumerate(("int", "unsigned", "long", "unsigned long")):
            for j, op in enumerate(("+", "-", "*", "&", "|", "^", "==", "!=", "<", "<=", ">", ">=", "<<", ">>")):
                f.write(f"{t} pair{i}_{j}({t} a, {t} b) {{return a {op} b;}}\n")
                f.write(f"{t} imm{i}_{j}({t} a) {{return a {op} 3;}}\n")
        f.write("""
            int arithmetic(long x, unsigned y, int n) {
                return ((signed char)x == -1 && (unsigned short)x == 65535 &&
                    (_Bool)x && y > 7 && (y >> n) == 1 && ((int)x >> n) == -1 &&
                    (y ^ 1) == 9 && y * 3 - 2 == 22 && (x + 1) == 0);
            }
        """)
    stats = driver(BACKEND, "--check", "ints.i")
    if BACKEND == "--metal":
        assert int(stats.split("gpu_integer_ops=")[1].split()[0]) > 50

    # Exercise GPU width selection, raw asm, custom ELF sections and the
    # in-process assembler independently of the file-scope clang fallback.
    (work / "sections.i").write_text("""
        #pragma GCC diagnostic push
        static struct entry { long x, y; } empty[] = {};
        int value __attribute__((section(".init.data"), aligned(64))) = 35;
        int zero __attribute__((section(".bss.test")));
        __attribute__((section(".init.text"))) int run(void) { return value + zero; }
        extern int other(void) __attribute__((alias("run")));
        extern int weak(void) __attribute__((weak, alias("other")));
        int (*const start)(void) __attribute__((section(".initcall6.init"))) = weak;
        int scalar(signed char *p, unsigned short *q, double *d, float *f) {
            *p = -2; *q = 65535; *d = 4.5; *f = 1.5f;
            if (*p >= 0 || *q != 65535) return 0;
            return (*d - *f) == 3 && sizeof(empty) == 0;
        }
        #pragma GCC diagnostic pop
    """)
    (work / "inline.i").write_text("""
        long step(long x) {
            if (x > 0) {
                asm volatile("addq $7, %0" : "+r"(x) : : "cc");
                if (x > 100) return x - 1;
            }
            return x;
        }
        extern long forward(long) __attribute__((alias("step")));
        extern long second(long) __attribute__((weak, alias("forward")));
        void pause_cpu(void) { asm volatile("pause"); }
    """)
    (work / "scope.i").write_text(r'''
        asm(".text\n.globl via_asm\n.type via_asm,@function\nvia_asm:\n"
            "  call run\n  ret\n");
        extern int via_asm(void), run(void), other(void), weak(void);
        extern int (*const start)(void);
        extern int scalar(signed char *, unsigned short *, double *, float *);
        extern int arithmetic(long, unsigned, int);
        extern long step(long), second(long);
        extern void pause_cpu(void);
        int main(void) {
            signed char p; unsigned short q; double d; float f;
            pause_cpu();
            if (!arithmetic(-1, 8, 3) || step(101) != 107) return 3;
            if (!scalar(&p, &q, &d, &f) || step(0) || second(1) != 8) return 1;
            if (run != other || run != weak || step(start()) != 42) return 2;
            return via_asm() != 35;
        }
    ''')
    stats = driver(BACKEND, "--check", "sections.i", "inline.i")
    assert "asm_external_tus=0" in stats.split() and "asm_functions=1" in stats.split()
    sections = elf_sections(work / "sections.o")
    assert sections[".init.text"][1:3] == (1, 6)
    assert sections[".init.data"][1:3] == (1, 3) and sections[".init.data"][8] == 64
    assert sections[".bss.test"][1:3] == (8, 3)
    assert sections[".initcall6.init"][1:3] == (1, 2)
    assert sections[".rela.initcall6.init"][5] == 24
    assert "asm_external_tus=1" in driver(BACKEND, "--check", "scope.i").split()
    driver(BACKEND, "--check", "--emit-archive", "sections.a", "sections.i", "inline.i", "scope.i")
    data = (work / "sections.a").read_bytes()
    count, = struct.unpack_from(">I", data, 68)
    names = data[72+4*count:68+int(data[56:66])].split(b"\0")
    assert {b"run", b"other", b"weak", b"forward", b"second", b"via_asm", b"zero"} <= set(names)
    assert b"arithmetic" not in names  # undefined in this archive

    (work / "guards.i").write_text("""
        extern void unresolved(void);
        static int leaf(void);
        static int middle(void);
        static int disabled(void) { return middle(); }
        static int middle(void) { return leaf(); }
        static int leaf(void) { return 0; }
        static void dead(void) { unresolved(); }
        void live(void) { if (disabled()) dead(); }
    """)
    driver(BACKEND, "--check", "-mcmodel=kernel", "-mno-sse", "-funsigned-char", "guards.i")
    assert b"dead\0" not in (work / "guards.o").read_bytes()
    assert b"unresolved\0" not in (work / "guards.o").read_bytes()

    for text in ('int f(void) {', 'asm("invalid_opcode_for_test");',
                 'int a(void) __attribute__((alias("b"))); int b(void) __attribute__((alias("a")));',
                 'int f(void) __attribute__((alias("missing")));'):
        (work / "bad.i").write_text(text)
        driver(BACKEND, "bad.i", fail=True)
        assert not (work / "bad.o").exists()
    driver(BACKEND, "--bench", "0", "empty.i", fail=True)
    for opts in (["--bench", "1"], ["--index-only"], ["--lex-only"]):
        driver(BACKEND, "--pipeline-mib", "1", *opts, "empty.i", fail=True)
    for target in ("0", "1024"):
        driver(BACKEND, "--pipeline-mib", target, "empty.i", fail=True)
    driver(BACKEND, "empty.i", "-o", "empty.i", fail=True)

    if sys.platform == "linux" and platform.machine() == "x86_64":
        if shutil.which("gcc") and shutil.which("ar"):
            # One Kbuild-style saved command, plus the three archive
            # indices used by the exporter. No kernel download required.
            tree = work / "linux"
            for archive in ("vmlinux.a", "lib/lib.a", "arch/x86/lib/lib.a"):
                (tree / archive).parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(["ar", "cr", archive], cwd=tree, check=True)
            (tree / "include/generated").mkdir(parents=True)
            (tree / "include/generated/autoconf.h").write_text("#define CONFIG_TEST 42\n")
            (tree / "init").mkdir()
            (tree / "init/version-timestamp.c").write_text(
                "#if __STDC_HOSTED__ || !__has_builtin(__builtin_expect)\n#error target profile\n#endif\n"
                "const char *module = KBUILD_MODNAME;\nint value = CONFIG_TEST;\n")
            (tree / "init/.version-timestamp.o.cmd").write_text(
                "savedcmd_init/version-timestamp.o := gcc -nostdinc -m64 -mno-sse -mcmodel=kernel "
                "-fno-PIE -funsigned-char -ffreestanding -fmacro-prefix-map=./= -std=gnu11 "
                "-I./include -include ./include/generated/autoconf.h -DKBUILD_MODNAME='\"version\"' "
                "-c -o init/version-timestamp.o init/version-timestamp.c\n"
                "deps_init/version-timestamp.o := \\\n  include/generated/autoconf.h \\\n\n")
            prepare = [sys.executable, ROOT / "scripts/prepare_metal_kernel.py"]
            subprocess.run([*prepare, "--native", tree, "meta"], cwd=work, check=True)
            assert not list((work / "meta").glob("*.i"))
            assert (work / "meta/sources.list").read_text().splitlines() == [
                "include/generated/autoconf.h", "init/version-timestamp.c"]
            driver("--kernel-manifest", "meta/kernel.tsv", "--kernel-root", "linux")
            subprocess.run([*prepare, tree, "reference"], cwd=work, check=True)
            driver("-mcmodel=kernel", "-mno-sse", "-funsigned-char",
                   "reference/init__version-timestamp.i", "-o", "reference.o")
            assert (work / "init__version-timestamp.o").read_bytes() == (work / "reference.o").read_bytes()

        subprocess.run(["cc", "-no-pie", "sections.o", "inline.o", "scope.o", "guards.o", "ints.o",
                        "-o", "mixed"], cwd=work, check=True)
        subprocess.run([work / "mixed"], cwd=work, check=True)
        subprocess.run(["cc", "-no-pie", "main.o", "lib.o", "-o", "test"], cwd=work, check=True)
        assert subprocess.check_output([work / "test"], cwd=work) == b"ok\n"
        driver("--cpu", "-I" + str(ROOT / "include"), str(ROOT / "tests/c99_torture.c"))
        subprocess.run(["cc", "-no-pie", "c99_torture.o", "-lm", "-o", "c99"], cwd=work, check=True)
        subprocess.run([work / "c99"], cwd=work, check=True)
    print(f"gpucc {BACKEND} backend tests passed")
