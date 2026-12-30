"""Integration checks for the optional Metal/host driver. No CUDA required."""
from pathlib import Path
import platform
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

    # Real multi-TU data, BSS, string, external, and function relocations.
    (work / "lib.c").write_text("""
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

    for text in ('int f(void) {', 'asm("nop");', 'int i __attribute__((section(".custom")));'):
        (work / "bad.i").write_text(text)
        driver(BACKEND, "bad.i", fail=True)
        assert not (work / "bad.o").exists()
    driver(BACKEND, "--bench", "0", "empty.i", fail=True)
    driver(BACKEND, "empty.i", "-o", "empty.i", fail=True)

    if sys.platform == "linux" and platform.machine() == "x86_64":
        subprocess.run(["cc", "-no-pie", "main.o", "lib.o", "-o", "test"], cwd=work, check=True)
        assert subprocess.check_output([work / "test"], cwd=work) == b"ok\n"
        driver("--cpu", "-I" + str(ROOT / "include"), str(ROOT / "tests/c99_torture.c"))
        subprocess.run(["cc", "-no-pie", "c99_torture.o", "-lm", "-o", "c99"], cwd=work, check=True)
        subprocess.run([work / "c99"], cwd=work, check=True)
    print(f"gpucc {BACKEND} backend tests passed")
