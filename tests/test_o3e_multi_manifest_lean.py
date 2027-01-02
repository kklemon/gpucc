#!/usr/bin/env python3
"""
Focused end-to-end regression suite for Agent O3E:
1. Persistent pre-VFS disk-mode manifest (.gmf) & multi-slot CompileManifest LRU
   across multi-command builds (--outdir, -c, host-link -o), interleaved projects,
   sub-second same-size in-place edits, shadowed headers, and flag/env toggles.
2. -O2/-O3/-Os SIMT parse_lean unlock (>=16 functions): verifies activation,
   GPUCC_NO_O3_FAST=1 opt-out, volatile/narrow-param/8-arg/loop/shift/switch
   semantic equivalence against -O0 and GPUCC_NO_O3_FAST=1.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


class PrivateDaemon:
    def __init__(self, gpucc_bin: str, client_bin: str, sock_path: str, env_extra: dict):
        self.gpucc_bin = gpucc_bin
        self.client_bin = client_bin
        self.sock_path = sock_path
        self.env = os.environ.copy()
        for k in (
            "GPUCC_DAEMON", "GPUCC_DAEMON_BIN", "GPUCC_TRACE", "GPUCC_VERIFY",
            "GPUCC_NO_TU_CACHE", "GPUCC_NO_CACHE", "GPUCC_COLD_CACHE",
            "GPUCC_EXPERIMENTS", "GPUCC_MANIFEST_SHADOW", "GPUCC_MANIFEST_FORCE_UNCERTAIN",
            "GPUCC_NO_O3_FAST", "GPUCC_NO_LEAN", "GPUCC_ENABLE_LEAN",
        ):
            self.env.pop(k, None)
        self.env["GPUCC_DAEMON_BIN"] = gpucc_bin
        self.env.update(env_extra)
        self.proc = None

    def __enter__(self):
        self.proc = subprocess.Popen(
            [self.gpucc_bin, "--daemon", "--daemon-sock", self.sock_path],
            env=self.env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(400):
            if os.path.exists(self.sock_path):
                time.sleep(0.05)
                break
            if self.proc.poll() is not None:
                raise RuntimeError(f"Daemon exited prematurely: rc={self.proc.returncode}")
            time.sleep(0.01)
        if not os.path.exists(self.sock_path):
            raise RuntimeError(f"Timed out waiting for daemon socket {self.sock_path}")
        return self

    def compile(self, args: list, cwd: str = None, extra_env: dict = None) -> subprocess.CompletedProcess:
        env = self.env.copy()
        if extra_env:
            env.update(extra_env)
        cmd = [self.client_bin, "--daemon-sock", self.sock_path] + args
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=60)

    def __exit__(self, exc_type, exc, tb):
        try:
            subprocess.run(
                [self.client_bin, "--daemon-stop", "--daemon-sock", self.sock_path],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()
        for p in (self.sock_path, self.sock_path + ".pid", self.sock_path + ".lock"):
            try:
                os.unlink(p)
            except FileNotFoundError:
                pass


def run_bin(path: Path) -> str:
    r = subprocess.run([str(path)], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise AssertionError(f"Binary {path} failed rc={r.returncode}: stderr={r.stderr}")
    return r.stdout.strip()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def overwrite_in_place_same_size(path: Path, text: str) -> None:
    data = text.encode("utf-8")
    old_sz = path.stat().st_size
    assert len(data) == old_sz, f"expected same size {old_sz}, got {len(data)}"
    fd = os.open(str(path), os.O_WRONLY)
    try:
        n = os.pwrite(fd, data, 0)
        assert n == len(data)
    finally:
        os.close(fd)


def test_multi_manifest_and_persistent_gmf(gpucc_bin: str, client_bin: str, tmp: Path):
    cache_dir = tmp / "cache_gmf"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Project A: multi-command build (--outdir lib + -c harness + host link)
    proj_a = tmp / "proj_a"
    inc_a1 = proj_a / "inc1"
    inc_a2 = proj_a / "inc2"
    inc_a1.mkdir(parents=True)
    inc_a2.mkdir(parents=True)
    write_text(inc_a2 / "cfg.h", "#define VAL_A 111\n")
    write_text(proj_a / "lib1.c", '#include "cfg.h"\nint fn1(int x) { return x + VAL_A; }\n')
    write_text(proj_a / "lib2.c", 'int fn2(int x) { return x * 3 + 7; }\n')
    write_text(proj_a / "main.c", (
        '#include <stdio.h>\n'
        'int fn1(int); int fn2(int);\n'
        'int main(void) { printf("A=%d\\n", fn1(fn2(10))); return 0; }\n'
    ))
    outdir_a = tmp / "out_a"
    outdir_a.mkdir()
    bindir = tmp / "bin"
    bindir.mkdir()

    # Project B: single-command host-link executable (-O3 ... -o bin)
    proj_b = tmp / "proj_b"
    proj_b.mkdir(parents=True)
    write_text(proj_b / "b1.c", 'int bfn(int x) { return x * 5 + 100; }\n')
    write_text(proj_b / "bmain.c", (
        '#include <stdio.h>\n'
        'int bfn(int);\n'
        'int main(void) { printf("B=%d\\n", bfn(12)); return 0; }\n'
    ))

    sock1 = f"/tmp/o3e_test_1_{os.getpid()}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock1, {"GPUCC_CACHE_DIR": str(cache_dir)}) as d:
        # 1. Cold build Project A (lib --outdir, harness -c) and Project B (host-link -o)
        r = d.compile(["-O3", f"-I{inc_a1}", f"-I{inc_a2}", "--outdir", str(outdir_a),
                       str(proj_a / "lib1.c"), str(proj_a / "lib2.c")])
        assert r.returncode == 0, f"A lib cold failed: {r.stderr}"
        r = d.compile(["-O3", "-c", str(proj_a / "main.c"), "-o", str(outdir_a / "main.o")])
        assert r.returncode == 0, f"A main cold failed: {r.stderr}"
        subprocess.run(["gcc", str(outdir_a / "lib1.o"), str(outdir_a / "lib2.o"),
                        str(outdir_a / "main.o"), "-o", str(bindir / "app_a")], check=True)
        assert run_bin(bindir / "app_a") == "A=148"

        r = d.compile(["-O3", str(proj_b / "b1.c"), str(proj_b / "bmain.c"),
                       "-o", str(bindir / "app_b")])
        assert r.returncode == 0, f"B cold failed: {r.stderr}"
        assert run_bin(bindir / "app_b") == "B=160"

        # 2. Interleaved exact repeat of A and B in SAME daemon -> must hit [TRACE-PMF]
        for label, args in [
            ("A_lib", ["-O3", f"-I{inc_a1}", f"-I{inc_a2}", "--outdir", str(outdir_a),
                       str(proj_a / "lib1.c"), str(proj_a / "lib2.c")]),
            ("A_main", ["-O3", "-c", str(proj_a / "main.c"), "-o", str(outdir_a / "main.o")]),
            ("B_link", ["-O3", str(proj_b / "b1.c"), str(proj_b / "bmain.c"),
                        "-o", str(bindir / "app_b")]),
        ]:
            r = d.compile(args, extra_env={"GPUCC_TRACE": "1"})
            assert r.returncode == 0, f"{label} repeat failed: {r.stderr}"
            combined = r.stdout + "\n" + r.stderr
            assert "[TRACE-PMF]" in combined, (
                f"{label} did not hit [TRACE-PMF]!\nOutput:\n{combined}"
            )
        assert run_bin(bindir / "app_b") == "B=160"

    # 3. Fresh daemon -> STILL hits [TRACE-PMF] from GPUCC_CACHE_DIR!
    sock2 = f"/tmp/o3e_test_2_{os.getpid()}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock2, {"GPUCC_CACHE_DIR": str(cache_dir)}) as d:
        r = d.compile(["-O3", str(proj_b / "b1.c"), str(proj_b / "bmain.c"),
                       "-o", str(bindir / "app_b")], extra_env={"GPUCC_TRACE": "1"})
        assert r.returncode == 0, f"B fresh-daemon repeat failed: {r.stderr}"
        assert "[TRACE-PMF]" in (r.stdout + "\n" + r.stderr)
        assert run_bin(bindir / "app_b") == "B=160"

        # 4. Sub-second same-size in-place edit MUST invalidate .gmf immediately!
        overwrite_in_place_same_size(proj_b / "b1.c", 'int bfn(int x) { return x * 5 + 200; }\n')
        r = d.compile(["-O3", str(proj_b / "b1.c"), str(proj_b / "bmain.c"),
                       "-o", str(bindir / "app_b")], extra_env={"GPUCC_TRACE": "1"})
        assert r.returncode == 0, f"B after in-place edit failed: {r.stderr}"
        assert "[TRACE-PMF]" not in (r.stdout + "\n" + r.stderr), \
            "Sub-second same-size in-place edit erroneously hit [TRACE-PMF]!"
        assert run_bin(bindir / "app_b") == "B=260", f"Expected B=260, got {run_bin(bindir / 'app_b')}"

        # 5. Shadowed header inserted into earlier -I dir MUST invalidate .gmf!
        write_text(inc_a1 / "cfg.h", "#define VAL_A 999\n")
        r = d.compile(["-O3", f"-I{inc_a1}", f"-I{inc_a2}", "--outdir", str(outdir_a),
                       str(proj_a / "lib1.c"), str(proj_a / "lib2.c")],
                      extra_env={"GPUCC_TRACE": "1"})
        assert r.returncode == 0, f"A after shadowed header failed: {r.stderr}"
        assert "[TRACE-PMF]" not in (r.stdout + "\n" + r.stderr), \
            "Shadowed header erroneously hit [TRACE-PMF]!"
        subprocess.run(["gcc", str(outdir_a / "lib1.o"), str(outdir_a / "lib2.o"),
                        str(outdir_a / "main.o"), "-o", str(bindir / "app_a")], check=True)
        assert run_bin(bindir / "app_a") == "A=1036", f"Expected A=1036, got {run_bin(bindir / 'app_a')}"

        # 6. GPUCC_NO_O3_FAST=1 MUST bypass [TRACE-PMF]
        r = d.compile(["-O3", str(proj_b / "b1.c"), str(proj_b / "bmain.c"),
                       "-o", str(bindir / "app_b")],
                      extra_env={"GPUCC_TRACE": "1", "GPUCC_NO_O3_FAST": "1"})
        assert r.returncode == 0, f"B GPUCC_NO_O3_FAST=1 failed: {r.stderr}"
        assert "[TRACE-PMF]" not in (r.stdout + "\n" + r.stderr)
        assert run_bin(bindir / "app_b") == "B=260"

    print("[PASS] test_multi_manifest_and_persistent_gmf")


def test_parse_lean_o2_o3_os(gpucc_bin: str, client_bin: str, tmp: Path):
    src = tmp / "lean_stress.c"
    # >= 24 functions (< 256 so it tests both <256 unlock and -O2/-O3/-Os unlock!)
    # Includes narrow scalar params, 8-arg stack params, volatile local/param,
    # struct pointer access, shifts/rotates, division/modulo, loops, and switches.
    funcs = []
    for i in range(18):
        funcs.append(f"""
__attribute__((noinline))
unsigned int lean_narrow_{i}(signed char a, unsigned short b, int c, unsigned int d) {{
    unsigned int acc = (unsigned int)(int)a * 17u + (unsigned int)b * 31u + (unsigned int)c + d;
    if (acc > 500u) acc -= {i + 3}u;
    else acc += {i + 7}u;
    return acc ^ (unsigned int){i * 13 + 5};
}}""")
    code = """
#include <stdio.h>
#include <stdint.h>

typedef struct { int a; short b; unsigned char c; long d; } Box;

__attribute__((noinline))
long lean_8args(int a, short b, signed char c, unsigned int d,
                long e, unsigned short f, int g, unsigned char h) {
    return (long)a + (long)b * 2L + (long)c * 3L + (long)d * 5L
         + e * 7L + (long)f * 11L + (long)g * 13L + (long)h * 17L;
}

__attribute__((noinline))
int lean_volatile(volatile int x) {
    volatile int y = x + 3;
    y = y * 2;
    return y + x;
}

__attribute__((noinline))
uint32_t lean_rot_shift(uint32_t x, uint32_t y) {
    uint32_t r = (x << 7) | (x >> 25);
    return (r ^ y) + (y >> 3);
}

__attribute__((noinline))
int lean_divmod(int x) {
    return (x / 7) * 100 + (x % 7);
}

__attribute__((noinline))
int lean_switch(int k) {
    switch (k) {
        case 0: return 11;
        case 1: return 22;
        case 2: return 33;
        case 3: return 44;
        case 4: return 55;
        case 5: return 66;
        case 6: return 77;
        default: return -1;
    }
}

__attribute__((noinline))
long lean_loop_struct(Box *boxes, int n) {
    long sum = 0;
    for (int i = 0; i < n; i++) {
        sum += boxes[i].a + boxes[i].b * 3 + boxes[i].c * 7 + boxes[i].d;
    }
    return sum;
}
""" + "\n".join(funcs) + """
int main(void) {
    unsigned int h = 0;
""" + "\n".join(
        f"    h = h * 33u + lean_narrow_{i}((signed char)({i - 9}), (unsigned short)({i * 41 + 12}), {i * 19 - 50}, {i * 73 + 9}u);"
        for i in range(18)
    ) + """
    long s8 = lean_8args(-5, 300, -12, 70000u, -1000L, 40000u, -99, 250u);
    int sv = lean_volatile(42);
    uint32_t sr = lean_rot_shift(0x12345678u, 0x9abcdef0u);
    int sd = lean_divmod(12345) + lean_divmod(-12345);
    int sw = 0;
    for (int k = 0; k < 8; k++) sw = sw * 10 + lean_switch(k);
    Box boxes[4] = {
        {10, -2, 3, 100L}, {20, 4, 5, 200L}, {-30, 6, 7, 300L}, {40, -8, 9, 400L}
    };
    long sl = lean_loop_struct(boxes, 4);
    printf("h=%u s8=%ld sv=%d sr=%u sd=%d sw=%d sl=%ld\\n", h, s8, sv, sr, sd, sw, sl);
    return 0;
}
"""
    write_text(src, code)

    sock = f"/tmp/o3e_lean_{os.getpid()}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock, {"GPUCC_NO_TU_CACHE": "1"}) as d:
        outputs = {}
        for opt in ("-O0", "-O1", "-O2", "-O3", "-Os"):
            out_bin = tmp / f"lean_{opt[1:]}"
            r = d.compile([opt, str(src), "-o", str(out_bin)],
                          extra_env={"GPUCC_TRACE": "1", "GPUCC_ENABLE_LEAN": "1"})
            assert r.returncode == 0, f"compile {opt} failed: {r.stderr}"
            combined = r.stdout + "\n" + r.stderr
            m = re.search(r"\[TRACE-LEAN\].*ok=(\d+)/(\d+)", combined)
            assert m is not None, f"Expected [TRACE-LEAN] for {opt} with GPUCC_ENABLE_LEAN=1 (25 funcs), got:\n{combined}"
            lean_ok = int(m.group(1))
            assert lean_ok >= 15, f"Expected lean_ok >= 15 at {opt}, got {lean_ok} ({m.group(0)})"
            outputs[opt] = run_bin(out_bin)

        # Verify default -O3 (without GPUCC_ENABLE_LEAN) skips serialized parse_lean (avoids Amdahl straggler overhead)
        out_def = tmp / "lean_O3_default"
        r = d.compile(["-O3", str(src), "-o", str(out_def)], extra_env={"GPUCC_TRACE": "1"})
        assert r.returncode == 0, f"compile -O3 default failed: {r.stderr}"
        assert "[TRACE-LEAN]" not in (r.stdout + "\n" + r.stderr)
        outputs["-O3-default"] = run_bin(out_def)

        # Verify GPUCC_NO_O3_FAST=1 restores baseline >=256 gate even with GPUCC_ENABLE_LEAN=1
        out_base = tmp / "lean_O3_base"
        r = d.compile(["-O3", str(src), "-o", str(out_base)],
                      extra_env={"GPUCC_TRACE": "1", "GPUCC_ENABLE_LEAN": "1", "GPUCC_NO_O3_FAST": "1"})
        assert r.returncode == 0, f"compile -O3 baseline failed: {r.stderr}"
        combined = r.stdout + "\n" + r.stderr
        assert "[TRACE-LEAN]" not in combined, (
            f"GPUCC_NO_O3_FAST=1 should restore >=256 gate!\n{combined}"
        )
        outputs["-O3-base"] = run_bin(out_base)

        ref = outputs["-O0"]
        for k, v in outputs.items():
            assert v == ref, f"Output mismatch at {k}: got {v!r}, expected {ref!r}"

    print(f"[PASS] test_parse_lean_o2_o3_os (all 6 modes matched: {ref})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpucc-bin", required=True)
    ap.add_argument("--gpucc-client-bin", required=True)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="o3e_reg_"))
    try:
        test_multi_manifest_and_persistent_gmf(args.gpucc_bin, args.gpucc_client_bin, tmp)
        test_parse_lean_o2_o3_os(args.gpucc_bin, args.gpucc_client_bin, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL O3E REGRESSION TESTS PASSED!")


if __name__ == "__main__":
    main()
