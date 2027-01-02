#!/usr/bin/env python3
"""
End-to-end daemon regression suite for Task B:
Pre-PP Compile Manifest, Per-PCH-Closure Signatures, and Incremental VFS Invalidation.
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


def parse_manifest_line(text: str) -> dict:
    for line in text.splitlines():
        if line.startswith("[gpucc manifest]") or line.startswith("[TRACE-MANIFEST]"):
            out = {}
            for tok in line.split()[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    out[k] = int(v) if re.fullmatch(r"-?\d+", v) else v
            return out
    return {}


def parse_pp_ms(text: str) -> float:
    m = re.search(r"PP=([\d.]+)ms", text)
    return float(m.group(1)) if m else -1.0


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
        ):
            self.env.pop(k, None)
        self.env["GPUCC_DAEMON_BIN"] = gpucc_bin
        self.env.update(env_extra)
        self.proc = None

    def __enter__(self):
        # Launch daemon directly so it inherits env_extra (including GPUCC_EXPERIMENTS)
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
                raise RuntimeError(f"Daemon exited prematurely with code {self.proc.returncode}")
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


def run_bin(path: str) -> str:
    r = subprocess.run([path], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise AssertionError(f"Binary {path} failed with rc={r.returncode}: {r.stderr}")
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


def run_suite(gpucc_bin: str, client_bin: str, work_base: Path, cache_base: Path) -> None:
    pid = os.getpid()
    base_env = {
        "GPUCC_CACHE_DIR": str(cache_base / "main"),
        "GPUCC_MINIGAS_CACHE_DIR": str(cache_base / "minigas"),
    }
    (cache_base / "main").mkdir(parents=True, exist_ok=True)
    (cache_base / "minigas").mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # Test 1: Stage 1 Shadow Validation (zero false hits across repeat/edits/flags)
    # =========================================================================
    print("[TEST 1] Stage 1 Shadow Validation (zero false hits)...")
    t1_src = work_base / "t1_src"
    t1_out = work_base / "t1_out"
    t1_out.mkdir(parents=True, exist_ok=True)
    write_text(t1_src / "inc" / "val.h", "#define VAL 100\n")
    write_text(t1_src / "a.c", '#include "val.h"\nint fa(void) { return VAL + 1; }\n')
    write_text(
        t1_src / "main.c",
        '#include <stdio.h>\nint fa(void);\nint main(void){ printf("%d\\n", fa()); return 0; }\n',
    )
    sock1 = f"/tmp/gpucc_mtest1_{pid}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock1, {**base_env, "GPUCC_EXPERIMENTS": "manifest", "GPUCC_MANIFEST_SHADOW": "1"}) as d:
        args = ["--profile", f"-I{t1_src / 'inc'}", str(t1_src / "a.c"), str(t1_src / "main.c"), "-o", str(t1_out / "app")]
        r1 = d.compile(args)
        assert r1.returncode == 0, r1.stderr
        assert run_bin(str(t1_out / "app")) == "101"

        # Exact repeat in shadow mode: predicts 2/2 hits, 0 false hits!
        r2 = d.compile(args)
        assert r2.returncode == 0, r2.stderr
        m2 = parse_manifest_line(r2.stdout)
        assert m2.get("mode") == "shadow", m2
        assert m2.get("shadow_checked") == 2, m2
        assert m2.get("shadow_false_hits") == 0, m2

        # Leaf edit in shadow mode: 0 false hits!
        write_text(t1_src / "a.c", '#include "val.h"\nint fa(void) { return VAL + 2; }\n')
        r3 = d.compile(args)
        assert r3.returncode == 0, r3.stderr
        m3 = parse_manifest_line(r3.stdout)
        assert m3.get("shadow_false_hits") == 0, m3
        assert run_bin(str(t1_out / "app")) == "102"

        # Header edit in shadow mode: 0 false hits!
        write_text(t1_src / "inc" / "val.h", "#define VAL 200\n")
        r4 = d.compile(args)
        assert r4.returncode == 0, r4.stderr
        m4 = parse_manifest_line(r4.stdout)
        assert m4.get("shadow_false_hits") == 0, m4
        assert run_bin(str(t1_out / "app")) == "202"

        # Flag change in shadow mode: 0 false hits!
        r5 = d.compile(["-DEXTRA_FLAG=1"] + args)
        assert r5.returncode == 0, r5.stderr
        m5 = parse_manifest_line(r5.stdout)
        assert m5.get("shadow_false_hits") == 0, m5

    # =========================================================================
    # Test 2: Exact Repeat (pp_visits == 0, PP == 0.00ms, cmp byte-identical to none)
    #         + Same-size edit + Header edit + Shadowed header + Atomic rename
    #         + Delete/recreate + Flag change + Reorder + Repair + Volatile builtin
    # =========================================================================
    print("[TEST 2] Active manifest exact repeat, edits, shadowing, flags, reorder, repair, volatile...")
    t2_src = work_base / "t2_src"
    t2_out = work_base / "t2_out"
    t2_out.mkdir(parents=True, exist_ok=True)
    (t2_src / "inc1").mkdir(parents=True, exist_ok=True)
    (t2_src / "inc2").mkdir(parents=True, exist_ok=True)
    write_text(t2_src / "inc2" / "hdr.h", "#define HDR_V 10\n")
    write_text(t2_src / "a.c", '#include "hdr.h"\nint fa(void) { return HDR_V + 1000; }\n')
    write_text(t2_src / "b.c", "int fb(void) { return 2000; }\n")
    write_text(
        t2_src / "main.c",
        '#include <stdio.h>\nint fa(void); int fb(void);\n'
        '#ifndef BONUS\n#define BONUS 0\n#endif\n'
        'int main(void){ printf("%d\\n", fa() + fb() + BONUS); return 0; }\n',
    )

    # First produce reference binary with GPUCC_EXPERIMENTS=none
    sock_ref = f"/tmp/gpucc_mtest_ref_{pid}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock_ref, {**base_env, "GPUCC_EXPERIMENTS": "none"}) as dref:
        ref_args = [
            f"-I{t2_src / 'inc1'}", f"-I{t2_src / 'inc2'}",
            str(t2_src / "a.c"), str(t2_src / "b.c"), str(t2_src / "main.c"),
            "-o", str(t2_out / "ref_bin"),
        ]
        rr = dref.compile(ref_args)
        assert rr.returncode == 0, rr.stderr
        assert run_bin(str(t2_out / "ref_bin")) == "3010"

    sock2 = f"/tmp/gpucc_mtest2_{pid}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock2, {**base_env, "GPUCC_EXPERIMENTS": "manifest"}) as d:
        base_args = [
            "--profile", f"-I{t2_src / 'inc1'}", f"-I{t2_src / 'inc2'}",
            str(t2_src / "a.c"), str(t2_src / "b.c"), str(t2_src / "main.c"),
            "-o", str(t2_out / "cand_bin"),
        ]
        # 2a. Warmup build
        r1 = d.compile(base_args)
        assert r1.returncode == 0, r1.stderr
        assert run_bin(str(t2_out / "cand_bin")) == "3010"

        # 2b. Exact repeat after removing output: MUST have pp_visits==0, PP==0.00ms, byte-identical!
        (t2_out / "cand_bin").unlink()
        r2 = d.compile(base_args)
        assert r2.returncode == 0, r2.stderr
        m2 = parse_manifest_line(r2.stdout)
        pp2 = parse_pp_ms(r2.stdout)
        assert m2.get("hit") == "exact", f"expected exact hit, got {m2}\n{r2.stdout}"
        assert m2.get("pp_visits") == 0 and m2.get("preprocessed") == 0 and m2.get("compiled") == 0, m2
        assert m2.get("reused") == 3, m2
        assert pp2 == 0.0, f"expected PP=0.00ms, got {pp2}"
        assert (t2_out / "cand_bin").read_bytes() == (t2_out / "ref_bin").read_bytes(), "exact hit binary differs from reference!"

        # 2c. Immediate same-size in-place constant edit in b.c (no sleep!)
        overwrite_in_place_same_size(t2_src / "b.c", "int fb(void) { return 2555; }\n")
        r3 = d.compile(base_args)
        assert r3.returncode == 0, r3.stderr
        m3 = parse_manifest_line(r3.stdout)
        assert m3.get("hit") == "partial", m3
        assert m3.get("dirty") == 1 and m3.get("preprocessed") == 1 and m3.get("pp_visits") == 1, m3
        assert m3.get("compiled") == 1 and m3.get("reused") == 2, m3
        assert run_bin(str(t2_out / "cand_bin")) == "3565"

        # 2d. Header edit in inc2/hdr.h (only a.c includes hdr.h -> dirty==1, reused==2!)
        write_text(t2_src / "inc2" / "hdr.h", "#define HDR_V 44\n")
        r4 = d.compile(base_args)
        assert r4.returncode == 0, r4.stderr
        m4 = parse_manifest_line(r4.stdout)
        assert m4.get("hit") == "partial", m4
        assert m4.get("dirty") == 1 and m4.get("pp_visits") == 1 and m4.get("reused") == 2, m4
        assert run_bin(str(t2_out / "cand_bin")) == "3599"

        # 2e. Newly appearing shadowed header in earlier -I (inc1/hdr.h shadows inc2/hdr.h!)
        write_text(t2_src / "inc1" / "hdr.h", "#define HDR_V 777\n")
        r5 = d.compile(base_args)
        assert r5.returncode == 0, r5.stderr
        m5 = parse_manifest_line(r5.stdout)
        assert m5.get("dirty") == 1 and m5.get("reused") == 2, m5
        assert run_bin(str(t2_out / "cand_bin")) == "4332"

        # 2f. Atomic rename replacement of b.c
        tmp_b = t2_src / "b.c.tmp"
        write_text(tmp_b, "int fb(void) { return 3000; }\n")
        os.replace(tmp_b, t2_src / "b.c")
        r6 = d.compile(base_args)
        assert r6.returncode == 0, r6.stderr
        m6 = parse_manifest_line(r6.stdout)
        assert m6.get("dirty") == 1 and m6.get("reused") == 2, m6
        assert run_bin(str(t2_out / "cand_bin")) == "4777"

        # 2g. Delete file -> fails cleanly; recreate -> succeeds with new value
        (t2_src / "b.c").unlink()
        r7 = d.compile(base_args)
        assert r7.returncode != 0, "expected failure when input deleted"
        write_text(t2_src / "b.c", "int fb(void) { return 4000; }\n")
        r8 = d.compile(base_args)
        assert r8.returncode == 0, r8.stderr
        assert run_bin(str(t2_out / "cand_bin")) == "5777"

        # 2h. Changed -D flag -> env_mismatch fallback & new value
        r9 = d.compile(["-DBONUS=100"] + base_args)
        assert r9.returncode == 0, r9.stderr
        m9 = parse_manifest_line(r9.stdout)
        assert m9.get("fallback") == "env_mismatch", m9
        assert run_bin(str(t2_out / "cand_bin")) == "5877"

        # 2i. Reordered inputs -> input_list_changed fallback, then exact hit on repeat!
        reord_args = [
            "--profile", "-DBONUS=100", f"-I{t2_src / 'inc1'}", f"-I{t2_src / 'inc2'}",
            str(t2_src / "b.c"), str(t2_src / "a.c"), str(t2_src / "main.c"),
            "-o", str(t2_out / "cand_bin"),
        ]
        r10 = d.compile(reord_args)
        assert r10.returncode == 0, r10.stderr
        m10 = parse_manifest_line(r10.stdout)
        assert m10.get("fallback") == "input_list_changed", m10
        assert run_bin(str(t2_out / "cand_bin")) == "5877"

        r11 = d.compile(reord_args)
        assert r11.returncode == 0, r11.stderr
        m11 = parse_manifest_line(r11.stdout)
        assert m11.get("hit") == "exact" and m11.get("pp_visits") == 0, m11

        # 2j. Invalid C -> Repair sequence
        write_text(t2_src / "b.c", "int fb(void) { return SYNTAX ERROR ??? ; }\n")
        r12 = d.compile(reord_args)
        assert r12.returncode != 0, "expected syntax error"
        write_text(t2_src / "b.c", "int fb(void) { return 4111; }\n")
        r13 = d.compile(reord_args)
        assert r13.returncode == 0, r13.stderr
        assert run_bin(str(t2_out / "cand_bin")) == "5988"

        # 2k. Volatile builtin (__TIME__) declines exact shortcut!
        vol_src = t2_src / "vol.c"
        write_text(vol_src, '#include <stdio.h>\nint main(void){ puts(__TIME__); return 0; }\n')
        vol_args = ["--profile", str(vol_src), "-o", str(t2_out / "vol_bin")]
        rv1 = d.compile(vol_args)
        assert rv1.returncode == 0, rv1.stderr
        rv2 = d.compile(vol_args)
        assert rv2.returncode == 0, rv2.stderr
        mv2 = parse_manifest_line(rv2.stdout)
        assert mv2.get("hit") != "exact" and mv2.get("fallback") == "volatile_builtin", mv2

    # =========================================================================
    # Test 3: -O3 2-TU Cross-TU Callee Edit (must rebuild caller + callee!)
    # =========================================================================
    print("[TEST 3] -O3 2-TU cross-TU callee edit soundness...")
    t3_src = work_base / "t3_src"
    t3_out = work_base / "t3_out"
    t3_out.mkdir(parents=True, exist_ok=True)
    write_text(t3_src / "callee.c", "int my_callee(int x) { return x * 3 + 10; }\n")
    write_text(
        t3_src / "caller.c",
        '#include <stdio.h>\nint my_callee(int x);\n'
        'int main(void){ printf("%d\\n", my_callee(7)); return 0; }\n',
    )
    sock3 = f"/tmp/gpucc_mtest3_{pid}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock3, {**base_env, "GPUCC_EXPERIMENTS": "manifest"}) as d:
        o3_args = ["--profile", "-O3", str(t3_src / "caller.c"), str(t3_src / "callee.c"), "-o", str(t3_out / "o3_bin")]
        ro1 = d.compile(o3_args)
        assert ro1.returncode == 0, ro1.stderr
        assert run_bin(str(t3_out / "o3_bin")) == "31"

        # Exact repeat at -O3 -> exact hit is safe!
        ro2 = d.compile(o3_args)
        assert ro2.returncode == 0, ro2.stderr
        mo2 = parse_manifest_line(ro2.stdout)
        assert mo2.get("hit") == "exact" and mo2.get("pp_visits") == 0, mo2
        assert run_bin(str(t3_out / "o3_bin")) == "31"

        # Edit ONLY callee.c -> MUST NOT reuse stale caller.c with old inlined callee!
        write_text(t3_src / "callee.c", "int my_callee(int x) { return x * 5 + 99; }\n")
        ro3 = d.compile(o3_args)
        assert ro3.returncode == 0, ro3.stderr
        mo3 = parse_manifest_line(ro3.stdout)
        assert mo3.get("fallback") == "cross_tu_opt", mo3
        assert mo3.get("compiled") == 2 and mo3.get("reused") == 0, mo3
        assert run_bin(str(t3_out / "o3_bin")) == "134", f"stale -O3 cross-TU inline! got {run_bin(str(t3_out / 'o3_bin'))}"

    # =========================================================================
    # Test 4: Two Independent Multi-PCH Groups (per-PCH-closure isolation!)
    # =========================================================================
    print("[TEST 4] Two independent Multi-PCH groups (per-PCH-closure signature isolation)...")
    t4_src = work_base / "t4_src"
    t4_out = work_base / "t4_out"
    t4_out.mkdir(parents=True, exist_ok=True)
    # Build two large guarded headers (>128KB each -> 10*130KB > 1 MiB min_pch_gain) so Multi-PCH creates 2 distinct PCH closures!
    pad_a = "\n".join(f"typedef int pad_a_type_{i}; /* padding for multi-pch group A closure threshold {i:04d} */" for i in range(1800))
    pad_b = "\n".join(f"typedef int pad_b_type_{i}; /* padding for multi-pch group B closure threshold {i:04d} */" for i in range(1800))
    write_text(
        t4_src / "inc" / "pch_a.h",
        f"#ifndef PCH_A_H\n#define PCH_A_H\n#define PCH_A_VAL 11\n{pad_a}\n#endif\n",
    )
    write_text(
        t4_src / "inc" / "pch_b.h",
        f"#ifndef PCH_B_H\n#define PCH_B_H\n#define PCH_B_VAL 22\n{pad_b}\n#endif\n",
    )
    t4_files = []
    # 10 TUs using pch_a.h + 10 TUs using pch_b.h + main.c (21 TUs >= 16 -> Multi-PCH enabled!)
    for i in range(10):
        fp = t4_src / f"ga_{i}.c"
        write_text(fp, f'#include "pch_a.h"\nint ga_{i}(void) {{ return PCH_A_VAL + {i}; }}\n')
        t4_files.append(str(fp))
    for i in range(10):
        fp = t4_src / f"gb_{i}.c"
        write_text(fp, f'#include "pch_b.h"\nint gb_{i}(void) {{ return PCH_B_VAL + {i}; }}\n')
        t4_files.append(str(fp))
    main4 = t4_src / "main.c"
    decls = "\n".join([f"int ga_{i}(void);" for i in range(10)] + [f"int gb_{i}(void);" for i in range(10)])
    sum_expr = " + ".join([f"ga_{i}()" for i in range(10)] + [f"gb_{i}()" for i in range(10)])
    write_text(main4, f'#include <stdio.h>\n{decls}\nint main(void){{ printf("%d\\n", {sum_expr}); return 0; }}\n')
    t4_files.append(str(main4))

    sock4 = f"/tmp/gpucc_mtest4_{pid}.sock"
    with PrivateDaemon(gpucc_bin, client_bin, sock4, {**base_env, "GPUCC_EXPERIMENTS": "manifest"}) as d:
        p4_args = ["--profile", f"-I{t4_src / 'inc'}"] + t4_files + ["-o", str(t4_out / "pch_bin")]
        rp1 = d.compile(p4_args)
        assert rp1.returncode == 0, rp1.stderr
        assert "PCH(" in rp1.stdout, f"expected Multi-PCH active, got:\n{rp1.stdout}"
        expected1 = sum(11 + i for i in range(10)) + sum(22 + i for i in range(10))
        assert run_bin(str(t4_out / "pch_bin")) == str(expected1)

        # Edit ONLY pch_a.h -> ONLY the 10 Group-A TUs should be dirty; all 10 Group-B TUs + main.c reused!
        write_text(
            t4_src / "inc" / "pch_a.h",
            f"#ifndef PCH_A_H\n#define PCH_A_H\n#define PCH_A_VAL 50\n{pad_a}\n#endif\n",
        )
        rp2 = d.compile(p4_args)
        assert rp2.returncode == 0, rp2.stderr
        mp2 = parse_manifest_line(rp2.stdout)
        assert mp2.get("hit") == "partial", mp2
        assert mp2.get("dirty") == 10 and mp2.get("preprocessed") == 10 and mp2.get("pp_visits") == 10, mp2
        assert mp2.get("reused") == 11, mp2
        expected2 = sum(50 + i for i in range(10)) + sum(22 + i for i in range(10))
        assert run_bin(str(t4_out / "pch_bin")) == str(expected2)

    # =========================================================================
    # Test 5: Forced Uncertain Watcher Coverage -> Conservative Rebuild
    # =========================================================================
    print("[TEST 5] Forced uncertain watcher coverage -> conservative rebuild...")
    sock5 = f"/tmp/gpucc_mtest5_{pid}.sock"
    with PrivateDaemon(
        gpucc_bin, client_bin, sock5,
        {**base_env, "GPUCC_EXPERIMENTS": "manifest", "GPUCC_MANIFEST_FORCE_UNCERTAIN": "1"},
    ) as d:
        u_args = ["--profile", str(t3_src / "caller.c"), str(t3_src / "callee.c"), "-o", str(t3_out / "unc_bin")]
        ru1 = d.compile(u_args)
        assert ru1.returncode == 0, ru1.stderr
        ru2 = d.compile(u_args)
        assert ru2.returncode == 0, ru2.stderr
        mu2 = parse_manifest_line(ru2.stdout)
        assert mu2.get("hit") == "none" and mu2.get("fallback") == "vfs_uncertain", mu2
        assert mu2.get("pp_visits") == 2, mu2

    print("[PASS] All Task B compile_manifest end-to-end daemon tests passed!")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpucc", required=True)
    ap.add_argument("--gpucc-client", required=True)
    args = ap.parse_args()

    work_base = Path(tempfile.mkdtemp(prefix="gpucc_mtest_", dir=str(Path(args.gpucc).parent)))
    cache_base = Path(tempfile.mkdtemp(prefix="mtest_cache_", dir="/dev/shm/gpucc-reports/B"))
    try:
        run_suite(args.gpucc, args.gpucc_client, work_base, cache_base)
    finally:
        shutil.rmtree(work_base, ignore_errors=True)
        shutil.rmtree(cache_base, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
