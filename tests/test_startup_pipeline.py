#!/usr/bin/env python3
"""
Focused regression tests for Task I:
  - GPUCC_EXPERIMENTS=startup (cold startup, empty/valid/corrupt persistent snapshots,
    deferred daemon allocations, first+second+edit+disk-output requests)
  - GPUCC_EXPERIMENTS=pipeline (host-sync elimination, mempool threshold, multi-wave / tail-wave)
  - Same-daemon experiment toggling: none -> startup -> pipeline -> startup,pipeline -> none
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

GPUCC_BIN = os.environ.get("GPUCC_BIN", "/var/tmp/gpucc-wt/I/build/gpucc")
CLIENT_BIN = os.environ.get("GPUCC_CLIENT_BIN", "/var/tmp/gpucc-wt/I/build/gpucc-client")


def run_cmd(cmd, cwd, env, label):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=60)
    if p.returncode != 0:
        raise AssertionError(
            f"[{label}] failed (rc={p.returncode})\ncmd={cmd}\nstdout={p.stdout}\nstderr={p.stderr}"
        )
    return p


def make_multi_tu_project(root: Path, n_tus: int = 24):
    inc = root / "inc"
    inc.mkdir(parents=True, exist_ok=True)
    # Create a common header closure large enough to trigger Multi-PCH (>= 16 TUs)
    hdr_lines = [
        "#ifndef COMMON_H",
        "#define COMMON_H",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdlib.h>",
        "#include <string.h>",
        "#include <stdio.h>",
    ]
    for i in range(128):
        hdr_lines.append(f"static inline int helper_{i}(int x) {{ return x + {i}; }}")
    hdr_lines.append("struct Shared { int a; int b; };")
    hdr_lines.append("#endif")
    (inc / "common.h").write_text("\n".join(hdr_lines) + "\n")

    srcs = []
    for i in range(n_tus):
        p = root / f"tu_{i:02d}.c"
        if i == 0:
            decls = "\n".join([f"extern int fn_{j}(int);" for j in range(1, n_tus)])
            calls = " + ".join([f"fn_{j}({j})" for j in range(1, n_tus)])
            code = f"""#include "common.h"
#include <stdio.h>
{decls}
int main(void) {{
    int s = helper_1(10) + {calls};
    printf("SUM=%d\\n", s);
    return 0;
}}
"""
        else:
            code = f"""#include "common.h"
int fn_{i}(int x) {{
    struct Shared sh = {{ x, helper_{i % 64}(x) }};
    return sh.a + sh.b;
}}
"""
        p.write_text(code)
        srcs.append(str(p))
    return srcs, str(inc)


def check_run_binary(exe: Path, expected_substr: str, label: str):
    r = subprocess.run([str(exe)], capture_output=True, text=True, timeout=15)
    if r.returncode != 0 or expected_substr not in r.stdout:
        raise AssertionError(f"[{label}] binary output mismatch: rc={r.returncode} out={r.stdout!r} err={r.stderr!r}")


def main():
    base = Path(tempfile.mkdtemp(prefix="gpucc_I_reg_", dir="/dev/shm/gpucc-reports/I"))
    # Put executables in /var/tmp since /dev/shm is mounted noexec!
    exe_dir = Path(tempfile.mkdtemp(prefix="gpucc_I_exe_", dir="/var/tmp"))
    sock = f"/tmp/gpucc_I_reg_{os.getpid()}.sock"
    try:
        proj = base / "proj"
        proj.mkdir()
        srcs, inc = make_multi_tu_project(proj, n_tus=24)

        cache_dir = base / "cache"
        minigas_dir = base / "minigas"
        cache_dir.mkdir()
        minigas_dir.mkdir()

        def mk_env(exp_val: str):
            e = os.environ.copy()
            e["GPUCC_CACHE_DIR"] = str(cache_dir)
            e["GPUCC_MINIGAS_CACHE_DIR"] = str(minigas_dir)
            e["GPUCC_NO_TU_CACHE"] = "1"
            e["GPUCC_DAEMON_BIN"] = GPUCC_BIN
            if exp_val is None:
                e.pop("GPUCC_EXPERIMENTS", None)
            else:
                e["GPUCC_EXPERIMENTS"] = exp_val
            return e

        # Reference build with GPUCC_EXPERIMENTS=none
        ref_exe = exe_dir / "app_ref"
        run_cmd([GPUCC_BIN, "--gpu-ld", f"-I{inc}", "-o", str(ref_exe)] + srcs, proj, mk_env("none"), "ref_none")
        ref_out = subprocess.check_output([str(ref_exe)], text=True).strip()
        assert ref_out.startswith("SUM="), f"Unexpected ref output: {ref_out}"
        print(f"[PASS] 1. Reference standalone (none): {ref_out}")

        # Test 2: Empty cache dir with GPUCC_EXPERIMENTS=startup
        shutil.rmtree(cache_dir)
        cache_dir.mkdir()
        st_exe = exe_dir / "app_startup_empty"
        run_cmd([GPUCC_BIN, "--gpu-ld", f"-I{inc}", "-o", str(st_exe)] + srcs, proj, mk_env("startup"), "startup_empty")
        check_run_binary(st_exe, ref_out, "startup_empty")
        persisted = list(cache_dir.glob("*"))
        assert any(p.suffix == ".gpch" for p in persisted), f"Expected .gpch in {persisted}"
        print(f"[PASS] 2. Empty persistent cache (startup): persisted {len(persisted)} files")

        # Test 3: Valid persistent snapshot hit with startup & startup,pipeline
        for mode in ("startup", "pipeline", "startup,pipeline"):
            out_exe = exe_dir / f"app_{mode.replace(',', '_')}"
            run_cmd([GPUCC_BIN, "--gpu-ld", f"-I{inc}", "-o", str(out_exe)] + srcs, proj, mk_env(mode), f"warm_{mode}")
            check_run_binary(out_exe, ref_out, f"warm_{mode}")
        print("[PASS] 3. Valid persistent snapshot (startup / pipeline / startup,pipeline)")

        # Test 4: Corrupt & truncated persistent snapshots (.gpch, .gpp0, .gphc, .gvfs) -> MUST cleanly fall back!
        for p in cache_dir.glob("*.gpch"):
            # Truncate .gpch mid-file to trigger async DMA failure / header mismatch fallback
            data = p.read_bytes()
            p.write_bytes(data[: max(64, len(data) // 3)])
        for p in cache_dir.glob("*.gpp0"):
            p.write_bytes(b"CORRUPT_PP0_HEADER")
        for p in cache_dir.glob("*.gphc"):
            p.write_bytes(b"CORRUPT_PPHC")
        for p in cache_dir.glob("*.gvfs"):
            p.write_bytes(b"BAD_VFS")
        corrupt_exe = exe_dir / "app_corrupt_fb"
        run_cmd([GPUCC_BIN, "--gpu-ld", f"-I{inc}", "-o", str(corrupt_exe)] + srcs, proj, mk_env("startup"), "corrupt_fb")
        check_run_binary(corrupt_exe, ref_out, "corrupt_fb")
        print("[PASS] 4. Corrupt/truncated persistent snapshots cleanly fell back & rebuilt")

        # Test 5: Auto-spawned daemon with startup -> req1 (link), req2 (unchanged),
        # req3 (edited file -> output changes!), req4 (disk -c output -> tests lazy h_pinned!),
        # req5..8 (toggle none -> startup -> pipeline -> startup,pipeline -> none on same daemon)
        d_exe1 = exe_dir / "app_d1"
        run_cmd([CLIENT_BIN, "--daemon-sock", sock, "--gpu-ld", f"-I{inc}", "-o", str(d_exe1)] + srcs,
                proj, mk_env("startup"), "daemon_req1_startup")
        check_run_binary(d_exe1, ref_out, "daemon_req1_startup")

        d_exe2 = exe_dir / "app_d2"
        run_cmd([CLIENT_BIN, "--daemon-sock", sock, "--gpu-ld", f"-I{inc}", "-o", str(d_exe2)] + srcs,
                proj, mk_env("startup"), "daemon_req2_startup")
        check_run_binary(d_exe2, ref_out, "daemon_req2_startup")

        # Edit tu_01.c -> must recompile and produce +1000 in SUM!
        tu1 = proj / "tu_01.c"
        orig_tu1 = tu1.read_text()
        tu1.write_text(orig_tu1.replace("return sh.a + sh.b;", "return sh.a + sh.b + 1000;"))
        d_exe3 = exe_dir / "app_d3_edit"
        run_cmd([CLIENT_BIN, "--daemon-sock", sock, "--gpu-ld", f"-I{inc}", "-o", str(d_exe3)] + srcs,
                proj, mk_env("startup,pipeline"), "daemon_req3_edit")
        orig_sum = int(ref_out.split("=")[1])
        check_run_binary(d_exe3, f"SUM={orig_sum + 1000}", "daemon_req3_edit")
        tu1.write_text(orig_tu1)

        # Disk-output compile (-c --outdir) on daemon started with startup (tests lazy DaemonState::ensure_h_pinned!)
        obj_dir = base / "objs"
        obj_dir.mkdir()
        run_cmd([CLIENT_BIN, "--daemon-sock", sock, "-c", "--outdir", str(obj_dir), f"-I{inc}"] + srcs,
                proj, mk_env("startup"), "daemon_req4_disk_objs")
        emitted_objs = list(obj_dir.glob("*.o"))
        assert len(emitted_objs) == len(srcs), f"Expected {len(srcs)} .o files, got {len(emitted_objs)}"

        # Toggle experiments on same daemon: none -> startup -> pipeline -> startup,pipeline -> none
        for idx, mode in enumerate(["none", "startup", "pipeline", "startup,pipeline", "none"]):
            d_ex = exe_dir / f"app_tog_{idx}"
            run_cmd([CLIENT_BIN, "--daemon-sock", sock, "--batch-size", "20", "--gpu-ld", f"-I{inc}", "-o", str(d_ex)] + srcs,
                    proj, mk_env(mode), f"toggle_{mode}")
            check_run_binary(d_ex, ref_out, f"toggle_{mode}")
        print("[PASS] 5. Cold daemon spawn, edit, lazy disk-output h_pinned, and same-daemon toggling all passed!")

    finally:
        subprocess.run([CLIENT_BIN, "--daemon-stop", "--daemon-sock", sock], capture_output=True)
        shutil.rmtree(base, ignore_errors=True)
        shutil.rmtree(exe_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
