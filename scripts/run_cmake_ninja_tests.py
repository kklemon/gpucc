#!/usr/bin/env python3
"""
End-to-End CMake + Ninja + Unix Makefiles Integration Test Harness.

Validates CC=<compiler> toolchain drop-in compatibility across:
  - synthetic: multi-target CMake project (STATIC PIC, versioned SHARED with
    -fvisibility=hidden + ctor, MODULE plugin via dlopen, PIE + -rdynamic CLI)
    built with both Ninja and Unix Makefiles generators + CTest.
  - incremental: Ninja no-op rebuild, header-only edit selective rebuild
    (verifying unrelated .o is untouched), and -MP deleted-header resilience.
  - realworld: 5 unmodified upstream C repositories built out-of-source with
    cmake -G Ninja (xxHash, lz4, yyjson, zlib, mbedtls 3-tier shared DAG).
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
MULTI_PKG_DIR = REPO_ROOT / "tests" / "cmake_integration" / "multi_pkg"
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
if not BENCHMARKS_ROOT.is_dir():
    BENCHMARKS_ROOT = Path("/root/gpucc/benchmarks")

CRASH_MARKERS = (
    "[CUDA ERROR]",
    "[GPUCC_DAEMON_FATAL]",
    "AddressSanitizer",
    "UndefinedBehaviorSanitizer",
    "ThreadSanitizer",
    "LeakSanitizer",
    "Segmentation fault",
    "terminate called",
    "double free",
    "corrupted size vs.",
    "illegal memory access",
    "cudaErrorIllegalAddress",
    "cudaErrorAssert",
    "cudaErrorLaunchFailure",
    "INTERNAL COMPILER ERROR",
    "internal compiler error",
    "PLEASE submit a bug report",
)

CRASH_EXIT_CODES = {132, 134, 135, 136, 139}


@dataclass
class TestResult:
    name: str
    suite: str
    passed: bool
    status: str
    elapsed_s: float
    message: str = ""


def default_compiler_bin(compiler: str) -> str:
    if compiler == "gcc":
        return shutil.which("gcc") or "gcc"
    if compiler == "clang":
        return shutil.which("clang") or "clang"
    if compiler in ("gpucc", "gpucc-client"):
        local_bin = REPO_ROOT / "build" / compiler
        if local_bin.exists():
            return str(local_bin)
        fallback = Path("/root/gpucc/build") / compiler
        if fallback.exists():
            return str(fallback)
        return str(local_bin)
    raise ValueError(f"Unsupported compiler: {compiler}")


def run_cmd(
    cmd: List[str],
    cwd: str,
    timeout: float,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, bool, float]:
    """Run subprocess in its own process group; SIGKILL process group on timeout."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    timed_out = False
    try:
        out_b, err_b = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out_b, err_b = proc.communicate(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            out_b, err_b = b"", b""
    elapsed = time.perf_counter() - t0
    rc = -9 if timed_out else proc.returncode
    return (
        rc,
        (out_b or b"").decode("utf-8", errors="replace"),
        (err_b or b"").decode("utf-8", errors="replace"),
        timed_out,
        elapsed,
    )


def has_crash(rc: int, combined_out: str) -> Optional[str]:
    if rc < 0 or rc in CRASH_EXIT_CODES:
        return f"crash exit code {rc}"
    for marker in CRASH_MARKERS:
        if marker in combined_out:
            return f"crash marker '{marker}'"
    return None


def make_build_env(
    compiler: str,
    compiler_bin: str,
    daemon_sock: Optional[str],
    timeout_s: float,
) -> Dict[str, str]:
    env = os.environ.copy()
    env["CC"] = compiler_bin
    if compiler in ("gpucc", "gpucc-client"):
        env["GPUCC_STRICT_GPU_LD"] = "1"
    if compiler == "gpucc-client":
        if daemon_sock:
            env["GPUCC_DAEMON_SOCK"] = daemon_sock
        env["GPUCC_TIMEOUT_MS"] = str(max(5000, int(timeout_s * 1000)))
    return env


def check_step(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    timeout_s: float,
    stage: str,
) -> Tuple[Optional[Tuple[str, str]], str, str]:
    rc, out, err, to, _ = run_cmd(cmd, str(cwd), timeout_s, env=env)
    combined = out + "\n" + err
    if to:
        return (f"{stage}_TIMEOUT", f"{stage} timed out after {timeout_s}s: {' '.join(cmd)}"), out, err
    crash = has_crash(rc, combined)
    if crash:
        return ("CRASH", f"{stage} crashed ({crash}): {combined.strip()[-500:]}"), out, err
    if rc != 0:
        return (f"{stage}_FAIL", f"{stage} failed (rc={rc}): {combined.strip()[-600:]}"), out, err
    return None, out, err


def assert_elf_et_dyn(path: Path, timeout_s: float) -> Optional[str]:
    if not path.exists():
        return f"expected ELF artifact missing: {path}"
    rc, out, err, to, _ = run_cmd(["readelf", "-h", str(path)], str(path.parent), timeout_s)
    if to or rc != 0:
        return f"readelf -h {path.name} failed (rc={rc}): {(err or out)[-300:]}"
    if not re.search(r"Type:\s+DYN\b", out):
        return f"{path.name} is not ET_DYN:\n{out[:300]}"
    return None


def parse_dynsyms(path: Path, timeout_s: float) -> Tuple[bool, Dict[str, Dict[str, str]], str]:
    rc, out, err, to, _ = run_cmd(["readelf", "--dyn-syms", "-W", str(path)], str(path.parent), timeout_s)
    if to or rc != 0:
        return False, {}, f"readelf --dyn-syms failed (rc={rc}): {(err or out)[-300:]}"
    syms: Dict[str, Dict[str, str]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            base = parts[7].split("@", 1)[0]
            syms[base] = {"type": parts[3], "bind": parts[4], "vis": parts[5], "ndx": parts[6]}
    return True, syms, out


def readelf_dynamic(path: Path, timeout_s: float) -> Tuple[bool, str, str]:
    rc, out, err, to, _ = run_cmd(["readelf", "-d", "-W", str(path)], str(path.parent), timeout_s)
    if to or rc != 0:
        return False, "", f"readelf -d {path.name} failed (rc={rc}): {(err or out)[-300:]}"
    return True, out, ""


def stop_daemon(client_bin: str, sock: str) -> None:
    try:
        subprocess.run(
            [client_bin, "--daemon-stop", "--daemon-sock", sock],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------

def test_synthetic_cmake_ninja_multi_pkg(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "synthetic/cmake_ninja_multi_pkg", "synthetic"
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_ninja_mp_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(MULTI_PKG_DIR), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, ninja_out, _ = check_step(
            ["ninja", "-C", str(bdir), f"-j{jobs}", "-v"],
            tmp, env, timeout_s, "NINJA_BUILD",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(
            ["ctest", "--test-dir", str(bdir), "--output-on-failure"],
            tmp, env, timeout_s, "CTEST",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        # Verify ELF types (ET_DYN) for libmathx.so.2.1.0, libplug.so, app_cli
        libmathx = bdir / "libmathx.so.2.1.0"
        libplug = bdir / "libplug.so"
        app_cli = bdir / "app_cli"
        for artifact in (libmathx, libplug, app_cli):
            e = assert_elf_et_dyn(artifact, timeout_s)
            if e:
                return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        # Verify SONAME on libmathx.so.2.1.0
        ok_d, dyn_out, d_err = readelf_dynamic(libmathx, timeout_s)
        if not ok_d or "[libmathx.so.2]" not in dyn_out or "SONAME" not in dyn_out:
            return TestResult(name, suite, False, "SONAME_FAIL", time.perf_counter() - t0,
                              d_err or f"libmathx.so.2.1.0 missing SONAME libmathx.so.2:\n{dyn_out[-300:]}")

        # Verify libmathx.so hides internal symbols and exports MATHX_API symbols
        ok_s, syms, s_out = parse_dynsyms(libmathx, timeout_s)
        if not ok_s:
            return TestResult(name, suite, False, "DYNSYM_FAIL", time.perf_counter() - t0, s_out)
        if "mathx_internal_secret" in syms:
            return TestResult(name, suite, False, "VISIBILITY_FAIL", time.perf_counter() - t0,
                              "mathx_internal_secret leaked into libmathx.so .dynsym")
        for exp_sym in ("mathx_ctor_ready", "mathx_eval", "mathx_hypot_scaled"):
            if exp_sym not in syms or syms[exp_sym]["vis"] != "DEFAULT":
                return TestResult(name, suite, False, "VISIBILITY_FAIL", time.perf_counter() - t0,
                                  f"expected DEFAULT symbol {exp_sym!r} in libmathx.so .dynsym")

        # Verify depfiles were generated & ingested by Ninja (.ninja_deps / -t deps or .d files)
        d_files = list((bdir / "CMakeFiles").rglob("*.d"))
        ninja_deps_file = bdir / ".ninja_deps"
        if not d_files:
            if not ninja_deps_file.is_file():
                return TestResult(name, suite, False, "DEPFILE_FAIL", time.perf_counter() - t0,
                                  "neither CMakeFiles/**/*.d nor .ninja_deps exists")
            rc_d, deps_out, deps_err, _, _ = run_cmd(["ninja", "-C", str(bdir), "-t", "deps"], str(tmp), timeout_s)
            if rc_d != 0 or "core_magic.h" not in deps_out or "ephemeral.h" not in deps_out:
                return TestResult(name, suite, False, "DEPFILE_FAIL", time.perf_counter() - t0,
                                  f"ninja -t deps missing expected headers: {(deps_err or deps_out)[-400:]}")
        if "-MF" not in ninja_out:
            return TestResult(name, suite, False, "DEPFILE_FAIL", time.perf_counter() - t0,
                              "ninja -v output did not contain -MF depfile flags")

        # Verify exact app_cli runtime output
        err, app_out, _ = check_step([str(app_cli), str(libplug)], bdir, env, timeout_s, "RUN_APP")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        expected = "magic_eval=148 ctor=1 hypot=5.0 plug=41\n"
        if app_out != expected:
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"expected {expected!r}, got {app_out!r}")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_synthetic_cmake_make_multi_pkg(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "synthetic/cmake_unix_makefiles_multi_pkg", "synthetic"
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_make_mp_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(MULTI_PKG_DIR), "-B", str(bdir), "-G", "Unix Makefiles",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(
            ["make", "-C", str(bdir), f"-j{jobs}"],
            tmp, env, timeout_s, "MAKE_BUILD",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(
            ["ctest", "--test-dir", str(bdir), "--output-on-failure"],
            tmp, env, timeout_s, "CTEST",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        for artifact in (bdir / "libmathx.so.2.1.0", bdir / "libplug.so", bdir / "app_cli"):
            e = assert_elf_et_dyn(artifact, timeout_s)
            if e:
                return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        d_files = list((bdir / "CMakeFiles").rglob("*.d"))
        if not d_files:
            return TestResult(name, suite, False, "DEPFILE_FAIL", time.perf_counter() - t0,
                              "no .d depfiles found under CMakeFiles/ after Unix Makefiles build")

        err, app_out, _ = check_step([str(bdir / "app_cli"), str(bdir / "libplug.so")], bdir, env, timeout_s, "RUN_APP")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        expected = "magic_eval=148 ctor=1 hypot=5.0 plug=41\n"
        if app_out != expected:
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"expected {expected!r}, got {app_out!r}")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_incremental_ninja_depfile_and_mp(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "incremental/ninja_depfile_rebuild_and_mp", "incremental"
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_inc_"))
    sdir = tmp / "src"
    bdir = tmp / "b"
    try:
        shutil.copytree(MULTI_PKG_DIR, sdir)
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(sdir), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_INIT")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        # 1. Immediate second ninja must be a no-op
        err, noop_out, _ = check_step(["ninja", "-C", str(bdir)], tmp, env, timeout_s, "NINJA_NOOP")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if "no work to do" not in noop_out:
            return TestResult(name, suite, False, "NOOP_FAIL", time.perf_counter() - t0,
                              f"expected 'no work to do' on clean second build, got: {noop_out!r}")

        # Verify initial output
        err, out0, _ = check_step([str(bdir / "app_cli"), str(bdir / "libplug.so")], bdir, env, timeout_s, "RUN_INIT")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if "magic_eval=148 " not in out0:
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"expected magic_eval=148 initially, got {out0!r}")

        # Record unrelated.c.o mtime_ns
        unrel_objs = list(bdir.rglob("unrelated.c.o"))
        if not unrel_objs:
            return TestResult(name, suite, False, "OBJ_MISSING", time.perf_counter() - t0,
                              "unrelated.c.o not found in build directory")
        unrel_obj = unrel_objs[0]
        unrel_mtime_before = unrel_obj.stat().st_mtime_ns

        # 2. Modify #define-only header include/core_magic.h (+2s mtime)
        magic_h = sdir / "include" / "core_magic.h"
        new_magic = magic_h.read_text(encoding="utf-8").replace("CORE_MAGIC 100", "CORE_MAGIC 250")
        magic_h.write_text(new_magic, encoding="utf-8")
        future_t = time.time() + 2.0
        os.utime(magic_h, (future_t, future_t))

        err, inc_out, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_INC1")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if "no work to do" in inc_out:
            return TestResult(name, suite, False, "DEP_MISSED", time.perf_counter() - t0,
                              "ninja failed to rebuild after editing include/core_magic.h (broken depfile!)")

        unrel_mtime_after = unrel_obj.stat().st_mtime_ns
        if unrel_mtime_after != unrel_mtime_before:
            return TestResult(name, suite, False, "OVER_REBUILD", time.perf_counter() - t0,
                              f"unrelated.c.o was unexpectedly rebuilt ({unrel_mtime_before} -> {unrel_mtime_after})")

        err, out1, _ = check_step([str(bdir / "app_cli"), str(bdir / "libplug.so")], bdir, env, timeout_s, "RUN_INC1")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if out1 != "magic_eval=298 ctor=1 hypot=5.0 plug=41\n":
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"after editing CORE_MAGIC=250 expected magic_eval=298, got {out1!r}")

        # 3. Deleted-header (-MP) resilience: remove #include "ephemeral.h" and unlink ephemeral.h
        wrapper_h = sdir / "include" / "nested" / "ephemeral_wrapper.h"
        ephem_h = sdir / "include" / "nested" / "ephemeral.h"
        wrapper_txt = wrapper_h.read_text(encoding="utf-8").replace('#include "ephemeral.h"\n', "")
        wrapper_h.write_text(wrapper_txt, encoding="utf-8")
        future_t2 = time.time() + 4.0
        os.utime(wrapper_h, (future_t2, future_t2))
        ephem_h.unlink()

        err, mp_out, mp_err = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_MP")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if "missing and no known rule to make it" in (mp_out + mp_err):
            return TestResult(name, suite, False, "MP_FAIL", time.perf_counter() - t0,
                              f"deleted header caused missing-rule error: {(mp_out + mp_err)[-400:]}")

        err, out2, _ = check_step([str(bdir / "app_cli"), str(bdir / "libplug.so")], bdir, env, timeout_s, "RUN_MP")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if out2 != "magic_eval=291 ctor=1 hypot=5.0 plug=41\n":
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"after removing ephemeral.h expected magic_eval=291, got {out2!r}")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_realworld_xxhash(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "realworld/xxhash_cmake_ninja", "realworld"
    t0 = time.perf_counter()
    src = BENCHMARKS_ROOT / "xxHash-0.8.2" / "cmake_unofficial"
    if not src.is_dir():
        return TestResult(name, suite, False, "SRC_MISSING", time.perf_counter() - t0, str(src))
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_xxhash_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(src), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}", "-DBUILD_SHARED_LIBS=ON"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_BUILD")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        so_files = list(bdir.glob("libxxhash.so*"))
        xxhsum = bdir / "xxhsum"
        if not so_files or not xxhsum.is_file():
            return TestResult(name, suite, False, "ARTIFACT_MISSING", time.perf_counter() - t0,
                              f"expected libxxhash.so and xxhsum in {bdir}")
        e = assert_elf_et_dyn(so_files[0].resolve(), timeout_s)
        if e:
            return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        # Verify known XXH64 digest for empty file (ef46db3751d8e999) and "abc" (44bc2cf5ad770999)
        empty_f = tmp / "empty.bin"
        abc_f = tmp / "abc.bin"
        empty_f.write_bytes(b"")
        abc_f.write_bytes(b"abc")

        err, out_e, _ = check_step([str(xxhsum), "-H1", str(empty_f)], bdir, env, timeout_s, "RUN_XXH_EMPTY")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if not out_e.strip().startswith("ef46db3751d8e999"):
            return TestResult(name, suite, False, "DIGEST_MISMATCH", time.perf_counter() - t0,
                              f"expected XXH64('')=ef46db3751d8e999, got {out_e!r}")

        err, out_a, _ = check_step([str(xxhsum), "-H1", str(abc_f)], bdir, env, timeout_s, "RUN_XXH_ABC")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if not out_a.strip().startswith("44bc2cf5ad770999"):
            return TestResult(name, suite, False, "DIGEST_MISMATCH", time.perf_counter() - t0,
                              f"expected XXH64('abc')=44bc2cf5ad770999, got {out_a!r}")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_realworld_lz4(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "realworld/lz4_cmake_ninja", "realworld"
    t0 = time.perf_counter()
    src = BENCHMARKS_ROOT / "lz4-1.10.0" / "build" / "cmake"
    if not src.is_dir():
        return TestResult(name, suite, False, "SRC_MISSING", time.perf_counter() - t0, str(src))
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_lz4_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(src), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}",
             "-DBUILD_SHARED_LIBS=ON", "-DBUILD_STATIC_LIBS=ON"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_BUILD")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        so_files = list(bdir.glob("liblz4.so*"))
        ar_file = bdir / "liblz4.a"
        lz4_cli = bdir / "lz4"
        if not so_files or not ar_file.is_file() or not lz4_cli.is_file():
            return TestResult(name, suite, False, "ARTIFACT_MISSING", time.perf_counter() - t0,
                              f"missing liblz4.so/liblz4.a/lz4 in {bdir}")
        e = assert_elf_et_dyn(so_files[0].resolve(), timeout_s)
        if e:
            return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        # Round-trip compress/decompress 64 KB deterministic payload
        payload = bytes(((i * 37 + (i // 16) * 13) & 0xFF) for i in range(65536))
        in_f = tmp / "payload.bin"
        comp_f = tmp / "payload.lz4"
        out_f = tmp / "restored.bin"
        in_f.write_bytes(payload)

        err, _, _ = check_step([str(lz4_cli), "-f", str(in_f), str(comp_f)], bdir, env, timeout_s, "LZ4_COMPRESS")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        err, _, _ = check_step([str(lz4_cli), "-d", "-f", str(comp_f), str(out_f)], bdir, env, timeout_s, "LZ4_DECOMPRESS")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if out_f.read_bytes() != payload:
            return TestResult(name, suite, False, "ROUNDTRIP_FAIL", time.perf_counter() - t0,
                              "lz4 decompressed output differs from 64 KB input payload")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_realworld_yyjson(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "realworld/yyjson_cmake_ninja", "realworld"
    t0 = time.perf_counter()
    src = BENCHMARKS_ROOT / "yyjson-0.10.0"
    if not src.is_dir():
        return TestResult(name, suite, False, "SRC_MISSING", time.perf_counter() - t0, str(src))
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_yyjson_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(src), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}", "-DBUILD_SHARED_LIBS=ON"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_BUILD")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        so_files = list(bdir.glob("libyyjson.so*"))
        if not so_files:
            return TestResult(name, suite, False, "ARTIFACT_MISSING", time.perf_counter() - t0,
                              f"libyyjson.so not found in {bdir}")
        e = assert_elf_et_dyn(so_files[0].resolve(), timeout_s)
        if e:
            return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        driver_c = tmp / "drv.c"
        driver_c.write_text(
            '#include "yyjson.h"\n'
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "int main(void) {\n"
            '    const char *in = "{\\"gpucc\\":42,\\"ok\\":true}";\n'
            "    yyjson_doc *doc = yyjson_read(in, strlen(in), 0);\n"
            "    if (!doc) return 2;\n"
            "    yyjson_val *root = yyjson_doc_get_root(doc);\n"
            '    int v = yyjson_get_int(yyjson_obj_get(root, "gpucc"));\n'
            '    bool ok = yyjson_get_bool(yyjson_obj_get(root, "ok"));\n'
            "    char *out = yyjson_write(doc, 0, NULL);\n"
            "    if (!out) { yyjson_doc_free(doc); return 3; }\n"
            '    printf("%s\\n", out);\n'
            "    int pass = (v == 42 && ok && strcmp(out, in) == 0);\n"
            "    free(out);\n"
            "    yyjson_doc_free(doc);\n"
            "    return pass ? 0 : 1;\n"
            "}\n",
            encoding="utf-8",
        )
        driver_bin = tmp / "drv"
        err, _, _ = check_step(
            [ctx["compiler_bin"], str(driver_c), f"-I{src / 'src'}", f"-L{bdir}",
             "-lyyjson", f"-Wl,-rpath,{bdir}", "-o", str(driver_bin)],
            tmp, env, timeout_s, "DRIVER_LINK",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, drv_out, _ = check_step([str(driver_bin)], tmp, env, timeout_s, "DRIVER_RUN")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        if drv_out.strip() != '{"gpucc":42,"ok":true}':
            return TestResult(name, suite, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"unexpected yyjson output: {drv_out!r}")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_realworld_zlib(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "realworld/zlib_cmake_ninja", "realworld"
    t0 = time.perf_counter()
    orig_src = BENCHMARKS_ROOT / "zlib-1.3.1"
    if not orig_src.is_dir():
        return TestResult(name, suite, False, "SRC_MISSING", time.perf_counter() - t0, str(orig_src))
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_zlib_"))
    # Copy zlib into temp dir because zlib's CMakeLists.txt renames zconf.h in source dir!
    # This keeps /root/gpucc/benchmarks/zlib-1.3.1 strictly read-only.
    src_copy = tmp / "src_zlib"
    bdir = tmp / "b"
    try:
        shutil.copytree(orig_src, src_copy, ignore=shutil.ignore_patterns("*.o", "*.a", "*.so*"))
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(src_copy), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step(["ninja", "-C", str(bdir), f"-j{jobs}"], tmp, env, timeout_s, "NINJA_BUILD")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        libz_so = bdir / "libz.so.1.3.1"
        libz_a = bdir / "libz.a"
        example_bin = bdir / "example"
        minigzip_bin = bdir / "minigzip"
        for req in (libz_so, libz_a, example_bin, minigzip_bin):
            if not req.is_file():
                return TestResult(name, suite, False, "ARTIFACT_MISSING", time.perf_counter() - t0,
                                  f"expected artifact missing: {req}")
        e = assert_elf_et_dyn(libz_so, timeout_s)
        if e:
            return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        err, _, _ = check_step(["ctest", "--test-dir", str(bdir), "--output-on-failure"], tmp, env, timeout_s, "CTEST")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        err, _, _ = check_step([str(example_bin)], bdir, env, timeout_s, "RUN_EXAMPLE")
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


def test_realworld_mbedtls(ctx: Dict[str, Any]) -> TestResult:
    name, suite = "realworld/mbedtls_cmake_ninja", "realworld"
    t0 = time.perf_counter()
    src = BENCHMARKS_ROOT / "mbedtls-2.28.9"
    if not src.is_dir():
        return TestResult(name, suite, False, "SRC_MISSING", time.perf_counter() - t0, str(src))
    tmp = Path(tempfile.mkdtemp(prefix="gpucc_cm_mbedtls_"))
    bdir = tmp / "b"
    try:
        env = ctx["env"]
        timeout_s = ctx["timeout_s"]
        jobs = ctx["sub_jobs"]

        err, _, _ = check_step(
            ["cmake", "-S", str(src), "-B", str(bdir), "-G", "Ninja",
             f"-DCMAKE_C_COMPILER={ctx['compiler_bin']}",
             "-DUSE_SHARED_MBEDTLS_LIBRARY=ON",
             "-DUSE_STATIC_MBEDTLS_LIBRARY=OFF",
             "-DENABLE_TESTING=OFF",
             "-DENABLE_PROGRAMS=ON",
             "-DMBEDTLS_FATAL_WARNINGS=OFF"],
            tmp, env, timeout_s, "CMAKE_CFG",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        # Build the full 3-tier shared library DAG (mbedcrypto -> mbedx509 -> mbedtls) + hash/crypto CLI tools
        err, _, _ = check_step(
            ["ninja", "-C", str(bdir), f"-j{jobs}", "mbedtls", "generic_sum", "crypt_and_hash"],
            tmp, env, timeout_s, "NINJA_BUILD",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])

        libdir = bdir / "library"
        libcrypto = libdir / "libmbedcrypto.so"
        libx509 = libdir / "libmbedx509.so"
        libtls = libdir / "libmbedtls.so"
        generic_sum = bdir / "programs" / "hash" / "generic_sum"

        for lib in (libcrypto, libx509, libtls):
            e = assert_elf_et_dyn(lib.resolve(), timeout_s)
            if e:
                return TestResult(name, suite, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, e)

        # Verify 3-tier DT_NEEDED DAG
        ok_x, x_dyn, x_err = readelf_dynamic(libx509.resolve(), timeout_s)
        if not ok_x or "libmbedcrypto.so" not in x_dyn:
            return TestResult(name, suite, False, "DAG_FAIL", time.perf_counter() - t0,
                              x_err or "libmbedx509.so missing DT_NEEDED libmbedcrypto.so")
        ok_t, t_dyn, t_err = readelf_dynamic(libtls.resolve(), timeout_s)
        if not ok_t or "libmbedx509.so" not in t_dyn or "libmbedcrypto.so" not in t_dyn:
            return TestResult(name, suite, False, "DAG_FAIL", time.perf_counter() - t0,
                              t_err or "libmbedtls.so missing DT_NEEDED libmbedx509.so / libmbedcrypto.so")

        # Verify SHA-256 digest via generic_sum against Python hashlib.sha256
        payload = bytes(((i * 73 + 19) & 0xFF) for i in range(16384))
        expected_hex = hashlib.sha256(payload).hexdigest()
        sample_f = tmp / "sample.bin"
        sample_f.write_bytes(payload)

        err, sum_out, _ = check_step(
            [str(generic_sum), "SHA256", str(sample_f)],
            bdir, env, timeout_s, "RUN_GENERIC_SUM",
        )
        if err:
            return TestResult(name, suite, False, err[0], time.perf_counter() - t0, err[1])
        got_hex = sum_out.strip().split()[0].lower() if sum_out.strip() else ""
        if got_hex != expected_hex:
            return TestResult(name, suite, False, "DIGEST_MISMATCH", time.perf_counter() - t0,
                              f"expected SHA256 {expected_hex}, got {got_hex!r} (raw={sum_out!r})")

        return TestResult(name, suite, True, "PASS", time.perf_counter() - t0)
    finally:
        if not ctx["keep_tmp"]:
            shutil.rmtree(tmp, ignore_errors=True)


ALL_TESTS: List[Tuple[str, str, Callable[[Dict[str, Any]], TestResult]]] = [
    ("synthetic/cmake_ninja_multi_pkg", "synthetic", test_synthetic_cmake_ninja_multi_pkg),
    ("synthetic/cmake_unix_makefiles_multi_pkg", "synthetic", test_synthetic_cmake_make_multi_pkg),
    ("incremental/ninja_depfile_rebuild_and_mp", "incremental", test_incremental_ninja_depfile_and_mp),
    ("realworld/xxhash_cmake_ninja", "realworld", test_realworld_xxhash),
    ("realworld/lz4_cmake_ninja", "realworld", test_realworld_lz4),
    ("realworld/yyjson_cmake_ninja", "realworld", test_realworld_yyjson),
    ("realworld/zlib_cmake_ninja", "realworld", test_realworld_zlib),
    ("realworld/mbedtls_cmake_ninja", "realworld", test_realworld_mbedtls),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="CMake + Ninja + Make End-to-End Integration Test Suite")
    ap.add_argument("--compiler", choices=["gcc", "clang", "gpucc", "gpucc-client"], default="gcc")
    ap.add_argument("--compiler-bin", default=None, help="Explicit compiler binary path")
    ap.add_argument("--suite", default="all", help="Suite(s) to run: all, or comma-separated synthetic,incremental,realworld")
    ap.add_argument("--target", action="append", default=[], help="Filter by target name substring (repeatable)")
    ap.add_argument("--jobs", type=int, default=min(16, os.cpu_count() or 4), help="Total parallel build jobs")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-step timeout in seconds")
    ap.add_argument("--daemon-sock", default=None, help="Private gpucc daemon socket path")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--json-out", default=None, help="Write JSON results report to path")
    args = ap.parse_args()

    valid_suites = {"all", "synthetic", "incremental", "realworld"}
    suite_tokens = {s.strip() for s in args.suite.split(",") if s.strip()}
    if not suite_tokens or not suite_tokens.issubset(valid_suites):
        print(f"ERROR: invalid --suite '{args.suite}' (choose from all, synthetic, incremental, realworld)", file=sys.stderr)
        return 2

    compiler_bin = args.compiler_bin or default_compiler_bin(args.compiler)
    if args.compiler_bin and (os.sep in compiler_bin or os.path.exists(compiler_bin)):
        compiler_bin = str(Path(compiler_bin).resolve())
    if args.compiler in ("gpucc", "gpucc-client") and not os.path.exists(compiler_bin):
        print(f"ERROR: compiler binary not found: {compiler_bin}", file=sys.stderr)
        return 2

    selected = []
    for tname, tsuite, tfn in ALL_TESTS:
        if "all" not in suite_tokens and tsuite not in suite_tokens:
            continue
        if args.target and not any(tok in tname for tok in args.target):
            continue
        selected.append((tname, tsuite, tfn))

    if not selected:
        print("ERROR: no CMake/Ninja tests matched --suite/--target filters", file=sys.stderr)
        return 2

    owned_sock: Optional[str] = None
    daemon_sock = args.daemon_sock
    if args.compiler == "gpucc-client" and not daemon_sock:
        daemon_sock = f"/tmp/gpucc_cmaketest_{os.getpid()}.sock"
        owned_sock = daemon_sock

    build_env = make_build_env(args.compiler, compiler_bin, daemon_sock, args.timeout)

    max_workers = max(1, min(4, len(selected), args.jobs))
    sub_jobs = max(1, args.jobs // max_workers) if max_workers > 1 else max(1, args.jobs)

    ctx: Dict[str, Any] = {
        "compiler": args.compiler,
        "compiler_bin": compiler_bin,
        "env": build_env,
        "timeout_s": args.timeout,
        "sub_jobs": sub_jobs,
        "keep_tmp": args.keep_tmp,
    }

    t_start = time.perf_counter()
    results: List[TestResult] = []
    try:
        # Warm up private daemon once before parallel fan-out
        if args.compiler == "gpucc-client" and daemon_sock:
            with tempfile.TemporaryDirectory(prefix="gpucc_cm_warm_") as wd:
                wc = Path(wd) / "warm.c"
                wo = Path(wd) / "warm.o"
                wc.write_text("int _warm(void){return 0;}\n", encoding="utf-8")
                run_cmd([compiler_bin, "-c", str(wc), "-o", str(wo)], wd, args.timeout, env=build_env)

        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(tfn, ctx) for _, _, tfn in selected]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())
    finally:
        if owned_sock:
            stop_daemon(compiler_bin, owned_sock)

    order_map = {tname: idx for idx, (tname, _, _) in enumerate(ALL_TESTS)}
    results.sort(key=lambda r: order_map.get(r.name, 999))
    total_s = time.perf_counter() - t_start

    by_suite: Dict[str, List[TestResult]] = defaultdict(list)
    for r in results:
        by_suite[r.suite].append(r)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    print(
        f"=== CMake + Ninja + Make Integration Suite ({args.compiler}: {compiler_bin}) "
        f"suite={args.suite} jobs={args.jobs} ==="
    )
    for s in ("synthetic", "incremental", "realworld"):
        items = by_suite.get(s)
        if not items:
            continue
        sp = sum(1 for x in items if x.passed)
        print(f"\n[{s}] {sp}/{len(items)} passed")
        for r in items:
            if not r.passed or args.verbose:
                tag = "PASS" if r.passed else r.status
                detail = f" -- {r.message}" if r.message else ""
                print(f"  {tag:16s} {r.name} ({r.elapsed_s:.2f}s){detail}")

    print(f"\nSUMMARY: {passed}/{len(results)} passed, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "compiler": args.compiler,
            "compiler_bin": compiler_bin,
            "suite": args.suite,
            "jobs": args.jobs,
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "elapsed_s": round(total_s, 3),
            "suites": {
                s: {
                    "passed": sum(1 for x in items if x.passed),
                    "total": len(items),
                }
                for s, items in sorted(by_suite.items())
            },
            "tests": [
                {
                    "name": r.name,
                    "suite": r.suite,
                    "passed": r.passed,
                    "status": r.status,
                    "elapsed_s": round(r.elapsed_s, 4),
                    "message": r.message,
                }
                for r in results
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
