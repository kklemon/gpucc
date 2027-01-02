#!/usr/bin/env python3
"""
GPU Linker Conformance, Relocation, Linker-Script & Diagnostic Test Runner.

Runs all self-contained multi-file linker tests under tests/linker/ against
gcc, clang, gpucc, or gpucc-client (with optional --linker-flag such as
--gpu-ld or --host-ld), and validates output ELF64 invariants when --verify-elf
is enabled.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TESTS_DIR = REPO_ROOT / "tests" / "linker"

# Crash markers that must NEVER appear, even on negative diagnostic tests.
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

# ELF64 constants
ELF_MAGIC = b"\x7fELF"
ET_EXEC = 2
ET_DYN = 3
EM_X86_64 = 62
PT_LOAD = 1
PT_INTERP = 3
PT_GNU_STACK = 0x6474E551
PF_X = 0x1
SHT_RELA = 4
SHT_REL = 9
ALLOWED_EXEC_RELA_SECTIONS = {".rela.dyn", ".rela.plt", ".rela.iplt"}


@dataclass
class TestResult:
    name: str
    category: str
    kind: str
    passed: bool
    status: str
    elapsed_s: float
    message: str = ""
    elf_details: List[str] = field(default_factory=list)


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
    """Run subprocess in its own process group; SIGKILL group on timeout."""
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


def verify_elf_binary(exe_path: Path, elf_checks: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """
    Validate ELF64 executable structural invariants directly from the binary
    and cross-check with readelf (-l, -S, -r) for linker-script / reloc checks.
    """
    errors: List[str] = []
    if not exe_path.is_file():
        return False, [f"output binary does not exist: {exe_path}"]

    data = exe_path.read_bytes()
    if len(data) < 64:
        return False, [f"ELF file truncated ({len(data)} bytes < 64)"]

    if data[:4] != ELF_MAGIC:
        return False, [f"bad ELF magic: {data[:4]!r}"]
    if data[4] != 2:
        errors.append(f"EI_CLASS={data[4]} (expected 2 = ELFCLASS64)")
    if data[5] != 1:
        errors.append(f"EI_DATA={data[5]} (expected 1 = ELFDATA2LSB)")

    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from("<HHIQQQIHHHHHH", data, 16)

    if e_machine != EM_X86_64:
        errors.append(f"e_machine={e_machine} (expected {EM_X86_64} = EM_X86_64)")
    if e_type not in (ET_EXEC, ET_DYN):
        errors.append(f"e_type={e_type} (expected ET_EXEC=2 or ET_DYN=3)")
    if elf_checks.get("require_et_exec") and e_type != ET_EXEC:
        errors.append(f"e_type={e_type} (expected ET_EXEC=2)")

    # Parse program headers
    pt_loads: List[Tuple[int, int, int, int, int, int]] = []
    has_interp = False
    entry_in_exec_load = False

    if e_phnum == 0 or e_phoff == 0:
        errors.append("missing ELF program header table")
    else:
        for i in range(e_phnum):
            off = e_phoff + i * e_phentsize
            if off + 56 > len(data):
                errors.append(f"program header {i} out of file bounds")
                break
            p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = (
                struct.unpack_from("<IIQQQQQQ", data, off)
            )
            if p_type == PT_LOAD:
                pt_loads.append((p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz))
                if p_filesz > p_memsz:
                    errors.append(
                        f"PT_LOAD[{i}] p_filesz (0x{p_filesz:x}) > p_memsz (0x{p_memsz:x})"
                    )
                if p_offset + p_filesz > len(data):
                    errors.append(
                        f"PT_LOAD[{i}] extends beyond EOF (0x{p_offset + p_filesz:x} > 0x{len(data):x})"
                    )
                if p_align > 0:
                    if (p_align & (p_align - 1)) != 0:
                        errors.append(f"PT_LOAD[{i}] p_align=0x{p_align:x} is not power of 2")
                    elif (p_offset % p_align) != (p_vaddr % p_align):
                        errors.append(
                            f"PT_LOAD[{i}] alignment mismatch: p_offset%p_align=0x{p_offset % p_align:x} "
                            f"!= p_vaddr%p_align=0x{p_vaddr % p_align:x} (p_align=0x{p_align:x})"
                        )
                if (p_flags & PF_X) and (p_vaddr <= e_entry < p_vaddr + p_memsz):
                    entry_in_exec_load = True
            elif p_type == PT_INTERP:
                has_interp = True
            elif p_type == PT_GNU_STACK:
                if p_flags & PF_X:
                    errors.append(f"PT_GNU_STACK is executable (p_flags=0x{p_flags:x})")

    if not pt_loads:
        errors.append("no PT_LOAD segments found")
    if not entry_in_exec_load:
        errors.append(f"e_entry=0x{e_entry:x} is not inside any executable (PF_X) PT_LOAD segment")
    if elf_checks.get("require_no_interp") and has_interp:
        errors.append("PT_INTERP present in binary expected to be static/freestanding")

    # Check non-overlapping PT_LOAD virtual address ranges
    sorted_loads = sorted(pt_loads, key=lambda s: s[2])
    for idx in range(len(sorted_loads) - 1):
        _, _, v0, _, _, m0 = sorted_loads[idx]
        _, _, v1, _, _, _ = sorted_loads[idx + 1]
        if v0 + m0 > v1:
            errors.append(
                f"overlapping PT_LOAD segments: [0x{v0:x}, 0x{v0 + m0:x}) overlaps 0x{v1:x}"
            )

    if elf_checks.get("check_lma_neq_vma"):
        if not any(vaddr != paddr for _, _, vaddr, paddr, _, _ in pt_loads):
            errors.append("expected at least one PT_LOAD with PhysAddr (LMA) != VirtAddr (VMA)")
        # Cross-check with readelf -l
        rc_l, out_l, _, _, _ = run_cmd(["readelf", "-l", "-W", str(exe_path)], str(exe_path.parent), 10)
        if rc_l != 0:
            errors.append(f"readelf -l failed (rc={rc_l})")
        else:
            found_diff = False
            for line in out_l.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[0] == "LOAD":
                    if parts[2] != parts[3]:
                        found_diff = True
                        break
            if not found_diff:
                errors.append("readelf -l did not report any LOAD segment with VirtAddr != PhysAddr")

    # Parse section headers if present
    sec_names: List[str] = []
    unexpected_rela: List[str] = []
    if e_shnum > 0 and e_shoff > 0:
        shstr_off = 0
        shstr_sz = 0
        if e_shstrndx < e_shnum:
            so = e_shoff + e_shstrndx * e_shentsize
            if so + 64 <= len(data):
                _, _, _, _, shstr_off, shstr_sz = struct.unpack_from("<IIQQQQ", data, so)
        shstr = data[shstr_off : shstr_off + shstr_sz] if shstr_sz > 0 else b""

        for i in range(e_shnum):
            so = e_shoff + i * e_shentsize
            if so + 64 > len(data):
                errors.append(f"section header {i} out of file bounds")
                break
            sh_name_idx, sh_type, sh_flags, sh_addr, sh_offset, sh_size = struct.unpack_from(
                "<IIQQQQ", data, so
            )
            name = ""
            if sh_name_idx < len(shstr):
                end = shstr.find(b"\x00", sh_name_idx)
                name = shstr[sh_name_idx : (end if end != -1 else len(shstr))].decode(
                    "utf-8", errors="replace"
                )
            sec_names.append(name)
            if sh_type in (SHT_RELA, SHT_REL):
                if elf_checks.get("forbid_static_rela"):
                    unexpected_rela.append(name or f"sh[{i}]")
                elif name not in ALLOWED_EXEC_RELA_SECTIONS:
                    unexpected_rela.append(name or f"sh[{i}]")

    if unexpected_rela:
        errors.append(f"unexpected leftover relocation sections: {unexpected_rela}")

    # Cross-check readelf -S for explicit section_absent / section_present assertions
    if elf_checks.get("section_absent") or elf_checks.get("section_present"):
        rc_s, out_s, _, _, _ = run_cmd(["readelf", "-S", "-W", str(exe_path)], str(exe_path.parent), 10)
        if rc_s != 0:
            errors.append(f"readelf -S failed (rc={rc_s})")
        else:
            re_sec_names = set(sec_names)
            for line in out_s.splitlines():
                m = re.match(r"^\s*\[\s*\d+\]\s+(\S+)\s+", line)
                if m:
                    re_sec_names.add(m.group(1))
            for absent in elf_checks.get("section_absent", []):
                if absent in re_sec_names:
                    errors.append(f"section '{absent}' should have been discarded but is present")
            for present in elf_checks.get("section_present", []):
                if present not in re_sec_names:
                    errors.append(f"expected section '{present}' not found in output ELF")

    if elf_checks.get("require_copy_reloc"):
        rc_r, out_r, _, _, _ = run_cmd(["readelf", "-r", "-W", str(exe_path)], str(exe_path.parent), 10)
        if rc_r != 0:
            errors.append(f"readelf -r failed (rc={rc_r})")
        elif "R_X86_64_COPY" not in out_r:
            errors.append("expected R_X86_64_COPY relocation (e.g. stdout/stderr) not found in readelf -r")

    return len(errors) == 0, errors


def build_compiler_prefix(
    compiler: str,
    compiler_bin: str,
    daemon_sock: Optional[str],
    timeout_s: float,
) -> Tuple[List[str], Dict[str, str]]:
    env = os.environ.copy()
    cmd = [compiler_bin]
    if compiler == "gpucc-client":
        if daemon_sock:
            cmd += ["--daemon-sock", daemon_sock]
        env["GPUCC_TIMEOUT_MS"] = str(max(2000, int(timeout_s * 1000)))
    return cmd, env


def expand_link_arg(
    item: Any,
    compiler: str,
    linker_flags: List[str],
    workdir: Path,
) -> List[str]:
    uses_gpu_ld = any(f == "--gpu-ld" or f.startswith("--gpu-ld=") for f in linker_flags)
    if isinstance(item, str):
        if item.startswith("-"):
            return [item]
        # Resolve relative file path inside workdir if present (or leave filename for missing-file negative tests)
        return [str(workdir / item)]
    if isinstance(item, dict):
        if "script" in item:
            script_path = str(workdir / item["script"])
            return ["-T", script_path]
        if "flag" in item:
            fl = item["flag"]
            if fl == "whole-archive":
                return ["-Wl,--whole-archive"]
            if fl == "no-whole-archive":
                return ["-Wl,--no-whole-archive"]
            if fl == "start-group":
                return ["-Wl,--start-group"]
            if fl == "end-group":
                return ["-Wl,--end-group"]
            if fl == "nostdlib":
                return ["-nostdlib"]
            if fl == "no-pie":
                if compiler in ("gcc", "clang") or uses_gpu_ld:
                    return ["-no-pie"]
                return ["-no-pie", "-Wl,-no-pie"]
            raise ValueError(f"Unknown symbolic linker flag: {fl}")
    raise ValueError(f"Unsupported link arg item: {item!r}")


def run_single_test(
    test_dir: Path,
    compiler: str,
    compiler_bin: str,
    linker_flags: List[str],
    verify_elf: bool,
    timeout_s: float,
    daemon_sock: Optional[str],
    keep_tmp: bool,
) -> TestResult:
    t0 = time.perf_counter()
    manifest = json.loads((test_dir / "test.json").read_text(encoding="utf-8"))
    name = manifest["name"]
    category = manifest["category"]
    kind = manifest.get("kind", "positive")
    cflags = list(manifest.get("cflags", []))

    tmp_root = Path(tempfile.mkdtemp(prefix=f"gpucc_ltest_{test_dir.name}_"))
    try:
        # Copy test files into isolated workdir
        for src in test_dir.rglob("*"):
            if src.name == "test.json":
                continue
            rel = src.relative_to(test_dir)
            dst = tmp_root / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)

        # Execute pre-link steps (compile object, create archive, synthesize corrupt file)
        for step_idx, step in enumerate(manifest.get("steps", [])):
            op = step["op"]
            if op == "write_bytes":
                out_p = tmp_root / step["out"]
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if "hex" in step:
                    out_p.write_bytes(bytes.fromhex(step["hex"]))
                else:
                    out_p.write_bytes(step["ascii"].encode("latin-1"))
            elif op == "compile":
                step_comp = step.get("compiler", "target")
                if step_comp == "target":
                    cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s)
                else:
                    cmd = [default_compiler_bin(step_comp)]
                    env = os.environ.copy()
                src_p = str(tmp_root / step["src"])
                out_p = tmp_root / step["out"]
                out_p.parent.mkdir(parents=True, exist_ok=True)
                step_flags = list(cflags) + list(step.get("flags", []))
                cmd += step_flags + ["-c", src_p, "-o", str(out_p)]
                rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s, env=env)
                if to:
                    return TestResult(name, category, kind, False, "STEP_TIMEOUT", time.perf_counter() - t0,
                                      f"step {step_idx} timed out: {' '.join(cmd)}")
                crash = has_crash(rc, out + err)
                if crash:
                    return TestResult(name, category, kind, False, "STEP_CRASH", time.perf_counter() - t0,
                                      f"step {step_idx} crashed ({crash}): {(err or out)[-400:]}")
                if rc != 0 or not out_p.is_file():
                    return TestResult(name, category, kind, False, "STEP_FAIL", time.perf_counter() - t0,
                                      f"step {step_idx} failed (rc={rc}): {(err or out)[-500:]}")
            elif op == "archive":
                out_p = tmp_root / step["out"]
                out_p.parent.mkdir(parents=True, exist_ok=True)
                if out_p.exists():
                    out_p.unlink()
                ar_flags = "cDPrsT" if step.get("thin") else "rcs"
                cmd = ["ar", ar_flags, step["out"]] + list(step["members"])
                rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s)
                if to or rc != 0 or not out_p.is_file():
                    return TestResult(name, category, kind, False, "AR_FAIL", time.perf_counter() - t0,
                                      f"ar failed (rc={rc}): {(err or out)[-400:]}")
            else:
                return TestResult(name, category, kind, False, "BAD_STEP", time.perf_counter() - t0,
                                  f"unknown step op: {op}")

        # Build final link command
        link_spec = manifest["link"]
        exe_out = tmp_root / "a.out"
        cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s)
        cmd += list(linker_flags) + list(cflags)
        for item in link_spec["args"]:
            cmd += expand_link_arg(item, compiler, linker_flags, tmp_root)
        cmd += ["-o", str(exe_out)]

        rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s, env=env)
        combined = out + "\n" + err

        if to:
            return TestResult(name, category, kind, False, "LINK_TIMEOUT", time.perf_counter() - t0,
                              f"link timed out after {timeout_s}s")

        crash = has_crash(rc, combined)
        if crash:
            return TestResult(name, category, kind, False, "CRASH", time.perf_counter() - t0,
                              f"linker/compiler crashed ({crash}): {combined.strip()[-500:]}")

        # Negative diagnostic test evaluation
        if kind == "negative":
            if rc == 0:
                return TestResult(name, category, kind, False, "UNEXPECTED_PASS", time.perf_counter() - t0,
                                  "negative linker test unexpectedly succeeded with exit code 0")
            patterns = manifest.get("expected_error_regex", [])
            if patterns:
                matched = any(re.search(pat, combined, re.IGNORECASE) for pat in patterns)
                if not matched:
                    return TestResult(name, category, kind, False, "DIAG_MISMATCH", time.perf_counter() - t0,
                                      f"non-zero rc={rc} but output did not match {patterns!r}; got: {combined.strip()[-400:]}")
            return TestResult(name, category, kind, True, "PASS", time.perf_counter() - t0)

        # Positive test evaluation
        if rc != 0 or not exe_out.is_file():
            return TestResult(name, category, kind, False, "LINK_FAIL", time.perf_counter() - t0,
                              f"link failed (rc={rc}): {combined.strip()[-600:]}")

        elf_checks = manifest.get("elf_checks", {})
        elf_details: List[str] = []
        if verify_elf or elf_checks:
            ok_elf, elf_errs = verify_elf_binary(exe_out, elf_checks if verify_elf else elf_checks)
            if not ok_elf:
                return TestResult(name, category, kind, False, "ELF_VERIFY_FAIL", time.perf_counter() - t0,
                                  "; ".join(elf_errs), elf_details=elf_errs)

        # Execute linked binary
        run_rc, run_out, run_err, run_to, _ = run_cmd([str(exe_out)], str(tmp_root), timeout_s)
        if run_to:
            return TestResult(name, category, kind, False, "RUN_TIMEOUT", time.perf_counter() - t0,
                              f"executable timed out after {timeout_s}s")
        exp_rc = int(manifest.get("expected_exit", 0))
        if run_rc != exp_rc:
            return TestResult(name, category, kind, False, "RUN_FAIL", time.perf_counter() - t0,
                              f"expected exit {exp_rc}, got {run_rc}; stdout={run_out[-200:]!r} stderr={run_err[-200:]!r}")

        if "expected_stdout" in manifest and run_out != manifest["expected_stdout"]:
            return TestResult(name, category, kind, False, "STDOUT_MISMATCH", time.perf_counter() - t0,
                              f"expected stdout {manifest['expected_stdout']!r}, got {run_out!r}")

        return TestResult(name, category, kind, True, "PASS", time.perf_counter() - t0, elf_details=elf_details)
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_root, ignore_errors=True)


def run_dwarf_linker_tests(
    compiler: str,
    compiler_bin: str,
    linker_flags: List[str],
    verify_elf: bool,
    timeout_s: float,
    daemon_sock: Optional[str],
    keep_tmp: bool,
) -> List[TestResult]:
    """
    End-to-end DWARF debug section concatenation, GPU & host_fast relocation,
    .symtab/.strtab emission, -S/-s stripping, and kernel -T linker script tests
    verified with readelf, addr2line, nm, and gdb.
    """
    results: List[TestResult] = []
    gcc_bin = shutil.which("gcc")
    if not gcc_bin:
        return results

    have_gdb = shutil.which("gdb") is not None
    have_a2l = shutil.which("addr2line") is not None
    have_nm = shutil.which("nm") is not None

    # Resolve direct gpucc binary for GPUCC_FORCE_GPU_USER_LD=1 (which must be set
    # in the linker process environment, not just the thin daemon client).
    direct_gpucc_bin = compiler_bin
    if compiler == "gpucc-client":
        cand = Path(compiler_bin).parent / "gpucc"
        if cand.exists():
            direct_gpucc_bin = str(cand)

    def make_link_cmd(use_direct_gpu_env: bool = False) -> Tuple[List[str], Dict[str, str]]:
        if use_direct_gpu_env and compiler in ("gpucc", "gpucc-client"):
            env = os.environ.copy()
            env["GPUCC_FORCE_GPU_USER_LD"] = "1"
            cmd = [direct_gpucc_bin] + list(linker_flags)
            if "--gpu-ld" not in cmd:
                cmd.append("--gpu-ld")
            return cmd, env
        cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s)
        cmd += list(linker_flags)
        if compiler in ("gpucc", "gpucc-client") and "--gpu-ld" not in cmd and "--host-ld" not in cmd:
            cmd.append("--gpu-ld")
        return cmd, env

    def _run_userspace_dwarf_case(
        test_name: str,
        gcc_cflags: List[str],
        force_gpu_82sm: bool,
        run_gdb_check: bool,
    ) -> TestResult:
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix=f"gpucc_ltest_dwarf_{test_name.split('/')[-1]}_"))
        try:
            (tmp_root / "shared.h").write_text(
                "struct Point { int x; int y; };\n"
                "extern int g_counter;\n"
                "extern int unused_extern_symbol_never_defined;\n"
                "int tu2_func(int a, struct Point p);\n",
                encoding="utf-8",
            )
            (tmp_root / "tu1.c").write_text(
                '#include "shared.h"\n'
                "#include <stdio.h>\n"
                "int g_counter = 100;\n"
                "static int tu1_helper(int v) {\n"
                "    int local_h = v + 7;\n"
                "    return local_h;\n"
                "}\n"
                "int main(void) {\n"
                "    struct Point pt = { 10, 20 };\n"
                "    int r = tu2_func(5, pt);\n"
                "    int h = tu1_helper(r);\n"
                '    printf("res=%d\\n", h);\n'
                "    return (h == 142) ? 0 : 1;\n"
                "}\n",
                encoding="utf-8",
            )
            (tmp_root / "tu2.c").write_text(
                '#include "shared.h"\n'
                "static int tu2_static_mul(int k) {\n"
                "    return k * 2;\n"
                "}\n"
                "int tu2_func(int a, struct Point p) {\n"
                "    int sum = a + p.x + p.y;\n"
                "    int m = tu2_static_mul(a);\n"
                "    return g_counter + sum - m + 10;\n"
                "}\n",
                encoding="utf-8",
            )

            o1 = tmp_root / "tu1.o"
            o2 = tmp_root / "tu2.o"
            for src, obj in [("tu1.c", o1), ("tu2.c", o2)]:
                rc, out, err, to, _ = run_cmd(
                    [gcc_bin] + gcc_cflags + ["-c", str(tmp_root / src), "-o", str(obj)],
                    str(tmp_root),
                    timeout_s,
                )
                if to or rc != 0:
                    return TestResult(test_name, "dwarf", "positive", False, "STEP_FAIL",
                                      time.perf_counter() - t0, f"gcc -c {src} failed: {(err or out)[-300:]}")

            exe = tmp_root / "app"
            cmd, env = make_link_cmd(use_direct_gpu_env=force_gpu_82sm)
            cmd += [str(o1), str(o2), "-o", str(exe)]
            rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s, env=env)
            combined = out + "\n" + err
            if to:
                return TestResult(test_name, "dwarf", "positive", False, "LINK_TIMEOUT", time.perf_counter() - t0)
            crash = has_crash(rc, combined)
            if crash:
                return TestResult(test_name, "dwarf", "positive", False, "CRASH",
                                  time.perf_counter() - t0, f"{crash}: {combined[-400:]}")
            if rc != 0 or not exe.is_file():
                return TestResult(test_name, "dwarf", "positive", False, "LINK_FAIL",
                                  time.perf_counter() - t0, combined.strip()[-400:])

            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(
                    exe, {"section_present": [".debug_info", ".debug_abbrev", ".debug_line", ".symtab", ".strtab"]}
                )
                if not ok_elf:
                    return TestResult(test_name, "dwarf", "positive", False, "ELF_VERIFY_FAIL",
                                      time.perf_counter() - t0, "; ".join(elf_errs))

            # Execute linked binary
            r_rc, r_out, r_err, r_to, _ = run_cmd([str(exe)], str(tmp_root), timeout_s)
            if r_to or r_rc != 0 or r_out.strip() != "res=142":
                return TestResult(test_name, "dwarf", "positive", False, "RUN_FAIL",
                                  time.perf_counter() - t0,
                                  f"rc={r_rc} stdout={r_out!r} stderr={r_err!r}")

            # Verify readelf --debug-dump=info,abbrev,decodedline (0 warnings/errors across both CUs)
            re_rc, re_out, re_err, _, _ = run_cmd(
                ["readelf", "--debug-dump=info,abbrev,decodedline", str(exe)],
                str(tmp_root),
                timeout_s,
            )
            if re_rc != 0 or "Warning" in re_err or "Error" in re_err:
                return TestResult(test_name, "dwarf", "positive", False, "DWARF_VERIFY_FAIL",
                                  time.perf_counter() - t0, f"readelf rc={re_rc} stderr={re_err[-400:]}")
            if "tu1.c" not in re_out or "tu2.c" not in re_out:
                return TestResult(test_name, "dwarf", "positive", False, "DWARF_VERIFY_FAIL",
                                  time.perf_counter() - t0, "readelf debug dump missing tu1.c or tu2.c CU")

            # Verify nm + addr2line
            if have_nm and have_a2l:
                nm_rc, nm_out, _, _, _ = run_cmd(["nm", str(exe)], str(tmp_root), timeout_s)
                m = re.search(r"([0-9a-f]+)\s+T\s+tu2_func\b", nm_out)
                if nm_rc != 0 or not m:
                    return TestResult(test_name, "dwarf", "positive", False, "SYMTAB_FAIL",
                                      time.perf_counter() - t0, f"nm missing tu2_func: {nm_out[-300:]}")
                addr = "0x" + m.group(1)
                a_rc, a_out, a_err, _, _ = run_cmd(
                    ["addr2line", "-f", "-e", str(exe), addr], str(tmp_root), timeout_s
                )
                if a_rc != 0 or "tu2_func" not in a_out or "tu2.c:" not in a_out:
                    return TestResult(test_name, "dwarf", "positive", False, "ADDR2LINE_FAIL",
                                      time.perf_counter() - t0, f"addr2line({addr})={a_out!r} err={a_err!r}")

            # Verify gdb breakpoint, 2-TU backtrace, args, and locals
            if run_gdb_check and have_gdb:
                g_rc, g_out, g_err, g_to, _ = run_cmd(
                    [
                        "gdb", "-batch", "-nx",
                        "-ex", "break tu2_func",
                        "-ex", "run",
                        "-ex", "bt",
                        "-ex", "info args",
                        "-ex", "next",
                        "-ex", "next",
                        "-ex", "info locals",
                        str(exe),
                    ],
                    str(tmp_root),
                    timeout_s,
                )
                if g_to or g_rc != 0:
                    return TestResult(test_name, "dwarf", "positive", False, "GDB_FAIL",
                                      time.perf_counter() - t0, f"gdb rc={g_rc}: {(g_out + g_err)[-400:]}")
                for needle in ("tu2_func", "tu2.c:", "main", "tu1.c:", "a = 5", "x = 10", "y = 20", "sum = 35"):
                    if needle not in g_out:
                        return TestResult(test_name, "dwarf", "positive", False, "GDB_VERIFY_FAIL",
                                          time.perf_counter() - t0,
                                          f"gdb output missing {needle!r}:\n{g_out[-600:]}")

            return TestResult(test_name, "dwarf", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp_root, ignore_errors=True)

    def _run_strip_flags_case() -> TestResult:
        test_name = "dwarf/05_strip_debug_and_strip_all"
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix="gpucc_ltest_dwarf_strip_"))
        try:
            (tmp_root / "s.c").write_text(
                "static int helper(int x) { return x + 1; }\n"
                "int main(void) { return helper(41) - 42; }\n",
                encoding="utf-8",
            )
            obj = tmp_root / "s.o"
            rc, out, err, to, _ = run_cmd([gcc_bin, "-gdwarf-4", "-O0", "-c", "s.c", "-o", str(obj)], str(tmp_root), timeout_s)
            if to or rc != 0:
                return TestResult(test_name, "dwarf", "positive", False, "STEP_FAIL", time.perf_counter() - t0, err or out)

            for flag_arg, expect_absent, expect_present in [
                ("-Wl,-S", [".debug_info", ".debug_line"], [".symtab", ".strtab"]),
                ("-Wl,-s", [".debug_info", ".debug_line", ".symtab"], []),
            ]:
                exe = tmp_root / f"exe_{flag_arg.replace('-', '_')}"
                cmd, env = make_link_cmd(use_direct_gpu_env=False)
                cmd += [flag_arg, str(obj), "-o", str(exe)]
                rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s, env=env)
                if to or rc != 0 or not exe.is_file():
                    return TestResult(test_name, "dwarf", "positive", False, "LINK_FAIL",
                                      time.perf_counter() - t0, f"{flag_arg} failed: {(out + err)[-400:]}")
                ok_elf, elf_errs = verify_elf_binary(
                    exe, {"section_absent": expect_absent, "section_present": expect_present}
                )
                if not ok_elf:
                    return TestResult(test_name, "dwarf", "positive", False, "ELF_VERIFY_FAIL",
                                      time.perf_counter() - t0, f"{flag_arg}: " + "; ".join(elf_errs))
                r_rc, _, _, r_to, _ = run_cmd([str(exe)], str(tmp_root), timeout_s)
                if r_to or r_rc != 0:
                    return TestResult(test_name, "dwarf", "positive", False, "RUN_FAIL",
                                      time.perf_counter() - t0, f"{flag_arg} run rc={r_rc}")

            return TestResult(test_name, "dwarf", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp_root, ignore_errors=True)

    def _run_kernel_script_dwarf_case() -> TestResult:
        test_name = "dwarf/06_kernel_script_keep_and_discard"
        t0 = time.perf_counter()
        tmp_root = Path(tempfile.mkdtemp(prefix="gpucc_ltest_dwarf_klink_"))
        try:
            (tmp_root / "k1.c").write_text(
                "extern int k2_add(int a, int b);\n"
                "int k_global = 7;\n"
                "void _start(void) {\n"
                "    volatile int r = k2_add(k_global, 35);\n"
                "    (void)r;\n"
                "    for (;;) {}\n"
                "}\n",
                encoding="utf-8",
            )
            (tmp_root / "k2.c").write_text(
                "static int k2_bump(int x) { return x + 1; }\n"
                "int k2_add(int a, int b) {\n"
                "    return k2_bump(a) + b;\n"
                "}\n",
                encoding="utf-8",
            )
            (tmp_root / "keep.lds").write_text(
                "ENTRY(_start)\n"
                "SECTIONS {\n"
                "    . = 0xffffffff81000000;\n"
                "    .text : { *(.text .text.*) }\n"
                "    .rodata : { *(.rodata .rodata.*) }\n"
                "    .data : { *(.data .data.*) }\n"
                "    .bss : { *(.bss .bss.*) }\n"
                "}\n",
                encoding="utf-8",
            )
            (tmp_root / "discard.lds").write_text(
                "ENTRY(_start)\n"
                "SECTIONS {\n"
                "    . = 0xffffffff81000000;\n"
                "    .text : { *(.text .text.*) }\n"
                "    .rodata : { *(.rodata .rodata.*) }\n"
                "    .data : { *(.data .data.*) }\n"
                "    .bss : { *(.bss .bss.*) }\n"
                "    /DISCARD/ : { *(.debug*) *(.eh_frame) *(.comment) }\n"
                "}\n",
                encoding="utf-8",
            )
            for src, obj in [("k1.c", "k1.o"), ("k2.c", "k2.o")]:
                rc, out, err, to, _ = run_cmd(
                    [gcc_bin, "-gdwarf-4", "-O0", "-ffreestanding", "-fno-pic", "-mcmodel=kernel", "-c", src, "-o", obj],
                    str(tmp_root),
                    timeout_s,
                )
                if to or rc != 0:
                    return TestResult(test_name, "dwarf", "positive", False, "STEP_FAIL",
                                      time.perf_counter() - t0, f"gcc -c {src} failed: {(err or out)[-300:]}")

            # Case A: keep .debug_* (orphans placed outside PT_LOAD)
            vml_keep = tmp_root / "vmlinux_keep"
            cmd, env = make_link_cmd(use_direct_gpu_env=False)
            cmd += ["-nostdlib", "-no-pie", "-T", str(tmp_root / "keep.lds"), str(tmp_root / "k1.o"), str(tmp_root / "k2.o"), "-o", str(vml_keep)]
            rc, out, err, to, _ = run_cmd(cmd, str(tmp_root), timeout_s, env=env)
            if to or rc != 0 or not vml_keep.is_file():
                return TestResult(test_name, "dwarf", "positive", False, "LINK_FAIL",
                                  time.perf_counter() - t0, f"keep link failed: {(out + err)[-400:]}")

            ok_elf, elf_errs = verify_elf_binary(
                vml_keep, {"require_no_interp": True, "section_present": [".debug_info", ".debug_line"]}
            )
            if not ok_elf:
                return TestResult(test_name, "dwarf", "positive", False, "ELF_VERIFY_FAIL",
                                  time.perf_counter() - t0, "; ".join(elf_errs))

            # Ensure PT_LOAD does not include .debug_*
            _, ph_out, _, _, _ = run_cmd(["readelf", "-l", "-W", str(vml_keep)], str(tmp_root), timeout_s)
            if ".debug_info" in ph_out or ".debug_line" in ph_out:
                return TestResult(test_name, "dwarf", "positive", False, "ELF_VERIFY_FAIL",
                                  time.perf_counter() - t0, ".debug_* leaked into PT_LOAD segment mapping")

            re_rc, re_out, re_err, _, _ = run_cmd(
                ["readelf", "--debug-dump=info,abbrev,decodedline", str(vml_keep)],
                str(tmp_root),
                timeout_s,
            )
            if re_rc != 0 or "Warning" in re_err or "Error" in re_err:
                return TestResult(test_name, "dwarf", "positive", False, "DWARF_VERIFY_FAIL",
                                  time.perf_counter() - t0, f"kernel readelf rc={re_rc} err={re_err[-400:]}")

            if have_nm and have_a2l:
                nm_rc, nm_out, _, _, _ = run_cmd(["nm", str(vml_keep)], str(tmp_root), timeout_s)
                mk = re.search(r"([0-9a-f]+)\s+T\s+k2_add\b", nm_out)
                if nm_rc != 0 or not mk:
                    return TestResult(test_name, "dwarf", "positive", False, "SYMTAB_FAIL",
                                      time.perf_counter() - t0, f"kernel nm missing k2_add: {nm_out[-300:]}")
                a_rc, a_out, a_err, _, _ = run_cmd(
                    ["addr2line", "-f", "-e", str(vml_keep), "0x" + mk.group(1)],
                    str(tmp_root),
                    timeout_s,
                )
                if a_rc != 0 or "k2_add" not in a_out or "k2.c:" not in a_out:
                    return TestResult(test_name, "dwarf", "positive", False, "ADDR2LINE_FAIL",
                                      time.perf_counter() - t0, f"kernel addr2line={a_out!r} err={a_err!r}")

            # Case B: /DISCARD/ : { *(.debug*) }
            vml_disc = tmp_root / "vmlinux_disc"
            cmd2, env2 = make_link_cmd(use_direct_gpu_env=False)
            cmd2 += ["-nostdlib", "-no-pie", "-T", str(tmp_root / "discard.lds"), str(tmp_root / "k1.o"), str(tmp_root / "k2.o"), "-o", str(vml_disc)]
            rc, out, err, to, _ = run_cmd(cmd2, str(tmp_root), timeout_s, env=env2)
            if to or rc != 0 or not vml_disc.is_file():
                return TestResult(test_name, "dwarf", "positive", False, "LINK_FAIL",
                                  time.perf_counter() - t0, f"discard link failed: {(out + err)[-400:]}")
            ok_elf, elf_errs = verify_elf_binary(
                vml_disc, {"require_no_interp": True, "section_absent": [".debug_info", ".debug_line"]}
            )
            if not ok_elf:
                return TestResult(test_name, "dwarf", "positive", False, "ELF_VERIFY_FAIL",
                                  time.perf_counter() - t0, "; ".join(elf_errs))

            return TestResult(test_name, "dwarf", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp_root, ignore_errors=True)

    results.append(_run_userspace_dwarf_case("dwarf/01_dwarf4_O0_host_fast", ["-gdwarf-4", "-O0"], False, True))
    results.append(_run_userspace_dwarf_case("dwarf/02_dwarf5_O2_host_fast", ["-g", "-O2"], False, False))
    if compiler in ("gpucc", "gpucc-client"):
        results.append(_run_userspace_dwarf_case("dwarf/03_dwarf4_O0_gpu_82sm", ["-gdwarf-4", "-O0"], True, True))
        results.append(_run_userspace_dwarf_case("dwarf/04_dwarf5_O2_gpu_82sm", ["-g", "-O2"], True, False))
    results.append(_run_strip_flags_case())
    results.append(_run_kernel_script_dwarf_case())
    return results


def discover_tests(
    tests_dir: Path,
    categories: Optional[List[str]] = None,
    name_filter: Optional[str] = None,
) -> List[Path]:
    found = sorted(p.parent for p in tests_dir.glob("*/*/test.json"))
    out: List[Path] = []
    cat_set = set(categories) if categories else None
    for d in found:
        cat = d.parent.name
        if cat_set and cat not in cat_set:
            continue
        full_name = f"{cat}/{d.name}"
        if name_filter and name_filter not in full_name:
            continue
        out.append(d)
    return out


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


def main() -> int:
    ap = argparse.ArgumentParser(description="GPU Linker Conformance & Diagnostic Test Suite Runner")
    ap.add_argument("--compiler", choices=["gcc", "clang", "gpucc", "gpucc-client"], default="gcc")
    ap.add_argument("--compiler-bin", default=None, help="Explicit compiler binary path")
    ap.add_argument("--linker-flag", action="append", default=[], help="Extra linker flag (e.g. --gpu-ld or --host-ld)")
    ap.add_argument("--verify-elf", action="store_true", help="Verify output ELF64 headers, PT_LOAD alignment, e_entry, PT_GNU_STACK, relocs")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel worker threads")
    ap.add_argument("--json-out", default=None, help="Write JSON results report to path")
    ap.add_argument("--category", action="append", default=[], help="Filter by category (repeatable or comma-separated)")
    ap.add_argument("--filter", default=None, help="Filter test names by substring")
    ap.add_argument("--tests-dir", default=str(DEFAULT_TESTS_DIR))
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--daemon-sock", default=None)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    compiler_bin = args.compiler_bin or default_compiler_bin(args.compiler)
    if args.compiler_bin and (os.sep in compiler_bin or os.path.exists(compiler_bin)):
        compiler_bin = str(Path(compiler_bin).resolve())
    if args.compiler in ("gpucc", "gpucc-client") and not os.path.exists(compiler_bin):
        print(f"ERROR: compiler binary not found: {compiler_bin}", file=sys.stderr)
        return 2

    cats: List[str] = []
    for c in args.category:
        cats.extend(x.strip() for x in c.split(",") if x.strip())

    test_dirs = discover_tests(Path(args.tests_dir), cats or None, args.filter)
    include_dwarf = (not cats or "dwarf" in cats) and (not args.filter or "dwarf" in args.filter)
    if not test_dirs and not include_dwarf:
        print("ERROR: no linker tests matched filters", file=sys.stderr)
        return 2

    owned_sock: Optional[str] = None
    daemon_sock = args.daemon_sock
    if args.compiler == "gpucc-client" and not daemon_sock:
        daemon_sock = f"/tmp/gpucc_ltest_{os.getpid()}.sock"
        owned_sock = daemon_sock

    t_start = time.perf_counter()
    results: List[TestResult] = []
    try:
        # Warm up daemon once before parallel fan-out so workers don't race daemon startup
        if args.compiler == "gpucc-client" and daemon_sock:
            with tempfile.TemporaryDirectory(prefix="gpucc_ltest_warm_") as wd:
                wc = Path(wd) / "warm.c"
                wo = Path(wd) / "warm.o"
                wc.write_text("int _warm(void){return 0;}\n", encoding="utf-8")
                run_cmd([compiler_bin, "--daemon-sock", daemon_sock, "-c", str(wc), "-o", str(wo)], wd, args.timeout)

        if test_dirs:
            max_workers = max(1, min(args.jobs, len(test_dirs)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [
                    ex.submit(
                        run_single_test,
                        td,
                        args.compiler,
                        compiler_bin,
                        args.linker_flag,
                        args.verify_elf,
                        args.timeout,
                        daemon_sock,
                        args.keep_tmp,
                    )
                    for td in test_dirs
                ]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())

        if include_dwarf:
            dwarf_res = run_dwarf_linker_tests(
                args.compiler,
                compiler_bin,
                args.linker_flag,
                args.verify_elf,
                args.timeout,
                daemon_sock,
                args.keep_tmp,
            )
            if args.filter:
                dwarf_res = [r for r in dwarf_res if args.filter in r.name]
            results.extend(dwarf_res)
    finally:
        if owned_sock:
            stop_daemon(compiler_bin, owned_sock)

    results.sort(key=lambda r: r.name)
    total_s = time.perf_counter() - t_start

    by_cat: Dict[str, List[TestResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    print(
        f"=== GPU Linker Conformance Suite ({args.compiler}: {compiler_bin}) "
        f"flags={args.linker_flag} verify_elf={args.verify_elf} ==="
    )
    for cat in sorted(by_cat):
        items = by_cat[cat]
        cat_pass = sum(1 for x in items if x.passed)
        print(f"\n[{cat}] {cat_pass}/{len(items)} passed")
        for r in items:
            if not r.passed or args.verbose:
                tag = "PASS" if r.passed else r.status
                detail = f" -- {r.message}" if r.message else ""
                print(f"  {tag:16s} {r.name} ({r.elapsed_s*1000:.0f}ms){detail}")

    print(f"\nSUMMARY: {passed}/{len(results)} passed, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "compiler": args.compiler,
            "compiler_bin": compiler_bin,
            "linker_flags": args.linker_flag,
            "verify_elf": args.verify_elf,
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "elapsed_s": round(total_s, 3),
            "categories": {
                cat: {
                    "passed": sum(1 for x in items if x.passed),
                    "total": len(items),
                }
                for cat, items in sorted(by_cat.items())
            },
            "tests": [
                {
                    "name": r.name,
                    "category": r.category,
                    "kind": r.kind,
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
