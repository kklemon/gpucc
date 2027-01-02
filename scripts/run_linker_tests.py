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
ET_REL = 1
ET_EXEC = 2
ET_DYN = 3
EM_X86_64 = 62
PT_LOAD = 1
PT_DYNAMIC = 2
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

    expect_et_rel = bool(elf_checks.get("expect_et_rel"))
    if expect_et_rel:
        if e_type != ET_REL:
            errors.append(f"e_type={e_type} (expected ET_REL=1)")
        if e_phnum != 0:
            errors.append(f"ET_REL object unexpectedly has e_phnum={e_phnum} program headers")
    else:
        if e_type not in (ET_EXEC, ET_DYN):
            errors.append(f"e_type={e_type} (expected ET_EXEC=2 or ET_DYN=3)")
        if elf_checks.get("require_et_exec") and e_type != ET_EXEC:
            errors.append(f"e_type={e_type} (expected ET_EXEC=2)")
        if elf_checks.get("require_et_dyn") and e_type != ET_DYN:
            errors.append(f"e_type={e_type} (expected ET_DYN=3)")

    # Parse program headers
    pt_loads: List[Tuple[int, int, int, int, int, int]] = []
    has_interp = False
    has_dynamic = False
    entry_in_exec_load = False

    if not expect_et_rel:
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
                elif p_type == PT_DYNAMIC:
                    has_dynamic = True
                elif p_type == PT_GNU_STACK:
                    if p_flags & PF_X:
                        errors.append(f"PT_GNU_STACK is executable (p_flags=0x{p_flags:x})")

        if not pt_loads:
            errors.append("no PT_LOAD segments found")
        is_shared_lib = bool(elf_checks.get("is_shared_lib")) or (e_type == ET_DYN and not has_interp)
        if not entry_in_exec_load and not (is_shared_lib and e_entry == 0):
            errors.append(f"e_entry=0x{e_entry:x} is not inside any executable (PF_X) PT_LOAD segment")
        if elf_checks.get("require_no_interp") and has_interp:
            errors.append("PT_INTERP present in binary expected to be static/freestanding/shared")
        if elf_checks.get("require_interp") and not has_interp:
            errors.append("PT_INTERP missing in binary expected to be a dynamic/PIE executable")
        if elf_checks.get("require_dynamic") and not has_dynamic:
            errors.append("PT_DYNAMIC missing in binary expected to be dynamically linked / shared")

        # Check non-overlapping PT_LOAD virtual address ranges
        sorted_loads = sorted(pt_loads, key=lambda s: s[2])
        if elf_checks.get("require_first_load_vaddr_zero") and sorted_loads:
            if sorted_loads[0][2] != 0:
                errors.append(
                    f"first PT_LOAD p_vaddr=0x{sorted_loads[0][2]:x} (expected 0 for PIE/ET_DYN)"
                )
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
    rela_sections_found: List[str] = []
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
                rela_sections_found.append(name or f"sh[{i}]")
                if expect_et_rel:
                    continue
                if elf_checks.get("forbid_static_rela"):
                    unexpected_rela.append(name or f"sh[{i}]")
                elif name not in ALLOWED_EXEC_RELA_SECTIONS:
                    unexpected_rela.append(name or f"sh[{i}]")

    if expect_et_rel and not rela_sections_found:
        errors.append("ET_REL output missing expected SHT_RELA/SHT_REL relocation sections")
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


def is_gpu_ld_active(compiler: str, linker_flags: List[str]) -> bool:
    return compiler in ("gpucc", "gpucc-client") and any(
        f == "--gpu-ld" or f.startswith("--gpu-ld=") for f in linker_flags
    )


def build_compiler_prefix(
    compiler: str,
    compiler_bin: str,
    daemon_sock: Optional[str],
    timeout_s: float,
    linker_flags: Optional[List[str]] = None,
) -> Tuple[List[str], Dict[str, str]]:
    env = os.environ.copy()
    cmd = [compiler_bin]
    if compiler == "gpucc-client":
        if daemon_sock:
            cmd += ["--daemon-sock", daemon_sock]
            env["GPUCC_DAEMON_SOCK"] = daemon_sock
        env["GPUCC_TIMEOUT_MS"] = str(max(2000, int(timeout_s * 1000)))
    if linker_flags and is_gpu_ld_active(compiler, linker_flags):
        env["GPUCC_STRICT_GPU_LD"] = "1"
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
        cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s, linker_flags)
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
            env["GPUCC_STRICT_GPU_LD"] = "1"
            cmd = [direct_gpucc_bin] + list(linker_flags)
            if "--gpu-ld" not in cmd:
                cmd.append("--gpu-ld")
            return cmd, env
        cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s, linker_flags)
        cmd += list(linker_flags)
        if compiler in ("gpucc", "gpucc-client") and "--gpu-ld" not in cmd and "--host-ld" not in cmd:
            cmd.append("--gpu-ld")
            env["GPUCC_STRICT_GPU_LD"] = "1"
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


def _parse_readelf_dynsyms(path: Path, timeout_s: float) -> Tuple[bool, Dict[str, Dict[str, str]], str]:
    rc, out, err, to, _ = run_cmd(["readelf", "--dyn-syms", "-W", str(path)], str(path.parent), timeout_s)
    if to or rc != 0:
        return False, {}, f"readelf --dyn-syms failed (rc={rc}): {(err or out)[-300:]}"
    syms: Dict[str, Dict[str, str]] = {}
    for line in out.splitlines():
        parts = line.split()
        # Format: Num: Value Size Type Bind Vis Ndx Name
        if len(parts) >= 8 and parts[0].endswith(":"):
            raw_name = parts[7]
            base_name = raw_name.split("@", 1)[0]
            syms[base_name] = {
                "type": parts[3],
                "bind": parts[4],
                "vis": parts[5],
                "ndx": parts[6],
                "raw": raw_name,
            }
    return True, syms, out


def _readelf_dynamic(path: Path, timeout_s: float) -> Tuple[bool, str, str]:
    rc, out, err, to, _ = run_cmd(["readelf", "-d", "-W", str(path)], str(path.parent), timeout_s)
    if to or rc != 0:
        return False, "", f"readelf -d failed (rc={rc}): {(err or out)[-300:]}"
    return True, out, ""


def run_shared_pie_reloc_tests(
    tests_dir: Path,
    compiler: str,
    compiler_bin: str,
    linker_flags: List[str],
    verify_elf: bool,
    timeout_s: float,
    daemon_sock: Optional[str],
    keep_tmp: bool,
    jobs: int,
    name_filter: Optional[str] = None,
) -> List[TestResult]:
    """
    Shared library (-fPIC -shared ET_DYN), PIE (-fPIE -pie), and relocatable (-r ET_REL)
    conformance suite under tests/linker/shared_pie_reloc/.
    """
    fixtures_root = tests_dir / "shared_pie_reloc"
    gcc_bin = shutil.which("gcc") or "gcc"

    direct_gpucc_bin = compiler_bin
    if compiler == "gpucc-client":
        cand = Path(compiler_bin).parent / "gpucc"
        if cand.exists():
            direct_gpucc_bin = str(cand)

    def make_cc_cmd(
        for_link: bool = False,
        force_gpu_82sm: bool = False,
        use_gcc: bool = False,
    ) -> Tuple[List[str], Dict[str, str]]:
        if use_gcc:
            return [gcc_bin], os.environ.copy()
        if force_gpu_82sm and compiler in ("gpucc", "gpucc-client"):
            env = os.environ.copy()
            env["GPUCC_FORCE_GPU_USER_LD"] = "1"
            env["GPUCC_STRICT_GPU_LD"] = "1"
            cmd = [direct_gpucc_bin]
            if for_link:
                cmd += list(linker_flags)
                if "--gpu-ld" not in cmd:
                    cmd.append("--gpu-ld")
            return cmd, env
        cmd, env = build_compiler_prefix(compiler, compiler_bin, daemon_sock, timeout_s, linker_flags)
        if for_link:
            cmd += list(linker_flags)
        return cmd, env

    def step_cmd(
        cmd: List[str],
        cwd: Path,
        env: Dict[str, str],
        label: str,
    ) -> Optional[Tuple[str, str]]:
        rc, out, err, to, _ = run_cmd(cmd, str(cwd), timeout_s, env=env)
        combined = out + "\n" + err
        if to:
            return (f"{label}_TIMEOUT", f"{label} timed out after {timeout_s}s: {' '.join(cmd)}")
        crash = has_crash(rc, combined)
        if crash:
            return ("CRASH", f"{label} crashed ({crash}): {combined.strip()[-400:]}")
        if rc != 0:
            return (f"{label}_FAIL", f"{label} failed (rc={rc}): {combined.strip()[-500:]}")
        return None

    def copy_fixture(subdir: str) -> Path:
        src_dir = fixtures_root / subdir
        tmp_root = Path(tempfile.mkdtemp(prefix=f"gpucc_ltest_spr_{subdir}_"))
        for src in src_dir.rglob("*"):
            rel = src.relative_to(src_dir)
            dst = tmp_root / rel
            if src.is_dir():
                dst.mkdir(parents=True, exist_ok=True)
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        return tmp_root

    def _run_01_shared_basic(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("01_shared_basic_gnu_hash")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)
            for src, obj in [("calc_a.c", "calc_a.o"), ("calc_b.c", "calc_b.o")]:
                err = step_cmd(cc + ["-fPIC", "-c", src, "-o", obj], tmp, env, "COMPILE")
                if err:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            so_path = tmp / "libcalc.so"
            err = step_cmd(ld + ["-shared", "calc_a.o", "calc_b.o", "-o", str(so_path)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_elf, elf_errs = verify_elf_binary(
                so_path,
                {
                    "require_et_dyn": True,
                    "require_no_interp": True,
                    "is_shared_lib": True,
                    "require_dynamic": True,
                    "section_present": [".dynsym", ".gnu.hash"],
                },
            )
            if not ok_elf:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            ok_d, dyn_out, d_err = _readelf_dynamic(so_path, timeout_s)
            if not ok_d or "GNU_HASH" not in dyn_out:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  d_err or "DT_GNU_HASH missing from libcalc.so")

            ok_s, syms, s_out = _parse_readelf_dynsyms(so_path, timeout_s)
            if not ok_s:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYNSYM_FAIL", time.perf_counter() - t0, s_out)
            for sym in ("calc_add", "calc_mul_offset", "g_calc_bias", "g_calc_tag"):
                if sym not in syms or syms[sym]["ndx"] == "UND":
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYNSYM_FAIL", time.perf_counter() - t0,
                                      f"expected exported symbol {sym!r} in libcalc.so .dynsym")

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(ld + ["main.o", f"-L{tmp}", "-lcalc", "-Wl,-rpath,$ORIGIN", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(app, {"require_interp": True, "require_dynamic": True})
                if not ok_elf:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != "tag=libcalc-v1 add=47 mul=47\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_02_soname_rpath_origin(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("02_shared_soname_and_rpath_origin")
        try:
            sublib = tmp / "sublib"
            sublib.mkdir(exist_ok=True)
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            err = step_cmd(cc + ["-fPIC", "-c", "ver.c", "-o", "ver.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            so_real = sublib / "libver.so.1.2.3"
            err = step_cmd(
                ld + ["-shared", "-Wl,-soname,libver.so.1", "ver.o", "-o", str(so_real)],
                tmp, lenv, "LINK",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            os.symlink("libver.so.1.2.3", sublib / "libver.so.1")
            os.symlink("libver.so.1", sublib / "libver.so")

            ok_elf, elf_errs = verify_elf_binary(
                so_real, {"require_et_dyn": True, "require_no_interp": True, "is_shared_lib": True, "require_dynamic": True}
            )
            if not ok_elf:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            ok_d, so_dyn, d_err = _readelf_dynamic(so_real, timeout_s)
            if not ok_d or "[libver.so.1]" not in so_dyn or "SONAME" not in so_dyn:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  d_err or f"DT_SONAME libver.so.1 missing:\n{so_dyn[-300:]}")

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(
                ld + ["main.o", f"-L{sublib}", "-lver", "-Wl,-rpath,$ORIGIN/sublib", "-o", str(app)],
                tmp, lenv, "LINK",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_ad, app_dyn, ad_err = _readelf_dynamic(app, timeout_s)
            if not ok_ad or "[libver.so.1]" not in app_dyn:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  ad_err or f"DT_NEEDED libver.so.1 missing:\n{app_dyn[-300:]}")
            if "$ORIGIN/sublib" not in app_dyn or ("RUNPATH" not in app_dyn and "RPATH" not in app_dyn):
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  f"DT_RUNPATH/DT_RPATH $ORIGIN/sublib missing:\n{app_dyn[-300:]}")

            clean_env = os.environ.copy()
            clean_env.pop("LD_LIBRARY_PATH", None)
            rc, out, rerr, to, _ = run_cmd([str(app)], "/tmp", timeout_s, env=clean_env)
            if to or rc != 0 or out != "ver=1 val=47\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"run from /tmp without LD_LIBRARY_PATH failed: rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_03_visibility(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("03_shared_visibility_hidden_protected")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            err = step_cmd(cc + ["-fPIC", "-c", "vis_a.c", "-o", "vis_a.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            err = step_cmd(cc + ["-fPIC", "-fvisibility=hidden", "-c", "vis_b.c", "-o", "vis_b.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            so_path = tmp / "libvis.so"
            err = step_cmd(ld + ["-shared", "vis_a.o", "vis_b.o", "-o", str(so_path)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_elf, elf_errs = verify_elf_binary(
                so_path, {"require_et_dyn": True, "require_no_interp": True, "is_shared_lib": True, "require_dynamic": True}
            )
            if not ok_elf:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            ok_s, syms, s_out = _parse_readelf_dynsyms(so_path, timeout_s)
            if not ok_s:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYNSYM_FAIL", time.perf_counter() - t0, s_out)

            for hidden_sym in ("vis_hidden_fn", "vis_hidden_var", "vis_b_internal_fn", "vis_b_internal_var"):
                if hidden_sym in syms:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "VISIBILITY_FAIL", time.perf_counter() - t0,
                                      f"hidden symbol {hidden_sym!r} leaked into .dynsym")
            for def_sym in ("vis_default_fn", "vis_b_exported_fn"):
                if def_sym not in syms or syms[def_sym]["vis"] != "DEFAULT":
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "VISIBILITY_FAIL", time.perf_counter() - t0,
                                      f"expected {def_sym!r} to have DEFAULT visibility in .dynsym, got {syms.get(def_sym)}")
            if "vis_protected_fn" not in syms or syms["vis_protected_fn"]["vis"] != "PROTECTED":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "VISIBILITY_FAIL", time.perf_counter() - t0,
                                  f"expected 'vis_protected_fn' to have PROTECTED visibility in .dynsym, got {syms.get('vis_protected_fn')}")

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(ld + ["main.o", f"-L{tmp}", "-lvis", "-Wl,-rpath,$ORIGIN", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != "def=84 prot=11 exp=20\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_04_ctor_dtor(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("04_shared_ctor_dtor_priority")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            err = step_cmd(cc + ["-fPIC", "-c", "life.c", "-o", "life.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            so_path = tmp / "liblife.so"
            err = step_cmd(ld + ["-shared", "life.o", "-o", str(so_path)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(
                    so_path,
                    {
                        "require_et_dyn": True,
                        "require_no_interp": True,
                        "is_shared_lib": True,
                        "section_present": [".init_array", ".fini_array"],
                    },
                )
                if not ok_elf:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(ld + ["main.o", f"-L{tmp}", "-llife", "-Wl,-rpath,$ORIGIN", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            expected_out = "CTOR105\nCTOR205\nCTOR_DEF\nMAIN:123\nDTOR_DEF:123\n"
            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != expected_out:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} expected={expected_out!r} got={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_05_dlopen_rdynamic(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("05_shared_dlopen_dlsym_rdynamic")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            err = step_cmd(cc + ["-fPIC", "-c", "plug.c", "-o", "plug.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            so_path = tmp / "libplug.so"
            err = step_cmd(ld + ["-shared", "plug.o", "-o", str(so_path)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_elf, elf_errs = verify_elf_binary(
                so_path, {"require_et_dyn": True, "require_no_interp": True, "is_shared_lib": True, "section_present": [".gnu.hash"]}
            )
            if not ok_elf:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(ld + ["-rdynamic", "main.o", "-ldl", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_s, app_syms, s_out = _parse_readelf_dynsyms(app, timeout_s)
            if not ok_s or "host_service_fn" not in app_syms:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYNSYM_FAIL", time.perf_counter() - t0,
                                  f"-rdynamic app missing host_service_fn in .dynsym: {s_out[-300:]}")

            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != "meta=42:gpucc-plug:7 res=20,20,7,42\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_06_data_relocs_interposition(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("06_shared_data_relocs_and_interposition")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            err = step_cmd(cc + ["-fPIC", "-c", "interp.c", "-o", "interp.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            so_path = tmp / "libinterp.so"
            err = step_cmd(ld + ["-shared", "interp.o", "-o", str(so_path)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(
                    so_path, {"require_et_dyn": True, "require_no_interp": True, "is_shared_lib": True, "require_dynamic": True}
                )
                if not ok_elf:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            rc_r, out_r, err_r, _, _ = run_cmd(["readelf", "-r", "-W", str(so_path)], str(tmp), timeout_s)
            if rc_r != 0 or "R_X86_64_RELATIVE" not in out_r:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RELOC_VERIFY_FAIL", time.perf_counter() - t0,
                                  f"expected R_X86_64_RELATIVE in libinterp.so: {(err_r or out_r)[-300:]}")

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(ld + ["main.o", f"-L{tmp}", "-linterp", "-Wl,-rpath,$ORIGIN", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != "ops=ops-vtable:11:20 tags=alpha:beta both=120\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_07_chained_dag_as_needed(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("07_shared_chained_dag_and_as_needed")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            for src, obj in [("low.c", "low.o"), ("high.c", "high.o"), ("unused.c", "unused.o")]:
                err = step_cmd(cc + ["-fPIC", "-c", src, "-o", obj], tmp, env, "COMPILE")
                if err:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            err = step_cmd(ld + ["-shared", "low.o", "-o", "liblow.so"], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            err = step_cmd(ld + ["-shared", "unused.o", "-o", "libunused.so"], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            err = step_cmd(
                ld + ["-shared", "high.o", f"-L{tmp}", "-llow", "-Wl,-rpath,$ORIGIN", "-o", "libhigh.so"],
                tmp, lenv, "LINK",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            err = step_cmd(cc + ["-c", "main.c", "-o", "main.o"], tmp, env, "COMPILE")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app"
            err = step_cmd(
                ld + ["main.o", f"-L{tmp}", "-Wl,--as-needed", "-lhigh", "-lunused", "-Wl,--no-as-needed",
                      "-Wl,-rpath,$ORIGIN", "-o", str(app)],
                tmp, lenv, "LINK",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_hd, high_dyn, hd_err = _readelf_dynamic(tmp / "libhigh.so", timeout_s)
            if not ok_hd or "[liblow.so]" not in high_dyn:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  hd_err or f"libhigh.so missing DT_NEEDED liblow.so:\n{high_dyn[-300:]}")

            ok_ad, app_dyn, ad_err = _readelf_dynamic(app, timeout_s)
            if not ok_ad or "[libhigh.so]" not in app_dyn:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "DYN_VERIFY_FAIL", time.perf_counter() - t0,
                                  ad_err or f"app missing DT_NEEDED libhigh.so:\n{app_dyn[-300:]}")
            if "libunused.so" in app_dyn:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "AS_NEEDED_FAIL", time.perf_counter() - t0,
                                  f"unused libunused.so was NOT omitted by --as-needed:\n{app_dyn[-300:]}")

            clean_env = os.environ.copy()
            clean_env.pop("LD_LIBRARY_PATH", None)
            rc, out, rerr, to, _ = run_cmd([str(app)], "/tmp", timeout_s, env=clean_env)
            if to or rc != 0 or out != "dag=136\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_08_cross_compiler_abi(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("08_shared_cross_compiler_gcc_abi")
        try:
            t_cc, t_env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            t_ld, t_lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)
            g_cc, g_env = make_cc_cmd(use_gcc=True)
            expected = "vec=7.5,11.0,14.5 var=55 cb=120\n"

            # Direction A: target builds libtarget.so -> gcc builds app_gcc
            err = step_cmd(t_cc + ["-fPIC", "-c", "abi_lib.c", "-o", "t_abi.o"], tmp, t_env, "COMPILE_A")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            err = step_cmd(t_ld + ["-shared", "t_abi.o", "-o", "libtarget.so"], tmp, t_lenv, "LINK_SO_A")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(
                    tmp / "libtarget.so", {"require_et_dyn": True, "require_no_interp": True, "is_shared_lib": True}
                )
                if not ok_elf:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            app_gcc = tmp / "app_gcc"
            err = step_cmd(
                g_cc + ["abi_driver.c", f"-L{tmp}", "-ltarget", "-Wl,-rpath,$ORIGIN", "-o", str(app_gcc)],
                tmp, g_env, "GCC_APP_A",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            rc, out, rerr, to, _ = run_cmd([str(app_gcc)], str(tmp), timeout_s)
            if to or rc != 0 or out != expected:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_A_FAIL", time.perf_counter() - t0,
                                  f"app_gcc rc={rc} stdout={out!r} stderr={rerr!r}")

            # Direction B: gcc builds libgccabi.so -> target builds app_target
            err = step_cmd(g_cc + ["-fPIC", "-shared", "abi_lib.c", "-o", "libgccabi.so"], tmp, g_env, "GCC_SO_B")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            err = step_cmd(t_cc + ["-c", "abi_driver.c", "-o", "t_drv.o"], tmp, t_env, "COMPILE_B")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app_tgt = tmp / "app_target"
            err = step_cmd(
                t_ld + ["t_drv.o", f"-L{tmp}", "-lgccabi", "-Wl,-rpath,$ORIGIN", "-o", str(app_tgt)],
                tmp, t_lenv, "LINK_APP_B",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            rc, out, rerr, to, _ = run_cmd([str(app_tgt)], str(tmp), timeout_s)
            if to or rc != 0 or out != expected:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_B_FAIL", time.perf_counter() - t0,
                                  f"app_target rc={rc} stdout={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_09_pie_aslr_tls_ctors(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("09_pie_executable_aslr_tls_ctors")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            for src, obj in [("pie_main.c", "pie_main.o"), ("pie_worker.c", "pie_worker.o")]:
                err = step_cmd(cc + ["-fPIE", "-c", src, "-o", obj], tmp, env, "COMPILE")
                if err:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])
            app = tmp / "app_pie"
            err = step_cmd(ld + ["-pie", "pie_main.o", "pie_worker.o", "-pthread", "-o", str(app)], tmp, lenv, "LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_elf, elf_errs = verify_elf_binary(
                app,
                {
                    "require_et_dyn": True,
                    "require_interp": True,
                    "require_dynamic": True,
                    "require_first_load_vaddr_zero": True,
                },
            )
            if not ok_elf:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            expected = "aslr=1 ctor=77 tls=152,262,42,0 sorted=alpha,bravo,charlie,delta\n"
            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != expected:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} expected={expected!r} got={out!r} stderr={rerr!r}")
            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _run_10_relocatable_r_partial_link(test_name: str, force_gpu_82sm: bool) -> TestResult:
        t0 = time.perf_counter()
        tmp = copy_fixture("10_relocatable_r_partial_link")
        try:
            cc, env = make_cc_cmd(for_link=False, force_gpu_82sm=force_gpu_82sm)
            ld, lenv = make_cc_cmd(for_link=True, force_gpu_82sm=force_gpu_82sm)

            for src, obj in [
                ("part_a.c", "part_a.o"),
                ("part_b.c", "part_b.o"),
                ("part_c.c", "part_c.o"),
                ("main.c", "main.o"),
            ]:
                err = step_cmd(cc + ["-gdwarf-4", "-O0", "-fcommon", "-c", src, "-o", obj], tmp, env, "COMPILE")
                if err:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            combined_o = tmp / "combined.o"
            err = step_cmd(
                ld + ["-r", "part_a.o", "part_b.o", "part_c.o", "-o", str(combined_o)],
                tmp, lenv, "PARTIAL_LINK",
            )
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            ok_rel, rel_errs = verify_elf_binary(combined_o, {"expect_et_rel": True})
            if not ok_rel:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(rel_errs))

            app = tmp / "app"
            err = step_cmd(ld + [str(combined_o), "main.o", "-o", str(app)], tmp, lenv, "FINAL_LINK")
            if err:
                return TestResult(test_name, "shared_pie_reloc", "positive", False, err[0], time.perf_counter() - t0, err[1])

            if verify_elf:
                ok_elf, elf_errs = verify_elf_binary(app, {"section_present": [".debug_info", ".debug_line"]})
                if not ok_elf:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ELF_VERIFY_FAIL", time.perf_counter() - t0, "; ".join(elf_errs))

            rc, out, rerr, to, _ = run_cmd([str(app)], str(tmp), timeout_s)
            if to or rc != 0 or out != "reloc=17,30\n":
                return TestResult(test_name, "shared_pie_reloc", "positive", False, "RUN_FAIL", time.perf_counter() - t0,
                                  f"rc={rc} stdout={out!r} stderr={rerr!r}")

            if shutil.which("nm") and shutil.which("addr2line"):
                nm_rc, nm_out, _, _, _ = run_cmd(["nm", str(app)], str(tmp), timeout_s)
                m = re.search(r"([0-9a-f]+)\s+T\s+part_b_fn\b", nm_out)
                if nm_rc != 0 or not m:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "SYMTAB_FAIL", time.perf_counter() - t0,
                                      f"nm missing part_b_fn: {nm_out[-300:]}")
                a_rc, a_out, a_err, _, _ = run_cmd(
                    ["addr2line", "-f", "-e", str(app), "0x" + m.group(1)], str(tmp), timeout_s
                )
                if a_rc != 0 or "part_b_fn" not in a_out or "part_b.c:" not in a_out:
                    return TestResult(test_name, "shared_pie_reloc", "positive", False, "ADDR2LINE_FAIL", time.perf_counter() - t0,
                                      f"addr2line failed: out={a_out!r} err={a_err!r}")

            return TestResult(test_name, "shared_pie_reloc", "positive", True, "PASS", time.perf_counter() - t0)
        finally:
            if not keep_tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    cases: List[Tuple[str, Any, bool]] = [
        ("shared_pie_reloc/01_shared_basic_gnu_hash", _run_01_shared_basic, False),
        ("shared_pie_reloc/02_shared_soname_and_rpath_origin", _run_02_soname_rpath_origin, False),
        ("shared_pie_reloc/03_shared_visibility_hidden_protected", _run_03_visibility, False),
        ("shared_pie_reloc/04_shared_ctor_dtor_priority", _run_04_ctor_dtor, False),
        ("shared_pie_reloc/05_shared_dlopen_dlsym_rdynamic", _run_05_dlopen_rdynamic, False),
        ("shared_pie_reloc/06_shared_data_relocs_and_interposition", _run_06_data_relocs_interposition, False),
        ("shared_pie_reloc/07_shared_chained_dag_and_as_needed", _run_07_chained_dag_as_needed, False),
        ("shared_pie_reloc/08_shared_cross_compiler_gcc_abi", _run_08_cross_compiler_abi, False),
        ("shared_pie_reloc/09_pie_executable_aslr_tls_ctors", _run_09_pie_aslr_tls_ctors, False),
        ("shared_pie_reloc/10_relocatable_r_partial_link", _run_10_relocatable_r_partial_link, False),
    ]
    if compiler in ("gpucc", "gpucc-client"):
        cases.extend([
            ("shared_pie_reloc/01_shared_basic_gnu_hash_gpu_82sm", _run_01_shared_basic, True),
            ("shared_pie_reloc/03_shared_visibility_hidden_protected_gpu_82sm", _run_03_visibility, True),
            ("shared_pie_reloc/06_shared_data_relocs_and_interposition_gpu_82sm", _run_06_data_relocs_interposition, True),
            ("shared_pie_reloc/09_pie_executable_aslr_tls_ctors_gpu_82sm", _run_09_pie_aslr_tls_ctors, True),
            ("shared_pie_reloc/10_relocatable_r_partial_link_gpu_82sm", _run_10_relocatable_r_partial_link, True),
        ])

    if name_filter:
        cases = [c for c in cases if name_filter in c[0]]
    if not cases:
        return []

    results: List[TestResult] = []
    max_workers = max(1, min(jobs, len(cases)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fn, cname, force_gpu) for cname, fn, force_gpu in cases]
        for fut in concurrent.futures.as_completed(futs):
            results.append(fut.result())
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
    include_spr = (not cats or "shared_pie_reloc" in cats)
    if not test_dirs and not include_dwarf and not include_spr:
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

        if include_spr:
            spr_res = run_shared_pie_reloc_tests(
                Path(args.tests_dir),
                args.compiler,
                compiler_bin,
                args.linker_flag,
                args.verify_elf,
                args.timeout,
                daemon_sock,
                args.keep_tmp,
                args.jobs,
                name_filter=args.filter,
            )
            results.extend(spr_res)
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
