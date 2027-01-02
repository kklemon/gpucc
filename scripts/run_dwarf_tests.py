#!/usr/bin/env python3
"""
End-to-End DWARF Conformance, GDB, Addr2line, Strip/Cache & Profiling Test Suite.

Validates DWARF debug info generation and linking across gcc, clang, gpucc,
and gpucc-client over 7 dimensions:
  1. structural        - readelf --debug-dump=info,abbrev,decodedline,aranges,frames
                         (zero warnings/errors, required tags/attrs, line tables)
  2. flags_strip_cache - -g0, -g -g0, -g1/-gline-tables-only, -Wl,-S/--strip-debug,
                         -s/--strip-all, and daemon .gtup cache debug-level isolation
  3. compare_debug     - -fcompare-debug bit-identical .text bytes (no -g vs -g)
  4. addr2line         - Multi-TU, header, #line, static-name collision, &&label,
                         __builtin_return_address(0) (+ GPUCC_FORCE_GPU_USER_LD=1)
  5. gdb               - Headless gdb -nx -batch: breakpoints, multi-TU backtraces,
                         args/locals/structs/unions/bitfields/enums/globals/statics,
                         next/step/finish stepping
  6. types             - Exhaustive C type system via readelf + gdb ptype/print
  7. profiling         - 2,000 Hz ITIMER_PROF/SIGPROF REG_RIP statistical source-line
                         profiling (in-process + LD_PRELOAD) + objdump -d -S

Pure Python 3 stdlib, zero external dependencies.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DWARF_TESTS_DIR = REPO_ROOT / "tests" / "dwarf"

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

LINE_DIRECTIVE_RE = re.compile(r'^\s*#\s*line\s+(\d+)\s+"([^"]+)"')
LINE_MARK_RE = re.compile(r"/\*\s*LINE_MARK:\s*([A-Za-z0-9_]+)\s*\*/")
READELF_SEC_RE = re.compile(
    r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-fA-F]+)\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\b"
)


@dataclass
class RunConfig:
    compiler: str
    compiler_bin: str
    opt_levels: List[str]
    verify: bool
    timeout: float
    daemon_sock: Optional[str]
    keep_tmp: bool
    verbose: bool
    preload_so: Optional[Path] = None


@dataclass
class TestResult:
    name: str
    category: str
    passed: bool
    status: str
    elapsed_s: float
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)


def is_gpucc(compiler: str) -> bool:
    return compiler in ("gpucc", "gpucc-client")


def default_compiler_bin(compiler: str) -> str:
    if compiler in ("gcc", "clang"):
        return shutil.which(compiler) or compiler
    if compiler in ("gpucc", "gpucc-client"):
        local_bin = REPO_ROOT / "build" / compiler
        if local_bin.exists():
            return str(local_bin)
        fallback = Path("/root/gpucc/build") / compiler
        if fallback.exists():
            return str(fallback)
        return str(local_bin)
    raise ValueError(f"Unsupported compiler: {compiler}")


def normalize_opt_flag(raw: str) -> str:
    s = raw.strip()
    if not s:
        raise ValueError("Empty optimization level")
    if s.startswith("-O"):
        lvl = s[2:]
    elif s.startswith(("O", "o")):
        lvl = s[1:]
    elif s in ("0", "1", "2", "3", "s", "g", "z", "fast"):
        lvl = s
    else:
        raise ValueError(f"Invalid optimization level: {raw!r}")
    if lvl not in ("0", "1", "2", "3", "s", "g", "z", "fast"):
        raise ValueError(f"Unsupported optimization level: {raw!r}")
    return f"-O{lvl}"


def opt_label(opt_flag: str) -> str:
    return opt_flag[1:] if opt_flag.startswith("-") else opt_flag


def parse_opt_levels(csv_str: str) -> List[str]:
    out: List[str] = []
    for part in csv_str.split(","):
        p = part.strip()
        if not p:
            continue
        fl = normalize_opt_flag(p)
        if fl not in out:
            out.append(fl)
    if not out:
        raise ValueError("At least one optimization level must be provided")
    return out


def parse_line_marks(path: Path) -> Dict[str, Tuple[str, int]]:
    """Parse /* LINE_MARK: NAME */ comments respecting #line directives."""
    marks: Dict[str, Tuple[str, int]] = {}
    cur_file = path.name
    cur_line = 0
    for raw in path.read_text(encoding="utf-8").splitlines():
        cur_line += 1
        m_dir = LINE_DIRECTIVE_RE.match(raw)
        if m_dir:
            # #line N "file" sets the logical line number of the NEXT line to N
            cur_line = int(m_dir.group(1)) - 1
            cur_file = Path(m_dir.group(2)).name
            continue
        m_mark = LINE_MARK_RE.search(raw)
        if m_mark:
            marks[m_mark.group(1)] = (cur_file, cur_line)
    return marks


def load_all_line_marks() -> Dict[str, Tuple[str, int]]:
    all_marks: Dict[str, Tuple[str, int]] = {}
    for p in sorted(DWARF_TESTS_DIR.rglob("*.[ch]")):
        all_marks.update(parse_line_marks(p))
    return all_marks


def run_cmd(
    cmd: Sequence[str],
    cwd: str,
    timeout: float,
    env: Optional[Dict[str, str]] = None,
    stdin_data: Optional[str] = None,
) -> Tuple[int, str, str, bool, float]:
    """Run subprocess in its own process group; SIGKILL group on timeout."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        list(cmd),
        stdin=subprocess.PIPE if stdin_data is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        start_new_session=True,
    )
    timed_out = False
    try:
        in_b = stdin_data.encode("utf-8") if stdin_data is not None else None
        out_b, err_b = proc.communicate(input=in_b, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out_b, err_b = proc.communicate(timeout=2.0)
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


def has_crash(rc: int, combined: str) -> Optional[str]:
    if rc < 0 or rc in CRASH_EXIT_CODES:
        return f"crash exit code {rc}"
    for marker in CRASH_MARKERS:
        if marker in combined:
            return f"crash marker {marker!r}"
    return None


def build_compile_cmd(
    cfg: RunConfig,
    sources: Sequence[Path],
    out_path: Path,
    opt_flag: str = "-O0",
    extra_flags: Optional[Sequence[str]] = None,
    compile_only: bool = False,
    verify_elf: bool = False,
) -> List[str]:
    cmd: List[str] = [cfg.compiler_bin]
    if cfg.compiler == "gpucc-client" and cfg.daemon_sock:
        cmd.extend(["--daemon-sock", cfg.daemon_sock])
    if is_gpucc(cfg.compiler):
        if cfg.verify:
            cmd.append("--verify")
        elif verify_elf:
            cmd.append("--verify-elf")
    cmd.append(opt_flag)
    cmd.extend(["-I", str(DWARF_TESTS_DIR)])
    if extra_flags:
        cmd.extend(extra_flags)
    if compile_only:
        cmd.append("-c")
    cmd.extend(str(s) for s in sources)
    cmd.extend(["-o", str(out_path)])
    return cmd


def compile_target(
    cfg: RunConfig,
    work_dir: Path,
    sources: Sequence[Path],
    out_path: Path,
    opt_flag: str = "-O0",
    extra_flags: Optional[Sequence[str]] = None,
    compile_only: bool = False,
    verify_elf: bool = False,
    env: Optional[Dict[str, str]] = None,
) -> Optional[str]:
    """Compile target; returns None on success or an error string on failure."""
    cmd = build_compile_cmd(
        cfg,
        sources,
        out_path,
        opt_flag=opt_flag,
        extra_flags=extra_flags,
        compile_only=compile_only,
        verify_elf=verify_elf,
    )
    rc, out, err, timed_out, _ = run_cmd(cmd, str(work_dir), cfg.timeout, env=env)
    if timed_out:
        return f"compile timeout ({cfg.timeout}s): {' '.join(cmd)}"
    crash = has_crash(rc, out + "\n" + err)
    if crash:
        return f"compiler {crash}: {(err or out).strip()[:300]}"
    if rc != 0:
        return f"compile failed (rc={rc}): {(err or out).strip()[:350]}"
    if not out_path.is_file():
        return f"compiler exited 0 but did not produce {out_path}"
    return None


def get_elf_sections(path: Path, cwd: Path, timeout: float) -> Tuple[Optional[Dict[str, Tuple[int, int]]], Optional[str]]:
    rc, out, err, timed_out, _ = run_cmd(["readelf", "-SW", str(path)], str(cwd), timeout)
    if timed_out or rc != 0:
        return None, f"readelf -SW failed (rc={rc}): {err.strip()[:200]}"
    secs: Dict[str, Tuple[int, int]] = {}
    for line in out.splitlines():
        m = READELF_SEC_RE.match(line)
        if m:
            secs[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16))
    return secs, None


def get_debug_sections(secs: Dict[str, Tuple[int, int]]) -> Dict[str, Tuple[int, int]]:
    return {k: v for k, v in secs.items() if k.startswith(".debug_")}


def run_readelf_dwarf(
    path: Path,
    cwd: Path,
    timeout: float,
    sections: str = "info,abbrev,decodedline,aranges,frames",
) -> Tuple[Optional[str], Optional[str]]:
    """Run readelf --debug-dump=... and enforce rc==0 and ZERO warnings/errors."""
    rc, out, err, timed_out, _ = run_cmd(
        ["readelf", f"--debug-dump={sections}", str(path)],
        str(cwd),
        timeout,
    )
    if timed_out:
        return None, "readelf timed out"
    if rc != 0:
        return None, f"readelf failed (rc={rc}): {err.strip()[:300]}"
    bad_lines = [
        line.strip()
        for line in (err + "\n" + out).splitlines()
        if "readelf: Warning:" in line or "readelf: Error:" in line
    ]
    if bad_lines:
        return None, f"readelf reported {len(bad_lines)} warning/error(s): {bad_lines[0][:240]}"
    return out, None


def parse_decoded_line_entries(readelf_out: str) -> List[Tuple[str, int, int]]:
    """Extract (filename_basename, line_num, addr_int) from readelf --debug-dump=decodedline."""
    entries: List[Tuple[str, int, int]] = []
    # Example lines from GNU readelf 2.42:
    # basic_single.c                                43              0x1149               x
    # /path/to/main_tu.c                            35              0x11c0       1       x
    # Note: line number can also be '-' for end-of-sequence entries; skip those.
    row_re = re.compile(r"^\s*(\S+)\s+(\d+)\s+0x([0-9a-fA-F]+)\b")
    in_decoded = False
    for line in readelf_out.splitlines():
        if (
            "Contents of the .debug_line section:" in line
            or "Decoded dump of debug contents of section .debug_line" in line
        ):
            in_decoded = True
            continue
        if in_decoded and (
            line.startswith("Contents of the ")
            or line.startswith("Decoded dump of ")
            or line.startswith("Raw dump of ")
        ):
            in_decoded = False
            continue
        if not in_decoded:
            continue
        m = row_re.match(line)
        if m:
            fname = Path(m.group(1)).name
            lno = int(m.group(2))
            addr = int(m.group(3), 16)
            if lno > 0:
                entries.append((fname, lno, addr))
    return entries


def run_addr2line(
    exe_path: Path,
    addrs: Sequence[int],
    cwd: Path,
    timeout: float,
) -> Tuple[Optional[List[Tuple[str, str, Optional[int]]]], Optional[str]]:
    """Batch-resolve hex addresses via `addr2line -f -e <exe>`."""
    if not addrs:
        return [], None
    stdin_payload = "\n".join(f"0x{a:x}" for a in addrs) + "\n"
    rc, out, err, timed_out, _ = run_cmd(
        ["addr2line", "-f", "-e", str(exe_path)],
        str(cwd),
        timeout,
        stdin_data=stdin_payload,
    )
    if timed_out or rc != 0:
        return None, f"addr2line failed (rc={rc}): {err.strip()[:250]}"
    lines = out.splitlines()
    if len(lines) < 2 * len(addrs):
        return None, f"addr2line returned {len(lines)} lines for {len(addrs)} addresses"
    results: List[Tuple[str, str, Optional[int]]] = []
    for i in range(len(addrs)):
        func = lines[2 * i].strip()
        loc = lines[2 * i + 1].strip()
        # Strip optional "(discriminator N)" suffix from GNU addr2line
        loc_clean = re.sub(r"\s+\(discriminator\s+\d+\)$", "", loc)
        if ":" in loc_clean:
            fpath, lstr = loc_clean.rsplit(":", 1)
            fname = Path(fpath).name if fpath != "??" else "??"
            try:
                lno: Optional[int] = int(lstr)
            except ValueError:
                lno = None
        else:
            fname = loc_clean
            lno = None
        results.append((func, fname, lno))
    return results, None


def extract_text_bytes(obj_path: Path, work_dir: Path, tag: str, timeout: float) -> Tuple[Optional[bytes], Optional[str]]:
    out_bin = work_dir / f"{tag}.text.bin"
    rc, _, err, timed_out, _ = run_cmd(
        ["objcopy", "-O", "binary", "--only-section=.text", str(obj_path), str(out_bin)],
        str(work_dir),
        timeout,
    )
    if timed_out or rc != 0:
        return None, f"objcopy .text extraction failed (rc={rc}): {err.strip()[:200]}"
    return out_bin.read_bytes(), None


def run_gdb_batch(
    exe_path: Path,
    commands: Sequence[str],
    cwd: Path,
    timeout: float,
) -> Tuple[Optional[str], Optional[str]]:
    cmd = ["gdb", "-nx", "-batch", "-ex", "set pagination off", "-ex", "set print pretty off"]
    for c in commands:
        cmd.extend(["-ex", c])
    cmd.append(str(exe_path))
    rc, out, err, timed_out, _ = run_cmd(cmd, str(cwd), timeout)
    if timed_out:
        return None, f"gdb timed out after {timeout}s"
    if rc != 0:
        return None, f"gdb exited rc={rc}: {(err or out).strip()[:350]}"
    return out + ("\n" + err if err else ""), None


# ===========================================================================
# Category 1: DWARF Structural & Binary Validity
# ===========================================================================

def test_structural_single_tu_obj(cfg: RunConfig, opt_flag: str, tmp: Path) -> Tuple[bool, str]:
    obj = tmp / "basic_single.o"
    err = compile_target(
        cfg,
        tmp,
        [DWARF_TESTS_DIR / "basic_single.c"],
        obj,
        opt_flag=opt_flag,
        extra_flags=["-g"],
        compile_only=True,
        verify_elf=True,
    )
    if err:
        return False, err

    dump, derr = run_readelf_dwarf(obj, tmp, cfg.timeout)
    if derr or dump is None:
        return False, derr or "empty readelf dump"

    for token in (
        "DW_TAG_compile_unit",
        "DW_TAG_subprogram",
        "DW_AT_name",
        "DW_AT_comp_dir",
        "DW_AT_stmt_list",
    ):
        if token not in dump:
            return False, f"missing {token} in readelf DWARF dump"

    entries = parse_decoded_line_entries(dump)
    matching = [e for e in entries if e[0] == "basic_single.c"]
    if len(matching) < 5:
        return False, f"expected >=5 decoded line entries for basic_single.c, got {len(matching)}"
    return True, f"{len(matching)} line entries"


def test_structural_multi_tu_exe(
    cfg: RunConfig,
    opt_flag: str,
    dbg_flags: Sequence[str],
    tmp: Path,
) -> Tuple[bool, str]:
    exe = tmp / "multi_tu_exe"
    sources = [
        DWARF_TESTS_DIR / "main_tu.c",
        DWARF_TESTS_DIR / "math_tu.c",
        DWARF_TESTS_DIR / "virtual_line.c",
    ]
    err = compile_target(
        cfg,
        tmp,
        sources,
        exe,
        opt_flag=opt_flag,
        extra_flags=list(dbg_flags),
        compile_only=False,
        verify_elf=True,
    )
    if err:
        return False, err

    # Verify binary executes cleanly
    rc, _, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"linked executable failed to run (rc={rc}, timeout={to}): {rerr[:200]}"

    dump, derr = run_readelf_dwarf(exe, tmp, cfg.timeout)
    if derr or dump is None:
        return False, derr or "empty readelf dump"

    is_clang_g1 = cfg.compiler == "clang" and any(f in ("-g1", "-gline-tables-only") for f in dbg_flags)
    required_tokens = ["DW_TAG_compile_unit", "DW_AT_name", "DW_AT_comp_dir", "DW_AT_stmt_list"]
    if not is_clang_g1:
        required_tokens.append("DW_TAG_subprogram")

    for token in required_tokens:
        if token not in dump:
            return False, f"missing {token} in readelf DWARF dump (flags={dbg_flags})"

    entries = parse_decoded_line_entries(dump)
    files_seen = {e[0] for e in entries}
    for expected_file in ("main_tu.c", "math_tu.c", "inline_hdr.h", "virtual_gen.c"):
        if expected_file not in files_seen:
            return False, f"decodedline missing {expected_file}; saw {sorted(files_seen)}"
    nonzero_addrs = [e for e in entries if e[2] != 0]
    if not nonzero_addrs:
        return False, "all decoded line table addresses in linked executable are 0x0"

    return True, f"{len(entries)} line entries across {len(files_seen)} files"


# ===========================================================================
# Category 2: Flag Semantics, Strip Flags & Daemon .gtup Cache Isolation
# ===========================================================================

def test_g0_and_override(cfg: RunConfig, flags: Sequence[str], tmp: Path) -> Tuple[bool, str]:
    src = [DWARF_TESTS_DIR / "basic_single.c"]
    obj = tmp / "basic.o"
    exe = tmp / "basic_exe"

    for out_p, c_only in ((obj, True), (exe, False)):
        err = compile_target(cfg, tmp, src, out_p, opt_flag="-O0", extra_flags=list(flags), compile_only=c_only)
        if err:
            return False, err
        secs, serr = get_elf_sections(out_p, tmp, cfg.timeout)
        if serr or secs is None:
            return False, serr or "section read failed"
        dbg = get_debug_sections(secs)
        if dbg:
            return False, f"expected ZERO .debug_* sections with {flags} in {out_p.name}, found {sorted(dbg)}"

    rc, _, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"executable failed (rc={rc}): {rerr[:200]}"
    return True, "0 .debug_* sections"


def test_g1_line_tables_only(cfg: RunConfig, g1_flag: str, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    sources = [
        DWARF_TESTS_DIR / "main_tu.c",
        DWARF_TESTS_DIR / "math_tu.c",
        DWARF_TESTS_DIR / "virtual_line.c",
    ]
    exe_g2 = tmp / "multi_g2"
    exe_g1 = tmp / "multi_g1"

    # Use -gdwarf-4 on gcc/clang to avoid GNU binutils 2.42 addr2line's DWARF v5
    # file-table-index-0 quirk with #line directives; gpucc defaults to DWARF v4.
    # NOTE: -gdwarf-4 must precede -g1/-gline-tables-only because -gdwarf-4 implies -g2!
    g2_flags = ["-g"] if is_gpucc(cfg.compiler) else ["-gdwarf-4", "-g2"]
    g1_flags = [g1_flag] if is_gpucc(cfg.compiler) else ["-gdwarf-4", g1_flag]

    err = compile_target(cfg, tmp, sources, exe_g2, opt_flag="-O0", extra_flags=g2_flags)
    if err:
        return False, f"-g build failed: {err}"
    err = compile_target(cfg, tmp, sources, exe_g1, opt_flag="-O0", extra_flags=g1_flags)
    if err:
        return False, f"{g1_flag} build failed: {err}"

    secs_g2, serr = get_elf_sections(exe_g2, tmp, cfg.timeout)
    if serr or secs_g2 is None:
        return False, serr or "secs_g2 failed"
    secs_g1, serr = get_elf_sections(exe_g1, tmp, cfg.timeout)
    if serr or secs_g1 is None:
        return False, serr or "secs_g1 failed"

    if ".debug_line" not in secs_g1 or secs_g1[".debug_line"][1] == 0:
        return False, f"{g1_flag} missing non-empty .debug_line section"
    if ".debug_info" not in secs_g1 or ".debug_info" not in secs_g2:
        return False, f"missing .debug_info in g1 or g2 binary"

    sz_g1 = secs_g1[".debug_info"][1]
    sz_g2 = secs_g2[".debug_info"][1]
    if not (0 < sz_g1 < sz_g2):
        return False, f"expected 0 < .debug_info({g1_flag})={sz_g1} < .debug_info(-g)={sz_g2}"

    dump_g1, derr = run_readelf_dwarf(exe_g1, tmp, cfg.timeout, sections="info,decodedline")
    if derr or dump_g1 is None:
        return False, derr or "readelf failed"
    if "DW_TAG_compile_unit" not in dump_g1:
        return False, f"{g1_flag} missing DW_TAG_compile_unit"
    if cfg.compiler != "clang" and "DW_TAG_subprogram" not in dump_g1:
        return False, f"{g1_flag} missing DW_TAG_subprogram"

    # Verify addr2line -f -e resolves function + file:line on the -g1 executable
    rc, out, rerr, to, _ = run_cmd([str(exe_g1)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"{g1_flag} exe run failed (rc={rc}): {rerr[:200]}"
    probes: Dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "PROBE":
            probes[parts[1]] = int(parts[2], 16)
    keys = ["pc_math", "pc_virtual"]
    for k in keys:
        if k not in probes:
            return False, f"missing PROBE {k} from {g1_flag} exe output"

    resolved, aerr = run_addr2line(exe_g1, [probes[k] for k in keys], tmp, cfg.timeout)
    if aerr or resolved is None:
        return False, aerr or "addr2line failed"

    fn_m, f_m, l_m = resolved[0]
    fn_v, f_v, l_v = resolved[1]
    exp_mf, exp_ml = marks["MATH_COMPUTE_PC"]
    exp_vf, exp_vl = marks["VIRTUAL_PC"]
    if fn_m != "math_compute" or f_m != exp_mf or l_m != exp_ml:
        return False, f"{g1_flag} pc_math resolved to ({fn_m}, {f_m}:{l_m}), expected (math_compute, {exp_mf}:{exp_ml})"
    if fn_v != "virtual_compute" or f_v != exp_vf or l_v != exp_vl:
        return False, f"{g1_flag} pc_virtual resolved to ({fn_v}, {f_v}:{l_v}), expected (virtual_compute, {exp_vf}:{exp_vl})"

    return True, f".debug_info {sz_g1}B < {sz_g2}B (-g), addr2line OK"


def test_strip_debug(cfg: RunConfig, strip_flag: str, tmp: Path) -> Tuple[bool, str]:
    exe = tmp / "stripped_dbg"
    err = compile_target(
        cfg,
        tmp,
        [DWARF_TESTS_DIR / "basic_single.c"],
        exe,
        opt_flag="-O0",
        extra_flags=["-g", strip_flag],
    )
    if err:
        return False, err

    secs, serr = get_elf_sections(exe, tmp, cfg.timeout)
    if serr or secs is None:
        return False, serr or "section read failed"
    dbg = get_debug_sections(secs)
    if dbg:
        return False, f"{strip_flag} left .debug_* sections: {sorted(dbg)}"
    if ".symtab" not in secs:
        return False, f"{strip_flag} unexpectedly stripped .symtab"

    rc, nm_out, nm_err, to, _ = run_cmd(["nm", str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0 or " main" not in nm_out:
        return False, f"nm did not find main after {strip_flag}: rc={rc} err={nm_err[:150]}"

    rc, _, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"stripped executable failed to run (rc={rc}): {rerr[:200]}"
    return True, "0 .debug_*, .symtab intact"


def test_strip_all(cfg: RunConfig, strip_flag: str, tmp: Path) -> Tuple[bool, str]:
    exe = tmp / "stripped_all"
    err = compile_target(
        cfg,
        tmp,
        [DWARF_TESTS_DIR / "basic_single.c"],
        exe,
        opt_flag="-O0",
        extra_flags=["-g", strip_flag],
    )
    if err:
        return False, err

    secs, serr = get_elf_sections(exe, tmp, cfg.timeout)
    if serr or secs is None:
        return False, serr or "section read failed"
    dbg = get_debug_sections(secs)
    if dbg:
        return False, f"{strip_flag} left .debug_* sections: {sorted(dbg)}"
    if ".symtab" in secs:
        return False, f"{strip_flag} failed to strip .symtab"

    rc, _, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"strip-all executable failed to run (rc={rc}): {rerr[:200]}"
    return True, "0 .debug_*, 0 .symtab, runs OK"


def test_gtup_cache_isolation(cfg: RunConfig, tmp: Path) -> Tuple[bool, str]:
    """
    Sequentially compile the exact same .c file with:
      (a) no -g  -> no .debug_*
      (b) -g     -> full .debug_info + .debug_line
      (c) -g1    -> line-only (.debug_line present, .debug_info smaller than (b))
      (d) no -g  -> no .debug_*
      (e) -g     -> full .debug_info + .debug_line matching (b)
    Proves persistent .gtup TU ELF cache never collides across debug levels.
    """
    src = [DWARF_TESTS_DIR / "basic_single.c"]
    steps: List[Tuple[str, List[str]]] = [
        ("step_a_nog", []),
        ("step_b_g2", ["-g"]),
        ("step_c_g1", ["-g1"]),
        ("step_d_nog_again", []),
        ("step_e_g2_again", ["-g"]),
    ]
    info_sizes: Dict[str, int] = {}
    for label, flags in steps:
        obj = tmp / f"{label}.o"
        err = compile_target(cfg, tmp, src, obj, opt_flag="-O2", extra_flags=flags, compile_only=True)
        if err:
            return False, f"{label} failed: {err}"
        secs, serr = get_elf_sections(obj, tmp, cfg.timeout)
        if serr or secs is None:
            return False, f"{label} readelf failed: {serr}"
        dbg = get_debug_sections(secs)
        if not flags:
            if dbg:
                return False, f"{label} (no -g) leaked debug sections from cache: {sorted(dbg)}"
            info_sizes[label] = 0
        else:
            if ".debug_line" not in dbg or ".debug_info" not in dbg:
                return False, f"{label} ({flags}) missing .debug_line or .debug_info: {sorted(dbg)}"
            info_sizes[label] = dbg[".debug_info"][1]

    sz_b = info_sizes["step_b_g2"]
    sz_c = info_sizes["step_c_g1"]
    sz_e = info_sizes["step_e_g2_again"]
    if not (0 < sz_c < sz_b):
        return False, f"cache isolation failed: g1 .debug_info={sz_c} not strictly < g2 .debug_info={sz_b}"
    if sz_e != sz_b:
        return False, f"second -g compile .debug_info={sz_e} != first -g .debug_info={sz_b}"

    return True, f"a=0B, b={sz_b}B, c={sz_c}B, d=0B, e={sz_e}B"


# ===========================================================================
# Category 3: -fcompare-debug Bit-Identical Codegen Invariant
# ===========================================================================

def test_compare_debug(cfg: RunConfig, src_name: str, opt_flag: str, tmp: Path) -> Tuple[bool, str]:
    src = [DWARF_TESTS_DIR / src_name]
    obj_nog = tmp / "nog.o"
    obj_g = tmp / "withg.o"

    err = compile_target(cfg, tmp, src, obj_nog, opt_flag=opt_flag, extra_flags=[], compile_only=True)
    if err:
        return False, f"no -g compile failed: {err}"
    err = compile_target(cfg, tmp, src, obj_g, opt_flag=opt_flag, extra_flags=["-g"], compile_only=True)
    if err:
        return False, f"-g compile failed: {err}"

    b_nog, e1 = extract_text_bytes(obj_nog, tmp, "nog", cfg.timeout)
    if e1 or b_nog is None:
        return False, e1 or "extract nog .text failed"
    b_g, e2 = extract_text_bytes(obj_g, tmp, "withg", cfg.timeout)
    if e2 or b_g is None:
        return False, e2 or "extract -g .text failed"

    if len(b_nog) == 0:
        return False, ".text section is empty"
    if b_nog != b_g:
        diff_at = next((i for i, (x, y) in enumerate(zip(b_nog, b_g)) if x != y), min(len(b_nog), len(b_g)))
        return False, (
            f".text mismatch between no-g ({len(b_nog)}B) and -g ({len(b_g)}B); "
            f"first diff at offset 0x{diff_at:x}"
        )
    return True, f".text identical ({len(b_nog)}B)"


# ===========================================================================
# Category 4: addr2line -f -e Multi-File, Header, #line, Static & Multi-TU
# ===========================================================================

def test_addr2line_multi_tu(
    cfg: RunConfig,
    opt_flag: str,
    marks: Dict[str, Tuple[str, int]],
    tmp: Path,
    force_gpu_user_ld: bool = False,
) -> Tuple[bool, str]:
    exe = tmp / "multi_tu"
    sources = [
        DWARF_TESTS_DIR / "main_tu.c",
        DWARF_TESTS_DIR / "math_tu.c",
        DWARF_TESTS_DIR / "virtual_line.c",
    ]
    # GNU binutils 2.42 addr2line has a DWARF v5 file-table-index-0 bug for
    # #line/header filenames emitted by GCC 13/Clang 18; test DWARF v4 explicitly
    # on gcc/clang and default -g (DWARF v4) on gpucc/gpucc-client.
    extra = ["-g"] if is_gpucc(cfg.compiler) else ["-gdwarf-4"]
    env = None
    if force_gpu_user_ld and is_gpucc(cfg.compiler):
        extra.append("--gpu-ld")
        env = dict(os.environ)
        env["GPUCC_FORCE_GPU_USER_LD"] = "1"

    err = compile_target(cfg, tmp, sources, exe, opt_flag=opt_flag, extra_flags=extra, env=env)
    if err:
        return False, err

    rc, out, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"multi_tu binary failed (rc={rc}): {rerr[:200]}"

    probes: Dict[str, int] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "PROBE":
            probes[parts[1]] = int(parts[2], 16)

    probe_order = [
        "fn_math",
        "pc_math",
        "pc_math_local",
        "ret_from_math",
        "pc_main_local",
        "lbl_main",
        "pc_hdr_noinline",
        "pc_hdr_inline",
        "fn_virtual",
        "pc_virtual",
        "fn_main",
    ]
    missing = [p for p in probe_order if p not in probes]
    if missing:
        return False, f"missing probes in stdout: {missing}"

    resolved, aerr = run_addr2line(exe, [probes[p] for p in probe_order], tmp, cfg.timeout)
    if aerr or resolved is None:
        return False, aerr or "addr2line failed"
    res_map = dict(zip(probe_order, resolved))

    is_o0 = opt_flag == "-O0"
    tol = 0 if is_o0 else 1

    def check_probe(
        key: str,
        exp_funcs: Sequence[str],
        mark_name: str,
        line_tol: int,
    ) -> Optional[str]:
        fn, fname, lno = res_map[key]
        exp_file, exp_line = marks[mark_name]
        if fn not in exp_funcs:
            return f"{key}: func={fn!r} (expected one of {list(exp_funcs)}); loc={fname}:{lno}"
        if fname != exp_file:
            return f"{key}: file={fname!r} (expected {exp_file!r}); func={fn} line={lno}"
        if lno is None or not (exp_line - line_tol <= lno <= exp_line + line_tol):
            return f"{key}: line={lno} (expected {exp_line} +/- {line_tol}) in {fname}"
        return None

    # For lbl_main (unbranched &&label): exact line at -O0; at -O1..-Os compilers may
    # collapse unbranched address-taken labels within main()'s entry-to-label span.
    lbl_fn, lbl_file, lbl_line = res_map["lbl_main"]
    main_entry_line = marks["MAIN_ENTRY"][1]
    main_lbl_file, main_lbl_line = marks["MAIN_LABEL_PC"]
    lbl_err: Optional[str] = None
    if lbl_fn != "main" or lbl_file != main_lbl_file:
        lbl_err = f"lbl_main: got ({lbl_fn}, {lbl_file}:{lbl_line}), expected (main, {main_lbl_file})"
    elif is_o0 and lbl_line != main_lbl_line:
        lbl_err = f"lbl_main: line={lbl_line} (expected exact {main_lbl_line} at -O0)"
    elif not is_o0 and (lbl_line is None or not (main_entry_line <= lbl_line <= main_lbl_line + 2)):
        lbl_err = f"lbl_main: line={lbl_line} outside main span [{main_entry_line}..{main_lbl_line + 2}]"

    checks = [
        check_probe("fn_math", ["math_compute"], "MATH_COMPUTE_ENTRY", 1 if is_o0 else 3),
        check_probe("pc_math", ["math_compute"], "MATH_COMPUTE_PC", tol),
        check_probe("pc_math_local", ["local_helper"], "MATH_LOCAL_PC", tol),
        check_probe("ret_from_math", ["main"], "MAIN_CALL_MATH", tol),
        check_probe("pc_main_local", ["local_helper"], "MAIN_LOCAL_PC", tol),
        lbl_err,
        check_probe("pc_hdr_noinline", ["hdr_noinline_compute"], "HDR_NOINLINE_PC", tol),
        # Static inline function in header: at -O0 resolves to hdr_inline_compute;
        # at -O1..-Os addr2line without -i reports outer function 'main' at inline_hdr.h:<line>.
        check_probe(
            "pc_hdr_inline",
            ["hdr_inline_compute"] if is_o0 else ["hdr_inline_compute", "main"],
            "HDR_INLINE_PC",
            tol,
        ),
        check_probe("fn_virtual", ["virtual_compute"], "VIRTUAL_ENTRY", 1 if is_o0 else 3),
        check_probe("pc_virtual", ["virtual_compute"], "VIRTUAL_PC", tol),
        check_probe("fn_main", ["main"], "MAIN_ENTRY", 1 if is_o0 else 3),
    ]
    failures = [c for c in checks if c is not None]
    if failures:
        return False, "; ".join(failures[:3])

    return True, f"all {len(probe_order)} probes resolved"


# ===========================================================================
# Category 5: Headless Interactive gdb -batch Debugging Suite
# ===========================================================================

def compile_gdb_fixture(cfg: RunConfig, opt_flag: str, tmp: Path) -> Tuple[Optional[Path], Optional[str]]:
    exe = tmp / f"gdb_debug_{opt_label(opt_flag)}"
    sources = [
        DWARF_TESTS_DIR / "gdb_debug_main.c",
        DWARF_TESTS_DIR / "gdb_debug_helper.c",
    ]
    err = compile_target(cfg, tmp, sources, exe, opt_flag=opt_flag, extra_flags=["-g"])
    if err:
        return None, err
    return exe, None


def test_gdb_breakpoints(cfg: RunConfig, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    exe, err = compile_gdb_fixture(cfg, "-O0", tmp)
    if err or exe is None:
        return False, err or "compile failed"

    leaf_file, leaf_line = marks["GDB_LEAF_BODY"]
    out, gerr = run_gdb_batch(
        exe,
        [
            "break compute_struct",
            f"break {leaf_file}:{leaf_line}",
            "run",
            "frame",
            "continue",
            "frame",
            "continue",
        ],
        tmp,
        cfg.timeout,
    )
    if gerr or out is None:
        return False, gerr or "gdb failed"

    if not re.search(r"Breakpoint 1,\s+compute_struct\b", out):
        return False, f"did not stop at Breakpoint 1 (compute_struct): {out[-350:]}"
    if not re.search(rf"Breakpoint 2,\s+leaf_fn\b.*{re.escape(leaf_file)}:{leaf_line}\b", out, re.S):
        return False, f"did not stop at Breakpoint 2 ({leaf_file}:{leaf_line} in leaf_fn): {out[-350:]}"
    if "exited normally" not in out:
        return False, f"inferior did not exit normally: {out[-250:]}"
    return True, f"hit compute_struct & {leaf_file}:{leaf_line}"


def test_gdb_backtrace(cfg: RunConfig, opt_flag: str, tmp: Path) -> Tuple[bool, str]:
    exe, err = compile_gdb_fixture(cfg, opt_flag, tmp)
    if err or exe is None:
        return False, err or "compile failed"

    out, gerr = run_gdb_batch(
        exe,
        [
            "break leaf_fn",
            "run",
            "bt",
            "kill",
        ],
        tmp,
        cfg.timeout,
    )
    if gerr or out is None:
        return False, gerr or "gdb failed"

    # Extract stack frames (#0 .. #5) from bt output
    frame_re = re.compile(r"^#(\d+)\s+(?:0x[0-9a-fA-F]+\s+in\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(.*?\)\s+at\s+(\S+):(\d+)")
    frames: Dict[int, Tuple[str, str, int]] = {}
    for line in out.splitlines():
        m = frame_re.match(line.strip())
        if m:
            frames[int(m.group(1))] = (m.group(2), Path(m.group(3)).name, int(m.group(4)))

    expected = [
        (0, "leaf_fn", "gdb_debug_helper.c"),
        (1, "mid_fn", "gdb_debug_helper.c"),
        (2, "recurse_fn", "gdb_debug_main.c"),
        (3, "recurse_fn", "gdb_debug_main.c"),
        (4, "recurse_fn", "gdb_debug_main.c"),
        (5, "main", "gdb_debug_main.c"),
    ]
    for idx, exp_fn, exp_file in expected:
        if idx not in frames:
            return False, f"missing frame #{idx} ({exp_fn} in {exp_file}); parsed frames={frames}"
        got_fn, got_file, got_line = frames[idx]
        if got_fn != exp_fn or got_file != exp_file or got_line <= 0:
            return False, f"frame #{idx}: got ({got_fn}, {got_file}:{got_line}), expected ({exp_fn}, {exp_file})"

    return True, f"6-frame multi-TU stack verified ({opt_flag})"


def test_gdb_args_locals_globals(cfg: RunConfig, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    exe, err = compile_gdb_fixture(cfg, "-O0", tmp)
    if err or exe is None:
        return False, err or "compile failed"

    insp_file, insp_line = marks["GDB_INSPECT_LOCALS"]
    cmds = [
        f"break {insp_file}:{insp_line}",
        "run",
        "echo ===ARGS===\\n",
        "info args",
        "echo ===LOCALS===\\n",
        "info locals",
        "echo ===PRINTS===\\n",
        'printf "VAL_a=%d\\n", a',
        'printf "VAL_b=%lld\\n", b',
        'printf "VAL_c=%.2f\\n", c',
        'printf "VAL_tag=%s\\n", tag',
        'printf "VAL_local_i=%d\\n", local_i',
        'printf "VAL_local_d=%.1f\\n", local_d',
        'printf "VAL_arr=%d,%d,%d,%d\\n", arr[0], arr[1], arr[2], arr[3]',
        'printf "VAL_pt=%d,%ld\\n", pt.x, pt.y',
        'printf "VAL_ptr=%d,%ld\\n", p->x, p->y',
        'printf "VAL_rect=%d,%ld,%d,%d\\n", rect.origin.x, rect.origin.y, rect.w, rect.h',
        'printf "VAL_union=0x%x\\n", u.i',
        'printf "VAL_bf=%u,%u\\n", fl.mode, fl.level',
        "print col",
        'printf "VAL_g_accum=%d\\n", g_accum',
        'printf "VAL_s_tu_counter=%d\\n", s_tu_counter',
        'printf "VAL_fn_static_hits=%d\\n", fn_static_hits',
        "kill",
    ]
    out, gerr = run_gdb_batch(exe, cmds, tmp, cfg.timeout)
    if gerr or out is None:
        return False, gerr or "gdb failed"

    # Check info args & info locals sections
    m_args = re.search(r"===ARGS===\n(.*?)===LOCALS===", out, re.S)
    m_locals = re.search(r"===LOCALS===\n(.*?)===PRINTS===", out, re.S)
    if not m_args or not m_locals:
        return False, f"missing GDB section markers in output: {out[-350:]}"
    args_txt = m_args.group(1)
    locals_txt = m_locals.group(1)

    for arg_name in ("a = 42", "b = 1000000000007", "c = 3.25", "hello-dwarf"):
        if arg_name not in args_txt:
            return False, f"info args missing {arg_name!r}; got:\n{args_txt.strip()}"
    for loc_name in ("local_i", "local_d", "arr", "pt", "rect", "u", "fl", "p", "col"):
        if not re.search(rf"\b{loc_name}\s*=", locals_txt):
            return False, f"info locals missing {loc_name!r}; got:\n{locals_txt.strip()}"

    expected_kv = [
        "VAL_a=42",
        "VAL_b=1000000000007",
        "VAL_c=3.25",
        "VAL_tag=hello-dwarf",
        "VAL_local_i=123",
        "VAL_local_d=6.5",
        "VAL_arr=10,20,30,40",
        "VAL_pt=7,9001",
        "VAL_ptr=7,9001",
        "VAL_rect=3,4,80,60",
        "VAL_union=0x12345678",
        "VAL_bf=5,19",
        "VAL_g_accum=100",
        "VAL_s_tu_counter=77",
        "VAL_fn_static_hits=4",
    ]
    for kv in expected_kv:
        if kv not in out:
            return False, f"GDB print mismatch: missing {kv!r} in output"
    if not re.search(r"\$\d+\s*=\s*COLOR_GREEN\b", out):
        return False, f"GDB print col did not report COLOR_GREEN"

    return True, "args, locals, aggregates, bitfields, enum, global & statics OK"


def test_gdb_stepping(cfg: RunConfig, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    exe, err = compile_gdb_fixture(cfg, "-O0", tmp)
    if err or exe is None:
        return False, err or "compile failed"

    step_file, step_line = marks["GDB_STEP_START"]
    after_file, after_line = marks["GDB_STEP_AFTER_CALL"]
    cmds = [
        f"break {step_file}:{step_line}",
        "run",
        'printf "BEFORE_NEXT=%d\\n", counter',
        "next",
        'printf "AFTER_NEXT=%d\\n", counter',
        "step",
        "echo ===IN_CALLEE===\\n",
        "frame",
        "echo ===END_CALLEE===\\n",
        "finish",
        f"until {after_file}:{after_line}",
        'printf "AFTER_FINISH_RESULT=%d\\n", result',
        "next",
        'printf "FINAL_VAL=%d\\n", final_val',
        "continue",
    ]
    out, gerr = run_gdb_batch(exe, cmds, tmp, cfg.timeout)
    if gerr or out is None:
        return False, gerr or "gdb failed"

    checks = [
        ("BEFORE_NEXT=10", "initial counter before next"),
        ("AFTER_NEXT=15", "counter after next over counter += 5"),
        ("AFTER_FINISH_RESULT=22", "result after step+finish from helper_add"),
        ("FINAL_VAL=44", "final_val after next over result * 2"),
    ]
    for needle, desc in checks:
        if needle not in out:
            return False, f"stepping failed ({desc}): expected {needle!r}; out={out[-400:]}"

    m_callee = re.search(r"===IN_CALLEE===\n(.*?)===END_CALLEE===", out, re.S)
    if not m_callee or "helper_add" not in m_callee.group(1) or "gdb_debug_helper.c" not in m_callee.group(1):
        return False, f"step did not enter helper_add in gdb_debug_helper.c: {out[-400:]}"

    return True, "next/step/finish mutations verified"


# ===========================================================================
# Category 6: C Type System DWARF Coverage
# ===========================================================================

def test_types_dwarf(cfg: RunConfig, tmp: Path) -> Tuple[bool, str]:
    exe = tmp / "types_dwarf"
    err = compile_target(cfg, tmp, [DWARF_TESTS_DIR / "types_dwarf.c"], exe, opt_flag="-O0", extra_flags=["-g"])
    if err:
        return False, err

    rc, out_run, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"types_dwarf failed to run (rc={rc}): {rerr[:200]}"

    dump, derr = run_readelf_dwarf(exe, tmp, cfg.timeout, sections="info,abbrev")
    if derr or dump is None:
        return False, derr or "readelf failed"

    required_tags = [
        "DW_TAG_base_type",
        "DW_TAG_pointer_type",
        "DW_TAG_const_type",
        "DW_TAG_typedef",
        "DW_TAG_array_type",
        "DW_TAG_structure_type",
        "DW_TAG_union_type",
        "DW_TAG_enumeration_type",
        "DW_TAG_subroutine_type",
        "DW_TAG_member",
        "DW_TAG_enumerator",
    ]
    for tag in required_tags:
        if tag not in dump:
            return False, f"readelf --debug-dump=info missing {tag}"
    if "DW_AT_bit_size" not in dump:
        return False, "readelf --debug-dump=info missing DW_AT_bit_size for bitfields"
    if "DW_AT_data_bit_offset" not in dump and "DW_AT_bit_offset" not in dump:
        return False, "readelf --debug-dump=info missing DW_AT_data_bit_offset / DW_AT_bit_offset"
    for sym in ("Node", "Value", "BitPack", "Status", "u64_t", "op_fn"):
        if sym not in dump:
            return False, f"readelf --debug-dump=info missing type/symbol name {sym!r}"

    # Verify GDB type reconstruction (ptype) and live evaluation
    gdb_cmds = [
        "echo ===PTYPE_NODE===\\n",
        "ptype struct Node",
        "echo ===PTYPE_VALUE===\\n",
        "ptype union Value",
        "echo ===PTYPE_STATUS===\\n",
        "ptype enum Status",
        "echo ===PTYPE_BITPACK===\\n",
        "ptype struct BitPack",
        "echo ===PTYPE_OPFN===\\n",
        "ptype op_fn",
        "echo ===PTYPE_MAT2D===\\n",
        "ptype g_mat2d",
        "echo ===EVALS===\\n",
        "break inspect_all_types",
        "run",
        'printf "SZ_NODE=%zu\\n", sizeof(struct Node)',
        'printf "SZ_VALUE=%zu\\n", sizeof(union Value)',
        'printf "SZ_I128=%zu\\n", sizeof(g_i128)',
        'printf "NODE_CHAIN=%d,%d\\n", g_node_head.id, g_node_head.next->id',
        'printf "BITS=%u,%u,%d\\n", g_bits.a, g_bits.b, g_bits.c',
        'printf "MAT=%d\\n", g_mat2d[2][3]',
        "print g_status",
        "kill",
    ]
    gout, gerr = run_gdb_batch(exe, gdb_cmds, tmp, cfg.timeout)
    if gerr or gout is None:
        return False, gerr or "gdb failed"

    def section(name: str, next_name: str) -> str:
        m = re.search(rf"==={name}===\n(.*?)==={next_name}===", gout, re.S)
        return m.group(1) if m else ""

    p_node = section("PTYPE_NODE", "PTYPE_VALUE")
    p_val = section("PTYPE_VALUE", "PTYPE_STATUS")
    p_stat = section("PTYPE_STATUS", "PTYPE_BITPACK")
    p_bp = section("PTYPE_BITPACK", "PTYPE_OPFN")
    p_op = section("PTYPE_OPFN", "PTYPE_MAT2D")
    p_mat = section("PTYPE_MAT2D", "EVALS")

    if not ("int id;" in p_node and re.search(r"struct Node\s*\*\s*next;", p_node)):
        return False, f"unexpected ptype struct Node:\n{p_node.strip()}"
    if not ("int as_int;" in p_val and "double as_double;" in p_val and "unsigned char bytes[8];" in p_val):
        return False, f"unexpected ptype union Value:\n{p_val.strip()}"
    for enum_name in ("STATUS_OK", "STATUS_WARN", "STATUS_ERR"):
        if enum_name not in p_stat:
            return False, f"ptype enum Status missing {enum_name}:\n{p_stat.strip()}"
    if not (re.search(r"a\s*:\s*3;", p_bp) and re.search(r"b\s*:\s*5;", p_bp) and re.search(r"c\s*:\s*6;", p_bp)):
        return False, f"unexpected ptype struct BitPack:\n{p_bp.strip()}"
    if not re.search(r"int\s*\(\*\)\s*\(\s*int\s*,\s*int\s*\)", p_op):
        return False, f"unexpected ptype op_fn:\n{p_op.strip()}"
    if not re.search(r"short\s*\[3\]\[4\]", p_mat):
        return False, f"unexpected ptype g_mat2d:\n{p_mat.strip()}"

    for expected in ("SZ_NODE=16", "SZ_VALUE=8", "SZ_I128=16", "NODE_CHAIN=1,2", "BITS=5,21,-7", "MAT=12"):
        if expected not in gout:
            return False, f"GDB eval missing {expected!r}"
    if not re.search(r"\$\d+\s*=\s*STATUS_WARN\b", gout):
        return False, "GDB print g_status did not report STATUS_WARN"

    return True, "all 11 DWARF type tags + GDB ptype/evals OK"


# ===========================================================================
# Category 7: Statistical PC-Sampling Source-Line Profiling & objdump -d -S
# ===========================================================================

def evaluate_profile_samples(
    exe: Path,
    rips: Sequence[int],
    marks: Dict[str, Tuple[str, int]],
    tmp: Path,
    timeout: float,
) -> Tuple[bool, str]:
    if len(rips) < 50:
        return False, f"too few RIP samples collected: {len(rips)} (need >= 50)"

    resolved, aerr = run_addr2line(exe, rips, tmp, timeout)
    if aerr or resolved is None:
        return False, aerr or "addr2line failed"

    a_file, a_lo = marks["ALPHA_LOOP_START"]
    _, a_hi = marks["ALPHA_LOOP_END"]
    b_file, b_lo = marks["BETA_LOOP_START"]
    _, b_hi = marks["BETA_LOOP_END"]

    alpha_hits = 0
    beta_hits = 0
    for fn, fname, lno in resolved:
        if fn == "hotspot_alpha" and fname == a_file and lno is not None and a_lo <= lno <= a_hi:
            alpha_hits += 1
        elif fn == "hotspot_beta" and fname == b_file and lno is not None and b_lo <= lno <= b_hi:
            beta_hits += 1

    total = len(rips)
    matched = alpha_hits + beta_hits
    ratio = matched / total

    if ratio < 0.85:
        return False, (
            f"only {matched}/{total} ({ratio*100:.1f}%) samples mapped to hotspot_alpha/beta "
            f"exact loop lines (need >= 85%); alpha={alpha_hits}, beta={beta_hits}"
        )
    if alpha_hits <= beta_hits or beta_hits == 0:
        return False, (
            f"expected alpha_hits > beta_hits > 0, got alpha={alpha_hits}, beta={beta_hits} "
            f"(total={total})"
        )

    return True, f"total={total}, alpha={alpha_hits}, beta={beta_hits} ({ratio*100:.1f}% exact loop lines)"


def test_profile_itimer(cfg: RunConfig, opt_flag: str, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    exe = tmp / f"profile_hotspots_{opt_label(opt_flag)}"
    err = compile_target(cfg, tmp, [DWARF_TESTS_DIR / "profile_hotspots.c"], exe, opt_flag=opt_flag, extra_flags=["-g"])
    if err:
        return False, err

    rc, out, rerr, to, _ = run_cmd([str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"profile_hotspots failed (rc={rc}): {rerr[:200]}"

    rips: List[int] = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == "RIP":
            rips.append(int(parts[1], 16))

    return evaluate_profile_samples(exe, rips, marks, tmp, cfg.timeout)


def test_profile_ld_preload(cfg: RunConfig, opt_flag: str, marks: Dict[str, Tuple[str, int]], tmp: Path) -> Tuple[bool, str]:
    if not cfg.preload_so or not cfg.preload_so.is_file():
        return False, "preload sampler .so was not built"

    exe = tmp / f"profile_preload_{opt_label(opt_flag)}"
    err = compile_target(cfg, tmp, [DWARF_TESTS_DIR / "profile_hotspots.c"], exe, opt_flag=opt_flag, extra_flags=["-g"])
    if err:
        return False, err

    samples_file = tmp / "preload_rips.txt"
    env = dict(os.environ)
    env["LD_PRELOAD"] = str(cfg.preload_so)
    env["DWARF_PROF_OUT"] = str(samples_file)

    rc, _, rerr, to, _ = run_cmd([str(exe), "--no-self-prof"], str(tmp), cfg.timeout, env=env)
    if to or rc != 0:
        return False, f"LD_PRELOAD profile run failed (rc={rc}): {rerr[:200]}"
    if not samples_file.is_file():
        return False, "LD_PRELOAD sampler did not write output file"

    rips = [int(line.strip(), 16) for line in samples_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    return evaluate_profile_samples(exe, rips, marks, tmp, cfg.timeout)


def test_objdump_source_interleave(cfg: RunConfig, opt_flag: str, tmp: Path) -> Tuple[bool, str]:
    exe = tmp / f"profile_objdump_{opt_label(opt_flag)}"
    err = compile_target(cfg, tmp, [DWARF_TESTS_DIR / "profile_hotspots.c"], exe, opt_flag=opt_flag, extra_flags=["-g"])
    if err:
        return False, err

    rc, out, derr, to, _ = run_cmd(["objdump", "-d", "-S", str(exe)], str(tmp), cfg.timeout)
    if to or rc != 0:
        return False, f"objdump -d -S failed (rc={rc}): {derr[:250]}"

    # Verify C source lines from hotspot_alpha and hotspot_beta are interleaved
    # directly above disassembled x86-64 instructions (hex offset + colon + bytes).
    insn_re = re.compile(r"^\s+[0-9a-fA-F]+:\s+[0-9a-fA-F]{2}\b")
    lines = out.splitlines()

    def has_source_before_insn(snippet: str) -> bool:
        for idx, line in enumerate(lines):
            if snippet in line:
                # Look ahead up to 12 lines for a disassembled x86-64 instruction
                for j in range(idx + 1, min(idx + 13, len(lines))):
                    if insn_re.match(lines[j]):
                        return True
        return False

    for marker_snippet in ("6364136223846793005ULL", "2862933555777941757ULL"):
        if not has_source_before_insn(marker_snippet):
            return False, f"objdump -d -S did not interleave C source {marker_snippet!r} above x86-64 instructions"

    return True, "hotspot_alpha & hotspot_beta C lines interleaved above x86-64 insns"


# ===========================================================================
# Test Registry & Runner
# ===========================================================================

@dataclass
class TestCase:
    name: str
    category: str
    fn: Callable[[Path], Tuple[bool, str]]


def build_test_cases(cfg: RunConfig, marks: Dict[str, Tuple[str, int]]) -> List[TestCase]:
    cases: List[TestCase] = []
    opts = cfg.opt_levels

    # 1. Structural & Binary Validity
    for opt in opts:
        lbl = opt_label(opt)
        cases.append(TestCase(
            f"structural/single_tu_obj_{lbl}",
            "structural",
            lambda tmp, o=opt: test_structural_single_tu_obj(cfg, o, tmp),
        ))
        cases.append(TestCase(
            f"structural/multi_tu_exe_{lbl}",
            "structural",
            lambda tmp, o=opt: test_structural_multi_tu_exe(cfg, o, ["-g"], tmp),
        ))

    variant_opts = [o for o in ("-O0", "-O2") if o in opts] or [opts[0]]
    for opt in variant_opts:
        lbl = opt_label(opt)
        for vname, vflags in (
            ("gdwarf4", ["-gdwarf-4"]),
            ("ggdb", ["-ggdb"]),
            ("g1", ["-g1"]),
        ):
            cases.append(TestCase(
                f"structural/multi_tu_{vname}_{lbl}",
                "structural",
                lambda tmp, o=opt, fl=vflags: test_structural_multi_tu_exe(cfg, o, fl, tmp),
            ))

    # 2. Flag Semantics, Strip Flags & Daemon .gtup Cache Isolation
    cases.append(TestCase(
        "flags_strip_cache/g0_no_debug",
        "flags_strip_cache",
        lambda tmp: test_g0_and_override(cfg, ["-g0"], tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/g_then_g0_override",
        "flags_strip_cache",
        lambda tmp: test_g0_and_override(cfg, ["-g", "-g0"], tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/g1_line_tables_only",
        "flags_strip_cache",
        lambda tmp: test_g1_line_tables_only(cfg, "-g1", marks, tmp),
    ))
    if cfg.compiler != "gcc":
        cases.append(TestCase(
            "flags_strip_cache/gline_tables_only_flag",
            "flags_strip_cache",
            lambda tmp: test_g1_line_tables_only(cfg, "-gline-tables-only", marks, tmp),
        ))
    cases.append(TestCase(
        "flags_strip_cache/strip_debug_Wl_S",
        "flags_strip_cache",
        lambda tmp: test_strip_debug(cfg, "-Wl,-S", tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/strip_debug_long",
        "flags_strip_cache",
        lambda tmp: test_strip_debug(cfg, "-Wl,--strip-debug", tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/strip_all_s",
        "flags_strip_cache",
        lambda tmp: test_strip_all(cfg, "-s", tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/strip_all_long",
        "flags_strip_cache",
        lambda tmp: test_strip_all(cfg, "-Wl,--strip-all", tmp),
    ))
    cases.append(TestCase(
        "flags_strip_cache/gtup_cache_isolation",
        "flags_strip_cache",
        lambda tmp: test_gtup_cache_isolation(cfg, tmp),
    ))

    # 3. -fcompare-debug Bit-Identical Codegen Invariant
    for src_name in ("basic_single.c", "compare_debug_algos.c", "math_tu.c"):
        stem = Path(src_name).stem
        for opt in opts:
            lbl = opt_label(opt)
            cases.append(TestCase(
                f"compare_debug/{stem}_{lbl}",
                "compare_debug",
                lambda tmp, sn=src_name, o=opt: test_compare_debug(cfg, sn, o, tmp),
            ))

    # 4. addr2line Multi-File, Header, #line, Static & Multi-TU Resolution
    for opt in opts:
        lbl = opt_label(opt)
        cases.append(TestCase(
            f"addr2line/multi_tu_{lbl}",
            "addr2line",
            lambda tmp, o=opt: test_addr2line_multi_tu(cfg, o, marks, tmp, force_gpu_user_ld=False),
        ))
    if is_gpucc(cfg.compiler):
        for opt in variant_opts:
            lbl = opt_label(opt)
            cases.append(TestCase(
                f"addr2line/multi_tu_force_gpu_ld_{lbl}",
                "addr2line",
                lambda tmp, o=opt: test_addr2line_multi_tu(cfg, o, marks, tmp, force_gpu_user_ld=True),
            ))

    # 5. Headless Interactive gdb -batch Debugging Suite
    cases.append(TestCase(
        "gdb/breakpoints_O0",
        "gdb",
        lambda tmp: test_gdb_breakpoints(cfg, marks, tmp),
    ))
    gdb_bt_opts = [o for o in ("-O0", "-O1", "-O2") if o in opts] or ["-O0"]
    for opt in gdb_bt_opts:
        lbl = opt_label(opt)
        cases.append(TestCase(
            f"gdb/backtrace_multi_tu_{lbl}",
            "gdb",
            lambda tmp, o=opt: test_gdb_backtrace(cfg, o, tmp),
        ))
    cases.append(TestCase(
        "gdb/args_locals_globals_O0",
        "gdb",
        lambda tmp: test_gdb_args_locals_globals(cfg, marks, tmp),
    ))
    cases.append(TestCase(
        "gdb/stepping_next_step_finish_O0",
        "gdb",
        lambda tmp: test_gdb_stepping(cfg, marks, tmp),
    ))

    # 6. C Type System DWARF Coverage
    cases.append(TestCase(
        "types/readelf_and_gdb_ptype_O0",
        "types",
        lambda tmp: test_types_dwarf(cfg, tmp),
    ))

    # 7. Statistical PC-Sampling Source-Line Profiling & objdump -d -S
    prof_opts = [o for o in ("-O0", "-O2", "-O3") if o in opts] or [opts[0]]
    for opt in prof_opts:
        lbl = opt_label(opt)
        cases.append(TestCase(
            f"profiling/itimer_prof_{lbl}",
            "profiling",
            lambda tmp, o=opt: test_profile_itimer(cfg, o, marks, tmp),
        ))
        cases.append(TestCase(
            f"profiling/objdump_source_interleave_{lbl}",
            "profiling",
            lambda tmp, o=opt: test_objdump_source_interleave(cfg, o, tmp),
        ))
    preload_opt = "-O2" if "-O2" in opts else opts[0]
    cases.append(TestCase(
        f"profiling/ld_preload_prof_{opt_label(preload_opt)}",
        "profiling",
        lambda tmp, o=preload_opt: test_profile_ld_preload(cfg, o, marks, tmp),
    ))

    return cases


def execute_case(case: TestCase, keep_tmp: bool) -> TestResult:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"dwarf_test_{case.name.replace('/', '_')}_"))
    t0 = time.perf_counter()
    try:
        passed, msg = case.fn(tmp_dir)
        elapsed = time.perf_counter() - t0
        return TestResult(
            name=case.name,
            category=case.category,
            passed=passed,
            status="PASS" if passed else "FAIL",
            elapsed_s=elapsed,
            message=msg,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        return TestResult(
            name=case.name,
            category=case.category,
            passed=False,
            status="ERROR",
            elapsed_s=elapsed,
            message=f"exception: {exc}",
        )
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)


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
    try:
        if os.path.exists(sock):
            os.unlink(sock)
    except OSError:
        pass


def build_preload_sampler(out_dir: Path, timeout: float) -> Tuple[Optional[Path], Optional[str]]:
    host_cc = shutil.which("gcc") or shutil.which("clang")
    if not host_cc:
        return None, "no host gcc/clang available to build pc_sampler_preload.c"
    so_path = out_dir / "libdwarf_pcsampler.so"
    rc, _, err, to, _ = run_cmd(
        [host_cc, "-O2", "-shared", "-fPIC", str(DWARF_TESTS_DIR / "pc_sampler_preload.c"), "-o", str(so_path)],
        str(out_dir),
        timeout,
    )
    if to or rc != 0:
        return None, f"failed to build pc_sampler_preload.so (rc={rc}): {err.strip()[:250]}"
    return so_path, None


def main() -> int:
    ap = argparse.ArgumentParser(
        description="End-to-End DWARF Conformance, GDB, Addr2line & Profiling Test Suite"
    )
    ap.add_argument(
        "--compiler",
        choices=["gcc", "clang", "gpucc", "gpucc-client"],
        default="gpucc-client",
        help="Compiler under test (default: gpucc-client)",
    )
    ap.add_argument("--compiler-bin", default=None, help="Explicit compiler binary path")
    ap.add_argument(
        "--opt-levels",
        default="O0,O1,O2,O3,Os",
        help="Comma-separated optimization levels (default: O0,O1,O2,O3,Os)",
    )
    ap.add_argument("--jobs", type=int, default=4, help="Parallel worker threads (default: 4)")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Pass --verify when compiler is gpucc or gpucc-client",
    )
    ap.add_argument("--verbose", action="store_true", help="Print every passing test and timing")
    ap.add_argument("--category", action="append", default=[], help="Filter by category (repeatable or CSV)")
    ap.add_argument("--filter", default=None, help="Filter test names by substring")
    ap.add_argument("--json-out", default=None, help="Write JSON results report to path")
    ap.add_argument("--timeout", type=float, default=45.0, help="Per-command timeout in seconds")
    ap.add_argument("--daemon-sock", default=None, help="Optional pre-existing gpucc daemon socket")
    ap.add_argument("--keep-tmp", action="store_true", help="Preserve temporary build directories")
    args = ap.parse_args()

    compiler_bin = args.compiler_bin or default_compiler_bin(args.compiler)
    if is_gpucc(args.compiler) and not os.path.exists(compiler_bin):
        print(f"ERROR: compiler binary not found: {compiler_bin}", file=sys.stderr)
        return 2
    if not is_gpucc(args.compiler) and not shutil.which(compiler_bin) and not os.path.exists(compiler_bin):
        print(f"ERROR: compiler binary not found: {compiler_bin}", file=sys.stderr)
        return 2

    # Check required host analysis tools
    for tool in ("readelf", "addr2line", "gdb", "objdump", "objcopy", "nm"):
        if not shutil.which(tool):
            print(f"ERROR: required host tool not found on PATH: {tool}", file=sys.stderr)
            return 2

    try:
        opt_levels = parse_opt_levels(args.opt_levels)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    marks = load_all_line_marks()

    owned_sock: Optional[str] = None
    daemon_sock = args.daemon_sock
    if args.compiler == "gpucc-client" and not daemon_sock:
        daemon_sock = f"/tmp/gpucc_dwarf_test_{os.getpid()}.sock"
        owned_sock = daemon_sock

    shared_tmp = Path(tempfile.mkdtemp(prefix="dwarf_suite_shared_"))
    t_start = time.perf_counter()
    results: List[TestResult] = []
    try:
        preload_so, perr = build_preload_sampler(shared_tmp, args.timeout)
        if perr:
            print(f"ERROR: {perr}", file=sys.stderr)
            return 2

        cfg = RunConfig(
            compiler=args.compiler,
            compiler_bin=compiler_bin,
            opt_levels=opt_levels,
            verify=args.verify,
            timeout=args.timeout,
            daemon_sock=daemon_sock,
            keep_tmp=args.keep_tmp,
            verbose=args.verbose,
            preload_so=preload_so,
        )

        # Warm up isolated private daemon once before parallel fan-out
        if args.compiler == "gpucc-client" and daemon_sock:
            warm_c = shared_tmp / "warm.c"
            warm_o = shared_tmp / "warm.o"
            warm_c.write_text("int _dwarf_warm(void) { return 0; }\n", encoding="utf-8")
            rc, _, werr, to, _ = run_cmd(
                [compiler_bin, "--daemon-sock", daemon_sock, "-c", str(warm_c), "-o", str(warm_o)],
                str(shared_tmp),
                args.timeout,
            )
            if to or rc != 0:
                print(f"ERROR: failed to warm gpucc-client daemon on {daemon_sock}: {werr.strip()}", file=sys.stderr)
                return 2

        cases = build_test_cases(cfg, marks)

        cats: List[str] = []
        for c in args.category:
            cats.extend(x.strip() for x in c.split(",") if x.strip())
        if cats:
            cat_set = set(cats)
            cases = [c for c in cases if c.category in cat_set]
        if args.filter:
            cases = [c for c in cases if args.filter in c.name]

        if not cases:
            print("ERROR: no DWARF tests matched filters", file=sys.stderr)
            return 2

        # Run non-profiling cases in parallel; run profiling cases with limited
        # concurrency (max 2) so CPU contention never starves ITIMER_PROF sampling.
        prof_cases = [c for c in cases if c.category == "profiling"]
        other_cases = [c for c in cases if c.category != "profiling"]

        # Cap standalone `gpucc` concurrency to 2 (each process creates its own CUDA context + VRAM pool)
        eff_jobs = min(args.jobs, 2) if args.compiler == "gpucc" else args.jobs
        max_workers = max(1, min(eff_jobs, max(len(other_cases), 1)))
        if other_cases:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(execute_case, c, args.keep_tmp) for c in other_cases]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())

        if prof_cases:
            prof_workers = max(1, min(2, eff_jobs, len(prof_cases)))
            with concurrent.futures.ThreadPoolExecutor(max_workers=prof_workers) as ex:
                futs = [ex.submit(execute_case, c, args.keep_tmp) for c in prof_cases]
                for fut in concurrent.futures.as_completed(futs):
                    results.append(fut.result())
    finally:
        if owned_sock:
            stop_daemon(compiler_bin, owned_sock)
        if not args.keep_tmp:
            shutil.rmtree(shared_tmp, ignore_errors=True)

    results.sort(key=lambda r: (r.category, r.name))
    total_s = time.perf_counter() - t_start

    by_cat: Dict[str, List[TestResult]] = defaultdict(list)
    for r in results:
        by_cat[r.category].append(r)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    print(
        f"=== DWARF Conformance, GDB, Addr2line & Profiling Suite "
        f"({args.compiler}: {compiler_bin}) opts={','.join(opt_label(o) for o in opt_levels)} "
        f"verify={args.verify} ==="
    )
    for cat in sorted(by_cat):
        items = by_cat[cat]
        cat_pass = sum(1 for x in items if x.passed)
        print(f"\n[{cat}] {cat_pass}/{len(items)} passed")
        for r in items:
            if not r.passed or args.verbose:
                tag = "PASS" if r.passed else r.status
                detail = f" -- {r.message}" if r.message else ""
                print(f"  {tag:6s} {r.name:44s} ({r.elapsed_s*1000:5.0f}ms){detail}")

    print(f"\nSUMMARY: {passed}/{len(results)} passed, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "compiler": args.compiler,
            "compiler_bin": compiler_bin,
            "opt_levels": [opt_label(o) for o in opt_levels],
            "verify": args.verify,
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
