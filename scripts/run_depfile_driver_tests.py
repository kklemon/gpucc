#!/usr/bin/env python3
"""
Depfile (.d) Generation, Preprocessor Include Closure, Cache/Batch Isolation,
and GCC/Clang Driver Compatibility Test Suite.

Runs 32 deterministic test cases across four categories:
  - depfile_flags    : -MD, -MMD, -M, -MM, -MF, -MT, -MQ, -MP semantics
  - include_closure  : preprocessor edge cases (#if 0, macro-only headers,
                       diamond/#pragma once, computed #include, -include,
                       paths with spaces, relative nested includes, empty headers)
  - cache_and_batch  : TU cache hit .d emission, -MD/-MMD/-MP cache isolation,
                       24-way concurrent -c -MMD -MP micro-batching, header edit invalidation
  - driver_compat    : --version, -v, -dumpversion, -dumpmachine,
                       -print-search-dirs, -print-file-name=, -E -dM,
                       -fPIC/-fPIE predefined macros, -D/-U precedence,
                       -iquote/-isystem, -x c/-x none, warning & build flags

Supports --compiler {gcc,clang,gpucc,gpucc-client} and golden-verifies cleanly
against both gcc and clang.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "tests" / "depfile"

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


# ---------------------------------------------------------------------------
# Makefile .d Dependency Rule Parser
# ---------------------------------------------------------------------------

@dataclass
class DepRule:
    targets: List[str]
    prereqs: List[str]
    raw_targets: str
    raw_prereqs: str


class DepfileParseError(ValueError):
    pass


def _find_unescaped_colon(line: str) -> int:
    """Return index of first unescaped ':' in a Make rule line, or -1."""
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == ":":
            return i
        i += 1
    return -1


def parse_make_tokens(text: str) -> List[str]:
    """
    Tokenize a GNU Make target or prerequisite list from a compiler .d file.

    Handles:
      - Unescaped spaces / tabs as token separators
      - '\\ ' and '\\<TAB>' escaped whitespace
      - '\\#' escaped hash, '\\:' escaped colon
      - '$$' escaped dollar sign (GNU Make / -MQ escaping)
      - '\\\\' before special characters (' ', '\\t', '#', ':', '\\\\')
    """
    tokens: List[str] = []
    cur: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in (" ", "\t"):
            if cur:
                tokens.append("".join(cur))
                cur = []
            i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "$":
            cur.append("$")
            i += 2
            continue
        if ch == "\\" and i + 1 < n:
            nxt = text[i + 1]
            if nxt in (" ", "\t", "#", ":", "\\"):
                cur.append(nxt)
                i += 2
                continue
        cur.append(ch)
        i += 1
    if cur:
        tokens.append("".join(cur))
    return tokens


def parse_depfile(content: str) -> List[DepRule]:
    """
    Parse a Makefile .d depfile into a list of DepRule objects.
    Handles '\\' line continuations, escaped spaces/hashes/dollars,
    multi-target rules, and -MP phony header rules.
    """
    # Normalize CRLF and join line continuations ('\' immediately before '\n').
    normalized = content.replace("\r\n", "\n")
    joined_lines: List[str] = []
    buf: List[str] = []
    for raw_line in normalized.split("\n"):
        if raw_line.endswith("\\"):
            # Count trailing backslashes: odd count means line continuation.
            bs_count = len(raw_line) - len(raw_line.rstrip("\\"))
            if bs_count % 2 == 1:
                buf.append(raw_line[:-1])
                buf.append(" ")
                continue
        buf.append(raw_line)
        joined_lines.append("".join(buf))
        buf = []
    if buf:
        joined_lines.append("".join(buf))

    rules: List[DepRule] = []
    for line in joined_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        colon = _find_unescaped_colon(line)
        if colon < 0:
            raise DepfileParseError(f"Malformed depfile rule (missing ':'): {line!r}")
        raw_t = line[:colon].strip()
        raw_p = line[colon + 1 :].strip()
        targets = parse_make_tokens(raw_t)
        prereqs = parse_make_tokens(raw_p)
        if not targets:
            raise DepfileParseError(f"Depfile rule has empty target list: {line!r}")
        rules.append(DepRule(targets=targets, prereqs=prereqs, raw_targets=raw_t, raw_prereqs=raw_p))
    return rules


def resolve_dep_path(dep: str, cwd: Path) -> Path:
    p = Path(dep)
    if not p.is_absolute():
        p = cwd / p
    return Path(os.path.normpath(str(p.resolve())))


def has_dep_path(prereqs: Sequence[str], expected: Path, cwd: Path) -> bool:
    exp_res = Path(os.path.normpath(str(expected.resolve())))
    for d in prereqs:
        if resolve_dep_path(d, cwd) == exp_res:
            return True
    return False


def has_dep_basename(prereqs: Sequence[str], basename: str) -> bool:
    return any(os.path.basename(d) == basename for d in prereqs)


# ---------------------------------------------------------------------------
# ELF64 Verification Helpers
# ---------------------------------------------------------------------------

def verify_elf_object(obj_path: Path) -> Optional[str]:
    """Verify obj_path is a valid ELF64 x86-64 relocatable object (ET_REL)."""
    if not obj_path.is_file():
        return f"object file does not exist: {obj_path}"
    data = obj_path.read_bytes()
    if len(data) < 64:
        return f"object file truncated ({len(data)} < 64 bytes): {obj_path}"
    if data[:4] != ELF_MAGIC:
        return f"bad ELF magic in {obj_path}: {data[:4]!r}"
    if data[4] != 2 or data[5] != 1:
        return f"expected ELFCLASS64/ELFDATA2LSB in {obj_path}, got ({data[4]}, {data[5]})"
    e_type, e_machine, _ver, _entry, _phoff, e_shoff, _flags, _ehsz, _phent, _phnum, e_shent, e_shnum, _shstr = (
        struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    )
    if e_type != ET_REL:
        return f"expected ET_REL(1) in {obj_path}, got e_type={e_type}"
    if e_machine != EM_X86_64:
        return f"expected EM_X86_64(62) in {obj_path}, got e_machine={e_machine}"
    if e_shnum == 0 or e_shoff == 0:
        return f"missing section header table in {obj_path}"
    if e_shoff + e_shnum * e_shent > len(data):
        return f"section header table exceeds EOF in {obj_path}"
    return None


def verify_elf_executable(exe_path: Path) -> Optional[str]:
    """Verify exe_path is a valid ELF64 x86-64 executable (ET_EXEC or ET_DYN)."""
    if not exe_path.is_file():
        return f"executable does not exist: {exe_path}"
    data = exe_path.read_bytes()
    if len(data) < 64:
        return f"executable truncated ({len(data)} < 64 bytes): {exe_path}"
    if data[:4] != ELF_MAGIC:
        return f"bad ELF magic in {exe_path}: {data[:4]!r}"
    if data[4] != 2 or data[5] != 1:
        return f"expected ELFCLASS64/ELFDATA2LSB in {exe_path}"
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    if e_type not in (ET_EXEC, ET_DYN):
        return f"expected ET_EXEC(2) or ET_DYN(3) in {exe_path}, got e_type={e_type}"
    if e_machine != EM_X86_64:
        return f"expected EM_X86_64(62) in {exe_path}, got e_machine={e_machine}"
    return None


# ---------------------------------------------------------------------------
# Subprocess Execution & Compiler Context
# ---------------------------------------------------------------------------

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
    cwd: Path,
    timeout: float,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[int, str, str, bool, float]:
    """Run a command in its own process group; SIGKILL process group on timeout."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(cwd),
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


def check_crash(rc: int, out: str, err: str) -> Optional[str]:
    if rc < 0 or rc in CRASH_EXIT_CODES:
        return f"crash exit code {rc}"
    combined = out + "\n" + err
    for marker in CRASH_MARKERS:
        if marker in combined:
            return f"crash marker {marker!r}"
    return None


@dataclass
class RunContext:
    compiler: str
    compiler_bin: str
    daemon_sock: Optional[str]
    verify: bool
    timeout: float
    work_dir: Path

    @property
    def is_gpucc(self) -> bool:
        return self.compiler in ("gpucc", "gpucc-client")

    def build_cc_cmd(self, args: Sequence[str], is_compile: bool = True) -> List[str]:
        cmd = [self.compiler_bin]
        if self.compiler == "gpucc-client" and self.daemon_sock:
            cmd += ["--daemon-sock", self.daemon_sock]
        if self.verify and self.is_gpucc and is_compile:
            cmd.append("--verify")
        cmd.extend(args)
        return cmd

    def cc(
        self,
        args: Sequence[str],
        cwd: Optional[Path] = None,
        is_compile: bool = True,
    ) -> Tuple[int, str, str]:
        cmd = self.build_cc_cmd(args, is_compile=is_compile)
        rc, out, err, to, _ = run_cmd(cmd, cwd or self.work_dir, self.timeout)
        if to:
            raise AssertionError(f"TIMEOUT running {cmd}")
        crash = check_crash(rc, out, err)
        if crash:
            raise AssertionError(f"CRASH ({crash}) running {cmd}\nstderr:\n{err[-600:]}")
        return rc, out, err

    def cc_ok(
        self,
        args: Sequence[str],
        cwd: Optional[Path] = None,
        is_compile: bool = True,
    ) -> Tuple[str, str]:
        rc, out, err = self.cc(args, cwd=cwd, is_compile=is_compile)
        if rc != 0:
            raise AssertionError(
                f"Compiler failed (rc={rc}) for args={list(args)}\n"
                f"stdout: {out[-400:]}\nstderr: {err[-600:]}"
            )
        return out, err


def assert_elf_obj(obj_path: Path) -> None:
    err = verify_elf_object(obj_path)
    if err:
        raise AssertionError(f"ELF64 object verification failed: {err}")


def assert_elf_exe(exe_path: Path) -> None:
    err = verify_elf_executable(exe_path)
    if err:
        raise AssertionError(f"ELF64 executable verification failed: {err}")


def run_exe_expect(exe_path: Path, cwd: Path, expected_rc: int = 0, timeout: float = 10.0) -> None:
    rc, out, err, to, _ = run_cmd([str(exe_path)], cwd, timeout)
    if to:
        raise AssertionError(f"Executable timed out: {exe_path}")
    if rc != expected_rc:
        raise AssertionError(
            f"Executable {exe_path.name} exited with rc={rc}, expected {expected_rc} "
            f"(out={out!r}, err={err!r})"
        )


def assert_phony_rules_match(rules: List[DepRule], primary_src: Path, cwd: Path) -> None:
    """
    Verify -MP semantics:
      - Primary rule is rules[0]
      - Every header prerequisite (i.e. every prereq other than primary_src)
        has a corresponding phony rule `<hdr>:` with 0 prerequisites
      - Primary source file does NOT have a phony rule
    """
    if not rules:
        raise AssertionError("Depfile contains no rules")
    main_rule = rules[0]
    prim_res = Path(os.path.normpath(str(primary_src.resolve())))

    expected_headers = []
    for p in main_rule.prereqs:
        rp = resolve_dep_path(p, cwd)
        if rp != prim_res:
            expected_headers.append(rp)

    phony_targets = set()
    for r in rules[1:]:
        if r.prereqs:
            raise AssertionError(f"Expected empty phony rule, got prereqs={r.prereqs} for {r.targets}")
        for t in r.targets:
            phony_targets.add(resolve_dep_path(t, cwd))

    if prim_res in phony_targets:
        raise AssertionError(f"Primary source file {primary_src} must NOT have a -MP phony target")

    missing = [str(h) for h in expected_headers if h not in phony_targets]
    if missing:
        raise AssertionError(f"Missing -MP phony targets for headers: {missing}")


# ---------------------------------------------------------------------------
# Test Registry & Test Cases
# ---------------------------------------------------------------------------

@dataclass
class TestSpec:
    category: str
    name: str
    fn: Callable[[RunContext], None]

    @property
    def full_name(self) -> str:
        return f"{self.category}/{self.name}"


TESTS: List[TestSpec] = []


def register_test(category: str, name: str):
    def deco(fn: Callable[[RunContext], None]):
        TESTS.append(TestSpec(category=category, name=name, fn=fn))
        return fn
    return deco


# ===========================================================================
# Category 1: depfile_flags (10 tests)
# ===========================================================================

@register_test("depfile_flags", "01_md_explicit_mf_mt")
def test_md_explicit_mf_mt(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"
    local_b = FIXTURES_DIR / "basic" / "local_b.h"
    out_dir = ctx.work_dir / "custom"
    out_dir.mkdir(parents=True)

    ctx.cc_ok([
        "-MD",
        "-MT", "custom/target.o",
        "-MF", "custom/target.o.d",
        "-c", str(src),
        "-o", "custom/target.o",
    ])
    obj = ctx.work_dir / "custom" / "target.o"
    dep = ctx.work_dir / "custom" / "target.o.d"
    assert_elf_obj(obj)
    assert dep.is_file(), "depfile custom/target.o.d was not created"

    rules = parse_depfile(dep.read_text(encoding="utf-8"))
    assert len(rules) == 1, f"expected 1 rule without -MP, got {len(rules)}"
    r = rules[0]
    assert r.targets == ["custom/target.o"], f"unexpected targets: {r.targets}"
    assert has_dep_path(r.prereqs, src, ctx.work_dir), f"missing src.c in {r.prereqs}"
    assert has_dep_path(r.prereqs, local_a, ctx.work_dir), f"missing local_a.h in {r.prereqs}"
    assert has_dep_path(r.prereqs, local_b, ctx.work_dir), f"missing local_b.h in {r.prereqs}"
    assert has_dep_basename(r.prereqs, "stdint.h"), f"-MD must include <stdint.h>, got {r.prereqs}"


@register_test("depfile_flags", "02_mmd_excludes_system_and_isystem")
def test_mmd_excludes_system_and_isystem(ctx: RunContext) -> None:
    base = FIXTURES_DIR / "sys_vs_user"
    src = base / "src.c"
    user_inc = base / "user_inc"
    sys_inc = base / "sys_inc"
    user_h = user_inc / "user.h"
    sys_ext_h = sys_inc / "sys_ext.h"

    # Case A: -MMD must include user.h and EXCLUDE sys_ext.h, stdint.h, stdio.h
    ctx.cc_ok([
        "-MMD",
        "-isystem", str(sys_inc),
        "-I", str(user_inc),
        "-MF", "out_mmd.d",
        "-c", str(src),
        "-o", "out_mmd.o",
    ])
    assert_elf_obj(ctx.work_dir / "out_mmd.o")
    mmd_rules = parse_depfile((ctx.work_dir / "out_mmd.d").read_text(encoding="utf-8"))
    assert len(mmd_rules) == 1
    mp = mmd_rules[0].prereqs
    assert has_dep_path(mp, src, ctx.work_dir), f"-MMD missing src.c: {mp}"
    assert has_dep_path(mp, user_h, ctx.work_dir), f"-MMD missing user.h: {mp}"
    assert not has_dep_path(mp, sys_ext_h, ctx.work_dir), f"-MMD must exclude -isystem header sys_ext.h: {mp}"
    assert not has_dep_basename(mp, "sys_ext.h"), f"-MMD must exclude sys_ext.h: {mp}"
    assert not has_dep_basename(mp, "stdint.h"), f"-MMD must exclude <stdint.h>: {mp}"
    assert not has_dep_basename(mp, "stdio.h"), f"-MMD must exclude <stdio.h>: {mp}"

    # Case B: -MD with identical include flags MUST include user.h, sys_ext.h, and system headers
    ctx.cc_ok([
        "-MD",
        "-isystem", str(sys_inc),
        "-I", str(user_inc),
        "-MF", "out_md.d",
        "-c", str(src),
        "-o", "out_md.o",
    ])
    assert_elf_obj(ctx.work_dir / "out_md.o")
    md_rules = parse_depfile((ctx.work_dir / "out_md.d").read_text(encoding="utf-8"))
    assert len(md_rules) == 1
    dp = md_rules[0].prereqs
    assert has_dep_path(dp, src, ctx.work_dir), f"-MD missing src.c: {dp}"
    assert has_dep_path(dp, user_h, ctx.work_dir), f"-MD missing user.h: {dp}"
    assert has_dep_path(dp, sys_ext_h, ctx.work_dir), f"-MD must include -isystem header sys_ext.h: {dp}"
    assert has_dep_basename(dp, "stdint.h"), f"-MD must include <stdint.h>: {dp}"
    assert has_dep_basename(dp, "stdio.h"), f"-MD must include <stdio.h>: {dp}"


@register_test("depfile_flags", "03_multiple_mt_and_mq_escaping")
def test_multiple_mt_and_mq_escaping(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"

    ctx.cc_ok([
        "-MMD",
        "-MT", "first.o",
        "-MT", "second.o",
        "-MQ", "dir$1/sp target#2.o",
        "-MF", "multi.d",
        "-c", str(src),
        "-o", "out.o",
    ])
    assert_elf_obj(ctx.work_dir / "out.o")
    raw = (ctx.work_dir / "multi.d").read_text(encoding="utf-8")
    rules = parse_depfile(raw)
    assert len(rules) == 1
    r = rules[0]
    expected_escaped = r"dir$$1/sp\ target\#2.o"
    assert expected_escaped in r.raw_targets, (
        f"expected Make-escaped target {expected_escaped!r} in raw_targets={r.raw_targets!r}"
    )
    assert r.targets == ["first.o", "second.o", "dir$1/sp target#2.o"], (
        f"unexpected parsed targets: {r.targets}"
    )
    assert has_dep_path(r.prereqs, src, ctx.work_dir)
    assert has_dep_path(r.prereqs, local_a, ctx.work_dir)


@register_test("depfile_flags", "04_mp_phony_targets_and_make_delete")
def test_mp_phony_targets_and_make_delete(ctx: RunContext) -> None:
    # Copy editable source & headers into isolated temp dir so we can delete a header
    # and verify GNU make succeeds cleanly when rebuilding using the -MP depfile.
    hdr1 = ctx.work_dir / "keep.h"
    hdr2 = ctx.work_dir / "removable.h"
    src = ctx.work_dir / "unit.c"
    hdr1.write_text("#define KEEP_V 10\n", encoding="utf-8")
    hdr2.write_text("#define REM_V 20\n", encoding="utf-8")
    src.write_text(
        '#include "keep.h"\n#include "removable.h"\n'
        "int unit_val(void) { return KEEP_V + REM_V; }\n",
        encoding="utf-8",
    )

    ctx.cc_ok(["-MMD", "-MP", "-MF", "unit.d", "-c", "unit.c", "-o", "unit.o"])
    assert_elf_obj(ctx.work_dir / "unit.o")
    rules = parse_depfile((ctx.work_dir / "unit.d").read_text(encoding="utf-8"))
    assert rules[0].targets == ["unit.o"]
    assert has_dep_path(rules[0].prereqs, src, ctx.work_dir)
    assert has_dep_path(rules[0].prereqs, hdr1, ctx.work_dir)
    assert has_dep_path(rules[0].prereqs, hdr2, ctx.work_dir)
    assert_phony_rules_match(rules, src, ctx.work_dir)

    # Delete removable.h and remove its #include from unit.c, then run `make`
    # while unit.d STILL references removable.h. With -MP phony targets, make MUST succeed!
    hdr2.unlink()
    time.sleep(0.02)
    src.write_text(
        '#include "keep.h"\nint unit_val(void) { return KEEP_V; }\n',
        encoding="utf-8",
    )
    os.utime(src, (time.time() + 2, time.time() + 2))

    cc_cmd_parts = ctx.build_cc_cmd(["-MMD", "-MP", "-MF", "unit.d", "-c", "unit.c", "-o", "unit.o"])
    cc_cmd_str = " ".join(shlex.quote(p) for p in cc_cmd_parts)
    makefile = ctx.work_dir / "Makefile"
    makefile.write_text(
        f"all: unit.o\n\n"
        f"unit.o: unit.c\n"
        f"\t{cc_cmd_str}\n\n"
        f"-include unit.d\n",
        encoding="utf-8",
    )
    rc, out, err, to, _ = run_cmd(["make", "-f", "Makefile"], ctx.work_dir, ctx.timeout)
    assert not to and rc == 0, f"make failed after header deletion with -MP: rc={rc}\nout={out}\nerr={err}"
    assert_elf_obj(ctx.work_dir / "unit.o")

    # After rebuild, unit.d must no longer list removable.h
    rules2 = parse_depfile((ctx.work_dir / "unit.d").read_text(encoding="utf-8"))
    assert not has_dep_basename(rules2[0].prereqs, "removable.h"), (
        f"rebuilt depfile still mentions deleted header: {rules2[0].prereqs}"
    )


@register_test("depfile_flags", "05_default_mf_mt_with_o")
def test_default_mf_mt_with_o(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "sub" / "foo.c"
    hdr = FIXTURES_DIR / "basic" / "sub" / "foo_hdr.h"
    (ctx.work_dir / "outdir").mkdir()

    # Standard .o output -> outdir/bar.d with target outdir/bar.o
    ctx.cc_ok(["-MMD", "-c", str(src), "-o", "outdir/bar.o"])
    assert_elf_obj(ctx.work_dir / "outdir" / "bar.o")
    dep1 = ctx.work_dir / "outdir" / "bar.d"
    assert dep1.is_file(), "default depfile outdir/bar.d not created"
    rules1 = parse_depfile(dep1.read_text(encoding="utf-8"))
    assert len(rules1) == 1
    assert rules1[0].targets == ["outdir/bar.o"], f"unexpected target: {rules1[0].targets}"
    assert has_dep_path(rules1[0].prereqs, src, ctx.work_dir)
    assert has_dep_path(rules1[0].prereqs, hdr, ctx.work_dir)

    # Non-.o suffix output -> outdir/baz.d with target outdir/baz.obj
    ctx.cc_ok(["-MMD", "-c", str(src), "-o", "outdir/baz.obj"])
    assert_elf_obj(ctx.work_dir / "outdir" / "baz.obj")
    dep2 = ctx.work_dir / "outdir" / "baz.d"
    assert dep2.is_file(), "default depfile outdir/baz.d not created for .obj output"
    rules2 = parse_depfile(dep2.read_text(encoding="utf-8"))
    assert rules2[0].targets == ["outdir/baz.obj"], f"unexpected target: {rules2[0].targets}"


@register_test("depfile_flags", "06_default_mf_mt_no_o")
def test_default_mf_mt_no_o(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "sub" / "foo.c"
    hdr = FIXTURES_DIR / "basic" / "sub" / "foo_hdr.h"

    ctx.cc_ok(["-MMD", "-c", str(src)])
    obj = ctx.work_dir / "foo.o"
    dep = ctx.work_dir / "foo.d"
    assert_elf_obj(obj)
    assert dep.is_file(), "default depfile cwd/foo.d not created when -o omitted"

    rules = parse_depfile(dep.read_text(encoding="utf-8"))
    assert len(rules) == 1
    assert rules[0].targets == ["foo.o"], f"expected target ['foo.o'], got {rules[0].targets}"
    assert has_dep_path(rules[0].prereqs, src, ctx.work_dir)
    assert has_dep_path(rules[0].prereqs, hdr, ctx.work_dir)


@register_test("depfile_flags", "07_compile_link_md_and_mmd")
def test_compile_link_md_and_mmd(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "single_main.c"
    hdr = FIXTURES_DIR / "basic" / "local_a.h"

    # Case A: single-TU compile+link with -MD -o app (default app.d)
    d1 = ctx.work_dir / "cl_md"
    d1.mkdir()
    ctx.cc_ok(["-MD", str(src), "-o", "app"], cwd=d1)
    assert_elf_exe(d1 / "app")
    run_exe_expect(d1 / "app", d1, expected_rc=0)
    dep1 = d1 / "app.d"
    assert dep1.is_file(), f"expected app.d alongside executable, got {[p.name for p in d1.iterdir()]}"
    r1 = parse_depfile(dep1.read_text(encoding="utf-8"))[0]
    assert r1.targets == ["app"], f"expected target ['app'], got {r1.targets}"
    assert has_dep_path(r1.prereqs, src, d1)
    assert has_dep_path(r1.prereqs, hdr, d1)
    assert has_dep_basename(r1.prereqs, "stdint.h"), f"-MD link missing stdint.h: {r1.prereqs}"

    # Case B: single-TU compile+link with -MMD -MF app_mmd.d -o app2
    d2 = ctx.work_dir / "cl_mmd"
    d2.mkdir()
    ctx.cc_ok(["-MMD", "-MF", "app_mmd.d", str(src), "-o", "app2"], cwd=d2)
    assert_elf_exe(d2 / "app2")
    run_exe_expect(d2 / "app2", d2, expected_rc=0)
    dep2 = d2 / "app_mmd.d"
    assert dep2.is_file(), "expected app_mmd.d"
    r2 = parse_depfile(dep2.read_text(encoding="utf-8"))[0]
    assert r2.targets == ["app2"], f"expected target ['app2'], got {r2.targets}"
    assert has_dep_path(r2.prereqs, src, d2)
    assert has_dep_path(r2.prereqs, hdr, d2)
    assert not has_dep_basename(r2.prereqs, "stdint.h"), f"-MMD link must exclude stdint.h: {r2.prereqs}"


@register_test("depfile_flags", "08_preprocess_only_MM_stdout")
def test_preprocess_only_MM_stdout(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"
    local_b = FIXTURES_DIR / "basic" / "local_b.h"

    out, _ = ctx.cc_ok(["-MM", str(src)], is_compile=False)
    # Must NOT emit src.o, a.out, or src.d
    created = [p.name for p in ctx.work_dir.iterdir()]
    assert not created, f"-MM without -MF/-o must not create output files, found {created}"

    rules = parse_depfile(out)
    assert len(rules) == 1, f"expected 1 rule on stdout, got {len(rules)}: {out!r}"
    r = rules[0]
    assert r.targets == ["src.o"], f"expected default target ['src.o'], got {r.targets}"
    assert has_dep_path(r.prereqs, src, ctx.work_dir)
    assert has_dep_path(r.prereqs, local_a, ctx.work_dir)
    assert has_dep_path(r.prereqs, local_b, ctx.work_dir)
    assert not has_dep_basename(r.prereqs, "stdint.h"), f"-MM must exclude stdint.h: {r.prereqs}"


@register_test("depfile_flags", "09_preprocess_only_M_and_MM_to_file")
def test_preprocess_only_M_and_MM_to_file(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"
    local_b = FIXTURES_DIR / "basic" / "local_b.h"

    # Case A: -M -MF deps_m.d src.c (includes system headers, no object/exe)
    da = ctx.work_dir / "case_m"
    da.mkdir()
    ctx.cc_ok(["-M", "-MF", "deps_m.d", str(src)], cwd=da, is_compile=False)
    assert sorted(p.name for p in da.iterdir()) == ["deps_m.d"]
    ra = parse_depfile((da / "deps_m.d").read_text(encoding="utf-8"))[0]
    assert ra.targets == ["src.o"]
    assert has_dep_path(ra.prereqs, src, da)
    assert has_dep_path(ra.prereqs, local_a, da)
    assert has_dep_basename(ra.prereqs, "stdint.h"), f"-M must include stdint.h: {ra.prereqs}"

    # Case B: -MM -MT custom.o -MP -MF deps_mm.d src.c
    db = ctx.work_dir / "case_mm"
    db.mkdir()
    ctx.cc_ok(["-MM", "-MT", "custom.o", "-MP", "-MF", "deps_mm.d", str(src)], cwd=db, is_compile=False)
    assert sorted(p.name for p in db.iterdir()) == ["deps_mm.d"]
    rb_all = parse_depfile((db / "deps_mm.d").read_text(encoding="utf-8"))
    assert rb_all[0].targets == ["custom.o"]
    assert has_dep_path(rb_all[0].prereqs, local_a, db)
    assert has_dep_path(rb_all[0].prereqs, local_b, db)
    assert not has_dep_basename(rb_all[0].prereqs, "stdint.h")
    assert_phony_rules_match(rb_all, src, db)

    # Case C: -MM -o deps_o.d src.c (-o directs depfile output when -M/-MM is used)
    dc = ctx.work_dir / "case_mmo"
    dc.mkdir()
    ctx.cc_ok(["-MM", "-o", "deps_o.d", str(src)], cwd=dc, is_compile=False)
    assert sorted(p.name for p in dc.iterdir()) == ["deps_o.d"]
    rc_rules = parse_depfile((dc / "deps_o.d").read_text(encoding="utf-8"))
    assert rc_rules[0].targets == ["src.o"]
    assert has_dep_path(rc_rules[0].prereqs, local_a, dc)


@register_test("depfile_flags", "10_attached_flags_mf_mt_mq")
def test_attached_flags_mf_mt_mq(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"

    ctx.cc_ok([
        "-MMD",
        "-MFattached.d",
        "-MTatt_one.o",
        "-MQatt$two.o",
        "-c", str(src),
        "-o", "out.o",
    ])
    assert_elf_obj(ctx.work_dir / "out.o")
    dep = ctx.work_dir / "attached.d"
    assert dep.is_file(), "attached -MFattached.d was not created"
    rules = parse_depfile(dep.read_text(encoding="utf-8"))
    assert len(rules) == 1
    assert "att$$two.o" in rules[0].raw_targets, f"expected escaped att$$two.o in {rules[0].raw_targets!r}"
    assert rules[0].targets == ["att_one.o", "att$two.o"], f"got targets={rules[0].targets}"
    assert has_dep_path(rules[0].prereqs, src, ctx.work_dir)
    assert has_dep_path(rules[0].prereqs, local_a, ctx.work_dir)


# ===========================================================================
# Category 2: include_closure (8 tests)
# ===========================================================================

@register_test("include_closure", "01_if0_dead_include_excluded")
def test_if0_dead_include_excluded(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "if0_src.c"
    live_h = inc_dir / "live_branch.h"

    ctx.cc_ok(["-DENABLE_LIVE=1", "-MMD", "-MF", "if0.d", "-c", str(src), "-o", "if0.o"])
    assert_elf_obj(ctx.work_dir / "if0.o")
    prereqs = parse_depfile((ctx.work_dir / "if0.d").read_text(encoding="utf-8"))[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, live_h, ctx.work_dir), f"missing live_branch.h in {prereqs}"
    assert not has_dep_basename(prereqs, "nonexistent_dead_12345.h"), f"#if 0 dead header leaked into {prereqs}"
    assert not has_dep_basename(prereqs, "dead_branch.h"), f"disabled #ifdef header leaked into {prereqs}"


@register_test("include_closure", "02_macro_only_header_zero_tokens")
def test_macro_only_header_zero_tokens(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "macro_only_src.c"
    cfg_h = inc_dir / "config_defines.h"
    sub_h = inc_dir / "sub_defines.h"

    ctx.cc_ok(["-MMD", "-MP", "-MF", "macro_only.d", "-c", str(src), "-o", "macro_only.o"])
    assert_elf_obj(ctx.work_dir / "macro_only.o")
    rules = parse_depfile((ctx.work_dir / "macro_only.d").read_text(encoding="utf-8"))
    prereqs = rules[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, cfg_h, ctx.work_dir), f"macro-only config_defines.h missing from {prereqs}"
    assert has_dep_path(prereqs, sub_h, ctx.work_dir), f"nested macro-only sub_defines.h missing from {prereqs}"
    assert_phony_rules_match(rules, src, ctx.work_dir)


@register_test("include_closure", "03_diamond_and_pragma_once_dedup")
def test_diamond_and_pragma_once_dedup(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "diamond_src.c"
    a_h = inc_dir / "a.h"
    b_h = inc_dir / "b.h"
    once_h = inc_dir / "common_once.h"
    guard_h = inc_dir / "common_guard.h"

    ctx.cc_ok(["-MMD", "-MF", "diamond.d", "-c", str(src), "-o", "diamond.o"])
    assert_elf_obj(ctx.work_dir / "diamond.o")
    prereqs = parse_depfile((ctx.work_dir / "diamond.d").read_text(encoding="utf-8"))[0].prereqs

    for expected in (src, a_h, b_h, once_h, guard_h):
        assert has_dep_path(prereqs, expected, ctx.work_dir), f"missing {expected.name} in {prereqs}"

    # Verify no duplicate explosion in prerequisites
    resolved = [resolve_dep_path(p, ctx.work_dir) for p in prereqs]
    assert len(resolved) == len(set(resolved)), f"duplicate entries in diamond .d: {prereqs}"

    # Link and run to verify both #pragma once and include-guard definitions compiled properly
    ctx.cc_ok(["diamond.o", "-o", "diamond_exe"])
    assert_elf_exe(ctx.work_dir / "diamond_exe")
    run_exe_expect(ctx.work_dir / "diamond_exe", ctx.work_dir, expected_rc=0)


@register_test("include_closure", "04_computed_macro_include")
def test_computed_macro_include(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "computed_src.c"
    quote_h = inc_dir / "computed_target.h"
    angle_h = inc_dir / "inc_angle" / "computed_angle.h"

    ctx.cc_ok([
        "-I", str(inc_dir / "inc_angle"),
        "-MMD", "-MF", "computed.d",
        "-c", str(src), "-o", "computed.o",
    ])
    assert_elf_obj(ctx.work_dir / "computed.o")
    prereqs = parse_depfile((ctx.work_dir / "computed.d").read_text(encoding="utf-8"))[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, quote_h, ctx.work_dir), f"missing computed_target.h in {prereqs}"
    assert has_dep_path(prereqs, angle_h, ctx.work_dir), f"missing computed_angle.h in {prereqs}"


@register_test("include_closure", "05_force_include_cli")
def test_force_include_cli(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "forced_src.c"
    pre_h = inc_dir / "forced_pre.h"
    nested_h = inc_dir / "forced_nested.h"

    ctx.cc_ok([
        "-include", str(pre_h),
        "-MMD", "-MP", "-MF", "forced.d",
        "-c", str(src), "-o", "forced.o",
    ])
    assert_elf_obj(ctx.work_dir / "forced.o")
    rules = parse_depfile((ctx.work_dir / "forced.d").read_text(encoding="utf-8"))
    prereqs = rules[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, pre_h, ctx.work_dir), f"missing -include header forced_pre.h in {prereqs}"
    assert has_dep_path(prereqs, nested_h, ctx.work_dir), f"missing nested forced_nested.h in {prereqs}"
    assert_phony_rules_match(rules, src, ctx.work_dir)


@register_test("include_closure", "06_paths_with_spaces_and_make")
def test_paths_with_spaces_and_make(ctx: RunContext) -> None:
    sp_dir = ctx.work_dir / "dir with spaces"
    nested_dir = sp_dir / "nested sub"
    nested_dir.mkdir(parents=True)

    deep_h = nested_dir / "deep hdr.h"
    spaced_h = sp_dir / "spaced header.h"
    src = ctx.work_dir / "spaced_src.c"

    deep_h.write_text("#define DEEP_SP_VAL 30\n", encoding="utf-8")
    spaced_h.write_text('#include "nested sub/deep hdr.h"\n#define SPACED_VAL (12 + DEEP_SP_VAL)\n', encoding="utf-8")
    src.write_text('#include "dir with spaces/spaced header.h"\nint sp_fn(void) { return SPACED_VAL; }\n', encoding="utf-8")

    ctx.cc_ok(["-MMD", "-MP", "-MF", "spaced.d", "-c", "spaced_src.c", "-o", "spaced.o"])
    assert_elf_obj(ctx.work_dir / "spaced.o")
    raw = (ctx.work_dir / "spaced.d").read_text(encoding="utf-8")
    assert r"\ " in raw, f"expected escaped spaces ('\\ ') in depfile:\n{raw}"

    rules = parse_depfile(raw)
    assert rules[0].targets == ["spaced.o"]
    assert has_dep_path(rules[0].prereqs, src, ctx.work_dir)
    assert has_dep_path(rules[0].prereqs, spaced_h, ctx.work_dir), f"missing spaced header.h in {rules[0].prereqs}"
    assert has_dep_path(rules[0].prereqs, deep_h, ctx.work_dir), f"missing deep hdr.h in {rules[0].prereqs}"
    assert_phony_rules_match(rules, src, ctx.work_dir)

    # Verify GNU make parses the generated depfile cleanly with exit code 0
    makefile = ctx.work_dir / "Makefile"
    makefile.write_text(
        "all: spaced.o\n\n"
        "spaced.o: spaced_src.c\n"
        "\t@true\n\n"
        "include spaced.d\n",
        encoding="utf-8",
    )
    rc, out, err, to, _ = run_cmd(["make", "-f", "Makefile"], ctx.work_dir, ctx.timeout)
    assert not to and rc == 0, f"make failed to parse depfile with spaces: rc={rc}\nout={out}\nerr={err}\ndep:\n{raw}"


@register_test("include_closure", "07_nested_relative_include_dirs")
def test_nested_relative_include_dirs(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "rel_src.c"
    entry_h = inc_dir / "sub1" / "entry.h"
    sibling_h = inc_dir / "sub2" / "sibling.h"
    leaf_h = inc_dir / "sub1" / "inner" / "leaf.h"

    ctx.cc_ok(["-MMD", "-MF", "rel.d", "-c", str(src), "-o", "rel.o"])
    assert_elf_obj(ctx.work_dir / "rel.o")
    prereqs = parse_depfile((ctx.work_dir / "rel.d").read_text(encoding="utf-8"))[0].prereqs
    for exp in (src, entry_h, sibling_h, leaf_h):
        assert has_dep_path(prereqs, exp, ctx.work_dir), f"missing {exp} in {prereqs}"


@register_test("include_closure", "08_empty_header_and_multiline_deps")
def test_empty_header_and_multiline_deps(ctx: RunContext) -> None:
    inc_dir = FIXTURES_DIR / "include_closure"
    src = inc_dir / "empty_and_many_src.c"
    empty_h = inc_dir / "empty.h"

    ctx.cc_ok(["-MMD", "-MP", "-MF", "many.d", "-c", str(src), "-o", "many.o"])
    assert_elf_obj(ctx.work_dir / "many.o")
    raw = (ctx.work_dir / "many.d").read_text(encoding="utf-8")
    rules = parse_depfile(raw)
    prereqs = rules[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, empty_h, ctx.work_dir), f"0-byte empty.h missing from {prereqs}"
    for i in range(1, 12):
        h = inc_dir / "many" / f"h{i:02d}.h"
        assert has_dep_path(prereqs, h, ctx.work_dir), f"missing h{i:02d}.h in {prereqs}"
    assert_phony_rules_match(rules, src, ctx.work_dir)

    # Verify GNU make accepts multi-line wrapped .d cleanly
    makefile = ctx.work_dir / "Makefile"
    makefile.write_text("all: many.o\n\nmany.o:\n\t@true\n\ninclude many.d\n", encoding="utf-8")
    rc, out, err, to, _ = run_cmd(["make", "-f", "Makefile"], ctx.work_dir, ctx.timeout)
    assert not to and rc == 0, f"make failed on multi-line depfile: rc={rc}\nerr={err}"


# ===========================================================================
# Category 3: cache_and_batch (4 tests)
# ===========================================================================

@register_test("cache_and_batch", "01_tu_cache_hit_still_emits_depfile")
def test_tu_cache_hit_still_emits_depfile(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"
    local_b = FIXTURES_DIR / "basic" / "local_b.h"

    (ctx.work_dir / "dir1").mkdir()
    (ctx.work_dir / "dir2").mkdir()

    # First compile (cold cache on gpucc-client)
    ctx.cc_ok([
        "-O2", "-MMD", "-MP",
        "-MT", "dir1/same.o",
        "-MF", "dir1/same.o.d",
        "-c", str(src),
        "-o", "dir1/same.o",
    ])
    # Second compile of identical TU into a different output path (100% .gtup cache hit!)
    ctx.cc_ok([
        "-O2", "-MMD", "-MP",
        "-MT", "dir2/same.o",
        "-MF", "dir2/same.o.d",
        "-c", str(src),
        "-o", "dir2/same.o",
    ])

    for dname in ("dir1", "dir2"):
        obj = ctx.work_dir / dname / "same.o"
        dep = ctx.work_dir / dname / "same.o.d"
        assert_elf_obj(obj)
        assert dep.is_file(), f"depfile missing on {dname} (possible cache-hit drop!)"
        rules = parse_depfile(dep.read_text(encoding="utf-8"))
        assert rules[0].targets == [f"{dname}/same.o"], (
            f"wrong target in {dname}/same.o.d: {rules[0].targets}"
        )
        assert has_dep_path(rules[0].prereqs, src, ctx.work_dir)
        assert has_dep_path(rules[0].prereqs, local_a, ctx.work_dir)
        assert has_dep_path(rules[0].prereqs, local_b, ctx.work_dir)
        assert not has_dep_basename(rules[0].prereqs, "stdint.h")
        assert_phony_rules_match(rules, src, ctx.work_dir)


@register_test("cache_and_batch", "02_cache_hit_md_vs_mmd_isolation")
def test_cache_hit_md_vs_mmd_isolation(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "basic" / "src.c"
    local_a = FIXTURES_DIR / "basic" / "local_a.h"

    # 1. -MMD (no system headers, no -MP)
    ctx.cc_ok(["-O1", "-MMD", "-MT", "a.o", "-MF", "a.d", "-c", str(src), "-o", "a.o"])
    # 2. -MD (same TU! MUST include system headers!)
    ctx.cc_ok(["-O1", "-MD", "-MT", "b.o", "-MF", "b.d", "-c", str(src), "-o", "b.o"])
    # 3. -MMD -MP (same TU! MUST exclude system headers AND emit phony rules!)
    ctx.cc_ok(["-O1", "-MMD", "-MP", "-MT", "c.o", "-MF", "c.d", "-c", str(src), "-o", "c.o"])

    for name in ("a.o", "b.o", "c.o"):
        assert_elf_obj(ctx.work_dir / name)

    ra = parse_depfile((ctx.work_dir / "a.d").read_text(encoding="utf-8"))
    rb = parse_depfile((ctx.work_dir / "b.d").read_text(encoding="utf-8"))
    rc = parse_depfile((ctx.work_dir / "c.d").read_text(encoding="utf-8"))

    assert len(ra) == 1 and ra[0].targets == ["a.o"]
    assert has_dep_path(ra[0].prereqs, local_a, ctx.work_dir)
    assert not has_dep_basename(ra[0].prereqs, "stdint.h"), "a.d (-MMD) leaked system header"

    assert len(rb) == 1 and rb[0].targets == ["b.o"]
    assert has_dep_path(rb[0].prereqs, local_a, ctx.work_dir)
    assert has_dep_basename(rb[0].prereqs, "stdint.h"), "b.d (-MD) missing system header after -MMD cache hit"

    assert rc[0].targets == ["c.o"]
    assert has_dep_path(rc[0].prereqs, local_a, ctx.work_dir)
    assert not has_dep_basename(rc[0].prereqs, "stdint.h"), "c.d (-MMD -MP) leaked system header"
    assert_phony_rules_match(rc, src, ctx.work_dir)


@register_test("cache_and_batch", "03_concurrent_24way_microbatch_depfiles")
def test_concurrent_24way_microbatch_depfiles(ctx: RunContext) -> None:
    n_tus = 24
    common_h = ctx.work_dir / "common.h"
    common_h.write_text("#ifndef BATCH_COMMON_H\n#define BATCH_COMMON_H\n#define COMMON_BASE 10\n#endif\n", encoding="utf-8")

    tu_paths: List[Path] = []
    uniq_paths: List[Path] = []
    for i in range(n_tus):
        uh = ctx.work_dir / f"uniq_{i:02d}.h"
        uh.write_text(f"#define UNIQ_VAL_{i:02d} {i + 1}\n", encoding="utf-8")
        uniq_paths.append(uh)
        tc = ctx.work_dir / f"tu_{i:02d}.c"
        tc.write_text(
            '#include "common.h"\n'
            f'#include "uniq_{i:02d}.h"\n'
            f"int fn_{i:02d}(void) {{ return COMMON_BASE + UNIQ_VAL_{i:02d}; }}\n",
            encoding="utf-8",
        )
        tu_paths.append(tc)

    # Launch all 24 compiles simultaneously via a barrier to stress daemon micro-batching
    barrier = threading.Barrier(n_tus)
    errors: List[str] = []
    err_lock = threading.Lock()

    def worker(idx: int) -> None:
        try:
            barrier.wait(timeout=10.0)
            ctx.cc_ok([
                "-O2", "-MMD", "-MP",
                "-MT", f"obj_{idx:02d}.o",
                "-MF", f"obj_{idx:02d}.o.d",
                "-c", f"tu_{idx:02d}.c",
                "-o", f"obj_{idx:02d}.o",
            ])
        except Exception as exc:
            with err_lock:
                errors.append(f"worker {idx:02d}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_tus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, "24-way microbatch compile errors:\n" + "\n".join(errors[:5])

    # Verify every single .o and .o.d has exact isolation (zero cross-contamination!)
    for i in range(n_tus):
        obj = ctx.work_dir / f"obj_{i:02d}.o"
        dep = ctx.work_dir / f"obj_{i:02d}.o.d"
        assert_elf_obj(obj)
        assert dep.is_file(), f"missing depfile {dep.name}"
        rules = parse_depfile(dep.read_text(encoding="utf-8"))
        assert rules[0].targets == [f"obj_{i:02d}.o"], f"wrong target in {dep.name}: {rules[0].targets}"
        prereqs = rules[0].prereqs
        assert has_dep_path(prereqs, tu_paths[i], ctx.work_dir), f"{dep.name} missing tu_{i:02d}.c"
        assert has_dep_path(prereqs, common_h, ctx.work_dir), f"{dep.name} missing common.h"
        assert has_dep_path(prereqs, uniq_paths[i], ctx.work_dir), f"{dep.name} missing uniq_{i:02d}.h"
        for j in range(n_tus):
            if j != i:
                assert not has_dep_basename(prereqs, f"uniq_{j:02d}.h"), (
                    f"CROSS-CONTAMINATION: {dep.name} contains uniq_{j:02d}.h!"
                )
        assert_phony_rules_match(rules, tu_paths[i], ctx.work_dir)

    # Link all 24 objects with a driver main() and verify exact sum
    expected_sum = sum(10 + (i + 1) for i in range(n_tus))
    decls = "\n".join(f"extern int fn_{i:02d}(void);" for i in range(n_tus))
    calls = " + ".join(f"fn_{i:02d}()" for i in range(n_tus))
    driver_c = ctx.work_dir / "driver.c"
    driver_c.write_text(
        f"{decls}\n"
        f"int main(void) {{\n"
        f"    int s = {calls};\n"
        f"    return (s == {expected_sum}) ? 0 : 1;\n"
        f"}}\n",
        encoding="utf-8",
    )
    ctx.cc_ok(["-O2", "-c", "driver.c", "-o", "driver.o"])
    objs = [f"obj_{i:02d}.o" for i in range(n_tus)] + ["driver.o"]
    ctx.cc_ok(objs + ["-o", "batch_app"])
    assert_elf_exe(ctx.work_dir / "batch_app")
    run_exe_expect(ctx.work_dir / "batch_app", ctx.work_dir, expected_rc=0)


@register_test("cache_and_batch", "04_header_edit_invalidates_depfile")
def test_header_edit_invalidates_depfile(ctx: RunContext) -> None:
    ver1 = ctx.work_dir / "ver1.h"
    ver2 = ctx.work_dir / "ver2.h"
    switch_h = ctx.work_dir / "switch.h"
    src = ctx.work_dir / "main.c"

    ver1.write_text("#define VER_VAL 11\n", encoding="utf-8")
    ver2.write_text("#define VER_VAL 22\n", encoding="utf-8")
    switch_h.write_text('#include "ver1.h"\n', encoding="utf-8")
    src.write_text('#include "switch.h"\nint main(void) { return VER_VAL; }\n', encoding="utf-8")

    ctx.cc_ok(["-MMD", "-MF", "out1.d", "-c", "main.c", "-o", "out1.o"])
    p1 = parse_depfile((ctx.work_dir / "out1.d").read_text(encoding="utf-8"))[0].prereqs
    assert has_dep_path(p1, ver1, ctx.work_dir)
    assert not has_dep_basename(p1, "ver2.h")

    # Mutate switch.h to include ver2.h instead of ver1.h
    time.sleep(0.02)
    switch_h.write_text('#include "ver2.h"\n', encoding="utf-8")
    os.utime(switch_h, (time.time() + 2, time.time() + 2))

    ctx.cc_ok(["-MMD", "-MF", "out2.d", "-c", "main.c", "-o", "out2.o"])
    p2 = parse_depfile((ctx.work_dir / "out2.d").read_text(encoding="utf-8"))[0].prereqs
    assert has_dep_path(p2, ver2, ctx.work_dir), f"updated header ver2.h missing after edit: {p2}"
    assert not has_dep_basename(p2, "ver1.h"), f"stale header ver1.h remained after edit: {p2}"

    ctx.cc_ok(["out2.o", "-o", "app2"])
    run_exe_expect(ctx.work_dir / "app2", ctx.work_dir, expected_rc=22)


# ===========================================================================
# Category 4: driver_compat (10 tests)
# ===========================================================================

@register_test("driver_compat", "01_query_version_and_v")
def test_query_version_and_v(ctx: RunContext) -> None:
    out_ver, err_ver = ctx.cc_ok(["--version"], is_compile=False)
    assert (out_ver or err_ver).strip(), "--version produced empty output"

    out_v, err_v = ctx.cc_ok(["-v"], is_compile=False)
    assert (out_v + err_v).strip(), "-v with no inputs produced empty output"

    src = FIXTURES_DIR / "driver" / "simple.c"
    out_vc, err_vc = ctx.cc_ok(["-v", "-c", str(src), "-o", "simple.o"])
    assert (out_vc + err_vc).strip(), "-v -c produced no verbose output"
    assert_elf_obj(ctx.work_dir / "simple.o")


@register_test("driver_compat", "02_query_dumpversion_dumpmachine")
def test_query_dumpversion_dumpmachine(ctx: RunContext) -> None:
    out_dv, _ = ctx.cc_ok(["-dumpversion"], is_compile=False)
    dv = out_dv.strip()
    assert re.fullmatch(r"\d+(\.\d+)*", dv), f"-dumpversion output {dv!r} does not match ^\\d+(\\.\\d+)*$"

    out_dm, _ = ctx.cc_ok(["-dumpmachine"], is_compile=False)
    dm = out_dm.strip()
    assert "x86_64" in dm and "linux" in dm, f"-dumpmachine output {dm!r} missing x86_64/linux"


@register_test("driver_compat", "03_query_print_search_dirs_and_file_name")
def test_query_print_search_dirs_and_file_name(ctx: RunContext) -> None:
    out_sd, _ = ctx.cc_ok(["-print-search-dirs"], is_compile=False)
    assert "libraries:" in out_sd, f"-print-search-dirs missing 'libraries:': {out_sd!r}"
    assert "/" in out_sd, f"-print-search-dirs contains no directory paths: {out_sd!r}"

    out_fn, _ = ctx.cc_ok(["-print-file-name=crti.o"], is_compile=False)
    crti = out_fn.strip()
    assert crti.endswith("crti.o"), f"-print-file-name=crti.o returned unexpected path: {crti!r}"
    assert os.path.isfile(crti), f"-print-file-name=crti.o returned non-existent file: {crti!r}"


@register_test("driver_compat", "04_preprocess_dM_macro_dump")
def test_preprocess_dM_macro_dump(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "driver" / "simple.c"
    out, _ = ctx.cc_ok(
        ["-E", "-dM", "-DCUSTOM_BUILD_MACRO=777", "-DFLAG_ONLY", str(src)],
        is_compile=False,
    )
    lines = set(out.splitlines())
    assert "#define CUSTOM_BUILD_MACRO 777" in lines, "missing '#define CUSTOM_BUILD_MACRO 777' in -E -dM"
    assert "#define FLAG_ONLY 1" in lines, "missing '#define FLAG_ONLY 1' in -E -dM"
    assert "#define __STDC__ 1" in lines, "missing '#define __STDC__ 1' in -E -dM"


@register_test("driver_compat", "05_pic_pie_predefined_macros")
def test_pic_pie_predefined_macros(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "driver" / "pic_check.c"

    # -fPIC: check both -E -dM and compiled execution
    out_pic, _ = ctx.cc_ok(["-fPIC", "-E", "-dM", str(src)], is_compile=False)
    assert re.search(r"^#define __PIC__ [12]$", out_pic, re.M), "missing __PIC__ under -fPIC"
    assert re.search(r"^#define __pic__ [12]$", out_pic, re.M), "missing __pic__ under -fPIC"

    ctx.cc_ok(["-fPIC", "-DREQUIRE_PIC=1", str(src), "-o", "pic_exe"])
    assert_elf_exe(ctx.work_dir / "pic_exe")
    run_exe_expect(ctx.work_dir / "pic_exe", ctx.work_dir, expected_rc=0)

    # -fPIE: check both -E -dM and compiled execution
    out_pie, _ = ctx.cc_ok(["-fPIE", "-E", "-dM", str(src)], is_compile=False)
    assert re.search(r"^#define __PIE__ [12]$", out_pie, re.M), "missing __PIE__ under -fPIE"
    assert re.search(r"^#define __pie__ [12]$", out_pie, re.M), "missing __pie__ under -fPIE"
    assert re.search(r"^#define __PIC__ [12]$", out_pie, re.M), "missing __PIC__ under -fPIE"

    ctx.cc_ok(["-fPIE", "-DREQUIRE_PIE=1", str(src), "-o", "pie_exe"])
    assert_elf_exe(ctx.work_dir / "pie_exe")
    run_exe_expect(ctx.work_dir / "pie_exe", ctx.work_dir, expected_rc=0)


@register_test("driver_compat", "06_undef_macro_precedence")
def test_undef_macro_precedence(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "driver" / "undef_check.c"
    ctx.cc_ok([
        "-DFOO=1", "-UFOO", "-DFOO=42",
        "-DBAR=99", "-U", "BAR",
        "-D", "SPACED_DEF=7",
        str(src), "-o", "undef_exe",
    ])
    assert_elf_exe(ctx.work_dir / "undef_exe")
    run_exe_expect(ctx.work_dir / "undef_exe", ctx.work_dir, expected_rc=0)


@register_test("driver_compat", "07_iquote_and_isystem_search_order")
def test_iquote_and_isystem_search_order(ctx: RunContext) -> None:
    drv = FIXTURES_DIR / "driver"
    src = drv / "iquote_isystem.c"
    ctx.cc_ok([
        "-iquote", str(drv / "qdir"),
        "-I", str(drv / "idir"),
        f"-isystem{drv / 'sdir1'}",      # attached without space!
        "-isystem", str(drv / "sdir2"),  # space-separated
        str(src), "-o", "inc_order_exe",
    ])
    assert_elf_exe(ctx.work_dir / "inc_order_exe")
    run_exe_expect(ctx.work_dir / "inc_order_exe", ctx.work_dir, expected_rc=0)


@register_test("driver_compat", "08_xc_xnone_and_warnings_flags")
def test_xc_xnone_and_warnings_flags(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "driver" / "warnings_src.c"

    # Standard .c with full GCC warning / section / -pipe / -x c / -x none flags
    ctx.cc_ok([
        "-pipe", "-Wall", "-Wextra", "-Wshadow", "-Wno-unused-parameter",
        "-fdiagnostics-color=never", "-ffunction-sections", "-fdata-sections",
        "-x", "c", str(src), "-x", "none",
        "-c", "-o", "warn_out.o",
    ])
    assert_elf_obj(ctx.work_dir / "warn_out.o")

    # Non-.c extension forced to C via -x c, then reset via -x none before linking with .o
    alt_src = ctx.work_dir / "main_alt.c_src"
    alt_src.write_text(
        "extern int warn_ok_fn(int a, int b);\n"
        "int main(void) { return (warn_ok_fn(5, 99) == 16) ? 0 : 1; }\n",
        encoding="utf-8",
    )
    ctx.cc_ok([
        "-pipe", "-Wall", "-Wextra", "-fdiagnostics-color=never",
        "-x", "c", str(alt_src),
        "-x", "none", "warn_out.o",
        "-o", "warn_app",
    ])
    assert_elf_exe(ctx.work_dir / "warn_app")
    run_exe_expect(ctx.work_dir / "warn_app", ctx.work_dir, expected_rc=0)


@register_test("driver_compat", "09_std_and_common_build_flags")
def test_std_and_common_build_flags(ctx: RunContext) -> None:
    src = FIXTURES_DIR / "driver" / "std_flags.c"
    ctx.cc_ok([
        "-std=gnu11",
        "-O2",
        "-fno-strict-aliasing",
        "-fomit-frame-pointer",
        "-fno-common",
        "-fvisibility=hidden",
        "-pthread",
        str(src),
        "-Wl,--as-needed",
        "-o", "std_app",
    ])
    assert_elf_exe(ctx.work_dir / "std_app")
    run_exe_expect(ctx.work_dir / "std_app", ctx.work_dir, expected_rc=0)


@register_test("driver_compat", "10_compile_with_MD_and_driver_flags_combined")
def test_compile_with_MD_and_driver_flags_combined(ctx: RunContext) -> None:
    drv = FIXTURES_DIR / "driver"
    src = drv / "combined_cmake.c"
    obj_dir = ctx.work_dir / "CMakeFiles" / "app.dir"
    obj_dir.mkdir(parents=True)

    rel_obj = "CMakeFiles/app.dir/src.c.o"
    rel_dep = "CMakeFiles/app.dir/src.c.o.d"
    ctx.cc_ok([
        "-O2", "-g", "-fPIC",
        "-pipe", "-Wall", "-Wextra", "-Wno-unused-parameter",
        "-fdiagnostics-color=never", "-ffunction-sections", "-fdata-sections",
        "-iquote", str(drv / "qdir"),
        "-I", str(drv / "idir"),
        f"-isystem{drv / 'sdir1'}",
        "-DFOO=1", "-UFOO", "-DFOO=10",
        "-MD", "-MT", rel_obj, "-MF", rel_dep,
        "-c", str(src), "-o", rel_obj,
    ])
    assert_elf_obj(ctx.work_dir / rel_obj)
    dep_file = ctx.work_dir / rel_dep
    assert dep_file.is_file(), f"missing depfile {rel_dep}"

    rules = parse_depfile(dep_file.read_text(encoding="utf-8"))
    assert len(rules) == 1
    assert rules[0].targets == [rel_obj], f"unexpected target: {rules[0].targets}"
    prereqs = rules[0].prereqs
    assert has_dep_path(prereqs, src, ctx.work_dir)
    assert has_dep_path(prereqs, drv / "qdir" / "dual.h", ctx.work_dir)
    assert has_dep_path(prereqs, drv / "idir" / "dual.h", ctx.work_dir)
    assert has_dep_path(prereqs, drv / "sdir1" / "sys_attached.h", ctx.work_dir)
    assert has_dep_basename(prereqs, "stdint.h")

    # Link into executable and verify computation: 7 + 100 + 20 + 3 + 10 = 140
    main_c = ctx.work_dir / "main_comb.c"
    main_c.write_text(
        "extern int combined_compute(int x, int y);\n"
        "int main(void) { return (combined_compute(7, 0) == 140) ? 0 : 1; }\n",
        encoding="utf-8",
    )
    ctx.cc_ok([str(main_c), rel_obj, "-o", "comb_app"])
    assert_elf_exe(ctx.work_dir / "comb_app")
    run_exe_expect(ctx.work_dir / "comb_app", ctx.work_dir, expected_rc=0)


# ---------------------------------------------------------------------------
# Runner Orchestration
# ---------------------------------------------------------------------------

@dataclass
class TestResult:
    name: str
    category: str
    passed: bool
    status: str
    elapsed_s: float
    message: str = ""


def run_single_test(
    spec: TestSpec,
    compiler: str,
    compiler_bin: str,
    daemon_sock: Optional[str],
    verify: bool,
    timeout: float,
    keep_tmp: bool,
) -> TestResult:
    t0 = time.perf_counter()
    safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{spec.category}_{spec.name}")
    work_dir = Path(tempfile.mkdtemp(prefix=f"gpucc_dep_test_{safe_tag}_"))
    ctx = RunContext(
        compiler=compiler,
        compiler_bin=compiler_bin,
        daemon_sock=daemon_sock,
        verify=verify,
        timeout=timeout,
        work_dir=work_dir,
    )
    try:
        spec.fn(ctx)
        return TestResult(
            name=spec.full_name,
            category=spec.category,
            passed=True,
            status="PASS",
            elapsed_s=time.perf_counter() - t0,
        )
    except DepfileParseError as exc:
        return TestResult(
            name=spec.full_name,
            category=spec.category,
            passed=False,
            status="DEP_PARSE_FAIL",
            elapsed_s=time.perf_counter() - t0,
            message=str(exc),
        )
    except AssertionError as exc:
        return TestResult(
            name=spec.full_name,
            category=spec.category,
            passed=False,
            status="FAIL",
            elapsed_s=time.perf_counter() - t0,
            message=str(exc),
        )
    except Exception as exc:
        return TestResult(
            name=spec.full_name,
            category=spec.category,
            passed=False,
            status="ERROR",
            elapsed_s=time.perf_counter() - t0,
            message=f"{type(exc).__name__}: {exc}",
        )
    finally:
        if not keep_tmp:
            shutil.rmtree(work_dir, ignore_errors=True)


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


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Depfile (.d) & GCC/Clang Driver Compatibility Test Suite"
    )
    ap.add_argument(
        "--compiler",
        choices=["gcc", "clang", "gpucc", "gpucc-client"],
        default="gcc",
        help="Target compiler under test",
    )
    ap.add_argument("--compiler-bin", default=None, help="Explicit compiler binary path")
    ap.add_argument("--daemon-sock", default=None, help="Private Unix socket path for gpucc-client")
    ap.add_argument("--jobs", type=int, default=4, help="Parallel worker threads")
    ap.add_argument(
        "--category",
        action="append",
        default=[],
        help="Filter by category (repeatable or comma-separated: depfile_flags,include_closure,cache_and_batch,driver_compat)",
    )
    ap.add_argument("--filter", default=None, help="Filter test names by substring")
    ap.add_argument("--verbose", action="store_true", help="Print every passing test")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Pass --verify to gpucc/gpucc-client during compile steps",
    )
    ap.add_argument("--keep-tmp", action="store_true", help="Keep per-test temp directories under /tmp")
    ap.add_argument("--json-out", default=None, help="Write JSON results report to path")
    ap.add_argument("--timeout", type=float, default=30.0, help="Per-command timeout in seconds")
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
    cat_set = set(cats) if cats else None

    selected = [
        t for t in TESTS
        if (not cat_set or t.category in cat_set)
        and (not args.filter or args.filter in t.full_name)
    ]
    if not selected:
        print("ERROR: no tests matched --category/--filter", file=sys.stderr)
        return 2

    owned_sock: Optional[str] = None
    daemon_sock = args.daemon_sock
    if args.compiler == "gpucc-client" and not daemon_sock:
        daemon_sock = f"/tmp/gpucc_deptest_{os.getpid()}.sock"
        owned_sock = daemon_sock

    t_start = time.perf_counter()
    results: List[TestResult] = []
    try:
        # Warm up resident daemon once before parallel fan-out so workers never race daemon startup
        if args.compiler == "gpucc-client" and daemon_sock:
            with tempfile.TemporaryDirectory(prefix="gpucc_deptest_warm_") as wd:
                wd_p = Path(wd)
                wc = wd_p / "warm.c"
                wo = wd_p / "warm.o"
                wc.write_text("int _warm_dep_test(void) { return 0; }\n", encoding="utf-8")
                run_cmd(
                    [compiler_bin, "--daemon-sock", daemon_sock, "-c", str(wc), "-o", str(wo)],
                    wd_p,
                    args.timeout,
                )

        max_workers = max(1, min(args.jobs, len(selected)))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [
                ex.submit(
                    run_single_test,
                    spec,
                    args.compiler,
                    compiler_bin,
                    daemon_sock,
                    args.verify,
                    args.timeout,
                    args.keep_tmp,
                )
                for spec in selected
            ]
            for fut in concurrent.futures.as_completed(futs):
                results.append(fut.result())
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
        f"=== Depfile & Driver Compatibility Suite ({args.compiler}: {compiler_bin}) "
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
                print(f"  {tag:16s} {r.name} ({r.elapsed_s * 1000:.0f}ms){detail}")

    print(f"\nSUMMARY: {passed}/{len(results)} passed, {failed} failed in {total_s:.2f}s")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "compiler": args.compiler,
            "compiler_bin": compiler_bin,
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
