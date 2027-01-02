#!/usr/bin/env python3
"""
End-to-End <500ms Extended Linux 6.12.6 SMP Compile + GPU Link + QEMU Boot
Benchmark Harness (plus multi-TU user-space targets: zlib, lua, sqlite).

Strictly isolated inside /tmp/gpucc_klink_bench_<pid>/ so /tmp/linux-boot*
and benchmarks/ are NEVER mutated.

Supported --mode values:
  - gpu-single-cmd      : Single-command gpucc / gpucc-client GPU compile + in-VRAM GPU link
                          (--gpu-ld, -T, --gpu-kallsyms, --gpu-sorttable, --emit-bzimage)
                          with explicit <500ms budget PASS/FAIL verification.
  - gpu-compile-host-ld : gpucc / gpucc-client GPU compile + host GNU ld 3-pass link_bzimage.
  - gcc-baseline        : Parallel gcc -O2 -j<N> compile + host GNU ld 3-pass link_bzimage.
  - all                 : Run all three modes and print a comparative summary table.
"""

import argparse
import concurrent.futures
import glob
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_edit_scenarios as edit_mod

REPO_ROOT = SCRIPT_DIR.parent

# Resolve benchmarks directory (works both in main checkout and git worktrees)
BENCH_DIR = REPO_ROOT / "benchmarks"
if not BENCH_DIR.is_dir():
    _fallback_bench = Path("/root/gpucc/benchmarks")
    if _fallback_bench.is_dir():
        BENCH_DIR = _fallback_bench

ALL_TARGETS = ["zlib", "lua", "sqlite", "linux_boot_695", "linux_boot_ext_1648"]
KERNEL_TARGETS = {"linux_boot_695", "linux_boot_ext_1648"}
USERSPACE_TARGETS = {"zlib", "lua", "sqlite"}
ALL_SCENARIOS = ("default", "full", "objects", "unchanged", "leaf", "resize", "header", "config", "repair")
EDIT_SCENARIOS = set(edit_mod.EDIT_SCENARIOS)

CANONICAL_EXPERIMENTS = (
    "manifest",
    "replay",
    "patch",
    "parse",
    "inline",
    "decl",
    "bfs",
    "headers",
    "views",
    "writev",
    "pipeline",
    "startup",
)
_EXP_ORDER = {name: i for i, name in enumerate(CANONICAL_EXPERIMENTS)}


def env_flag_truthy(val: Optional[str]) -> bool:
    if val is None or val == "":
        return False
    return val.strip().lower() not in ("0", "false", "off", "no")


def parse_experiments_spec(raw: Optional[str]) -> Tuple[bool, List[str], str]:
    """Parse GPUCC_EXPERIMENTS matching src/core/experiments.hpp semantics."""
    if raw is None or not raw.strip():
        return True, [], ""
    parts = [p.strip() for p in raw.strip().split(",")]
    if any(not p for p in parts):
        return False, [], f"empty token in GPUCC_EXPERIMENTS ({raw!r})"
    if "none" in parts:
        if len(parts) > 1:
            return False, [], f"'none' cannot be combined with other tokens ({raw!r})"
        return True, [], ""
    seen = set()
    for tok in parts:
        if tok not in _EXP_ORDER:
            return False, [], f"unknown experiment {tok!r}"
        seen.add(tok)
    if "replay" in seen and "manifest" not in seen:
        return False, [], "experiment 'replay' requires 'manifest'"
    if "patch" in seen and "manifest" not in seen:
        return False, [], "experiment 'patch' requires 'manifest'"
    ordered = sorted(seen, key=lambda x: _EXP_ORDER[x])
    return True, ordered, ""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def inspect_output_file(path: Path, min_mtime_ns: int = 0) -> Dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "exists": False, "bytes": 0, "sha256": None, "mtime_ns": 0, "stale": False}
    st = path.stat()
    stale = bool(min_mtime_ns > 0 and st.st_mtime_ns < min_mtime_ns)
    return {
        "path": str(path),
        "exists": True,
        "bytes": int(st.st_size),
        "sha256": sha256_file(path) if st.st_size > 0 else "",
        "mtime_ns": int(st.st_mtime_ns),
        "stale": stale,
    }


def resolve_bin(name: str) -> str:
    local = REPO_ROOT / "build" / name
    if local.exists():
        return str(local)
    fallback = Path("/root/gpucc/build") / name
    if fallback.exists():
        return str(fallback)
    return str(local)


def load_list(path: str) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def parse_gpu_profile(out_text: str) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    m = re.search(
        r"Arch=(\w+) TUs=(\d+) Waves=(\d+) Funcs=(\d+) Tokens=(\d+) PP=([\d.]+)MB Code=([\d.]+)KB",
        out_text,
    )
    if m:
        res["arch"] = m.group(1)
        res["tus"] = int(m.group(2))
        res["waves"] = int(m.group(3))
        res["funcs"] = int(m.group(4))
        res["tokens"] = int(m.group(5))
        res["pp_mb"] = float(m.group(6))
        res["code_kb"] = float(m.group(7))
    for k, v in re.findall(r"([A-Za-z0-9_+()]+)=([\d.]+)ms", out_text):
        res[k] = float(v)
    return res


def parse_gpu_stats(out_text: str) -> Optional[Dict[str, Any]]:
    """Parse structured `[gpucc stats] {...}` JSON line emitted by --profile."""
    last_obj: Optional[Dict[str, Any]] = None
    for line in out_text.splitlines():
        if line.startswith("[gpucc stats] "):
            payload = line[len("[gpucc stats] "):].strip()
            try:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    last_obj = parsed
            except json.JSONDecodeError:
                continue
    return last_obj


def run_cmd(
    cmd: List[str],
    cwd: Optional[str] = None,
    timeout: float = 300.0,
    env: Optional[Dict[str, str]] = None,
    shell: bool = False,
) -> Tuple[int, str, str, bool, float]:
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd if not shell else cmd[0],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=cwd,
        env=env,
        shell=shell,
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


def stop_daemon(client_bin: str, sock: str) -> None:
    try:
        subprocess.run(
            [client_bin, "--daemon-stop", "--daemon-sock", sock],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        time.sleep(0.2)
    except Exception:
        pass


def get_system_meta() -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "logical_cpus": os.cpu_count(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        meta["gpu"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        meta["gpu"] = "unavailable"
    try:
        meta["gcc"] = subprocess.check_output(["gcc", "--version"], text=True, timeout=5).splitlines()[0]
    except Exception:
        meta["gcc"] = "unavailable"
    try:
        meta["commit"] = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True, timeout=5
        ).strip()
    except Exception:
        meta["commit"] = "unknown"
    return meta


def discover_kernel_non_c_objects(src_root: str, ref_dir: str, cfiles: List[str]) -> Tuple[List[str], List[str]]:
    """
    Read-only inspection of vmlinux.a, lib/lib.a, arch/x86/lib/lib.a in src_root.
    Returns (whole_archive_non_c_objs, group_lib_non_c_objs) pointing strictly into ref_dir.
    """
    c_objs = {os.path.relpath(c, src_root)[:-2] + ".o" for c in cfiles}
    whole_non_c: List[str] = []
    group_non_c: List[str] = []

    def ar_members(ar_rel: str) -> List[str]:
        for base in (ref_dir, src_root):
            arp = os.path.join(base, ar_rel)
            if os.path.exists(arp):
                out = subprocess.check_output(["ar", "t", ar_rel], cwd=base, text=True)
                return [m.strip() for m in out.splitlines() if m.strip()]
        return []

    for m in ar_members("vmlinux.a"):
        if m not in c_objs:
            whole_non_c.append(os.path.join(ref_dir, m))

    ver_ts = os.path.join(ref_dir, "init/version-timestamp.o")
    if not os.path.exists(ver_ts):
        ver_ts = os.path.join(src_root, "init/version-timestamp.o")
    if os.path.exists(ver_ts):
        whole_non_c.append(ver_ts)

    for lib_ar in ("lib/lib.a", "arch/x86/lib/lib.a"):
        for m in ar_members(lib_ar):
            if m not in c_objs:
                group_non_c.append(os.path.join(ref_dir, m))

    return whole_non_c, group_non_c


def get_target_spec(target: str) -> Dict[str, Any]:
    if target == "zlib":
        zdir = BENCH_DIR / "zlib-1.3.1"
        lib_srcs = sorted(
            f for f in glob.glob(str(zdir / "*.c"))
            if os.path.basename(f) not in ("example.c", "minigzip.c")
        )
        ex_c = str(zdir / "test" / "example.c")
        return {
            "kind": "userspace",
            "label": "zlib 1.3.1 (libz + test/example)",
            "files": lib_srcs + [ex_c],
            "cflags": [f"-I{zdir}", "-DHAVE_UNISTD_H", "-D_LARGEFILE64_SOURCE=1"],
            "libs": [],
            "batch_size": 96,
            "smoke_args": [],
            "smoke_expect_rc": 0,
            "smoke_expect_substr": "zlib version",
        }
    if target == "lua":
        ldir = BENCH_DIR / "lua-5.4.7" / "src"
        srcs = sorted(f for f in glob.glob(str(ldir / "*.c")) if os.path.basename(f) != "luac.c")
        return {
            "kind": "userspace",
            "label": "Lua 5.4.7 interpreter",
            "files": srcs,
            "cflags": [f"-I{ldir}", "-DLUA_USE_POSIX"],
            "libs": ["-lm"],
            "batch_size": 96,
            "smoke_args": ["-e", "print(6*7)"],
            "smoke_expect_rc": 0,
            "smoke_expect_substr": "42",
        }
    if target == "sqlite":
        sdir = BENCH_DIR / "sqlite-amalgamation-3470200"
        return {
            "kind": "userspace",
            "label": "SQLite 3.47 shell",
            "files": [str(sdir / "sqlite3.c"), str(sdir / "shell.c")],
            "cflags": [f"-I{sdir}", "-D_GNU_SOURCE", "-DSQLITE_THREADSAFE=1", "-DSQLITE_OMIT_LOAD_EXTENSION"],
            "libs": ["-lm", "-pthread", "-ldl"],
            "batch_size": 96,
            "smoke_args": [":memory:", "SELECT 6*7;"],
            "smoke_expect_rc": 0,
            "smoke_expect_substr": "42",
        }
    if target == "linux_boot_695":
        lb = "/tmp/linux-boot"
        ref = "/tmp/linux-boot-gcc-ref"
        cfl = "/tmp/linux_boot_all_cfiles.txt"
        return {
            "kind": "kernel",
            "label": "Linux 6.12.6 UP vmlinux (680 C + non-C .S, QEMU UP)",
            "src_root": lb,
            "ref_dir": ref,
            "cfiles_list": cfl,
            "lds_path": f"{lb}/arch/x86/kernel/vmlinux.lds",
            "initrd": "/tmp/initramfs.cpio.gz",
            "smp": 1,
            "mem_mb": 256,
            "qemu_timeout": 20,
            "require_net_ping": False,
            "kallsyms_flag": "--all-symbols",
            "batch_size": 700,
            "gpu_flags": [
                "-mcmodel=kernel", "-mno-sse", "-mno-mmx", "-mno-red-zone",
                "-funsigned-char", "-nostdinc", "-std=gnu11",
                f"-I{lb}/arch/x86/include", f"-I{lb}/arch/x86/include/generated", f"-I{lb}/include",
                f"-I{lb}/arch/x86/include/uapi", f"-I{lb}/arch/x86/include/generated/uapi",
                f"-I{lb}/include/uapi", f"-I{lb}/include/generated/uapi",
                "-include", f"{lb}/include/linux/compiler-version.h",
                "-include", f"{lb}/include/linux/kconfig.h",
                "-include", f"{lb}/include/linux/compiler_types.h",
                "-include", f"{lb}/include/generated/utsversion.h",
                "-D__KERNEL__", "-D__GNUC__=13",
                '-DKBUILD_MODFILE="linux/core"', '-DKBUILD_BASENAME="core"', '-DKBUILD_MODNAME="core"',
            ],
        }
    if target == "linux_boot_ext_1648":
        le = "/tmp/linux-boot-ext"
        ref = "/tmp/linux-boot-ext-gcc-ref"
        cfl = "/tmp/linux_boot_ext_cfiles.txt"
        return {
            "kind": "kernel",
            "label": "Expanded Linux 6.12.6 SMP vmlinux (1,473 C + 23 non-C .S, QEMU -smp 2)",
            "src_root": le,
            "ref_dir": ref,
            "cfiles_list": cfl,
            "lds_path": f"{le}/arch/x86/kernel/vmlinux.lds",
            "initrd": "/tmp/initramfs_ext.cpio.gz",
            "smp": 2,
            "mem_mb": 512,
            "qemu_timeout": 45,
            "require_net_ping": True,
            "kallsyms_flag": "--absolute-percpu",
            "batch_size": 1500,
            "gpu_flags": [
                "-mcmodel=kernel", "-mno-sse", "-mno-red-zone", "-funsigned-char", "-nostdinc",
                f"-I{le}/arch/x86/include", f"-I{le}/arch/x86/include/generated", f"-I{le}/include",
                f"-I{le}/arch/x86/include/uapi", f"-I{le}/arch/x86/include/generated/uapi",
                f"-I{le}/include/uapi", f"-I{le}/include/generated/uapi",
                f"-I{le}/drivers/acpi/acpica", f"-I{le}/lib/zstd", f"-I{le}/lib/zstd/common",
                "-include", f"{le}/include/linux/compiler-version.h",
                "-include", f"{le}/include/linux/kconfig.h",
                "-include", f"{le}/include/linux/compiler_types.h",
                "-include", f"{le}/include/generated/utsversion.h",
                "-D__KERNEL__", "-D__GNUC__=13", "-D__GNUC_MINOR__=3", "-D__GNUC_PATCHLEVEL__=0", "-DBUILDING_ACPICA",
                "-DKBUILD_MODFILE=__GPUCC_STEM__", "-DKBUILD_BASENAME=__GPUCC_STEM__", "-DKBUILD_MODNAME=__GPUCC_STEM__",
            ],
        }
    raise ValueError(f"Unknown target: {target}")


# ---------------------------------------------------------------------------
# Isolated Kernel Link Tree Helper (NEVER mutates /tmp/linux-boot*)
# ---------------------------------------------------------------------------

def prepare_isolated_link_tree(src_root: str, ref_dir: str, dst_tree: Path) -> None:
    """
    Create a fast, strictly isolated writable kernel link tree inside dst_tree
    without touching src_root or ref_dir.
    Copies all .o/.a from ref_dir (~35-70MB), copies arch/x86/boot, vmlinux.lds,
    and scripts/, and symlinks read-only include directories.
    """
    if dst_tree.exists():
        shutil.rmtree(dst_tree)
    shutil.copytree(ref_dir, dst_tree)

    # Copy arch/x86/kernel/vmlinux.lds
    lds_src = Path(src_root) / "arch/x86/kernel/vmlinux.lds"
    lds_dst = dst_tree / "arch/x86/kernel/vmlinux.lds"
    lds_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lds_src, lds_dst)

    # Copy non-.o files in arch/x86/boot (header.S, setup.ld, compressed/vmlinux.lds, mkpiggy, tools/build, etc.)
    boot_src = Path(src_root) / "arch/x86/boot"
    boot_dst = dst_tree / "arch/x86/boot"
    for dirpath, _, filenames in os.walk(boot_src):
        rel_dir = os.path.relpath(dirpath, boot_src)
        out_dir = boot_dst / rel_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            sp = Path(dirpath) / fn
            dp = out_dir / fn
            if not dp.exists() or not fn.endswith(".o"):
                shutil.copy2(sp, dp)

    # Copy scripts/ needed for kallsyms/sorttable/mksysmap
    scripts_src = Path(src_root) / "scripts"
    scripts_dst = dst_tree / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    for fn in ("mksysmap", "kallsyms", "sorttable"):
        sp = scripts_src / fn
        if sp.exists():
            shutil.copy2(sp, scripts_dst / fn)

    # Copy init/version-timestamp.o & .tmp_vmlinux0.kallsyms.o if missing from ref_dir
    for rel in ("init/version-timestamp.o", ".tmp_vmlinux0.kallsyms.o", ".config"):
        sp = Path(src_root) / rel
        dp = dst_tree / rel
        if sp.exists() and not dp.exists():
            dp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(sp, dp)

    # Read-only symlinks for include/ and arch/x86/include/
    for inc_rel in ("include", "arch/x86/include"):
        dst_inc = dst_tree / inc_rel
        if not dst_inc.exists():
            dst_inc.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(os.path.join(src_root, inc_rel), dst_inc)


def map_gpucc_objs(cfiles: List[str], src_root: str, outdir: Path) -> Dict[str, Path]:
    stems = Counter(os.path.splitext(os.path.basename(c))[0] for c in cfiles)
    mapping: Dict[str, Path] = {}
    for idx, c in enumerate(cfiles):
        rel_c = os.path.relpath(c, src_root)
        rel_o = rel_c[:-2] + ".o"
        stem = os.path.splitext(os.path.basename(c))[0]
        fname = f"{idx:04d}_{stem}.o" if stems[stem] > 1 else f"{stem}.o"
        mapping[rel_o] = outdir / fname
    return mapping


def update_thin_archives(link_tree: Path, swapped_rel_objs: set) -> None:
    for ar in ("vmlinux.a", "lib/lib.a", "arch/x86/lib/lib.a"):
        arp = link_tree / ar
        if not arp.exists():
            continue
        members = [
            m.strip()
            for m in subprocess.check_output(["ar", "t", ar], cwd=str(link_tree), text=True).splitlines()
            if m.strip()
        ]
        if any(m in swapped_rel_objs for m in members):
            arp.unlink()
            subprocess.run(["ar", "cDPrsT", ar] + members, cwd=str(link_tree), check=True)


def run_host_link_bzimage(link_tree: Path, kallsyms_flag: str) -> Tuple[bool, float, str]:
    """Run the standard 3-pass GNU ld + kallsyms + sorttable + bzImage packaging inside link_tree."""
    comp_objs = [
        "arch/x86/boot/compressed/kernel_info.o",
        "arch/x86/boot/compressed/head_64.o",
        "arch/x86/boot/compressed/misc.o",
        "arch/x86/boot/compressed/string.o",
        "arch/x86/boot/compressed/cmdline.o",
        "arch/x86/boot/compressed/error.o",
        "arch/x86/boot/compressed/piggy.o",
        "arch/x86/boot/compressed/cpuflags.o",
        "arch/x86/boot/compressed/early_serial_console.o",
        "arch/x86/boot/compressed/ident_map_64.o",
        "arch/x86/boot/compressed/idt_64.o",
        "arch/x86/boot/compressed/idt_handlers_64.o",
        "arch/x86/boot/compressed/pgtable_64.o",
    ]
    if (link_tree / "arch/x86/boot/compressed/acpi.o").exists():
        comp_objs.append("arch/x86/boot/compressed/acpi.o")
    comp_objs_str = " ".join(comp_objs)

    cmds = [
        "ld -m elf_x86_64 -z noexecstack --no-warn-rwx-segments -z max-page-size=0x200000 --build-id=sha1 --orphan-handling=warn --script=./arch/x86/kernel/vmlinux.lds -o .tmp_vmlinux1 --whole-archive vmlinux.a init/version-timestamp.o .tmp_vmlinux0.kallsyms.o --no-whole-archive --start-group lib/lib.a arch/x86/lib/lib.a --end-group",
        f"nm -n .tmp_vmlinux1 | sed -f scripts/mksysmap > .tmp_vmlinux1.syms && scripts/kallsyms {kallsyms_flag} .tmp_vmlinux1.syms > .tmp_vmlinux1.kallsyms.S",
        "gcc -nostdinc -I./arch/x86/include -I./arch/x86/include/generated -I./include -I./arch/x86/include/uapi -I./include/uapi -include ./include/linux/kconfig.h -D__KERNEL__ -D__ASSEMBLY__ -c -o .tmp_vmlinux1.kallsyms.o .tmp_vmlinux1.kallsyms.S",
        "ld -m elf_x86_64 -z noexecstack --no-warn-rwx-segments -z max-page-size=0x200000 --build-id=sha1 --orphan-handling=warn --script=./arch/x86/kernel/vmlinux.lds -o .tmp_vmlinux2 --whole-archive vmlinux.a init/version-timestamp.o .tmp_vmlinux1.kallsyms.o --no-whole-archive --start-group lib/lib.a arch/x86/lib/lib.a --end-group",
        f"nm -n .tmp_vmlinux2 | sed -f scripts/mksysmap > .tmp_vmlinux2.syms && scripts/kallsyms {kallsyms_flag} .tmp_vmlinux2.syms > .tmp_vmlinux2.kallsyms.S",
        "gcc -nostdinc -I./arch/x86/include -I./arch/x86/include/generated -I./include -I./arch/x86/include/uapi -I./include/uapi -include ./include/linux/kconfig.h -D__KERNEL__ -D__ASSEMBLY__ -c -o .tmp_vmlinux2.kallsyms.o .tmp_vmlinux2.kallsyms.S",
        "ld -m elf_x86_64 -z noexecstack --no-warn-rwx-segments -z max-page-size=0x200000 --build-id=sha1 --orphan-handling=warn --script=./arch/x86/kernel/vmlinux.lds -o vmlinux --whole-archive vmlinux.a init/version-timestamp.o .tmp_vmlinux2.kallsyms.o --no-whole-archive --start-group lib/lib.a arch/x86/lib/lib.a --end-group",
        "if [ -x scripts/sorttable ]; then scripts/sorttable vmlinux; fi",
        "objcopy -R .comment -S vmlinux arch/x86/boot/compressed/vmlinux.bin",
        r"""nm vmlinux | sed -n -e 's/^\([0-9a-fA-F]*\) [ABCDGRSTVW] \(_text\|__start_rodata\|__bss_start\|_end\)$/#define VO_\2 _AC(0x\1,UL)/p' > arch/x86/boot/voffset.h""",
        "gzip -n -f -9 < arch/x86/boot/compressed/vmlinux.bin > arch/x86/boot/compressed/vmlinux.bin.gz",
        "arch/x86/boot/compressed/mkpiggy arch/x86/boot/compressed/vmlinux.bin.gz > arch/x86/boot/compressed/piggy.S",
        "gcc -nostdinc -I./arch/x86/include -I./arch/x86/include/generated -I./include -I./arch/x86/include/uapi -I./arch/x86/include/generated/uapi -I./include/uapi -I./include/generated/uapi -include ./include/linux/compiler-version.h -include ./include/linux/kconfig.h -D__KERNEL__ -m64 -O2 -fPIE -mcmodel=small -mno-red-zone -mno-mmx -mno-sse -ffreestanding -fno-stack-protector -D__ASSEMBLY__ -c -o arch/x86/boot/compressed/piggy.o arch/x86/boot/compressed/piggy.S",
        f"ld -m elf_x86_64 --no-ld-generated-unwind-info -pie --no-dynamic-linker --orphan-handling=warn -z noexecstack --no-warn-rwx-segments -T arch/x86/boot/compressed/vmlinux.lds {comp_objs_str} -o arch/x86/boot/compressed/vmlinux",
        "objcopy -O binary -R .note -R .comment -S arch/x86/boot/compressed/vmlinux arch/x86/boot/vmlinux.bin",
        r"""nm arch/x86/boot/compressed/vmlinux | sed -n -e 's/^\([0-9a-fA-F]*\) [a-zA-Z] \(startup_32\|efi.._stub_entry\|efi\(32\)\?_pe_entry\|input_data\|kernel_info\|_end\|_ehead\|_text\|_e\?data\|z_.*\)$/#define ZO_\2 0x\1/p' > arch/x86/boot/zoffset.h""",
        "gcc -nostdinc -I./arch/x86/include -I./arch/x86/include/generated -I./include -I./arch/x86/include/uapi -I./arch/x86/include/generated/uapi -I./include/uapi -I./include/generated/uapi -include ./include/linux/compiler-version.h -include ./include/linux/kconfig.h -D__KERNEL__ -std=gnu11 -m16 -Os -march=i386 -mregparm=3 -fno-pic -mno-mmx -mno-sse -ffreestanding -fno-stack-protector -mpreferred-stack-boundary=2 -D_SETUP -D__ASSEMBLY__ -DSVGA_MODE=NORMAL_VGA -I./arch/x86/boot -c -o arch/x86/boot/header.o arch/x86/boot/header.S",
        "ld -m elf_i386 -z noexecstack -T arch/x86/boot/setup.ld arch/x86/boot/a20.o arch/x86/boot/bioscall.o arch/x86/boot/cmdline.o arch/x86/boot/copy.o arch/x86/boot/cpu.o arch/x86/boot/cpuflags.o arch/x86/boot/cpucheck.o arch/x86/boot/early_serial_console.o arch/x86/boot/edd.o arch/x86/boot/header.o arch/x86/boot/main.o arch/x86/boot/memory.o arch/x86/boot/pm.o arch/x86/boot/pmjump.o arch/x86/boot/printf.o arch/x86/boot/regs.o arch/x86/boot/string.o arch/x86/boot/tty.o arch/x86/boot/video.o arch/x86/boot/video-mode.o arch/x86/boot/version.o arch/x86/boot/video-vga.o arch/x86/boot/video-vesa.o arch/x86/boot/video-bios.o -o arch/x86/boot/setup.elf",
        "objcopy -O binary arch/x86/boot/setup.elf arch/x86/boot/setup.bin",
        "arch/x86/boot/tools/build arch/x86/boot/setup.bin arch/x86/boot/vmlinux.bin arch/x86/boot/zoffset.h arch/x86/boot/bzImage",
    ]
    t0 = time.perf_counter()
    for cmd in cmds:
        rc, out, err, to, _ = run_cmd([cmd], cwd=str(link_tree), timeout=120.0, shell=True)
        if to or rc != 0:
            return False, time.perf_counter() - t0, f"cmd failed ({cmd[:70]}...): {(out + err)[-1200:]}"
    return True, time.perf_counter() - t0, ""


# ---------------------------------------------------------------------------
# vmlinux readelf -h -l Validator + Live QEMU Boot Verifier
# ---------------------------------------------------------------------------

def verify_vmlinux_elf(vmlinux_path: Path) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not vmlinux_path.is_file():
        return False, [f"vmlinux not found: {vmlinux_path}"]

    # 1. Binary ELF64 header & program header validation
    data = vmlinux_path.read_bytes()
    if len(data) < 64 or data[:4] != b"\x7fELF":
        return False, ["invalid ELF magic or truncated header"]
    if data[4] != 2 or data[5] != 1:
        errors.append(f"expected ELF64 little-endian, got class={data[4]} data={data[5]}")

    e_type, e_machine, _, e_entry, e_phoff, _, _, _, e_phentsize, e_phnum = struct.unpack_from(
        "<HHIQQQIHHH", data, 16
    )
    if e_type != 2:
        errors.append(f"vmlinux e_type={e_type} (expected ET_EXEC=2)")
    if e_machine != 62:
        errors.append(f"vmlinux e_machine={e_machine} (expected EM_X86_64=62)")

    pt_loads = []
    entry_ok = False
    high_kernel_exec = False
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(data):
            errors.append(f"phdr[{i}] out of bounds")
            break
        p_type, p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align = struct.unpack_from(
            "<IIQQQQQQ", data, off
        )
        if p_type == 1:  # PT_LOAD
            pt_loads.append((p_flags, p_offset, p_vaddr, p_paddr, p_filesz, p_memsz, p_align))
            if p_filesz > p_memsz:
                errors.append(f"PT_LOAD[{i}] filesz > memsz")
            if p_align > 0 and (p_offset % p_align) != (p_vaddr % p_align):
                errors.append(
                    f"PT_LOAD[{i}] align mismatch: off%align=0x{p_offset % p_align:x} != vaddr%align=0x{p_vaddr % p_align:x}"
                )
            if p_flags & 1:  # PF_X
                if p_vaddr >= 0xFFFFFFFF80000000:
                    high_kernel_exec = True
                if (p_vaddr <= e_entry < p_vaddr + p_memsz) or (p_paddr <= e_entry < p_paddr + p_memsz):
                    entry_ok = True

    if not pt_loads:
        errors.append("no PT_LOAD segments in vmlinux")
    if not high_kernel_exec:
        errors.append("no executable PT_LOAD mapped at high kernel VMA (>= 0xffffffff80000000)")
    if not entry_ok:
        errors.append(f"vmlinux e_entry=0x{e_entry:x} not inside any executable PT_LOAD segment (VMA or LMA)")

    # 2. Cross-check readelf -h -l succeeds cleanly
    rc, out, err, to, _ = run_cmd(["readelf", "-h", "-l", "-W", str(vmlinux_path)], timeout=15.0)
    if to or rc != 0:
        errors.append(f"readelf -h -l failed (rc={rc}): {(err or out)[-300:]}")
    elif "EXEC (Executable file)" not in out or "LOAD" not in out:
        errors.append("readelf -h -l missing EXEC or LOAD markers")

    return len(errors) == 0, errors


def verify_qemu_boot(
    bzimage_path: Path,
    initrd_path: str,
    smp: int,
    mem_mb: int,
    timeout_s: int,
    require_net_ping: bool,
    log_path: Path,
) -> Tuple[bool, float, List[str]]:
    if not bzimage_path.is_file():
        return False, 0.0, [f"bzImage not found: {bzimage_path}"]
    if log_path.exists():
        log_path.unlink()

    cmd = [
        "qemu-system-x86_64",
        "-kernel", str(bzimage_path),
        "-initrd", initrd_path,
        "-cpu", "max",
        "-display", "none",
        "-serial", f"file:{log_path}",
        "-no-reboot",
        "-m", f"{mem_mb}M",
        "-append", "console=ttyS0 earlyprintk=serial,0x3f8,115200 rdinit=/init",
    ]
    if smp > 1:
        cmd += ["-smp", str(smp), "-device", "virtio-net-pci", "-device", "virtio-rng-pci"]

    _, _, _, timed_out, dt = run_cmd(cmd, timeout=float(timeout_s))
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    tail = log_txt.splitlines()[-25:]

    has_boot = "GPUCC_VM_BOOT_OK" in log_txt
    has_net = (not require_net_ping) or ("NET_PING_OK" in log_txt)
    no_bad_page = "Bad page map" not in log_txt
    ok = (not timed_out) and has_boot and has_net and no_bad_page
    if timed_out:
        tail.append(f"[QEMU TIMEOUT after {timeout_s}s]")
    if not has_boot:
        tail.append("[MISSING: GPUCC_VM_BOOT_OK]")
    if not has_net:
        tail.append("[MISSING: NET_PING_OK]")
    if not no_bad_page:
        tail.append("[DETECTED: Bad page map]")
    return ok, dt, tail


# ---------------------------------------------------------------------------
# Benchmark Executors
# ---------------------------------------------------------------------------

def nearest_rank_p95(samples_ms: List[float]) -> float:
    if not samples_ms:
        return 0.0
    xs = sorted(samples_ms)
    idx = max(0, min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1))
    return xs[idx]


def summarize_times(
    samples_ms: List[float],
    sample_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "best_ms": round(min(samples_ms), 2) if samples_ms else 0.0,
        "median_ms": round(statistics.median(samples_ms), 2) if samples_ms else 0.0,
        "p95_ms": round(nearest_rank_p95(samples_ms), 2) if samples_ms else 0.0,
        "samples_ms": [round(x, 2) for x in samples_ms],
    }
    if sample_records is not None:
        summary["samples"] = sample_records
        if sample_records:
            best_rec = min(
                sample_records,
                key=lambda r: (float(r.get("wall_ms", float("inf"))), int(r.get("sample_id", 0))),
            )
            summary["best_sample_id"] = best_rec.get("sample_id")
            summary["best_profile"] = best_rec.get("profile", {})
        else:
            summary["best_sample_id"] = None
            summary["best_profile"] = {}
    return summary


def build_sample_record(
    sample_id: int,
    scenario: str,
    wall_ms: float,
    rc: int,
    timed_out: bool,
    out_text: str,
    outputs: Optional[Dict[str, Dict[str, Any]]] = None,
    stderr_file: Optional[str] = None,
    vmlinux_elf_ok: Optional[bool] = None,
    vmlinux_elf_errors: Optional[List[str]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    prof = parse_gpu_profile(out_text)
    stats = parse_gpu_stats(out_text)
    rec: Dict[str, Any] = {
        "sample_id": sample_id,
        "scenario": scenario,
        "wall_ms": round(wall_ms, 2),
        "exit_code": rc,
        "timed_out": timed_out,
        "profile": prof,
        "stats": stats,
        "effective_experiments": stats.get("effective_experiments") if stats else None,
        "experiments_spec": stats.get("experiments_spec") if stats else None,
        "requested": stats.get("requested") if stats else None,
        "dirty": stats.get("dirty") if stats else None,
        "preprocessed": stats.get("preprocessed") if stats else None,
        "pp_visits": stats.get("pp_visits") if stats else None,
        "compiled": stats.get("compiled") if stats else None,
        "reused": stats.get("reused") if stats else None,
        "restored_disk": stats.get("restored_disk") if stats else None,
        "non_c_objs": stats.get("non_c_objs") if stats else None,
        "link_mode": stats.get("link_mode") if stats else None,
        "link_executions": stats.get("link_executions") if stats else None,
        "waves": stats.get("waves") if stats else None,
        "fallbacks": stats.get("fallbacks", []) if stats else [],
        "h2d_bytes": stats.get("h2d_bytes") if stats else None,
        "d2h_bytes": stats.get("d2h_bytes") if stats else None,
        "effective_env": stats.get("effective_env") if stats else None,
    }
    if outputs is not None:
        rec["outputs"] = outputs
        if "vmlinux" in outputs:
            rec["vmlinux_bytes"] = outputs["vmlinux"].get("bytes", 0)
            rec["vmlinux_sha256"] = outputs["vmlinux"].get("sha256")
        if "bzImage" in outputs:
            rec["bzimage_bytes"] = outputs["bzImage"].get("bytes", 0)
            rec["bzimage_sha256"] = outputs["bzImage"].get("sha256")
    if vmlinux_elf_ok is not None:
        rec["vmlinux_elf_ok"] = vmlinux_elf_ok
    if vmlinux_elf_errors:
        rec["vmlinux_elf_errors"] = vmlinux_elf_errors
    if stderr_file:
        rec["stderr_file"] = stderr_file
    if extra:
        rec.update(extra)
    return rec


def check_sample_path(
    sample: Dict[str, Any],
    scenario: str,
    expected_requested: int,
    expected_experiments: List[str],
    prev_outputs: Optional[Dict[str, Optional[str]]] = None,
    require_outputs: bool = True,
    strict_determinism: bool = False,
) -> List[str]:
    """Validate strict scenario path invariants for one timed sample."""
    errs: List[str] = []
    sid = sample.get("sample_id")
    prefix = f"sample {sid} ({scenario})"

    if sample.get("timed_out"):
        errs.append(f"{prefix}: timed out")
    if sample.get("exit_code") != 0:
        errs.append(f"{prefix}: nonzero exit_code={sample.get('exit_code')}")

    stats = sample.get("stats")
    if not isinstance(stats, dict):
        errs.append(f"{prefix}: missing [gpucc stats] counters")
        return errs

    eff_exp = sample.get("effective_experiments")
    if eff_exp != expected_experiments:
        errs.append(
            f"{prefix}: effective_experiments={eff_exp!r} != expected={expected_experiments!r}"
        )

    req = sample.get("requested")
    dirty = sample.get("dirty")
    pp = sample.get("preprocessed")
    pp_visits = sample.get("pp_visits")
    comp = sample.get("compiled")
    reused = sample.get("reused")
    link_mode = sample.get("link_mode")
    link_execs = sample.get("link_executions")

    if req != expected_requested:
        errs.append(f"{prefix}: requested={req} != expected={expected_requested}")

    if require_outputs:
        outputs = sample.get("outputs") or {}
        for name in ("vmlinux", "bzImage"):
            info = outputs.get(name)
            if not info or not info.get("exists"):
                errs.append(f"{prefix}: missing output {name}")
            elif info.get("bytes", 0) <= 0:
                errs.append(f"{prefix}: empty output {name}")
            elif info.get("stale"):
                errs.append(f"{prefix}: stale output {name}")
        if sample.get("vmlinux_elf_ok") is False:
            errs.append(f"{prefix}: vmlinux ELF validation failed: {sample.get('vmlinux_elf_errors')}")

    if scenario == "full":
        if comp != req:
            errs.append(f"{prefix}: full requires compiled==requested (got compiled={comp}, requested={req})")
        if reused != 0:
            errs.append(f"{prefix}: full requires reused==0 (got reused={reused})")
        if link_mode not in ("full", "host"):
            errs.append(f"{prefix}: full requires link_mode in ('full','host'), got {link_mode!r}")
        if (link_execs or 0) < 1:
            errs.append(f"{prefix}: full requires link_executions>=1 (got {link_execs})")
        prof = sample.get("profile") or {}
        if req and req > 0 and prof and float(prof.get("ParseIR", 0.0)) <= 0.0:
            errs.append(f"{prefix}: full requires nonzero ParseIR profile time")

    elif scenario == "objects":
        if "replay" in expected_experiments or "patch" in expected_experiments:
            errs.append(f"{prefix}: objects scenario excludes replay/patch experiments")
        if comp != 0:
            errs.append(f"{prefix}: objects requires compiled==0 (got compiled={comp})")
        if reused != req:
            errs.append(f"{prefix}: objects requires reused==requested (got reused={reused}, requested={req})")
        if link_mode != "full":
            errs.append(f"{prefix}: objects requires link_mode=='full' (got {link_mode!r})")
        if (link_execs or 0) < 1:
            errs.append(f"{prefix}: objects requires link_executions>=1 (got {link_execs})")
        if "manifest" in expected_experiments:
            if pp != 0 or pp_visits != 0:
                errs.append(
                    f"{prefix}: objects with manifest requires preprocessed==0 and pp_visits==0 "
                    f"(got preprocessed={pp}, pp_visits={pp_visits})"
                )

    elif scenario == "unchanged":
        if "replay" in expected_experiments:
            if link_mode != "replay":
                errs.append(f"{prefix}: unchanged+replay requires link_mode=='replay' (got {link_mode!r})")
            if pp != 0 or pp_visits != 0 or comp != 0 or (link_execs or 0) != 0:
                errs.append(
                    f"{prefix}: unchanged+replay requires zero PP/compile/link "
                    f"(pp={pp}, pp_visits={pp_visits}, compiled={comp}, link_executions={link_execs})"
                )
        elif "manifest" in expected_experiments:
            if comp != 0 or reused != req or pp != 0 or pp_visits != 0:
                errs.append(
                    f"{prefix}: unchanged+manifest requires compiled==0, reused==requested, zero PP "
                    f"(comp={comp}, reused={reused}, pp={pp}, pp_visits={pp_visits})"
                )
        else:
            if comp != 0 or reused != req:
                errs.append(
                    f"{prefix}: unchanged requires compiled==0 and reused==requested "
                    f"(got compiled={comp}, reused={reused}, requested={req})"
                )
        if prev_outputs:
            drifted = False
            for k in ("vmlinux_sha256", "bzimage_sha256"):
                if prev_outputs.get(k) and sample.get(k) != prev_outputs.get(k):
                    drifted = True
                    if strict_determinism or "replay" in expected_experiments:
                        errs.append(f"{prefix}: unchanged output {k} drifted across repeats")
            if drifted:
                sample["output_hash_drifted"] = True

    elif scenario in ("leaf", "resize", "header", "config"):
        if (dirty or 0) < 1 or (comp or 0) < 1:
            errs.append(f"{prefix}: edit scenario requires dirty>=1 and compiled>=1 (dirty={dirty}, compiled={comp})")
        if (comp or 0) + (reused or 0) != req:
            errs.append(f"{prefix}: compiled+reused != requested ({comp}+{reused}!={req})")
        if link_mode not in ("patch", "full", "host"):
            errs.append(f"{prefix}: unexpected link_mode={link_mode!r}")
        if prev_outputs:
            if prev_outputs.get("vmlinux_sha256") and sample.get("vmlinux_sha256") == prev_outputs.get("vmlinux_sha256"):
                errs.append(f"{prefix}: vmlinux SHA-256 unchanged after edit (stale output or dead edit)")
            if prev_outputs.get("bzimage_sha256") and sample.get("bzimage_sha256") == prev_outputs.get("bzimage_sha256"):
                errs.append(f"{prefix}: bzImage SHA-256 unchanged after edit (stale output or dead edit)")

    elif scenario == "repair":
        if (comp or 0) < 1:
            errs.append(f"{prefix}: repair valid step requires compiled>=1 (got {comp})")
        if (comp or 0) + (reused or 0) != req:
            errs.append(f"{prefix}: compiled+reused != requested ({comp}+{reused}!={req})")

    return errs


def bench_userspace(
    target: str,
    spec: Dict[str, Any],
    mode: str,
    workdir: Path,
    gpucc_bin: str,
    client_bin: str,
    sock: str,
    repeats: int,
    jobs: int,
    warm_only: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    tdir = workdir / f"{target}_{mode}"
    tdir.mkdir(parents=True, exist_ok=True)
    out_bin = tdir / f"{target}_bin"
    res: Dict[str, Any] = {"target": target, "label": spec["label"], "mode": mode, "files": len(spec["files"])}

    if mode == "gpu-single-cmd":
        def make_cmd(daemon: bool) -> List[str]:
            cmd = [client_bin, "--daemon-sock", sock] if daemon else [gpucc_bin]
            cmd += ["--profile", "--batch-size", str(spec["batch_size"]), "--gpu-ld"]
            cmd += spec["cflags"] + spec["files"] + spec["libs"] + ["-o", str(out_bin)]
            return cmd

        if dry_run:
            res["dry_run_cmds"] = {"cold": make_cmd(False), "warm": make_cmd(True)}
            res["ok"] = True
            return res

        if not warm_only:
            cold_ms: List[float] = []
            for _ in range(repeats):
                if out_bin.exists():
                    out_bin.unlink()
                rc, out, err, to, dt = run_cmd(make_cmd(False), timeout=120.0)
                if to or rc != 0:
                    res["ok"] = False
                    res["error"] = f"cold gpu-single-cmd failed (rc={rc}): {(err or out)[-600:]}"
                    return res
                cold_ms.append(dt * 1000.0)
            res["cold"] = summarize_times(cold_ms)

        # Warm daemon: 1 warmup + repeats timed runs
        warm_ms: List[float] = []
        last_prof: Dict[str, Any] = {}
        for idx in range(repeats + 1):
            if out_bin.exists():
                out_bin.unlink()
            rc, out, err, to, dt = run_cmd(make_cmd(True), timeout=120.0)
            if to or rc != 0:
                res["ok"] = False
                res["error"] = f"warm gpu-single-cmd failed (rc={rc}): {(err or out)[-600:]}"
                return res
            if idx > 0:
                warm_ms.append(dt * 1000.0)
                last_prof = parse_gpu_profile(out)
        res["warm"] = summarize_times(warm_ms)
        res["profile"] = last_prof

    elif mode == "gpu-compile-host-ld":
        obj_dir = tdir / "objs"
        cmd_warm = [
            client_bin, "--daemon-sock", sock, "--profile",
            "--batch-size", str(spec["batch_size"]), "--outdir", str(obj_dir),
        ] + spec["cflags"] + spec["files"]
        if dry_run:
            res["dry_run_cmds"] = {"compile": cmd_warm, "link": ["gcc", "<objs>", *spec["libs"], "-o", str(out_bin)]}
            res["ok"] = True
            return res

        total_ms: List[float] = []
        comp_ms: List[float] = []
        link_ms: List[float] = []
        for idx in range(repeats + 1):
            shutil.rmtree(obj_dir, ignore_errors=True)
            obj_dir.mkdir(parents=True, exist_ok=True)
            if out_bin.exists():
                out_bin.unlink()
            rc, out, err, to, dt_c = run_cmd(cmd_warm, timeout=120.0)
            if to or rc != 0:
                res["ok"] = False
                res["error"] = f"gpu compile failed (rc={rc}): {(err or out)[-600:]}"
                return res
            objs = sorted(glob.glob(str(obj_dir / "*.o")))
            rc2, out2, err2, to2, dt_l = run_cmd(["gcc"] + objs + spec["libs"] + ["-o", str(out_bin)], timeout=60.0)
            if to2 or rc2 != 0:
                res["ok"] = False
                res["error"] = f"host ld failed (rc={rc2}): {(err2 or out2)[-600:]}"
                return res
            if idx > 0:
                comp_ms.append(dt_c * 1000.0)
                link_ms.append(dt_l * 1000.0)
                total_ms.append((dt_c + dt_l) * 1000.0)
        res["warm"] = summarize_times(total_ms)
        res["compile_ms"] = round(min(comp_ms), 2)
        res["link_ms"] = round(min(link_ms), 2)

    elif mode == "gcc-baseline":
        obj_dir = tdir / "gcc_objs"
        if dry_run:
            res["dry_run_cmds"] = {
                "compile": f"gcc -O2 -j{jobs} ({len(spec['files'])} files)",
                "link": ["gcc", "<objs>", *spec["libs"], "-o", str(out_bin)],
            }
            res["ok"] = True
            return res

        total_ms = []
        comp_ms = []
        link_ms = []
        for _ in range(repeats):
            shutil.rmtree(obj_dir, ignore_errors=True)
            obj_dir.mkdir(parents=True, exist_ok=True)
            if out_bin.exists():
                out_bin.unlink()
            t0 = time.perf_counter()

            def compile_one(item: Tuple[int, str]) -> str:
                i, src = item
                obj = str(obj_dir / f"{i:04d}_{Path(src).stem}.o")
                rc, out, err, to, _ = run_cmd(["gcc", "-O2", "-w"] + spec["cflags"] + ["-c", src, "-o", obj], timeout=120.0)
                if to or rc != 0:
                    raise RuntimeError(f"gcc failed on {src}: {(err or out)[-300:]}")
                return obj

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(jobs, len(spec["files"]))) as ex:
                objs = sorted(ex.map(compile_one, enumerate(spec["files"])))
            dt_c = time.perf_counter() - t0
            rc2, out2, err2, to2, dt_l = run_cmd(["gcc"] + objs + spec["libs"] + ["-o", str(out_bin)], timeout=60.0)
            if to2 or rc2 != 0:
                res["ok"] = False
                res["error"] = f"gcc link failed (rc={rc2}): {(err2 or out2)[-500:]}"
                return res
            comp_ms.append(dt_c * 1000.0)
            link_ms.append(dt_l * 1000.0)
            total_ms.append((dt_c + dt_l) * 1000.0)
        res["total"] = summarize_times(total_ms)
        res["compile_ms"] = round(min(comp_ms), 2)
        res["link_ms"] = round(min(link_ms), 2)

    # Functional smoke check on the linked user-space executable
    rc_s, out_s, err_s, to_s, _ = run_cmd([str(out_bin)] + spec["smoke_args"], cwd=str(tdir), timeout=30.0)
    combined_s = out_s + err_s
    smoke_ok = (not to_s) and (rc_s == spec["smoke_expect_rc"]) and (spec["smoke_expect_substr"] in combined_s)
    res["smoke_ok"] = smoke_ok
    res["ok"] = smoke_ok
    if not smoke_ok:
        res["error"] = f"smoke check failed (rc={rc_s}): {combined_s[-300:]}"
    return res


def bench_kernel(
    target: str,
    spec: Dict[str, Any],
    mode: str,
    workdir: Path,
    gpucc_bin: str,
    client_bin: str,
    sock: str,
    repeats: int,
    jobs: int,
    warm_only: bool,
    skip_qemu: bool,
    budget_ms: float,
    dry_run: bool,
    scenario: str = "default",
    check_path: bool = False,
    max_median_ms: Optional[float] = None,
    save_stderr: bool = False,
    stderr_dir: Optional[Path] = None,
    edit_root: Optional[Path] = None,
    verify_edit_ref: bool = False,
    cmd_timeout: float = 180.0,
    keep_tmp: bool = False,
    strict_determinism: bool = False,
) -> Dict[str, Any]:
    orig_src_root = spec["src_root"]
    orig_ref_dir = spec["ref_dir"]
    tdir = workdir / f"{target}_{mode}"
    tdir.mkdir(parents=True, exist_ok=True)

    edit_tree_dir: Optional[Path] = None
    edit_recipe: Optional[edit_mod.EditRecipe] = None
    edit_target_file: Optional[Path] = None
    edit_orig_readonly_file: Optional[Path] = None
    edit_orig_text: Optional[str] = None
    edit_mtime_ns: int = 0

    if scenario in EDIT_SCENARIOS and mode == "gpu-single-cmd" and not dry_run:
        eroot = edit_root if edit_root is not None else Path(f"/dev/shm/gpucc_edit_bench_{os.getpid()}")
        edit_tree_dir = eroot / f"{target}_{scenario}"
        spec, _ = edit_mod.prepare_isolated_edit_tree(spec, edit_tree_dir)
        edit_recipe = edit_mod.get_kernel_edit_recipe(scenario, Path(spec["src_root"]))
        edit_target_file = Path(spec["src_root"]) / edit_recipe.rel_path
        edit_orig_readonly_file = Path(orig_src_root) / edit_recipe.rel_path
        edit_orig_text = edit_target_file.read_text(encoding="utf-8")
        edit_mtime_ns = os.lstat(edit_target_file).st_mtime_ns

    try:
        return _bench_kernel_inner(
            target=target,
            spec=spec,
            mode=mode,
            tdir=tdir,
            gpucc_bin=gpucc_bin,
            client_bin=client_bin,
            sock=sock,
            repeats=repeats,
            jobs=jobs,
            warm_only=warm_only,
            skip_qemu=skip_qemu,
            budget_ms=budget_ms,
            dry_run=dry_run,
            scenario=scenario,
            check_path=check_path,
            max_median_ms=max_median_ms,
            save_stderr=save_stderr,
            stderr_dir=stderr_dir,
            verify_edit_ref=verify_edit_ref,
            cmd_timeout=cmd_timeout,
            edit_tree_dir=edit_tree_dir,
            edit_recipe=edit_recipe,
            edit_target_file=edit_target_file,
            edit_orig_readonly_file=edit_orig_readonly_file,
            edit_orig_text=edit_orig_text,
            edit_mtime_ns=edit_mtime_ns,
            orig_src_root=orig_src_root,
            orig_ref_dir=orig_ref_dir,
            strict_determinism=strict_determinism,
        )
    finally:
        if edit_tree_dir is not None and edit_tree_dir.exists() and not keep_tmp:
            shutil.rmtree(edit_tree_dir, ignore_errors=True)


def _bench_kernel_inner(
    target: str,
    spec: Dict[str, Any],
    mode: str,
    tdir: Path,
    gpucc_bin: str,
    client_bin: str,
    sock: str,
    repeats: int,
    jobs: int,
    warm_only: bool,
    skip_qemu: bool,
    budget_ms: float,
    dry_run: bool,
    scenario: str,
    check_path: bool,
    max_median_ms: Optional[float],
    save_stderr: bool,
    stderr_dir: Optional[Path],
    verify_edit_ref: bool,
    cmd_timeout: float,
    edit_tree_dir: Optional[Path],
    edit_recipe: Optional[edit_mod.EditRecipe],
    edit_target_file: Optional[Path],
    edit_orig_readonly_file: Optional[Path],
    edit_orig_text: Optional[str],
    edit_mtime_ns: int,
    orig_src_root: str,
    orig_ref_dir: str,
    strict_determinism: bool = False,
) -> Dict[str, Any]:
    src_root = spec["src_root"]
    ref_dir = spec["ref_dir"]
    cfiles = load_list(spec["cfiles_list"])
    whole_non_c, group_non_c = discover_kernel_non_c_objects(src_root, ref_dir, cfiles)

    res: Dict[str, Any] = {
        "target": target,
        "label": spec["label"],
        "mode": mode,
        "scenario": scenario,
        "c_files": len(cfiles),
        "non_c_objs": len(whole_non_c) + len(group_non_c),
        "budget_ms": budget_ms,
    }
    if max_median_ms is not None:
        res["max_median_ms"] = max_median_ms

    vmlinux_path: Optional[Path] = None
    bzimage_path: Optional[Path] = None
    path_check_errors: List[str] = []

    if mode == "gpu-single-cmd":
        vmlinux_path = tdir / "vmlinux"
        bzimage_path = tdir / "bzImage"

        # Preserve exact Kbuild vmlinux.a member order (so head_64.o is at 0x1000000 before head64.c
        # and all initcalls run in identical vmlinux.a order!)
        c_by_rel_o = {os.path.relpath(c, src_root)[:-2] + ".o": c for c in cfiles}
        ordered_inputs: List[str] = []
        used_c: set = set()
        ar_base = ref_dir if os.path.exists(os.path.join(ref_dir, "vmlinux.a")) else src_root
        arp_vmlinux = os.path.join(ar_base, "vmlinux.a")
        if os.path.exists(arp_vmlinux):
            ar_out = subprocess.check_output(["ar", "t", "vmlinux.a"], cwd=ar_base, text=True)
            for m in (x.strip() for x in ar_out.splitlines() if x.strip()):
                if m in c_by_rel_o:
                    ordered_inputs.append(c_by_rel_o[m])
                    used_c.add(c_by_rel_o[m])
                else:
                    ordered_inputs.append(os.path.join(ref_dir, m))
        ver_ts = os.path.join(ref_dir, "init/version-timestamp.o")
        if not os.path.exists(ver_ts):
            ver_ts = os.path.join(src_root, "init/version-timestamp.o")
        if os.path.exists(ver_ts):
            ordered_inputs.append(ver_ts)
        for c in cfiles:
            if c not in used_c:
                ordered_inputs.append(c)

        ordered_rsp = tdir / "ordered_klink_inputs.rsp"
        ordered_rsp.write_text("\n".join(ordered_inputs) + "\n", encoding="utf-8")

        def make_cmd(daemon: bool) -> List[str]:
            cmd = [client_bin, "--daemon-sock", sock] if daemon else [gpucc_bin]
            cmd += [
                "--profile",
                "--batch-size", str(spec["batch_size"]),
                "--gpu-ld",
                "--gpu-kallsyms",
                "--gpu-sorttable",
                "-T", spec["lds_path"],
                "--emit-bzimage", str(bzimage_path),
                "-o", str(vmlinux_path),
            ]
            cmd += spec["gpu_flags"]
            cmd += [f"@{ordered_rsp}"]
            if group_non_c:
                cmd += ["-Wl,--start-group"] + group_non_c + ["-Wl,--end-group"]
            return cmd

        req_env = dict(os.environ)
        env_overrides: Dict[str, str] = {}
        if scenario == "full" and "GPUCC_NO_TU_CACHE" not in req_env:
            req_env["GPUCC_NO_TU_CACHE"] = "1"
            env_overrides["GPUCC_NO_TU_CACHE"] = "1"

        exp_ok, expected_experiments, exp_err = parse_experiments_spec(req_env.get("GPUCC_EXPERIMENTS"))
        res["repro"] = {
            "cwd": src_root,
            "standalone_argv": make_cmd(False),
            "daemon_argv": make_cmd(True),
            "ordered_inputs_rsp": str(ordered_rsp),
            "ordered_inputs_count": len(ordered_inputs),
            "scenario": scenario,
            "env_overrides": env_overrides,
            "experiments_raw": req_env.get("GPUCC_EXPERIMENTS", ""),
        }

        if dry_run:
            res["dry_run_cmds"] = {
                "cold_preview": make_cmd(False)[:28] + [f"... ({len(whole_non_c)} whole + {len(group_non_c)} group non-C .o)"],
                "warm_preview": make_cmd(True)[:30] + [f"... ({len(whole_non_c)} whole + {len(group_non_c)} group non-C .o)"],
                "standalone_argv": make_cmd(False),
                "daemon_argv": make_cmd(True),
                "cwd": src_root,
                "ordered_inputs_rsp": str(ordered_rsp),
                "qemu_initrd": spec["initrd"],
                "qemu_smp": spec["smp"],
            }
            res["ok"] = True
            return res

        if not exp_ok:
            res["ok"] = False
            res["error"] = f"invalid GPUCC_EXPERIMENTS: {exp_err}"
            return res

        capture_stderr = save_stderr or env_flag_truthy(req_env.get("GPUCC_TRACE"))
        eff_stderr_dir = stderr_dir if stderr_dir is not None else (tdir / "stderr")
        if capture_stderr:
            eff_stderr_dir.mkdir(parents=True, exist_ok=True)

        def write_stderr_log(tag: str, err_text: str) -> Optional[str]:
            if not capture_stderr:
                return None
            p = eff_stderr_dir / f"{target}_{mode}_{scenario}_{tag}.stderr.log"
            p.write_text(err_text, encoding="utf-8")
            return str(p)

        def inspect_kernel_outputs() -> Tuple[Dict[str, Dict[str, Any]], bool, List[str]]:
            outs = {
                "vmlinux": inspect_output_file(vmlinux_path),
                "bzImage": inspect_output_file(bzimage_path),
            }
            ok_e, errs_e = verify_vmlinux_elf(vmlinux_path) if outs["vmlinux"]["exists"] else (False, ["vmlinux missing"])
            return outs, ok_e, errs_e

        if not warm_only and scenario not in EDIT_SCENARIOS:
            cold_ms: List[float] = []
            cold_samples: List[Dict[str, Any]] = []
            for idx in range(1, repeats + 1):
                for p in (vmlinux_path, bzimage_path):
                    if p.exists():
                        p.unlink()
                rc, out, err, to, dt = run_cmd(make_cmd(False), cwd=src_root, timeout=cmd_timeout, env=req_env)
                wall_ms = dt * 1000.0
                sfile = write_stderr_log(f"cold_{idx:03d}", err)
                outs, ok_e, errs_e = inspect_kernel_outputs()
                srec = build_sample_record(
                    sample_id=idx,
                    scenario=scenario,
                    wall_ms=wall_ms,
                    rc=rc,
                    timed_out=to,
                    out_text=out,
                    outputs=outs,
                    stderr_file=sfile,
                    vmlinux_elf_ok=ok_e,
                    vmlinux_elf_errors=errs_e if not ok_e else None,
                )
                cold_samples.append(srec)
                if to or rc != 0:
                    res["cold"] = summarize_times(cold_ms, cold_samples)
                    res["ok"] = False
                    res["error"] = f"cold gpu-single-cmd failed (rc={rc}, timeout={to}): {(out + err)[-800:]}"
                    return res
                cold_ms.append(wall_ms)
            res["cold"] = summarize_times(cold_ms, cold_samples)

        warm_ms: List[float] = []
        warm_samples: List[Dict[str, Any]] = []
        last_prof: Dict[str, Any] = {}
        prev_hashes: Optional[Dict[str, Optional[str]]] = None
        baseline_a_hashes: Optional[Dict[str, Optional[str]]] = None
        edit_meta: Dict[str, Any] = {}

        if scenario in EDIT_SCENARIOS:
            assert edit_recipe is not None and edit_target_file is not None and edit_orig_text is not None
            edit_meta = {
                "scenario": scenario,
                "edit_tree": str(edit_tree_dir),
                "rel_path": edit_recipe.rel_path,
                "description": edit_recipe.description,
                "expected_min_compiled": edit_recipe.expected_min_compiled,
            }

            # Warmup on clean baseline state A
            for p in (vmlinux_path, bzimage_path):
                if p.exists():
                    p.unlink()
            rc, out, err, to, dt = run_cmd(make_cmd(True), cwd=src_root, timeout=cmd_timeout, env=req_env)
            write_stderr_log("warmup_state_a", err)
            if to or rc != 0:
                res["ok"] = False
                res["error"] = f"warmup state A failed (rc={rc}, timeout={to}): {(out + err)[-800:]}"
                return res
            a_outs, a_elf_ok, a_elf_errs = inspect_kernel_outputs()
            if not a_elf_ok or not a_outs["bzImage"]["exists"]:
                res["ok"] = False
                res["error"] = f"warmup state A output invalid: elf={a_elf_errs}, bz={a_outs['bzImage']}"
                return res
            baseline_a_hashes = {
                "vmlinux_sha256": a_outs["vmlinux"]["sha256"],
                "bzimage_sha256": a_outs["bzImage"]["sha256"],
            }
            baseline_a_vmlinux_bytes = vmlinux_path.read_bytes()
            baseline_a_size = len(baseline_a_vmlinux_bytes)
            prev_hashes = dict(baseline_a_hashes)
            edit_meta["baseline_a_hashes"] = baseline_a_hashes
            edit_meta["baseline_a_vmlinux_bytes"] = baseline_a_size
            edit_meta["warmup_wall_ms"] = round(dt * 1000.0, 2)

            last_edit_bz_copy: Optional[Path] = None

            for seq in range(1, repeats + 1):
                extra_fields: Dict[str, Any] = {"edit_seq": seq}

                if scenario == "repair":
                    assert edit_recipe.invalid_replacement is not None
                    # Step 1 (untimed): inject invalid C and assert failure with zero published outputs
                    edit_mtime_ns = edit_mod.apply_recipe_edit(
                        edit_target_file,
                        edit_orig_text,
                        edit_recipe.anchor,
                        edit_recipe.invalid_replacement,
                        orig_readonly_file=edit_orig_readonly_file,
                        prev_mtime_ns=edit_mtime_ns,
                    )
                    for p in (vmlinux_path, bzimage_path):
                        if p.exists():
                            p.unlink()
                    irc, iout, ierr, ito, idt = run_cmd(make_cmd(True), cwd=src_root, timeout=cmd_timeout, env=req_env)
                    write_stderr_log(f"repair_invalid_{seq:03d}", ierr)
                    inv_vmlinux = vmlinux_path.exists()
                    inv_bz = bzimage_path.exists()
                    extra_fields["invalid_step"] = {
                        "exit_code": irc,
                        "timed_out": ito,
                        "wall_ms": round(idt * 1000.0, 2),
                        "has_diagnostic": bool((ierr + iout).strip()),
                        "published_vmlinux": inv_vmlinux,
                        "published_bzimage": inv_bz,
                    }
                    inv_errs: List[str] = []
                    if ito:
                        inv_errs.append(f"sample {seq} (repair invalid): timed out")
                    if irc == 0:
                        inv_errs.append(f"sample {seq} (repair invalid): unexpectedly succeeded (rc=0)")
                    if not (ierr + iout).strip():
                        inv_errs.append(f"sample {seq} (repair invalid): empty diagnostic output")
                    if inv_vmlinux or inv_bz:
                        inv_errs.append(
                            f"sample {seq} (repair invalid): published stale/failed artifact "
                            f"(vmlinux={inv_vmlinux}, bzImage={inv_bz})"
                        )
                    if inv_errs:
                        path_check_errors.extend(inv_errs)

                # Apply deterministic unseen valid edit B_seq (outside timer)
                repl = edit_recipe.make_replacement(seq)
                edit_mtime_ns = edit_mod.apply_recipe_edit(
                    edit_target_file,
                    edit_orig_text,
                    edit_recipe.anchor,
                    repl,
                    orig_readonly_file=edit_orig_readonly_file,
                    prev_mtime_ns=edit_mtime_ns,
                )
                for p in (vmlinux_path, bzimage_path):
                    if p.exists():
                        p.unlink()

                rc, out, err, to, dt = run_cmd(make_cmd(True), cwd=src_root, timeout=cmd_timeout, env=req_env)
                wall_ms = dt * 1000.0
                sfile = write_stderr_log(f"warm_{seq:03d}", err)
                outs, ok_e, errs_e = inspect_kernel_outputs()
                srec = build_sample_record(
                    sample_id=seq,
                    scenario=scenario,
                    wall_ms=wall_ms,
                    rc=rc,
                    timed_out=to,
                    out_text=out,
                    outputs=outs,
                    stderr_file=sfile,
                    vmlinux_elf_ok=ok_e,
                    vmlinux_elf_errors=errs_e if not ok_e else None,
                    extra=extra_fields,
                )
                warm_samples.append(srec)
                if to or rc != 0:
                    res["warm"] = summarize_times(warm_ms, warm_samples)
                    res["edit"] = edit_meta
                    res["ok"] = False
                    res["error"] = f"edit sample {seq} failed (rc={rc}, timeout={to}): {(out + err)[-800:]}"
                    return res

                warm_ms.append(wall_ms)
                last_prof = srec["profile"]
                if check_path:
                    perrs = check_sample_path(
                        srec,
                        scenario=scenario,
                        expected_requested=len(cfiles),
                        expected_experiments=expected_experiments,
                        prev_outputs=prev_hashes,
                        strict_determinism=strict_determinism,
                    )
                    if perrs:
                        path_check_errors.extend(perrs)
                prev_hashes = {
                    "vmlinux_sha256": srec.get("vmlinux_sha256"),
                    "bzimage_sha256": srec.get("bzimage_sha256"),
                }

            # Save last edited bzImage before restoring state A so QEMU validates edited kernel too
            if bzimage_path.is_file():
                last_edit_bz_copy = tdir / "bzImage_last_edit"
                shutil.copyfile(bzimage_path, last_edit_bz_copy)
            cand_last_v_bytes = vmlinux_path.read_bytes() if vmlinux_path.is_file() else b""
            cand_last_v_sha = sha256_file(vmlinux_path) if vmlinux_path.is_file() else ""
            cand_last_b_sha = sha256_file(bzimage_path) if bzimage_path.is_file() else ""

            # Restore exact baseline state A on the same daemon and verify recovery!
            edit_mtime_ns = edit_mod.restore_recipe_original(
                edit_target_file,
                edit_orig_text,
                orig_readonly_file=edit_orig_readonly_file,
                prev_mtime_ns=edit_mtime_ns,
            )
            for p in (vmlinux_path, bzimage_path):
                if p.exists():
                    p.unlink()
            rrc, rout, rerr, rto, rdt = run_cmd(make_cmd(True), cwd=src_root, timeout=cmd_timeout, env=req_env)
            write_stderr_log("restore_state_a", rerr)
            rest_outs, rest_elf_ok, rest_elf_errs = inspect_kernel_outputs()
            rest_v_bytes = vmlinux_path.read_bytes() if vmlinux_path.is_file() else b""
            rest_diff_bytes = (
                sum(1 for a, b in zip(baseline_a_vmlinux_bytes, rest_v_bytes) if a != b)
                + abs(len(baseline_a_vmlinux_bytes) - len(rest_v_bytes))
            )
            restore_exact = (
                not rto
                and rrc == 0
                and rest_elf_ok
                and rest_outs["vmlinux"]["sha256"] == baseline_a_hashes["vmlinux_sha256"]
                and rest_outs["bzImage"]["sha256"] == baseline_a_hashes["bzimage_sha256"]
            )
            rest_stats = parse_gpu_stats(rout) or {}
            rest_compiled = rest_stats.get("compiled")
            rest_link_mode = rest_stats.get("link_mode")
            require_exact_restore = strict_determinism or (rest_link_mode in ("patch", "replay"))
            restore_ok = restore_exact or (
                not require_exact_restore
                and not rto
                and rrc == 0
                and rest_elf_ok
                and rest_outs["bzImage"]["exists"]
                and len(rest_v_bytes) == baseline_a_size
                and (rest_diff_bytes <= 16 if rest_compiled == 0 else True)
            )
            edit_meta["restore_exact_match"] = restore_exact
            edit_meta["restore_diff_bytes"] = rest_diff_bytes
            edit_meta["restore_compiled"] = rest_compiled
            edit_meta["restore_check_ok"] = restore_ok
            edit_meta["restore_wall_ms"] = round(rdt * 1000.0, 2)
            if not restore_ok:
                path_check_errors.append(
                    f"restore to baseline state A failed "
                    f"(rc={rrc}, elf_ok={rest_elf_ok}, diff_bytes={rest_diff_bytes}, "
                    f"vmlinux={rest_outs['vmlinux']['sha256']} vs {baseline_a_hashes['vmlinux_sha256']})"
                )

            # Optional standalone fresh reference comparison on last edited state B.
            # Stop the daemon first so standalone gpucc has the full GPU VRAM cleanly!
            if verify_edit_ref and cand_last_v_bytes:
                stop_daemon(client_bin, sock)
                repl_last = edit_recipe.make_replacement(repeats)
                edit_mtime_ns = edit_mod.apply_recipe_edit(
                    edit_target_file,
                    edit_orig_text,
                    edit_recipe.anchor,
                    repl_last,
                    orig_readonly_file=edit_orig_readonly_file,
                    prev_mtime_ns=edit_mtime_ns,
                )
                ref_out_dir = tdir / "edit_ref_check"
                ref_out_dir.mkdir(parents=True, exist_ok=True)
                ref_vmlinux = ref_out_dir / "vmlinux"
                ref_bz = ref_out_dir / "bzImage"
                ref_cache = ref_out_dir / "cache"
                ref_mg = ref_out_dir / "minigas"
                ref_cache.mkdir(parents=True, exist_ok=True)
                ref_mg.mkdir(parents=True, exist_ok=True)
                ref_env = dict(os.environ)
                ref_env["GPUCC_NO_TU_CACHE"] = "1"
                ref_env["GPUCC_EXPERIMENTS"] = "none"
                ref_env["GPUCC_CACHE_DIR"] = str(ref_cache)
                ref_env["GPUCC_MINIGAS_CACHE_DIR"] = str(ref_mg)
                ref_cmd = [
                    gpucc_bin,
                    "--profile",
                    "--batch-size", str(spec["batch_size"]),
                    "--gpu-ld",
                    "--gpu-kallsyms",
                    "--gpu-sorttable",
                    "-T", spec["lds_path"],
                    "--emit-bzimage", str(ref_bz),
                    "-o", str(ref_vmlinux),
                ] + spec["gpu_flags"] + [f"@{ordered_rsp}"]
                if group_non_c:
                    ref_cmd += ["-Wl,--start-group"] + group_non_c + ["-Wl,--end-group"]
                rrc, rout, rerr, rto, _ = run_cmd(ref_cmd, cwd=src_root, timeout=cmd_timeout, env=ref_env)
                ref_v_bytes = ref_vmlinux.read_bytes() if ref_vmlinux.is_file() else b""
                ref_diff_bytes = (
                    sum(1 for a, b in zip(ref_v_bytes, cand_last_v_bytes) if a != b)
                    + abs(len(ref_v_bytes) - len(cand_last_v_bytes))
                )
                ref_exact = (
                    not rto
                    and rrc == 0
                    and ref_vmlinux.is_file()
                    and ref_bz.is_file()
                    and sha256_file(ref_vmlinux) == cand_last_v_sha
                    and sha256_file(ref_bz) == cand_last_b_sha
                )
                edit_meta["ref_verify_exact"] = ref_exact
                edit_meta["ref_verify_diff_bytes"] = ref_diff_bytes
                edit_meta["ref_verify_ok"] = (
                    not rto
                    and rrc == 0
                    and ref_vmlinux.is_file()
                    and ref_bz.is_file()
                    and (ref_exact or (not strict_determinism and len(ref_v_bytes) == len(cand_last_v_bytes)))
                )
                if not edit_meta["ref_verify_ok"]:
                    path_check_errors.append(
                        f"edit fresh reference mismatch (rc={rrc}, timeout={rto}, diff_bytes={ref_diff_bytes}, err={rerr[-300:]})"
                    )
                shutil.rmtree(ref_out_dir, ignore_errors=True)
                edit_mtime_ns = edit_mod.restore_recipe_original(
                    edit_target_file,
                    edit_orig_text,
                    orig_readonly_file=edit_orig_readonly_file,
                    prev_mtime_ns=edit_mtime_ns,
                )
            res["edit"] = edit_meta

            # Boot QEMU on last edited kernel if available (and not skipped)
            if last_edit_bz_copy is not None and not skip_qemu:
                q_edit_ok, q_edit_dt, q_edit_tail = verify_qemu_boot(
                    last_edit_bz_copy,
                    spec["initrd"],
                    spec["smp"],
                    spec["mem_mb"],
                    spec["qemu_timeout"],
                    spec["require_net_ping"],
                    tdir / "qemu_serial_edit.log",
                )
                edit_meta["edit_qemu_boot_ok"] = q_edit_ok
                edit_meta["edit_qemu_boot_s"] = round(q_edit_dt, 2)
                if not q_edit_ok:
                    path_check_errors.append(f"QEMU boot failed on edited kernel: {q_edit_tail[-5:]}")

        else:
            # Standard warm daemon series: 1 untimed warmup (idx=0) + repeats timed samples (1..repeats)
            for idx in range(repeats + 1):
                for p in (vmlinux_path, bzimage_path):
                    if p.exists():
                        p.unlink()
                rc, out, err, to, dt = run_cmd(make_cmd(True), cwd=src_root, timeout=cmd_timeout, env=req_env)
                wall_ms = dt * 1000.0
                if idx == 0:
                    write_stderr_log("warmup", err)
                    if to or rc != 0:
                        res["ok"] = False
                        res["error"] = f"warmup gpu-single-cmd failed (rc={rc}, timeout={to}): {(out + err)[-800:]}"
                        return res
                    continue

                sfile = write_stderr_log(f"warm_{idx:03d}", err)
                outs, ok_e, errs_e = inspect_kernel_outputs()
                srec = build_sample_record(
                    sample_id=idx,
                    scenario=scenario,
                    wall_ms=wall_ms,
                    rc=rc,
                    timed_out=to,
                    out_text=out,
                    outputs=outs,
                    stderr_file=sfile,
                    vmlinux_elf_ok=ok_e,
                    vmlinux_elf_errors=errs_e if not ok_e else None,
                )
                warm_samples.append(srec)
                if to or rc != 0:
                    res["warm"] = summarize_times(warm_ms, warm_samples)
                    res["ok"] = False
                    res["error"] = f"warm gpu-single-cmd sample {idx} failed (rc={rc}, timeout={to}): {(out + err)[-800:]}"
                    return res
                warm_ms.append(wall_ms)
                last_prof = srec["profile"]
                if check_path:
                    perrs = check_sample_path(
                        srec,
                        scenario=scenario,
                        expected_requested=len(cfiles),
                        expected_experiments=expected_experiments,
                        prev_outputs=prev_hashes,
                        strict_determinism=strict_determinism,
                    )
                    if perrs:
                        path_check_errors.extend(perrs)
                prev_hashes = {
                    "vmlinux_sha256": srec.get("vmlinux_sha256"),
                    "bzimage_sha256": srec.get("bzimage_sha256"),
                }

        res["warm"] = summarize_times(warm_ms, warm_samples)
        unique_v_hashes = {s.get("vmlinux_sha256") for s in warm_samples if s.get("vmlinux_sha256")}
        res["unique_vmlinux_hashes"] = len(unique_v_hashes)
        res["output_hashes_identical"] = (len(unique_v_hashes) == 1) if warm_samples else False
        res["profile"] = last_prof
        res["best_profile"] = res["warm"].get("best_profile", {})
        res["budget_pass"] = res["warm"]["best_ms"] < budget_ms
        if max_median_ms is not None:
            res["median_budget_pass"] = res["warm"]["median_ms"] <= max_median_ms
        if check_path or path_check_errors:
            res["path_check_ok"] = len(path_check_errors) == 0
            if path_check_errors:
                res["path_check_errors"] = path_check_errors

    elif mode == "gpu-compile-host-ld":
        obj_dir = tdir / "gpucc_objs"
        link_tree = tdir / "link_tree"
        vmlinux_path = link_tree / "vmlinux"
        bzimage_path = link_tree / "arch/x86/boot/bzImage"

        def make_compile_cmd(daemon: bool) -> List[str]:
            cmd = [client_bin, "--daemon-sock", sock] if daemon else [gpucc_bin]
            cmd += [
                "--profile",
                "--batch-size", str(spec["batch_size"]),
                "--outdir", str(obj_dir),
            ]
            cmd += spec["gpu_flags"] + [f"@{spec['cfiles_list']}"]
            return cmd

        if dry_run:
            res["dry_run_cmds"] = {
                "compile_cold": make_compile_cmd(False)[:16] + ["..."],
                "compile_warm": make_compile_cmd(True)[:18] + ["..."],
                "host_link_tree": str(link_tree),
                "qemu_initrd": spec["initrd"],
                "qemu_smp": spec["smp"],
            }
            res["ok"] = True
            return res

        if not warm_only:
            cold_c_ms: List[float] = []
            for _ in range(repeats):
                shutil.rmtree(obj_dir, ignore_errors=True)
                obj_dir.mkdir(parents=True, exist_ok=True)
                rc, out, err, to, dt = run_cmd(make_compile_cmd(False), cwd=src_root, timeout=180.0)
                if to or rc != 0:
                    res["ok"] = False
                    res["error"] = f"cold gpucc compile failed (rc={rc}): {(out + err)[-600:]}"
                    return res
                cold_c_ms.append(dt * 1000.0)
            res["cold_compile"] = summarize_times(cold_c_ms)

        warm_c_ms: List[float] = []
        last_prof = {}
        for idx in range(repeats + 1):
            shutil.rmtree(obj_dir, ignore_errors=True)
            obj_dir.mkdir(parents=True, exist_ok=True)
            rc, out, err, to, dt = run_cmd(make_compile_cmd(True), cwd=src_root, timeout=180.0)
            if to or rc != 0:
                res["ok"] = False
                res["error"] = f"warm gpucc compile failed (rc={rc}): {(out + err)[-600:]}"
                return res
            if idx > 0:
                warm_c_ms.append(dt * 1000.0)
                last_prof = parse_gpu_profile(out)
        res["warm_compile"] = summarize_times(warm_c_ms)
        res["profile"] = last_prof

        # Prepare strictly isolated link tree & run 3-pass GNU ld
        prepare_isolated_link_tree(src_root, ref_dir, link_tree)
        mapping = map_gpucc_objs(cfiles, src_root, obj_dir)
        swapped = set()
        for rel_o, src_o in mapping.items():
            if not src_o.exists():
                res["ok"] = False
                res["error"] = f"missing gpucc object: {src_o}"
                return res
            dst_o = link_tree / rel_o
            dst_o.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_o, dst_o)
            swapped.add(rel_o)
        update_thin_archives(link_tree, swapped)

        ok_link, link_s, link_err = run_host_link_bzimage(link_tree, spec["kallsyms_flag"])
        if not ok_link:
            res["ok"] = False
            res["error"] = f"host link_bzimage failed: {link_err}"
            return res
        link_ms = round(link_s * 1000.0, 2)
        res["host_link_ms"] = link_ms
        res["warm_total_ms"] = round(res["warm_compile"]["best_ms"] + link_ms, 2)
        res["budget_pass"] = res["warm_total_ms"] < budget_ms

    elif mode == "gcc-baseline":
        obj_dir = tdir / "gcc_objs"
        link_tree = tdir / "link_tree"
        vmlinux_path = link_tree / "vmlinux"
        bzimage_path = link_tree / "arch/x86/boot/bzImage"

        if dry_run:
            res["dry_run_cmds"] = {
                "compile": f"gcc -O2 -j{jobs} ({len(cfiles)} files from {src_root} using .*.o.cmd flags)",
                "host_link_tree": str(link_tree),
                "qemu_initrd": spec["initrd"],
                "qemu_smp": spec["smp"],
            }
            res["ok"] = True
            return res

        # Extract per-file GCC flags from read-only .<stem>.o.cmd files in src_root
        kcmds: List[Tuple[str, List[str]]] = []
        for path in cfiles:
            rel = os.path.relpath(path, src_root)
            d = os.path.dirname(rel)
            base = os.path.basename(rel)[:-2]
            cmdfile = os.path.join(src_root, d, f".{base}.o.cmd")
            out_flags: List[str] = []
            if os.path.exists(cmdfile):
                first = open(cmdfile, encoding="utf-8", errors="replace").readline()
                m = re.search(r":=\s*(.+)$", first)
                if m:
                    toks = shlex.split(m.group(1).split(";")[0].strip())
                    i = 1
                    has_opt = False
                    while i < len(toks):
                        t = toks[i]
                        if t.startswith("-Wp,-MMD,"):
                            i += 1
                        elif t == "-o":
                            i += 2
                        elif t == rel or t == path:
                            i += 1
                        else:
                            if t in ("-O0", "-O1", "-O2", "-O3", "-Os"):
                                has_opt = True
                            out_flags.append(t)
                            i += 1
                    if not has_opt:
                        out_flags.append("-O2")
            kcmds.append((rel, out_flags))

        shutil.rmtree(obj_dir, ignore_errors=True)
        obj_dir.mkdir(parents=True, exist_ok=True)

        gcc_inc_candidates = sorted(glob.glob("/usr/lib/gcc/x86_64-linux-gnu/*/include"))
        gcc_isys = ["-isystem", gcc_inc_candidates[-1]] if gcc_inc_candidates else []

        def compile_one(item: Tuple[int, Tuple[str, List[str]]]) -> Tuple[str, Path]:
            idx, (rel, fl) = item
            out_o = obj_dir / f"{idx:04d}.o"
            cmd = ["gcc"] + gcc_isys + fl + ["-w", rel, "-o", str(out_o)]
            rc, out, err, to, _ = run_cmd(cmd, cwd=src_root, timeout=120.0)
            if to or rc != 0:
                raise RuntimeError(f"gcc failed on {rel}: {(err or out)[-300:]}")
            return rel[:-2] + ".o", out_o

        t0 = time.perf_counter()
        swapped_map: Dict[str, Path] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            for rel_o, out_o in ex.map(compile_one, enumerate(kcmds)):
                swapped_map[rel_o] = out_o
        compile_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        prepare_isolated_link_tree(src_root, ref_dir, link_tree)
        for rel_o, src_o in swapped_map.items():
            dst_o = link_tree / rel_o
            dst_o.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_o, dst_o)
        update_thin_archives(link_tree, set(swapped_map.keys()))

        ok_link, link_s, link_err = run_host_link_bzimage(link_tree, spec["kallsyms_flag"])
        if not ok_link:
            res["ok"] = False
            res["error"] = f"gcc host link_bzimage failed: {link_err}"
            return res
        link_ms = round(link_s * 1000.0, 2)
        res["gcc_compile_ms"] = compile_ms
        res["host_link_ms"] = link_ms
        res["total_ms"] = round(compile_ms + link_ms, 2)
        res["budget_pass"] = res["total_ms"] < budget_ms

    # Validate vmlinux ELF64 invariants via readelf -h -l
    assert vmlinux_path is not None and bzimage_path is not None
    ok_elf, elf_errs = verify_vmlinux_elf(vmlinux_path)
    res["vmlinux_elf_ok"] = ok_elf
    if elf_errs:
        res["vmlinux_elf_errors"] = elf_errs

    # Live QEMU boot check
    if skip_qemu:
        res["qemu_skipped"] = True
        final_ok = ok_elf
    else:
        q_ok, q_dt, q_tail = verify_qemu_boot(
            bzimage_path,
            spec["initrd"],
            spec["smp"],
            spec["mem_mb"],
            spec["qemu_timeout"],
            spec["require_net_ping"],
            tdir / "qemu_serial.log",
        )
        res["qemu_boot_ok"] = q_ok
        res["qemu_boot_s"] = round(q_dt, 2)
        res["qemu_tail"] = q_tail[-10:]
        final_ok = ok_elf and q_ok

    if path_check_errors:
        final_ok = False
        res.setdefault("error", "; ".join(path_check_errors[:5]))
    if res.get("median_budget_pass") is False:
        final_ok = False
        med = res.get("warm", {}).get("median_ms")
        res["error"] = f"median {med}ms exceeded --max-median-ms {max_median_ms}ms"
    res["ok"] = final_ok

    return res


def check_prereqs(targets: List[str], modes: List[str], gpucc_bin: str, client_bin: str) -> List[str]:
    missing: List[str] = []
    if any(m in ("gpu-single-cmd", "gpu-compile-host-ld") for m in modes):
        for p in (gpucc_bin, client_bin):
            if not os.path.exists(p):
                missing.append(f"compiler binary missing: {p}")
    for tool in ("gcc", "ld", "ar", "readelf", "nm", "objcopy"):
        if not shutil.which(tool):
            missing.append(f"required tool missing in PATH: {tool}")
    for t in targets:
        spec = get_target_spec(t)
        if spec["kind"] == "userspace":
            if not spec["files"] or not all(os.path.exists(f) for f in spec["files"]):
                missing.append(f"benchmark sources missing for {t} (BENCH_DIR={BENCH_DIR})")
        else:
            for k in ("src_root", "ref_dir", "cfiles_list", "lds_path", "initrd"):
                if not os.path.exists(spec[k]):
                    missing.append(f"kernel asset missing for {t} ({k}): {spec[k]}")
    if any(t in KERNEL_TARGETS for t in targets) and not shutil.which("qemu-system-x86_64"):
        missing.append("qemu-system-x86_64 missing in PATH")
    return missing


def print_summary_table(results: List[Dict[str, Any]], budget_ms: float) -> None:
    print("\n" + "=" * 96)
    print(f"{'TARGET':22s} {'MODE':20s} {'WALL(ms)':12s} {'LINK(ms)':10s} {'ELF':6s} {'BOOT/RUN':10s} {'<500ms'}")
    print("-" * 96)
    for r in results:
        t = r["target"]
        m = r["mode"]
        wall = "-"
        link = "-"
        if "warm" in r and isinstance(r["warm"], dict):
            wall = f"{r['warm']['best_ms']:.1f}"
        elif "warm_total_ms" in r:
            wall = f"{r['warm_total_ms']:.1f}"
        elif "total_ms" in r:
            wall = f"{r['total_ms']:.1f}"
        elif "total" in r and isinstance(r["total"], dict):
            wall = f"{r['total']['best_ms']:.1f}"

        if "host_link_ms" in r:
            link = f"{r['host_link_ms']:.1f}"
        elif "link_ms" in r:
            link = f"{r['link_ms']:.1f}"
        elif "profile" in r and "Link" in r["profile"]:
            link = f"{r['profile']['Link']:.1f}"

        elf_s = "OK" if r.get("vmlinux_elf_ok") else ("FAIL" if "vmlinux_elf_ok" in r else "-")
        if "qemu_boot_ok" in r:
            run_s = f"OK({r['qemu_boot_s']}s)" if r["qemu_boot_ok"] else "BOOT_FAIL"
        elif r.get("qemu_skipped"):
            run_s = "SKIP"
        elif "smoke_ok" in r:
            run_s = "OK" if r["smoke_ok"] else "FAIL"
        elif "dry_run_cmds" in r:
            run_s = "DRY_RUN"
        else:
            run_s = "ERR"

        if "budget_pass" in r:
            b_s = f"PASS (<{budget_ms:.0f}ms)" if r["budget_pass"] else f"FAIL (>={budget_ms:.0f}ms)"
        else:
            b_s = "-"
        print(f"{t:22s} {m:20s} {wall:12s} {link:10s} {elf_s:6s} {run_s:10s} {b_s}")
    print("=" * 96)


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-End <500ms Linux Kernel + Multi-TU GPU Link Benchmark Suite")
    ap.add_argument(
        "--mode",
        choices=["gpu-single-cmd", "gpu-compile-host-ld", "gcc-baseline", "all"],
        default="gpu-single-cmd",
    )
    ap.add_argument(
        "--targets",
        default="all",
        help=f"Comma-separated targets from {ALL_TARGETS} or 'all' / 'kernel' / 'userspace'",
    )
    ap.add_argument("--repeats", type=int, default=3, help="Timed repeats per measurement (best, median, p95)")
    ap.add_argument("--warm-only", action="store_true", help="Skip cold-start runs and measure warm daemon only")
    ap.add_argument("--jobs", type=int, default=16, help="Parallel GCC jobs for gcc-baseline mode")
    ap.add_argument("--budget-ms", type=float, default=500.0, help="Target compile+link wall budget in ms")
    ap.add_argument(
        "--scenario",
        choices=list(ALL_SCENARIOS),
        default="default",
        help="Benchmark scenario contract (default, full, objects, unchanged, leaf, resize, header, config, repair)",
    )
    ap.add_argument(
        "--check-path",
        action="store_true",
        help="Assert scenario path invariants, effective GPUCC_EXPERIMENTS, and fresh outputs per sample",
    )
    ap.add_argument(
        "--max-median-ms",
        type=float,
        default=None,
        help="Fail with nonzero exit code if warm median wall time exceeds this threshold (ms)",
    )
    ap.add_argument("--save-stderr", action="store_true", help="Save per-sample stderr logs (auto-on with GPUCC_TRACE=1)")
    ap.add_argument("--stderr-dir", default=None, help="Directory for saved per-sample stderr logs")
    ap.add_argument("--edit-root", default=None, help="Root directory for isolated mutable edit fixtures (default: /dev/shm)")
    ap.add_argument("--verify-edit-ref", action="store_true", help="Compare final edit output byte-for-byte against fresh standalone build")
    ap.add_argument("--strict-determinism", action="store_true", help="Fail --check-path on any byte drift across unchanged repeats or edit restores")
    ap.add_argument("--cmd-timeout", type=float, default=180.0, help="Per-invocation compiler timeout in seconds")
    ap.add_argument("--workdir", default=None, help="Optional explicit benchmark working directory")
    ap.add_argument("--gpucc-bin", default=None)
    ap.add_argument("--client-bin", default=None)
    ap.add_argument("--daemon-sock", default=None)
    ap.add_argument("--skip-qemu", action="store_true", help="Skip live QEMU boot check")
    ap.add_argument("--dry-run", action="store_true", help="Validate all paths and print commands without executing")
    ap.add_argument("--keep-tmp", action="store_true", help="Preserve working directory after exit")
    ap.add_argument("--json-out", default=None, help="Save JSON benchmark report to path")
    args = ap.parse_args()

    if args.repeats < 1:
        print("ERROR: --repeats must be >= 1", file=sys.stderr)
        return 2

    if args.targets == "all":
        targets = list(ALL_TARGETS)
    elif args.targets == "kernel":
        targets = ["linux_boot_695", "linux_boot_ext_1648"]
    elif args.targets == "userspace":
        targets = ["zlib", "lua", "sqlite"]
    else:
        targets = [x.strip() for x in args.targets.split(",") if x.strip()]
        for t in targets:
            if t not in ALL_TARGETS:
                print(f"ERROR: unknown target '{t}' (valid: {ALL_TARGETS})", file=sys.stderr)
                return 2

    modes = ["gpu-single-cmd", "gpu-compile-host-ld", "gcc-baseline"] if args.mode == "all" else [args.mode]
    gpucc_bin = args.gpucc_bin or resolve_bin("gpucc")
    client_bin = args.client_bin or resolve_bin("gpucc-client")

    missing = check_prereqs(targets, modes, gpucc_bin, client_bin)
    if missing:
        print("PREREQUISITE CHECK FAILED:", file=sys.stderr)
        for m in missing:
            print(f"  - {m}", file=sys.stderr)
        return 2

    workdir = Path(args.workdir) if args.workdir else Path(f"/tmp/gpucc_klink_bench_{os.getpid()}")
    workdir.mkdir(parents=True, exist_ok=True)
    stderr_dir = Path(args.stderr_dir) if args.stderr_dir else None
    if stderr_dir is None and args.json_out and (args.save_stderr or env_flag_truthy(os.environ.get("GPUCC_TRACE"))):
        jp = Path(args.json_out)
        stderr_dir = jp.parent / f"{jp.stem}_stderr"
    edit_root = Path(args.edit_root) if args.edit_root else None
    owned_sock: Optional[str] = None
    sock = args.daemon_sock
    if not sock:
        sock = str(workdir / "gpucc_klink.sock")
        owned_sock = sock

    results: List[Dict[str, Any]] = []
    meta = get_system_meta()
    meta["scenario"] = args.scenario
    meta["check_path"] = args.check_path
    meta["max_median_ms"] = args.max_median_ms
    print(f"Workdir: {workdir} (isolated; /tmp/linux-boot* is read-only)")
    print(f"GPU    : {meta['gpu']} | Commit: {meta['commit']} | Modes: {modes} | Targets: {targets} | Scenario: {args.scenario}")

    try:
        for mode in modes:
            for t in targets:
                if owned_sock and not args.dry_run and mode in ("gpu-single-cmd", "gpu-compile-host-ld"):
                    stop_daemon(client_bin, sock)
                spec = get_target_spec(t)
                print(f"\n>>> [{mode}] {t} ({args.scenario}): {spec['label']}", flush=True)
                if spec["kind"] == "userspace":
                    r = bench_userspace(
                        t, spec, mode, workdir, gpucc_bin, client_bin, sock,
                        args.repeats, args.jobs, args.warm_only, args.dry_run,
                    )
                    if args.max_median_ms is not None and "warm" in r and isinstance(r["warm"], dict):
                        med_ok = r["warm"]["median_ms"] <= args.max_median_ms
                        r["max_median_ms"] = args.max_median_ms
                        r["median_budget_pass"] = med_ok
                        if not med_ok:
                            r["ok"] = False
                            r["error"] = f"median {r['warm']['median_ms']}ms exceeded --max-median-ms {args.max_median_ms}ms"
                else:
                    r = bench_kernel(
                        t, spec, mode, workdir, gpucc_bin, client_bin, sock,
                        args.repeats, args.jobs, args.warm_only, args.skip_qemu,
                        args.budget_ms, args.dry_run,
                        scenario=args.scenario,
                        check_path=args.check_path,
                        max_median_ms=args.max_median_ms,
                        save_stderr=args.save_stderr,
                        stderr_dir=stderr_dir,
                        edit_root=edit_root,
                        verify_edit_ref=args.verify_edit_ref,
                        cmd_timeout=args.cmd_timeout,
                        keep_tmp=args.keep_tmp,
                        strict_determinism=args.strict_determinism,
                    )
                results.append(r)
                if args.dry_run:
                    print(json.dumps(r, indent=2))
                elif not r.get("ok"):
                    print(f"  [FAILED] {r.get('error') or r.get('path_check_errors') or r.get('vmlinux_elf_errors') or r.get('qemu_tail')}", flush=True)
                else:
                    compact = {
                        k: v for k, v in r.items()
                        if k not in ("qemu_tail", "profile", "best_profile", "repro")
                    }
                    if "warm" in compact and isinstance(compact["warm"], dict):
                        compact["warm"] = {
                            k: v for k, v in compact["warm"].items() if k not in ("samples", "best_profile")
                        }
                    print(f"  [OK] {json.dumps(compact)}", flush=True)
    finally:
        if owned_sock and not args.dry_run:
            stop_daemon(client_bin, owned_sock)
        if not args.keep_tmp:
            shutil.rmtree(workdir, ignore_errors=True)

    print_summary_table(results, args.budget_ms)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps({"meta": meta, "results": results}, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report to {out_p}")

    all_ok = all(r.get("ok", False) for r in results)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
