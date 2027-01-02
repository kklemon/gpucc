#!/usr/bin/env python3
"""
Isolated Mutable Kernel Edit Fixture Manager & Deterministic Edit Recipes
for gpucc Next-Gen Benchmarking (Task A).

Guarantees:
  - Original fixtures (/tmp/linux-boot*, /tmp/linux-boot*-gcc-ref) are strictly
    READ-ONLY and never mutated.
  - Isolated writable copies are placed under --edit-root (default: /dev/shm)
    with zero symlinks and zero hardlinks back to original mutable files.
  - Source lists, -I paths, -include paths, -T linker scripts, and boot paths
    are all rebased to one stable isolated path so __FILE__ matches between
    candidate and reference runs.
  - Every timed edit uses a distinct, previously unseen deterministic value
    that survives code generation, and strictly advances mtime_ns so same-size
    edits never collide on coarse filesystem timestamp granularity.
"""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import shutil
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

EDIT_SCENARIOS = ("leaf", "resize", "header", "config", "repair")

_REL_INC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def assert_isolated_writable_file(dst_path: Path, orig_path: Optional[Path] = None) -> None:
    """Refuse to edit symlinks or hardlinks sharing an inode with the original."""
    if not dst_path.exists():
        raise FileNotFoundError(f"Edit target does not exist: {dst_path}")
    if dst_path.is_symlink():
        raise RuntimeError(f"Refusing to mutate symlink: {dst_path}")
    dst_st = os.lstat(dst_path)
    if dst_st.st_nlink > 1:
        raise RuntimeError(
            f"Refusing to mutate hard-linked file (st_nlink={dst_st.st_nlink}): {dst_path}"
        )
    if orig_path is not None and orig_path.exists():
        orig_st = os.lstat(orig_path)
        if (dst_st.st_dev, dst_st.st_ino) == (orig_st.st_dev, orig_st.st_ino):
            raise RuntimeError(
                f"Refusing to mutate file sharing inode with original: {dst_path} == {orig_path}"
            )


def write_text_monotonic_mtime(path: Path, content: str, prev_mtime_ns: int = 0) -> int:
    """Write text atomically/cleanly and ensure st_mtime_ns strictly advances."""
    old_st = os.lstat(path) if path.exists() else None
    min_ns = max(prev_mtime_ns, old_st.st_mtime_ns if old_st else 0)
    path.write_text(content, encoding="utf-8")
    cur_st = os.lstat(path)
    target_ns = max(cur_st.st_mtime_ns, time.time_ns(), min_ns + 2_000_000)
    os.utime(path, ns=(cur_st.st_atime_ns, target_ns))
    return os.lstat(path).st_mtime_ns


def _copy_regular_file(src: Path, dst: Path) -> None:
    """Copy a real independent file (never a symlink or hardlink)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    real_src = src.resolve()
    shutil.copyfile(real_src, dst)
    shutil.copymode(real_src, dst)


def _copy_dir_tree_deref(src_dir: Path, dst_dir: Path, skip_exts: Tuple[str, ...] = (".cmd",)) -> None:
    for dirpath, _, filenames in os.walk(src_dir, followlinks=False):
        rel = os.path.relpath(dirpath, src_dir)
        out_dir = dst_dir / rel if rel != "." else dst_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        for fn in filenames:
            if fn.startswith(".") and fn.endswith(".cmd"):
                continue
            if skip_exts and fn.endswith(skip_exts):
                continue
            sp = Path(dirpath) / fn
            if sp.is_file():
                _copy_regular_file(sp, out_dir / fn)


def verify_tree_isolation(
    edit_tree_dir: Path,
    orig_src_root: str,
    orig_ref_dir: str,
    rebased_spec: Dict[str, Any],
    cfiles: List[str],
) -> None:
    """Assert zero symlinks and zero path references back to orig_src_root / orig_ref_dir."""
    orig_src_norm = os.path.normpath(orig_src_root)
    orig_ref_norm = os.path.normpath(orig_ref_dir)

    for dirpath, dirnames, filenames in os.walk(edit_tree_dir, followlinks=False):
        for name in dirnames + filenames:
            p = Path(dirpath) / name
            if p.is_symlink():
                raise RuntimeError(f"Isolation violation: symlink found in edit tree: {p}")

    for flag in rebased_spec.get("gpu_flags", []):
        if orig_src_norm in flag or orig_ref_norm in flag:
            raise RuntimeError(f"Isolation violation: flag still references original tree: {flag}")
    for key in ("src_root", "ref_dir", "cfiles_list", "lds_path"):
        val = str(rebased_spec.get(key, ""))
        if orig_src_norm in val or orig_ref_norm in val:
            raise RuntimeError(f"Isolation violation: spec[{key}] references original tree: {val}")
    for cf in cfiles:
        if orig_src_norm in cf or orig_ref_norm in cf:
            raise RuntimeError(f"Isolation violation: C file still references original tree: {cf}")


def prepare_isolated_edit_tree(
    spec: Dict[str, Any],
    edit_tree_dir: Path,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Build a self-contained, strictly isolated writable copy of a kernel fixture
    inside edit_tree_dir (recommended under /dev/shm so / overlay stays clean).

    Returns (rebased_spec, rebased_cfiles).
    """
    orig_src_root = os.path.normpath(spec["src_root"])
    orig_ref_dir = os.path.normpath(spec["ref_dir"])
    orig_cfiles = [
        line.strip()
        for line in Path(spec["cfiles_list"]).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if edit_tree_dir.exists():
        shutil.rmtree(edit_tree_dir)
    dst_src = edit_tree_dir / "src"
    dst_ref = edit_tree_dir / "ref"
    dst_src.mkdir(parents=True, exist_ok=True)

    # 1. Copy ref_dir completely as real independent files (no symlinks).
    _copy_dir_tree_deref(Path(orig_ref_dir), dst_ref, skip_exts=())

    # 2. Copy full recursive trees for include/, arch/x86/include/, arch/x86/boot/,
    #    plus any extra -I subtrees under src_root.
    recursive_dirs: Set[str] = {"include", "arch/x86/include", "arch/x86/boot"}
    for flag in spec.get("gpu_flags", []):
        if flag.startswith("-I"):
            inc_p = os.path.normpath(flag[2:])
            if inc_p.startswith(orig_src_root + "/"):
                rel_inc = os.path.relpath(inc_p, orig_src_root)
                top = rel_inc.split(os.sep)[0]
                if top not in ("include",):
                    recursive_dirs.add(rel_inc)

    for rdir in sorted(recursive_dirs):
        sp = Path(orig_src_root) / rdir
        if sp.is_dir():
            _copy_dir_tree_deref(sp, dst_src / rdir, skip_exts=(".cmd",))

    # 3. Compute relative #include "..." closure across all C files and headers.
    shallow_dirs: Set[str] = {"arch/x86/kernel"}
    for cf in orig_cfiles:
        rel_dir = os.path.dirname(os.path.relpath(cf, orig_src_root))
        cur = rel_dir
        while cur:
            shallow_dirs.add(cur)
            cur = os.path.dirname(cur)

    scanned_files: Set[str] = set()
    scan_queue: List[str] = list(orig_cfiles)

    def _is_in_recursive(rel_dir: str) -> bool:
        for rd in recursive_dirs:
            if rel_dir == rd or rel_dir.startswith(rd + os.sep):
                return True
        return False

    while scan_queue:
        fpath = scan_queue.pop()
        if fpath in scanned_files or not os.path.isfile(fpath):
            continue
        scanned_files.add(fpath)
        fdir = os.path.dirname(fpath)
        try:
            txt = Path(fpath).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for m in _REL_INC_RE.finditer(txt):
            cand = os.path.normpath(os.path.join(fdir, m.group(1)))
            if cand.startswith(orig_src_root + os.sep) and os.path.isfile(cand):
                rdir = os.path.dirname(os.path.relpath(cand, orig_src_root))
                if rdir and not _is_in_recursive(rdir):
                    shallow_dirs.add(rdir)
                if cand not in scanned_files:
                    scan_queue.append(cand)

    # Copy all non-object/non-cmd files in every needed shallow directory.
    for sdir in sorted(shallow_dirs):
        if _is_in_recursive(sdir):
            continue
        sp = Path(orig_src_root) / sdir
        if not sp.is_dir():
            continue
        dp = dst_src / sdir
        dp.mkdir(parents=True, exist_ok=True)
        for fn in os.listdir(sp):
            if fn.startswith(".") or fn.endswith((".o", ".cmd", ".a")):
                continue
            fp = sp / fn
            if fp.is_file():
                _copy_regular_file(fp, dp / fn)

    # 4. Copy required top-level / build metadata artifacts (linker script, config).
    #    (Thin archives vmlinux.a / lib/lib.a / arch/x86/lib/lib.a reside in dst_ref
    #    alongside their referenced .o members.)
    for rel_file in (
        "arch/x86/kernel/vmlinux.lds",
        "init/version-timestamp.o",
        ".config",
    ):
        sp = Path(orig_src_root) / rel_file
        if sp.is_file():
            _copy_regular_file(sp, dst_src / rel_file)

    # 5. Rebase cfiles list and target spec.
    rebased_cfiles: List[str] = []
    for cf in orig_cfiles:
        rel_c = os.path.relpath(cf, orig_src_root)
        dst_c = dst_src / rel_c
        if not dst_c.is_file():
            _copy_regular_file(Path(cf), dst_c)
        rebased_cfiles.append(str(dst_c))

    cfiles_list_path = edit_tree_dir / "cfiles.txt"
    cfiles_list_path.write_text("\n".join(rebased_cfiles) + "\n", encoding="utf-8")

    rebased_spec = dict(spec)
    rebased_spec["src_root"] = str(dst_src)
    rebased_spec["ref_dir"] = str(dst_ref)
    rebased_spec["cfiles_list"] = str(cfiles_list_path)
    rebased_spec["lds_path"] = str(dst_src / "arch/x86/kernel/vmlinux.lds")
    rebased_spec["gpu_flags"] = [
        flag.replace(orig_src_root, str(dst_src)) for flag in spec["gpu_flags"]
    ]

    verify_tree_isolation(edit_tree_dir, orig_src_root, orig_ref_dir, rebased_spec, rebased_cfiles)
    return rebased_spec, rebased_cfiles


@dataclass
class EditRecipe:
    scenario: str
    rel_path: str
    anchor: str
    make_replacement: Callable[[int], str]
    expected_min_compiled: int = 1
    description: str = ""
    invalid_replacement: Optional[str] = None


def get_kernel_edit_recipe(scenario: str, src_root: Path) -> EditRecipe:
    """Return a deterministic, unique-anchor edit recipe verified against src_root."""
    if scenario == "leaf":
        rel = "init/version.c"
        anchor = (
            '\tsize_t maxlen  = bufsize - 1;\n'
            '\tssize_t arglen;\n\n'
            '\targlen = strscpy(init_uts_ns.name.nodename, arg, bufsize);\n'
            '\tif (arglen < 0) {\n'
            '\t\tpr_warn("hostname parameter exceeds %zd characters and will be truncated",\n'
            '\t\t\tmaxlen);\n'
            '\t}'
        )

        def make_leaf(seq: int) -> str:
            tag = f"trunc{seq:04d}"  # exact 9 bytes == len("truncated")
            val = 0x10000000 + seq
            return (
                f'\tsize_t maxlen  = (size_t)0x{val:08x}u;\n'
                '\tssize_t arglen;\n\n'
                '\targlen = strscpy(init_uts_ns.name.nodename, arg, bufsize);\n'
                '\tif (arglen < 0) {\n'
                f'\t\tpr_warn("hostname parameter exceeds %zd characters and will be {tag}",\n'
                '\t\t\tmaxlen);\n'
                '\t}'
            )

        recipe = EditRecipe(
            scenario="leaf",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_leaf,
            expected_min_compiled=1,
            description="Same-size live constant + fixed-width string edit in init/version.c:early_hostname",
        )

    elif scenario == "resize":
        rel = "init/version.c"
        anchor = '\treturn 0;\n}\nearly_param("hostname", early_hostname);'

        def make_resize(seq: int) -> str:
            # Grow function body well past 16B/64B alignment padding on every sample.
            stmts = [f"\tvolatile unsigned long _gpucc_pad = 0x20000000UL + {seq}UL;"]
            for k in range(24 + seq * 8):
                cval = 0x9E3779B9 + ((seq * 131 + k * 17) & 0xFFFFFF)
                stmts.append(f"\t_gpucc_pad = (_gpucc_pad ^ 0x{cval:08x}UL) + ((_gpucc_pad << 1) | 1UL);")
            stmts.append("\treturn (int)(_gpucc_pad & 0UL);")
            return "\n".join(stmts) + '\n}\nearly_param("hostname", early_hostname);'

        recipe = EditRecipe(
            scenario="resize",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_resize,
            expected_min_compiled=1,
            description="Growing live function body in init/version.c:early_hostname to trigger layout resize",
        )

    elif scenario == "header":
        rel = "include/linux/utsname.h"
        anchor = (
            "static inline struct new_utsname *init_utsname(void)\n"
            "{\n"
            "\treturn &init_uts_ns.name;\n"
            "}"
        )

        def make_header(seq: int) -> str:
            val = 0x30000000 + seq
            return (
                "static inline struct new_utsname *init_utsname(void)\n"
                "{\n"
                f"\tvolatile unsigned int _gpucc_hdr_tag = 0x{val:08x}u;\n"
                "\t(void)_gpucc_hdr_tag;\n"
                "\treturn &init_uts_ns.name;\n"
                "}"
            )

        recipe = EditRecipe(
            scenario="header",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_header,
            expected_min_compiled=2,
            description="Subsystem header edit in include/linux/utsname.h:init_utsname",
        )

    elif scenario == "config":
        rel = "include/generated/utsversion.h"
        txt = (src_root / rel).read_text(encoding="utf-8")
        m = re.search(r'^#define\s+UTS_VERSION\s+"[^"]*"$', txt, re.MULTILINE)
        if not m:
            raise RuntimeError(f"Could not find unique UTS_VERSION line in {src_root / rel}")
        anchor = m.group(0)

        def make_config(seq: int) -> str:
            # Must stay <= 64 chars (__NEW_UTS_LEN)
            return f'#define UTS_VERSION "#2 [gcfg-{seq:04d}] Tue Dec 29 13:54:40 UTC 2026"'

        recipe = EditRecipe(
            scenario="config",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_config,
            expected_min_compiled=1,
            description="Widely forced-included config header edit in include/generated/utsversion.h",
        )

    elif scenario == "repair":
        rel = "init/version.c"
        anchor = '\treturn 0;\n}\nearly_param("hostname", early_hostname);'

        def make_repaired(seq: int) -> str:
            val = 0x40000000 + seq
            return (
                f"\tvolatile unsigned int _gpucc_rep = 0x{val:08x}u;\n"
                "\treturn (int)(_gpucc_rep & 0u);\n"
                '}\nearly_param("hostname", early_hostname);'
            )

        invalid_repl = (
            "\tint __gpucc_intentional_syntax_error( { ;;;\n"
            "\treturn 0;\n"
            '}\nearly_param("hostname", early_hostname);'
        )
        recipe = EditRecipe(
            scenario="repair",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_repaired,
            expected_min_compiled=1,
            description="Valid -> invalid syntax error -> repaired valid C -> restored baseline A in init/version.c",
            invalid_replacement=invalid_repl,
        )

    elif scenario == "whitespace":
        rel = "init/version.c"
        anchor = '\treturn 0;\n}\nearly_param("hostname", early_hostname);'

        def make_ws(seq: int) -> str:
            return "\treturn 0; " + (" " * seq) + '\n}\nearly_param("hostname", early_hostname);'

        recipe = EditRecipe(
            scenario="whitespace",
            rel_path=rel,
            anchor=anchor,
            make_replacement=make_ws,
            expected_min_compiled=0,
            description="Whitespace-only control edit in init/version.c",
        )
    else:
        raise ValueError(f"Unsupported edit scenario: {scenario}")

    target_file = src_root / recipe.rel_path
    if not target_file.is_file():
        raise FileNotFoundError(f"Recipe target file missing: {target_file}")
    orig_txt = target_file.read_text(encoding="utf-8")
    cnt = orig_txt.count(recipe.anchor)
    if cnt != 1:
        raise RuntimeError(
            f"Ambiguous or missing anchor in {target_file} for scenario '{scenario}': matched {cnt} times"
        )
    return recipe


def apply_recipe_edit(
    target_file: Path,
    orig_text: str,
    anchor: str,
    replacement: str,
    orig_readonly_file: Optional[Path] = None,
    prev_mtime_ns: int = 0,
) -> int:
    """Apply a verified unique replacement with strict isolation and monotonic mtime."""
    assert_isolated_writable_file(target_file, orig_readonly_file)
    if orig_text.count(anchor) != 1:
        raise RuntimeError(f"Refusing ambiguous anchor in {target_file} (count={orig_text.count(anchor)})")
    new_text = orig_text.replace(anchor, replacement, 1)
    if new_text == orig_text:
        raise RuntimeError(f"Edit produced no change in {target_file}")
    return write_text_monotonic_mtime(target_file, new_text, prev_mtime_ns)


def restore_recipe_original(
    target_file: Path,
    orig_text: str,
    orig_readonly_file: Optional[Path] = None,
    prev_mtime_ns: int = 0,
) -> int:
    """Restore exact original file content with strict isolation and monotonic mtime."""
    assert_isolated_writable_file(target_file, orig_readonly_file)
    return write_text_monotonic_mtime(target_file, orig_text, prev_mtime_ns)
