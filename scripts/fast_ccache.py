#!/usr/bin/env python3
"""
Worktree-relocatable content-addressed C/C++/CUDA object cache in /dev/shm/gpucc_build_cache.
Allows parallel git worktrees of /gpucc-copy to reuse unchanged .cu.o / .cpp.o objects in <1s
while strictly invalidating whenever any transitive local header or compiler flag changes.
"""
import hashlib
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

CACHE_DIR = Path(os.environ.get("GPUCC_BUILD_CACHE_DIR", "/dev/shm/gpucc_build_cache"))
INC_RE = re.compile(rb'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def expand_rsp_args(argv):
    out = []
    for a in argv:
        if a.startswith("@") and os.path.isfile(a[1:]):
            out.extend(Path(a[1:]).read_text(encoding="utf-8", errors="replace").split())
        else:
            out.append(a)
    return out


def find_repo_root(src_path: Path) -> Path:
    p = src_path.resolve().parent
    while p != p.parent:
        if (p / "CMakeLists.txt").is_file() and (p / "src").is_dir():
            return p
        p = p.parent
    return src_path.resolve().parent


def collect_local_deps(src_path: Path, inc_dirs):
    visited = {}
    stack = [src_path.resolve()]
    while stack:
        cur = stack.pop()
        if cur in visited or not cur.is_file():
            continue
        data = cur.read_bytes()
        visited[cur] = hashlib.sha256(data).hexdigest()
        for m in INC_RE.finditer(data):
            rel = m.group(1).decode("utf-8", errors="replace")
            cands = [cur.parent / rel] + [d / rel for d in inc_dirs]
            for c in cands:
                rc = c.resolve()
                if rc.is_file():
                    if rc not in visited:
                        stack.append(rc)
                    break
    return visited


def compute_key_and_parse(raw_argv):
    if len(raw_argv) < 4:
        return None
    compiler = raw_argv[1]
    expanded = []
    i = 2
    while i < len(raw_argv):
        a = raw_argv[i]
        if a == "--options-file" and i + 1 < len(raw_argv) and os.path.isfile(raw_argv[i + 1]):
            expanded.extend(Path(raw_argv[i + 1]).read_text().split())
            i += 2
        else:
            expanded.extend(expand_rsp_args([a]))
            i += 1

    src_file = None
    out_file = None
    dep_file = None
    dep_target = None
    has_c = False
    inc_dirs = []
    norm_flags = [os.path.basename(compiler)]

    j = 0
    while j < len(expanded):
        t = expanded[j]
        if t == "-c":
            has_c = True
            if j + 1 < len(expanded) and not expanded[j + 1].startswith("-"):
                src_file = expanded[j + 1]
                j += 2
                continue
            j += 1
        elif t == "-o" and j + 1 < len(expanded):
            out_file = expanded[j + 1]
            j += 2
        elif t == "-MF" and j + 1 < len(expanded):
            dep_file = expanded[j + 1]
            j += 2
        elif t == "-MT" and j + 1 < len(expanded):
            dep_target = expanded[j + 1]
            j += 2
        elif t in ("-MD", "-MMD"):
            j += 1
        elif t.startswith("--threads") or t.startswith("--split-compile"):
            if "=" not in t and j + 1 < len(expanded) and expanded[j + 1].isdigit():
                j += 2
            else:
                j += 1
        elif t == "-I" and j + 1 < len(expanded):
            inc_dirs.append(Path(expanded[j + 1]))
            j += 2
        elif t.startswith("-I"):
            inc_dirs.append(Path(t[2:]))
            j += 1
        else:
            if not t.startswith("-") and t.endswith((".c", ".cc", ".cpp", ".cu")):
                src_file = t
            else:
                norm_flags.append(t)
            j += 1

    if not has_c or not src_file or not out_file:
        return None
    sp = Path(src_file).resolve()
    if not sp.is_file():
        return None
    repo = find_repo_root(sp)
    if (repo / "src").is_dir():
        inc_dirs.append(repo / "src")

    repo_str = str(repo)
    clean_flags = [f.replace(repo_str, "@REPO@") for f in norm_flags]
    deps = collect_local_deps(sp, inc_dirs)

    h = hashlib.sha256()
    h.update(b"GPUCC_FAST_CCACHE_V1\0")
    for cf in clean_flags:
        h.update(cf.encode("utf-8") + b"\0")
    for dp in sorted(deps.keys(), key=lambda p: str(p).replace(repo_str, "@REPO@")):
        rel_key = str(dp).replace(repo_str, "@REPO@")
        h.update(rel_key.encode("utf-8") + b"=" + deps[dp].encode("ascii") + b"\n")

    return {
        "key": h.hexdigest(),
        "src": sp,
        "out": Path(out_file),
        "dep_file": Path(dep_file) if dep_file else None,
        "dep_target": dep_target or out_file,
        "deps": sorted(deps.keys()),
    }


def write_depfile(dep_path: Path, target: str, deps):
    dep_path.parent.mkdir(parents=True, exist_ok=True)
    escaped = " \\\n  ".join(str(d) for d in deps)
    dep_path.write_text(f"{target}: \\\n  {escaped}\n", encoding="utf-8")


def main():
    if os.environ.get("GPUCC_NO_BUILD_CACHE") == "1":
        os.execvp(sys.argv[1], sys.argv[1:])

    info = compute_key_and_parse(sys.argv)
    if info is None:
        os.execvp(sys.argv[1], sys.argv[1:])

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_obj = CACHE_DIR / (info["key"] + ".o")

    if os.environ.get("GPUCC_SEED_FROM_EXISTING") == "1" and info["out"].is_file() and not cached_obj.is_file():
        tmp = CACHE_DIR / f".seed.{info['key']}.{os.getpid()}"
        shutil.copy2(info["out"], tmp)
        os.replace(tmp, cached_obj)
        return 0

    if cached_obj.is_file():
        info["out"].parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cached_obj, info["out"])
        if info["dep_file"] is not None:
            write_depfile(info["dep_file"], info["dep_target"], info["deps"])
        return 0

    rc = subprocess.call(sys.argv[1:])
    if rc == 0 and info["out"].is_file():
        tmp = CACHE_DIR / f".tmp.{info['key']}.{os.getpid()}"
        try:
            shutil.copy2(info["out"], tmp)
            os.replace(tmp, cached_obj)
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
