#!/usr/bin/env python3
"""Measure ARM64 coverage of a configured, trusted FFmpeg 7.1 source tree.

Inventory the C compile commands without running them. Use gpucc directly
for every C input. Optionally keep the verified objects as static libraries.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import tempfile


def inventory(root, assembly=None):
    plan = subprocess.check_output(["make", "-nB", "V=1", "all"], cwd=root, text=True)
    files = {}
    for line in plan.splitlines():
        if not line.startswith("clang ") or " -c " not in line or not line.endswith((".c", ".S")):
            continue
        args = shlex.split(line)
        src = root / args[-1]
        inputs = assembly if src.suffix == ".S" else files
        if inputs is None:
            continue
        if not src.is_file() or root not in src.resolve().parents or src in inputs:
            raise ValueError("unexpected FFmpeg input " + str(src))
        flags = []
        for arg in args[1:]:
            if arg.startswith("-I"):
                flags.append("-I" + str((root / arg[2:]).resolve()))
            elif arg.startswith(("-D", "-U")):
                flags.append(arg)
        inputs[src] = tuple(flags)
    if not files:
        raise ValueError("no clang C commands found, configure FFmpeg with --cc=clang")
    return files


def sweep(options, root, temp):
    assembly = {}
    files = inventory(root, assembly)
    if bool(assembly) != options.arm_asm:
        raise ValueError("use --arm-asm only for a configuration containing ARM assembly")
    includes = ["-I" + str(Path(__file__).resolve().parents[1] / "src/metal/include")] if options.arm_asm else []
    print("Configured C files", len(files), flush=True)
    if options.preprocess_only:
        output = options.preprocess_only.resolve()
        output.mkdir()
        # A single daemon request needs unique basenames across all
        # subdirectories. Keep preprocessing out of the object benchmark.
        paths = {src: output / ".".join(src.relative_to(root).with_suffix(".i").parts) for src in files}
        if len(set(paths.values())) != len(files):
            raise ValueError("duplicate preprocessed basename")

        def preprocess(src):
            subprocess.run(["clang", "-target", "arm64-apple-macos11", "-std=gnu17", "-E", "-P",
                            *includes, *files[src], src, "-o", paths[src]], check=True, cwd=temp, timeout=120)

        with ThreadPoolExecutor(options.jobs) as pool:
            list(pool.map(preprocess, files))
        print("Preprocessed bytes", sum(path.stat().st_size for path in paths.values()))
        return False
    cc = [options.gpucc.resolve(), "--target=arm64-darwin", "-std=gnu17", *includes]
    if options.native_pp:
        cc.append("--native-pp")

    def compile_one(src):
        out = temp / src.relative_to(root).with_suffix(".o")
        out.parent.mkdir(parents=True, exist_ok=True)
        p = subprocess.run([*cc, "--cpu", "-j", "1", *files[src], src, "-o", out],
                           cwd=temp, capture_output=True, text=True, timeout=120)
        if p.returncode == 1 and "gpucc:" in p.stderr:
            return p.stderr.strip()
        p.check_returncode()
        if not out.is_file():
            raise AssertionError(src)
        return None

    # Group successful modules by source directory so duplicate basenames
    # and per-codec include paths remain unambiguous in batch mode.
    groups = defaultdict(list)
    failures = {}
    counts = Counter()
    with ThreadPoolExecutor(options.jobs) as pool:
        for src, error in zip(files, pool.map(compile_one, files)):
            name = str(src.relative_to(root))
            if error:
                failures[name] = error.replace(str(root) + "/", "")
            else:
                groups[src.parent, files[src]].append(src)
                counts[src.relative_to(root).parts[0]] += 1
    totals = Counter(src.relative_to(root).parts[0] for src in files)
    for lib in sorted(totals):
        print(lib, counts[lib], "/", totals[lib], flush=True)

    metrics = Counter()
    for (parent, flags), sources in groups.items():
        directory = temp / parent.relative_to(root)
        for start in range(0, len(sources), 48):
            chunk = sources[start:start+48]
            objects = [directory / src.with_suffix(".o").name for src in chunk]
            expected = [obj.read_bytes() for obj in objects]
            for prefix, mode in [("", []), ("hybrid_", ["--arm-gpu-limit", "256"])]:
                for obj in objects:
                    obj.unlink()
                result = subprocess.check_output([*cc, "--check", "-j", str(options.jobs),
                                                  *mode, *flags, *chunk], cwd=directory,
                                                 text=True, timeout=240)
                stats = dict(x.split("=", 1) for x in result.split() if "=" in x)
                if int(stats["units"]) != len(chunk) or int(stats["asm_external_tus"]):
                    raise AssertionError(result)
                if not mode and (stats["gpu_parsed"] != stats["functions"] or
                                 stats["gpu_parse_tokens"] != stats["definition_tokens"]):
                    raise AssertionError(result)
                if stats["gpu_declarations"] != stats["arm_declarations"]:
                    raise AssertionError(result)
                if (int(stats["gpu_macho_objects"]) != len(chunk) or
                        int(stats["gpu_macho_bytes"]) != sum(map(len,expected))):
                    raise AssertionError(result)
                for key in ("units", "gpu_macho_objects", "gpu_macho_bytes", "functions", "gpu_parsed", "definition_tokens", "gpu_parse_tokens",
                            "arm_declarations", "gpu_declarations", "gpu_declaration_tokens"):
                    metrics[prefix + key] += int(stats[key])
                for obj, baseline in zip(objects, expected):
                    if obj.read_bytes() != baseline:
                        raise AssertionError("object mismatch in " + str(obj))
    if metrics["units"] + len(failures) != len(files):
        raise AssertionError("incomplete sweep")
    if assembly:
        # These are separately authored assembler sources. Use the system
        # assembler explicitly and exclude them from Metal parser counters.
        def assemble(src):
            out = temp / src.relative_to(root).with_suffix(".o")
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.exists() or src.with_suffix(".c") in files:
                raise ValueError("duplicate assembly object " + str(out))
            result = subprocess.check_output([*cc, "--check", *assembly[src], src, "-o", out],
                                             cwd=temp, text=True, timeout=120)
            stats = dict(x.split("=", 1) for x in result.split() if "=" in x)
            if (stats["asm_inputs"] != "1" or stats["asm_external_tus"] != "1" or
                    int(stats["functions"]) or int(stats["metal_submits"])):
                raise AssertionError(result)
            reference = subprocess.check_output(["clang", "-target", "arm64-apple-macos11", "-fPIC",
                                                 "-x", "assembler-with-cpp", *assembly[src], "-c",
                                                 src, "-o", "-"], cwd=temp, timeout=120)
            if reference != out.read_bytes():
                raise AssertionError("assembly mismatch in " + str(src))
        with ThreadPoolExecutor(options.jobs) as pool:
            list(pool.map(assemble, assembly))
        metrics["external_assembly_files"] = len(assembly)
        print("Clang assembly files", len(assembly))
    print(dict(metrics))
    print(len(failures), "compiler rejections")
    if options.report:
        options.report.write_text(json.dumps(dict(configured=len(files), compiled=counts,
                                                 metrics=metrics, failures=failures), indent=2) + "\n")
    if options.archive_dir and not failures:
        # A new directory avoids retaining stale members. Library subtrees
        # may contain duplicate basenames, so give each member a unique name.
        options.archive_dir.mkdir()
        for lib in sorted(totals):
            base = temp / lib
            members = []
            for src in [*files, *assembly]:
                relative = src.relative_to(root)
                if relative.parts[0] != lib:
                    continue
                obj = temp / relative.with_suffix(".o")
                name = ".".join(obj.relative_to(base).parts)
                if name in members:
                    raise ValueError("duplicate archive member " + name)
                if obj.parent != base:
                    obj.rename(base / name)
                members.append(name)
            if lib == "fftools":
                # ffmpeg and ffprobe each define main. Keep the checked
                # program objects separate for independent linking.
                target = options.archive_dir.resolve() / lib
                target.mkdir()
                for member in members:
                    shutil.move(base / member, target / member)
                continue
            archive = options.archive_dir.resolve() / (lib + ".a")
            subprocess.run(["ar", "rcs", archive, *members], cwd=base, check=True)
            listing = subprocess.check_output(["ar", "t", archive], text=True)
            actual = [name for name in listing.splitlines() if not name.startswith("__.SYMDEF")]
            if sorted(actual) != sorted(members):
                raise AssertionError("archive inventory mismatch for " + lib)
    return bool(failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpucc", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("--native-pp", action="store_true")
    parser.add_argument("--arm-asm", action="store_true",
                        help="use the gpucc NEON header for C and assemble separate .S sources with Clang")
    parser.add_argument("--report", type=Path, help="save counts and per-file diagnostics as JSON")
    parser.add_argument("--archive-dir", type=Path, help="create a new directory of libraries and optional program objects on full success")
    parser.add_argument("--preprocess-only", type=Path, metavar="DIR",
                        help="only generate Clang .i inputs for bench_metal.py in a new directory")
    parser.add_argument("-j", "--jobs", type=int, default=12)
    options = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("run on Apple Silicon")
    if options.archive_dir and options.archive_dir.exists():
        parser.error("choose a new archive directory")
    if options.preprocess_only and (options.preprocess_only.exists() or options.report or
                                    options.archive_dir or options.native_pp):
        parser.error("--preprocess-only needs a new directory and no output or preprocessing options")
    with tempfile.TemporaryDirectory() as directory:
        return int(sweep(options, options.source.resolve(), Path(directory)))


if __name__ == "__main__":
    raise SystemExit(main())
