"""Run selected Apple Silicon application tests and report full Metal parser coverage.

Use trusted local release trees. See docs/metal.md for build prerequisites.
Each test publishes one record per primary C batch. Exclude secondary runs
of the same files, hybrid builds, harnesses, and external assembly.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

FIELDS = ("units", "functions", "gpu_parsed", "definition_tokens", "gpu_parse_tokens",
          "arm_declarations", "gpu_declarations", "gpu_macho_objects", "gpu_macho_bytes")
PREFIX = "gpucc-coverage "
TESTS = Path(__file__).resolve().parent


def counters(stats):
    data = {key: int(stats[key]) for key in FIELDS}
    for total, gpu in (("functions", "gpu_parsed"), ("definition_tokens", "gpu_parse_tokens"),
                       ("arm_declarations", "gpu_declarations")):
        if not data[total] or data[total] != data[gpu]:
            raise AssertionError(f"incomplete {gpu} coverage {data}")
    if data["units"] <= 0 or data["gpu_macho_objects"] != data["units"] or data["gpu_macho_bytes"] <= 0:
        raise AssertionError(f"incomplete GPU Mach-O coverage {data}")
    return data


def record_coverage(stats):
    print(PREFIX + json.dumps(dict(pp=stats["pp"], **counters(stats))), flush=True)


def run(script, *args):
    proc = subprocess.run([sys.executable, script, *args], stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, timeout=1800)
    if proc.returncode:
        raise RuntimeError(f"{script.name} failed ({proc.returncode})\n{proc.stdout[-5000:]}")
    return proc.stdout


def ffmpeg(cc, root, flags):
    with tempfile.TemporaryDirectory() as tmp:
        report, archives = Path(tmp) / "counts.json", Path(tmp) / "archives"
        run(TESTS.parent / "scripts/check_metal_ffmpeg.py", cc, root, "--arm-asm",
            "--report", report, "--archive-dir", archives, *flags)
        build = json.loads(report.read_text())
        stats = build["metrics"]
        if build["failures"] or stats["units"] != build["configured"]:
            raise AssertionError("incomplete FFmpeg build")
        for script in ("ffmpeg_roundtrip", "ffmpeg_arm", "fftools"):
            mode = [] if script == "fftools" else flags
            run(TESTS / f"metal_arm64_{script}.py", cc, root, archives, *mode)
        return dict(**counters(stats), external_assembly_files=stats["external_assembly_files"])


def workload(cc, name, root, pp):
    flags = ["--native-pp"] if pp == "native" else []
    if name == "ffmpeg":
        return ffmpeg(cc, root, flags)
    if name == "zstd":
        flags.append("--neon")
    output = run(TESTS / f"metal_arm64_{name}.py", cc, root, *flags)
    batches = [json.loads(line[len(PREFIX):]) for line in output.splitlines() if line.startswith(PREFIX)]
    if len(batches) != (2 if name == "png" else 1):
        raise AssertionError(f"unexpected coverage batch count for {name}: {len(batches)}")
    total = Counter()
    for batch in batches:
        if batch["pp"] != pp:
            raise AssertionError(f"wrong preprocessor for {name}")
        total.update(counters(batch))
    return dict(**total, external_assembly_files=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpucc", type=Path)
    parser.add_argument("--pp", choices=("both", "native", "clang"), default="both")
    parser.add_argument("--report", type=Path, help="write JSON after all checks pass")
    projects = {"zlib": "1.3.1", "lua": "5.4.7", "sqlite": "3.47.2", "zstd": "1.5.6 (NEON)",
                "mbedtls": "2.28.9", "png": "1.6.57", "jpeg": "libjpeg-turbo 3.1.1",
                "ffmpeg": "7.1 (configured and built with AArch64 assembly and tools)"}
    for name, version in projects.items():
        parser.add_argument("--"+name, type=Path, metavar="DIR", help=version)
    args = parser.parse_args()
    inputs = {key: getattr(args, key) for key in projects if getattr(args, key)}
    if not inputs:
        parser.error("select at least one application source tree")
    if sys.platform != "darwin" or platform.machine() != "arm64" or not __debug__:
        parser.error("run on Apple Silicon with Python assertions enabled")
    if not args.gpucc.is_file() or not all(p.is_dir() for p in inputs.values()):
        parser.error("check the compiler and source tree paths")
    results = {}
    print("PP       Project   C units   GPU functions   GPU tokens   GPU declarations    Mach-O bytes   External asm")
    for pp in (("native", "clang") if args.pp == "both" else [args.pp]):
        results[pp] = {}
        for name, root in inputs.items():
            stats = workload(args.gpucc.resolve(), name, root.resolve(), pp)
            results[pp][name] = stats
            print(f"{pp:<8} {name:<9} {stats['units']:>7} {stats['gpu_parsed']:>15} "
                  f"{stats['gpu_parse_tokens']:>12} {stats['gpu_declarations']:>18} "
                  f"{stats['gpu_macho_bytes']:>15} {stats['external_assembly_files']:>14}", flush=True)
    if args.report:
        args.report.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
