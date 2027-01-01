#!/usr/bin/env python3
"""Compare native ARM64 builds with separate warm daemons and matched objects.

FFmpeg mode calls make -nB in a trusted, configured release tree. Use --link
to include separate assembly sources and link the CLI executables. All paths
use the same C flags, input batches and output names.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import tempfile
import time

from check_metal_ffmpeg import inventory

TOTALS = ("units", "functions", "definition_tokens", "arm_declarations", "tokens", "bytes")
COVERAGE = ("gpu_parsed", "gpu_parse_tokens", "gpu_declarations", "gpu_macho_objects", "arm_cpu_units")
TIMERS = ("wall_ms", "setup_ms", "front_ms", "arm_collect_ms", "arm_stage_ms", "arm_emit_ms",
          "macho_ms", "write_ms", "metal_wait_ms", "gpu_ms", "arm_tail_ms")


def inputs(args, assembly):
    if args.sqlite:
        root = args.sqlite.resolve()
        return [(["-I"+str(root)], [root/"shell.c", root/"sqlite3.c"])]
    # These flags are the same as in check_metal_ffmpeg.py --arm-asm.
    # A command can mix directories if all flags and basenames permit it.
    by_flags = defaultdict(list)
    for src, flags in inventory(args.ffmpeg.resolve(), assembly).items():
        by_flags[flags].append(src)
    batches = []
    for flags, sources in sorted(by_flags.items(), key=lambda pair: -len(pair[1])):
        groups = []
        for src in sources:
            key = src.stem.casefold()
            for group in groups:
                if len(group) < args.batch and key not in group:
                    break
            else:
                group = {}
                groups.append(group)
            group[key] = src
        inc = Path(__file__).resolve().parents[1]/"src/metal/include"
        for group in groups:
            batches.append((["-std=gnu17", "-I"+str(inc), *flags], list(group.values())))
    return batches


def link_commands(args, objects):
    """Use the same static libraries and driver for every compiler mode."""
    clang = ["clang", "-target", "arm64-apple-macos11", "-Wl,-dead_strip"]
    if args.sqlite:
        return {}, {"sqlite3": [*clang, *objects.values(), "-o", "sqlite3"]}
    # FFmpeg 7.1 with --disable-network --disable-autodetect and the two CLIs.
    tools = {src.stem: obj for src, obj in objects.items() if src.parent.name == "fftools"}
    members = defaultdict(list)
    root = args.ffmpeg.resolve()
    for src, obj in objects.items():
        lib = src.relative_to(root).parts[0]
        if lib != "fftools":
            members[lib].append(obj)
    libraries = ["lib"+lib+".a" for lib in "avdevice avfilter avformat avcodec swresample swscale avutil".split()]
    if {lib+".a" for lib in members} != set(libraries):
        raise ValueError("expected seven FFmpeg libraries")
    archives = {lib: ["ar", "rcs", lib, *members[lib[:-2]]] for lib in libraries}
    common = {"cmdutils", "opt_common"}
    if not common.union({"ffmpeg", "ffprobe"}) <= tools.keys():
        raise ValueError("expected the FFmpeg 7.1 CLI configuration from docs/metal.md")
    flags = ["-lm", "-pthread", "-framework", "CoreFoundation", "-framework", "CoreVideo",
             "-framework", "CoreMedia"]
    links = {}
    for name, modules in (("ffprobe", common | {"ffprobe"}), ("ffmpeg", tools.keys()-{"ffprobe"})):
        selected = [obj for key, obj in tools.items() if key in modules]
        links[name] = [*clang, *selected, *libraries, *flags, "-o", name]
    return archives, links


def benchmark(args, work, stack):
    assembly = {}
    batches = inputs(args, assembly)
    objects = {}
    dirs = []
    assemble = defaultdict(list)
    if args.link:
        for src, flags in assembly.items():
            assemble[flags].append(src)
    all_batches = batches + list(assemble.items())
    for i, (_, sources) in enumerate(all_batches):
        directory = work / str(i)
        directory.mkdir()
        dirs.append(directory)
        if len({src.stem.casefold() for src in sources}) != len(sources):
            raise ValueError("duplicate object path in batch")
        for src in sources:
            objects[src] = directory / (src.stem+".o")
    archives, links = link_commands(args, objects) if args.link else ({}, {})
    if archives:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(archives)))
        ar_env = dict(os.environ, ZERO_AR_DATE="1")

        def archive(cmd):
            subprocess.check_output(cmd, cwd=work, env=ar_env, timeout=180)

    outputs = [*objects.values(), *(work/name for name in archives), *(work/name for name in links)]
    expected = []
    binary = args.compiler.resolve()
    client = binary.with_name("gpucc-client")
    modes = {"cpu": ["--cpu"], "auto": ["--metal", "--arm-auto"], "metal": ["--metal"]}
    if args.host:
        modes["host"] = ["--metal", "--host-codegen"]
    if args.extra_cpu:
        modes["cpu_extra"] = ["--cpu"]
    if args.host_writer:
        modes["metal_host_writer"] = ["--metal", "--host-macho"]
    configs = {}
    for name in modes:
        env = dict(os.environ, GPUCC_DAEMON_SOCK=str(work/(name+".sock")),
                   GPUCC_DAEMON_BIN=str(binary))
        configs[name] = env
        stack.callback(subprocess.run, [client, "--daemon-stop"], cwd=work, env=env,
                       stdout=subprocess.DEVNULL, check=True, timeout=60)
    reference = []
    coverage = {}
    samples = {name: [] for name in modes}
    adaptive = []

    def run(name, warm=False):
        summed = dict.fromkeys((*TIMERS, "client_ms", "max_arm_workers"), 0.0)
        counts = dict.fromkeys((*TOTALS, *COVERAGE), 0)
        decisions, costs = [], []
        metrics = dict.fromkeys(("gpu_grammar_tokens", "gpu_decl_spans", "gpu_stmt_spans", "gpu_expr_spans",
                                 "gpu_name_candidates", "gpu_name_hits", "gpu_index_hits", "arm_ir_ops",
                                 "arm_ir_literals", "arm_scratch_bytes"), 0)
        for path in outputs:
            path.unlink(missing_ok=True)
        jobs = args.extra_cpu if name == "cpu_extra" else args.jobs
        commands = [[client, "--target=arm64-darwin", "--native-pp", "-j", str(jobs),
                     *modes[name], *(["--check"] if warm else []), *flags, *sources]
                    for flags, sources in all_batches]
        # Keep one uninterrupted clock from the first client launch to
        # the last link. Defer all checks until the programs are ready.
        start = time.perf_counter_ns()
        lines = []
        for i, cmd in enumerate(commands):
            lines.append(subprocess.check_output(cmd, text=True, env=configs[name], cwd=dirs[i], timeout=300))
            if i+1 == len(batches):
                compiled = time.perf_counter_ns()
        assembled = time.perf_counter_ns()
        if archives:
            list(pool.map(archive, archives.values()))
        packed = time.perf_counter_ns()
        for cmd in links.values():
            subprocess.check_output(cmd, cwd=work, timeout=180)
        end = time.perf_counter_ns()
        summed.update(client_ms=(compiled-start)/1e6, assembly_ms=(assembled-compiled)/1e6,
                      archive_ms=(packed-assembled)/1e6, link_ms=(end-packed)/1e6, build_ms=(end-start)/1e6)
        for i, line in enumerate(lines):
            _, sources = all_batches[i]
            stats = dict(x.split("=", 1) for x in line.split() if "=" in x)
            if i >= len(batches):
                if int(stats["asm_inputs"]) != len(sources) or int(stats["functions"]):
                    raise AssertionError((name, i, line))
                continue
            if stats["pp"] != "native" or int(stats["units"]) != len(sources) or (
                    warm and "verified" not in line.split()):
                raise AssertionError((name, i, line))
            for k in TIMERS:
                summed[k] += float(stats[k])
            summed["max_arm_workers"] = max(summed["max_arm_workers"], int(stats["arm_workers"]))
            for k in metrics:
                value = int(stats.get(k, 0))
                metrics[k] = max(value, metrics[k]) if k == "arm_scratch_bytes" else metrics[k]+value
            if name == "auto":
                decisions.append([stats.get("arm_policy", "mixed"), int(stats.get("arm_samples", 0))])
                costs.append(float(stats.get("arm_schedule_ms", 0)))
            for k in counts:
                counts[k] += int(stats[k])
            totals = {k: int(stats[k]) for k in TOTALS}
            if warm and name == "cpu":
                reference.append(totals)
            if totals != reference[i]:
                raise AssertionError((name, i, totals, reference[i]))
        if warm and name == "cpu":
            expected.extend(path.read_bytes() for path in outputs)
        for path, data in zip(outputs, expected):
            if not data or path.read_bytes() != data:
                raise AssertionError((name, path))
        if warm:
            for program in links:
                subprocess.check_output([work/program, "-version"], cwd=work, timeout=30)
        if name in ("metal", "metal_host_writer"):
            if (counts["gpu_parsed"] != counts["functions"] or
                    counts["gpu_parse_tokens"] != counts["definition_tokens"] or
                    counts["gpu_declarations"] != counts["arm_declarations"] or
                    (name == "metal" and counts["gpu_macho_objects"] != counts["units"])):
                raise AssertionError((name, counts))
        elif name == "auto":
            if counts["gpu_macho_objects"] or counts["gpu_parsed"] > counts["functions"]:
                raise AssertionError((name, counts))
        elif counts["gpu_parsed"] or counts["gpu_macho_objects"]:
            raise AssertionError((name, counts))
        if counts != coverage.setdefault(name, counts) and name != "auto":
            raise AssertionError((name, "coverage changed", counts))
        if not warm:
            if name == "auto":
                adaptive.append(dict(coverage=counts, batches=decisions, schedule_ms=costs))
            samples[name].append({**summed, **metrics})

    for mode in modes:
        run(mode, warm=True)
        print(mode, coverage[mode], flush=True)
    # Rotate and reverse the order to vary the predecessor of each mode.
    keys = list(modes)
    for trial in range(args.requests):
        offset = (trial//2) % len(keys)
        order = keys[offset:] + keys[:offset]
        for name in (reversed(order) if trial % 2 else order):
            run(name)
    medians = {name: {k: median(row[k] for row in rows) for k in rows[0]}
               for name, rows in samples.items()}
    for name, row in medians.items():
        print(name, {k: round(v, 3) for k, v in row.items()}, flush=True)
    return dict(application="sqlite" if args.sqlite else "ffmpeg", jobs=args.jobs,
                extra_cpu=args.extra_cpu, modes=modes,
                requests=args.requests, batch_sizes=[len(files) for _, files in batches],
                programs=list(links), assembly_files=len(objects)-sum(len(b[1]) for b in batches),
                coverage=coverage, adaptive=adaptive, medians=medians, samples=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("compiler", type=Path)
    project = parser.add_mutually_exclusive_group(required=True)
    project.add_argument("--sqlite", type=Path, help="SQLite amalgamation directory")
    project.add_argument("--ffmpeg", type=Path, help="trusted FFmpeg source configured for Apple Silicon")
    parser.add_argument("--batch", type=int, default=1024, help="max FFmpeg files per request")
    parser.add_argument("--requests", type=int, default=12, help="timed traversals per mode")
    parser.add_argument("-j", "--jobs", type=int, default=32)
    parser.add_argument("--extra-cpu", type=int, help="also time a second CPU worker count")
    parser.add_argument("--link", action="store_true", help="build and byte-compare the CLI executables")
    parser.add_argument("--host", action="store_true", help="also measure Metal lexing with CPU codegen")
    parser.add_argument("--host-writer", action="store_true", help="also measure full Metal parsing with CPU serialization")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("run on Apple Silicon")
    if min(args.batch, args.requests, args.jobs) < 1 or (args.extra_cpu is not None and args.extra_cpu < 1):
        parser.error("counts must be positive")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, ExitStack() as stack:
        report = benchmark(args, Path(tmp), stack)
    args.report.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
