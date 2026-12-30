#!/usr/bin/env python3
"""Time identical preprocessed batches on Metal and on the host CPU."""
import argparse
import os
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="tree of .i files, e.g. Kbuild -save-temps=obj")
parser.add_argument("--compiler", type=Path, default=Path("build/metal/gpucc"))
parser.add_argument("--jobs", type=int, default=24)
parser.add_argument("--samples", type=int, default=11)
parser.add_argument("--mib", type=int, default=128, help="approximate input bytes per batch in MiB")
stage = parser.add_mutually_exclusive_group()
stage.add_argument("--objects", action="store_true", help="include codegen and ELF")
stage.add_argument("--index", action="store_true", help="include structural indexing")
parser.add_argument("--requests", type=int, help="measure process vs daemon wall time over N traversals")
args = parser.parse_args()
files = sorted(p for p in args.directory.rglob("*.i") if p.is_file())
if not files or min(args.jobs, args.samples, args.mib) <= 0:
    parser.error("provide a directory containing .i files and positive counts")


def batches():
    batch = []
    size = 0
    for path in files:
        length = path.stat().st_size + 1
        if batch and (size + length > args.mib * 1024**2 or len(batch) >= 512):
            yield batch
            batch, size = [], 0
        batch.append(path)
        size += length
    if batch:
        yield batch


def measure(backend, paths):
    cmd = [args.compiler.resolve(), "--" + backend, "--bench", str(args.samples), "-j", str(args.jobs)]
    if not args.objects:
        cmd.append("--index-only" if args.index else "--lex-only")
    if backend == "metal":
        cmd.append("--check")
    result = subprocess.check_output(cmd + list(paths), text=True)
    print(result.rstrip(), flush=True)
    return dict(item.split("=", 1) for item in result.split() if "=" in item)


def requests():
    # Include the client process, IPC, input reads, object writes and exit.
    # Start a private compiler for this measurement and never use the user's
    # existing daemon. The untimed first traversal checks every output.
    compiler = args.compiler.resolve()
    if compiler.name == "gpucc-client":
        parser.error("--requests needs the standalone compiler as --compiler")
    client = compiler.with_name("gpucc-client")
    with TemporaryDirectory(dir="/tmp") as tmp:
        env = dict(os.environ, GPUCC_DAEMON_SOCK=str(Path(tmp)/"bench.sock"),
                   GPUCC_DAEMON_BIN=str(compiler))
        groups = [[p.resolve() for p in group] for group in batches()]
        options = ["-j", str(args.jobs)]
        if not args.objects:
            options.append("--index-only" if args.index else "--lex-only")

        def traverse(binary, extra=()):
            start = perf_counter()
            allocated = 0
            for group in groups:
                cmd = [binary, *options, *extra, *group]
                out = subprocess.check_output(cmd, cwd=tmp, env=env, text=True)
                allocated += int(out.split("metal_allocs=")[1].split()[0])
            return (perf_counter()-start)*1000, allocated

        cases = [
            ("Metal standalone", compiler, ["--metal"]),
            ("Metal daemon", client, ["--metal"]),
            ("CPU standalone", compiler, ["--cpu"]),
            ("CPU daemon", client, ["--cpu"]),
        ]
        if args.objects:
            cases.append(("Metal daemon, host codegen", client, ["--metal", "--host-codegen"]))
        times = {name: [] for name, _, _ in cases}
        try:
            traverse(client, ["--metal", "--check"])
            traverse(client, ["--cpu"])
            for trial in range(args.requests):
                for name, binary, flags in (reversed(cases) if trial % 2 else cases):
                    elapsed, allocated = traverse(binary, flags)
                    times[name].append(elapsed)
                    print(f"{name} {elapsed:.3f} ms, {allocated} Metal allocations", flush=True)
        finally:
            subprocess.run([client, "--daemon-stop"], cwd=tmp, env=env, check=True)
        print(f"{len(files)} files in {len(groups)} batches, median over {args.requests} traversals")
        for name, samples in times.items():
            print(f"{name} {median(samples):.3f} ms")


if args.requests is not None:
    if args.requests < 1:
        parser.error("provide a positive number of requests")
    requests()
    raise SystemExit(0)


totals = {"metal": 0.0, "cpu": 0.0}
size = tokens = 0
for group in batches():
    stats = {name: measure(name, group) for name in totals}
    for field in ("tokens", "bytes"):
        if stats["metal"][field] != stats["cpu"][field]:
            raise RuntimeError(f"{field} mismatch")
    for name in totals:
        totals[name] += float(stats[name]["total_ms"])
    size += int(stats["metal"]["bytes"])
    tokens += int(stats["metal"]["tokens"])
print(f"{len(files)} files, {size} input bytes, {tokens} tokens")
for name, elapsed in totals.items():
    print(f"{name} sum of batch medians {elapsed:.3f} ms, {size / elapsed / 1e6:.3f} GB/s")
print(f"CPU time / Metal time {totals['cpu'] / totals['metal']:.2f}x")
