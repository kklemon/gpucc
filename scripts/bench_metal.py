#!/usr/bin/env python3
"""Time identical preprocessed batches on Metal and on the host CPU."""
import argparse
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="tree of .i files, e.g. Kbuild -save-temps=obj")
parser.add_argument("--compiler", type=Path, default=Path("build/metal/gpucc"))
parser.add_argument("--jobs", type=int, default=24)
parser.add_argument("--samples", type=int, default=11)
parser.add_argument("--mib", type=int, default=128, help="approximate input bytes per batch in MiB")
parser.add_argument("--objects", action="store_true", help="include codegen and ELF (no disk writes)")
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
        cmd.append("--lex-only")
    if backend == "metal":
        cmd.append("--check")
    result = subprocess.check_output(cmd + list(paths), text=True)
    print(result.rstrip(), flush=True)
    return dict(item.split("=", 1) for item in result.split() if "=" in item)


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
