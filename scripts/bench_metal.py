#!/usr/bin/env python3
"""Time identical source or preprocessed batches on Metal and the host CPU."""
import argparse
import os
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path, help="tree of .i files, --sources path or --kernel-manifest directory")
parser.add_argument("--compiler", type=Path, default=Path("build/metal/gpucc"))
parser.add_argument("--jobs", type=int, default=24)
parser.add_argument("--samples", type=int, default=11)
parser.add_argument("--mib", type=int, default=128, help="approximate input bytes per batch in MiB")
parser.add_argument("--pipeline", action="store_true",
                    help="submit all files together and split inside the compiler using --mib")
stage = parser.add_mutually_exclusive_group()
stage.add_argument("--objects", action="store_true", help="include code generation and object assembly")
parser.add_argument("--arm-gpu-limit", type=int,
                    help="parse ARM64 definitions over this token count on the CPU")
parser.add_argument("--target", choices=["arm64-darwin", "x86_64-linux"], help="object target")
stage.add_argument("--index", action="store_true", help="include structural indexing")
parser.add_argument("--kernel", action="store_true", help="use kernel code model, no SSE and unsigned char")
parser.add_argument("--kernel-manifest", action="store_true",
                    help="build kernel.tsv in the input directory with native preprocessing")
parser.add_argument("--kernel-root", type=Path, help="separate configured source tree for kernel.tsv")
parser.add_argument("--kernel-batch", type=int, help="maximum translation units per native kernel batch")
parser.add_argument("--kernel-state-mib", type=int, help="daemon kernel declaration and helper state budget in MiB, default 0")
parser.add_argument("--kernel-plan-mib", type=int, help="daemon preprocessing plan budget in MiB, default 0")
parser.add_argument("--kernel-token-mib", type=int, help="daemon token cache budget in MiB, 0 disables replay")
parser.add_argument("--sources", action="store_true", help="compile .c files, including preprocessing")
parser.add_argument("--native-pp", action="store_true", help="use gpucc preprocessing for --sources")
parser.add_argument("--recursive", action="store_true", help="include source subdirectories")
parser.add_argument("--exclude", action="append", default=[], help="skip a source or directory name, e.g. luac.c")
parser.add_argument("-I", dest="includes", type=Path, action="append", default=[])
parser.add_argument("-D", dest="defines", action="append", default=[])
mode = parser.add_mutually_exclusive_group()
mode.add_argument("--requests", type=int, help="measure process vs daemon wall time over N traversals")
mode.add_argument("--emit", type=Path, help="write checked Metal objects to a new directory without timing")
parser.add_argument("--steady", action="store_true", help="time consecutive daemon rebuilds for each backend")
parser.add_argument("--request-gap-ms", type=int, default=0,
                    help="pause before each timed traversal, outside the timer (requires --requests)")
parser.add_argument("--archive", action="store_true",
                    help="emit one indexed objects.a per --kernel-manifest or --pipeline request")
args = parser.parse_args()
if args.kernel_manifest:
    if args.pipeline or args.recursive or args.exclude or args.includes or args.defines:
        parser.error("use the manifest's file list and flags, and --kernel-batch for batching")
    args.sources = args.native_pp = True
elif args.kernel_root or any(n is not None for n in (args.kernel_batch, args.kernel_token_mib,
                                                       args.kernel_plan_mib, args.kernel_state_mib)):
    parser.error("--kernel-root, --kernel-batch, --kernel-token-mib, --kernel-plan-mib and --kernel-state-mib require --kernel-manifest")
if args.sources:
    if not (args.requests or args.emit) or args.index:
        parser.error("--sources needs --requests or --emit for a complete object build")
    args.objects = True
elif args.native_pp or args.includes or args.defines or args.exclude or args.recursive:
    parser.error("--native-pp, -I, -D, --recursive and --exclude require --sources")
if args.kernel and not args.objects:
    parser.error("--kernel needs --objects")
if args.steady and not args.requests:
    parser.error("--steady needs --requests")
if args.request_gap_ms < 0 or (args.request_gap_ms and not args.requests):
    parser.error("--request-gap-ms needs --requests and a nonnegative delay")
if args.pipeline and (not args.objects or not (args.requests or args.emit) or args.mib >= 1024):
    parser.error("--pipeline needs --objects, --requests or --emit, and --mib below 1024")
flags = ["-mcmodel=kernel", "-mno-sse", "-funsigned-char"] if args.kernel else []
if args.arm_gpu_limit is not None:
    if args.target != "arm64-darwin" or not args.objects or not 48 <= args.arm_gpu_limit <= 131072:
        parser.error("--arm-gpu-limit needs --target=arm64-darwin --objects and a limit from 48 to 131072")
    flags += ["--arm-gpu-limit", str(args.arm_gpu_limit)]
if args.target:
    if args.target == "arm64-darwin" and args.kernel:
        parser.error("arm64-darwin requires user-space inputs")
    flags.append("--target=" + args.target)
if args.archive:
    if not (args.kernel_manifest or args.pipeline):
        parser.error("--archive needs --kernel-manifest or --pipeline for one complete request")
    flags += ["--emit-archive", "objects.a"]
if args.pipeline:
    flags += ["--pipeline-mib", str(args.mib)]
if args.native_pp:
    flags.append("--native-pp")
if args.kernel_manifest:
    manifest = (args.directory / "kernel.tsv").resolve()
    flags += ["--kernel-manifest", str(manifest)]
    if args.kernel_root:
        flags += ["--kernel-root", str(args.kernel_root.resolve())]
    if args.kernel_batch is not None:
        flags += ["--kernel-batch", str(args.kernel_batch)]
    if args.kernel_state_mib is not None:
        flags += ["--kernel-state-mib", str(args.kernel_state_mib)]
    if args.kernel_plan_mib is not None:
        flags += ["--kernel-plan-mib", str(args.kernel_plan_mib)]
    if args.kernel_token_mib is not None:
        flags += ["--kernel-token-mib", str(args.kernel_token_mib)]
    files = [Path(row.split("\t", 1)[0]) for row in manifest.read_text().splitlines()[1:]]
elif args.sources:
    flags += ["-I" + str(p.resolve()) for p in args.includes] + ["-D" + d for d in args.defines]
    if args.directory.is_file():
        files = [args.directory] if args.directory.suffix == ".c" else []
    else:
        paths = args.directory.glob("**/*.c" if args.recursive else "*.c")
        files = sorted(p for p in paths if p.is_file() and
                       not set(args.exclude).intersection(p.relative_to(args.directory).parts))
    if len({p.stem for p in files}) != len(files):
        parser.error("source files need unique basenames")
else:
    files = sorted(p for p in args.directory.rglob("*.i") if p.is_file())
if not files or min(args.jobs, args.samples, args.mib) <= 0:
    parser.error("provide matching inputs and positive counts")
if args.pipeline and len({p.stem for p in files}) != len(files):
    parser.error("--pipeline needs unique input basenames")
if args.kernel and not args.sources:
    print("Kernel object build from preprocessed .i files. Excludes preprocessing, linking and boot.",
          flush=True)


def batches():
    if args.kernel_manifest:
        yield []  # The driver reads the file list from the manifest in flags.
        return
    if args.pipeline:
        yield files
        return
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
    cmd = [args.compiler.resolve(), "--" + backend, "--bench", str(args.samples), "-j", str(args.jobs), *flags]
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
        options = ["-j", str(args.jobs), *flags]
        if not args.objects:
            options.append("--index-only" if args.index else "--lex-only")

        def traverse(binary, extra=(), gap_ms=0):
            if args.archive:
                (Path(tmp) / "objects.a").unlink(missing_ok=True)
            elif args.sources:
                # Like bench.py, create fresh objects every trial. Cleanup
                # takes place outside the timer in this private directory.
                for obj in Path(tmp).glob("*.o"):
                    obj.unlink()
            if gap_ms:
                sleep(gap_ms / 1000)
            start = perf_counter()
            allocated = 0
            setup = wall = pp = gpu_pp = gpu = wait = 0.0
            hits = headers = submissions = fused = 0
            parsed = functions = candidates = gpu_tokens = definition_tokens = 0
            declarations = gpu_declarations = declaration_tokens = 0
            parallel_blocks = parallel_tokens = 0
            stages = {}
            for group in groups:
                cmd = [binary, *options, *extra, *group]
                result = subprocess.run(cmd, cwd=tmp, env=env, capture_output=True, text=True)
                if result.returncode:
                    raise RuntimeError(result.stderr or result.stdout or f"compiler exited {result.returncode}")
                stats = dict(x.split("=", 1) for x in result.stdout.split() if "=" in x)
                parsed += int(stats.get("gpu_parsed", 0))
                functions += int(stats.get("functions", 0))
                declarations += int(stats.get("arm_declarations", 0))
                gpu_declarations += int(stats.get("gpu_declarations", 0))
                declaration_tokens += int(stats.get("gpu_declaration_tokens", 0))
                gpu_tokens += int(stats.get("gpu_parse_tokens", 0))
                parallel_blocks += int(stats.get("gpu_parallel_blocks", 0))
                parallel_tokens += int(stats.get("gpu_parallel_tokens", 0))
                definition_tokens += int(stats.get("definition_tokens", 0))
                candidates += int(stats.get("pp_candidates", 0))
                allocated += int(stats["metal_allocs"])
                submissions += int(stats.get("metal_submits", 0))
                wait += float(stats.get("metal_wait_ms", 0))
                gpu += float(stats.get("gpu_ms", 0))
                fused += int(stats.get("pp_fused", 0))
                setup += float(stats["setup_ms"])
                wall += float(stats["wall_ms"])
                for field in ("record_ms", "stage_ms", "lower_ms", "lower_wall_ms", "elf_prep_ms",
                              "elf_ms", "write_ms", "pipeline_ms", "arm_collect_ms", "arm_stage_ms",
                              "arm_emit_ms", "macho_ms"):
                    if field in stats:
                        stages[field] = stages.get(field, 0.0) + float(stats[field])
                if args.sources:
                    pp += float(stats.get("pp_ms", 0))
                    gpu_pp += float(stats.get("pp_gpu_ms", 0))
                    hits += int(stats.get("pp_hits", 0))
                    headers += int(stats.get("pp_headers", 0))
            elapsed = (perf_counter()-start)*1000
            details = f", setup={setup:.3f} wall={wall:.3f} pp={pp:.3f}" if args.sources else ""
            if args.pipeline or args.kernel_manifest:
                details += f" batches={stats['batches']}"
            if args.native_pp:
                details += f" pp_gpu={gpu_pp:.3f} header_hits={hits}/{headers}"
            if args.target == "arm64-darwin" and args.objects:
                details += f" gpu_parsed={parsed}/{functions} gpu_parse_tokens={gpu_tokens}/{definition_tokens}"
                details += f" gpu_declarations={gpu_declarations}/{declarations} gpu_declaration_tokens={declaration_tokens}"
                details += f" gpu_parallel_blocks={parallel_blocks} gpu_parallel_tokens={parallel_tokens}"
                if args.native_pp:
                    details += f" pp_candidates={candidates}"
            if args.kernel_manifest and "pp_expansions" in stats:
                details += (f" reused={stats['pp_reused']}/{stats['pp_expansions']}"
                            f" reused_bytes={stats['pp_reused_bytes']}")
                if "pp_retained" in stats:
                    details += f" retained={stats['pp_retained']}"
            if args.kernel_manifest and "pp_plan_hits" in stats:
                details += f" plan_hits={stats['pp_plan_hits']} plan_bytes={stats['pp_plan_bytes']}"
            if args.kernel_manifest and "state_hits" in stats:
                details += f" state_hits={stats['state_hits']} state_bytes={stats['state_bytes']}"
            if args.kernel_manifest and "decl_hits" in stats:
                details += (f" decl_hits={stats['decl_hits']} decl_tokens={stats['decl_tokens']}"
                            f" decl_cache_bytes={stats['decl_cache_bytes']}")
            if args.kernel_manifest and "lex_hits" in stats:
                details += (f" lex_hits={stats['lex_hits']} lex_tokens={stats['lex_tokens']}"
                            f" lex_cache_bytes={stats['lex_cache_bytes']}")
            if submissions:
                details += f" metal_submits={submissions} pp_fused={fused} gpu_ms={gpu:.3f} metal_wait_ms={wait:.3f}"
            if args.objects:
                details += "".join(f" {field}={ms:.3f}" for field, ms in stages.items())
            return elapsed, allocated, details

        cases = [
            ("Metal standalone", compiler, ["--metal"]),
            ("Metal daemon", client, ["--metal"]),
            ("CPU standalone", compiler, ["--cpu"]),
            ("CPU daemon", client, ["--cpu"]),
        ]
        if args.objects:
            cases.append(("Metal daemon, host codegen", client, ["--metal", "--host-codegen"]))
        if args.steady:
            cases = [case for case in cases if case[1] == client]
        times = {name: [] for name, _, _ in cases}
        try:
            traverse(client, ["--metal", "--check"])
            traverse(client, ["--cpu"])
            if args.steady:
                order = [case for case in cases for _ in range(args.requests)]
            else:
                order = [case for trial in range(args.requests)
                         for case in (reversed(cases) if trial % 2 else cases)]
            for name, binary, extra in order:
                if args.steady and not times[name]:
                    traverse(binary, extra)
                elapsed, allocated, details = traverse(binary, extra, args.request_gap_ms)
                times[name].append(elapsed)
                print(f"{name} {elapsed:.3f} ms, {allocated} Metal allocations{details}", flush=True)
        finally:
            subprocess.run([client, "--daemon-stop"], cwd=tmp, env=env, check=True)
        grouping = f"one request with {args.mib} MiB batches" if args.pipeline else f"{len(groups)} batches"
        if args.kernel_manifest:
            grouping = "one native kernel request"
        gap = f", {args.request_gap_ms} ms pause excluded" if args.request_gap_ms else ""
        print(f"{len(files)} files in {grouping}, median over {args.requests} traversals{gap}")
        for name, samples in times.items():
            print(f"{name} {median(samples):.3f} ms")


if args.emit:
    if not args.objects or (not args.kernel_manifest and len({p.stem for p in files}) != len(files)):
        parser.error("--emit needs --objects and unique input basenames")
    args.emit.mkdir(parents=True)
    for group in batches():
        subprocess.run([args.compiler.resolve(), "--metal", "--check", "-j", str(args.jobs),
                        *flags, *(p.resolve() for p in group)], cwd=args.emit, check=True)
    raise SystemExit(0)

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
