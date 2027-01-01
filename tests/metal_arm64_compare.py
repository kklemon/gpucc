"""Compare two Apple Silicon compilers on the same full-GPU C build."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import tempfile

from metal_arm64_workloads import counters

TIMERS = ("wall_ms", "arm_emit_ms", "arm_collect_ms", "arm_stage_ms", "macho_ms")


def compare(args, work, stack):
    files = sorted(path.resolve() for path in args.sources)
    objects = [work / (path.stem + ".o") for path in files]
    if len(set(objects)) != len(files):
        raise ValueError("each input must have a distinct object name")
    base = ["--target=arm64-darwin", "--native-pp", "-j", str(args.jobs),
            *("-I" + str(p.resolve()) for p in args.I), *("-D" + d for d in args.D), *files]

    def daemon(name, cc):
        client = cc.resolve().with_name("gpucc-client")
        env = dict(os.environ, GPUCC_DAEMON_SOCK=str(work / (name + ".sock")),
                   GPUCC_DAEMON_BIN=str(cc.resolve()))
        stack.callback(subprocess.run, [client, "--daemon-stop"], cwd=work, env=env,
                       timeout=30, stdout=subprocess.DEVNULL, check=True)

        def run(*flags):
            for path in objects:
                path.unlink(missing_ok=True)
            out = subprocess.check_output([client, *flags, *base], env=env, cwd=work,
                                          text=True, timeout=180)
            return dict(x.split("=", 1) for x in out.split() if "=" in x)
        return run

    builds = {"before": daemon("before", args.before), "after": daemon("after", args.after)}
    builds["before"]("--cpu")
    expected = [obj.read_bytes() for obj in objects]
    samples = {name: [] for name in builds}
    coverage = None
    splits = {}
    # Check one untimed request per compiler, then reverse the order
    # each round. File comparisons are outside the compiler timers.
    for trial in range(args.requests + 1):
        for name in (builds if trial % 2 else reversed(builds)):
            stats = builds[name]("--metal", *([] if trial else ["--check"]))
            now = counters(stats)
            now["arm_flow"] = int(stats["arm_flow"])
            # Versions may divide the same definitions differently. Each
            # version must reproduce its own split in every warm build.
            split = {k: int(stats[k]) for k in ("gpu_parallel_blocks", "gpu_parallel_tokens",
                     "gpu_statement_lists", "gpu_expression_parts", "gpu_scattered_blocks") if k in stats}
            if split["gpu_parallel_tokens"] > now["definition_tokens"] or splits.setdefault(name, split) != split:
                raise AssertionError((name, trial, split))
            if stats["pp"] != "native" or now["units"] != len(files) or (coverage and coverage != now):
                raise AssertionError((name, trial, coverage, now))
            coverage = now
            for obj, data in zip(objects, expected):
                if obj.read_bytes() != data:
                    raise AssertionError((name, trial, obj.name))
            if trial:
                samples[name].append({k: float(stats[k]) for k in TIMERS})
    medians = {name: {k: median(row[k] for row in rows) for k in TIMERS}
               for name, rows in samples.items()}
    return dict(coverage=coverage, splits=splits, medians=medians, samples=samples)


def skew(args, work):
    # Hold 32,768 functions, 65,536 dependent assignments, the file
    # count and the spelling of every token constant. Only the number
    # of statements per function changes.
    result = {}
    args.sources = [work / f"part{u}.c" for u in range(32)]
    for longest in (2, 32, 128, 512, 2048):
        for u, path in enumerate(args.sources):
            rows = []
            for i in range(1024*u, 1024*(u+1)):
                count = longest if i == 0 else (1 if i < longest-1 else 2)
                body = "x=x*5u+y;"*count
                rows.append(f"unsigned f{i}(unsigned x,unsigned y){{{body}return x;}}")
            path.write_text("\n".join(rows)+"\n")
        with ExitStack() as stack:
            row = compare(args, work, stack)
        coverage = row["coverage"]
        if coverage["functions"] != 32768 or coverage["definition_tokens"] != 983040:
            raise AssertionError(coverage)
        print(longest, "assignments", row["splits"]["after"],
              "parse + emit ms", *(m["arm_emit_ms"] for m in row["medians"].values()), flush=True)
        result[longest] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("sources", type=Path, nargs="*")
    parser.add_argument("--skew", action="store_true", help="generate fixed-token batches with increasingly long functions")
    parser.add_argument("-D", action="append", default=[])
    parser.add_argument("-I", type=Path, action="append", default=[])
    parser.add_argument("-j", dest="jobs", type=int, default=32)
    parser.add_argument("--requests", type=int, default=11, help="warm samples per compiler")
    parser.add_argument("--report", type=Path, help="save coverage and all samples as JSON")
    args = parser.parse_intermixed_args()
    if min(args.requests, args.jobs) < 1:
        parser.error("requests and jobs must be positive")
    if args.skew == bool(args.sources):
        parser.error("provide sources or use --skew")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, ExitStack() as stack:
        result = skew(args, Path(tmp)) if args.skew else compare(args, Path(tmp), stack)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    if args.skew:
        return
    print(result["coverage"], result["splits"])
    for name, times in result["medians"].items():
        print(name, times)


if __name__ == "__main__":
    main()
