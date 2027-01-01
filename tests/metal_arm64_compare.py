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
    oracle = builds["before"]("--cpu")
    expected = [obj.read_bytes() for obj in objects]
    builds["cpu"] = daemon("cpu", args.after)
    if args.trees:
        # All tree functions exceed the cutoff. This control keeps the
        # Metal front end and runs all body parsing on CPU workers.
        builds["host"] = daemon("host", args.after)
    samples = {name: [] for name in builds}
    coverage = None
    splits = {}
    # Check one untimed request per mode, then alternate the order of
    # the two Metal builds. Keep the CPU runs after the pair so each
    # compiler takes turns running first after a period of GPU idleness.
    # Separate daemons avoid changing backend state between requests.
    for trial in range(args.requests + 1):
        order = list(builds)
        if not trial % 2:
            order[:2] = reversed(order[:2])
            order[2:] = reversed(order[2:])
        for name in order:
            if name in ("cpu", "host"):
                flags = ["--cpu"] if name == "cpu" else ["--metal", "--arm-gpu-limit", "256"]
                stats = builds[name](*flags)
                if int(stats["gpu_parsed"]) or stats["pp"] != "native" or any(
                        stats[k] != oracle[k] for k in ("units", "functions", "definition_tokens", "arm_flow")):
                    raise AssertionError(stats)
                for obj, data in zip(objects, expected):
                    if obj.read_bytes() != data:
                        raise AssertionError((name, trial, obj.name))
                if trial:
                    samples[name].append({k: float(stats[k]) for k in TIMERS})
                continue
            stats = builds[name]("--metal", *([] if trial else ["--check"]))
            now = counters(stats)
            now["arm_flow"] = int(stats["arm_flow"])
            # Versions may divide the same definitions differently. Each
            # version must reproduce its own split in every warm build.
            split = {k: int(stats[k]) for k in ("gpu_parallel_blocks", "gpu_parallel_tokens",
                     "gpu_statement_lists", "gpu_expression_parts", "gpu_scattered_blocks",
                     "gpu_expression_trees", "gpu_typed_operators", "gpu_type_candidates") if k in stats}
            if split["gpu_parallel_tokens"] > now["definition_tokens"] or splits.setdefault(name, split) != split:
                raise AssertionError((name, trial, split))
            if (stats["pp"] != "native" or now["units"] != len(files) or (coverage and coverage != now) or
                    any(now[k] != int(oracle[k]) for k in ("units", "functions", "definition_tokens", "arm_flow"))):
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


def trees(args, work):
    # Changes to parentheses alone can defeat the original chain splitter.
    # A wide constant halfway through the sum changes only later conversions.
    result = {}
    args.sources = [work / f"tree{i}.c" for i in range(min(args.copies, 32))]
    for shape in ("flat", "nested", "balanced", "wide", "double", "cast",
                  "assignment", "initializer", "condition", "argument"):
        terms = [f"(x*{i+1}u+y)" for i in range(512)]
        result_type = arg = "unsigned"
        if shape == "balanced":
            while len(terms) > 1:
                terms = [f"({a}+{b})" for a, b in zip(terms[::2], terms[1::2])]
        if shape == "wide":
            terms[256] = "(x+4294967309ull)"
            result_type = "unsigned long long"
        if shape == "cast":
            terms[256] = "((unsigned long)x+y)"
            result_type = "unsigned long"
        if shape == "double":
            result_type = arg = "double"
        expr = "+".join(terms)
        if shape in ("nested", "double"):
            expr = "x+(" + expr + ")"
        body = {"assignment": f"x^={expr}; return x;",
                "initializer": f"unsigned v={expr}; return v-y;",
                "condition": f"if ({expr}>y) return x; return y;",
                "argument": f"return combine(x,{expr});"}.get(shape, f"return {expr};")
        prefix = "unsigned combine(unsigned,unsigned);\n" if shape == "argument" else ""
        for i, source in enumerate(args.sources):
            source.write_text(prefix + "".join(f"{result_type} f{j}({arg} x,{arg} y){{{body}}}\n"
                                      for j in range(i, args.copies, len(args.sources))))
        with ExitStack() as stack:
            row = compare(args, work, stack)
        stats = row["splits"]["after"]
        ops = expr.count("+")+expr.count("*")
        if stats["gpu_expression_trees"] != args.copies or stats["gpu_typed_operators"] != args.copies*ops:
            raise AssertionError(stats)
        print(shape, "parse + emit ms", {k: v["arm_emit_ms"] for k, v in row["medians"].items()}, flush=True)
        result[shape] = row
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("sources", type=Path, nargs="*")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trees", action="store_true", help="measure arithmetic tree shapes, types and expression contexts")
    mode.add_argument("--skew", action="store_true", help="generate fixed-token batches with increasingly long functions")
    parser.add_argument("--copies", type=int, default=1, help="copies per tree shape across up to 32 C files")
    parser.add_argument("-D", action="append", default=[])
    parser.add_argument("-I", type=Path, action="append", default=[])
    parser.add_argument("-j", dest="jobs", type=int, default=32)
    parser.add_argument("--requests", type=int, default=11, help="warm samples per compiler")
    parser.add_argument("--report", type=Path, help="save coverage and all samples as JSON")
    args = parser.parse_intermixed_args()
    if not 1 <= args.copies <= 224 or (args.copies != 1 and not args.trees):
        parser.error("--copies requires --trees and 1 to 224 copies within the tree scratch limit")
    if min(args.requests, args.jobs) < 1:
        parser.error("requests and jobs must be positive")
    if (args.skew or args.trees) == bool(args.sources):
        parser.error("provide sources or use --skew or --trees")
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp, ExitStack() as stack:
        if args.trees:
            result = trees(args, Path(tmp))
        elif args.skew:
            result = skew(args, Path(tmp))
        else:
            result = compare(args, Path(tmp), stack)
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    if args.skew or args.trees:
        return
    print(result["coverage"], result["splits"])
    for name, times in result["medians"].items():
        print(name, times)


if __name__ == "__main__":
    main()
