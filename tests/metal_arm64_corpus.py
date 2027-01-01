"""Check c-testsuite single-exec on Apple Silicon using independent Clang references.

Supply a trusted local checkout. Only the pinned inputs are copied into
temporary directories. No test-suite runner or build scripts are invoked.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

REVISION = "5c7275656d751de0e68b2d340a95b5681858ed07"
DIGEST = "386839aab5ea434b9811809da3524ae917f994524d72e09f0bc6784fcdaba381"
TARGET = "arm64-apple-macos11"
COUNTERS = ("functions", "gpu_parsed", "definition_tokens", "gpu_parse_tokens",
            "arm_declarations", "gpu_declarations", "gpu_macho_objects", "gpu_macho_bytes")


def inputs(root):
    data = {}
    digest = hashlib.sha256()
    for source in sorted((root / "tests/single-exec").glob("*.c")):
        files = (source, source.with_suffix(".c.expected"), source.with_suffix(".c.tags"))
        content = []
        for path in files:
            blob = path.read_bytes()
            digest.update(path.name.encode() + b"\0" + hashlib.sha256(blob).digest())
            content.append(blob)
        data[source.stem] = content
    if digest.hexdigest() != DIGEST or len(data) != 220:
        raise ValueError("expected unmodified single-exec inputs from " + REVISION)
    return data


def command(root, args, timeout=45):
    return subprocess.run(args, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=timeout)


def diagnostic(status, proc):
    lines = proc.stderr.decode(errors="replace").splitlines()
    detail = next((s for s in lines if "error:" in s or "gpucc:" in s),
                  lines[-1] if lines else "")
    return dict(status=status, code=proc.returncode, detail=detail[:400])


def run_case(root, source, expected, std, gpucc=None, mode=None):
    # The corpus includes a stdio test which creates its own relative file.
    root.mkdir()
    path = "case.c"
    (root / path).write_bytes(source)
    clang = ["clang", "-target", TARGET]
    stats = {}
    stage = "compile"
    try:
        if gpucc:
            args = [gpucc, "--target=arm64-darwin", "--metal", "--check"]
            if mode == "native":
                args.append("--native-pp")
        else:
            args = clang
        proc = command(root, [*args, "-std="+std, "-c", path, "-o", "case.o"])
        if proc.returncode:
            return diagnostic(stage, proc)
        if gpucc:
            words = proc.stdout.decode().split()
            fields = dict(w.split("=", 1) for w in words if "=" in w)
            stats = {k: int(fields[k]) for k in COUNTERS}
            if ("verified" not in words or fields["pp"] != mode or
                    stats["gpu_macho_objects"] != 1 or
                    stats["gpu_macho_bytes"] != (root / "case.o").stat().st_size or
                    stats["gpu_parsed"] != stats["functions"] or
                    stats["gpu_parse_tokens"] != stats["definition_tokens"] or
                    stats["gpu_declarations"] != stats["arm_declarations"]):
                raise RuntimeError("incomplete GPU coverage in " + str(root) + " " + str(fields))
        stage = "link"
        proc = command(root, [*clang, "case.o", "-lm", "-o", "case"])
        if proc.returncode:
            return diagnostic(stage, proc)
        stage = "run"
        proc = subprocess.run(["./case"], cwd=root, stdin=subprocess.DEVNULL,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=5)
    except subprocess.TimeoutExpired:
        return dict(status=stage+"_timeout")
    if proc.returncode:
        return dict(status="exit", code=proc.returncode, output=proc.stdout[:200].decode(errors="replace"))
    if proc.stdout != expected:
        pos = next((i for i, (x,y) in enumerate(zip(proc.stdout,expected)) if x != y),
                   min(len(proc.stdout),len(expected)))
        return dict(status="output", offset=pos, expected=repr(expected[pos:pos+60]),
                    actual=repr(proc.stdout[pos:pos+60]))
    return dict(status="pass", **stats)


def check(root, name, data, exe, modes):
    source, expected, raw = data
    tags = raw.decode().split()
    tag = next((s for s in tags if s in ("c89","c99","c11")), "untagged")
    std = "gnu11" if tag == "c11" else "c99"
    folder = root / name
    folder.mkdir()
    ref = run_case(folder / "apple", source, expected, std)
    row = dict(tag=tag, standard=std, apple=ref)
    if ref["status"] == "pass":
        for mode in modes:
            row[mode] = run_case(folder / mode, source, expected, std, exe, mode)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpucc", type=Path)
    parser.add_argument("suite", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--pp", choices=("both","native","clang"), default="both")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--case", action="append", help="run one ID, e.g. 00001 (repeatable)")
    args = parser.parse_args()
    if sys.platform != "darwin" or platform.machine() != "arm64":
        parser.error("run on Apple Silicon")
    if not args.gpucc.is_file() or not 1 <= args.jobs <= 32:
        parser.error("provide a compiler and 1 to 32 jobs")
    exe = args.gpucc.resolve()
    sources = inputs(args.suite)
    names = sorted(set(args.case or sources))
    if not set(names) <= set(sources):
        parser.error("unknown case ID")
    modes = ["native","clang"] if args.pp == "both" else [args.pp]
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(args.jobs) as pool:
        root = Path(tmp)
        def test(name):
            return check(root, name, sources[name], exe, modes)
        rows = dict(zip(names, pool.map(test, names)))
    version = subprocess.check_output(["clang","--version"], text=True).splitlines()[0]
    report = dict(revision=REVISION, clang=version, target=TARGET, cases=rows, summary={})
    failed = False
    for mode in ["apple", *modes]:
        counts = Counter()
        totals = Counter()
        by_tag = {}
        for name, row in rows.items():
            result = row.get(mode, {"status":"reference_excluded"})
            state = result["status"]
            counts[state] += 1
            by_tag.setdefault(row["tag"], Counter())[state] += 1
            if state == "pass" and mode != "apple":
                totals.update({k: result[k] for k in COUNTERS})
            if state not in ("pass", "reference_excluded"):
                failed = True
                print(mode, name, state, result.get("detail",result.get("code","")))
        report["summary"][mode] = dict(counts=counts, by_tag=by_tag, passed_counters=totals)
        print(mode, dict(counts), dict(totals))
    if args.report:
        args.report.write_text(json.dumps(report,indent=2)+"\n")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
