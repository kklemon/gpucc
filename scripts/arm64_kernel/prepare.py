"""Replay a private ARM64 Kbuild tree using its own preprocessor and ABI flags."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shlex
import shutil
import subprocess as sp
import tempfile
from time import monotonic

repo = Path(__file__).resolve().parents[2]
root = Path.cwd()
tree = root / "linux-6.12.6"
driver = repo / "build/k64"
compiler = repo / "build/metal/gpucc"


def commands():
    objects = {"init/version-timestamp.o"}
    for archive in ("vmlinux.a", "arch/arm64/lib/lib.a", "lib/lib.a"):
        objects.update(sp.check_output(["llvm-ar", "t", archive], cwd=tree, text=True).splitlines())
    for name in sorted(objects):
        obj = tree / name
        if not obj.resolve().is_relative_to(tree):
            raise ValueError(name)
        saved = obj.with_name("." + obj.name + ".cmd").read_text().splitlines()[0]
        words = shlex.split(saved.split(":= ", 1)[1].replace("$(pound)", "#"))
        if not words[-1].endswith(".c"):
            continue
        if (words[0] != "clang" or words[-4:-1] != ["-c", "-o", name]
                or not (tree / words[-1]).resolve().is_relative_to(tree)
                or "--target=aarch64-linux-gnu" not in words or "-mgeneral-regs-only" not in words):
            raise ValueError(saved)
        # Preserve the configured include order, defines, optimizations and
        # target features. Do not overwrite any Kbuild dependency records.
        flags = [s for s in words[1:-4] if not s.startswith(
            ("-Wp,-MMD,", "-Wa,", "-Werror=unused-command-line-argument"))]
        if any(s in flags for s in ("-o", "-c", "-MD", "-MMD", "-MJ")):
            raise ValueError(saved)
        yield name, words[-1], flags


def path(folder, name, ext):
    file = root / folder / Path(name).with_suffix(ext)
    file.parent.mkdir(parents=True, exist_ok=True)
    return file


def frontend(job):
    obj, source, flags = job
    shutil.copyfile(tree / obj, path("backups", obj, ".o"))
    sp.run(["clang", *flags, "-emit-llvm", "-c", source, "-o", path("ir", obj, ".bc")],
           cwd=tree, check=True)


def partition(job):
    obj = job[0]
    prefix = path("split", obj, "")
    sp.run([driver / "import", path("ir", obj, ".bc"), prefix], check=True)
    if path("split", obj, ".gir").stat().st_size > 8:
        sp.run(["llc", "-O=2", "-filetype=obj", path("split", obj, ".bc"),
                "-o", path("split", obj, ".host.o")], check=True)


def probe(job):
    obj, source, flags = job
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        src = Path(scratch) / "unit.i"
        sp.run(["clang", *flags, "-E", "-P", source, "-o", src], cwd=tree, check=True)
        result = sp.run([compiler, "--cpu", "--target=arm64-linux", "--check", "-j", "1",
                         "-c", "unit.i"], cwd=scratch, text=True, capture_output=True, timeout=90)
        if result.returncode not in (0, 1):
            raise RuntimeError((source, result.stderr))
        if result.returncode:
            path("direct-cpu", obj, ".o").unlink(missing_ok=True)
            path("direct-input", obj, ".i").unlink(missing_ok=True)
            return source, result.stderr.strip().split("unit.i: ")[-1].split(" at byte")[0]
        shutil.copyfile(src, path("direct-input", obj, ".i"))
        shutil.copyfile(Path(scratch) / "unit.o", path("direct-cpu", obj, ".o"))
        return source, "accepted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-j", type=int, default=12)
    parser.add_argument("--probe", action="store_true", help="also try the direct gpucc C parser")
    parser.add_argument("--resplit", action="store_true", help="reuse the cached Clang bitcode")
    args = parser.parse_args()
    if args.resplit:
        jobs = json.loads(Path("jobs.json").read_text())
    else:
        if Path("backups").exists():
            raise SystemExit("Use --resplit or start from a new reference build")
        jobs = list(commands())
        Path("jobs.json").write_text(json.dumps(jobs, indent=1))
    print(f"{len(jobs)} Kbuild C objects", flush=True)
    steps = ([] if args.resplit else [frontend]) + [partition] + ([probe] if args.probe else [])
    with ThreadPoolExecutor(args.j) as pool:
        for step in steps:
            start = monotonic()
            results = list(pool.map(step, jobs))
            print(f"{step.__name__} {monotonic()-start:.3f} s", flush=True)
            if step == probe:
                Path("probe.json").write_text(json.dumps(dict(results), indent=2))
                print(Counter(e for _, e in results).most_common(8))


if __name__ == "__main__":
    main()
