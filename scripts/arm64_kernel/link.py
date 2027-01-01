"""Verify complete objects in a disposable Kbuild tree and relink the kernel."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess as sp
from time import monotonic

from prepare import driver, path, root, tree
import os


def public(file):
    symbols = sp.check_output(["llvm-nm", "--defined-only", "--extern-only", file], text=True)
    return {s.split()[-1]: s.split()[-2] for s in symbols.splitlines() if s.strip()}


def same(a, b):
    if a.read_bytes() != b.read_bytes():
        raise RuntimeError(f"Object mismatch between {a} and {b}")


def verify_symbols(name, obj):
    old = public(root / "backups" / name)
    new = public(obj)
    # An R vs D difference on the direct C path is an object-layout
    # difference, but losing a strong or weak definition breaks Kbuild.
    def binding(symbols):
        return {key: kind in ("W", "V") for key, kind in symbols.items()}
    if binding(old) != binding(new):
        raise RuntimeError(f"Public definitions changed in {name}: {old.items() ^ new.items()}")


def merge(name):
    ir = path("split", name, ".gir")
    if ir.stat().st_size == 8:
        return root / "backups" / name
    obj = path("combined", name, ".o")
    gpu = root / "objmac" / name
    same(gpu, root / "objcpu" / name)
    sp.run(["ld.lld", "--threads=1", "-r", path("split", name, ".host.o"), gpu, "-o", obj],
           check=True)
    local = path("split", name, ".local")
    if local.stat().st_size:
        sp.run(["llvm-objcopy", f"--localize-symbols={local}", obj], check=True)
    verify_symbols(name, obj)
    return obj


def direct(name):
    cpu = root / "direct-cpu" / name
    if not cpu.exists():
        return root / "backups" / name
    gpu = root / "direct-mac" / name
    same(cpu, gpu)
    verify_symbols(name, gpu)
    return gpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct", action="store_true", help="use only direct C-to-ELF results")
    parser.add_argument("-j", type=int, default=12)
    args = parser.parse_args()
    if os.environ.get("ARCH") != "arm64" or os.environ.get("LLVM") != "1":
        raise SystemExit("Source scripts/arm64_kernel/env.sh before linking")
    flavor = "direct" if args.direct else "gpu"
    names = [row[0] for row in json.loads(Path("jobs.json").read_text())]
    if not names or not all((tree / p).resolve().is_relative_to(tree) for p in names):
        raise ValueError("invalid object inventory")
    if args.direct:
        if not Path("probe.json").exists():
            raise SystemExit("Run prepare.py --probe first")
    else:
        sp.run([driver / "gpucc-kernel-arm64", "--cpu", "split", "objcpu"], check=True)
    start = monotonic()
    with ThreadPoolExecutor(args.j) as pool:
        objs = list(pool.map(direct if args.direct else merge, names))
    replacements = sum(obj != root / "backups" / name for name, obj in zip(names, objs))
    if not replacements:
        raise RuntimeError("No GPU objects")
    print(f"{replacements}/{len(names)} C objects with GPU output, merge and checks {monotonic()-start:.3f} s")
    # The normal make invocation updates thin archives, runs modpost and
    # relinks the Image. Reject a Kbuild recompile, even on just one file.
    for name, obj in zip(names, objs):
        shutil.copyfile(obj, tree / name)
    dest = root / flavor
    dest.mkdir(exist_ok=True)
    start = monotonic()
    with (dest / "build.log").open("w") as log:
        sp.run(["make", f"-j{args.j}", "Image"], cwd=tree, check=True, stdout=log, stderr=sp.STDOUT)
    print(f"Kbuild link {monotonic()-start:.3f} s")
    for name, obj in zip(names, objs):
        same(obj, tree / name)
    same(tree / ".config", root / "ref/.config")
    for name in ("arch/arm64/boot/Image", "vmlinux", "System.map", ".config"):
        shutil.copyfile(tree / name, dest / Path(name).name)
    if (dest / "Image").read_bytes() == (root / "ref/Image").read_bytes():
        raise RuntimeError("Kbuild did not replace code")
    sp.run(["bash", Path(__file__).with_name("boot.sh"), flavor], check=True)


if __name__ == "__main__":
    main()
