#!/usr/bin/env python3
"""Prepare a Metal benchmark from a trusted, in-tree Linux x86-64 GCC build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import shlex
import subprocess
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path, help="Linux 6.12 build with vmlinux.a and .cmd files")
    parser.add_argument("output", type=Path, help="new directory for the .i files and object map")
    parser.add_argument("-j", type=int, default=8)
    args = parser.parse_args()
    start = perf_counter()
    tree = args.tree.resolve()
    members = {Path("init/version-timestamp.o")}
    for archive in ("vmlinux.a", "lib/lib.a", "arch/x86/lib/lib.a"):
        names = subprocess.check_output(["ar", "t", archive], cwd=tree, text=True)
        members.update(map(Path, names.splitlines()))

    mapping = {}
    for obj in sorted(members):
        if obj.is_absolute() or ".." in obj.parts or obj.suffix != ".o":
            parser.error(f"unexpected archive member {obj}")
        if (tree / obj.with_suffix(".S")).is_file():
            continue
        if not (tree / obj.with_suffix(".c")).is_file():
            parser.error(f"missing source for {obj}")
        name = "__".join(obj.parts)
        if name in mapping:
            parser.error(f"ambiguous flattened name {name}")
        mapping[name] = obj

    args.output.mkdir(parents=True)
    def preprocess(name):
        obj = mapping[name]
        cmd = tree / obj.with_name("." + obj.name + ".cmd")
        with cmd.open() as f:
            line = f.readline().split(":=", 1)[1].split(";", 1)[0]
        opts = shlex.split(line)
        if (not re.fullmatch(r"gcc(-[0-9]+)?", Path(opts[0]).name) or
                opts[-3:] != ["-o", str(obj), str(obj.with_suffix(".c"))]):
            raise ValueError(f"unsupported compile command in {cmd}")
        # Keep Kbuild's include paths, feature defines and machine flags.
        # Use unoptimized header paths and avoid updating dependency files.
        flags = [x for x in opts[:-3] if x != "-c" and
                 not x.startswith(("-Wp,-M", "-save-temps", "-MD", "-MMD"))]
        dest = args.output / Path(name).with_suffix(".i")
        with dest.open("wb") as f:
            subprocess.run([*flags, "-E", "-P", "-O0", "-w", opts[-1]],
                           cwd=tree, stdout=f, check=True)

    with ThreadPoolExecutor(max_workers=args.j) as pool:
        list(pool.map(preprocess, mapping))
    with (args.output / "objects.tsv").open("w") as f:
        for name, obj in mapping.items():
            print(name, obj, sep="\t", file=f)
    print(f"{len(mapping)} C inputs, {len(members)-len(mapping)} assembly inputs excluded")
    print(f"Configured source tree to preprocessed inputs and object map in {perf_counter()-start:.3f} s")


if __name__ == "__main__":
    main()
