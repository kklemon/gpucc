#!/usr/bin/env python3
"""Prepare a Metal benchmark from a trusted, in-tree Linux x86-64 GCC build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import re
import shlex
import subprocess
from time import perf_counter


def native_manifest(tree, output, commands):
    """Export build metadata only. gpucc will read and expand the source tree."""
    sources = {"include/generated/autoconf.h"}
    target = None
    required = {"-nostdinc", "-m64", "-mcmodel=kernel", "-mno-sse", "-funsigned-char",
                "-fmacro-prefix-map=./=", "-std=gnu11"}
    rows = ["gpucc-kernel-v1"]
    for obj, (opts, cmd) in commands.items():
        missing = required.difference(opts)
        if missing:
            raise ValueError(f"unsupported kernel configuration in {cmd}, missing {sorted(missing)}")
        # One target profile is shared by all rows. Preserve the actual
        # machine flags, including tuning options that can affect builtins.
        flags = [arg for arg in opts[1:-3] if arg.startswith(("-m", "-std=", "-fcf-protection")) or
                 arg in ("-fshort-wchar", "-funsigned-char", "-fno-PIE", "-fno-stack-protector",
                         "-nostdinc")]
        current = [opts[0], *dict.fromkeys(flags)]
        if target is not None and target != current:
            raise ValueError(f"mixed compiler profiles in {cmd}")
        target = current
        src = str(obj.with_suffix(".c"))
        sources.add(src)
        # Kbuild records the header dependencies of each C object. This
        # list is a copying aid, never a replacement for include lookup.
        for line in cmd.read_text().splitlines():
            if line.startswith("  ") and line.endswith(" \\") and "$(" not in line:
                sources.add(os.path.normpath(line[:-2].strip()))
        row = [src]
        if "-ffreestanding" in opts:  # e.g. lib/string.c
            row.extend(("-U__STDC_HOSTED__", "-D__STDC_HOSTED__=0"))
        flags = iter(opts[1:-3])
        for arg in flags:
            if arg == "-include":
                row.append("-include=" + next(flags))
            elif arg in ("-I", "-D", "-U"):
                row.append(arg + next(flags))
            elif arg.startswith(("-I", "-D", "-U")):
                row.append(arg)
            elif arg.startswith(("-imacros", "-isystem", "-iquote", "-idirafter", "-include",
                                 "-Wp,-D", "-Wp,-U")):
                raise ValueError(f"unsupported preprocessing option in {cmd}: {arg}")
        if any(any(c in field for c in "\r\n\t") for field in row):
            raise ValueError(f"invalid tab-separated field in {cmd}")
        rows.append("\t".join(row))

    # Query the build compiler once about its target and feature tests.
    # No kernel translation unit is passed to the compiler in this mode.
    probes = set()
    for name in sorted(sources):
        path = Path(name)
        if path.is_absolute() or ".." in path.parts or not (tree / path).is_file():
            raise ValueError(f"unexpected dependency {name!r}")
        probes.update(re.findall(rb"__has_(attribute|builtin)\s*\(\s*(\w+)\s*\)",
                                 (tree / path).read_bytes()))
    if target is None:
        raise ValueError("no C inputs")
    query = []
    for kind, feature in sorted(probes):
        fn, token = "__has_" + kind.decode(), feature.decode()
        query.append(f"#if {fn}({token})\n#define __gpucc{fn}_{token} 1\n#endif\n")
    profile = subprocess.check_output(
        [*target, "-dM", "-E", "-x", "c", "-O0", "-"],
        cwd=tree, input="".join(query), text=True)
    for kind in ("attribute", "builtin"):
        profile += f"#define __has_{kind}(x) __gpucc__has_{kind}_##x\n"
    profile += "#define __has_include(x) 0\n#define __has_include_next(x) 0\n#define _Pragma(x)\n"
    (output / "predefs.h").write_text(profile)
    (output / "kernel.tsv").write_text("\n".join(rows) + "\n")
    (output / "sources.list").write_text("".join(f"{p}\n" for p in sorted(sources)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tree", type=Path, help="Linux 6.12 build with vmlinux.a and .cmd files")
    parser.add_argument("output", type=Path, help="new directory for the manifest or .i files and object map")
    parser.add_argument("-j", type=int, default=8)
    parser.add_argument("--native", action="store_true",
                        help="export flags and compiler predefines for native preprocessing instead of .i files")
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
    def command(obj):
        cmd = tree / obj.with_name("." + obj.name + ".cmd")
        with cmd.open() as f:
            line = f.readline().split(":=", 1)[1].split(";", 1)[0]
        opts = shlex.split(line)
        if (not re.fullmatch(r"gcc(-[0-9]+)?", Path(opts[0]).name) or
                opts[-3:] != ["-o", str(obj), str(obj.with_suffix(".c"))]):
            raise ValueError(f"unsupported compile command in {cmd}")
        return opts, cmd

    commands = {obj: command(obj) for obj in mapping.values()}

    def preprocess(name):
        opts, _ = commands[mapping[name]]
        # Keep Kbuild's include paths, feature defines and machine flags.
        # Use unoptimized header paths and avoid updating dependency files.
        flags = [x for x in opts[:-3] if x != "-c" and
                 not x.startswith(("-Wp,-M", "-save-temps", "-MD", "-MMD"))]
        dest = args.output / Path(name).with_suffix(".i")
        with dest.open("wb") as f:
            subprocess.run([*flags, "-E", "-P", "-O0", "-w", opts[-1]],
                           cwd=tree, stdout=f, check=True)

    if args.native:
        native_manifest(tree, args.output, commands)
    else:
        with ThreadPoolExecutor(max_workers=args.j) as pool:
            list(pool.map(preprocess, mapping))
    with (args.output / "objects.tsv").open("w") as f:
        for name, obj in mapping.items():
            print(name, obj, sep="\t", file=f)
    print(f"{len(mapping)} C inputs, {len(members)-len(mapping)} assembly inputs excluded")
    stage = "native manifest" if args.native else "preprocessed inputs"
    print(f"Configured source tree to {stage} and object map in {perf_counter()-start:.3f} s")


if __name__ == "__main__":
    main()
