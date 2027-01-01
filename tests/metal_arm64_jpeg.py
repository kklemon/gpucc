"""Cross-link libjpeg-turbo 3.1.1 and run its upstream CTest suite on Apple Silicon."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import platform
import re
import shlex
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if (len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or
        sys.platform != "darwin" or platform.machine() != "arm64"):
    raise SystemExit("usage on Apple Silicon: metal_arm64_jpeg.py GPUCC LIBJPEG_TURBO_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
source = Path(sys.argv[2]).resolve()
include = Path(__file__).resolve().parents[1] / "src/metal/include"


def run(*args, cwd):
    proc = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
    if proc.returncode:
        raise RuntimeError((args[:6], proc.returncode, proc.stdout[-3500:]))
    return proc.stdout.decode()


def check(caller, library):
    # CTest has dependencies between creation and verification of images.
    # Run each matrix entry in sequence, parallelizing within each entry.
    output = run("ctest", "-j", "10", "--output-on-failure", cwd=ref)
    match = re.search(r"100% tests passed, 0 tests failed out of (\d+)", output)
    assert match and int(match[1]) == 331 and "Not Run" not in output and "Skipped" not in output, output[-1500:]
    print(caller, "tools with", library, "libraries passed", match[1], "tests", flush=True)


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory).resolve()
    ref = work / "clang"
    # Use a trusted source checkout. Only CMake's Clang build sees the SDK
    # arm_neon.h. gpucc emits separate floating multiply and add instructions,
    # so select the matching Clang mode and upstream DCT/IDCT checksums.
    run("cmake", "-S", source, "-B", ref, "-G", "Unix Makefiles", "-DCMAKE_C_COMPILER=clang",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        "-DCMAKE_C_FLAGS=-ffp-contract=off", "-DFLOATTEST8=no-fp-contract", "-DFLOATTEST12=no-fp-contract",
        "-DENABLE_SHARED=OFF", "-DENABLE_STATIC=ON", "-DREQUIRE_SIMD=ON",
        "-DNEON_INTRINSICS=ON", "-DCMAKE_OSX_DEPLOYMENT_TARGET=11.0", cwd=work)
    run("cmake", "--build", ref, "-j", "16", cwd=work)
    check("Clang", "Clang")

    # Deduplicate identical commands across targets, keeping the distinct
    # 8-, 12- and 16-bit versions of any given source in separate batches.
    groups = defaultdict(lambda: defaultdict(list))
    for job in json.loads((ref / "compile_commands.json").read_text()):
        path = Path(job["file"])
        args = shlex.split(job["command"])
        assert path.suffix == ".c"
        options = tuple(arg for arg in args if arg.startswith(("-D", "-I")))
        obj = (Path(job["directory"]) / args[args.index("-o")+1]).resolve()
        groups[options][path].append(obj.relative_to(ref))
    stats = Counter()
    objects = {}
    for i, (flags, jobs) in enumerate(groups.items()):
        dest = work / str(i)
        dest.mkdir()
        assert len({src.stem for src in jobs}) == len(jobs)
        output = run(cc, "--target=arm64-darwin", "-std=gnu17", *pp, "-I"+str(include),
                     *flags, "--check", "-c", *jobs, cwd=dest)
        metrics = dict(x.split("=", 1) for x in output.split() if "=" in x)
        assert metrics["pp"] == ("native" if pp else "clang") and "verified" in output
        assert int(metrics["units"]) == len(jobs)
        for key in ("units", "functions", "gpu_parsed", "gpu_parse_tokens", "definition_tokens",
                    "arm_declarations", "gpu_declarations", "gpu_macho_objects", "gpu_macho_bytes"):
            stats[key] += int(metrics[key])
        if any(src.stem.endswith("-neon") for src in jobs):
            assert len(jobs) == 15
            print("SIMD", metrics["gpu_parsed"], "functions,", metrics["gpu_parse_tokens"], "tokens")
        for src, outputs in jobs.items():
            for obj in outputs:
                objects[obj] = dest / (src.stem + ".o")
    print(dict(stats), flush=True)
    assert stats["units"] == 219 and len(objects) == 227
    assert stats["gpu_parsed"] == stats["functions"] and stats["gpu_parse_tokens"] == stats["definition_tokens"]
    assert stats["gpu_declarations"] == stats["arm_declarations"]
    record_coverage(dict(pp=metrics["pp"], **stats))

    # Read the object lists from CMake without replaying shell commands.
    # Relink tools at their original temporary paths for CTest.
    libraries, programs = {}, {}
    for link in sorted((ref / "CMakeFiles").glob("*.dir/link.txt")):
        args = shlex.split(link.read_text().splitlines()[0])
        members = [Path(a) for a in args if a.endswith(".o")]
        assert members and all(obj in objects for obj in members)
        if args[1] == "qc":
            name = args[2]
            assert name in ("libjpeg.a", "libturbojpeg.a")
            libraries[name] = members
            run("ar", "rcs", work / name, *(objects[obj] for obj in members), cwd=work)
        else:
            name = args[args.index("-o")+1]
            assert Path(name).name == name
            programs[name] = members, [a for a in args if a.endswith(".a")]
    assert len(libraries) == 2 and len(programs) == 9
    for caller, library in (("gpucc", "Clang"), ("Clang", "gpucc"), ("gpucc", "gpucc")):
        for name, (members, links) in programs.items():
            inputs = [objects[obj] if caller == "gpucc" else ref / obj for obj in members]
            assert all(lib in libraries for lib in links)
            libs = [(work if library == "gpucc" else ref) / lib for lib in links]
            run("clang", *inputs, *libs, "-lm", "-o", ref / name, cwd=ref)
        check(caller, library)
