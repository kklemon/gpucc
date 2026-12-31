"""Build libpng 1.6.57 with ARM NEON and cross-link five upstream programs on Apple Silicon."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if (len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or
        sys.platform != "darwin" or platform.machine() != "arm64"):
    raise SystemExit("usage on Apple Silicon: metal_arm64_png.py GPUCC LIBPNG_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
include = Path(__file__).resolve().parents[1] / "src/metal/include"
modules = sorted(p for p in root.glob("png*.c") if p.stem != "pngtest") + sorted((root / "arm").glob("*.c"))
drivers = [root / "pngtest.c"] + [root / "contrib/libtests" / (name + ".c")
                                 for name in ("pngvalid", "pnggetset", "pngimage", "pngstest")]
images = sorted((root / "contrib/testpngs").glob("*.png"))
assert len(modules) == 18 and len(images) == 104
assert {"filter_neon_intrinsics", "palette_neon_intrinsics"} <= {p.stem for p in modules}


def run(*args, cwd):
    result = subprocess.run(args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=360)
    if result.returncode:
        raise RuntimeError((args[:5], result.returncode, result.stdout[-2000:]))
    return result.stdout


with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    ref, metal = work / "clang", work / "gpucc"
    ref.mkdir()
    metal.mkdir()
    shutil.copyfile(root / "scripts/pnglibconf.h.prebuilt", work / "pnglibconf.h")
    flags = ["-I"+str(work), "-I"+str(root), "-DPNG_ARM_NEON_OPT=2"]
    # The Clang reference always sees the unmodified Apple NEON header.
    run("clang", "-target", "arm64-apple-macos11", "-std=gnu17", "-O2", "-ffp-contract=off",
        *flags, "-c", *modules, *drivers, cwd=ref)
    run("ar", "rcs", "libpng.a", *(p.stem+".o" for p in modules), cwd=ref)

    def build(sources, *opts):
        result = run(cc, "--target=arm64-darwin", *pp, "-I"+str(include), *flags,
                     *opts, *sources, cwd=metal).decode()
        stats = dict(x.split("=", 1) for x in result.split() if "=" in x)
        assert int(stats["units"]) == len(sources)
        assert stats["pp"] == ("native" if pp else "clang")
        return stats

    for group in (modules, drivers):
        build(group, "--cpu", "-c")
        objects = {metal / (p.stem+".o") for p in group}
        expected = {p: p.read_bytes() for p in objects}
        for split in (["--arm-gpu-limit", "256"], []):
            report = build(group, "--check", "-c", *split)
            assert report["gpu_declarations"] == report["arm_declarations"]
            assert report["asm_external_tus"] == "0"
            if split:
                assert 0 < int(report["gpu_parsed"]) < int(report["functions"])
            else:
                assert int(report["gpu_parsed"]) > 0 and report["gpu_parsed"] == report["functions"]
                assert report["gpu_parse_tokens"] == report["definition_tokens"]
                record_coverage(report)
            for obj in objects:
                assert obj.read_bytes() == expected[obj], obj.name
            print(" ".join(f"{k}={report[k]}" for k in ("units", "functions", "gpu_parsed",
                  "definition_tokens", "gpu_parse_tokens", "gpu_declarations", "pp")), flush=True)
    build(modules, "--check", "--emit-archive", "libpng.a")
    # Require actual SIMD implementations, including the palette paths.
    for path in (ref, metal):
        symbols = run("nm", "-gU", "libpng.a", cwd=path)
        for name in ("_png_read_filter_row_paeth3_neon", "_png_read_filter_row_avg4_neon",
                     "_png_riffle_palette_neon", "_png_do_expand_palette_rgb8_neon"):
            assert name.encode() in symbols, name

    def exercise(pair):
        caller, library = pair
        directory = work / (caller.name + "-" + library.name)
        directory.mkdir()
        for program in drivers:
            run("clang", "-Wl,-dead_strip", caller / (program.stem+".o"), library / "libpng.a",
                "-lz", "-o", program.stem, cwd=directory)
        shutil.copyfile(root / "pngtest.png", directory / "pngtest.png")
        output = run("./pngtest", "pngtest.png", "out.png", cwd=directory)
        assert b"PASS" in output and (directory / "out.png").read_bytes() == (root / "pngtest.png").read_bytes()
        results = [output, run("./pnggetset", cwd=directory), run("./pngvalid", cwd=directory),
                   run("./pngvalid", "--standard", "--progressive-read", "--interlace", cwd=directory),
                   run("./pngimage", "--log", "pngtest.png", *images, cwd=directory),
                   run("./pngstest", "--log", "--tmpfile", "image-", *images, cwd=directory)]
        assert b"PASS: pngvalid" in results[2] and b"PASS: pngvalid" in results[3]
        assert results[4].count(b"PASS:") == len(images)+1
        assert results[5].count(b"PASS:") == len(images)
        return results

    pairs = [(a, b) for a in (ref, metal) for b in (ref, metal)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        reports = list(pool.map(exercise, pairs))
    for (driver, library), results in zip(pairs, reports):
        for i, result in enumerate(results):
            assert result == reports[0][i], (driver.name, library.name, i)
        print(driver.name, "programs,", library.name, "library, all libpng reports matched Clang")
