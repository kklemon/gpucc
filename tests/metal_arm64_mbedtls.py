"""Build Mbed TLS 2.28.9 and compare the stock self-test against Clang on Apple Silicon."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

from metal_arm64_workloads import record_coverage

pp = sys.argv[3:]
if len(sys.argv) < 3 or pp not in ([], ["--native-pp"]) or sys.platform != "darwin" or platform.machine() != "arm64":
    raise SystemExit("usage on Apple Silicon: metal_arm64_mbedtls.py GPUCC MBEDTLS_SOURCE_DIR [--native-pp]")

cc = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
library = sorted((root / "library").glob("*.c"))
driver = root / "programs/test/selftest.c"
assert len(library) == 96 and driver.is_file()
flags = ["-I" + str(root / "include"), "-I" + str(root / "library"), "-D_POSIX_C_SOURCE=200112L"]
clang = ["clang", "-target", "arm64-apple-macos11", "-std=gnu99", "-O1"]

with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    ref = work / "clang"
    ref.mkdir()

    def run(*args, cwd=work):
        return subprocess.check_output(args, cwd=cwd, timeout=180)

    def build(sources, *opts):
        report = run(cc, "--target=arm64-darwin", *pp, *opts, *flags, *sources).decode()
        stats = dict(x.split("=", 1) for x in report.split() if "=" in x)
        assert int(stats["units"]) == len(sources)
        assert stats["asm_external_tus"] == "0"
        if pp:
            assert stats["pp"] == "native"
        if "--check" in opts:
            print(report, end="", flush=True)
        return stats

    for sources in (library, [driver]):
        objects = [work / (src.stem+".o") for src in sources]
        build(sources, "--cpu")
        baseline = [o.read_bytes() for o in objects]
        stats = build(sources, "--check")
        assert int(stats["functions"]) > 0 and stats["gpu_parsed"] == stats["functions"]
        assert stats["gpu_parse_tokens"] == stats["definition_tokens"]
        assert [o.read_bytes() for o in objects] == baseline
        if sources == library:
            record_coverage(stats)
            mixed = build(sources, "--check", "--arm-gpu-limit", "256")
            assert 0 < int(mixed["gpu_parse_tokens"]) < int(mixed["definition_tokens"])
            for obj, want in zip(objects, baseline):
                assert obj.read_bytes() == want, obj

    # Compile the reference separately. Link the unmodified test program
    # against both libraries in both directions, with no system Mbed TLS.
    run(*clang, *flags, "-c", *library, driver, cwd=ref)
    expected = None
    for main, lib in ((ref, ref), (ref, work), (work, ref), (work, work)):
        exe = work / "run-test"
        run(*clang, main / "selftest.o", *(lib / (f.stem+".o") for f in library), "-o", exe)
        report = run(exe)
        assert b"Executed 27 test suites" in report and b"[ All tests PASS ]" in report
        if expected is None:
            expected = report
        assert report == expected, (main, lib)
        print("27 suites passed for", "Clang" if main==ref else "gpucc", "driver and",
              "Clang" if lib==ref else "gpucc", "library", flush=True)
