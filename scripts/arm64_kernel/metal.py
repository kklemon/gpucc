"""Run from the Mac's copy of the workspace containing split/**/*.gir."""
import argparse
from pathlib import Path
import shutil
import subprocess as sp
import tempfile

repo = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--direct", action="store_true", help="also compile the accepted C probes")
parser.add_argument("--samples", type=int, default=0, help="additional recordings without --check")
args = parser.parse_args()
backend = repo / "build/k64/gpucc-kernel-arm64"
compiler = repo / "build/metal/gpucc"
cmd = [backend, "--metal", "split", "objmac"]
sp.run([*cmd, "--check"], check=True)
for _ in range(args.samples):
    sp.run(cmd, check=True)

if args.direct:
    inputs = sorted(Path("direct-input").rglob("*.i"))
    if not inputs:
        raise SystemExit("missing direct C probes")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        # Flatten by index because the object driver writes to cwd.
        staged = []
        for i, file in enumerate(inputs):
            staged.append(f"unit{i}.i")
            shutil.copyfile(file, tmp / staged[-1])
        sp.run([compiler, "--metal", "--target=arm64-linux", "--check", "-c", *staged],
               cwd=tmp, check=True)
        for i, file in enumerate(inputs):
            dest = Path("direct-mac") / file.relative_to("direct-input").with_suffix(".o")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tmp / f"unit{i}.o", dest)
