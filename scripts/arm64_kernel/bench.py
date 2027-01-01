"""Compare fresh processes on identical operation tables, alternating order."""
from pathlib import Path
import statistics
import subprocess
import time

driver = Path(__file__).resolve().parents[2] / "build/k64/gpucc-kernel-arm64"
rows = {"cpu": [], "metal": []}
for i in range(16):
    for mode in (["cpu", "metal"] if i % 2 == 0 else ["metal", "cpu"]):
        start = time.perf_counter()
        line = subprocess.check_output(
            [driver, "--" + mode, "split", "perf-" + mode], text=True).strip()
        elapsed = (time.perf_counter() - start) * 1000
        line += f" process_ms={elapsed:.3f}"
        print(line, flush=True)
        rows[mode].append(dict(x.split("=") for x in line.split()[1:]))
for mode, samples in rows.items():
    subprocess.run(["diff", "-qr", "objmac", "perf-" + mode], check=True)
    keys = ("gpu_ms", "load_ms", "lower_ms", "write_ms", "wall_ms", "process_ms")
    print(mode, "medians", {k: round(statistics.median(float(s[k]) for s in samples), 3) for k in keys})
