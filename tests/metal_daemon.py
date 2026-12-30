"""Exercise standalone and persistent compilation with live edits and errors."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
client = exe.with_name("gpucc-client")
metal = sys.platform == "darwin"


def request(*args, cwd=None, fail=False):
    result = subprocess.run([client, *args], env=env, cwd=cwd or root, text=True,
                            capture_output=True, timeout=60)
    if result.returncode != int(fail):
        raise AssertionError((args, result.stdout, result.stderr, result.returncode))
    if fail:
        return result.stderr
    return dict(x.split("=", 1) for x in result.stdout.split() if "=" in x)


with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
    root = Path(tmp)
    sock = root / "gpucc.sock"
    env = dict(os.environ, GPUCC_DAEMON_SOCK=str(sock), GPUCC_DAEMON_BIN=str(exe))
    src = root / "edit.i"
    obj = root / "edit.o"
    src.write_text("int f(int x){ return x+1; }")
    try:
        cold = request("--check", "edit.i")
        original = obj.read_bytes()
        assert sock.is_socket() and not sock.stat().st_mode & 0o077
        assert cold["gpu_functions"] == str(int(metal))
        assert not metal or int(cold["metal_allocs"]) > 0
        src.write_text("int f(int x){ return x+2; }")
        warm = request("--check", "edit.i")
        assert original != obj.read_bytes() and warm["metal_allocs"] == "0"
        request("--cpu", "edit.i", "-o", "host.o")
        assert (root / "host.o").read_bytes() == obj.read_bytes()

        # Exercise more than one level of the delimiter tree, including a
        # TU boundary that would look balanced if the files were concatenated.
        (root / "big.i").write_text("([{" * 24000 + "}])" * 24000)
        (root / "left.i").write_text("(" + " x" * 2000)
        (root / "right.i").write_text(" x" * 2000 + ")")
        request("--index-only", "--check", "big.i", "edit.i")
        request("--index-only", "left.i", "right.i", fail=True)
        (root / "bad.i").write_text("int f(){ return ([2)]; }")
        request("--index-only", "bad.i", fail=True)
        (root / "bad.i").write_text('asm("invalid_opcode_for_test");')
        request("bad.i", "edit.i", fail=True)
        (root / "bad.c").write_text("#error expected_diagnostic\n")
        assert "expected_diagnostic" in request("bad.c", fail=True)
        assert not (root / "bad.o").exists()
        (root / "data.i").write_text('const char *hello = "data";')
        request("--check", "data.i")
        request("--check", "edit.i", "data.i")
        assert (root / "host.o").read_bytes() == obj.read_bytes()

        # Separately submitted requests must respect each client's cwd.
        def build(i):
            d = root / str(i)
            d.mkdir()
            (d / "f.c").write_text('int result(void){ return VALUE; }')
            request("--check", "-DVALUE=" + str(i), "f.c", cwd=d)
            return (d / "f.o").read_bytes()

        with ThreadPoolExecutor(max_workers=4) as pool:
            assert len(set(pool.map(build, range(8)))) == 8
        for jobs in (4, 2, 1, 3, 5, 2, 5):
            request("--check", "--bench", "2", "--copies", "5", "-j", str(jobs), "edit.i")
    finally:
        request("--daemon-stop")
    assert not sock.exists()
print("gpucc daemon tests passed")
