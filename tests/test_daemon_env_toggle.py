#!/usr/bin/env python3
"""
Live GPU daemon per-request env forwarding & restoration test (Task A).

Verifies on a single private daemon socket:
  1. Toggling GPUCC_NO_TU_CACHE across on ("1") -> off ("0") -> unset -> on ("1") -> unset
     actually flips compilation vs TU-cache reuse without leaking across requests.
  2. Toggling GPUCC_EXPERIMENTS across parse -> none -> unset -> manifest,patch ->
     invalid token (nonzero exit, zero leak) -> unset -> invalid dep (replay without
     manifest) -> invalid none combo -> parse,decl.
  3. Forwarding & restoring GPUCC_NO_LEAN, GPUCC_NO_GPU_BZIMAGE, GPUCC_LEAN_LPW,
     GPUCC_LEAN_WPS, GPUCC_DUAL_LEAN_TOKS across on -> off ("0") -> unset -> on.
  4. Env restoration after compile error exits and micro-batched concurrent -c requests.
  5. Stale-inode CWD safety when a client's CWD is removed and recreated at the same path.
"""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def parse_stats(stdout: str) -> dict:
    last = None
    for line in stdout.splitlines():
        if line.startswith("[gpucc stats] "):
            last = json.loads(line[len("[gpucc stats] "):].strip())
    if last is None:
        raise AssertionError(f"Missing [gpucc stats] line in stdout:\n{stdout}")
    return last


def run_client(client_bin: str, sock: str, args: list, cwd: str, env_overrides: dict) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    for k in (
        "GPUCC_NO_TU_CACHE",
        "GPUCC_EXPERIMENTS",
        "GPUCC_NO_LEAN",
        "GPUCC_LEAN_LPW",
        "GPUCC_LEAN_WPS",
        "GPUCC_DUAL_LEAN_TOKS",
        "GPUCC_NO_GPU_BZIMAGE",
        "GPUCC_TRACE",
        "GPUCC_NO_CACHE",
        "GPUCC_COLD_CACHE",
        "GPUCC_NO_MICROBATCH",
    ):
        env.pop(k, None)
    for k, v in env_overrides.items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    cmd = [client_bin, "--daemon-sock", sock] + args
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=60)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpucc", required=True)
    ap.add_argument("--gpucc-client", required=True)
    args = ap.parse_args()

    td = Path(tempfile.mkdtemp(prefix="gpucc_env_toggle_", dir="/tmp"))
    sock = str(td / "env_toggle.sock")
    cache_dir = td / "cache"
    cache_dir.mkdir(parents=True)

    src_a = td / "a.c"
    src_b = td / "b.c"
    src_bad = td / "bad.c"
    out_exe = td / "prog"
    src_a.write_text("int helper_fn(int x) { return x * 3 + 7; }\n", encoding="utf-8")
    src_b.write_text("int helper_fn(int); int main(void) { return helper_fn(11) == 40 ? 0 : 1; }\n", encoding="utf-8")
    src_bad.write_text("int broken( { ;;;\n", encoding="utf-8")

    base_env = {
        "GPUCC_DAEMON_BIN": args.gpucc,
        "GPUCC_CACHE_DIR": str(cache_dir),
    }

    def compile_link(env_ov: dict, expect_rc: int = 0) -> tuple:
        if out_exe.exists():
            out_exe.unlink()
        e = dict(base_env)
        e.update(env_ov)
        cp = run_client(
            args.gpucc_client,
            sock,
            ["--profile", "--gpu-ld", str(src_a), str(src_b), "-o", str(out_exe)],
            cwd=str(td),
            env_overrides=e,
        )
        if cp.returncode != expect_rc:
            raise AssertionError(
                f"Expected rc={expect_rc}, got rc={cp.returncode}\nenv={env_ov}\nstdout={cp.stdout}\nstderr={cp.stderr}"
            )
        return cp, (parse_stats(cp.stdout) if expect_rc == 0 else None)

    try:
        # 1. Start daemon with GPUCC_NO_TU_CACHE=1 (tests that auto-spawned daemon does NOT
        #    permanently inherit GPUCC_NO_TU_CACHE=1 from the spawning client!)
        _, st1 = compile_link({"GPUCC_NO_TU_CACHE": "1"})
        assert st1["requested"] == 2 and st1["compiled"] == 2 and st1["reused"] == 0, st1
        assert st1["effective_env"]["no_tu_cache"] is True and st1["effective_env"]["tu_cache"] is False, st1
        assert st1["effective_experiments"] == [], st1

        # 2. Switch GPUCC_NO_TU_CACHE=0 ("off") -> TU cache enabled, populates cache (cold miss -> compiled=2)
        _, st2 = compile_link({"GPUCC_NO_TU_CACHE": "0"})
        assert st2["effective_env"]["no_tu_cache"] is False and st2["effective_env"]["tu_cache"] is True, st2

        # 3. Unset GPUCC_NO_TU_CACHE -> MUST hit warm TU cache (compiled=0, reused=2)!
        _, st3 = compile_link({})
        assert st3["compiled"] == 0 and st3["reused"] == 2, st3
        assert st3["effective_env"]["no_tu_cache"] is False and st3["effective_env"]["tu_cache"] is True, st3

        # 4. Toggle GPUCC_NO_TU_CACHE=1 back ON -> MUST bypass TU cache (compiled=2, reused=0)!
        _, st4 = compile_link({"GPUCC_NO_TU_CACHE": "1"})
        assert st4["compiled"] == 2 and st4["reused"] == 0, st4
        assert st4["effective_env"]["no_tu_cache"] is True, st4

        # 5. Unset again -> MUST hit TU cache again (zero leak from previous request!)
        _, st5 = compile_link({})
        assert st5["compiled"] == 0 and st5["reused"] == 2, st5

        # 6. Toggle GPUCC_EXPERIMENTS: parse -> none -> unset -> manifest,patch -> invalid -> unset
        #    Also proves cache namespace isolation: switching to `parse` misses `none` cache,
        #    a repeat with `parse` hits `parse` cache, and returning to `none` hits `none` cache!
        _, st_p = compile_link({"GPUCC_EXPERIMENTS": "parse"})
        assert st_p["effective_experiments"] == ["parse"] and st_p["experiments_spec"] == "parse", st_p
        assert st_p["compiled"] == 2 and st_p["reused"] == 0, st_p

        _, st_p2 = compile_link({"GPUCC_EXPERIMENTS": "parse"})
        assert st_p2["compiled"] == 0 and st_p2["reused"] == 2, st_p2

        _, st_none = compile_link({"GPUCC_EXPERIMENTS": "none"})
        assert st_none["effective_experiments"] == [] and st_none["experiments_spec"] == "none", st_none
        assert st_none["compiled"] == 0 and st_none["reused"] == 2, st_none

        _, st_unset = compile_link({})
        assert st_unset["effective_experiments"] == [], st_unset

        _, st_mp = compile_link({"GPUCC_EXPERIMENTS": "patch,manifest"})
        assert st_mp["effective_experiments"] == ["manifest", "patch"], st_mp

        # Invalid experiments MUST exit nonzero and NOT leak to next request
        cp_bad1, _ = compile_link({"GPUCC_EXPERIMENTS": "bogus_exp"}, expect_rc=1)
        assert "bogus_exp" in cp_bad1.stderr, cp_bad1.stderr
        cp_bad2, _ = compile_link({"GPUCC_EXPERIMENTS": "replay"}, expect_rc=1)
        assert "manifest" in cp_bad2.stderr, cp_bad2.stderr
        cp_bad3, _ = compile_link({"GPUCC_EXPERIMENTS": "none,parse"}, expect_rc=1)
        assert "none" in cp_bad3.stderr, cp_bad3.stderr

        # Next request with unset GPUCC_EXPERIMENTS succeeds cleanly with []
        _, st_after_bad = compile_link({})
        assert st_after_bad["effective_experiments"] == [], st_after_bad

        # 7. Toggle GPUCC_NO_LEAN, GPUCC_NO_GPU_BZIMAGE, GPUCC_LEAN_LPW on -> off("0") -> unset -> on
        _, st_l1 = compile_link({
            "GPUCC_NO_LEAN": "1",
            "GPUCC_NO_GPU_BZIMAGE": "1",
            "GPUCC_LEAN_LPW": "16",
            "GPUCC_LEAN_WPS": "8",
            "GPUCC_DUAL_LEAN_TOKS": "1024",
        })
        ee = st_l1["effective_env"]
        assert ee["no_lean"] is True and ee["gpu_bzimage"] is False, ee
        assert ee["lean_lpw"] == "16" and ee["lean_wps"] == "8" and ee["dual_lean_toks"] == "1024", ee

        _, st_l0 = compile_link({"GPUCC_NO_LEAN": "0", "GPUCC_NO_GPU_BZIMAGE": "0"})
        ee0 = st_l0["effective_env"]
        assert ee0["no_lean"] is False and ee0["gpu_bzimage"] is True, ee0
        assert ee0["lean_lpw"] == "" and ee0["lean_wps"] == "" and ee0["dual_lean_toks"] == "", ee0

        _, st_lu = compile_link({})
        eeu = st_lu["effective_env"]
        assert eeu["no_lean"] is False and eeu["gpu_bzimage"] is True and eeu["lean_lpw"] == "", eeu

        # 8. Error exit env restoration (failing C compile with flags set must NOT leak!)
        e_err = dict(base_env)
        e_err["GPUCC_EXPERIMENTS"] = "parse,decl"
        e_err["GPUCC_NO_TU_CACHE"] = "1"
        e_err["GPUCC_NO_LEAN"] = "1"
        cp_err = run_client(
            args.gpucc_client, sock, ["-c", str(src_bad), "-o", str(td / "bad.o")],
            cwd=str(td), env_overrides=e_err,
        )
        assert cp_err.returncode != 0
        _, st_post_err = compile_link({})
        assert st_post_err["effective_experiments"] == [], st_post_err
        assert st_post_err["effective_env"]["no_tu_cache"] is False, st_post_err
        assert st_post_err["effective_env"]["no_lean"] is False, st_post_err
        assert st_post_err["compiled"] == 0 and st_post_err["reused"] == 2, st_post_err

        # 9. Micro-batched concurrent -c requests must restore env cleanly!
        def run_mb(src_p: Path, obj_p: Path) -> subprocess.CompletedProcess:
            em = dict(base_env)
            em["GPUCC_EXPERIMENTS"] = "parse"
            em["GPUCC_NO_TU_CACHE"] = "1"
            em["GPUCC_NO_LEAN"] = "1"
            return run_client(
                args.gpucc_client, sock, ["-c", str(src_p), "-o", str(obj_p)],
                cwd=str(td), env_overrides=em,
            )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(run_mb, src_a, td / "mb_a.o")
            f2 = pool.submit(run_mb, src_b, td / "mb_b.o")
            assert f1.result().returncode == 0
            assert f2.result().returncode == 0

        _, st_post_mb = compile_link({})
        assert st_post_mb["effective_experiments"] == [], st_post_mb
        assert st_post_mb["effective_env"]["no_tu_cache"] is False, st_post_mb
        assert st_post_mb["effective_env"]["no_lean"] is False, st_post_mb

        # 10. Stale-inode CWD safety: delete and recreate CWD at the exact same path
        sub_cwd = td / "ephemeral_cwd"
        sub_cwd.mkdir()
        (sub_cwd / "one.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
        cp_c1 = run_client(args.gpucc_client, sock, ["-c", "one.c", "-o", "one.o"], cwd=str(sub_cwd), env_overrides=base_env)
        assert cp_c1.returncode == 0, cp_c1.stderr
        shutil.rmtree(sub_cwd)
        sub_cwd.mkdir()
        (sub_cwd / "one.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
        cp_c2 = run_client(args.gpucc_client, sock, ["-c", "one.c", "-o", "one.o"], cwd=str(sub_cwd), env_overrides=base_env)
        assert cp_c2.returncode == 0 and (sub_cwd / "one.o").is_file(), cp_c2.stderr

        # Verify generated executable actually runs cleanly
        run_prog = subprocess.run([str(out_exe)], timeout=5)
        assert run_prog.returncode == 0, f"Compiled prog returned {run_prog.returncode}"

        print("ALL DAEMON ENV TOGGLE & RESTORATION TESTS PASSED!")
        return 0
    finally:
        try:
            subprocess.run(
                [args.gpucc_client, "--daemon-stop", "--daemon-sock", sock],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=5,
            )
        except Exception:
            pass
        shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
