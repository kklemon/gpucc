#!/usr/bin/env python3
"""
Fast CPU self-tests for scripts/bench_kernel_link.py and scripts/bench_edit_scenarios.py.

Uses a real executable fake compiler script that emits minimal valid ELF64
vmlinux images (verified by readelf -h -l -W) so the real harness paths execute
end-to-end with zero GPU usage.
"""

import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Dict
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import bench_edit_scenarios as edit_mod
import bench_kernel_link as bkl


def make_minimal_valid_vmlinux_bytes(payload_tag: bytes) -> bytes:
    """Create a tiny valid ELF64 ET_EXEC EM_X86_64 vmlinux passing readelf -h -l."""
    vaddr = 0xFFFFFFFF81000000
    paddr = 0x01000000
    p_offset = 0x1000
    code = b"\x90" * 16 + payload_tag + b"\xc3"
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,          # ET_EXEC
        62,         # EM_X86_64
        1,          # EV_CURRENT
        vaddr,      # e_entry
        64,         # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        1,          # e_phnum
        64,         # e_shentsize
        0,          # e_shnum
        0,          # e_shstrndx
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,          # PT_LOAD
        5,          # PF_R | PF_X
        p_offset,
        vaddr,
        paddr,
        len(code),
        len(code),
        0x1000,
    )
    pad = b"\x00" * (p_offset - len(ehdr) - len(phdr))
    return ehdr + phdr + pad + code


FAKE_COMPILER_PY = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import hashlib, json, os, struct, sys, time
    from pathlib import Path

    if "--daemon-stop" in sys.argv:
        sys.exit(0)

    state_file = Path(os.environ["FAKE_STATE_FILE"])
    if state_file.exists():
        st = json.loads(state_file.read_text())
    else:
        st = {"calls": 0}
    st["calls"] += 1
    call_no = st["calls"]
    state_file.write_text(json.dumps(st))

    mode = os.environ.get("FAKE_MODE", "normal")
    out_vmlinux = None
    out_bz = None
    rsp_file = None
    argv = sys.argv[1:]
    i = 0
    while i < len(argv):
        if argv[i] == "-o" and i + 1 < len(argv):
            out_vmlinux = Path(argv[i + 1])
            i += 2
        elif argv[i] == "--emit-bzimage" and i + 1 < len(argv):
            out_bz = Path(argv[i + 1])
            i += 2
        elif argv[i].startswith("@"):
            rsp_file = Path(argv[i][1:])
            i += 1
        else:
            i += 1

    inputs = [l.strip() for l in rsp_file.read_text().splitlines() if l.strip()] if rsp_file else []
    c_inputs = [p for p in inputs if p.endswith(".c")]
    requested = len(c_inputs)

    # Check for intentional syntax error in C inputs (repair scenario)
    for cp in c_inputs:
        txt = Path(cp).read_text(encoding="utf-8", errors="ignore")
        if "__gpucc_intentional_syntax_error" in txt:
            sys.stderr.write(f"{cp}: error: syntax error near '__gpucc_intentional_syntax_error'\\n")
            if mode == "repair_publish_on_error" and out_vmlinux and out_bz:
                out_vmlinux.write_bytes(b"corrupt")
                out_bz.write_bytes(b"corrupt")
            sys.exit(1)

    if mode == "fail_midway" and call_no == 3:
        sys.stderr.write("fake compiler: injected failure on call 3\\n")
        sys.exit(2)

    if mode == "timeout" and call_no == 2:
        time.sleep(5.0)

    # Control timings so warmup is slow, sample 2 is fastest (best), sample 1/3 slower
    delay_ms_map = json.loads(os.environ.get("FAKE_DELAYS_MS", "{}"))
    d_ms = float(delay_ms_map.get(str(call_no), 1.0))
    if d_ms > 0:
        time.sleep(d_ms / 1000.0)

    # Hash C input contents to reflect real edits
    h = hashlib.sha256()
    for cp in c_inputs:
        h.update(Path(cp).read_bytes())
    # Also include edited headers if present
    src_root = Path(os.getcwd())
    for rel_h in ("include/linux/utsname.h", "include/generated/utsversion.h"):
        hp = src_root / rel_h
        if hp.is_file():
            h.update(hp.read_bytes())
    content_hash = h.hexdigest()[:16]

    def make_elf(tag: bytes) -> bytes:
        vaddr = 0xFFFFFFFF81000000
        paddr = 0x01000000
        p_offset = 0x1000
        code = b"\\x90" * 16 + tag + b"\\xc3"
        ehdr = struct.pack(
            "<16sHHIQQQIHHHHHH",
            b"\\x7fELF\\x02\\x01\\x01" + b"\\x00" * 9,
            2, 62, 1, vaddr, 64, 0, 0, 64, 56, 1, 64, 0, 0,
        )
        phdr = struct.pack("<IIQQQQQQ", 1, 5, p_offset, vaddr, paddr, len(code), len(code), 0x1000)
        return ehdr + phdr + b"\\x00" * (p_offset - len(ehdr) - len(phdr)) + code

    tag_bytes = b"STALE_CONST" if mode == "stale_edit" else content_hash.encode("ascii")

    if out_vmlinux and mode != "skip_vmlinux":
        out_vmlinux.write_bytes(make_elf(tag_bytes))
    if out_bz and mode != "skip_bzimage":
        out_bz.write_bytes(b"BZFAKE:" + tag_bytes)

    no_tu = os.environ.get("GPUCC_NO_TU_CACHE", "") not in ("", "0", "false", "off", "no")
    raw_exp = os.environ.get("GPUCC_EXPERIMENTS", "").strip()
    if not raw_exp or raw_exp == "none":
        eff_exp = []
    else:
        eff_exp = [x.strip() for x in raw_exp.split(",") if x.strip()]
    if mode == "ignore_experiments":
        eff_exp = []

    if mode == "wrong_path_full_reuse":
        compiled, reused, dirty, link_mode, link_execs = 0, requested, 0, "full", 1
    elif mode == "wrong_path_objects_compiled":
        compiled, reused, dirty, link_mode, link_execs = requested, 0, requested, "full", 1
    elif mode == "edit_normal":
        compiled, reused, dirty, link_mode, link_execs = 1, max(0, requested - 1), 1, "full", 1
    elif no_tu:
        compiled, reused, dirty, link_mode, link_execs = requested, 0, requested, "full", 1
    else:
        compiled, reused, dirty, link_mode, link_execs = 0, requested, 0, "full", 1

    pp = 0 if ("manifest" in eff_exp and compiled == 0 and mode != "manifest_still_pp") else requested
    pp_visits = pp
    if "replay" in eff_exp and compiled == 0 and mode != "replay_still_links":
        link_mode = "replay"
        link_execs = 0

    # Emit distinct profile per call; warmup call 1 has distinctive ParseIR=9999.99ms
    parse_ir_ms = 9999.99 if call_no == 1 else (10.0 + call_no * 3.5 if compiled > 0 else 0.0)
    link_ms = 5.0 + call_no * 0.5
    sys.stdout.write(
        f"[gpucc profile] Arch=D TUs={requested} Waves=1 Funcs=10 Tokens=1000 PP=0.10MB Code=1.0KB [Daemon]\\n"
        f"  HostVFS+H2D=0.50ms | PP=1.00ms | Decl=2.00ms | ParseIR={parse_ir_ms:.2f}ms | Link={link_ms:.2f}ms\\n"
        f"  GPU_Total={parse_ir_ms + 3.0:.2f}ms | Wall_Total={parse_ir_ms + link_ms + 3.5:.2f}ms\\n"
    )
    if mode != "omit_stats":
        stats = {
            "requested": requested,
            "dirty": dirty,
            "preprocessed": pp,
            "pp_visits": pp_visits,
            "compiled": compiled,
            "reused": reused,
            "restored_disk": 0,
            "non_c_objs": 0,
            "link_mode": link_mode,
            "link_executions": link_execs,
            "waves": 1,
            "daemon": True,
            "effective_experiments": eff_exp,
            "experiments_spec": ",".join(eff_exp) if eff_exp else "none",
            "fallbacks": [],
            "h2d_bytes": 0,
            "d2h_bytes": 0,
        }
        sys.stdout.write("[gpucc stats] " + json.dumps(stats) + "\\n")
    sys.stderr.write(f"[FAKE-STDERR] call={call_no} mode={mode}\\n")
    """
)


def create_fake_kernel_fixture(root: Path) -> Dict[str, Any]:
    """Create a tiny self-contained synthetic kernel tree for CPU harness unit tests."""
    src = root / "linux-src"
    ref = root / "linux-ref"
    (src / "init").mkdir(parents=True)
    (src / "include" / "linux").mkdir(parents=True)
    (src / "include" / "generated").mkdir(parents=True)
    (src / "arch" / "x86" / "kernel").mkdir(parents=True)
    (src / "arch" / "x86" / "include").mkdir(parents=True)
    (src / "arch" / "x86" / "boot").mkdir(parents=True)
    ref.mkdir(parents=True)

    (src / "init" / "version.c").write_text(
        textwrap.dedent(
            """\
            #include <linux/utsname.h>
            #include <generated/utsversion.h>
            static int early_hostname(char *arg)
            {
            \tsize_t bufsize = 64;
            \tsize_t maxlen  = bufsize - 1;
            \tssize_t arglen;

            \targlen = strscpy(init_uts_ns.name.nodename, arg, bufsize);
            \tif (arglen < 0) {
            \t\tpr_warn("hostname parameter exceeds %zd characters and will be truncated",
            \t\t\tmaxlen);
            \t}
            \treturn 0;
            }
            early_param("hostname", early_hostname);
            """
        ),
        encoding="utf-8",
    )
    (src / "init" / "main.c").write_text("int kernel_main(void) { return 0; }\n", encoding="utf-8")
    (src / "include" / "linux" / "utsname.h").write_text(
        textwrap.dedent(
            """\
            #ifndef _LINUX_UTSNAME_H
            #define _LINUX_UTSNAME_H
            static inline struct new_utsname *init_utsname(void)
            {
            \treturn &init_uts_ns.name;
            }
            #endif
            """
        ),
        encoding="utf-8",
    )
    (src / "include" / "generated" / "utsversion.h").write_text(
        '#define UTS_VERSION "#2 Tue Dec 29 13:54:40 UTC 2026"\n',
        encoding="utf-8",
    )
    (src / "arch" / "x86" / "kernel" / "vmlinux.lds").write_text("SECTIONS { . = 0; }\n", encoding="utf-8")
    (src / "arch" / "x86" / "boot" / "setup.bin").write_bytes(b"SETUP")

    cfiles_list = root / "cfiles.txt"
    cfiles_list.write_text(f"{src / 'init' / 'version.c'}\n{src / 'init' / 'main.c'}\n", encoding="utf-8")

    return {
        "kind": "kernel",
        "label": "Synthetic 2-TU Kernel Fixture",
        "src_root": str(src),
        "ref_dir": str(ref),
        "cfiles_list": str(cfiles_list),
        "lds_path": str(src / "arch/x86/kernel/vmlinux.lds"),
        "initrd": str(root / "initrd.cpio.gz"),
        "smp": 1,
        "mem_mb": 256,
        "qemu_timeout": 5,
        "require_net_ping": False,
        "kallsyms_flag": "--all-symbols",
        "batch_size": 16,
        "gpu_flags": [
            f"-I{src}/include",
            f"-I{src}/arch/x86/include",
            "-include", f"{src}/include/generated/utsversion.h",
        ],
    }


class BenchHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        # Must live on an exec-enabled filesystem (/tmp, NOT /dev/shm) for fake script execution
        self.tmp = Path(tempfile.mkdtemp(prefix="gpucc_harness_test_", dir="/tmp"))
        self.fake_bin = self.tmp / "fake_gpucc.py"
        self.fake_bin.write_text(FAKE_COMPILER_PY, encoding="utf-8")
        self.fake_bin.chmod(0o755)
        self.fixture_dir = self.tmp / "fixture"
        self.spec = create_fake_kernel_fixture(self.fixture_dir)
        self.saved_env = dict(os.environ)

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self.saved_env)
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run_bench(self, scenario: str, fake_mode: str = "normal", repeats: int = 3,
                   check_path: bool = True, max_median_ms=None, extra_env=None,
                   save_stderr: bool = False, cmd_timeout: float = 30.0):
        state_file = self.tmp / f"state_{scenario}_{fake_mode}_{os.urandom(3).hex()}.json"
        work = self.tmp / f"work_{scenario}_{fake_mode}_{os.urandom(3).hex()}"
        work.mkdir(parents=True, exist_ok=True)
        eroot = self.tmp / f"edit_{scenario}_{fake_mode}_{os.urandom(3).hex()}"

        os.environ["FAKE_STATE_FILE"] = str(state_file)
        os.environ["FAKE_MODE"] = fake_mode
        os.environ.pop("GPUCC_EXPERIMENTS", None)
        os.environ.pop("GPUCC_NO_TU_CACHE", None)
        os.environ.pop("GPUCC_TRACE", None)
        os.environ.pop("FAKE_DELAYS_MS", None)
        if extra_env:
            for k, v in extra_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        return bkl.bench_kernel(
            target="linux_boot_695",
            spec=self.spec,
            mode="gpu-single-cmd",
            workdir=work,
            gpucc_bin=str(self.fake_bin),
            client_bin=str(self.fake_bin),
            sock=str(work / "fake.sock"),
            repeats=repeats,
            jobs=1,
            warm_only=True,
            skip_qemu=True,
            budget_ms=500.0,
            dry_run=False,
            scenario=scenario,
            check_path=check_path,
            max_median_ms=max_median_ms,
            save_stderr=save_stderr,
            stderr_dir=work / "stderr",
            edit_root=eroot,
            cmd_timeout=cmd_timeout,
        )

    def test_nearest_rank_p95_and_ties(self) -> None:
        self.assertAlmostEqual(bkl.nearest_rank_p95([10.0]), 10.0)
        self.assertAlmostEqual(bkl.nearest_rank_p95([10.0, 20.0]), 20.0)
        self.assertAlmostEqual(bkl.nearest_rank_p95([1, 2, 3, 4, 5]), 5)
        vals20 = list(range(1, 21))
        self.assertEqual(bkl.nearest_rank_p95(vals20), 19)  # ceil(0.95*20)=19 -> index 18 -> 19
        vals21 = list(range(1, 22))
        self.assertEqual(bkl.nearest_rank_p95(vals21), 20)  # ceil(0.95*21)=20 -> index 19 -> 20

        # Tie-breaking for best_profile: earliest sample_id wins
        recs = [
            {"sample_id": 1, "wall_ms": 12.0, "profile": {"ParseIR": 4.0}},
            {"sample_id": 2, "wall_ms": 10.0, "profile": {"ParseIR": 2.0}},
            {"sample_id": 3, "wall_ms": 10.0, "profile": {"ParseIR": 9.0}},
        ]
        s = bkl.summarize_times([12.0, 10.0, 10.0], recs)
        self.assertEqual(s["best_sample_id"], 2)
        self.assertEqual(s["best_profile"]["ParseIR"], 2.0)
        self.assertEqual(s["best_ms"], 10.0)
        self.assertEqual(s["median_ms"], 10.0)
        self.assertEqual(s["p95_ms"], 12.0)

    def test_per_sample_distinct_profiles_and_warmup_exclusion(self) -> None:
        # Call 1 = warmup (ParseIR=9999.99, delay 30ms); Call 2 = sample 1 (delay 25ms);
        # Call 3 = sample 2 (delay 1ms -> fastest!); Call 4 = sample 3 (delay 25ms)
        delays = json.dumps({"1": 30, "2": 25, "3": 1, "4": 25})
        r = self._run_bench(
            scenario="full",
            repeats=3,
            save_stderr=True,
            extra_env={"FAKE_DELAYS_MS": delays},
        )
        self.assertTrue(r["ok"], r)
        # Backwards-compatible keys preserved
        for k in ("best_ms", "median_ms", "p95_ms", "samples_ms", "samples", "best_profile"):
            self.assertIn(k, r["warm"])
        self.assertIn("profile", r)
        self.assertIn("best_profile", r)
        self.assertIn("budget_pass", r)
        self.assertIn("repro", r)
        self.assertEqual(len(r["warm"]["samples"]), 3)

        # Warmup ParseIR=9999.99 MUST NOT leak into timed samples
        parse_vals = [s["profile"]["ParseIR"] for s in r["warm"]["samples"]]
        self.assertNotIn(9999.99, parse_vals)
        # Every sample has a distinct profile
        self.assertEqual(len(set(parse_vals)), 3)
        # Sample 2 (call 3, ParseIR=10+3*3.5=20.5) was fastest -> best_profile matches sample 2!
        self.assertEqual(r["warm"]["best_sample_id"], 2)
        self.assertAlmostEqual(r["best_profile"]["ParseIR"], 20.5, places=2)
        # Output sizes, SHA-256, and stderr files present per sample
        for s in r["warm"]["samples"]:
            self.assertGreater(s["vmlinux_bytes"], 0)
            self.assertEqual(len(s["vmlinux_sha256"]), 64)
            self.assertTrue(s["vmlinux_elf_ok"])
            self.assertTrue(Path(s["stderr_file"]).is_file())

    def test_midway_failure_and_timeout(self) -> None:
        r_fail = self._run_bench(scenario="full", fake_mode="fail_midway", repeats=3)
        self.assertFalse(r_fail["ok"])
        self.assertIn("failed", r_fail["error"])
        # Failure record preserved in report
        self.assertEqual(r_fail["warm"]["samples"][-1]["exit_code"], 2)

        r_to = self._run_bench(scenario="full", fake_mode="timeout", repeats=2, cmd_timeout=0.4)
        self.assertFalse(r_to["ok"])
        self.assertTrue(r_to["warm"]["samples"][-1]["timed_out"])

    def test_missing_output_and_wrong_path_rejected(self) -> None:
        r_miss = self._run_bench(scenario="full", fake_mode="skip_bzimage", repeats=2)
        self.assertFalse(r_miss["ok"])
        self.assertFalse(r_miss["path_check_ok"])
        self.assertTrue(any("missing output bzImage" in e for e in r_miss["path_check_errors"]))

        r_nostats = self._run_bench(scenario="full", fake_mode="omit_stats", repeats=2)
        self.assertFalse(r_nostats["ok"])
        self.assertTrue(any("missing [gpucc stats]" in e for e in r_nostats["path_check_errors"]))

        # full with reused > 0 must fail --check-path
        r_wrong_full = self._run_bench(scenario="full", fake_mode="wrong_path_full_reuse", repeats=2)
        self.assertFalse(r_wrong_full["ok"])
        self.assertTrue(any("compiled==requested" in e for e in r_wrong_full["path_check_errors"]))

        # objects with compiled > 0 must fail --check-path
        r_wrong_obj = self._run_bench(scenario="objects", fake_mode="wrong_path_objects_compiled", repeats=2)
        self.assertFalse(r_wrong_obj["ok"])
        self.assertTrue(any("compiled==0" in e for e in r_wrong_obj["path_check_errors"]))

        # objects + manifest when PP still ran must fail --check-path
        r_man_pp = self._run_bench(
            scenario="objects",
            fake_mode="manifest_still_pp",
            repeats=2,
            extra_env={"GPUCC_EXPERIMENTS": "manifest"},
        )
        self.assertFalse(r_man_pp["ok"])
        self.assertTrue(any("preprocessed==0" in e for e in r_man_pp["path_check_errors"]))

        # unchanged + manifest,replay when link still ran must fail --check-path
        r_rep_lnk = self._run_bench(
            scenario="unchanged",
            fake_mode="replay_still_links",
            repeats=2,
            extra_env={"GPUCC_EXPERIMENTS": "manifest,replay"},
        )
        self.assertFalse(r_rep_lnk["ok"])
        self.assertTrue(any("link_mode=='replay'" in e for e in r_rep_lnk["path_check_errors"]))

        # Silently ignored GPUCC_EXPERIMENTS must fail --check-path
        r_ign = self._run_bench(
            scenario="full",
            fake_mode="ignore_experiments",
            repeats=2,
            extra_env={"GPUCC_EXPERIMENTS": "parse"},
        )
        self.assertFalse(r_ign["ok"])
        self.assertTrue(any("effective_experiments" in e for e in r_ign["path_check_errors"]))

    def test_max_median_ms_budget_failure(self) -> None:
        r = self._run_bench(scenario="objects", repeats=3, max_median_ms=0.001)
        self.assertFalse(r["ok"])
        self.assertFalse(r["median_budget_pass"])
        self.assertIn("--max-median-ms", r["error"])

    def test_edit_scenarios_stale_detection_and_repair(self) -> None:
        # Real changing edits succeed and restore baseline A byte-for-byte
        for sc in ("leaf", "resize", "header", "config"):
            r = self._run_bench(scenario=sc, fake_mode="edit_normal", repeats=2)
            self.assertTrue(r["ok"], f"{sc} failed: {r}")
            self.assertTrue(r["edit"]["restore_check_ok"])
            s1, s2 = r["warm"]["samples"]
            self.assertNotEqual(s1["vmlinux_sha256"], s2["vmlinux_sha256"])
            self.assertNotEqual(s1["vmlinux_sha256"], r["edit"]["baseline_a_hashes"]["vmlinux_sha256"])

        # Stale output during edit MUST fail --check-path
        r_stale = self._run_bench(scenario="leaf", fake_mode="stale_edit", repeats=2)
        self.assertFalse(r_stale["ok"])
        self.assertTrue(any("SHA-256 unchanged" in e for e in r_stale["path_check_errors"]))

        # Repair passes when invalid step fails with no artifact and restore matches A
        r_rep = self._run_bench(scenario="repair", fake_mode="edit_normal", repeats=2)
        self.assertTrue(r_rep["ok"], r_rep)
        self.assertTrue(r_rep["edit"]["restore_check_ok"])
        self.assertNotEqual(r_rep["warm"]["samples"][0]["invalid_step"]["exit_code"], 0)
        self.assertFalse(r_rep["warm"]["samples"][0]["invalid_step"]["published_vmlinux"])

        # Repair MUST fail if invalid step publishes stale/corrupt output
        r_rep_bad = self._run_bench(scenario="repair", fake_mode="repair_publish_on_error", repeats=1)
        self.assertFalse(r_rep_bad["ok"])
        self.assertTrue(any("published stale/failed artifact" in e for e in r_rep_bad["path_check_errors"]))

    def test_edit_isolation_rejects_symlinks_and_hardlinks(self) -> None:
        orig = self.tmp / "orig.c"
        orig.write_text("int x = 1;\n", encoding="utf-8")
        sym = self.tmp / "sym.c"
        os.symlink(orig, sym)
        with self.assertRaises(RuntimeError):
            edit_mod.assert_isolated_writable_file(sym, orig)

        hl = self.tmp / "hardlink.c"
        os.link(orig, hl)
        with self.assertRaises(RuntimeError):
            edit_mod.assert_isolated_writable_file(hl, orig)

    def test_experiments_parser_parity(self) -> None:
        ok, exps, _ = bkl.parse_experiments_spec(None)
        self.assertTrue(ok and exps == [])
        ok, exps, _ = bkl.parse_experiments_spec("none")
        self.assertTrue(ok and exps == [])
        ok, exps, _ = bkl.parse_experiments_spec("decl,parse")
        self.assertTrue(ok and exps == ["parse", "decl"])
        ok, _, _ = bkl.parse_experiments_spec("none,parse")
        self.assertFalse(ok)
        ok, _, _ = bkl.parse_experiments_spec("replay")
        self.assertFalse(ok)
        ok, _, _ = bkl.parse_experiments_spec("patch")
        self.assertFalse(ok)
        ok, _, _ = bkl.parse_experiments_spec("does_not_exist")
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
