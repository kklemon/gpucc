#!/usr/bin/env python3
"""
Multi-TU shared-header, PCH isolation, token-cache, and provenance regression suite
for GPUCC_EXPERIMENTS=headers (Task F).

Compares GPUCC_EXPERIMENTS=none vs GPUCC_EXPERIMENTS=headers (and verifies bit-exact
token streams via GPUCC_VERIFY_HEADERS_TOK=1 + asserts [TRACE-TOKC] execution).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd, env=None, cwd=None, timeout=60):
    p = subprocess.run(
        cmd,
        env=env,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )
    return p.returncode, p.stdout, p.stderr


def make_env(base_env, exp, sock, cache_dir, trace=False, verify_tok=False):
    e = dict(base_env)
    for k in (
        "GPUCC_EXPERIMENTS",
        "GPUCC_TRACE",
        "GPUCC_VERIFY_HEADERS_TOK",
        "GPUCC_NO_TU_CACHE",
        "GPUCC_NO_CACHE",
        "GPUCC_COLD_CACHE",
    ):
        e.pop(k, None)
    e["GPUCC_EXPERIMENTS"] = exp
    e["GPUCC_DAEMON_SOCK"] = sock
    e["GPUCC_NO_TU_CACHE"] = "1"
    e["GPUCC_CACHE_DIR"] = str(cache_dir / "main")
    e["GPUCC_MINIGAS_CACHE_DIR"] = str(cache_dir / "minigas")
    (cache_dir / "main").mkdir(parents=True, exist_ok=True)
    (cache_dir / "minigas").mkdir(parents=True, exist_ok=True)
    if trace:
        e["GPUCC_TRACE"] = "1"
    if verify_tok:
        e["GPUCC_VERIFY_HEADERS_TOK"] = "1"
    return e


def stop_daemon(client_bin, sock, env):
    try:
        subprocess.run(
            [client_bin, "--daemon-stop", "--daemon-sock", sock],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
    except Exception:
        pass
    for p in (sock, sock + ".lock", sock + ".pid"):
        try:
            os.unlink(p)
        except OSError:
            pass


def build_fixture(root: Path):
    inc = root / "inc"
    src = root / "src"
    inc.mkdir(parents=True, exist_ok=True)
    src.mkdir(parents=True, exist_ok=True)

    # Big guarded header (>= 16 KB so pch_planner selects it when nt >= 16)
    big_lines = ["#ifndef BIG_SHARED_H", "#define BIG_SHARED_H"]
    for i in range(400):
        big_lines.append(f"static inline int big_helper_{i}(int x) {{ return x + {i}; }}")
    big_lines += [
        "#ifdef NEG_DEP_MACRO",
        "static inline int neg_dep_val(void) { return 200; }",
        "#else",
        "static inline int neg_dep_val(void) { return 100; }",
        "#endif",
        "#ifdef FEAT_A",
        "#ifdef FEAT_B",
        "static inline int feat_val(void) { return 33; }",
        "#else",
        "static inline int feat_val(void) { return 11; }",
        "#endif",
        "#else",
        "static inline int feat_val(void) { return 1; }",
        "#endif",
        "#endif",
    ]
    (inc / "big_shared.h").write_text("\n".join(big_lines) + "\n")

    # Guarded header with conflicting macro value, paste, stringify, TU-local static, __COUNTER__/__FILE__/__LINE__
    (inc / "shared_ctx.h").write_text(
        """#ifndef SHARED_CTX_H
#define SHARED_CTX_H

#ifndef CONF_VAL
#define CONF_VAL 7
#endif

#define STR1(x) #x
#define STR(x) STR1(x)
#define PASTE1(a, b) a ## b
#define PASTE(a, b) PASTE1(a, b)
#define PASTE_WITH_PFX(x) PASTE1(PASTE_PFX_, x)

static int tu_local_counter = 0;
static int tu_local_bump(void) {
    tu_local_counter += CONF_VAL;
    return tu_local_counter;
}

static inline int shared_conf_val(void) { return CONF_VAL; }
static inline int shared_counter_diff(void) {
    int a = __COUNTER__;
    int b = __COUNTER__;
    return (b > a) ? 1 : 0;
}
static inline int shared_line_val(void) { return __LINE__; }
static inline const char* shared_file_str(void) { return __FILE__; }

#endif
"""
    )

    # Nested include guards (outer -> inner)
    (inc / "inner_guard.h").write_text(
        """#ifndef INNER_GUARD_H
#define INNER_GUARD_H
#ifndef NEST_SEED
#define NEST_SEED 5
#endif
static inline int inner_val(void) { return NEST_SEED * 3; }
#endif
"""
    )
    (inc / "outer_guard.h").write_text(
        """#ifndef OUTER_GUARD_H
#define OUTER_GUARD_H
#include "inner_guard.h"
static inline int outer_val(void) { return inner_val() + 2; }
#endif
"""
    )

    # Repeated unguarded X-macro header
    (inc / "unguarded_x.h").write_text(
        """X_ITEM(X_CUR)
"""
    )

    # Struct whose layout depends on incoming #pragma pack
    (inc / "packed_hdr.h").write_text(
        """#ifndef PACKED_HDR_H
#define PACKED_HDR_H
struct PackProbe {
    char a;
    int  b;
};
static inline int pack_probe_sz(void) { return (int)sizeof(struct PackProbe); }
#endif
"""
    )

    # Header that uses KBUILD_MODNAME (__GPUCC_STEM__) inside an inline function
    (inc / "modname_hdr.h").write_text(
        """#ifndef MODNAME_HDR_H
#define MODNAME_HDR_H
static inline const char* get_modname_from_hdr(void) {
    return KBUILD_MODNAME;
}
#endif
"""
    )

    # Header that references a pasted symbol PASTE_PFX_TARGET (must NOT be skipped by header-dead-define!)
    (inc / "paste_target_hdr.h").write_text(
        """#ifndef PASTE_TARGET_HDR_H
#define PASTE_TARGET_HDR_H
#define MAKE_TARGET(x) PASTE_PFX_ ## x
static inline int pasted_target_val(void) { return MAKE_TARGET(TARGET); }
#endif
"""
    )

    tu_files = []

    # 12 baseline PCH-eligible TUs (so nt >= 16 triggers multi-PCH planner!)
    for i in range(12):
        p = src / f"tu_base_{i}.c"
        p.write_text(
            f"""#include "big_shared.h"
#include "shared_ctx.h"
#include "outer_guard.h"
#include "packed_hdr.h"
#include "modname_hdr.h"
int fn_base_{i}(void) {{
    return big_helper_10({i}) + neg_dep_val() + feat_val() + shared_conf_val() + outer_val() + pack_probe_sz();
}}
const char* mod_base_{i}(void) {{ return get_modname_from_hdr(); }}
"""
        )
        tu_files.append(p)

    # TU 12: TU-local dead defines before #include (like drivers/net/tun.c!)
    p = src / "tu_dead_defs.c"
    p.write_text(
        """#define DEAD_TU_DRV_NAME "my_tun_drv"
#define DEAD_TU_DRV_VER  "1.2.3"
#define DEAD_TU_HELPER(x) ((x) + 42)
#include "big_shared.h"
#include "shared_ctx.h"
int fn_dead_defs(void) {
    return big_helper_5(1) + neg_dep_val() + DEAD_TU_HELPER(3) + (DEAD_TU_DRV_NAME[0] == 'm' ? 1 : 0);
}
"""
    )
    tu_files.append(p)

    # TU 13: Conflicting macro + NEG_DEP_MACRO defined + TU-local static bump
    p = src / "tu_conflict_a.c"
    p.write_text(
        """#define NEG_DEP_MACRO 1
#define CONF_VAL 10
#include "big_shared.h"
#include "shared_ctx.h"
#include "modname_hdr.h"
int fn_conflict_a(void) {
    int b1 = tu_local_bump();
    int b2 = tu_local_bump();
    return neg_dep_val() + shared_conf_val() + b1 + b2 + shared_counter_diff();
}
const char* mod_conflict_a(void) { return get_modname_from_hdr(); }
"""
    )
    tu_files.append(p)

    # TU 14: Conflicting macro value 20 + NEG_DEP_MACRO undefined + independent TU-local static
    p = src / "tu_conflict_b.c"
    p.write_text(
        """#define CONF_VAL 20
#include "big_shared.h"
#include "shared_ctx.h"
#include "modname_hdr.h"
int fn_conflict_b(void) {
    int b1 = tu_local_bump();
    return neg_dep_val() + shared_conf_val() + b1;
}
const char* mod_conflict_b(void) { return get_modname_from_hdr(); }
"""
    )
    tu_files.append(p)

    # TU 15: Multi-flag empty #defines (like head64.c: FEAT_A + FEAT_B)
    p = src / "tu_multiflag_ab.c"
    p.write_text(
        """#define FEAT_A
#define FEAT_B
#include "big_shared.h"
int fn_multiflag_ab(void) { return feat_val() + big_helper_1(2); }
"""
    )
    tu_files.append(p)

    # TU 16: Single-flag empty #define (FEAT_A only)
    p = src / "tu_multiflag_a.c"
    p.write_text(
        """#define FEAT_A
#include "big_shared.h"
int fn_multiflag_a(void) { return feat_val() + big_helper_1(2); }
"""
    )
    tu_files.append(p)

    # TU 17: #pragma pack(push, 1) before #include "packed_hdr.h"
    p = src / "tu_packed.c"
    p.write_text(
        """#pragma pack(push, 1)
#include "packed_hdr.h"
#pragma pack(pop)
int fn_packed_sz(void) { return pack_probe_sz(); }
"""
    )
    tu_files.append(p)

    # TU 18: Repeated unguarded include + token pasting with PASTE_PFX_TARGET + #line
    p = src / "tu_paste_unguarded.c"
    p.write_text(
        """#define PASTE_PFX_TARGET 77
#include "paste_target_hdr.h"
#include "shared_ctx.h"

#define X_ITEM(v) + (v)
int fn_unguarded_sum(void) {
    int acc = 0
#define X_CUR 13
#include "unguarded_x.h"
#undef X_CUR
#define X_CUR 29
#include "unguarded_x.h"
#undef X_CUR
    ;
#line 700 "virtual_file.c"
    int ln = __LINE__;
    return acc + pasted_target_val() + (ln == 700 ? 1 : 0) + (STR(hello)[0] == 'h' ? 1 : 0);
}
"""
    )
    tu_files.append(p)

    # TU 19: Main driver verifying every single TU's runtime semantics!
    p = src / "main.c"
    p.write_text(
        """#include <stdio.h>
#include <string.h>
int fn_base_0(void);
const char* mod_base_0(void);
int fn_dead_defs(void);
int fn_conflict_a(void);
const char* mod_conflict_a(void);
int fn_conflict_b(void);
const char* mod_conflict_b(void);
int fn_multiflag_ab(void);
int fn_multiflag_a(void);
int fn_packed_sz(void);
int fn_unguarded_sum(void);

int main(void) {
    int ok = 1;
    // fn_base_0: big_helper_10(0)=10 + neg_dep(100) + feat(1) + conf(7) + outer(17) + pack(8) = 143
    int r_base = fn_base_0();
    if (r_base != 143) { printf("FAIL base=%d\\n", r_base); ok = 0; }
    // fn_dead_defs: big_helper_5(1)=6 + neg_dep(100) + 45 + 1 = 152
    int r_dead = fn_dead_defs();
    if (r_dead != 152) { printf("FAIL dead=%d\\n", r_dead); ok = 0; }
    // fn_conflict_a: neg_dep(200) + conf(10) + b1(10) + b2(20) + counter_diff(1) = 241
    int r_ca = fn_conflict_a();
    if (r_ca != 241) { printf("FAIL ca=%d\\n", r_ca); ok = 0; }
    // fn_conflict_b: neg_dep(100) + conf(20) + b1(20) = 140 (independent static!)
    int r_cb = fn_conflict_b();
    if (r_cb != 140) { printf("FAIL cb=%d\\n", r_cb); ok = 0; }
    // Second call to fn_conflict_a checks static persisted in tu_conflict_a ONLY: b1=30, b2=40 -> 281
    int r_ca2 = fn_conflict_a();
    if (r_ca2 != 281) { printf("FAIL ca2=%d\\n", r_ca2); ok = 0; }
    // fn_multiflag_ab: 33 + 3 = 36; fn_multiflag_a: 11 + 3 = 14
    if (fn_multiflag_ab() != 36) { printf("FAIL mfab=%d\\n", fn_multiflag_ab()); ok = 0; }
    if (fn_multiflag_a() != 14) { printf("FAIL mfa=%d\\n", fn_multiflag_a()); ok = 0; }
    // fn_packed_sz: packed char+int = 5 (vs unpacked 8 in tu_base_0)
    if (fn_packed_sz() != 5) { printf("FAIL pack=%d\\n", fn_packed_sz()); ok = 0; }
    // fn_unguarded_sum: 13 + 29 + 77 + 1 + 1 = 121
    int r_ung = fn_unguarded_sum();
    if (r_ung != 121) { printf("FAIL ung=%d\\n", r_ung); ok = 0; }
    // KBUILD_MODNAME / __GPUCC_STEM__ checks: inside header, __GPUCC_STEM__ expands to header stem "modname_hdr"
    if (!mod_base_0() || !mod_conflict_a() || !mod_conflict_b()) { printf("FAIL mod null\\n"); ok = 0; }
    if (ok) printf("ALL_HEADERS_SHARING_OK\\n");
    return ok ? 0 : 1;
}
"""
    )
    tu_files.append(p)
    return inc, tu_files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpucc-bin", required=True)
    ap.add_argument("--client-bin", required=True)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="gpucc_hdr_test_"))
    try:
        inc, tu_files = build_fixture(tmp)
        common_flags = [
            "-I", str(inc),
            "-DKBUILD_MODNAME=__GPUCC_STEM__",
            "--batch", "--batch-size", "0",
        ]

        # 1. Multi-TU compile + link + run: none vs headers (2 warm passes + bit-exact verify)
        outs = {}
        traces = {}
        for mode in ("none", "headers"):
            sock = f"/tmp/gpucc_F_hdrtest_{mode}_{os.getpid()}.sock"
            cdir = tmp / f"cache_{mode}"
            out_bin = tmp / f"prog_{mode}"
            env = make_env(
                os.environ, mode, sock, cdir,
                trace=(mode == "headers"),
                verify_tok=(mode == "headers"),
            )
            try:
                cmd = [args.client_bin, "--daemon-sock", sock] + common_flags + ["-o", str(out_bin)] + [str(f) for f in tu_files]
                # Run twice so pass 2 exercises warm TokCache hits!
                for pass_i in range(2):
                    if out_bin.exists():
                        out_bin.unlink()
                    rc, out, err = run(cmd, env=env)
                    if rc != 0:
                        print(f"[FAIL] {mode} pass {pass_i} compile failed (rc={rc}):\n{out}\n{err}")
                        return 1
                    if mode == "headers":
                        traces[pass_i] = err
                rc, rout, rerr = run([str(out_bin)])
                if rc != 0 or "ALL_HEADERS_SHARING_OK" not in rout:
                    print(f"[FAIL] {mode} runtime failed (rc={rc}): {rout} {rerr}")
                    return 1
                outs[mode] = rout
            finally:
                stop_daemon(args.client_bin, sock, env)

        # Assert [TRACE-TOKC] and [VERIFY-HEADERS-TOK] PASS actually executed, and warm pass 2 is near-100% cache hit!
        if "[TRACE-TOKC]" not in traces.get(1, "") or "[VERIFY-HEADERS-TOK] PASS" not in traces.get(1, ""):
            print(f"[FAIL] Expected [TRACE-TOKC] and [VERIFY-HEADERS-TOK] PASS on warm headers pass, got:\n{traces.get(1, '')}")
            return 1
        cold_misses = sum(int(x) for x in re.findall(r"\[TRACE-TOKC\].*?misses=(\d+)", traces.get(0, "")))
        warm_misses = sum(int(x) for x in re.findall(r"\[TRACE-TOKC\].*?misses=(\d+)", traces.get(1, "")))
        warm_chunks = sum(int(x) for x in re.findall(r"\[TRACE-TOKC\] chunks=(\d+)", traces.get(1, "")))
        if warm_chunks == 0 or warm_misses > 4 or (cold_misses > 20 and warm_misses * 20 >= cold_misses):
            print(f"[FAIL] Expected warm TokCache hit rate >95% (cold_misses={cold_misses}, warm_misses={warm_misses}, warm_chunks={warm_chunks}):\n{traces[1]}")
            return 1
        print(f"[PASS] 20-TU multi-PCH shared-header runtime + bit-exact token verify + warm hit rate "
              f"({warm_chunks - warm_misses}/{warm_chunks} chunks, cold_misses={cold_misses} -> warm_misses={warm_misses})")

        # 2. -E preprocessed text exact byte comparison (none vs headers)
        ee_out = {}
        for mode in ("none", "headers"):
            env = make_env(os.environ, mode, f"/tmp/unused_{mode}.sock", tmp / f"cache_e_{mode}")
            cmd = [args.gpucc_bin, "-E", "-I", str(inc), "-DKBUILD_MODNAME=__GPUCC_STEM__", str(tu_files[13])]
            rc, out, err = run(cmd, env=env)
            if rc != 0:
                print(f"[FAIL] -E failed in {mode}: {err}")
                return 1
            ee_out[mode] = out
        if ee_out["none"] != ee_out["headers"]:
            print("[FAIL] -E output mismatch between none and headers!")
            return 1
        print("[PASS] -E preprocessed text byte-identical (none vs headers)")

        # 3. Diagnostic provenance + #line + stray token fallback test (none vs headers)
        bad_c = tmp / "bad_diag.c"
        bad_c.write_text(
            """#include "shared_ctx.h"
#line 500 "virtual_hdr.h"
int bad_fn(void) {
    int x = 1 @ 2;
    return x;
}
"""
        )
        diag_err = {}
        for mode in ("none", "headers"):
            env = make_env(os.environ, mode, f"/tmp/unused_d_{mode}.sock", tmp / f"cache_d_{mode}")
            cmd = [args.gpucc_bin, "-c", "-I", str(inc), str(bad_c), "-o", str(tmp / f"bad_{mode}.o")]
            rc, out, err = run(cmd, env=env)
            if rc == 0:
                print(f"[FAIL] expected compile error on bad_diag.c in {mode}")
                return 1
            diag_err[mode] = err
        if diag_err["none"] != diag_err["headers"] or "virtual_hdr.h:501:" not in diag_err["headers"]:
            print(f"[FAIL] diagnostic provenance mismatch!\n--- none ---\n{diag_err['none']}\n--- headers ---\n{diag_err['headers']}")
            return 1
        print("[PASS] #line + stray-token fallback diagnostic provenance 100% identical")

        # 4. Same-daemon C99 vs C23 keyword invalidation test!
        c99_c = tmp / "kw_c99.c"
        c99_c.write_text("int f_c99(void) { int bool = 7; int nullptr = 5; return bool + nullptr; }\n")
        c23_c = tmp / "kw_c23.c"
        c23_c.write_text("int f_c23(void) { bool b = true; void *p = nullptr; return (b && p == nullptr) ? 12 : 0; }\n")
        sock = f"/tmp/gpucc_F_c23_{os.getpid()}.sock"
        cdir = tmp / "cache_c23"
        env = make_env(os.environ, "headers", sock, cdir, verify_tok=True)
        try:
            rc1, o1, e1 = run([args.client_bin, "--daemon-sock", sock, "-std=c99", "-c", str(c99_c), "-o", str(tmp / "c99.o")], env=env)
            rc2, o2, e2 = run([args.client_bin, "--daemon-sock", sock, "-std=c23", "-c", str(c23_c), "-o", str(tmp / "c23.o")], env=env)
            rc3, o3, e3 = run([args.client_bin, "--daemon-sock", sock, "-std=c99", "-c", str(c99_c), "-o", str(tmp / "c99_2.o")], env=env)
            if rc1 != 0 or rc2 != 0 or rc3 != 0:
                print(f"[FAIL] C99/C23 same-daemon switch failed: rc=({rc1},{rc2},{rc3})\n{e1}\n{e2}\n{e3}")
                return 1
        finally:
            stop_daemon(args.client_bin, sock, env)
        print("[PASS] Same-daemon -std=c99 <-> -std=c23 token-cache invalidation + bit-exact verify")

        print("ALL_TESTS_PASSED")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
