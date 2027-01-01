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
        # Cross tile boundaries with fast decimals, fallback numeric
        # formats, escaped characters and a long fallback tile.
        (root / "numbers.i").write_text(
            ("0 7 10 123456789 1000000000 00010 09 0xdead 0b101 9U 123UL 4LL "
             "77.3 1e-5 0x1.fp+5 'x' L'Z' '\\n' '\\123' '\\x4f' 'ab'\n") * 37 +
            "7" * 300 + " 42 5.5F\n")
        request("--index-only", "--check", "numbers.i")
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

        # Force a retry after the exact token scan, then reuse the grown
        # buffers. Mix dense tiles, quoted literals and long identifiers.
        dense = root / "dense.i"
        edge = "".join("x" * n + ';L"abc";\n' for n in (254, 255, 256))
        dense.write_text(edge + "([{;}])" * 170000)
        stats = request("--index-only", "--check", dense.name)
        assert int(stats["tokens"]) > 1 << 20
        if metal:
            assert stats["metal_submits"] == "2"
            again = request("--index-only", "--check", dense.name)
            assert again["metal_submits"] == "1" and again["metal_allocs"] == "0"
        # A retry must still diagnose errors at the very end of the input.
        dense.write_text(";" * 2200000 + "([)]")
        assert "delimiter" in request("--index-only", dense.name, fail=True)
        dense.write_text(";" * 2200000 + "([])")
        request("--index-only", "--check", dense.name)

        # Reuse disjoint Metal input slices across unrelated requests. An
        # edit can change the number of IR ops without changing token count.
        batch = ["left.i", "middle.i", "right.i"]
        (root / "left.i").write_text("int left(int x){return x+11;}")
        (root / "right.i").write_text("int right(int x){return x-1;}")
        middle = root / "middle.i"
        middle.write_text("int mid(int x){return sizeof(x);}")
        small = request("--check", "-j", "2", *batch)
        before = (root / "middle.o").read_bytes()
        request("--check", "edit.i")
        reuse = request("--check", "-j", "2", *batch)
        assert before == (root / "middle.o").read_bytes()
        middle.write_text("int mid(int x){return !(x);}")
        grown = request("--check", "-j", "2", *batch)
        assert before != (root / "middle.o").read_bytes()
        assert small["tokens"] == grown["tokens"]
        if metal:
            assert reuse["staged_ops"] == "0"
            assert int(grown["ir_ops"]) > int(small["ir_ops"])
            assert int(grown["staged_ops"]) > 0
        middle.write_text("int mid(int x){return sizeof(x);}")
        request("--check", *batch)
        assert before == (root / "middle.o").read_bytes()
        middle.write_text("int empty;")
        request("--check", *reversed(batch))
        assert request("--check", "middle.i").get("ir_ops", "0") == "0"
        middle.write_text("int mid(int x){return x" + "+x" * 4000 + ";}")
        request("--check", *batch)
        middle.write_text("int mid(int x){return sizeof(x);}")
        request("--check", *batch)
        assert before == (root / "middle.o").read_bytes()
        # Exact multiple of the SIMD width, with a separate end offset.
        stats = request("--check", "--bench", "2", "--copies", "32", "edit.i")
        if metal:
            assert int(stats["ir_ops"]) > 0 and int(stats["ir_ops"]) % 32 == 0
            assert stats["staged_ops"] == "0"
        request("--check", "edit.i")

        # Mix raw and preprocessed files, with more inputs than subprocess
        # slots. Each preprocessor must see an independent macro environment.
        raw = [f"unit{i}.c" for i in range(12)]
        header = root / "value.h"
        header.write_text("#define BASE 10\n")
        for i, name in enumerate(raw):
            (root / name).write_text(f'#include "value.h"\n#define N {i}\nint f{i}(void){{return BASE+N;}}\n')
        inputs = [*raw[:6], "edit.i", *raw[6:]]
        request("-j", "1", *inputs)
        outputs = [(root / name).with_suffix(".o") for name in inputs]
        serial = [p.read_bytes() for p in outputs]
        request("--check", "-j", "12", *inputs)
        assert [p.read_bytes() for p in outputs] == serial
        header.write_text("#define BASE 22\n")
        request("-j", "4", *inputs)
        for name, p, before in zip(inputs, outputs, serial):
            assert (p.read_bytes() == before) == (name == "edit.i")
        (root / "first.c").write_text("#error first_diagnostic\n")
        err = request("-j", "4", "first.c", "bad.c", *inputs, fail=True)
        assert "first_diagnostic" in err and "expected_diagnostic" not in err
        assert not (root / "first.o").exists()

        # Replay with immutable header syntax and independent macro state.
        # Compare to the previous Clang request, then edit without changing
        # the length or mtime. No translation-unit output may be cached.
        expected = [p.read_bytes() for p in outputs]
        opts = ["--native-pp", "--check", "-j", "12"]
        first = request(*opts, *inputs)
        assert first["pp_headers"] == "1" and first["pp_hits"] == "0"
        if metal:
            assert first["pp_fused"] == "0" and first["metal_submits"] == "3"
        assert [p.read_bytes() for p in outputs] == expected
        warm = request(*opts, *inputs)
        assert warm["pp_hits"] == "1" and warm["metal_allocs"] == "0"
        stamp = header.stat()
        header.write_text("#define BASE 10\n")
        os.utime(header, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert request(*opts, *inputs)["pp_hits"] == "0"
        assert [p.read_bytes() for p in outputs] == serial
        header.write_text("#define BASE (SWITCH + 10)\n")
        request(*opts, "-DSWITCH=0", *inputs)
        old = outputs[0].read_bytes()
        assert request(*opts, "-DSWITCH=4", *inputs)["pp_hits"] == "1"
        assert old != outputs[0].read_bytes()
        sub = root / "headers"
        sub.mkdir()
        header.rename(sub / "value.h")
        request(*opts, "-DSWITCH=0", "-Iheaders", *inputs)
        assert old == outputs[0].read_bytes()
        header.write_text("#define BASE 22\n")
        request(*opts, "-DSWITCH=0", "-Iheaders", *inputs)
        assert [p.read_bytes() for p in outputs] == expected
        header.unlink()
        assert "header not found" in request(*opts, *inputs, fail=True)
        # An error may not pollute the next request.
        header.write_text("#define BASE 10\n")
        request(*opts, *inputs)
        assert [p.read_bytes() for p in outputs] == serial

        # Reuse the same buffers for shorter, fused requests. Cross-unit
        # delimiter errors must not leak into the next submission.
        (root / "open.c").write_text("int f(void) {\n")
        (root / "close.c").write_text("}\n")
        assert "delimiter" in request(*opts, "--index-only", "open.c", "close.c", fail=True)
        for extra in (["--host-codegen"], []):
            stats = request(*opts, *extra, *raw)
            if metal:
                assert stats["pp_fused"] == "1"
                assert stats["metal_submits"] == ("1" if extra else "2")
                assert float(stats["metal_wait_ms"]) >= 0
            assert [p.read_bytes() for p in outputs] == serial
        # A much shorter replacement leaves many tiles beyond the actual
        # end in reused storage. Check both sides of the raw-only bench path.
        (root / "shrink.c").write_text("#define X " + "1" * 15 + "\n#undef X\n#define X 1\n" +
                                       "X + " * 4096 + "0\n")
        for extra in ([], ["--bench", "1"], []):
            stats = request(*opts, "--index-only", *extra, "shrink.c", raw[0])
            if metal:
                assert stats["pp_fused"] == ("0" if extra else "1")
                assert stats["metal_submits"] == ("3" if extra else "1")

        edit = root / raw[0]
        stamp = edit.stat()
        edit.write_text(edit.read_text().replace("N 0", "N 8"))
        os.utime(edit, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        request(*opts, *inputs)
        assert outputs[0].read_bytes() != serial[0]
        assert [p.read_bytes() for p in outputs[1:]] == serial[1:]

        # Five batches reuse both slots. Alternate raw and preprocessed
        # inputs, including data-only units with no lowering submission.
        parts = ["a.c", "b.i", "c.c", "d.i", "e.c"]
        padding = " " * 530000 + "\n"
        for i, name in enumerate(parts):
            body = (f"int v{i} = {i};" if i == 2 else
                    f"extern int f(int); int g{i}(int x) {{return f(x) + {i};}}")
            (root / name).write_text(padding + body + "\n")
        targets = [(root / name).with_suffix(".o") for name in parts]
        request("--cpu", "--native-pp", *parts)
        reference = [p.read_bytes() for p in targets]
        pipeline = ["--native-pp", "--check", "--pipeline-mib", "1"]
        for jobs, extra in ((4, []), (1, ["--host-codegen"]), (2, [])):
            stats = request(*pipeline, "-j", str(jobs), *extra, *parts)
            assert stats["units"] == stats["batches"] == "5"
            assert float(stats["pipeline_ms"]) > 0
            assert [p.read_bytes() for p in targets] == reference
            if metal:
                assert stats["pp_fused"] == "3"
                assert stats["metal_submits"] == ("5" if extra else "9")
                if not extra:
                    assert 0 <= float(stats["elf_prep_ms"]) <= float(stats["lower_wall_ms"])

        # A failure while consuming batch 4 must drain batch 5, leave
        # existing outputs untouched and allow a new client to reuse both.
        fourth = root / parts[3]
        saved = fourth.read_text()
        for body in ('int z(void) __attribute__((alias("missing")));', 'int z(void){'):
            fourth.write_text(padding + body + "\n")
            targets[0].write_bytes(b"keep")
            targets[-1].unlink()
            request(*pipeline, *parts, fail=True)
            assert targets[0].read_bytes() == b"keep" and not targets[-1].exists()
            fourth.write_text(saved)
            request(*pipeline, *parts)
            assert [p.read_bytes() for p in targets] == reference

        # The saved build commands may give identically named C files
        # different macro environments and search paths. Exercise both
        # on the same worker and share a forced header across batches.
        tree = root / "tree"
        tree.mkdir()
        manifest = tree / "kernel.tsv"
        profile = tree / "predefs.h"
        profile.write_text("#define TARGET 8\n#define DROP 1\n")
        (tree / "forced.h").write_text(
            "#if defined(DROP) || !defined(LOCAL) || !defined(__code_model_kernel__)\n"
            "#error flags must precede forced includes\n#endif\n"
            'const char *header = __FILE__;\n#include <config.h>\n'
            "#define VALUE(a,b,c,d,x) ((x)+(x))\n"
            "#define INC(x) ((x)+1)\n#define ALIAS INC\n"
            "#define LOC(x) (__LINE__ + (x))\n")
        rows = ["gpucc-kernel-v1"]
        targets = []
        for i, name in enumerate(("one", "two")):
            sub = tree / name
            sub.mkdir()
            (sub / "config.h").write_text(f"#define BASE {10+i}\n")
            (sub / "core.c").write_text(
                "int f(void) { return TARGET + BASE + LOCAL + VALUE(0,0,0,0,__COUNTER__)\n"
                "+ __COUNTER__ + ALIAS(ALIAS(4)) + LOC(\n"
                "#if LOCAL == 1\n__LINE__\n#else\n7\n#endif\n); }\n")
            rows.append(f"{name}/core.c\t-I{name}\t-include=./forced.h\t-UDROP\t-DLOCAL={i+1}")
            targets.append(root / f"{name}__core.o")
        manifest.write_text("\n".join(rows) + "\n")
        kernel = ["--kernel-manifest", "tree/kernel.tsv", "--kernel-batch", "1", "-j", "1", "--check"]
        stats = request(*kernel)
        assert stats["pp"] == "native" and stats["pp_headers"] == "3" and stats["batches"] == "2"
        expected = [p.read_bytes() for p in targets]
        for i, arg in enumerate((2, 7)):
            (root / "expected.i").write_text(
                'const char *header = "forced.h";\n'
                f"int f(void) {{ return 8 + {10+i} + {i+1} + ((0)+(0)) + 1"
                f" + ((((4)+1))+1) + (2 + ({arg})); }}\n")
            request("--cpu", "-mcmodel=kernel", "-mno-sse", "-funsigned-char", "expected.i")
            assert expected[i] == (root / "expected.o").read_bytes()
        assert request(*kernel, "--kernel-root", str(tree))["pp_hits"] == "3"
        packed = [*kernel, "--emit-archive", "tree.a"]
        assert request(*packed)["batches"] == "2"
        archive = (root / "tree.a").read_bytes()
        assert archive.startswith(b"!<arch>\n/ ") and all(obj in archive for obj in expected)
        for name in ("tree/predefs.h", "tree/kernel.tsv", "tree/two/core.c"):
            request(*kernel, "--emit-archive", name, fail=True)
        stamp = profile.stat()
        profile.write_text(profile.read_text().replace("TARGET 8", "TARGET 9"))
        os.utime(profile, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        bad = tree / "two/config.h"
        bad.rename(tree / "save.h")
        assert "header not found" in request(*kernel, fail=True)
        assert "header not found" in request(*packed, fail=True)
        assert (root / "tree.a").read_bytes() == archive
        assert [p.read_bytes() for p in targets] == expected
        (tree / "save.h").rename(bad)
        request(*kernel)
        assert all(p.read_bytes() != old for p, old in zip(targets, expected))
        for extra in (["edit.i"], ["--bench", "1"], ["--kernel-batch", "513"], ["-o", "out.o"]):
            request(*kernel, *extra, fail=True)
        for invalid in ("wrong-version", "gpucc-kernel-v1\n../bad.c", "gpucc-kernel-v1\none/core.c\t-bad",
                        "gpucc-kernel-v1\none/core.c\none/core.c"):
            manifest.write_text(invalid + "\n")
            request(*kernel, fail=True)

        # A plan keeps the unresolved macro chains, including references
        # into the shared expansion pool. Validate both reuse and eviction.
        plans = [*kernel[:-1], "--kernel-plan-mib", "1", "-j", "2"]
        early = tree / "early"
        early.mkdir()
        earlier = early / "config.h"
        first = tree / "first.c"
        second = tree / "second.c"
        first.write_text("#include <config.h>\nint x = BASE + TARGET + LOCAL + 1;\n")
        second.write_text('#include "first.c"\nint y = LOCAL;\n')
        plan_rows = ["gpucc-kernel-v1", "first.c\t-Iearly\t-Ione\t-DLOCAL=2",
                     "second.c\t-Iearly\t-Ione\t-DLOCAL=3"]
        manifest.write_text("\n".join(plan_rows) + "\n")

        def planned(hits, *extra):
            stats = request(*plans, *extra)
            assert int(stats["pp_plan_hits"]) == hits, stats
            assert 0 < int(stats["pp_plan_bytes"]) <= 1 << 20
            return [(root / name).read_bytes() for name in ("first.o", "second.o")]

        def same_time(path, before, after):
            stamp = path.stat()
            assert len(before) == len(after) and before in path.read_text()
            path.write_text(path.read_text().replace(before, after))
            os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

        original = planned(0)
        assert planned(2, "--cpu") == planned(2, "--check") == original
        same_time(second, "y = LOCAL", "y = 4    ")
        changed = planned(1, "--kernel-batch", "2")
        assert changed[0] == original[0] and changed[1] != original[1]
        same_time(first, "+ 1;", "+ 2;")
        assert all(a != b for a, b in zip(changed, planned(0)))
        same_time(profile, "TARGET 9", "TARGET 8")
        changed = planned(0)
        earlier.write_text("#define BASE 42\n")
        shadow = planned(0)
        assert all(a != b for a, b in zip(changed, shadow))
        same_time(earlier, "42", "43")
        assert all(a != b for a, b in zip(shadow, planned(0)))
        earlier.unlink()
        assert planned(0) == changed
        # A failed speculative pass must not publish any objects, even
        # when the ordinary build then fails to resolve a required header.
        required = tree / "one/config.h"
        required.rename(earlier.with_suffix(".bak"))
        assert "header not found" in request(*plans, fail=True)
        assert [(root / p).read_bytes() for p in ("first.o", "second.o")] == changed
        earlier.with_suffix(".bak").rename(required)
        assert planned(0) == changed
        same_time(manifest, "-DLOCAL=2", "-DLOCAL=7")
        assert planned(1)[0] != changed[0]
        planned(0, "-DOTHER=1")
        request(*plans, "--kernel-plan-mib", "-1", fail=True)
        assert request(*plans, "--kernel-plan-mib", "0")["pp_plan_bytes"] == "0"
        planned(0)
        second.write_text("#error plan_failure\n")
        assert "plan_failure" in request(*plans, fail=True)
        second.write_text("int y = 4;\n")
        planned(0)
        for text in ('const char *y = __DATE__;\n',
                     '#define CAT(a,b) a##b\nconst char *y = CAT(__TI,ME__);\n',
                     '#if __has_include("optional.h")\nint z;\n#endif\nint y;\n',
                     '#pragma once\nint y;\n'):
            second.write_text(text)
            planned(1)
            planned(1)
        second.write_text("int" + " " * (1 << 20) + "y;\n")
        planned(1)
        planned(1)
        same_time(profile, "TARGET 8", "TARGET 9")

        # Complete declaration snapshots survive changes to source and
        # token bases. Exercise assembly, custom sections, constant values,
        # specialized helpers and newly reachable functions on a hit.
        state = [*kernel, "--kernel-state-mib", "4", "-j", "3"]
        units = ["short", "saved", "other"]
        (tree / "short.c").write_text("int short_unit;\n")
        (tree / "other.c").write_text("int other(void) { return 123456789; }\n")
        (tree / "saved.c").write_text(
            'asm(".text\\n.globl marker\\nmarker: nop\\n");\n'
            'int value __attribute__((section(".init.data"))) = 71;\n'
            'static int answer(void) { return 42; }\n'
            'static int choose(_Bool enabled) { if (enabled) return value; return answer(); }\n'
            'static int plus(int x) { return choose(1) + x; }\n'
            'int run(int x) { return plus(x) + answer(); }\n'
            'int (*entry)(int) = run;\n')

        def rebuild(names, hits, *args):
            manifest.write_text("gpucc-kernel-v1\n" + "".join(name + ".c\n" for name in names))
            stats = request(*state, *args)
            assert int(stats["state_hits"]) == hits, stats
            assert 0 < int(stats["state_bytes"]) <= 4 << 20
            return {name: (root / (name + ".o")).read_bytes() for name in names}

        expected = rebuild(units, 0, "--cpu")
        assert rebuild(units, 3, "--kernel-batch", "3") == expected
        assert rebuild(units[1:] + units[:1], 3, "--kernel-batch", "2", "--host-codegen") == expected
        assert rebuild(units, 3, "--cpu", "--kernel-plan-mib", "1") == expected
        same_time(tree / "saved.c", "return 42", "return 43")
        edited = rebuild(units, 2, "--kernel-batch", "3")
        assert [name for name in units if expected[name] != edited[name]] == ["saved"]
        assert rebuild(units, 3) == edited
        assert request(*kernel, "--kernel-state-mib", "0")["state_bytes"] == "0"
        request(*kernel, "--kernel-state-mib", "-1", fail=True)
        assert rebuild(units, 0) == edited
        # Every snapshot includes two 16K-entry symbol tables. A 1 MiB
        # budget can only admit a subset, even for tiny translation units.
        small = [f"tiny{i}" for i in range(12)]
        for i, name in enumerate(small):
            (tree / (name + ".c")).write_text(f"int {name}(void) {{ return {i}; }}\n")
        full = rebuild(small, 0, "--kernel-batch", "12")
        limited = request(*state, "--kernel-batch", "12", "--kernel-state-mib", "1")
        assert 0 < int(limited["state_hits"]) < len(small)
        assert 0 < int(limited["state_bytes"]) <= 1 << 20
        assert all((root / (name + ".o")).read_bytes() == full[name] for name in small)

        # Compare shared expansions to single-unit requests with no prior
        # state. Exercise negative lookups inside aliases, pasted names,
        # function arguments and a trailing call, plus changes to a
        # command-line definition and the incoming __COUNTER__ value.
        shared = tree / "shared.h"
        shared.write_text(
            "#define ID(x) x\n#define PASTE(x,y) x##y\n#define INDIRECT MAYBE\n"
            "#define NAME() FN\n#define FIXED(n) ((n) + TARGET)\n"
            "int stable = FIXED(20);\n"
            "int id = ID(MAYBE);\nint alias = INDIRECT;\nint pasted = PASTE(MAY,BE);\n"
            "int f(void) { return NAME()(3); }\n"
            "#define PER_FILE(x) ID(x)\nint local = PER_FILE(LOCAL);\nconst char *file = __FILE__;\nint line = __LINE__;\n"
            "int seq = ID(__COUNTER__);\n")
        shared_rows, single = [], []
        for i, prefix in enumerate(("", "#define MAYBE 8\n#define FN(x) ((x)+2)\n",
                                    "int first = __COUNTER__;\n#define MAYBE 9\n",
                                    "#define MAYBE 7\n#undef MAYBE\n")):
            unit = tree / f"share{i}.c"
            unit.write_text("enum { MAYBE = 4 };\nextern int FN(int);\n" + prefix +
                            '#include "shared.h"\nint after = __COUNTER__;\n')
            row = unit.name + f"\t-DLOCAL={i+1}"
            shared_rows.append(row)
            manifest.write_text("gpucc-kernel-v1\n" + row + "\n")
            # Use a fresh process for the reference. A single-file daemon
            # request can now hit a previous request's expansion.
            subprocess.run([exe, "--cpu", *kernel], cwd=root, check=True, capture_output=True)
            single.append((root / f"share{i}.o").read_bytes())
        for jobs, batch, check in ((1, 1, True), (4, 4, False), (1, 2, False)):
            rows = shared_rows if check else list(reversed(shared_rows))
            manifest.write_text("gpucc-kernel-v1\n" + "\n".join(rows) + "\n")
            stats = request(*(kernel if check else kernel[:-1]), "-j", str(jobs), "--kernel-batch", str(batch))
            if jobs == 1:
                assert 0 < int(stats["pp_reused"]) < int(stats["pp_expansions"])
                assert int(stats["pp_reused_bytes"]) > 0
            assert [(root / f"share{i}.o").read_bytes() for i in range(4)] == single
        stamp = shared.stat()
        shared.write_text(shared.read_text().replace("FIXED(20)", "FIXED(30)"))
        os.utime(shared, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert int(request(*kernel)["pp_reused"]) > 0
        assert all((root / f"share{i}.o").read_bytes() != single[i] for i in range(4))

        # The same chunk is reached with two incoming counter values.
        # Each variant should expand once and then be reused twice.
        (tree / "variant.h").write_text("int number = __COUNTER__;\n")
        rows = []
        for i in range(6):
            name = f"variant{i}.c"
            before = "int first = __COUNTER__;\n" if i % 2 else ""
            (tree / name).write_text(before + '#include "variant.h"\nint next = __COUNTER__;\n')
            rows.append(name)
        manifest.write_text("gpucc-kernel-v1\n" + "\n".join(rows) + "\n")
        variants = request(*kernel, "--cpu")
        assert variants["pp_expansions"] == "6" and variants["pp_reused"] == "4"
        assert variants["pp_retained"] == "0"
        assert request(*kernel)["pp_retained"] == "6"

        # A whole TU can come from one shared span, with no private text.
        # Check line offsets through blank lines and splicing, and split
        # the shared text across several Metal pieces.
        payload = "x" * 535
        (tree / "lines.h").write_text(
            "#define AT() __LINE__\nint first = AT();\n\n"
            "int second = \\\nAT();\n"
            f'const char *message = "{payload}";\n'
            "int third = AT();\n")
        (tree / "lines.c").write_text('#include "lines.h"\n')
        manifest.write_text("gpucc-kernel-v1\nlines.c\n")
        (root / "expected.i").write_text(
            f'int first = 2;\nint second = 5;\nconst char *message = "{payload}";\nint third = 7;\n')
        request("--cpu", "-mcmodel=kernel", "-mno-sse", "-funsigned-char", "expected.i")
        expected_lines = (root / "expected.o").read_bytes()
        assert request(*kernel, "--cpu")["pp_retained"] == "0"
        for extra in ([], ["--cpu"]):
            stats = request(*kernel, *extra)
            assert stats["pp_expansions"] == stats["pp_retained"] == "1"
            assert int(stats["pp_reused_bytes"]) > len(payload)
            assert (root / "lines.o").read_bytes() == expected_lines

        # Fill the expansion pool with ten distinct versions of one
        # header. After the 60 MiB sweep even the unchanged lines.h must
        # be expanded once before a plan can use its offsets again.
        (tree / "fill.c").write_text('#include "fill.h"\n')
        manifest.write_text("gpucc-kernel-v1\nfill.c\n")
        pad = " " * (6 << 20)
        swept = False
        for i in range(10):
            (tree / "fill.h").write_text(f"int{pad}v = __LINE__ + {i};\n")
            stats = request(*kernel, "--cpu", "--kernel-plan-mib", "16")
            swept |= stats["pp_plan_bytes"] == "0"
        assert swept
        manifest.write_text("gpucc-kernel-v1\nlines.c\n")
        for retained in ("0", "1"):
            assert request(*kernel)["pp_retained"] == retained
            assert (root / "lines.o").read_bytes() == expected_lines

        # Only a dependency of the expanded header changes. Repeated
        # same-length edits exercise reuse of the allocator's addresses.
        settings = tree / "settings.h"
        settings.write_text("#define VALUE 1\n")
        stamp = settings.stat()
        (tree / "use.h").write_text(
            "#if 0\n#error wrong arm\n#elif 0\n#error wrong arm\n"
            "#elif defined(VALUE)\n#ifndef ABSENT\n"
            "#define WRAP(x) ((x) + TARGET)\nint answer = WRAP(VALUE);\n"
            "#else\n#error nested else\n#endif\n#elif 1\n#error fallthrough\n"
            "#else\n#error outer else\n#endif\n")
        (tree / "consume.c").write_text('#include "settings.h"\n#include "use.h"\n')
        manifest.write_text("gpucc-kernel-v1\nconsume.c\n")
        for value in (1, 2, 3, 4):
            settings.write_text(f"#define VALUE {value}\n")
            os.utime(settings, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            assert request(*kernel[:-1])["pp_retained"] == "0"
            obj = (root / "consume.o").read_bytes()
            (root / "expected.i").write_text(f"int answer = (({value}) + 9);\n")
            request("--cpu", "-mcmodel=kernel", "-mno-sse", "-funsigned-char", "expected.i")
            assert obj == (root / "expected.o").read_bytes()
            assert request(*kernel, "--cpu")["pp_retained"] == "1"

        # Give the declaration cache one complete 256 KiB prefix. Restore
        # private types, symbol tables, relocations and body token offsets
        # at different positions in the CPU and Metal input buffers.
        decl = tree / "decl.h"
        decl.write_text(
            "typedef struct pair { int a; int b; } Pair;\n"
            "enum { SEED = 11 };\n"
            "static Pair value __attribute__((section(\".pair\"))) = { SEED, 3 };\n"
            "static Pair *ref = &value;\n"
            "extern int hook(int) asm(\"real_hook\");\n"
            "static inline int read_pair(Pair *p) { return hook(p->a) + p->b; }\n"
            + ";" * (257 * 1024) + "\n")
        rows = []
        for i in range(6):
            (tree / f"decl{i}.c").write_text(
                '#include "decl.h"\n' + f"int fn{i}(void) {{return read_pair(ref) + {i};}}\n")
            rows.append(f"decl{i}.c")
        manifest.write_text("gpucc-kernel-v1\n" + "\n".join(rows) + "\n")
        objects = [root / f"decl{i}.o" for i in range(len(rows))]
        stats = request(*kernel, "--kernel-batch", "2")
        assert 0 < int(stats["decl_hits"]) < len(rows) and int(stats["decl_tokens"]) > 0
        original = [obj.read_bytes() for obj in objects]
        manifest.write_text("gpucc-kernel-v1\n" + "\n".join(reversed(rows)) + "\n")
        stats = request(*kernel, "--cpu", "--kernel-batch", "3", "-j", "3")
        assert int(stats["decl_hits"]) == len(rows)
        assert 0 < int(stats["lex_hits"]) <= len(rows)
        assert int(stats["lex_tokens"]) > 0
        assert 0 < int(stats["lex_cache_bytes"]) <= 512 << 20
        assert [obj.read_bytes() for obj in objects] == original
        stats = request(*kernel, "--kernel-batch", "6", "-j", "3")
        assert int(stats["lex_hits"]) == len(rows)
        assert [obj.read_bytes() for obj in objects] == original
        # A suffix edit must take effect even on a prefix hit. Shift the
        # following file's input and token bases within the same batch.
        edited = tree / "decl5.c"
        edited.write_text(edited.read_text().replace(" + 5;", " + (99 + 117);"))
        assert int(request(*kernel, "--kernel-batch", "6")["lex_hits"]) == len(rows)
        assert objects[5].read_bytes() != original[5]
        assert [obj.read_bytes() for obj in objects[:5]] == original[:5]
        # Change bytes outside the samples without moving token boundaries.
        # A matching sample must never substitute for a full comparison.
        stamp = decl.stat()
        decl.write_text(decl.read_text().replace("SEED = 11", "SEED = 12"))
        os.utime(decl, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        stats = request(*kernel)
        assert stats["decl_hits"] == stats["lex_hits"] == "0"
        assert all(obj.read_bytes() != old for obj, old in zip(objects, original))
        assert int(request(*kernel)["decl_hits"]) > 0
        expected = [obj.read_bytes() for obj in objects]
        for mib in ("0", "1"):
            stats = request(*kernel, "--kernel-token-mib", mib)
            assert stats["lex_hits"] == stats["lex_cache_bytes"] == "0"
            assert [obj.read_bytes() for obj in objects] == expected
        request(*kernel, "--kernel-token-mib", "-1", fail=True)

        # Switch language modes in a single process. The parsed Darwin
        # environment and its __STDC_VERSION__ must follow each request.
        (root / "version.c").write_text("long version(void){return __STDC_VERSION__;}\n")
        versions = {}
        for std in ["gnu99", "gnu17", "gnu11", "gnu17", "gnu99"]:
            args = ["--target=arm64-darwin", "-std="+std, "version.c"]
            request("--cpu", *args)
            clang = (root / "version.o").read_bytes()
            request("--native-pp", "--check", *args)
            assert (root / "version.o").read_bytes() == versions.setdefault(std,clang) == clang
        assert len(set(versions.values())) == 3

        if metal:
            target = "--target=arm64-darwin"
            (root / "entry.c").write_text("long version(void); int main(void){return version()!=201112L;}")
            program = root / "linked"
            request(target, "--native-pp", "-std=gnu11", "version.c", "entry.c", "-o", program)
            subprocess.run([program], cwd=root, check=True)
            error = request(target, "entry.c", "-o", program, fail=True)
            assert "Darwin link failed" in error
            subprocess.run([program], cwd=root, check=True)
            request(target, "-std=gnu11", "version.c")
            result = request(target, "entry.c", "version.o", "-o", program)
            assert result["link_inputs"] == "1" and int(result["gpu_parsed"]) > 0
            subprocess.run([program], cwd=root, check=True)
            assert not list(root.glob(".gpucc-link-*"))

        # Function parsing can use multiple workers for one large .i.
        target = "--target=arm64-darwin"
        large = root / "wide.i"
        large.write_text("".join(
            f"unsigned f{i}(unsigned x){{" + "x=x*3u+1u;"*12 + "return x;}\n"
            for i in range(256)))
        serial = request(target, "--cpu", "-j", "1", large)
        expected = (root/"wide.o").read_bytes()
        parallel = request(target, "--cpu", "-j", "4", "--check", large)
        assert serial["arm_workers"] == "1" and parallel["arm_workers"] == "4"
        assert (root/"wide.o").read_bytes() == expected
        for extra in (["--cpu"], ["--host-codegen"], ["--arm-gpu-limit", "96"], ["--lex-only"]):
            request(target, "--arm-auto", *extra, large, fail=True)
        request("--arm-auto", large, fail=True)

        if metal:
            adaptive = [target, "--native-pp", "--arm-auto", "--check", "-j", "8"]
            small = request(*adaptive, large)
            assert small["arm_auto"] == small["arm_cpu_units"] == "1"
            assert small["gpu_parsed"] == "0" and (root/"wide.o").read_bytes() == expected
            paths = [root/f"part{i}.c" for i in range(256)]
            for i, path in enumerate(paths):
                path.write_text(f"unsigned small{i}(unsigned x){{return x+{i}u;}}\n"
                                f"unsigned large{i}(unsigned x){{" + "x+=3u;"*32 + "return x;}\n")
            request(target, "--native-pp", "--cpu", *paths)
            objects = [path.with_suffix(".o") for path in paths]
            baseline = [path.read_bytes() for path in objects]
            result = request(*adaptive, *paths)
            assert result["batches"] == "2" and result["arm_cpu_units"] == "32", result
            assert result["gpu_parsed"] == "224" and result["functions"] == "512", result
            assert int(result["gpu_declarations"]) == 448 and result["arm_declarations"] == "512"
            assert result["gpu_macho_objects"] == "0" and int(result["arm_workers"]) <= 8
            assert [path.read_bytes() for path in objects] == baseline
            # Repeated requests learn per-inventory scheduling. The wide
            # trial sends the larger definitions to the GPU as well.
            learn = [arg for arg in adaptive if arg != "--check"]
            for round_no in range(13):
                trial = request(*learn, *paths)
                assert int(trial["arm_samples"]) == round_no+1
                if round_no < 12:
                    assert trial["arm_policy"] == ("mixed","front","cpu","wide")[round_no%4], trial
                if trial["arm_policy"] == "wide":
                    assert trial["gpu_parsed"] == "448" and int(trial["gpu_grammar_tokens"]) > 0
                if trial["arm_policy"] in ("cpu","front"):
                    assert trial["gpu_parsed"] == "0"
                assert [path.read_bytes() for path in objects] == baseline
            # A failed CPU suffix must drain the concurrent Metal command
            # and leave every previously published object intact.
            prior = paths[-1].read_text()
            paths[-1].write_text("#error tail_failed\n")
            assert "tail_failed" in request(*adaptive, *paths, fail=True)
            assert [path.read_bytes() for path in objects] == baseline
            assert "tail_failed" in request(*learn, *paths, fail=True)
            assert [path.read_bytes() for path in objects] == baseline
            paths[-1].write_text(prior.replace("255u", "256u"))
            request(*adaptive, *paths)
            assert objects[-1].read_bytes() != baseline[-1]
            paths[-1].write_text(prior)
            request(*adaptive, *paths)
            assert [path.read_bytes() for path in objects] == baseline
            assert request(*learn, *paths)["arm_samples"] == "14"
            assert [path.read_bytes() for path in objects] == baseline
            # A parameter and a shadow across a skipped tile of siblings.
            # x and X collide in the 32-slot local index. Each TU contains
            # 131 tokens including EOF, so all 32 tile offsets are visited.
            scope_paths = []
            for i in range(32):
                path = root/f"scope{i}.i"
                path.write_text(f"int scope{i}(int x,int X){{" +
                                "int n=x+1; { int x=X*n; n=x+X; } " +
                                "n=n+1;"*12 +
                                "for(int x=0;x<4;x++) n+=x; return x+n*X; }")
                scope_paths.append(path)
            request(target, "--cpu", *scope_paths)
            def scope_bytes():
                return [p.with_suffix(".o").read_bytes() for p in scope_paths]
            scoped = scope_bytes()
            result = request(target, "--check", *scope_paths)
            assert result["gpu_grammar_tokens"] == result["tokens"]
            for k in ("gpu_name_hits","gpu_name_candidates","gpu_expr_spans","gpu_stmt_spans",
                      "gpu_decl_spans","arm_ir_ops","arm_scratch_bytes"):
                assert int(result[k]) > 0, result
            assert scope_bytes() == scoped
            # Reuse both slots with a different backend and dispatch size.
            request(target, "--native-pp", "--check", *paths)
            assert [path.read_bytes() for path in objects] == baseline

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
