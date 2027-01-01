"""Exercise parallel statement, switch and expression boundaries against Clang."""
import argparse
from pathlib import Path
import platform
import random
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("compiler", type=Path)
parser.add_argument("--export", type=Path, help="write portable reference C and Apple Silicon gpucc output")
args = parser.parse_args()
cc = args.compiler.resolve()
export = args.export
metal = sys.platform == "darwin"
target = "--target=arm64-darwin"
helper = "unsigned mix(unsigned);\n"
cases = {}


def case(name, body, result="unsigned", args="unsigned", expected="list"):
    proto = f"{result} {name}({args} x, {args} y)"
    cases[name] = (proto, helper + proto + "{\n" + body + "\n}\n", expected)


case("serial_order", "\n".join(f"x=x*{i*2+3}u+y;" for i in range(2048)) + "\nreturn x;",
     expected="scatter")
case("control", "for(unsigned k=0;k<3;k++){\n" + "\n".join(
    f"""if ((x & 255u) == {i}) continue;
        if (y & 1u) {{ unsigned v = x + {i}u; x = mix(v); }}
        else if (x & 2u) x ^= y; else x += {i}u;
        if (x == {i}u) break;
        if ((x & 1023u) == {i}u) goto done;"""
    for i in range(56)) + "\n} x+=17; done: return x;")
case("dispatch", "switch(y&63u){\n" + "\n".join(
    f"case {i}: x ^= mix(x + {i}u); " + ("break;" if i%3 else "")
    for i in range(64)) + "\ndefault: x+=31; } return x;")
case("nested", "\n".join(
    f"""{{ unsigned t=x+{i}u;
           switch (t&3u) {{ case 0: x+=t; break; case 1: x-=y; break; default: x^=t; }}
           do {{ x+=y; }} while(0); }}""" for i in range(40)) + "\nreturn x;")
case("labels", "goto enter;\nenter: x+=y;\n" + "\n".join(
    f"x^={i}u; if ((x & 2047u) == {i}u) goto out;" for i in range(64))
    + "\nout: return x+1;")
case("vla_scope", "unsigned a[(y&15u)+1u]; a[0]=x;\n" +
     "a[0]=a[0]*3u+y;\n"*70 + "return a[0];", expected="fallback")
case("sum", "return " + " + ".join(f"(x*{i}u-y)" for i in range(192)) + ";", expected="tree")
case("calls", "return " + " ^ ".join(f"mix(x+{i}u)" for i in range(192)) + ";", expected="expr")
case("subtract", "return " + " - ".join(f"(x*{i}.0+y)" for i in range(192)) + ";",
     result="double", args="double", expected="tree")
case("widen", "return " + " + ".join(f"(x*{i}u+y)" for i in range(192)) + ";",
     result="unsigned long", expected="tree")
# A late explicit conversion changes only the remaining additions.
case("late_widen", "return " + "x+"*96 + "(unsigned long)y" + "+x"*96 + ";",
     result="unsigned long", expected="tree")
case("alias_cast", "typedef unsigned long U; return " + "+".join(
     f"((U)x * {i+11}u - (unsigned char)y)" for i in range(104)) + ";",
     result="unsigned long", expected="tree")
case("partial", "return " + "x+"*96 + "(unsigned long)mix(y)" + "+x"*96 + ";",
     expected="fallback")
case("short_circuit", "return " + " || ".join(f"(x++ == {i}u)" for i in range(128)) + ";",
     expected="fallback")


# No intermediate type here is dictated by the function result. In
# particular, unsigned operations before the wide literal must wrap.
case("late_literal", "return " + "x+"*96 + "4294967309ull" + "+y"*96 + ";",
     result="unsigned long long", expected="tree")
case("shadow", "unsigned z = x; { unsigned long z = y; return z ^ (" +
     "+".join(f"(x*{i}u+z)" for i in range(128)) + "); }",
     result="unsigned long", expected="tree")
case("deep_fp", "return x-(" + "-".join(f"(x*{i}.125+y)" for i in range(96)) + ");",
     result="double", args="double", expected="tree")
case("narrow", "return x + (" + "+".join("(x*y+1u)" for _ in range(160)) + ");",
     args="unsigned char", expected="tree")
case("quotients", "return " + " ^ ".join(
     f"((x / {i+1}u) % {i+17}u + y)" for i in range(128)) + ";", expected="tree")
case("scopes", "typedef unsigned long T; T v = x;\n" + "\n".join(
     f"{{ typedef unsigned short U; U t = (U)(v+{i}u); v += t + (T)y; }}" for i in range(40))
     + "\nreturn v;", result="unsigned long")
case("limit", "return " + "+".join(["x","y"] * 2048) + ";", expected="tree")
case("beyond", "return (" + "+".join(["x","y"] * 2049) + ");", expected="fallback")
case("enumerated", "return x+(" + "+".join(["x","external_y"] * 128) + ");", expected="fallback")
proto, source, mode = cases["enumerated"]
cases["enumerated"] = (proto, "enum { external_y = 7 };\n" + source, mode)


def run(*flags, bad=False):
    p = subprocess.run([cc, target, "-std=c99", *flags], cwd=work, text=True,
                       capture_output=True, timeout=120)
    if p.returncode != int(bad):
        raise AssertionError((flags, p.returncode, p.stdout[-1200:], p.stderr[-1200:]))
    return dict(t.split("=", 1) for t in p.stdout.split() if "=" in t)


with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    mix = "unsigned mix(unsigned x){return (x ^ (x>>17))*13u+5u;}"
    driver = [mix]
    prototypes = []
    checks = []
    for name, (proto, source, mode) in cases.items():
        path = work / (name + ".c")
        path.write_text(source)
        obj = path.with_suffix(".o")
        run("--cpu", path)
        oracle = obj.read_bytes()
        for flags in ([], ["--native-pp"]):
            report = run("--check", *flags, path)
            assert oracle == obj.read_bytes(), name
            parts = int(report["gpu_expression_parts"])
            lists = int(report["gpu_statement_lists"])
            scattered = int(report["gpu_scattered_blocks"])
            trees = int(report["gpu_expression_trees"])
            typed = int(report["gpu_typed_operators"])
            blocks = int(report["gpu_parallel_blocks"])
            assert scattered <= blocks and parts + lists + trees == blocks, (name, report)
            assert int(report["gpu_parallel_tokens"]) <= int(report["gpu_parse_tokens"])
            if metal:
                assert int(report["gpu_type_candidates"]) >= 3, report
                assert report["gpu_parsed"] == report["functions"] == "1"
                assert report["definition_tokens"] == report["gpu_parse_tokens"]
            if not metal or mode == "fallback":
                assert not blocks, (name, report)
            elif mode == "tree":
                assert trees == 1 and typed >= 63, (name, report)
                if name == "limit":
                    assert typed == 4095
            elif mode == "expr":
                assert parts >= 4, (name, report)
            else:
                assert lists >= 4, (name, report)
                if mode == "scatter":
                    assert scattered >= 128 and scattered % 32 == 0, report
        prototypes.append(proto+";")
        driver.extend([proto+";", "#define "+name+" ref_"+name, source, "#undef "+name])
        values = "x*0.1,y*0.003" if name in ("subtract", "deep_fp") else "x,y"
        checks.append(f"if ({name}({values})!=ref_{name}({values})) return {len(checks)+1};")

    # Vary the positions and kinds of operators around the cuts. All
    # input-dependent arithmetic wraps as unsigned and shift counts
    # are in range. The Clang reference evaluates the original text.
    rng = random.Random(73659)
    functions = []
    for index in range(64):
        terms = []
        for j in range(65):
            n = rng.randrange(1, 32)
            atom = rng.choice(["x", "y", f"mix(x+{n}u)", f"(x >> {n}u)",
                               f"(x<{n}u ? y : x)", f"(unsigned)(unsigned char)(y+{n}u)",
                               f"(unsigned)((x&{n}u) && y)", f"(y | {n}u)", f"(x*{n}u)"])
            terms.append(atom)
        ops = rng.choice([("+", "-"), ("*",), ("^",), ("|",), ("&",), ("+", "-", "*")])
        expr = terms[0] + "".join(" " + rng.choice(ops) + " " + t for t in terms[1:])
        name = f"fold{index}"
        proto = "unsigned " + name + "(unsigned x, unsigned y)"
        source = proto + "{ return " + expr + "; }\n"
        functions.append(source)
        prototypes.append(proto+";")
        driver.extend([proto+";", "#define "+name+" ref_"+name, source, "#undef "+name])
        checks.append(f"if ({name}(x,y)!=ref_{name}(x,y)) return {len(checks)+1};")
    # Vary subtree shapes, unparenthesized precedence, promotion, operand
    # widths, spills, repeated variables, and noncommutative operations.
    tree_count = 48
    for index in range(tree_count):
        terms = [rng.choice(["x", "y", "3u", "5u", "65539u", "4294967311ul", "17ull"])
                 for _ in range(127+index)]
        while len(terms) > 1:
            j = rng.randrange(len(terms)-1)
            op = rng.choice(["+", "-", "*", "^", "&", "|"])
            # Unsigned leaf prevents signed overflow even in constant-only subtrees.
            expr = terms[j] + " " + op + " " + terms[j+1]
            terms[j:j+2] = [("(" + expr + ")") if rng.randrange(4) else expr]
        name = f"fold{len(functions)}"
        proto = "unsigned long long " + name + "(unsigned x, unsigned y)"
        source = proto + "{ return " + terms[0] + "; }\n"
        functions.append(source)
        prototypes.append(proto+";")
        driver.extend([proto+";", "#define "+name+" ref_"+name, source, "#undef "+name])
        checks.append(f"if ({name}(x,y)!=ref_{name}(x,y)) return {len(checks)+1};")
    (work / "folds.c").write_text(helper + "".join(functions))
    run("--cpu", "folds.c")
    expected = (work / "folds.o").read_bytes()
    for flags in ([], ["--native-pp"]):
        stats = run("--check", *flags, "folds.c")
        assert (work / "folds.o").read_bytes() == expected
        if metal:
            assert int(stats["gpu_expression_parts"]) >= 512, stats
            assert int(stats["gpu_expression_trees"]) == tree_count, stats
            assert int(stats["gpu_typed_operators"]) == sum(126+i for i in range(tree_count)), stats
            assert int(stats["gpu_parsed"]) == len(functions)

    # Unknown names, missing operands and duplicate labels must survive
    # speculative parsing as errors, even deep in a long prefix.
    for bad in ("x+=unknown;", "x=1+;", "if(x) x++; else else x--;",
                "switch(x){case 1: x++; case 1: x--;}", "continue;"):
        (work / "bad.i").write_text("int f(unsigned x){" + "x=x*3u+1u;"*192 + bad + "return x;}")
        run("bad.i", bad=True)
        assert not (work / "bad.o").exists()
    for bad in ("unknown", "x + ", "x y", "x | 1.5", "x * ()", "(x)y", "(void)x",
                "(" * 48 + "x" + ")" * 48):
        (work / "bad.i").write_text("unsigned f(unsigned x){return (" + "x+"*192 + bad + ");}")
        run("bad.i", bad=True)
        assert not (work / "bad.o").exists()
    if metal and platform.machine() == "arm64":
        driver.append("""int main(void) {
            for (unsigned i=0; i<1024; ++i) {
                unsigned x=i*314159u, y=i*7381u+1u;
                """ + "\n".join(checks) + """
            }
            return 0;
        }""")
        (work / "ref.c").write_text("\n".join(driver))
        subprocess.run(["clang", "-std=c99", "-pedantic-errors", "-O0", "-ffp-contract=off",
                        "ref.c", "folds.o", *(name+".o" for name in cases), "-o", "compare"], cwd=work,
                       check=True, timeout=90)
        subprocess.run([work/"compare"], check=True, timeout=30)
    if export:
        # One unsigned 64-bit word per result, preserving double bits.
        # Compile reference.c separately with GCC or Clang on a second
        # little-endian LP64 host. Only the harness uses Apple's linker.
        export.mkdir(parents=True, exist_ok=True)
        program = ["#include <stdio.h>", "#include <string.h>", mix, *prototypes,
                   "int main(void){ for(unsigned i=0;i<1024;i++){",
                   "unsigned x=i*314159u,y=i*7381u+1u; unsigned long long word; double fp;"]
        for name in [*cases, *(f"fold{i}" for i in range(len(functions)))]:
            if name in ("subtract", "deep_fp"):
                program.append(f"fp={name}(x*0.1,y*0.003); memcpy(&word,&fp,sizeof word);")
            else:
                program.append(f"word={name}(x,y);")
            program.append("if(fwrite(&word,sizeof word,1,stdout)!=1) return 1;")
        program.append("} return 0; }")
        harness = "\n".join(program) + "\n"
        (export / "reference.c").write_text(harness + "".join(v[1] for v in cases.values()) + "".join(functions))
        if metal and platform.machine() == "arm64":
            (work / "export.c").write_text(harness)
            subprocess.run(["clang", "-std=c99", "-ffp-contract=off", "export.c", "folds.o",
                            *(name+".o" for name in cases), "-o", "export"], cwd=work, check=True)
            data = subprocess.check_output([work/"export"], timeout=30)
            assert len(data) == 1024 * len(checks) * 8
            (export / "gpucc.bin").write_bytes(data)
    print("ARM64 parallel parser tests passed", len(cases)+len(functions), "cases per preprocessor")
