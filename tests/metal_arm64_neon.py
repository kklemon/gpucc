"""Check ACLE code generation against Apple's independent arm_neon.h."""
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
inc = "-I" + str(Path(__file__).resolve().parents[1] / "src/metal/include")
darwin = sys.platform == "darwin"
native = darwin and platform.machine() == "arm64"
types = [(kind, bits) for kind in "suf" for bits in (8, 16, 32, 64) if kind != "f" or bits != 8]


def intrinsic_test(kind, bits, q):
    lanes = (128 if q else 64) // bits
    base = {"s": "int", "u": "uint", "f": "float"}[kind]
    prefix = base + str(bits)
    tag = kind + str(bits)
    name = f"check_{q}_{tag}"
    typ = f"{prefix}_t"
    vec = f"{prefix}x{lanes}"
    suffix = f"{q}_{tag}"
    lo, hi = 0, lanes - 1
    body = [f"{vec}_t a = vld1{suffix}(in), b = vld1{suffix}(in+{lanes});"]
    offset = 0

    def save(expr, mask=False):
        nonlocal offset
        store = f"vst1{q}_u{bits}((uint{bits}_t*)" if mask else f"vst1{suffix}("
        body.append(f"{store}(out+{offset}),{expr});")
        offset += lanes

    for op in ["add", "sub"] + (["mul"] if bits < 64 or kind == "f" else []):
        save(f"v{op}{suffix}(a,b)")
    if kind == "f":
        save(f"vdiv{suffix}(a,b)")
    else:
        for op in ("and", "orr", "eor", "qadd", "qsub"):
            save(f"v{op}{suffix}(a,b)")
        if bits < 64:
            save(f"vmvn{suffix}(a)")
            for op in ("hadd", "hsub", "rhadd", "abd", "max", "min"):
                save(f"v{op}{suffix}(a,b)")
            for op in ("addl", "subl", "abdl", "mull", "movl"):
                high = "_high" if q else ""
                args = "a" if op == "movl" else "a,b"
                expr = f"v{op}{high}_{tag}({args})"
                body.append(f"vst1q_{kind}{2*bits}(({base}{2*bits}_t*)(out+{offset}),{expr});")
                offset += 128 // bits
        for op in ("shl", "shr", "rshr", "sli", "sri", "sra", "rsra"):
            args = "a,b" if op in ("sli", "sri", "sra", "rsra") else "a"
            for shift in (3, bits-1 if op in ("shl", "sli") else bits):
                save(f"v{op}{q}_n_{tag}({args},{shift})")
        if q and bits > 8:
            for op in ("shrn", "rshrn"):
                half = bits // 2
                narrow = f"v{op}_n_{tag}(a,{half})"
                body.append(f"vst1_{kind}{half}(({base}{half}_t*)(out+{offset}),{narrow});")
                offset += lanes // 2
            for op in ["movn", "qmovn"] + (["qmovun"] if kind == "s" else []):
                head, family = ("u", "uint") if op == "qmovun" else (kind, base)
                body.append(f"vst1_{head}{half}(({family}{half}_t*)(out+{offset}),v{op}_{tag}(a));")
                offset += lanes // 2
    save(f"vext{suffix}(a,b,{hi})")
    if kind != "u":
        save(f"vneg{suffix}(a)")
    for op in ("ceq", "clt", "cle", "cgt", "cge"):
        save(f"v{op}{suffix}(a,b)", True)
    save(f"vbsl{suffix}(vclt{suffix}(a,b),a,b)")
    save(f"vdup{q}_n_{tag}(vget{q}_lane_{tag}(a,{hi}))")
    save(f"vmov{q}_n_{tag}(in[1])")
    save(f"vld1{q}_dup_{tag}(in+2)")
    save(f"vset{q}_lane_{tag}(in[3],a,{hi})")
    save(f"vld1{q}_lane_{tag}(in+4,b,{lo})")
    body.append(f"vst1{q}_lane_{tag}(out+{offset},b,{hi});")
    offset += lanes
    if q:
        save(f"vcombine_{tag}(vget_high_{tag}(a),vget_low_{tag}(b))")
    for other, size in types:
        src = other + str(size)
        if src != tag:
            save(f"vreinterpret{q}_{tag}_{src}(vreinterpret{q}_{src}_{tag}(a))")
    for count in (2, 3, 4):
        var = f"g{count}"
        body.append(f"{vec}x{count}_t {var}=vld{count}{suffix}(in+1);")
        # Check each deinterleaved vector before changing the input to STn.
        for lane in range(count):
            save(f"{var}.val[{lane}]")
        body.append(f"{var}.val[0]=b;")
        body.append(f"vst{count}{suffix}(out+{offset},{var});")
        offset += lanes*count
        body.append(f"{var}=vld{count}{q}_dup_{tag}(in);")
        body.append(f"vst{count}{suffix}(out+{offset},{var});")
        offset += lanes*count
        body.append(f"{var}=vld{count}{q}_lane_{tag}(in+1,{var},{hi});")
        body.append(f"vst{count}{q}_lane_{tag}(out+{offset},{var},{hi});")
        offset += count
        body.append(f"vst{count}{suffix}(out+{offset},{var});")
        offset += lanes*count

    init = "(int)(next()%801)-400" if kind == "f" else "next()"
    signature = f"void {name}({typ} *out, const {typ} *in)"
    sample = rf"""
    {{
        {typ} in[{4*lanes+1}], got[{offset+2}], want[{offset+2}];
        for (unsigned j=0; j<{4*lanes+1}; ++j) {{
            in[j] = ({typ})({init});
            if (in[j] == 0) in[j] = 1;
        }}
        if (!(i%4)) in[0] = in[{lanes}];
        memset(got,0xa5,sizeof got);
        memset(want,0xa5,sizeof want);
        {name}(got+1,in);
        ref_{name}(want+1,in);
        for (unsigned j=0; j<sizeof got; ++j)
            if (((unsigned char*)got)[j] != ((unsigned char*)want)[j]) {{
                fprintf(stderr,"{name} iteration %u byte %u got %02x expected %02x\n",
                    i,j,((unsigned char*)got)[j],((unsigned char*)want)[j]);
                return 1;
            }}
    }}"""
    return signature, " {\n    " + "\n    ".join(body) + "\n}\n", sample, offset*bits//8


cases = [intrinsic_test(kind, bits, q) for kind, bits in types for q in ("", "q")]
header = "#include <arm_neon.h>\n"
program = header + "".join(sig + body for sig, body, _, _ in cases)
reference = header + "".join(sig + ";\n" + sig.replace("check_", "ref_check_") + body
                             for sig, body, _, _ in cases)
reference += """
#include <stdio.h>
#include <string.h>
static unsigned long long next(void) {
    static unsigned long long seed = 123456789;
    seed = seed*6364136223846793005ULL + 1442695040888963407ULL;
    return seed ^ (seed >> 33);
}
int main(void) {
    for (unsigned i=0; i<512; ++i) {
""" + "".join(case[2] for case in cases) + "\n    }\n}\n"


def compile_test(*args, fail=False):
    proc = subprocess.run([exe, "--target=arm64-darwin", inc, *args], cwd=work,
                          text=True, capture_output=True, timeout=120)
    assert proc.returncode == int(fail), (args, proc.returncode, proc.stderr, proc.stdout)
    return dict(x.split("=", 1) for x in proc.stdout.split() if "=" in x)


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    (work / "neon.c").write_text(program)
    if native:
        (work / "ref.c").write_text(reference)
        subprocess.run(["clang", "-O1", "-ffp-contract=off", "-fwrapv", "-fno-strict-aliasing", "-c", "ref.c"], cwd=work, check=True)
    for mode in ([[], ["--native-pp"]] if darwin else [[]]):
        compile_test("--cpu", *mode, "neon.c")
        expected = (work / "neon.o").read_bytes()
        stats = compile_test("--check", *mode, "neon.c")
        assert int(stats["functions"]) == len(cases)
        assert int(stats["gpu_parsed"]) == (len(cases) if darwin else 0)
        assert (work / "neon.o").read_bytes() == expected
        if native:
            subprocess.run(["clang", "ref.o", "neon.o", "-o", "neon"], cwd=work, check=True)
            subprocess.run(["./neon"], cwd=work, check=True, timeout=20)
            print(stats["pp"], stats["gpu_parsed"], "GPU functions,", stats["gpu_parse_tokens"],
                  "definition tokens,", sum(case[3] for case in cases)*512, "bytes matched Apple ACLE")
    for bad in ("vgetq_lane_f32(a,4)", "vsetq_lane_f32(4,a,n)", "vld1q_lane_f32(p,a,4)",
                "vst1q_lane_f32(p,a,-1)", "vget_lane_f64(b,1)", "vaddq_f32(a,b)",
                "vld3q_lane_f32(p,vld3q_f32(p),4)", "vextq_f32(a,a,4)", "vshl_n_s64(c,64)", "vsra_n_s64(c,c,0)",
                "vrshrn_n_s64(vcombine_s64(c,c),33)"):
        (work / "bad.c").write_text(header + "void f(float32x4_t a,float64x1_t b,float *p,int n,int64x1_t c){"+bad+";}")
        compile_test("--check", "bad.c", fail=True)
    # No special treatment of an ordinary function with an ACLE name.
    (work / "plain.i").write_text("int vaddq_u8(int); int f(int i){return vaddq_u8(i);}")
    compile_test("--check", "plain.i")
    assert b"_vaddq_u8\0" in (work / "plain.o").read_bytes()
    print("gpucc ARM64 NEON tests passed")
