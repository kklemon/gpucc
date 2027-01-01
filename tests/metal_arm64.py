"""Validate Darwin objects on Linux and run them against Clang on Apple Silicon."""
from pathlib import Path
import os
import platform
import random
import struct
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
metal = sys.platform == "darwin"
target = "--target=arm64-darwin"


def run(*args, fail=False):
    result = subprocess.run([exe, target, *args], cwd=work, capture_output=True, text=True, timeout=90)
    if result.returncode != int(fail):
        raise AssertionError((args, result.returncode, result.stdout, result.stderr))
    return dict(x.split("=", 1) for x in result.stdout.split() if "=" in x)


def private_symbols(tables):
    at = 32
    for _ in range(struct.unpack_from("<I",tables,16)[0]):
        cmd, size = struct.unpack_from("<II",tables,at)
        if cmd == 2:  # LC_SYMTAB
            break
        at += size
    else:
        raise AssertionError("missing symbol table")
    sym, count, strings = struct.unpack_from("<III", tables, at+8)
    hidden = set()
    for at in range(sym, sym+16*count, 16):
        if tables[at+4] == 0x1f:
            start = strings+struct.unpack_from("<I",tables,at)[0]
            hidden.add(tables[start:tables.index(0,start)])
    return hidden


with tempfile.TemporaryDirectory() as d:
    work = Path(d)
    (work / "basic.c").write_text("""
        #if !defined(__arm64__) || !defined(__APPLE__)
        #error missing Darwin target
        #endif
        int add(int a, int b) { return a+b; }
        unsigned magic(void) { return MAGIC; }
        int last(int a, int b, int c, int d, int e, int f, int g, int h) { return h; }
        signed s(int x) { return (x / 3) + (x % 5) - (-x >> 2u) + (!x) + (x < 0); }
        int mixed(int a, unsigned b) { return a < b; }
    """)
    # Compare generated functions to the same expressions compiled into
    # the harness. Unsigned inputs keep wrapping arithmetic well defined.
    exprs = ["x", "y", "x - y - 3u", "~(+x) + -y * 6u", "x ^ y & 0xf0u | 010",
             "0b101u + (x >> (y & 31u))", "x << 3u", "x / (y | 1u)", "x % (y | 1u)",
             "x == y", "x != y", "x <= y", "x >= y", "x > y", "x < y", "!!x"]
    rng = random.Random(403)
    for _ in range(257):
        exp = "x"
        for _ in range(6):
            op = rng.choice(["+", "-", "*", "&", "|", "^"])
            exp = f"({exp} {op} (y + {rng.randrange(2**32)}u))"
        exprs.append(exp)
    (work / "expressions.i").write_text("".join(
        f"unsigned f{i}(unsigned x, unsigned y){{return {exp};}}\n" for i, exp in enumerate(exprs)))
    inputs = ["-DMAGIC=0xfedcab01u", "basic.c", "expressions.i"]
    run("--cpu", *inputs)
    expected = [(work / obj).read_bytes() for obj in ("basic.o", "expressions.o")]
    header = struct.unpack_from("<8I", expected[0])
    assert header[:5] == (0xfeedfacf, 0x100000c, 0, 1, 4)
    assert struct.unpack_from("<II", expected[0], 32 + header[5]) == (0x0b010000, 0xd65f03c0)
    assert b"_add\0" in expected[0] and b"_magic\0" in expected[0]
    for flags in (["--host-codegen"], []):
        stats = run("--check", *flags, *inputs)
        assert stats["target"] == "arm64-darwin" and int(stats["functions"]) == len(exprs)+5
        assert int(stats["gpu_parsed"]) == (len(exprs)+5 if metal and not flags else 0)
        assert expected == [(work / obj).read_bytes() for obj in ("basic.o", "expressions.o")]
    assert run("--bench", "2", "--copies", "3", "--check", "expressions.i")["units"] == "3"

    # More than one tile of fixups, a multi-chunk unaligned literal,
    # and a unit with zero-fill data and no function buffers.
    (work / "payload.i").write_text(
        'const char text[]="' + 'x'*32780 + '";\n'
        'const char *slots[]={' + ','.join('text+'+str(i) for i in range(513)) + '};\n')
    (work / "storage.i").write_text("int reserved[8192];\n")
    payloads = ["payload.i", "storage.i"]
    run("--cpu", *payloads)
    images = [(work / n).with_suffix(".o").read_bytes() for n in payloads]
    for opts in (["--host-macho"], [], ["--check"]):
        stats = run(*opts, *payloads)
        assert images == [(work / n).with_suffix(".o").read_bytes() for n in payloads]
        writing = metal and "--host-macho" not in opts
        assert int(stats["gpu_macho_objects"]) == (2 if writing else 0)
        assert int(stats["gpu_macho_bytes"]) == (sum(map(len,images)) if writing else 0)

    # Three distinct imports, two references to add, swapped operands,
    # zero arguments, and all eight incoming integer registers in use.
    (work / "calls.i").write_text("""
        extern int add(int, int);
        extern unsigned magic(void);
        extern int last(int,int,int,int,int,int,int,int);
        int plus(int a, int b) { return add(b + 3, (a * 2) - 1); }
        int twice(int x) { return add(x,x); }
        unsigned load(void) { return magic(); }
        int flip(int a,int b,int c,int d,int e,int f,int g,int h) { return last(h,g,f,e,d,c,b,a); }
    """)
    run("--check", "calls.i")
    calls = (work / "calls.o").read_bytes()
    reloc, count = struct.unpack_from("<II", calls, 32+72+56)
    assert count == 4
    entries = [struct.unpack_from("<II", calls, reloc+i*8) for i in range(count)]
    assert entries == sorted(entries, reverse=True)
    assert [e[1] for e in entries] == [0x2d000006, 0x2d000005, 0x2d000004, 0x2d000004]
    run("--cpu", "calls.i")
    assert (work / "calls.o").read_bytes() == calls
    run("--check", "calls.i")
    if metal and platform.machine() == "arm64":
        decls = "".join(f"unsigned f{i}(unsigned,unsigned);\n" for i in range(len(exprs)))
        checks = "".join(f"if(f{i}(x,y)!=({exp})) return 10;\n" for i, exp in enumerate(exprs))
        (work / "main.c").write_text(decls + """
            int add(int,int), s(int), mixed(int,unsigned);
            int last(int,int,int,int,int,int,int,int);
            unsigned magic(void);
            int plus(int,int), twice(int), flip(int,int,int,int,int,int,int,int);
            unsigned load(void);
            int main(void) {
                if (last(1,2,3,4,5,6,7,-8) != -8 || magic() != 0xfedcab01u) return 1;
                if (flip(8,7,6,5,4,3,2,1) != 8 || load() != magic()) return 4;
                for (int a = -1000; a <= 1000; a++) {
                    unsigned x = a * 0xd75da313u, y = a * 0x7231ae2bu;
                    if (add(a,4) != a+4 || mixed(a,y) != (a<y)) return 2;
                    if (plus(a,5) != 2*a+7 || twice(a) != 2*a) return 5;
                    if (s(a) != (a/3)+(a%5)-(-a>>2u)+(!a)+(a<0)) return 3;
        """ + checks + "}}")
        subprocess.run(["clang", "main.c", "basic.o", "calls.o", "expressions.o", "-o", "native"],
                       cwd=work, check=True)
        subprocess.run([work / "native"], check=True, timeout=10)
        (work / "entry.c").write_text("extern int add(int,int); int main(void){return add(43,-43);}")
        run("--check", "entry.c")
        subprocess.run(["clang", "entry.o", "basic.o", "-o", "direct"], cwd=work, check=True)
        subprocess.run([work / "direct"], check=True, timeout=10)

    # A mixture of the compact and statement paths with both external and
    # local call targets. Clang compiles a separately named reference copy.
    flow_source = """
        extern int bump(int);
        extern unsigned high(unsigned);
        extern int touch(int);
        int mix(int x, int y);
        int square(int x) { return x*x; }
        int recurse(int n) {
            if (n < 2) return 1;
            return recurse(n-1) + recurse(n-2);
        }
        int walk(int x, int n) {
            int s = 1, i = x;
            for (int i=0; i<n; ++i) {
                if ((i & 3) == 2) continue;
                if (i>12) break;
                int j = 0;
                while (j < 6) {
                    j++;
                    if (j == 2) continue;
                    if (j == 5) break;
                    s += mix(i,j);
                }
            }
            do {
                --n;
                if (n > 5) continue;
                if (n == 1) break;
                s -= n;
            } while (n > 0);
            { int s = 9; i += s; }
            return bump(square(3)) + s + i;
        }
        int mix(int x, int y) { return x*7-y; }
        int branch(int x, int y) {
            if (x)
                if (x < 0) return -y;
                else if (x == y) return 23;
                else return x;
            else return y-7;
        }
        int nested(int x, int y) {
            int old = x;
            x = bump(y);
            y += mix(bump(old), bump(x+2)) + mix(old, bump(x));
            return y + square(x) + bump(old);
        }
        unsigned bits(unsigned x, unsigned y) {
            unsigned a;
            a = high(x) >> 4;
            a += y; a -= 33u; a *= 13u; a /= 3u; a %= 101u;
            a <<= 8; a >>= 2; a ^= high(y); a &= 0xff00u; a |= 8;
            return a;
        }
        int guard(int a, int b) {
            int c = a && touch(b) || (b && touch(a));
            if (a || (b && touch(1))) c += 7;
            if (b) touch(b);
            return c;
        }
        int indices(int n) {
            int i = 0, s = 0;
            for (;;) {
                if (i == n) break;
                s += i;
                i++;
            }
            for (i = 1; i<n; i += 2) s -= i;
            return s;
        }
        int simple(int x) { return square(x); }
    """
    (work / "flow.c").write_text(flow_source)
    run("--cpu", "flow.c")
    obj = (work / "flow.o").read_bytes()
    reloc, count = struct.unpack_from("<II", obj, 32+72+56)
    instructions = 32 + struct.unpack_from("<I", obj, 20)[0]
    entries = [struct.unpack_from("<II", obj, reloc+i*8) for i in range(count)]
    assert len(entries) >= 16 and entries == sorted(entries, reverse=True)
    opcodes = [struct.unpack_from("<I", obj, instructions+addr)[0] for addr, _ in entries]
    assert set(opcodes) == {0x14000000, 0x94000000}
    for flags in (["--host-codegen"], ["--host-macho"], []):
        stats = run(*flags, "--check", *inputs, "flow.c")
        writing = metal and not flags
        assert int(stats["gpu_macho_objects"]) == (3 if writing else 0)
        assert int(stats["gpu_macho_bytes"]) == (sum(map(len,expected))+len(obj) if writing else 0)
        assert bool(int(stats["gpu_parsed"])) == (metal and "--host-codegen" not in flags)
        assert (work / "flow.o").read_bytes() == obj
        assert int(stats["arm_flow"]) >= 7
        if metal:
            assert int(stats["metal_submits"]) == (1 if "--host-codegen" in flags else 2 if flags else 3)
    stats = run("--bench", "3", "--copies", "5", "-j", "3", "--check", "flow.c")
    assert int(stats["arm_flow"]) == 35
    if metal and platform.machine() == "arm64":
        names = ["square", "recurse", "walk", "mix", "branch", "nested", "bits",
                 "guard", "indices", "simple"]
        subprocess.run(["clang", "-O2", *(f"-D{x}=ref_{x}" for x in names),
                        "-c", "flow.c", "-o", "ref.o"], cwd=work, check=True)
        (work / "compare.c").write_text("""
            static int hits;
            int touch(int x) { ++hits; return x; }
            int bump(int x) { return x+3; }
            unsigned high(unsigned x) { return x | 0x80000000u; }
            int branch(int,int), walk(int,int), nested(int,int), guard(int,int);
            int ref_branch(int,int), ref_walk(int,int), ref_nested(int,int), ref_guard(int,int);
            int recurse(int), indices(int), simple(int), ref_recurse(int), ref_indices(int), ref_simple(int);
            unsigned bits(unsigned,unsigned), ref_bits(unsigned,unsigned);
            int main(void) {
                for (int a=-25; a<=25; ++a) for(int b=0; b<20; ++b) {
                    if (walk(a,b)!=ref_walk(a,b)) return 1;
                    if (branch(a,b)!=ref_branch(a,b)) return 2;
                    if (nested(a,b)!=ref_nested(a,b)) return 3;
                    if (bits(a,b)!=ref_bits(a,b)) return 4;
                    hits=0;
                    int actual=guard(a,b), seen=hits;
                    hits=0;
                    int expected=ref_guard(a,b);
                    if (actual!=expected || seen!=hits) return 5;
                    if (indices(b)!=ref_indices(b)) return 6;
                    if (simple(a)!=ref_simple(a)) return 7;
                }
                for (int n=0; n<18; ++n) if (recurse(n)!=ref_recurse(n)) return 8;
            }
        """)
        subprocess.run(["clang", "compare.c", "ref.o", "flow.o", "-o", "compare"], cwd=work, check=True)
        subprocess.run([work / "compare"], check=True, timeout=10)

    # Darwin LP64, narrow parameter extensions, indirect memory accesses,
    # aliasing, pointer arithmetic, and values that must survive nested bl.
    memory = """
        extern unsigned long probe(long x, unsigned n);
        long promote(int a, unsigned b) { return (long)a + b; }
        unsigned long long roll(unsigned long long a, long b) {
            return (a << 17) ^ (a >> 37) ^ b ^ 0x8a001234fe67abcdULL;
        }
        long total(const short *p, unsigned n) {
            long s = 0;
            for (unsigned i = 0; i<n; ++i) s += p[i];
            return s;
        }
        void bump(short *p, unsigned n) {
            for (unsigned i=0; i<n; ++i) p[i] += i;
        }
        long local(int x) {
            short a[] = {x,2,-7,9};
            bump(a, 4);
            long r = total(a, sizeof a / sizeof *a);
            long *q = &r;
            *q += 3;
            return *q;
        }
        long span(long a[], int n) {
            long *p = a+n, *q = p-1;
            *q = p[-2] - a[0];
            q--;
            return (p-a)*1000 + *(1+q) - *q;
        }
        int nested_ptr(int **p, int x) {
            **p = x+7;
            int a[5] = {5, -3, x};
            a[3] = **p;
            return a[2] + a[3] + a[4] + sizeof(int *);
        }
        unsigned long via_call(int a, unsigned b) {
            return 0x100000000ul + probe(a,b) + (long)a + probe(-a,b);
        }
        long compare(long a, unsigned b) {
            if (a && b && a < b) return a % 31L;
            if (!a) return 42;
            return a / 7;
        }
        int narrow(signed char a, unsigned char b, short c, unsigned short d) {
            return a+b+c+d;
        }
        long constants(void) { return 0x7fffffffffffffffLL - 2147483648; }
        unsigned long high_bits(void) { return 18446744073709551615U; }
        int sizes(int n) { return sizeof(probe(n,0)) + sizeof(char) + sizeof(unsigned long); }
    """
    (work / "memory.c").write_text(memory)
    run("--cpu", "memory.c")
    mem = (work / "memory.o").read_bytes()
    for opts in (["--host-codegen"], []):
        stats = run("--check", *opts, "memory.c")
        assert (work / "memory.o").read_bytes() == mem
        assert stats["arm_flow"] == stats["functions"]
    if metal and platform.machine() == "arm64":
        (work / "memory_main.c").write_text("""
            long promote(int,unsigned), local(int), span(long *,int), compare(long,unsigned), constants(void);
            unsigned long long roll(unsigned long long,long);
            unsigned long via_call(int,unsigned), high_bits(void);
            int nested_ptr(int **,int), sizes(int), narrow(signed char,unsigned char,short,unsigned short);
            static int hits;
            unsigned long probe(long x, unsigned n) { ++hits; return x*0x123456789ul + n; }
            int main(void) {
                if (sizes(123)!=17 || hits || high_bits()!=~0ul || constants()!=0x7fffffff7fffffffL) return 1;
                for (int a=-10000; a<=10000; ++a) {
                    unsigned b=0xffeeeeffu-a;
                    unsigned long r=0xabcdef0123456789UL+a;
                    if (promote(a,b)!=(long)a+b) return 2;
                    if (roll(r,a)!=((r<<17) ^ (r>>37) ^ a ^ 0x8a001234fe67abcdULL)) return 3;
                    if (local(a)!=a+13) return 4;
                    long x[]={a,3,0x100000000L+a,5};
                    if (span(x,4)!=4000-a || x[3]!=0x100000000L) return 5;
                    int y=0, *p=&y;
                    if (nested_ptr(&p,a)!=2*a+15 || y!=a+7) return 6;
                    if (via_call(a,b)!=0x100000000ul+probe(a,b)+(long)a+probe(-a,b)) return 7;
                    long wide=(long)a*0x100000000L;
                    if (compare(wide,b)!=(wide<0 ? wide%31 : wide ? wide/7 : 42)) return 8;
                    if (narrow(a,a,a,a)!=(signed char)a+(unsigned char)a+(short)a+(unsigned short)a) return 9;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "memory_main.c", "memory.o", "-o", "memory"],
                       cwd=work, check=True)
        subprocess.run([work / "memory"], check=True, timeout=10)

    # File-private names must remain distinct across objects. Include
    # separate data-only output and unused externs, which need no import.
    (work / "globals.c").write_text(r"""
        static const long xs[] = {1, 2, -3, 0x23456789abcdefL};
        const long *pick = &xs[2];
        static int hits;
        extern int imported, unused;
        int out[8];
        char buf[16] = "OK";
        const char *s = "hello" "!\n";
        static int add(int x) { return x + imported; }
        long get(int x) { hits++; out[1]=add(x); return *pick+hits+xs[3]+out[1]; }
        const char *str(void) { return "test\t\101\x42"; }
        int strsz(void) { return sizeof("ABC") + '!' + '\n' + 'x'; }
        int shadow(int hits) { int imported = 9; return hits + imported; }
        int letter(void) { return '\xff'; }
    """)
    (work / "vars.i").write_text("""
        extern int imported;
        int imported = 25;
        int imported;
        int *link = &imported;
        unsigned char extra[4] = {255, 1};
        long zeros[2];
    """)
    (work / "globals_main.c").write_text(r"""
        extern long get(int);
        extern const char *str(void);
        extern int strsz(void), shadow(int), letter(void);
        extern int out[8], *link;
        extern char buf[16];
        extern unsigned char extra[4];
        extern long zeros[2];
        extern const char *s;
        static int hits = 456;
        int main(void) {
            if (get(7)!=0x23456789abcdefL+30 || get(8)!=0x23456789abcdefL+32) return 1;
            if (out[0] || out[1]!=33 || buf[0]!='O' || s[5]!='!') return 2;
            if (str()[5]!='A' || str()[6]!='B' || str()[7]!=0 || strsz()!=167) return 3;
            if (hits!=456 || shadow(4)!=13 || letter()!=-1) return 4;
            if (*link!=25 || extra[0]!=255 || extra[2] || zeros[1]) return 5;
            *link = 30;
            if (get(0)!=0x23456789abcdefL+30) return 6;
            return 0;
        }
    """)
    sources = ["globals.c", "vars.i", "globals_main.c"]
    run("--cpu", *sources)
    files = [work / Path(name).with_suffix(".o") for name in sources]
    objects = [path.read_bytes() for path in files]
    for opts in (["--host-codegen"], []):
        stats = run("--check", *opts, *sources)
        assert int(stats["gpu_parsed"]) == (7 if metal and not opts else 0)
        assert objects == [path.read_bytes() for path in files]
    data_obj = objects[0]
    assert b"_unused\0" not in data_obj and b"_imported\0" in data_obj
    assert struct.unpack_from("<I", data_obj, 32+64)[0] == 4
    for i, section in enumerate([b"__text", b"__const", b"__data", b"__bss"]):
        start = 32+72+80*i
        assert data_obj[start:start+16].rstrip(b"\0") == section
        at, n = struct.unpack_from("<II", data_obj, start+56)
        kinds = [struct.unpack_from("<I", data_obj, at+8*j+4)[0] >> 24 for j in range(n)]
        if not i:
            assert set(kinds) == {0x2d, 0x3d, 0x4c, 0x5d, 0x6c}
        else:
            assert kinds == ([0x0e, 0x0e] if i == 2 else [])
    assert run("--check", "vars.i")["functions"] == "0"
    if metal and platform.machine() == "arm64":
        for main in ("globals_main.c", "globals_main.o"):
            subprocess.run(["clang", "-O2", main, "globals.o", "vars.o", "-o", "globals"],
                           cwd=work, check=True)
            subprocess.run([work / "globals"], check=True, timeout=10)

    # Darwin stack args are naturally packed for fixed parameters and
    # eight-byte aligned for variadic ones. Check both sides of the ABI.
    (work / "abi.c").write_text(r"""
        extern int snprintf(char *, unsigned long, const char *, ...);
        extern long oracle(int,int,int,int,int,int,int,int,signed char,short,int,long);
        long own(int a,int b,int c,int d,int e,int f,int g,int h,signed char i,short j,int k,long l) {
            return a+2*b+3*c+4*d+5*e+6*f+7*g+8*h+9*i+10*j+11*k+12*l;
        }
        long sum(int n,...) {
            __builtin_va_list ap,q;
            __builtin_va_start(ap,n);
            __builtin_va_copy(q,ap);
            long s=0;
            for(int i=0;i<n;i++) s+=__builtin_va_arg(ap,long);
            s+=__builtin_va_arg(q,long);
            __builtin_va_end(q);
            __builtin_va_end(ap);
            return s;
        }
        long mixed_var(int a,int b,int c,int d,int e,int f,int g,int h,int i,...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,i);
            int j=__builtin_va_arg(ap,int);
            long k=__builtin_va_arg(ap,long);
            __builtin_va_end(ap);
            return i+j*3L+k;
        }
        long run(int n, char *buf) {
            long v=n+oracle(1,2,3,4,5,6,7,8,n,n,n,0x123456789L);
            snprintf(buf,128,"%d %s %ld %ld",n,"value",v,sum(2,1L,sum(2,5L,6L)));
            return v+mixed_var(1,2,3,4,5,6,7,8,n,-2,3L);
        }
    """)
    run("--cpu", "abi.c")
    abi = (work / "abi.o").read_bytes()
    stats = run("--check", "abi.c")
    assert int(stats["gpu_parsed"]) == (4 if metal else 0)
    assert (work / "abi.o").read_bytes() == abi
    if metal and platform.machine() == "arm64":
        (work / "abi_main.c").write_text(r"""
            #include <stdio.h>
            #include <string.h>
            long own(int,int,int,int,int,int,int,int,signed char,short,int,long);
            long sum(int,...),run(int,char *),mixed_var(int,int,int,int,int,int,int,int,int,...);
            long oracle(int a,int b,int c,int d,int e,int f,int g,int h,signed char i,short j,int k,long l) {
                return a+2*b+3*c+4*d+5*e+6*f+7*g+8*h+9*i+10*j+11*k+12*l;
            }
            int main(void) {
                if (sum(3,1L,2L,3L)!=7) return 1;
                for (int n=-200000;n<=200000;n+=37) {
                    char s[128],buf[128];
                    long o=oracle(1,2,3,4,5,6,7,8,n,n,n,0x123456789L);
                    if (own(1,2,3,4,5,6,7,8,n,n,n,0x123456789L)!=o) return 2;
                    if (mixed_var(1,2,3,4,5,6,7,8,n,n,o)!=o+4L*n) return 3;
                    if (run(n,buf)!=o+2*n-3) return 4;
                    snprintf(s,sizeof s,"%d value %ld 18",n,o+n);
                    if (strcmp(s,buf)) return 5;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "abi_main.c", "abi.o", "-o", "abi"], cwd=work, check=True)
        subprocess.run([work / "abi"], check=True, timeout=10)

    # Scalar floating point with independent register banks, named stack
    # parameters, default argument promotions, and IEEE unordered comparisons.
    (work / "fp.c").write_text(r"""
        static double table[] = {1.5, -2.25, 0x1.8p+3, 4};
        float fcalc(float a, float b, int c) { return -(a*b)+(b+c)/1.25f; }
        double dcalc(float x, double y, int i) {
            double t = x+y;
            t *= table[i&3];
            t++;
            return t-0.125;
        }
        double wide(unsigned long x) { return (double)x; }
        unsigned long narrow_fp(double x) { return (unsigned long)x; }
        float round_fp(double x) { return (float)x; }
        long trunc_fp(float x) { return (long)x; }
        int compare_fp(double a,double b) {
            return (a==b) + 2*(a!=b) + 4*(a<b) + 8*(a>b) + 16*(a<=b) + 32*(a>=b);
        }
        int truth_fp(double x) {
            int r = !x + 2*(_Bool)x + 4*(x && 0.25) + 8*(0.0 || x);
            if (x) r+=16;
            return r;
        }
        double vsum(int n,...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,n);
            double s=0;
            for(int i=0;i<n;i++) s+=__builtin_va_arg(ap,double);
            __builtin_va_end(ap);
            return s;
        }
        double many(int a,double b,int c,double d,double e,double f,double g,double h,
                    double i,double j,double k,float l,int m) {
            return a+2*b+3*c+4*d+5*e+6*f+7*g+8*h+9*i+10*j+11*k+12*l+13*m;
        }
        extern double oracle_fp(int,double,int,double,double,double,double,double,
                                double,double,double,float,int);
        double invoke(float f, int x) {
            return vsum(3, f, 2.5, f+1.0f)+oracle_fp(x,f,x+1,2,3,4,5,6,7,8,9,f+1,x+2);
        }
        extern float bounce(float, int, double);
        float again(float f) { return bounce(f,7,2.25); }
        double dot(const double *x, const float *y,int n) {
            double sum=0.0;
            for(int i=0;i<n;i++) sum+=x[i]*y[i];
            return sum;
        }
    """)
    run("--cpu", "fp.c")
    fp = (work / "fp.o").read_bytes()
    for opts in (["--host-codegen"], []):
        stats = run("--check", *opts, "fp.c")
        assert int(stats["gpu_parsed"]) == (13 if metal and not opts else 0)
        assert (work / "fp.o").read_bytes() == fp
    if metal and platform.machine() == "arm64":
        (work / "fp_main.c").write_text(r"""
            #include <math.h>
            double dcalc(float,double,int),wide(unsigned long),vsum(int,...),invoke(float,int);
            float fcalc(float,float,int),round_fp(double),again(float);
            unsigned long narrow_fp(double);
            long trunc_fp(float);
            int compare_fp(double,double),truth_fp(double);
            double dot(const double *,const float *,int);
            double many(int,double,int,double,double,double,double,double,double,double,double,float,int);
            double oracle_fp(int a,double b,int c,double d,double e,double f,double g,double h,
                             double i,double j,double k,float l,int m) {
                return a+2*b+3*c+4*d+5*e+6*f+7*g+8*h+9*i+10*j+11*k+12*l+13*m;
            }
            float bounce(float x,int i,double y) { return x+i-y; }
            int main(void) {
                double t[]={1.5,-2.25,12.0,4.0}, edge[]={-0.0,0.0,NAN,INFINITY,-INFINITY,0.5,-1,1};
                float y[]={3.5f,-0.5f,2.0f,-1.0f};
                if (dot(t,y,4)!=26.375 || vsum(3,1.0,2.0,-0.25)!=2.75) return 1;
                for (int i=0;i<8;i++) {
                    double a=edge[i];
                    if (truth_fp(a)!=(a ? 30 : 1)) return 2;
                    for (int j=0;j<8;j++) {
                        double b=edge[j];
                        if (compare_fp(a,b)!=(a==b)+2*(a!=b)+4*(a<b)+8*(a>b)+16*(a<=b)+32*(a>=b)) return 3;
                    }
                }
                for (int i=-10000;i<=10000;i++) {
                    float a=i/7.0f,b=i/11.0f;
                    double z=i/13.0;
                    if (fcalc(a,b,i)!=-(a*b)+(b+i)/1.25f) return 4;
                    if (dcalc(a,z,i)!=(a+z)*t[i&3]+1-0.125) return 5;
                    unsigned long u=(unsigned long)i*0x31415926535897UL;
                    if (wide(u)!=(double)u || narrow_fp((double)(u>>1)+0x1p63)!=(unsigned long)((double)(u>>1)+0x1p63)) return 6;
                    if (round_fp(z)!=(float)z || trunc_fp(a)!=(long)a || again(a)!=bounce(a,7,2.25)) return 7;
                    double v=oracle_fp(i,a,i+1,2,3,4,5,6,7,8,9,a+1,i+2);
                    if (many(i,a,i+1,2,3,4,5,6,7,8,9,a+1,i+2)!=v) return 8;
                    if (invoke(a,i)!=(double)a+2.5+(a+1.0f)+v) return 9;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "-ffp-contract=off", "fp_main.c", "fp.o", "-o", "fp"],
                       cwd=work, check=True)
        subprocess.run([work / "fp"], check=True, timeout=10)

    # Functions can exceed the original fixed 32 fixups, 512 instructions
    # and 1024 tokens. Mix sizes and copy batches to test slice boundaries.
    (work / "large.i").write_text(
        "int g(void){return 1;} int n=2; int large(){return " +
        "+".join(["g()+n"]*180) + ";} int tail(){long a[480]={1};return large()-540+a[479]+a[0]-1;}")
    run("--cpu", "large.i")
    large = (work / "large.o").read_bytes()
    run("--check", "large.i")
    assert (work / "large.o").read_bytes() == large
    assert int(run("--check", "--bench", "2", "--copies", "7", "large.i")["functions"]) == 21
    if metal and platform.machine() == "arm64":
        (work / "large_main.c").write_text("int tail(void); int main(void){return tail();}")
        subprocess.run(["clang", "large_main.c", "large.o", "-o", "large"], cwd=work, check=True)
        subprocess.run([work / "large"], cwd=work, check=True, timeout=10)

    effects = """
        extern int notify(int);
        int side(int condition, int *x, int *y) {
            return condition ? notify((*x)++) : condition < -1 ? -7 : notify(--*y);
        }
        long choose(int n, unsigned x) { return n ? n : (long)x; }
        double mix_if(int n,float f) { return n ? n : f ? 3.5 : -4.25; }
        int *which(int *a,int *b,int c) { return c ? a : b; }
        double inc_fp(double *p) { double a=(*p)++; return a+ ++*p; }
        int logic(int *n) { return (0 && ++*n) + (1 || ++*n) + sizeof((*n)++); }
        int chain(int x) { int y=1,z=2; return (z += y = x*3) + 4; }
        int assign(int *p,int n) { return (*p = n) ? (*p *= 5) : (*p -= 9); }
        unsigned reverse(unsigned x) { return __builtin_bswap32(x); }
        unsigned long rev64(unsigned long x) { return __builtin_bswap64(x); }
        unsigned rev16(unsigned short x) { return __builtin_bswap16(x); }
        unsigned accumulate(const unsigned char *buf, unsigned long n) {
            unsigned total=0;
            while(n--) total += *buf++;
            return total;
        }
    """
    (work / "effects.c").write_text(effects)
    run("--cpu", "effects.c")
    side_obj = (work / "effects.o").read_bytes()
    stats = run("--check", "effects.c")
    assert int(stats["gpu_parsed"]) == (12 if metal else 0)
    assert (work / "effects.o").read_bytes() == side_obj
    if metal and platform.machine() == "arm64":
        (work / "effects_main.c").write_text("""
            int side(int,int*,int*),logic(int*),chain(int),assign(int*,int);
            int *which(int*,int*,int);
            long choose(int,unsigned);
            unsigned reverse(unsigned),rev16(unsigned short),accumulate(const unsigned char*,unsigned long);
            unsigned long rev64(unsigned long);
            double mix_if(int,float),inc_fp(double*);
            int calls;
            int notify(int a) { ++calls;return a*2; }
            int main(void) {
                unsigned char buf[]={0,2,4,6,8,255};
                for (int n=0;n<=6;n++) if (accumulate(buf,n)!=(n==6 ? 275 : n*(n-1))) return 1;
                for (int a=-1024;a<=1024;a++) {
                    int x=3,y=4;
                    if (side(a,&x,&y)!=6 || x!=3+!!a || y!=4-!a || calls!=a+1025) return 2;
                    unsigned u=a*0x44332211u;
                    if (choose(a,u)!=(a?a:(long)u)) return 3;
                    if (mix_if(a,1)!=(a?a:3.5) || mix_if(a,-0.0f)!=(a?a:-4.25)) return 4;
                    if (which(&x,&y,a)!=(a?&x:&y)) return 5;
                    double f=a+0.125;
                    if (inc_fp(&f)!=2*a+2.25 || f!=a+2.125) return 6;
                    int z=0;
                    if (logic(&z)!=5 || z!=0 || chain(a)!=6+3*a) return 7;
                    if (assign(&z,a)!=(a?a*5:-9) || z!=(a?a*5:-9)) return 8;
                    if (reverse(u)!=__builtin_bswap32(u) || rev16(u)!=__builtin_bswap16(u) ||
                        rev64(u)!=__builtin_bswap64(u)) return 9;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "effects_main.c", "effects.o", "-o", "effects"],
                       cwd=work, check=True)
        subprocess.run([work / "effects"], cwd=work, check=True, timeout=10)

    (work / "aliases.c").write_text("""
        typedef unsigned long count_t;
        typedef count_t index_t;
        typedef const unsigned char *bytes_t;
        typedef double real;
        static int values[] = {[2]=30, [0]=10, [1]=20, [3]=40};
        static int *ptrs[3] = {[2]=values+3,[0]=values+1};
        count_t sum(bytes_t buf, index_t n) {
            count_t total = 0;
            for (index_t i=0; i<n; ++i) total += buf[i];
            return total;
        }
        real aliases(index_t n) {
            unsigned char a[] = {1,2,3,4};
            return (real)sum(a,n) + sizeof(index_t) + *ptrs[2] + *ptrs[0];
        }
        count_t known(void) {
            char a[24];
            return __builtin_object_size(a,0);
        }
        count_t unknown(char *p) { return __builtin_object_size(p,1); }
    """)
    run("--cpu", "aliases.c")
    aliases = (work / "aliases.o").read_bytes()
    run("--check", "aliases.c")
    assert (work / "aliases.o").read_bytes() == aliases
    if metal and platform.machine() == "arm64":
        (work / "sdk.c").write_text(r"""
            #include <stdio.h>
            #include <stdlib.h>
            #include <stdint.h>
            #include <stdbool.h>
            #include <stddef.h>
            #include <stdarg.h>
            #include <string.h>
            #include <math.h>
            extern double aliases(size_t);
            extern size_t known(void), unknown(char *);
            static double sum_va_double(int count, ...) {
                va_list ap;
                va_start(ap, count);
                double total = 0.0;
                for (int i = 0; i < count; i++) total += va_arg(ap, double);
                va_end(ap);
                return total;
            }
            static int fmt_wrapper(char *buf, size_t n, const char *fmt, ...) {
                va_list ap;
                va_start(ap, fmt);
                int r = vsnprintf(buf, n, fmt, ap);
                va_end(ap);
                return r;
            }
            int main(void) {
                uint64_t big = 0x123456789ABCDEF0ULL;
                if ((big >> 32) != 0x12345678ULL) return 1;
                char fbuf[64];
                fmt_wrapper(fbuf, sizeof(fbuf), "%s=%d,%.1f", "ok", 42, sum_va_double(2, 2.0, 1.5));
                if (strcmp(fbuf, "ok=42,3.5")!=0) return 2;
                if (aliases(4)!=78 || known()!=24 || unknown(fbuf)!=~0UL) return 3;
                float f = -0.0f;
                double d = NAN;
                long double ld = __builtin_infl();
                if (!signbit(f) || !isfinite(f) || isnormal(f)) return 4;
                if (!isnan(d) || isfinite(d) || isinf(d)) return 5;
                if (!isinf(ld) || isfinite(ld) || !isnormal(-1.0)) return 6;
                return 0;
            }
        """)
        run("--cpu", "sdk.c")
        sdk_ref = (work / "sdk.o").read_bytes()
        stats = run("--check", "sdk.c")
        assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) >= 3
        assert (work / "sdk.o").read_bytes() == sdk_ref
        subprocess.run(["clang", "sdk.o", "aliases.o", "-o", "sdk"], cwd=work, check=True)
        subprocess.run([work / "sdk"], cwd=work, check=True, timeout=10)

    callbacks = """
        typedef int (*binop)(int,int);
        typedef double (*transform)(double,int);
        static int add(int x,int y){return x+y;}
        static int mul(int x,int y){return x*y;}
        extern int diff(int,int);
        extern int invoke_from_clang(binop,int,int);
        static binop table[] = {add, &mul, diff};
        int apply(binop fn,int a,int b){return fn(a,b);}
        int dispatch(int i,int x,int y){return table[i](x,y);}
        int combine(int x,int y){
            binop fn = &add;
            return x+(*fn)(mul(x,y),apply(diff,x,y))+invoke_from_clang(mul,x,y);
        }
        binop pick(int n){return n ? mul : diff;}
        int nested(int a,int b){return pick(a>0)(a,b);}
        double calc(transform f,double x){return f(x,2)+f(x+1,3);}
    """
    (work / "callbacks.c").write_text(callbacks)
    run("--cpu", "callbacks.c")
    cb = (work / "callbacks.o").read_bytes()
    stats = run("--check", "callbacks.c")
    assert int(stats["gpu_parsed"]) == (8 if metal else 0)
    assert (work / "callbacks.o").read_bytes() == cb
    if metal and platform.machine() == "arm64":
        (work / "callback_main.c").write_text("""
            typedef int (*binop)(int,int);
            int diff(int x,int y){return x-y;}
            int invoke_from_clang(binop f,int x,int y){return f(x,y);}
            double bump(double a,int b){return (a+1)*b;}
            int apply(binop,int,int),dispatch(int,int,int),combine(int,int),nested(int,int);
            binop pick(int);
            double calc(double (*)(double,int),double);
            int main(void) {
                for(int x=-2000;x<=2000;x++) {
                    int y=42-x;
                    if(apply(diff,x,y)!=x-y || dispatch(0,x,y)!=x+y) return 1;
                    if(dispatch(1,x,y)!=x*y || dispatch(2,x,y)!=x-y) return 2;
                    if(combine(x,y)!=x+x*y+(x-y)+x*y) return 3;
                    if(pick(0)!=diff || pick(1)(x,y)!=x*y) return 4;
                    if(nested(x,y)!=(x>0?x*y:x-y)) return 5;
                    if(calc(bump,x)!=bump(x,2)+bump(x+1,3)) return 6;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "callback_main.c", "callbacks.o", "-o", "callbacks"],
                       cwd=work, check=True)
        subprocess.run([work / "callbacks"], cwd=work, check=True, timeout=10)

    (work / "control.c").write_text("""
        int tick(void) {
            static int n=10;
            n+=5;
            { int n=13; n++; }
            { static int n=77; n+=10; }
            return n;
        }
        int tick_other(void) { static int n=1,m; return n++ + (m+=3); }
        const char *name(void) { return __func__; }
        int select_case(long n) {
            int v=0;
            switch (n) {
                case -1: v+=10;
                case 1: v+=20; break;
                default: v=-1; break;
                case 0x100000001L: return 44;
                case 3: case 4: v=99; break;
            }
            return v;
        }
        int nested_switch(int a) {
            int n=0;
            for(int i=0; i<a; i++) {
                switch(i%3) {
                    case 0: continue;
                    case 1: switch(i%4) { case 1: n+=3; break; default: n++; } break;
                    default: n+=2;
                }
                n+=10;
            }
            return n;
        }
        int steps(int n) {
            int result=0;
            goto test;
        repeat:
            result+=n;
            if(n==1) goto done;
            n--;
        test:
            if (n>0) goto repeat;
        done:
            return result;
        }
    """)
    run("--cpu", "control.c")
    control = (work / "control.o").read_bytes()
    stats = run("--check", "control.c")
    assert int(stats["gpu_parsed"]) == (6 if metal else 0)
    assert (work / "control.o").read_bytes() == control
    if metal and platform.machine() == "arm64":
        (work / "control_main.c").write_text("""
            #include <string.h>
            int tick(void),tick_other(void),select_case(long),nested_switch(int),steps(int);
            const char *name(void);
            int main(void) {
                if (strcmp(name(),"name") || tick()!=15 || tick()!=20 ||
                    tick_other()!=4 || tick_other()!=8) return 1;
                if (select_case(-1)!=30 || select_case(1)!=20 || select_case(2)!=-1 ||
                    select_case(3)!=99 || select_case(4)!=99 || select_case(0x100000001L)!=44) return 2;
                int sum=0;
                for (int i=0;i<1000;i++) {
                    if (steps(i)!=i*(i+1)/2 || nested_switch(i)!=sum) return 3;
                    if (i%3) sum+=10+(i%3==2?2:(i%4==1?3:1));
                }
            }
        """)
        subprocess.run(["clang", "-O2", "control_main.c", "control.o", "-o", "control"],
                       cwd=work, check=True)
        subprocess.run([work / "control"], cwd=work, check=True, timeout=10)

    (work / "vla.c").write_text("""
        extern long inspect(long *,int,int,int,int,int,int,int,int,int);
        long arrays(int n) {
            long sum=0;
            long values[n];
            for(int i=0;i<n;i++) {values[i]=i+1;sum+=values[i];}
            {
                unsigned char bytes[n+1];
                bytes[n]=7;
                sum+=bytes[n]+sizeof(bytes)+sizeof(values);
            }
            return sum+inspect(values,n,1,2,3,4,5,6,7,8);
        }
        long many_arrays(int n) {
            long sum=0;
            for(int i=0;i<15000;++i) {
                char tmp[n];
                tmp[n-1]=3;
                if (i%2==0) continue;
                sum+=tmp[n-1];
            }
            return sum;
        }
    """)
    run("--cpu", "vla.c")
    vla = (work / "vla.o").read_bytes()
    stats = run("--check", "vla.c")
    assert int(stats["gpu_parsed"]) == (2 if metal else 0)
    assert (work / "vla.o").read_bytes() == vla
    if metal and platform.machine() == "arm64":
        (work / "vla_main.c").write_text("""
            long arrays(int), many_arrays(int);
            long inspect(long *p,int n,int a,int b,int c,int d,int e,int f,int g,int h) {
                return p[n-1]+a+b+c+d+e+f+g+h;
            }
            int main(void) {
                for(int n=1;n<=1000;n++)
                    if (arrays(n)!=n*(n+1)/2+10*n+44) return 1;
                if (many_arrays(4096)!=22500) return 2;
            }
        """)
        subprocess.run(["clang", "-O2", "vla_main.c", "vla.o", "-o", "vla"], cwd=work, check=True)
        subprocess.run([work / "vla"], cwd=work, check=True, timeout=10)

    # Exercise both directions of the Darwin aggregate ABI against Clang.
    records = """
        struct Mixed { int lo; long hi; };
        struct HFA { double a,b,c; };
        struct Large { long a,b,c,d; };
        struct Bits { unsigned a:3; int b:5; unsigned c:10; int :0; short d; };
        union Word { unsigned u; float f; };
        #pragma pack(push, 2)
        typedef struct Packed { char tag; int offset; short flags; } Packed;
        #pragma pack(pop)
        typedef struct { char tag; Packed data; int count; } Container;
        typedef Container *Entry;
    """
    (work / "records.c").write_text(records + """
        extern struct Mixed flip(struct Mixed,int);
        extern struct HFA shuffle(struct HFA,double);
        extern struct Large change(struct Large,long);
        struct Mixed integer_pair(int lo,long hi) {
            struct Mixed v={.hi=hi,.lo=lo};
            return flip(v,3);
        }
        struct HFA floating(struct HFA p,double x) {
            return shuffle((struct HFA){p.c,p.a,p.b},x);
        }
        struct Large big(struct Large p,long offset) {
            struct Large result=change(p,offset);
            result.c+=p.a;
            return result;
        }
        int fields(struct Bits *s, int value) {
            s->b=value;
            s->c=731;
            return s->a+s->b+s->c+s->d;
        }
        long container(Entry entries,int index) {
            Entry item=entries+index;
            item->data.offset+=item->count;
            return sizeof(Container)+sizeof(Packed)+item->data.offset+(item-entries);
        }
        unsigned reinterpret_word(float value) {
            union Word w;
            w.f=value;
            return w.u;
        }
    """)
    run("--cpu", "records.c")
    aggregate = (work / "records.o").read_bytes()
    stats = run("--check", "records.c")
    assert int(stats["gpu_parsed"]) == (6 if metal else 0)
    assert (work / "records.o").read_bytes() == aggregate
    if metal and platform.machine() == "arm64":
        (work / "records_main.c").write_text(records + """
            struct Mixed integer_pair(int,long);
            struct HFA floating(struct HFA,double);
            struct Large big(struct Large,long);
            int fields(struct Bits*,int);
            unsigned reinterpret_word(float);
            long container(Entry,int);
            struct Mixed flip(struct Mixed p,int k) {
                return (struct Mixed){p.lo+k,p.hi-k};
            }
            struct HFA shuffle(struct HFA p,double x) {
                return (struct HFA){p.a+x,p.b-x,p.c+x};
            }
            struct Large change(struct Large p,long n) {
                p.a+=n;
                p.d-=n;
                return p;
            }
            int main(void) {
                Container list[3]={{0}};
                list[2].data.offset=87;
                list[2].count=17;
                if(container(list,2)!=sizeof(Container)+sizeof(Packed)+106 ||
                   list[2].data.offset!=104 || list[1].data.offset) return 6;
                for (int n=-2048;n<=2048;n++) {
                    long w=n*0x100000007L;
                    struct Mixed m=integer_pair(n,w);
                    if (m.lo!=n+3 || m.hi!=w-3) return 1;
                    struct HFA f=floating((struct HFA){1.25,3.5,-5.0},n);
                    if (f.a!=-5.0+n || f.b!=1.25-n || f.c!=3.5+n) return 2;
                    struct Large b=big((struct Large){w,3,5,7},n);
                    if (b.a!=w+n || b.b!=3 || b.c!=w+5 || b.d!=7-n) return 3;
                    struct Bits s={5,1,0,-123};
                    int v=n%16;
                    if (fields(&s,v)!=5+v+731-123 || s.b!=v || s.c!=731 || s.d!=-123) return 4;
                    union Word test={.f=n*0.25f};
                    if (reinterpret_word(test.f)!=test.u) return 5;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "records_main.c", "records.o", "-o", "records"],
                       cwd=work, check=True)
        subprocess.run([work / "records"], cwd=work, check=True, timeout=10)

        # Unmodified project suite, including real SDK headers. Only the
        # link step uses Clang after gpucc has emitted the Mach-O object.
        torture = Path(__file__).resolve().with_name("c99_torture.c")
        stats = run("--check", torture)
        assert stats["functions"] == stats["gpu_parsed"] and int(stats["functions"]) >= 17
        subprocess.run(["clang", "c99_torture.o", "-o", "torture"], cwd=work, check=True)
        output = subprocess.check_output([work / "torture"], cwd=work, text=True, timeout=10)
        assert "39 PASSED, 0 FAILED" in output, output
        print("Darwin", output.strip(), "GPU functions", stats["gpu_parsed"])
        pp = run("--check", "--native-pp", torture)
        assert pp["pp"] == "native" and pp["gpu_parsed"] == pp["functions"]
        assert pp["pp_fused"] == "1" and int(pp["pp_candidates"]) > 0
        subprocess.run(["clang", "c99_torture.o", "-o", "native_torture"], cwd=work, check=True)
        assert subprocess.check_output([work / "native_torture"], cwd=work, text=True, timeout=10) == output

    # Cross-unit addresses, table layouts, forward types and single
    # instruction GNU asm. Keep a prefix file in the second invocation
    # to catch symbol names derived from absolute token numbers.
    (work / "tables.i").write_text("""
        typedef enum { FIRST=1<<1, SECOND, LAST } Kind;
        typedef struct Link *Chain;
        typedef struct Info Info;
        struct Link { Chain next; const Info *info; int value; };
        struct Info { int count; };
        struct Entry {
            union { int low; unsigned raw; } word;
            int values[2+1];
            int (*op)(int);
        };
        extern const int adjust[];
        static int twice(int n) { return n*2; }
        static const struct Entry table[] = {
            {{4}, {1,2,3}, twice}, {{7}, {4,5}, twice}
        };
        static const unsigned rows[][3] = {{1,2,3}, {4,5}};
        int lookup(Chain list, int row, int col) {
            static const int bonus[] = {7,6,5};
            register int n=0;
            for(int i=0; i<2; i++, list=list->next)
                n+=list->value+list->info->count;
            Kind k=LAST;
            n+=table[row].op(table[row].values[col]);
            return n+rows[row][col]+table[row].word.low+bonus[col]+adjust[row]+k+sizeof(rows[0]);
        }
        struct Storage { unsigned char bytes[6003]; };
        void copy(struct Storage *out, const struct Storage *in) { *out=*in; }
        unsigned long instructions(unsigned long word,unsigned seed) {
            unsigned long swapped;
            unsigned bits;
            asm volatile("nop");
            asm volatile("" ::: "memory");
            asm ("rev %x0, %x1" : "=r"(swapped) : "r"(word));
            asm ("rbit %w0, %w1" : "=r"(bits) : "r"(seed));
            asm ("crc32b %w0,%w0,%w1" : "+r"(bits) : "r"(seed));
            asm ("crc32x %w0, %w0, %x1" : "+r"(bits) : "r"(word));
            return swapped ^ bits;
        }
    """)
    run("--cpu", "tables.i")
    tables = (work / "tables.o").read_bytes()
    for opcode in (0xd503201f, 0xdac00d28, 0x5ac00128, 0x1ac94108, 0x9ac94d08):
        assert struct.pack("<I", opcode) in tables
    stats = run("--check", "expressions.i", "tables.i")
    assert (work / "tables.o").read_bytes() == tables
    assert int(stats["gpu_parsed"]) == (len(exprs)+4 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "tables_main.c").write_text("""
            #include <string.h>
            #include <arm_acle.h>
            struct Info { int count; };
            struct Link { struct Link *next; const struct Info *info; int value; };
            const int adjust[]={-4,77};
            int lookup(struct Link*,int,int);
            struct Storage { unsigned char bytes[6003]; };
            void copy(struct Storage *,const struct Storage *);
            unsigned long instructions(unsigned long,unsigned);
            int main(void) {
                struct Info info={14};
                struct Link b={0,&info,2}, a={&b,&info,31};
                for(int r=0;r<2;r++) for(int c=0;c<3;c++) {
                    int item=r && c==2 ? 0 : 3*r+c+1;
                    int total=61+3*item+(r?7:4)+7-c+adjust[r]+4+12;
                    if (lookup(&a,r,c)!=total) return 1;
                }
                struct Storage in,out;
                for (unsigned i=0;i<sizeof in;i++) in.bytes[i]=(unsigned char)(i*7u+1);
                copy(&out,&in);
                if (memcmp(&in,&out,sizeof in)) return 2;
                for (unsigned i=0;i<10000;i++) {
                    unsigned long word=i*0xfccba00324327UL;
                    unsigned bits=__crc32b(__builtin_bitreverse32(i),i);
                    if (instructions(word,i)!=(__builtin_bswap64(word)^__crc32d(bits,word))) return 3;
                }
                return 0;
            }
        """)
        subprocess.run(["clang", "-O2", "tables_main.c", "tables.o", "-o", "tables"], cwd=work, check=True)
        subprocess.run([work / "tables"], cwd=work, check=True, timeout=10)

    # Match GNU C dispatch, callback declarators and bounds queries
    # against the platform compiler. In particular a ternary can jump
    # directly to a branch consuming the false arm's final comparison.
    (work / "dispatch.c").write_text("""
        typedef struct Object Object;
        typedef unsigned char Row[sizeof(unsigned)*2];
        struct Object { int n; Row row; unsigned digits[2][3]; char data[1]; };
        typedef enum { A=3, B=1<<4 } Mode;
        static const struct { int value; } keys[(int)A] = {{1},{(int)~0u},{-7/2}};
        extern int (*choose(int, int (*)(int)))(int);
        static int step(int x) { return x*7; }
        int callback_factory(int x) {
            if (choose(0,(int (*)(int))0)) return 999;
            return choose(1,step)(x);
        }
        int dispatch(int k, int x) {
            static void *const jumps[] = {&&first, &&second, &&last, &&first};
            if ((unsigned)k >= 4) return -1;
            goto *jumps[k];
            first: return x+keys[0].value;
            second: return x+keys[1].value;
            last: return x+keys[2].value;
        }
        int select_value(int c, int x, int y) {
            if (c ? x!=0 : y>4) return 7;
            return -2;
        }
        int modes(Mode k) {
            struct Inner { char c; long v; };
            switch(k) {
            case ((1 << 4) | A): return __builtin_offsetof(struct Inner,v);
            case (B+1): return 22;
            default: return __builtin_expect(k<0,0) ? -1 : 0;
            }
        }
        unsigned long bounds(Object *obj) {
            if (__builtin_object_size(obj->data,0)!=~0ul ||
                __builtin_object_size(obj->row,1)!=8 ||
                __builtin_object_size(obj->row,0)!=~0ul) return 0;
            return sizeof(obj->digits[1]) + __builtin_offsetof(Object,digits[1]) +
                   sizeof(obj->data)+obj->digits[1][2];
        }
        double infinity(void) { return __builtin_huge_val(); }
    """)
    run("--cpu", "dispatch.c")
    dispatch = (work / "dispatch.o").read_bytes()
    stats = run("--check", "dispatch.c")
    assert (work / "dispatch.o").read_bytes() == dispatch
    assert int(stats["gpu_parsed"]) == (7 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "dispatch_main.c").write_text("""
            #include <stddef.h>
            #include <math.h>
            typedef struct Object {
                int n; unsigned char row[8]; unsigned digits[2][3]; char data[1];
            } Object;
            int (*choose(int c, int (*f)(int)))(int) { return c?f:0; }
            int callback_factory(int), dispatch(int,int), modes(int), select_value(int,int,int);
            unsigned long bounds(Object *);
            double infinity(void);
            int main(void) {
                Object o={0};
                o.digits[1][2]=723;
                if(bounds(&o)!=sizeof o.digits[1]+offsetof(Object,digits[1])+724) return 1;
                for(int i=-50;i<=50;i++) {
                    if(callback_factory(i)!=i*7) return 2;
                    for(int k=0;k<4;k++) {
                        int diff[]={1,-1,-3,1};
                        if(dispatch(k,i)!=i+diff[k]) return 3;
                        if(select_value(k,i,i+2)!=((k?i!=0:i+2>4)?7:-2)) return 4;
                    }
                }
                if (modes(19)!=8 || modes(17)!=22 || modes(-3)!=-1) return 5;
                if (infinity()!=INFINITY) return 6;
            }
        """)
        subprocess.run(["clang", "-O2", "dispatch_main.c", "dispatch.o", "-o", "dispatch"],
                       cwd=work, check=True)
        subprocess.run([work / "dispatch"], cwd=work, check=True, timeout=10)

    (work / "sections.i").write_text("""
        __attribute__((section(".init.text")))
        int init_fn(int x) { return x*3+1; }
        __attribute__((section(".init.data")))
        int init_var=42;
        typedef int (*initcall_t)(int);
        static const initcall_t __used_initcall __attribute__((used, section(".initcall6.init"))) = init_fn;
        __attribute__((weak))
        int weak_func(void) { return 111; }
        int real_target(int a) { return a+77; }
        int alias_target(int a) __attribute__((alias("real_target")));
        __attribute__((section("__DATA,__special"),aligned(64))) int counter;
        __attribute__((section("__TEXT,__custom,regular,pure_instructions"),aligned(32)))
        int custom_fn(int x) {counter++;return init_fn(x)+real_target(x);}
        long bss[8];
        int main(void) {
         if (init_var!=42||init_fn(10)!=31||__used_initcall(7)!=22) return 1;
         if (alias_target(23)!=100||custom_fn(10)!=118||counter!=1) return 2;
         if (bss[0]!=0||((unsigned long)&counter&63)) return 3;
         if (weak_func()!=111) return 4;
         return 0;
        }
    """)
    # The external assertion has no definition. A reference in the
    # controlling expression of _Generic or any unchosen arm must vanish.
    (work / "pick.i").write_text(r"""
        int dead(void);
        int triple(int n) { return n*3; }
        int choose(int n) {
            if (0) dead();
            if (__builtin_constant_p(4*9)) n++; else dead();
            int x = _Generic(dead(), long: dead(), int: triple(n), default: dead());
            int y = __builtin_choose_expr(0, dead(), _Generic(x, default: dead(), int: triple(x)));
            if (!__builtin_types_compatible_p(signed int*,int*)) return -1;
            if (__builtin_constant_p(n) || !__builtin_constant_p(sizeof(long))) return -2;
            if (0 && dead()) return -3;
            if (1 || dead()) x++;
            __auto_type z = n + x + y;
            return __builtin_constant_p(9) ? triple(z) : dead();
        }
        int count(unsigned long x) {
            return __builtin_ffsll(x)+__builtin_popcountll(x)+__builtin_clzll(x)+__builtin_ctzll(x)
                   +__builtin_ffs(x)+__builtin_popcount(x)+__builtin_clz(x)+__builtin_ctz(x);
        }
        int char_test(void) { return (char)200 + '\xff' + (signed char)200; }
        int entry(int n) {
            if (n) goto inside;
            if (0) { inside: return triple(n); }
            return 7;
        }
    """)
    funcs, checks, prototypes = [], [], []
    for a in ("long", "unsigned long"):
        for b in ("long", "unsigned long"):
            for t in ("signed char", "unsigned char", "short", "unsigned short",
                      "int", "unsigned", "long", "unsigned long"):
                for op in ("add", "sub", "mul"):
                    name = f"over{len(funcs)}"
                    sig = f"_Bool {name}({a} x,{b} y,{t} *out)"
                    expr = f"__builtin_{op}_overflow(x,y,out)"
                    funcs.append(f"{sig} {{return {expr};}}\n")
                    prototypes.append(sig + ";\n")
                    checks.append(f"""{{ {t} actual,expect;
                        int flag={name}(x,y,&actual);
                        if (flag!=__builtin_{op}_overflow(({a})x,({b})y,&expect) || actual!=expect)
                            return {len(funcs)};
                    }}""")
    (work / "arithmetic.i").write_text("".join(funcs))
    extra = ["-funsigned-char", "sections.i", "pick.i", "arithmetic.i"]
    run("--cpu", *extra)
    objects = [work / name for name in ("sections.o", "pick.o", "arithmetic.o")]
    images = [path.read_bytes() for path in objects]
    assert b"_dead\0" not in images[1] and b"_alias_target\0" in images[0]
    for name in (b".init.text", b".init.data", b".initcall6.init", b"__custom", b"__special"):
        assert name+b"\0" in images[0]
    stats = run("--check", *extra)
    assert int(stats["gpu_parsed"]) == (10+len(funcs) if metal else 0)
    assert [obj.read_bytes() for obj in objects] == images
    if metal and platform.machine() == "arm64":
        info = subprocess.check_output(["nm", "-m", "sections.o"], cwd=work, text=True)
        assert "weak external _weak_func" in info and "[no dead strip] ___used_initcall" in info
        subprocess.run(["clang", "sections.o", "-o", "sections"], cwd=work, check=True)
        subprocess.run([work / "sections"], cwd=work, check=True, timeout=10)
        (work / "replace.c").write_text("int weak_func(void){return 40;}")
        subprocess.run(["clang", "sections.o", "replace.c", "-o", "override"], cwd=work, check=True)
        assert subprocess.run([work / "override"], cwd=work, timeout=10).returncode == 4

        (work / "overflow_main.c").write_text("".join(prototypes) + """
            int choose(int), count(unsigned long), char_test(void), entry(int);
            int check(unsigned long x,unsigned long y) {
            """ + "\n".join(checks) + """
                return 0;
            }
            int main(void) {
                if (char_test() != (char)200 + '\\xff' + (signed char)200) return 101;
                if (entry(9)!=27 || entry(0)!=7 || choose(6)!=276) return 102;
                unsigned long v[]={0,1,-1,127,128,255,32768,65535,1UL<<31,0xffffffff,
                                   1UL<<32,1UL<<63,(1UL<<63)-1};
                for(int i=0;i<13;i++) for(int j=0;j<13;j++) {
                    int r=check(v[i],v[j]);
                    if(r) return r;
                }
                unsigned long x=5;
                for(int k=1;k<=2048;k++) {
                    unsigned long y=x*6364136223846793005UL+1442695040888963407UL;
                    int r=check(x,y);
                    if(r) return r;
                    x=y;
                    if ((unsigned)x && count(x)!=__builtin_ffsll(x)+__builtin_popcountll(x)
                        +__builtin_clzll(x)+__builtin_ctzll(x)+__builtin_ffs(x)
                        +__builtin_popcount(x)+__builtin_clz(x)+__builtin_ctz(x)) return 103;
                }
            }
        """)
        subprocess.run(["clang", "-O2", "-funsigned-char", "overflow_main.c", "pick.o",
                        "arithmetic.o", "-o", "overflow"], cwd=work, check=True)
        subprocess.run([work / "overflow"], cwd=work, check=True, timeout=10)

        suite = Path(__file__).resolve().with_name("kernel_features_test.c")
        run("--cpu", "-funsigned-char", suite)
        obj_path = work / "kernel_features_test.o"
        ref = obj_path.read_bytes()
        stats = run("--check", "-funsigned-char", suite)
        assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) >= 6
        assert obj_path.read_bytes() == ref and b"__compiletime_assert_999" not in ref
        subprocess.run(["clang", obj_path, "-o", "features"], cwd=work, check=True)
        output = subprocess.check_output([work / "features"], cwd=work, text=True, timeout=10)
        assert "KERNEL FEATURES TEST: ALL PASSED" in output, output
        print("Darwin", output.strip(), "GPU functions", stats["gpu_parsed"])
        pp = run("--check", "--native-pp", "-funsigned-char", suite)
        assert pp["pp"] == "native" and pp["gpu_parsed"] == pp["functions"]
        assert pp["pp_fused"] == "1" and int(pp["pp_candidates"]) > 0
        subprocess.run(["clang", "kernel_features_test.o", "-o", "native_suite"], cwd=work, check=True)
        assert subprocess.check_output([work / "native_suite"], cwd=work, text=True, timeout=10) == output

    # Exercise signatures and casts past the first 64 interned types.
    more = "".join(f"typedef int (*F{i})(" + ",".join(
        "int" if i & (1 << j) else "unsigned" for j in range(7)) + ");\n" for i in range(80))
    (work / "complex.i").write_text(more + r"""
        typedef int (*Operation)(int);
        struct Ops {
            int (*(*factory)(int))(int);
            int (*install)(int (**out)(int));
        };
        static int plus(int x) { return x+1; }
        static int minus(int x) { return x-1; }
        int (*pick(int k))(int) { if (k) return plus; return minus; }
        static int set(int (**out)(int)) { *out = plus; return 0; }
        static struct Ops ops = {pick,set};
        int invoke(int (*fn)(int),int x) { return fn(x); }
        static int (*const list[])(int) = {plus,minus};
        static const char *(names[]) = {"one","two"};
        static const struct Item { char code[5]; unsigned a:3,b:4; } item = {"abc",5,10};
        static int table[8]={11,12,13,14,15,16,17,18};
        static int *entry=&table[3*2-1];
        static int __attribute__((noinline)) step(int x) { return x*3; }
        int deep(int n) {
            return n+(n+(n+(n+(n+(n+(n+(n+(n+(n+step(n))))))))));
        }
        int large(int x) {
            long pad[1024];
            char exact[3]="one";
            char extra[9]="two";
            char inferred[]="a" "bc";
            enum Outer { K=3, M=K+1 };
            if (x) {
                enum Inner { K=9 };
                if (K!=9) return 1;
            }
            if (K!=3 || M!=4 || sizeof(inferred)!=4) return 2;
            inferred[0]='!';
            pad[1023]=x;
            if (pad[1023]!=x || extra[8] || exact[2]!='e' || inferred[0]!='!') return 3;
            if (*entry!=16 || item.a!=5 || item.b!=10 || item.code[3] || names[1][1]!='w') return 4;
            int (*local)(int)=ops.factory(0);
            if (local(8)!=7 || ops.install(&local) || local(8)!=9 || list[0](2)!=3) return 5;
            static const struct {int v; char text[3];} values[]={{7,"abc"},{9,"de"}};
            if (values[1].v!=9 || values[0].text[2]!='c') return 6;
            return 0;
        }
        int cast_high(F79 f) {
            return ((int(*)(int,int,int,int,unsigned,unsigned,int))f)(1,2,3,4,5,6,7);
        }
    """)
    run("--cpu", "complex.i")
    image = (work / "complex.o").read_bytes()
    stats = run("--check", "complex.i")
    assert stats["gpu_parsed"] == stats["functions"] if metal else not int(stats["gpu_parsed"])
    assert (work / "complex.o").read_bytes() == image
    if metal and platform.machine() == "arm64":
        (work / "complex_main.c").write_text("""
            int deep(int),large(int),invoke(int (*)(int),int);
            int (*pick(int))(int);
            int cast_high(int(*)(int,int,int,int,unsigned,unsigned,int));
            int callback(int n) { return n*17; }
            int sum(int a,int b,int c,int d,unsigned e,unsigned f,int g) { return a+b+c+d+e+f+g; }
            int main(void) {
                if (cast_high(sum)!=28) return 7;
                for (int n=-30;n<30;n++) {
                    int r=large(n);
                    if (r) return r;
                    if (deep(n)!=13*n || invoke(callback,n)!=17*n || pick(n)(n)!=n+(n?1:-1)) return 8;
                }
            }
        """)
        subprocess.run(["clang", "complex_main.c", "complex.o", "-o", "complex"], cwd=work, check=True)
        subprocess.run([work / "complex"], cwd=work, check=True, timeout=10)

    # Check the exact value at the boundary where a double has 0xffffffff
    # in its low word. This used to collide with a typedef binding.
    (work / "access.i").write_text("""
        int boundary(double x) { return x > 9.223372036854774784e18; }
        double limit(void) { return -9223372036854774784.0; }
        int invoke_pointer(int (*fn)(int),int v) {
            typedef int (*Callback)(int);
            Callback cb=fn;
            return cb(v);
        }
        int arrays(int x) {
            struct Row { int id; const char *key; } items[]={{5,"red"},{8,"green"}};
            int a[3+2];
            char bytes[sizeof(items[0].id)];
            if (!x) goto finish;
            if (sizeof(*&a)!=20 || (char*)(&a+1)-(char*)&a!=20) return -1;
            if ((*&items)[1].id!=8 || items[0].key[2]!='d' || sizeof(bytes)!=4) return -2;
        finish:
            return x? (x+=2,x+1) : 7;
        }
        int switcher(int x) {
            switch(x) {
            case 0: x=1; __attribute__((fallthrough));
            case 1: return x+41;
            default: return -1;
            }
        }
        int repeat(int x) { do { if (x>4) return x; ++x; } while(1); }
        long exchange_values(signed char *a,short *b,int *c,long *d,long v) {
            __atomic_store_n(a,v,3);
            __atomic_store_n(b,v,5);
            __atomic_store_n(c,v,0);
            __atomic_store_n(d,v,5);
            __sync_synchronize();
            return (long)__atomic_load_n(a,2)+__atomic_load_n(b,5)
                  +__atomic_load_n(c,0)+__atomic_load_n(d,5);
        }
        void *load_ptr(void **p) { return __atomic_load_n(p,2); }
        void store_ptr(void **p,void *v) { __atomic_store_n(p,v,3); }
    """)
    run("--cpu", "access.i")
    access = (work / "access.o").read_bytes()
    stats = run("--check", "access.i")
    assert stats["gpu_parsed"] == stats["functions"] if metal else not int(stats["gpu_parsed"])
    assert (work / "access.o").read_bytes() == access
    if metal and platform.machine() == "arm64":
        (work / "access_main.c").write_text("""
            double limit(void);
            int boundary(double),arrays(int),switcher(int),repeat(int);
            int invoke_pointer(int (*)(int),int);
            long exchange_values(signed char*,short*,int*,long*,long);
            void *load_ptr(void **);
            void store_ptr(void **,void *);
            int main(void) {
                if (limit()!=-9223372036854774784.0 || boundary(-limit()) || !boundary(0x1p63)) return 1;
                if (arrays(0)!=7 || arrays(5)!=8 || switcher(0)!=42 || switcher(3)!=-1) return 2;
                if (repeat(-100)!=5 || invoke_pointer(repeat,24)!=24) return 3;
                for(long i=-5000;i<=5000;i++) {
                    long v=i*5147483647L;
                    signed char a=0; short b=0; int c=0; long d=0;
                    long z=exchange_values(&a,&b,&c,&d,v);
                    if(a!=(signed char)v || b!=(short)v || c!=(int)v || d!=v || z!=a+b+(long)c+d) return 4;
                    void *ptr=0;
                    store_ptr(&ptr,&c);
                    if (ptr!=&c || load_ptr(&ptr)!=&c) return 5;
                }
            }
        """)
        subprocess.run(["clang", "access_main.c", "access.o", "-o", "access"], cwd=work, check=True)
        subprocess.run([work / "access"], cwd=work, check=True, timeout=10)

    (work / "implicit.i").write_text("int main(int n,char** v){ if(n<1) return 9; }")
    run("--check", "implicit.i")
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang","implicit.o","-o","implicit"], cwd=work, check=True)
        subprocess.run([work / "implicit"], cwd=work, check=True, timeout=10)

    # Exhaust the two register banks separately. Compare both directions
    # against Clang, including variadic aggregates and indirect returns.
    abi_types = """
        typedef struct { int a,b,c; } Triple;
        typedef struct { float a,b,c; } Floats;
        typedef struct { double a,b,c; } Doubles;
        typedef struct { long a,b,c,d,e; } Big;
        typedef struct { char a,b,c; } Tiny;
        typedef Big (*Factory)(long);
        typedef struct { float a[2]; float b; } Inner;
        typedef struct { Inner in; float c; } Outer;
        typedef union { double a; double v[3]; } Choice;
    """
    abi_funcs = """
        long PREFIX_words(long a,long b,long c,long d,long e,long f,long g,Triple x,int y) {
            return a+b+c+d+e+f+g + x.a*3+x.b*5+x.c*7+y*11;
        }
        long PREFIX_packed(long a,long b,long c,long d,long e,long f,long g,long h,
                           char z,Tiny t,Triple u,Big v,short w) {
            long old=v.a;
            v.a=77;
            return a+b+c+d+e+f+g+h+z+t.a+3*t.b+t.c+u.a+u.b+u.c+old+v.e+w;
        }
        double PREFIX_floats(float a,float b,float c,float d,float e,float f,float g,
                             Floats x,float y,Doubles z,double k,int n) {
            return a+b+c+d+e+f+g+x.a+2*x.b+x.c+y+z.a+z.b+z.c+k+n;
        }
        long PREFIX_var(long a,long b,long c,long d,long e,long f,long g,Triple x,int n,...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,n);
            Triple t=__builtin_va_arg(ap,Triple);
            Floats u=__builtin_va_arg(ap,Floats);
            Doubles v=__builtin_va_arg(ap,Doubles);
            Big w=__builtin_va_arg(ap,Big);
            int k=__builtin_va_arg(ap,int);
            __builtin_va_end(ap);
            return (long)(x.a+x.c+n+t.b+t.c+u.a+u.c+v.b+v.c+w.a+w.e+k);
        }
        Outer PREFIX_flat(Outer x,Choice y) {
            x.in.a[1]+=y.v[2];
            x.c+=x.in.b;
            return x;
        }
        Big PREFIX_make(long n) { Big b={n,n+1,n+2,n+3,n+4}; return b; }
        long PREFIX_sum(Big a,Big b) { return a.a+a.c+b.b+b.e; }
    """
    abi_decls = """
        long PREFIX_words(long,long,long,long,long,long,long,Triple,int);
        long PREFIX_packed(long,long,long,long,long,long,long,long,char,Tiny,Triple,Big,short);
        double PREFIX_floats(float,float,float,float,float,float,float,Floats,float,Doubles,double,int);
        long PREFIX_var(long,long,long,long,long,long,long,Triple,int,...);
        Outer PREFIX_flat(Outer,Choice);
        Big PREFIX_make(long);
        long PREFIX_sum(Big,Big);
    """
    abi_calls = """
        long CALLER(int n,Factory create) {
            Triple t={n+1,n+2,n+3};
            Floats f={n+0.25f,13.0f,17.75f};
            Doubles d={14.0,52.5,n+9.5};
            Big b=create(n);
            Tiny z={1,-4,7};
            long s=PREFIX_words(1,2,3,4,5,6,7,t,n);
            s+=PREFIX_packed(1,2,3,4,5,6,7,8,-9,z,t,b,-300);
            s+=(long)PREFIX_floats(1,2,3,4,5,6,7,f,11,d,19,n);
            s+=PREFIX_var(1,2,3,4,5,6,7,t,n,t,f,d,b,100);
            s+=PREFIX_sum(PREFIX_make(n),create(n+7));
            Outer x;
            x.in.a[0]=1; x.in.a[1]=n; x.in.b=12; x.c=17;
            Choice y;
            y.v[0]=2; y.v[1]=3; y.v[2]=n+6;
            Outer result=PREFIX_flat(x,y);
            return s+b.a+result.c+result.in.a[1];
        }
    """
    (work / "stack.i").write_text(abi_types + abi_funcs.replace("PREFIX", "native") +
        abi_decls.replace("PREFIX", "ref") +
        abi_calls.replace("PREFIX", "ref").replace("CALLER", "from_native"))
    run("--cpu", "stack.i")
    stack = (work / "stack.o").read_bytes()
    stats = run("--check", "stack.i")
    assert int(stats["gpu_parsed"]) == (8 if metal else 0)
    assert (work / "stack.o").read_bytes() == stack
    if metal and platform.machine() == "arm64":
        (work / "stack_main.c").write_text(abi_types + abi_funcs.replace("PREFIX", "ref") +
            abi_decls.replace("PREFIX", "native") +
            abi_calls.replace("PREFIX", "native").replace("CALLER", "to_native") +
            abi_calls.replace("PREFIX", "ref").replace("CALLER", "reference") + """
            long from_native(int,Factory);
            int main(void) {
                for(int n=-512;n<=512;n++) {
                    long expected=reference(n,ref_make);
                    if (to_native(n,native_make)!=expected) return 1;
                    if (from_native(n,ref_make)!=expected) return 2;
                    if (from_native(n,native_make)!=expected) return 3;
                }
            }
        """)
        subprocess.run(["clang","-O2","stack_main.c","stack.o","-o","stack"], cwd=work, check=True)
        subprocess.run([work / "stack"], cwd=work, check=True, timeout=10)

    # Each assembler translation unit is separate from the GPU-parsed C
    # function count. Exercise code and data references in both directions.
    (work / "mixed_asm.i").write_text(r"""
        asm(".text\n.globl _add42\n.p2align 2\n_add42:\n add x0,x0,#42\n ret\n");
        long add42(long);
        asm(".text\n.globl _access_var\n_access_var:\n adrp x8, _val@PAGE\n ldr w0, [x8,_val@PAGEOFF]\n b _twice\n"
            ".data\n.p2align 3\n.globl _fn\n_fn:\n .quad _add42\n");
        int val = 123;
        int twice(int x){return x*2;}
        int access_var(void);
        typedef long (*Fn)(long);
        extern Fn fn;
        int main(void) {
          if(add42(-2)!=40 || fn(42)!=84) return 1;
          if(access_var()!=246) return 2;
          val=21;
          if(access_var()!=42) return 3;
          return 0;
        }
    """)
    (work / "only_asm.i").write_text(r"""
        asm(".text\n.globl _just_asm\n.p2align 2\n_just_asm:\n"
            "mov w0,#5\n1: subs w0,w0,#1\nb.ne 1b\nret\n");
    """)
    templates = r"""
        unsigned long scramble(unsigned long x, unsigned long y) {
            unsigned long z;
            asm volatile("add %x[out], %x[a], %x[b]\n\t"
                         "ror %x[out], %x[out], #%c[shift]\n\t"
                         "eor %x[out], %x[out], %x[b]"
                         : [out] "=&r"(z) : [a] "r"(x), [b] "r"(y), [shift] "i"(7) : "cc");
            return z;
        }
        unsigned tied(unsigned x) {
            unsigned y;
            asm("add %w0,%w0,#17\n\tlsl %w0,%w0,#2; add %w0,%w0,#4" : "=r"(y) : "0"(x));
            return y;
        }
        unsigned access_word(unsigned *dst, unsigned value) {
            unsigned current;
            asm volatile("stlr %w1,[%x2]\n\tldar %w0,[%x2]" : "=&r"(current)
                         : "r"(value), "r"(dst) : "memory");
            return current;
        }
        unsigned memory_operand(unsigned value) {
            unsigned a, b;
            asm volatile("str %w1,%0" : "=m"(a) : "r"(value) : "memory");
            asm volatile("ldr %w0,%1" : "=r"(b) : "m"(a));
            asm volatile("dmb ish" ::: "memory");
            return b;
        }
        unsigned long shift(unsigned long x,unsigned long v) {
            asm("lsl %x0,%x0,%x1\n\trev16 %x0,%x0" : "+r"(x) : "r"(v));
            return x;
        }
    """
    (work / "templates.i").write_text(templates)
    group = ["mixed_asm.i", "only_asm.i", "templates.i"]
    run("--cpu", *group)
    obj_files = [work / (Path(name).stem+".o") for name in group]
    assembled = [path.read_bytes() for path in obj_files]
    stats = run("--check", *group)
    assert int(stats["gpu_parsed"]) == (7 if metal else 0)
    assert stats["functions"] == "7" and stats["asm_external_tus"] == "2"
    assert [path.read_bytes() for path in obj_files] == assembled
    assert b"_just_asm\0" in assembled[1] and b"_access_var\0" in assembled[0]
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang","mixed_asm.o","-o","mixed_asm"], cwd=work, check=True)
        subprocess.run([work / "mixed_asm"], cwd=work, check=True, timeout=10)
        names = ["scramble", "tied", "memory_operand", "access_word", "shift"]
        for name in names:
            templates = templates.replace(name+"(", "ref_"+name+"(")
        (work / "asm_main.c").write_text(templates + """
            int just_asm(void);
            unsigned long scramble(unsigned long,unsigned long),shift(unsigned long,unsigned long);
            unsigned tied(unsigned),memory_operand(unsigned),access_word(unsigned*,unsigned);
            int main(void) {
                if (just_asm()!=0) return 1;
                unsigned long x=1;
                for (unsigned k=0;k<4096;k++) {
                    unsigned long y=x*6364136223846793005UL+77;
                    if (scramble(x,y)!=ref_scramble(x,y) || tied(x)!=ref_tied(x)) return 2;
                    if (memory_operand(x)!=ref_memory_operand(x) || shift(x,y)!=ref_shift(x,y)) return 3;
                    unsigned a=0,b=0;
                    if (access_word(&a,x)!=ref_access_word(&b,x) || a!=b || b!=(unsigned)x) return 4;
                    x=y;
                }
            }
        """)
        subprocess.run(["clang","-O2","asm_main.c","templates.o","only_asm.o","-o","asm_main"],
                       cwd=work, check=True)
        subprocess.run([work / "asm_main"], cwd=work, check=True, timeout=10)

    # Compare GNU atomic updates and the previous and new values with
    # Clang across memory orders, all integer widths and both signednesses.
    updates, declarations, checks = [], [], []
    for ty in ["signed char", "unsigned char", "short", "unsigned short",
               "int", "unsigned", "long", "unsigned long"]:
        calls = []
        for order, op in enumerate(["add", "sub", "or", "xor", "and", "nand"]):
            calls.extend([f"__atomic_fetch_{op}(p,v,{order})", f"__atomic_{op}_fetch(p,v,{5-order})",
                          f"__sync_fetch_and_{op}(p,v)", f"__sync_{op}_and_fetch(p,v)"])
        calls += ["__atomic_exchange_n(p,v,4)", "__sync_lock_test_and_set(p,v)",
                  "__sync_bool_compare_and_swap(p,*e,v)", "__sync_val_compare_and_swap(p,*e,v)",
                  "__atomic_compare_exchange_n(p,e,v,0,5,5)", "__atomic_compare_exchange_n(p,e,v,1,3,0)"]
        for call in calls:
            name = "update_" + str(len(updates))
            prototype = f"long {name}({ty} *p, {ty} v, {ty} *e)"
            declarations.append(prototype + ";")
            updates.append(prototype + " { return " + call + "; }")
            checks.append(f"""
                {{
                    {ty} a=x, b=x, old=y, e=k%2 ? x : y, f=e;
                    long actual = {name}(&a,old,&e);
                    long expected = ref_{name}(&b,old,&f);
                    if (a!=b || e!=f || actual!=expected) {{
                        fprintf(stderr,"{name} failed on input %u\\n",k);
                        return 1;
                    }}
                }}
            """)
    extra = """
        void *exchange_ptr(void **p, void *v) { return __atomic_exchange_n(p,v,4); }
        int cas_ptr(void **p, void **e, void *v) { return __atomic_compare_exchange_n(p,e,v,0,4,2); }
        int set_flag(unsigned char *p) { return __atomic_test_and_set(p,2); }
        void reset_flag(unsigned char *p) { __atomic_clear(p,3); }
        void release(unsigned *p) { __sync_lock_release(p); }
        unsigned long attempt(unsigned long *p) {
            unsigned long old = __atomic_load_n(p,0);
            while (!__atomic_compare_exchange_n(p,&old,old+1,0,4,2)) {}
            return old;
        }
        unsigned long increment(unsigned long *p) {
            __atomic_signal_fence(5);
            __atomic_thread_fence(2);
            return __atomic_fetch_add(p,1,0);
        }
    """
    (work / "atomic.i").write_text("\n".join(updates) + extra)
    run("--cpu", "atomic.i")
    atomic_object = (work / "atomic.o").read_bytes()
    stats = run("--check", "atomic.i")
    assert int(stats["functions"]) == len(updates)+7
    assert int(stats["gpu_parsed"]) == (len(updates)+7 if metal else 0)
    assert (work / "atomic.o").read_bytes() == atomic_object
    if metal and platform.machine() == "arm64":
        (work / "atomic_main.c").write_text("""
            #include <pthread.h>
            #include <stdio.h>
            void *exchange_ptr(void **,void *);
            int cas_ptr(void **,void **,void *);
            int set_flag(unsigned char *);
            void reset_flag(unsigned char *);
            void release(unsigned *);
            unsigned long attempt(unsigned long *),increment(unsigned long *);
            static unsigned long A,B;
            static void *worker(void *ctx) {
                unsigned long *sums = ctx;
                for (int i=0;i<25000;i++) {
                    sums[0] += attempt(&A);
                    sums[1] += increment(&B);
                }
                return 0;
            }
        """ + "\n".join(declarations) + "\n" + "\n".join(updates).replace("long update_", "long ref_update_") + """
            int main(void) {
                unsigned long x = 0;
                for(unsigned k=0;k<1024;k++) {
                    unsigned long y=x*6364136223846793005UL+77;
        """ + "\n".join(checks) + """
                    x=y;
                }
                unsigned char flag=0;
                if (set_flag(&flag) || !set_flag(&flag) || flag!=1) return 2;
                reset_flag(&flag);
                unsigned lock=42;
                release(&lock);
                if (flag || lock) return 3;
                void *p=&lock,*e=0;
                if (exchange_ptr(&p,&flag)!=&lock || p!=&flag) return 4;
                if (cas_ptr(&p,&e,&x) || e!=&flag || p!=&flag) return 5;
                if (!cas_ptr(&p,&e,&x) || p!=&x || e!=&flag) return 6;
                pthread_t threads[8];
                unsigned long results[8][2]={0},a=0,b=0;
                for(int i=0;i<8;i++)
                    if (pthread_create(&threads[i],0,worker,results[i])) return 7;
                for(int i=0;i<8;i++) {
                    if (pthread_join(threads[i],0)) return 8;
                    a+=results[i][0];
                    b+=results[i][1];
                }
                if (A!=200000 || B!=A || a!=A*(A-1)/2 || b!=a) return 9;
            }
        """)
        subprocess.run(["clang","-O1","-Wno-sync-fetch-and-nand-semantics-changed","atomic_main.c","atomic.o",
                        "-o","atomic_main"],cwd=work, check=True)
        subprocess.run([work / "atomic_main"], cwd=work, check=True, timeout=15)

    # Live expression operands and VLAs must survive dynamic stack allocation.
    builtins = r"""
        int fill(unsigned char *p, unsigned n) {
            if ((unsigned long)p & 15) return -1;
            for (unsigned i=0;i<n;i++) p[i]=(unsigned char)(i*11+n);
            __builtin_prefetch(p);
            __builtin_prefetch(p+n-1,0,0);
            __builtin_prefetch(p,1,2);
            return p[n-1];
        }
        int stack_test(unsigned n) {
            unsigned char *a = __builtin_alloca(n);
            unsigned char *b;
            int x = fill(a,n);
            {
                int vla[n];
                vla[0] = 100;
                b = __builtin_alloca(n+1);
                x += fill(b,n+1) + vla[0];
            }
            unsigned char *c = __builtin_alloca(n+2);
            x += fill(c,n+2);
            return x + a[n-1] + b[0] + c[n+1];
        }
        int deep(int a) {
            return a+(a+(a+(a+(a+(a+(a+fill(__builtin_alloca(a),a)))))));
        }
        int frame(void) {
            void **p=__builtin_frame_address(0);
            void *r=__builtin_extract_return_addr(__builtin_return_address(0));
            return p != 0 && r != 0 && p[1] == r && !((unsigned long)p & 15);
        }
        _Noreturn void stop(void) { __builtin_trap(); }
        int exact(int x) { if (x>0) return x+1; __builtin_unreachable(); }
    """
    (work / "builtins.i").write_text(builtins)
    run("--cpu", "builtins.i")
    before = (work / "builtins.o").read_bytes()
    stats = run("--check", "builtins.i")
    assert stats["functions"] == "6" and int(stats["gpu_parsed"]) == (6 if metal else 0)
    assert (work / "builtins.o").read_bytes() == before
    assert struct.pack("<I",0xd4200020) in before and struct.pack("<I",0xf9800100) in before
    if metal and platform.machine() == "arm64":
        (work / "stack_main.c").write_text("""
            int stack_test(unsigned), deep(int), frame(void), exact(int);
            int main(void) {
                if (!frame() || exact(41)!=42) return 1;
                for (unsigned n=1;n<=8192;n+=7) {
                    int a=(12*n-11)&255,b=(12*n+1)&255,c=(12*n+13)&255;
                    if (stack_test(n)!=100+2*a+b+2*c+((n+1)&255)) return 2;
                    if (deep(n)!=7*n+a) return 3;
                }
            }
        """)
        subprocess.run(["clang","-O2","stack_main.c","builtins.o","-o","stack_main"],cwd=work,check=True)
        subprocess.run([work / "stack_main"],cwd=work,check=True,timeout=10)

    # Clang supplies the caller's layout for a nested anonymous union,
    # a by-value aggregate and a flexible trailing array.
    shared_types = r"""
        typedef struct Pair {
            int first;
            union { unsigned low; int high; };
            struct { short left; short right; };
        } Pair;
        typedef struct Block { unsigned n; double values[]; } Block;
        _Static_assert(sizeof(Pair)==12, "anonymous aggregate layout");
        _Static_assert(_Alignof(Pair)==4, "aggregate alignment");
        _Static_assert(__builtin_offsetof(Pair, right)==10, "anonymous member");
        _Static_assert(__builtin_offsetof(Block,values)==8, "flexible member");
        _Static_assert(sizeof(int[3][4])==48, "matrix");
    """
    (work / "layout.i").write_text(shared_types + r"""
        _Alignas(64) unsigned char cache[33];
        Pair global_pair = { .first=2, .low=3, 5, 8 };
        Pair alter(Pair x) {
            _Static_assert(sizeof(Block)==8, "flexible header");
            Pair a = { .first=x.first+1, .high=x.high-1, x.right, x.left };
            return a;
        }
        double total(Block *p) {
            double sum=0;
            for(unsigned i=0;i<p->n;i++) sum+=p->values[i];
            return sum;
        }
        int layout(int n) {
            _Alignas(16) char buf[27];
            _Alignas(long) unsigned char small[3];
            unsigned short dyn[n];
            if ((unsigned long)buf%16 || (unsigned long)small%8) return 0;
            if (_Alignof(unsigned short[5])!=2 || __alignof__(dyn)!=2) return 0;
            if (sizeof(int[3][4])!=48 || __alignof__(global_pair)!=4) return 0;
            if (sizeof(long[65536][65537])!=34360262656UL) return 0;
            if (__alignof__(buf)!=16 || __alignof__(small)!=8 || __alignof__(cache)!=64) return 0;
            if (sizeof(Block)!=8 || _Alignof(Block)!=8) return 0;
            if (__alignof__(n++)!=4 || n!=17) return 0;
            return __builtin_offsetof(Pair,left)+__builtin_offsetof(Block,values[2]);
        }
    """)
    run("--cpu","layout.i")
    layout_obj = (work / "layout.o").read_bytes()
    stats = run("--check","layout.i")
    assert int(stats["gpu_parsed"]) == (3 if metal else 0)
    assert layout_obj == (work / "layout.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "layout_main.c").write_text(shared_types + """
            #include <stdlib.h>
            extern unsigned char cache[33];
            extern Pair global_pair;
            Pair alter(Pair);
            double total(Block *);
            int layout(int);
            int main(void) {
                if ((unsigned long)cache%64 || layout(17)!=32) return 1;
                Pair p=alter(global_pair);
                if (p.first!=3 || p.low!=2 || p.left!=8 || p.right!=5) return 2;
                Block *b=malloc(sizeof(*b)+1024*sizeof(double));
                if(!b) return 3;
                double s=0;
                for(int i=0;i<1024;i++) {
                    b->n=i;
                    if(total(b)!=s) return 4;
                    b->values[i]=i*0.25;
                    s+=b->values[i];
                }
                free(b);
            }
        """)
        subprocess.run(["clang","-O2","layout_main.c","layout.o","-o","layout_main"],cwd=work,check=True)
        subprocess.run([work / "layout_main"],cwd=work,check=True,timeout=10)

    # A Darwin ranlib entry names a member header by byte offset.
    # Check the index independently and exercise lazy extraction at link time.
    (work / "static archive long name.i").write_text("""
        static int priv(int x) { return x+1; }
        int entry(int x) { return priv(x); }
        int alias(int) __attribute__((alias("entry")));
        long exported = 23;
    """)
    (work / "fo.i").write_text("""
        extern int entry(int);
        int invoke(int n){return entry(n)*2;}
    """)
    (work / "unused.i").write_text("""
        extern int absent(void);
        int unused(void){return absent();}
    """)
    members = ["static archive long name.i","fo.i","only_asm.i","unused.i"]
    options = ["--emit-archive","objects.a",*members]
    run("--cpu",*options)
    lib = work / "objects.a"
    blob = lib.read_bytes()
    stats = run("--check","--pipeline-mib","1",*options)
    assert lib.read_bytes() == blob and blob.startswith(b"!<arch>\n")
    assert stats["asm_external_tus"] == "1" and not (work / "fo.o").exists()
    at, index, files = 8, {}, {}
    while at < len(blob):
        assert at%8 == 0 and blob[at:at+3] == b"#1/" and blob[at+58:at+60] == b"\x60\n"
        start = at+60+int(blob[at+3:at+16])
        end = at+60+int(blob[at+48:at+58])
        name = blob[at+60:start].rstrip(b"\0").decode()
        assert start%8 == 0 and start<end<=len(blob)
        if at == 8:
            assert name == "__.SYMDEF"
            size, = struct.unpack_from("<I",blob,start)
            base = start+8+size
            strings, = struct.unpack_from("<I",blob,base-4)
            assert base+strings<=end
            for offset,member in struct.iter_unpack("<II",blob[start+4:base-4]):
                assert offset < strings
                key = blob[base+offset:blob.index(0,base+offset,base+strings)]
                index[key] = member
        else:
            files[at] = name
            assert blob[start:start+4] == b"\xcf\xfa\xed\xfe"
        at=end
    assert at==len(blob) and list(files.values()) == [Path(m).stem+".o" for m in members]
    assert set(index)=={b"_entry",b"_alias",b"_exported",b"_invoke",b"_just_asm",b"_unused"}
    assert files[index[b"_entry"]]=="static archive long name.o" and files[index[b"_invoke"]]=="fo.o"
    assert files[index[b"_just_asm"]]=="only_asm.o"
    (work / "bad_library.i").write_text("int f(){return 1+;}")
    run("--emit-archive","objects.a","bad_library.i",fail=True)
    assert lib.read_bytes()==blob and not list(work.glob(".gpucc-*"))
    if metal and platform.machine() == "arm64":
        (work / "ar_main.c").write_text("""
            extern long exported;
            int alias(int),invoke(int),just_asm(void);
            int main(void){return alias(1)!=2 || invoke(20)!=42 || exported!=23 || just_asm();}
        """)
        subprocess.run(["clang","ar_main.c","objects.a","-o","ar_main"],cwd=work,check=True)
        subprocess.run([work / "ar_main"],cwd=work,check=True,timeout=10)

    # Darwin thread-local descriptors must work in both directions
    # across the linker, including first access on newly created threads.
    (work / "thread.i").write_text("""
        typedef struct { long x; int y; } Item;
        _Thread_local Item state = { 11, 7 };
        __thread int counts[8];
        static _Thread_local long shared_name = 41;
        extern _Thread_local long from_clang;
        Item *address(void) { return &state; }
        long step(unsigned i) {
            static __thread long private_count = 2;
            _Thread_local static int z;
            ++z;
            private_count+=2;
            state.x+=from_clang;
            counts[i%8]++;
            return state.x+counts[i%8]+(++shared_name)+private_count+z;
        }
    """)
    (work / "thread_user.i").write_text("""
        extern __thread int counts[8];
        extern _Thread_local long from_clang;
        static __thread long shared_name = 22;
        long probe(int i) { return counts[i]+from_clang+shared_name++; }
    """)
    tls_sources = ["thread.i","thread_user.i"]
    run("--cpu",*tls_sources)
    tls = (work / "thread.o").read_bytes()
    for symbol in (b"__thread_data",b"__thread_bss",b"__thread_vars",b"__tlv_bootstrap"):
        assert symbol+b"\0" in tls
    stats = run("--check",*tls_sources)
    assert int(stats["gpu_parsed"]) == (3 if metal else 0)
    assert tls == (work / "thread.o").read_bytes()
    run("--check","--arm-gpu-limit","48","--emit-archive","libtls.a",*tls_sources)
    if metal and platform.machine() == "arm64":
        (work / "thread_main.c").write_text("""
            #include <pthread.h>
            typedef struct { long x; int y; } Item;
            extern _Thread_local Item state;
            extern _Thread_local int counts[8];
            _Thread_local long from_clang = 100;
            Item *address(void);
            long step(unsigned),probe(int);
            static void *worker(void *ptr) {
                int *id=ptr;
                if (address()!=&state || state.x!=11 || state.y!=7 || from_clang!=100) return ptr;
                from_clang+=*id;
                state.y=*id;
                for (unsigned i=0;i<1024;i++) {
                    long x=11+(i+1)*from_clang, n=i/8+1;
                    if (step(i)!=x+n+42+i+4+2*i+i+1 || state.x!=x || state.y!=*id) return ptr;
                    if (probe(i%8)!=n+from_clang+22+i || counts[i%8]!=n) return ptr;
                }
                return 0;
            }
            int main(void) {
                pthread_t threads[12];
                int ids[12];
                for (int i=0;i<12;i++) {
                    ids[i]=i+1;
                    if (pthread_create(&threads[i],0,worker,&ids[i])) return 1;
                }
                for (int i=0;i<12;i++) {
                    void *failed=0;
                    if (pthread_join(threads[i],&failed) || failed) return 2;
                }
                int id=13;
                return worker(&id)!=0;
            }
        """)
        for group in [["thread.o","thread_user.o"], ["libtls.a"]]:
            subprocess.run(["clang","-O2","thread_main.c",*group,"-o","thread_main"],cwd=work,check=True)
            subprocess.run([work / "thread_main"],cwd=work,check=True,timeout=15)

    # Portable compression code uses packed scalar aliases, variable type
    # bounds, bit rotations, and callback tables local to a function.
    (work / "portable.i").write_text("""
        typedef __attribute__((aligned(1))) unsigned int byteword;
        typedef struct { char tag; byteword v; unsigned short x; } Header;
        _Static_assert(_Alignof(byteword)==1 && sizeof(byteword)==4, "typedef");
        _Static_assert(sizeof(Header)==8 && __builtin_offsetof(Header,v)==1, "header");
        _Static_assert(1 || (4 / 0), "short circuit");
        enum { cols = (0 && 1/0) ? 1/0 : 1+2 };
        typedef int (*Callback)(int);
        static int bump(int x){ return x+1; }
        static int back(int x){ return x-1; }
        int table(int i, int j, int v) {
            Callback const t[2][cols] = { {bump,back}, {back,bump,bump} };
            if (sizeof t!=48 || sizeof t[1]!=24 || t[0][2]) return -1;
            if (i>1) { ((void)0), __builtin_unreachable(); }
            return t[i][j](v);
        }
        __attribute__((pure,visibility("default")))
        unsigned long rotate(unsigned long x, unsigned n) {
            return __builtin_rotateleft64(x,n) ^ __builtin_rotateright64(x,n+4) ^
                   __builtin_rotateleft32(x,n+2) ^ __builtin_rotateright32(x,n);
        }
        int shapes(__attribute__((noescape)) int v[2+2], int n) {
            struct { int x; short y; } pairs[1+1] = {{2,3},{4,5}};
            unsigned a[2][1+2] = {{1,2}, {4,5,6}};
            byteword b = 7;
            unsigned *p = &b;
            __builtin_assume(++n > 0);
            if (__alignof__(b)!=1 || _Alignof(byteword)!=1 || __alignof__(p)!=8) return -1;
            if (n!=7 || sizeof(int[n++])!=28 || n!=8 || sizeof(char[(sizeof a==24)?1:-1])!=1) return -2;
            switch (v[0]) {
                case 0: v[1]++; __attribute__((__fallthrough__));
                default: do { return a[1][2]+a[0][2]+pairs[1].y+v[1]+*p; } while (0);
            }
        }
    """)
    run("--cpu","portable.i")
    portable = (work / "portable.o").read_bytes()
    run("--check","portable.i")
    assert (work / "portable.o").read_bytes() == portable
    if metal:
        (work / "portable_ref.c").write_text("""
            unsigned long rotate(unsigned long,unsigned);
            int table(int,int,int), shapes(int *,int);
            int main(void) {
                unsigned long x=0x89abcdef01234567ul;
                for (unsigned i=0; i<256; ++i) {
                    unsigned long want=__builtin_rotateleft64(x,i) ^ __builtin_rotateright64(x,i+4) ^
                                       __builtin_rotateleft32(x,i+2) ^ __builtin_rotateright32(x,i);
                    if (rotate(x,i)!=want) return 1;
                    x=x*123456789ul+i;
                }
                if (table(0,0,4)!=5 || table(1,0,4)!=3 || table(1,2,5)!=6) return 2;
                int v[4]={0,3};
                if (shapes(v,7)!=22 || v[1]!=4) return 3;
            }
        """)
        subprocess.run(["clang","portable_ref.c","portable.o","-o","portable"],cwd=work,check=True)
        subprocess.run([work / "portable"],cwd=work,check=True,timeout=10)

    # Darwin vectors use the SIMD register bank and 16-byte stack slots.
    # Only gpucc sees the project header. The cross-link uses Apple's ACLE.
    neon = "-I" + str(Path(sys.argv[0]).resolve().parents[1] / "src/metal/include")
    (work / "vectors.c").write_text("""
        #include <arm_neon.h>
        _Static_assert(sizeof(uint8x16x4_t)==64 && _Alignof(uint8x16_t)==16, "vector ABI");
        typedef __attribute__((vector_size(16))) unsigned char bytes;
        uint8x16_t tagmask(uint8x16_t a, unsigned char x) {
            return vceqq_u8(a,vdupq_n_u8(x));
        }
        uint64_t narrow(uint16x8_t a, uint16x8_t b) {
            uint8x8_t lo=vshrn_n_u16(a,4), hi=vshrn_n_u16(b,8);
            uint8x8_t r=vsli_n_u8(lo,hi,7);
            return vget_lane_u64(vreinterpret_u64_u8(r),0);
        }
        uint8x16x4_t interleave(const uint8_t *p) { return vld4q_u8(p); }
        uint8x16_t insert(uint16x8x2_t p) {
            uint8x16_t a=vreinterpretq_u8_u16(p.val[0]);
            uint8x16_t b=vreinterpretq_u8_u16(p.val[1]);
            return vsriq_n_u8(a,b,3);
        }
        uint8x16_t from_pair(const uint16_t *p) {
            uint16x8x2_t pair=vld2q_u16(p);
            return insert(pair);
        }
        int lanes(bytes a, unsigned i) { a[3]=42; return a[i]+a[3]; }
        void vector_copy(uint8_t *out, const uint8_t *in) {
            vst1q_u8(out,vld1q_u8(in));
            vst1_u8(out+16,vld1_u8(in+16));
        }
        uint8x16_t last(uint8x16x4_t a, uint8x16x4_t b, uint8x8_t pad, uint8x16_t x) {
            return vsriq_n_u8(x,b.val[3],1);
        }
        uint8x16_t variadic(int n, ...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,n);
            int tag=__builtin_va_arg(ap,int);
            bytes v=__builtin_va_arg(ap,bytes);
            uint8x16x4_t group=__builtin_va_arg(ap,uint8x16x4_t);
            __builtin_va_end(ap);
            return vsriq_n_u8(v,group.val[tag],2);
        }
        uint8x16_t clast(uint8x16x4_t, uint8x16x4_t, uint8x8_t, uint8x16_t);
        uint8x16_t cvar(int, ...);
        uint8x16_t via_c(uint8x16x4_t a, uint8x16x4_t b) {
            uint8x8_t pad=vshrn_n_u16(vreinterpretq_u16_u8(a.val[0]),3);
            bytes x=clast(a,b,pad,a.val[2]);
            return cvar(4,1,x,b);
        }
    """)
    run("--cpu",neon,"vectors.c")
    vectors = (work / "vectors.o").read_bytes()
    stats = run("--check",neon,"vectors.c")
    assert vectors == (work / "vectors.o").read_bytes()
    assert int(stats["gpu_parsed"]) == (10 if metal else 0)
    if metal:
        (work / "vector_ref.c").write_text("""
            #include <arm_neon.h>
            #include <string.h>
            #include <stdarg.h>
            uint8x16_t tagmask(uint8x16_t,unsigned char), insert(uint16x8x2_t);
            uint8x16_t from_pair(const uint16_t *);
            uint64_t narrow(uint16x8_t,uint16x8_t);
            uint8x16x4_t interleave(const uint8_t *);
            int lanes(uint8x16_t,unsigned);
            void vector_copy(uint8_t *,const uint8_t *);
            uint8x16_t last(uint8x16x4_t,uint8x16x4_t,uint8x8_t,uint8x16_t);
            uint8x16_t variadic(int,...), via_c(uint8x16x4_t,uint8x16x4_t);
            uint8x16_t clast(uint8x16x4_t a,uint8x16x4_t b,uint8x8_t pad,uint8x16_t x) {
                if (pad[2]!=vshrn_n_u16(vreinterpretq_u16_u8(a.val[0]),3)[2]) __builtin_trap();
                return vsriq_n_u8(x,b.val[3],1);
            }
            uint8x16_t cvar(int n, ...) {
                va_list ap;
                va_start(ap,n);
                int tag=va_arg(ap,int);
                uint8x16_t v=va_arg(ap,uint8x16_t);
                uint8x16x4_t b=va_arg(ap,uint8x16x4_t);
                va_end(ap);
                return vsriq_n_u8(v,b.val[tag],2);
            }
            int bad(uint8x16_t a,uint8x16_t b) {return memcmp(&a,&b,16);}
            int main(void) {
                unsigned char buf[200], copy[24];
                unsigned seed=307;
                for (int n=0;n<1024;++n) {
                    for (int j=0;j<200;++j) buf[j]=(seed=seed*713111u+17)>>24;
                    unsigned char *p=buf+n%32;
                    uint8x16_t v=vld1q_u8(p);
                    if (bad(tagmask(v,p[3]),vceqq_u8(v,vdupq_n_u8(p[3])))) return 1;
                    uint8x16x4_t a=vld4q_u8(p), b=vld4q_u8(p+64), got=interleave(p);
                    if (memcmp(&got,&a,sizeof a)) return 2;
                    uint16x8x2_t pair=vld2q_u16((const uint16_t*)p);
                    uint16x8_t lo=pair.val[0], hi=pair.val[1];
                    uint8x8_t t=vsli_n_u8(vshrn_n_u16(lo,4),vshrn_n_u16(hi,8),7);
                    if (narrow(lo,hi)!=vget_lane_u64(vreinterpret_u64_u8(t),0)) return 3;
                    uint8x16_t want=vsriq_n_u8(vreinterpretq_u8_u16(lo),vreinterpretq_u8_u16(hi),3);
                    if (bad(insert(pair),want) || bad(from_pair((const uint16_t*)p),want)) return 4;
                    if (lanes(v,n%16)!=42+(n%16==3?42:v[n%16])) return 5;
                    vector_copy(copy,p);
                    if (memcmp(copy,p,24)) return 6;
                    uint8x8_t pad=vshrn_n_u16(vreinterpretq_u16_u8(a.val[0]),3);
                    uint8x16_t x=clast(a,b,pad,a.val[2]);
                    if (bad(last(a,b,pad,a.val[2]),x)) return 7;
                    uint8x16_t y=cvar(4,1,x,b);
                    if (bad(variadic(4,1,x,b),y)) return 8;
                    if (bad(via_c(a,b),y)) return 9;
                }
            }
        """)
        subprocess.run(["clang","-O2","vector_ref.c","vectors.o","-o","vectors"],cwd=work,check=True)
        subprocess.run([work / "vectors"],cwd=work,check=True,timeout=10)
    for expr in ("vshrn_n_u16(a,0)","vshrn_n_u16(a,n)","vsli_n_u8(b,b,8)",
                 "vsriq_n_u8(c,c,9)","vget_lane_u64(vreinterpret_u64_u8(b),1)","vceqq_u8(b,c)"):
        (work / "badvec.c").write_text('#include <arm_neon.h>\n'
            'void f(uint16x8_t a,uint8x8_t b,uint8x16_t c,int n){'+expr+';}')
        run("--check",neon,"badvec.c",fail=True)

    # Signed and unsigned 128-bit integer arithmetic, including odd-register
    # pairs, stack exhaustion, runtime conversions and variadic arguments.
    wide_types = """
        typedef unsigned __int128 U;
        typedef __int128_t S;
        typedef struct { int prefix; U value; long tail; } Wide;
    """
    wide_source = """
        _Static_assert(sizeof(U)==16 && _Alignof(S)==16 && sizeof(Wide)==48,"128-bit layout");
        _Static_assert(((U)1<<127) && ((U)-1>>124)==15, "high bits");
        _Static_assert((S)-1 < 9ULL && ((S)-1 >> 100)==-1, "signed");
        static S offsets[3]={-1,((S)1<<103)+3,37};
        double wd(U a) {return a;}
        double sd(S a) {return a;}
        float wf(U a) {return a;}
        float sf(S a) {return a;}
        U du(double x) {return (U)x;}
        S ds(double x) {return (S)x;}
        U fu(float x) {return (U)x;}
        S fs(float x) {return (S)x;}
        double wfp(U x,S y,double a) {return (x+a) * (a-y);}
        U wmul(U a, U b){ return a*b; }
        U wmix(U a, U b){ return (a+b) ^ ((a-b) & ~b) ^ (-a | b); }
        U wdiv(U a,U b){ return a/b; }
        U wmod(U a,U b){ return a%b; }
        S sdiv(S a,S b){ return a/b; }
        S smod(S a,S b){ return a%b; }
        U wleft(U a, unsigned n){ return a<<n; }
        U wright(U a, unsigned n){ return a>>n; }
        S sright(S a, unsigned n){ return a>>n; }
        int wcmp(U a,U b){ return (a<b)+2*(a<=b)+4*(a==b)+8*(a>=b)+16*(a>b)+32*(a!=b); }
        int scmp(S a,S b){ return (a<b)+2*(a<=b)+4*(a==b)+8*(a>=b)+16*(a>b)+32*(a!=b); }
        unsigned long low(U x){ return (unsigned long)x; }
        U widen(long x, unsigned y){ return (U)x * y + (x < 0 ? (U)y : -77); }
        U high(unsigned long x,unsigned long y){return ((__uint128_t)x*y)>>64;}
        int wbool(U a, S b){return !a+2*(_Bool)b+4*(a&&b)+8*(a||b);}
        U wupdate(U *ptr,U b) {
            U t[3]={*ptr,b};
            U old=t[0]++;
            t[1]-=17;
            t[1]*=3;
            *ptr=--t[1];
            return t[0]+t[2]+old;
        }
        U woffset(U x, int i) {
            __auto_type v=x+offsets[i];
            return __builtin_choose_expr(((U)1<<76),v,0);
        }
        U odd(int k,U a,long m,U b,int n,U c){return k+a*m+b*n-c;}
        U wvar(int k,...) {
            __builtin_va_list p;
            __builtin_va_start(p,k);
            int tag=__builtin_va_arg(p,int);
            U a=__builtin_va_arg(p,U);
            U b=__builtin_va_arg(p,U);
            __builtin_va_end(p);
            return k+a*tag-b;
        }
        U codd(int,U,long,U,int,U);
        U cwide(int,...);
        U wide_call(U a,U b,U c) {return cwide(-5,3,codd(7,a,-9,b,42,c),a);}
    """
    (work / "wide.i").write_text(wide_types+wide_source)
    run("--cpu","wide.i")
    wide_obj = (work / "wide.o").read_bytes()
    stats = run("--check","wide.i")
    assert (work / "wide.o").read_bytes()==wide_obj
    assert int(stats["gpu_parsed"]) == (29 if metal else 0)
    if metal:
        declarations = "\n".join(line.split("{")[0]+";" for line in wide_source.splitlines()
                                 if "{" in line and line.startswith(("        U ","        S ",
                                 "        int ","        unsigned long ","        float ","        double ")))
        (work / "wide_ref.c").write_text(wide_types+declarations+"""
            #include <stdarg.h>
            #include <stdio.h>
            U cwide(int k,...) {
                va_list ap;
                va_start(ap,k);
                int tag=va_arg(ap,int);
                U a=va_arg(ap,U),b=va_arg(ap,U);
                va_end(ap);
                return k+a*tag-b;
            }
            U codd(int k,U a,long m,U b,int n,U c) {return k+a*m+b*n-c;}
            static unsigned long seed=613;
            static unsigned long rnd(void) {return seed=seed*6364136223846793005ul+711ul;}
            #define CHECK(x) do {if (!(x)) {fprintf(stderr,"input %d failed %s\\n",i,#x);return 1;}}while(0)
            #define MASK(x,y) (((x)<(y))+2*((x)<=(y))+4*((x)==(y))+8*((x)>=(y))+16*((x)>(y))+32*((x)!=(y)))
            int main(void) {
                U top=(U)1<<127,mid=(U)1<<64;
                U edge[]={0,1,2,mid-1,mid,mid+1,top-1,top,top+1,~(U)0};
                for (int i=0;i<8192;++i) {
                    unsigned long x=rnd(),y=rnd();
                    U a=i<100?edge[i/10]:(U)x<<64|y;
                    U b=i<100?edge[i%10]:(U)rnd()<<64;
                    if (i>=100) b|=rnd();
                    if (i>=100 && i%4==1) b=(unsigned)b;
                    int n=i%128;
                    S s=(S)a,t=(S)b;
                    CHECK(wd(a)==(double)a && sd(s)==(double)s && sf(s)==(float)s);
                    if (a<~(U)0-((U)1<<104)) CHECK(wf(a)==(float)a);
                    double d=(double)(long)x*37117.0+0.75;
                    float f=(float)y*0x1.2p35f;
                    CHECK(du((double)f)==(U)(double)f && ds(d)==(S)d);
                    CHECK(fu(f)==(U)f && fs((float)d)==(S)(float)d);
                    CHECK(wfp(a,t,0.25)==((double)a+0.25)*(0.25-(double)t));
                    CHECK(wmul(a,b)==a*b);
                    CHECK(wmix(a,b)==((a+b)^((a-b)&~b)^(-a|b)));
                    CHECK(wcmp(a,b)==MASK(a,b));
                    CHECK(scmp(s,t)==MASK(s,t));
                    CHECK(wleft(a,n)==a<<n && wright(a,n)==a>>n && sright(s,n)==s>>n);
                    CHECK(wbool(a,t)==!a+2*(_Bool)t+4*(a&&t)+8*(a||t));
                    if (b) {
                        CHECK(wdiv(a,b)==a/b && wmod(a,b)==a%b);
                        if (a!=top || t!=-1) CHECK(sdiv(s,t)==s/t && smod(s,t)==s%t);
                    }
                    CHECK(low(a)==(unsigned long)a);
                    CHECK(high(x,y)==((U)x*y)>>64);
                    CHECK(widen((long)x,(unsigned)y)==(U)(long)x*(unsigned)y+((long)x<0?(U)(unsigned)y:-77));
                    U v=a;
                    CHECK(wupdate(&v,b)==a+a+1 && v==(b-17)*3-1);
                    CHECK(woffset(a,i%3)==a+(i%3==0?-1:i%3==1?((S)1<<103)+3:37));
                    U c=(a^b)+5, val=codd(7,a,-9,b,42,c);
                    CHECK(odd(7,a,-9,b,42,c)==val);
                    CHECK(wvar(-5,3,a,b)==cwide(-5,3,a,b));
                    CHECK(wide_call(a,b,c)==cwide(-5,3,val,a));
                }
            }
        """)
        subprocess.run(["clang","-O2","wide_ref.c","wide.o","-o","wide"],cwd=work,check=True)
        subprocess.run([work / "wide"],cwd=work,check=True,timeout=15)

    # Function types, named and unnamed records, multi-dimensional arrays,
    # object-size constants, nested relocations and SDK inline helpers.
    (work / "aggregate.i").write_text(r"""
        typedef int Op(int);
        Op inc;
        int inc(int a) { return a+1; }
        typedef int (*Apply)(int, int (*)(int));
        int use(int a, Op op) { return op(a); }
        static Op *const plus = inc;
        static Apply const apply = use;
        static const unsigned char rows[][5]={{"abc"},{"x" "y"},{"z"}};
        static const int cube[2][2][3]={{{1},{2}},{{3},{4,5,6}}};
        static const int *const cell=&cube[1][1][2];
        int sizes[sizeof(rows)/sizeof(rows[0])];
        static const int length=sizeof("x" "\n" "z")-1;
        struct Box { int left; struct { unsigned x,y; } pair; int tail[7]; };
        static struct Box b={1,{17,19},{1,2,3}};
        static unsigned *const member=&b.pair.y;
        static int *const index_ptr=&b.tail[1];
        inline __attribute__((always_inline)) int unused_leaf(int);
        inline __attribute__((always_inline)) int unused_leaf(int x) { return x; }
        inline __attribute__((always_inline)) int unused_parent(int x) { return unused_leaf(x); }
        inline __attribute__((always_inline)) int helper_leaf(int);
        inline __attribute__((always_inline)) int helper_leaf(int x) { return x+7; }
        inline __attribute__((always_inline)) int helper(int x) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wextra"
            return helper_leaf(x);
#pragma clang diagnostic pop
        }
        int exercise(void) {
            struct Forward;
            static const int n=sizeof(rows)/sizeof(*rows);
            struct Box local={8,{1,2}};
            int a[1+1], x[(4+1)*2];
            a[1]=12;
            x[9]=31;
            if (rows[1][1]!='y' || sizeof sizes!=12 || n!=3 || length!=3) return 0;
            if (cube[1][1][1]!=5 || *cell!=6 || *member!=19 || *index_ptr!=2) return 0;
            if (local.pair.y!=2 || local.tail[6]!=0) return 0;
            if (apply(14,plus)!=15 || helper(4)!=11) return 0;
            goto done;
        done: return a[1]+x[9];
        }
    """)
    # Stream multiple adjacent string tokens through the instruction buffer.
    (work / "multi_asm.i").write_text(r"""
        typedef unsigned int Wide __attribute__((mode(TI)));
        _Static_assert(sizeof(Wide)==16,"mode");
        unsigned long hi(unsigned long x,unsigned long y) { return ((Wide)x*y)>>64; }
        unsigned long post(unsigned long *dst, const unsigned long *src) {
            unsigned long carry=1;
            asm volatile (
    """ + r"""
                "ldr x4, [%2], #8\n\t"
                "adds x5, x4, %0\n\t"
                "adc %0, xzr, xzr\n\t"
                "str x5, [%1], #8\n\t"
    """*16 + r"""
                : "+r"(carry), "+r"(dst), "+r"(src), "+m"(*(unsigned long (*)[16]) dst)
                : "m"(*(const unsigned long (*)[16]) src)
                : "x4","x5","cc");
            return carry;
        }
        unsigned long mul_high(unsigned long x,unsigned long y) {
            unsigned long v;
            asm("umulh %0,%1,%2":"=r"(v):"r"(x),"r"(y));
            return v;
        }
    """)
    extra = ["aggregate.i", "multi_asm.i"]
    run("--cpu",*extra)
    objs = [(work / name).with_suffix(".o") for name in extra]
    baseline = [o.read_bytes() for o in objs]
    assert b"unused_leaf" not in baseline[0] and b"unused_parent" not in baseline[0]
    assert b"helper_leaf" in baseline[0]
    run("--check",*extra)
    assert [o.read_bytes() for o in objs] == baseline
    if metal:
        (work / "aggregate_ref.c").write_text("""
            int exercise(void);
            typedef unsigned long V;
            V mul_high(V,V), hi(V,V), post(V*,const V*);
            int main(void) {
                if (exercise()!=43) return 1;
                V src[16],dst[16];
                for (int i=0;i<16;i++) src[i]=i*123123123123ul;
                src[0]=src[1]=src[2]=~0ul;
                if (post(dst,src)) return 2;
                for (int i=0;i<16;i++) {
                    if (dst[i]!=src[i]+(i<=3)) return 3;
                    V x=src[i]*7919ul,y=x+1234;
                    V want=((unsigned __int128)x*y)>>64;
                    if (mul_high(x,y)!=want || hi(x,y)!=want) return 4;
                }
            }
        """)
        subprocess.run(["clang","aggregate_ref.c",*objs,"-o","aggregate"],cwd=work,check=True)
        subprocess.run([work / "aggregate"],cwd=work,check=True,timeout=10)

    # Half precision in registers, aggregates, packed stack slots and varargs.
    half = r"""
        typedef _Float16 H;
        typedef struct Pair { H x,y; } Pair;
        static const H bias = 0.25;
        float widen(unsigned short bits) {
            union { H value; unsigned short bits; } u;
            u.bits=bits;
            return u.value;
        }
        H narrow(double x){return (H)x;}
        H calculate(H x,H y,int n) {
            H a=x+y,b=x-y;
            return (a*b)/(H)n;
        }
        int test_half(H x){return (x<0)+2*(x==x)+4*(!x);}
        H many(H a,H b,H c,H d,H e,H f,H g,H h,H i,H j) {
            return a+b+c+d+e+f+g+h+i+j;
        }
        Pair other_pair(Pair);
        Pair pass_pair(Pair p) {
            Pair q=other_pair(p);
            q.x+=bias;
            q.y++;
            return q;
        }
        H var_half(int n,...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,n);
            H sum=0;
            while(n--) sum+=__builtin_va_arg(ap,H);
            __builtin_va_end(ap);
            return sum;
        }
        H other_var(int,...);
        H to_other(H x,H y){return other_var(2,x,y);}
    """
    (work / "half.i").write_text(half)
    run("--cpu","half.i")
    half_expected = (work / "half.o").read_bytes()
    stats = run("--check","half.i")
    assert stats["functions"] == "8"
    if metal:
        assert stats["gpu_parsed"] == "8"
    assert (work / "half.o").read_bytes() == half_expected
    if metal and platform.machine() == "arm64":
        (work / "half_main.c").write_text(r"""
            typedef _Float16 H;
            typedef struct Pair { H x,y; } Pair;
            extern float widen(unsigned short);
            extern H narrow(double),calculate(H,H,int),many(H,H,H,H,H,H,H,H,H,H);
            extern int test_half(H);
            extern Pair pass_pair(Pair);
            extern H var_half(int,...),to_other(H,H);
            Pair other_pair(Pair p) { return (Pair){p.y,p.x}; }
            H other_var(int n,...) {
                __builtin_va_list ap;
                __builtin_va_start(ap,n);
                H x=__builtin_va_arg(ap,H),y=__builtin_va_arg(ap,H);
                __builtin_va_end(ap);
                return x-y;
            }
            int main(void) {
                union { H value; unsigned short bits; } u, v;
                union { float value; unsigned bits; } a,b;
                for (int i=0;i<65536;i++) {
                    u.bits=i;
                    a.value=u.value;
                    b.value=widen(i);
                    if(a.bits!=b.bits) return 1;
                    if(test_half(u.value)!=((u.value<0)+2*(u.value==u.value)+4*(!u.value))) return 2;
                    if((i&0x7c00)!=0x7c00) {
                        v.value=narrow(a.value);
                        if(v.bits!=i) return 3;
                    }
                    double d=(i-20000)*0.00000203125;
                    H x=(H)d,y=(H)(d*11.01);
                    H c=x+y,e=x-y;
                    if(calculate(x,y,3)!=(H)((c*e)/(H)3)) return 4;
                    if(narrow(d)!=x) return 5;
                }
                Pair p=pass_pair((Pair){-2,0.5});
                if(p.x!=0.75 || p.y!=-1) return 6;
                if(many(1,2,3,4,5,6,7,8,9,10)!=55) return 7;
                if(var_half(2,(H)1.5,(H)2.25)!=3.75 || to_other(2.5,0.5)!=2) return 8;
            }
        """)
        subprocess.run(["clang","-O1","-ffp-contract=off","half_main.c","half.o","-o","half"],
                       cwd=work,check=True)
        subprocess.run([work / "half"],cwd=work,check=True,timeout=10)

    # Forward tags in function signatures, packed tags and sparse tables.
    (work / "layout.i").write_text(r"""
        struct Item;
        struct Item *fetch(int);
        typedef struct Item { char prefix; int v; } Item;
        struct Packet { char tag; unsigned int x; } __attribute__((packed)) __attribute__((may_alias));
        struct Aligned { char c; int __attribute__((aligned(16))) n; };
        enum Keys { First=1, Second=First+1, Last=Second+2 };
        static const int indexes[] = {[Second+1]=5, [First ... Second]=4, [Second]=3};
        static Item items[] = {[Last]={1,6},[0 ... First]={2,7},[First]={3,8}};
        static const struct Row { const int *ptr; int key; } rows[] = {
            [Second]={&indexes[2],3},[First]={&indexes[1],4},[Second]={&indexes[3],5}
        };
        static int __attribute__((aligned(16))) table[sizeof(items)/sizeof(*items)];
        struct Item *fetch(int n){return &items[n];}
        static inline int __attribute__((const)) square(int x) { return x*x; }
        int check_layout(__attribute__((unused)) int ignored) {
            int a, __attribute__((unused)) b;
            __attribute__((unused)) unsigned n;
            a = square(4);
            if (sizeof(struct Packet)!=5 || sizeof(struct Aligned)!=32) return 1;
            if (sizeof(table)!=20 || sizeof(indexes)!=16 || sizeof(rows)!=48) return 2;
            if (fetch(0)->v!=7 || fetch(1)->v!=8 || fetch(3)->v || fetch(4)->v!=6) return 3;
            if (*rows[1].ptr!=4 || *rows[2].ptr!=5 || indexes[2]!=3) return 4;
            return a-16;
        }
    """)
    run("--cpu","layout.i")
    layout = (work / "layout.o").read_bytes()
    run("--check","layout.i")
    assert layout == (work / "layout.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "layout_main.c").write_text("int check_layout(int); int main(){return check_layout(99);}")
        subprocess.run(["clang","layout_main.c","layout.o","-o","layout"],cwd=work,check=True)
        subprocess.run([work / "layout"],cwd=work,check=True,timeout=10)

    # C11 integer atomics, ordinary accesses and Clang's stdatomic.h ABI.
    (work / "c11.i").write_text(r"""
        typedef _Atomic(int) atomic_int;
        typedef _Atomic(unsigned long) atomic_ulong;
        typedef _Atomic(signed char) atomic_schar;
        enum Orders { relaxed=0, acquire=2, release, both, seq };
        _Atomic(int) shared;
        _Atomic long total = 1;
        struct Counts { atomic_int count; atomic_ulong value; };
        void update(struct Counts *c) {
            shared++;
            total += 7;
            __c11_atomic_fetch_add(&c->count,1,relaxed);
            __c11_atomic_fetch_sub(&c->value,2,both);
        }
        int operations(atomic_int *p,atomic_schar *q) {
            __c11_atomic_init(p,5);
            if (__c11_atomic_load(p,acquire)!=5) return 1;
            int x=6;
            if (__c11_atomic_compare_exchange_strong(p,&x,12,seq,acquire) || x!=5) return 2;
            if (!__c11_atomic_compare_exchange_strong(p,&x,12,both,relaxed)) return 3;
            if (__c11_atomic_exchange(p,-1,seq)!=12) return 4;
            __c11_atomic_store(p,4,release);
            if ((*p|=8)!=12 || (*p^=7)!=11 || (*p&=3)!=3) return 5;
            *q=-4;
            if (++*q!=-3 || (*q)--!=-3 || *q!=-4) return 6;
            _Atomic(unsigned int) local=9;
            if ((local-=3)!=6 || --local!=5 || local++!=5 || local!=6) return 7;
            return 0;
        }
    """)
    run("--cpu","c11.i")
    c11 = (work / "c11.o").read_bytes()
    stats = run("--check","c11.i")
    assert (work / "c11.o").read_bytes() == c11
    if metal and platform.machine() == "arm64":
        assert stats["gpu_parsed"] == "2"
        (work / "c11_sdk.c").write_text(r"""
            #include <stdatomic.h>
            int bump(atomic_int *p) {
                int x=atomic_load_explicit(p,memory_order_relaxed);
                while (!atomic_compare_exchange_weak_explicit(p,&x,x+1,
                        memory_order_acq_rel,memory_order_acquire)) {}
                return x;
            }
        """)
        (work / "c11_main.c").write_text(r"""
            #include <stdatomic.h>
            #include <pthread.h>
            extern atomic_int shared;
            extern atomic_long total;
            struct Counts { atomic_int count; atomic_ulong value; };
            extern void update(struct Counts *);
            extern int operations(atomic_int *,atomic_schar *);
            extern int bump(atomic_int *);
            static struct Counts c = {0,600000};
            static atomic_int extra;
            static void *worker(void *ignored) {
                for (int i=0;i<25000;i++){ update(&c); bump(&extra); }
                return NULL;
            }
            int main(void) {
                atomic_int a;
                atomic_schar b;
                int n=operations(&a,&b);
                if (n) return n;
                if (a!=3 || b!=-4) return 8;
                pthread_t threads[8];
                for(int i=0;i<8;i++) if(pthread_create(threads+i,NULL,worker,NULL)) return 9;
                for(int i=0;i<8;i++) if(pthread_join(threads[i],NULL)) return 10;
                if (shared!=200000 || total!=1400001 || c.count!=200000 ||
                    c.value!=200000 || extra!=200000) return 11;
            }
        """)
        for opts in [[],["--native-pp"]]:
            sdk_stats = run("--check",*opts,"c11_sdk.c")
            assert sdk_stats["gpu_parsed"] == sdk_stats["functions"]
            subprocess.run(["clang","-O1","c11_main.c","c11_sdk.o","c11.o","-o","c11"],cwd=work,check=True)
            subprocess.run([work / "c11"],cwd=work,check=True,timeout=10)

    # Typed constant folding, tagged object definitions, row pointers and
    # block-scope initializers used by configured multimedia libraries.
    (work / "tables.i").write_text("""
        typedef struct Cursor *Ref;
        static struct Cursor {
            int value;
            int (*step)(struct Cursor *, int);
        } cursor = { 17, 0 };
        static int advance(Ref p, int n) { return p->value + n; }
        extern int (*transform)(int);
        struct Payload { int tag; union { int z; int flag; } u; };
        enum Index { SLOT = 4 };
        static double constants[] = { 1.0/8, -3.5f*2, (float)16777217 - 16777216.f,
                                      3 ? 7 : 2.5, ((unsigned char)257 + 0.25) };
        static int truncation = (int)(-1.5 * 3);
        __attribute__((visibility("hidden"))) int hidden_data = 12;
        __attribute__((visibility("hidden"))) int tables(int a[][3]) {
            int (*row)[3] = a;
            Ref ptr = &cursor;
            ptr->step = advance;
            struct Payload data = { .u.flag = row[1][2], .tag = 2 };
            int sparse[] = { [SLOT]=data.tag, [1]=9, 7 };
            int *array = (int[]){[2]=6, [0]=sparse[2]};
            void **null = &(void *){0};
            static int value = 31;
            static int *saved = &value;
            static int sizes[] = {1,2,3,4,5};
            int dest[sizeof(sizes)/sizeof((sizes)[0])] = { [2]=8 };
            if (*null || sizeof(sparse)!=20 || sparse[0] || sparse[3] || array[1]) return -1;
            if (constants[0]!=0.125 || constants[1]!=-7 || constants[2]!=0 ||
                constants[3]!=7 || constants[4]!=1.25 || truncation!=-4) return -2;
            if (sizeof(dest)!=20 || dest[2]!=8 || dest[4]) return -3;
            return transform(ptr->step(ptr,data.u.flag))+*saved+sparse[4]+array[0]+array[2];
        }
        long full_stack(void) {
            long a[4096];
            a[0]=3;
            a[4095]=4;
            return a[0]+a[4095];
        }
        long frame_call(long,long,long,long,long,long,long,long,long);
        long page_loop(int x) {
            unsigned static calls;
            long big[90000] = { [89999]=7 };
            long tail = 17;
            big[0]=++calls;
            return frame_call(x,2,3,4,5,6,big[0],big[45000],big[89999])+tail;
        }
        int large_stack(int x) {
            char page[24576];
            int (*p) = &x;
            page[0]=23;
            page[24575]=*p;
            return transform(page[0]+page[24575]);
        }
    """)
    run("--cpu","tables.i")
    tables = (work / "tables.o").read_bytes()
    run("--check","tables.i")
    assert tables == (work / "tables.o").read_bytes()
    assert private_symbols(tables) == {b"_tables", b"_hidden_data"}
    run("--check","--emit-archive","tables.a","tables.i")
    if metal and platform.machine() == "arm64":
        (work / "table_driver.c").write_text("""
            int tables(int a[][3]), large_stack(int);
            extern int hidden_data;
            long full_stack(void), page_loop(int);
            long frame_call(long x,long b,long c,long d,long e,long f,long g,long h,long i) {
                return x+b+c+d+e+f+g+h+i;
            }
            static int triple(int x) { return x*3; }
            int (*transform)(int) = triple;
            int main(void) {
                int a[2][3] = {{0},{1,2,9}};
                if (tables(a)!=124 || hidden_data!=12) return 1;
                if (page_loop(8)!=53 || page_loop(8)!=54) return 2;
                return large_stack(34)!=171 || full_stack()!=7;
            }
        """)
        subprocess.run(["clang","table_driver.c","tables.a","-o","table_test"],cwd=work,check=True)
        subprocess.run([work / "table_test"],cwd=work,check=True)

    # Addressable static literals, visibility scopes and function typedefs.
    (work / "literal_table.c").write_text("""
        typedef int (Visit)(int a[][3], int);
        struct View { int (*rows)[3]; Visit *visit; };
        struct Info { const int *modes; int count; const char **names; };
        enum Mode { RED=2, BLUE=7 };
        static const int values[] = { 1, 2, 3, 4 };
        static struct Info table = {
            .modes = ((const int[]){ RED, [3]=BLUE, 23 }),
            .count = sizeof((values))/sizeof(((values))[0]),
            .names = (const char *[3]){"red","green","blue"}
        };
        static int visit(int (*p)[3], int index) { return p[1][index]; }
        #pragma GCC visibility push(hidden)
        int use_table(int);
        int private_data = 37;
        #pragma GCC visibility push(default)
        int shared_data = 19;
        #pragma GCC visibility pop
        int private_func(void) { return 17; }
        #pragma GCC visibility pop
        _Noreturn void abort(void);
        int checked(int n) {
            switch (n) {
                case 2: return 2;
                case 0: return 0;
                default: do { if (!(0)) abort(); } while (0);
            }
        }
        int use_table(int n) {
            int a[2][3] = {{1,2,3},{4,5,6}};
            struct View v = {.rows=a, .visit=visit};
            if (table.count!=4 || table.modes[0]!=RED || table.modes[1] ||
                table.modes[2] || table.modes[3]!=BLUE || table.modes[4]!=23) return -1;
            if (table.names[2][2]!='u') return -2;
            return v.visit(v.rows,checked(n))+private_data+shared_data+private_func();
        }
    """)
    for opts in [[], ["--native-pp"]]:
        run("--cpu", *opts, "literal_table.c")
        table_obj = (work / "literal_table.o").read_bytes()
        run("--check", *opts, "literal_table.c")
        assert table_obj == (work / "literal_table.o").read_bytes()
        assert private_symbols(table_obj) == {b"_use_table", b"_private_data", b"_private_func"}
        if metal and platform.machine() == "arm64":
            (work / "use_table.c").write_text("""
                int use_table(int);
                int main(void) { return use_table(0)!=77 || use_table(2)!=79; }
            """)
            subprocess.run(["clang","use_table.c","literal_table.o","-o","literal_table"],cwd=work,check=True)
            subprocess.run([work / "literal_table"],cwd=work,check=True)

    # Inner row strides, omitted elements, grouped arrays and enum objects.
    (work / "rows.i").write_text("""
        typedef const struct Entry { int x; } Entry;
        typedef __attribute__((aligned(8))) struct { short x, y, u, v; } Pair;
        struct Sample { char tag; short a[5]; int n; };
        struct Data { int (*p[2])[3]; int (*func[2])(int); };
        static int __attribute__((always_inline)) inline next(int x) { return x+1; }
        static int __attribute__((cold)) prev(int x) { return x-1; }
        static const Entry one={5}, two={9};
        static const Entry *const *entries=(const Entry *const []){ &one, &two };
        static const int grid[][3] = { {1,2,3}, {4,5,6} };
        extern const int (* const tables_by_row[2])[3];
        const int (* const tables_by_row[2])[3]={grid, grid};
        extern const int (* const grouped[2][2])[3];
        const int (* const grouped[2][2])[3] = {{grid,grid},{grid,grid}};
        const static int extent = sizeof((int[]){[4]=12, 21})/sizeof(((int[]){1,2})[0]);
        static float payload = __builtin_nanf("0x123");
        static double limit = -__builtin_inf();
        int mixed_rows(int x) {
            int (*fn[])(int) = { next, prev };
            if (tables_by_row[1][1][2]!=6 || fn[0](11)!=12 || fn[1](11)!=10) return -4;
            if (grouped[1][1][1][2]!=6) return -6;
            if (extent!=6 || payload==payload || limit!=-__builtin_inf()) return -5;
            enum Mode { LOW, HIGH } mode = HIGH;
            int cube[2][2][3]={{{1, x},{3}},{{5,6,7},{8,9}}};
            int flat[2][3]={1,2,3,4};
            struct Sample a={.tag=1, .a={[1]=x, [4]=12}, .n=7};
            struct Sample b={0,{0},0};
            struct Data d;
            d.p[0]=cube[0];
            d.p[1]=cube[1];
            d.func[0]=next;
            d.func[1]=prev;
            if (_Alignof(Pair)!=8 || sizeof(cube)!=48 || sizeof(cube[0])!=24) return -1;
            if (a.a[0] || a.a[2] || b.a[0] || a.n!=7 || a.a[4]!=12) return -2;
            if (cube[0][1][1] || cube[0][0][2] || cube[1][1][2] || flat[1][2]) return -3;
            return d.func[mode](d.p[0][0][1]) + d.func[LOW](d.p[1][1][0]) +
                   entries[1]->x + a.a[1] + flat[1][0];
        }
    """)
    run("--cpu","rows.i")
    rows = (work / "rows.o").read_bytes()
    run("--check","rows.i")
    assert rows == (work / "rows.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "rows_driver.c").write_text("""
            int mixed_rows(int);
            int main(void) {
                for (int i=0;i<1000;i++) if (mixed_rows(i)!=2*i+21) return 1;
                return 0;
            }
        """)
        subprocess.run(["clang","rows_driver.c","rows.o","-o","row_test"],cwd=work,check=True)
        subprocess.run([work / "row_test"],cwd=work,check=True)

    # The high part of the field offset, and the stride of ++ and --,
    # exceed even a shifted ARM64 ADD immediate. Preserve postfix values.
    (work / "giant.i").write_text("""
        struct Giant { unsigned char bytes[(1<<24)+3]; unsigned tag; };
        unsigned giant_step(struct Giant *p) {
            struct Giant *old = p++;
            unsigned v = old->tag + p->tag;
            p->tag = 91;
            if ((p--)->tag!=91 || p!=old) return 0;
            if ((++p)->bytes[0]!=37 || (--p)->tag!=11) return 0;
            if (sizeof(struct Giant)!=16777224 || sizeof(p->bytes)!=16777219) return 0;
            return v;
        }
    """)
    run("--cpu", "giant.i")
    giant = (work / "giant.o").read_bytes()
    run("--check","giant.i")
    assert giant == (work / "giant.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "giant_driver.c").write_text("""
            struct Giant { unsigned char bytes[(1<<24)+3]; unsigned tag; };
            unsigned giant_step(struct Giant *);
            static struct Giant a[2];
            int main(void) {
                a[0].tag=11;
                a[1].tag=13;
                a[1].bytes[0]=37;
                return giant_step(a)!=24 || a[0].tag!=11 || a[1].tag!=91;
            }
        """)
        subprocess.run(["clang","giant_driver.c","giant.o","-o","giant_test"],cwd=work,check=True)
        subprocess.run([work / "giant_test"],cwd=work,check=True)

    # Chained assignments retain addresses, old values and bitfield masks
    # across nested calls, conditional arms and dynamic stack allocation.
    (work / "chains.i").write_text("""
        extern int external_step(int);
        struct Bits { unsigned first:5, second:5; };
        struct Container { int v[3]; int pad; };
        static const char *name = ("x");
        int chain(int x, int *dst) {
            int a=1,b=2,c=3,d=4,e=5;
            int *p,*q,*r,*s,*t,*u;
            struct Bits z={7,11};
            dst[0]=dst[1]=dst[2]=dst[3]=dst[4]=dst[5]=dst[6]=dst[7]=
                (x & 1) ? external_step(x) : x;
            a += b += z.second += c += d += e += dst[7];
            p=q=r=s=t=u=(int *)__builtin_alloca(32);
            p[7]=a; q[0]=e; r[6]=b; s[5]=c; t[1]=d;
            return u[0]+u[1]+u[5]+u[6]+u[7]+z.first+z.second;
        }
        int matrix(int x) {
            struct Container a[4*3]={{0}};
            struct Container b={{0}};
            int __attribute__((aligned(16))) m[2][3]={{x}}, n[2][3]={{1},{x}};
            int (*left)[3]=m, (*right)[3]=n;
            int v[3+1]={1}, w[3+1]={2};
            int tmp __attribute__((unused)) = name[0];
            if ((unsigned long)m%16 || (unsigned long)n%16) return -1;
            if (sizeof(a)!=192 || sizeof(w)!=16 || sizeof(n)!=24) return -2;
            return left[0][0]+right[1][0]+v[0]+w[0]+a[11].v[2]+b.pad+
                   ((int[1+1]){1,x})[1];
        }
        int parity(unsigned long x) {
            return __builtin_parity(x) + 2*__builtin_parityl(x) + 4*__builtin_parityll(x);
        }
    """)
    run("--cpu","chains.i")
    chains = (work / "chains.o").read_bytes()
    run("--check","chains.i")
    assert chains == (work / "chains.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "chains_driver.c").write_text("""
            int chain(int,int*), matrix(int), parity(unsigned long);
            int external_step(int x){return x+7;}
            int main(void) {
                for (int i=0;i<1024;i++) {
                    int dst[8]={0};
                    int x=(i&1)?external_step(i):i;
                    int e=5+x,d=4+e,c=3+d,z=(11+c)&31,b=2+z,a=1+b;
                    if (chain(i,dst)!=a+b+c+d+e+7+z) return 1;
                    for (int j=0;j<8;j++) if (dst[j]!=x) return 2;
                    if (matrix(i)!=3*i+3) return 3;
                    unsigned long v=i*0xABCDEFED35268973ul;
                    if (parity(v)!=__builtin_parity(v)+6*__builtin_parityl(v)) return 4;
                }
                return 0;
            }
        """)
        subprocess.run(["clang","chains_driver.c","chains.o","-o","chain_test"],cwd=work,check=True)
        subprocess.run([work / "chain_test"],cwd=work,check=True)

    # Only the outer array bound disappears in a parameter. Rows of
    # pointers, callback slots and a pointer to an incomplete row all
    # have distinct source types, even though each consumes one register.
    (work / "params.i").write_text("""
        typedef int (*Fn)(int);
        typedef unsigned char Id[8];
        struct Pair { int x, y; };
        struct Hooks {
            char tag;
            union { int (*call)(int); int (^block)(int); };
            void (*print)(const char *, ...) __attribute__((format(printf,1,2)));
            int end;
        };
        int through(int (*rows[2][2])[3], int (*values)[], Fn (*pf),
                    int (*fns[2])(int), char buf[2+sizeof(Id)*2], struct Hooks *h) {
            struct Pair seed={11,12};
            struct Pair ps[]={seed,{0},seed};
            int m[][2]={{3,4},{1,0}};
            if (sizeof(m)!=16 || sizeof(ps)!=24 || ps[1].y || sizeof(struct Hooks)!=32) return -1;
            if (sizeof(rows[1])!=16 || sizeof(*rows[1][1])!=12) return -2;
            buf[17] = m[1][0];
            return (*pf)(rows[1][0][1][2]) + fns[1]((*values)[2]) +
                   h->call(h->end) + ps[2].x;
        }
    """)
    run("--cpu","params.i")
    params = (work / "params.o").read_bytes()
    run("--check","params.i")
    assert params == (work / "params.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "params_driver.c").write_text("""
            typedef int (*Fn)(int);
            struct Hooks {
                char tag; union { Fn call; int (^block)(int); };
                void (*print)(const char *, ...); int end;
            };
            int through(int (*[2][2])[3],int (*)[],Fn *,Fn *,char *,struct Hooks *);
            static int inc(int x){return x+1;}
            static int dec(int x){return x-1;}
            int main(void){
                int a[2][3]={{3,5,7},{9,11,13}}, b[2][3]={{1,2,3},{6,7,8}};
                int (*p[2][2])[3]={{b,b},{a,b}};
                struct Hooks hooks={.call=inc,.end=22};
                Fn fns[]={inc,dec};
                char buf[18]={0};
                return through(p,&b[0],fns,fns,buf,&hooks)!=50 || buf[17]!=1;
            }
        """)
        subprocess.run(["clang","-fblocks","params_driver.c","params.o","-o","params_test"],cwd=work,check=True)
        subprocess.run([work / "params_test"],cwd=work,check=True)

    # Check full-width enum values, nested and incomplete row declarations,
    # UTF-8 byte sizes, static relocations, and local initializer shapes.
    (work / "tables2.i").write_text(r"""
        enum Flags { HIGH_BIT = 0x80000000, ALL_BITS = 0xffffffffu };
        enum { NEGATIVE = -1 };
        typedef struct Nest Nest;
        typedef union Group Group;
        struct Parent { union Group { struct Nest { int x; int y; } child; long n; } u; };
        _Static_assert(sizeof(Group)==8 && sizeof(Nest)==8, "nested forward tags");
        typedef struct Point { int x,y; } Points[2*3];
        struct Info { char text[8]; struct Nest rows[2]; };
        struct Entry { char symbol[5]; struct Entry *next; };
        static struct Entry table[]={{"\u266a", &table[1]}, {"\U0001f340", table}};
        static const char glyph[2][4][5] = {
            [1] = { [2]="\u00e1", [3]="\u266a" }, [0][0]="\U0001f340", [0][3]="ok"
        };
        _Static_assert(sizeof(table->symbol)==5 && sizeof("\u00e1\u266a\U0001f340")==10, "utf8");
        _Static_assert(HIGH_BIT>0 && NEGATIVE<0 && ALL_BITS>0, "enum");
        int read_row(int (*v)[3]) { return (*v)[2]; }
        int (*row_reader(void))(int (*)[]) { return read_row; }
        int tables2(int x) {
            extern const int exported;
            typedef struct Local { Nest n; } Local;
            Local item = {{1,2}};
            struct Info a={.text="hello",.rows={{1,2},{3,x}}};
            struct Info b={"",{{0}}};
            Points buf={0};
            int n=0;
            int *(ptrs[2])={&item.n.x,&buf[5].y};
            __typeof__(n++) saved=x;
            __typeof__(&a.rows[1]) second=&a.rows[1];
            int row[3]={11,22,x};
            typedef int Fixed[3];
            unsigned char work[2*sizeof(row)+1];
            if (sizeof(work)!=25 || sizeof(Points)!=48 || n!=0) return -1;
            if (a.text[4]!='o' || a.text[6] || b.text[0] || b.rows[1].x) return -2;
            if (table->next->next!=table || (unsigned char)table->symbol[2]!=0xaa) return -3;
            if ((unsigned char)glyph[0][0][3]!=0x80 || glyph[0][3][1]!='k' ||
                (unsigned char)glyph[1][2][1]!=0xa1 || glyph[1][3][3]) return -4;
            if ((long)NEGATIVE!=-1 || (long)HIGH_BIT!=2147483648L) return -5;
            if (x>=0) goto done;
            return -6;
        done:
            return exported+*ptrs[0]+*ptrs[1]+second->y+saved+row_reader()(&row)+((Fixed){1,x,2})[1];
        }
        int unroll(int *d, int n) {
            int count=(n+3)/4, i=0;
            switch(n&3) do {
                case 0: d[i++]=4;
                case 3: d[i++]=3;
                case 2: d[i++]=2;
                case 1: d[i++]=1;
            } while (--count);
            return i;
        }
        int forever(int n) {
            for (int i=0; 1; i++) if (i==n) return i+1;
        }
    """)
    run("--cpu","tables2.i")
    tables2 = (work / "tables2.o").read_bytes()
    run("--check","tables2.i")
    assert tables2 == (work / "tables2.o").read_bytes()
    if metal and platform.machine() == "arm64":
        (work / "tables2_driver.c").write_text("""
            const int exported=81;
            int tables2(int), unroll(int *,int), forever(int);
            int main(void) {
                for (int i=1;i<256;i++) {
                    int d[256]={0};
                    if (tables2(i)!=82+4*i) return 1;
                    if (unroll(d,i)!=i || d[i]!=0) return 2;
                    for (int j=0;j<i;j++) if (d[j]!=1+(i-j-1)%4) return 3;
                    if (forever(i)!=i+1) return 4;
                }
                return 0;
            }
        """)
        subprocess.run(["clang","tables2_driver.c","tables2.o","-o","tables2_test"],cwd=work,check=True)
        subprocess.run([work / "tables2_test"],cwd=work,check=True,timeout=15)

    # Compare the same operations compiled independently by Clang, down
    # to the sign of zero and every bit of comparison masks. Exercise
    # scalar broadcasts in both operand positions and both vector sizes.
    vector_specs = [
        ("signed char","i8"), ("unsigned char","u8"),
        ("short","i16"), ("unsigned short","u16"),
        ("int","i32"), ("unsigned","u32"),
        ("long long","i64"), ("unsigned long long","u64"),
        ("_Float16","f16"), ("float","f32"), ("double","f64")
    ]
    vector_funcs, vector_calls = [], []
    for scalar, tag in vector_specs:
        fp = tag.startswith("f")
        for size in (8,16):
            v = tag+"v"+str(size)
            ops = ["a+b","a-b","a*b","a/b","-a","a==b","a!=b","a>=b","a<=b","a>b","a<b","a==0",
                   "a+x","x-b","a*2","a<b+x"]
            if not fp:
                ops.extend(["a%b","a^b","a|b","a&b","~a","a>>1","a>>c"])
                if tag.startswith("u"):
                    ops.extend(["a<<1","a<<c"])
            outputs = "\n".join(f"    out[{i}]=({v})({op});" for i,op in enumerate(ops))
            count = len(ops)+1
            if size == 8:
                lanes = 64//int(tag[1:])
                decl = f"typedef {scalar} {v} __attribute__((ext_vector_type({lanes})));"
                outputs += f"    out[{count}] = ({v})(!a);\n"
                count += 1
            elif fp:
                decl = f"typedef {scalar} __attribute__((vector_size(4*sizeof(int)))) {v};"
            else:
                decl = f"typedef {scalar} {v} __attribute__((vector_size({size})));"
            vector_funcs.append(f"""
                {decl}
                void case_{v}({v} a,{v} b,{v} c,{scalar} x,{v} *out) {{
                    {outputs}
                    a += b;
                    out[{len(ops)}] = a;
                }}
            """)
            vector_calls.append(fr"""
                void case_{v}({v},{v},{v},{scalar},{v} *);
                void ref_{v}({v},{v},{v},{scalar},{v} *);
                static int check_{v}(void) {{
                    {v} l[{count}],r[{count}],a,b,c;
                    for (int n=0;n<512;n++) {{
                        for (int i=0;i<sizeof(a)/sizeof({scalar});i++) {{
                            a[i]=({scalar})((n*7+i*11)%89-44);
                            b[i]=({scalar})(1+(n+13*i)%11);
                            c[i]=({scalar})((n+i)%5);
                        }}
                        {f'if (n==0) a[0]=({scalar})-0.0;' if fp else ''}
                        case_{v}(a,b,c,3,l);
                        ref_{v}(a,b,c,3,r);
                        for (int j=0;j<{count};j++) if (memcmp(l+j,r+j,sizeof(a))) {{
                            fprintf(stderr,"{v} mismatch at sample %d op %d\n",n,j);
                            return 1;
                        }}
                    }}
                    return 0;
                }}
            """)
    vec_src = "\n".join(vector_funcs)
    (work / "vector_ops.i").write_text(vec_src)
    run("--cpu","vector_ops.i")
    vec_bytes = (work / "vector_ops.o").read_bytes()
    vec_stats = run("--check","vector_ops.i")
    assert (work / "vector_ops.o").read_bytes() == vec_bytes
    assert int(vec_stats["gpu_parsed"]) == (len(vector_specs)*2 if metal else 0)
    if metal and platform.machine() == "arm64":
        checks = " || ".join("check_"+tag+"v"+str(size)+"()" for _,tag in vector_specs for size in (8,16))
        (work / "vec_ref.c").write_text(vec_src.replace("case_","ref_"))
        (work / "vec_driver.c").write_text('#include <stdio.h>\n#include <string.h>\n' +
            "\n".join(x for x in vec_src.splitlines() if "typedef" in x) +
            "\n".join(vector_calls) + "\nint main(void){ return "+checks+";}\n")
        subprocess.run(["clang","-O1","-fwrapv","-ffp-contract=off","vec_ref.c","vec_driver.c",
                        "vector_ops.o","-o","vec_test"],cwd=work,check=True)
        subprocess.run([work / "vec_test"],cwd=work,check=True,timeout=30)

    # Field offsets are relative to each input until staging. Include
    # incomplete tags and rows before two different definitions of Pair.
    packed_inputs = ["small_layout.i", "wide_layout.i"]
    (work / packed_inputs[0]).write_text("""
        struct Pair { int x, y; };
        int small(struct Pair *p) { return p->y; }
    """)
    (work / packed_inputs[1]).write_text("""
        struct Opaque;
        struct Pair { struct Opaque *opaque; int cells[3][4]; long x, y; };
        long wide(struct Pair *p) { return p->cells[2][3]+p->y; }
    """)
    run("--cpu", *packed_inputs)
    packed_objects = [(work / f).with_suffix(".o").read_bytes() for f in packed_inputs]
    for limit in ([], ["--arm-gpu-limit", "48"]):
        stats = run("--check", *limit, *reversed(packed_inputs))
        assert 0 < int(stats["arm_fields"]) <= 12
        assert 0 < int(stats["arm_record_bytes"]) < 512
        assert packed_objects == [(work / f).with_suffix(".o").read_bytes() for f in packed_inputs]

    # Check real addresses in an independent Clang callee. Change the
    # incoming stack position in each invocation and exhaust integer regs.
    aligned_decls = r"""
        typedef struct { long a, b, c; } Triple;
        int check_address(void *, unsigned long);
        Triple aligned_result(long,long,long,long,long,long,long,long,long);
        int small_aligned(int);
    """
    (work / "realign.i").write_text(aligned_decls + r"""
        typedef long CacheLine __attribute__((aligned(128)));
        int small_aligned(int n) {
            char left = n;
            _Alignas(32) int x = n+3;
            return check_address(&x,32) && x==n+3 && left==n;
        }
        Triple aligned_result(long a,long b,long c,long d,long e,long f,long g,long h,long n) {
            typedef __attribute__((aligned(256))) int Page;
            long saved = a+b+c+d+e+f+g+h;
            _Alignas(65536) unsigned char large[70001];
            long x __attribute__((aligned(64))) = h+n;
            CacheLine cache = a;
            Page page = e;
            __attribute__((aligned(1024))) int more = g;
            large[0]=b; large[70000]=f;
            Triple r = {0};
            if (__alignof__(large)!=65536 || __alignof__(x)!=64 ||
                __alignof__(cache)!=128 || __alignof__(page)!=256 ||
                __alignof__(more)!=1024) return r;
            if (!check_address(large,65536) || !check_address(&x,64) ||
                !check_address(&cache,128) || !check_address(&page,256) ||
                !check_address(&more,1024)) return r;
            {
                _Alignas(4096) unsigned short v[n];
                long y[n] __attribute__((aligned(32768)));
                if (__alignof__(v)!=4096 || sizeof(v)!=n*2 || sizeof(y)!=n*8 ||
                    !check_address(v,4096) || !check_address(y,32768)) return r;
                v[n-1]=n; y[n-1]=saved;
                r.a=v[n-1]+y[n-1];
            }
            r.b=x+cache+page+more;
            r.c=large[0]+large[70000];
            return r;
        }
    """)
    stats = run("--check", "realign.i")
    assert int(stats["gpu_parsed"]) == (2 if metal else 0)
    aligned_obj = (work / "realign.o").read_bytes()
    run("--cpu", "realign.i")
    assert aligned_obj == (work / "realign.o").read_bytes()
    run("--check", "realign.i")
    if metal and platform.machine() == "arm64":
        (work / "align_check.c").write_text(aligned_decls + r"""
            int check_address(void *p, unsigned long n) { return !((unsigned long)p & (n-1)); }
            __attribute__((noinline)) int vary(int i) {
                volatile unsigned char pad[i*16];
                pad[0]=i;
                long n=1+i*211;
                Triple t=aligned_result(1,2,3,4,5,6,7,8,n);
                return pad[0]==i && small_aligned(i) &&
                       t.a==36+n && t.b==n+21 && t.c==8;
            }
            int main(void) {
                for (int i=1; i<=127; i++) if (!vary(i)) return 1;
                return 0;
            }
        """)
        subprocess.run(["clang", "-O0", "align_check.c", "realign.o", "-o", "align_check"],
                       cwd=work, check=True)
        subprocess.run(["./align_check"], cwd=work, check=True, timeout=20)

    # Only consumed file-scope declarations count. Include a pragma,
    # storage specifiers, tag, function pointer, prototype and a definition.
    (work / "shapes.i").write_text("""
        #pragma pack(push, 1)
        typedef struct { char b; int x; } Packed;
        #pragma pack(pop)
        int plus_one(int);
        static int (*const op)(int) = plus_one;
        _Alignas(64) static Packed init = { 1, 2 };
        _Static_assert(sizeof(Packed) == 5, "size");
        int plus_one(int x){return x+1;}
        static __attribute__((unused)) int use(void) {
            int n = 0;
            if (init.b) { n = op(init.x); }
            return n;
        }
    """)
    for opts in (["--cpu"], ["--host-codegen"], [], ["--arm-gpu-limit","48"]):
        stats = run("--check", *opts, "shapes.i")
        device = metal and "--cpu" not in opts and "--host-codegen" not in opts
        assert int(stats["arm_declarations"]) == 6
        assert int(stats["gpu_declarations"]) == (6 if device else 0)
        assert (int(stats["gpu_declaration_tokens"]) > 0) == device
    # The first compact pass overflows the optimistic token estimate.
    # Declaration scratch must not destroy the tiles needed for the retry.
    (work / "dense.i").write_text("int a;\n" + ";"*1100000 + "int read_a(void){return a;}")
    stats = run("--check", "dense.i")
    assert int(stats["arm_declarations"]) == 2
    assert int(stats["gpu_declarations"]) == (2 if metal else 0)
    assert int(stats["gpu_declaration_tokens"]) == (8 if metal else 0)

    # GNU statement expressions keep the surrounding register and
    # operator stacks while binding names in a fresh local scope.
    statements = r"""
        typedef struct { long a,b; } Pair;
        long bump(long);
        long combine(long,long,long,long,long,long,long,long,long);
        long statements(long x,long y) {
            long n = 7;
            long k = 19 + __extension__ ({
                __auto_type a = bump(x);
                __typeof__(bump(y)) b = y;
                a += ({ long a = 2; b+a; });
                a > b ? a : b;
            });
            ({ long *p = &n; *p += x; });
            long m = ({ long n; n = y; ({ __auto_type q = n+2; q; })+n; });
            long t = x && ({ __typeof__(x) c = y; c += bump(n); c; });
            return combine(k, n, m, t, ({ long i=x; i++, i; }), y, x, n,
                           ({ __typeof__(long) tmp = x; tmp += bump(m); tmp; }));
        }
        long record_stmt(Pair p) {
            return ({ Pair t=p; t.a+=2; t; }).a+({ __auto_type t=p; t.b-=3; t; }).b;
        }
        double fp_stmt(double x, double y) {
            return x + ({ __auto_type a=y; a*=0.5; a+x; });
        }
        long control_stmt(long x) {
            return 7*x + ({
                long sum = 0;
                int i = 0;
                while (i < 19) {
                    i++;
                    if (i==(x&7)) continue;
                    if (i>(x&15)+3) break;
                    if ((i+x)&1) {
                        long sum = bump(i);
                        if (sum&2) i++;
                    } else if (x>0) sum+=bump(i);
                    else sum-=i;
                    sum += ({ int j=i; if (x<0) j++; j; });
                }
                if (x==5) sum+=17; else if (x==7) sum=14;
                sum;
            });
        }
        long loop_stmt(long x) {
            return x*11 + ({
                long sum = 0;
                int i = 29;
                for (int i=1; i<=17; i++) {
                    if (i==(x&7)) continue;
                    int n=5;
                    do {
                        if (n==2) continue;
                        if (n==(x&3)) break;
                        sum+=bump(i+n);
                    } while (--n);
                    if (sum>x+500) break;
                }
                for (i=0,sum+=i; i<4; i++,sum++) sum+=i;
                for (;;) if (++i>=8) break;
                for (;i<10;) i++;
                if (x>0) do sum++; while (++i<12); else sum-=3;
                sum+i;
            });
        }
        long switch_stmt(long x) {
            return 17*x + ({
                long sum=0;
                for (int i=0;i<12;++i) {
                    switch ((x+i)&7) {
                        case 0: sum+=7; continue;
                        case 1: sum+=3;
                        case 2: sum+=5; break;
                        default: sum++;
                        case 3: switch (i%3) {
                            case 1: sum-=bump(x); break;
                            case 0: sum+=i; break;
                            default: sum--;
                        }
                    }
                    sum+=({ int k=0; do k++; while(k<3); k; });
                }
                switch(x) {
                    case -511: sum=5; break;
                    case 123456789123LL: sum=6; break;
                    default: sum+=x;
                }
                sum;
            });
        }
        long nested_stmt(long x) {
            return x+({
                long v=0;
                for (long i=({ int k=4; --k; }); i<({ long a=x&15; a+5; }); i+=({ int n=1; n; })) {
                    long t=x+({ int z=1; switch(i&1){case 0:z=2;} z; });
                    v+=t;
                }
                v;
            });
        }
        long local_jumps(long x) {
            return 7+x+({
                long v=x; long n=2;
                if (x&1) goto step;
                v+=3;
                step: v+=n;
                if (--n) goto step;
                if (0) {
                    while (v>0) {
                        v--;
                        inside: v+=2;
                        break;
                    }
                }
                if (n++==0) goto inside;
                v;
            });
        }
        long short_stmt(long x) {
            int i = 1;
            ({;});
            ({ int q = 4; i += q; (void)i; });
            return x ? ({ long n = 77; n+i; }) : ({ x-5; });
        }
    """
    (work / "statements.i").write_text(statements)
    run("--cpu", "statements.i")
    stmt_obj = (work / "statements.o").read_bytes()
    stats = run("--check", "statements.i")
    assert int(stats["gpu_parsed"]) == (9 if metal else 0)
    assert (work / "statements.o").read_bytes() == stmt_obj
    if metal and platform.machine() == "arm64":
        refs = ["statements", "record_stmt", "fp_stmt", "short_stmt", "control_stmt",
                "loop_stmt", "switch_stmt", "nested_stmt", "local_jumps"]
        (work / "stmt_ref.c").write_text("".join(f"#define {f} ref_{f}\n" for f in refs)+statements)
        (work / "stmt_main.c").write_text(r"""
            typedef struct { long a,b; } Pair;
            long statements(long,long), ref_statements(long,long);
            long control_stmt(long), ref_control_stmt(long);
            long loop_stmt(long), ref_loop_stmt(long), switch_stmt(long), ref_switch_stmt(long);
            long nested_stmt(long), ref_nested_stmt(long);
            long local_jumps(long), ref_local_jumps(long);
            long record_stmt(Pair), ref_record_stmt(Pair), short_stmt(long), ref_short_stmt(long);
            double fp_stmt(double,double), ref_fp_stmt(double,double);
            static int calls;
            long bump(long x) { ++calls; return 3*x-1; }
            long combine(long a,long b,long c,long d,long e,long f,long g,long h,long i) {
                return a+b*3-c*7+d*17-e*5+f+g-h*2+i;
            }
            int main(void) {
                for (long i=-1024; i<=1024; i++) {
                    long y=17-i*5;
                    calls=0;
                    long a=statements(i,y);
                    if (calls!=2+(i!=0)) return 1;
                    calls=0;
                    if (a!=ref_statements(i,y) || calls!=2+(i!=0)) return 2;
                    Pair p = { i, y };
                    if (record_stmt(p)!=ref_record_stmt(p)) return 3;
                    if (fp_stmt(i,y)!=ref_fp_stmt(i,y)) return 4;
                    if (short_stmt(i)!=ref_short_stmt(i)) return 5;
                    if (control_stmt(i)!=ref_control_stmt(i)) return 6;
                    if (loop_stmt(i)!=ref_loop_stmt(i)) return 7;
                    if (switch_stmt(i)!=ref_switch_stmt(i)) return 8;
                    if (nested_stmt(i)!=ref_nested_stmt(i)) return 9;
                    if (local_jumps(i)!=ref_local_jumps(i)) return 10;
                }
            }
        """)
        subprocess.run(["clang", "-O1", "-std=gnu17", "stmt_ref.c", "stmt_main.c", "statements.o",
                        "-o", "stmt_test"], cwd=work, check=True)
        subprocess.run(["./stmt_test"], cwd=work, check=True, timeout=20)

    # ACLE signed halfword operations and independent Apple SDK reference.
    neon_inc = "-I"+str(Path(sys.argv[0]).resolve().parents[1]/"src/metal/include")
    s16 = r"""
        #include <arm_neon.h>
        void select16(int16_t *out, const int16_t *in, int16_t step) {
            int16x8_t v = vld1q_s16(in), k = vdupq_n_s16(step);
            int16x8_t z = vdupq_n_s16(0);
            int16x8_t a = vbslq_s16(vcltq_s16(v,z), vnegq_s16(k), k);
            int16x8_t b = vaddq_s16(vmulq_s16(v,k),a);
            vst1q_s16(out,vbslq_s16(vceqq_s16(v,z),v,b));
            int16x4_t c = vld1_s16(in+8), d = vdup_n_s16(step);
            int16x4_t e = vadd_s16(vmul_s16(c,d), vget_high_s16(b));
            int16x4_t f = vbsl_s16(vclt_s16(c,d), e, vneg_s16(c));
            vst1_s16(out+8,vbsl_s16(vceq_s16(c,d),d,f));
            vst1q_s16(out+12,vbslq_s16(vreinterpretq_u16_s16(v), k, b));
        }
    """
    (work / "s16.c").write_text(s16)
    (work / "literals.i").write_text(r"""
        typedef struct { const char *name; int (*f)(int); const int *bias; } Op;
        int calc(int x) { return x*3; }
        static const Op *list[] = {
            &(const Op){.name="one",.f=calc,.bias=&(const int){1}},
            &(const Op){.name="two",.f=calc,.bias=&(const int){2}}
        };
        int lookup(int i) {
            const Op *v=list[i];
            return v->f(*v->bias)+v->name[0];
        }
    """)
    run("--cpu", neon_inc, "s16.c", "literals.i")
    neon_objects = [(work / name).read_bytes() for name in ["s16.o","literals.o"]]
    for pp in ([], ["--native-pp"]):
        if pp and not metal:
            continue
        stats = run("--check", *pp, neon_inc, "s16.c", "literals.i")
        assert int(stats["gpu_parsed"]) == (int(stats["functions"]) if metal else 0)
        assert (work / "literals.o").read_bytes() == neon_objects[1]
        if not pp:
            assert (work / "s16.o").read_bytes() == neon_objects[0]
        if metal and platform.machine() == "arm64":
            (work / "s16_check.c").write_text(s16.replace("select16(","ref16(")+r"""
                #include <string.h>
                extern int lookup(int);
                extern void select16(int16_t *, const int16_t *, int16_t);
                int main(void) {
                    if (lookup(0)!='o'+3 || lookup(1)!='t'+6) return 1;
                    int16_t a[20], b[20], v[12];
                    for (int n=0; n<4096; ++n) {
                        for (int i=0; i<12; ++i)
                            v[i] = i==n%12 ? 0 : (int16_t)(n*41+i*13733);
                        select16(a,v,n-2048);
                        ref16(b,v,n-2048);
                        if (memcmp(a,b,sizeof(a))) return 2;
                    }
                }
            """)
            subprocess.run(["clang","-O1","s16_check.c","s16.o","literals.o","-o","s16_check"],
                           cwd=work,check=True)
            subprocess.run(["./s16_check"],cwd=work,check=True,timeout=20)

    # Cross-check inline AArch64 register allocation, member lvalues,
    # numeric labels and immediate constraints against Clang's assembler.
    branch_asm = r"""
        typedef struct { unsigned long pad; int value; } Buffer;
        extern const unsigned char lut[256];
        int transform(Buffer *b, unsigned idx, int limit) {
            unsigned item, i, temp;
            asm volatile(
                "ldrb %w[item], [%[table], %w[n], UXTW]\n"
                "mov %w[i], #0\n"
                "cbz %w[item], 2f\n"
                "cmp %w[end], #0\n"
                "b.le 2f\n"
                "1: add %w[v], %w[v], %w[item]\n"
                "add %w[i], %w[i], #1\n"
                "cmp %w[i], %w[end]\n"
                "b.lt 1b\n"
                "2: and %w[temp], %w[v], #0xC0\n"
                "cmp %w[temp], #0\n"
                "cinv %w[item], %w[item], ne\n"
                "csel %w[v], %w[v], %w[item], eq\n"
                "add %w[v], %w[v], %[k]\n"
                : [v]"+&r"(b->value), [item]"=&r"(item), [i]"=&r"(i), [temp]"=&r"(temp)
                : [table]"r"(lut), [n]"r"(idx), [end]"r"(limit),
                  [k]"I"(2+__builtin_offsetof(Buffer,value))
                : "cc","memory");
            return b->value;
        }
        unsigned long frequency(void) {
            unsigned long f;
            asm volatile("mrs %0, cntfrq_el0":"=r"(f));
            return f;
        }
    """
    (work / "branches.i").write_text(branch_asm)
    run("--cpu","branches.i")
    branch_bytes = (work / "branches.o").read_bytes()
    stats = run("--check","branches.i")
    assert int(stats["gpu_parsed"]) == (2 if metal else 0)
    assert (work / "branches.o").read_bytes() == branch_bytes
    if metal and platform.machine() == "arm64":
        (work / "branch_check.c").write_text(
            branch_asm.replace("transform(","ref_transform(").replace("frequency(","ref_frequency(")
            + "const unsigned char lut[256]={" + ",".join(str((i*173)%256) for i in range(256)) + "};\n"
            + r"""
                int transform(Buffer *, unsigned, int);
                unsigned long frequency(void);
                int main(void) {
                    if (!frequency() || frequency()!=ref_frequency()) return 1;
                    for (unsigned n=0;n<256;n++) for (int j=-1;j<=18;j++) {
                        Buffer a={23,(int)n-j}, b=a;
                        int x=transform(&a,n,j), y=ref_transform(&b,n,j);
                        if (x!=y || a.value!=b.value || a.pad!=23) return 2;
                    }
                }
            """)
        subprocess.run(["clang","-O2","branch_check.c","branches.o","-o","branch_check"],
                       cwd=work,check=True)
        subprocess.run(["./branch_check"],cwd=work,check=True,timeout=20)

    # Standalone Darwin assembly stays outside Metal and preserves input
    # order, including when sources are split across pipeline batches.
    (work / "inc.h").write_text("#define STEP (BASE + 1)\n")
    (work / "add step.S").write_text("""
        #include "inc.h"
        #if !defined(__ASSEMBLER__) || !defined(__arm64__) || !defined(__APPLE__)
        #error bad assembly environment
        #endif
        .text
        .globl _add_step
        _add_step:
          add w0, w0, #STEP
          ret
    """)
    (work / "twice.s").write_text("""
        .text
        .globl _twice
        _twice:
          add w0, w0, w0
          ret
    """)
    (work / "dispatch.c").write_text("""
        int add_step(int), twice(int);
        int dispatch(int i) { return twice(add_step(i)); }
    """ + (" " * (1 << 20)))
    (work / "entrypoint.i").write_text("int dispatch(int); int mixed_asm(void){return dispatch(10);}")
    mixed = ["add step.S", "dispatch.c", "twice.s", "entrypoint.i"]
    asm_flags = ["-DBASE=10", "-I.", "-std=gnu17"]
    for source in mixed[::2]:
        stats = run("--check", *asm_flags, source, "-o", "asm_only.o")
        assert stats["asm_inputs"] == stats["asm_external_tus"] == stats["units"] == "1"
        assert stats["metal_submits"] == stats["functions"] == stats["gpu_parsed"] == "0"
        assert stats["MB/s"] == stats["front_MB/s"] == "0.00"
        reference = subprocess.check_output(["clang", "-target", "arm64-apple-macos11",
                                             "-c", "-fPIC", "-Qunused-arguments", *asm_flags[:2],
                                             source, "-o", "-"], cwd=work)
        assert (work / "asm_only.o").read_bytes() == reference
    run("--cpu", *asm_flags, *mixed)
    names = [Path(src).stem+".o" for src in mixed]
    baseline = [(work / name).read_bytes() for name in names]
    for mode in ([], ["--native-pp"]):
        stats = run("--check", *mode, *asm_flags, "--pipeline-mib", "1",
                    "--emit-archive", "mixed.a", *mixed)
        assert stats["units"] == "4" and stats["batches"] == "2"
        assert stats["asm_inputs"] == stats["asm_external_tus"] == "2"
        assert stats["functions"] == "2" and int(stats["gpu_parsed"]) == (2 if metal else 0)
        mixed_blob = (work / "mixed.a").read_bytes()
        at = 8
        for name, data in zip(["__.SYMDEF", *names], [None, *baseline]):
            start = at+60+int(mixed_blob[at+3:at+16])
            end = at+60+int(mixed_blob[at+48:at+58])
            assert mixed_blob[at+60:start].rstrip(b"\0").decode() == name
            if data is not None:
                assert mixed_blob[start:start+len(data)] == data
            at = end
        assert at == len(mixed_blob)
    (work / "broken.s").write_text(".text\n  not_an_instruction\n")
    run("--emit-archive", "mixed.a", "dispatch.c", "broken.s", fail=True)
    assert (work / "mixed.a").read_bytes() == mixed_blob
    run("--lex-only", "twice.s", fail=True)
    run("--bench", "2", "twice.s", fail=True)
    if metal and platform.machine() == "arm64":
        (work / "mixed_main.c").write_text("int mixed_asm(void);int main(void){return mixed_asm()!=42;}")
        subprocess.run(["clang", "mixed_main.c", "mixed.a", "-o", "mixed_main"], cwd=work, check=True)
        subprocess.run(["./mixed_main"], cwd=work, check=True)

    # C11 pointer atomics use element strides. GNU operations use bytes.
    (work / "atomic_pointer.i").write_text("""
        struct Cell { int values[3]; };
        typedef _Atomic(struct Cell *) Cursor;
        typedef int * _Atomic AtomicIntPtr;
        static int storage[128];
        static _Atomic(int *) current = storage+64;
        int pointer_steps(int n) {
            int *base=storage+64;
            AtomicIntPtr local=base;
            if (local++!=base || ++local!=base+2 || local--!=base+2 || --local!=base) return 1;
            if ((local+=n)!=base+n || (local-=n)!=base) return 2;
            if (__c11_atomic_fetch_add(&current,n,5)!=base || current!=base+n) return 3;
            if (__c11_atomic_fetch_sub(&current,n,3)!=base+n || current!=base) return 4;
            int *expected=base-1;
            if (__c11_atomic_compare_exchange_strong(&current,&expected,base+1,5,5) || expected!=base) return 5;
            if (!__c11_atomic_compare_exchange_strong(&current,&expected,base+1,5,5)) return 6;
            if (__c11_atomic_exchange(&current,base,4)!=base+1) return 7;
            int *plain=base;
            if (__atomic_add_fetch(&plain,4,5)!=base+1 || __sync_fetch_and_sub(&plain,4)!=base+1 || plain!=base)
                return 8;
            return 0;
        }
        int move_cells(Cursor *p, struct Cell *start, long n) {
            __c11_atomic_init(p,start);
            if (__c11_atomic_fetch_add(p,n,0)!=start || *p!=start+n) return 9;
            if ((*p)++!=start+n || --*p!=start+n) return 10;
            if ((*p-=n)!=start) return 11;
            __c11_atomic_store(p,start+n,3);
            return __c11_atomic_load(p,2)->values[1];
        }
        int pointer_spellings(int * _Atomic *p, _Atomic(int *) *q, int *base) {
            *p=base;
            *q=*p+1;
            return **q;
        }
        typedef int *Ptr;
        Ptr pointer_typedef(_Atomic(Ptr) *p, Ptr value) { return *p=value; }
        struct Pair { _Atomic(int **) row; _Atomic(void *) payload; };
        int nested(struct Pair *s, int **row) {
            s->row=row;
            s->payload=0;
            if (__c11_atomic_exchange(&s->payload,row,5)!=0 || s->payload!=row) return -1;
            return **++s->row;
        }
    """)
    run("--cpu", "atomic_pointer.i")
    pointer_blob = (work / "atomic_pointer.o").read_bytes()
    stats = run("--check", "atomic_pointer.i")
    assert (work / "atomic_pointer.o").read_bytes() == pointer_blob
    assert int(stats["gpu_parsed"]) == (5 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "atomic_cursor.c").write_text("""
            #include <stdatomic.h>
            struct Cell { int values[3]; };
            struct Cell *reserve(_Atomic(struct Cell *) *p) {
                return atomic_fetch_add_explicit(p,1,memory_order_acq_rel);
            }
        """)
        (work / "cursor_main.c").write_text("""
            #include <stdatomic.h>
            #include <pthread.h>
            struct Cell { int values[3]; };
            struct Pair { _Atomic(int **) row; _Atomic(void *) payload; };
            int pointer_steps(int);
            int move_cells(_Atomic(struct Cell *) *,struct Cell *,long);
            int pointer_spellings(int * _Atomic *, _Atomic(int *) *, int *);
            int *pointer_typedef(int * _Atomic *, int *);
            int nested(struct Pair *,int **);
            struct Cell *reserve(_Atomic(struct Cell *) *);
            static struct Cell cells[65536];
            static _Atomic(struct Cell *) cursor;
            static void *worker(void *unused) {
                for(int i=0;i<8192;++i) {
                    struct Cell *c=reserve(&cursor);
                    if(c<cells || c>=cells+65536) return (void*)1;
                    ++c->values[0];
                }
                return 0;
            }
            int main(void) {
                for(int i=-63;i<=63;++i){
                    cells[64+i].values[1]=i+101;
                    if(pointer_steps(i) || move_cells(&cursor,cells+64,i)!=i+101 || cursor!=cells+64+i) return 1;
                }
                int a[2]={8,19}, *row[2]={a,a+1};
                _Atomic(int *) p,q;
                if(pointer_spellings(&p,&q,a)!=19 || p!=a || q!=a+1 || pointer_typedef(&q,a)!=a || q!=a) return 2;
                struct Pair s;
                if(nested(&s,row)!=19 || s.row!=row+1) return 3;
                cursor=cells;
                pthread_t threads[8];
                for(int i=0;i<8;++i) if(pthread_create(threads+i,0,worker,0)) return 4;
                for(int i=0;i<8;++i) {
                    void *error;
                    if(pthread_join(threads[i],&error) || error) return 5;
                }
                if (cursor!=cells+65536) return 6;
                for(int i=0;i<65536;++i) if(cells[i].values[0]!=1) return 7;
                return 0;
            }
        """)
        for mode in ([], ["--native-pp"]):
            stats = run("--check", *mode, "-std=gnu11", "atomic_cursor.c")
            assert stats["functions"] == stats["gpu_parsed"] and int(stats["functions"]) > 0
            subprocess.run(["clang", "-O1", "cursor_main.c", "atomic_pointer.o", "atomic_cursor.o",
                            "-o", "cursor_test"], cwd=work, check=True)
            subprocess.run(["./cursor_test"], cwd=work, check=True, timeout=15)

    # Direct jumps unwind VLAs. Sibling blocks can reuse descriptor
    # offsets, so lexical identity matters even when layouts are equal.
    (work / "dynamic.c").write_text("""
        struct Triple { int a,b,c; };
        extern long consume(struct Triple *p, int n);
        long jump_arrays(int n,int rounds) {
            char fixed[40000];
            long outer[n];
            outer[n-1]=91;
            long sum=0;
            int i=0;
        again:
            fixed[39999]=3;
            if(i>=rounds) goto done;
            if((i&7)==0) goto step;
            {
                _Alignas(64) struct Triple v[n];
                v[n-1].a=i;
                v[n-1].b=n;
                v[n-1].c=fixed[39999];
                sum+=sizeof(v)+consume(v,n);
                if(i&1) goto step;
                {
                    unsigned char buf[n+1];
                    buf[n]=12;
                    if(i&2) goto keep;
                    sum+=buf[n];
                    if(i&4) goto step;
                }
            keep:
                sum+=v[n-1].a;
            }
        step:
            sum+=outer[n-1];
            i++;
            goto again;
        done:
            return sum;
        }
        long backward(int n,int rounds) {
            long sum=0;
        retry:
            if (!rounds--) return sum;
            {
                int a[n];
                a[n-1]=rounds;
                {
                    long b[n+1];
                    b[n]=a[n-1]+1;
                    sum+=b[n];
                    goto retry;
                }
            }
        }
        long same_scope(int n) {
            struct Triple v[n];
            int i=0;
            v[0].a=0;
        more:
            v[0].a+=i;
            if (++i<n) goto more;
            goto finish;
        finish:
            return v[0].a+sizeof(v);
        }
    """)
    run("--cpu", "dynamic.c")
    dynamic_blob = (work / "dynamic.o").read_bytes()
    (work / "dynamic_main.c").write_text("""
        struct Triple { int a,b,c; };
        long consume(struct Triple *p,int n) {
            if ((unsigned long)p%64) return -9999999;
            return p[n-1].a+p[n-1].b+p[n-1].c;
        }
        long jump_arrays(int,int), backward(int,int), same_scope(int);
        long ref_jump(int,int), ref_back(int,int), ref_same(int);
        int main(void) {
            for (int n=1;n<512;++n) {
                if (jump_arrays(n,19)!=ref_jump(n,19)) return 1;
                if (backward(n,33)!=ref_back(n,33)) return 2;
                if (same_scope(n)!=ref_same(n)) return 3;
            }
            if (jump_arrays(4096,12000)!=ref_jump(4096,12000)) return 4;
            if (backward(4096,12000)!=ref_back(4096,12000)) return 5;
            return 0;
        }
    """)
    for mode in ([], ["--native-pp"]):
        stats = run("--check", *mode, "dynamic.c")
        assert (work / "dynamic.o").read_bytes() == dynamic_blob
        assert int(stats["gpu_parsed"]) == (3 if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "-O1", "-Djump_arrays=ref_jump", "-Dbackward=ref_back",
                            "-Dsame_scope=ref_same", "-c", "dynamic.c", "-o", "dynamic_ref.o"],
                           cwd=work, check=True)
            subprocess.run(["clang", "-O1", "dynamic_main.c", "dynamic_ref.o", "dynamic.o",
                            "-o", "dynamic_test"], cwd=work, check=True)
            subprocess.run(["./dynamic_test"], cwd=work, check=True, timeout=15)
    for illegal in [
            "int f(int n){{ int x[n]; goto L; } { int y[n]; L: return y[0]; }}",
            "int f(int n){{ int y[n]; L: return y[0]; } { int x[n]; goto L; }}",
            "int f(int n){int y[n];goto L;int z[n];L:return z[0];}",
            "int f(int n){switch(n){int y[n];case 1:return y[0];}return 0;}",
            "int f(int n,void *p){int x[n];goto *p;}",
            "int f(int x){goto L; return x+({ L: x++; x; });}",
            "int f(int x){return ({ goto L; x; })+({ L: x++; x; });}",
            "int f(int x){return ({ L: x++; L: x; });}",
            "int f(int x){return ({ goto missing; x; });}",
    ]:
        (work / "bad_jump.i").write_text(illegal)
        run("--check", "bad_jump.i", fail=True)

    # The Darwin executable path only gives the system linker objects,
    # archives and linker options. Extensionless -c still emits an object.
    (work / "link.c").write_text("int part(int); int main(void){return part(17)!=42;}")
    (work / "part.i").write_text("int triple(int); int part(int x){return triple(x-3);}")
    (work / "triple.S").write_text(".text\n.globl _triple\n_triple:\nadd w0,w0,w0,lsl #1\nret\n")
    run("-c", "link.c", "-o", "unnamed")
    assert struct.unpack_from("<I", (work / "unnamed").read_bytes(), 12)[0] == 1
    run("--link", "-c", "link.c", fail=True)
    run("--link", "--emit-archive", "lib.a", "link.c", fail=True)
    run("--link", "link.c", "-o", "link.c", fail=True)
    run("-lm", "-c", "link.c", fail=True)
    if metal and platform.machine() == "arm64":
        program = work / "my program"
        args = ["link.c", "part.i", "triple.S", "-o", program]
        stats = run("--native-pp", "--check", *args)
        assert stats["units"] == "3" and stats["asm_inputs"] == "1"
        assert stats["functions"] == stats["gpu_parsed"] == "2"
        assert float(stats["link_ms"]) > 0 and stats["link_inputs"] == "0"
        assert struct.unpack_from("<4I", program.read_bytes()) == (0xfeedfacf, 0x100000c, 0, 2)
        assert not any((work / name).exists() for name in ("link.o", "part.o", "triple.o"))
        subprocess.run([program], cwd=work, check=True)
        saved = program.read_bytes()
        run("link.c", "-o", program, fail=True)
        run("link.c", "broken.s", "-o", program, fail=True)
        assert program.read_bytes() == saved and not list(work.glob(".gpucc-link-*"))
        run("--cpu", "--emit-archive", "libpiece.a", "part.i", "triple.S")
        run("link.c", "-o", "link.o")
        stats = run("--link", "link.o", "libpiece.a", "-Wl,-dead_strip")
        assert stats["units"] == stats["metal_submits"] == "0" and stats["link_inputs"] == "2"
        subprocess.run([work / "a.out"], cwd=work, check=True)
        for mode in ([], ["--cpu"]):
            run(*mode, "link.c", "-L", ".", "-lpiece", "-framework", "CoreFoundation", "-o", program)
            subprocess.run([program], cwd=work, check=True)
        for folder, source in (("dir a","link.c"),("dir b","part.i")):
            (work / folder).mkdir()
            (work / folder / "same.c").write_bytes((work / source).read_bytes())
        run("dir a/same.c", "triple.S", "dir b/same.c", "-o", program)
        subprocess.run([program], cwd=work, check=True)
        assert not list(work.glob(".gpucc-link-*"))
    elif not metal:
        run("--link", "link.c", "-o", "unavailable", fail=True)
        assert not (work / "unavailable").exists()

    # Braces around strings, adjacent literals, embedded zeros, exact fits
    # and zero-filled rows use the size of the destination array.
    (work / "wrapped.i").write_text(r"""
        int check_rows(void) {
            char config[] = { "first " "second", };
            unsigned char a[3] = { "abc" };
            signed char b[7] = { "a\0z", };
            char rows[][4] = { "one", {"two"}, "1234", "y" };
            char table[2][2][4] = { {"A", "xyz"}, {"12","ab" "cd"} };
            char *pointers[] = {"x","y"};
            return sizeof(config)!=13 || config[6]!='s' || config[12]!=0 ||
                   a[2]!='c' || b[1]!=0 || b[2]!='z' || b[6]!=0 || sizeof(rows)!=16 ||
                   rows[1][2]!='o' || rows[2][3]!='4' || rows[3][3]!=0 ||
                   table[0][1][2]!='z' || table[1][1][3]!='d' || pointers[1][0]!='y';
        }
    """)
    run("--cpu", "wrapped.i")
    string_blob = (work / "wrapped.o").read_bytes()
    stats = run("--check", "wrapped.i")
    assert (work / "wrapped.o").read_bytes() == string_blob
    assert int(stats["gpu_parsed"]) == int(metal)
    if metal and platform.machine() == "arm64":
        (work / "wrapped_main.c").write_text("int check_rows(void);int main(void){return check_rows();}")
        run("wrapped_main.c", "wrapped.o", "-o", "wrapped_test")
        subprocess.run(["./wrapped_test"], cwd=work, check=True)

    # A row's sizeof is distinct from the allocation size behind an
    # arbitrary pointer. Query all modes and preserve unevaluated operands.
    query_rows = """
        struct Image { short (*plane[3])[16]; };
        unsigned long row_size(struct Image *s, int y, int mode) {
            switch (mode) {
            case 0: return __builtin_object_size(s->plane[0][y],0);
            case 1: return __builtin_object_size(s->plane[0][y],1);
            case 2: return __builtin_object_size(s->plane[0][y],2);
            case 3: return __builtin_object_size(s->plane[0][y],3);
            default: return sizeof(s->plane[0][y]);
            }
        }
        unsigned long unused_row(short (*p)[16], int *i) {
            return __builtin_object_size(p[(*i)++],0);
        }
    """
    (work / "row_size.i").write_text(query_rows)
    run("--cpu", "row_size.i")
    row_blob = (work / "row_size.o").read_bytes()
    stats = run("--check", "row_size.i")
    assert row_blob == (work / "row_size.o").read_bytes()
    assert int(stats["gpu_parsed"]) == (2 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "row_ref.c").write_text("#define row_size ref_size\n#define unused_row ref_unused\n"+query_rows)
        (work / "row_copy.c").write_text("""
            #include <string.h>
            struct Image { short (*plane[3])[16]; };
            void clear_pair(struct Image *s,int y) {
                memset(s->plane[0][y],0,32*sizeof(short));
            }
        """)
        (work / "row_main.c").write_text("""
            struct Image { short (*plane[3])[16]; };
            unsigned long row_size(struct Image *,int,int),ref_size(struct Image *,int,int);
            unsigned long unused_row(short (*)[16],int *),ref_unused(short (*)[16],int *);
            void clear_pair(struct Image *,int);
            int main(void) {
                short rows[8][16];
                struct Image s={{rows}};
                int i=1;
                if(unused_row(rows,&i)!=ref_unused(rows,&i) || i!=1) return 1;
                for(int y=0;y<7;y++) {
                    for(int mode=0;mode<5;mode++)
                        if(row_size(&s,y,mode)!=ref_size(&s,y,mode)) return 2;
                    for(int j=0;j<8;j++) for(int k=0;k<16;k++) rows[j][k]=27;
                    clear_pair(&s,y);
                    for(int j=0;j<8;j++) for(int k=0;k<16;k++)
                        if(rows[j][k]!=(j==y || j==y+1 ? 0 : 27)) return 3;
                }
                return 0;
            }
        """)
        for mode in ([], ["--native-pp"]):
            run("--check", *mode, "row_copy.c")
            subprocess.run(["clang", "-O1", "row_main.c", "row_ref.c", "row_copy.o", "row_size.o",
                            "-o", "row_test"], cwd=work, check=True)
            subprocess.run(["./row_test"], cwd=work, check=True)

    # Complex numbers travel as a homogeneous pair in the Darwin ABI.
    complex_code = """
        typedef float _Complex F;
        typedef _Complex double D;
        typedef long double _Complex L;
        static const D cx_table[4] = {2.0+3.0i,4.0iF,-(1.0+2.0i)*0.5,(D){4.0, 5.0}};
        D selected(int i) { return cx_table[i&3]; }
        D compose_pair(double x,double y) {D z; __real__ z=x; __imag__ z=y; return z;}
        double parts(D z) {return __real__(z)*3.0 - __imag__(z);}
        D add(D x,D y){return x+y;}
        F mul(F x,F y){return x*y;}
        D divs(D x,D y){return x/y;}
        D convert(F x){return x;}
        F narrow(D x){return x;}
        double realpart(D x){return x;}
        int equal(D x,D y){return (x==y)+2*(x!=y)+4*(!x)+8*(_Bool)y;}
        D times(D x,double n){ return x*n+2.0; }
        D imaginary_unit(double x){ return x+2.0*(__extension__ 1.0iF); }
        D mix(D x, F y){D z=x; z*=y; z/=2.0; return z;}
        D stack(D a,D b,D c,D d,D e){return a+b+c+d+e;}
        D calc(D x,D y){return x+y*x+(y/x)+x*y;}
        D conjx(D x){return ~x;}
        L choose(int n,L x){return n?x:3;}
        F divf_pair(F x,F y){return x/y;}
        D pairs(D a,D b,D c,D d,D e);
        D invoke_pair(D a,D b) { return pairs(a,b,a+b,a-b,a*b); }
        D varpair(int n,...) {
            __builtin_va_list ap;
            __builtin_va_start(ap,n);
            D z=__builtin_va_arg(ap,D);
            F w=__builtin_va_arg(ap,F);
            __builtin_va_end(ap);
            return z+w;
        }
        D conj_cb(D x,D (*cb)(D)) { return x+cb(-x); }
        int cxtruth(D z) { return z ? 7 : 11; }
        D real_mixed(D z, double x) {return x*z + (x-z) + (z/2.0) + (x/z);}
    """
    (work / "cx.i").write_text(complex_code)
    run("--cpu","cx.i")
    cx_blob = (work / "cx.o").read_bytes()
    stats = run("--check","cx.i")
    assert cx_blob == (work / "cx.o").read_bytes()
    assert int(stats["gpu_parsed"]) == (23 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "cx_sdk.c").write_text("""
            #include <complex.h>
            static const double complex origin = 1.0 + I*2.0;
            static const float complex offset = CMPLXF(2.0f,-3.0f);
            double complex use_constants(void){return origin+offset;}
            double complex builtin_pair(double x,double y){return CMPLX(x,y);}
            double complex from_parts(double x,double y){return x+y*I;}
            double complex rotate_complex(double complex z){return conj(z)*I;}
            double norm_complex(double complex z){return creal(z)*creal(z)+cimag(z)*cimag(z);}
        """)
        (work / "cx_main.c").write_text(r"""
            #include <complex.h>
            #include <math.h>
            #include <stdio.h>
            typedef double complex D;
            typedef float complex F;
            D selected(int),compose_pair(double,double),builtin_pair(double,double),use_constants(void);
            double parts(D);
            D add(D,D),divs(D,D),convert(F),times(D,double),imaginary_unit(double),mix(D,F);
            D stack(D,D,D,D,D),calc(D,D),conjx(D),choose(int,D),invoke_pair(D,D),varpair(int,...);
            D conj_cb(D,D (*)(D)),real_mixed(D,double),from_parts(double,double),rotate_complex(D);
            F mul(F,F),narrow(D),divf_pair(F,F);
            double realpart(D),norm_complex(D);
            int equal(D,D),cxtruth(D);
            D pairs(D a,D b,D c,D d,D e) {return a+b+c-d+e;}
            static int same(double x, double y) {
                if(isnan(x) || isnan(y)) return isnan(x) && isnan(y);
                if(x==y) return x!=0 || signbit(x)==signbit(y);
                return 0;
            }
            static int pair(D x,D y) {
                return same(creal(x),creal(y)) && same(cimag(x),cimag(y));
            }
            #define CHECK(exp) do { if(!(exp)) {fprintf(stderr,"line %d input %d\n",__LINE__,i);return 1;} } while(0)
            int main(void) {
                for(int i=-2048;i<=2048;i++) {
                    double a=i/64.0,b=(i*3+11)/32.0;
                    D x=a+b*I,y=(i+2)*0.5-I*9.25;
                    F f=x,g=y;
                    static const D expected[4]={2.0+3.0*I,4.0*I,-(1.0+2.0*I)*0.5,CMPLX(4,5)};
                    CHECK(pair(selected(i),expected[i&3]));
                    CHECK(pair(compose_pair(a,b),CMPLX(a,b)) && same(parts(x),3.0*a-b));
                    CHECK(pair(builtin_pair(a,b),CMPLX(a,b)) && pair(use_constants(),3.0-I));
                    CHECK(pair(add(x,y),x+y));
                    CHECK(pair(mul(f,g),f*g));
                    CHECK(pair(divs(x,y),x/y));
                    CHECK(pair(divf_pair(f,g),f/g));
                    CHECK(pair(convert(f),f) && pair(narrow(y),g));
                    CHECK(same(realpart(y),creal(y)));
                    CHECK(equal(x,y)==2+4*(!x)+8*(_Bool)y && equal(x,x)==9);
                    CHECK(pair(times(x,a),x*a+2.0));
                    CHECK(pair(imaginary_unit(a),a+2.0*I));
                    CHECK(pair(mix(x,g),(x*g)/2.0));
                    CHECK(pair(stack(x,y,x,y,x),x+y+x+y+x));
                    CHECK(pair(calc(x,y),x+y*x+y/x+x*y));
                    CHECK(pair(conjx(x),conj(x)));
                    CHECK(pair(choose(i,y),i?y:3));
                    CHECK(pair(invoke_pair(x,y),pairs(x,y,x+y,x-y,x*y)));
                    CHECK(pair(varpair(2,x,g),x+g));
                    CHECK(pair(conj_cb(y,conj),y+conj(-y)));
                    CHECK(pair(real_mixed(y,a),a*y+(a-y)+y/2.0+a/y));
                    CHECK(pair(from_parts(a,b),x) && pair(rotate_complex(x),conj(x)*I));
                    CHECK(norm_complex(x)==a*a+b*b);
                    CHECK(cxtruth(x)==7 && cxtruth(0)==11 && cxtruth(I)==7);
                }
                static const double special[] = {0.0,-0.0,1.0,-3.0,INFINITY,-INFINITY,NAN};
                for(int i=0;i<49;i++) {
                    D z=CMPLX(special[i/7],special[i%7]);
                    CHECK(pair(compose_pair(special[i/7],special[i%7]),z));
                    CHECK(pair(conjx(z),conj(z)));
                    CHECK(cxtruth(z)==(z?7:11));
                    CHECK(equal(z,z)==(z==z)+2*(z!=z)+4*(!z)+8*(_Bool)z);
                }
                return 0;
            }
        """)
        for mode in ([], ["--native-pp"]):
            stats = run("--check", *mode, "-std=gnu17", "cx_sdk.c")
            assert stats["functions"] == stats["gpu_parsed"] and int(stats["functions"]) >= 5
            subprocess.run(["clang", "-std=gnu17", "-O1", "-ffp-contract=off", "cx_main.c",
                            "cx.o", "cx_sdk.o", "-o", "cx_test"], cwd=work, check=True)
            subprocess.run(["./cx_test"], cwd=work, check=True, timeout=20)

    # Record declarator lists and comma conditions from libpng.
    grouped = r"""
        typedef struct Entry { int a; double b; } Entry, *Ptr, Row[2], **Table;
        typedef union { int n; float f; } *Value, Storage;
        void __attribute__((__format__(__printf__,2,3))) sink(Ptr p,const char *fmt,...) {
            p->a += 3;
        }
        int grouped_test(int n) {
            Row items = {{2,3.5},{4,5.5}};
            Ptr p = &items[1];
            Table t = &p;
            Storage s;
            Value v = &s;
            v->n = 0;
            do (void)sink(*t,"%d",n); while (++v->n, --n > 0);
            return sizeof(Row)+s.n+p->a+items[0].b;
        }
    """
    grouped += "int deep(void){" + "{" * 47 + "return 7;" + "}" * 48
    (work / "grouped.i").write_text(grouped)
    stats = run("--check", "grouped.i")
    assert int(stats["gpu_parsed"]) == (3 if metal else 0)
    if metal and platform.machine() == "arm64":
        (work / "grouped_ref.c").write_text("""
            int grouped_test(int), deep(void);
            int main(void) {
                for (int n=1; n<100; ++n)
                    if (grouped_test(n)!=39+4*n) return 1;
                return deep()!=7;
            }
        """)
        subprocess.run(["clang", "grouped_ref.c", "grouped.o", "-o", "grouped"], cwd=work, check=True)
        subprocess.run(["./grouped"], cwd=work, check=True, timeout=10)

    # Cross-check ARM64 flag outputs and jumps to C labels.
    arm_asm = Path(sys.argv[0]).resolve().with_name("arm64_asm_torture.c")
    (work / "arm_asm.c").write_text(arm_asm.read_text())
    if metal and platform.machine() == "arm64":
        (work / "arm_asm_ref.c").write_text(arm_asm.read_text().replace("arm_", "ref_arm_") + r"""
            unsigned arm_flags(unsigned long, unsigned long);
            unsigned long arm_sum(unsigned long, unsigned long);
            unsigned arm_bits(unsigned, unsigned);
            unsigned arm_choose(unsigned);
            unsigned long arm_edges(unsigned long);
            int arm_gate(unsigned);
            unsigned arm_repeat(unsigned);
            unsigned arm_vla(unsigned, unsigned);

            int main(void) {
                unsigned long edges[] = {0,1,2,3,255,256,~0U,~0UL,1UL<<63,(1UL<<63)-1};
                unsigned long seed = 22971;
                for (unsigned i=0; i<65536; ++i) {
                    unsigned long a = i < 100 ? edges[i/10] : seed;
                    seed = seed*6364136223846793005UL+1442695040888963407UL;
                    unsigned long b = i < 100 ? edges[i%10] : seed;
                    if (arm_flags(a,b) != ref_arm_flags(a,b)) return 1;
                    if (arm_sum(a,b) != ref_arm_sum(a,b)) return 2;
                    if (arm_bits(a,b) != ref_arm_bits(a,b)) return 3;
                    if (arm_choose(a) != ref_arm_choose(a)) return 4;
                    if (arm_edges(a) != ref_arm_edges(a)) return 5;
                    if (arm_gate(a) != ref_arm_gate(a)) return 6;
                }
                for (unsigned i=1; i<=128; ++i) {
                    if (arm_repeat(i) != ref_arm_repeat(i) || arm_repeat(i) != i*3) return 7;
                    if (arm_vla(i,i*3) != ref_arm_vla(i,i*3)) return 8;
                }
                return arm_vla(4096,4096) != 4096*4097/2;
            }
        """)
        subprocess.run(["clang", "-O2", "-c", "arm_asm_ref.c"], cwd=work, check=True)
    for mode in ([[], ["--native-pp"]] if metal else [[]]):
        run("--cpu", *mode, "arm_asm.c")
        asm_cpu = (work / "arm_asm.o").read_bytes()
        stats = run("--check", *mode, "arm_asm.c")
        assert stats["asm_external_tus"] == "0" and stats["functions"] == "8"
        assert int(stats["gpu_parsed"]) == (8 if metal else 0)
        assert asm_cpu == (work / "arm_asm.o").read_bytes()
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "arm_asm_ref.o", "arm_asm.o", "-o", "arm_asm"], cwd=work, check=True)
            subprocess.run(["./arm_asm"], cwd=work, check=True, timeout=20)
            print("ARM64 inline assembly", stats["pp"], stats["gpu_parsed"], "GPU functions,",
                  stats["gpu_parse_tokens"], "tokens, 65536 comparisons passed")

    # Darwin wide and Unicode strings use sizes in code units, including
    # mixed ordinary/prefixed tokens, exact fits and embedded zeros.
    units = [0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xe000, 0xfffe, 0xffff,
             0x10000, 0x1f304, 0x10ffff]
    sample = random.Random(2202)
    while len(units) < 512:
        c = sample.randrange(0xa0, 0x110000)
        if not 0xd800 <= c <= 0xdfff:
            units.append(c)
    escaped = "".join(chr(v) if v < 160 or i % 2 == 0 else "\\U%08x" % v for i,v in enumerate(units))
    literal_source = r"""
        #define L 98
        #define U 45
        #define u 32
        #define u8 67
        #define WRAP(u) (u'a' + (u))
        #if L'🎂' != 0x1f382 || U'\U0001f600' != 0x1f600 || u'語' != 0x8a9e || WRAP(1) != 98
        #error incorrect character in conditional
        #endif
        static int wide[] = L"𝄞" "\n\u00ef" L"!🎂";
        static const unsigned *at = U"Zéro" + 1;
        static unsigned short halfwords[][4] = {u"a🎂", {u"🥖OK"}};
        struct Words { int text[3]; unsigned short pair[2]; };
        static struct Words words = {L"abc", u"\U0001d11e"};
        static unsigned utf32[] = U"SEQUENCE";
        static unsigned short utf16[] = u"SEQUENCE";
        static char utf8[] = u8"SEQUENCE";
        _Static_assert(sizeof(wide) == 24 && sizeof(u"𝄞!") == 8, "unit sizes");
        _Static_assert(sizeof("a" U"é") == 12 && sizeof(L"🙂") == 8, "UTF-32");
        _Static_assert(u'\u1234' == 0x1234 && L'🎂' == 0x1f382 && U'😀' == 0x1f600, "chars");
        unsigned glyph(int i) {
            unsigned short local[] = {u"\u00e9\x1234" "𝄞"};
            int grid[2][4] = {L"αβ", {L"cd\0🎵"}};
            unsigned tail[3] = U"Z\x12345!";
            return wide[i%6] + local[i%5] + grid[i%2][i%4] + halfwords[i%2][i%4]
                 + at[i%4] + words.text[i%3] + words.pair[i%2] + tail[i%3];
        }
        int fourcc(void) { return 'M3UL'; }
        unsigned constants(void) {
            return WRAP(42) + L'\U0001f601' + u'雪' + U'🎵' + u'\xFFFF' + sizeof(u'語') + sizeof(U'語');
        }
        unsigned lengths(void) {
            return sizeof(u"🙂") + sizeof(u8"🙂") + sizeof("A" L"🎵") + sizeof(wide) + sizeof(at[0]);
        }
        unsigned width_at(int i) { return L"\u3000\U0001F331"[i%3] + u"A🙂"[i%4]; }
        unsigned sequence(unsigned *out) {
            unsigned n=0;
            for (unsigned i=0; i<sizeof(utf8); ++i) out[n++]=(unsigned char)utf8[i];
            for (unsigned i=0; i<sizeof(utf16)/2; ++i) out[n++]=utf16[i];
            for (unsigned i=0; i<sizeof(utf32)/4; ++i) out[n++]=utf32[i];
            return n;
        }
    """.replace("SEQUENCE", escaped)
    (work / "unicode.c").write_text(literal_source)
    if metal and platform.machine() == "arm64":
        names = "glyph fourcc constants lengths width_at sequence".split()
        (work / "unicode_ref.c").write_text(
            "".join("#define %s ref_%s\n" % (f,f) for f in names) + literal_source +
            "".join("#undef %s\n" % f for f in names) + """
            unsigned glyph(int), constants(void), lengths(void), width_at(int), sequence(unsigned *);
            int fourcc(void);
            int main(void) {
                if (fourcc()!=ref_fourcc() || constants()!=ref_constants() || lengths()!=ref_lengths()) return 1;
                for(int i=0;i<120;i++) if(glyph(i)!=ref_glyph(i) || width_at(i)!=ref_width_at(i)) return 2;
                unsigned a[4096], b[4096];
                unsigned n = sequence(a);
                if(n!=ref_sequence(b)) return 3;
                for(unsigned i=0;i<n;++i) if(a[i]!=b[i]) return 4;
                return 0;
            }
        """)
        subprocess.run(["clang", "-std=gnu17", "-O2", "-Wno-string-plus-int", "-c", "unicode_ref.c"], cwd=work, check=True)
    for mode in ([], ["--native-pp"]):
        run("--cpu","-std=gnu17",*mode,"unicode.c")
        unicode_cpu = (work / "unicode.o").read_bytes()
        stats = run("--check","-std=gnu17",*mode,"unicode.c")
        assert (work / "unicode.o").read_bytes() == unicode_cpu
        assert stats["functions"] == "6" and int(stats["gpu_parsed"]) == (6 if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "unicode_ref.o","unicode.o","-o","unicode"], cwd=work, check=True)
            subprocess.run(["./unicode"], cwd=work, check=True, timeout=10)
            print("Unicode",stats["pp"],stats["gpu_parsed"],"GPU functions,",
                  stats["gpu_parse_tokens"],"tokens, 512 Unicode scalars passed")

    if metal and platform.machine() == "arm64":
        (work / "wchar.c").write_text(r"""
            #include <wchar.h>
            #include <wctype.h>
            #include <stdio.h>
            #include <locale.h>
            int main(void) {
                const wchar_t *text=L"hé🙂!";
                wchar_t copy[64];
                if (!setlocale(LC_CTYPE,"en_US.UTF-8")) return 1;
                if (wcslen(text)!=4 || wcslen(wcscpy(copy,text))!=4) return 2;
                if (swprintf(copy,64,L"%ls/%lc",text,towupper(L'é'))!=6) return 3;
                return wcscmp(copy,L"hé🙂!/É") != 0;
            }
        """)
        for mode in ([], ["--native-pp"]):
            stats = run("--check","-std=gnu17",*mode,"wchar.c","-o","wchar")
            assert stats["gpu_parsed"] == stats["functions"] and int(stats["functions"]) > 0
            subprocess.run(["./wchar"], cwd=work, check=True, timeout=10)

    # Case ranges are inclusive after conversion to the promoted selector.
    # Compare at the endpoints, across zero and in nested statement expressions.
    case_text = r"""
        enum { B = 5, E = 12 };
        int dispatch(int x) {
            int n = 0;
            switch (x) {
                case (-2147483647-1) ... -65537: return 1;
                case -400 ... -350: n += 8;
                case -7 ... B-1: n += 10; break;
                default: n += 21; break;
                case B ... (2 ? E : 20):
                    switch(x) {
                        case 6 ... 8: n += 120; break;
                        case 10: n += 121; break;
                        default: n += 122;
                    }
                    break;
                case (1 ? 14 : 13): return 15;
                case 'a' ... 'z': return x-32;
                case 2147483640 ... 2147483647: return 2;
            }
            return n;
        }
        int large_signed(long x) {
            switch(x) {
                case (-9223372036854775807L-1) ... -5000000000L: return 1;
                case -10 ... 9999999999L: return 2;
                case 10000000001L ... 9223372036854775807L: return 3;
                default: return 4;
            }
        }
        int large_unsigned(unsigned long x) {
            switch(x) {
                case 0 ... 1: return 10;
                case 0xfffffffffffff000UL ... 0xffffffffffffffffUL: return 11;
                case 0x100000000UL ... 0x8000000000000000UL: return 12;
                default: return 13;
            }
        }
        int expr_range(unsigned x) {
            return 9 + ({ int result=2; switch(x) {
                case 4 ... 19: result=15; break;
                case 0xfffffffcU ... 0xffffffffU: result=23; break;
                default: result=99;
            } result; });
        }
    """
    (work / "ranges.i").write_text(case_text)
    run("--cpu","ranges.i")
    range_cpu = (work / "ranges.o").read_bytes()
    stats = run("--check","ranges.i")
    assert range_cpu == (work / "ranges.o").read_bytes()
    assert stats["functions"] == "4" and int(stats["gpu_parsed"]) == (4 if metal else 0)
    if metal and platform.machine() == "arm64":
        names = ["dispatch","large_signed","large_unsigned","expr_range"]
        (work / "ranges_ref.c").write_text(
            "".join("#define %s ref_%s\n" % (f,f) for f in names) + case_text +
            "".join("#undef %s\n" % f for f in names) + """
            int dispatch(int), large_signed(long), large_unsigned(unsigned long), expr_range(unsigned);
            int main(void) {
                static const unsigned long offsets[] = {0, 1UL<<31, 1UL<<32, 1UL<<63,
                                                       -5000000000UL, 10000000000UL, -65537UL};
                for(unsigned j=0;j<sizeof(offsets)/sizeof(*offsets);j++)
                    for(int i=-8192;i<8192;i++) {
                        unsigned long x = offsets[j]+i;
                        if(dispatch(x)!=ref_dispatch(x)) return 1;
                        if(large_signed(x)!=ref_large_signed(x)) return 2;
                        if(large_unsigned(x)!=ref_large_unsigned(x)) return 3;
                        if(expr_range(x)!=ref_expr_range(x)) return 4;
                    }
                return 0;
            }
        """)
        subprocess.run(["clang", "-O2", "ranges_ref.c", "ranges.o", "-o", "ranges"], cwd=work, check=True)
        subprocess.run(["./ranges"], cwd=work, check=True, timeout=10)
        print("GNU switch ranges",stats["gpu_parsed"],"GPU functions,",
              stats["gpu_parse_tokens"],"tokens, 114688 inputs passed")

    # Large switches and else-if chains split at compound statement
    # boundaries. Compare every branch, call and data site to the ordinary
    # parser, then execute against independently compiled Clang functions.
    switch_body, chain_body = [], []
    for i in range(112):
        body = """
            unsigned a[3] = {x, x+%dU, global};
            unsigned v = helper(a[1]);
            for (unsigned j=0; j<3; ++j) {
                if (j==1 && x==0) continue;
                v = (v+a[j])*33u;
                if (v==9) break;
            }
            if (v&1) v ^= global;
            else v += helper(x);
            x = v;
        """ % i
        edge = "break;"
        if i == 2:
            edge = "if (x&1) goto next_label; break;"
        if i == 3:
            edge = "next_label: x++; break;"
        if i == 8:
            edge = "if (x&1) goto next_label; continue;"
        if i == 9:
            edge = "if (x&4) goto done;"
        if i == 13:
            edge = "goto done;"
        if i == 99:
            edge = "_Alignas(64) unsigned scratch[9]; scratch[5]=x; x=scratch[5]+3; break;"
        if i == 111:
            # The lane detects the VLA. Only this arm should be reparsed.
            edge = "unsigned n=(x&15)+2; unsigned t[n]; t[1]=x; x=t[1]+7; break;"
        switch_body.append("case %d: { %s %s }%s" % (i,body,edge,";" if i==50 else ""))
        chain_body.append("if (key == %d) { %s }" % (i,body))
    arms = """
        static unsigned global = 0x7343;
        static unsigned helper(unsigned x) { return x*13u+3u; }
        unsigned cases(unsigned key, unsigned x) {
            for (unsigned iter=0;iter<2;++iter) {
                switch(key) {
                    %s
                    default: x += 42;
                }
                x ^= 123;
            }
            done: return x;
        }
        unsigned chain(unsigned key, unsigned x) {
            %s
            else x = 55;
            return x+3;
        }
    """ % ("\n".join(switch_body)," else ".join(chain_body))
    (work / "arms.i").write_text(arms)
    run("--cpu","arms.i")
    arms_cpu = (work / "arms.o").read_bytes()
    for flags in (["--arm-gpu-limit", "256"], ["--host-codegen"], []) if metal else ([],):
        stats = run("--check",*flags,"arms.i")
        assert arms_cpu == (work / "arms.o").read_bytes()
        split = metal and not flags
        assert int(stats["gpu_parallel_blocks"]) == (223 if split else 0), stats
        assert int(stats["gpu_parallel_tokens"]) <= int(stats["gpu_parse_tokens"])
        if split:
            assert int(stats["gpu_parallel_tokens"]) >= 18000
            assert stats["gpu_parse_tokens"] == stats["definition_tokens"]
            print("Parallel parser",stats["gpu_parallel_blocks"],"blocks,",
                  stats["gpu_parallel_tokens"],"of",stats["definition_tokens"],"tokens")
    if metal and platform.machine() == "arm64":
        (work / "arms_ref.c").write_text("#define cases ref_cases\n#define chain ref_chain\n"+arms+"""
            #undef cases
            #undef chain
            unsigned cases(unsigned,unsigned),chain(unsigned,unsigned);
            int main(void) {
                for(unsigned i=0;i<120;i++) for(unsigned j=0;j<256;j++) {
                    unsigned x=j*1234567u;
                    if (cases(i,x)!=ref_cases(i,x)) return 1;
                    if (chain(i,x)!=ref_chain(i,x)) return 2;
                }
                return 0;
            }
        """)
        subprocess.run(["clang","-O2","arms_ref.c","arms.o","-o","arms"], cwd=work, check=True)
        subprocess.run(["./arms"], cwd=work, check=True, timeout=10)

    # Darwin initializers and destructor registration, including matching
    # priorities, inherited attributes, archive extraction and dylib unload.
    (work / "lifetime.c").write_text("""
        int printf(const char *, ...);
        int atexit(void (*fn)(void));
        static void emit(unsigned v) { printf("%u ",v); }
        static void after(void) { emit(99); }
        __attribute__((constructor(210))) static void c1(void) { emit(21); }
        __attribute__((destructor(210))) static void d1(void) { emit(71); }
        static void c2(void) __attribute__((__constructor__(105)));
        static void c2(void) { emit(10); }
        static void __attribute__((__destructor__(105))) d2(void) { emit(60); }
        static __attribute__((constructor(210))) void c3(void) { emit(22); atexit(after); }
        static __attribute__((destructor(210))) void d3(void) { emit(72); }
        __attribute__((constructor)) static void begin(void) { emit(30); }
        __attribute__((destructor)) static void finish(void) { emit(80); }
        void entry(void) { emit(40); }
    """)
    if metal and platform.machine() == "arm64":
        (work / "driver.c").write_text("""
            void entry(void);
            int main(void) { entry(); return 0; }
        """)
        (work / "loader.c").write_text("""
            #include <dlfcn.h>
            #include <stdio.h>
            int main(int argc, char **argv) {
                void *h=dlopen(argv[1], RTLD_NOW|RTLD_LOCAL);
                if(!h) return 1;
                void (*f)(void) = dlsym(h,"entry");
                if(!f) return 2;
                f();
                if(dlclose(h)) return 3;
                printf("50 ");
                return 0;
            }
        """)
        for name in ("driver","loader"):
            subprocess.run(["clang","-c",name+".c"],cwd=work,check=True)
        subprocess.run(["clang","loader.o","-o","loader"],cwd=work,check=True)
        subprocess.run(["clang","-O2","-c","lifetime.c","-o","life_ref.o"],cwd=work,check=True)
        def lifetime_trace(obj):
            subprocess.run(["clang","-Wl,-dead_strip","driver.o",obj,"-o","life"],cwd=work,check=True)
            return subprocess.check_output(["./life"],cwd=work,timeout=10)
        def loader_trace(obj):
            subprocess.run(["clang","-dynamiclib","-Wl,-dead_strip",obj,"-o","liblife.dylib"],cwd=work,check=True)
            return subprocess.check_output(["./loader","./liblife.dylib"],cwd=work,timeout=10)
        trace = lifetime_trace("life_ref.o")
        dylib_trace = loader_trace("life_ref.o")
        assert trace == b"10 21 22 30 40 80 72 71 99 60 ", trace
    for mode in ([],["--native-pp"]):
        run("--cpu",*mode,"lifetime.c")
        life_cpu = (work / "lifetime.o").read_bytes()
        stats = run("--check",*mode,"lifetime.c")
        assert (work / "lifetime.o").read_bytes() == life_cpu
        assert int(stats["functions"]) == 11 and int(stats["gpu_parsed"]) == (11 if metal else 0)
        assert b"__mod_init_func\0" in life_cpu and b"___cxa_atexit\0" in life_cpu
        at = life_cpu.index(b"__mod_init_func\0")
        assert struct.unpack_from("<Q",life_cpu,at+40)[0] == 8*8
        assert struct.unpack_from("<II",life_cpu,at+60) == (8,9)
        if metal and platform.machine() == "arm64":
            assert lifetime_trace("lifetime.o") == trace
            assert loader_trace("lifetime.o") == dylib_trace
            run("--check",*mode,"lifetime.c","--emit-archive","liblife.a")
            assert lifetime_trace("liblife.a") == trace
            print("Darwin initializers",stats["pp"],stats["gpu_parsed"],"GPU functions,",
                  stats["gpu_parse_tokens"],"tokens, executable, archive and dylib matched Clang")

    # Register parameters and pointers to rows in typedef declarators.
    (work / "rows.c").write_text("""
        typedef int (*Row)[5], RowArray[3][5], (*Reader)(register Row, register int);
        struct Table { Row pointers[2]; };
        static Row select_row(register struct Table *t, register int i) { return t->pointers[i]; }
        static int read_row(register Row r, register int j) { return r[1][j]; }
        int main(void) {
            RowArray a = {{0},{1,2,3,4,5},{6,7,8,9,10}};
            struct Table table;
            table.pointers[0] = a;
            table.pointers[1] = a + 1;
            Reader reader = read_row;
            char s[16] = "x";
            __builtin___strcat_chk(s, "y", sizeof s);
            char *p = __builtin___strncat_chk(s, "z12", 2, sizeof s);
            return sizeof(Row) != 8 || sizeof(*table.pointers[0]) != 20 || sizeof a != 60 ||
                   reader(select_row(&table,1),3) != 9 || p != s || s[1] != 'y' ||
                   s[2] != 'z' || s[3] != '1' || s[4];
        }
    """)
    for mode in ([[], ["--native-pp"]] if metal else [[]]):
        stats = run("--check", *mode, "rows.c")
        assert int(stats["gpu_parsed"]) == (3 if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "rows.o", "-o", "rows"], cwd=work, check=True)
            subprocess.run(["./rows"], cwd=work, check=True, timeout=10)

    # Match the project's extended floating spellings at the Darwin ABI.
    # Clang lacks these GNU keywords here, so the caller uses ABI equivalents.
    (work / "gnu_floats.c").write_text("""
        typedef _Float32 F;
        typedef struct { _Float64x a, b; } Pair;
        static const _Float32x delta = 0x1.0p-3f32x;
        F mix(F a, _Float64 b, _Float32x c, _Float64x d) {
            auto F local = a + 0.25F32;
            for (auto int i=0; i<3; ++i) local += 0.5f32;
            return (F)(local + b - c + d + delta);
        }
        Pair scale(Pair p, F x) {
            auto _Float64x first = ({ auto _Float64 d = p.a; register F f = x; d + f; });
            return (Pair){first*2.0F64X, p.b + 1.25f64};
        }
        int widths(void) {
            return sizeof(_Float32) == 4 && sizeof(_Float64) == 8 && sizeof(_Float32x) == 8 &&
                   sizeof(_Float64x) == 8 && sizeof(2.0f32) == 4 && sizeof(2.0f64x) == 8;
        }
    """)
    if metal and platform.machine() == "arm64":
        (work / "float_caller.c").write_text("""
            typedef struct { long double a,b; } Pair;
            float mix(float,double,double,long double);
            Pair scale(Pair,float);
            int widths(void);
            int main(void) {
                if (!widths()) return 1;
                for (int i=-8192;i<=8192;i++) {
                    float a=i/37.0f;
                    double b=i/53.0, c=i/71.0;
                    long double d=i/29.0L;
                    float local=a+0.25f;
                    for (int j=0;j<3;++j) local+=0.5f;
                    if (mix(a,b,c,d)!=(float)(local+b-c+d+0.125)) return 2;
                    Pair p=scale((Pair){d,b},a);
                    if (p.a!=(d+a)*2.0 || p.b!=b+1.25) return 3;
                }
                return 0;
            }
        """)
    for mode in ([[], ["--native-pp"]] if metal else [[]]):
        stats = run("--check", *mode, "gnu_floats.c")
        assert int(stats["gpu_parsed"]) == (3 if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "-O2", "-ffp-contract=off", "float_caller.c", "gnu_floats.o",
                            "-o", "gnu_floats"], cwd=work, check=True)
            subprocess.run(["./gnu_floats"], cwd=work, check=True, timeout=10)

    # Check the stored bits as well as the flag for mixed-width arithmetic.
    wide_cases, wide_checks, wide_protos = [], [], []
    operands = ("long", "unsigned long", "__int128", "unsigned __int128")
    for a in operands:
        for b in operands:
            for out in ("signed char", "unsigned char", "int", "unsigned", *operands):
                if "128" not in a+b+out:
                    continue
                for op in ("add", "sub", "mul"):
                    name = f"wide_over_{len(wide_cases)}"
                    sig = f"int {name}({a} a, {b} b, {out} *p)"
                    wide_protos.append(sig + ";\n")
                    wide_cases.append(f"{sig} {{return 7 + __builtin_{op}_overflow(a,b,p);}}\n")
                    wide_checks.append(f"""
                        {{ {out} actual, wanted;
                           int flag = {name}(x,y,&actual);
                           int ref = __builtin_{op}_overflow(({a})x,({b})y,&wanted);
                           if (flag != 7 + ref || actual != wanted) {{
                               fprintf(stderr, "{name} failed at %u\\n", i);
                               return 1;
                           }}
                        }}""")
    (work / "wide_checks.c").write_text("".join(wide_cases))
    if metal and platform.machine() == "arm64":
        (work / "wide_ref.c").write_text("".join(wide_protos) + r"""
            #include <stdio.h>
            typedef unsigned __int128 U;
            static unsigned long state = 157;
            static unsigned long next(void) {
                state = state * 6364136223846793005UL + 1442695040888963407UL;
                return state;
            }
            int main(void) {
                U top = (U)1<<127, mid = (U)1<<64;
                U edge[] = {0,1,2,3,127,128,255,256,~(U)0,-(U)2,top,top-1,top+1,
                            mid,mid-1,mid+1,mid/2,mid/2-1,-mid,-mid/2,0x7fffffff,0x80000000};
                unsigned n = sizeof edge / sizeof edge[0];
                for (unsigned i=0;i<4096;++i) {
                    U x=next(), y=next();
                    x |= (U)next()<<64;
                    y |= (U)next()<<64;
                    if (i<n*n) { x=edge[i/n]; y=edge[i%n]; }
                    else if (i%3==0) { x>>=64; y>>=64; }
                    else if (i%3==1) y=edge[i%n];
        """ + "".join(wide_checks) + "\n}}\n")
        subprocess.run(["clang", "-O1", "-c", "wide_ref.c"], cwd=work, check=True)
    for mode in ([[], ["--native-pp"]] if metal else [[]]):
        stats = run("--check", *mode, "wide_checks.c")
        assert int(stats["gpu_parsed"]) == (len(wide_cases) if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "wide_ref.o", "wide_checks.o", "-o", "wide_checks"], cwd=work, check=True)
            subprocess.run(["./wide_checks"], cwd=work, check=True, timeout=20)

    # Compare 128-bit LSE operations with Apple Clang and exercise retry
    # paths under contention. Both halves must come from the same store.
    atom_pairs = """
        typedef unsigned __int128 U;
        typedef _Atomic(U) A;
        static A local = 17;
        U local_init(void) {
            _Atomic(__int128) v = -7;
            local = 21;
            return ++v + local++;
        }
        U load(A *p) { return *p; }
        void store(A *p, U x) { *p = x; }
        U bump(A *p, U x) { return *p += x; }
        U swap(A *p, U x) { return __c11_atomic_exchange(p,x,4); }
        int compare(A *p, U *expected, U next) {
            return __c11_atomic_compare_exchange_strong(p,expected,next,5,2);
        }
        U operations(A *p, U x) {
            __c11_atomic_init(p,x);
            U a = (*p)++;
            U b = --*p;
            U c = (*p ^= x >> 8);
            U d = (*p &= x);
            U e = (*p |= x);
            return a+b+c+d+e+(*p -= 11);
        }
        U legacy(U *p, U x) {
            U a = __sync_lock_test_and_set(p,x);
            U b = __sync_val_compare_and_swap(p,a,5);
            U c = __sync_bool_compare_and_swap(p,x,6);
            __sync_lock_release(p);
            return a+b+c;
        }
        U plain(U *p, U x) {
            __atomic_store_n(p,x,3);
            U a = __atomic_load_n(p,2);
            U b = __atomic_exchange_n(p,x>>1,0);
            U c = __atomic_compare_exchange_n(p,&a,x,0,4,2);
            return a+b+c+__atomic_load_n(p,0);
        }
    """
    atom_names = ["local_init", "load", "store", "bump", "swap", "compare", "operations", "legacy", "plain"]
    atom_rmw = []
    for op in ("add", "sub", "and", "or", "xor", "nand"):
        for name in ("fetch_" + op, op + "_fetch"):
            atom_names.append(name)
            atom_pairs += f"U {name}(U *p,U v){{return __atomic_{name}(p,v,5);}}\n"
            atom_rmw.append(f"if ({name}(&a,x) != ref_{name}(&b,x) || a!=b) return 11;")
    (work / "atomic_pair.c").write_text(atom_pairs)
    if metal and platform.machine() == "arm64":
        import re
        ref_pairs = re.sub(r"\b(" + "|".join(atom_names) + r")\(", r"ref_\1(", atom_pairs)
        decls = re.sub(r"\{[^{}]*\}", ";", atom_pairs).replace("static A local = 17;", "")
        (work / "pair_main.c").write_text(ref_pairs + decls + r"""
            #include <pthread.h>
            static A counter, image;
            static void *worker(void *arg) {
                for (unsigned k=0;k<50000;++k) {
                    U step=((U)1<<64)+1;
                    if ((unsigned long)arg & 1) bump(&counter,step);
                    else ref_bump(&counter,step);
                    unsigned long tag = k+((unsigned long)arg<<32);
                    U bits = ((U)tag<<64) | ~tag;
                    if ((unsigned long)arg & 2) store(&image,bits);
                    else ref_store(&image,bits);
                    U read = ((unsigned long)arg & 1) ? load(&image) : ref_load(&image);
                    if ((unsigned long)(read>>64) != ~(unsigned long)read) return (void*)1;
                }
                return 0;
            }
            int main(void) {
                if (local_init()!=15 || ref_local_init()!=15) return 1;
                U x = 1;
                A cell, ref;
                for (unsigned i=0; i<4096; ++i) {
                    x = x*6364136223846793005UL + 1442695040888963407UL;
                    U a=~x, b=a;
                    store(&cell,a);
                    if (ref_load(&cell)!=a || swap(&cell,x)!=a || load(&cell)!=x) return 2;
                    U expected = ~x;
                    if (compare(&cell,&expected,a) || expected!=x) return 3;
                    if (!compare(&cell,&expected,a) || expected!=x || load(&cell)!=a) return 4;
                    if (operations(&cell,x)!=ref_operations(&ref,x) || cell!=ref) return 5;
                    if (legacy(&a,x)!=ref_legacy(&b,x) || a!=b || a) return 6;
                    if (plain(&a,x)!=ref_plain(&b,x) || a!=b) return 7;
        """ + "\n".join(atom_rmw) + r"""
                }
                pthread_t threads[8];
                for (unsigned long i=0;i<8;i++)
                    if (pthread_create(threads+i,0,worker,(void*)i)) return 8;
                for (int i=0;i<8;i++) {
                    void *result;
                    if (pthread_join(threads[i],&result) || result) return 9;
                }
                return load(&counter) == ((U)400000<<64)+400000 ? 0 : 10;
            }
        """)
        subprocess.run(["clang", "-O2", "-c", "pair_main.c"], cwd=work, check=True)
    for mode in ([[], ["--native-pp"]] if metal else [[]]):
        stats = run("--check", *mode, "atomic_pair.c")
        assert int(stats["gpu_parsed"]) == (len(atom_names) if metal else 0)
        if metal and platform.machine() == "arm64":
            subprocess.run(["clang", "pair_main.o", "atomic_pair.o", "-o", "pairs"], cwd=work, check=True)
            subprocess.run(["./pairs"], cwd=work, check=True, timeout=20)

    if metal and platform.machine() == "arm64":
        # SDK macros use sizeof(*p) for the lock-free query. Clang handles
        # that differently from a runtime query through compiler-rt.
        (work / "atomic_sdk.c").write_text("""
            #include <stdatomic.h>
            typedef unsigned __int128 U;
            typedef _Atomic(U) A;
            static A a;
            int runtime(unsigned long n) { return 100 + __c11_atomic_is_lock_free(n); }
            int reference(unsigned long);
            int main(void) {
                atomic_init(&a,2);
                if (!atomic_is_lock_free(&a)) return 1;
                U top = ((U)1<<100)|99;
                if (atomic_fetch_add_explicit(&a,top,memory_order_acq_rel)!=2 ||
                    atomic_load(&a)!=top+2) return 2;
                U expected=top;
                if (atomic_compare_exchange_strong(&a,&expected,3) || expected!=top+2) return 3;
                if (!atomic_compare_exchange_strong(&a,&expected,5)) return 4;
                for (int i=0;i<=32;++i) if (runtime(i)!=reference(i)) return 5;
                return atomic_exchange(&a,13)!=5 || a!=13;
            }
        """)
        (work / "reference.c").write_text("""
            int reference(unsigned long n) { return 100 + __c11_atomic_is_lock_free(n); }
        """)
        subprocess.run(["clang", "-O2", "-c", "reference.c"], cwd=work, check=True)
        subprocess.run(["clang", "atomic_sdk.c", "reference.o", "-o", "sdk_ref"], cwd=work, check=True)
        subprocess.run(["./sdk_ref"], cwd=work, check=True, timeout=10)
        for mode in ([], ["--native-pp"]):
            stats = run("--check", *mode, "atomic_sdk.c", "reference.o", "-o", "atomic_sdk")
            assert int(stats["gpu_parsed"]) == int(stats["functions"]) == 2
            subprocess.run(["./atomic_sdk"], cwd=work, check=True, timeout=10)

    # File and block tags have distinct identities. A prototype local to
    # a block can also introduce an import or refer to an existing function.
    (work / "scope.i").write_text("""
        struct S { long file; };
        struct { enum { first = 10, second } code; } flags;
        struct Callback { int (*run)(); };
        enum Code { High = 148 };
        enum Signed { Low = -1 };
        struct Codes { enum Code x:8; enum Signed y:8; };
        struct Tuple { int a[2]; int b; } rows[] = {1,2,3, 4,5,6, 7, [3]={8,9,10}};
        union Choice { int a; long b; } choices[] = {11,12};
        int run(){return second;}
        int f(int *x){return *x;}
        int ignored(int *p){if (*p) return 5; *p=7;}
        int main(void){
            struct S file = {63};
            int n = 0;
            ignored(&n);
            {
                struct S { struct S *p; int x; } s;
                s.x = n; s.p = &s;
                typedef struct Link { struct Link *next; int v; } Link;
                Link a;
                a.next = &a; a.v=3;
                if (s.p->p->x != 7 || a.next->next->v != 3) return 1;
            }
            struct S again = {99};
            if (file.file+again.file != 162) return 2;
            {
                typedef enum { first=32, next=first+1 } E;
                E v = next;
                if(v != 33) return 3;
            }
            if(first != 10) return 4;
            int f(int *);
            extern int abs(int);
            if (abs(-7)!=f(&n)) return 5;
            struct Callback handler;
            handler.run=run;
            if (handler.run()!=11) return 6;
            struct Codes c;
            c.x=High; c.y=Low;
            if(c.x!=148 || c.y!=-1) return 7;
            if (sizeof rows != 48 || rows[1].a[0]!=4 || rows[2].b || rows[3].b!=10) return 8;
            return choices[0].a!=11 || choices[1].a!=12;
        }
    """)
    run("--check", "scope.i")
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang", "scope.o", "-o", "scope"], cwd=work, check=True)
        subprocess.run([work / "scope"], cwd=work, check=True, timeout=10)

    # An indirect return must preserve the caller's frame base even when
    # no arguments or automatic objects otherwise require space.
    (work / "hidden_result.i").write_text("""
        struct Large { char bytes[17]; } source = {"abcdefghijklmnopq"};
        struct Large get(void) { return source; }
        int main(void) {
            int before = 42;
            struct Large value = get();
            return before != 42 || value.bytes[0]!='a' || value.bytes[16]!='q';
        }
    """)
    run("--check", "hidden_result.i")
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang", "hidden_result.o", "-o", "hidden_result"], cwd=work, check=True)
        subprocess.run([work / "hidden_result"], cwd=work, check=True, timeout=10)

    # The caller promotes float to double and narrow integer arguments
    # to int, including those that cross the two register-bank limits.
    (work / "old.i").write_text("""
        typedef int (*Fn)();
        typedef int (*Table[3])(int);
        int get(Table a, int i) { return (*a[i])(i); }
        int via(Fn f, float x, unsigned char y) { return f(x,y); }
        int apple();
        int call_apple(float x, short y) { return apple(x,y); }
        int old(int, double, int, int *);
        int old(a,b,c,v)
            float b;
            register unsigned char a;
            int v[];
            signed short c;
        {
            return (sizeof a==1 && sizeof b==4 && sizeof c==2) ? a + (int)(b*8) + c + v[0] : 0;
        }
        int stack(a,b,c,d,e,f,g,h,i,j,k,l,m,n,o,p,q,r,s)
            float j,k,l,m,n,o,p,q,r;
            int a,b,c,d,e,f,g,h;
            signed char i;
            unsigned short s;
        {
            return a+b+c+d+e+f+g+h+i+s+(int)(j+k+l+m+n+o+p+q+r);
        }
        int from_local(void){int v[]={2}; return old(251,1.25f,-99,v);}
    """)
    run("--check","old.i")
    if metal and platform.machine() == "arm64":
        (work / "old_main.c").write_text("""
            int old(int,double,int,int*);
            int stack(int,int,int,int,int,int,int,int,int,double,double,double,
                      double,double,double,double,double,double,int);
            int from_local(void);
            int via(int (*)(),float,unsigned char);
            int call_apple(float,short);
            int get(int (**a)(int), int);
            int apple(double x,int y){return (int)(2*x)+y;}
            int add(int i){return 17+i;}
            int main(void){
                int v[]={5};
                int (*table[3])(int)={add,add,add};
                if (old(250, 1.25, -123, v)!=142 || from_local()!=164) return 1;
                if (stack(1,2,3,4,5,6,7,8,-120,1,2,3,4,5,6,7,8,9,60000)!=59961) return 2;
                if (via(apple,3.5f,239)!=246 || call_apple(3.5f,-123)!=-116) return 3;
                return get(table,2)!=19;
            }
        """)
        subprocess.run(["clang","-std=c99","old_main.c","old.o","-o","old"],cwd=work,check=True)
        subprocess.run([work / "old"],cwd=work,check=True,timeout=10)

    # Resolve an umbrella's children after standard framework paths.
    # Neither the child nor a sibling must leak into the next input.
    inputs_fw = []
    for parent, number in [("First", 11), ("Second", 22)]:
        umbrella = work / "Frameworks" / (parent + ".framework")
        root = umbrella / "Headers"
        root.mkdir(parents=True)
        (root / "Entry.h").write_text("""
            #if !__has_include(<Inner/Value.h>)
            #error missing nested framework
            #endif
            #include <Inner/Value.h>
        """)
        for child, name, data in [("Inner","Value","#include <Peer/Number.h>"),
                                  ("Peer","Number","#define NUMBER " + str(number))]:
            root = umbrella / "Frameworks" / (child + ".framework") / "Headers"
            root.mkdir(parents=True)
            (root / (name + ".h")).write_text(data + "\n")
        name = parent + ".c"
        inputs_fw.append(name)
        (work / name).write_text(f"""
            #if __has_include(<Inner/Value.h>)
            #error leaked subframework
            #endif
            #include <{parent}/Entry.h>
            #if NUMBER != {number}
            #error resolved sibling under wrong umbrella
            #endif
            int answer(void) {{return NUMBER;}}
        """)
    run("--cpu", "-F", "Frameworks", "-c", *inputs_fw)
    objects = [(work / f).with_suffix(".o") for f in inputs_fw]
    fw_reference = [o.read_bytes() for o in objects]
    run("--check", "--native-pp", "-FFrameworks", "-j", "1", "-c", *inputs_fw)
    assert [o.read_bytes() for o in objects] == fw_reference

    # A size query is unevaluated. The encoder must retain privacy flags.
    (work / "log.i").write_text("""
        int encode(unsigned char *p, int x){
            unsigned long n=__builtin_os_log_format_buffer_size("%{private}d",x++);
            return n==8 && __builtin_os_log_format(p,"%{private}d",x)==p;
        }
    """)
    run("--check","log.i")

    # Darwin ignores x86 stdcall. Attributes in either position in an
    # abstract declarator must preserve the callback's actual ABI.
    (work / "attributes_cast.i").write_text("""
        extern int twice(int) __attribute__((stdcall));
        int __attribute__((stdcall)) twice(int x) { return 2*x; }
        int main(void) {
            void *fn = &twice;
            int a = ((__attribute__((__noinline__)) int (*)(int))fn)(21);
            int b = ((int (__attribute__((noinline)) *)(int))fn)(13);
            return a != 42 || b != 26;
        }
    """)
    run("--check", "attributes_cast.i")
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang", "attributes_cast.o", "-o", "attributes_cast"], cwd=work, check=True)
        subprocess.run([work / "attributes_cast"], cwd=work, check=True, timeout=10)

    # All eight field names hash to bucket zero. Compare both ends of
    # the chain and a typedef used in a declaration and a later cast.
    (work / "buckets.i").write_text("""
        typedef struct { int f1, f9, f10, f18, f21, f29, f36, f47; } Row;
        typedef unsigned Count;
        int main(void) {
            Row r = {1,2,3,4,5,6,7,8};
            Count n = (Count)r.f47;
            return n != 8 || r.f1 != 1 || r.f21 != 5 || r.f9 != 2;
        }
    """)
    run("--check", "buckets.i")
    if metal and platform.machine() == "arm64":
        subprocess.run(["clang", "buckets.o", "-o", "buckets"], cwd=work, check=True)
        subprocess.run([work / "buckets"], cwd=work, check=True, timeout=10)

    # Place an invalid gap in consecutive SIMD words, including the
    # high bit of the first word and the partial word at the end.
    for count in (0, 18, 19, 20, 50, 51, 52):
        source = "int f(int x){int y=x;" + ";" * count + " $ return y;}"
        (work / "gap.i").write_text(source)
        run("gap.i", fail=True)
        assert not (work / "gap.o").exists()

    # Unsupported syntax, ambiguous names, invalid constants and stack
    # limits must all decline before any object is published.
    for bad in ["", 'asm("not_an_instruction");',
                'void f(int x){asm("add %w0,%w0,#4096":"+r"(x));}',
                'void f(int x){asm("rev %w0,%w1":"=r"(x):"2"(x));}',
                'void f(int x){asm("add %w0,%w0,%w[bad]":"+r"(x));}',
                'void f(int x){asm("add %w0,%w0,#1":"=r"(x));}',
                'void f(char v,int x){asm("str %w1,%0":"=m"(v):"r"(x));}',
                'void f(int x){asm("mov %w0,#1": "r"(x));}',
                "int f(int *x){return __atomic_fetch_add(x,2,6);}",
                "int f(int *x){return __atomic_compare_exchange_n(x,x,2,0,5,3);}",
                "int f(int *x){return __atomic_compare_exchange_n(x,x,2,0,3,2);}",
                "int f(int *x){return __atomic_compare_exchange_n(x,1,2,0,5,2);}",
                "int f(float *x){return __atomic_fetch_or(x,1,0);}",
                "int f(int *x){return __sync_fetch_and_xor(x);}",
                "void f(int *p){__builtin_prefetch(p,2);}",
                "void f(int *p){__builtin_prefetch(p,0,4);}",
                "void *f(){return __builtin_frame_address(1);}",
                "void *f(){return __builtin_return_address(3);}",
                "int f(){__builtin_trap(1);}",
                '_Static_assert(0,"failure"); int x;',
                'int f(void){ _Static_assert(sizeof(long)==4,"failure"); return 0; }',
                'int f(){_Alignas(2097152) int x; return x;}',
                '_Alignas(3) int x;',
                'long f(){return sizeof(long[2147483648][2147483648]);}',
                'struct X { int len; char v[]; }; long f(struct X *p){return sizeof(p->v);}',
                "_Thread_local int a; int a;",
                "_Thread_local int a; int *b=&a;",
                "_Thread_local int f(){return 1;}",
                'static __thread int bad __attribute__((section("custom")));',
                "int f(void){ _Thread_local int i; return ++i; }",
                "_Static_assert(((unsigned __int128)1 << 128),\"bad shift\"); int f(void){return 0;}",
                "static __int128 x = 1/0; int f(void){return 0;}",
                "__int128 f(__int128 a){ return a * (void*)0; }",
                "int f(int x[3+]){return 0;}",
                "int f(int n,int x[n++]){return n;}",
                "int f(void){int x[1][2]={{1,2,3}}; return x[0][0];}",
                "int f(void){int x[1][2]={[1][0]=4};return x[0][0];}",
                "int f(void){int x[1][2]={[0][2]=4};return x[0][0];}",
                "int f(int n,int a[n][missing]){return a[0][0];}",
                "int f(int n,int a[n][*]){return a[0][0];}",
                "int f(int n){typedef int A[bad];A a;return sizeof a;}",
                "int f(int n){typedef int A[n+1],B[bad+1]; A a;return sizeof a;}",
                "int f(int n){int a[n][n++];return sizeof a;}",
                "int f(int n){int a[n][1/0];return sizeof a;}",
                "int f(int n){int a[n][bad];return sizeof a;}",
                "typedef union {int *p;} U __attribute__((transparent_union));"
                "extern void g(U);void f(double *d){g(d);}",
                "int f(void){return __builtin_rotateleft32(1);}",
                "int f(void){return __builtin_rotateright64(1,2,3);}",
                "int f(void){return __builtin_assume(1);}",
                "int f(void){return sizeof(int[0]);}",
                "_Static_assert(1 && 1/0,\"invalid\"); int f(void){return 0;}",
                'void f(void){asm("mov x2,xzr");}',
                'void f(void){asm("add x3,x3,x3":::"x3");}',
                'void f(long *p){asm("ldr x4,[%0],#8"::"r"(p):"x4");}',
                'void f(long *p){asm("ldr x4,[%0],#256":"+r"(p)::"x4");}',
                "struct T{int x:2;}; struct T a; int *p=&a.x;",
                "struct T{int x;}; struct T a; int *p=&a.y;",
                'int a[2]={[1 ... 3]=2};',
                'int a[]={[4 ... 1]=2};',
                'int test(void){_Atomic(int) n=3;return n*=5;}',
                'int f(int *p){return __c11_atomic_load(p,5);}',
                "int f(void){ int a[3]={[3]=4}; return a[0]; }",
                "int f(void){ return (int[2]){[2]=5}[0]; }",
                "int f(void){ int a[262145]; return a[0]; }",
                "int f(int n){ int a[n]={0}; return a[0]; }",
                "double x = 2.0f & 4;",
                "int x = (int)1e90;",
                "int f(int x){if(x)return;}",
                "int *x=(int[1]){1,2};",
                "int *x=(int[]){[300000000]=1};",
                "#pragma GCC visibility pop\nint x;",
                "int f(){int a[2][2][2]={{{1,2,3}}};return a[0][0][0];}",
                "int f(){int (*p[0])(int);return 0;}",
                "int n=sizeof((int[]){[300000000]=0});",
                "int f(){struct A{int a[2];} x={{1,2,3}};return x.a[0];}",
                "struct TooLarge{char a[1<<27];char b;}; int f(){return sizeof(struct TooLarge);}",
                "int f(){int __attribute__((aligned(3))) x=2;return x;}",
                "int f(){int x __attribute__((aligned(2097152))); return sizeof(x);}",
                "int f(){return __builtin_parity(1,2);}",
                "int f(){return ((int[1+1]){1,2,3})[0];}",
                "int f(int (*arr)[]){return sizeof *arr;}",
                "int f(int (*arr)[]){return arr[1][2];}",
                "struct Hooks {int (^block)(int);}; int f(struct Hooks h){return h.block(0);}",
                r'char invalid[]="\ud800";', r'char invalid[]="\U00110000";',
                r'char invalid[]="\u01ab\U0021";',
                "int f(){ { extern int other; } return other; }",
                "int f(){extern int x=4; return x;}",
                "int f(int (*v)[5]); int (*bad(void))(int (*)[3]) { return f; }",
                "struct A{char txt[2];};int f(){struct A a={\"bad\"};return a.txt[1];}",
                "typedef float V __attribute__((vector_size(16))); V f(V a){return a>>1;}",
                "typedef float V __attribute__((vector_size(16))); V f(V a){return a%a;}",
                "typedef int V __attribute__((vector_size(8))); typedef int W __attribute__((vector_size(16))); V f(W a){return (V)a;}",
                "typedef int V __attribute__((vector_size(8))); V f(V a){return a+(int*)0;}",
                "int f(void){return ({int a=1; a});}",
                "int f(void){return ({for(int k=0;k<2;k++);k;});}",
                "int f(void){return ({do {;} while(0) 2;});}",
                "int f(void){return ({for(;;) break;continue;2;});}",
                "int f(void){return ({switch(2){case 1: ;case 1: ;}2;});}",
                "int f(void){switch(0){case 0:return ({case 2: ;1;});}return 0;}",
                "int f(void){return ({int a=1; int a=2; a;});}",
                "int f(void){return ({int a=1; a;})+a;}",
                "int f(void){return ({int a=1;});}",
                'void f(int v){asm("cbnz %w0, 3f"::"r"(v));}',
                'void f(int v){asm("cbnz %w0, 3b"::"r"(v));}',
                'void f(int v){asm("cmp %w0,#0\\nb.zz 3f\\n3:"::"r"(v));}',
                'void f(long v){asm("mrs %0, unknown_el0":"=r"(v));}',
                "int f(_Atomic(int *) *p){return (*p|=2)!=0;}",
                "int f(_Atomic(int *) *p){return (*p+=1.5)!=0;}",
                "int f(_Atomic(int *) *p){return (*p+=*p)!=0;}",
                "int f(_Atomic(void *) *p){return (*p)++!=0;}",
                'int f(void){char a[2]={"abc"};return a[0];}',
                'int f(void){char a[]={"a","b"};return a[0];}',
                'int f(void){char a[2][2]={"abc"};return a[0][0];}',
                "typedef struct {int x;} Row[0]; int f(){return 0;}",
                "void f(void); int g(void){return (int)f();}",
                "int f(void){do {} while (1,(void)1); return 0;}",
                "typedef struct {int x;} T,*T; int f(){return 1;}",
                'void f(void){asm goto("b %l[x]"::::missing);x:;}',
                'void f(void){asm goto("b %l0"::::missing);}',
                'void f(void){asm goto("b %l1"::::x);x:;}',
                'void f(void){asm("b %l[x]");x:;}',
                'void f(void){asm goto("b %l[x]"::::x,x);x:;}',
                'void f(int n){asm goto("b %l[x]"::::x);int a[n];x:a[0]=2;}',
                'void f(int a){asm goto("tbnz %w0,#32,%l[x]"::"r"(a)::x);x:;}',
                'void f(int a){asm("cmp %w1,#0":"=@cczz"(a):"r"(a));}',
                'void f(int a){asm("nop":"=@cceq"(a));}',
                'void f(int a){asm("cmp %w0,#0":"=@ccne"(a));}',
                r'int a[]=u"wrong width";', r'unsigned short a[]=u"\x10000";',
                r'int a[]=L"a" U"b";', r'char a[]=u8"hi" L"!";',
                r"int a=u'\U0001f600';", r"int a=U'\ud800';", r"int a=L'\x100000000';",
                r'int f(){int x[2]=L"abc"; return x[0];}',
                r'int f(){char x[2]=u"x"; return x[0];}',
                "void f(int x){switch(x){case -3 ... 2:case 0:break;}}",
                "void f(int x){switch(x){case 5:case 1 ... 9:break;}}",
                "void f(int x){switch(x){case 2 ... 6:case 6 ... 14:break;}}",
                "void f(int x){switch(x){case -4 ... 6:case -2 ... 1:break;}}",
                "void f(int x){switch(x){case 1 ... 2:case -4 ... 5:break;}}",
                "void f(unsigned x){switch(x){case 0xffffffffU:case -2 ... -1:break;}}",
                "__attribute__((constructor(65536))) void f(void){}",
                "__attribute__((constructor)) int f(void){return 1;}",
                "__attribute__((destructor)) void f(int n){}",
                "__attribute__((constructor(105),constructor(112))) void f(void){}",
                "__attribute__((constructor)) int a=7;",
                "double f(void){return 0.5f33;}",
                "double f(void){return 1.0f32xx;}",
                "int f(__int128 x,float *p){return __builtin_sub_overflow(x,2,p);}",
                "int f(float x,__int128 *p){return __builtin_mul_overflow(x,2,p);}",
                "unsigned __int128 f(unsigned __int128 *p){return __atomic_load_n(p,3);}",
                "int f(__int128 *p){return __atomic_test_and_set(p,5);}",
                "int f(void){{int only_here(int);} return only_here(1);}",
                "int f(void){extern int g(int);return g(1);} int h(void){return g(2);}",
                "int f(void){typedef enum { x } T;return x;} int g(void){return x;}",
                "struct S {int x[2];}; struct S s=1;",
                "int f(a,b) int a; {return a;}",
                "int f(a,b) int a,a; {return a;}",
                "int f(a) int b; {return b;}",
                "int f(a,a) int a; {return a;}",
                "int f(double); int f(a) int a; {return a;}",
                "int f(float); int (*bad)()=f;",
                "int f(void); int g(void){return f(2);}",
                'void f(char *p){__builtin_os_log_format(p,"%s",p);}',
                'void f(char *p){__builtin_os_log_format(p,"%{sensitive}d",42);}',
                'void f(char *p){__builtin_os_log_format(p,"%ld",42);}',
                'void f(char *p){__builtin_os_log_format(p,"%d");}',
                'long f(char *p){return __builtin_os_log_format_buffer_size(p);}',
                "int f(void *p){return ((int (__attribute__((ms_abi)) *)(int))p)(1);}",
                "struct R{int f1,f9,f10,f18,f21,f29,f36,f47;}; int f(struct R *p){return p->f54;}",
                "int f(int *x){return __atomic_load_n(x,3);}",
                "int f(double _Complex z){return z<0;}",
                "int f(double _Complex z){return z&1;}",
                "int f(double _Complex z){return z%2;}",
                "int f(double _Complex z){return z<<1;}",
                "void f(int *x){__atomic_store_n(x,42,2);}",
                "int f(int *x,int k){return __atomic_load_n(x,k);}",
                "int f(void){ int a[3+1]; return a[0] + ; }",
                'int a __attribute__((section("abcdefghijklmnopq")));',
                'int b __attribute__((section("__TEXT,__text")));',
                'int c __attribute__((aligned(3)));',
                'int alias(void) __attribute__((alias("missing")));',
                'int a(){return 1;} long b() __attribute__((alias("a")));',
                "int f(){return _Generic(1, long: 2);}", "int f(){return _Generic(1,int:2,int:3);}",
                "int f(int x){return __builtin_choose_expr(x,3,4);}",
                "int f(){return __builtin_add_overflow(1,2,3);}",
                "int f(){return __builtin_mul_overflow(1,2);}",
                "int f(){static void *p=&&missing;goto *p;}",
                "void f(int x){goto *x;}", "int f(){return __builtin_expect(1);}",
                "int f(int x){switch(x){case (1<<1): case 2: return x;}return 0;}",
                "int v[1<<32];", "int v[4/0];", "int a[][2]={{1,2,3}};", "int a[][0]={{}};", "extern int a[]; int f(){return sizeof(a);}",
                "typedef struct O *P; int f(P p){return p->missing;}",
                'void f(int v){asm("rev %x0, %x1":"=r"(v):"r"(v));}',
                'void f(int v){asm("crc32b %w1, %w1, %w0":"+r"(v):"r"(v));}',
                'void f(void){asm volatile("unknown");}', 'void f(void){asm volatile("nop":::"x19");}',
                "struct X {int a;}; int f(struct X x){return x.b;}",
                "struct X {int a:5;}; long f(struct X x){return (long)&x.a;}", "int f(int n){int a[n]={1};return a[0];}",
                "int f(int n){goto x;int a[n];x:return a[0];}", "int f(void){goto unknown;}", "int f(){start: start: return 1;}",
                "int f(){case 1:return 2;}", "int f(){switch(1){case 0:case 0:break;}return 0;}",
                "int f(){switch(1){default:default:break;}return 0;}", "typedef int (*F)(int); int f(F g){return g(1,2);}",
                "typedef int (*F)(int); int f(F g){return missing(1);}",
                "typedef int (*F)(int); int f(double x){return x;} F g=f;", "typedef int X; typedef unsigned X; X f(){return 1;}",
                "int x[3]={[3]=2};", "int x[] = {[-1]=2};", "int f(){return 1 ? 2;}", "int f(){return 1 : 2;}",
                "int f(){return ++3;}", "int f(int a){return (a+1)=4;}", "int f(double x){return x&3;}", "double f(double x){return ~x;}",
                "long f(double a,int *b){return a-b;}", "int f(int,...); int g(){return f();}",
                "int f(int); int f(int x,...){return x;}",
                "int f(int a){__builtin_va_list v;__builtin_va_start(v,a);return a;}",
                "int f(int a,...){__builtin_va_list v;return __builtin_va_arg(v,short);}",
                "int global = ;", "long x; int x;", "int a=1,a=2;",
                "static int f(int); int g(){return f(1);}", "int *p=&missing;",
                "int a[2]={1,2,3};", 'char a[2]="abc";', "int a=foo();",
                "int x; int x(){return 0;}", "long x[];", "long f(int *p){return p+p;}",
                "int f(void){int a[3]={1,2,3,4};return a[0];}",
                "int f(){int a[0];return 0;}", "int f(){long a[131073];return a[0];}",
                "long f(){return (long)&3;}", "long f(int *p){return p*3;}",
                "long f(unsigned long); long f(int a){return a;}", "int f(int a, int a){return a;}",
                "int f(){return 1;} int f(){return 2;}", "int f(){return 1;} int g",
                "int f(){return 2;} #pragma weak f", "int f(int *p){return **p;}",
                "int f(){return foo();}",
                "int f(int x){int x=3;return x;}", "int f(){break; return 1;}",
                "int f(){continue; return 1;}", "int f(){if (0) int i=1;return 0;}",
                "int f(){for(int i=0; i<3; i++){} return i;}",
                "int f(){ {int x=3;} return x;}", "int f(){return 0 && missing();}",
                "int f(int); int f(unsigned x){return x;}",
                "int f(int x){return g(x)+1;} int g(int y){return y;}",
                "int f(int x){return x;} int g(int a){return 1+f(a,2);}",
                "int f(){return 0;} int g(){int f=1; return f()+2;}",
                "int f(){" + "{ "*48 + "return 0;" + "}"*49,
                "int f(){" + "".join(f"int a{i}=0;" for i in range(257)) + "return 0;}",
                "extern int f(int); int g(void){return f();}",
                "extern int f(int); int g(void){return f(1,2);}",
                "extern int f(int); int g(int f){return f(1);}",
                "extern int f(int); int g(void){return f(());}",
                "long long long f(){return 0;}", "int f(){return 1 + ;}",
                "int f(){return " + "(" * 50 + "1" + ")" * 50 + ";}",
                "int f(){return " + "+".join(["1"]*66000) + ";}",
                *("int f(){return " + val + ";}" for val in
                  ["x", "08", "42garbage", "0x10000000000000000U", "1Ll", "1UU", "$4", "1.0junk"])]:
        (work / "bad.i").write_text(bad)
        run(*inputs, "bad.i", fail=True)
        assert not (work / "bad.o").exists()
    for opts in (["-mcmodel=kernel"], ["--kernel-manifest", "wrong"],
                 ["-mno-sse"], ["--emit-archive", "expressions.i"]):
        run("expressions.i", *opts, fail=True)

    # Keep source-order objects and fixups when a single TU spans
    # the compact, Metal statement and concurrent CPU statement paths.
    (work / "mixed_jobs.i").write_text("""
        int tiny(int x) { return x+17; }
        int flag = 4;
        int large(int x) {
            for (int i=0;i<10;i++) {
                x += tiny(i) + flag;
                if ((x & 3) == 0) x -= flag;
                if (x > 1500) break;
            }
            return x;
        }
        int small(int x) { return large(x)+flag; }
    """)
    (work / "cpu_jobs.i").write_text("""
        extern int flag;
        int small(int);
        int total(int n) {
            int v=0;
            for (int i=0;i<n;i++) {
                switch(i%3) {
                case 0: v+=small(i); break;
                case 1: v+=2*flag; break;
                default: v+=i;
                }
            }
            return v;
        }
    """)
    jobs = ["mixed_jobs.i","cpu_jobs.i","expressions.i"]
    output_paths = [work / (Path(f).stem+".o") for f in jobs]
    def coverage(stats, host_count):
        assert int(stats["functions"]) >= host_count
        gpu = int(stats["functions"])-host_count if metal else 0
        assert int(stats["gpu_parsed"]) == int(stats["gpu_functions"]) == gpu
        actual, total = int(stats["gpu_parse_tokens"]), int(stats["definition_tokens"])
        assert total > 0
        if not gpu:
            assert actual == 0
        elif host_count:
            assert 0 < actual < total
        else:
            assert actual == total
    run("--cpu",*jobs)
    job_bytes = [f.read_bytes() for f in output_paths]
    coverage(run("--check", *jobs),0)
    threshold = ["--check","--arm-gpu-limit","48"]
    coverage(run(*threshold,*jobs[:2]),2)
    assert [f.read_bytes() for f in output_paths] == job_bytes
    only_host = run(*threshold,"cpu_jobs.i")
    coverage(only_host,1)
    assert (work / "cpu_jobs.o").read_bytes() == job_bytes[1]
    counts = run("--bench","2","--copies","3",*threshold,*jobs[:2])
    coverage(counts,6)
    assert counts["functions"]=="12"
    if metal:
        assert only_host["metal_submits"] == "2"
    run("--arm-gpu-limit","47","mixed_jobs.i",fail=True)
    run("--arm-gpu-limit","131073","mixed_jobs.i",fail=True)
    run("--arm-gpu-limit","128","--lex-only","mixed_jobs.i",fail=True)

    # Target defaults, quoted includes, object and function macros, and
    # mixed .c/.i jobs. Compare the object to independent Clang preprocessing.
    (work / "inc").mkdir()
    (work / "inc" / "target.h").write_text("""
        #pragma once
        #if !defined(__arm64__) || !defined(__APPLE__) || !defined(__MACH__)
        #error missing target macros
        #endif
        #if defined(__linux__) || defined(__x86_64__) || __SIZEOF_LONG_DOUBLE__ != 8
        #error incompatible target
        #endif
        #if __ENVIRONMENT_MAC_OS_X_VERSION_MIN_REQUIRED__ != 110000
        #error wrong deployment target
        #endif
        #ifndef __CHAR_UNSIGNED__
        #error wrong plain char
        #endif
        #define JOIN(a,b) a ## b
        #define OFFSET 9
        #define DELTA(x) ((x)+SCALE)
    """)
    (work / "native.c").write_text("""
        #include <target.h>
        #include <target.h>
        int JOIN(foo,bar)(int x) { return DELTA(x) + __SIZEOF_POINTER__ + OFFSET; }
        int extra(int y) { return __SIZEOF_LONG_DOUBLE__ + y + SCALE; }
    """)
    opts = ["-Iinc","-DSCALE=17","-funsigned-char","native.c","expressions.i"]
    run("--cpu",*opts)
    raw = (work / "native.o").read_bytes()
    for backend in ("--cpu", "--metal") if metal else ("--cpu",):
        pp = run(backend,"--check","--native-pp",*opts)
        assert pp["pp"] == "native" and int(pp["pp_candidates"]) > 0
        if backend == "--metal":
            # The host fills the .i slice between preprocessing and lexing.
            assert pp["gpu_parsed"] == pp["functions"] and pp["pp_fused"] == "0"
            assert pp["metal_submits"] == "4"
        assert (work / "native.o").read_bytes() == raw

    # Retained buffers and native mode must not leak into the default target.
    env = dict(os.environ, GPUCC_DAEMON_SOCK=str(work / "native.sock"), GPUCC_DAEMON_BIN=str(exe))
    def request(*args):
        return subprocess.check_output([exe.with_name("gpucc-client"), *args], cwd=work, env=env, timeout=90)
    try:
        for extra in (threshold, ["--check"], ["--cpu"], threshold):
            request(target,*extra,*jobs)
            assert [f.read_bytes() for f in output_paths] == job_bytes
        request(target, "--check", "--native-pp", *opts)
        assert (work / "native.o").read_bytes() == raw
        (work / "target.c").write_text("""
            #if defined(__linux__) && defined(__x86_64__) && !defined(__APPLE__)
            int platform(void) { return 1; }
            #elif defined(__APPLE__) && defined(__arm64__) && !defined(__linux__)
            int platform(void) { return 2; }
            #else
            #error mixed target
            #endif
        """)
        request("--native-pp","--check","target.c")
        assert (work / "target.o").read_bytes().startswith(b"\x7fELF")
        request(target,"--native-pp","--check","target.c")
        assert (work / "target.o").read_bytes()[:4] == b"\xcf\xfa\xed\xfe"
        request(target, "--check", "flow.c")
        assert (work / "flow.o").read_bytes() == obj
        request(target, "--check", *inputs)
        assert (work / "basic.o").read_bytes() == expected[0]
        (work / "simple.i").write_text("int main(void){return 0;}")
        request("simple.i")
        assert (work / "simple.o").read_bytes().startswith(b"\x7fELF")
        request(target, "--check", "simple.i")
        assert (work / "simple.o").read_bytes()[:4] == b"\xcf\xfa\xed\xfe"
    finally:
        request("--daemon-stop")
print("gpucc ARM64 Darwin tests passed")
