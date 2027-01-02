#!/usr/bin/env python3
"""Multi-TU Declaration Analysis & Cooperative BFS Reachability Torture Suite (Task E).

Exercises:
- Mutually recursive structs, forward-declared struct pointers vs complete value fields
- Typedef shadowing/hiding, anonymous structs/unions, >80-field large structs
- Bitfields, #pragma pack(push/pop/N), __attribute__((packed)), __attribute__((aligned))
- Deferred _Atomic(struct AtomPair8) (7950697 regression)
- Enum constant expressions (literal, negative, shifts, casts, self-referential, enum in fn-ptr fields)
- _Static_assert on sizeof / _Alignof / offsetof
- Custom __attribute__((section(...))) ordering & designated initializers (data & bss deferred structs)
- Deep static inline call chains (16 hops), cycles, dead static inlines, address-taken static inlines (BFS)
- Multi-TU batch straddling giant_thresh boundaries (~39K, ~40K, ~41K, >100K tokens)
- Negative diagnostics: conflicting function redecl & duplicate member in >80-field struct
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path


TU_MAIN_C = r'''
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

/* 1. Mutually recursive structs & forward declarations */
struct NodeB;
struct NodeA {
    struct NodeB *next_b;
    int a_val;
};
struct NodeB {
    struct NodeA *next_a;
    long b_val;
};

/* 2. Complete value fields vs forward pointer fields */
struct InnerVal {
    uint16_t u16;
    uint64_t u64;
};
struct OuterMix {
    struct NodeA *ptr_a;
    struct InnerVal val_in;
    struct InnerVal arr_in[3];
};
_Static_assert(sizeof(struct InnerVal) == 16, "InnerVal size");
_Static_assert(offsetof(struct InnerVal, u64) == 8, "InnerVal u64 off");
_Static_assert(offsetof(struct OuterMix, val_in) == 8, "OuterMix val_in off");
_Static_assert(sizeof(struct OuterMix) == 72, "OuterMix size");

/* 3. Typedef shadowing/hiding */
typedef int ShadowT;
static int test_typedef_shadow(ShadowT x) {
    int ShadowT = x + 7;
    {
        typedef long ShadowT;
        ShadowT y = 100L;
        return (int)y + x;
    }
}
static int test_typedef_shadow2(ShadowT x) {
    int ShadowT = x * 3;
    return ShadowT + 1;
}

/* 4. Anonymous structs & unions (nested) */
struct AnonNest {
    int tag;
    union {
        struct {
            uint16_t lo;
            uint16_t hi;
        };
        uint32_t word;
    };
    struct {
        uint8_t b0;
        uint8_t b1;
    };
};
_Static_assert(offsetof(struct AnonNest, lo) == 4, "AnonNest lo");
_Static_assert(offsetof(struct AnonNest, hi) == 6, "AnonNest hi");
_Static_assert(offsetof(struct AnonNest, word) == 4, "AnonNest word");
_Static_assert(offsetof(struct AnonNest, b0) == 8, "AnonNest b0");
_Static_assert(offsetof(struct AnonNest, b1) == 9, "AnonNest b1");
_Static_assert(sizeof(struct AnonNest) == 12, "AnonNest size");

/* 5. Bitfields, #pragma pack, __attribute__((packed)), __attribute__((aligned)) */
struct BfNorm {
    unsigned a : 3;
    unsigned b : 5;
    unsigned : 0;
    int c : 7;
    unsigned d : 9;
};
_Static_assert(sizeof(struct BfNorm) == 8, "BfNorm size");

struct __attribute__((packed)) BfPacked {
    uint8_t tag;
    uint32_t val;
    uint16_t tail;
};
_Static_assert(sizeof(struct BfPacked) == 7, "BfPacked size");
_Static_assert(offsetof(struct BfPacked, val) == 1, "BfPacked val");
_Static_assert(offsetof(struct BfPacked, tail) == 5, "BfPacked tail");

#pragma pack(push, 2)
struct Pack2 {
    uint8_t a;
    uint32_t b;
    uint8_t c;
};
#pragma pack(pop)
struct PackRestore {
    uint8_t a;
    uint32_t b;
};
_Static_assert(sizeof(struct Pack2) == 8, "Pack2 size");
_Static_assert(offsetof(struct Pack2, b) == 2, "Pack2 b");
_Static_assert(sizeof(struct PackRestore) == 8, "PackRestore size");
_Static_assert(offsetof(struct PackRestore, b) == 4, "PackRestore b");

struct __attribute__((aligned(16))) Aligned16 {
    int x;
};
_Static_assert(_Alignof(struct Aligned16) == 16, "Aligned16 align");
_Static_assert(sizeof(struct Aligned16) == 16, "Aligned16 size");

/* 6. Deferred _Atomic(struct AtomPair8) (7950697 regression) */
struct AtomPair8 {
    uint32_t lo;
    uint32_t hi;
};
typedef _Atomic(struct AtomPair8) AtomicPair8T;
_Static_assert(sizeof(AtomicPair8T) == 8, "AtomPair8 size");
_Static_assert(_Alignof(AtomicPair8T) == 8, "AtomPair8 align");

/* 7. Enum constant expressions & enum in fn-ptr struct fields */
enum Mode {
    MODE_NEG  = -3,
    MODE_NEXT,
    MODE_BIT0 = (1U << 0),
    MODE_BIT5 = ((unsigned long)1 << 5),
    MODE_COMB = (MODE_BIT0 | MODE_BIT5),
    MODE_REF  = MODE_COMB + 9,
};
_Static_assert(MODE_NEG == -3, "MODE_NEG");
_Static_assert(MODE_NEXT == -2, "MODE_NEXT");
_Static_assert(MODE_BIT5 == 32, "MODE_BIT5");
_Static_assert(MODE_COMB == 33, "MODE_COMB");
_Static_assert(MODE_REF == 42, "MODE_REF");

struct OpsWithEnum {
    enum Mode (*get_mode)(enum Mode in);
    int (*combine)(enum Mode a, int b);
    int flags;
};
_Static_assert(sizeof(struct OpsWithEnum) == 24, "OpsWithEnum size");

/* 8. Large struct (>80 fields + anon union) exercising fast 512-bit bloom & Tier-2 layout */
struct BigStruct90 {
    int f00, f01, f02, f03, f04, f05, f06, f07, f08, f09;
    int f10, f11, f12, f13, f14, f15, f16, f17, f18, f19;
    int f20, f21, f22, f23, f24, f25, f26, f27, f28, f29;
    int f30, f31, f32, f33, f34, f35, f36, f37, f38, f39;
    int f40, f41, f42, f43, f44, f45, f46, f47, f48, f49;
    int f50, f51, f52, f53, f54, f55, f56, f57, f58, f59;
    int f60, f61, f62, f63, f64, f65, f66, f67, f68, f69;
    int f70, f71, f72, f73, f74, f75, f76, f77, f78, f79;
    union {
        int u_a;
        uint32_t u_b;
    };
    int f81, f82, f83, f84, f85, f86, f87, f88, f89;
};
_Static_assert(sizeof(struct BigStruct90) == 90 * 4, "BigStruct90 size");
_Static_assert(offsetof(struct BigStruct90, f89) == 89 * 4, "BigStruct90 f89 off");

/* 9. Deferred struct globals (braced .data + .bss + custom section + designated init) */
struct DefVarStruct {
    int a;
    long b;
    int arr[4];
};
static struct DefVarStruct g_def_data = {
    .b = 0x12345678L,
    .a = 17,
    .arr = { [2] = 99, [0] = 11 },
};
static struct DefVarStruct g_def_bss;
static struct BigStruct90 g_big_data = {
    .f00 = 3, .f45 = 77, .u_a = 123, .f89 = 999,
};
static struct BigStruct90 g_big_bss;

static const int g_csec_a __attribute__((used, section(".my_test_sec"))) = 0x11223344;
static const int g_csec_b __attribute__((used, section(".my_test_sec"))) = 0x55667788;

/* 10. Identical function redeclarations (tests fast redecl shortcut) */
extern int helper_tu1(int x);
extern int helper_tu1(int x);
extern int helper_tu2(int x);
extern int helper_tu2(int x);
extern int helper_tu3(int x);
extern int helper_tu3(int x);
extern int helper_tu4(int x);

/* 11. Deep static inline BFS chain (16 hops) + cycle + address-taken + dead static inline */
static inline int bfs_dead_unused(int x) { return x * 999 + 13; }
static inline int bfs_addr_target(int x) { return x + 77; }
static inline int bfs_cyc_b(int x);
static inline int bfs_cyc_a(int x) { return x <= 0 ? 1 : bfs_cyc_b(x - 1) + 2; }
static inline int bfs_cyc_b(int x) { return x <= 0 ? 3 : bfs_cyc_a(x - 1) + 4; }

static inline int hop15(int x) { return x + 15; }
static inline int hop14(int x) { return hop15(x) + 14; }
static inline int hop13(int x) { return hop14(x) + 13; }
static inline int hop12(int x) { return hop13(x) + 12; }
static inline int hop11(int x) { return hop12(x) + 11; }
static inline int hop10(int x) { return hop11(x) + 10; }
static inline int hop09(int x) { return hop10(x) + 9; }
static inline int hop08(int x) { return hop09(x) + 8; }
static inline int hop07(int x) { return hop08(x) + 7; }
static inline int hop06(int x) { return hop07(x) + 6; }
static inline int hop05(int x) { return hop06(x) + 5; }
static inline int hop04(int x) { return hop05(x) + 4; }
static inline int hop03(int x) { return hop04(x) + 3; }
static inline int hop02(int x) { return hop03(x) + 2; }
static inline int hop01(int x) { return hop02(x) + 1; }
static inline int hop00(int x) { return hop01(x); }

static int (*g_fn_ptr)(int) = bfs_addr_target;

static enum Mode my_get_mode(enum Mode in) { return (enum Mode)(in + 1); }
static int my_combine(enum Mode a, int b) { return (int)a + b; }
static struct OpsWithEnum g_ops = { .get_mode = my_get_mode, .combine = my_combine, .flags = 5 };

/* Regression for UP DEFINE_PER_CPU: uninitialized deferred struct explicitly placed in ".data" section!
   Must allocate in env.data (NOT env.bss_size!) and NEVER alias adjacent .data variables! */
struct DeferredPerCpu {
    uint64_t ptr_a;
    uint64_t ptr_b;
    int      state;
    int      pad;
};
static uint64_t g_data_sentinel_lo = 0x0100010001000100ULL;
static struct DeferredPerCpu __attribute__((section(".data"))) g_pcpu_uninit;
static uint64_t g_data_sentinel_hi = 0x0200020002000200ULL;
/* Also test tentative deferred struct superseded by initialized definition in same TU! */
static struct DeferredPerCpu g_tentative_superseded;
static struct DeferredPerCpu g_tentative_superseded = { .ptr_a = 13ULL, .ptr_b = 29ULL, .state = 7, .pad = 0 };

int main(void) {
    struct NodeA na = { .next_b = NULL, .a_val = 10 };
    struct NodeB nb = { .next_a = &na, .b_val = 20 };
    na.next_b = &nb;

    struct AnonNest an = { .tag = 1, .lo = 0x1234, .hi = 0x5678, .b0 = 9, .b1 = 10 };
    struct BfNorm bf = { .a = 5, .b = 19, .c = -12, .d = 300 };
    struct BfPacked bp = { .tag = 3, .val = 0xAABBCCDDu, .tail = 0x1234 };
    struct Pack2 p2 = { .a = 7, .b = 0x01020304u, .c = 9 };

    AtomicPair8T ap;
    struct AtomPair8 init_p = { 111u, 222u };
    __atomic_store(&ap, &init_p, __ATOMIC_SEQ_CST);
    struct AtomPair8 got_p = { 0u, 0u };
    __atomic_load(&ap, &got_p, __ATOMIC_SEQ_CST);

    long sum = 0;
    sum += na.next_b->b_val + nb.next_a->a_val;
    sum += test_typedef_shadow(5) + test_typedef_shadow2(5);
    sum += (long)an.word + an.b0 + an.b1;
    sum += bf.a + bf.b + bf.c + bf.d;
    sum += (long)bp.tag + (long)(bp.val & 0xFFFFu) + bp.tail;
    sum += p2.a + (long)(p2.b & 0xFFFFu) + p2.c;
    sum += got_p.lo + got_p.hi;
    sum += (long)g_ops.get_mode(MODE_COMB) + g_ops.combine(MODE_REF, g_ops.flags);
    sum += g_def_data.a + g_def_data.b + g_def_data.arr[0] + g_def_data.arr[2] + g_def_bss.a;
    sum += g_big_data.f00 + g_big_data.f45 + g_big_data.u_a + g_big_data.f89 + g_big_bss.f89;
    sum += g_csec_a + g_csec_b;
    if (g_pcpu_uninit.ptr_a != 0ULL || g_pcpu_uninit.ptr_b != 0ULL || g_pcpu_uninit.state != 0) return 91;
    if (g_data_sentinel_lo != 0x0100010001000100ULL || g_data_sentinel_hi != 0x0200020002000200ULL) return 92;
    g_pcpu_uninit.ptr_a = 0x55ULL;
    if (g_data_sentinel_lo != 0x0100010001000100ULL || g_data_sentinel_hi != 0x0200020002000200ULL) return 93;
    sum += (long)g_pcpu_uninit.ptr_a + (long)g_tentative_superseded.ptr_a + (long)g_tentative_superseded.ptr_b + g_tentative_superseded.state;
    sum += hop00(10) + bfs_cyc_a(6) + g_fn_ptr(23);
    sum += helper_tu1(1) + helper_tu2(2) + helper_tu3(3) + helper_tu4(4);
    printf("SUM=%ld\n", sum);
    return 0;
}
'''


def gen_threshold_tu(tu_idx: int, target_tokens: int) -> str:
    """Generate a TU with ~target_tokens tokens mixing structs, enums, typedefs, extern vars, and static inlines."""
    lines = [f"#include <stdint.h>", f"/* TU {tu_idx}, target ~{target_tokens} tokens */"]
    # Each block below emits ~40 tokens
    n_blocks = max(1, target_tokens // 42)
    for i in range(n_blocks):
        lines.append(f"struct T{tu_idx}_S{i};")
        lines.append(f"struct T{tu_idx}_S{i} {{ int a; long b; struct T{tu_idx}_S{i} *nxt; }};")
        lines.append(f"typedef struct T{tu_idx}_S{i} T{tu_idx}_TD{i};")
        lines.append(f"enum T{tu_idx}_E{i} {{ T{tu_idx}_V{i}_0 = {i}, T{tu_idx}_V{i}_1 = (1U << ({i % 15})), T{tu_idx}_V{i}_2 = T{tu_idx}_V{i}_1 + 1 }};")
        lines.append(f"extern int t{tu_idx}_ext_{i};")
        lines.append(f"static inline int t{tu_idx}_inl_{i}(int x) {{ return x + T{tu_idx}_V{i}_2; }}")
    # Wire up a few live calls + a deferred struct global
    last = n_blocks - 1
    lines.append(f"static struct T{tu_idx}_S{last} t{tu_idx}_gdata = {{ .a = {tu_idx + 10}, .b = {last}, .nxt = 0 }};")
    lines.append(f"static struct T{tu_idx}_S{last} t{tu_idx}_gbss;")
    lines.append(
        f"int helper_tu{tu_idx}(int x) {{ return t{tu_idx}_inl_0(x) + t{tu_idx}_inl_{last}(x) + t{tu_idx}_gdata.a + (int)t{tu_idx}_gdata.b + t{tu_idx}_gbss.a; }}"
    )
    return "\n".join(lines) + "\n"


NEG_REDECL_C = r'''
extern int bad_redecl_fn(int a);
extern int bad_redecl_fn(double a);
int main(void) { return 0; }
'''

NEG_DUP_BIG_STRUCT_C = r'''
struct BigDup {
    int f00, f01, f02, f03, f04, f05, f06, f07, f08, f09;
    int f10, f11, f12, f13, f14, f15, f16, f17, f18, f19;
    int f20, f21, f22, f23, f24, f25, f26, f27, f28, f29;
    int f30, f31, f32, f33, f34, f35, f36, f37, f38, f39;
    int f40, f41, f42, f43, f44, f45, f46, f47, f48, f49;
    int f50, f51, f52, f53, f54, f55, f56, f57, f58, f59;
    int f60, f61, f62, f63, f64, f65, f66, f67, f68, f69;
    int f70, f71, f72, f73, f74, f75, f76, f77, f78, f79;
    int f17; /* duplicate member beyond 64-field bloom saturation! */
};
int main(void) { return (int)sizeof(struct BigDup); }
'''


def run_cmd(cmd, env=None, check=True):
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpucc-bin", required=True)
    ap.add_argument("--modes", default="none,bfs,decl,decl,bfs")
    args = ap.parse_args()

    mode_list = ["none", "bfs", "decl", "decl,bfs"]

    with tempfile.TemporaryDirectory(prefix="gpucc_decl_bfs_") as tmp:
        td = Path(tmp)
        main_c = td / "main.c"
        main_c.write_text(TU_MAIN_C)
        # Straddle giant_thresh = 40,000 AND 100,000!
        tu_files = [main_c]
        for idx, ntoks in [(1, 39000), (2, 40000), (3, 41500), (4, 105000)]:
            p = td / f"tu{idx}.c"
            p.write_text(gen_threshold_tu(idx, ntoks))
            tu_files.append(p)

        neg_redecl = td / "neg_redecl.c"
        neg_redecl.write_text(NEG_REDECL_C)
        neg_dup = td / "neg_dup.c"
        neg_dup.write_text(NEG_DUP_BIG_STRUCT_C)

        # 1. Reference GCC compile & execute
        gcc_exe = td / "ref_gcc"
        run_cmd(["gcc", "-std=gnu11", "-O1", "-o", str(gcc_exe)] + [str(f) for f in tu_files])
        gcc_out = run_cmd([str(gcc_exe)]).stdout.strip()
        print(f"[REF gcc] {gcc_out}")

        # 2. Test every GPUCC_EXPERIMENTS mode in standalone multi-TU batch mode
        for mode in mode_list:
            env = os.environ.copy()
            env["GPUCC_EXPERIMENTS"] = mode
            env["GPUCC_NO_TU_CACHE"] = "1"
            env["GPUCC_NO_CACHE"] = "1"
            out_dir = td / f"out_{mode.replace(',', '_')}"
            out_dir.mkdir()
            objs = []
            # Batch compile all 5 TUs together in ONE wave (exercises giant_thresh straddling + multi-TU Decl + BFS!)
            cmd = [args.gpucc_bin, "-std=gnu11", "-O1", "--batch-size", "64", "--outdir", str(out_dir), "-c"] + [str(f) for f in tu_files]
            p = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if p.returncode != 0:
                raise RuntimeError(f"gpucc batch failed for mode={mode}:\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
            for f in tu_files:
                objs.append(str(out_dir / (f.stem + ".o")))
            exe = out_dir / "test_bin"
            run_cmd(["gcc", "-o", str(exe)] + objs)
            got_out = run_cmd([str(exe)]).stdout.strip()
            if got_out != gcc_out:
                raise RuntimeError(f"MISMATCH for mode={mode}: got {got_out!r}, expected {gcc_out!r}")
            print(f"[PASS multi-TU] mode={mode:8s} -> {got_out}")

            # 3. Negative diagnostic checks MUST still fail with diagnostics!
            p1 = subprocess.run([args.gpucc_bin, "-std=gnu11", "-c", str(neg_redecl), "-o", str(out_dir / "nr.o")],
                                env=env, capture_output=True, text=True)
            if p1.returncode == 0 or "conflicting types" not in (p1.stderr + p1.stdout):
                raise RuntimeError(f"Negative redecl test FAILED to reject in mode={mode}: rc={p1.returncode} err={p1.stderr}")

            p2 = subprocess.run([args.gpucc_bin, "-std=gnu11", "-c", str(neg_dup), "-o", str(out_dir / "nd.o")],
                                env=env, capture_output=True, text=True)
            if p2.returncode == 0 or "duplicate member" not in (p2.stderr + p2.stdout):
                raise RuntimeError(f"Negative dup-member (>80 fields) test FAILED to reject in mode={mode}: rc={p2.returncode} err={p2.stderr}")
            print(f"[PASS neg-diag] mode={mode:8s} (redecl + >80-field dup member rejected cleanly)")

    print("ALL DECL + BFS TORTURE TESTS PASSED!")


if __name__ == "__main__":
    main()
