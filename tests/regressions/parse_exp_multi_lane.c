/*
 * Regression test for `GPUCC_EXPERIMENTS=parse` (multi-lane ParseIR):
 *  - >= 260 functions so `parse_lean` (`total_funcs >= 256`) activates.
 *  - Exact Linux 6.12 `__unqual_scalar_typeof(x)` macro on const/volatile
 *    scalars, pointers, enums, structs, and _Bool.
 *  - Statement expressions `({ ... })`, `container_of` void* arithmetic,
 *    `__auto_type`, `_Static_assert`, `__builtin_types_compatible_p`,
 *    `__builtin_constant_p`, `__builtin_choose_expr`, `sizeof(expr)` vs
 *    `sizeof(array)` / `sizeof("str")`, empty `asm volatile("" ::: "memory")`.
 *  - `_Generic` with `const`-qualified pointer discrimination (soundness).
 *  - `lhs || 1` / `lhs && 0` dead-tail-call suppression (mm/swap.c soundness).
 *  - 24-term `||` / `&&` constant chains (`REQUIRED_MASK_BIT_SET` pattern).
 *  - Large `switch` (>2600 tokens) with `__attribute__((__fallthrough__));`
 *    to exercise `PAR_SWITCH` parallel chunks without `par_chunk_abort`.
 */

#include <stdio.h>
#include <stddef.h>
#include <stdint.h>

extern void dead_parse_exp_undef_a(int);
extern void dead_parse_exp_undef_b(void);

#define __scalar_type_to_expr_cases(type) \
    unsigned type: (unsigned type)0,      \
    signed type:   (signed type)0

#define __unqual_scalar_typeof(x) __typeof__( \
    _Generic((x),                             \
        char: (char)0,                        \
        __scalar_type_to_expr_cases(char),    \
        __scalar_type_to_expr_cases(short),   \
        __scalar_type_to_expr_cases(int),     \
        __scalar_type_to_expr_cases(long),    \
        __scalar_type_to_expr_cases(long long), \
        default: (x)))

#define READ_ONCE_SIM(x) ({ \
    __unqual_scalar_typeof(x) __val = *(const volatile __typeof__(x) *)&(x); \
    __val; \
})

#define CONTAINER_OF_SIM(ptr, type, member) ({ \
    void *__mptr = (void *)(ptr); \
    _Static_assert(__builtin_types_compatible_p(__typeof__(*(ptr)), __typeof__(((type *)0)->member)) || \
                   __builtin_types_compatible_p(__typeof__(*(ptr)), void), \
                   "container_of mismatch"); \
    ((type *)((char *)__mptr - offsetof(type, member))); \
})

#define CONTAINER_OF_VOIDP(ptr, type, member) ({ \
    void *__mptr = (void *)(ptr); \
    ((type *)(__mptr - offsetof(type, member))); \
})

#define FALLTHROUGH __attribute__((__fallthrough__))

struct box {
    int tag;
    long pad;
    int val;
};

enum color_e {
    COL_RED = 3,
    COL_GRN = 7
};

/* 256 small dummy functions to ensure total_funcs >= 256 */
#define MK1(n)  __attribute__((noinline)) static int d_fn_##n(int x) { return x + ((0x##n) & 7); }
#define MK4(b)  MK1(b##0) MK1(b##1) MK1(b##2) MK1(b##3)
#define MK16(b) MK4(b##0) MK4(b##1) MK4(b##2) MK4(b##3)
#define MK64(b) MK16(b##0) MK16(b##1) MK16(b##2) MK16(b##3)
MK64(1) MK64(2) MK64(3) MK64(4)

#define RF1(n)  d_fn_##n,
#define RF4(b)  RF1(b##0) RF1(b##1) RF1(b##2) RF1(b##3)
#define RF16(b) RF4(b##0) RF4(b##1) RF4(b##2) RF4(b##3)
#define RF64(b) RF16(b##0) RF16(b##1) RF16(b##2) RF16(b##3)
static int (*const d_fn_tbl[256])(int) = { RF64(1) RF64(2) RF64(3) RF64(4) };

static inline int always_zero_helper(int x) {
    (void)x;
    return 0;
}

__attribute__((noinline))
static int test_unqual_scalar_typeof(int x) {
    const int ci = x + 10;
    volatile unsigned long vul = (unsigned long)(x + 20);
    const enum color_e ce = COL_GRN;
    __unqual_scalar_typeof(ci) copy_ci = ci;
    copy_ci += 5; /* must be mutable (const stripped!) */
    __unqual_scalar_typeof(vul) copy_vul = vul;
    copy_vul += 3;
    __unqual_scalar_typeof(ce) copy_ce = ce;
    copy_ce += 1;
    struct box bx = { 11, 22, x };
    __unqual_scalar_typeof(bx) copy_bx = bx;
    _Bool b = (x > 0);
    __unqual_scalar_typeof(b) copy_b = b;
    int ro = READ_ONCE_SIM(ci);
    return copy_ci + (int)copy_vul + (int)copy_ce + copy_bx.val + (int)copy_b + ro;
}

__attribute__((noinline))
static int test_container_and_stmt_expr(int x) {
    struct box b = { 100, 200, x + 7 };
    int *vp = &b.val;
    struct box *p1 = CONTAINER_OF_SIM(vp, struct box, val);
    struct box *p2 = CONTAINER_OF_VOIDP(vp, struct box, val);
    __auto_type sum = ({
        int t = p1->tag + p2->val;
        __asm__ volatile("" ::: "memory");
        t + 1;
    });
    return sum;
}

__attribute__((noinline))
static int test_generic_const_soundness(int x) {
    int a = x;
    const int ca = x + 1;
    int *p = &a;
    const int *cp = &ca;
    int r1 = _Generic(p,  int *: 10, const int *: 20, default: 30);
    int r2 = _Generic(cp, int *: 10, const int *: 20, default: 30);
    return r1 + r2; /* must be 30 */
}

__attribute__((noinline))
static int test_lhs_or_1_dead_tail(int x) {
    /* Must NOT emit call to dead_parse_exp_undef_a (lhs || 1 is always true!) */
    int z = 0;
    if ((x > 5) || !z)
        return x + 11;
    dead_parse_exp_undef_a(x);
    return -1;
}

__attribute__((noinline))
static int test_lhs_and_0_dead_branch(int x) {
    int acc = x;
    int z = 0;
    if ((acc += 2) && z) {
        dead_parse_exp_undef_b();
        return -2;
    }
    return acc; /* side effect (acc += 2) MUST still execute! */
}

__attribute__((noinline))
static int test_sizeof_and_builtins(int x) {
    int arr[6] = {0, 1, 2, 3, 4, 5};
    int s1 = (int)sizeof(arr);         /* 24 */
    int s2 = (int)sizeof("abcdef");    /* 7 */
    int s3 = (int)sizeof(x + 1LL);     /* 8 */
    int s4 = (int)_Alignof(long long); /* 8 */
    int c1 = __builtin_constant_p(42) ? 1 : 0;
    int c2 = __builtin_constant_p(x)  ? 100 : 2;
    int ch = __builtin_choose_expr(1, 5, x);
    __builtin_prefetch(arr, 0, 1);
    return s1 + s2 + s3 + s4 + c1 + c2 + ch; /* 24+7+8+8+1+2+5 = 55 */
}

#define CHECK_W(w, bit) ((((bit) >> 5) == (w)) && ((1UL << ((bit) & 31)) & ((w) == 7 ? 0x10UL : 0UL)))
#define MASK_24(bit) ( \
    CHECK_W(0, bit)  || CHECK_W(1, bit)  || CHECK_W(2, bit)  || CHECK_W(3, bit)  || \
    CHECK_W(4, bit)  || CHECK_W(5, bit)  || CHECK_W(6, bit)  || CHECK_W(7, bit)  || \
    CHECK_W(8, bit)  || CHECK_W(9, bit)  || CHECK_W(10, bit) || CHECK_W(11, bit) || \
    CHECK_W(12, bit) || CHECK_W(13, bit) || CHECK_W(14, bit) || CHECK_W(15, bit) || \
    CHECK_W(16, bit) || CHECK_W(17, bit) || CHECK_W(18, bit) || CHECK_W(19, bit) || \
    CHECK_W(20, bit) || CHECK_W(21, bit) || CHECK_W(22, bit) || CHECK_W(23, bit))

__attribute__((noinline))
static int test_mask_24_const_chain(int x) {
    /* bit = 7*32 + 4 = 228 -> MASK_24(228) is compile-time 1! */
    /* bit = 7*32 + 3 = 227 -> MASK_24(227) is compile-time 0! */
    int r = 0;
    if (MASK_24(228)) {
        r += x + 10;
    } else {
        dead_parse_exp_undef_b();
    }
    if (MASK_24(227)) {
        dead_parse_exp_undef_a(x);
    } else {
        r += 7;
    }
    return r;
}

/* Large switch (>2600 tokens) with FALLTHROUGH to exercise PAR_SWITCH chunks */
#define SW_CASE_FT(k) \
    case (k): \
        acc += (x * ((k) + 1) + ((k) ^ 3)); \
        acc ^= (acc >> 3) + (k); \
        FALLTHROUGH; \
    case ((k) + 1): \
        acc += (x + (k) + 2) * 3 - ((k) & 7); \
        acc += ((x & 15) + ((k) & 31)) * 2; \
        break;

#define SW_BLOCK16(b) \
    SW_CASE_FT((b) + 0)  SW_CASE_FT((b) + 2)  SW_CASE_FT((b) + 4)  SW_CASE_FT((b) + 6) \
    SW_CASE_FT((b) + 8)  SW_CASE_FT((b) + 10) SW_CASE_FT((b) + 12) SW_CASE_FT((b) + 14)

__attribute__((noinline))
static int test_large_switch_fallthrough(int sel, int x) {
    int acc = 17;
    switch (sel) {
        SW_BLOCK16(0)
        SW_BLOCK16(16)
        SW_BLOCK16(32)
        SW_BLOCK16(48)
        SW_BLOCK16(64)
        SW_BLOCK16(80)
        SW_BLOCK16(96)
        SW_BLOCK16(112)
        default:
            acc += x * 9 + 5;
            break;
    }
    return acc;
}

static int g_cleanup_hits = 0;
static void cleanup_inc(int **p) {
    if (p && *p) g_cleanup_hits += **p;
}

__attribute__((noinline))
static int test_cleanup_guard_soundness(int x) {
    int v = x + 3;
    int *gp __attribute__((__cleanup__(cleanup_inc))) = &v;
    return *gp + 1;
}

int main(void) {
    volatile int vx = 7;
    int r1 = test_unqual_scalar_typeof(4);
    int r2 = test_container_and_stmt_expr(5);
    int r3 = test_generic_const_soundness(6);
    int r4 = test_lhs_or_1_dead_tail(3);
    int r5 = test_lhs_and_0_dead_branch(10);
    int r6 = test_sizeof_and_builtins(vx);
    int r7 = test_mask_24_const_chain(8);
    int r8 = test_large_switch_fallthrough(0, 3) +
             test_large_switch_fallthrough(1, 3) +
             test_large_switch_fallthrough(42, 5) +
             test_large_switch_fallthrough(113, 2) +
             test_large_switch_fallthrough(999, 4);
    int r9 = test_cleanup_guard_soundness(5) + g_cleanup_hits; /* (5+3+1) + (5+3) = 17 */
    int dsum = d_fn_tbl[0](1) + d_fn_tbl[70](2) + d_fn_tbl[139](3) + d_fn_tbl[255](4);
    printf("%d %d %d %d %d %d %d %d %d %d\n", r1, r2, r3, r4, r5, r6, r7, r8, r9, dsum);
    return 0;
}
