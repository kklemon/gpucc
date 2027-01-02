/* Regression test for parse_lean.cu constant-local dead-branch/short-circuit bug
 * (Linux fs/udf/lowlevel.c: disk_to_cdi() -> NULL causing undefined calls to
 * cdrom_multisession / cdrom_get_last_written when parse_lean fails to bail).
 * Includes >= 256 functions so parse_lean triggers automatically at default flags.
 *
 * Tested in two modes:
 *   1. Default (userspace C99, run_regressions.py): differential vs gcc -O2,
 *      verifying dead undefined call elimination & mutated/addr-taken soundness.
 *   2. Kernel model (-mcmodel=kernel -DTEST_KERNEL_MODEL -c): also tests
 *      `((void *)0)` cast initializers and transitive const-local propagation.
 */
#include <stdio.h>
#include <stddef.h>

extern int dead_undefined_call_1(void *p, unsigned long *out);
extern int dead_undefined_call_2(void *p);
extern int dead_undefined_call_3(int x);
extern int dead_undefined_call_4(void);

struct fake_cdi {
    int id;
};

#ifdef TEST_KERNEL_MODEL
#define MY_NULL ((void *)0)
#else
#define MY_NULL 0
#endif

#define MK_DUMMY(n) int dummy_pad_##n(int x) { return x + (n); }
#define MK_DUMMY10(b) \
    MK_DUMMY(b##0) MK_DUMMY(b##1) MK_DUMMY(b##2) MK_DUMMY(b##3) MK_DUMMY(b##4) \
    MK_DUMMY(b##5) MK_DUMMY(b##6) MK_DUMMY(b##7) MK_DUMMY(b##8) MK_DUMMY(b##9)

MK_DUMMY10(1)  MK_DUMMY10(2)  MK_DUMMY10(3)  MK_DUMMY10(4)  MK_DUMMY10(5)
MK_DUMMY10(6)  MK_DUMMY10(7)  MK_DUMMY10(8)  MK_DUMMY10(9)  MK_DUMMY10(10)
MK_DUMMY10(11) MK_DUMMY10(12) MK_DUMMY10(13) MK_DUMMY10(14) MK_DUMMY10(15)
MK_DUMMY10(16) MK_DUMMY10(17) MK_DUMMY10(18) MK_DUMMY10(19) MK_DUMMY10(20)
MK_DUMMY10(21) MK_DUMMY10(22) MK_DUMMY10(23) MK_DUMMY10(24) MK_DUMMY10(25)
MK_DUMMY10(26)

/* Pattern 1: UDF udf_get_last_session — NULL local, if (!cdi) return; dead tail */
int test_udf_last_session(int x) {
    struct fake_cdi *cdi = MY_NULL;
    if (!cdi) {
        return x + 1;
    }
    if (dead_undefined_call_2(cdi) == 0)
        return 99;
    return 0;
}

/* Pattern 2: UDF udf_get_last_block — NULL local short-circuit || */
unsigned long test_udf_last_block(unsigned long fallback) {
    struct fake_cdi *cdi = MY_NULL;
    unsigned long lblock = 0;
    if (!cdi || dead_undefined_call_1(cdi, &lblock) || lblock == 0) {
        lblock = fallback;
    }
    if (lblock)
        return lblock - 1;
    return 0;
}

/* Pattern 3: constant-zero local short-circuit && and ternary ?: */
int test_const_and_ternary(int v) {
    int enabled = 0;
    int r = v;
    if (enabled && dead_undefined_call_3(v)) {
        r += 100;
    }
    r += enabled ? dead_undefined_call_4() : 7;
    return r;
}

/* Pattern 4: dead statement after unconditional return */
int test_dead_after_return(int x) {
    return x * 2;
    return dead_undefined_call_3(x);
}

#ifdef TEST_KERNEL_MODEL
/* Pattern 5: transitive constant local copy (kernel model full const eval) */
int test_transitive_const(void) {
    struct fake_cdi *a = ((void *)0);
    struct fake_cdi *b = a;
    if (!b)
        return 11;
    return dead_undefined_call_2(b);
}
#endif

/* Soundness guards: mutated / address-taken / loop-modified locals MUST NOT be folded */
static void mutate_int(int *p) {
    *p = 42;
}

int test_sound_reassigned(int cond) {
    int x = 0;
    if (cond)
        x = 1;
    if (x)
        return 101;
    return 202;
}

int test_sound_else_branch(int cond) {
    int x = 0;
    if (cond) {
        x = cond + 5;
    } else {
        if (x)
            return -1;
    }
    return x;
}

int test_sound_term_then(int cond) {
    int x = 0;
    if (cond) {
        x = cond + 3;
        return x;
    }
    if (x)
        return -1;
    return 19;
}

int test_sound_addr_taken(void) {
    int x = 0;
    mutate_int(&x);
    if (!x)
        return -1;
    return x;
}

int test_sound_loop_mutated(int n) {
    int x = 0;
    int sum = 0;
    for (int i = 0; i < n; i++) {
        if (x)
            sum += 10;
        x = 1;
    }
    return sum;
}

int test_sound_inc_and_compound(void) {
    int a = 0;
    a++;
    int b = 0;
    b += 5;
    if (!a || b != 5)
        return -1;
    return a + b;
}

int main(void) {
    int r1 = test_udf_last_session(4);
    unsigned long r2 = test_udf_last_block(10);
    int r3 = test_const_and_ternary(3);
    int r4 = test_dead_after_return(6);
    int s1a = test_sound_reassigned(1);
    int s1b = test_sound_reassigned(0);
    int s2a = test_sound_else_branch(1);
    int s2b = test_sound_else_branch(0);
    int s3a = test_sound_term_then(2);
    int s3b = test_sound_term_then(0);
    int s4 = test_sound_addr_taken();
    int s5 = test_sound_loop_mutated(4);
    int s6 = test_sound_inc_and_compound();
    int d = dummy_pad_10(1) + dummy_pad_269(2);
    printf("%d %lu %d %d %d %d %d %d %d %d %d %d %d %d\n",
           r1, r2, r3, r4, s1a, s1b, s2a, s2b, s3a, s3b, s4, s5, s6, d);
    return 0;
}
