// SPDX-License-Identifier: GPL-2.0-only
/* Exercise the external definitions by calling them from a Clang-built TU. */
#include <linux/init.h>
#include <linux/errno.h>
#include <linux/kernel.h>
#include <linux/bitops.h>
#include <linux/bsearch.h>
#include <linux/math.h>
#include <linux/gcd.h>
#include <linux/lcm.h>

static int __init compare(const void *a, const void *b)
{
    return *(const int *)a - *(const int *)b;
}

static unsigned int __init count_ones(u64 x)
{
    unsigned int n = 0;
    while (x) {
        n += x & 1;
        x >>= 1;
    }
    return n;
}

#define VERIFY(expr) do { if (!(expr)) { \
    pr_err("GPUCC_ARM64_FAIL i=%u line=%d\n", i, __LINE__); \
    return -EINVAL; \
} } while (0)

static int __init gpucc_boot_test(void)
{
    unsigned int i;
    u64 s = 0x5781d1e4ca02935dULL;
    int array[33];
    for (i = 0; i < ARRAY_SIZE(array); ++i)
        array[i] = 2 * i;
    for (i = 0; i < 4096; ++i) {
        unsigned long a, b, p, q, r, root, product;
        unsigned int j, exp = i & 31;
        u64 x, power = 1;
        int key = (int)(i % 69) - 2;
        void *hit;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        x = i == 0 ? 0 : i == 1 ? 1 : i == 2 ? ~0ULL : i == 3 ? 1ULL << 63 : s;
        a = i % 17 ? (u32)x : 0;
        b = i % 31 ? x >> 32 : 0;
        p = a;
        q = b;
        while (q) {
            r = p % q;
            p = q;
            q = r;
        }
        product = p ? (a * b) / p : 0;
        VERIFY(gcd(a, b) == p);
        VERIFY(lcm(a, b) == product);
        VERIFY(lcm_not_zero(a, b) == (product ? product : (b ? b : a)));
        for (j = 0; j < exp; ++j)
            power *= x;
        VERIFY(int_pow(x, exp) == power);
        root = int_sqrt(x);
        VERIFY(root <= 0xffffffffUL && root * root <= x &&
               (root == 0xffffffffUL || (root + 1) * (root + 1) > x));
        VERIFY(__sw_hweight8((u32)x) == count_ones((u8)x));
        VERIFY(__sw_hweight16((u32)x) == count_ones((u16)x));
        VERIFY(__sw_hweight32((u32)x) == count_ones((u32)x));
        VERIFY(__sw_hweight64(x) == count_ones(x));
        hit = bsearch(&key, array, ARRAY_SIZE(array), sizeof(array[0]), compare);
        VERIFY(hit == ((key >= 0 && key <= 64 && !(key & 1)) ? &array[key / 2] : NULL));
    }
    pr_info("GPUCC_ARM64_PASS 4096 inputs, 40960 checks\n");
    return 0;
}
late_initcall(gpucc_boot_test);
