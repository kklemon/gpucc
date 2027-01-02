// __builtin_* library calls resolve to the libc function with its real type, and <cpuid.h>.
#include <cpuid.h>

// Redeclaring one, as GCC's own tests do, must keep the mapping.
extern void __builtin_abort(void);

static int failures;
#define CHECK(c) do { if (!(c)) { __builtin_printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)

int main(void) {
    char buf[32];
    unsigned a = 0, b = 0, c = 0, d = 0, a2 = 0, b2 = 0, c2 = 0, d2 = 0;

    // Large enough to be mmapped above 4 GiB: an implicit int return would truncate it.
    char *p = __builtin_malloc(1ul << 28);
    if (!p) __builtin_abort();
    p[0] = 'x'; p[(1ul << 28) - 1] = 'y';
    CHECK(p[0] == 'x' && p[(1ul << 28) - 1] == 'y');
    __builtin_free(p);

    __builtin_strcpy(buf, "abc");
    __builtin_strcat(buf, "def");
    CHECK(__builtin_strcmp(buf, "abcdef") == 0);
    CHECK(__builtin_strchr(buf, 'd') == buf + 3);
    CHECK(__builtin_snprintf(buf, sizeof buf, "%d-%s-%.1f", 42, "z", 1.5) == 8);
    CHECK(__builtin_strcmp(buf, "42-z-1.5") == 0);

    CHECK(__builtin_fma(2.0, 3.0, 4.0) == 10.0);
    CHECK(__builtin_fmaxf(1.5f, 2.5f) == 2.5f);
    CHECK(__builtin_fabs(-2.5) == 2.5);
    CHECK(__builtin_labs(-5000000000L) == 5000000000L);
    CHECK(__builtin_isnan(0.0 / 0.0) && !__builtin_isnan(1.0));
    CHECK(__builtin_signbit(-0.0) && !__builtin_signbit(0.0));

    CHECK(__get_cpuid_max(0, 0) >= 1);
    CHECK(__get_cpuid(1, &a, &b, &c, &d) == 1);
    CHECK((d & bit_SSE2) != 0);
    CHECK(__get_cpuid_count(1, 0, &a2, &b2, &c2, &d2) == 1);
    CHECK(a == a2 && d == d2);
    CHECK(__get_cpuid_count(0x7fffffff, 0, &a, &b, &c, &d) == 0);

    __builtin_printf("BUILTINS TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    return failures != 0;
}
