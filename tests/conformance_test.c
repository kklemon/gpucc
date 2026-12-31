// Language rules that a C test suite found missing. One block per rule.
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)

struct mixed { int i; double d; };
static int sum_structs(int n, ...) {
    va_list ap;
    int sum = 0;
    va_start(ap, n);
    for (int i = 0; i < n; i++) { struct mixed m = va_arg(ap, struct mixed); sum += m.i + (int)m.d; }
    va_end(ap);
    return sum;
}

struct in { int a, b; };
struct out { int a, b; union { int c, d; }; struct in s; };
struct text { char c[4]; int n; };
struct bits { unsigned u : 7; signed i : 7; unsigned f : 32; };

#define HAVE_B
#ifdef HAVE_A
enum { branch = 1 };
#elifdef HAVE_B
enum { branch = 2 };
#endif

int main(void) {
    // va_arg of a struct in registers, then on the stack
    struct mixed m = { 1, 2.5 };
    CHECK(sum_structs(10, m, m, m, m, m, m, m, m, m, m) == 30);

    // Braces left out of a nested initializer
    struct out o = { 1, 2, 3, 4, 5 };
    CHECK(o.d == 3 && o.s.a == 4 && o.s.b == 5);
    struct text t[2] = { "ab", 7, "cd", 8 };
    CHECK(t[0].c[1] == 'b' && t[0].n == 7 && t[1].c[0] == 'c' && t[1].n == 8);
    int grid[2][2] = { 1, 2, 3 };
    CHECK(grid[0][1] == 2 && grid[1][0] == 3 && grid[1][1] == 0);

    // Narrow bit-fields are int operands
    struct bits b = { 0, 0, 0 };
    CHECK(b.u - 2 < 0 && b.f - 2 > 0);

    // Prefixed literals, universal character names, delimited escapes
    wchar_t wide[] = L"h\u20acx";
    unsigned short u16[] = u"\U0001F600";
    CHECK(sizeof wide / sizeof *wide == 4 && wide[1] == 0x20ac);
    CHECK(sizeof u16 == 6 && u16[0] == 0xd83d && u16[1] == 0xde00);
    CHECK(sizeof "\u20ac" == 4 && (u8"\u00e9"[0] & 255) == 0xc3 && U'\U0001F600' == 0x1f600);
    CHECK("\x{41}"[0] == 'A' && "\o{101}"[0] == 'A' && 0o52 == 42);

    CHECK(branch == 2);
    char *mem = alloca(100);
    mem[99] = 1;
    CHECK(mem[99] == 1);
    long counter = 5;
    CHECK(__atomic_fetch_add(&counter, 3, 5) == 5 && __sync_add_and_fetch(&counter, 1) == 9);

    printf("CONFORMANCE TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    if (failures) return 1;
    // no return: main returns 0
}
