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

#if __has_include(<stdio.h>) && !__has_include("no-such-header.h") && L'\400' == 256
enum { has_include = 1 };
#else
enum { has_include = 0 };
#endif

#define STACKED 1
#pragma push_macro("STACKED")
#undef STACKED
#define STACKED 2
enum { inner_macro = STACKED };
#pragma pop_macro("STACKED")
enum { outer_macro = STACKED };

// The same initializers at file scope, with an unnamed bit-field and an old-style designator
struct out global_out = { 1, 2, 3, 4, 5 };
struct { int a : 4; int : 4; int b : 4; } global_bits = { 2, 3 };
struct { int a[2]; int c[2]; } global_old = { c: { 1, 2 } };
struct in global_list[] = { 1, 2, 3, 4, 5 };

// Case labels inside of other statements
static int duff(int count) {
    int n = (count + 3) / 4, steps = 0;
    switch (count % 4) {
    case 0: do { steps++;
    case 3:      steps++;
    case 2:      steps++;
    case 1:      steps++;
            } while (--n > 0);
    }
    return steps;
}
static int case_in_dead_branch(int x) {
    int r = 0;
    switch (x) { case 0: if (0) { r = 5; case 1: r = 1; } }
    return r;
}

static int shadowed = 3;
static int extern_in_block(void) { int shadowed = 4; { extern int shadowed; return shadowed; } }

static void vla_scopes(void) {
    int n = 0;
again:;
    int x[n % 1000 + 1];
    x[n % 1000] = n;
    n++;
    if (n < 1000000) goto again;
    for (int i = 0; i < 100000; i++) { int y[1000]; int z[i % 7 + 1000]; z[3] = y[0] = i; if (i % 3) continue; }
}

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
    CHECK(has_include && inner_macro == 2 && outer_macro == 1);
    CHECK(global_out.c == 3 && global_out.s.a == 4 && global_out.s.b == 5);
    CHECK(global_bits.a == 2 && global_bits.b == 3 && global_old.c[1] == 2);
    CHECK(sizeof global_list / sizeof *global_list == 3 && global_list[1].b == 4 && global_list[2].a == 5);
    int fixed = 11, steps = 0, rounds = 3;
    switch (fixed % 4) { case 0: do { steps++; case 3: steps++; case 2: steps++; case 1: steps++; } while (--rounds > 0); }
    CHECK(steps == 11 && duff(11) == 11 && case_in_dead_branch(1) == 1 && case_in_dead_branch(0) == 0);
    CHECK(extern_in_block() == 3);
    vla_scopes();
    char *mem = alloca(100);
    mem[99] = 1;
    CHECK(mem[99] == 1);
    long counter = 5;
    CHECK(__atomic_fetch_add(&counter, 3, 5) == 5 && __sync_add_and_fetch(&counter, 1) == 9);

    printf("CONFORMANCE TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    if (failures) return 1;
    // no return: main returns 0
}
