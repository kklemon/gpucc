// Language rules that a C test suite found missing. One block per rule.
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>

extern void *alloca(size_t);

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

int shadowed = 3;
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

// Floating-point constant expressions
static const double fp_sum = 1024.0 - 1.0 / 32768.0;
static const int fp_to_int = (int)(0.7f * 256.0f);
static char fp_bound[(int)(4.0 * 2.0)];

// Labels as values: a table, label differences, and `goto *`
static int interpret(const char *code) {
    static const void *const ops[] = { &&op_end, &&op_inc, &&op_double };
    static const int diffs[] = { &&op_inc - &&op_end, &&op_double - &&op_end };
    int v = 0;
    goto *ops[*code++ - '0'];
op_inc:
    v++;
    goto *ops[*code++ - '0'];
op_double:
    v *= 2;
    code++;
    goto *(code[-1] == '0' ? &&op_end : &&op_end + diffs[code[-1] - '1']);
op_end:
    return v;
}

struct big { int i[16384]; };
static struct big big_arg;
static int pick(struct big b, int k) { return b.i[k]; }

static char pad1 = 1;
static unsigned aligned_data[8] = { 1 };
static char pad2;
static unsigned aligned_bss[8];

// Attributes work also after a glibc header
struct __attribute__((packed)) packed { char c; int i; };
struct aligned { char c; } __attribute__((aligned(32)));
static int startup;
static void __attribute__((constructor)) init_last(void) { startup = startup * 10 + 3; }
__attribute__((constructor(102))) static void init_second(void) { startup = startup * 10 + 2; }
static __attribute__((constructor(101))) void init_first(void) { startup = 1; }
static const int listed[2] __attribute__((section("test_list"), used)) = { 4, 5 };
extern const int __start_test_list[], __stop_test_list[];

// Zero-width and unnamed bit-fields do not align the struct
struct zero_width { char c; int : 0; char d; };

// The right operand is evaluated first
static unsigned both = 2;
static unsigned set_high(void) { both |= 128; return 1; }

static int calls;
static int *counted(void) { calls++; return &calls; }

static int range(long v) {
    switch (v) {
    case -5: return 1;
    case 0 ... 1000: return 2;
    case 5000 ... 9999999: return 3;
    default: return 0;
    }
}

static int unsigned_range(unsigned long long v) {
    switch (v) { case 1000000000000000000ULL ... 9999999999999999999ULL: return 1; case 9 ... 3: return 2; }
    return 0;
}

static struct text texts[3] = { { "a", 1 }, { "b", 2 }, { "c", 3 } };
static int *second_n = &((texts + 1)->n), *first_n = &texts->n;
static const char *tail = &"xyz"[1];

// Tags and enumerators have block scope
struct scoped { int x; };
enum { LEVEL = 1 };
typedef short shadowed_type;
static int inner_tags(void) {
    struct scoped { char c[3]; };
    enum { LEVEL = 7, NEXT = LEVEL + 1 };
    int r = sizeof(struct scoped) * 100 + LEVEL + NEXT;
    {
        struct scoped;
        struct scoped *p;
        typedef char shadowed_type;
        struct scoped { shadowed_type c; struct { enum { LEVEL = 9 } e; } in; } s = { 1, { LEVEL } };
        p = &s;
        r += 1000 * p->in.e + 10000 * (int)sizeof p->c;
    }
    switch (r / 100) { case LEVEL + 186: r++; }
    return r + 100000 * (int)sizeof(struct scoped);
}
static int outer_tags(void) {
    union scoped_only { long l; };
    struct scoped s = { 2 };
    return s.x + LEVEL + (int)sizeof(union scoped_only) + (int)sizeof(shadowed_type);
}

// Packed bit-fields can cross their storage units
struct __attribute__((packed)) crossing { unsigned a : 5; unsigned b : 30; signed c : 31; _Bool t : 1; unsigned long long d : 62; };
static struct crossing cross_init = { 31, 0x2aaaaaaa, -5, 1, 0x3edcba9876543210ULL };
#pragma pack(1)
struct pack_one { unsigned char p : 3; unsigned long long q : 63; signed char r : 5; };
#pragma pack()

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
    char high = '\377';
    CHECK(high == '\377' && '\377' == -1);
    CHECK(sizeof(struct packed) == 5 && sizeof(struct aligned) == 32 && startup == 123);
    CHECK(__stop_test_list - __start_test_list == 2 && __start_test_list[1] == 5 && listed[0] == 4);
    CHECK(sizeof(struct zero_width) == 5);
    both |= set_high();
    CHECK(both == 131);
    double half = 1; int whole = 7; half /= 2; whole *= 1.5; whole -= half;
    CHECK(half == 0.5 && whole == 9);
    __asm__("" : "+r"(*counted()));
    CHECK(calls == 1);
    CHECK(range(-5) == 1 && range(-1) == 0 && range(0) == 2 && range(1000) == 2 && range(1001) == 0);
    CHECK(range(5000) == 3 && range(9999999) == 3 && range(10000000) == 0);
    CHECK(unsigned_range(1000000000000000000ULL) == 1 && unsigned_range(9999999999999999999ULL) == 1);
    CHECK(unsigned_range(0) == 0 && unsigned_range(5) == 0 && unsigned_range(-1) == 0);
    CHECK(*first_n == 1 && *second_n == 2 && *tail == 'y');
    float big = 1.01f * __FLT_MAX__;
    CHECK(__builtin_isinff(big) && __builtin_isnormal(1.0) && !__builtin_isnormal(0.0) && __INT64_MAX__ == __LONG_MAX__);
    CHECK(inner_tags() == 319316 && outer_tags() == 13 && sizeof(struct scoped) == 4);
    struct crossing cr;
    __builtin_memset(&cr, 0xff, sizeof cr);
    cr.a = 31; cr.b = 0x2aaaaaaa; cr.c = -5; cr.t = 2; cr.d = 0x3edcba9876543210ULL;
    CHECK(sizeof cr == 17 && cr.a == 31 && cr.b == 0x2aaaaaaa && cr.c == -5 && cr.t && cr.d == 0x3edcba9876543210ULL);
    CHECK(cross_init.b == cr.b && cross_init.c == cr.c && cross_init.t && cross_init.d == cr.d);
    cr.d++; cr.c -= 3; cr.b = cr.c;
    CHECK(cr.d == 0x3edcba9876543211ULL && cr.c == -8 && cr.b == 0x3ffffff8 && cr.a == 31 && cr.t);
    struct pack_one po = { 5, 0x7edcba9876543210ULL, -9 };
    CHECK(sizeof po == 9 && po.p == 5 && po.q == 0x7edcba9876543210ULL && po.r == -9);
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

    CHECK(fp_sum < 1024.0 && fp_sum > 1023.9 && fp_to_int == 179 && sizeof fp_bound == 8);
    CHECK(interpret("11210") == 5);
    int seven = 7, zero = 0;
    CHECK((seven || zero) == 1 && (zero || seven) == 1 && (seven && seven) == 1);
    big_arg.i[1] = 7;
    CHECK(pick(big_arg, 0) + pick(big_arg, 1) == 7);
    CHECK((unsigned long)aligned_data % 16 == 0 && (unsigned long)aligned_bss % 16 == 0 && pad1 + pad2 == 1);
    char *mem = alloca(100);
    mem[99] = 1;
    CHECK(mem[99] == 1);
    long counter = 5;
    CHECK(__atomic_fetch_add(&counter, 3, 5) == 5 && __sync_add_and_fetch(&counter, 1) == 9);

    printf("CONFORMANCE TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    if (failures) return 1;
    // no return: main returns 0
}
