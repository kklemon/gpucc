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

static int static_inits(void) {
    enum { LEVEL = 3, ONLY = 4, BITS = 16 };
    struct scoped { char c[5]; };
    static int list[] = { [LEVEL] = ONLY * 2 }, one = ONLY, sum = LEVEL + ONLY, nested[2][2] = { { LEVEL, -ONLY }, { ~LEVEL, LEVEL ? ONLY : 0 } };
    static struct { int a, b : 5; } pair = { ONLY, LEVEL };
    static unsigned long size = sizeof(struct scoped);
    static int *where = &list[LEVEL], zeros[ONLY];
    static struct scoped text = (struct scoped){ "ab" };
    int autos[] = { [ONLY] = 9 }, aligned __attribute__((aligned(BITS))) = 1;
    return sizeof list == 16 && list[3] == 8 && one == 4 && sum == 7 && nested[0][0] == 3 && nested[0][1] == -4 && nested[1][0] == -4 &&
           nested[1][1] == 4 && pair.a == 4 && pair.b == 3 && size == 5 && *where == 8 && sizeof zeros == 16 && text.c[1] == 'b' &&
           sizeof autos == 20 && autos[4] == 9 && (unsigned long)&aligned % 16 == 0;
}

// What a parameter list declares is visible in it and in the function body only
static int param_proto(enum { LEVEL = 90, UNUSED } *p, struct scoped { char c[7]; } *q);
static int param_scope(enum { LEVEL = 2, UPPER } *p, int (*a)[LEVEL], struct scoped { char c[3]; } *q) {
    int v[UPPER];
    return LEVEL * 1000 + (int)sizeof *a * 100 + (int)sizeof v + (int)sizeof(struct scoped) + (p == 0) + q->c[1];
}
static int param_scope2(enum { LEVEL = 3 } *p) { return LEVEL; }
static int after_params(void) {
    int inner(enum { LEVEL = 40 } *, struct scoped { double d; } *);
    return LEVEL * 10 + (int)sizeof(struct scoped);
}

// Packed bit-fields can cross their storage units
struct __attribute__((packed)) crossing { unsigned a : 5; unsigned b : 30; signed c : 31; _Bool t : 1; unsigned long long d : 62; };
static struct crossing cross_init = { 31, 0x2aaaaaaa, -5, 1, 0x3edcba9876543210ULL };
#pragma pack(1)
struct pack_one { unsigned char p : 3; unsigned long long q : 63; signed char r : 5; };
#pragma pack()

// Assignments that do not always run
static int identity(int x) { return x; }
static int maybe_assign(int x) {
    int a = 0, b = 0, c = 1, d = 0;
    identity(x) && (a = 1);
    identity(x) || (b = 1);
    identity(x) ? (c = 1) : (c = 2);
    (identity(x) ? (void)0 : (void)(d = 1));
    int r = 0;
    if (a) r += 1;
    if (b) r += 10;
    if (c == 2) r += 100;
    if (d) r += 1000;
    return r;
}

// __int128
typedef __int128 i128;
typedef unsigned __int128 u128;
typedef unsigned long mode_ti __attribute__((mode(TI)));
static i128 wide_minus = -5;
static const u128 wide_table[2] = { ((u128)1 << 100) + 7, (u128)-1 / 10 };
static long wide_folded = (long)(((u128)0x123 << 70) >> 66);
__attribute__((noinline)) static i128 wide_args(int a, int b, int c, int d, int e, i128 x, int f, i128 y) {
    return x * 10 + y + a + b + c + d + e + f;
}
static i128 wide_sum(int n, ...) {
    va_list ap;
    va_start(ap, n);
    i128 sum = 0;
    while (n--) { sum += va_arg(ap, int); sum += va_arg(ap, i128); }
    va_end(ap);
    return sum;
}
static int int128_test(void) {
    i128 big = (i128)1 << 100, x = 5;
    CHECK(sizeof(i128) == 16 && sizeof(__uint128_t) == 16 && sizeof(mode_ti) == 16 && (__uint128_t)-1 > 0);
    CHECK(wide_minus == -5 && wide_table[0] - 7 == (u128)big && wide_table[1] * 10 + 5 == (u128)-1 && wide_folded == 0x1230);
    CHECK((unsigned long)(big >> 64) == 1ul << 36 && (long)big == 0 && (int)(big % 1000003) == (int)(big - big / 1000003 * 1000003));
    CHECK(-big < 0 && ~big == -big - 1 && !(big - big) && (big ? 1 : 0) && big > 5 && -1 < big && (u128)-1 > (u128)big);
    CHECK((-big >> 100) == -1 && ((u128)-big >> 100) == 0xfffffff && (i128)(-big / 3) * 3 + (-big % 3) == -big);
    CHECK(x++ == 5 && x == 6 && --x == 5 && (x *= -2) == -10 && (x /= 3) == -3 && (x <<= 70) == -((i128)3 << 70));
    CHECK((double)big == 0x1p100 && (i128)-0x1.8p99 == -(big + (big >> 1)) / 2 && (float)(u128)-1 > 3e38f);
    CHECK(wide_args(1, 2, 3, 4, 5, big, 6, -21) == 10 * big && wide_sum(4, 1, big, 2, -big, 3, big, 4, (i128)5) == big + 15);
    unsigned char small;
    i128 wide;
    u128 uwide;
    CHECK(!__builtin_add_overflow(200, 55, &small) && small == 255 && __builtin_add_overflow(200, 56, &small));
    CHECK(__builtin_mul_overflow(~0ul, ~0ul, &wide) && !__builtin_mul_overflow(~0ul, ~0ul, &uwide) && (unsigned long)uwide == 1);
    CHECK(__builtin_add_overflow((i128)1 << 126, (i128)1 << 126, &wide) && !__builtin_mul_overflow(big, 1 << 26, &wide));
    return failures;
}

// _Complex
typedef double _Complex cdouble;
typedef float _Complex cfloat;
static cdouble cplx_init = (1 + 2i) * (3 - 4i) / (1 + 1i), cplx_table[2] = { 3, -1.5i };
static _Complex int cplx_int_init = 5 + 6i;
static struct { char c; cfloat f; } cplx_member = { 1, ~(2.5f + 1i) };
__attribute__((noinline)) static cdouble cplx_args(int a, cdouble x, float b, cfloat y, cdouble z, cdouble u, cdouble v) {
    return a * x + b * y - z / u + v;
}
__attribute__((noinline)) static cfloat cplx_narrow(cdouble x) { return x; }
static cdouble cplx_sum(int n, ...) {
    va_list ap;
    va_start(ap, n);
    cdouble sum = 0;
    while (n--) { sum += va_arg(ap, cdouble); sum += va_arg(ap, cfloat); }
    va_end(ap);
    return sum;
}
static int complex_test(void) {
    cdouble a = 1.5 + 2.5i, b = { 2 }, r;
    cfloat f = 2 - 1i;
    CHECK(sizeof a == 16 && sizeof f == 8 && sizeof(_Complex char) == 2 && sizeof(_Complex long double) == 32);
    CHECK(cplx_init == 6 - 4i && cplx_table[1] == -1.5i && cplx_int_init == 5 + 6i && cplx_member.f == 2.5 - 1i);
    CHECK(a + f == 3.5 + 1.5i && a - 1 == 0.5 + 2.5i && 1 - a == -0.5 - 2.5i && a * f == 5.5 + 3.5i && a * 2 == 3 + 5i);
    CHECK((5 + 5i) / f == 1 + 3i && a / 2 == 0.75 + 1.25i && 5 / f == 2 + 1i && -a == -1.5 - 2.5i && ~a == 1.5 - 2.5i);
    CHECK(a != b && b == 2 && !(a - a) && (a ? 1 : 0) && (_Bool)1i && (a && b));
    __real__ a = 7; __imag__ a += 1; __imag__ f *= 3;
    CHECK(__real__ a == 7 && __imag__ a == 3.5 && __imag__ f == -3 && *&__real__ a == 7 && __imag__ 5 == 0);
    r = a; r += f; r *= 2i;
    CHECK(r == -1 + 18i && r++ == -1 + 18i && r == 18i && cplx_narrow(a) == 7 + 3.5i);
    CHECK(cplx_args(2, a, 0.5f, 4i, 6, 2, 1i) == 11 + 10i && cplx_sum(2, a, f, 1.0i, (cfloat)2) == 11 + 1.5i);
    _Complex int i = 7 + 9i;
    CHECK(i * (2 + 3i) == -13 + 39i && i / (3 - 5i) == -1 + 1i && i / 3 == 2 + 3i && (_Complex int)(a + 0.75) == 7 + 3i);
    cdouble inf = __builtin_complex(__builtin_inf(), 0.0) * (1 + 1i);
    CHECK(__real__ inf == __builtin_inf() && __imag__ inf == __builtin_inf());
    CHECK(_Generic(f * a, cdouble: 1, default: 0) && _Generic(__real__ f, float: 1, default: 0) && __real__ ({ (cdouble){ 3, }; }) == 3);
    return failures;
}

// _Generic in the initializers of objects with static storage
struct gen_s { int x; };
static struct gen_s gen_obj;
static int gen_sel;
static struct gen_s *gen_ptr = _Generic(gen_sel, int: &gen_obj, default: 0);
static const char *gen_str = (_Generic((char *)0, int *: "int", char *: "char"));
static int gen_arr[] = { _Generic(1L, int: 1, long: 2), 1 + _Generic(1.0f, double: 10, default: 20) * 2 };
static double gen_dbl = _Generic(gen_sel, int: 1.5, default: 2.5) + 1;
static struct { int a; struct gen_s *p; } gen_struct = { _Generic(gen_sel, default: 7), _Generic(&gen_obj, struct gen_s *: &gen_obj) };
static float nan_inits[] = { __builtin_nanf(""), -__builtin_inff(), 3 };
static int generic_inits(void) {
    if (nan_inits[0] == nan_inits[0] || nan_inits[1] > -1e38f || nan_inits[2] != 3) return 0;
    static struct gen_s *lp = _Generic(1u, unsigned: &gen_obj);
    return gen_ptr == &gen_obj && gen_str[0] == 'c' && gen_arr[0] == 2 && gen_arr[1] == 41 && gen_dbl == 2.5 && gen_struct.a == 7 &&
           gen_struct.p == &gen_obj && lp == &gen_obj;
}

// More arguments than fit the registers, and nested calls
#define ARGS8(t, n) t n##0, t n##1, t n##2, t n##3, t n##4, t n##5, t n##6, t n##7
__attribute__((noinline)) static int args40(ARGS8(int, a), ARGS8(int, b), ARGS8(int, c), ARGS8(int, d), ARGS8(int, e)) {
    return a0 == 0 && a7 == 7 && b3 == 11 && c0 == 16 && d7 == 31 && e0 == 32 && e1 == 33 && e7 == 39;
}
static int add2(int a, int b) { return a + b; }
// GNU: the first definition is only for inlining
extern inline __attribute__((gnu_inline)) int defined_again(int a) { return a + 1; }
static int use_defined_again(int a) { int (*volatile f)(int) = defined_again; return f(a); }
int defined_again(int a) { return a + 1; }
static int many_args(void) {
    int x = 1;
    if (!args40(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29,
                30, 31, 31 + x, 33 * x, 34, 35, 36, 37, 38, add2(38, add2(x, 0)))) return 0;
#define N4(e) add2(1, x * (1 + add2(1, x * (1 + add2(1, x * (1 + add2(1, x * (1 + (e)))))))))
    return N4(N4(N4(x))) == 25;
}

// A long chain of static inline calls: all of them are reachable
#define LINK(n, next) static inline int link##n(int x) { return next(x) + 1; }
static inline int link0(int x) { return x; }
#define LINKS(a, b, c, d, e, f, g, h, prev) LINK(a, link##prev) LINK(b, link##a) LINK(c, link##b) LINK(d, link##c) \
    LINK(e, link##d) LINK(f, link##e) LINK(g, link##f) LINK(h, link##g)
LINKS(1, 2, 3, 4, 5, 6, 7, 8, 0)
LINKS(9, 10, 11, 12, 13, 14, 15, 16, 8)
LINKS(17, 18, 19, 20, 21, 22, 23, 24, 16)
LINKS(25, 26, 27, 28, 29, 30, 31, 32, 24)
LINKS(33, 34, 35, 36, 37, 38, 39, 40, 32)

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
    CHECK(param_scope(0, 0, (void *)"abc") == 2816 + 98 && param_scope2(0) == 3 && after_params() == 14);
    CHECK(static_inits());
    CHECK(link40(2) == 42);
    CHECK(many_args());
    CHECK(use_defined_again(1) == 2 && defined_again(2) == 3);
    CHECK(generic_inits());
    struct crossing cr;
    __builtin_memset(&cr, 0xff, sizeof cr);
    cr.a = 31; cr.b = 0x2aaaaaaa; cr.c = -5; cr.t = 2; cr.d = 0x3edcba9876543210ULL;
    CHECK(sizeof cr == 17 && cr.a == 31 && cr.b == 0x2aaaaaaa && cr.c == -5 && cr.t && cr.d == 0x3edcba9876543210ULL);
    CHECK(cross_init.b == cr.b && cross_init.c == cr.c && cross_init.t && cross_init.d == cr.d);
    cr.d++; cr.c -= 3; cr.b = cr.c;
    CHECK(cr.d == 0x3edcba9876543211ULL && cr.c == -8 && cr.b == 0x3ffffff8 && cr.a == 31 && cr.t);
    struct pack_one po = { 5, 0x7edcba9876543210ULL, -9 };
    CHECK(sizeof po == 9 && po.p == 5 && po.q == 0x7edcba9876543210ULL && po.r == -9);
    CHECK(maybe_assign(0) == 1110 && maybe_assign(1) == 1);
    int128_test();
    complex_test();
    CHECK(0.3 == 0x1.3333333333333p-2 && 3.14159265358979323846 == 0x1.921fb54442d18p+1 && 1e23 == 0x1.52d02c7e14af6p+76);
    CHECK(5e-324 > 0 && 2.2250738585072014e-308 == 0x1p-1022 && 1e-400 == 0 && 9007199254740993.0000000000000000000000000000001 == 0x1.0000000000001p+53 + 0);
    CHECK(sizeof(char[1 + (("12")[0] == '1' ? "ab"[2] + 3 : 9)]) == 4);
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
