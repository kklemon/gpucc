// C23 and C2y language features. Compile with -std=c23.
#include <stdio.h>
#include <string.h>
#include <float.h>
#include <stdbool.h>

static int failures;
#define CHECK(...) do { if (!(__VA_ARGS__)) { printf("FAIL line %d: %s\n", __LINE__, #__VA_ARGS__); failures++; } } while (0)
#define IS(x, T) _Generic((x), T: 1, default: 0)

// Objects that are constants
constexpr int N = 3;
constexpr unsigned char BYTE = 300 & 0xFF;
constexpr double HALF = 0.5;
constexpr auto AUTO_N = N + 1;
constexpr int M = N * 2;
int global_array[N], global_array2[M][AUTO_N];
static_assert(N == 3 && BYTE == 44 && AUTO_N == 4);
static_assert(sizeof((int[]){ 1, 2, 3 }) == 12 && 0.1f != 0.1 && (1 ? 1 : 1 / 0));
static_assert((1 ? 0 : 0xFFFFFFFFu) - 1 == 0xFFFFFFFFu && sizeof(u8'a') == 1 && sizeof(u'a') == 2);
enum Big { BIG_A = 1, BIG_B = 0xFFFFFFFFFFFFFFFFULL, BIG_DURING = sizeof(BIG_A) };
enum Mid { MID_A = 0x7FFFFFFF, MID_B, MID_SIGNED = (typeof(MID_B))-1 < 0 };
static_assert(BIG_B > 0 && sizeof(BIG_A) == 8 && BIG_DURING == 4 && MID_SIGNED == 1 && MID_B == 0x80000000u);
static_assert(!__builtin_types_compatible_p(enum Big, enum { OTHER = 0xFFFFFFFFFFFFFFFFULL }));
static void with_int(int), with_ptr(char *);
static_assert(_Generic(with_ptr, void (*)(int): 1, void (*)(char *): 2) == 2);
struct sized { char a[N]; int b : N; };
enum { FROM_CONST = N + M };
static int from_const = N, tab[] = { [N] = 1 };
static double from_double = HALF * 2;
auto global_auto = 1.5;
static auto static_auto = 7u;

// Enums with a fixed type
enum E8 : unsigned char { E8_A = 200, E8_B };
enum E64 : long long;
enum E64 : long long { E64_A = 1 };
enum : short { ANON_A = -2 };
enum wide { WIDE_A = 1, WIDE_B = 0x123456789LL };
enum mixed { MIXED_A = -1, MIXED_B = 0x80000000u };
struct fields { enum E8 e : 3; enum E8 f; enum E8 : 0; };

// Attributes
struct [[gnu::packed]] packed { char a; int b; };
[[nodiscard, gnu::noinline]] static int twice([[maybe_unused]] int unused, int a [[maybe_unused]]) { return a * 2; }
[[deprecated("old")]] int old [[gnu::aligned(64)]] = 5;
enum [[maybe_unused]] attr_enum { AE [[maybe_unused]] = 4 };

static int attributes(int n) {
    int r = 0;
    switch (n) {
        case 1: r = 1; [[fallthrough]];
        case 2: r += 2; break;
        [[likely]] case 3: r = 30; [[fallthrough]];
        default: r++;
    }
    [[maybe_unused]] int local [[maybe_unused]] = 3;
    if (n) [[likely]] r += 100;
    else [[unlikely]] { r += 200; }
    [[]];
    return r;
}

// __VA_OPT__
#define EMPTY
#define SUM(a, ...) (a __VA_OPT__(+) __VA_ARGS__)
#define OPT(...) (0 __VA_OPT__(+ 1))
#define CALL(f, ...) f(1 __VA_OPT__(,) __VA_ARGS__)
#define STR_(...) #__VA_ARGS__
#define STR(...) STR_(__VA_ARGS__)
#define PASTE(a, b, ...) a ## __VA_OPT__(b) ## _x
#define NESTED(x, ...) __VA_OPT__(SUM(x, __VA_ARGS__) *) 2
#define NAMED(a, rest...) (a __VA_OPT__(+ 10))
static int one(int a) { return a; }
static int three(int a, int b, int c) { return a + b + c; }

static void va_opt(void) {
    CHECK(SUM(1) == 1 && SUM(1, 2) == 3);
    CHECK(OPT() == 0 && OPT(1) == 1 && OPT(EMPTY) == 0 && OPT(,) == 1);
    CHECK(CALL(one) == 1 && CALL(three, 2, 3) == 6);
    CHECK(!strcmp(STR(PASTE(a, b)), "a_x") && !strcmp(STR(PASTE(a, b, c)), "ab_x"));
    CHECK(NESTED(3) == 2 && NESTED(3, 4) == 14);
#if SUM(1, 1) != 2 || OPT() || !OPT(x)
    CHECK(0);
#endif
}

// Digit separators
#define SEP 1'000
static void separators(void) {
    CHECK(1'000'000 == 1000000 && 0xFF'FF == 65535 && 0b1010'1010 == 170 && 01'7 == 15 && SEP == 1000);
    CHECK(1'0.2'5 == 10.25 && 1e1'0 == 1e10 && 10'0u == 100u);
    CHECK(strlen("1'000") == 5 && '1' + '0' == 97 && u8'1' == 49);
#if 1'000 != 1000
    CHECK(0);
#endif
}

static int count(void) { static int c; return ++c; }

static void autos(void) {
    auto d = 1.5;
    auto i = 7;
    const auto f = 2.5f;
    static auto s = 3LL;
    auto str = "abc";
    auto fp = twice;
    auto st = (struct packed){ 1, 2 };
    register auto r = (char)1;
    auto int old_style = 3;
    auto once = count();
    for (auto k = 0ull; k < 2; k++) CHECK(sizeof k == 8);
    CHECK(d == 1.5 && IS(d, double) && IS(i, int) && f == 2.5f && IS(f, float) && IS(s, long long) && s == 3);
    CHECK(IS(str, char *) && str[1] == 'b' && fp(0, 2) == 4 && st.b == 2 && IS(r, char) && old_style == 3 && once == 1);
    CHECK(global_auto == 1.5 && static_auto == 7 && IS(static_auto, unsigned));
}

static void constants(void) {
    constexpr int K = 5;
    static const int L = K + 1;
    int a[K], b[L + N];
    constexpr bool yes = true;
    CHECK(sizeof global_array == 12 && sizeof global_array2 == 96 && sizeof a == 20 && sizeof b == 36);
    CHECK(sizeof(struct sized) == 4 && FROM_CONST == 9 && from_const == 3 && from_double == 1.0 && sizeof tab == 16);
    switch (5) { case K: break; default: CHECK(0); }
    CHECK(yes && HALF == 0.5 && *&K == 5);
    a[0] = b[0] = 0;
}

static void enums(void) {
    enum L8 : signed char { L8_A = -1 } l = L8_A;
    CHECK(sizeof(enum E8) == 1 && sizeof(enum E64) == 8 && sizeof E8_A == 1 && sizeof E64_A == 8 && sizeof ANON_A == 2);
    CHECK(E8_B == 201 && sizeof(enum wide) == 8 && WIDE_B == 0x123456789LL && sizeof WIDE_B == 8);
    CHECK(sizeof(enum mixed) == 8 && MIXED_A < 0 && MIXED_B > 0);
    CHECK(sizeof l == 1 && l == -1 && sizeof(struct fields) == 2);
    enum E8 e = E8_A;
    enum wide w = WIDE_B;
    e += 100;
    CHECK(e == 44 && e - 45 < 0 && w + 1 == 0x12345678aLL && -w > 0);
}

static void bools(void) {
    CHECK(IS(true, bool) && IS(false, bool) && sizeof true == 1 && true + true == 2 && !false);
    bool b = true;
    CHECK(b == true && IS((true), bool) && sizeof(typeof(true)) == 1);
#if !true || false
    CHECK(0);
#endif
#if true
    b = false;
#endif
    CHECK(!b);
}

// C2y: named loops
static int named_loops(void) {
    int n = 0;
outer:
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j < 5; j++) {
            n++;
            if (j == 2) continue outer;
            if (i == 3) break outer;
        }
        n += 1000;
    }
    int w = 0;
a: b:
    while (w < 10) {
    c:  do {
            w++;
            switch (w) {
                case 3: continue b;
                case 6: break a;
                case 1: break c;
                default: break;
            }
        } while (w % 2);
    }
sw: [[maybe_unused]] sw2: [[]] switch (w) {
        case 6: for (;;) { w = 60; break sw; }
        default: w = 0;
    }
    return n * 100 + w;
}

enum { COUNT0 = __COUNTER__, COUNT1 = __COUNTER__ };
#define NEXT __COUNTER__
static int counted[] = { NEXT, NEXT, __COUNTER__ };
#define CAT_(a, b) a##b
#define CAT(a, b) CAT_(a, b)
#define UNIQUE(v) int CAT(unique_, __COUNTER__) = v
static int CAT(counter_, __COUNTER__) = 1;
#define STR2(x) STR(x)
static void generic_types(void) {
    UNIQUE(1); UNIQUE(2); UNIQUE(3);
    CHECK(COUNT0 == 0 && COUNT1 == 1 && counted[0] == 2 && counted[1] == 3 && counted[2] == 4);
    CHECK(counter_5 == 1 && !strcmp(STR(__COUNTER__), "9") && !strcmp(STR2(v __COUNTER__ w), "v 10 w"));
    CHECK(_Generic(int, int: 1, default: 0) && _Generic(char *, int: 1, char *: 2) == 2);
    CHECK(_Generic(typeof(N), const int: 1, int: 2) == 1 && _Generic(const int, int: 1, const int: 2) == 2 && _Generic(N, const int: 1, int: 2) == 2);
    CHECK(_Generic(with_ptr, void (*)(int): 1, void (*)(char *): 2) == 2 && _Generic(with_int, void (*)(int): 1, default: 2) == 1);
    CHECK(_Generic(MID_A, unsigned: 1, default: 2) == 1 && BIG_B / 2 == 0x7FFFFFFFFFFFFFFFULL);
    static int g = _Generic(double, float: 1, double: 2);
    CHECK(g == 2);
}

// Literals with a storage class, arrays and the parts of C99 they need
static int *file_array = (int[]){ 1, 2, 3 }, *file_static = &(static int){ 4 };
static int *counting(void) { return &(static int){ 5 }; }
static int vla(int n) {
    volatile int v[n] = {};
    int two[n][3];
    int sum = 0;
    for (int i = 0; i < n; i++) sum |= v[i];
    two[n - 1][2] = 7; v[n - 1] = 1;
    return sum == 0 && sizeof v == n * sizeof(int) && sizeof(two) == n * 12 && sizeof two[0] == 12 && two[n - 1][2] == 7;
}
static int seven(void) { return 7; }
static void literals(void) {
    CHECK(file_array[2] == 3 && *file_static == 4 && (static int[2]){ 1, 2 }[1] == 2 && (register int){ 3 } == 3);
    ++*counting();
    CHECK(*counting() == 6 && vla(5) && vla(50) && (int){} == 0 && (int[5]){}[2] == 0);
    int seven_too = 1;
    { extern int printf(const char *, ...); int (*fp)(void) = seven; CHECK(fp() == 7 && printf); }
    (void)seven_too;
}

static int zero(void) { return 0; }
static int unreachable_branch(int n) {
    extern void not_defined(void);
    if (n == 2) { __builtin_unreachable(); not_defined(); }
    return n;
}
#ifdef __GPUCC__  // C2y, GCC 16
#include <stdcountof.h>
static int global_ten[10], matrix[3][7];
static_assert(_Countof(global_ten) == 10 && countof(int[5]) == 5);
static int if_decl(int n) {
    if (int a = zero()) return a;
    else if (int b = n * 2; b > 10) return b;
    else if (auto c = n; c == 3) return a + b + c;
    switch (int d = n + 1; d) { case 2: return 20 + d; }
    return -1;
}
static void conditions(void) {
    int n = 4, v[n];
    CHECK(if_decl(6) == 12 && if_decl(3) == 9 && if_decl(1) == 22 && if_decl(2) == -1);
    CHECK(_Countof matrix == 3 && _Countof matrix[0] == 7 && countof(v) == 4 && countof("abc") == 4);
}
#else
static void conditions(void) {}
#endif

// #embed
static const unsigned char embedded[] = {
#embed "c23_embed.bin"
};
static const char embedded2[] = {
#embed "c23_embed.bin" limit(2) \
    prefix('<',) suffix(, '>', 0)
    };
static const int embedded3 =
#embed "c23_embed.bin" limit(0) if_empty(42)
;
#if __has_embed("c23_embed.bin") != __STDC_EMBED_FOUND__ || __has_embed("none.bin") || __has_embed("c23_embed.bin" limit(0)) != 2
#error __has_embed
#endif
static void embeds(void) {
    CHECK(sizeof embedded == 5 && !memcmp(embedded, "a\0\377\n'", 5));
    CHECK(!strcmp(embedded2, "<a") && sizeof embedded2 == 5 && embedded2[3] == '>' && embedded3 == 42);
}

static auto global_sum = 1 + 1.5;
static typeof(1u - 2) global_diff = -1;
static void types_of_operators(void) {
    short s = 1; char *p = "x"; unsigned char uc = 1; long l = 1;
    struct { float f; short a[2]; } st = { 1, { 2 } };
    CHECK(global_sum == 2.5 && IS(global_sum, double) && IS(global_diff, unsigned));
    CHECK(IS((typeof(s + 1.0))0, double) && IS((typeof(s + s))0, int) && IS((typeof(uc << l))0, int) && IS((typeof(s * l))0, long));
    CHECK(IS((typeof(p + 1))0, char *) && IS((typeof(p - p))0, long) && IS((typeof(p == p))0, int) && IS((typeof(-uc))0, int));
    CHECK(IS((typeof((char)s + st.f))0, float) && IS((typeof((short)-l))0, short) && IS((typeof(st.a[1]))0, short));
    CHECK(IS((typeof(s, 2.0f))0, float) && IS((typeof(s = 2.0))0, short) && IS((typeof(sizeof(int) + 1))0, unsigned long));
    CHECK(IS((typeof(s ? 1 : 2.0f))0, float) && IS((typeof(*p & 1))0, int) && IS((typeof(*&s))0, short) && IS((typeof(!l))0, int));
}

// _BitInt
typedef unsigned _BitInt(5) u5;
typedef _BitInt(100) i100;
static _BitInt(7) bit_global = 200;
static u5 bit_array[] = { 31, 32, 33 };
static struct { unsigned _BitInt(12) a; _BitInt(3) b; i100 c; } bit_struct = { 4097, 3, -5 };
[[gnu::noinline]] static _BitInt(17) bit_add(_BitInt(17) a, _BitInt(9) b) { return a + b; }
[[gnu::noinline]] static i100 bit_wide(i100 a, unsigned _BitInt(70) b) { return a * (i100)b - 1; }

static void bit_ints(void) {
    u5 a = 30;
    _BitInt(5) s = 15;
    CHECK(sizeof(u5) == 1 && sizeof(_BitInt(9)) == 2 && sizeof(_BitInt(33)) == 8 && sizeof(i100) == 16 && _Alignof(i100) == 8);
    a += 3; s++;
    CHECK(a == 1 && s == -16);
    a--; --a;
    CHECK(a == 31 && (u5)(a + (u5)1) == 0 && ~a == 0 && -(u5)1 == 31 && a << 1 == 30);
    CHECK(IS(a + a, unsigned _BitInt(5)) && IS(a + 1, int) && IS(3wb, _BitInt(3)) && IS(3uwb, unsigned _BitInt(2)) && IS(1wb + 1l, long));
    CHECK(!_Generic(a, unsigned char: 1, default: 0) && _Generic((_BitInt(32))0 + 0, int: 1, default: 0));
    CHECK(bit_global == -56 && bit_array[0] == 31 && bit_array[1] == 0 && bit_array[2] == 1);
    CHECK(bit_struct.a == 1 && bit_struct.b == 3 && bit_struct.c == -5);
    CHECK(bit_add(65535, 1) == -65536 && bit_add(-3, -250) == -253);
    i100 w = (i100)1 << 98;
    CHECK(w * 2 == -w * 2 && (w << 1) < 0 && (w >> 90) == 256 && bit_wide(-3, 5) == -16);
    unsigned _BitInt(100) uw = -1;
    CHECK(uw >> 99 == 1 && (uw + 1) == 0 && (double)uw > 1.26e30 && (_BitInt(4))uw == -1 && uw / 3 * 3 == uw);
    _BitInt(40) d = -7.9;
    CHECK(d == -7 && d / 2 == -3 && d % 4 == -3 && (float)d == -7.0f && (bool)d);
    int n = 0;
    for (u5 i = 0; i < 20; i += 7) n++;
    switch (a) { case 31: n += 10; }
    CHECK(n == 13);
    CHECK((u5)(a + (u5)1) == 0 && sizeof(a << 1) == 1);
}

#ifdef __GPUCC__  // GCC 15 has no defer
static char trace[32];
static void put(char c) { trace[strlen(trace)] = c; }
static int deferred(int n) {
    defer put('1');
    defer { put('2'); put('3'); }
    for (int i = 0; i < 3; i++) {
        defer put('a' + i);
        if (i == n) break;
        if (i == 0) continue;
        put('.');
    }
    if (n == 2) return put('r'), (int)strlen(trace);
    put('e');
    return 0;
}
static void defers(void) {
    CHECK(deferred(2) == 5 && !strcmp(trace, "a.bcr231"));
    memset(trace, 0, sizeof trace);
    CHECK(deferred(0) == 0 && !strcmp(trace, "ae231"));
}
#else
static void defers(void) {}
#endif

// Types that libgcc calculates
#define SOFT_TESTS(T, name, S)                                                                          \
    static T name##_g = 1.5##S, name##_a[2] = { -2.5##S, 7 };                                            \
    static struct { char c; T x; } name##_s = { 1, 0.25##S };                                            \
    [[gnu::noinline]] static T name##_f(T a, int n, T b, double d) { return a * b + n - (T)d; }          \
    static void name(void) {                                                                            \
        T x = 3, y = 0.5##S;                                                                            \
        CHECK(name##_g == 1.5##S && name##_a[0] + name##_a[1] == 4.5##S && name##_s.x * 4 == 1);          \
        CHECK(name##_f(x, 2, y, 1.0) == 2.5##S && x / y == 6 && x - 1 == 2 && -x + 3 == 0);             \
        CHECK(x > y && y < x && x >= 3 && x <= 3 && x != y && !(x == y) && x && !(x - x) && !!y);        \
        x += y; x *= 2; x++; --x;                                                                       \
        CHECK(x == 7 && (int)x == 7 && (unsigned char)(x + 250) == 1 && (double)x == 7.0 && (float)y == 0.5f); \
        CHECK((long)-x == -7 && (T)-7L == -x && (T)7u == x);                                               \
        CHECK(IS(x + 1, T) && IS(x * 1ull, T) && IS(-x, T) && IS(1.0##S, T) && sizeof(x) == sizeof(T));  \
        CHECK((x > 1 ? y : x) == 0.5##S && (T){ 2 } == 2);                                               \
        double d = x; float f = name##_g; T z = d;                                                      \
        CHECK(d == 7 && f == 1.5f && z == x);                                                           \
        int n = 0;                                                                                      \
        for (T i = 0; i < 1; i += 0.25##S) n++;                                                          \
        CHECK(n == 4);                                                                                  \
    }
SOFT_TESTS(_Float16, half, f16)
SOFT_TESTS(_Float128, quad, f128)
SOFT_TESTS(_Decimal32, dec32, df)
SOFT_TESTS(_Decimal64, dec64, dd)
SOFT_TESTS(_Decimal128, dec128, dl)

#define INT128_TEST(T, name) static void name(void) { T x = 7; CHECK((T)(__int128)-7 == -x && (__int128)x == 7); }
INT128_TEST(_Float16, half_int128)
INT128_TEST(_Float128, quad_int128)
#ifndef NO_DECIMAL_INT128  // libgcc has these conversions since GCC 14
INT128_TEST(_Decimal32, dec32_int128)
INT128_TEST(_Decimal64, dec64_int128)
INT128_TEST(_Decimal128, dec128_int128)
#endif

static double sum_soft(int n, ...) {
    __builtin_va_list ap;
    __builtin_va_start(ap, n);
    double r = (double)__builtin_va_arg(ap, _Float128) + (double)__builtin_va_arg(ap, _Decimal64) + __builtin_va_arg(ap, double);
    __builtin_va_end(ap);
    return r;
}
static void soft_types(void) {
    half(); quad(); dec32(); dec64(); dec128();
    CHECK(0.1dd + 0.2dd == 0.3dd);
    CHECK((_Float16)65520.0 > 65504.0f16 && (_Float16)1e-8 == 0 && (_Float16)0.1 != 0.1 && IS(1.0f16 + 1.0f, float));
    CHECK(1.0f128 / 3 * 3 == 1 && 1.0f128 / 3 != 1.0 / 3 && (_Float128)0.1f128 - 0.1 != 0 && IS(1.0f128 + 1.0, _Float128));
    CHECK((_Decimal128)1 / 3 == 0.3333333333333333333333333333333333dl && (_Decimal32)1234567.8dd == 1234568.df);
    CHECK((_Decimal64)0.5 == 0.5dd && (_Decimal64)2.5f128 == 2.5dd && (_Float128)2.5dl == 2.5f128 && (_Float16)2.5dd == 2.5f16);
    CHECK(sum_soft(3, 1.5f128, 2.25dd, 4.0) == 7.75 && 0x1.8p1f128 == 3 && IS(1.5f32, _Float32) && 1.5f64 == 1.5);
}

int main(void) {
    soft_types();
    bit_ints();
    defers();
    types_of_operators();
    CHECK(attributes(1) == 103 && attributes(2) == 102 && attributes(3) == 131 && attributes(0) == 201);
    CHECK(sizeof(struct packed) == 5 && twice(1, 4) == 8 && ((unsigned long)&old & 63) == 0 && AE == 4);
    va_opt();
    separators();
    autos();
    constants();
    enums();
    bools();
    CHECK(named_loops() == 1060);
    generic_types();
    literals();
    conditions();
    CHECK(unreachable_branch(1) == 1);
    embeds();
    CHECK(FLT_SNAN != FLT_SNAN && DBL_SNAN != DBL_SNAN);
    half_int128();
    quad_int128();
#ifndef NO_DECIMAL_INT128
    dec32_int128();
    dec64_int128();
    dec128_int128();
#endif
    if (!failures) puts("PASS: C23");
    return failures != 0;
}
