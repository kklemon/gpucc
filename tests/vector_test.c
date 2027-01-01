// GNU vector types and the SSE intrinsics
#include <nmmintrin.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

typedef int v4si __attribute__((vector_size(16)));
typedef unsigned v4su __attribute__((vector_size(16)));
typedef float v4sf __attribute__((vector_size(16)));
typedef double v2df __attribute__((vector_size(16)));
typedef signed char v16qi __attribute__((vector_size(16)));
typedef unsigned char v16qu __attribute__((vector_size(16)));
typedef short v4hi __attribute__((vector_size(8)));
typedef int v8si __attribute__((vector_size(32)));
typedef long long v2di __attribute__((vector_size(2 * sizeof(long long))));

static int failures;
#define CHECK(c) do { if (!(c)) { printf("FAIL line %d: %s\n", __LINE__, #c); failures++; } } while (0)
#define EQ4(v, a, b, c, d) ((v)[0] == (a) && (v)[1] == (b) && (v)[2] == (c) && (v)[3] == (d))

static v4si g_i = { 1, 2, 3, 4 };
static v4sf g_arr[] = { { 1, 2, 3, 4 }, (v4sf){ 5, 6, 0, 8 } };
static struct { int a; v4si v; int b; } g_s = { 7, { 1, 2, 3, 4 }, 8 }, g_elided = { 7, 1, 2, 3, 4, 8 };
static __attribute__((vector_size(8))) int g_pre = { 3, 4 }, *g_ptr = &g_pre;

static void operators(void) {
    v4si a = { 10, -20, 30, 40 }, b = { 3, 3, 4, 40 }, sh = { 1, 2, 1, 3 };
    v4su u = { 1, 0xffffffffu, 5, 7 };
    v4sf f = { 1.5f, -2, 0, 4 };
    v2df d = { 1, 2 };
    CHECK(EQ4(a + b, 13, -17, 34, 80) && EQ4(a - b, 7, -23, 26, 0) && EQ4(a * b, 30, -60, 120, 1600));
    CHECK(EQ4(a / b, 3, -6, 7, 1) && EQ4(a % b, 1, -2, 2, 0) && EQ4(-a, -10, 20, -30, -40) && EQ4(~a, -11, 19, -31, -41));
    CHECK(EQ4(a & b, 2, 0, 4, 40) && EQ4(a | 1, 11, -19, 31, 41) && EQ4(1 - a, -9, 21, -29, -39));
    CHECK(EQ4(a << 2, 40, -80, 120, 160) && EQ4(a >> sh, 5, -5, 15, 5) && EQ4(u >> 1, 0, 0x7fffffffu, 2, 3));
    CHECK(EQ4(a == b, 0, 0, 0, -1) && EQ4(a != b, -1, -1, -1, 0) && EQ4(a < b, 0, -1, 0, 0) && EQ4(a <= b, 0, -1, 0, -1));
    CHECK(EQ4(a > b, -1, 0, -1, 0) && EQ4(a >= b, -1, 0, -1, -1) && EQ4(u > 5u, 0, -1, 0, -1));
    CHECK(EQ4(f * 2, 3, -4, 0, 8) && EQ4(f > 0, -1, 0, 0, -1) && EQ4(f != f, 0, 0, 0, 0) && 1 / (-f)[2] < 0);
    CHECK((d / 4)[1] == 0.5 && (1 + d)[0] == 2 && (d >= 2)[1] == -1 && sizeof((d >= 2)[0]) == 8);
    a += b; a <<= 1; a[1] = 9; a[2]++;
    CHECK(EQ4(a, 26, 9, 69, 160));
    b = a++; ++a; --a;
    CHECK(EQ4(b, 26, 9, 69, 160) && EQ4(a, 27, 10, 70, 161));
    v16qi c = { 127, -128, 100 };
    v16qu q = (v16qu)c;
    c += 1; q *= 3;
    CHECK(c[0] == -128 && c[1] == -127 && c[15] == 1 && q[0] == 125 && q[1] == 128 && (q > 125)[1] == -1);
    v4hi h = { 1, 2, 3, 4 };
    CHECK((h * h)[3] == 16 && sizeof(h) == 8 && (long long)(h + h) == 0x0008000600040002LL);
    v8si w = { 1, 2, 3, 4, 5, 6, 7, 8 };
    w = w * w - 1;
    CHECK(w[0] == 0 && w[7] == 63 && sizeof w == 32 && __alignof__(w) == 32);
    const v4si *p = &g_i;
    int i = 2, sum = 0;
    for (int k = 0; k < 4; k++) sum += p[0][k] * (*p)[k];
    CHECK(sum == 30 && g_i[i] == 3 && &g_i[i] == (int *)&g_i + 2);
}

static void initializers(void) {
    static const v4si st = { 9, 8, 7 };
    v4si l = { 0, 0, 5, 6 }, e = {};
    struct { char c; v4si v[2]; } s = { 1, { { 1, 2 }, l } };
    union { v4si v; int i[4]; } un = { { 4, 3, 2, 1 } };
    CHECK(EQ4(st, 9, 8, 7, 0) && EQ4(l, 0, 0, 5, 6) && EQ4(e, 0, 0, 0, 0) && EQ4(s.v[0], 1, 2, 0, 0) && EQ4(s.v[1], 0, 0, 5, 6));
    CHECK(un.i[0] == 4 && un.i[3] == 1 && sizeof g_arr == 32 && EQ4(g_arr[0], 1, 2, 3, 4) && EQ4(g_arr[1], 5, 6, 0, 8));
    CHECK(g_s.b == 8 && EQ4(g_s.v, 1, 2, 3, 4) && g_elided.b == 8 && EQ4(g_elided.v, 1, 2, 3, 4));
    CHECK((*g_ptr)[1] == 4 && sizeof *g_ptr == 8 && ((v4si)(v4sf){ 1 })[0] == 0x3f800000);
}

static __attribute__((noinline)) v4si pass(int n, v4si a, double d, v4hi h, v8si w, v4sf f) {
    return a * n + (int)d + h[3] + w[7] + (int)f[1];
}
static __attribute__((noinline)) v8si wide(v8si a) { return a + a; }
struct pair { v2df v; };
static __attribute__((noinline)) struct pair in_struct(struct pair p) { p.v *= 2; return p; }
static __attribute__((noinline)) int variadic(int n, ...) {
    va_list ap;
    va_start(ap, n);
    int r = 0;
    for (int i = 0; i < n; i++) {
        r += va_arg(ap, v4si)[3];
        r += (int)va_arg(ap, double);
    }
    va_end(ap);
    return r;
}
static __attribute__((noinline)) int many(v4si a, v4si b, v4si c, v4si d, v4si e, v4si f, v4si g, v4si h, int x, v4si i, v4si j) {
    return a[0] + b[1] + c[2] + d[3] + e[0] + f[1] + g[2] + h[3] + x + i[0] * 100 + j[3] * 1000;
}
static void calls(void) {
    v4si a = { 1, 2, 3, 4 };
    v8si w = { 1, 2, 3, 4, 5, 6, 7, 8 };
    v4si r = pass(10, a, 3.5, (v4hi){ 1, 2, 3, 4 }, w, (v4sf){ 1, 2 });
    CHECK(EQ4(r, 27, 37, 47, 57) && wide(w)[7] == 16 && in_struct((struct pair){ { 1, 2 } }).v[1] == 4);
    CHECK(variadic(5, a, 1.0, a, 2.0, a, 3.0, a, 4.0, a, 5.0) == 35);
    CHECK(many(a, a, a, a, a, a, a, a, 5, a, a) == 4125);
}

// Same tokens, other element types: two functions
typedef int sum_i __attribute__((vector_size(16)));
typedef float sum_f __attribute__((vector_size(16)));
#define SUM(name, T) static __attribute__((noinline)) T name(T a, T b) { return a + b; }
SUM(add_i, sum_i) SUM(add_f, sum_f)

static void builtins(void) {
    CHECK(add_i(g_i, g_i)[1] == 4 && add_f((v4sf){ 1, 2 }, (v4sf){ 1, 2 })[1] == 4);
    v4si a = { 1, 2, 3, 4 }, b = { 5, 6, 7, 8 }, m1 = { 3, 2, 5, 0 }, m2 = { 0, 4, 7, 9 };
    CHECK(EQ4(__builtin_shuffle(a, m1), 4, 3, 2, 1) && EQ4(__builtin_shuffle(a, b, m2), 1, 5, 8, 2));
    CHECK(EQ4(__builtin_shufflevector(a, b, 0, 4, 1, 5), 1, 5, 2, 6) && __builtin_shufflevector(a, b, 7, 0)[0] == 8);
    CHECK(__builtin_convertvector(a, v4sf)[3] == 4.0f && __builtin_convertvector((v4sf){ 1.7f, -1.7f }, v4si)[1] == -1);
    v2df x = { 9, 16 }, y;
    __asm__("sqrtpd %1, %0" : "=x"(y) : "x"(x));
    __asm__("addpd %1, %0" : "+x"(y) : "x"(x));
    CHECK(y[0] == 12 && y[1] == 20);
}

static void intrinsics(void) {
    __m128i a = _mm_setr_epi32(1, 2, 3, 4), b = _mm_set1_epi32(3);
    __m128 f = _mm_set_ps(4, 3, 2, 1);
    CHECK(_mm_movemask_epi8(_mm_cmpgt_epi32(a, b)) == 0xf000 && _mm_cvtsi128_si32(_mm_srli_si128(a, 8)) == 3);
    CHECK(EQ4((v4si)_mm_shuffle_epi32(a, _MM_SHUFFLE(0, 1, 2, 3)), 4, 3, 2, 1) && EQ4((v4si)_mm_slli_epi32(a, 3), 8, 16, 24, 32));
    CHECK(EQ4(_mm_shuffle_ps(f, f, _MM_SHUFFLE(0, 0, 3, 3)), 4, 4, 1, 1) && _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(9))) == 3);
    CHECK(_mm_cvtss_si32(_mm_set_ss(2.5f)) == 2 && _mm_cvttsd_si64(_mm_set_sd(-5e9)) == -5000000000LL);
    CHECK(_mm_extract_epi16(_mm_insert_epi16(a, 77, 5), 5) == 77 && _mm_crc32_u8(~0u, 0xaa) == 0x642b3130u);
    CHECK(_mm_testz_si128(a, a) == 0 && _mm_cvtsi128_si32(_mm_shuffle_epi8(a, _mm_set1_epi8(4))) == 0x02020202);
    char buf[17];
    _mm_storeu_si128((__m128i *)(buf + 1), _mm_packus_epi16(_mm_set1_epi16(300), _mm_set1_epi16(-3)));
    CHECK((unsigned char)buf[1] == 255 && buf[16] == 0);
}

// Small helpers are expanded at the call
static inline __m128i twice(__m128i x) { return x + x; }
static inline __m128i mixed(__m128i a, int n, __m128i b) { return (a + n) * (b - a); }
static inline __m128i add32(__m128i a, __m128i b) { return _mm_add_epi32(a, b); }
static inline __m128i twice_add(__m128i b, __m128i a) { return twice(add32(a, b)); }
static inline void put(v4si *p, v4si a) { *p = a; }
static inline int lane(v4si v, int i) { return v[i]; }
static __m128i (*const table[])(__m128i, __m128i) = { add32, twice_add };
static int count;
static v4si next(void) { count++; return (v4si){ count, count + 1, count + 2, count + 3 }; }
static void inlining(void) {
    __m128i x = _mm_set1_epi64x(5), a = twice(x), b = _mm_set1_epi64x(3);
    int n = 2, i = 3;
    { __m128i twice = b; CHECK(twice_add(twice, a)[1] == 26); }
    CHECK(a[0] == 10 && x[1] == 5 && mixed(b, n + 1, a)[1] == 42 && mixed(a, n, b)[0] == -84);
    __m128i (*volatile f)(__m128i, __m128i) = add32;
    CHECK(f(a, b)[0] == 13 && table[1](a, b)[0] == 26 && ((v4si)table[0](a, b))[0] == 13);
    v4si m[3] = { { 0 } }, *p = m;
    put(p++, next());
    put(&p[1], next());
    CHECK(count == 2 && p == m + 1 && EQ4(m[0], 1, 2, 3, 4) && EQ4(m[2], 2, 3, 4, 5) && lane(next(), i--) == 6 && i == 2 && count == 3);
    put(m, m[2] + m[0]);
    for (int k = 0; k < 3; k++) a = _mm_add_epi32(_mm_slli_epi32(a, k), _mm_srli_si128(a, 8));
    CHECK(EQ4(m[0], 3, 5, 7, 9) && a[0] == 220 && a[1] == 80);
#define X4(e) _mm_xor_si128(b, _mm_add_epi32(b, _mm_xor_si128(b, _mm_add_epi32(b, e))))
    __m128i t = a;
    for (int k = 0; k < 8; k++) { t = _mm_add_epi32(b, t); t = _mm_xor_si128(b, t); }
    CHECK(X4(X4(X4(X4(a))))[1] == t[1]);
}

int main(void) {
    operators();
    initializers();
    calls();
    builtins();
    intrinsics();
    inlining();
    printf("VECTOR TEST: %s\n", failures ? "FAILED" : "ALL PASSED");
    return failures != 0;
}
