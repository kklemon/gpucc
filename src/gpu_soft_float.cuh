#pragma once
#include "common.cuh"

// Constants of the arithmetic types without hardware support: _Float16, _Float128 and _Decimal32, 64 and 128.
// Calculations with them call libgcc.
enum SoftKind : uint8_t { SOFT_F16 = 0, SOFT_F128, SOFT_D32, SOFT_D64, SOFT_D128, SOFT_NONE = 255 };
typedef unsigned __int128 u128_t;

__host__ __device__ __forceinline__ bool soft_is_decimal(uint8_t k) { return k >= SOFT_D32; }
__host__ __device__ __forceinline__ uint32_t soft_size(uint8_t k) { return k == SOFT_F16 ? 2u : k == SOFT_D32 ? 4u : k == SOFT_D64 ? 8u : 16u; }

// Type of a floating literal by its suffix. `n` becomes its length without the suffix.
__host__ __device__ inline uint8_t soft_literal_kind(const char* s, uint32_t& n) {
    auto tail = [&](const char* t, uint32_t l) {
        if (n <= l) return false;
        for (uint32_t i = 0; i < l; i++) if ((s[n - l + i] | 32) != (t[i] | 32)) return false;
        return true;
    };
    if (tail("f128", 4)) { n -= 4; return SOFT_F128; }
    if (tail("f16", 3))  { n -= 3; return SOFT_F16; }
    if (tail("q", 1))    { n -= 1; return SOFT_F128; }
    if (tail("df", 2))   { n -= 2; return SOFT_D32; }
    if (tail("dd", 2))   { n -= 2; return SOFT_D64; }
    if (tail("dl", 2))   { n -= 2; return SOFT_D128; }
    return SOFT_NONE;
}

// m * 2^e, where m has 256 bits. `sticky`: a part below m was cut off.
struct SoftBig {
    uint32_t w[8];
    int      e;
    bool     sticky;

    __host__ __device__ void set(u128_t v) {
        for (int i = 0; i < 8; i++) { w[i] = (uint32_t)v; v >>= 32; }
        e = 0; sticky = false;
    }
    __host__ __device__ bool is_zero() const {
        uint32_t o = 0;
        for (int i = 0; i < 8; i++) o |= w[i];
        return o == 0;
    }
    __host__ __device__ void shr1_in(uint32_t top, uint32_t n) {  // shift right by n < 32, `top` comes in above
        if (w[0] & ((1u << n) - 1u)) sticky = true;
        for (int i = 0; i < 7; i++) w[i] = (w[i] >> n) | (w[i + 1] << (32u - n));
        w[7] = (w[7] >> n) | (top << (32u - n));
        e += (int)n;
    }
    __host__ __device__ void mul_add(uint32_t k, uint32_t add) {  // k <= 16
        uint64_t c = add;
        for (int i = 0; i < 8; i++) { c += (uint64_t)w[i] * k; w[i] = (uint32_t)c; c >>= 32; }
        if (c) shr1_in((uint32_t)c, 5);
    }
    __host__ __device__ void normalize() {  // highest bit at 255. Not for 0
        while (w[7] == 0) { for (int i = 7; i > 0; i--) w[i] = w[i - 1]; w[0] = 0; e -= 32; }
        uint32_t n = 0;
        while (!((w[7] << n) >> 31)) n++;
        if (n) {
            for (int i = 7; i > 0; i--) w[i] = (w[i] << n) | (w[i - 1] >> (32u - n));
            w[0] <<= n;
            e -= (int)n;
        }
    }
    __host__ __device__ void div10() {
        normalize();
        uint64_t r = 0;
        for (int i = 7; i >= 0; i--) { r = (r << 32) | w[i]; w[i] = (uint32_t)(r / 10u); r %= 10u; }
        if (r) sticky = true;
    }
    // IEEE binary format with p bits of precision, rounded to nearest
    __host__ __device__ u128_t pack(int p, int emax) {
        if (is_zero()) return 0;
        normalize();
        int E = e + 255, fb = p - 1;
        if (E > emax) return (u128_t)(2 * emax + 1) << fb;
        int keep = p;
        if (E < 1 - emax) keep -= (1 - emax) - E;  // subnormal
        if (keep < 0) return 0;
        u128_t top = 0;
        bool half = false, rest = sticky;
        for (int b = 255; b >= 0; b--) {
            bool bit = (w[b >> 5] >> (b & 31)) & 1u;
            int i = 255 - b;
            if (i < keep) top = (top << 1) | (bit ? 1u : 0u);
            else if (i == keep) half = bit;
            else if (bit) { rest = true; break; }
        }
        u128_t v = (keep == p) ? ((u128_t)(E + emax - 1) << fb) + top : top;
        if (half && (rest || (v & 1u))) v++;
        return v;
    }
};

__host__ __device__ inline u128_t soft_pack_binary(uint8_t kind, SoftBig& m) {
    return (kind == SOFT_F16) ? m.pack(11, 15) : m.pack(113, 16383);
}

// Decimal format with BID encoding: c * 10^e. `sticky`: nonzero digits follow after c.
__host__ __device__ inline u128_t soft_pack_decimal(uint8_t kind, u128_t c, int e, bool sticky) {
    int p = (kind == SOFT_D32) ? 7 : (kind == SOFT_D64) ? 16 : 34;
    int bias = (kind == SOFT_D32) ? 101 : (kind == SOFT_D64) ? 398 : 6176;
    int emax = (kind == SOFT_D32) ? 191 : (kind == SOFT_D64) ? 767 : 12287;
    u128_t lim = 1;
    for (int i = 0; i < p; i++) lim *= 10u;
    e += bias;
    uint32_t digit = 0;
    while (c >= lim || (e < 0 && c != 0)) {
        if (digit) sticky = true;
        digit = (uint32_t)(c % 10u);
        c /= 10u; e++;
    }
    if (e < 0) { digit = 0; e = 0; }  // c is 0 now, and below half of the smallest number
    if (digit > 5u || (digit == 5u && (sticky || (c & 1u)))) {
        if (++c == lim) { c /= 10u; e++; }
    }
    while (e > emax && c != 0 && c * 10u < lim) { c *= 10u; e--; }
    if (e > emax) {
        if (c != 0) return (u128_t)0x78u << (8u * soft_size(kind) - 8u);  // infinity
        e = emax;
    }
    if (kind == SOFT_D32) {
        uint32_t v = (uint32_t)c;
        return (v < (1u << 23)) ? (((uint32_t)e << 23) | v) : ((3u << 29) | ((uint32_t)e << 21) | (v & 0x1FFFFFu));
    }
    if (kind == SOFT_D64) {
        uint64_t v = (uint64_t)c;
        return (v < (1ULL << 53)) ? (((uint64_t)e << 53) | v) : ((3ULL << 61) | ((uint64_t)e << 51) | (v & 0x7FFFFFFFFFFFFULL));
    }
    return ((u128_t)(uint32_t)e << 113) | c;
}

__host__ __device__ inline u128_t soft_from_u128(uint8_t kind, u128_t v) {
    if (soft_is_decimal(kind)) return soft_pack_decimal(kind, v, 0, false);
    SoftBig m;
    m.set(v);
    return soft_pack_binary(kind, m);
}

// Only to the binary formats. Infinity and NaN stay that.
__host__ __device__ inline u128_t soft_from_double(uint8_t kind, double d) {
    uint64_t b;
    memcpy(&b, &d, 8);
    int ex = (int)((b >> 52) & 0x7FFu);
    uint64_t f = b & 0xFFFFFFFFFFFFFULL;
    uint32_t bits = 8u * soft_size(kind);
    u128_t sign = (u128_t)(b >> 63) << (bits - 1u);
    if (ex == 0x7FF) {
        uint32_t fb = (kind == SOFT_F16) ? 10u : 112u;
        u128_t v = (((u128_t)1 << (bits - 1u - fb)) - 1u) << fb;
        return sign | v | (f ? (u128_t)1 << (fb - 1u) : (u128_t)0);
    }
    SoftBig m;
    m.set(ex ? (f | (1ULL << 52)) : f);
    m.e = (ex ? ex : 1) - 1075;
    return sign | soft_pack_binary(kind, m);
}

// Only from the binary formats
__host__ __device__ inline double soft_to_double(uint8_t kind, u128_t v) {
    uint32_t bits = 8u * soft_size(kind), fb = (kind == SOFT_F16) ? 10u : 112u;
    int emax = (kind == SOFT_F16) ? 15 : 16383;
    bool neg = ((v >> (bits - 1u)) & 1u) != 0;
    int ex = (int)((uint32_t)(v >> fb) & (uint32_t)(2 * emax + 1));
    u128_t f = v & (((u128_t)1 << fb) - 1u);
    double d;
    if (ex == 2 * emax + 1) {
        uint64_t b = f ? 0x7FF8000000000000ULL : 0x7FF0000000000000ULL;
        memcpy(&d, &b, 8);
    } else {
        if (ex) f |= (u128_t)1 << fb; else ex = 1;
        // Keep 64 bits and whether others follow, for one correct rounding
        int cut = (fb > 62u) ? (int)fb - 62 : 0;
        uint64_t m = (uint64_t)(f >> cut) | ((f & (((u128_t)1 << cut) - 1u)) ? 1u : 0u);
        d = ldexp((double)m, ex - emax - (int)fb + cut);
    }
    return neg ? -d : d;
}

// The literal without its suffix
__host__ __device__ inline u128_t soft_parse_literal(uint8_t kind, const char* s, uint32_t n) {
    bool hex = (n > 2 && s[0] == '0' && (s[1] | 32) == 'x');
    SoftBig m;
    m.set(0);
    u128_t c = 0;
    int digits = 0, e10 = 0, ex = 0;
    bool frac = false, more = false;
    uint32_t i = hex ? 2u : 0u;
    for (; i < n; i++) {
        char ch = s[i];
        if (ch == '.') { frac = true; continue; }
        if (!(hex ? is_xdigit_ch((unsigned char)ch) : is_digit_ch((unsigned char)ch))) break;
        uint32_t d = is_digit_ch((unsigned char)ch) ? (uint32_t)(ch - '0') : (uint32_t)((ch | 32) - 'a' + 10);
        if (hex) { m.mul_add(16u, d); if (frac) ex -= 4; continue; }
        if (digits < 38) { c = c * 10u + d; if (c != 0) digits++; } else { if (d) more = true; e10++; }
        if (digits <= 76) m.mul_add(10u, d);
        if (frac) e10--;
    }
    if (i < n) {  // exponent
        bool neg = false;
        int v = 0;
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-')) neg = (s[i++] == '-');
        for (; i < n && is_digit_ch((unsigned char)s[i]); i++) if (v < 100000) v = v * 10 + (s[i] - '0');
        if (neg) v = -v;
        if (hex) ex += v; else e10 += v;
    }
    if (soft_is_decimal(kind)) return hex ? (u128_t)0 : soft_pack_decimal(kind, c, e10, more);
    if (!hex) {
        if (m.is_zero()) return 0;
        if (e10 > 6000) e10 = 6000;
        if (e10 < -6000) e10 = -6000;
        int k = e10;
        // m has all digits; c only 38, and e10 counts the others
        if (more || digits == 38) { m.set(c); m.sticky = more; }
        for (; k > 0; k--) m.mul_add(10u, 0u);
        for (; k < 0; k++) m.div10();
    }
    m.e += ex;
    return soft_pack_binary(kind, m);
}
