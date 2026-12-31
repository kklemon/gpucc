#pragma once

// Numeric escapes specify one code unit. Source characters and universal
// character names specify a scalar, which can take several units to encode.
#ifdef GPUCC_METAL_SHADER
__attribute__((noinline)) inline bool literal_character(device const char* s, uint32_t n,
        thread uint32_t& i, thread uint32_t& c, thread bool& numeric) {
#else
namespace gpucc {
inline bool literal_character(const char* s, uint32_t n, uint32_t& i, uint32_t& c, bool& numeric) {
#endif
    if (i >= n) return false;
    numeric = false;
    c = uint8_t(s[i++]);
    if (c == '\\') {
        if (i >= n) return false;
        char esc = s[i++];
        switch (esc) {
            case '\\': case '"': case '\'': case '?': c = esc; return true;
            case 'a': c = 7; return true;
            case 'b': c = 8; return true;
            case 'e': case 'E': c = 27; return true;
            case 'f': c = 12; return true;
            case 'n': c = 10; return true;
            case 'r': c = 13; return true;
            case 't': c = 9; return true;
            case 'v': c = 11; return true;
        }
        uint32_t required = esc == 'U' ? 8 : esc == 'u' ? 4 : 0;
        bool octal = esc >= '0' && esc <= '7';
        if (!required && !octal && esc != 'x') return false;
        if (octal) --i;
        uint32_t start = i, shift = octal ? 3 : 4;
        uint32_t limit = octal ? 3 : required ? required : n;
        c = 0;
        while (i < n && i-start < limit) {
            char a = s[i];
            uint32_t d = a >= '0' && a <= '9' ? a-'0' :
                         a >= 'a' && a <= 'f' ? a-'a'+10 :
                         a >= 'A' && a <= 'F' ? a-'A'+10 : 16;
            if (d >= (1u << shift)) break;
            if (c >> (32-shift)) return false;
            c = (c << shift) | d;
            ++i;
        }
        if (i == start || (required && i-start != required)) return false;
        numeric = !required;
        if (numeric) return true;
    } else if (c >= 128) {
        if (c < 0xc2 || c > 0xf4) return false;
        uint32_t tail = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        uint32_t minimum = tail == 1 ? 128 : tail == 2 ? 2048 : 65536;
        c &= 63u >> tail;
        for (uint32_t j = 0; j < tail; ++j) {
            if (i >= n) return false;
            uint32_t part = uint8_t(s[i++]);
            if ((part & 0xc0) != 0x80) return false;
            c = (c << 6) | (part & 63);
        }
        if (c < minimum) return false;
    }
    return c <= 0x10ffff && !(c >= 0xd800 && c <= 0xdfff);
}
#ifndef GPUCC_METAL_SHADER
} // namespace gpucc
#endif
