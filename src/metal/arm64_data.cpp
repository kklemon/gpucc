#include "arm64.hpp"
#include "arm64_macho.hpp"
#include <cmath>
#include <complex>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace gpucc {
using std::runtime_error;

// MSL has no double-precision literal conversion. Round source spelling
// directly to the requested format once on the host, then stage its bits.
ArmNumber arm_real(std::string_view spelling) {
    ArmNumber bad{0, ARM_INVALID};
    if (spelling.empty() || spelling.front() == '\'') return bad;
    bool hex = spelling.size() >= 2 && spelling[0] == '0' &&
               (spelling[1] == 'x' || spelling[1] == 'X');
    if (spelling.find_first_of(hex ? "pP" : ".eE") == std::string_view::npos) return bad;
    char suffix = spelling.back();
    bool single = suffix == 'f' || suffix == 'F';
    if (single || suffix == 'l' || suffix == 'L') spelling.remove_suffix(1);
    else {
        bool extended = suffix == 'x' || suffix == 'X';
        size_t length = extended ? 4 : 3;
        if (spelling.size() > length) {
            auto tail = spelling.substr(spelling.size()-length);
            if ((tail[0] == 'f' || tail[0] == 'F') &&
                (tail.substr(1,2) == "32" || tail.substr(1,2) == "64")) {
                single = !extended && tail[1] == '3';
                spelling.remove_suffix(length);
            }
        }
    }
    std::string temp(spelling);
    char* last = nullptr;
    uint64_t value = 0;
    if (single) {
        float f = std::strtof(temp.c_str(), &last);
        memcpy(&value, &f, sizeof(f));
    } else {
        double d = std::strtod(temp.c_str(), &last);
        memcpy(&value, &d, sizeof(d));
    }
    if (last != temp.c_str()+temp.size()) return bad;
    return {value, single ? ARM_FLOAT : ARM_DOUBLE};
}

// GNU imaginary suffixes can be placed on either side of the precision
// suffix. Darwin's <complex.h> spells the imaginary unit as 1.0iF.
ArmNumber arm_imaginary(std::string_view text) {
    auto at = text.find_first_of("iIjJ");
    if (at == std::string_view::npos || at+2 < text.size()) return {0,ARM_INVALID};
    std::string real(text);
    real.erase(at,1);
    auto v = arm_real(real);
    if (v.type != ARM_INVALID) v.type = v.type == ARM_FLOAT ? ARM_CF32 : ARM_CF64;
    return v;
}

// Keep the target representation in the low bits between operators.
// In particular a float subexpression rounds before promotion to double.
using ScalarBits = unsigned __int128;
template<class F> static F fp_value(ScalarBits v) {
    F f;
    memcpy(&f,&v,sizeof(f));
    return f;
}
template<class F> static ScalarBits fp_bits(F f) {
    ScalarBits v = 0;
    memcpy(&v,&f,sizeof(f));
    return v;
}
template<class F> static F as_real(ScalarBits v, uint32_t type) {
    if (type == ARM_DOUBLE) return F(fp_value<double>(v));
    if (type == ARM_FLOAT) return F(fp_value<float>(v));
    if (type == ARM_HALF) return F(fp_value<_Float16>(v));
    // Darwin lacks compiler-rt's direct int128-to-half conversion.
    // Every integer in half's finite range is exact in double.
    if constexpr (sizeof(F) == 2) return F((type & 1) ? double(v) : double(__int128(v)));
    else return (type & 1) ? F(v) : F(__int128(v));
}
// Host constant expressions store the components in their Darwin memory
// order. These type codes refer to complex values only in scalar contexts.
static bool complex_number(uint32_t t) { return t == ARM_CF32 || t == ARM_CF64; }
template<class F> static std::complex<F> as_complex(ScalarBits v, uint32_t t) {
    if (t == ARM_CF64) return {F(fp_value<double>(v)), F(fp_value<double>(v >> 64))};
    if (t == ARM_CF32) return {F(fp_value<float>(v)), F(fp_value<float>(v >> 32))};
    return {as_real<F>(v,t), F(0)};
}
template<class F> static ScalarBits complex_bits(std::complex<F> v) {
    return fp_bits(v.real()) | (fp_bits(v.imag()) << (8*sizeof(F)));
}
template<class F> static bool complex_binary(uint8_t op, ScalarBits& lhs, uint32_t& type,
                                              ScalarBits rhs, uint32_t other) {
    auto a = as_complex<F>(lhs,type), b = as_complex<F>(rhs,other);
    bool left = complex_number(type), right = complex_number(other);
    type = sizeof(F) == 8 ? ARM_CF64 : ARM_CF32;
    switch (op) {
        case TK_PLUS: lhs = complex_bits(!left ? a.real()+b : !right ? a+b.real() : a+b); break;
        case TK_MINUS: lhs = complex_bits(!left ? a.real()-b : !right ? a-b.real() : a-b); break;
        case TK_STAR: lhs = complex_bits(!left ? a.real()*b : !right ? a*b.real() : a*b); break;
        case TK_SLASH: lhs = complex_bits(!right ? a/b.real() : a/b); break;
        case TK_EQ: lhs = a == b; type = ARM_INT; break;
        case TK_NE: lhs = a != b; type = ARM_INT; break;
        default: return false;
    }
    return true;
}
static bool real_conversion(ScalarBits& v, uint32_t from, uint32_t to) {
    if (to == from) return true;
    if (complex_number(to)) {
        v = to == ARM_CF64 ? complex_bits(as_complex<double>(v,from)) : complex_bits(as_complex<float>(v,from));
        return true;
    }
    if (complex_number(from)) {
        if (to == ARM_BOOL) { v = as_complex<double>(v,from) != 0.0; return true; }
        from = from == ARM_CF64 ? ARM_DOUBLE : ARM_FLOAT;
        v &= (ScalarBits(1) << (arm_size(from)*8))-1;
    }
    if (!arm_fp(from) && !arm_fp(to)) return true;
    if (from >= ARM_PTR || to >= ARM_PTR) return false;
    if (to == ARM_DOUBLE) v = fp_bits(as_real<double>(v,from));
    else if (to == ARM_FLOAT) v = fp_bits(as_real<float>(v,from));
    else if (to == ARM_HALF) v = fp_bits(as_real<_Float16>(v,from));
    else if (to == ARM_BOOL) v = as_real<double>(v,from) != 0;
    else {
        double d = std::trunc(as_real<double>(v,from));
        double limit = std::ldexp(1.0,8*int(arm_size(to))-int(!(to & 1)));
        if (!(d >= ((to & 1) ? 0 : -limit) && d < limit)) return false;
        v = ScalarBits(__int128(d));
    }
    return true;
}
template<class F> static bool real_binary(uint8_t op, ScalarBits& lhs, ScalarBits rhs, uint32_t& type) {
    F a = fp_value<F>(lhs), b = fp_value<F>(rhs);
    switch (op) {
        case TK_PLUS: lhs = fp_bits(F(a+b)); return true;
        case TK_MINUS: lhs = fp_bits(F(a-b)); return true;
        case TK_STAR: lhs = fp_bits(F(a*b)); return true;
        case TK_SLASH: lhs = fp_bits(F(a/b)); return true;
        case TK_EQ: lhs = a == b; break;
        case TK_NE: lhs = a != b; break;
        case TK_LT: lhs = a < b; break;
        case TK_LE: lhs = a <= b; break;
        case TK_GT: lhs = a > b; break;
        case TK_GE: lhs = a >= b; break;
        default: return false;
    }
    type = ARM_INT;
    return true;
}

// Resolve the encoding of the entire concatenation before decoding even
// the first token. Count bytes for sizeof without creating a global object.
static uint32_t decode_string(ArmParser& p, uint32_t& type, Bytes* out = nullptr) {
    uint32_t first = p.pos;
    char prefix = 0;
    while (p.peek() == TK_STR) {
        uint32_t id = p.pos++, n = p.len[id];
        const char* s = p.src+p.off[id];
        char tag = n && s[0] != '"' ? s[0] : 0;
        if (n > 1 && tag == 'u' && s[1] == '8') tag = '8';
        uint32_t skip = tag == '8' ? 2 : tag ? 1 : 0;
        if (n < skip+2 || s[skip] != '"' || s[n-1] != '"') throw runtime_error("invalid ARM64 string");
        if (!tag) continue;
        if (prefix && prefix != tag) throw runtime_error("mixed ARM64 string encodings");
        prefix = tag;
    }
    type = arm_prefix_type(prefix,p.plain_char);
    uint32_t width = arm_size(type), length = 0;
    auto append = [&](uint32_t unit) {
        if (length+width >= (1u << 23)) throw runtime_error("ARM64 string too large");
        if (out) for (uint32_t j = 0; j < width; ++j) out->push_back(uint8_t(unit >> (8*j)));
        length += width;
    };
    for (uint32_t id = first; id < p.pos; ++id) {
        const char* s = p.src+p.off[id];
        uint32_t end = p.len[id]-1;
        for (uint32_t i = s[0] == '"' ? 1 : prefix == '8' ? 3 : 2; i < end;) {
            if (width == 1 && s[i] != '\\') {
                append(uint8_t(s[i++]));
                continue;
            }
            uint32_t c;
            bool numeric;
            if (!literal_character(s,end,i,c,numeric)) throw runtime_error("invalid ARM64 string character");
            if (numeric) {
                if (width < 4 && c >> (8*width)) throw runtime_error("ARM64 string escape out of range");
                append(c);
            } else if (width == 2 && c >= 0x10000) {
                c -= 0x10000;
                append(0xd800 | (c >> 10));
                append(0xdc00 | (c & 1023));
            } else if (width == 1 && c >= 128) {
                uint32_t shift = c < 0x800 ? 6 : c < 0x10000 ? 12 : 18;
                append((shift == 6 ? 0xc0 : shift == 12 ? 0xe0 : 0xf0) | (c >> shift));
                do {
                    shift -= 6;
                    append(0x80 | ((c >> shift) & 63));
                } while (shift);
            } else append(c);
        }
    }
    append(0);
    return length;
}

// Stage Darwin's scalar os_log descriptors from a literal. Reject
// unsupported encodings before submitting a job, including privacy modes
// whose payload layout differs from the ordinary integer representation.
void ArmUnit::log_format(const TokenStreamSoA& ts, uint32_t id, ArmPrototype& sig) const {
    ArmParser p{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
    p.pos = id+2;
    p.end = ts.d_match[id+1];
    p.plain_char = plain_char;
    if (p.end <= p.pos || p.end-p.pos >= 65535) throw runtime_error("invalid os_log call");
    sig.args[7] = p.end+1-p.pos;
    auto skip_argument = [&] {
        uint32_t start = p.pos;
        while (p.pos < p.end && p.peek() != TK_COMMA) {
            auto k = p.peek();
            if (k == TK_LPAREN || k == TK_LBRACE || k == TK_LBRACK) {
                auto end = ts.d_match[p.pos];
                if (end <= p.pos || end >= p.end) throw runtime_error("invalid os_log argument");
                p.pos = end;
            }
            ++p.pos;
        }
        if (p.pos == start) throw runtime_error("empty os_log argument");
    };
    if (sig.result == ARM_LOG_FORMAT) {
        skip_argument();
        if (!p.take(TK_COMMA)) throw runtime_error("missing os_log format");
    }
    if (p.peek() != TK_STR) throw runtime_error("expected literal os_log format");
    Bytes text;
    uint32_t type;
    decode_string(p,type,&text);
    if (arm_size(type) != 1) throw runtime_error("expected narrow os_log format");
    std::string_view format(reinterpret_cast<const char*>(text.data()),text.size()-1);
    uint32_t bytes = 2;
    while (!format.empty()) {
        auto pos = format.find('%');
        if (pos == format.npos) break;
        format.remove_prefix(pos+1);
        if (!format.empty() && format[0] == '%') { format.remove_prefix(1); continue; }
        uint32_t privacy = 0, width = 4;
        if (format.substr(0,9) == "{private}") { privacy = 1; format.remove_prefix(9); }
        else if (format.substr(0,8) == "{public}") { privacy = 2; format.remove_prefix(8); }
        if (!format.empty() && (format[0] == 'l' || format[0] == 'z')) {
            width = 8;
            format.remove_prefix(format.substr(0,2) == "ll" ? 2 : 1);
        }
        if (format.empty() || std::string_view("diouxX").find(format.front()) == format.npos ||
            sig.arity == 5 || !p.take(TK_COMMA)) throw runtime_error("unsupported os_log scalar format");
        skip_argument();
        format.remove_prefix(1);
        sig.args[sig.arity++] = uint16_t((width << 8) | privacy);
        if (privacy == 1) sig.args[5] = 1;
        bytes += width+2;
    }
    if (p.pos != p.end) throw runtime_error("unexpected os_log argument");
    sig.args[5] |= sig.arity << 8;
    sig.args[6] = uint16_t(bytes);
}

// Constant extents and enumerators are part of file-scope type layout.
// Keep their evaluation bounded, with explicit overflow checks before
// converting an element count to a byte span.
bool ArmUnit::integer_expr(ArmParser& p, uint64_t& value, unsigned minimum, unsigned depth) const {
    Constant bits;
    if (!integer_expr(p,bits,minimum,depth)) return false;
    // Bounds and enumerators require a value representable in the host
    // field. Preserve negative constants sign-extended to 64 bits.
    if (bits > UINT64_MAX && bits < Constant(INT64_MIN)) return false;
    value = uint64_t(bits);
    return true;
}

bool ArmUnit::integer_expr(ArmParser& p, Constant& value, unsigned minimum,
                           unsigned depth, uint32_t* result, bool evaluate) const {
    if (depth > 32) return false;
    using Signed = __int128;
    while (p.take(TK_EXTENSION)) {}
    auto wide = [&](uint32_t t) {
        return (t == ARM_I128 || t == ARM_U128) && records.at(t-ARM_RECORD).numeric == ARM_INTEGER_PAIR;
    };
    auto cx = [&](uint32_t t) {
        return complex_number(t) && records.at(t-ARM_RECORD).numeric == ARM_COMPLEX_PAIR;
    };
    auto scalar = [&](uint32_t t) { return t < ARM_PTR || wide(t) || cx(t); };
    auto common = [&](uint32_t a, uint32_t b) {
        if (cx(a) || cx(b)) return uint32_t(a == ARM_DOUBLE || b == ARM_DOUBLE || a == ARM_CF64 ||
                                             b == ARM_CF64 ? ARM_CF64 : ARM_CF32);
        if (wide(a) || wide(b)) return uint32_t(a == ARM_U128 || b == ARM_U128 ? ARM_U128 : ARM_I128);
        return arm_common(a,b);
    };
    auto normalize = [&](Constant v, uint32_t t) {
        if (t == ARM_BOOL) return Constant(v != 0);
        if (wide(t) || cx(t) || arm_fp(t)) return v;
        Constant sign = Constant(1) << (8*arm_size(t)-1);
        v &= 2*sign-1;
        return (t & 1) || t >= ARM_PTR ? v : (v ^ sign)-sign;
    };
    auto truth = [&](Constant v, uint32_t t) {
        if (cx(t)) return as_complex<double>(v,t) != 0.0;
        return arm_fp(t) ? as_real<double>(v,t) != 0 : v != 0;
    };
    uint32_t t = ARM_INT;
    if (p.take(TK_SIZEOF) || p.take(TK_ALIGNOF)) {
        bool alignment = p.kind[p.pos-1] == TK_ALIGNOF;
        if (!p.take(TK_LPAREN)) return false;
        if (p.peek() == TK_STR) {
            uint32_t element;
            value = decode_string(p,element);
            if (alignment) value = arm_size(element);
        } else if (p.file_objects && !p.type_at(p.pos)) {
            bool deref = p.take(TK_STAR);
            uint32_t grouped = 0;
            while (p.take(TK_LPAREN)) ++grouped;
            uint32_t arg, count, alignment_override = 0;
            if (grouped && p.type_at(p.pos)) {
                // sizeof does not need to allocate or emit the literal.
                --grouped;
                arg = arm_pointer(p,arm_specifier(p));
                uint64_t length = 0;
                if (arg == ARM_INVALID || arg == ARM_VOID || !p.take(TK_LBRACK)) return false;
                bool unsized = p.peek() == TK_RBRACK;
                if ((!unsized && !integer_expr(p,length,1,depth+1)) || !p.take(TK_RBRACK) ||
                    !p.take(TK_RPAREN) || p.peek() != TK_LBRACE) return false;
                if (unsized) length = literal_count(*p.file_objects,p,depth+1);
                uint32_t close = p.file_objects->d_match[p.pos];
                if (!length || length >= ARM_UNKNOWN_COUNT || close <= p.pos || close >= p.end) return false;
                count = uint32_t(length);
                p.pos = close+1;
            } else {
                if (p.peek() != TK_IDENT) return false;
                auto it = global_names.find({p.src+p.off[p.pos],p.len[p.pos]});
                if (it == global_names.end()) return false;
                const auto& g = globals.at(it->second);
                ++p.pos;
                arg = g.type;
                count = g.count;
                alignment_override = g.attrs.align;
            }
            // Array length macros can parenthesize the array name and
            // subscript separately, as in sizeof(((table))[0]).
            while (grouped || deref || p.peek() == TK_LBRACK || p.peek() == TK_DOT || p.peek() == TK_ARROW) {
                if (grouped && p.take(TK_RPAREN)) {
                    --grouped;
                    continue;
                }
                if (!deref && (p.peek() == TK_DOT || p.peek() == TK_ARROW)) {
                    if (p.take(TK_ARROW)) {
                        if (count) count = 0;
                        else if (arg >= ARM_PTR && !arm_record(arg) && !arm_callback(arg)) arg = arm_pointee(arg);
                        else return false;
                    } else ++p.pos;
                    if (count || !arm_record(arg) || p.peek() != TK_IDENT) return false;
                    const auto& record = records.at(arg-ARM_RECORD);
                    uint32_t i = 0;
                    while (i < record.count && !p.same(fields[record.first_field+i].name,p.pos)) ++i;
                    if (i == record.count) return false;
                    auto f = fields[record.first_field+i];
                    if (f.bits && !(f.bits & ARM_ARRAY_FIELD)) return false;
                    arg = f.type;
                    count = f.bits & ~ARM_ARRAY_FIELD;
                    alignment_override = 0;
                    ++p.pos;
                    continue;
                }
                if (!deref) {
                    if (p.peek() != TK_LBRACK) return false;
                    uint64_t index;
                    ++p.pos;
                    if (!integer_expr(p,index,1,depth+1) || !p.take(TK_RBRACK)) return false;
                }
                deref = false;
                alignment_override = 0;
                if (count) count = 0;
                else if (arm_record(arg) && !records.at(arg-ARM_RECORD).count)
                    arg = fields[records.at(arg-ARM_RECORD).first_field].type;
                else if (arg >= ARM_PTR && !arm_record(arg) && !arm_callback(arg)) arg = arm_pointee(arg);
                else return false;
            }
            if (!alignment && count == ARM_UNKNOWN_COUNT) return false;
            value = arm_record(arg) ? (alignment ? records.at(arg-ARM_RECORD).align : records.at(arg-ARM_RECORD).size)
                                    : arm_size(arg);
            if (!alignment && count) value *= count;
            if (alignment && alignment_override) value = alignment_override;
        } else {
            uint32_t spec = p.pos;
            uint32_t arg = arm_pointer(p,arm_specifier(p));
            if (arg == ARM_INVALID || arg == ARM_VOID) return false;
            value = arm_record(arg) ? (alignment ? records.at(arg-ARM_RECORD).align : records.at(arg-ARM_RECORD).size)
                                    : arm_size(arg);
            if (alignment && p.specified_align(spec,arg)) value = p.specified_align(spec,arg);
            while (p.take(TK_LBRACK)) {
                uint64_t count;
                if (!integer_expr(p,count,1,depth+1) || !count || !p.take(TK_RBRACK) ||
                    value > UINT64_MAX/count) return false;
                if (!alignment) value *= count;
            }
        }
        t = ARM_ULONG;
        if (!value || !p.take(TK_RPAREN)) return false;
    } else if (p.take(TK_BUILTIN_NAN) || p.take(TK_BUILTIN_INF)) {
        auto number = arm_special_real(p,p.pos-1);
        if (number.type == ARM_INVALID) return false;
        value = number.value;
        t = number.type;
    } else if (p.take(TK_BUILTIN_OFFSETOF)) {
        if (!p.take(TK_LPAREN)) return false;
        uint32_t type = arm_specifier(p);
        if (!p.take(TK_COMMA)) return false;
        value = 0;
        do {
            if (!arm_record(type) || p.peek() != TK_IDENT) return false;
            const auto& rec = records.at(type-ARM_RECORD);
            uint32_t field = 0;
            while (field < rec.count && !p.same(fields[rec.first_field+field].name,p.pos)) ++field;
            if (field == rec.count) return false;
            ++p.pos;
            auto f = fields[rec.first_field+field];
            if (f.bits && !(f.bits & ARM_ARRAY_FIELD)) return false;
            value += f.offset;
            type = f.type;
            if (p.take(TK_LBRACK)) {
                uint64_t index;
                if (!f.bits || !integer_expr(p,index,1,depth+1) || index > (f.bits & ~ARM_ARRAY_FIELD) ||
                    !p.take(TK_RBRACK)) return false;
                value += index*(arm_record(type) ? records.at(type-ARM_RECORD).size : arm_size(type));
            } else if (f.bits && p.peek() == TK_DOT) return false;
        } while (p.take(TK_DOT));
        if (!p.take(TK_RPAREN)) return false;
        t = ARM_ULONG;
    } else if (p.take(TK_LPAREN)) {
        if (p.type_at(p.pos)) {
            t = arm_pointer(p,arm_specifier(p));
            uint32_t from;
            if (t == ARM_INVALID || (arm_record(t) && !wide(t) && !cx(t)) || t == ARM_VOID ||
                !p.take(TK_RPAREN)) return false;
            if (cx(t) && p.take(TK_LBRACE)) {
                uint32_t fp = t == ARM_CF64 ? ARM_DOUBLE : ARM_FLOAT;
                Constant imag = 0;
                if (!integer_expr(p,value,1,depth+1,&from,evaluate) || !real_conversion(value,from,fp)) return false;
                if (p.take(TK_COMMA) && p.peek() != TK_RBRACE) {
                    if (!integer_expr(p,imag,1,depth+1,&from,evaluate) || !real_conversion(imag,from,fp)) return false;
                    p.take(TK_COMMA);
                }
                if (!p.take(TK_RBRACE)) return false;
                value |= imag << (8*arm_size(fp));
            } else if (!integer_expr(p,value,11,depth+1,&from,evaluate) ||
                       (evaluate && !real_conversion(value,from,t))) return false;
        } else if (!integer_expr(p,value,1,depth+1,&t,evaluate) || !p.take(TK_RPAREN)) return false;
    } else if (p.peek() == TK_TILDE || p.peek() == TK_MINUS || p.peek() == TK_PLUS || p.peek() == TK_BANG) {
        auto sign = p.kind[p.pos++];
        if (!integer_expr(p,value,11,depth+1,&t,evaluate) || !scalar(t)) return false;
        t = arm_promote(t);
        if (sign == TK_TILDE && arm_fp(t)) return false;
        if (cx(t)) {
            uint32_t width = t == ARM_CF64 ? 64 : 32;
            if (sign == TK_MINUS || sign == TK_TILDE) value ^= Constant(1) << (width*2-1);
            if (sign == TK_MINUS) value ^= Constant(1) << (width-1);
        } else if (sign == TK_TILDE) value = ~value;
        else if (sign == TK_MINUS) {
            if (arm_fp(t)) value ^= Constant(1) << (8*arm_size(t)-1);
            else value = 0-value;
        }
        if (sign == TK_BANG) { value = !truth(value,t); t = ARM_INT; }
    } else if (p.peek() == TK_IDENT) {
        std::string_view key(p.src+p.off[p.pos],p.len[p.pos]);
        auto it = enumerators.find(key);
        if (it != enumerators.end()) {
            value = it->second;
            if (value > 0x7fffffffu && value <= 0xffffffffu) t = ARM_UINT;
        } else {
            // Clang permits an earlier constant scalar in a static
            // initializer. Use its converted value, including signedness.
            auto found = global_names.find(key);
            if (found == global_names.end()) return false;
            auto& g = globals.at(found->second);
            if (g.section != MachImage::constants || !g.initialized || g.attrs.tls ||
                g.count || g.type >= ARM_PTR || !g.addresses.empty() ||
                g.bytes.size() != arm_size(g.type) || g.bytes.size() > sizeof(value)) return false;
            value = 0;
            memcpy(&value,g.bytes.data(),g.bytes.size());
            t = g.type;
        }
        ++p.pos;
    } else {
        if (p.peek() != TK_INT && p.peek() != TK_CHAR && p.peek() != TK_FLOAT && p.peek() != PENDING_LITERAL)
            return false;
        uint32_t id = p.pos++;
        auto literal = arm_number(p.src+p.off[id], p.len[id],p.plain_char);
        if (literal.type == ARM_INVALID) literal = arm_real({p.src+p.off[id],p.len[id]});
        if (literal.type == ARM_INVALID && records.size() >= 4 && records[2].numeric == ARM_COMPLEX_PAIR)
            literal = arm_imaginary({p.src+p.off[id],p.len[id]});
        if (literal.type == ARM_INVALID) return false;
        value = literal.value;
        t = literal.type;
        if (cx(t)) value <<= t == ARM_CF64 ? 64 : 32;
    }
    value = normalize(value,t);
    auto rank = [&](uint8_t op) {
        if (op == TK_LOR) return 1u;
        if (op == TK_LAND) return 2u;
        auto prec = p.precedence(op);
        return prec && prec <= 8 ? prec+2 : 0u;
    };
    while (rank(p.peek()) >= minimum) {
        auto op = p.kind[p.pos++];
        Constant rhs;
        uint32_t other;
        // Parse unselected operands for their types without executing
        // out-of-range shifts or a division by zero.
        bool right = evaluate && !(op == TK_LAND && !truth(value,t)) && !(op == TK_LOR && truth(value,t));
        if (!integer_expr(p,rhs,rank(op)+1,depth+1,&other,right) ||
            !scalar(t) || !scalar(other)) return false;
        if (op == TK_LAND || op == TK_LOR) {
            value = op == TK_LAND ? truth(value,t) && truth(rhs,other) : truth(value,t) || truth(rhs,other);
            t = ARM_INT;
            continue;
        }
        bool shift = op == TK_SHL || op == TK_SHR;
        if (cx(t) || cx(other)) {
            if (!(common(t,other) == ARM_CF64 ? complex_binary<double>(op,value,t,rhs,other) :
                                               complex_binary<float>(op,value,t,rhs,other))) return false;
            continue;
        }
        if (arm_fp(t) || arm_fp(other)) {
            uint32_t from = t;
            t = arm_common(t,other);
            if (!real_conversion(value,from,t) || !real_conversion(rhs,other,t)) return false;
            if (!(t == ARM_DOUBLE ? real_binary<double>(op,value,rhs,t) :
                  t == ARM_FLOAT ? real_binary<float>(op,value,rhs,t) : real_binary<_Float16>(op,value,rhs,t)))
                return false;
            continue;
        }
        t = shift ? arm_promote(t) : common(t,other);
        value = normalize(value,t);
        if (!shift) rhs = normalize(rhs,t);
        if (!evaluate) rhs = 1;
        uint32_t width = wide(t) ? 128u : 8*arm_size(t);
        if (shift && rhs >= width) return false;
        bool uns = t & 1;
        switch (op) {
            case TK_PLUS: value += rhs; break;
            case TK_MINUS: value -= rhs; break;
            case TK_STAR: value *= rhs; break;
            case TK_SLASH: case TK_PERCENT:
                if (!rhs || (!uns && value == (Constant(0)-(Constant(1) << (width-1))) && rhs == ~Constant(0))) return false;
                if (uns) value = op == TK_SLASH ? value/rhs : value%rhs;
                else value = op == TK_SLASH ? Signed(value)/Signed(rhs) : Signed(value)%Signed(rhs);
                break;
            case TK_SHL: value <<= rhs; break;
            case TK_SHR: value = uns ? value >> rhs : Constant(Signed(value) >> rhs); break;
            case TK_AMP: value &= rhs; break;
            case TK_PIPE: value |= rhs; break;
            case TK_CARET: value ^= rhs; break;
            case TK_EQ: value = value == rhs; t = ARM_INT; break;
            case TK_NE: value = value != rhs; t = ARM_INT; break;
            case TK_LT: value = uns ? value < rhs : Signed(value) < Signed(rhs); t = ARM_INT; break;
            case TK_LE: value = uns ? value <= rhs : Signed(value) <= Signed(rhs); t = ARM_INT; break;
            case TK_GT: value = uns ? value > rhs : Signed(value) > Signed(rhs); t = ARM_INT; break;
            case TK_GE: value = uns ? value >= rhs : Signed(value) >= Signed(rhs); t = ARM_INT; break;
            default: return false;
        }
        value = normalize(value,t);
    }
    if (minimum == 1 && p.take(TK_QUEST)) {
        Constant yes, no;
        uint32_t a, b;
        bool select = truth(value,t);
        if (!integer_expr(p,yes,1,depth+1,&a,evaluate && select) || !p.take(TK_COLON) ||
            !integer_expr(p,no,1,depth+1,&b,evaluate && !select) || !scalar(a) || !scalar(b)) return false;
        t = common(a,b);
        value = select ? yes : no;
        if (!real_conversion(value,select ? a : b,t)) return false;
        value = normalize(value,t);
    }
    if (!result && (arm_fp(t) || cx(t))) return false;
    if (result) *result = t;
    return true;
}

void ArmUnit::enumeration(const TokenStreamSoA& ts, uint32_t first, uint32_t end, bool alias) {
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.plain_char = plain_char;
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    p.pos = first+1;
    p.end = end;
    bool named = p.take(TK_IDENT);
    uint32_t underlying = ARM_INT;
    if (p.take(TK_COLON)) {
        underlying = arm_specifier(p);
        if (underlying >= ARM_VOID) return;
    }
    auto spelling = [&](uint32_t id) { return std::string_view(p.src+p.off[id], p.len[id]); };
    if (p.take(TK_LBRACE)) {
        // Each enumerator is visible to the expressions that follow it.
        // Roll back partial additions for unsupported header declarations.
        std::vector<std::string_view> added;
        uint64_t value = 0;
        bool nonnegative = true;
        do {
            if (p.peek() != TK_IDENT) break;
            auto name = spelling(p.pos++);
            while (p.peek() == TK_ATTRIBUTE && p.pos+4 < end && p.kind[p.pos+1] == TK_LPAREN &&
                   ts.d_match[p.pos+1] > p.pos && ts.d_match[p.pos+1] < end &&
                   (spelling(p.pos+3) == "availability" || spelling(p.pos+3) == "deprecated" ||
                    spelling(p.pos+3) == "swift_private"))
                p.pos = ts.d_match[p.pos+1]+1;
            if ((p.take(TK_ASSIGN) && !integer_expr(p,value)) ||
                (value > 0xffffffffu && value < 0xffffffff80000000ull)) {
                for (auto key : added) enumerators.erase(key);
                return;
            }
            nonnegative &= value <= 0xffffffffu;
            if (!enumerators.emplace(name,value++).second)
                throw runtime_error("duplicate ARM64 enumerator");
            added.push_back(name);
        } while (p.take(TK_COMMA) && p.peek() != TK_RBRACE);
        if (!p.take(TK_RBRACE)) {
            for (auto key : added) enumerators.erase(key);
            return;
        }
        if (named && nonnegative) unsigned_enums.insert(spelling(first+1));
    }
    if (alias && p.peek() == TK_IDENT) {
        auto id = p.pos++;
        ArmAttributes meta;
        while (p.peek() == TK_ATTRIBUTE) p.pos = meta.parse(ts,p.pos,end,*this);
        if (p.pos == end && !meta.unsupported && !meta.descriptor && meta.section.empty() && meta.alias.empty())
            aliases.emplace(spelling(id),ArmAlias{underlying,id,meta.align});
    }
}

// Only instantiate layouts referenced by the translation unit. Darwin
// system headers contain many opaque and target-specific record types.
uint32_t ArmUnit::record_type(const TokenStreamSoA& ts, uint32_t id) {
    auto key = std::string_view(ts.d_src+ts.d_off[id], ts.d_len[id]);
    bool tagged = id && (ts.d_kind[id-1] == TK_STRUCT || ts.d_kind[id-1] == TK_UNION);
    auto& lookup = tagged ? layouts : alias_records;
    auto decl = lookup.find(key);
    if (decl == lookup.end()) {
        auto it = tags.find(key);
        if (tagged && it != tags.end() && it->second.declared <= id) return it->second.type;
        return ARM_INVALID;
    }
    auto& range = sources.at(decl->second);
    if (tagged && ts.d_kind[id-1] != ts.d_kind[range.first]) return ARM_INVALID;
    if (id < range.end) {
        auto it = tags.find(key);
        return tagged && it != tags.end() && it->second.declared < id ? it->second.type : uint32_t(ARM_INVALID);
    }
    auto type = build_layout(ts,range);
    if (!tagged && type != ARM_INVALID) aliases.emplace(key, ArmAlias{type, range.end-1});
    return type;
}

uint32_t ArmUnit::row_type(ArmParser& p, uint32_t type, unsigned depth, bool allow_incomplete, bool variable) {
    // Intern row layouts. An array row has no named fields, and
    // decays to its element pointer only after the outer subscript.
    uint64_t columns = 0;
    bool incomplete = allow_incomplete && p.peek() == TK_RBRACK;
    if (depth >= 16) return ARM_INVALID;
    uint32_t first = p.pos;
    if (incomplete || integer_expr(p,columns)) {
        if ((!incomplete && !columns) || !p.take(TK_RBRACK)) return ARM_INVALID;
        variable = false;
    } else if (variable) {
        // Only the element layout is interned. Each declarator evaluates
        // its own stride. The parameter parser also permits [*] prototypes.
        p.pos = first;
        columns = 0;
        if (p.peek() == TK_STAR && p.pos+1 < p.end && p.kind[p.pos+1] == TK_RBRACK) p.pos += 2;
        else if (p.peek() == TK_RBRACK || !p.parameter_bound()) return ARM_INVALID;
        incomplete = true;
    } else return ARM_INVALID;
    if (p.take(TK_LBRACK)) {
        if (variable) return ARM_INVALID;
        type = row_type(p,type,depth+1);
    }
    if (type == ARM_INVALID) return ARM_INVALID;
    uint32_t size = arm_record(type) ? records.at(type-ARM_RECORD).size : arm_size(type);
    if (!size || columns > ARM_LAYOUT_LIMIT/size) return ARM_INVALID;
    uint32_t bits = ARM_ARRAY_FIELD | (incomplete ? ARM_UNKNOWN_COUNT : uint32_t(columns));
    size_t i = 0;
    for (; i < records.size(); ++i) {
        auto& r = records[i];
        if (!r.count && (r.numeric == ARM_VARIABLE_ROW) == variable &&
            fields[r.first_field].type == type && fields[r.first_field].bits == bits) break;
    }
    if (i == records.size()) {
        if (i >= ARM_RECORD_LIMIT) throw runtime_error("ARM64 record limit exceeded");
        ArmRecord row{};
        if (variable) row.numeric = ARM_VARIABLE_ROW;
        row.size = uint32_t(columns)*size;
        row.align = arm_record(type) ? records.at(type-ARM_RECORD).align : size;
        row.first_field = fields.size();
        fields.push_back({0,type,0,bits});
        uint32_t scalar = arm_record(type) ? records[type-ARM_RECORD].hfa : type;
        if (!incomplete && (arm_fp(scalar) || scalar >= ARM_DREG) && row.size <= 4*arm_hfa_width(scalar)) row.hfa = scalar;
        records.push_back(row);
    }
    return ARM_RECORD+uint32_t(i);
}

uint32_t ArmUnit::build_layout(const TokenStreamSoA& ts, Tag& range, unsigned depth, uint32_t reserved) {
    if (range.type != ARM_INVALID) return range.type;
    if (depth >= 32) return ARM_INVALID;
    if (ts.d_kind[range.open-1] == TK_IDENT && sources.count(range.first)) {
        uint32_t id = range.open-1;
        reserve_tag(ts,id);
        auto prior = opaque.find({ts.d_src+ts.d_off[id],ts.d_len[id]});
        if (prior != opaque.end()) reserved = prior->second;
    }
    if (records.size() >= ARM_RECORD_LIMIT && reserved == UINT32_MAX) return ARM_INVALID;
    bool overlay = ts.d_kind[range.first] == TK_UNION;
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.plain_char = plain_char;
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    p.pos = range.open+1;
    p.end = range.end;
    p.file_objects = &ts;
    ArmRecord rec{};
    // Children may be interned recursively. Append our contiguous
    // fields only after all nested declarations have been parsed.
    ArmField members[ARM_FIELDS];
    uint32_t pending[ARM_FIELDS] = {};
    rec.align = 1;
    uint32_t cursor = 0, extent = 0;
    bool homogeneous = true;
    uint32_t scalar = ARM_INVALID;
    while (p.peek() != TK_RBRACE) {
        uint32_t base = ARM_INVALID;
        while (p.peek() == TK_ATTRIBUTE) {
            ArmAttributes attrs;
            p.pos = attrs.parse(ts,p.pos,p.end,*this);
            if (attrs.unsupported || attrs.align || attrs.descriptor || !attrs.section.empty() ||
                !attrs.alias.empty()) return ARM_INVALID;
        }
        while (arm_qualifier(p.peek())) ++p.pos;
        uint32_t spec = p.pos;
        bool tagged = p.peek() == TK_STRUCT || p.peek() == TK_UNION;
        uint32_t open = p.pos+1;
        if (open < p.end && p.kind[open] == TK_IDENT) ++open;
        if (p.peek() == TK_ENUM && p.pos+1 < p.end && p.kind[p.pos+1] == TK_LBRACE) {
            uint32_t close = ts.d_match[p.pos+1];
            if (close <= p.pos+1 || close >= p.end) return ARM_INVALID;
            base = ARM_INT;
            p.pos = close+1;
        } else if (tagged && open < p.end && p.kind[open] == TK_LBRACE) {
            auto end = ts.d_match[open]+1;
            if (end <= open || end >= p.end) return ARM_INVALID;
            Tag nested{p.pos,open,end,range.pack,UINT32_MAX};
            auto found = sources.find(p.pos);
            base = build_layout(ts,found == sources.end() ? nested : found->second,depth+1);
            p.pos = end;
        } else if (tagged && p.pos+2 < p.end && p.kind[p.pos+1] == TK_IDENT) {
            base = record_type(ts, p.pos+1);
            if (base == ARM_INVALID && p.kind[p.pos+2] == TK_STAR) base = ARM_VOID;
            p.pos += 2;
        } else {
            if (p.peek() == TK_IDENT) record_type(ts, p.pos);
            base = arm_specifier(p);
        }
        if (base == ARM_INVALID) return ARM_INVALID;
        ArmAttributes member;
        while (p.peek() == TK_ATTRIBUTE) {
            p.pos = member.parse(ts,p.pos,p.end,*this);
            if (member.unsupported || member.descriptor || !member.section.empty() ||
                !member.alias.empty() || member.align > 16) return ARM_INVALID;
        }
        if (tagged && open == spec+1 && p.peek() == TK_SEMI && arm_record(base)) {
            // An unnamed struct or union introduces its fields into this
            // scope, while occupying its own complete, aligned storage.
            const auto& nested = records[base-ARM_RECORD];
            if (!nested.count || nested.count > ARM_FIELDS-rec.count) return ARM_INVALID;
            auto alignment = nested.align;
            if (range.pack) alignment = std::min(alignment,range.pack);
            uint32_t unit = alignment*8;
            cursor = overlay ? 0 : (cursor+unit-1) & ~(unit-1);
            for (uint32_t n = 0; n < nested.count; ++n) {
                auto f = fields[nested.first_field+n];
                for (uint32_t i = 0; i < rec.count; ++i)
                    if (p.same(f.name,members[i].name)) return ARM_INVALID;
                f.offset += cursor/8;
                if (p.kind[spec] == TK_UNION) f.alternatives = nested.count-n-1;
                members[rec.count++] = f;
            }
            if (rec.count == nested.count) scalar = nested.hfa;
            if (!nested.hfa || scalar != nested.hfa) homogeneous = false;
            rec.align = std::max(rec.align,alignment);
            cursor += nested.size*8;
            if (cursor > 8u*ARM_LAYOUT_LIMIT) return ARM_INVALID;
            extent = std::max(extent,cursor);
            ++p.pos;
            continue;
        }
        do {
            uint32_t type = arm_pointer(p,base);
            if (type == ARM_INVALID) return ARM_INVALID;
            bool callback = p.peek() == TK_LPAREN;
            uint32_t name, grouped_end = 0;
            if (callback && p.pos+5 < p.end && p.kind[p.pos+1] == TK_CARET &&
                p.kind[p.pos+2] == TK_IDENT && p.kind[p.pos+3] == TK_RPAREN && p.kind[p.pos+4] == TK_LPAREN) {
                // A Darwin block field has pointer layout, but cannot be
                // invoked through the C function pointer calling convention.
                name = p.pos+2;
                auto close = ts.d_match[p.pos+4];
                if (close <= p.pos+4 || close >= p.end) return ARM_INVALID;
                p.pos = close+1;
                type = ARM_PTR+ARM_VOID;
            } else if (callback) {
                // Callback parameter lists may be the first use of a typedef.
                for (uint32_t k = p.pos; k < p.end && p.kind[k] != TK_SEMI; ++k)
                    if (p.kind[k] == TK_IDENT && alias_records.count({p.src+p.off[k],p.len[k]}))
                        record_type(ts,k);
                ArmEmitter<ArmFlowCode> signature{p.src,p.kind,p.off,p.len,nullptr};
                signature.plain_char = plain_char;
                signature.host_aliases = &aliases;
                signature.host_tags = &tags;
                signature.pos = p.pos;
                signature.end = p.end;
                type = callback_object(signature,type,name,0,nullptr,&ts);
                if (type == ARM_INVALID || name == UINT32_MAX) return ARM_INVALID;
                p.pos = signature.pos;
                // In (*slots[N])[M] the inner [N] binds to the field
                // name. The outer [M] was consumed as the pointee type.
                if (name+1 < p.pos && p.kind[name+1] == TK_LBRACK) {
                    grouped_end = p.pos;
                    p.pos = name+1;
                }
            } else name = p.peek() == TK_IDENT ? p.pos++ : UINT32_MAX;
            if (type == ARM_VOID) return ARM_INVALID;
            uint32_t size = arm_record(type) ? records[type-ARM_RECORD].size : arm_size(type);
            uint32_t align = arm_record(type) ? records[type-ARM_RECORD].align : size;
            if (p.specified_align(spec,type)) align = p.specified_align(spec,type);
            if (!size || !align) return ARM_INVALID;
            if (range.pack && range.pack < align) align = range.pack;
            align = std::max(align,member.align);
            uint32_t unit = 8*align;
            if (overlay) cursor = 0;
            uint32_t bits = 0, offset = 0;
            if (arm_record(type) && !records[type-ARM_RECORD].count && p.peek() != TK_LBRACK) {
                auto field = fields[records[type-ARM_RECORD].first_field];
                bits = field.bits;
                type = field.type;
            }
            if (p.peek() == TK_LBRACK && p.pos+1 < p.end && p.kind[p.pos+1] == TK_RBRACK) {
                p.pos += 2;
                if (overlay || !rec.count || name == UINT32_MAX || p.pos+2 != range.end ||
                    p.peek() != TK_SEMI) return ARM_INVALID;
                cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/8;
                bits = ARM_ARRAY_FIELD | ARM_UNKNOWN_COUNT;
                homogeneous = false;
            } else if (p.take(TK_LBRACK)) {
                uint64_t elements;
                uint32_t close = ts.d_match[p.pos-1];
                for (uint32_t k = p.pos; k < close && k < p.end; ++k)
                    if (p.kind[k] == TK_IDENT) record_type(ts,k);
                if (!integer_expr(p, elements) || !p.take(TK_RBRACK) || !elements ||
                    elements > ARM_LAYOUT_LIMIT/size || name == UINT32_MAX) return ARM_INVALID;
                if (p.take(TK_LBRACK)) {
                    type = row_type(p,type);
                    if (type == ARM_INVALID) return ARM_INVALID;
                    size = records[type-ARM_RECORD].size;
                    if (elements > ARM_LAYOUT_LIMIT/size) return ARM_INVALID;
                }
                cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/8;
                cursor += uint32_t(elements)*size*8;
                bits = ARM_ARRAY_FIELD | uint32_t(elements);
            } else if (p.take(TK_COLON)) {
                // The sign of a narrow enum bit-field follows the compatible
                // integer type of the enumeration, even for values above 127.
                if (p.kind[spec] == TK_ENUM && p.kind[spec+1] == TK_IDENT &&
                    unsigned_enums.count({p.src+p.off[spec+1],p.len[spec+1]})) type = ARM_UINT;
                if (size != align || type >= ARM_PTR || arm_fp(type) ||
                    (p.peek() != TK_INT && p.peek() != PENDING_LITERAL)) return ARM_INVALID;
                auto width = arm_number(p.src+p.off[p.pos], p.len[p.pos]);
                ++p.pos;
                if (width.type == ARM_INVALID || width.value > unit ||
                    (!width.value && name != UINT32_MAX)) return ARM_INVALID;
                if (!width.value || cursor%unit + width.value > unit)
                    cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/unit*size;
                bits = (uint32_t(width.value) << 8) | (cursor%unit);
                cursor += width.value;
                homogeneous = false;
            } else {
                if (name == UINT32_MAX) return ARM_INVALID;
                cursor = (cursor+unit-1) & ~(unit-1);
                offset = cursor/8;
                cursor += size*8;
            }
            if (grouped_end) {
                if (p.peek() != TK_RPAREN || p.pos >= grouped_end) return ARM_INVALID;
                p.pos = grouped_end;
            }
            while (callback && p.peek() == TK_ATTRIBUTE) {
                ArmAttributes trailing;
                p.pos = trailing.parse(ts,p.pos,p.end,*this);
                if (trailing.unsupported || trailing.align || trailing.descriptor ||
                    !trailing.alias.empty() || !trailing.section.empty()) return ARM_INVALID;
            }
            if (cursor > 8u*ARM_LAYOUT_LIMIT) return ARM_INVALID;
            extent = std::max(extent, cursor);
            if (name == UINT32_MAX) continue;
            if (rec.count == ARM_FIELDS) return ARM_INVALID;
            for (uint32_t i = 0; i < rec.count; ++i)
                if (p.same(name, members[i].name)) return ARM_INVALID;
            rec.align = std::max(rec.align, align);
            // The ABI flattens nested homogeneous records and arrays and
            // uses the largest member for an all-FP union.
            uint32_t element = arm_record(type) ? records[type-ARM_RECORD].hfa : type;
            if (!rec.count) scalar = element;
            if ((!arm_fp(element) && element < ARM_DREG) || element != scalar) homogeneous = false;
            if (!callback && base == ARM_VOID && (tagged || p.kind[spec] == TK_IDENT))
                pending[rec.count] = spec + uint32_t(tagged);
            members[rec.count++] = {name, type, offset, bits};
        } while (p.take(TK_COMMA));
        if (!p.take(TK_SEMI)) return ARM_INVALID;
    }
    if (!rec.count || !p.take(TK_RBRACE) || p.pos != range.end) return ARM_INVALID;
    if (overlay)
        for (uint32_t i = 0; i < rec.count; ++i) members[i].alternatives = rec.count-i-1;
    rec.size = ((extent+7)/8+rec.align-1) & ~(rec.align-1);
    if (rec.size > ARM_LAYOUT_LIMIT) return ARM_INVALID;
    if (homogeneous && rec.size <= 4*arm_hfa_width(scalar)) rec.hfa = scalar;
    rec.first_field = fields.size();
    fields.insert(fields.end(),members,members+rec.count);
    uint32_t index;
    if (reserved == UINT32_MAX) {
        if (records.size() >= ARM_RECORD_LIMIT) return ARM_INVALID;
        index = records.size();
        records.push_back(rec);
    } else {
        index = reserved;
        records[index] = rec;
    }
    range.type = ARM_RECORD+index;
    for (uint32_t i = 0; i < rec.count; ++i)
        if (pending[i]) incomplete.push_back({index,i,pending[i]});
    auto bind = [&](ArmAliases& names, uint32_t token) {
        std::string_view name(ts.d_src+ts.d_off[token], ts.d_len[token]);
        auto r = names.emplace(name, ArmAlias{range.type, token});
        if (!r.second && r.first->second.type != range.type)
            throw runtime_error("conflicting ARM64 type " + std::string(name));
    };
    if (ts.d_kind[range.open-1] == TK_IDENT) bind(tags, range.open-1);
    if (range.alias != UINT32_MAX) bind(aliases, range.alias);
    return range.type;
}

static Bytes string_bytes(ArmParser& p, uint32_t element, uint32_t count = 0) {
    Bytes bytes;
    uint32_t type;
    decode_string(p,type,&bytes);
    uint32_t width = arm_size(type);
    if (width != arm_size(element)) throw runtime_error("incompatible ARM64 string initializer");
    if (count && bytes.size()/width == count+1) bytes.resize(bytes.size()-width);
    return bytes;
}

uint32_t ArmUnit::file_assembly(const TokenStreamSoA& ts, uint32_t i, uint32_t end) {
    if (i+3 >= end || ts.d_kind[i+1] != TK_LPAREN || ts.d_kind[i+2] != TK_STR)
        throw runtime_error("expected file-scope ARM64 assembly string");
    i += 2;
    ArmParser p{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
    p.pos = i;
    p.end = end;
    auto bytes = string_bytes(p,ARM_CHAR);
    i = p.pos;
    if (i+1 >= end || ts.d_kind[i] != TK_RPAREN || ts.d_kind[i+1] != TK_SEMI ||
        memchr(bytes.data(),0,bytes.size()-1)) throw runtime_error("invalid ARM64 file assembly");
    assembly.append(reinterpret_cast<const char*>(bytes.data()),bytes.size()-1);
    assembly.push_back('\n');
    return i+1;
}

uint32_t ArmUnit::string_literal(const TokenStreamSoA& ts, uint32_t& pos, uint32_t end) {
    uint32_t index = globals.size();
    Global g{};
    g.name = ".str." + std::to_string(index);
    ArmParser p{ts.d_src,ts.d_kind,ts.d_off,ts.d_len,nullptr};
    p.pos = pos;
    p.end = end;
    p.plain_char = plain_char;
    decode_string(p,g.type,&g.bytes);
    pos = p.pos;
    g.count = g.bytes.size()/arm_size(g.type);
    g.section = MachImage::constants;
    g.local = g.initialized = true;
    globals.push_back(std::move(g));
    return index;
}

// Infer an unsized literal's extent before allocating its anonymous object.
// Nested argument lists and aggregate elements occupy a single array slot.
uint32_t ArmUnit::literal_count(const TokenStreamSoA& ts, ArmParser q, unsigned depth) const {
    if (!q.take(TK_LBRACE)) return 0;
    uint64_t count = 0, next = 0;
    while (q.pos < q.end && q.peek() != TK_RBRACE) {
        if (q.take(TK_LBRACK)) {
            if (!integer_expr(q,next,1,depth+1)) return 0;
            if (q.take(TK_ELLIPSIS) && !integer_expr(q,next,1,depth+1)) return 0;
            if (!q.take(TK_RBRACK) || !q.take(TK_ASSIGN)) return 0;
        }
        if (next >= ARM_UNKNOWN_COUNT-1) return 0;
        count = std::max(count,++next);
        while (q.pos < q.end && q.peek() != TK_COMMA && q.peek() != TK_RBRACE) {
            if (q.peek() == TK_LPAREN || q.peek() == TK_LBRACK || q.peek() == TK_LBRACE) {
                uint32_t close = ts.d_match[q.pos];
                if (close <= q.pos || close >= q.end) return 0;
                q.pos = close;
            }
            ++q.pos;
        }
        if (!q.take(TK_COMMA)) break;
    }
    return uint32_t(count);
}

// File-scope objects are laid out once per translation unit. Keep references
// as object indices until tentative definitions and imports have been resolved.
void ArmUnit::variable(const TokenStreamSoA& ts, uint32_t start, uint32_t end, bool local, bool ext, bool block,
                       uint32_t type, uint32_t past, ArmAttributes attrs) {
    ArmParser p{ts.d_src, ts.d_kind, ts.d_off, ts.d_len, nullptr};
    p.plain_char = plain_char;
    p.host_aliases = &aliases;
    p.host_tags = &tags;
    for (uint32_t k = start; k < end && ts.d_kind[k] != TK_ASSIGN; ++k) {
        if (ts.d_kind[k] == TK_IDENT) record_type(ts, k);
    }
    // A layout may be used for the first time in a constant expression.
    for (uint32_t k = start; k+2 < end; ++k) {
        if ((ts.d_kind[k] == TK_BUILTIN_OFFSETOF || ts.d_kind[k] == TK_SIZEOF ||
             ts.d_kind[k] == TK_ALIGNOF) && ts.d_kind[k+1] == TK_LPAREN) {
            uint32_t t = k+2;
            while (t < end && arm_qualifier(ts.d_kind[t])) ++t;
            if (t < end && (ts.d_kind[t] == TK_STRUCT || ts.d_kind[t] == TK_UNION)) ++t;
            if (t < end && ts.d_kind[t] == TK_IDENT) record_type(ts,t);
        }
    }
    p.file_objects = &ts;
    p.pos = past ? past : start;
    p.end = end;
    uint32_t base = past ? type : arm_specifier(p);
    if ((base & ARM_FN_TYPE) && !block && p.peek() == TK_IDENT && p.pos+2 == end) {
        auto key = std::string_view(p.src+p.off[p.pos],p.len[p.pos]);
        auto sig = callbacks.at((base & ~ARM_FN_TYPE)-ARM_CALLBACK);
        auto entry = symbols.emplace(key,ArmSignature{sig,p.pos,UINT32_MAX,local});
        if (global_names.count(key) || aliases.count(key) ||
            (!entry.second && callback_type(entry.first->second.type) != (base & ~ARM_FN_TYPE)))
            throw runtime_error("conflicting ARM64 function type declaration");
        return;
    }
    bool immutable = attrs.read_only;
    for (uint32_t k = start; k < p.pos; ++k) immutable |= p.kind[k] == TK_CONST;
    do {
        Global g{};
        g.local = local;
        g.attrs = attrs;
        while (p.peek() == TK_ATTRIBUTE) p.pos = g.attrs.parse(ts,p.pos,p.end,*this);
        g.type = arm_pointer(p, base);
        while (p.peek() == TK_ATTRIBUTE) p.pos = g.attrs.parse(ts,p.pos,p.end,*this);
        bool grouped = p.peek() == TK_LPAREN;
        uint32_t id = UINT32_MAX, grouped_end = 0;
        if (grouped && p.pos+1 < p.end && p.kind[p.pos+1] == TK_STAR && g.type != ARM_INVALID) {
            ArmEmitter<ArmFlowCode> decl{p.src,p.kind,p.off,p.len,nullptr};
            decl.plain_char = plain_char;
            decl.host_aliases = &aliases;
            decl.host_tags = &tags;
            decl.pos = p.pos;
            decl.end = p.end;
            g.type = callback_object(decl,g.type,id,0,nullptr,&ts);
            p.pos = decl.pos;
            grouped = false;
            if (id != UINT32_MAX && id+1 < p.pos && p.kind[id+1] == TK_LBRACK) {
                // Replay the dimensions inside (*name[...]) with the
                // completed pointer type, including arrays of row pointers.
                grouped_end = p.pos;
                p.pos = id+1;
            }
        } else {
            if (grouped) ++p.pos;
            if (p.peek() == TK_IDENT) id = p.pos++;
        }
        if (g.type == ARM_INVALID || g.type == ARM_VOID || id == UINT32_MAX)
            throw runtime_error("unsupported ARM64 object declaration at byte " + std::to_string(p.off[start]));
        auto spelling = [&](uint32_t id) { return std::string_view(p.src+p.off[id], p.len[id]); };
        auto key = spelling(id);
        g.name = key;
        if (!block && (symbols.count(key) || aliases.count(key))) throw runtime_error("conflicting declarations of " + g.name);
        while (ext && p.peek() == TK_ATTRIBUTE) {
            auto next = g.attrs.parse(ts,p.pos,p.end,*this);
            if (g.attrs.unsupported || g.attrs.descriptor || !g.attrs.alias.empty() ||
                !g.attrs.section.empty() || g.attrs.lifetime.active())
                throw runtime_error("unsupported ARM64 import attribute at byte " + std::to_string(p.off[p.pos]));
            p.pos = next;
        }
        bool array = p.take(TK_LBRACK);
        if (!array && arm_record(g.type) && !records[g.type-ARM_RECORD].count) {
            auto f = fields[records[g.type-ARM_RECORD].first_field];
            if (!f.bits) throw runtime_error("incomplete ARM64 object " + g.name);
            g.count = f.bits & ~ARM_ARRAY_FIELD;
            g.type = f.type;
            array = true;
        } else if (array) {
            if (p.peek() != TK_RBRACK) {
                uint64_t count;
                if (!integer_expr(p,count) || !count || count >= ARM_UNKNOWN_COUNT) throw runtime_error("invalid ARM64 array bound");
                g.count = uint32_t(count);
            }
            if (!p.take(TK_RBRACK)) throw runtime_error("expected ] after ARM64 array bound");
        }
        if (array && p.take(TK_LBRACK)) {
            g.type = row_type(p,g.type);
            if (g.type == ARM_INVALID) throw runtime_error("invalid ARM64 array row");
        }
        if (grouped_end) {
            if (p.peek() != TK_RPAREN || p.pos >= grouped_end) throw runtime_error("invalid ARM64 array declarator");
            p.pos = grouped_end;
        }
        if (grouped && !p.take(TK_RPAREN)) throw runtime_error("invalid ARM64 grouped declarator");
        if (!past && !g.attrs.align) g.attrs.align = p.specified_align(start,g.type);
        while (p.peek() == TK_ATTRIBUTE) p.pos = g.attrs.parse(ts,p.pos,p.end,*this);
        if (g.attrs.unsupported || g.attrs.lifetime.active() || !g.attrs.alias.empty() || (g.attrs.tls && !g.attrs.section.empty()))
            throw runtime_error("unsupported ARM64 object attribute on " + g.name);
        bool record = arm_record(g.type);
        uint32_t stride = record ? records.at(g.type-ARM_RECORD).size : arm_size(g.type);
        g.initialized = p.take(TK_ASSIGN);
        g.section = ext ? MachImage::undefined : MachImage::bss;
        if (g.initialized) {
            // The name already has scope in its own initializer. Reserve
            // a stable relocation target even if string literals follow.
            if (!block && global_names.emplace(key,uint32_t(globals.size())).second) {
                globals.push_back(g);
                auto& pending = globals.back();
                pending.initialized = false;
                if (array && !g.count) pending.count = ARM_UNKNOWN_COUNT;
            }
            g.section = immutable && (g.type < ARM_PTR || record) ? MachImage::constants : MachImage::data;
            auto element_size = [&](uint32_t t) {
                return arm_record(t) ? records.at(t-ARM_RECORD).size : arm_size(t);
            };
            auto scalar = [&](auto& init, Global& g, uint32_t type, uint32_t at) -> uint64_t {
                type = arm_unqualified(type);
                uint64_t value = 0;
                // A file-scope array literal decays to a pointer to a
                // distinct static object. Use the regular initializer for
                // its elements, including nested pointer relocations.
                if (!block && type >= ARM_PTR && !arm_callback(type) &&
                    (p.peek() == TK_LPAREN || p.peek() == TK_AMP)) {
                    auto saved = p.pos;
                    bool address = p.take(TK_AMP);
                    while (p.pos+1 < p.end && p.peek() == TK_LPAREN && p.kind[p.pos+1] == TK_LPAREN)
                        ++p.pos;
                    uint32_t groups = p.pos-saved-uint32_t(address);
                    if (p.peek() == TK_LPAREN) {
                        uint32_t spec = p.pos+1;
                        while (spec < p.end && arm_qualifier(p.kind[spec])) ++spec;
                        if (spec < p.end && (p.kind[spec] == TK_STRUCT || p.kind[spec] == TK_UNION)) ++spec;
                        if (spec < p.end && p.kind[spec] == TK_IDENT) record_type(ts,spec);
                    }
                    if (p.take(TK_LPAREN) && p.type_at(p.pos)) {
                        bool immutable = p.peek() == TK_CONST;
                        uint32_t elem = arm_pointer(p,arm_specifier(p));
                        // Arrays decay to a pointer. Scalars and records
                        // require an explicit address-of operator.
                        if (address || p.take(TK_LBRACK)) {
                            uint64_t length = address ? 1u : 0u;
                            bool unsized = !address && p.peek() == TK_RBRACK;
                            if (elem == ARM_VOID || elem == ARM_INVALID || !arm_deeper(elem) ||
                                (!address && ((!unsized && !integer_expr(p,length)) || !p.take(TK_RBRACK))) ||
                                !p.take(TK_RPAREN) || p.peek() != TK_LBRACE)
                                throw runtime_error("invalid ARM64 compound literal");
                            if (unsized) length = literal_count(ts,p);
                            uint32_t bytes = element_size(elem);
                            if (!bytes || !length || length >= ARM_UNKNOWN_COUNT || length > (1u<<27)/bytes)
                                throw runtime_error("invalid ARM64 array compound literal extent");
                            Global object{};
                            object.type = elem;
                            object.count = address ? 0u : uint32_t(length);
                            object.local = object.initialized = true;
                            object.bytes.resize(bytes*length);
                            init(init,object,elem,0,object.count);
                            while (groups--) if (!p.take(TK_RPAREN))
                                throw runtime_error("invalid ARM64 grouped compound literal");
                            object.section = immutable && object.addresses.empty() ? MachImage::constants : MachImage::data;
                            object.name = ".compound." + std::to_string(globals.size());
                            g.addresses.push_back({at,uint32_t(globals.size())});
                            globals.push_back(std::move(object));
                            return 0;
                        }
                    }
                    p.pos = saved;
                }
                bool explicit_callback = false;
                if (type >= ARM_PTR && p.peek() == TK_LPAREN && p.type_at(p.pos+1)) {
                    ++p.pos;
                    uint32_t cast = arm_pointer(p, arm_specifier(p));
                    if (cast != ARM_INVALID && p.peek() == TK_LPAREN) {
                        ArmEmitter<ArmFlowCode> sig{p.src,p.kind,p.off,p.len,nullptr};
                        sig.plain_char = plain_char;
                        sig.host_aliases = &aliases;
                        sig.host_tags = &tags;
                        sig.pos = p.pos;
                        sig.end = p.end;
                        uint32_t id;
                        cast = callback_object(sig,cast,id,0);
                        if (id != UINT32_MAX) throw runtime_error("named ARM64 callback cast");
                        p.pos = sig.pos;
                    }
                    explicit_callback = cast == type && arm_callback(type);
                    if (cast == ARM_INVALID || cast < ARM_PTR || !p.take(TK_RPAREN))
                        throw runtime_error("invalid pointer initializer cast for " + g.name + " at byte " + std::to_string(p.off[p.pos]));
                }
                // Linux's __ADDRESSABLE casts function addresses via uintptr_t.
                if (linux_abi && type == ARM_VOID+ARM_PTR && p.peek() == TK_LPAREN &&
                    p.pos+3 < p.end && p.kind[p.pos+1] == TK_IDENT &&
                    p.alias_type(p.pos+1) == ARM_ULONG && p.kind[p.pos+2] == TK_RPAREN &&
                    p.kind[p.pos+3] == TK_AMP) p.pos += 3;
                bool grouped_name = type >= ARM_PTR && p.peek() == TK_LPAREN && p.pos+2 < p.end &&
                    (p.kind[p.pos+1] == TK_IDENT || p.kind[p.pos+1] == TK_STR) && p.kind[p.pos+2] == TK_RPAREN;
                if (grouped_name) ++p.pos;
                if (block && type == ARM_VOID+ARM_PTR && p.take(TK_LAND)) {
                    if (p.peek() != TK_IDENT) throw runtime_error("expected ARM64 label name");
                    g.addresses.push_back({at, ARM_LABEL_VALUE | p.pos++});
                } else if (linux_abi && type == ARM_VOID+ARM_PTR && p.peek() == TK_AMP &&
                           p.pos+1 < p.end && p.kind[p.pos+1] == TK_IDENT &&
                           symbols.count(spelling(p.pos+1))) {
                    ++p.pos;
                    g.addresses.push_back({at,ARM_FUNCTION | p.pos++});
                } else if (arm_callback(type) && (p.peek() == TK_IDENT || p.peek() == TK_AMP)) {
                    p.take(TK_AMP);
                    if (p.peek() != TK_IDENT) throw runtime_error("expected ARM64 callback name");
                    if (!explicit_callback) {
                        auto& from = resolve(ts,p.pos).type;
                        auto& to = callbacks.at(type-ARM_CALLBACK);
                        bool compatible = from.result == to.result &&
                            (from.variadic == ARM_UNPROTOTYPED || to.variadic == ARM_UNPROTOTYPED) &&
                            arm_default_signature(from) && arm_default_signature(to);
                        if (!compatible && callback_type(from) != type)
                            throw runtime_error("incompatible ARM64 callback initializer for " + g.name + " at byte " + std::to_string(p.off[p.pos]));
                    }
                    g.addresses.push_back({at, ARM_FUNCTION | p.pos++});
                } else if (type >= ARM_PTR && (p.peek() == TK_STR || p.peek() == TK_AMP || p.peek() == TK_IDENT)) {
                    uint32_t target, pointed = plain_char;
                    if (p.peek() == TK_STR) {
                        target = string_literal(ts, p.pos, p.end);
                        pointed = globals[target].type;
                    } else {
                        bool address = p.take(TK_AMP);
                        if (p.peek() != TK_IDENT) throw runtime_error("invalid address initializer");
                        auto it = global_names.find(spelling(p.pos++));
                        if (it == global_names.end()) throw runtime_error("unknown ARM64 object initializer at byte " + std::to_string(p.off[p.pos-1]));
                        target = it->second;
                        if (globals[target].attrs.tls) throw runtime_error("nonconstant ARM64 TLS address");
                        pointed = globals[target].type;
                        bool array_value = globals[target].count != 0;
                        while (p.peek() == TK_DOT || p.peek() == TK_LBRACK) {
                            if (p.take(TK_DOT)) {
                                if (array_value || !arm_record(pointed) || p.peek() != TK_IDENT)
                                    throw runtime_error("invalid ARM64 member address");
                                const auto& layout = records.at(pointed-ARM_RECORD);
                                uint32_t field = 0;
                                while (field < layout.count && !p.same(fields[layout.first_field+field].name,p.pos)) ++field;
                                if (field == layout.count) throw runtime_error("unknown ARM64 member address");
                                auto f = fields[layout.first_field+field];
                                if (f.bits && !(f.bits & ARM_ARRAY_FIELD)) throw runtime_error("address of bitfield");
                                ++p.pos;
                                value += f.offset;
                                pointed = f.type;
                                array_value = f.bits != 0;
                            } else {
                                ++p.pos;
                                uint64_t index;
                                if (!array_value || !integer_expr(p,index) || !p.take(TK_RBRACK))
                                    throw runtime_error("invalid ARM64 address index");
                                value += index*element_size(pointed);
                                array_value = arm_record(pointed) && !records.at(pointed-ARM_RECORD).count;
                                if (array_value) pointed = fields[records.at(pointed-ARM_RECORD).first_field].type;
                            }
                        }
                        if (address == array_value) throw runtime_error("expected a scalar address or array name");
                    }
                    if (p.peek() == TK_PLUS || p.peek() == TK_MINUS) {
                        uint64_t delta;
                        if (!integer_expr(p,delta)) throw runtime_error("invalid ARM64 address offset");
                        value += delta * element_size(pointed);
                    }
                    g.addresses.push_back({at, target});
                } else {
                    Constant v;
                    uint32_t from;
                    if (!integer_expr(p,v,1,0,&from) || !real_conversion(v,from,type))
                        throw runtime_error("invalid ARM64 constant initializer at byte " + std::to_string(p.off[p.pos]));
                    value = type == ARM_BOOL ? v != 0 : uint64_t(v);
                }
                if (grouped_name && !p.take(TK_RPAREN)) throw runtime_error("invalid ARM64 grouped address");
                return value;
            };
            auto init = [&](auto& self, Global& g, uint32_t t, uint32_t at, uint32_t count,
                            bool suffix = false, bool nested = true) -> void {
                if (!count && arm_record(t) && !records[t-ARM_RECORD].count) {
                    auto row = fields[records[t-ARM_RECORD].first_field];
                    count = row.bits & ~ARM_ARRAY_FIELD;
                    t = row.type;
                }
                bool wrapped = p.peek() == TK_LBRACE && p.pos+1 < p.end && p.kind[p.pos+1] == TK_STR;
                if (count && arm_char_array(t) && (p.peek() == TK_STR || wrapped)) {
                    if (wrapped) ++p.pos;
                    auto data = string_bytes(p,t,count);
                    if (wrapped) {
                        p.take(TK_COMMA);
                        if (!p.take(TK_RBRACE)) throw runtime_error("excess ARM64 string initializer");
                    }
                    if (data.size()/arm_size(t) > count) throw runtime_error("excess ARM64 character array initializer");
                    memcpy(g.bytes.data()+at,data.data(),data.size());
                    return;
                }
                if (!count && arm_record(t) && records[t-ARM_RECORD].numeric == ARM_COMPLEX_PAIR &&
                    p.peek() != TK_LBRACE) {
                    Constant bits;
                    uint32_t from;
                    if (!integer_expr(p,bits,1,0,&from) || !real_conversion(bits,from,t))
                        throw runtime_error("invalid ARM64 complex initializer");
                    memcpy(g.bytes.data()+at,&bits,records[t-ARM_RECORD].size);
                    return;
                }
                if (!count && arm_record(t) && records[t-ARM_RECORD].numeric == ARM_INTEGER_PAIR) {
                    Constant v;
                    bool braces = p.take(TK_LBRACE);
                    if (!integer_expr(p,v)) throw runtime_error("expected ARM64 128-bit initializer");
                    if (braces) {
                        p.take(TK_COMMA);
                        if (!p.take(TK_RBRACE)) throw runtime_error("excess ARM64 128-bit initializer");
                    }
                    memcpy(g.bytes.data()+at,&v,16);
                    return;
                }
                if (!count && !arm_record(t)) {
                    bool braces = p.take(TK_LBRACE);
                    auto v = scalar(self,g,t,at);
                    if (braces) {
                        p.take(TK_COMMA);
                        if (!p.take(TK_RBRACE)) throw runtime_error("excess scalar initializer");
                    }
                    memcpy(g.bytes.data()+at,&v,arm_size(t));
                    return;
                }
                // Without enclosing braces, consume exactly this subobject.
                // A following designator belongs to the nearest braced list.
                bool implicit = !suffix && !p.take(TK_LBRACE);
                if (implicit && !nested) throw runtime_error("expected aggregate initializer for " + g.name);
                uint32_t limit = count ? count : records.at(t-ARM_RECORD).count;
                uint32_t next = 0;
                while (p.peek() != TK_RBRACE) {
                    uint32_t type = t, base = at, length = count;
                    uint32_t span = 0, repeat = 0, bitfield = 0;
                    bool designated = p.peek() == TK_DOT || p.peek() == TK_LBRACK;
                    bool outer = true;
                    do {
                        uint32_t i = next;
                        if (!length && arm_record(type) && !records[type-ARM_RECORD].count) {
                            auto row = fields[records[type-ARM_RECORD].first_field];
                            type = row.type;
                            length = row.bits & ~ARM_ARRAY_FIELD;
                        }
                        if (length) {
                            if (designated) {
                                uint64_t first, last;
                                if (!p.take(TK_LBRACK) || !integer_expr(p,first) || first >= length)
                                    throw runtime_error("invalid ARM64 aggregate index");
                                i = uint32_t(first);
                                if (p.take(TK_ELLIPSIS)) {
                                    if (span || !integer_expr(p,last) || last < first || last >= length)
                                        throw runtime_error("invalid ARM64 range initializer");
                                    repeat = last-i;
                                    span = element_size(type);
                                }
                                if (!p.take(TK_RBRACK)) throw runtime_error("missing ] in aggregate initializer");
                            }
                            if (i >= length) throw runtime_error("excess ARM64 array initializer");
                            base += i*element_size(type);
                            length = 0;
                        } else {
                            if (!arm_record(type)) throw runtime_error("designator on scalar");
                            auto& rec = records.at(type-ARM_RECORD);
                            if (designated) {
                                if (!p.take(TK_DOT) || p.peek() != TK_IDENT)
                                    throw runtime_error("expected ARM64 member designator");
                                for (i = 0; i < rec.count && !p.same(p.pos,fields[rec.first_field+i].name); ++i) {}
                                ++p.pos;
                            }
                            if (i >= rec.count) throw runtime_error("invalid ARM64 record initializer");
                            auto f = fields[rec.first_field+i];
                            i += f.alternatives;
                            if (f.bits == (ARM_ARRAY_FIELD | ARM_UNKNOWN_COUNT))
                                throw runtime_error("initializer for flexible array member");
                            if (f.bits && !(f.bits & ARM_ARRAY_FIELD)) bitfield = f.bits;
                            type = f.type;
                            base += f.offset;
                            length = bitfield ? 0 : f.bits & ~ARM_ARRAY_FIELD;
                        }
                        if (outer) next = i+repeat+1;
                        outer = false;
                    } while (designated && (p.peek() == TK_DOT || p.peek() == TK_LBRACK));
                    if (designated && !p.take(TK_ASSIGN)) throw runtime_error("expected = after ARM64 designator");
                    auto start = p.pos;
                    uint32_t width = element_size(type)*(length ? length : 1);
                    for (uint32_t j = 0; j <= repeat; ++j) {
                        uint32_t dest = base + j*span;
                        if (uint64_t(dest)+width > g.bytes.size()) throw runtime_error("initializer exceeds ARM64 object");
                        if (designated) {
                            auto& a = g.addresses;
                            a.erase(std::remove_if(a.begin(),a.end(),[&](Global::Address addr) {
                                return addr.offset >= dest && addr.offset-dest < width;
                            }),a.end());
                            if (!bitfield) memset(g.bytes.data()+dest,0,width);
                        }
                        p.pos = start;
                        if (bitfield) {
                            uint32_t shift = bitfield & 255, bits = bitfield >> 8;
                            uint64_t mask = (~uint64_t(0) >> (64-bits)) << shift;
                            uint64_t old = 0, value = scalar(self,g,type,dest);
                            memcpy(&old,g.bytes.data()+dest,width);
                            value = (old & ~mask) | ((value << shift) & mask);
                            memcpy(g.bytes.data()+dest,&value,width);
                        } else self(self,g,type,dest,length);
                    }
                    if (suffix) return;
                    if (implicit && (next >= limit || p.peek() != TK_COMMA || p.pos+1 >= p.end ||
                        p.kind[p.pos+1] == TK_DOT || p.kind[p.pos+1] == TK_LBRACK ||
                        p.kind[p.pos+1] == TK_RBRACE)) return;
                    if (!p.take(TK_COMMA)) break;
                }
                if (!p.take(TK_RBRACE)) throw runtime_error("unterminated aggregate initializer");
            };
            bool braces = (!record || array) && p.take(TK_LBRACE);
            if (array && p.peek() == TK_STR && arm_char_array(g.type)) {
                g.bytes = string_bytes(p,g.type,g.count);
                if (braces) p.take(TK_COMMA);
            } else {
                if (array && !braces) throw runtime_error("expected array initializer for " + g.name);
                uint64_t next = 0;
                do {
                    uint64_t first = next, last = next;
                    bool suffix = false;
                    if (array && p.take(TK_LBRACK)) {
                        if (!integer_expr(p,first)) throw runtime_error("invalid array index for " + g.name);
                        last = first;
                        if (p.take(TK_ELLIPSIS) && (!integer_expr(p,last) || last < first))
                            throw runtime_error("invalid array range for " + g.name);
                        if (!p.take(TK_RBRACK)) throw runtime_error("missing ] for " + g.name);
                        suffix = record && (p.peek() == TK_LBRACK || p.peek() == TK_DOT);
                        if (!suffix && !p.take(TK_ASSIGN))
                            throw runtime_error("invalid array designator for " + g.name);
                    }
                    if (!stride || last >= ARM_UNKNOWN_COUNT || (g.count && last >= g.count) ||
                        last >= (1u<<27)/stride) throw runtime_error("excess initializer for " + g.name);
                    next = last+1;
                    uint32_t at = uint32_t(first)*stride, past = uint32_t(next)*stride;
                    if (!suffix && at < g.bytes.size()) {
                        // Later designators replace the entire subobject,
                        // including any previously emitted relocations.
                        auto& a = g.addresses;
                        a.erase(std::remove_if(a.begin(),a.end(),[&](Global::Address addr) {
                            return addr.offset >= at && addr.offset < past;
                        }),a.end());
                        memset(g.bytes.data()+at,0,std::min<size_t>(past,g.bytes.size())-at);
                    }
                    if (past > g.bytes.size()) g.bytes.resize(past);
                    auto start = p.pos;
                    for (; at < past; at += stride) {
                        p.pos = start;
                        if (record && !records[g.type-ARM_RECORD].count) {
                            auto row = fields[records[g.type-ARM_RECORD].first_field];
                            init(init,g,row.type,at,row.bits & ~ARM_ARRAY_FIELD,suffix);
                        } else init(init,g,g.type,at,0,suffix,array);
                    }
                } while (braces && p.take(TK_COMMA) && p.peek() != TK_RBRACE);
                if (!g.addresses.empty()) {
                    g.section = MachImage::data;
                    std::sort(g.addresses.begin(),g.addresses.end(),
                              [](Global::Address a, Global::Address b){ return a.offset < b.offset; });
                }
            }
            if (braces && !p.take(TK_RBRACE)) throw runtime_error("unterminated ARM64 initializer");
            if (array && !g.count) g.count = g.bytes.size()/stride;
            if (g.count >= ARM_UNKNOWN_COUNT || g.bytes.size() > uint64_t(g.count ? g.count : 1)*stride)
                throw runtime_error("excess initializer for " + g.name);
        }
        if (array && !g.count && ext) g.count = ARM_UNKNOWN_COUNT;
        if (array && !g.count) throw runtime_error("unsized ARM64 object " + g.name);

        if (block) {
            // Token indices include backend-specific batch padding.
            g.name += ".static." + std::to_string(globals.size());
            uint32_t t = g.type | (g.count ? ARM_ARRAY : ARM_LVALUE);
            refs.push_back({id, uint32_t(globals.size()), t, end});
            auto first = refs.size();
            for (auto address : g.addresses)
                if (address.target & ARM_LABEL_VALUE)
                    refs.push_back({address.target & ~ARM_LABEL_VALUE, ARM_LABEL, 0, end});
            std::sort(refs.begin()+first,refs.end(),[](ArmBinding a,ArmBinding b){return a.token < b.token;});
            globals.push_back(std::move(g));
            continue;
        }
        auto entry = global_names.emplace(key, uint32_t(globals.size()));
        if (entry.second) globals.push_back(std::move(g));
        else {
            auto& old = globals[entry.first->second];
            if (old.count == ARM_UNKNOWN_COUNT && g.count) old.count = g.count;
            if (g.count == ARM_UNKNOWN_COUNT && old.count) g.count = old.count;
            if (old.type != g.type || old.count != g.count || old.attrs.tls != g.attrs.tls ||
                (old.initialized && g.initialized) ||
                (!ext && old.local != g.local))
                throw runtime_error("conflicting ARM64 objects named " + g.name);
            old.attrs.hidden |= g.attrs.hidden;
            if (old.section == MachImage::undefined || g.initialized) {
                g.attrs.hidden |= old.attrs.hidden;
                g.local |= old.local;
                old = std::move(g);
            }
        }
    } while (p.take(TK_COMMA));
    if (!p.take(TK_SEMI) || p.pos != end) throw runtime_error("unsupported ARM64 global initializer at byte " + std::to_string(p.off[p.pos]));
}
} // namespace gpucc
