#pragma once

// Darwin LP64. The low bit selects unsigned integers, the low nibble is
// the scalar type, and each pointer indirection adds one to the high nibble.
enum : uint32_t {
    ARM_INT = 0, ARM_UINT, ARM_LONG, ARM_ULONG, ARM_LLONG, ARM_ULLONG,
    ARM_SHORT, ARM_USHORT, ARM_SCHAR, ARM_UCHAR, ARM_CHAR, ARM_BOOL,
    ARM_VOID, ARM_FLOAT, ARM_DOUBLE, ARM_HALF, ARM_PTR = 16, ARM_INVALID = 16383,
    ARM_TYPE_MASK = 16383, ARM_LVALUE = 16384, ARM_ARRAY = 32768,
    ARM_SUBARRAY = 65536, ARM_UNKNOWN_EXTENT = 131072
};
enum : uint32_t { ARM_BODY_TOKENS = 131072, ARM_OPERATORS = 48, ARM_CASES = 512, ARM_LABELS = 128 };
struct ArmBinding { uint32_t token, index, type, upper; };
enum : uint32_t { ARM_ALIAS = 0xffffffffu, ARM_FN_TYPE = 1u<<20, ARM_FUNCTION = 0x40000000u, ARM_CALLBACK = 128,
                  ARM_CALLBACK_LIMIT = 512, ARM_RECORD = 4096, ARM_RECORD_LIMIT = 1024, ARM_FIELDS = 384 };
// These result codes identify operations with a polymorphic pointer
// parameter. The lane determines the access width from the operand.
enum : uint32_t {
    ARM_INTRINSIC = 32768, ARM_ASSUME = ARM_INTRINSIC, ARM_ROL32, ARM_ROL64, ARM_ROR32, ARM_ROR64,
    ARM_INFL, ARM_FABSF, ARM_FABS, ARM_PARITY, ARM_PARITY64, ARM_LOCK_FREE, ARM_LOG_FORMAT, ARM_LOG_SIZE,
    ARM_NEON, ARM_VLD = ARM_NEON, ARM_VST, ARM_VLD_LIST, ARM_VST_LIST, ARM_VLD_DUP, ARM_VLD_LANE, ARM_VST_LANE,
    ARM_VDUP, ARM_VBSL, ARM_VHIGH, ARM_VLOW, ARM_VCOMBINE, ARM_VGET, ARM_VSET,
    ARM_VREINTERPRET, ARM_VSHRN, ARM_VRSHRN, ARM_VQSHRN, ARM_VQRSHRN, ARM_VQSHRUN, ARM_VQRSHRUN,
    ARM_VSHLL, ARM_VQSHLU, ARM_VQSHL, ARM_VSHL, ARM_VSHR, ARM_VRSHR,
    ARM_VSLI, ARM_VSRI, ARM_VSRA, ARM_VRSRA, ARM_VEXT,
    ARM_VUZP, ARM_VTRN, ARM_VZIP, ARM_VUZP1, ARM_VTRN1, ARM_VZIP1, ARM_VUZP2, ARM_VTRN2, ARM_VZIP2,
    ARM_VTBL, ARM_VADDV,
    ARM_VMUL, ARM_VMLA, ARM_VMLS, ARM_VMULL, ARM_VMLAL, ARM_VMLSL, ARM_VQDMULH, ARM_VQRDMULH,
    ARM_VABS, ARM_VCLZ, ARM_VCNT, ARM_VCLTZ, ARM_VTST, ARM_VPADD, ARM_VPADDL, ARM_VPADAL,
    ARM_VADDW, ARM_VSUBW, ARM_VADDHN, ARM_VSUBHN, ARM_VRADDHN, ARM_VRSUBHN,
    ARM_VHADD, ARM_VHSUB, ARM_VRHADD, ARM_VABD, ARM_VMAX, ARM_VMIN, ARM_VQADD, ARM_VQSUB,
    ARM_VADDL, ARM_VSUBL, ARM_VABDL, ARM_VMOVL, ARM_VMOVN, ARM_VQMOVN, ARM_VQMOVUN,
    ARM_VMATH, ARM_VINDEX = 4096, ARM_NEON_RESULT = 4,
    ARM_ATOMIC = ARM_INVALID+1, ARM_C11 = 256, ARM_INIT = 512, ARM_SYNC = 128, ARM_AFTER = 64, ARM_ATOMIC_KIND = 63,
    ARM_LOAD = 1, ARM_STORE, ARM_SWAP, ARM_TEST_SET, ARM_CLEAR, ARM_CAS, ARM_CAS_VALUE,
    ARM_FENCE, ARM_SIGNAL_FENCE, ARM_ADD, ARM_SUB, ARM_AND, ARM_OR, ARM_XOR, ARM_NAND
};
inline bool arm_neon_immediate(uint32_t op) {
    return (op & ARM_VINDEX) || op == ARM_VGET || op == ARM_VSET || op == ARM_VLD_LANE ||
           op == ARM_VST_LANE || (op >= ARM_VSHRN && op <= ARM_VEXT);
}
// An unprototyped call uses default argument promotions but still passes
// arguments in the ordinary register banks, unlike a Darwin ellipsis.
enum : uint16_t { ARM_ELLIPSIS = 1, ARM_UNPROTOTYPED = 2 };
struct ArmPrototype {
    uint16_t arity, result, variadic, args[32], terminal;
};
// Reserve separate ranges for scalars, callbacks and records. Each
// translation unit interns its own signatures and layout indices.
enum : uint32_t { ARM_ENUM = 0xfffffffeu, ARM_CASE = 0xfffffffdu,
                  ARM_LABEL = 0xfffffffcu, ARM_EVAL = 0xfffffffbu, ARM_LABEL_VALUE = 0x80000000u, ARM_ARRAY_FIELD = 0x80000000u,
                  ARM_SAVED_STRIDE = 1u<<31, ARM_LAYOUT_LIMIT = 1u<<27, ARM_UNKNOWN_COUNT = (1u<<28)-1 };
enum : uint32_t { ARM_INDEXED_FIELDS = 8 };
struct ArmField {
    uint32_t name, type, offset, bits;
    // Sibling alternatives of an anonymous union occupy one initializer slot.
    uint32_t alternatives;
    // In large records each slot also heads one bucket. Indices are
    // one-based within this record, independent of batch placement.
    uint16_t head, next;
};
// In the homogeneous aggregate descriptor, vector elements use a
// marker outside the type namespace. Their width determines ABI placement.
enum : uint32_t { ARM_DREG = 65536, ARM_QREG = 65537 };
struct ArmRecord {
    uint32_t size, align, count, hfa, numeric;
    // Nonzero only for a vector itself. An HVA containing a single
    // vector has the same ABI but does not support vector operators.
    uint32_t vector_mask;
    // First entry in the field pool. A row has count zero and one
    // descriptor. Incomplete tags refer to the unit's zero sentinel.
    uint32_t first_field;
};
// In units with wide integers reserve two more layout identities for
// their atomic variants. Check the numeric marker before treating a user
// record with the same index in another unit as an atomic integer.
enum : uint32_t { ARM_I128 = ARM_RECORD, ARM_U128 = ARM_RECORD+1,
                  ARM_CF32 = ARM_RECORD+2, ARM_CF64 = ARM_RECORD+3,
                  ARM_ATOMIC_I128 = ARM_RECORD+4, ARM_ATOMIC_U128 = ARM_RECORD+5, ARM_SCALAR_LAYOUTS = 6 };
enum : uint32_t {
    ARM_INTEGER_PAIR = 1, ARM_COMPLEX_PAIR = 2, ARM_POINTER_UNION = 3,
    ARM_VARIABLE_ROW = 4, ARM_VARIABLE_TYPEDEF = 5
};
inline bool arm_record(uint32_t t) { return t >= ARM_RECORD && t < ARM_RECORD+ARM_RECORD_LIMIT; }
// Keep _Atomic through address formation and remove it on lvalue conversion.
// Distinguish a pointer to an atomic integer from an atomic pointer. Scalar
// pointers use the last 256 codes below records. Pointers to record objects
// retain their layout index in the high part of the record type range.
enum : uint32_t {
    ARM_ATOMIC_BASE = ARM_CALLBACK+7*ARM_CALLBACK_LIMIT, ARM_ATOMIC_SPEC = 1u<<21,
    ARM_ATOMIC_POINTER = ARM_ATOMIC_BASE+128, ARM_ATOMIC_STRIDE = 64,
    ARM_ATOMIC_RECORD = ARM_RECORD+9*ARM_RECORD_LIMIT
};
inline uint32_t arm_unqualified(uint32_t t) {
    if (t >= ARM_ATOMIC_BASE && t < ARM_ATOMIC_BASE+ARM_VOID) return t-ARM_ATOMIC_BASE;
    if (t >= ARM_ATOMIC_POINTER && t < ARM_ATOMIC_POINTER+ARM_ATOMIC_STRIDE)
        return t-ARM_ATOMIC_POINTER+ARM_PTR;
    if (t >= ARM_ATOMIC_RECORD && t < ARM_ATOMIC_RECORD+ARM_RECORD_LIMIT)
        return t-ARM_ATOMIC_RECORD+ARM_RECORD+ARM_RECORD_LIMIT;
    return t;
}
inline uint32_t arm_qualify_atomic(uint32_t t) {
    if (t == ARM_I128 || t == ARM_U128) return t+(ARM_ATOMIC_I128-ARM_I128);
    if (t < ARM_VOID) return ARM_ATOMIC_BASE+t;
    if (t >= ARM_PTR && t < ARM_PTR+ARM_ATOMIC_STRIDE) return ARM_ATOMIC_POINTER+t-ARM_PTR;
    if (t >= ARM_RECORD+ARM_RECORD_LIMIT && t < ARM_RECORD+2*ARM_RECORD_LIMIT)
        return ARM_ATOMIC_RECORD+t-ARM_RECORD-ARM_RECORD_LIMIT;
    return ARM_INVALID;
}
inline uint32_t arm_step(uint32_t t) {
    if (t >= ARM_ATOMIC_BASE && t < ARM_RECORD)
        return t >= ARM_ATOMIC_POINTER ? uint32_t(ARM_ATOMIC_STRIDE) : uint32_t(ARM_PTR);
    return t >= ARM_RECORD ? ARM_RECORD_LIMIT : t >= ARM_CALLBACK ? ARM_CALLBACK_LIMIT : uint32_t(ARM_PTR);
}
inline uint32_t arm_pointee(uint32_t t) { return t-arm_step(t); }
inline uint32_t arm_pointer_to(uint32_t t) { return t+arm_step(t); }
inline bool arm_callback(uint32_t t) { return t >= ARM_CALLBACK && t < ARM_CALLBACK+ARM_CALLBACK_LIMIT; }
inline bool arm_deeper(uint32_t t) {
    uint32_t limit = t >= ARM_ATOMIC_RECORD ? uint32_t(ARM_INVALID) : t >= ARM_RECORD ? uint32_t(ARM_ATOMIC_RECORD) :
                     t >= ARM_ATOMIC_POINTER ? uint32_t(ARM_RECORD) : t >= ARM_ATOMIC_BASE ? uint32_t(ARM_ATOMIC_POINTER) :
                     t >= ARM_CALLBACK ? uint32_t(ARM_ATOMIC_BASE) : uint32_t(ARM_CALLBACK);
    return t < limit-arm_step(t);
}
inline bool arm_fp(uint32_t t) { return t >= ARM_FLOAT && t <= ARM_HALF; }
inline bool arm_wide(uint32_t t) {
    t = arm_unqualified(t);
    return t == ARM_DOUBLE || t >= ARM_PTR || (t >= ARM_LONG && t <= ARM_ULLONG);
}
inline uint32_t arm_size(uint32_t t) {
    t = arm_unqualified(t);
    if (t == ARM_VOID) return 0;
    if (arm_wide(t)) return 8;
    return t == ARM_FLOAT || t <= ARM_UINT ? 4 : (t <= ARM_USHORT || t == ARM_HALF ? 2 : 1);
}
inline uint32_t arm_hfa_width(uint32_t t) {
    return t == ARM_QREG ? 16u : t == ARM_DREG ? 8u : arm_size(t);
}
inline uint32_t arm_promote(uint32_t t) {
    return t >= ARM_SHORT && t < ARM_VOID ? uint32_t(ARM_INT) : t;
}
inline uint32_t arm_default_argument(uint32_t t) {
    return t == ARM_FLOAT || t == ARM_HALF ? uint32_t(ARM_DOUBLE) : arm_promote(t);
}
inline bool arm_default_signature(ARM_DEVICE const ArmPrototype& sig) {
    if (sig.variadic == ARM_ELLIPSIS) return false;
    for (uint32_t i = 0; i < sig.arity; ++i)
        if (sig.args[i] != arm_default_argument(sig.args[i])) return false;
    return true;
}
inline uint32_t arm_common(uint32_t a, uint32_t b) {
    if (a == ARM_DOUBLE || b == ARM_DOUBLE) return ARM_DOUBLE;
    if (a == ARM_FLOAT || b == ARM_FLOAT) return ARM_FLOAT;
    if (a == ARM_HALF || b == ARM_HALF) return ARM_HALF;
    a = arm_promote(a);
    b = arm_promote(b);
    if (arm_wide(a) != arm_wide(b)) return arm_wide(a) ? a : b;
    return (a > b ? a : b) | ((a | b) & 1);
}

struct ArmNumber {
    uint64_t value;
    uint32_t type;
};

inline bool arm_char_array(uint32_t t) {
    return (t >= ARM_SCHAR && t <= ARM_CHAR) || t == ARM_INT || t == ARM_UINT || t == ARM_USHORT;
}
inline uint32_t arm_prefix_type(char prefix, uint32_t plain_char) {
    return prefix == 'L' ? ARM_INT : prefix == 'U' ? ARM_UINT : prefix == 'u' ? ARM_USHORT : plain_char;
}

inline uint32_t arm_byte(ARM_DEVICE const char* s, uint32_t n, ARM_THREAD uint32_t& i) {
    uint32_t c;
    bool numeric;
    return literal_character(s,n,i,c,numeric) && c < 256 ? c : 256;
}

// Integer suffixes can be in either order, but the two Ls must match.
// Accumulate in 64 bits, rejecting overflow before the multiply.
inline ArmNumber arm_number(ARM_DEVICE const char* s, uint32_t n, uint32_t plain_char = ARM_CHAR) {
    ArmNumber bad{0, ARM_INVALID};
    if (!n || n > 70) return bad;
    if (s[0] == '\'' || (n > 1 && s[1] == '\'' && (s[0] == 'L' || s[0] == 'u' || s[0] == 'U'))) {
        if (s[n-1] != '\'') return bad;
        uint32_t i = s[0] == '\'' ? 1 : 2, v;
        bool numeric;
        if (!literal_character(s,n-1,i,v,numeric)) return bad;
        if (s[0] != '\'') {
            uint32_t type = arm_prefix_type(s[0],plain_char);
            if (i != n-1 || (type == ARM_USHORT && v > 65535)) return bad;
            return {v,type};
        }
        if (v > (numeric ? 255u : 127u)) return bad;
        if (i == n-1)
            return {plain_char != ARM_UCHAR && v > 127 ? uint64_t(v)-256 : uint64_t(v), ARM_INT};
        // Darwin multi-character constants pack bytes most significant first.
        for (uint32_t k = 1; i < n-1; ++k) {
            uint32_t part;
            if (k == 4 || !literal_character(s,n-1,i,part,numeric) || part > (numeric ? 255u : 127u)) return bad;
            v = (v << 8) | part;
        }
        return {v,ARM_INT};
    }
    uint32_t i = 0, base = 10;
    if (n > 1 && s[0] == '0') {
        if (s[1] == 'x' || s[1] == 'X') { base = 16; i = 2; }
        else if (s[1] == 'b' || s[1] == 'B') { base = 2; i = 2; }
        else base = 8;
    }
    uint32_t start = i;
    uint64_t v = 0;
    for (; i < n; ++i) {
        char c = s[i];
        uint32_t d = c >= '0' && c <= '9' ? c-'0' :
                     c >= 'a' && c <= 'f' ? c-'a'+10 :
                     c >= 'A' && c <= 'F' ? c-'A'+10 : 16;
        if (d >= base) break;
        uint64_t max_div = base == 10 ? 1844674407370955161ull :
                           (~uint64_t(0) >> (base == 16 ? 4 : base == 8 ? 3 : 1));
        if (v > max_div || (base == 10 && v == max_div && d > 5)) return bad;
        v = v*base+d;
    }
    if (i == start) return bad;
    bool uns = false;
    uint32_t longs = 0;
    while (i < n) {
        char c = s[i++];
        if (!uns && (c == 'u' || c == 'U')) uns = true;
        else if (!longs && (c == 'l' || c == 'L')) {
            longs = 1;
            if (i < n && s[i] == c) { ++longs; ++i; }
        } else return bad;
    }
    if (!longs && v <= 0xffffffffu && (uns || base != 10 || v <= 0x7fffffffu))
        return {v, (uns || v > 0x7fffffffu) ? uint32_t(ARM_UINT) : uint32_t(ARM_INT)};
    if (!uns && base == 10 && v > 0x7fffffffffffffffull) return bad;
    return {v, (longs == 2 ? ARM_LLONG : ARM_LONG) + uint32_t(uns || v > 0x7fffffffffffffffull)};
}

// Preserve IEEE payload bits on the host and Metal, including on GPUs
// without FP64 arithmetic. The caller consumed the builtin name.
template<class Parser>
inline ArmNumber arm_special_real(ARM_THREAD Parser& p, uint32_t id) {
    ArmNumber bad{0,ARM_INVALID};
    bool single = p.len[id] == 14 || p.len[id] == 19;
    uint64_t bits = single ? 0x7f800000ull : 0x7ff0000000000000ull;
    if (!p.take(TK_LPAREN)) return bad;
    if (p.kind[id] == TK_BUILTIN_NAN) {
        if (p.peek() != TK_STR || p.len[p.pos] < 2) return bad;
        if (p.len[p.pos] > 2) {
            auto n = arm_number(p.src+p.off[p.pos]+1,p.len[p.pos]-2);
            if (n.type == ARM_INVALID) return bad;
            bits |= n.value & (single ? 0x3fffffull : 0x7ffffffffffffull);
        }
        ++p.pos;
        bits |= single ? 0x400000ull : 0x8000000000000ull;
    }
    if (!p.take(TK_RPAREN)) return bad;
    return {bits,single ? ARM_FLOAT : ARM_DOUBLE};
}

inline bool arm_overflow_builtin(uint8_t op) {
    return op >= TK_BUILTIN_ADD_OVF && op <= TK_BUILTIN_MUL_OVF;
}
inline bool arm_memory_builtin(uint8_t op) {
    return op >= TK_BUILTIN_MEMCPY && op <= TK_BUILTIN_STRLEN;
}
inline bool arm_bits_builtin(uint8_t op) {
    return (op >= TK_BUILTIN_CLZ && op <= TK_BUILTIN_POPCOUNTLL) ||
            op == TK_BUILTIN_FFS || op == TK_BUILTIN_FFSLL;
}
inline bool arm_qualifier(uint8_t k) {
    return k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT;
}
inline bool arm_float_specifier(uint8_t k) {
    return k == TK_FLOAT_KW || k == TK_DOUBLE || k == TK_FLOAT32 || k == TK_FLOAT64 ||
           k == TK_FLOAT32X || k == TK_FLOAT64X;
}
inline bool arm_type_start(uint8_t k) {
    return k == TK_INT128 || k == TK_COMPLEX || k == TK_STRUCT || k == TK_UNION || k == TK_ENUM ||
           arm_float_specifier(k) || k == TK_BUILTIN_VA_LIST || k == TK_INT_KW || k == TK_SIGNED || k == TK_UNSIGNED || k == TK_VOID ||
           k == TK_SHORT || k == TK_LONG || k == TK_CHAR_KW || k == TK_BOOL || arm_qualifier(k);
}

// Shared by host prototype resolution and both Metal parsers.
template<class Parser>
__attribute__((noinline)) uint32_t arm_base_specifier(ARM_THREAD Parser& p) {
    bool uns = false, sign = false, is_int = false, is_char = false, small = false;
    uint32_t longs = 0;
    while (arm_qualifier(p.peek())) ++p.pos;
    if (p.take(TK_ENUM)) {
        if (!p.take(TK_IDENT)) return ARM_INVALID;
        return ARM_INT;
    }
    bool tagged = p.take(TK_STRUCT) || p.take(TK_UNION);
    if (tagged && p.peek() == TK_LBRACE) return p.alias_type(p.pos-1);
    if (tagged && p.peek() != TK_IDENT) return ARM_INVALID;
    if (p.peek() == TK_IDENT) {
        uint32_t t = p.alias_type(p.pos);
        if (tagged && t == ARM_INVALID) {
            uint32_t next = p.pos+1;
            while (next < p.end && arm_qualifier(p.kind[next])) ++next;
            if (next < p.end && p.kind[next] == TK_STAR) t = ARM_VOID;
        }
        if (t == ARM_INVALID) return t;
        ++p.pos;
        while (arm_qualifier(p.peek())) ++p.pos;
        return t;
    }
    if (p.take(TK_BUILTIN_VA_LIST)) return ARM_VOID + ARM_PTR;
    if (arm_float_specifier(p.peek())) {
        // Match gpucc's GNU aliases. Darwin long double is binary64.
        auto k = p.kind[p.pos++];
        uint32_t t = k == TK_FLOAT_KW || k == TK_FLOAT32 ? ARM_FLOAT : ARM_DOUBLE;
        if (k == TK_DOUBLE) p.take(TK_LONG);
        while (arm_qualifier(p.peek())) ++p.pos;
        return t;
    }
    if (p.take(TK_VOID) || p.take(TK_BOOL)) {
        uint32_t t = p.kind[p.pos-1] == TK_VOID ? ARM_VOID : ARM_BOOL;
        while (arm_qualifier(p.peek())) ++p.pos;
        return t;
    }
    for (;;) {
        if (arm_qualifier(p.peek())) ++p.pos;
        else if (!is_int && !is_char && !small && !longs && p.take(TK_INT128)) {
            if (p.len[p.pos-1] == 11) uns = true; // __uint128_t
            while (arm_qualifier(p.peek())) ++p.pos;
            return uns ? ARM_U128 : ARM_I128;
        }
        else if (!sign && !uns && p.take(TK_UNSIGNED)) uns = true;
        else if (!sign && !uns && p.take(TK_SIGNED)) sign = true;
        else if (!is_int && !is_char && p.take(TK_INT_KW)) is_int = true;
        else if (!small && !is_char && longs < 2 && p.take(TK_LONG)) ++longs;
        else if (!small && !is_char && !longs && p.take(TK_SHORT)) small = true;
        else if (!small && !is_char && !longs && !is_int && p.take(TK_CHAR_KW)) is_char = true;
        else break;
    }
    if (longs == 1 && !sign && !uns && !is_int && p.take(TK_DOUBLE)) {
        while (arm_qualifier(p.peek())) ++p.pos;
        return ARM_DOUBLE;
    }
    if (is_char) return uns ? uint32_t(ARM_UCHAR) : sign ? uint32_t(ARM_SCHAR) : p.plain_char;
    if (small) return ARM_SHORT + uint32_t(uns);
    if (longs || sign || uns || is_int) return 2*longs + uint32_t(uns);
    return ARM_INVALID;
}

template<class Parser>
inline uint32_t arm_pointer(ARM_THREAD Parser& p, uint32_t base) {
    // Function parameters adjust to pointers. An explicit first star
    // on a function typedef gives the very same callback type.
    if (base & ARM_FN_TYPE) {
        base &= ~ARM_FN_TYPE;
        p.take(TK_STAR);
    }
    for (;;) {
        if (p.take(TK_STAR)) {
            if (!arm_deeper(base)) return ARM_INVALID;
            base = arm_pointer_to(base);
        } else if (arm_qualifier(p.peek())) ++p.pos;
        else if (p.peek() == TK_IDENT && p.len[p.pos] == 7 && p.alias_type(p.pos) == ARM_ATOMIC_SPEC) {
            ++p.pos;
            base = arm_qualify_atomic(base);
            if (base == ARM_INVALID) return base;
        }
        else if (p.peek() == TK_IDENT && p.len[p.pos] >= 8 && p.src[p.off[p.pos]] == '_') {
            auto name = p.src+p.off[p.pos];
            uint32_t length = p.len[p.pos];
            if (!arm_word(name,length,"_Nullable") && !arm_word(name,length,"_Nonnull") &&
                !arm_word(name,length,"_Null_unspecified")) break;
            ++p.pos;
        }
        else break;
    }
    return base;
}

template<class Parser>
inline uint32_t arm_specifier(ARM_THREAD Parser& p) {
#ifdef GPUCC_METAL_SHADER
    if (p.specifiers && p.pos < p.end) {
        uint entry = p.specifiers[p.pos];
        uint width = entry >> 16;
        if (width && entry != ~0u && width <= p.end-p.pos) {
            p.pos += width;
            return entry & 65535;
        }
    }
#endif
    while (arm_qualifier(p.peek())) ++p.pos;
    bool prefix = p.take(TK_COMPLEX);
    uint32_t t = arm_base_specifier(p);
    if (prefix || p.take(TK_COMPLEX)) {
        while (arm_qualifier(p.peek())) ++p.pos;
        if (t == ARM_FLOAT) return ARM_CF32;
        if (t == ARM_DOUBLE) return ARM_CF64;
        return ARM_INVALID;
    }
    if (t != ARM_ATOMIC_SPEC) return t;
    bool grouped = p.take(TK_LPAREN);
    t = arm_base_specifier(p);
    if (grouped) {
        t = arm_pointer(p,t);
        if (!p.take(TK_RPAREN)) return ARM_INVALID;
    }
    return arm_qualify_atomic(t);
}
