#pragma once

// One bounded function definition per lane. Input offsets and token indices
// are absolute in the batch. The compact pass handles single returns.
#ifdef GPUCC_METAL_SHADER
#define ARM_DEVICE device
#define ARM_THREAD thread
#else
#include "compiler.hpp"
#include "preprocess.hpp"
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#endif
#include "literal.hpp"
#ifndef GPUCC_METAL_SHADER
#define ARM_DEVICE
#define ARM_THREAD
namespace gpucc {
#endif


#ifndef GPUCC_METAL_SHADER
struct ArmAlias { uint32_t type, declared, alignment = 0; };
using ArmAliases = std::unordered_map<std::string_view, ArmAlias>;
#endif

struct ArmJob { uint32_t first, end; };
struct ArmCode {
    enum : uint32_t { capacity = 96, typed = 0 };
    uint32_t name, count, callee, arity, words[capacity];
};

#ifdef GPUCC_METAL_SHADER
#define ARM_CONSTANT constant
#else
#define ARM_CONSTANT
#endif
// Keep one copy of the bounded comparison loop. Inlining the check at
// each attribute name severely increases Metal pipeline creation time.
__attribute__((noinline)) inline bool arm_word(ARM_DEVICE const char* s, uint32_t len, ARM_CONSTANT const char* word) {
    for (uint32_t i = 0; i < len; ++i)
        if (!word[i] || s[i] != word[i]) return false;
    return !word[len];
}
#undef ARM_CONSTANT

#include "arm64_types.hpp"
#include "arm64_ir.hpp"

inline bool arm_space(ARM_DEVICE const char* src, uint32_t start, uint32_t end) {
    for (; start < end; ++start) {
        if (src[start] == ' ' || src[start] == '\t' || src[start] == '\r' || src[start] == '\n') continue;
        // Clang preserves loop hints and diagnostic scopes in function bodies.
        if (src[start] != '#' || !start || src[start-1] != '\n' || end-start < 14) return false;
        if (arm_word(src+start,14,"#pragma unroll") &&
            (start+14 == end || src[start+14] == '\n' || src[start+14] == '\r')) {
            start += 13;
            continue;
        }
        if (end-start >= 16 && arm_word(src+start,15,"#pragma unused(")) {
            while (start < end && src[start] != ')' && src[start] != '\n') ++start;
            if (start == end || src[start] != ')') return false;
            continue;
        }
        bool gcc = src[start+8] == 'G';
        uint32_t size = gcc ? 23u : 25u;
        if (end-start < size) return false;
        for (uint32_t k = 0; k < size; ++k)
            if (src[start+k] != (gcc ? "#pragma GCC diagnostic "[k] : "#pragma clang diagnostic "[k])) return false;
        while (start < end && src[start] != '\n') ++start;
    }
    return true;
}

template<class Output>
struct ArmEmitter {
    ARM_DEVICE const char* src;
    ARM_DEVICE const uint8_t* kind;
    ARM_DEVICE const uint32_t* off;
    ARM_DEVICE const uint32_t* len;
    ARM_DEVICE Output* out;
    ARM_DEVICE uint32_t* words;
    uint32_t capacity;
    ARM_DEVICE const ArmRecord* layouts = nullptr;
    ARM_DEVICE const ArmField* fields = nullptr;
    ARM_DEVICE const ArmBinding* bindings = nullptr;
    uint32_t binding_count = 0, plain_char = ARM_CHAR;
#ifdef GPUCC_METAL_SHADER
    thread const uint32_t* cursor = nullptr;
    device const uint* specifiers = nullptr;
#else
    const ArmAliases* host_aliases = nullptr;
    const ArmAliases* host_tags = nullptr;
    const TokenStreamSoA* file_objects = nullptr;
#endif
    uint32_t pos, end, nargs, depth, top, used;
    uint32_t args[Output::typed ? 32 : 8];
    uint32_t name;
    ArmPrototype proto{};
    bool old_style = false;
    struct Value { uint32_t reg, type, bits; };
    Value values[8];
    uint8_t ops[Output::typed ? ARM_OPERATORS : 24];
    enum : uint8_t { neg = 253, plus = 254 };

    ArmEmitter(ARM_DEVICE const char* source, ARM_DEVICE const uint8_t* kinds,
              ARM_DEVICE const uint32_t* offsets, ARM_DEVICE const uint32_t* lengths,
              ARM_DEVICE Output* output)
        : src(source), kind(kinds), off(offsets), len(lengths), out(output) {}

    uint8_t peek() const { return pos < end ? kind[pos] : uint8_t(TK_EOF); }
    bool take(uint8_t k) {
        if (peek() != k) return false;
        ++pos;
        return true;
    }
    __attribute__((noinline)) uint32_t alias_type(uint32_t id, bool alignment = false) const {
#ifndef GPUCC_METAL_SHADER
        if (host_aliases) {
            bool tagged = id && (kind[id-1] == TK_STRUCT || kind[id-1] == TK_UNION);
            auto* names = tagged ? host_tags : host_aliases;
            if (!names) return ARM_INVALID;
            auto it = names->find({src + off[id], len[id]});
            if (it == names->end()) return ARM_INVALID;
            bool visible = it->second.declared < id || (tagged && it->second.declared == id);
            if (!visible && it->first != "_Float16" && it->first != "_Atomic") return ARM_INVALID;
            return alignment ? it->second.alignment : it->second.type;
        }
#endif
        // The host resolves file-scope typedef names in source order.
        // The GPU still parses declarators, casts and expression types.
        uint32_t lo = 0, hi = binding_count;
#ifdef GPUCC_METAL_SHADER
        // A cached identifier is either a plain alias or a known miss.
        // The sentinel preserves special cases and alignment queries.
        if (specifiers && !alignment && kind[id] == TK_IDENT) {
            uint entry = specifiers[id];
            if (entry != ~0u) return entry ? entry & 65535 : uint(ARM_INVALID);
        }
        // Most type lookups are at the current statement. A lookahead
        // or a rewind can still require the complete binary search.
        if (cursor && *cursor <= hi) {
            auto next = *cursor;
            if (next && bindings[next-1].token >= id) hi = next;
            else if (next == hi || bindings[next].token > id) return ARM_INVALID;
            else if (bindings[next].token == id) lo = hi = next;
            else lo = next+1;
        }
#endif
        while (lo < hi) {
            uint32_t mid = lo + (hi-lo)/2;
            if (bindings[mid].token < id) lo = mid+1;
            else hi = mid;
        }
        if (lo == binding_count || bindings[lo].token != id || bindings[lo].index != ARM_ALIAS)
            return ARM_INVALID;
        return alignment ? bindings[lo].upper : bindings[lo].type;
    }
    // Alignment on a typedef applies to the named type, not a pointer to it.
    uint32_t specified_align(uint32_t first, uint32_t t) const {
        while (first < end && arm_qualifier(kind[first])) ++first;
        if (first >= end || kind[first] != TK_IDENT || t == ARM_INVALID || alias_type(first) != t) return 0;
        return alias_type(first,true);
    }
    bool type_at(uint32_t id) const {
        return id < end && (arm_type_start(kind[id]) ||
               (kind[id] == TK_IDENT && alias_type(id) != ARM_INVALID));
    }
    bool same(uint32_t a, uint32_t b) const {
        if (len[a] != len[b]) return false;
        for (uint32_t n = 0; n < len[a]; ++n)
            if (src[off[a]+n] != src[off[b]+n]) return false;
        return true;
    }
    uint32_t lookup(uint32_t id) const {
        for (uint32_t i = 0; i < nargs; ++i) {
            if (same(id, args[i])) return i;
        }
        return nargs;
    }
    bool emit(uint32_t word) {
        if (used >= capacity) return false;
        words[used++] = word;
        return true;
    }

    // Only peepholes that inspect existing operations need the encoding.
    uint32_t instruction(uint32_t at) const {
#ifdef GPUCC_METAL_SHADER
        return arm_select(words[at]);
#else
        return words[at];
#endif
    }

    bool move_reg(bool wide, uint32_t dst, uint32_t src_reg) {
#ifdef GPUCC_METAL_SHADER
        return emit(arm_op(AI_MOVE,wide,dst,src_reg));
#else
        return emit((wide ? 0xaa0003e0u : 0x2a0003e0u) | (src_reg<<16) | dst);
#endif
    }

    bool immediate(uint64_t v, uint32_t t) {
        if (depth == 8 || t == ARM_INVALID) return false;
        uint32_t r = 8 + depth;
        values[depth++] = Value{r, t};
        return immediate_reg(v,t,r);
    }
    bool immediate_reg(uint64_t v, uint32_t t, uint32_t r) {
        uint32_t sf = arm_wide(t) ? 0x80000000u : 0u;
#ifdef GPUCC_METAL_SHADER
        if (!emit(arm_const(sf,r,uint32_t(v)))) return false;
        for (uint i = 1; i < (sf ? 4u : 2u); ++i) {
            uint part = (v >> (16*i)) & 65535;
            if (part && !emit(arm_const(sf,r,part,i))) return false;
        }
#else
        if (!emit(sf | 0x52800000u | (uint32_t(v & 65535) << 5) | r)) return false;
        for (uint32_t i = 1; i < (sf ? 4u : 2u); ++i) {
            uint32_t part = (v >> (16*i)) & 65535;
            if (part && !emit(sf | 0x72800000u | (i << 21) | (part << 5) | r)) return false;
        }
#endif
        return true;
    }
    bool literal(uint32_t id) {
        auto v = arm_number(src + off[id], len[id],plain_char);
        if (!Output::typed && v.type > ARM_UINT) return false;
        return immediate(v.value, v.type);
    }

    #include "arm64_fp.hpp"

    // Convert a promoted integer to the required register representation.
    // A W write clears the high half. Narrow signed values stay extended
    // to 32 bits until a 64-bit context needs a further extension.
    __attribute__((noinline)) bool convert(uint32_t i, uint32_t to) {
        auto v = values[i];
        if (v.type == ARM_VOID || to == ARM_INVALID) return false;
        values[i].type = to;
        if (v.type == to || to == ARM_VOID) return true;
        if (arm_record(v.type) || arm_record(to)) return false;
        if (arm_callback(v.type) && arm_callback(to)) return false;
        if (Output::typed && (arm_fp(v.type) || arm_fp(to))) return fp_convert(v, to);
        uint32_t rr = (v.reg << 5) | v.reg;
        if (to == ARM_BOOL)
            return emit((arm_wide(v.type) ? 0xf100001fu : 0x7100001fu) | (v.reg << 5)) &&
                   emit(0x1a9f07e0u | v.reg);
        if (arm_size(to) < 4)
            return emit(((to & 1) ? 0x53000000u : 0x13000000u) |
                        ((arm_size(to)*8-1) << 10) | rr);
        if (arm_wide(to) && !arm_wide(v.type)) {
            if (v.type == ARM_UINT) return move_reg(false,v.reg,v.reg);
#ifdef GPUCC_METAL_SHADER
            return emit(arm_op(AI_SIGN,true,v.reg,v.reg));
#else
            return emit(0x93407c00u | rr); // sxtw
#endif
        }
        return true;
    }

    static uint32_t precedence(uint8_t op) {
        switch (op) {
            case TK_PIPE: return 1;
            case TK_CARET: return 2;
            case TK_AMP: return 3;
            case TK_EQ: case TK_NE: return 4;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 5;
            case TK_SHL: case TK_SHR: return 6;
            case TK_PLUS: case TK_MINUS: return 7;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 8;
            case plus: case neg: case TK_TILDE: case TK_BANG: return 9;
            default: return 0;
        }
    }

    // The compact parser references arguments in w0..w7 directly. The
    // typed parser owns x8..x15, so operand conversions can run in place.
    __attribute__((noinline)) bool reduce() {
        uint8_t op = ops[--top];
        if (!depth) return false;
        auto b = values[depth-1];
        if (b.type == ARM_VOID || arm_record(b.type)) return false;
#ifndef GPUCC_METAL_SHADER
        uint32_t m = b.reg << 16;
#endif
        if (precedence(op) == 9) {
            if (Output::typed && arm_fp(b.type)) {
                if (op == plus) return true;
                if (op == TK_BANG) {
                    values[depth-1].type = ARM_INT;
                    return fp_test(b, true);
                }
                return op == neg && to_fp(b.type, b.reg, 16) &&
                       emit(0x1e214210u | fp_size(b.type)) && from_fp(b.type, 16, b.reg);
            }
            if (b.type >= ARM_PTR && op != TK_BANG) return false;
            uint32_t dst = 8 + depth-1;
            uint32_t type = arm_promote(b.type);
            values[depth-1] = Value{op == plus ? b.reg : dst, op == TK_BANG ? uint32_t(ARM_INT) : type};
            if (op == plus) return true;
            uint32_t sf = arm_wide(type) ? 0x80000000u : 0;
#ifdef GPUCC_METAL_SHADER
            if (op == TK_BANG)
                return emit(arm_op(AI_ZERO,sf,0,b.reg)) && emit(arm_op(AI_SET,false,dst,0));
            return emit(arm_op(op == neg ? AI_NEG : AI_NOT,sf,dst,b.reg));
#else
            if (op == TK_BANG)
                return emit(sf | 0x7100001fu | (b.reg << 5)) && emit(0x1a9f17e0u | dst);
            return emit(sf | (op == neg ? 0x4b0003e0u : 0x2a2003e0u) | m | dst);
#endif
        }
        if (depth < 2) return false;
        --depth;
        auto a = values[depth-1];
        if (a.type == ARM_VOID || arm_record(a.type)) return false;
        bool shift = op == TK_SHL || op == TK_SHR;
        uint32_t type = shift ? arm_promote(a.type) : arm_common(a.type, b.type);
        bool pointer = a.type >= ARM_PTR || b.type >= ARM_PTR;
        if (Output::typed && (arm_fp(a.type) || arm_fp(b.type)))
            return !pointer && !shift && fp_binary(op, type);
        if (Output::typed && pointer && (op == TK_PLUS || op == TK_MINUS))
            return pointer_math(op, a, b);
        if (pointer && (op < TK_LT || op > TK_NE)) return false;
        if (Output::typed && !shift && arm_wide(type) &&
            (!convert(depth-1, type) || !convert(depth, type))) return false;
        bool uns = pointer || (type & 1);
        uint32_t sf = arm_wide(type) ? 0x80000000u : 0;
        uint32_t dst = 8 + depth-1;
#ifndef GPUCC_METAL_SHADER
        uint32_t regs = m | (a.reg << 5);
#endif
        uint32_t insn = 0, cc = 16;
#ifdef GPUCC_METAL_SHADER
        switch (op) {
            case TK_PLUS: insn = AI_ADD; break;
            case TK_MINUS: insn = AI_SUB; break;
            case TK_STAR: insn = AI_MUL; break;
            case TK_SLASH: insn = uns ? AI_UDIV : AI_SDIV; break;
            case TK_PERCENT:
                if (!emit(arm_op(uns ? AI_UDIV : AI_SDIV,sf,16,a.reg,b.reg))) return false;
                insn = AI_MOD; break;
            case TK_AMP: insn = AI_AND; break;
            case TK_PIPE: insn = AI_OR; break;
            case TK_CARET: insn = AI_XOR; break;
            case TK_SHL: insn = AI_SHL; break;
            case TK_SHR: insn = uns ? AI_SHR : AI_ASR; break;
#else
        switch (op) {
            case TK_PLUS: insn = 0x0b000000u; break;
            case TK_MINUS: insn = 0x4b000000u; break;
            case TK_STAR: insn = 0x1b007c00u; break;
            case TK_SLASH: insn = uns ? 0x1ac00800u : 0x1ac00c00u; break;
            case TK_PERCENT:
                if (!emit(sf | (uns ? 0x1ac00800u : 0x1ac00c00u) | regs | 16)) return false;
                insn = 0x1b008000u;
                regs = m | (a.reg << 10) | (16u << 5);
                break;
            case TK_AMP: insn = 0x0a000000u; break;
            case TK_PIPE: insn = 0x2a000000u; break;
            case TK_CARET: insn = 0x4a000000u; break;
            case TK_SHL: insn = 0x1ac02000u; break;
            case TK_SHR: insn = uns ? 0x1ac02400u : 0x1ac02800u; break;
#endif
            case TK_EQ: cc = 0; break;
            case TK_NE: cc = 1; break;
            case TK_LT: cc = uns ? 3 : 11; break;
            case TK_LE: cc = uns ? 9 : 13; break;
            case TK_GT: cc = uns ? 8 : 12; break;
            case TK_GE: cc = uns ? 2 : 10; break;
            default: return false;
        }
#ifdef GPUCC_METAL_SHADER
        values[depth-1] = Value{dst, cc == 16 ? type : uint32_t(ARM_INT)};
        if (cc != 16)
            return emit(arm_op(AI_CMP,sf,0,a.reg,b.reg)) && emit(arm_op(AI_SET,false,dst,cc));
        return emit(arm_op(insn,sf,dst,a.reg,b.reg));
#else
        if (cc != 16) {
            if (!emit(sf | 0x6b00001fu | regs)) return false; // cmp
            insn = 0x1a9f07e0u | ((cc ^ 1u) << 12); // cset
            regs = sf = 0;
            type = ARM_INT;
        }
        values[depth-1] = Value{dst, type};
        return emit(sf | insn | regs | dst);
#endif
    }

    bool pointer_math(uint8_t op, Value a, Value b) {
        uint32_t dst = 8 + depth-1;
        if (arm_callback(a.type) || arm_callback(b.type)) return false;
        if (a.type < ARM_PTR) {
            if (op != TK_PLUS) return false;
            auto tmp = a; a = b; b = tmp;
        }
        uint32_t elem = arm_pointee(a.type);
        // GNU C permits byte-wise arithmetic on void pointers.
        uint32_t size = elem == ARM_VOID ? 1u : arm_record(elem) ? layouts[elem-ARM_RECORD].size : arm_size(elem);
        bool variable = Output::typed && (a.bits & ARM_SAVED_STRIDE);
        if (variable) {
            uint32_t offset = a.bits & ~ARM_SAVED_STRIDE;
            if (!arm_record(elem) || layouts[elem-ARM_RECORD].numeric != ARM_VARIABLE_ROW ||
                offset % 8 || offset >= 32768 || !emit(0xf9400270u | ((offset/8) << 10))) return false;
        } else if (!size) return false;
        if (!variable && a.bits) {
            if (a.bits == ARM_UNKNOWN_COUNT || uint64_t(a.bits)*size > 0xffffffffu) return false;
            size *= a.bits;
        }
        if (arm_record(elem) || a.bits) {
            if (!variable && (!emit(0xd2800010u | ((size & 65535) << 5)) ||
                (size > 65535 && !emit(0xf2a00010u | ((size >> 16) << 5))))) return false;
            if (b.type >= ARM_PTR) {
                if (a.type != b.type || a.bits != b.bits || op != TK_MINUS) return false;
                values[depth-1] = Value{dst, ARM_LONG};
                return emit(0xcb000000u | (b.reg << 16) | (a.reg << 5) | dst) &&
                       emit(0x9ad00c00u | (dst << 5) | dst);
            }
            if (!convert(b.reg-8, ARM_LONG)) return false;
            values[depth-1] = Value{dst, a.type, a.bits};
            return emit((op == TK_PLUS ? 0x9b100000u : 0x9b108000u) |
                        (a.reg << 10) | (b.reg << 5) | dst);
        }
        uint32_t shift = size == 8 ? 3 : size == 4 ? 2 : size == 2 ? 1 : 0;
        uint32_t regs = (b.reg << 16) | (a.reg << 5) | dst;
        if (b.type >= ARM_PTR) {
            if (a.type != b.type || a.bits != b.bits || op != TK_MINUS) return false;
            values[depth-1] = Value{dst, ARM_LONG};
            return emit(0xcb000000u | regs) &&
                   (!shift || emit(0x9340fc00u | (shift << 16) | (dst << 5) | dst));
        }
        if (!convert(b.reg-8, ARM_LONG)) return false;
        values[depth-1] = Value{dst, a.type, a.bits};
        return emit((op == TK_PLUS ? 0x8b000000u : 0xcb000000u) | (shift << 10) | regs);
    }

    // A nested function declarator has its own interned parameter list.
    // The device parses the outer signature and binds each parameter name.
    uint32_t nested_type(uint32_t id, ARM_THREAD uint32_t& after) const {
        for (uint32_t i = 0; i < binding_count && bindings[i].token <= id; ++i) {
            auto b = bindings[i];
            if (b.token == id && b.index == ARM_ALIAS && b.upper > id && b.upper < end) {
                after = b.upper;
                return b.type;
            }
        }
        return ARM_INVALID;
    }

    bool function_type(bool prototype, uint32_t base = ARM_INVALID) {
        if (base == ARM_INVALID) base = arm_specifier(*this);
        while (take(TK_INLINE) || take(TK_ATTRIBUTE)) {
            if (kind[pos-1] == TK_INLINE) continue;
            if (!take(TK_LPAREN) || !take(TK_LPAREN)) return false;
            if (take(TK_CONST)) {
                if (!take(TK_RPAREN) || !take(TK_RPAREN)) return false;
                continue;
            }
            if (peek() != TK_IDENT) return false;
            ARM_DEVICE const char* a = src+off[pos];
            uint32_t n = len[pos++];
            if (n > 4 && a[0]=='_' && a[1]=='_' && a[n-2]=='_' && a[n-1]=='_') {
                a += 2;
                n -= 4;
            }
            bool known = arm_word(a,n,"stdcall") || arm_word(a,n,"cold") || arm_word(a,n,"hot") || arm_word(a,n,"unused") ||
                         arm_word(a,n,"noreturn") || arm_word(a,n,"noinline") || arm_word(a,n,"always_inline");
            if (arm_word(a,n,"constructor") || arm_word(a,n,"destructor")) {
                if (take(TK_LPAREN) && (!(take(TK_INT) || take(PENDING_LITERAL)) || !take(TK_RPAREN))) return false;
                known = true;
            }
            if (arm_word(a,n,"format")) {
                if (!take(TK_LPAREN) || !take(TK_IDENT) || !take(TK_COMMA) ||
                    !(take(TK_INT) || take(PENDING_LITERAL)) || !take(TK_COMMA) ||
                    !(take(TK_INT) || take(PENDING_LITERAL)) || !take(TK_RPAREN)) return false;
                known = true;
            }
            if (!known || !take(TK_RPAREN) || !take(TK_RPAREN)) return false;
        }
        uint32_t result = arm_pointer(*this, base);
        bool grouped = take(TK_LPAREN);
        uint32_t after = 0;
        if (grouped && Output::typed && !prototype && take(TK_STAR))
            result = nested_type(pos-2,after);
        if (result == ARM_INVALID || peek() != TK_IDENT) return false;
        proto.result = uint16_t(result);
        name = pos++;
        if ((grouped && !after && !take(TK_RPAREN)) || !parameters(prototype)) return false;
        if (after) {
            if (pos >= after || !take(TK_RPAREN)) return false;
            pos = after;
        }
        // SDK definitions can repeat availability metadata after the
        // parameter list. Leave ABI-changing attributes unsupported.
        while (!prototype && take(TK_ATTRIBUTE)) {
            if (!take(TK_LPAREN) || !take(TK_LPAREN) || peek() != TK_IDENT ||
                !arm_word(src+off[pos],len[pos],"availability")) return false;
            ++pos;
            if (!take(TK_LPAREN)) return false;
            uint32_t nesting = 1;
            while (pos < end && nesting) {
                if (peek() == TK_LPAREN) ++nesting;
                if (peek() == TK_RPAREN) --nesting;
                ++pos;
            }
            if (nesting || !take(TK_RPAREN) || !take(TK_RPAREN)) return false;
        }
        return true;
    }
    // Darwin ARM64 ignores the x86 stdcall convention. In type names
    // Clang also accepts noinline but it cannot affect the call ABI.
    bool parameter_attributes(bool type_name = false) {
        while (take(TK_ATTRIBUTE)) {
            if (!take(TK_LPAREN) || !take(TK_LPAREN) || peek() != TK_IDENT) return false;
            ARM_DEVICE const char* c = src+off[pos];
            uint32_t n = len[pos++];
            if (n >= 4 && c[0] == '_' && c[1] == '_' && c[n-2] == '_' && c[n-1] == '_') {
                n -= 4;
                c += 2;
            }
            bool escape = n == 8 && c[0]=='n' && c[1]=='o' && c[2]=='e' && c[3]=='s' &&
                          c[4]=='c' && c[5]=='a' && c[6]=='p' && c[7]=='e';
            bool unused = n == 6 && c[0]=='u' && c[1]=='n' && c[2]=='u' && c[3]=='s' &&
                          c[4]=='e' && c[5]=='d';
            bool retained = arm_word(c,n,"cf_returns_retained") || arm_word(c,n,"cf_returns_not_retained");
            bool ignored = type_name && (arm_word(c,n,"noinline") || arm_word(c,n,"stdcall"));
            if ((!escape && !unused && !retained && !ignored) || !take(TK_RPAREN) || !take(TK_RPAREN)) return false;
        }
        return true;
    }
    // An outer array bound does not affect the adjusted pointer type.
    // Only skip bounds without side effects.
    bool parameter_bound() {
        bool required = take(TK_STATIC);
        while (arm_qualifier(peek())) ++pos;
        if (!required) required = take(TK_STATIC);
        if (!required && take(TK_RBRACK)) return true;
        uint32_t level = 0;
        bool operand = true;
        while (peek() != TK_RBRACK && pos < end) {
            uint8_t op = kind[pos++];
            if (operand) {
                if (op == TK_SIZEOF && take(TK_LPAREN)) {
                    uint32_t t = arm_pointer(*this,arm_specifier(*this));
                    if (t == ARM_INVALID || t == ARM_VOID || !take(TK_RPAREN)) return false;
                    operand = false;
                } else if (op == TK_LPAREN) ++level;
                else if (op == TK_IDENT || op == TK_INT || op == PENDING_LITERAL) operand = false;
                else if (op != TK_PLUS && op != TK_MINUS && op != TK_TILDE && op != TK_BANG) return false;
            } else if (op == TK_RPAREN) {
                if (!level) return false;
                --level;
            } else if (precedence(op) && precedence(op) <= 8) operand = true;
            else return false;
        }
        return !operand && !level && take(TK_RBRACK);
    }
    // Keep the declared type of each local while using the promoted
    // argument type for placement. Declaration order may differ from the
    // identifier list, which alone determines the ABI order.
    __attribute__((noinline)) bool identifier_list() {
        old_style = true;
        do {
            if (nargs == 32 || peek() != TK_IDENT || len[pos] > 128 || lookup(pos) != nargs) return false;
            args[nargs] = pos++;
            proto.args[nargs++] = ARM_INVALID;
        } while (take(TK_COMMA));
        if (!take(TK_RPAREN)) return false;
        uint32_t left = nargs;
        while (left) {
            take(TK_REGISTER);
            auto base = arm_specifier(*this);
            if (base == ARM_INVALID) return false;
            do {
                uint32_t t = arm_pointer(*this,base);
                if (t == ARM_VOID || t == ARM_INVALID || peek() != TK_IDENT) return false;
                auto index = lookup(pos++);
                if (index >= nargs || proto.args[index] != ARM_INVALID) return false;
                if (take(TK_LBRACK)) {
                    if (!arm_deeper(t) || !parameter_bound()) return false;
                    t = arm_pointer_to(t);
                } else if (layouts && arm_record(t) && !layouts[t-ARM_RECORD].count) {
                    auto row = fields[layouts[t-ARM_RECORD].first_field];
                    if (!row.bits || !arm_deeper(row.type)) return false;
                    t = arm_pointer_to(row.type);
                }
                proto.args[index] = uint16_t(t);
                --left;
            } while (take(TK_COMMA));
            if (!take(TK_SEMI)) return false;
        }
        proto.arity = uint16_t(nargs);
        return peek() == TK_LBRACE;
    }
    bool parameters(bool prototype) {
        if (!take(TK_LPAREN)) return false;
        nargs = proto.variadic = 0;
        if (Output::typed && !prototype && peek() == TK_IDENT && pos+1 < end &&
            (kind[pos+1] == TK_COMMA || kind[pos+1] == TK_RPAREN)) return identifier_list();
        if (prototype && peek() == TK_RPAREN) proto.variadic = ARM_UNPROTOTYPED;
        else if (peek() == TK_VOID && pos+1 < end && kind[pos+1] == TK_RPAREN) ++pos;
        else if (peek() != TK_RPAREN) {
            do {
                if (nargs && take(TK_ELLIPSIS)) {
                    if (!Output::typed) return false;
                    proto.variadic = 1;
                    break;
                }
                take(TK_REGISTER);
                if (nargs == (Output::typed ? 32u : 8u) || !parameter_attributes()) return false;
                uint32_t t = arm_pointer(*this, arm_specifier(*this));
                uint32_t after = 0;
                if (Output::typed && !prototype && peek() == TK_LPAREN) {
                    t = nested_type(pos,after);
                    if (!take(TK_LPAREN)) return false;
                    take(TK_LPAREN);
                    if (!take(TK_STAR)) return false;
                    while (peek() == TK_STAR || arm_qualifier(peek())) ++pos;
                }
                if (t == ARM_INVALID || t == ARM_VOID) return false;
                if (layouts && arm_record(t) && !layouts[t-ARM_RECORD].count) {
                    auto row = fields[layouts[t-ARM_RECORD].first_field];
                    if (!row.bits || !arm_deeper(row.type)) return false;
                    t = arm_pointer_to(row.type);
                }
                if (peek() == TK_IDENT) {
                    if (len[pos] > 128 || (!prototype && lookup(pos) != nargs)) return false;
                    args[nargs] = pos++;
                } else if (!prototype) return false;
                if (after) {
                    while (take(TK_LBRACK)) if (!parameter_bound()) return false;
                    if (pos >= after || !take(TK_RPAREN)) return false;
                    pos = after;
                } else if (take(TK_LBRACK)) {
                    if (!parameter_bound() || !arm_deeper(t)) return false;
                    if (peek() == TK_LBRACK) {
                        t = nested_type(pos,after);
                        if (!arm_record(t)) return false;
                        pos = after;
                    }
                    t = arm_pointer_to(t);
                }
                proto.args[nargs++] = uint16_t(t);
            } while (take(TK_COMMA));
        }
        proto.arity = uint8_t(nargs);
        return take(TK_RPAREN);
    }

    bool signature(ArmJob job, uint32_t limit, bool validate = true) {
        pos = job.first;
        end = job.end;
        used = nargs = depth = top = 0;
        if (end - pos > limit) return false;
        // The shared lexer can skip unknown bytes. This fast path must
        // verify whitespace and recognized diagnostic pragmas in every gap.
        if (validate) for (uint32_t j = job.first+1; j < end; ++j)
            if (!arm_space(src, off[j-1] + len[j-1], off[j])) return false;
        if (!function_type(false) || !take(TK_LBRACE)) return false;
        out->name = name;
        return true;
    }

    bool parse(ArmJob job) {
        if (!signature(job, 256) || !take(TK_RETURN)) return false;
        out->callee = out->arity = 0;
        bool call = peek() == TK_IDENT && pos+1 < end && kind[pos+1] == TK_LPAREN;
        if (call) {
            if (lookup(pos) != nargs) return false;
            out->callee = pos;
            pos += 2;
            // Evaluate each argument into its own scratch register before
            // overwriting incoming parameters, even for swapped arguments.
            if (peek() != TK_RPAREN) {
                do {
                    uint32_t i = depth;
                    if (i == 8 || !expression()) return false;
                    uint32_t r = values[i].reg;
                    if (r != 8+i && !move_reg(false,8+i,r)) return false;
                } while (take(TK_COMMA));
            }
            if (!take(TK_RPAREN)) return false;
            out->arity = depth;
            for (uint32_t i = 0; i < depth; ++i)
                if (!move_reg(false,i,8+i)) return false;
        } else if (!expression()) return false;
        if (!take(TK_SEMI) || !take(TK_RBRACE) || pos != end) return false;
#ifdef GPUCC_METAL_SHADER
        if (call) return emit(arm_op(AI_TAIL));
        return result_to_w0() && emit(arm_op(AI_RET));
#else
        if (call) return emit(0x14000000u); // b <symbol>, ARM64_RELOC_BRANCH26
        return result_to_w0() && emit(0xd65f03c0u);
#endif
    }

    __attribute__((noinline)) bool expression() {
        uint32_t base = depth;
        bool operand = true;
        while (pos < end && peek() != TK_SEMI && peek() != TK_COMMA) {
            if (peek() == TK_RPAREN) {
                if (operand) return false;
                while (top && ops[top-1] != TK_LPAREN)
                    if (!reduce()) return false;
                if (!top) break;
                --top;
                ++pos;
                continue;
            }
            uint8_t op = kind[pos++];
            if (operand && (op == TK_IDENT || op == TK_INT || op == TK_CHAR || op == PENDING_LITERAL)) {
                if (depth == 8) return false;
                if (op == TK_IDENT) {
                    auto r = lookup(pos-1);
                    if (r == nargs) return false;
                    values[depth++] = Value{r, proto.args[r]};
                } else if (!literal(pos-1)) return false;
                operand = false;
                continue;
            }
            if (operand) {
                if (op == TK_MINUS) op = neg;
                else if (op == TK_PLUS) op = plus;
                else if (op != TK_LPAREN && op != TK_TILDE && op != TK_BANG) return false;
            } else {
                uint32_t p = precedence(op);
                if (!p || p == 9) return false;
                while (top && ops[top-1] != TK_LPAREN && precedence(ops[top-1]) >= p)
                    if (!reduce()) return false;
                operand = true;
            }
            if (top == 24) return false;
            ops[top++] = op;
        }
        if (operand) return false;
        while (top) if (!reduce()) return false;
        return depth == base + 1;
    }

    bool result_to_w0() {
        uint32_t r = values[0].reg;
        if (Output::typed && arm_fp(values[0].type)) return to_fp(values[0].type, r, 0);
        if (arm_wide(values[0].type)) return move_reg(true,0,r);
        if (Output::typed) return move_reg(false,0,r);
        if (r >= 8) {
            // Retarget the final result unless it depends on a preceding movz.
            if (!used) return false;
            auto last = instruction(used-1);
            if ((last & 0x7f800000u) == 0x72800000u)
                return move_reg(false,0,r);
            words[used-1] &= ~31u;
        } else if (r && !move_reg(false,0,r)) return false;
        return true;
    }

    void compile(ArmJob job) {
        words = out->words;
        capacity = ArmCode::capacity;
        out->count = 0;
        if (parse(job)) out->count = used;
        else out->name = pos < end ? pos : end-1;
    }
};

using ArmParser = ArmEmitter<ArmCode>;
#include "arm64_decl.hpp"
#include "arm64_flow.hpp"
#undef ARM_DEVICE
#undef ARM_THREAD

#ifdef GPUCC_METAL_SHADER
// One SIMD group per definition. Read only published slots after the
// owner's final control-flow fixups and all fragment copies have run.
kernel void arm_lower(device ArmCode* leaves [[buffer(0)]],
                      device const ArmFlowJob* jobs [[buffer(1)]],
                      device const ArmFlowCode* code [[buffer(2)]],
                      device uint* words [[buffer(3)]],
                      device uint2* counts [[buffer(4)]],
                      constant uint& simple [[buffer(5)]],
                      uint id [[thread_position_in_grid]]) {
    uint group = id>>5, lane = id&31, n;
    device uint* out;
    if (group < simple) {
        out = leaves[group].words;
        n = leaves[group].count;
    } else {
        uint i = group-simple;
        out = words+jobs[i].first_word;
        n = code[i].count;
    }
    uint converted = 0;
    for (uint j = lane; j < n; j += 32) {
        uint x = out[j];
        converted += arm_is_ir(x);
        out[j] = arm_select(x);
    }
    converted = simd_sum(converted);
    if (!lane) counts[group] = uint2(converted,n-converted);
}

kernel void arm_leaf(device const char* src [[buffer(0)]],
                     device const uchar* kind [[buffer(1)]],
                     device const uint* off [[buffer(2)]],
                     device const uint* len [[buffer(3)]],
                     device const ArmJob* jobs [[buffer(4)]],
                     device ArmCode* output [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    ArmParser parser{src, kind, off, len, output+i};
    parser.compile(jobs[i]);
}
#else
static_assert(sizeof(ArmRecord) == 28 && sizeof(ArmField) == 24);
static_assert(sizeof(ArmCode) == 400 && sizeof(ArmJob) == 8);
static_assert(sizeof(ArmFlowCode) == 20 && sizeof(ArmFlowJob) == 72 && sizeof(ArmCall) == 8);
ArmNumber arm_real(std::string_view spelling);
ArmNumber arm_imaginary(std::string_view spelling);
struct ArmSignature {
    ArmPrototype type;
    uint32_t declared, symbol;
    bool local, hidden = false;
    uint16_t neon = 0;
};
struct ArmPlan {
    size_t targets = 0, bindings = 0, words = 0, records = 0, fields = 0;
    void append(const ArmPlan& part) {
        targets += part.targets;
        bindings += part.bindings;
        words += part.words;
        records += part.records;
        fields += part.fields;
    }
};
// GPU jobs and concurrent host jobs read the same staged inputs.
// Only CPU-only batches need separate backing storage.
template<class T>
struct ArmInput {
    std::vector<T> storage;
    T* ptr = nullptr;
    void resize(size_t n) {
        storage.resize(n+1);
        ptr = storage.data();
    }
    T& operator[](size_t i) const { return ptr[i]; }
};
struct ArmUnit;
struct ArmBatch {
    ArmInput<ArmJob> leaves;
    ArmInput<ArmFlowJob> flow;
    std::vector<ArmBlock> blocks;
    std::vector<ArmTypeTile> type_tiles;
    size_t type_candidates = 0;
    std::vector<uint32_t> trees;
    size_t tree_blocks = 0, tree_operators = 0;
    bool pack_statements = false;
    void schedule_blocks(const std::vector<ArmUnit>& units);
    size_t list_blocks = 0, expression_blocks = 0, scattered_blocks = 0;
    size_t block_words = 0, block_sites = 0, parallel_blocks = 0, parallel_tokens = 0;
    ArmInput<ArmPrototype> signatures;
    ArmInput<ArmRecord> records;
    ArmInput<ArmField> fields;
    ArmInput<ArmBinding> refs;
    size_t leaf_count = 0;
    std::vector<uint32_t> scalar_words;
    std::vector<ArmCall> scalar_sites;
    std::vector<ArmFlowCode> scalar_flow;
    // The first gpu_flow jobs run on Metal. Remaining jobs have disjoint
    // host output buffers. Offsets into both are in source order.
    size_t ir_ops = 0, ir_literals = 0, scratch_bytes = 0;
    const ArmSyntax* syntax = nullptr;
    size_t confirmed = 0, indexed = 0;
    size_t gpu_flow = 0;
    uint32_t gpu_limit = UINT32_MAX, split_min = 0;
    size_t word_count = 0, site_count = 0;
    const ArmCall* sites = nullptr;
    const uint32_t* words = nullptr;
    const ArmCode* compact = nullptr;
    const ArmFlowCode* extended = nullptr;
    const ArmFlowCode& code(size_t i) const {
        return i < gpu_flow ? extended[i] : scalar_flow[i-gpu_flow];
    }
    const uint32_t* instructions(size_t i) const {
        return (i < gpu_flow ? words : scalar_words.data()) + flow[i].first_word;
    }
    const ArmCall* calls(size_t i) const {
        return (i < gpu_flow ? sites : scalar_sites.data()) + flow[i].first_target + flow[i].first_ref;
    }
};
struct ArmLifetime {
    uint32_t init = UINT32_MAX, fini = UINT32_MAX;
    bool active() const { return init != UINT32_MAX || fini != UINT32_MAX; }
    void merge(ArmLifetime);
};
struct ArmAttributes {
    ArmLifetime lifetime;
    std::string_view section, alias;
    uint32_t align = 0;
    uint16_t descriptor = 0;
    bool overloadable = false, unsupported = false, tls = false, hidden = false, terminal = false, read_only = false;
    uint32_t parse(const TokenStreamSoA&, uint32_t, uint32_t, const ArmUnit&);
};
struct ArmUnit {
    friend struct ArmAttributes;
    bool linux_abi = false;
    uint32_t plain_char = ARM_CHAR;
    struct Definition {
        ArmJob range;
        uint32_t body, index;
        bool flow, local;
        uint32_t calls, refs, bindings;
        uint32_t attributes = 0, tls_uses = 0;
        uint32_t tokens() const { return range.end-range.first; }
        bool extended_math = false;
        uint32_t extra_sites() const { return extended_math ? 2+tokens()/2 : 0; }
        uint32_t capacity() const {
            // Reserve extra copies and spills for aggregate-heavy calls.
            // Two-word arithmetic can include a signed division loop.
            uint32_t words = (extended_math ? 64 + 10*tokens() : 32 + 3*tokens() + (calls ? 8*bindings : 0)) + 3*tls_uses;
            return words < 262144u ? words : 262143u;
        }
    };
    struct Global {
        std::string name;
        uint32_t type, count, section, offset = 0, symbol = UINT32_MAX;
        bool local, initialized;
        ArmAttributes attrs;
        Bytes bytes;
        struct Address { uint32_t offset, target; };
        std::vector<Address> addresses;
        bool block_import = false;
    };
    uint32_t longest_gpu = 0, longest_definition = 0;
    std::vector<Definition> definitions;
    std::vector<ArmBlock> blocks;
    void find_statements(const TokenStreamSoA&, const Definition&, uint32_t first_call, const ArmSyntax*);
    void find_blocks(const TokenStreamSoA&, const Definition&, uint32_t first_call);
    std::string assembly;
    std::vector<ArmAttributes> attributes;
    struct AliasSymbol { std::string_view name, target; uint16_t descriptor; bool hidden; };
    std::vector<AliasSymbol> alias_symbols;
    ArmPlan plan, base;
    size_t leaves = 0, statements = 0;
    size_t first = 0, flow_first = 0, host_first = 0;
    size_t declarations = 0, declaration_tokens = 0;
    size_t definition_tokens = 0, host_tokens = 0, host_statements = 0;
    ArmAliases aliases, tags;
    // Preserve whether the high bit was a negative int or a positive unsigned int.
    std::unordered_map<std::string_view, uint64_t> enumerators;
    std::unordered_set<std::string_view> unsigned_enums;
    struct Tag { uint32_t first, open, end, pack, alias, type = ARM_INVALID; };
    std::unordered_map<uint32_t, Tag> sources;
    std::unordered_map<std::string_view, uint32_t> layouts, alias_records;
    std::unordered_map<std::string_view, uint32_t> opaque;
    struct Incomplete { uint32_t record, field, token; };
    std::vector<Incomplete> incomplete;
    std::vector<ArmRecord> records;
    std::vector<ArmField> fields{ArmField{}};
    uint32_t row_type(ArmParser&, uint32_t, unsigned depth = 0, bool allow_incomplete = false, bool variable = false);
    uint32_t build_layout(const TokenStreamSoA&, Tag&, unsigned depth = 0, uint32_t reserved = UINT32_MAX);
    uint32_t record_type(const TokenStreamSoA&, uint32_t id);
    uint32_t literal_count(const TokenStreamSoA&, ArmParser, unsigned depth = 0) const;
    void reserve_tag(const TokenStreamSoA&, uint32_t id);
    std::vector<ArmPrototype> callbacks;
    uint32_t callback_type(const ArmPrototype&) const;
    uint32_t intern_callback(const ArmPrototype&);
    bool callback_parameters(ArmEmitter<ArmFlowCode>&, ArmPrototype&, unsigned, bool = false);
    uint32_t callback_object(ArmEmitter<ArmFlowCode>&, uint32_t, uint32_t&, unsigned, uint32_t* = nullptr,
                             const TokenStreamSoA* field = nullptr);
    bool callback_prototype(ArmEmitter<ArmFlowCode>&, uint32_t, bool);
    std::unordered_map<std::string_view, ArmSignature> symbols;
    std::unordered_map<std::string_view, std::vector<ArmJob>> block_prototypes;
    std::vector<Global> globals;
    std::vector<ArmBinding> refs;
    std::vector<uint32_t> call_tokens;
    std::unordered_map<std::string_view, uint32_t> global_names;
    void collect(const TokenStreamSoA&, const TuDesc&, const uint32_t* shapes, bool check);
    void log_format(const TokenStreamSoA&, uint32_t, ArmPrototype&) const;
    void stage(const TokenStreamSoA&, ArmBatch&);
    Bytes object(const TokenStreamSoA&, const TuDesc&, const ArmBatch&, struct MachPacket*, bool check);
private:
    void declare(const TokenStreamSoA&, uint32_t start, uint32_t end, uint32_t symbol, bool local, bool hidden = false, bool terminal = false);
    using Constant = unsigned __int128;
    bool integer_expr(ArmParser&, uint64_t&, unsigned = 1, unsigned = 0) const;
    bool integer_expr(ArmParser&, Constant&, unsigned = 1, unsigned = 0, uint32_t* = nullptr, bool = true) const;
    void enumeration(const TokenStreamSoA&, uint32_t, uint32_t, bool);
    void type_alias(const TokenStreamSoA&, uint32_t, uint32_t);
    void alias_declarators(const TokenStreamSoA&, ArmEmitter<ArmFlowCode>&, uint32_t, uint32_t,
                           const ArmAttributes&, bool);
    void variable(const TokenStreamSoA&, uint32_t, uint32_t, bool, bool, bool block = false,
                  uint32_t type = ARM_INVALID, uint32_t past = 0, ArmAttributes attrs = {});
    uint32_t file_assembly(const TokenStreamSoA&, uint32_t, uint32_t);
    uint32_t string_literal(const TokenStreamSoA&, uint32_t&, uint32_t);
    bool neon_call(const TokenStreamSoA&, uint32_t token);
    ArmSignature& resolve(const TokenStreamSoA&, uint32_t token);
};
} // namespace gpucc
#endif
