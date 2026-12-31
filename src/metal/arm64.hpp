#pragma once

// One bounded function definition per lane. Input offsets and token indices
// are absolute in the batch. The compact pass handles single returns.
#ifdef GPUCC_METAL_SHADER
#define ARM_DEVICE device
#else
#include "compiler.hpp"
#include "preprocess.hpp"
#include <unordered_map>
#define ARM_DEVICE
namespace gpucc {
#endif

struct ArmJob { uint32_t first, end; };
struct ArmCode {
    enum : uint32_t { capacity = 96 };
    uint32_t name, count, callee, arity, words[capacity];
};

inline bool arm_space(ARM_DEVICE const char* src, uint32_t start, uint32_t end) {
    for (; start < end; ++start)
        if (src[start] != ' ' && (src[start] < '\t' || src[start] > '\r')) return false;
    return true;
}

template<class Output>
struct ArmEmitter {
    ARM_DEVICE const char* src;
    ARM_DEVICE const uint8_t* kind;
    ARM_DEVICE const uint32_t* off;
    ARM_DEVICE const uint32_t* len;
    ARM_DEVICE Output* out;
    uint32_t pos, end, nargs, depth, top, used;
    uint32_t args[8];
    bool arg_unsigned[8];
    struct Value { uint32_t reg; bool uns; };
    Value values[8];
    uint8_t ops[24];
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
    bool int_type() {
        if (take(TK_UNSIGNED) || take(TK_SIGNED)) {
            take(TK_INT_KW);
            return true;
        }
        return take(TK_INT_KW);
    }
    uint32_t lookup(uint32_t id) const {
        for (uint32_t i = 0; i < nargs; ++i) {
            if (len[id] != len[args[i]]) continue;
            uint32_t n = 0;
            while (n < len[id] && src[off[id]+n] == src[off[args[i]]+n]) ++n;
            if (n == len[id]) return i;
        }
        return nargs;
    }
    bool emit(uint32_t word) {
        if (used == Output::capacity) return false;
        out->words[used++] = word;
        return true;
    }

    // Validate the whole spelling. A decimal requiring long must decline
    // even when its low 32 bits would fit in a register.
    bool literal(uint32_t id) {
        auto s = src + off[id];
        uint32_t n = len[id], i = 0, base = 10, v = 0;
        if (!n || n > 35) return false;
        bool uns = s[n-1] == 'u' || s[n-1] == 'U';
        if (uns) --n;
        if (n > 1 && s[0] == '0') {
            if (s[1] == 'x' || s[1] == 'X') { base = 16; i = 2; }
            else if (s[1] == 'b' || s[1] == 'B') { base = 2; i = 2; }
            else base = 8;
        }
        if (i >= n) return false;
        for (; i < n; ++i) {
            char c = s[i];
            uint32_t d = c >= '0' && c <= '9' ? c-'0' :
                         c >= 'a' && c <= 'f' ? c-'a'+10 :
                         c >= 'A' && c <= 'F' ? c-'A'+10 : 16;
            if (d >= base || v > (0xffffffffu-d)/base) return false;
            v = v*base+d;
        }
        if (!uns && v > 0x7fffffffu && base == 10) return false;
        uint32_t r = 8 + depth;
        values[depth++] = Value{r, uns || v > 0x7fffffffu};
        return emit(0x52800000u | ((v & 65535) << 5) | r) &&
               (!(v >> 16) || emit(0x72a00000u | ((v >> 16) << 5) | r));
    }

    uint32_t precedence(uint8_t op) const {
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

    // Arguments remain live in w0..w7. Each expression stack slot owns
    // w8..w15 only after its first operation. w16 is the remainder scratch.
    bool reduce() {
        uint8_t op = ops[--top];
        if (!depth) return false;
        auto b = values[--depth];
        uint32_t m = b.reg << 16;
        if (precedence(op) == 9) {
            uint32_t dst = 8 + depth;
            values[depth++] = op == plus ? b : Value{dst, b.uns && op != TK_BANG};
            if (op == plus) return true;
            if (op == TK_BANG)
                return emit(0x7100001fu | (b.reg << 5)) && emit(0x1a9f17e0u | dst);
            return emit((op == neg ? 0x4b0003e0u : 0x2a2003e0u) | m | dst);
        }
        if (!depth) return false;
        auto a = values[depth-1];
        bool uns = a.uns || b.uns;
        uint32_t dst = 8 + depth-1, regs = m | (a.reg << 5);
        uint32_t insn = 0, cc = 16;
        switch (op) {
            case TK_PLUS: insn = 0x0b000000u; break;
            case TK_MINUS: insn = 0x4b000000u; break;
            case TK_STAR: insn = 0x1b007c00u; break;
            case TK_SLASH: insn = uns ? 0x1ac00800u : 0x1ac00c00u; break;
            case TK_PERCENT:
                if (!emit((uns ? 0x1ac00800u : 0x1ac00c00u) | regs | 16)) return false;
                insn = 0x1b008000u;
                regs = m | (a.reg << 10) | (16u << 5);
                break;
            case TK_AMP: insn = 0x0a000000u; break;
            case TK_PIPE: insn = 0x2a000000u; break;
            case TK_CARET: insn = 0x4a000000u; break;
            case TK_SHL: insn = 0x1ac02000u; uns = a.uns; break;
            case TK_SHR: insn = a.uns ? 0x1ac02400u : 0x1ac02800u; uns = a.uns; break;
            case TK_EQ: cc = 0; break;
            case TK_NE: cc = 1; break;
            case TK_LT: cc = uns ? 3 : 11; break;
            case TK_LE: cc = uns ? 9 : 13; break;
            case TK_GT: cc = uns ? 8 : 12; break;
            case TK_GE: cc = uns ? 2 : 10; break;
            default: return false;
        }
        if (cc != 16) {
            if (!emit(0x6b00001fu | regs)) return false; // cmp
            insn = 0x1a9f07e0u | ((cc ^ 1u) << 12); // cset
            regs = 0;
            uns = false;
        }
        values[depth-1] = Value{dst, uns};
        return emit(insn | regs | dst);
    }

    bool signature(ArmJob job, uint32_t limit) {
        pos = job.first;
        end = job.end;
        used = nargs = depth = top = 0;
        if (end - pos > limit || !int_type()) return false;
        // The shared lexer can skip unknown bytes. This fast path must
        // decline any gap other than whitespace, including directives.
        for (uint32_t j = job.first+1; j < end; ++j)
            if (!arm_space(src, off[j-1] + len[j-1], off[j])) return false;
        out->name = pos;
        if (!take(TK_IDENT) || !take(TK_LPAREN)) return false;
        if (!take(TK_VOID) && peek() != TK_RPAREN) {
            do {
                if (nargs == 8) return false;
                arg_unsigned[nargs] = peek() == TK_UNSIGNED;
                if (!int_type() || peek() != TK_IDENT || len[pos] > 128 || lookup(pos) != nargs)
                    return false;
                args[nargs++] = pos++;
            } while (take(TK_COMMA));
        }
        return take(TK_RPAREN) && take(TK_LBRACE);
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
                    if (r != 8+i && !emit(0x2a0003e0u | (r << 16) | (8+i))) return false;
                } while (take(TK_COMMA));
            }
            if (!take(TK_RPAREN)) return false;
            out->arity = depth;
            for (uint32_t i = 0; i < depth; ++i)
                if (!emit(0x2a0003e0u | ((8+i) << 16) | i)) return false;
        } else if (!expression()) return false;
        if (!take(TK_SEMI) || !take(TK_RBRACE) || pos != end) return false;
        if (call) return emit(0x14000000u); // b <symbol>, ARM64_RELOC_BRANCH26
        return result_to_w0() && emit(0xd65f03c0u); // ret
    }

    bool expression() {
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
            if (operand && (op == TK_IDENT || op == TK_INT || op == PENDING_LITERAL)) {
                if (depth == 8) return false;
                if (op == TK_IDENT) {
                    auto r = lookup(pos-1);
                    if (r == nargs) return false;
                    values[depth++] = Value{r, arg_unsigned[r]};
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
        if (r >= 8) {
            // Retarget the final result to w0. A two-part constant also
            // needs the preceding movz to initialize the same register.
            if (!used) return false;
            auto last = out->words[used-1];
            if ((last & 0xff800000u) == 0x72800000u) {
                if (used < 2) return false;
                out->words[used-2] &= ~31u;
            }
            out->words[used-1] = last & ~31u;
        } else if (r && !emit(0x2a0003e0u | (r << 16))) return false;
        return true;
    }

    void compile(ArmJob job) {
        out->count = 0;
        if (parse(job)) out->count = used;
        else out->name = pos < end ? pos : end-1;
    }
};

using ArmParser = ArmEmitter<ArmCode>;
#include "arm64_flow.hpp"
#undef ARM_DEVICE

#ifdef GPUCC_METAL_SHADER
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
static_assert(sizeof(ArmCode) == 400 && sizeof(ArmJob) == 8);
static_assert(sizeof(ArmFlowCode) == 2316 && sizeof(ArmFlowJob) == 140 && sizeof(ArmCall) == 8);
struct ArmSignature { uint32_t type, declared, symbol; };
struct ArmBatch {
    std::vector<ArmJob> leaves;
    std::vector<ArmFlowJob> flow;
    const ArmCode* compact = nullptr;
    const ArmFlowCode* extended = nullptr;
};
struct ArmUnit {
    struct Definition {
        ArmJob range;
        uint32_t body, index;
        bool flow, calls;
    };
    std::vector<Definition> definitions;
    size_t leaves = 0, statements = 0;
    size_t first = 0, flow_first = 0;
    std::unordered_map<std::string_view, ArmSignature> symbols;
    void collect(const TokenStreamSoA&, const TuDesc&);
    void stage(const TokenStreamSoA&, ArmBatch&);
    Bytes object(const TokenStreamSoA&, const TuDesc&, const ArmBatch&);
private:
    void declare(const TokenStreamSoA&, uint32_t start, uint32_t end, uint32_t symbol);
    ArmSignature& resolve(const TokenStreamSoA&, uint32_t token);
};
} // namespace gpucc
#endif
