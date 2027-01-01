// Included in ArmFlowParser. Count operations return int even for 64-bit
// operands. RBIT and CLZ preserve NZCV for the zero-input case of ffs.
bool bit_count(uint8_t op, uint32_t i) {
    bool wide = op == TK_BUILTIN_FFSLL || op == TK_BUILTIN_POPCOUNTLL ||
                op == TK_BUILTIN_CTZLL || op == TK_BUILTIN_CLZLL;
    if (!p.convert(i,wide ? ARM_ULONG : ARM_UINT)) return false;
    uint32_t r = 8+i, rr = (r << 5) | r, sf = wide ? 0x80000000u : 0;
    p.values[i].type = ARM_INT;
    if (op == TK_BUILTIN_POPCOUNT || op == TK_BUILTIN_POPCOUNTLL)
        return p.emit((wide ? 0x9e670010u : 0x1e270010u) | (r << 5)) &&
               p.emit(0x0e205a10u) && p.emit(0x0e31ba10u) && p.emit(0x0e013e00u | r);
    bool ffs = op == TK_BUILTIN_FFS || op == TK_BUILTIN_FFSLL;
    if (ffs && !p.emit(sf | 0x7100001fu | (r << 5))) return false;
    if ((ffs || op == TK_BUILTIN_CTZ || op == TK_BUILTIN_CTZLL) &&
        !p.emit(sf | 0x5ac00000u | rr)) return false;
    return p.emit(sf | 0x5ac01000u | rr) && (!ffs || p.emit(0x1a8007e0u | (r << 16) | r));
}

// Inputs in x0:x1 and x2:x3 are extended independently by pair_load.
// Keep the full result in x4..x7 so narrowing works for any combination
// of signedness, even when both inputs are wider than the output.
__attribute__((noinline)) bool pair_overflow(uint8_t op, uint32_t i, uint32_t t) {
    bool ua = p.values[i].type & 1, ub = p.values[i+1].type & 1;
    if (!pair_load(i,0) || !pair_load(i+1,2)) return false;
    if (op == TK_BUILTIN_MUL_OVF) {
        // Low and high products, then the two cross products with carry.
        if (!p.emit(0x9b027c04u) || !p.emit(0x9bc27c05u) ||
            !p.emit(0x9b037c26u) || !p.emit(0x9bc37c27u)) return false;
        for (uint32_t j = 0; j < 2; ++j)
            if (!p.emit(j ? 0x9b027c30u : 0x9b037c10u) || !p.emit(j ? 0x9bc27c31u : 0x9bc37c11u) ||
                !p.emit(0xab1000a5u) || !p.emit(0xba1100c6u) || !p.emit(0x9a1f00e7u)) return false;
        // Each negative operand contributes minus the other operand to
        // the upper 128 bits. Mask it with the sign, without branching.
        if (!ua && (!p.emit(0x8a81fc50u) || !p.emit(0x8a81fc71u) ||
                    !p.emit(0xeb1000c6u) || !p.emit(0xda1100e7u))) return false;
        if (!ub && (!p.emit(0x8a83fc10u) || !p.emit(0x8a83fc31u) ||
                    !p.emit(0xeb1000c6u) || !p.emit(0xda1100e7u))) return false;
    } else {
        uint32_t sub = op == TK_BUILTIN_SUB_OVF ? 0x40000000u : 0;
        if (!p.emit(ua ? 0xaa1f03e6u : 0x937ffc26u) || !p.emit(ub ? 0xaa1f03e7u : 0x937ffc67u) ||
            !p.emit(sub | 0xab020004u) || !p.emit(sub | 0xba030025u) ||
            !p.emit(sub | 0x9a0700c6u) || !p.emit(0x937ffcc7u)) return false;
    }
    // Compare discarded bits with the sign or zero extension of the
    // stored result. CCMP propagates a mismatch through the remaining words.
    uint32_t dst = 10+i;
    if (integer128(t)) {
        if (!p.emit(0xa9001404u | (dst << 5)) || !p.emit((t & 1) ? 0xaa1f03e0u : 0x937ffca0u) ||
            !p.emit(0xeb0000dfu)) return false;
    } else {
        if (!memory(true,t,4,dst) ||
            !p.emit(((t & 1) ? 0xd3400080u : 0x93400080u) | ((8*arm_size(t)-1) << 10)) ||
            !p.emit(0xeb04001fu) || !p.emit((t & 1) ? 0xaa1f03e0u : 0x937ffc00u) ||
            !p.emit(0xfa4000a0u) || !p.emit(0xfa4000c0u)) return false;
    }
    p.depth = i+1;
    p.values[i] = {8+i,ARM_BOOL};
    return p.emit(0xfa4000e0u) && p.emit(0x1a9f07e0u | (8+i));
}

// Compute the exact two-word result before comparing it with the extended
// value stored through the third operand. Each input has its own signedness.
__attribute__((noinline)) bool overflow(uint8_t op, uint32_t i) {
    if (p.depth != i+3 || !read(i+2)) return false;
    uint32_t ptr = p.values[i+2].type, t = arm_pointee(ptr);
    if ((ptr < ARM_PTR || ptr >= ARM_PTR+ARM_BOOL) && !integer128(t)) return false;
    uint32_t a = 8+i, b = a+1, dst = b+1;
    uint32_t ta = p.values[i].type, tb = p.values[i+1].type;
    if (integer128(t) || integer128(ta) || integer128(tb)) return pair_overflow(op,i,t);
    if (ta >= ARM_VOID || tb >= ARM_VOID ||
        !p.convert(i,ARM_LONG) || !p.convert(i+1,ARM_LONG)) return false;
    uint32_t ab = (a << 5) | (b << 16);
    if (op == TK_BUILTIN_MUL_OVF) {
        if (!p.emit(0x9b007c10u | ab) || !p.emit(0x9bc07c11u | ab) ||
            !memory(true,t,16,dst)) return false;
        // Turn the unsigned high product into a mixed-sign high product.
        if (!(ta & 1) && (!p.emit(0x8a80fc00u | (a << 16) | (b << 5) | dst) ||
                          !p.emit(0xcb000231u | (dst << 16)))) return false;
        if (!(tb & 1) && (!p.emit(0x8a80fc00u | (b << 16) | (a << 5) | dst) ||
                          !p.emit(0xcb000231u | (dst << 16)))) return false;
    } else {
        uint32_t sub = op == TK_BUILTIN_SUB_OVF ? 0x40000000u : 0;
        if (!p.emit(sub | 0xab000010u | ab) ||
            !p.emit((ta & 1) ? 0xaa1f03f1u : 0x937ffc11u | (a << 5)) ||
            (!(tb & 1) && !p.emit(0x937ffc00u | (b << 5) | b)) ||
            !p.emit(sub | 0x9a000231u | (((tb & 1) ? 31u : b) << 16)) ||
            !memory(true,t,16,dst)) return false;
    }
    p.depth = i+1;
    p.values[i] = {a, ARM_BOOL};
    return p.emit(((t & 1) ? 0xd3400200u : 0x93400200u) | ((8*arm_size(t)-1) << 10) | a) &&
           p.emit(0xeb10001fu | (a << 5)) &&
           ((t & 1) || p.emit(0x937ffc00u | (a << 5) | b)) &&
           p.emit(0xfa400220u | (((t & 1) ? 31u : b) << 16)) &&
           p.emit(0x1a9f07e0u | a);
}

// The signature stream includes calls in unselected arms. Consume their
// slots without emitting any code, just as the host skips constant queries.
bool skip_to(uint32_t end) {
    if (end < p.pos || end > p.end) return false;
    while (p.pos < end) {
        uint32_t k = p.pos++;
        if (p.kind[k] == TK_BUILTIN_CONSTANT_P || p.kind[k] == TK_BUILTIN_CHOOSE_EXPR) {
            while (binding < job->bindings && refs[binding].token < k) ++binding;
            if (binding >= job->bindings || refs[binding].token != k || refs[binding].index != ARM_EVAL) return false;
            p.pos = refs[binding++].upper;
            if (p.pos > end) return false;
        } else if ((p.kind[k] == TK_IDENT || arm_memory_builtin(p.kind[k])) &&
                   p.peek() == TK_LPAREN && p.kind[k-1] != TK_DOT && p.kind[k-1] != TK_ARROW &&
                   p.alias_type(k) != ARM_ATOMIC_SPEC && !(k+2 < p.end && p.kind[k+2] == TK_STAR && p.alias_type(k) != ARM_INVALID)) {
            if (target == job->targets) return false;
            ++target;
        }
    }
    return true;
}

// Find the selected operand first. It can be an lvalue or contain nested
// selections, handled by the ordinary expression stack in source order.
__attribute__((noinline)) bool selection(bool generic, uint32_t selector) {
    if (p.top == ARM_OPERATORS) return false;
    uint32_t start = p.pos, chosen = no_site, stop = 0, fallback = no_site, past = 0;
    uint32_t count = 0;
    do {
        bool use = count == (selector ? 0u : 1u);
        bool other = generic && p.take(TK_DEFAULT);
        if (generic) {
            if (!other) {
                uint32_t type = arm_pointer(p,arm_specifier(p));
                if (type == ARM_INVALID) return false;
                use = type == selector;
            }
            if (!p.take(TK_COLON)) return false;
        }
        uint32_t first = p.pos, nested = 0;
        while (p.pos < p.end) {
            uint8_t op = p.peek();
            if (!nested && (op == TK_COMMA || op == TK_RPAREN)) break;
            if (op == TK_LPAREN || op == TK_LBRACE || op == TK_LBRACK) ++nested;
            if (op == TK_RPAREN || op == TK_RBRACE || op == TK_RBRACK) {
                if (!nested) return false;
                --nested;
            }
            ++p.pos;
        }
        if (p.pos == first || p.pos == p.end) return false;
        if (other) {
            if (fallback != no_site) return false;
            fallback = first;
            past = p.pos;
        } else if (use) {
            if (chosen != no_site) return false;
            chosen = first;
            stop = p.pos;
        }
        ++count;
    } while (p.take(TK_COMMA));
    if (!p.take(TK_RPAREN) || (!generic && count != 2)) return false;
    if (chosen == no_site) { chosen = fallback; stop = past; }
    marks[p.top] = Mark{p.pos,p.depth,stop,0};
    p.ops[p.top++] = TK_BUILTIN_CHOOSE_EXPR;
    p.pos = start;
    return chosen != no_site && skip_to(chosen);
}

bool constant_argument(ARM_THREAD uint32_t& value, uint32_t limit = 5) {
    if (p.peek() == TK_IDENT && lookup(p.pos) == live) {
        while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
        if (binding == job->bindings || refs[binding].token != p.pos || refs[binding].index != ARM_ENUM)
            return false;
        value = refs[binding++].upper;
        ++p.pos;
        return value <= limit;
    }
    if (p.peek() != TK_INT && p.peek() != PENDING_LITERAL) return false;
    auto c = arm_number(p.src+p.off[p.pos],p.len[p.pos]);
    ++p.pos;
    if (c.type == ARM_INVALID || c.value > limit) return false;
    value = uint32_t(c.value);
    return true;
}

#include "arm64_atomic.hpp"


// Stack and cache builtins use the same expression stack as other unary
// operators. Only frame zero is guaranteed to have a frame record.
bool frame_builtin(uint8_t op) {
    if (!p.take(TK_LPAREN) || p.depth == 8) return false;
    uint32_t level;
    if (!constant_argument(level,0) || !p.take(TK_RPAREN)) return false;
    uint32_t r = 8+p.depth;
    p.values[p.depth++] = {r,ARM_PTR+ARM_VOID};
    return op == TK_BUILTIN_RET_ADDR ? memory(false,ARM_LONG,r,29,8) : p.emit(0xaa1d03e0u | r);
}

__attribute__((noinline)) bool stack_builtin(uint32_t i, uint8_t op) {
    if (p.depth != i+1 || !read(i)) return false;
    uint32_t r = 8+i;
    if (op == TK_BUILTIN_PREFETCH) {
        uint32_t write = 0, locality = 3;
        if (p.take(TK_COMMA)) {
            if (!constant_argument(write,1)) return false;
            if (p.take(TK_COMMA) && !constant_argument(locality,3)) return false;
        }
        if (!p.take(TK_RPAREN) || p.values[i].type < ARM_PTR || arm_record(p.values[i].type)) return false;
        p.values[i].type = ARM_VOID;
        uint32_t hint = locality ? 2*(3-locality) : 1u;
        return p.emit(0xf9800000u | (r << 5) | (write << 4) | hint);
    }
    if (!p.take(TK_RPAREN)) return false;
    if (op == TK_BUILTIN_EXTRACT_RET) return p.convert(i,ARM_PTR+ARM_VOID);
    if (p.values[i].type >= ARM_VOID || !p.convert(i,ARM_ULONG)) return false;

    // Reserve 16-byte-aligned space for the rest of the function. Deep
    // expressions have a few live words just above SP. Move those down
    // with SP so their pops cannot consume the allocated buffer.
    uint32_t spills = 0;
    for (uint32_t k = 0; k < p.top; ++k) {
        uint8_t prior = p.ops[k];
        if (assignment(prior)) spills += marks[k].site;
        else if ((prior == TK_LBRACK || (p.precedence(prior) && p.precedence(prior) < 9)) &&
            marks[k].site == no_site) ++spills;
    }
    uint32_t pair = (r << 5) | r;
    if ((spills && !p.emit(0x910003f0u)) ||
        !p.emit(0x91003c00u | pair) || !p.emit(0x927cec00u | pair) ||
        !p.emit(0xcb2063ffu | (r << 16))) return false;
    for (uint32_t k = 0; k < spills; ++k)
        if (!memory(false,ARM_LONG,17,16,k*16) || !memory(true,ARM_LONG,17,31,k*16)) return false;
    if (!p.emit(0x910003e0u | (spills << 14) | r)) return false;
    // An enclosing VLA scope cannot reclaim the new allocation on exit.
    if (has_vla) {
        for (uint32_t k = 0; k < live; ++k)
            if ((locals[k].type & dynamic_array) &&
                !memory(true,ARM_LONG,r,19,locals[k].offset+8)) return false;
    }
    p.values[i] = {r,ARM_PTR+ARM_VOID};
    return true;
}

// Emit packed scalar log records. The 16-bit header contains flags
// and count, followed by a descriptor and unaligned value per field.
__attribute__((noinline)) bool log_argument(Mark m, ARM_THREAD bool& operand) {
    ARM_DEVICE const auto& format = signatures[m.site];
    if (p.depth <= m.base || !read(p.depth-1)) return false;
    uint32_t n = p.depth-m.base;
    if (n < format.arity+2u) {
        if (!p.take(TK_COMMA)) return false;
        operand = true;
        return true;
    }
    if (n != format.arity+2u || !p.take(TK_RPAREN)) return false;
    uint32_t t = p.values[m.base].type;
    if (t != ARM_VOID+ARM_PTR && (t < ARM_PTR || !arm_char_array(arm_pointee(t)) ||
                                  arm_size(arm_pointee(t)) != 1)) return false;
    uint32_t dest = (8+m.base) << 5;
    uint32_t offset = 0;
    for (uint32_t i = 0; i <= format.arity; ++i) {
        uint32_t item = i ? format.args[i-1] : format.args[5];
        if (!p.emit(0x52800010u | (item << 5)) ||
            !p.emit(0x78000010u | (offset << 12) | dest)) return false; // sturh w16
        offset += 2;
        if (!i) continue;
        uint32_t index = m.base+1+i, width = item >> 8;
        auto value = arm_default_argument(p.values[index].type);
        if (value >= ARM_VOID || arm_size(value) != width || !coerce(index,value)) return false;
        if (!p.emit((width == 4 ? 0xb8000000u : 0xf8000000u) |
                    (offset << 12) | dest | (8+index))) return false;
        offset += width;
    }
    --p.top;
    p.depth = m.base+1;
    p.values[m.base] = {8+m.base,ARM_VOID+ARM_PTR};
    operand = false;
    return true;
}

bool special_value(Mark m) {
    uint32_t i = m.base;
    if (m.signature == ARM_LOCK_FREE) {
        if (p.depth != i+1 || !read(i) || p.values[i].type >= ARM_VOID) return false;
        uint32_t r = 8+i;
        // Clang recognizes constant native widths including 16 bytes.
        // For a runtime width use Darwin's compiler-rt query, which
        // can report a smaller set than the target-specific compiler.
        if (p.used == m.site+1 && (p.instruction(m.site) & 0x7fe0001fu) == (0x52800000u | r)) {
            uint32_t n = (p.instruction(m.site) >> 5) & 65535;
            if (n && n <= 16 && !(n & (n-1))) {
                --p.used;
                --p.depth;
                return p.immediate(1,ARM_BOOL);
            }
        }
        if (!coerce(i,ARM_ULONG) || !p.emit(0xaa0003e0u | (r << 16)) ||
            !p.emit(0xaa1f03e1u) || !numeric_call(12,i)) return false;
        p.values[i] = {r,ARM_BOOL};
        return p.emit(0x2a0003e0u | r);
    }
    if (m.signature == ARM_ASSUME) {
        if (p.depth != i+1 || !read(i) || arm_record(p.values[i].type)) return false;
        // Assumptions are hints, and their arguments are unevaluated.
        p.used = m.site;
        p.out->calls = m.first;
        p.values[i] = {8+i,ARM_VOID};
        return true;
    }
    if (m.signature == ARM_PARITY || m.signature == ARM_PARITY64) {
        uint32_t r = 8+i;
        return p.depth == i+1 && read(i) &&
               bit_count(m.signature == ARM_PARITY ? TK_BUILTIN_POPCOUNT : TK_BUILTIN_POPCOUNTLL,i) &&
               p.emit(0x12000000u | (r << 5) | r);
    }
    if (m.signature == ARM_FABSF || m.signature == ARM_FABS) {
        uint32_t t = m.signature == ARM_FABSF ? ARM_FLOAT : ARM_DOUBLE;
        return p.depth == i+1 && read(i) && coerce(i,t) && p.to_fp(t,8+i,16) &&
               p.emit(0x1e20c210u | p.fp_size(t)) && p.from_fp(t,16,8+i);
    }
    bool wide = m.signature == ARM_ROL64 || m.signature == ARM_ROR64;
    uint32_t t = wide ? ARM_ULONG : ARM_UINT;
    if (p.depth != i+2 || !read(i+1) || !p.convert(i,t) || !p.convert(i+1,t)) return false;
    --p.depth;
    uint32_t r = 8+i, sf = wide ? 0x80000000u : 0;
    if ((m.signature == ARM_ROL32 || m.signature == ARM_ROL64) &&
        !p.emit(sf | 0x4b0003e0u | ((r+1) << 16) | (r+1))) return false;
    return p.emit(sf | 0x1ac02c00u | ((r+1) << 16) | (r << 5) | r);
}
