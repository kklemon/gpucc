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

// Compute the exact two-word result before comparing it with the extended
// value stored through the third operand. Each input has its own signedness.
__attribute__((noinline)) bool overflow(uint8_t op, uint32_t i) {
    if (p.depth != i+3 || !read(i+2)) return false;
    uint32_t t = p.values[i+2].type;
    if (t < ARM_PTR || t >= ARM_PTR+ARM_BOOL) return false;
    t -= ARM_PTR;
    uint32_t a = 8+i, b = a+1, dst = b+1;
    uint32_t ta = p.values[i].type, tb = p.values[i+1].type;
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
                   !(k+2 < p.end && p.kind[k+2] == TK_STAR && p.alias_type(k) != ARM_INVALID)) {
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

// Naturally aligned integer and pointer atomics. Acquire/release instructions
// also implement sequentially consistent loads and stores on AArch64.
__attribute__((noinline)) bool atomic_access(bool store, uint32_t i) {
    if (p.depth != i+1+uint32_t(store) || !read(p.depth-1) || !p.take(TK_COMMA) ||
        (p.peek() != TK_INT && p.peek() != PENDING_LITERAL)) return false;
    auto order = arm_number(p.src+p.off[p.pos],p.len[p.pos]);
    ++p.pos;
    if (order.type == ARM_INVALID || !p.take(TK_RPAREN)) return false;
    if (order.value != 0 && order.value != 5 &&
        (store ? order.value != 3 : (order.value != 1 && order.value != 2))) return false;
    uint32_t ptr = p.values[i].type;
    if (ptr < ARM_PTR || arm_callback(ptr) || arm_record(ptr)) return false;
    uint32_t t = arm_pointee(ptr), addr = 8+i, reg = addr+uint32_t(store);
    if (t == ARM_VOID || arm_record(t) || arm_fp(t) || (store && !p.convert(i+1,t))) return false;
    uint32_t size = arm_size(t);
    if (!order.value) {
        if (!memory(store,t,reg,addr)) return false;
    } else {
        uint32_t width = size == 8 ? 3u : size == 4 ? 2u : size == 2 ? 1u : 0u;
        if (!p.emit((store ? 0x089ffc00u : 0x08dffc00u) | (width << 30) | (addr << 5) | reg)) return false;
        if (!store && size < 4 && !(t & 1) &&
            !p.emit(0x13000000u | ((size*8-1) << 10) | (addr << 5) | addr)) return false;
    }
    p.depth = i+1;
    p.values[i] = {addr,store ? uint32_t(ARM_VOID) : t};
    return true;
}
