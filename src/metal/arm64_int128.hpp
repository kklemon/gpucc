// Included in ArmFlowParser. Wide scalar values have a 16-byte home in
// the fixed frame. The arithmetic below runs only between ABI transfers.
// x0:x1 and x2:x3 hold low:high halves, leaving x8..x15 live for parents.
bool integer128(uint32_t t) const {
    return (t == ARM_I128 || t == ARM_U128) && records[t-ARM_RECORD].numeric == ARM_INTEGER_PAIR;
}
bool pair_load(uint32_t i, uint32_t dst) {
    uint32_t t = p.values[i].type, reg = 8+i;
    if (integer128(t))
        return p.emit(0xa9400000u | ((dst+1) << 10) | (reg << 5) | dst);
    return t < ARM_VOID && p.convert(i,ARM_LONG) &&
           p.emit(0xaa0003e0u | (reg << 16) | dst) &&
           p.emit(((t & 1) ? 0xaa1f03e0u : 0x937ffc00u | (dst << 5)) | (dst+1));
}
bool pair_result(uint32_t i, uint32_t t) {
    uint32_t r = 8+i;
    p.values[i] = {r,t};
    return bind(no_site,t,0) && frame_address(r,locals[live-1].offset) &&
           p.emit(0xa9000400u | (r << 5)); // stp x0,x1,[r]
}

__attribute__((noinline)) bool numeric_call(uint32_t helper, uint32_t live_regs) {
    if (p.out->calls >= job->targets+job->bindings+job->extra_sites) return false;
    uint32_t n = (live_regs+1) & ~1u;
    for (uint32_t j = 0; j < n; j += 2)
        if (!p.emit(0xa9bf03e0u | ((9+j) << 10) | (8+j))) return false;
    sites[p.out->calls++] = {p.used | ARM_RUNTIME_SITE,helper};
    if (!p.emit(0x94000000u)) return false;
    while (n) {
        n -= 2;
        if (!p.emit(0xa8c103e0u | ((9+n) << 10) | (8+n))) return false;
    }
    return true;
}

// Compiler-rt performs the correctly rounded 128-bit FP conversions.
// Save every live expression pair, including a right operand above i.
__attribute__((noinline)) bool pair_float(uint32_t i, uint32_t to) {
    uint32_t from = p.values[i].type, r = 8+i;
    bool fix = arm_fp(from);
    uint32_t fp = fix ? from : to;
    uint32_t helper = (fix ? 4u : 0u) + ((fix ? to : from) == ARM_U128 ? 2u : 0u) +
                      uint32_t(fp == ARM_DOUBLE);
    if (fix ? !p.to_fp(fp,r,0) : !pair_load(i,0)) return false;
    if (!numeric_call(helper,p.depth)) return false;
    if (fix) return pair_result(i,to);
    p.values[i] = {r,to};
    return p.from_fp(to,0,r);
}

__attribute__((noinline)) bool coerce(uint32_t i, uint32_t to) {
    uint32_t from = p.values[i].type, r = 8+i;
    if (from == to || to == ARM_VOID) return p.convert(i,to);
    // An unspecified array bound in a callback prototype is compatible
    // with a completed row of the same element type. Two different fixed
    // bounds, or differences elsewhere in the signature, still conflict.
    if (arm_callback(from) && arm_callback(to)) {
        ARM_DEVICE const auto& a = signatures[job->first_callback+from-ARM_CALLBACK];
        ARM_DEVICE const auto& b = signatures[job->first_callback+to-ARM_CALLBACK];
        if (a.result != b.result) return false;
        if (a.variadic == ARM_UNPROTOTYPED || b.variadic == ARM_UNPROTOTYPED) {
            if (!arm_default_signature(a) || !arm_default_signature(b)) return false;
            p.values[i].type = to;
            return true;
        }
        if (a.arity != b.arity || a.variadic != b.variadic) return false;
        for (uint32_t n = 0; n < a.arity; ++n) {
            if (a.args[n] == b.args[n]) continue;
            uint32_t x = arm_pointee(a.args[n]), y = arm_pointee(b.args[n]);
            if (!arm_record(x) || !arm_record(y)) return false;
            ARM_DEVICE const auto& u = records[x-ARM_RECORD];
            ARM_DEVICE const auto& v = records[y-ARM_RECORD];
            if (u.count || v.count || fields[u.first_field].type != fields[v.first_field].type ||
                !(fields[u.first_field].bits & fields[v.first_field].bits & ARM_ARRAY_FIELD) ||
                (u.size && v.size)) return false;
        }
        p.values[i].type = to;
        return true;
    }
    if (complex_type(from) || complex_type(to)) return complex_convert(i,to);
    if (integer128(to)) {
        if (from == ARM_HALF && !p.convert(i,ARM_FLOAT)) return false;
        if (arm_fp(from)) return pair_float(i,to);
        if (integer128(from)) {
            p.values[i].type = to;
            return true;
        }
        return pair_load(i,0) && pair_result(i,to);
    }
    if (integer128(from)) {
        // Narrowing can happen while other ABI registers already contain
        // outgoing arguments. Use only this value's register and x16.
        if (to == ARM_HALF) return pair_float(i,ARM_FLOAT) && p.convert(i,to);
        if (arm_fp(to)) return pair_float(i,to);
        if (arm_record(to)) return false;
        if (to == ARM_BOOL && !memory(false,ARM_LONG,16,r,8)) return false;
        if (!memory(false,ARM_LONG,r,r) ||
            (to == ARM_BOOL && !p.emit(0xaa100000u | (r << 5) | r))) return false;
        p.values[i].type = ARM_ULONG;
    }
    return p.convert(i,to);
}

bool pair_shift(bool left, bool uns) {
    // Move whole halves first. Variable shifts use the low six bits.
    // Shift the carried half by 1 and then by ~n so a zero shift works.
    if (!p.emit(0xf101005fu)) return false; // cmp x2,#64
    if (left)
        return p.emit(0x9a812001u) && p.emit(0x9a8023e0u) && p.emit(0xaa2203e3u) &&
               p.emit(0xd341fc04u) && p.emit(0x9ac32484u) && p.emit(0x9ac22021u) &&
               p.emit(0xaa040021u) && p.emit(0x9ac22000u);
    return p.emit(uns ? 0xaa1f03e4u : 0x937ffc24u) &&
           p.emit(0x9a802020u) && p.emit(0x9a812081u) && p.emit(0xaa2203e3u) &&
           p.emit(0xd37ff824u) && p.emit(0x9ac32084u) && p.emit(0x9ac22400u) &&
           p.emit(0xaa040000u) && p.emit(uns ? 0x9ac22421u : 0x9ac22821u);
}

__attribute__((noinline)) bool pair_divide(bool remainder, bool uns) {
    if (!uns) {
        // Take absolute values with a sign mask per operand. The
        // remainder follows the dividend, the quotient the XOR of signs.
        if (!p.emit(0x937ffc26u) || !p.emit(0x937ffc67u) ||
            !p.emit(0xca060000u) || !p.emit(0xca060021u) ||
            !p.emit(0xeb060000u) || !p.emit(0xda060021u) ||
            !p.emit(0xca070042u) || !p.emit(0xca070063u) ||
            !p.emit(0xeb070042u) || !p.emit(0xda070063u) ||
            (!remainder && !p.emit(0xca0700c6u))) return false;
    }
    // Shift the next dividend bit into the remainder x4:x5. Subtract
    // tentatively into x17:x7 and append the carry to the quotient.
    if (!p.emit(0xd2801010u) || !p.emit(0xaa1f03e4u) || !p.emit(0xaa1f03e5u) ||
        !p.emit(0xab000000u) || !p.emit(0xba010021u) || !p.emit(0xba040084u) ||
        !p.emit(0x9a0500a5u) || !p.emit(0xeb020091u) || !p.emit(0xfa0300a7u) ||
        !p.emit(0x9a842224u) || !p.emit(0x9a8520e5u) || !p.emit(0x9a1f0000u) ||
        !p.emit(0xf1000610u) || !p.emit(0x54fffec1u)) return false; // b.ne #-40
    if (remainder && (!p.emit(0xaa0403e0u) || !p.emit(0xaa0503e1u))) return false;
    return uns || (p.emit(0xca060000u) && p.emit(0xca060021u) &&
                   p.emit(0xeb060000u) && p.emit(0xda060021u));
}

bool pair_increment(uint32_t i, uint32_t t, bool add, bool postfix) {
    if (!(p.values[i].type & ARM_LVALUE)) return false;
    p.values[i].type = t;
    if (!pair_load(i,0) || !p.emit(0xaa0003f1u | ((8+i) << 16))) return false;
    if (postfix && !pair_result(i,t)) return false;
    if (!p.emit(add ? 0xb1000400u : 0xf1000400u) ||
        !p.emit(add ? 0x9a1f0021u : 0xda1f0021u) || !p.emit(0xa9000620u)) return false;
    return postfix || pair_result(i,t);
}

__attribute__((noinline)) bool arithmetic() {
    uint32_t i = p.depth-1;
    uint8_t op = p.ops[p.top-1];
    bool unary = p.precedence(op) == 9;
    if (!unary && !i) return false;
    uint32_t b = p.values[i].type, a = unary ? b : p.values[i-1].type;
    if (vector_type(a) || vector_type(b)) return vector_math(op,unary);
    if (complex_type(a) || complex_type(b)) return complex_math(op,unary);
    if (!integer128(a) && !integer128(b)) return p.reduce();
    if (arm_fp(a) || arm_fp(b)) {
        if (!coerce(arm_fp(a) ? i : i-1,arm_fp(a) ? a : b)) return false;
        return p.reduce();
    }
    if ((a >= ARM_PTR && !arm_record(a)) || (b >= ARM_PTR && !arm_record(b))) {
        if (op != TK_PLUS && op != TK_MINUS) return false;
        return coerce(integer128(a) ? i-1 : i,ARM_LONG) && p.reduce();
    }
    bool shift = op == TK_SHL || op == TK_SHR;
    if (shift && !integer128(a)) return coerce(i,ARM_UINT) && p.reduce();
    --p.top;
    if (!unary) { --i; --p.depth; }
    if (!pair_load(i,0) || (!unary && !pair_load(i+1,2))) return false;
    bool uns = a == ARM_U128 || (!shift && b == ARM_U128);
    uint32_t cc = 16;
    switch (op) {
        case ArmEmitter<ArmFlowCode>::plus: return true;
        case ArmEmitter<ArmFlowCode>::neg:
            if (!p.emit(0xeb0003e0u) || !p.emit(0xda0103e1u)) return false;
            break;
        case TK_TILDE:
            if (!p.emit(0xaa2003e0u) || !p.emit(0xaa2103e1u)) return false;
            break;
        case TK_BANG:
            if (!p.emit(0xaa010000u) || !p.emit(0xf100001fu)) return false;
            cc = 0;
            break;
        case TK_PLUS:
            if (!p.emit(0xab020000u) || !p.emit(0x9a030021u)) return false;
            break;
        case TK_MINUS:
            if (!p.emit(0xeb020000u) || !p.emit(0xda030021u)) return false;
            break;
        case TK_STAR:
            // umulh and two cross products give the high 64 bits.
            if (!p.emit(0x9bc27c04u) || !p.emit(0x9b021024u) ||
                !p.emit(0x9b031001u) || !p.emit(0x9b027c00u)) return false;
            break;
        case TK_SLASH: case TK_PERCENT:
            if (!pair_divide(op == TK_PERCENT,uns)) return false;
            break;
        case TK_AMP: case TK_PIPE: case TK_CARET: {
            uint32_t code = op == TK_AMP ? 0x8a000000u : op == TK_PIPE ? 0xaa000000u : 0xca000000u;
            if (!p.emit(code | 0x20000u) || !p.emit(code | 0x30021u)) return false;
            break;
        }
        case TK_SHL: case TK_SHR:
            if (!pair_shift(op == TK_SHL,uns)) return false;
            break;
        case TK_EQ: case TK_NE:
            if (!p.emit(0xeb02001fu) || !p.emit(0xfa430020u)) return false;
            cc = uint32_t(op == TK_NE);
            break;
        case TK_LT: case TK_GE: case TK_GT: case TK_LE: {
            bool reverse = op == TK_GT || op == TK_LE;
            if (!p.emit(reverse ? 0xeb00005fu : 0xeb02001fu) ||
                !p.emit(reverse ? 0xfa01007fu : 0xfa03003fu)) return false;
            cc = (uns ? 3u : 11u) ^ uint32_t(op == TK_LE || op == TK_GE);
            break;
        }
        default: return false;
    }
    if (cc == 16) return pair_result(i,uns ? ARM_U128 : ARM_I128);
    p.values[i] = {8+i,ARM_INT};
    return p.emit(0x1a9f07e0u | ((cc ^ 1u) << 12) | (8+i));
}
