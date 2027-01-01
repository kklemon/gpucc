// C99 complex numbers use the homogeneous aggregate ABI. Keep a pointer
// to each pair in the expression register, just like other aggregates.
// Scalar operations here use s0..s3 or d0..d3. No Metal FP64 is required.
bool complex_type(uint32_t t) const {
    return (t == ARM_CF32 || t == ARM_CF64) && records[t-ARM_RECORD].numeric == ARM_COMPLEX_PAIR;
}
uint32_t component(uint32_t t) const { return t == ARM_CF32 ? ARM_FLOAT : ARM_DOUBLE; }
uint32_t complex_common(uint32_t a, uint32_t b) const {
    return a == ARM_DOUBLE || b == ARM_DOUBLE || a == ARM_CF64 || b == ARM_CF64 ? ARM_CF64 : ARM_CF32;
}

bool complex_result(uint32_t i, uint32_t t) {
    uint32_t r = 8+i;
    p.values[i] = {r,t};
    return bind(no_site,t,0) && frame_address(r,locals[live-1].offset) &&
           p.emit((t == ARM_CF64 ? 0x6d000400u : 0x2d000400u) | (r << 5));
}
bool imaginary(uint64_t bits, uint32_t t) {
    uint32_t i = p.depth, fp = component(t);
    return p.immediate(bits,fp) && p.to_fp(fp,8+i,1) && p.to_fp(fp,31,0) && complex_result(i,t);
}
bool complex_load(uint32_t i, uint32_t to, uint32_t dst) {
    uint32_t t = p.values[i].type;
    if (!complex_type(t)) {
        uint32_t fp = component(to);
        return t < ARM_PTR && p.convert(i,fp) && p.to_fp(fp,8+i,dst) && p.to_fp(fp,31,dst+1);
    }
    if (!p.emit((t == ARM_CF64 ? 0x6d400000u : 0x2d400000u) |
                ((dst+1) << 10) | ((8+i) << 5) | dst)) return false;
    if (t == to) return true;
    uint32_t cvt = to == ARM_CF64 ? 0x1e22c000u : 0x1e624000u;
    return p.emit(cvt | (dst << 5) | dst) && p.emit(cvt | ((dst+1) << 5) | (dst+1));
}
bool complex_test(uint32_t i, uint32_t t, bool invert) {
    // FCCMP uses NZCV=0 when the first comparison was unequal. NaN
    // compares unordered, so it also counts as a nonzero component.
    uint32_t sf = p.fp_size(component(t));
    p.values[i] = {8+i,invert ? ARM_INT : ARM_BOOL};
    return p.to_fp(component(t),31,3) && p.emit(sf | 0x1e202008u) &&
           p.emit(sf | 0x1e230420u) && p.emit((invert ? 0x1a9f17e0u : 0x1a9f07e0u) | (8+i));
}
__attribute__((noinline)) bool complex_convert(uint32_t i, uint32_t to) {
    uint32_t from = p.values[i].type;
    if (complex_type(to)) return complex_load(i,to,0) && complex_result(i,to);
    if (to >= ARM_PTR || !complex_load(i,from,0)) return false;
    if (to == ARM_BOOL) return complex_test(i,from,false);
    p.values[i].type = component(from);
    return p.from_fp(component(from),0,8+i) && p.convert(i,to);
}

__attribute__((noinline)) bool complex_math(uint8_t op, bool unary) {
    --p.top;
    if (!unary) --p.depth;
    uint32_t i = p.depth-1, a = p.values[i].type, b = unary ? a : p.values[i+1].type;
    uint32_t t = complex_common(a,b), sf = p.fp_size(component(t));
    if (!complex_load(i,t,0)) return false;
    if (unary) {
        if (op == TK_BANG) return complex_test(i,t,true);
        if (op == ArmEmitter<ArmFlowCode>::plus) return true;
        if (op != ArmEmitter<ArmFlowCode>::neg && op != TK_TILDE) return false;
        // The GNU ~ operator conjugates its operand.
        if (op != TK_TILDE && !p.emit(sf | 0x1e214000u)) return false;
        return p.emit(sf | 0x1e214021u) && complex_result(i,t);
    }
    if (!complex_load(i+1,t,2)) return false;
    if (op == TK_EQ || op == TK_NE) {
        p.values[i] = {8+i,ARM_INT};
        return p.emit(sf | 0x1e222000u) && p.emit(sf | 0x1e230420u) &&
               p.emit((op == TK_EQ ? 0x1a9f17e0u : 0x1a9f07e0u) | (8+i));
    }
    if (op == TK_PLUS || op == TK_MINUS) {
        uint32_t insn = sf | (op == TK_PLUS ? 0x1e202800u : 0x1e203800u);
        if (!p.emit(insn | (2u << 16))) return false;
        if (!complex_type(a)) {
            if (!p.emit(sf | (op == TK_PLUS ? 0x1e204061u : 0x1e214061u))) return false;
        } else if (complex_type(b) && !p.emit(insn | (3u << 16) | 33)) return false;
    } else if (op == TK_STAR || op == TK_SLASH) {
        if (!complex_type(b)) {
            uint32_t insn = sf | (op == TK_STAR ? 0x1e220800u : 0x1e221800u);
            if (!p.emit(insn) || !p.emit(insn | 33)) return false;
        } else if (!complex_type(a) && op == TK_STAR) {
            if (!p.emit(sf | 0x1e230801u) || !p.emit(sf | 0x1e220800u)) return false;
        } else {
            // compiler-rt handles exceptional products and scaled division.
            uint32_t helper = (op == TK_STAR ? 8u : 10u) + uint32_t(t == ARM_CF64);
            if (!numeric_call(helper,i)) return false;
        }
    } else return false;
    return complex_result(i,t);
}
