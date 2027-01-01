// Included in ArmEmitter. Keep scalar FP bits in the same expression
// registers as integers. v16 and v17 are volatile scratch registers. The
// Metal compiler only emits instructions, so doubles need no GPU FP64.
static uint32_t fp_size(uint32_t t) { return t == ARM_DOUBLE ? 0x00400000u : t == ARM_HALF ? 0x00c00000u : 0; }
bool to_fp(uint32_t t, uint32_t gpr, uint32_t fp) {
    return emit((t == ARM_DOUBLE ? 0x9e670000u : t == ARM_HALF ? 0x1ee70000u : 0x1e270000u) | (gpr << 5) | fp);
}
bool from_fp(uint32_t t, uint32_t fp, uint32_t gpr) {
    return emit((t == ARM_DOUBLE ? 0x9e660000u : t == ARM_HALF ? 0x1ee60000u : 0x1e260000u) | (fp << 5) | gpr);
}
bool fp_test(Value v, bool invert) {
    return to_fp(v.type, v.reg, 16) && emit(0x1e202208u | fp_size(v.type)) &&
           emit((invert ? 0x1a9f17e0u : 0x1a9f07e0u) | v.reg);
}
bool fp_convert(Value v, uint32_t to) {
    if (v.type >= ARM_PTR || to >= ARM_PTR) return false;
    if (to == ARM_BOOL) return fp_test(v, false);
    if (arm_fp(v.type)) {
        if (!to_fp(v.type, v.reg, 16)) return false;
        if (arm_fp(to)) {
            uint32_t op = to == ARM_HALF ? 0x1e23c210u : to == ARM_DOUBLE ? 0x1e22c210u : 0x1e224210u;
            return emit(op | fp_size(v.type)) && from_fp(to, 16, v.reg);
        }
        uint32_t op = arm_wide(to) ? 0x9e380200u : 0x1e380200u; // fcvtzs/u
        if (!emit(op | fp_size(v.type) | ((to & 1) << 16) | v.reg)) return false;
        if (arm_size(to) >= 4) return true;
        // Narrow explicitly after conversion to W.
        return emit(((to & 1) ? 0x53000000u : 0x13000000u) |
                    ((arm_size(to)*8-1) << 10) | (v.reg << 5) | v.reg);
    }
    uint32_t op = arm_wide(v.type) ? 0x9e220010u : 0x1e220010u; // scvtf/ucvtf
    return emit(op | fp_size(to) | ((v.type & 1) << 16) | (v.reg << 5)) && from_fp(to, 16, v.reg);
}

__attribute__((noinline)) bool fp_binary(uint8_t op, uint32_t t) {
    uint32_t dst = values[depth-1].reg;
    if (!convert(depth-1, t) || !convert(depth, t) ||
        !to_fp(t, dst, 16) || !to_fp(t, values[depth].reg, 17)) return false;
    uint32_t insn = 0, cc = 16;
    switch (op) {
        case TK_PLUS: insn = 0x1e312a10u; break;
        case TK_MINUS: insn = 0x1e313a10u; break;
        case TK_STAR: insn = 0x1e310a10u; break;
        case TK_SLASH: insn = 0x1e311a10u; break;
        // Unordered comparisons set NZCV=0011. Only != succeeds.
        case TK_EQ: cc = 0; break;
        case TK_NE: cc = 1; break;
        case TK_LT: cc = 4; break;
        case TK_LE: cc = 9; break;
        case TK_GT: cc = 12; break;
        case TK_GE: cc = 10; break;
        default: return false;
    }
    if (cc != 16) {
        values[depth-1].type = ARM_INT;
        return emit(0x1e312200u | fp_size(t)) && emit(0x1a9f07e0u | ((cc ^ 1u) << 12) | dst);
    }
    return emit(insn | fp_size(t)) && from_fp(t, 16, dst);
}
