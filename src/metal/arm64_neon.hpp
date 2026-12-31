// Included in ArmFlowParser. Vector values live at addresses like records.
// Keep intermediate instructions in caller-saved v16..v19. In particular,
// a nested call in an operand must finish before we start using those regs.
bool neon_shape(uint32_t t, uint32_t width, uint32_t count = 1) const {
    if (!arm_record(t)) return false;
    ARM_DEVICE const auto& layout = records[t-ARM_RECORD];
    return layout.size == count*width && layout.hfa == (width == 16 ? ARM_QREG : ARM_DREG);
}

__attribute__((noinline)) bool neon_argument(Mark m, ARM_THREAD bool& operand) {
    ARM_DEVICE const auto& proto = signatures[m.site];
    uint32_t op = m.signature, i = m.base, r = 8+i;
    bool imm = op == ARM_VGET64 || op == ARM_VSHRN || op == ARM_VSLI || op == ARM_VSRIQ;
    bool pair = op == ARM_VST1 || op == ARM_VST1Q || op == ARM_VCEQQ ||
                op == ARM_VSLI || op == ARM_VSRIQ;
    uint32_t n = p.depth-i;
    if (proto.arity != 1u+uint32_t(pair)+uint32_t(imm) || !n || n > 1u+uint32_t(pair) ||
        !read(i+n-1) || !p.convert(i+n-1,proto.args[n-1])) return false;
    if (pair && n == 1) {
        operand = true;
        return p.take(TK_COMMA);
    }
    uint32_t shift = 0;
    if (imm && (!p.take(TK_COMMA) || !constant_argument(shift,8))) return false;
    if (!p.take(TK_RPAREN)) return false;
    --p.top;
    p.depth = i+1;
    uint32_t a = proto.args[0], b = proto.args[1], dst = proto.args[3];
    uint32_t width = (op == ARM_VLD1 || op == ARM_VST1 || op == ARM_VREINTERPRET ||
                      op == ARM_VSHRN || op == ARM_VSLI) ? 8u : 16u;
    p.values[i] = {r,dst};
    if (op == ARM_VGET64)
        return !shift && neon_shape(a,8) && (dst == ARM_ULONG || dst == ARM_ULLONG) &&
               memory(false,ARM_ULONG,r,r);
    if (op == ARM_VST1 || op == ARM_VST1Q) {
        if (a != ARM_PTR+ARM_UCHAR || !neon_shape(b,width) || dst != ARM_VOID) return false;
        return p.emit((width == 16 ? 0x3dc00010u : 0xfd400010u) | ((r+1) << 5)) &&
               p.emit((width == 16 ? 0x3d800010u : 0xfd000010u) | (r << 5));
    }
    uint32_t count = op == ARM_VLD2Q ? 2u : op == ARM_VLD4Q ? 4u : 1u;
    if (!neon_shape(dst,width,count)) return false;
    if (op == ARM_VREINTERPRET || op == ARM_VREINTERPRETQ) return neon_shape(a,width);
    if (op == ARM_VLD1 || op == ARM_VLD1Q || count > 1) {
        if (a != ARM_PTR+(count == 2 ? ARM_USHORT : ARM_UCHAR)) return false;
        uint32_t word = count == 2 ? 0x4c408410u : count == 4 ? 0x4c400010u :
                        width == 16 ? 0x3dc00010u : 0xfd400010u;
        if (!p.emit(word | (r << 5))) return false;
    } else if (op == ARM_VDUPQ) {
        if (a != ARM_UCHAR || !p.emit(0x4e010c10u | (r << 5))) return false;
    } else {
        uint32_t in = op == ARM_VSHRN ? 16u : width;
        uint32_t load = in == 16 ? 0x3dc00010u : 0xfd400010u;
        if (!neon_shape(a,in) || !p.emit(load | (r << 5))) return false;
        if (pair && (!neon_shape(b,in) || !p.emit(load | ((r+1) << 5) | 1u))) return false;
        if (op == ARM_VCEQQ) {
            if (!p.emit(0x6e318e10u)) return false;
        } else if (op == ARM_VSHRN) {
            if (!shift || !p.emit(0x0f008610u | ((16-shift) << 16))) return false;
        } else if (op == ARM_VSLI) {
            if (shift == 8 || !p.emit(0x2f005630u | ((8+shift) << 16))) return false;
        } else if (op == ARM_VSRIQ) {
            if (!shift || !p.emit(0x6f004630u | ((16-shift) << 16))) return false;
        } else return false;
    }
    if (!bind(no_site,dst,0) || !frame_address(r,locals[live-1].offset)) return false;
    uint32_t store = width == 16 ? 0x3d800010u : 0xfd000010u;
    for (uint32_t j = 0; j < count; ++j)
        if (!p.emit(store | (j << 10) | (r << 5) | j)) return false;
    return true;
}
