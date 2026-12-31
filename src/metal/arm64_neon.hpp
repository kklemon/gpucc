// Included in ArmFlowParser. Vector values live at addresses like records.
// Keep intermediate instructions in caller-saved v16..v19. In particular,
// a nested call in an operand must finish before we start using those regs.
bool neon_shape(uint32_t t, uint32_t width, uint32_t count = 1) const {
    if (!arm_record(t)) return false;
    ARM_DEVICE const auto& layout = records[t-ARM_RECORD];
    return layout.size == count*width && layout.hfa == (width == 16 ? ARM_QREG : ARM_DREG);
}

bool vector_type(uint32_t t) const {
    return arm_record(t) && records[t-ARM_RECORD].vector_mask != 0;
}

// A vector operand is the address of its saved value. Convert a scalar
// before loading either SIMD register since FP conversions use v16.
bool vector_source(uint32_t i, uint32_t t, uint32_t dst, uint32_t width) {
    uint32_t r = 8+i;
    if (vector_type(p.values[i].type))
        return p.emit((width == 16 ? 0x3dc00000u : 0xfd400000u) | (r << 5) | dst);
    if (p.values[i].type >= ARM_PTR || !coerce(i,t)) return false;
    if (width == 8 && arm_size(t) == 8)
        return p.emit(0x9e670000u | (r << 5) | dst); // fmov dN,xM
    return p.emit((width == 16 ? 0x4e000c00u : 0x0e000c00u) |
                  (arm_size(t) << 16) | (r << 5) | dst);
}

// Advanced SIMD has no packed integer division or packed 64-bit
// multiply. Loop over the lanes in a 32-byte temporary below SP.
__attribute__((noinline)) bool scalar_lanes(uint8_t op, uint32_t t, uint32_t count) {
    uint32_t size = arm_size(t), sf = size == 8 ? 0x80000000u : 0;
    if (!p.emit(0xadbf47f0u) || !p.emit(0x910003f0u) ||
        !p.emit(0x52800011u | (count << 5))) return false;
    uint32_t loop = p.used;
    if (!memory(false,t,0,16) || !memory(false,t,1,16,16)) return false;
    if (op == TK_STAR) {
        if (!p.emit(0x9b017c02u)) return false;
    } else {
        if (!p.emit(sf | ((t & 1) ? 0x1ac10802u : 0x1ac10c02u))) return false;
        if (op == TK_PERCENT && !p.emit(sf | 0x1b018042u)) return false;
    }
    return memory(true,t,2,16) && p.emit(0x91000210u | (size << 10)) &&
           p.emit(0x71000631u) && p.emit(0x54000001u | (((loop-p.used) & 0x7ffffu) << 5)) &&
           p.emit(0xacc147f0u);
}

// SIMD inputs are in v16 and v17. Comparisons produce signed masks with
// all bits set in each true lane. Swap operands for < and <= so unordered
// FP comparisons still return false.
__attribute__((noinline)) bool vector_math(uint8_t op, bool unary) {
    uint32_t i = p.depth-(unary ? 1u : 2u);
    uint32_t a = p.values[i].type, b = p.values[p.depth-1].type;
    uint32_t type = vector_type(a) ? a : b;
    ARM_DEVICE const auto& layout = records[type-ARM_RECORD];
    uint32_t t = fields[layout.first_field].type, width = layout.size, n = arm_size(t);
    bool fp = arm_fp(t), shift = op == TK_SHL || op == TK_SHR;
    bool compare = (op >= TK_LT && op <= TK_NE) || op == TK_BANG;
    if (vector_type(a) && vector_type(b) && a != b) {
        ARM_DEVICE const auto& other = records[b-ARM_RECORD];
        if (other.size != width || other.count != layout.count || !shift ||
            arm_fp(fields[other.first_field].type)) return false;
    }
    if (shift && (fp || (!vector_type(b) && b >= ARM_VOID))) return false;
    if (op == p.plus) { --p.top; return true; }
    if (unary) {
        if (!vector_source(i,t,16,width)) return false;
    } else if (vector_type(a)) {
        if (!vector_source(i+1,t,17,width) || !vector_source(i,t,16,width)) return false;
    } else if (!vector_source(i,t,16,width) || !vector_source(i+1,t,17,width)) return false;
    uint32_t q = width == 16 ? 0x40000000u : 0;
    uint32_t form = layout.count == 1 ? 0x50000000u : q;
    uint32_t lanes = (n == 8 ? 3u : n == 4 ? 2u : n == 2 ? 1u : 0u) << 22;
    uint32_t word = 0;
    bool swap = op == TK_LT || op == TK_LE;
    bool inclusive = op == TK_GE || op == TK_LE;
    if (fp) {
        bool is_half = t == ARM_HALF;
        uint32_t fmt = form | (n == 8 ? 0x00400000u : 0);
        if (compare) {
            if (op == TK_BANG) word = fmt | (is_half ? 0x0ef8da10u : 0x0ea0da10u);
            else {
                word = fmt | (is_half ? 0x0e512610u : 0x0e31e610u);
                if (op != TK_EQ && op != TK_NE) word |= inclusive ? 0x20000000u : 0x20800000u;
            }
        } else if (layout.count == 1) {
            if (op == TK_PLUS) word = 0x1e712a10u;
            else if (op == TK_MINUS) word = 0x1e713a10u;
            else if (op == TK_STAR) word = 0x1e710a10u;
            else if (op == TK_SLASH) word = 0x1e711a10u;
            else if (op == p.neg) word = 0x1e614210u;
            else return false;
        } else if (op == p.neg) word = fmt | (is_half ? 0x2ef8fa10u : 0x2ea0fa10u);
        else {
            word = fmt | (is_half ? 0x0e511610u : 0x0e31d610u);
            if (op == TK_MINUS) word |= 0x00800000u;
            else if (op == TK_STAR) word |= 0x20000800u;
            else if (op == TK_SLASH) word |= 0x20002800u;
            else if (op != TK_PLUS) return false;
        }
    } else if (op == TK_CARET) word = q | 0x2e311e10u;
    else if (op == TK_AMP) word = q | 0x0e311e10u;
    else if (op == TK_PIPE) word = q | 0x0eb11e10u;
    else if (op == TK_TILDE) word = q | 0x2e205a10u;
    else if (op == TK_SLASH || op == TK_PERCENT || (op == TK_STAR && n == 8)) {
        if (!scalar_lanes(op,t,layout.count)) return false;
    } else {
        word = form | lanes;
        if (op == TK_PLUS) word |= 0x0e318610u;
        else if (op == TK_MINUS) word |= 0x2e318610u;
        else if (op == TK_STAR) word |= 0x0e319e10u;
        else if (op == p.neg) word |= 0x2e20ba10u;
        else if (op == TK_BANG) word |= 0x0e209a10u;
        else if (op == TK_EQ || op == TK_NE) word |= 0x2e318e10u;
        else if (compare) {
            word |= inclusive ? 0x0e313e10u : 0x0e313610u;
            if (t & 1) word |= 0x20000000u;
        } else if (shift) {
            if (op == TK_SHR && !p.emit(form | lanes | 0x2e20ba31u)) return false;
            word |= (t & 1) ? 0x2e314610u : 0x0e314610u;
        } else return false;
    }
    if (swap) word ^= 0x00010020u;
    if (word && !p.emit(word)) return false;
    if (op == TK_NE && !p.emit(q | 0x2e205a10u)) return false;
    --p.top;
    p.depth = i+1;
    uint32_t result = compare ? layout.vector_mask : type;
    p.values[i] = {8+i,result};
    return bind(no_site,result,0) && frame_address(8+i,locals[live-1].offset) &&
           p.emit((width == 16 ? 0x3d800010u : 0xfd000010u) | ((8+i) << 5));
}

__attribute__((noinline)) bool neon_argument(Mark m, ARM_THREAD bool& operand) {
    ARM_DEVICE const auto& proto = signatures[m.site];
    uint32_t op = m.signature, i = m.base, r = 8+i;
    bool imm = op == ARM_VGET64 || op == ARM_VSHRN || op == ARM_VSLI || op == ARM_VSRIQ;
    bool pair = op == ARM_VST1 || op == ARM_VST1Q || op == ARM_VCEQQ ||
                op == ARM_VSLI || op == ARM_VSRIQ;
    bool select = op == ARM_VBSL || op == ARM_VBSLQ;
    uint32_t inputs = select ? 3u : 1u+uint32_t(pair);
    uint32_t n = p.depth-i;
    if (proto.arity != inputs+uint32_t(imm) || !n || n > inputs ||
        !read(i+n-1) || !p.convert(i+n-1,proto.args[n-1])) return false;
    if (n < inputs) {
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
                      op == ARM_VSHRN || op == ARM_VSLI || op == ARM_VDUP ||
                      op == ARM_VBSL || op == ARM_VHIGH) ? 8u : 16u;
    p.values[i] = {r,dst};
    if (op == ARM_VGET64)
        return !shift && neon_shape(a,8) && (dst == ARM_ULONG || dst == ARM_ULLONG) &&
               memory(false,ARM_ULONG,r,r);
    if (op == ARM_VST1 || op == ARM_VST1Q) {
        if (!neon_shape(b,width) || !vector_type(b) || dst != ARM_VOID ||
            a != arm_pointer_to(fields[records[b-ARM_RECORD].first_field].type)) return false;
        return p.emit((width == 16 ? 0x3dc00010u : 0xfd400010u) | ((r+1) << 5)) &&
               p.emit((width == 16 ? 0x3d800010u : 0xfd000010u) | (r << 5));
    }
    uint32_t count = op == ARM_VLD2Q ? 2u : op == ARM_VLD4Q ? 4u : 1u;
    if (!neon_shape(dst,width,count)) return false;
    if (op == ARM_VREINTERPRET || op == ARM_VREINTERPRETQ) return neon_shape(a,width);
    if (op == ARM_VLD1 || op == ARM_VLD1Q || count > 1) {
        if (count == 1 && !vector_type(dst)) return false;
        uint32_t elem = count == 1 ? fields[records[dst-ARM_RECORD].first_field].type :
                        count == 2 ? ARM_USHORT : ARM_UCHAR;
        if (a != arm_pointer_to(elem)) return false;
        uint32_t word = count == 2 ? 0x4c408410u : count == 4 ? 0x4c400010u :
                        width == 16 ? 0x3dc00010u : 0xfd400010u;
        if (!p.emit(word | (r << 5))) return false;
    } else if (op == ARM_VDUPQ || op == ARM_VDUP) {
        if (!vector_type(dst) || a != fields[records[dst-ARM_RECORD].first_field].type ||
            (a != ARM_UCHAR && a != ARM_SHORT)) return false;
        if (!p.emit((width == 16 ? 0x4e000c10u : 0x0e000c10u) |
                    (arm_size(a) << 16) | (r << 5))) return false;
    } else if (op == ARM_VHIGH) {
        if (!neon_shape(a,16) || !p.emit(0xfd400410u | (r << 5))) return false;
    } else if (select) {
        if (!neon_shape(a,width) || b != dst || proto.args[2] != dst) return false;
        uint32_t load = width == 16 ? 0x3dc00010u : 0xfd400010u;
        for (uint32_t j = 0; j < 3; ++j)
            if (!p.emit(load | ((r+j) << 5) | j)) return false;
        if (!p.emit(width == 16 ? 0x6e721e30u : 0x2e721e30u)) return false; // bsl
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
