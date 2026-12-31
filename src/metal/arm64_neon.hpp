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

// Load or store one to four vectors. With one doubleword per vector
// there is no interleaving and A64 requires the LD1/ST1 list form.
__attribute__((noinline)) bool neon_transfer(uint32_t op, uint32_t r, uint32_t ptr, uint32_t group) {
    bool store = op >= ARM_VST1;
    uint32_t count = 1 + op - (store ? ARM_VST1 : ARM_VLD1);
    if (!arm_record(group)) return false;
    ARM_DEVICE const auto& layout = records[group-ARM_RECORD];
    uint32_t width = layout.size/count;
    if ((width != 8 && width != 16) || !neon_shape(group,width,count)) return false;
    uint32_t v = group;
    if (count > 1) {
        if (layout.count != 1) return false;
        ARM_DEVICE const auto& f = fields[layout.first_field];
        if (f.bits != (ARM_ARRAY_FIELD | count)) return false;
        v = f.type;
    }
    if (!vector_type(v) || !neon_shape(v,width)) return false;
    uint32_t elem = fields[records[v-ARM_RECORD].first_field].type;
    if (ptr != arm_pointer_to(elem)) return false;
    uint32_t load = width == 16 ? 0x3dc00010u : 0xfd400010u;
    uint32_t save = width == 16 ? 0x3d800010u : 0xfd000010u;
    if (store)
        for (uint32_t j = 0; j < count; ++j)
            if (!p.emit(load | (j << 10) | ((r+1) << 5) | j)) return false;
    uint32_t word = store ? save : load;
    if (count > 1) {
        uint32_t bytes = arm_size(elem);
        uint32_t size = bytes == 1 ? 0 : bytes == 2 ? 1 : bytes == 4 ? 2 : 3;
        uint32_t form = (4-count)*4 + (width == bytes ? 2 : 0);
        word = (width == 16 ? 0x4c000010u : 0x0c000010u) | (store ? 0 : 0x00400000u) |
               (form << 12) | (size << 10);
    }
    if (!p.emit(word | (r << 5))) return false;
    if (store) return true;
    if (!bind(no_site,group,0) || !frame_address(r,locals[live-1].offset)) return false;
    for (uint32_t j = 0; j < count; ++j)
        if (!p.emit(save | (j << 10) | (r << 5) | j)) return false;
    return true;
}

__attribute__((noinline)) bool neon_argument(Mark m, ARM_THREAD bool& operand) {
    ARM_DEVICE const auto& proto = signatures[m.site];
    uint32_t op = m.signature, i = m.base, r = 8+i;
    bool lane = op == ARM_VGET || op == ARM_VSET || op == ARM_VLD_LANE || op == ARM_VST_LANE;
    bool shift_op = op >= ARM_VSHRN && op <= ARM_VEXT;
    bool imm = lane || shift_op;
    bool unary = op == ARM_VMATH+p.neg || op == ARM_VMATH+TK_TILDE;
    bool pair = (op >= ARM_VST1 && op <= ARM_VST4) || (lane && op != ARM_VGET) ||
                op == ARM_VCOMBINE || (shift_op && op >= ARM_VSLI) || (op >= ARM_VMATH && !unary);
    uint32_t inputs = op == ARM_VBSL ? 3u : 1u+uint32_t(pair);
    uint32_t n = p.depth-i;
    if (proto.arity != inputs+uint32_t(imm) || !n || n > inputs ||
        !read(i+n-1) || !p.convert(i+n-1,proto.args[n-1])) return false;
    if (n < inputs) {
        operand = true;
        return p.take(TK_COMMA);
    }
    uint32_t shift = 0;
    if (imm && (!p.take(TK_COMMA) || !constant_argument(shift,lane ? 15 : 64))) return false;
    if (!p.take(TK_RPAREN)) return false;
    uint32_t a = proto.args[0], b = proto.args[1], dst = proto.args[3];
    if (op >= ARM_VMATH) {
        // ACLE comparisons return unsigned masks with the same bits as
        // the signed vector operator result.
        if (!vector_type(a) || (!unary && b != a) || !vector_type(dst) ||
            size_of(a) != size_of(dst) || !vector_math(uint8_t(op-ARM_VMATH),unary)) return false;
        p.values[i].type = dst;
        return true;
    }
    --p.top;
    p.depth = i+1;
    if (op == ARM_VDUP || op == ARM_VLD_DUP) {
        if (!vector_type(dst)) return false;
        uint32_t t = fields[records[dst-ARM_RECORD].first_field].type;
        if (op == ARM_VLD_DUP) {
            if (a != arm_pointer_to(t) || !memory(false,t,r,r)) return false;
            p.values[i].type = t;
        } else if (a != t) return false;
        if (!vector_source(i,t,16,size_of(dst))) return false;
    }
    p.values[i] = {r,dst};
    if (op <= ARM_VLD4) return neon_transfer(op,r,a,dst);
    if (op <= ARM_VST4) return dst == ARM_VOID && neon_transfer(op,r,a,b);
    if (lane) {
        uint32_t v = op == ARM_VGET ? a : b;
        if (!vector_type(v) || shift >= records[v-ARM_RECORD].count) return false;
        uint32_t t = fields[records[v-ARM_RECORD].first_field].type;
        uint32_t bytes = arm_size(t);
        if (op == ARM_VGET) return dst == t && memory(false,t,r,r,shift*bytes);
        if (op == ARM_VST_LANE)
            return dst == ARM_VOID && a == arm_pointer_to(t) &&
                   memory(false,t,16,r+1,shift*bytes) && memory(true,t,16,r);
        if (op == ARM_VLD_LANE) {
            if (a != arm_pointer_to(t) || !memory(false,t,r,r)) return false;
        } else if (a != t) return false;
        uint32_t load = size_of(v) == 16 ? 0x3dc00010u : 0xfd400010u;
        if (dst != v || !p.emit(load | ((r+1) << 5)) ||
            !p.emit(0x4e001c10u | (((2*shift+1)*bytes) << 16) | (r << 5))) return false;
    }
    if (!vector_type(dst)) return false;
    uint32_t width = size_of(dst);
    uint32_t load = width == 16 ? 0x3dc00010u : 0xfd400010u;
    if (op == ARM_VREINTERPRET) return vector_type(a) && neon_shape(a,width);
    if (op == ARM_VHIGH || op == ARM_VLOW) {
        if (width != 8 || !neon_shape(a,16) ||
            !p.emit((op == ARM_VHIGH ? 0xfd400410u : 0xfd400010u) | (r << 5))) return false;
    } else if (op == ARM_VCOMBINE) {
        if (width != 16 || !neon_shape(a,8) || b != a || !p.emit(0xfd400010u | (r << 5)) ||
            !p.emit(0xfd400011u | ((r+1) << 5)) || !p.emit(0x6e180630u)) return false;
    } else if (op == ARM_VBSL) {
        if (!neon_shape(a,width) || b != dst || proto.args[2] != dst) return false;
        for (uint32_t j = 0; j < 3; ++j)
            if (!p.emit(load | ((r+j) << 5) | j)) return false;
        if (!p.emit(width == 16 ? 0x6e721e30u : 0x2e721e30u)) return false;
    } else if (shift_op) {
        bool narrow = op == ARM_VSHRN || op == ARM_VRSHRN;
        uint32_t in = narrow ? 16u : width;
        uint32_t src = in == 16 ? 0x3dc00010u : 0xfd400010u;
        if (!neon_shape(a,in) || !p.emit(src | (r << 5))) return false;
        if (pair && (b != a || !p.emit(src | ((r+1) << 5) | 1u))) return false;
        ARM_DEVICE const auto& layout = records[dst-ARM_RECORD];
        uint32_t t = fields[layout.first_field].type;
        uint32_t bits = arm_size(t)*8;
        // A single 64-bit lane uses the scalar shift encodings.
        uint32_t form = layout.count == 1 ? 0x50000000u : width == 16 ? 0x40000000u : 0;
        uint32_t word;
        if (op == ARM_VEXT) {
            if (shift >= layout.count) return false;
            word = (width == 16 ? 0x6e110210u : 0x2e110210u) | ((shift*arm_size(t)) << 11);
        } else if (op == ARM_VSLI || op == ARM_VSHL) {
            if (shift >= bits) return false;
            word = form | (op == ARM_VSLI ? 0x2f005630u : 0x0f005610u) | ((bits+shift) << 16);
        } else {
            if (!shift || shift > bits) return false;
            word = (2*bits-shift) << 16;
            if (narrow) word |= op == ARM_VSHRN ? 0x0f008610u : 0x0f008e10u;
            else if (op == ARM_VSRI) word |= form | 0x2f004630u;
            else {
                word |= form | ((t & 1) ? 0x2f000610u : 0x0f000610u);
                if (op == ARM_VRSHR || op == ARM_VRSRA) word |= 0x2000u;
                if (pair) word |= 0x1020u;
            }
        }
        if (!p.emit(word)) return false;
    } else if (!lane && op != ARM_VDUP && op != ARM_VLD_DUP) return false;
    return bind(no_site,dst,0) && frame_address(r,locals[live-1].offset) &&
           p.emit((width == 16 ? 0x3d800010u : 0xfd000010u) | (r << 5));
}
