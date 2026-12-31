// Included in ArmFlowParser. Record values are represented by addresses
// until a call boundary requires decomposition into ABI registers.
uint32_t size_of(uint32_t t) const {
    return arm_record(t) ? records[t-ARM_RECORD].size : arm_size(t);
}
uint32_t align_of(uint32_t t) const {
    return arm_record(t) ? records[t-ARM_RECORD].align : arm_size(t);
}
bool frame_address(uint32_t reg, uint32_t offset) {
    if (!p.emit(0x91000260u | ((offset & 4095) << 10) | reg)) return false;
    return offset < 4096 || p.emit(0x91400000u | ((offset >> 12) << 10) | (reg << 5) | reg);
}
bool by_address(uint32_t t) const {
    if (!arm_record(t)) return false;
    auto index = t-ARM_RECORD;
    return !records[index].hfa && records[index].size > 16;
}
bool copy_value(uint32_t t, uint32_t dst, uint32_t src) {
    uint32_t bytes = size_of(t);
    if (bytes > 32) {
        // Copy downwards in 8-byte chunks. x16 holds the payload and
        // x17 the offset. Preserve live ABI arguments when dst uses x17.
        bool save = dst == 17;
        if (save) {
            dst = src == 7 ? 6u : 7u;
            if (!p.emit(0xf81f0fe0u | dst) || !p.emit(0xaa1103e0u | dst)) return false;
        }
        uint32_t start = bytes-8;
        if (!p.emit(0xd2800011u | ((start & 65535) << 5)) ||
            (start > 65535 && !p.emit(0xf2a00011u | ((start >> 16) << 5))) ||
            !p.emit(0xf8716810u | (src << 5)) || !p.emit(0xf8316810u | (dst << 5)) ||
            !p.emit(0xf1002231u) || !p.emit(0x54ffffa5u)) return false;
        if ((bytes & 7) && (!memory(false, ARM_LONG, 16, src) ||
                            !memory(true, ARM_LONG, 16, dst))) return false;
        return !save || p.emit(0xf84107e0u | dst);
    }
    for (uint32_t k = 0; k < bytes;) {
        uint32_t n = bytes-k;
        uint32_t u = n >= 8 ? ARM_ULONG : n >= 4 ? ARM_UINT : n >= 2 ? ARM_USHORT : ARM_UCHAR;
        if (!memory(false, u, 16, src, k) || !memory(true, u, 16, dst, k)) return false;
        k += arm_size(u);
    }
    return true;
}
uint32_t member_index(uint32_t type, uint32_t name) const {
    if (!arm_record(type) || type-ARM_RECORD >= job->records) return no_site;
    ARM_DEVICE const auto& rec = records[type-ARM_RECORD];
    for (uint32_t i = 0; i < rec.count; ++i)
        if (p.same(rec.fields[i].name, name)) return i;
    return no_site;
}
bool member(bool arrow) {
    if (!p.depth || p.peek() != TK_IDENT) return false;
    uint32_t i = p.depth-1;
    if (arrow && !dereference()) return false;
    uint32_t t = p.values[i].type;
    if (t & ARM_ARRAY) return false;
    uint32_t index = member_index(t & ARM_TYPE_MASK, p.pos++);
    if (index == no_site) return false;
    ARM_DEVICE const auto& layout = records[(t & ARM_TYPE_MASK)-ARM_RECORD];
    auto f = layout.fields[index];
    uint32_t reg = 8+i;
    if (f.bits & ARM_ARRAY_FIELD) {
        // A final [1] member can be the start of variable-sized storage.
        // sizeof retains the declared size, object_size needs provenance.
        uint32_t count = f.bits & ~ARM_ARRAY_FIELD;
        uint32_t flags = count == 1 && index+1 == layout.count ? ARM_TRAILING : ARM_SUBARRAY;
        p.values[i] = {reg, f.type | ARM_ARRAY | flags, count};
    } else p.values[i] = {reg, f.type | ARM_LVALUE, f.bits};
    uint32_t add = 0x91000000u | (reg << 5) | reg;
    if (f.offset >= 4096 && !p.emit(add | 0x400000u | ((f.offset >> 12) << 10))) return false;
    return !(f.offset & 4095) || p.emit(add | ((f.offset & 4095) << 10));
}
// bits packs width in the high byte and bit offset in the low byte.
bool extract(uint32_t t, uint32_t reg, uint32_t bits) {
    if (!bits) return true;
    uint32_t start = bits & 255, end = start + (bits >> 8) - 1;
    uint32_t op = (t & 1) ? 0x53000000u : 0x13000000u;
    if (arm_wide(t)) op |= 0x80400000u;
    return p.emit(op | (start << 16) | (end << 10) | (reg << 5) | reg);
}
bool store_field(uint32_t t, uint32_t addr, uint32_t reg, uint32_t bits) {
    if (bits & ARM_ARRAY_FIELD) return false;
    if (arm_record(t)) return copy_value(t, addr, reg);
    if (!bits) return memory(true, t, reg, addr);
    uint32_t start = bits & 255, width = bits >> 8;
    uint32_t mask = arm_wide(t) ? 63 : 31;
    uint32_t op = arm_wide(t) ? 0xb3400000u : 0x33000000u;
    // bfi x16,xN,#start,#width preserves the neighbouring fields.
    return memory(false, t, 16, addr) &&
           p.emit(op | (((0-start) & mask) << 16) | ((width-1) << 10) | (reg << 5) | 16u) &&
           memory(true, t, 16, addr) && extract(t, reg, width << 8);
}

bool designator(uint32_t n) {
    if (!p.take(TK_DOT)) return true;
    if (p.peek() != TK_IDENT) return false;
    uint32_t index = member_index(marks[n].signature, p.pos++);
    if (index == no_site || !p.take(TK_ASSIGN)) return false;
    marks[n].first = index;
    return true;
}
bool zero_frame(uint32_t off, uint32_t blocks) {
    if (blocks > 5)
        return frame_address(17,off) && p.emit(0xd2800010u | (blocks << 5)) &&
               p.emit(0xf800863fu) && p.emit(0xf1000610u) && p.emit(0x54ffffc1u);
    for (uint32_t i = 0; i < blocks; ++i)
        if (!memory(true,ARM_LONG,31,19,off+8*i)) return false;
    return true;
}
bool start_record(uint32_t type, uint32_t slot, uint32_t delta = 0) {
    if (p.top == ARM_OPERATORS || !p.take(TK_LBRACE) || !arm_record(type)) return false;
    if (slot == no_site) {
        slot = live;
        if (!bind(no_site, type, 0)) return false;
    }
    uint32_t off = locals[slot].offset+delta;
    if (!locals[slot].count && !zero_frame(off,(size_of(type)+7)/8)) return false;
    marks[p.top] = Mark{off, p.depth, type, 0};
    p.ops[p.top++] = TK_LBRACE;
    return designator(p.top-1);
}
__attribute__((noinline)) bool record_element(bool last) {
    uint32_t n = p.top-1;
    auto m = marks[n];
    ARM_DEVICE const auto& rec = records[m.signature-ARM_RECORD];
    if (p.depth != m.base+1 || m.first >= rec.count || !read(m.base)) return false;
    auto f = rec.fields[m.first];
    uint32_t r = m.base+8;
    if (!coerce(m.base, f.type) || !frame_address(17, m.site+f.offset) ||
        !store_field(f.type, 17, r, f.bits)) return false;
    if (last) {
        --p.top;
        p.values[m.base] = {r, m.signature | ARM_LVALUE};
        return frame_address(r, m.site);
    }
    --p.depth;
    marks[n].first += 1+f.alternatives;
    return designator(n);
}

// A register bank that cannot hold the whole value is exhausted. Darwin
// passes ordinary small aggregates as one or two 8-byte words. Homogeneous
// FP aggregates keep their element alignment, including on the stack.
uint32_t record_location(uint32_t t, ARM_THREAD Placement& loc, bool unnamed = false) const {
    if (by_address(t)) return loc.next(ARM_LONG,unnamed);
    ARM_DEVICE const auto& rec = records[t-ARM_RECORD];
    uint32_t align = rec.hfa && !unnamed ? arm_hfa_width(rec.hfa) : 8u;
    uint32_t count = (rec.size+align-1)/align;
    uint32_t bytes = count*align;
    if (rec.align > align) align = rec.align;
    if (!unnamed) {
        uint32_t first = rec.hfa ? loc.floating : loc.integer;
        bool fits = first+count <= 8;
        if (rec.hfa) loc.floating = fits ? first+count : 8u;
        else loc.integer = fits ? first+count : 8u;
        if (fits) return first;
    }
    uint32_t offset = (loc.bytes+align-1) & ~(align-1);
    loc.bytes = offset+bytes;
    return offset+8;
}

// Incoming stack arguments start at FP+16. Outgoing ones start at SP.
// A large non-homogeneous aggregate travels via a caller-owned copy.
__attribute__((noinline)) bool transfer_record(uint32_t t, uint32_t addr, ARM_THREAD Placement& loc,
                                                bool incoming, bool unnamed = false) {
    ARM_DEVICE const auto& rec = records[t-ARM_RECORD];
    if (!rec.size) return false;
    uint32_t first = record_location(t,loc,unnamed);
    if (by_address(t)) {
        if (first >= 8) {
            if (!incoming) return memory(true,ARM_LONG,addr,31,first-8);
            return memory(false,ARM_LONG,15,29,first+8) && copy_value(t,addr,15);
        }
        if (incoming) return copy_value(t,addr,first);
        return p.emit(0xaa0003e0u | (addr << 16) | first);
    }
    if (first >= 8) {
        if (incoming)
            return p.emit(0x910003afu | ((first+8) << 10)) && copy_value(t,addr,15);
        return p.emit(0x910003f1u | ((first-8) << 10)) && copy_value(t,17,addr);
    }
    if (rec.hfa >= ARM_DREG) {
        uint32_t op = rec.hfa == ARM_QREG ? 0x3d800000u : 0xfd000000u;
        if (!incoming) op |= 0x00400000u;
        for (uint32_t i = 0; i < rec.size/arm_hfa_width(rec.hfa); ++i)
            if (!p.emit(op | (i << 10) | (addr << 5) | (first+i))) return false;
        return true;
    }
    uint32_t u = rec.hfa ? rec.hfa : uint32_t(ARM_LONG);
    uint32_t count = rec.hfa ? rec.size/arm_size(u) : (rec.size+7)/8;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t reg = first+i;
        uint32_t off = i*arm_size(u);
        uint32_t data = rec.hfa ? 16u : reg;
        if (incoming) {
            if (rec.hfa && !p.from_fp(u, reg, data)) return false;
            if (!memory(true, u, data, addr, off)) return false;
        } else {
            if (!rec.hfa && rec.size-off < 8) {
                // The address can be a dereferenced caller pointer. Read
                // only the remaining bytes of the final register.
                for (uint32_t j = 0; j < rec.size-off;) {
                    uint32_t left = rec.size-off-j;
                    uint32_t part = left >= 4 ? ARM_UINT : left >= 2 ? ARM_USHORT : ARM_UCHAR;
                    if (!memory(false, part, j ? 16u : data, addr, off+j)) return false;
                    if (j && !p.emit(0xaa100000u | ((j*8) << 10) | (data << 5) | data)) return false;
                    j += arm_size(part);
                }
            } else if (!memory(false, u, data, addr, off)) return false;
            if (rec.hfa && !p.to_fp(u, data, reg)) return false;
        }
    }
    return true;
}
bool return_value() {
    uint32_t type = p.proto.result;
    if (!coerce(0, type)) return false;
    if (!arm_record(type)) return p.result_to_w0();
    if (by_address(type)) return memory(false, ARM_LONG, 17, 19) && copy_value(type, 17, 8);
    Placement loc{};
    return transfer_record(type, 8, loc, false);
}
