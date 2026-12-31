// Included in ArmFlowParser. Record values are represented by addresses
// until a call boundary requires decomposition into ABI registers.
uint32_t size_of(uint32_t t) const {
    return arm_record(t) ? records[t-ARM_RECORD].size : arm_size(t);
}
bool frame_address(uint32_t reg, uint32_t offset) {
    return offset < 4096 && p.emit(0x91000260u | (offset << 10) | reg);
}
bool by_address(uint32_t t) const {
    if (!arm_record(t)) return false;
    auto index = t-ARM_RECORD;
    return !records[index].hfa && records[index].size > 16;
}
bool copy_value(uint32_t t, uint32_t dst, uint32_t src) {
    uint32_t bytes = size_of(t);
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
    if (t >> 9) return false;
    uint32_t index = member_index(t & 255, p.pos++);
    if (index == no_site) return false;
    auto f = records[(t & 255)-ARM_RECORD].fields[index];
    uint32_t reg = 8+i;
    p.values[i] = {reg, f.type | ARM_LVALUE, f.bits};
    return !f.offset || p.emit(0x91000000u | (f.offset << 10) | (reg << 5) | reg);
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
bool start_record(uint32_t type, uint32_t slot) {
    if (p.top == 24 || !p.take(TK_LBRACE) || !arm_record(type)) return false;
    if (slot == no_site) {
        slot = live;
        if (staged || !bind(no_site, type, 0)) return false;
    }
    uint32_t off = locals[slot].offset;
    for (uint32_t k = 0; k < size_of(type); k += 8)
        if (!memory(true, ARM_LONG, 31, 19, off+k)) return false;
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
    if (!p.convert(m.base, f.type) || !frame_address(17, m.site+f.offset) ||
        !store_field(f.type, 17, r, f.bits)) return false;
    if (last) {
        --p.top;
        p.values[m.base] = {r, m.signature | ARM_LVALUE};
        return frame_address(r, m.site);
    }
    --p.depth;
    ++marks[n].first;
    return designator(n);
}

// Darwin uses a homogeneous aggregate's FP register bank for up to four
// like elements. Other small records travel in one or two 64-bit words.
// A larger non-homogeneous value is copied via a caller-owned address.
__attribute__((noinline)) bool register_record(uint32_t t, uint32_t addr,
                                               ARM_THREAD Placement& loc, bool incoming) {
    ARM_DEVICE const auto& rec = records[t-ARM_RECORD];
    if (by_address(t)) {
        uint32_t reg = loc.next(ARM_LONG);
        if (reg >= 8) return false;
        if (incoming) return copy_value(t, addr, reg);
        return p.emit(0xaa0003e0u | (addr << 16) | reg);
    }
    uint32_t u = rec.hfa ? rec.hfa : uint32_t(ARM_LONG);
    uint32_t count = rec.hfa ? rec.count : (rec.size+7)/8;
    for (uint32_t i = 0; i < count; ++i) {
        uint32_t reg = loc.next(u);
        uint32_t off = i*arm_size(u);
        if (reg >= 8) return false;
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
    if (!p.convert(0, type)) return false;
    if (!arm_record(type)) return p.result_to_w0();
    if (by_address(type)) return memory(false, ARM_LONG, 17, 19) && copy_value(type, 17, 8);
    Placement loc{};
    return register_record(type, 8, loc, false);
}
