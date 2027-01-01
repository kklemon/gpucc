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
#ifdef GPUCC_METAL_SHADER
    if (rec.count >= ARM_INDEXED_FIELDS) {
        device const auto* members = fields+rec.first_field;
        uint bucket = uint(hashes[name]) % rec.count;
        for (uint i = members[bucket].head; i; i = members[i-1].next)
            if (p.same(members[i-1].name, name)) return i-1;
        return no_site;
    }
#endif
    for (uint32_t i = 0; i < rec.count; ++i)
        if (p.same(fields[rec.first_field+i].name, name)) return i;
    return no_site;
}
// ADD/SUB immediate accepts a 12-bit quantity, optionally shifted by 12.
// Split larger member offsets and pointer strides without clobbering the
// address or the old value saved in x16 and x17 for postfix operations.
bool adjust_address(uint32_t reg, uint32_t bytes, bool subtract) {
    uint32_t op = (subtract ? 0xd1000000u : 0x91000000u) | (reg << 5) | reg;
    uint32_t pages = bytes >> 12;
    while (pages) {
        uint32_t n = pages > 4095 ? 4095u : pages;
        if (!p.emit(op | 0x400000u | (n << 10))) return false;
        pages -= n;
    }
    return !(bytes & 4095) || p.emit(op | ((bytes & 4095) << 10));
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
    auto f = fields[layout.first_field+index];
    uint32_t reg = 8+i;
    if (f.bits & ARM_ARRAY_FIELD) {
        // A final [1] member can be the start of variable-sized storage.
        // sizeof retains the declared size, object_size needs provenance.
        uint32_t count = f.bits & ~ARM_ARRAY_FIELD;
        uint32_t flags = count == 1 && index+1 == layout.count ? ARM_UNKNOWN_EXTENT : ARM_SUBARRAY;
        p.values[i] = {reg, f.type | ARM_ARRAY | flags, count};
    } else p.values[i] = {reg, f.type | ARM_LVALUE, f.bits};
    return adjust_address(reg,f.offset,false);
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

// A chained designator records the starting dot. Resolve it again at
// store time so nested expressions need no extra per-thread mark storage.
enum : uint32_t { field_chain = 0x80000000u };
bool designator(uint32_t n) {
    if (!p.take(TK_DOT)) return true;
    uint32_t first = p.pos-1;
    if (p.peek() != TK_IDENT) return false;
    uint32_t index = member_index(marks[n].signature, p.pos++);
    if (index == no_site) return false;
    if (p.peek() == TK_DOT) {
        index = field_chain | first;
        while (p.take(TK_DOT)) if (!p.take(TK_IDENT)) return false;
    }
    if (!p.take(TK_ASSIGN)) return false;
    marks[n].first = index;
    return true;
}
bool frame_count(uint32_t reg, uint32_t n) {
    return p.emit(0xd2800000u | ((n & 65535) << 5) | reg) &&
           (n <= 65535 || p.emit(0xf2a00000u | ((n >> 16) << 5) | reg));
}
bool zero_frame(uint32_t off, uint32_t blocks) {
    if (blocks > 5)
        return frame_address(17,off) && frame_count(16,blocks) &&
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
// A nested array initializer writes directly into its parent's cleared
// storage. Pack the element count above the four-bit expression depth.
bool begin_member_array(ArmField f, uint32_t off) {
    uint32_t count = f.bits & ~ARM_ARRAY_FIELD;
    if (!count || count == ARM_UNKNOWN_COUNT || !size_of(f.type)) return false;
    marks[p.top] = Mark{off,p.depth | (count << 4),f.type | ARM_ARRAY,0};
    p.ops[p.top++] = TK_LBRACE;
    return array_index(marks[p.top-1].first,count);
}
bool member_array_element(bool last) {
    auto m = marks[p.top-1];
    uint32_t base = m.base & 15, count = m.base >> 4, type = m.signature & ARM_TYPE_MASK;
    if (p.depth != base+1 || m.first >= count) return false;
    uint32_t off = m.site+m.first*size_of(type);
    if (p.values[base].type == ARM_VOID && p.values[base].bits == ARM_ARRAY_FIELD) {
        if (!arm_record(type)) return false;
    } else {
        if (!read(base) || !coerce(base,type) || !frame_address(17,off) ||
            !store_field(type,17,base+8,0)) return false;
    }
    if (last) {
        --p.top;
        // No array-to-pointer conversion or copy at the enclosing brace.
        p.values[base] = {base+8, ARM_VOID, ARM_ARRAY_FIELD};
        return true;
    }
    --p.depth;
    return array_index(++marks[p.top-1].first,count);
}
__attribute__((noinline)) bool record_element(bool last) {
    uint32_t n = p.top-1;
    auto m = marks[n];
    ARM_DEVICE const auto& rec = records[m.signature-ARM_RECORD];
    if (p.depth != m.base+1) return false;
    uint32_t chain = (m.first & field_chain) ? (m.first & ~field_chain)+1 : 0;
    uint32_t first = chain ? member_index(m.signature,chain) : m.first;
    if (first >= rec.count) return false;
    auto f = fields[rec.first_field+first];
    uint32_t next = first+1+f.alternatives, offset = f.offset;
    while (chain && chain+2 < p.pos && p.kind[chain+1] == TK_DOT) {
        chain += 2;
        uint32_t field = member_index(f.type,chain);
        if (f.bits || field == no_site) return false;
        f = fields[records[f.type-ARM_RECORD].first_field+field];
        offset += f.offset;
    }
    uint32_t r = m.base+8;
    if (p.values[m.base].type == ARM_VOID && p.values[m.base].bits == ARM_ARRAY_FIELD) {
        if (!(f.bits & ARM_ARRAY_FIELD)) return false;
    } else if ((f.bits & ARM_ARRAY_FIELD) && f.type >= ARM_SCHAR && f.type <= ARM_CHAR &&
               p.values[m.base].type == (p.plain_char | ARM_ARRAY)) {
        uint32_t size = f.bits & ~ARM_ARRAY_FIELD, bytes = p.values[m.base].bits;
        if (!bytes || bytes > size+1 || size == ARM_UNKNOWN_COUNT) return false;
        if (bytes > size) --bytes;
        if (!frame_address(17,m.site+offset) || !frame_count(16,bytes) ||
            !p.emit(0x38401400u | (r << 5)) || !p.emit(0x38001620u) ||
            !p.emit(0xf1000610u) || !p.emit(0x54ffffa1u)) return false;
    } else {
        // A final scalar can initialize the first element without braces.
        if (last && (f.bits & ARM_ARRAY_FIELD) && (f.bits & ~ARM_ARRAY_FIELD) != ARM_UNKNOWN_COUNT)
            f.bits = 0;
        if (!read(m.base) || !coerce(m.base, f.type) || !frame_address(17, m.site+offset) ||
            !store_field(f.type, 17, r, f.bits)) return false;
    }
    if (last) {
        --p.top;
        if (p.top && p.ops[p.top-1] == TK_LBRACE && (marks[p.top-1].signature & ARM_ARRAY) &&
            marks[p.top-1].site + marks[p.top-1].first*size_of(m.signature) == m.site) {
            p.values[m.base] = {r,ARM_VOID,ARM_ARRAY_FIELD};
            return true;
        }
        p.values[m.base] = {r, m.signature | ARM_LVALUE};
        return frame_address(r, m.site);
    }
    --p.depth;
    marks[n].first = next;
    return designator(n);
}

// Find the largest occupied index, including out-of-order designators.
// Lookahead cannot consume references needed by the real expression pass.
__attribute__((noinline)) uint32_t initializer_count(uint32_t start) {
    uint32_t count = 0, next = 0, depth = 0;
    for (uint32_t k = start; k < p.end && (depth || p.kind[k] != TK_RBRACE); ++k) {
        uint8_t op = p.kind[k];
        if (!depth && (k == start || p.kind[k-1] == TK_COMMA)) {
            if (op == TK_LBRACK) {
                uint32_t prev = p.pos, saved = binding;
                p.pos = k+1;
                bool ok = constant_argument(next,frame_limit-1) && p.take(TK_RBRACK) && p.take(TK_ASSIGN);
                p.pos = prev;
                binding = saved;
                if (!ok) return 0;
            }
            if (++next > count) count = next;
        }
        if (op == TK_LPAREN || op == TK_LBRACE || op == TK_LBRACK) ++depth;
        if (op == TK_RPAREN || op == TK_RBRACE || op == TK_RBRACK) {
            if (!depth) return 0;
            --depth;
        }
    }
    return count;
}
bool array_index(ARM_THREAD uint32_t& i, uint32_t count) {
    if (p.take(TK_LBRACK) &&
        (!constant_argument(i,count-1) || !p.take(TK_RBRACK) || !p.take(TK_ASSIGN))) return false;
    return i < count;
}

// Scalar and one-dimensional array compound literals have block lifetime.
// Keep the home slot on the expression stack until the closing brace.
__attribute__((noinline)) bool start_literal(uint32_t type, uint32_t count) {
    if (p.top == ARM_OPERATORS || arm_record(type) || !p.take(TK_LBRACE)) return false;
    if (count == no_site) {
        count = initializer_count(p.pos);
        if (!count) return false;
    }
    uint32_t slot = live;
    if (!bind(no_site,type,count)) return false;
    auto off = locals[slot].offset;
    if (count && !zero_frame(off,(extent()-off)/8)) return false;
    marks[p.top] = Mark{slot,p.depth,type,0};
    p.ops[p.top++] = TK_LBRACE;
    return !count || array_index(marks[p.top-1].first,count);
}
bool literal_element(bool last) {
    auto m = marks[p.top-1];
    auto v = locals[m.site];
    uint32_t r = 8+m.base;
    if (p.depth != m.base+1 || m.first >= (v.count ? v.count : 1u) ||
        !read(m.base) || !coerce(m.base,v.type) ||
        !memory(true,v.type,r,19,v.offset+m.first*arm_size(v.type))) return false;
    if (last) {
        --p.top;
        p.values[m.base] = {r,v.type | (v.count ? ARM_ARRAY : ARM_LVALUE),v.count};
        return frame_address(r,v.offset);
    }
    --p.depth;
    ++marks[p.top-1].first;
    return v.count && array_index(marks[p.top-1].first,v.count);
}

// A register bank that cannot hold the whole value is exhausted. Darwin
// passes ordinary small aggregates as one or two 8-byte words. Homogeneous
// FP aggregates keep their element alignment, including on the stack.
uint32_t record_location(uint32_t t, ARM_THREAD Placement& loc, bool unnamed = false) const {
    if (loc.aapcs) unnamed = false;
    if (by_address(t)) return loc.next(ARM_LONG,unnamed);
    ARM_DEVICE const auto& rec = records[t-ARM_RECORD];
    uint32_t align = rec.hfa && !unnamed ? arm_hfa_width(rec.hfa) : 8u;
    uint32_t count = (rec.size+align-1)/align;
    uint32_t bytes = count*align;
    if (rec.align > align) align = rec.align;
    if (!unnamed) {
        uint32_t first = rec.hfa ? loc.floating : loc.integer;
        if (loc.aapcs && !rec.hfa && align >= 16) first = (first+1) & ~1u;
        bool fits = first+count <= 8;
        if (rec.hfa) loc.floating = fits ? first+count : 8u;
        else loc.integer = fits ? first+count : 8u;
        if (fits) return first;
    }
    uint32_t offset = (loc.bytes+align-1) & ~(align-1);
    loc.bytes = offset+(loc.aapcs ? (bytes+7)&~7u : bytes);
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
