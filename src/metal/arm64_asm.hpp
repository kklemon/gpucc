// Included in ArmFlowParser. Keep the register allocator local to one
// extended asm statement. The C expression stack is empty here, so x8..x15
// can hold distinct operands unless an input matches an output constraint.
#ifdef GPUCC_METAL_SHADER
#define ARM_STRING constant
#else
#define ARM_STRING
#endif
static constexpr uint64_t mnemonic(ARM_STRING const char* s) {
    uint64_t v = 0;
    while (*s) v = (v << 8) | uint8_t(*s++);
    return v;
}
#undef ARM_STRING
struct AsmOperand {
    uint32_t name, slot, reg, type;
    bool output, ready, mem, immediate;
};
struct AsmText {
    AsmOperand operands[8];
    uint32_t count, outputs, at, size, written, clobbers, ready;
    char data[384];
    char peek() const { return at < size ? data[at] : 0; }
    bool take(char c) {
        if (peek() != c) return false;
        ++at;
        return true;
    }
    void space() { while (take(' ') || take('\t') || take('\r')) {} }
    uint64_t word() {
        space();
        uint64_t value = 0;
        uint32_t start = at;
        while ((peek() >= 'a' && peek() <= 'z') || (peek() >= '0' && peek() <= '9')) {
            value = (value << 8) | uint8_t(data[at++]);
            if (at-start > 8) return 0;
        }
        space();
        return value;
    }
};

__attribute__((noinline)) bool asm_constraint(ARM_THREAD AsmText& s, bool output) {
    if (s.count == 8) return false;
    uint32_t name = no_site;
    if (p.take(TK_LBRACK)) {
        if (p.peek() != TK_IDENT) return false;
        name = p.pos++;
        for (uint32_t n = 0; n < s.count; ++n)
            if (s.operands[n].name != no_site && p.same(name,s.operands[n].name)) return false;
        if (!p.take(TK_RBRACK)) return false;
    }
    if (p.peek() != TK_STR) return false;
    uint32_t id = p.pos++;
    ARM_DEVICE const char* c = p.src+p.off[id];
    uint32_t n = p.len[id], k = 1;
    if (n < 3 || c[0] != '"' || !p.take(TK_LPAREN)) return false;
    bool read = !output || c[1] == '+';
    if (output) {
        if (c[1] != '=' && c[1] != '+') return false;
        ++k;
        if (c[k] == '&') ++k;
    }
    if (k+2 != n) return false;
    char constraint = c[k];
    uint32_t reg = 8+s.count, slot = live, type = ARM_INT;
    bool mem = constraint == 'm', imm = constraint == 'i';
    if (imm) {
        if (output || (p.peek() != TK_INT && p.peek() != PENDING_LITERAL)) return false;
        auto v = arm_number(p.src+p.off[p.pos],p.len[p.pos]);
        ++p.pos;
        if (v.type == ARM_INVALID || v.value > 65535) return false;
        reg = uint32_t(v.value);
    } else {
        bool indirect_mem = mem && p.take(TK_STAR);
        uint32_t cast = ARM_INVALID;
        if (indirect_mem && p.take(TK_LPAREN)) {
            // GNU memory constraints can describe a whole array via
            // *(T (*)[N])p. The operand still names its base address.
            cast = arm_specifier(p);
            uint32_t n;
            if (cast == ARM_INVALID || !p.take(TK_LPAREN) || !p.take(TK_STAR) ||
                !p.take(TK_RPAREN) || !p.take(TK_LBRACK) || !constant_argument(n,0xffffffffu) ||
                !n || !p.take(TK_RBRACK) || !p.take(TK_RPAREN)) return false;
        }
        bool addr = !mem && !output && p.take(TK_AMP);
        if (p.peek() != TK_IDENT) return false;
        slot = lookup(p.pos++);
        if (slot >= live || locals[slot].count) return false;
        auto v = locals[slot];
        type = v.type;
        if (type >= ARM_INVALID || arm_record(type) || type == ARM_VOID || arm_fp(type)) return false;
        if (constraint >= '0' && constraint <= '7') {
            uint32_t match = uint32_t(constraint-'0');
            if (output || match >= s.outputs || s.operands[match].mem || s.operands[match].ready ||
                arm_wide(s.operands[match].type) != arm_wide(type)) return false;
            reg = 8+match;
            s.operands[match].ready = true;
        } else if (!mem && constraint != 'r') return false;
        if (indirect_mem) {
            if (type < ARM_PTR || arm_callback(type) || !memory(false,type,reg,19,v.offset)) return false;
            type = arm_pointee(type);
            if (cast != ARM_INVALID && cast != type) return false;
            if (type == ARM_VOID || arm_record(type)) return false;
        } else if (addr || mem) {
            if (!frame_address(reg,v.offset)) return false;
            if (addr) type = arm_pointer_to(type);
        } else if (read && !memory(false,type,reg,19,v.offset)) return false;
    }
    if (!p.take(TK_RPAREN)) return false;
    s.operands[s.count++] = AsmOperand{name,slot,reg,type,output,read,mem,imm};
    if (output) ++s.outputs;
    return true;
}

struct AsmArg { uint32_t value; bool wide, imm;
    uint32_t bytes = 0;
    bool update = false; };
__attribute__((noinline)) bool asm_arg(ARM_THREAD AsmText& s, ARM_THREAD AsmArg& arg,
                                       bool comma, bool write, bool mem = false) {
    s.space();
    if (comma && !s.take(',')) return false;
    s.space();
    bool bracket = mem && s.take('[');
    if (bracket) s.space();
    bool hash = s.take('#');
    if (hash && s.peek() >= '0' && s.peek() <= '9') {
        uint32_t value = 0;
        while (s.peek() >= '0' && s.peek() <= '9') {
            value = value*10 + uint32_t(s.data[s.at++]-'0');
            if (value > 65535) return false;
        }
        arg = AsmArg{value,false,true};
        return !mem && !write;
    }
    // x0..x7 are free between calls. Fixed scratch registers must
    // appear in the clobber list and be assigned before their first read.
    if (!hash && !mem && (s.peek() == 'w' || s.peek() == 'x')) {
        bool wide = s.data[s.at++] == 'x';
        if (s.take('z')) {
            if (write || !s.take('r')) return false;
            arg = AsmArg{31,wide,false};
            return true;
        }
        if (s.peek() < '0' || s.peek() > '7') return false;
        uint32_t reg = uint32_t(s.data[s.at++]-'0');
        if (!((write ? s.clobbers : s.ready) & (1u << reg))) return false;
        if (write) s.written = 8+reg;
        arg = AsmArg{reg,wide,false};
        return true;
    }
    if (!s.take('%')) return false;
    char modifier = s.peek();
    bool w = s.take('w'), x = s.take('x'), literal = s.take('c');
    if (uint32_t(w)+uint32_t(x)+uint32_t(literal) > 1) return false;
    uint32_t index = s.count;
    if (s.take('[')) {
        uint32_t first = s.at;
        while (s.at < s.size && s.peek() != ']') ++s.at;
        uint32_t len = s.at-first;
        if (!len || !s.take(']')) return false;
        for (uint32_t i = 0; i < s.count; ++i) {
            auto name = s.operands[i].name;
            if (name == no_site || p.len[name] != len) continue;
            uint32_t j = 0;
            while (j < len && p.src[p.off[name]+j] == s.data[first+j]) ++j;
            if (j == len) { index = i; break; }
        }
    } else if (s.peek() >= '0' && s.peek() <= '7') index = uint32_t(s.data[s.at++]-'0');
    if (index >= s.count) return false;
    ARM_THREAD auto& v = s.operands[index];
    if (v.immediate) {
        arg = AsmArg{v.reg,false,true};
        return !mem && !write && !w && !x;
    }
    if (hash || literal || (x && !arm_wide(v.type)) || v.mem != (mem && !bracket)) return false;
    if (bracket) {
        s.space();
        if (!s.take(']') || w || !arm_wide(v.type) || !v.ready) return false;
    } else {
        if (write ? !v.output : !v.ready) return false;
        if (write) s.written = index;
    }
    arg = AsmArg{v.reg,modifier != 'w' && arm_wide(v.type),false,v.mem ? arm_size(v.type) : 0u,bracket && v.output};
    return true;
}

__attribute__((noinline)) bool asm_instruction(ARM_THREAD AsmText& s) {
    uint64_t op = s.word();
    if (op == mnemonic("nop")) return p.emit(0xd503201fu);
    if (op == mnemonic("yield")) return p.emit(0xd503203fu);
    if (op == mnemonic("isb")) return p.emit(0xd5033fdfu);
    if (op == mnemonic("dmb")) {
        uint64_t domain = s.word();
        if (domain == mnemonic("ish")) return p.emit(0xd5033bbfu);
        if (domain == mnemonic("ishst")) return p.emit(0xd5033abfu);
        if (domain == mnemonic("ishld")) return p.emit(0xd50339bfu);
        return false;
    }
    AsmArg d, a, b;
    bool store = op == mnemonic("str") || op == mnemonic("stlr");
    if (!asm_arg(s,d,false,!store) || d.imm) return false;
    uint32_t sf = d.wide ? 0x80000000u : 0, dst = d.value;
    if (store || op == mnemonic("ldr") || op == mnemonic("ldar")) {
        if (!asm_arg(s,a,true,store,true) || (a.bytes && a.bytes != (d.wide ? 8u : 4u))) return false;
        if (op == mnemonic("ldar") || op == mnemonic("stlr"))
            return p.emit((store ? 0x889ffc00u : 0x88dffc00u) |
                          (d.wide ? 0x40000000u : 0u) | (a.value << 5) | dst);
        s.space();
        if (s.peek() == ',') {
            if (!a.update || a.value == dst || !asm_arg(s,b,true,false) || !b.imm || b.value > 255)
                return false;
            return p.emit((store ? 0xb8000400u : 0xb8400400u) | (d.wide ? 0x40000000u : 0u) |
                          (b.value << 12) | (a.value << 5) | dst);
        }
        return memory(store,d.wide ? ARM_ULONG : ARM_UINT,dst,a.value);
    }
    if (!asm_arg(s,a,true,false)) return false;
    if (op == mnemonic("mov") && a.imm) return p.emit(sf | 0x52800000u | (a.value << 5) | dst);
    if (a.imm || a.wide != d.wide) return false;
    uint32_t pair = (a.value << 5) | dst;
    if (op == mnemonic("mov")) return p.emit(sf | 0x2a0003e0u | (a.value << 16) | dst);
    if (op == mnemonic("neg")) return p.emit(sf | 0x4b0003e0u | (a.value << 16) | dst);
    if (op == mnemonic("clz")) return p.emit(sf | 0x5ac01000u | pair);
    if (op == mnemonic("rbit")) return p.emit(sf | 0x5ac00000u | pair);
    if (op == mnemonic("rev")) return p.emit(sf | (d.wide ? 0x5ac00c00u : 0x5ac00800u) | pair);
    if (op == mnemonic("rev16")) return p.emit(sf | 0x5ac00400u | pair);
    if (op == mnemonic("rev32")) return d.wide && p.emit(0xdac00800u | pair);
    if (!asm_arg(s,b,true,false)) return false;
    bool sub = op == mnemonic("sub") || op == mnemonic("subs");
    bool add = op == mnemonic("add") || op == mnemonic("adds");
    uint32_t flags = op == mnemonic("adds") || op == mnemonic("subs") ? 0x20000000u : 0u;
    if (b.imm) {
        if (add || sub)
            return b.value <= 4095 && p.emit(sf | flags | (sub ? 0x51000000u : 0x11000000u) |
                                            (b.value << 10) | pair);
        uint32_t bits = d.wide ? 64u : 32u;
        if (b.value >= bits) return false;
        uint32_t width = d.wide ? 0x80400000u : 0;
        if (op == mnemonic("ror"))
            return p.emit(width | 0x13800000u | (a.value << 16) | (b.value << 10) | pair);
        bool left = op == mnemonic("lsl");
        if (!left && op != mnemonic("lsr") && op != mnemonic("asr")) return false;
        uint32_t start = left ? (bits-b.value)%bits : b.value;
        uint32_t end = left ? bits-1-b.value : bits-1;
        return p.emit(width | (op == mnemonic("asr") ? 0x13000000u : 0x53000000u) |
                      (start << 16) | (end << 10) | pair);
    }
    uint32_t regs = (b.value << 16) | pair;
    if ((op >> 8) == mnemonic("crc32") || (op >> 8) == mnemonic("crc32c")) {
        char last = char(op & 255);
        uint32_t code = last == 'b' ? 0 : last == 'h' ? 1 : last == 'w' ? 2 : last == 'x' ? 3 : 4;
        return !d.wide && code < 4 && b.wide == (code == 3) &&
               p.emit(0x1ac04000u | (b.wide ? 0x80000000u : 0u) | (code << 10) |
                      ((op >> 8) == mnemonic("crc32c") ? 0x1000u : 0u) | regs);
    }
    if (b.wide != d.wide) return false;
    uint32_t word = 0;
    if (add || sub) word = flags | (sub ? 0x4b000000u : 0x0b000000u);
    else if (op == mnemonic("adc")) word = 0x1a000000u;
    else if (op == mnemonic("adcs")) word = 0x3a000000u;
    else if (op == mnemonic("sbc")) word = 0x5a000000u;
    else if (op == mnemonic("sbcs")) word = 0x7a000000u;
    else if (op == mnemonic("umulh")) return d.wide && p.emit(0x9bc07c00u | regs);
    else if (op == mnemonic("smulh")) return d.wide && p.emit(0x9b407c00u | regs);
    else if (op == mnemonic("and")) word = 0x0a000000u;
    else if (op == mnemonic("orr")) word = 0x2a000000u;
    else if (op == mnemonic("eor")) word = 0x4a000000u;
    else if (op == mnemonic("mul")) word = 0x1b007c00u;
    else if (op == mnemonic("lsl")) word = 0x1ac02000u;
    else if (op == mnemonic("lsr")) word = 0x1ac02400u;
    else if (op == mnemonic("asr")) word = 0x1ac02800u;
    else if (op == mnemonic("ror")) word = 0x1ac02c00u;
    else return false;
    return p.emit(sf | word | regs);
}

__attribute__((noinline)) bool asm_line(ARM_THREAD AsmText& s) {
    s.space();
    if (s.at == s.size) return true;
    if (s.peek() != ';' && s.peek() != '/') {
        s.written = no_site;
        if (!asm_instruction(s)) return false;
        if (s.written < s.count) s.operands[s.written].ready = true;
        else if (s.written != no_site) s.ready |= 1u << (s.written-8);
        s.space();
    }
    return s.at == s.size || s.peek() == ';' ||
           (s.peek() == '/' && s.at+1 < s.size && s.data[s.at+1] == '/');
}

__attribute__((noinline)) bool assembly() {
    p.take(TK_VOLATILE);
    if (!p.take(TK_LPAREN) || p.peek() != TK_STR) return false;
    AsmText s;
    s.count = s.outputs = s.at = s.size = s.clobbers = s.ready = 0;
    uint32_t first = p.pos;
    while (p.take(TK_STR)) {}
    uint32_t last = p.pos;
    for (uint32_t group = 0; group < 3 && p.take(TK_COLON); ++group) {
        if (p.peek() == TK_RPAREN || p.peek() == TK_COLON) continue;
        do {
            if (group < 2) {
                if (!asm_constraint(s,group == 0)) return false;
            } else {
                if (p.peek() != TK_STR) return false;
                uint32_t k = p.pos++;
                ARM_DEVICE const char* c = p.src+p.off[k];
                if ((p.len[k] != 4 && p.len[k] != 8) || c[0] != '"') return false;
                uint64_t clobber = 0;
                for (uint32_t i = 1; i+1 < p.len[k]; ++i) clobber = (clobber << 8) | uint8_t(c[i]);
                if (p.len[k] == 4 && (c[1] == 'x' || c[1] == 'w') && c[2] >= '0' && c[2] <= '7')
                    s.clobbers |= 1u << (c[2]-'0');
                else if (clobber != mnemonic("memory") && clobber != mnemonic("cc")) return false;
            }
        } while (p.take(TK_COMMA));
    }
    if (!p.take(TK_RPAREN)) return false;
    // Decode the concatenated template one line at a time. A long
    // unrolled sequence needs no extra thread-private scratch space.
    for (uint32_t k = first; k < last; ++k) {
        uint32_t n = p.len[k];
        ARM_DEVICE const char* src = p.src+p.off[k];
        if (n < 2 || src[0] != '"' || src[n-1] != '"') return false;
        for (uint32_t i = 1; i < n-1;) {
            uint32_t c = arm_byte(src,n-1,i);
            if (!c || c > 127) return false;
            if (c == '\n') {
                if (!asm_line(s)) return false;
                s.at = s.size = 0;
            } else {
                if (s.size == sizeof(s.data)) return false;
                s.data[s.size++] = char(c);
            }
        }
    }
    if (!asm_line(s)) return false;
    for (uint32_t i = 0; i < s.outputs; ++i) {
        auto v = s.operands[i];
        if (!v.ready || (!v.mem && !memory(true,v.type,v.reg,19,locals[v.slot].offset))) return false;
    }
    return true;
}
