// Included in ArmFlowParser. Keep the register allocator local to one
// extended asm statement. The C expression stack is empty here. Allocate
// x8..x15, then x0..x7, excluding explicit clobbers and reserving x16/x17
// for address calculation and member writeback.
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
    uint32_t name, slot, reg, type, member;
    bool output, ready, mem, immediate;
    uint32_t condition = no_site;
};
struct AsmText {
    AsmOperand operands[24];
    uint32_t registers, labels[10], pending[10];
    uint32_t count, outputs, at, size, written, clobbers, ready;
    uint32_t first_label, destinations, readwrite;
    bool flags;
    char data[384];
    char peek() const { return at < size ? data[at] : 0; }
    bool take(char c) {
        if (peek() != c) return false;
        ++at;
        return true;
    }
    void space() { while (take(' ') || take('\t') || take('\r')) {} }
    __attribute__((noinline)) uint64_t word() {
        space();
        uint64_t value = 0;
        uint32_t start = at;
        while ((peek() >= 'a' && peek() <= 'z') || (peek() >= 'A' && peek() <= 'Z') ||
               (peek() >= '0' && peek() <= '9')) {
            char ch = data[at++];
            value = (value << 8) | uint8_t(ch >= 'A' && ch <= 'Z' ? ch+32 : ch);
            if (at-start > 8) return 0;
        }
        space();
        return value;
    }
};

__attribute__((noinline)) bool asm_constraint(ARM_THREAD AsmText& s, bool output) {
    if (s.count == 24) return false;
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
    uint32_t condition = no_site;
    if (output && !read && k == 2 && n == 8 && c[2] == '@' && c[3] == 'c' && c[4] == 'c') {
        condition = asm_condition((uint32_t(uint8_t(c[5])) << 8) | uint8_t(c[6]));
        if (condition == no_site) return false;
    } else if (k+2 != n) return false;
    char constraint = condition == no_site ? c[k] : 'r';
    if (read && output) ++s.readwrite;
    uint32_t reg = 0, slot = live, type = ARM_INT, member = no_site;
    bool mem = constraint == 'm', imm = constraint == 'i' || constraint == 'I';
    if (imm) {
        while (binding < job->bindings && refs[binding].token < p.pos) ++binding;
        if (output || binding == job->bindings || refs[binding].token != p.pos ||
            refs[binding].index != ARM_EVAL) return false;
        auto ref = refs[binding++];
        p.pos = ref.upper;
        reg = ref.type;
        if (constraint == 'I' && reg > 4095 && (reg & 4095)) return false;
    } else {
        if (condition != no_site) reg = 17; // materialized at writeback only
        else {
            if (s.registers == 16) return false;
            reg = (8+s.registers++) & 15;
        }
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
        uint32_t token = p.pos++;
        slot = lookup(token);
        if (slot == live) {
            if (output || addr || constraint != 'r' || !p.take(TK_RPAREN)) return false;
            while (binding < job->bindings && refs[binding].token < token) ++binding;
            if (binding == job->bindings || refs[binding].token != token) return false;
            auto ref = refs[binding++];
            if (!(ref.type & ARM_ARRAY) || ref.index == ARM_ALIAS || ref.index == ARM_EVAL ||
                p.out->calls >= job->targets+job->bindings+job->extra_sites ||
                !global_address(ref,reg)) return false;
            type = arm_pointer_to(ref.type & ARM_TYPE_MASK);
            s.operands[s.count++] = AsmOperand{name,slot,reg,type,no_site,false,true,false,false};
            return true;
        }
        if (locals[slot].count) return false;
        auto v = locals[slot];
        type = v.type;
        if (type >= ARM_INVALID || arm_record(type) || type == ARM_VOID || arm_fp(type)) return false;
        if (constraint >= '0' && constraint <= '7') {
            uint32_t match = uint32_t(constraint-'0');
            if (output || match >= s.outputs || s.operands[match].mem || s.operands[match].ready ||
                s.operands[match].condition != no_site ||
                arm_wide(s.operands[match].type) != arm_wide(type)) return false;
            --s.registers;
            reg = s.operands[match].reg;
            s.operands[match].ready = true;
        } else if (!mem && constraint != 'r') return false;
        if (p.take(TK_ARROW)) {
            if (addr || constraint != 'r' || type < ARM_PTR || p.peek() != TK_IDENT) return false;
            uint32_t rec = arm_pointee(type), index = member_index(rec,p.pos++);
            if (index == no_site) return false;
            auto f = fields[records[rec-ARM_RECORD].first_field+index];
            if (f.bits || f.type == ARM_VOID || arm_fp(f.type) || arm_record(f.type)) return false;
            member = f.offset;
            type = f.type;
            if (read && (!memory(false,ARM_LONG,16,19,v.offset) ||
                         !memory(false,type,reg,16,member))) return false;
        } else if (indirect_mem) {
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
    if (condition != no_site && type >= ARM_VOID) return false;
    s.operands[s.count++] = AsmOperand{name,slot,reg,type,member,output,read,mem,imm,condition};
    if (output) ++s.outputs;
    return true;
}

struct AsmArg { uint32_t value; bool wide, imm;
    uint32_t bytes = 0;
    bool update = false, indexed = false; };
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
        bool hex = s.take('0') && (s.take('x') || s.take('X'));
        uint32_t first = s.at;
        while (true) {
            char c = s.peek();
            uint32_t digit;
            if (c >= '0' && c <= '9') digit = uint32_t(c-'0');
            else if (hex && c >= 'a' && c <= 'f') digit = uint32_t(c-'a')+10;
            else if (hex && c >= 'A' && c <= 'F') digit = uint32_t(c-'A')+10;
            else break;
            ++s.at;
            value = value*(hex ? 16u : 10u)+digit;
            if (value > 65535) return false;
        }
        if (hex && first == s.at) return false;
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
        if (write) s.written = 24+reg;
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
    } else if (s.peek() >= '0' && s.peek() <= '9') {
        index = uint32_t(s.data[s.at++]-'0');
        if (s.peek() >= '0' && s.peek() <= '9') index = 10*index+uint32_t(s.data[s.at++]-'0');
    }
    if (index >= s.count) return false;
    ARM_THREAD auto& v = s.operands[index];
    if (v.condition != no_site) return false;
    if (v.immediate) {
        arg = AsmArg{v.reg,false,true};
        return !mem && !write && !w && !x;
    }
    if (hash || literal || (x && !arm_wide(v.type)) || v.mem != (mem && !bracket)) return false;
    bool indexed = false;
    if (bracket) {
        s.space();
        indexed = s.peek() == ',';
        if ((!indexed && !s.take(']')) || w || !arm_wide(v.type) || !v.ready) return false;
    } else {
        if (write ? !v.output : !v.ready) return false;
        if (write) s.written = index;
    }
    arg = AsmArg{v.reg,modifier != 'w' && arm_wide(v.type),false,v.mem ? arm_size(v.type) : 0u,bracket && v.output,indexed};
    return true;
}

__attribute__((noinline)) uint32_t asm_condition(uint64_t name) const {
    switch (name) {
        case mnemonic("eq"): return 0;
        case mnemonic("ne"): return 1;
        case mnemonic("hs"): case mnemonic("cs"): return 2;
        case mnemonic("lo"): case mnemonic("cc"): return 3;
        case mnemonic("mi"): return 4;
        case mnemonic("pl"): return 5;
        case mnemonic("vs"): return 6;
        case mnemonic("vc"): return 7;
        case mnemonic("hi"): return 8;
        case mnemonic("ls"): return 9;
        case mnemonic("ge"): return 10;
        case mnemonic("lt"): return 11;
        case mnemonic("gt"): return 12;
        case mnemonic("le"): return 13;
        default: return no_site;
    }
}

__attribute__((noinline)) bool asm_writeback(ARM_THREAD AsmText& s) {
    for (uint32_t i = 0; i < s.outputs; ++i) {
        auto v = s.operands[i];
        if (v.condition != no_site) {
            // CSET leaves NZCV intact for subsequent flag outputs.
            if (!s.flags || !p.emit(0x1a9f07e0u | ((v.condition^1u) << 12) | v.reg)) return false;
        } else if (!v.ready) return false;
        if (v.member != no_site) {
            if (!memory(false,ARM_LONG,16,19,locals[v.slot].offset) ||
                !memory(true,v.type,v.reg,16,v.member)) return false;
        } else if (!v.mem && !memory(true,v.type,v.reg,19,locals[v.slot].offset)) return false;
    }
    return true;
}

// %l[name] and %lN refer to C labels. A '+' output contributes a
// second (implicit input) operand when numbering the destinations.
__attribute__((noinline)) bool asm_goto(ARM_THREAD AsmText& s, uint32_t word) {
    if (!s.take('l') || !s.destinations) return false;
    uint32_t index = 0;
    if (s.take('[')) {
        uint32_t start = s.at;
        while (s.at < s.size && s.peek() != ']') ++s.at;
        uint32_t n = s.at-start;
        if (!n || !s.take(']')) return false;
        for (; index < s.destinations; ++index) {
            uint32_t token = s.first_label+index*2;
            if (p.len[token] != n) continue;
            uint32_t k = 0;
            while (k < n && s.data[start+k] == p.src[p.off[token]+k]) ++k;
            if (k == n) break;
        }
    } else {
        if (s.peek() < '0' || s.peek() > '9') return false;
        while (s.peek() >= '0' && s.peek() <= '9') {
            index = index*10+uint32_t(s.data[s.at++]-'0');
            if (index > ARM_LABELS+48) return false;
        }
        if (index < s.count+s.readwrite) return false;
        index -= s.count+s.readwrite;
    }
    if (index >= s.destinations) return false;
    // Guard the taken path with the inverse condition. That path saves
    // outputs before a C jump, even when the jump must restore SP.
    uint32_t skip = p.used;
    bool conditional = word != 0x14000000u;
    if (conditional && !p.emit(0)) return false;
    if (!asm_writeback(s) || !label_edge(s.first_label+index*2,true)) return false;
    if (conditional)
        p.words[skip] = (word ^ ((word >> 24) == 0x54 ? 1u : 0x01000000u)) | ((p.used-skip) << 5);
    return true;
}

// B.cond and CBZ/CBNZ share a signed 19-bit word displacement.
// Store forward chains in that field until the next numbered label.
__attribute__((noinline)) bool asm_branch(ARM_THREAD AsmText& s, uint32_t word) {
    s.space();
    if (s.take('%')) return asm_goto(s,word);
    if (s.peek() < '0' || s.peek() > '9') return false;
    uint32_t digit = uint32_t(s.data[s.at++]-'0');
    if (s.take('f')) {
        uint32_t next = s.pending[digit];
        s.pending[digit] = p.used+1;
        return p.emit(word | (next << 5));
    }
    if (!s.take('b') || s.labels[digit] == no_site) return false;
    if (word == 0x14000000u) return p.emit(branch(p.used,s.labels[digit]));
    return p.emit(word | (((s.labels[digit]-p.used) & 0x7ffffu) << 5));
}

__attribute__((noinline)) bool asm_label(ARM_THREAD AsmText& s) {
    uint32_t digit = uint32_t(s.data[s.at++]-'0');
    if (!s.take(':')) return false;
    uint32_t next = s.pending[digit];
    while (next) {
        uint32_t site = next-1, word = p.words[site];
        next = (word >> 5) & 0x7ffffu;
        p.words[site] = (word >> 24) == 0x14 ? branch(site,p.used) :
                        (word & 0xff00001fu) | ((p.used-site) << 5);
    }
    s.labels[digit] = p.used;
    s.pending[digit] = 0;
    s.space();
    return true;
}

// The low 16 bits can contain a single contiguous run of ones.
// Encode AND/ANDS (and the TST alias) as a rotated bitmask.
bool asm_mask(bool wide, bool flags, uint32_t regs, uint32_t mask) {
    if (!mask) return false;
    uint32_t lo = 0, ones = 0, bits = wide ? 64u : 32u;
    while (!(mask & 1)) { ++lo; mask >>= 1; }
    while (mask & 1) { ++ones; mask >>= 1; }
    return !mask && p.emit((wide ? 0x92400000u : 0x12000000u) | (flags ? 0x60000000u : 0) |
                           (((bits-lo)%bits) << 16) | ((ones-1) << 10) | regs);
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
    if (op == mnemonic("b")) {
        if (!s.take('.')) return asm_branch(s,0x14000000u);
        auto cond = asm_condition(s.word());
        return cond != no_site && asm_branch(s,0x54000000u | cond);
    }
    if (op == mnemonic("cbnz") || op == mnemonic("cbz")) {
        if (!asm_arg(s,a,false,false) || a.imm) return false;
        s.space();
        return s.take(',') && asm_branch(s,(op == mnemonic("cbnz") ? 0x35000000u : 0x34000000u) |
                                          (a.wide ? 0x80000000u : 0u) | a.value);
    }
    if (op == mnemonic("tbz") || op == mnemonic("tbnz")) {
        if (!asm_arg(s,a,false,false) || a.imm || !asm_arg(s,b,true,false) || !b.imm ||
            b.value >= (a.wide ? 64u : 32u)) return false;
        s.space();
        // Invert the short-range test and let B reach the target.
        uint32_t site = p.used;
        if (!s.take(',') || !p.emit(0) || !asm_branch(s,0x14000000u)) return false;
        p.words[site] = (op == mnemonic("tbz") ? 0x37000000u : 0x36000000u) |
                        ((b.value & 32) << 26) | ((b.value & 31) << 19) | ((p.used-site) << 5) | a.value;
        return true;
    }
    if (op == mnemonic("adds") || op == mnemonic("subs") || op == mnemonic("ands") ||
        op == mnemonic("adcs") || op == mnemonic("sbcs")) s.flags = true;
    if (op == mnemonic("cmp") || op == mnemonic("cmn") || op == mnemonic("tst")) {
        if (!asm_arg(s,a,false,false) || a.imm || !asm_arg(s,b,true,false)) return false;
        s.flags = true;
        uint32_t pair = (a.value << 5) | 31;
        bool test = op == mnemonic("tst"), minus = op == mnemonic("cmp");
        uint32_t flags = (a.wide ? 0x80000000u : 0u) | pair;
        if (b.imm) {
            if (test) return asm_mask(a.wide,true,pair,b.value);
            return b.value < 4096 && p.emit((minus ? 0x71000000u : 0x31000000u) | (b.value << 10) | flags);
        }
        uint32_t opcode = test ? 0x6a000000u : minus ? 0x6b000000u : 0x2b000000u;
        return a.wide == b.wide && p.emit(opcode | (b.value << 16) | flags);
    }
    bool store = op == mnemonic("str") || op == mnemonic("stlr") ||
                 op == mnemonic("strb") || op == mnemonic("strh");
    if (!asm_arg(s,d,false,!store) || d.imm) return false;
    uint32_t sf = d.wide ? 0x80000000u : 0, dst = d.value;
    if (op == mnemonic("cset")) {
        s.space();
        if (!s.take(',')) return false;
        uint32_t cond = asm_condition(s.word());
        return cond != no_site && p.emit(sf | 0x1a9f07e0u | ((cond^1u) << 12) | dst);
    }
    if (op == mnemonic("mrs")) {
        s.space();
        if (!d.wide || !s.take(',')) return false;
        auto name = s.word();
        if (!s.take('_') || s.word() != mnemonic("el0")) return false;
        if (name == mnemonic("cntvct")) return p.emit(0xd53be040u | dst);
        if (name == mnemonic("cntfrq")) return p.emit(0xd53be000u | dst);
        return false;
    }
    bool byte = op == mnemonic("ldrb") || op == mnemonic("strb");
    bool halfword = op == mnemonic("ldrh") || op == mnemonic("strh");
    if (store || byte || halfword || op == mnemonic("ldr") || op == mnemonic("ldar")) {
        if (d.wide && (byte || halfword)) return false;
        uint32_t t = byte ? ARM_UCHAR : halfword ? ARM_USHORT : d.wide ? ARM_ULONG : ARM_UINT;
        if (!asm_arg(s,a,true,store,true) || (a.bytes && a.bytes != arm_size(t))) return false;
        if (op == mnemonic("ldar") || op == mnemonic("stlr"))
            return !a.indexed && p.emit((store ? 0x889ffc00u : 0x88dffc00u) |
                          (d.wide ? 0x40000000u : 0u) | (a.value << 5) | dst);
        s.space();
        if (a.indexed) {
            if (!asm_arg(s,b,true,false)) return false;
            s.space();
            if (b.imm) return s.take(']') && memory(store,t,dst,a.value,b.value);
            uint32_t extend = 3;
            if (!b.wide) {
                if (!s.take(',')) return false;
                auto name = s.word();
                if (name != mnemonic("sxtw") && name != mnemonic("uxtw")) return false;
                extend = name == mnemonic("sxtw") ? 6u : 2u;
            }
            s.space();
            uint32_t size = byte ? 0u : halfword ? 1u : d.wide ? 3u : 2u;
            return s.take(']') && p.emit((size << 30) | (store ? 0x38200800u : 0x38600800u) |
                                        (b.value << 16) | (extend << 13) | (a.value << 5) | dst);
        }
        if (s.peek() == ',') {
            if (byte || halfword || !a.update || a.value == dst || !asm_arg(s,b,true,false) || !b.imm || b.value > 255)
                return false;
            return p.emit((store ? 0xb8000400u : 0xb8400400u) | (d.wide ? 0x40000000u : 0u) |
                          (b.value << 12) | (a.value << 5) | dst);
        }
        return memory(store,t,dst,a.value);
    }
    if (!asm_arg(s,a,true,false)) return false;
    if (op == mnemonic("mov") && a.imm) return p.emit(sf | 0x52800000u | (a.value << 5) | dst);
    if (a.imm || a.wide != d.wide) return false;
    uint32_t pair = (a.value << 5) | dst;
    if (op == mnemonic("mov")) return p.emit(sf | 0x2a0003e0u | (a.value << 16) | dst);
    if (op == mnemonic("uxth")) return !d.wide && p.emit(0x53003c00u | pair);
    if (op == mnemonic("cinv") || op == mnemonic("csel")) {
        bool invert = op == mnemonic("cinv");
        if (invert) b = a;
        else if (!asm_arg(s,b,true,false) || b.imm || b.wide != d.wide) return false;
        s.space();
        if (!s.take(',')) return false;
        uint32_t cond = asm_condition(s.word());
        return cond != no_site && p.emit(sf | (invert ? 0x5a800000u : 0x1a800000u) |
            (b.value << 16) | ((cond ^ uint32_t(invert)) << 12) | pair);
    }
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
        if (op == mnemonic("and") || op == mnemonic("ands"))
            return asm_mask(d.wide,op == mnemonic("ands"),pair,b.value);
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
    if ((add || sub) && d.wide && !b.wide) {
        s.space();
        if (!s.take(',')) return false;
        auto extend = s.word();
        if (extend != mnemonic("sxtw") && extend != mnemonic("uxtw")) return false;
        return p.emit(flags | (sub ? 0xcb200000u : 0x8b200000u) |
                      (extend == mnemonic("sxtw") ? 0xc000u : 0x4000u) | regs);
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
    else if (op == mnemonic("ands")) word = 0x6a000000u;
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
    while (s.peek() >= '0' && s.peek() <= '9') if (!asm_label(s)) return false;
    if (s.at == s.size) return true;
    if (s.peek() != ';' && s.peek() != '/') {
        s.written = no_site;
        if (!asm_instruction(s)) return false;
        if (s.written < s.count) s.operands[s.written].ready = true;
        else if (s.written != no_site) s.ready |= 1u << (s.written-24);
        s.space();
    }
    return s.at == s.size || s.peek() == ';' ||
           (s.peek() == '/' && s.at+1 < s.size && s.data[s.at+1] == '/');
}

__attribute__((noinline)) bool assembly() {
    uint32_t qualifiers = 0;
    while (p.take(TK_VOLATILE) || p.take(TK_GOTO) || p.take(TK_INLINE)) {
        uint32_t mask = p.kind[p.pos-1] == TK_GOTO ? 1u : p.kind[p.pos-1] == TK_VOLATILE ? 2u : 4u;
        if (qualifiers & mask) return false;
        qualifiers |= mask;
    }
    if (!p.take(TK_LPAREN) || p.peek() != TK_STR) return false;
    AsmText s;
    s.registers = s.count = s.outputs = s.at = s.size = s.clobbers = s.ready = 0;
    s.first_label = s.destinations = s.readwrite = 0;
    s.flags = false;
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
    if (qualifiers & 1) {
        if (!p.take(TK_COLON)) return false;
        s.first_label = p.pos;
        do {
            if (p.peek() != TK_IDENT || s.destinations == ARM_LABELS || label_index(p.pos) == no_site)
                return false;
            for (uint32_t i = 0; i < s.destinations; ++i)
                if (p.same(s.first_label+i*2,p.pos)) return false;
            ++p.pos;
            ++s.destinations;
        } while (p.take(TK_COMMA));
    }
    if (!p.take(TK_RPAREN)) return false;
    if (s.registers > 8 && (s.clobbers & ((1u << (s.registers-8))-1))) return false;
    for (uint32_t i = 0; i < 10; ++i) { s.labels[i] = no_site; s.pending[i] = 0; }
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
    for (uint32_t i = 0; i < 10; ++i) if (s.pending[i]) return false;
    return asm_writeback(s);
}
