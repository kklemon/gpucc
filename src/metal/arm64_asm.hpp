// Included in ArmFlowParser. Parse one register-only extended asm statement.
// Limit constraints to integer locals. A W destination clears the upper
// half even when the associated C object is an unsigned long.
void asm_space(ARM_THREAD uint32_t& at, uint32_t end) const {
    while (at < end && (p.src[at] == ' ' || p.src[at] == '\t')) ++at;
}
bool asm_register(ARM_THREAD uint32_t& at, uint32_t end, bool comma, bool wide, char number) const {
    asm_space(at,end);
    if (comma) {
        if (at == end || p.src[at++] != ',') return false;
        asm_space(at,end);
    }
    return end-at >= 3 && p.src[at++] == '%' && p.src[at++] == (wide ? 'x' : 'w') &&
           p.src[at++] == number;
}
uint32_t asm_local(bool output, bool modify) {
    if (p.peek() != TK_STR) return live;
    uint32_t k = p.pos++;
    ARM_DEVICE const char* c = p.src+p.off[k];
    if (p.len[k] != (output ? 4u : 3u) || c[0] != '"' ||
        (output && c[1] != (modify ? '+' : '=')) || c[1+uint32_t(output)] != 'r' ||
        !p.take(TK_LPAREN) || p.peek() != TK_IDENT) return live;
    auto index = lookup(p.pos++);
    if (!p.take(TK_RPAREN) || index == live || locals[index].count ||
        locals[index].type > ARM_ULLONG) return live;
    return index;
}
__attribute__((noinline)) bool assembly() {
    p.take(TK_VOLATILE);
    if (!p.take(TK_LPAREN) || p.peek() != TK_STR) return false;
    uint32_t k = p.pos++;
    if (p.len[k] < 2 || p.src[p.off[k]] != '"') return false;
    uint32_t at = p.off[k]+1, end = at+p.len[k]-2;
    asm_space(at,end);
    uint32_t first = at;
    while (at < end && p.src[at] != ' ' && p.src[at] != '\t') ++at;
    uint32_t n = at-first;
    ARM_DEVICE const char* s = p.src+first;
    asm_space(at,end);
    if (!n || (n == 3 && s[0] == 'n' && s[1] == 'o' && s[2] == 'p')) {
        if (p.take(TK_COLON)) {
            if (!p.take(TK_COLON) || !p.take(TK_COLON) || p.peek() != TK_STR) return false;
            uint32_t id = p.pos++;
            ARM_DEVICE const char* c = p.src+p.off[id];
            if (p.len[id] != 8 || c[0] != '"' || c[1] != 'm' || c[2] != 'e' || c[3] != 'm' ||
                c[4] != 'o' || c[5] != 'r' || c[6] != 'y') return false;
        }
        return at == end && p.take(TK_RPAREN) && (!n || p.emit(0xd503201fu));
    }
    bool crc = (n == 6 || n == 7) && s[0] == 'c' && s[1] == 'r' && s[2] == 'c' &&
               s[3] == '3' && s[4] == '2' && (n == 6 || s[5] == 'c');
    bool wide = at+1 < end && p.src[at+1] == 'x';
    uint32_t insn;
    if (crc) {
        char size = s[n-1];
        uint32_t code = size == 'b' ? 0 : size == 'h' ? 1 : size == 'w' ? 2 : size == 'x' ? 3 : 4;
        if (code > 3 || !asm_register(at,end,false,false,'0') ||
            !asm_register(at,end,true,false,'0')) return false;
        wide = code == 3;
        insn = 0x1ac94108u | (code << 10) | (n == 7 ? 0x1000u : 0u);
    } else {
        if (!asm_register(at,end,false,wide,'0')) return false;
        if (n == 3 && s[0] == 'c' && s[1] == 'l' && s[2] == 'z') insn = 0x5ac01128u;
        else if (n == 4 && s[0] == 'r' && s[1] == 'b' && s[2] == 'i' && s[3] == 't') insn = 0x5ac00128u;
        else if (n == 3 && s[0] == 'r' && s[1] == 'e' && s[2] == 'v')
            insn = wide ? 0x5ac00d28u : 0x5ac00928u;
        else return false;
    }
    if (!asm_register(at,end,true,wide,'1')) return false;
    asm_space(at,end);
    if (at != end || !p.take(TK_COLON)) return false;
    uint32_t dst = asm_local(true,crc);
    if (dst == live || !p.take(TK_COLON)) return false;
    uint32_t src = asm_local(false,false);
    if (src == live || !p.take(TK_RPAREN)) return false;
    auto a = locals[dst], b = locals[src];
    if (wide && (!arm_wide(b.type) || (!crc && !arm_wide(a.type)))) return false;
    return (!crc || memory(false,a.type,8,19,a.offset)) && memory(false,b.type,9,19,b.offset) &&
           p.emit(insn | (wide ? 0x80000000u : 0u)) && memory(true,a.type,8,19,a.offset);
}
