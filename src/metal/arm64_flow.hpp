#pragma once

// Included by arm64.hpp. Keep the large per-function buffers off the
// compact path. The host resolves direct call signatures in token order.
// Each result lists its call sites in instruction order (inner calls first).
struct ArmFlowJob {
    ArmJob range;
    uint32_t targets, signatures[32]; // arity in low byte, unsigned result in bit 8
};
struct ArmCall { uint32_t word, token; };
struct ArmFlowCode {
    enum : uint32_t { capacity = 512 };
    uint32_t name, count, calls;
    ArmCall sites[32];
    uint32_t words[capacity];
};

struct ArmFlowParser {
    ArmEmitter<ArmFlowCode> p;
    ARM_DEVICE const ArmFlowJob* job;
    enum : uint32_t { slots = 32, no_site = 0xffffffffu };
    struct Local { uint32_t name; bool uns; };
    Local locals[slots];
    uint32_t live, high, target;
    // Call and short-circuit operators use the corresponding slot in
    // p.ops. No recursion is needed for nested calls or parentheses.
    struct Mark { uint32_t site, base, signature; };
    Mark marks[24];
    struct Control {
        uint32_t kind, scope, start, exit, breaks, continues;
        bool entry;
    };
    Control stack[24];
    uint32_t level;
    bool falls;

    ArmFlowParser(ARM_DEVICE const char* src, ARM_DEVICE const uint8_t* kind,
                  ARM_DEVICE const uint32_t* off, ARM_DEVICE const uint32_t* len,
                  ARM_DEVICE const ArmFlowJob* input, ARM_DEVICE ArmFlowCode* output)
        : p(src, kind, off, len, output), job(input) {}

    uint32_t lookup(uint32_t id) const {
        for (uint32_t i = live; i; --i) {
            uint32_t key = locals[i-1].name;
            if (p.len[id] != p.len[key]) continue;
            uint32_t j = 0;
            while (j < p.len[id] && p.src[p.off[id]+j] == p.src[p.off[key]+j]) ++j;
            if (j == p.len[id]) return i-1;
        }
        return live;
    }

    // x29 and x30 form a standard frame record. w8..w15 hold the live
    // expression values. Place spills immediately above the live locals.
    // No declaration can change the scope during argument evaluation.
    bool store(uint32_t slot, uint32_t r) {
        if (slot+1 > high) high = slot+1;
        return p.emit(0xb90003e0u | (slot << 10) | r);
    }
    bool load(uint32_t slot, uint32_t r) {
        return p.emit(0xb94003e0u | (slot << 10) | r);
    }
    bool value(uint32_t slot) {
        if (p.depth == 8 || slot >= live || !load(slot, 8+p.depth)) return false;
        p.values[p.depth] = {8+p.depth, locals[slot].uns};
        ++p.depth;
        return true;
    }
    bool call(Mark mark) {
        if (mark.base >= 8 || p.depth != mark.base + (mark.signature & 255) ||
            p.out->calls == 32) return false;
        for (uint32_t i = 0; i < mark.base; ++i)
            if (!store(live+i, 8+i)) return false;
        for (uint32_t i = mark.base; i < p.depth; ++i)
            if (!p.emit(0x2a0003e0u | ((8+i) << 16) | (i-mark.base))) return false;
        p.out->sites[p.out->calls++] = ArmCall{p.used, mark.site};
        if (!p.emit(0x94000000u) || !p.emit(0x2a0003e0u | (8+mark.base))) return false;
        for (uint32_t i = 0; i < mark.base; ++i)
            if (!load(live+i, 8+i)) return false;
        p.depth = mark.base+1;
        p.values[mark.base] = {8+mark.base, (mark.signature & 256) != 0};
        return true;
    }

    // All branch spans fit within a 512-instruction result.
    uint32_t branch(uint32_t from, uint32_t to) const {
        return 0x14000000u | ((to-from) & 0x03ffffffu);
    }
    void patch_test(uint32_t from) {
        p.out->words[from] |= ((p.used-from) & 0x7ffffu) << 5;
    }
    bool boundary() const {
        if (!p.top) return true;
        uint8_t op = p.ops[p.top-1];
        return op == TK_LPAREN || op == TK_IDENT;
    }
    uint32_t rank_op(uint8_t op) const {
        if (op == TK_LOR) return 1;
        if (op == TK_LAND) return 2;
        uint32_t rank = p.precedence(op);
        return rank ? rank+2 : 0;
    }
    bool reduce() {
        uint8_t op = p.ops[p.top-1];
        if (op != TK_LAND && op != TK_LOR) return p.reduce();
        auto mark = marks[--p.top];
        if (p.depth != mark.base+1) return false;
        // Both paths have the chosen operand in the same register.
        patch_test(mark.site);
        uint32_t r = 8+mark.base;
        p.values[mark.base].uns = false;
        return p.emit(0x7100001fu | (r << 5)) && p.emit(0x1a9f07e0u | r); // cmp, cset ne
    }

    // Repeated inlining at every statement site made Metal pipeline
    // compilation take seconds even for the smallest native program.
    __attribute__((noinline)) bool expression() {
        uint32_t base = p.depth, floor = p.top;
        bool operand = true;
        while (p.pos < p.end && p.peek() != TK_SEMI) {
            uint8_t op = p.peek();
            if (op == TK_RPAREN || op == TK_COMMA) {
                if (operand) return false;
                while (p.top > floor && !boundary()) if (!reduce()) return false;
                if (p.top == floor) break;
                bool callee = p.ops[p.top-1] == TK_IDENT;
                if (op == TK_COMMA) {
                    if (!callee) return false;
                    operand = true;
                } else {
                    --p.top;
                    if (callee && !call(marks[p.top])) return false;
                }
                ++p.pos;
                continue;
            }
            uint32_t id = p.pos++;
            if (operand && (op == TK_IDENT || op == TK_INT || op == PENDING_LITERAL)) {
                if (p.depth == 8) return false;
                if (op != TK_IDENT) {
                    if (!p.literal(id)) return false;
                } else if (p.take(TK_LPAREN)) {
                    if (target >= job->targets || lookup(id) != live) return false;
                    Mark mark{id, p.depth, job->signatures[target++]};
                    if (!p.take(TK_RPAREN)) {
                        if (p.top == 24) return false;
                        marks[p.top] = mark;
                        p.ops[p.top++] = TK_IDENT;
                        continue;
                    }
                    if (!call(mark)) return false;
                } else if (!value(lookup(id))) return false;
                operand = false;
                continue;
            }
            if (operand) {
                if (op == TK_MINUS) op = p.neg;
                else if (op == TK_PLUS) op = p.plus;
                else if (op != TK_LPAREN && op != TK_TILDE && op != TK_BANG) return false;
            } else {
                uint32_t rank = rank_op(op);
                if (!rank || rank == 11) return false;
                while (p.top > floor && !boundary() && rank_op(p.ops[p.top-1]) >= rank)
                    if (!reduce()) return false;
                operand = true;
            }
            if (p.top == 24) return false;
            if (op == TK_LAND || op == TK_LOR) {
                if (p.depth <= base) return false;
                marks[p.top] = Mark{p.used, --p.depth, 0};
                if (!p.emit((op == TK_LAND ? 0x34000000u : 0x35000000u) | (8+p.depth)))
                    return false;
            }
            p.ops[p.top++] = op;
        }
        if (operand) return false;
        while (p.top > floor) if (boundary() || !reduce()) return false;
        return p.depth == base+1;
    }

    bool declaration(uint32_t scope) {
        bool uns = p.peek() == TK_UNSIGNED;
        if (!p.int_type()) return false;
        do {
            if (live == slots || p.peek() != TK_IDENT || p.len[p.pos] > 128) return false;
            auto old = lookup(p.pos);
            if (old != live && old >= scope) return false;
            uint32_t slot = live++;
            locals[slot] = Local{p.pos++, uns};
            if (live > high) high = live;
            if (p.take(TK_ASSIGN)) {
                if (!expression() || !store(slot, 8)) return false;
                p.depth = 0;
            }
        } while (p.take(TK_COMMA));
        return true;
    }

    uint8_t compound(uint8_t op) const {
        switch (op) {
            case TK_MUL_ASSIGN: return TK_STAR;
            case TK_DIV_ASSIGN: return TK_SLASH;
            case TK_MOD_ASSIGN: return TK_PERCENT;
            case TK_ADD_ASSIGN: return TK_PLUS;
            case TK_SUB_ASSIGN: return TK_MINUS;
            case TK_SHL_ASSIGN: return TK_SHL;
            case TK_SHR_ASSIGN: return TK_SHR;
            case TK_AND_ASSIGN: return TK_AMP;
            case TK_XOR_ASSIGN: return TK_CARET;
            case TK_OR_ASSIGN: return TK_PIPE;
            default: return TK_EOF;
        }
    }
    bool update() {
        uint8_t op = p.peek();
        bool prefix = op == TK_INC || op == TK_DEC;
        if (prefix) ++p.pos;
        if (p.peek() != TK_IDENT) return false;
        uint32_t slot = lookup(p.pos);
        if (slot == live) {
            if (prefix || p.pos+1 >= p.end || p.kind[p.pos+1] != TK_LPAREN || !expression()) return false;
            p.depth = 0;
            return true;
        }
        ++p.pos;
        if (!prefix) {
            if (p.pos == p.end) return false;
            op = p.kind[p.pos++];
        }
        if (op == TK_INC || op == TK_DEC) {
            if (!load(slot, 8) || !p.emit(op == TK_INC ? 0x11000508u : 0x51000508u)) return false;
        } else if (op == TK_ASSIGN) {
            if (!expression()) return false;
        } else {
            uint8_t binary = compound(op);
            if (!binary || !value(slot) || !expression()) return false;
            p.ops[p.top++] = binary;
            if (!p.reduce()) return false;
        }
        p.depth = 0;
        return store(slot, 8);
    }

    bool type_start() const {
        return p.peek() == TK_INT_KW || p.peek() == TK_SIGNED || p.peek() == TK_UNSIGNED;
    }
    bool push(uint32_t k) {
        if (level == 24) return false;
        stack[level++] = Control{k, live, p.used, no_site, 0, 0, falls};
        return true;
    }
    // A trailing cset w8,cc follows a comparison. Branch on its flags
    // directly. The encoded CSINC condition is the inverse of cc.
    uint32_t condition(bool nonzero) {
        auto word = p.out->words[p.used-1];
        if ((word & 0xffff0fffu) == 0x1a9f07e8u) {
            --p.used;
            return 0x54000000u | (((word >> 12) & 15u) ^ uint32_t(nonzero));
        }
        return nonzero ? 0x35000008u : 0x34000008u;
    }
    bool test(uint32_t end_token) {
        if (!expression() || !p.take(end_token)) return false;
        p.depth = 0;
        uint32_t word = condition(false);
        stack[level-1].exit = p.used;
        return p.emit(word);
    }
    bool loop_for() {
        if (!push(TK_FOR) || !p.take(TK_LPAREN)) return false;
        if (p.peek() != TK_SEMI && !(type_start() ? declaration(live) : update())) return false;
        if (!p.take(TK_SEMI)) return false;
        uint32_t cond = p.used;
        if (!p.take(TK_SEMI) && !test(TK_SEMI)) return false;
        // Lay out the update before the body, keeping the token cursor
        // monotonic. The first iteration jumps past the update.
        uint32_t skip = p.used;
        if (!p.emit(0)) return false;
        stack[level-1].start = p.used;
        if (!p.take(TK_RPAREN) && (!update() || !p.take(TK_RPAREN))) return false;
        if (!p.emit(branch(p.used, cond))) return false;
        p.out->words[skip] = branch(skip, p.used);
        return true;
    }
    bool transfer(bool stop) {
        if (!p.take(TK_SEMI)) return false;
        for (uint32_t i = level; i; --i) {
            auto c = stack[i-1];
            if (c.kind != TK_FOR && c.kind != TK_WHILE && c.kind != TK_DO) continue;
            // Store an index+1 linked list in the as-yet unpatched words.
            if (!p.emit(stop ? c.breaks : c.continues)) return false;
            if (stop) stack[i-1].breaks = p.used;
            else stack[i-1].continues = p.used;
            falls = false;
            return true;
        }
        return false;
    }
    void patch_chain(uint32_t head, uint32_t to) {
        while (head) {
            uint32_t at = head-1;
            head = p.out->words[at];
            p.out->words[at] = branch(at, to);
        }
    }

    // Complete one statement, unwinding any unbraced parents. An else
    // binds to the innermost pending if. Only a block can accept a list.
    bool complete() {
        while (level && stack[level-1].kind != TK_LBRACE) {
            auto c = stack[--level];
            live = c.scope;
            if (c.kind == TK_IF) {
                if (p.take(TK_ELSE)) {
                    uint32_t jump = falls ? p.used : no_site;
                    if (falls && !p.emit(0)) return false;
                    patch_test(c.exit);
                    if (!push(TK_ELSE)) return false;
                    stack[level-1].exit = jump;
                    falls = c.entry;
                    return true;
                }
                patch_test(c.exit);
                falls = c.entry;
            } else if (c.kind == TK_ELSE) {
                if (c.exit != no_site) p.out->words[c.exit] = branch(c.exit, p.used);
                falls = falls || c.entry;
            } else {
                if (c.kind == TK_DO) {
                    patch_chain(c.continues, p.used);
                    if (!p.take(TK_WHILE) || !p.take(TK_LPAREN) || !expression() ||
                        !p.take(TK_RPAREN) || !p.take(TK_SEMI)) return false;
                    p.depth = 0;
                    uint32_t word = condition(true);
                    if (!p.emit(word | (((c.start-p.used) & 0x7ffffu) << 5))) return false;
                } else {
                    patch_chain(c.continues, c.start);
                    if (!p.emit(branch(p.used, c.start))) return false;
                    if (c.exit != no_site) patch_test(c.exit);
                }
                patch_chain(c.breaks, p.used);
                falls = c.entry;
            }
        }
        return true;
    }

    bool parse() {
        if (!p.signature(job->range, 1024)) return false;
        level = high = target = 0;
        live = p.nargs;
        falls = true;
        if (!p.emit(0xa9bf7bfdu) || !p.emit(0x910003fdu) || !p.emit(0xd10003ffu)) return false;
        for (uint32_t i = 0; i < live; ++i) {
            locals[i] = Local{p.args[i], p.arg_unsigned[i]};
            if (!store(i, i)) return false;
        }
        if (!push(TK_LBRACE)) return false;
        stack[0].scope = 0; // parameters share the outermost scope
        while (level && p.pos < p.end) {
            uint8_t k = p.peek();
            if (p.take(TK_LBRACE) || p.take(TK_DO)) {
                if (!push(k)) return false;
                continue;
            }
            if (p.take(TK_IF) || p.take(TK_WHILE)) {
                if (!push(k) || !p.take(TK_LPAREN) || !test(TK_RPAREN)) return false;
                continue;
            }
            if (p.take(TK_FOR)) {
                if (!loop_for()) return false;
                continue;
            }
            if (p.take(TK_RBRACE)) {
                if (stack[level-1].kind != TK_LBRACE) return false;
                live = stack[--level].scope;
            } else if (p.take(TK_RETURN)) {
                if (!expression() || !p.take(TK_SEMI) ||
                    !p.result_to_w0() || !p.emit(0x910003bfu) ||
                    !p.emit(0xa8c17bfdu) || !p.emit(0xd65f03c0u)) return false;
                p.depth = 0;
                falls = false;
            } else if (p.take(TK_BREAK) || p.take(TK_CONTINUE)) {
                if (!transfer(k == TK_BREAK)) return false;
            } else if (type_start()) {
                if (stack[level-1].kind != TK_LBRACE || !declaration(stack[level-1].scope) ||
                    !p.take(TK_SEMI)) return false;
            } else if (!p.take(TK_SEMI) && (!update() || !p.take(TK_SEMI))) return false;
            if (!complete()) return false;
        }
        // Keep SP 16-byte aligned at every call. Reject an implicit return.
        p.out->words[2] |= ((high*4+15) & ~15u) << 10;
        return !level && !falls && p.pos == p.end && target == job->targets;
    }
    void compile() {
        p.out->count = p.out->calls = 0;
        if (parse()) p.out->count = p.used;
        else p.out->name = p.pos < p.end ? p.pos : p.end-1;
    }
};

#ifdef GPUCC_METAL_SHADER
kernel void arm_flow(device const char* src [[buffer(0)]],
                     device const uchar* kind [[buffer(1)]],
                     device const uint* off [[buffer(2)]],
                     device const uint* len [[buffer(3)]],
                     device const ArmFlowJob* jobs [[buffer(4)]],
                     device ArmFlowCode* output [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
    ArmFlowParser parser{src, kind, off, len, jobs+i, output+i};
    parser.compile();
}
#endif
