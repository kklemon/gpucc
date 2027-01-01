// GNU statement expressions share the existing operator and register
// stacks. Each block remembers the live locals on entry and the depth
// of the surrounding expression. No nested parser or recursion on Metal.
enum : uint32_t { stmt_start = no_site-1, stmt_auto = 0x80000000u };

bool statement_local(uint32_t type, uint32_t specified = no_site) {
    if (!p.top || p.ops[p.top-1] != stmt_op || type == ARM_INVALID) return false;
    ARM_THREAD auto& m = marks[p.top-1];
    type = arm_pointer(p,type);
    if (type == ARM_INVALID || p.peek() != TK_IDENT || p.len[p.pos] > 128) return false;
    uint32_t id = p.pos++, old = lookup(id);
    if (old != live && old >= (level > m.site ? stack[level-1].scope : m.signature)) return false;
    uint32_t alignment = specified == no_site ? 0u : p.specified_align(specified,type);
    if (!bind(id,type,0,alignment > align_of(type) ? alignment : 0)) return false;
    if (alignment) locals[live-1].alignment = alignment;
    if (p.peek() == TK_SEMI) {
        m.first = stmt_start;
        return true;
    }
    m.first = live-1;
    return p.take(TK_ASSIGN);
}

// The header expressions are parsed by the surrounding operator stack.
// Control::known is otherwise unused inside statement expressions.
enum : uint32_t { for_initial, for_condition, for_update, for_body };
bool statement_test() {
    if (p.top == ARM_OPERATORS) return false;
    marks[p.top] = Mark{0,p.depth,0,0};
    p.ops[p.top++] = stmt_test;
    return true;
}
bool finish_update(ARM_THREAD Control& c) {
    if (!p.take(TK_RPAREN) || !p.emit(branch(p.used,c.first_case))) return false;
    p.words[c.fixups] = branch(c.fixups,p.used);
    c.known = for_body;
    return true;
}
bool start_update(ARM_THREAD Control& c) {
    // Skip the update on entry. Continue branches to it on later trips.
    c.known = for_update;
    c.fixups = p.used;
    if (!p.emit(0)) return false;
    c.start = p.used;
    return p.peek() == TK_RPAREN ? finish_update(c) : statement_test();
}
__attribute__((noinline)) bool finish_statement_test() {
    if (!level) return false;
    ARM_THREAD auto& c = stack[level-1];
    uint32_t i = marks[p.top-1].base;
    if (p.depth != i+1 || (p.values[i].type != ARM_VOID && !read(i))) return false;
    --p.depth;
    if (p.take(TK_COMMA)) return true;
    --p.top;
    if (c.kind == TK_FOR && c.known == for_update) return finish_update(c);
    if (p.values[i].type == ARM_VOID) return false;
    if (c.kind == TK_SWITCH) {
        if (!p.take(TK_RPAREN) || p.peek() != TK_LBRACE) return false;
        uint32_t t = arm_promote(p.values[i].type);
        if (arm_fp(t) || t >= ARM_PTR) return false;
        c.start = p.used;
        c.continues = t;
        c.first_case = ncases;
        c.first_range = ranges;
        return p.emit(0);
    }
    if (!truth(i)) return false;
    uint32_t word = (arm_wide(p.values[i].type) ? 0xb4000000u : 0x34000000u) | (8+i);
    if (c.kind == TK_DO) {
        // The final semicolon completes the statement, including any
        // pending outer if/else, on the next iteration of the parser.
        if (!p.take(TK_RPAREN) || p.peek() != TK_SEMI ||
            !p.emit(word | 0x01000000u | (((c.start-p.used) & 0x7ffffu) << 5))) return false;
        patch_chain(c.breaks,p.used);
        join = p.used;
        --level;
        return true;
    }
    c.exit = p.used;
    if (!p.emit(word)) return false;
    return c.kind == TK_FOR ? p.take(TK_SEMI) && start_update(c) : p.take(TK_RPAREN);
}

// At the start of a block item, recognize a declaration or leave the
// tokens for the normal expression parser. A typeof operand is parsed
// unevaluated, then resumed here as the type of the local.
__attribute__((noinline)) bool statement_item(ARM_THREAD bool& operand) {
    ARM_THREAD auto& m = marks[p.top-1];
    if (p.peek() == TK_RBRACE) {
        if (level > m.site) {
            if (stack[level-1].kind != TK_LBRACE) return false;
            live = stack[--level].scope;
            ++p.pos;
        }
        return statement_end(operand);
    }
    if (p.take(TK_SEMI)) return statement_end(operand);
    if (p.take(TK_LBRACE)) return push(TK_LBRACE);
    uint8_t k = p.peek();
    // A direct jump between items of this expression preserves the
    // surrounding values, suspended spills and staged arguments. Labels
    // retain function scope, but a jump across this boundary is unsafe.
    bool jump = p.take(TK_GOTO);
    if (jump || (k == TK_IDENT && p.pos+1 < p.end && p.kind[p.pos+1] == TK_COLON)) {
        bool saved = falls;
        if (p.depth != m.base || !label(jump,statement_regions[p.top-1])) return false;
        falls = saved;
        return !jump || statement_end(operand);
    }
    if (p.take(TK_DO)) return push(k);
    if (p.take(TK_IF) || p.take(TK_WHILE) || p.take(TK_SWITCH))
        return push(k) && p.take(TK_LPAREN) && statement_test();
    if (p.take(TK_CASE) || p.take(TK_DEFAULT)) {
        bool saved = falls;
        if (!case_label(k == TK_DEFAULT,m.base,m.site)) return false;
        falls = saved;
        return true;
    }
    if (p.take(TK_BREAK) || p.take(TK_CONTINUE)) {
        // Never jump out of a surrounding expression with pending spills.
        uint32_t parent = level;
        while (parent > m.site) {
            auto kind = stack[parent-1].kind;
            if (kind == TK_WHILE || kind == TK_FOR || kind == TK_DO ||
                (k == TK_BREAK && kind == TK_SWITCH)) break;
            --parent;
        }
        if (parent == m.site) return false;
        bool saved = falls;
        if (!transfer(k == TK_BREAK)) return false;
        falls = saved;
        return statement_end(operand);
    }
    if (p.take(TK_FOR)) {
        if (!push(k) || !p.take(TK_LPAREN)) return false;
        stack[level-1].known = for_initial;
        if (p.take(TK_SEMI)) return statement_end(operand);
    } else if (level > m.site && stack[level-1].kind != TK_LBRACE && type_start()) return false;
    m.first = no_site;
    if (p.take(TK_AUTO_TYPE)) {
        if (p.peek() != TK_IDENT || p.len[p.pos] > 128) return false;
        auto old = lookup(p.pos);
        if (old != live && old >= (level > m.site ? stack[level-1].scope : m.signature)) return false;
        m.first = stmt_auto | p.pos++;
        return p.take(TK_ASSIGN);
    }
    if (p.take(TK_TYPEOF)) {
        if (!p.take(TK_LPAREN)) return false;
        if (p.type_at(p.pos) && (p.peek() != TK_IDENT || lookup(p.pos) == live)) {
            auto type = arm_pointer(p,arm_specifier(p));
            return p.take(TK_RPAREN) && statement_local(type);
        }
        if (p.top == ARM_OPERATORS) return false;
        marks[p.top] = Mark{p.used,p.depth,p.out->calls,live};
        p.ops[p.top++] = stmt_type;
        return true;
    }
    if (!type_start()) return true;
    if (!p.take(TK_REGISTER)) p.take(TK_AUTO);
    uint32_t spec = p.pos;
    auto t = arm_specifier(p);
    return statement_local(t,spec);
}

bool finish_statement_type() {
    auto saved = marks[--p.top];
    if (p.depth != saved.base+1 || !p.take(TK_RPAREN)) return false;
    auto v = p.values[--p.depth];
    if ((v.type & ARM_ARRAY) || v.bits) return false;
    p.used = join = saved.site;
    p.out->calls = saved.signature;
    live = saved.first;
    return statement_local(v.type & ARM_TYPE_MASK);
}

__attribute__((noinline)) bool statement_end(ARM_THREAD bool& operand) {
    ARM_THREAD auto& m = marks[p.top-1];
    uint32_t i = m.base;
    bool result = !operand && m.first == no_site;
    if (operand) {
        if (m.first != stmt_start || p.depth != i) return false;
    } else {
        if (p.depth != i+1 || !p.take(TK_SEMI)) return false;
        if (p.values[i].type != ARM_VOID && !read(i)) return false;
        if (!result) {
            uint32_t slot = m.first;
            if (slot & stmt_auto) {
                if (!bind(slot & ~stmt_auto,p.values[i].type,0)) return false;
                slot = live-1;
            }
            if (slot >= live) return false;
            auto v = locals[slot];
            if (!coerce(i,value_type(v.type))) return false;
            if (arm_record(v.type)) {
                if (!frame_address(17,v.offset) || !copy_value(v.type,17,8+i)) return false;
            } else if (!memory(true,v.type,8+i,19,v.offset)) return false;
        }
    }
    if (level > m.site) {
        result = false;
        ARM_THREAD auto& c = stack[level-1];
        if (c.kind == TK_FOR && c.known == for_initial) {
            p.depth = i;
            operand = true;
            m.first = stmt_start;
            c.known = for_condition;
            c.first_case = p.used;
            return p.take(TK_SEMI) ? start_update(c) : statement_test();
        }
    }
    while (level > m.site && stack[level-1].kind != TK_LBRACE) {
        auto c = stack[--level];
        live = c.scope;
        if (c.kind == TK_IF) {
            if (p.take(TK_ELSE)) {
                uint32_t skip = p.used;
                if (!p.emit(0) || !push(TK_ELSE)) return false;
                stack[level-1].exit = skip;
                patch_test(c.exit);
                break;
            }
            patch_test(c.exit);
        } else if (c.kind == TK_ELSE) {
            p.words[c.exit] = branch(c.exit,p.used);
        } else if (c.kind == TK_WHILE || c.kind == TK_FOR) {
            patch_chain(c.continues,c.start);
            if (!p.emit(branch(p.used,c.start))) return false;
            if (c.exit != no_site) patch_test(c.exit);
            patch_chain(c.breaks,p.used);
        } else if (c.kind == TK_SWITCH) {
            p.words[c.start] = branch(c.start,c.exit == no_site ? p.used : c.exit);
            patch_chain(c.breaks,p.used);
            ncases = c.first_case;
            ranges = c.first_range;
        } else if (c.kind == TK_DO) {
            if (!p.take(TK_WHILE) || !p.take(TK_LPAREN)) return false;
            ++level;
            patch_chain(c.continues,p.used);
            p.depth = i;
            operand = true;
            m.first = stmt_start;
            return statement_test();
        } else return false;
        join = p.used;
    }
    if (level != m.site || !p.take(TK_RBRACE)) {
        p.depth = i;
        operand = true;
        m.first = stmt_start;
        return true;
    }
    if (!p.take(TK_RPAREN) || i == 8) return false;
    if (!result) p.values[i] = {8+i, ARM_VOID};
    if (arm_record(p.values[i].type)) {
        // The outer expression may still need the aggregate by address.
        for (uint32_t j = m.signature; j < live; ++j) locals[j].name = no_site;
    } else live = m.signature;
    p.depth = i+1;
    operand = false;
    --p.top;
    return true;
}
