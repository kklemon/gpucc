// Included in ArmFlowParser on Metal. Replay the prefix to reconstruct
// locals before jumping to a sibling interval. The owner parses every
// interval that cannot prove its scope and control-flow postconditions.
__attribute__((noinline)) bool begin_block() {
    if (!level || !falls || has_vla || p.depth || p.top || staged) return false;
    uint k = stack[level-1].kind;
    if (block_job->mode) {
        if (k != TK_LBRACE) return false;
    } else if ((k != TK_LBRACE && k != TK_IF) || p.peek() != TK_LBRACE) return false;
    block_job->locals = live;
    p.pos = block_job->first;
    p.end = block_job->end;
    target = block_job->target;
    binding = block_job->binding;
    p.used = 1;
    p.words[0] = 0;
    level = nlabels = ncases = entries = join = p.out->calls = 0;
    ranges = case_limit;
    indirect_jump = has_label_values = false;
    recording = true;
    // A list of complete statements has an enclosing scope on both
    // sides of the cut. Opening a private scope lets the usual parser
    // resolve nested if/else, loops and switches within the list.
    return !block_job->mode || push(TK_LBRACE);
}

__attribute__((noinline)) bool end_block() {
    if (block_job->mode) {
        if (level != 1 || stack[0].kind != TK_LBRACE || live != block_job->locals) return false;
    } else if (level) return false;
    if (!recording || p.pos != block_job->end || nlabels || has_vla ||
        has_label_values || staged || p.top || p.depth || high > frame_limit) return false;
    block_job->events = block_job->capacity-p.capacity;
    block_job->entries = entries;
    block_job->target = target;
    block_job->binding = binding;
    block_job->frame = high;
    block_job->alignment = frame_align;
    block_job->flags = uint(falls) | (uint(indirect_jump) << 1) | (uint(join == p.used) << 2);
    return true;
}

// Replay up to the first operand, including pending lvalues, arguments
// and control flow. For trees, target and binding are unused. Store the
// two stack heights there so the tree can reproduce spills and limits.
__attribute__((noinline)) void tree_locals() {
    device ArmBlock& b = *tree_job;
    b.locals = live;
    b.offset = p.used;
    b.target = p.depth;
    b.binding = p.top;
    for (uint i = 0; i < live; ++i) {
        auto l = locals[i];
        uint t = l.type;
        if (l.count || t >= ARM_PTR || l.offset >= 4096) t = ARM_INVALID;
        p.words[1+2*i] = l.name;
        p.words[2+2*i] = (l.offset << 16) | t;
    }
    b.flags = 1;
}

// Accept one value at the existing stack height. The enclosing parser
// retains the operator stack, labels, conversions, and argument staging.
bool finish_tree() {
    device ArmBlock& b = *tree_job;
    if (!b.flags || !b.output.count || p.used != b.offset || p.depth != b.target ||
        p.top != b.binding || b.locals != live || b.output.count-1 > p.capacity-p.used) return false;
    p.used += b.output.count-1;
    p.values[p.depth] = {8+p.depth,b.output.name,0};
    ++p.depth;
    p.pos = b.end;
    b.consumed = 1;
    return true;
}

// Carry the ordinary parser's x8 accumulator across an operator of
// equal precedence. No reassociation is allowed, even for integer sums.
// The declared result is only a prediction. A conversion, lvalue or
// pending temporary at the cut invalidates this speculative parse.
__attribute__((noinline)) bool expression_block() {
    uint type = p.proto.result;
    if (type == ARM_VOID || type >= ARM_PTR || type == ARM_HALF) return false;
    bool resume = p.pos != block_job->anchor;
    if (resume) {
        p.values[0] = {8,type,0};
        p.depth = 1;
    } else if (!p.take(TK_RETURN)) return false;
    bool last = p.kind[p.end-1] == TK_SEMI;
    if (!expression(false,no_site,0,!last,resume)) return false;
    if (last) {
        if (!return_value() || !p.take(TK_SEMI) || !epilogue()) return false;
        falls = false;
    } else {
        auto v = p.values[0];
        if (v.reg != 8 || v.type != type || v.bits || !falls) return false;
    }
    p.depth = 0;
    return true;
}

// Either commit the entire expression or restart at the return keyword.
// This also catches incomplete scheduling when scratch storage runs out.
__attribute__((noinline)) bool expression_ready() const {
    if (!can_merge() || p.pos != next_block->anchor) return false;
    uint at = p.pos, words = p.capacity-p.used, calls = site_capacity-p.out->calls;
    for (uint i = 0; i < remaining; ++i) {
        device const ArmBlock& b = next_block[i];
        if (at != b.first || !b.output.count || b.locals != live || b.events ||
            b.output.count-1 > words || b.output.calls > calls) return false;
        words -= b.output.count-1;
        calls -= b.output.calls;
        at = b.end;
    }
    return p.kind[at-1] == TK_SEMI;
}

// The owner must see C labels, jumps and transfers to enclosing loops
// in source order. Log them backwards in the unused end of the lane's
// instruction allocation. Without VLAs each outgoing jump is one word.
bool block_edge(uint32_t token, uint32_t kind) {
    if (p.used+2 > p.capacity || has_vla) return false;
    p.words[--p.capacity] = (p.used << 8) | kind;
    p.words[--p.capacity] = token;
    return kind == TK_IDENT || p.emit(0);
}

bool can_merge() const {
    device const ArmBlock& b = *next_block;
    return b.output.count && b.locals == live && falls && !has_vla &&
           (stack[level-1].kind == TK_LBRACE || (!b.mode && stack[level-1].kind == TK_IF)) &&
           !p.depth && !p.top && !staged && p.used+b.output.count-1 <= p.capacity &&
           p.out->calls+b.output.calls <= site_capacity;
}

__attribute__((noinline)) bool merge_block() {
    device ArmBlock& b = *next_block;
    // Internal branches are PC-relative. Only relocation offsets and
    // the high-water marks of the fixed frame need adjustment here.
    uint32_t base = p.used-1;
    for (uint32_t i = 1; i < b.output.count; ++i)
        p.words[base+i] = p.words[b.word+i];
    for (uint32_t i = 0; i < b.output.calls; ++i) {
        auto site = sites[b.site+i];
        site.word += base;
        sites[p.out->calls++] = site;
    }
    // Nested case labels also count as entry points in the serial
    // parser's unreachable-call elimination. Restore the full count
    // after replaying the subset of labels visible to the owner.
    uint32_t final_entries = entries+b.entries;
    uint32_t tail = b.word+b.capacity;
    for (uint32_t i = 0; i < b.events; i += 2) {
        uint32_t event = p.words[--tail];
        uint32_t token = p.words[--tail];
        uint32_t op = event & 255;
        p.used = base+(event >> 8);
        if (op == TK_BREAK || op == TK_CONTINUE) {
            if (!transfer_edge(op == TK_BREAK)) return false;
        } else if (!label_edge(token,op == TK_GOTO)) return false;
    }
    entries = final_entries;
    p.used = base+b.output.count;
    p.pos = b.end;
    target = b.target;
    binding = b.binding;
    if (high < b.frame) high = b.frame;
    if (frame_align < b.alignment) frame_align = b.alignment;
    falls = b.flags & 1;
    indirect_jump |= bool(b.flags & 2);
    if (b.flags & 4) join = p.used;
    b.consumed = 1;
    return true;
}
