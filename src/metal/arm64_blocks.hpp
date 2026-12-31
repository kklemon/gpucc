// Included in ArmFlowParser on Metal. All lanes replay the short
// prefix through the first label to reconstruct the live C locals.
// Sibling braced arms cannot make their declarations visible to one
// another. The serial parser handles anything that escapes this scope.
__attribute__((noinline)) bool begin_block() {
    if (!level || (stack[level-1].kind != TK_LBRACE && stack[level-1].kind != TK_IF) || !falls || has_vla ||
        p.depth || p.top || staged || p.peek() != TK_LBRACE) return false;
    block_job->locals = live;
    p.pos = block_job->first;
    p.end = block_job->end;
    target = block_job->target;
    binding = block_job->binding;
    p.used = 1;
    p.words[0] = 0;
    level = nlabels = ncases = entries = join = p.out->calls = 0;
    ranges = ARM_CASES;
    indirect_jump = has_label_values = false;
    recording = true;
    return true;
}

__attribute__((noinline)) bool end_block() {
    if (!recording || level || p.pos != block_job->end || nlabels || has_vla ||
        has_label_values || staged || p.top || p.depth || high > frame_limit) return false;
    block_job->events = block_job->capacity-p.capacity;
    block_job->target = target;
    block_job->binding = binding;
    block_job->frame = high;
    block_job->alignment = frame_align;
    block_job->flags = uint(falls) | (uint(indirect_jump) << 1) | (uint(join == p.used) << 2);
    return true;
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
           (stack[level-1].kind == TK_LBRACE || stack[level-1].kind == TK_IF) &&
           !p.depth && !p.top && !staged && p.used+b.output.count-1 <= p.capacity &&
           p.out->calls+b.output.calls <= job->targets+job->bindings+job->extra_sites;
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
