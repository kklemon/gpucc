// One 256-lane group per arithmetic interval. An operator's children span
// the leaves between its two nearest lower-priority neighbours. Equal
// priority closes on the right only (C left associativity). Range queries
// combine type information, never the values or instructions themselves.
struct TreeNode {
    uint lo, hi, local, args;
    ushort priority, op, type, source, first, last, depth, level;
};
enum : uint { tree_capacity = 12 };
struct TreeCode { uint count, words[tree_capacity]; };
static_assert(sizeof(TreeNode)+2*sizeof(TreeCode) == ARM_TREE_WORDS*sizeof(uint));

// A threadgroup scan of the eight SIMD subtotals. Unsigned wrap also
// lets the caller scan signed parenthesis deltas.
inline uint2 tree_scan(uint v, uint lane, threadgroup uint* partial) {
    uint start = simd_prefix_exclusive_sum(v), total = simd_sum(v);
    if (!(lane & 31)) partial[lane >> 5] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = 0;
    for (uint i = 0; i < 8; ++i) {
        if (i < (lane >> 5)) start += partial[i];
        total += partial[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return uint2(start,total);
}

inline uint tree_common(uint a, uint b) {
    return a == ARM_INVALID ? b : b == ARM_INVALID ? a : arm_common(a,b);
}

// The host admitted only keywords or a single identifier inside a
// possible cast. Keep an ordinary parenthesized variable as an operand.
inline bool tree_value(device const uchar* kind, uint k, uint end) {
    return arm_tree_leaf(kind[k]) && !(kind[k] == TK_IDENT && kind[k-1] == TK_LPAREN &&
        k+2 < end && kind[k+1] == TK_RPAREN && arm_tree_leaf(kind[k+2]));
}

// Resolve parameters and locals from innermost to outermost. Literals
// follow the ordinary parser's numeric and preconverted FP paths.
inline bool tree_operand(thread ArmEmitter<ArmFlowCode>& p, device TreeNode& node,
                         device const uint* locals, uint live, uint id) {
    node.local = 0;
    if (p.kind[id] == TK_IDENT) {
        for (uint j = live; j; --j) {
            uint name = locals[2*j-2];
            if (name == ~0u || !p.same(id,name)) continue;
            uint v = locals[2*j-1];
            node.type = v & 65535;
            node.local = (v >> 16)+1;
            return node.type < ARM_HALF && node.type != ARM_VOID;
        }
        return false;
    }
    auto v = arm_number(p.src+p.off[id],p.len[id],p.plain_char);
    if (v.type == ARM_INVALID || p.kind[id] == TK_FLOAT) {
        if (p.kind[id] != TK_FLOAT && p.kind[id] != PENDING_LITERAL) return false;
        uint lo = 0, hi = p.binding_count;
        while (lo < hi) {
            uint mid = (lo+hi)/2;
            if (p.bindings[mid].token < id) lo = mid+1;
            else hi = mid;
        }
        if (lo >= p.binding_count || p.bindings[lo].token != id) return false;
        auto ref = p.bindings[lo];
        if (ref.type != ARM_FLOAT && ref.type != ARM_DOUBLE) return false;
        v = {(ulong(ref.upper) << 32) | ref.index,ref.type};
    }
    node.type = v.type;
    node.lo = uint(v.value);
    node.hi = uint(v.value >> 32);
    return true;
}

// The ordinary emitter delays the load of a left lvalue until its
// consumer. A right lvalue or a spill folds the address into the load.
inline bool tree_leaf(thread ArmEmitter<ArmFlowCode>& p, device const TreeNode& a,
                      uint depth, bool left) {
    uint r = 8+min(depth,4u);
    bool spill = left && depth >= 4;
    bool cast = a.source != ARM_INVALID;
    uint type = cast ? a.source : a.type;
    if (!a.local) {
        if (!p.immediate_reg((ulong(a.hi) << 32) | a.lo,type,r)) return false;
    } else if (left && !spill && !cast) {
        if (!p.emit(0x91000260u | ((a.local-1) << 10) | r)) return false;
    } else if (!p.emit(arm_memory_word(false,type,r,19,a.local-1))) return false;
    if (cast) {
        p.values[0] = {r,type,0};
        if (!p.convert(0,a.type)) return false;
    }
    return !spill || p.emit(0xf81f0fe0u | r);
}

inline bool tree_reduce(thread ArmEmitter<ArmFlowCode>& p, device const TreeNode& a,
                        uint base, bool left_local, bool spill) {
    uint d = min(base+a.depth,4u), r = 8+d;
    uint lhs = a.args & 65535, rhs = a.args >> 16;
    if (base+a.depth >= 4) {
        if (!p.emit(0xaa0003e0u | (r << 16) | (r+1)) || !p.emit(0xf84107e0u | r)) return false;
    } else if (left_local && !p.emit(arm_memory_word(false,lhs,r,r,0))) return false;
    p.depth = d+2;
    p.top = 1;
    p.ops[0] = uchar(a.op);
    p.values[d] = {r,lhs,0};
    p.values[d+1] = {r+1,rhs,0};
    return p.reduce() && (!spill || p.emit(0xf81f0fe0u | r));
}

kernel void arm_tree(device const char* src [[buffer(0)]],
                     device const uchar* kind [[buffer(1)]],
                     device const uint* off [[buffer(2)]],
                     device const uint* len [[buffer(3)]],
                     device const ArmFlowJob* jobs [[buffer(4)]],
                     device ArmBlock* blocks [[buffer(5)]],
                     device const ArmBinding* refs [[buffer(6)]],
                     device uint* words [[buffer(7)]],
                     device const uint* trees [[buffer(8)]],
                     device const uint* links [[buffer(9)]],
                     device const uint* specifiers [[buffer(10)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    threadgroup uint partial[8];
    threadgroup uint2 tiles[2*(ARM_TREE_LIMIT/16)];
    device ArmBlock& b = blocks[trees[group]];
    if (!(b.flags & 1)) return;
    // The owner treats zero as a request to reparse the original expression.
    if (!lane) b.output.count = 0;
    device const ArmFlowJob& job = jobs[b.owner];
    device uint* locals = words+job.first_word+b.word+1;
    device TreeNode* nodes = reinterpret_cast<device TreeNode*>(locals+ARM_TREE_LOCALS);
    uint n = b.leaves;
    device TreeCode* code = reinterpret_cast<device TreeCode*>(nodes+n);
    ArmEmitter<ArmFlowCode> p{src,kind,off,len,&b.output};
    p.plain_char = job.plain_char;
    p.bindings = refs+job.first_ref;
    p.binding_count = job.bindings;
    uint begin = b.first, tokens = b.end-begin;
    uint base = b.target, outer = b.binding;
    uint first = begin+tokens*lane/256, end = begin+tokens*(lane+1)/256;
    uint count = 0, nesting = 0;
    for (uint k = first; k < end; ++k) {
        uchar op = kind[k];
        if (op == TK_LPAREN) ++nesting;
        else if (op == TK_RPAREN) --nesting;
        else if (tree_value(kind,k,b.end)) ++count;
    }
    uint2 leaves = tree_scan(count,lane,partial);
    uint2 levels = tree_scan(nesting,lane,partial);
    if (leaves.y != n || levels.y) return;
    uint pos = leaves.x, level = levels.x;
    bool ok = true;
    for (uint k = first; k < end; ++k) {
        uchar op = kind[k];
        if (op == TK_LPAREN) { ++level; continue; }
        if (op == TK_RPAREN) { --level; continue; }
        if (level > ARM_OPERATORS) { ok = false; break; }
        uint rank = p.precedence(op);
        if (rank) {
            if (!pos || pos >= n) { ok = false; break; }
            nodes[pos-1].priority = level*8+rank;
            nodes[pos-1].op = op;
        } else if (tree_value(kind,k,b.end)) {
            if (pos >= n || (op == TK_IDENT && specifiers[k] && kind[k-1] == TK_LPAREN) ||
                !tree_operand(p,nodes[pos],locals,b.locals,k)) {
                ok = false;
                break;
            }
            device TreeNode& node = nodes[pos++];
            node.level = level;
            node.source = ARM_INVALID;
            if (kind[k-1] == TK_RPAREN) {
                uint start = links[k-1]+1;
                uint entry = specifiers[start], t = entry & 65535;
                if (!entry || start+(entry >> 16) != k-1 || t >= ARM_HALF || t == ARM_VOID) {
                    ok = false;
                    break;
                }
                node.source = node.type;
                node.type = t;
            }
        }
    }
    if (!lane) nodes[n-1].priority = 0;
    if (tree_scan(!ok,lane,partial).y) return;
    threadgroup_barrier(mem_flags::mem_device);

    // Build a segment tree over tiles of 16 operands. Each entry stores
    // the minimum priority and the common arithmetic type of its range.
    // A comparison or shift cannot use that rule and stays on the
    // ordinary parser. The final zero priority stops all right searches.
    uint low = ~0u, t = ARM_INVALID;
    for (uint j = lane*16; j < min(n,lane*16+16); ++j) {
        low = min(low,uint(nodes[j].priority));
        t = tree_common(t,nodes[j].type);
    }
    tiles[256+lane] = uint2(low,t);
    for (uint span = 128; span; span >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < span) {
            uint j = lane+span;
            auto l = tiles[j*2], r = tiles[j*2+1];
            tiles[j] = uint2(min(l.x,r.x),tree_common(l.y,r.y));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i+1 < n; i += 256) {
        device TreeNode& a = nodes[i];
        uint key = a.priority, left = i, right = i+1;
        uint lhs = a.type, rhs = ARM_INVALID;
        // At each aligned boundary, consume the largest adjacent
        // subtree that is wholly inside the operand. Descend only at
        // the first tree node containing a delimiting operator.
        while (left) {
            if (!(left & 15)) {
                uint width = left & -left;
                uint j = (ARM_TREE_LIMIT+left)/width-1;
                while (width >= 16 && tiles[j].x < key) { width >>= 1; j = j*2+1; }
                if (width >= 16) {
                    lhs = arm_common(lhs,tiles[j].y);
                    left -= width;
                    continue;
                }
            }
            if (nodes[left-1].priority < key) break;
            lhs = arm_common(lhs,nodes[--left].type);
        }
        while (nodes[right].priority > key) {
            if (!(right & 15)) {
                uint width = right & -right;
                uint j = (ARM_TREE_LIMIT+right)/width;
                while (width >= 16 && tiles[j].x <= key) { width >>= 1; j *= 2; }
                if (width >= 16) {
                    rhs = tree_common(rhs,tiles[j].y);
                    right += width;
                    continue;
                }
            }
            rhs = tree_common(rhs,nodes[right++].type);
        }
        rhs = tree_common(rhs,nodes[right].type);
        a.first = left;
        a.last = right;
        a.args = lhs | (rhs << 16);
    }
    threadgroup_barrier(mem_flags::mem_device);
    // The left links are the suspended operators of the serial parser.
    // The depth bound also limits the work for malformed input.
    for (uint i = lane; i+1 < n; i += 256) {
        uint depth = 0;
        for (uint j = nodes[i].first; j && depth < ARM_OPERATORS; j = nodes[j-1].first) ++depth;
        if (outer + depth + (nodes[i].priority-1)/8 >= ARM_OPERATORS) ok = false;
        nodes[i].depth = depth;
    }
    if (tree_scan(!ok,lane,partial).y) return;
    threadgroup_barrier(mem_flags::mem_device);

    // Before leaf i, exactly i-depth operators have closed. An operator
    // closing after leaf j leaves precisely depth earlier ones open.
    // These postorder positions are disjoint even for an unbalanced tree.
    p.capacity = tree_capacity;
    for (uint i = lane; i < n; i += 256) {
        device const TreeNode& a = nodes[i];
        uint depth = i ? nodes[i-1].depth+1 : 0;
        if (outer+depth+a.level+uint(a.source != ARM_INVALID) > ARM_OPERATORS) ok = false;
        device TreeCode& leaf = code[2*i-depth];
        p.words = leaf.words;
        p.used = 0;
        if (!tree_leaf(p,a,base+depth,i+1 < n && a.depth == depth)) ok = false;
        leaf.count = p.used;
        if (i+1 == n) continue;
        device TreeCode& op = code[2*a.last-a.depth];
        p.words = op.words;
        p.used = 0;
        bool spill = base+a.depth >= 4 && a.last+1 < n && nodes[a.last].depth == a.depth;
        if (!tree_reduce(p,a,base,a.first == i && a.local && a.source == ARM_INVALID,spill)) ok = false;
        op.count = p.used;
        if (ok && a.last+1 == n && !a.depth) b.output.name = p.values[base].type;
    }
    if (tree_scan(!ok,lane,partial).y) return;
    threadgroup_barrier(mem_flags::mem_device);
    first = (2*n-1)*lane/256;
    end = (2*n-1)*(lane+1)/256;
    count = 0;
    for (uint k = first; k < end; ++k) count += code[k].count;
    uint2 span = tree_scan(count,lane,partial);
    if (b.offset+span.y > job.capacity) return;
    device uint* out = words+job.first_word+b.offset+span.x;
    for (uint k = first; k < end; ++k)
        for (uint j = 0; j < code[k].count; ++j) *out++ = code[k].words[j];
    if (!lane) b.output.count = span.y+1;
}
