#pragma once
// The top two bits are free because batches contain less than 1 GiB.
// A root scope is a TU number. A nested scope is an opening brace.
// span is the exclusive end of a statement or declaration candidate.
// link is a 1-based declaration hint on identifiers and the exclusive
// right boundary of an expression on operators.
struct ArmSyntax { uint32_t scope, span, link; };
enum : uint32_t {
    AS_ROOT = 0x80000000u, AS_DECL = 0x80000000u, AS_CONTROL = 0x40000000u,
    AS_POS = 0x3fffffffu, AS_CHAIN = 0x80000000u
};

inline bool arm_declaration_start(uint8_t k, uint8_t next) {
    return arm_type_start(k) || k == TK_REGISTER || k == TK_STATIC ||
           k == TK_EXTERN || k == TK_TYPEDEF || k == TK_AUTO || k == TK_ATTRIBUTE ||
           (k == TK_IDENT && (next == TK_IDENT || next == TK_STAR));
}

#ifdef GPUCC_METAL_SHADER
// Scan two deltas per 32 tokens: file number and lexical depth. Retain
// the farthest closing brace per tile to skip flat initializer regions.
kernel void arm_scope_tiles(device const uchar* kind [[buffer(0)]],
                            device const uint* match [[buffer(1)]],
                            device const uint* total [[buffer(2)]],
                            device uint2* delta [[buffer(3)]],
                            device uint* reach [[buffer(4)]],
                            device atomic_uint* heads [[buffer(5)]],
                            constant uint& cap [[buffer(12)]],
                            uint i [[thread_position_in_grid]]) {
    bool valid = *total <= cap && i < *total;
    uchar k = valid ? kind[i] : uchar(TK_SEMI);
    uint2 sum = simd_sum(uint2(k == TK_EOF,uint(k == TK_LBRACE)-uint(k == TK_RBRACE)));
    uint end = simd_max(k == TK_LBRACE ? match[i] : 0u);
    if (!(i&31)) {
        delta[i>>5] = sum;
        reach[i>>5] = end;
    }
    if (!(i&7)) atomic_store_explicit(heads+(i>>3),0u,memory_order_relaxed);
}

inline uint arm_parent(device const uchar* kind, device const uint* match,
                       device const uint* reach, uint i, uint root) {
    for (uint j = i; j;) {
        if (!(j&31) && reach[(j>>5)-1] < i) { j -= 32; continue; }
        --j;
        // A skipped tile may contain the closing half of this pair.
        if (kind[j] == TK_LBRACE && match[j] >= i) return j;
        if (kind[j] == TK_RBRACE && match[j] < j) j = match[j];
        else if (kind[j] == TK_EOF) break;
    }
    return root;
}

// Walk siblings only. A control header belongs to the following body.
// Do not cross a case label or propose a speculative cut before else.
inline uint arm_item(device const uchar* kind, device const uint* match, uint i, uint n) {
    uchar first = kind[i], prev = i ? kind[i-1] : uchar(TK_EOF);
    if (first == TK_EOF || first == TK_RBRACE || first == TK_CASE || first == TK_DEFAULT) return 0;
    if (prev != TK_LBRACE && prev != TK_RBRACE && prev != TK_SEMI && prev != TK_EOF) return 0;
    bool control = first == TK_IF || first == TK_FOR || first == TK_WHILE ||
                   first == TK_DO || first == TK_SWITCH || first == TK_ELSE;
    uint flag = control ? AS_CONTROL : arm_declaration_start(first,i+1<n ? kind[i+1] : uchar(TK_EOF)) ? AS_DECL : 0u;
    for (uint j = i; j < n; ++j) {
        uchar k = kind[j];
        if (k == TK_EOF || k == TK_CASE || k == TK_DEFAULT || k == TK_RBRACE ||
            k == TK_RPAREN || k == TK_RBRACK) break;
        if (k == TK_SEMI) return flag | (j+1);
        if (k == TK_LPAREN || k == TK_LBRACK || k == TK_LBRACE) {
            uint end = match[j];
            if (end <= j || end >= n) break;
            if (k == TK_LBRACE) return flag | (end+1);
            j = end;
        }
    }
    return 0;
}

// C precedence boundaries for arithmetic and comparison chains. A
// possible cast, unary token or unsupported operand can shorten the
// interval. The typed parser decides whether to accept the relation.
inline uint arm_rank(uchar k) {
    if (k >= TK_ASSIGN && k <= TK_OR_ASSIGN) return 1;
    if (k == TK_QUEST || k == TK_COLON) return 2;
    if (k == TK_LOR) return 3;
    if (k == TK_LAND) return 4;
    uint p = ArmParser::precedence(k);
    return p && p != 9 ? 4+p : 0;
}

inline uint arm_operand_end(device const uchar* kind, device const uint* match, uint i, uint n) {
    uint level = arm_rank(kind[i]);
    if (!level) return 0;
    uint j = i+1;
    for (; j < n; ++j) {
        uchar k = kind[j];
        if (arm_tree_leaf(k) || k == TK_STR || k == TK_DOT || k == TK_ARROW) continue;
        if (k == TK_LPAREN || k == TK_LBRACK) {
            if (match[j] <= j || match[j] >= n) break;
            j = match[j];
            continue;
        }
        uint rank = arm_rank(k);
        if (rank < level || (rank == level && level != 1)) break;
    }
    return j > i+1 ? j : 0;
}

inline uint arm_bucket(ulong name, uint scope, uint buckets) {
    return (uint(name) ^ (scope*0x9e3779b9u)) % buckets;
}

kernel void arm_grammar(device const uchar* kind [[buffer(0)]],
                        device const uint* match [[buffer(1)]],
                        device const uint* total [[buffer(2)]],
                        device const uint2* prefix [[buffer(3)]],
                        device const uint* reach [[buffer(4)]],
                        device atomic_uint* heads [[buffer(5)]],
                        device const ulong* hashes [[buffer(6)]],
                        device ArmSyntax* syntax [[buffer(7)]],
                        constant uint& cap [[buffer(12)]],
                        uint i [[thread_position_in_grid]]) {
    uint n = *total;
    bool valid = n <= cap && i < n;
    uchar k = valid ? kind[i] : uchar(TK_SEMI);
    uint2 here = prefix[i>>5] + simd_prefix_exclusive_sum(
        uint2(k == TK_EOF,uint(k == TK_LBRACE)-uint(k == TK_RBRACE)));
    if (!valid) return;
    uint root = AS_ROOT | here.x;
    uint scope = here.y ? arm_parent(kind,match,reach,i,root) : root;
    uint span = arm_item(kind,match,i,n);
    uint link = arm_operand_end(kind,match,i,n);
    if (k == TK_IDENT && i) {
        uint j = i;
        while (j && (kind[j-1] == TK_STAR || arm_qualifier(kind[j-1]))) --j;
        if (j && (arm_type_start(kind[j-1]) || kind[j-1] == TK_IDENT)) {
            // Associate simple parameters with the function body, never
            // the following file scope of a prototype.
            uint owner = scope;
            if (!here.y && i+1 < n && (kind[i+1] == TK_COMMA || kind[i+1] == TK_RPAREN)) {
                uint r = i+1;
                for (; r < n && kind[r] != TK_RPAREN && kind[r] != TK_EOF &&
                       kind[r] != TK_SEMI && kind[r] != TK_LBRACE; ++r) {}
                if (r+1 < n && kind[r] == TK_RPAREN && kind[r+1] == TK_LBRACE) owner = r+1;
                else if (r < n && kind[r] == TK_RPAREN) { syntax[i] = {scope,span,0}; return; }
            }
            uint b = arm_bucket(hashes[i],owner,(cap+7)/8);
            link = AS_CHAIN | atomic_exchange_explicit(heads+b,i+1,memory_order_relaxed);
            scope = owner;
        }
    }
    syntax[i] = {scope,span,link};
}

// Hash insertion order is unspecified. Select the greatest earlier
// declaration in the nearest enclosing scope, verifying spelling after
// hash equality. Only immutable candidate nodes participate in chains.
kernel void arm_bind_names(device const uchar* kind [[buffer(0)]],
                           device const uint* total [[buffer(1)]],
                           device const ulong* hashes [[buffer(2)]],
                           device const uint* heads [[buffer(3)]],
                           device ArmSyntax* syntax [[buffer(4)]],
                           device const char* src [[buffer(5)]],
                           device const uint* off [[buffer(6)]],
                           device const uint* len [[buffer(7)]],
                           device uint4* counts [[buffer(8)]],
                           constant uint& cap [[buffer(12)]],
                           uint i [[thread_position_in_grid]]) {
    bool valid = *total <= cap && i < *total;
    uint4 stats = 0;
    if (valid) {
        uint span = syntax[i].span, link = syntax[i].link;
        stats.x = (span & AS_DECL) != 0;
        stats.y = span && !(span & AS_DECL);
        stats.z = link && kind[i] != TK_IDENT;
        if (kind[i] == TK_IDENT && !(link & AS_CHAIN)) {
            uint owner = syntax[i].scope, found = 0;
            for (;;) {
                uint b = arm_bucket(hashes[i],owner,(cap+7)/8);
                for (uint entry = heads[b]; entry; entry = syntax[entry-1].link & AS_POS) {
                    uint at = entry-1;
                    if (at >= i || entry <= found || syntax[at].scope != owner ||
                        hashes[at] != hashes[i] || len[at] != len[i]) continue;
                    uint j = 0;
                    while (j < len[i] && src[off[at]+j] == src[off[i]+j]) ++j;
                    if (j == len[i]) found = entry;
                }
                if (found || (owner & AS_ROOT)) break;
                owner = syntax[owner].scope;
            }
            if (found) { syntax[i].link = found; stats.w = 1; }
        }
    }
    stats = simd_sum(stats);
    if (!(i&31)) counts[i>>5] = stats;
}
#else
// Validate the structural index independently with a forward scope walk.
// Candidate classification can be conservative. No edge can cross a TU,
// leave its scope, or change the identifier spelling.
inline void arm_check_syntax(const TokenStreamSoA& ts, const TuDesc& unit,
                             const ArmSyntax* nodes, uint32_t file) {
    const uint32_t root = AS_ROOT|file;
    uint32_t scope = root;
    for (uint32_t i = unit.tok_start, end = i+unit.tok_count; i < end; ++i) {
        const auto& node = nodes[i];
        auto k = ts.d_kind[i];
        auto fail = [&](const char* reason) {
            throw std::runtime_error(std::string("invalid GPU ")+reason+" at token "+std::to_string(i));
        };
        if (node.scope != scope) {
            if (k != TK_IDENT || !(node.link & AS_CHAIN) || scope != root ||
                node.scope <= i || node.scope >= end || ts.d_kind[node.scope] != TK_LBRACE ||
                nodes[node.scope].scope != root) fail("scope");
        }
        if (node.span) {
            auto past = node.span & AS_POS;
            if (past <= i || past >= end ||
                (ts.d_kind[past-1] != TK_SEMI && ts.d_kind[past-1] != TK_RBRACE)) fail("statement boundary");
        }
        if (node.link && !(node.link & AS_CHAIN)) {
            if (k == TK_IDENT) {
                auto at = node.link-1;
                if (at < unit.tok_start || at >= i || ts.d_kind[at] != TK_IDENT ||
                    !(nodes[at].link & AS_CHAIN) || ts.d_len[at] != ts.d_len[i] ||
                    std::memcmp(ts.d_src+ts.d_off[at],ts.d_src+ts.d_off[i],ts.d_len[i])) fail("declaration");
                uint32_t parent = scope;
                while (parent != nodes[at].scope) {
                    if (parent == root) fail("parent scope");
                    parent = nodes[parent].scope;
                }
            } else if (node.link <= i || node.link >= end) fail("expression boundary");
        }
        if (k == TK_LBRACE) scope = i;
        if (k == TK_RBRACE) {
            if (scope != ts.d_match[i]) fail("closing brace");
            scope = nodes[scope].scope;
        }
    }
    if (scope != root) throw std::runtime_error("unbalanced GPU syntax scopes");
}
#endif
