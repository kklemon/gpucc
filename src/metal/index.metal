// Included after lexer.metal's shared token definitions. A span has a FIFO
// of unmatched closes and a LIFO of unmatched opens. Until a pair is
// resolved the final match array doubles as these two linked lists.
struct Chain {
    uint first, last;
};
struct Span {
    Chain closes, opens;
    uint has_eof;
};
constant uint none = 0xffffffffu;
constant uint block_tokens = 64;
constant uint fanout = 8;

inline void append_chain(thread Chain& a, Chain b, device uint* links) {
    if (b.first == none) return;
    if (a.last == none) a = b;
    else {
        links[a.last] = b.first;
        a.last = b.last;
    }
}

inline uint pop_front(thread Chain& list, device uint* links) {
    uint pos = list.first;
    list.first = links[pos];
    if (list.first == none) list.last = none;
    return pos;
}

inline void pair_tokens(uint a, uint b, device const uchar* kinds,
                        device uint* links, device atomic_uint* error) {
    if (kinds[a] + 1 != kinds[b])
        atomic_fetch_min_explicit(error, b, memory_order_relaxed);
    links[a] = b;
    links[b] = a;
}

kernel void index_blocks(device const uchar* kinds [[buffer(0)]],
                         device uint* links [[buffer(1)]],
                         device Span* spans [[buffer(2)]],
                         device const uint* total [[buffer(3)]],
                         device atomic_uint* error [[buffer(4)]],
                         constant uint& capacity [[buffer(12)]],
                         uint i [[thread_position_in_grid]]) {
    if (*total > capacity) return;
    uint begin = i * block_tokens, end = min(begin + block_tokens, *total);
    if (begin >= end) return;
    Span s = {{none, none}, {none, none}, 0};
    for (uint j = begin; j < end; ++j) {
        uchar k = kinds[j];
        links[j] = none;
        if (k == TK_EOF) {
            if (s.opens.first != none)
                atomic_fetch_min_explicit(error, s.opens.first, memory_order_relaxed);
            s.has_eof = 1;
        }
        if (k < TK_LPAREN || k > TK_RBRACE) continue;
        if ((k-TK_LPAREN) % 2 == 0) {
            if (s.opens.first == none) s.opens.last = j;
            links[j] = s.opens.first;
            s.opens.first = j;
        } else if (s.opens.first != none) {
            pair_tokens(pop_front(s.opens, links), j, kinds, links, error);
        } else {
            if (s.has_eof) atomic_fetch_min_explicit(error, j, memory_order_relaxed);
            append_chain(s.closes, Chain{j, j}, links);
        }
    }
    spans[i] = s;
}

// Each lane owns a disjoint sequence of adjacent spans. Closes can only
// consume opens on their left, and matching must never cross a TU boundary.
kernel void merge_blocks(device const uchar* kinds [[buffer(0)]],
                         device uint* links [[buffer(1)]],
                         device Span* spans [[buffer(2)]],
                         device const uint* total [[buffer(3)]],
                         device atomic_uint* error [[buffer(4)]],
                         constant uint& stride [[buffer(5)]],
                         constant uint& capacity [[buffer(12)]],
                         uint i [[thread_position_in_grid]]) {
    if (*total > capacity) return;
    uint base = i * fanout * stride;
    uint n = (*total + block_tokens-1) / block_tokens;
    if (base >= n) return;
    Span a = spans[base];
    for (uint j = base+stride; j < min(n, base+fanout*stride); j += stride) {
        Span b = spans[j];
        while (a.opens.first != none && b.closes.first != none) {
            uint open = pop_front(a.opens, links);
            uint close = pop_front(b.closes, links);
            pair_tokens(open, close, kinds, links, error);
        }
        if (a.has_eof && b.closes.first != none)
            atomic_fetch_min_explicit(error, b.closes.first, memory_order_relaxed);
        if (b.has_eof && a.opens.first != none)
            atomic_fetch_min_explicit(error, a.opens.first, memory_order_relaxed);
        append_chain(a.closes, b.closes, links);
        append_chain(b.opens, a.opens, links);
        a.opens = b.opens;
        a.has_eof |= b.has_eof;
    }
    spans[base] = a;
}

kernel void reset_index(device uint* error) {
    *error = 0xffffffffu;
}
