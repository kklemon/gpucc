// File-scope declaration shape. Matched delimiters skip whole records,
// parameter lists, array bounds and compound initializers in one step.
// A semicolon ends a declaration. For a definition, stop at its body.
enum : uint32_t {
    ARM_DECL_INIT = 1u<<31, ARM_DECL_FN = 1u<<30, ARM_DECL_PTR = 1u<<29,
    ARM_DECL_TAG = 1u<<28, ARM_DECL_ALIAS = 1u<<27, ARM_DECL_LENGTH = (1u<<27)-1
};

inline uint32_t arm_declaration(ARM_DEVICE const char* src, ARM_DEVICE const uint8_t* kind,
                                ARM_DEVICE const uint32_t* off, ARM_DEVICE const uint32_t* len,
                                ARM_DEVICE const uint32_t* match, uint32_t first, uint32_t start,
                                uint32_t end) {
    if (start >= end) return 0;
    bool alias = kind[start] == TK_TYPEDEF;
    uint32_t spec = start;
    while (spec < end && arm_qualifier(kind[spec])) ++spec;
    if (spec == end) return 0;
    bool tagged = kind[spec] == TK_STRUCT || kind[spec] == TK_UNION || kind[spec] == TK_ENUM;
    bool initializer = false, function = false, old_style = false;
    uint32_t j = start;
    for (; j < end; ++j) {
        auto op = kind[j];
        if (op == TK_EOF) return 0;
        if ((op == TK_SEMI && !old_style) || (!alias && !initializer && op == TK_LBRACE &&
                              (!tagged || function))) break;
        if (op == TK_ASSIGN) initializer = true;
        if (op == TK_LPAREN && !initializer && j > start && kind[j-1] != TK_ATTRIBUTE &&
            !(kind[j-1] == TK_IDENT && arm_word(src+off[j-1],len[j-1],"_Atomic")))
            function = true;
        if (op == TK_LPAREN || op == TK_LBRACE || op == TK_LBRACK) {
            if (match[j] <= j || match[j] >= end) return 0;
            // f(a,b) int a; float b; { ... } is a single definition.
            // Only cross a semicolon for an identifier list followed by
            // a declaration specifier. Attributes can trail a prototype.
            if (!alias && !initializer && !old_style && op == TK_LPAREN && j > start &&
                kind[j-1] == TK_IDENT && kind[j+1] == TK_IDENT && match[j]+1 < end) {
                auto next = kind[match[j]+1];
                if (arm_type_start(next) || next == TK_REGISTER || next == TK_IDENT) {
                    uint32_t at = j+1;
                    while (at+1 < match[j] && kind[at] == TK_IDENT && kind[at+1] == TK_COMMA) at += 2;
                    old_style = at+1 == match[j] && kind[at] == TK_IDENT;
                }
            }
            j = match[j];
        }
    }
    if (j >= end || j-first > ARM_DECL_LENGTH) return 0;
    uint32_t flags = (alias ? ARM_DECL_ALIAS : 0u) | (initializer ? ARM_DECL_INIT : 0u) |
                     (tagged ? ARM_DECL_TAG : 0u) | (function ? ARM_DECL_FN : 0u);
    // T (*const a[N])(args) and T (*a[N])[M] declare objects.
    // A factory T (*f(args))(args) declares a function.
    if (function && !initializer && !alias && kind[j] == TK_SEMI) {
        uint32_t pos = spec+1+uint32_t(tagged);
        while (pos < j && (arm_type_start(kind[pos]) || kind[pos] == TK_STAR)) ++pos;
        if (pos+2 < j && kind[pos] == TK_LPAREN && kind[pos+1] == TK_STAR) {
            pos += 2;
            while (pos < j && (arm_qualifier(kind[pos]) || kind[pos] == TK_STAR)) ++pos;
            if (pos+1 < j && kind[pos] == TK_IDENT &&
                (kind[pos+1] == TK_RPAREN || kind[pos+1] == TK_LBRACK)) flags |= ARM_DECL_PTR;
        }
    }
    return flags | (j-first);
}

#ifdef GPUCC_METAL_SHADER
// Parse possible declaration starts in parallel. The host consumes only
// the file-scope chain, discarding speculative starts in nested scopes.
// No two adjacent tokens can start a declaration, so pairs share a word
// in the lexer's retired tile scratch. On overflow, leave it untouched
// until the compaction retry has consumed the original packed tokens.
kernel void arm_declarations(device const char* src [[buffer(0)]],
                             device const uchar* kind [[buffer(1)]],
                             device const uint* off [[buffer(2)]],
                             device const uint* len [[buffer(3)]],
                             device const uint* match [[buffer(4)]],
                             device const uint* total [[buffer(5)]],
                             device uint* result [[buffer(6)]],
                             device uint* gaps [[buffer(7)]],
                             constant uint& capacity [[buffer(12)]],
                             uint i [[thread_position_in_grid]]) {
    uint end = *total;
    if (end > capacity || i >= end) return;
    // Record invalid bytes before each token while the lanes already
    // cover the source. Each SIMD group owns one word, including the
    // final partial group. A function need only test its own interval.
    uint lane = i & 31;
    bool bad = i && !arm_space(src, off[i-1]+len[i-1], off[i]);
    uint mask = simd_sum(uint(bad) << lane);
    if (!lane) gaps[i >> 5] = mask;
    if (i && kind[i-1] != TK_SEMI && kind[i-1] != TK_RBRACE && kind[i-1] != TK_EOF) {
        if (kind[i-1] != TK_RPAREN) return;
        uint open = match[i-1];
        if (open < 3 || open >= i || kind[open-3] != TK_HASH) return; // #pragma pack(...)
    }
    if (kind[i] == TK_SEMI || kind[i] == TK_RBRACE || kind[i] == TK_EOF || kind[i] == TK_RPAREN) return;
    // Skip storage specifiers. The host interprets the attributes when
    // installing symbols and independently checks this skip in --check.
    uint start = i;
    bool storage = false, inlined = false, tls = false;
    while (start < end) {
        auto op = kind[start];
        if ((op == TK_ATTRIBUTE || op == TK_ALIGNAS) && start+1 < end && kind[start+1] == TK_LPAREN) {
            uint close = match[start+1];
            if (close <= start+1 || close >= end) break;
            start = close+1;
            continue;
        }
        if ((op == TK_STATIC || op == TK_EXTERN) && !storage) storage = true;
        else if (op == TK_THREAD && !tls) tls = true;
        else if (op == TK_INLINE && !inlined) inlined = true;
        else if (op != TK_NORETURN && op != TK_EXTENSION &&
                 !(arm_qualifier(op) && start+1 < end &&
                   (kind[start+1] == TK_STATIC || kind[start+1] == TK_EXTERN ||
                    kind[start+1] == TK_ATTRIBUTE))) break;
        ++start;
    }
    result[i/2] = arm_declaration(src,kind,off,len,match,i,start,end);
}
#endif
