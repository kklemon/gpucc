#include "frontend/lexer.hpp"
#include "core/dev_utils.cuh"
#include "core/gpu_primitives.hpp"

// ============================================================
// Data-Parallel 9-State Lexical DFA Monoid Prefix Scan
// (DFA primitives live in common.cuh)
// ============================================================

// Coarsened chunk size for DFA scan & parallel tokenization
static constexpr uint32_t LEX_CHUNK     = 32;
static constexpr uint32_t LEX_BLOCK     = 128;  // 128*32 = 4KB tile -> 4 warps/block, 2x coalescing, 2x less warp tail divergence!
static constexpr uint32_t LEX_SMEM_TOKS = 1536; // 1536 * 6B = 9.2KB -> 10 blocks/SM = 40 warps/SM (100KB SMEM)!
static constexpr uint32_t LEX_PAD_W     = (LEX_CHUNK / 4) + 1; // 9 words/chunk -> gcd(9,32)=1 => 0% SMEM bank conflicts!
static constexpr uint32_t LEX_PAD_B     = LEX_PAD_W * 4;       // 36 bytes/chunk

// Zero-constant-cache pure register ALU char classifiers (eliminates 32-way constant-cache serialization!)
__device__ __forceinline__ bool lex_is_space(unsigned char c)  { return (c == ' ') | ((uint32_t)(c - 9u) <= 4u); }
__device__ __forceinline__ bool lex_is_id_s(unsigned char c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | (c == '_') | (c == '$'); }
__device__ __forceinline__ bool lex_is_id_c(unsigned char c)   { return ((uint32_t)((c | 32u) - 'a') <= 25u) | ((uint32_t)(c - '0') <= 9u) | (c == '_') | (c == '$'); }
__device__ __forceinline__ bool lex_is_digit(unsigned char c)  { return (uint32_t)(c - '0') <= 9u; }
__device__ __forceinline__ bool lex_is_xdigit(unsigned char c) { return ((uint32_t)(c - '0') <= 9u) | ((uint32_t)((c | 32u) - 'a') <= 5u); }

// True when src[gpos] == '\'' follows an identifier/digit char other than a C char-literal prefix (L/u/U/u8),
// so it cannot open a character literal from S_CODE/S_SLASH (it's a C23 digit separator), while still
// closing S_CHR -> S_CODE inside character literals like 'a' or '1'!
__device__ __forceinline__ bool lex_is_non_opener_quote(const char* __restrict__ src, uint32_t gpos) {
    if (gpos == 0u) return false;
    unsigned char p1 = (unsigned char)__ldg(&src[gpos - 1u]);
    if (!lex_is_id_c(p1)) return false;
    if (p1 == 'L' || p1 == 'u' || p1 == 'U') {
        if (gpos < 2u || !lex_is_id_c((unsigned char)__ldg(&src[gpos - 2u]))) return false;
    } else if (p1 == '8' && gpos >= 2u && __ldg(&src[gpos - 2u]) == 'u') {
        if (gpos < 3u || !lex_is_id_c((unsigned char)__ldg(&src[gpos - 3u]))) return false;
    }
    return true;
}

__device__ __forceinline__ uint64_t lex_dfa_trans_at(const char* __restrict__ src, uint32_t gpos, unsigned char c) {
    if (c == '\'' && lex_is_non_opener_quote(src, gpos)) {
        return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
    }
    return dfa_char_trans(c);
}

// Step 1: Bank-conflict-free SMEM-buffered 32B DFA transition reduction (4B word unpack -> 4x fewer SMEM loads!)
__global__ void k_dfa_chunk_reduce(const char* __restrict__ src, uint32_t n, uint64_t* __restrict__ chunk_trans, uint32_t num_chunks) {
    __shared__ uint32_t s_src4[LEX_BLOCK * LEX_PAD_W];

    uint32_t block_base = blockIdx.x * (LEX_CHUNK * LEX_BLOCK);
    uint32_t block_end  = block_base + (LEX_CHUNK * LEX_BLOCK);
    if (block_end > n) block_end = n;
    uint32_t block_len  = (block_end > block_base) ? (block_end - block_base) : 0;

    // 100% coalesced 4-byte vectorized load into bank-conflict-free padded SMEM
    uint32_t n4 = block_len >> 2;
    const uint32_t* g4 = (const uint32_t*)(src + block_base);
    for (uint32_t k = threadIdx.x; k < n4; k += LEX_BLOCK) {
        s_src4[(k >> 3) * LEX_PAD_W + (k & 7u)] = g4[k];
    }
    uint32_t tail_s = n4 << 2;
    if (tail_s < block_len) {
        char* s_src = (char*)s_src4;
        for (uint32_t k = tail_s + threadIdx.x; k < block_len; k += LEX_BLOCK) {
            s_src[(k >> 5) * LEX_PAD_B + (k & 31u)] = src[block_base + k];
        }
    }
    __syncthreads();

    uint32_t cid = blockIdx.x * LEX_BLOCK + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t c_start = threadIdx.x * LEX_CHUNK;
    uint32_t c_end   = c_start + LEX_CHUNK;
    if (c_end > block_len) c_end = block_len;
    uint32_t clen = (c_end > c_start) ? (c_end - c_start) : 0;

    DfaComposeOp op;
    uint64_t acc = DFA_IDENTITY;
    uint32_t wbase = threadIdx.x * LEX_PAD_W;
    uint32_t gbase = block_base + c_start;
    uint32_t full_w = clen >> 2;
    #pragma unroll 4
    for (uint32_t w = 0; w < full_w; w++) {
        uint32_t v = s_src4[wbase + w];
        uint32_t gw = gbase + (w << 2);
        acc = op(acc, lex_dfa_trans_at(src, gw,      v & 0xFFu));
        acc = op(acc, lex_dfa_trans_at(src, gw + 1u, (v >> 8) & 0xFFu));
        acc = op(acc, lex_dfa_trans_at(src, gw + 2u, (v >> 16) & 0xFFu));
        acc = op(acc, lex_dfa_trans_at(src, gw + 3u, v >> 24));
    }
    if (clen & 3u) {
        const char* s_src = (const char*)s_src4;
        uint32_t bbase = threadIdx.x * LEX_PAD_B;
        for (uint32_t i = full_w << 2; i < clen; i++) {
            acc = op(acc, lex_dfa_trans_at(src, gbase + i, (unsigned char)s_src[bbase + i]));
        }
    }
    chunk_trans[cid] = acc;
}

// ============================================================
// Single-Pass FNV-1a Hash-Switch Keyword Classifier (Zero String Reloads!)
// ============================================================
__host__ __device__ constexpr uint64_t lex_kw_hash(const char* s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) { h ^= (unsigned char)*s++; h *= 1099511628211ULL; }
    return h;
}

__device__ __noinline__ TokKind classify_underscore_kw(uint64_t h, uint32_t len) {
    if (len < 5 || len > 30) return TK_IDENT;
    switch (h) {
        case lex_kw_hash("_Bool"):                 return (len == 5)  ? TK_BOOL : TK_IDENT;
        case lex_kw_hash("_Generic"):              return (len == 8)  ? TK_GENERIC : TK_IDENT;
        case lex_kw_hash("__auto_type"):           return (len == 11) ? TK_AUTO_TYPE : TK_IDENT;
        case lex_kw_hash("_Complex"):              return (len == 8)  ? TK_COMPLEX : TK_IDENT;
        case lex_kw_hash("_Alignof"):              return (len == 8)  ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("_Alignas"):              return (len == 8)  ? TK_ALIGNAS : TK_IDENT;
        case lex_kw_hash("_Noreturn"):             return (len == 9)  ? TK_NORETURN : TK_IDENT;
        case lex_kw_hash("_Float32"):              return (len == 8)  ? TK_FLOAT32 : TK_IDENT;
        case lex_kw_hash("_Float64"):              return (len == 8)  ? TK_FLOAT64 : TK_IDENT;
        case lex_kw_hash("_Float32x"):             return (len == 9)  ? TK_FLOAT32X : TK_IDENT;
        case lex_kw_hash("_Float64x"):             return (len == 9)  ? TK_FLOAT64X : TK_IDENT;
        case lex_kw_hash("_Static_assert"):        return (len == 14) ? TK_STATIC_ASSERT : TK_IDENT;
        case lex_kw_hash("_Thread_local"):         return (len == 13) ? TK_THREAD : TK_IDENT;
        case lex_kw_hash("__attribute__"):         return (len == 13) ? TK_ATTRIBUTE : TK_IDENT;
        case lex_kw_hash("__attribute"):           return (len == 11) ? TK_ATTRIBUTE : TK_IDENT;
        case lex_kw_hash("__extension__"):         return (len == 13) ? TK_EXTENSION : TK_IDENT;
        case lex_kw_hash("__restrict"):            return (len == 10) ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("__restrict__"):          return (len == 12) ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("__inline"):              return (len == 8)  ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("__inline__"):            return (len == 10) ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("__const"):               return (len == 7)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("__const__"):             return (len == 9)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("__volatile"):            return (len == 10) ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("__volatile__"):          return (len == 12) ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("__signed"):              return (len == 8)  ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("__signed__"):            return (len == 10) ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("__asm"):                 return (len == 5)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("__asm__"):               return (len == 7)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("__typeof"):              return (len == 8)  ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("__typeof__"):            return (len == 10) ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("__alignof"):             return (len == 9)  ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("__alignof__"):           return (len == 11) ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("__thread"):              return (len == 8)  ? TK_THREAD : TK_IDENT;
        case lex_kw_hash("__int128"):              return (len == 8)  ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("__int128_t"):            return (len == 10) ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("__builtin_va_list"):     return (len == 17) ? TK_BUILTIN_VA_LIST : TK_IDENT;
        case lex_kw_hash("__builtin_va_start"):    return (len == 18) ? TK_BUILTIN_VA_START : TK_IDENT;
        case lex_kw_hash("__builtin_va_arg"):      return (len == 16) ? TK_BUILTIN_VA_ARG : TK_IDENT;
        case lex_kw_hash("__builtin_va_end"):      return (len == 16) ? TK_BUILTIN_VA_END : TK_IDENT;
        case lex_kw_hash("__builtin_va_copy"):     return (len == 17) ? TK_BUILTIN_VA_COPY : TK_IDENT;
        case lex_kw_hash("__builtin_offsetof"):    return (len == 18) ? TK_BUILTIN_OFFSETOF : TK_IDENT;
        case lex_kw_hash("__builtin_expect"):      return (len == 16) ? TK_BUILTIN_EXPECT : TK_IDENT;
        case lex_kw_hash("__builtin_constant_p"):  return (len == 20) ? TK_BUILTIN_CONSTANT_P : TK_IDENT;
        case lex_kw_hash("__builtin_unreachable"): return (len == 21) ? TK_BUILTIN_UNREACHABLE : TK_IDENT;
        case lex_kw_hash("__builtin_bswap16"):     return (len == 17) ? TK_BUILTIN_BSWAP16 : TK_IDENT;
        case lex_kw_hash("__builtin_bswap32"):     return (len == 17) ? TK_BUILTIN_BSWAP32 : TK_IDENT;
        case lex_kw_hash("__builtin_bswap64"):     return (len == 17) ? TK_BUILTIN_BSWAP64 : TK_IDENT;
        case lex_kw_hash("__builtin_clz"):         return (len == 13) ? TK_BUILTIN_CLZ : TK_IDENT;
        case lex_kw_hash("__builtin_clzl"):        return (len == 14) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case lex_kw_hash("__builtin_clzll"):       return (len == 15) ? TK_BUILTIN_CLZLL : TK_IDENT;
        case lex_kw_hash("__builtin_ctz"):         return (len == 13) ? TK_BUILTIN_CTZ : TK_IDENT;
        case lex_kw_hash("__builtin_ctzl"):        return (len == 14) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case lex_kw_hash("__builtin_ctzll"):       return (len == 15) ? TK_BUILTIN_CTZLL : TK_IDENT;
        case lex_kw_hash("__builtin_popcount"):    return (len == 18) ? TK_BUILTIN_POPCOUNT : TK_IDENT;
        case lex_kw_hash("__builtin_popcountl"):   return (len == 19) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case lex_kw_hash("__builtin_popcountll"):  return (len == 20) ? TK_BUILTIN_POPCOUNTLL : TK_IDENT;
        case lex_kw_hash("__builtin_inf"):         return (len == 13) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_inff"):        return (len == 14) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_huge_val"):    return (len == 18) ? TK_BUILTIN_INF : TK_IDENT;
        case lex_kw_hash("__builtin_nan"):         return (len == 13) ? TK_BUILTIN_NAN : TK_IDENT;
        case lex_kw_hash("__builtin_nanf"):        return (len == 14) ? TK_BUILTIN_NAN : TK_IDENT;
        case lex_kw_hash("__builtin_choose_expr"): return (len == 21) ? TK_BUILTIN_CHOOSE_EXPR : TK_IDENT;
        case lex_kw_hash("__builtin_types_compatible_p"): return (len == 28) ? TK_BUILTIN_TYPES_COMPAT : TK_IDENT;
        case lex_kw_hash("__builtin_trap"):        return (len == 14) ? TK_BUILTIN_TRAP : TK_IDENT;
        case lex_kw_hash("__builtin_prefetch"):    return (len == 18) ? TK_BUILTIN_PREFETCH : TK_IDENT;
        case lex_kw_hash("__builtin_extract_return_addr"): return (len == 29) ? TK_BUILTIN_EXTRACT_RET : TK_IDENT;
        case lex_kw_hash("__builtin_ffs"):         return (len == 13) ? TK_BUILTIN_FFS : TK_IDENT;
        case lex_kw_hash("__builtin_ffsl"):        return (len == 14) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case lex_kw_hash("__builtin_ffsll"):       return (len == 15) ? TK_BUILTIN_FFSLL : TK_IDENT;
        case lex_kw_hash("__builtin_object_size"): return (len == 21) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case lex_kw_hash("__builtin_dynamic_object_size"): return (len == 29) ? TK_BUILTIN_OBJ_SIZE : TK_IDENT;
        case lex_kw_hash("__builtin_return_address"): return (len == 24) ? TK_BUILTIN_RET_ADDR : TK_IDENT;
        case lex_kw_hash("__builtin_frame_address"): return (len == 23) ? TK_BUILTIN_FRAME_ADDR : TK_IDENT;
        case lex_kw_hash("__builtin_memcpy"):      return (len == 16) ? TK_BUILTIN_MEMCPY : TK_IDENT;
        case lex_kw_hash("__builtin_memset"):      return (len == 16) ? TK_BUILTIN_MEMSET : TK_IDENT;
        case lex_kw_hash("__builtin_memmove"):     return (len == 17) ? TK_BUILTIN_MEMMOVE : TK_IDENT;
        case lex_kw_hash("__builtin_memcmp"):      return (len == 16) ? TK_BUILTIN_MEMCMP : TK_IDENT;
        case lex_kw_hash("__builtin_strlen"):      return (len == 16) ? TK_BUILTIN_STRLEN : TK_IDENT;
        case lex_kw_hash("__builtin_add_overflow"): return (len == 22) ? TK_BUILTIN_ADD_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_sub_overflow"): return (len == 22) ? TK_BUILTIN_SUB_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_mul_overflow"): return (len == 22) ? TK_BUILTIN_MUL_OVF : TK_IDENT;
        case lex_kw_hash("__builtin_alloca"):       return (len == 16) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case lex_kw_hash("__builtin_alloca_uninitialized"): return (len == 30) ? TK_BUILTIN_ALLOCA : TK_IDENT;
        case lex_kw_hash("__uint128_t"):           return (len == 11) ? TK_INT128 : TK_IDENT;
        case lex_kw_hash("_Atomic"):               return (len == 7)  ? TK_ATOMIC : TK_IDENT;
        case lex_kw_hash("__typeof_unqual"):       return (len == 15) ? TK_TYPEOF_UNQUAL : TK_IDENT;
        case lex_kw_hash("__typeof_unqual__"):     return (len == 17) ? TK_TYPEOF_UNQUAL : TK_IDENT;
        case lex_kw_hash("__nullptr"):             return (len == 9)  ? TK_NULLPTR : TK_IDENT;
        default:                                    return TK_IDENT;
    }
}

// Compile-time 3-mask 64-bit register Bloom filter for all 46 lowercase C99/GNU/C23 keywords
// (rejects 90%+ of non-keyword identifiers in 3 register ALU ops without touching CONSTANT[2]!)
__host__ __device__ constexpr uint64_t lex_kw_bloom_mask(int shift) {
    const char* const kws[46] = {
        "typeof_unqual","auto","asm","break","case","char","const","continue","do","double",
        "default","else","enum","extern","for","float","goto","if","int","inline","long",
        "return","register","restrict","short","signed","sizeof","static","struct","switch",
        "typedef","typeof","union","unsigned","void","volatile","while",
        "bool","true","false","nullptr","constexpr","static_assert","alignas","alignof","thread_local"
    };
    uint64_t m = 0ULL;
    for (int i = 0; i < 46; i++) m |= (1ULL << ((lex_kw_hash(kws[i]) >> shift) & 63u));
    return m;
}

__device__ __forceinline__ TokKind classify_keyword_hash_fast(
    unsigned char c0, uint64_t h, uint32_t len, uint32_t compile_flags = 0u)
{
    if (c0 == '_') return classify_underscore_kw(h, len);
    // First-char bitmask covers: a,b,c,d,e,f,g,i,l,n,r,s,t,u,v,w (0x007E297Fu)
    if (len < 2 || len > 13 || c0 < 'a' || c0 > 'w' || !((0x007E297Fu >> (c0 - 'a')) & 1u)) return TK_IDENT;
    constexpr uint64_t BM0 = lex_kw_bloom_mask(0);
    constexpr uint64_t BM1 = lex_kw_bloom_mask(13);
    constexpr uint64_t BM2 = lex_kw_bloom_mask(27);
    if (!((BM0 >> (h & 63u)) & 1ULL) || !((BM1 >> ((h >> 13) & 63u)) & 1ULL) || !((BM2 >> ((h >> 27) & 63u)) & 1ULL)) {
        return TK_IDENT;
    }
    switch (h) {
        case lex_kw_hash("typeof_unqual"):
            return (len == 13 && (cf_is_c23(compile_flags) || !(compile_flags & CF_STRICT_C99))) ? TK_TYPEOF_UNQUAL : TK_IDENT;
        case lex_kw_hash("auto"):                  return (len == 4)  ? TK_AUTO : TK_IDENT;
        case lex_kw_hash("asm"):                   return (len == 3)  ? TK_ASM : TK_IDENT;
        case lex_kw_hash("break"):                 return (len == 5)  ? TK_BREAK : TK_IDENT;
        case lex_kw_hash("case"):                  return (len == 4)  ? TK_CASE : TK_IDENT;
        case lex_kw_hash("char"):                  return (len == 4)  ? TK_CHAR_KW : TK_IDENT;
        case lex_kw_hash("const"):                 return (len == 5)  ? TK_CONST : TK_IDENT;
        case lex_kw_hash("continue"):              return (len == 8)  ? TK_CONTINUE : TK_IDENT;
        case lex_kw_hash("do"):                    return (len == 2)  ? TK_DO : TK_IDENT;
        case lex_kw_hash("double"):                return (len == 6)  ? TK_DOUBLE : TK_IDENT;
        case lex_kw_hash("default"):               return (len == 7)  ? TK_DEFAULT : TK_IDENT;
        case lex_kw_hash("else"):                  return (len == 4)  ? TK_ELSE : TK_IDENT;
        case lex_kw_hash("enum"):                  return (len == 4)  ? TK_ENUM : TK_IDENT;
        case lex_kw_hash("extern"):                return (len == 6)  ? TK_EXTERN : TK_IDENT;
        case lex_kw_hash("for"):                   return (len == 3)  ? TK_FOR : TK_IDENT;
        case lex_kw_hash("float"):                 return (len == 5)  ? TK_FLOAT_KW : TK_IDENT;
        case lex_kw_hash("goto"):                  return (len == 4)  ? TK_GOTO : TK_IDENT;
        case lex_kw_hash("if"):                    return (len == 2)  ? TK_IF : TK_IDENT;
        case lex_kw_hash("int"):                   return (len == 3)  ? TK_INT_KW : TK_IDENT;
        case lex_kw_hash("inline"):                return (len == 6)  ? TK_INLINE : TK_IDENT;
        case lex_kw_hash("long"):                  return (len == 4)  ? TK_LONG : TK_IDENT;
        case lex_kw_hash("return"):                return (len == 6)  ? TK_RETURN : TK_IDENT;
        case lex_kw_hash("register"):              return (len == 8)  ? TK_REGISTER : TK_IDENT;
        case lex_kw_hash("restrict"):              return (len == 8)  ? TK_RESTRICT : TK_IDENT;
        case lex_kw_hash("short"):                 return (len == 5)  ? TK_SHORT : TK_IDENT;
        case lex_kw_hash("signed"):                return (len == 6)  ? TK_SIGNED : TK_IDENT;
        case lex_kw_hash("sizeof"):                return (len == 6)  ? TK_SIZEOF : TK_IDENT;
        case lex_kw_hash("static"):                return (len == 6)  ? TK_STATIC : TK_IDENT;
        case lex_kw_hash("struct"):                return (len == 6)  ? TK_STRUCT : TK_IDENT;
        case lex_kw_hash("switch"):                return (len == 6)  ? TK_SWITCH : TK_IDENT;
        case lex_kw_hash("typedef"):               return (len == 7)  ? TK_TYPEDEF : TK_IDENT;
        case lex_kw_hash("typeof"):
            return (len == 6 && (cf_is_c23(compile_flags) || !(compile_flags & CF_STRICT_C99))) ? TK_TYPEOF : TK_IDENT;
        case lex_kw_hash("union"):                 return (len == 5)  ? TK_UNION : TK_IDENT;
        case lex_kw_hash("unsigned"):              return (len == 8)  ? TK_UNSIGNED : TK_IDENT;
        case lex_kw_hash("void"):                  return (len == 4)  ? TK_VOID : TK_IDENT;
        case lex_kw_hash("volatile"):              return (len == 8)  ? TK_VOLATILE : TK_IDENT;
        case lex_kw_hash("while"):                 return (len == 5)  ? TK_WHILE : TK_IDENT;
        // C23 standard-gated keywords
        case lex_kw_hash("bool"):                  return (len == 4  && cf_is_c23(compile_flags)) ? TK_BOOL : TK_IDENT;
        case lex_kw_hash("true"):                  return (len == 4  && cf_is_c23(compile_flags)) ? TK_TRUE : TK_IDENT;
        case lex_kw_hash("false"):                 return (len == 5  && cf_is_c23(compile_flags)) ? TK_FALSE : TK_IDENT;
        case lex_kw_hash("nullptr"):               return (len == 7  && cf_is_c23(compile_flags)) ? TK_NULLPTR : TK_IDENT;
        case lex_kw_hash("constexpr"):             return (len == 9  && cf_is_c23(compile_flags)) ? TK_CONSTEXPR : TK_IDENT;
        case lex_kw_hash("static_assert"):         return (len == 13 && cf_is_c23(compile_flags)) ? TK_STATIC_ASSERT : TK_IDENT;
        case lex_kw_hash("alignas"):               return (len == 7  && cf_is_c23(compile_flags)) ? TK_ALIGNAS : TK_IDENT;
        case lex_kw_hash("alignof"):               return (len == 7  && cf_is_c23(compile_flags)) ? TK_ALIGNOF : TK_IDENT;
        case lex_kw_hash("thread_local"):          return (len == 12 && cf_is_c23(compile_flags)) ? TK_THREAD : TK_IDENT;
        default:                                   return TK_IDENT;
    }
}

__device__ __forceinline__ TokKind classify_keyword_hash(uint64_t h, uint32_t len) {
    TokKind kw = classify_keyword_hash_fast('a', h, len);
    (void)kw;
    return TK_IDENT; // unused; kept for source compatibility
}

// ============================================================
// Literal Parsers (device helpers used by parallel classifier)
// ============================================================
// Cold float literal parser (keeps k_lex_emit_chunks / k_lex_classify_tokens register-lean!)
// Exact 0-ULP IEEE-754 decimal & hex float parser:
//   1. Leading/trailing zero stripping + 19-digit uint64_t mantissa + sticky tracking
//   2. Clinger exact fast path (10^0..10^22 exact in IEEE-754 double, 10^0..10^10 exact in float)
//   3. 128-bit binary-scaled (h, l) mantissa fallback with exact round-to-nearest-even (normals + subnormals + Inf)
__device__ __noinline__ void parse_float_token(
    const char* s, uint32_t len, bool is_hex, uint64_t& out_val, uint16_t& out_flags)
{
    uint16_t fl = 0;
    uint32_t end = len;
    if (end > 0 && (s[end-1] == 'f' || s[end-1] == 'F')) { fl |= TF_FLOAT32; end--; }
    else if (end > 0 && (s[end-1] == 'l' || s[end-1] == 'L')) { fl |= TF_LDOUBLE; end--; }

    auto round_u128_to_ieee = [&](uint64_t h, uint64_t l, int e2, bool sticky, bool is_f32) -> uint64_t {
        if (h == 0ULL && l == 0ULL) return 0ULL;
        if (h == 0ULL) { h = l; l = 0ULL; e2 -= 64; }
        int lz = __clzll((long long)h);
        if (lz > 0) {
            h = (h << lz) | (l >> (64 - lz));
            l <<= lz;
            e2 -= lz;
        }
        int bin_exp = e2 + 127; // value = (h / 2^63 + ...) * 2^bin_exp
        if (is_f32) {
            int biased = bin_exp + 127;
            uint32_t f32_bits = 0u;
            if (biased >= 255) {
                f32_bits = 0x7F800000u;
            } else if (biased <= 0) {
                int shift = 40 + (1 - biased);
                if (shift >= 65) {
                    f32_bits = 0u;
                } else {
                    uint64_t sig = (shift == 64) ? 0ULL : (h >> shift);
                    uint64_t rb  = (h >> (shift - 1)) & 1ULL;
                    uint64_t lm  = (1ULL << (shift - 1)) - 1ULL;
                    bool rs = ((h & lm) != 0ULL) || (l != 0ULL) || sticky;
                    if (rb && (rs || (sig & 1ULL))) sig++;
                    if (sig >= (1ULL << 23)) f32_bits = (1u << 23) | (uint32_t)(sig & ((1ULL << 23) - 1ULL));
                    else f32_bits = (uint32_t)sig;
                }
            } else {
                uint64_t sig = h >> 40;
                uint64_t rb  = (h >> 39) & 1ULL;
                bool rs = ((h & ((1ULL << 39) - 1ULL)) != 0ULL) || (l != 0ULL) || sticky;
                if (rb && (rs || (sig & 1ULL))) sig++;
                if (sig >= (1ULL << 24)) { sig >>= 1; biased++; }
                if (biased >= 255) f32_bits = 0x7F800000u;
                else f32_bits = ((uint32_t)biased << 23) | (uint32_t)(sig & ((1ULL << 23) - 1ULL));
            }
            float fv = 0.0f;
            memcpy(&fv, &f32_bits, sizeof(float));
            double dv = (double)fv;
            uint64_t d64 = 0ULL;
            memcpy(&d64, &dv, sizeof(double));
            return d64;
        } else {
            int biased = bin_exp + 1023;
            if (biased >= 2047) return 0x7FF0000000000000ULL;
            if (biased <= 0) {
                int shift = 11 + (1 - biased);
                if (shift >= 65) return 0ULL;
                uint64_t sig = (shift == 64) ? 0ULL : (h >> shift);
                uint64_t rb  = (h >> (shift - 1)) & 1ULL;
                uint64_t lm  = (1ULL << (shift - 1)) - 1ULL;
                bool rs = ((h & lm) != 0ULL) || (l != 0ULL) || sticky;
                if (rb && (rs || (sig & 1ULL))) sig++;
                if (sig >= (1ULL << 52)) return (1ULL << 52) | (sig & ((1ULL << 52) - 1ULL));
                return sig;
            }
            uint64_t sig = h >> 11;
            uint64_t rb  = (h >> 10) & 1ULL;
            bool rs = ((h & ((1ULL << 10) - 1ULL)) != 0ULL) || (l != 0ULL) || sticky;
            if (rb && (rs || (sig & 1ULL))) sig++;
            if (sig >= (1ULL << 53)) { sig >>= 1; biased++; }
            if (biased >= 2047) return 0x7FF0000000000000ULL;
            return ((uint64_t)biased << 52) | (sig & ((1ULL << 52) - 1ULL));
        }
    };

    bool is_f32 = (fl & TF_FLOAT32) != 0;
    uint64_t bits = 0ULL;

    if (is_hex) {
        uint32_t i = 2;
        uint64_t mant_u64 = 0ULL;
        int sig_nibbles = 0;
        int exp2 = 0;
        bool sticky = false;
        while (i < end) {
            if (s[i] == '\'') { i++; continue; }
            if (!is_xdigit_ch((unsigned char)s[i])) break;
            char c = s[i++];
            uint32_t d = (uint32_t)((c >= '0' && c <= '9') ? (c - '0') :
                                    (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10));
            if (sig_nibbles == 0 && d == 0u) continue;
            if (sig_nibbles < 15) {
                mant_u64 = (mant_u64 << 4) | d;
                sig_nibbles++;
            } else {
                exp2 += 4;
                if (d != 0u) sticky = true;
            }
        }
        if (i < end && s[i] == '.') {
            i++;
            while (i < end) {
                if (s[i] == '\'') { i++; continue; }
                if (!is_xdigit_ch((unsigned char)s[i])) break;
                char c = s[i++];
                uint32_t d = (uint32_t)((c >= '0' && c <= '9') ? (c - '0') :
                                        (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10));
                if (sig_nibbles == 0 && d == 0u) {
                    exp2 -= 4;
                } else if (sig_nibbles < 15) {
                    mant_u64 = (mant_u64 << 4) | d;
                    sig_nibbles++;
                    exp2 -= 4;
                } else {
                    if (d != 0u) sticky = true;
                }
            }
        }
        if (i < end && (s[i] == 'p' || s[i] == 'P')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            int e = 0;
            while (i < end) {
                if (s[i] == '\'') { i++; continue; }
                if (!is_digit_ch((unsigned char)s[i])) break;
                if (e < 10000) e = e * 10 + (s[i] - '0');
                i++;
            }
            exp2 += sign * e;
        }
        bits = round_u128_to_ieee(0ULL, mant_u64, exp2, sticky, is_f32);
    } else {
        uint32_t i = 0;
        uint64_t mant_u64 = 0ULL;
        int exp10 = 0;
        int sig_digits = 0;
        bool has_sticky = false;
        while (i < end) {
            if (s[i] == '\'') { i++; continue; }
            if (!is_digit_ch((unsigned char)s[i])) break;
            uint32_t d = (uint32_t)(s[i++] - '0');
            if (sig_digits == 0 && d == 0u) continue;
            if (sig_digits < 19) {
                mant_u64 = mant_u64 * 10ULL + d;
                sig_digits++;
            } else {
                exp10++;
                if (d != 0u) has_sticky = true;
            }
        }
        if (i < end && s[i] == '.') {
            i++;
            while (i < end) {
                if (s[i] == '\'') { i++; continue; }
                if (!is_digit_ch((unsigned char)s[i])) break;
                uint32_t d = (uint32_t)(s[i++] - '0');
                if (sig_digits == 0 && d == 0u) {
                    exp10--;
                } else if (sig_digits < 19) {
                    mant_u64 = mant_u64 * 10ULL + d;
                    sig_digits++;
                    exp10--;
                } else {
                    if (d != 0u) has_sticky = true;
                }
            }
        }
        if (i < end && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            int sign = 1;
            if (i < end && (s[i] == '+' || s[i] == '-')) { if (s[i] == '-') sign = -1; i++; }
            int e = 0;
            while (i < end) {
                if (s[i] == '\'') { i++; continue; }
                if (!is_digit_ch((unsigned char)s[i])) break;
                if (e < 10000) e = e * 10 + (s[i] - '0');
                i++;
            }
            exp10 += sign * e;
        }
        if (mant_u64 == 0ULL) {
            bits = 0ULL;
        } else {
            if (!has_sticky) {
                while ((mant_u64 % 10ULL) == 0ULL) {
                    mant_u64 /= 10ULL;
                    exp10++;
                }
            }
            if (exp10 > 310) {
                bits = 0x7FF0000000000000ULL;
            } else if (exp10 < -350) {
                bits = 0ULL;
            } else {
                static constexpr double kExactPow10[23] = {
                    1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,
                    1e8,  1e9,  1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
                    1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22
                };
                bool exact_done = false;
                if (!has_sticky) {
                    if (!is_f32 && mant_u64 < (1ULL << 53)) {
                        if (exp10 == 0) {
                            double dv = (double)mant_u64;
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        } else if (exp10 > 0 && exp10 <= 22) {
                            double dv = __dmul_rn((double)mant_u64, kExactPow10[exp10]);
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        } else if (exp10 < 0 && exp10 >= -22) {
                            double dv = __ddiv_rn((double)mant_u64, kExactPow10[-exp10]);
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        } else if (exp10 > 22 && exp10 <= 37) {
                            uint64_t m2 = mant_u64;
                            int rem_e = exp10 - 22;
                            bool fits = true;
                            for (int k = 0; k < rem_e; k++) {
                                if (m2 >= ((1ULL << 53) / 10ULL)) { fits = false; break; }
                                m2 *= 10ULL;
                            }
                            if (fits && m2 < (1ULL << 53)) {
                                double dv = __dmul_rn((double)m2, kExactPow10[22]);
                                memcpy(&bits, &dv, sizeof(double));
                                exact_done = true;
                            }
                        }
                    } else if (is_f32 && mant_u64 < (1ULL << 24)) {
                        if (exp10 == 0) {
                            double dv = (double)(float)mant_u64;
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        } else if (exp10 > 0 && exp10 <= 10) {
                            float fv = __fmul_rn((float)mant_u64, (float)kExactPow10[exp10]);
                            double dv = (double)fv;
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        } else if (exp10 < 0 && exp10 >= -10) {
                            float fv = __fdiv_rn((float)mant_u64, (float)kExactPow10[-exp10]);
                            double dv = (double)fv;
                            memcpy(&bits, &dv, sizeof(double));
                            exact_done = true;
                        }
                    }
                }
                if (!exact_done) {
                    // 128-bit binary-scaled mantissa fallback: V = (mant_u64 + eps) * 5^exp10 * 2^exp10
                    static constexpr uint32_t kPow5[14] = {
                        1u, 5u, 25u, 125u, 625u, 3125u, 15625u, 78125u,
                        390625u, 1953125u, 9765625u, 48828125u, 244140625u, 1220703125u
                    };
                    uint64_t h = 0ULL;
                    uint64_t l = mant_u64;
                    int e2 = exp10;
                    bool sticky = has_sticky;
                    if (exp10 > 0) {
                        int rem = exp10;
                        while (rem > 0) {
                            int step = (rem > 13) ? 13 : rem;
                            // Ensure h < 2^33 so (h, l) * 5^step < 2^128
                            if (h >= (1ULL << 33)) {
                                int sh = 31 - __clzll((long long)h);
                                if (sh > 0) {
                                    uint64_t lmask = (1ULL << sh) - 1ULL;
                                    if ((l & lmask) != 0ULL) sticky = true;
                                    l = (l >> sh) | (h << (64 - sh));
                                    h >>= sh;
                                    e2 += sh;
                                }
                            }
                            uint64_t m = (uint64_t)kPow5[step];
                            uint64_t l_lo = (l & 0xFFFFFFFFULL) * m;
                            uint64_t l_hi = (l >> 32) * m + (l_lo >> 32);
                            uint64_t h_lo = (h & 0xFFFFFFFFULL) * m + (l_hi >> 32);
                            uint64_t h_hi = (h >> 32) * m + (h_lo >> 32);
                            l = (l_hi << 32) | (l_lo & 0xFFFFFFFFULL);
                            h = (h_hi << 32) | (h_lo & 0xFFFFFFFFULL);
                            rem -= step;
                        }
                    } else if (exp10 < 0) {
                        int rem = -exp10;
                        while (rem > 0) {
                            int step = (rem > 13) ? 13 : rem;
                            // Normalize (h, l) up to bit 127 before dividing by 5^step
                            if (h == 0ULL) { h = l; l = 0ULL; e2 -= 64; }
                            int lz = __clzll((long long)h);
                            if (lz > 0) {
                                h = (h << lz) | (l >> (64 - lz));
                                l <<= lz;
                                e2 -= lz;
                            }
                            uint64_t d = (uint64_t)kPow5[step];
                            uint64_t qh = h / d;
                            uint64_t r  = h % d;
                            uint64_t mid = (r << 32) | (l >> 32);
                            uint64_t qm = mid / d;
                            r = mid % d;
                            uint64_t lo = (r << 32) | (l & 0xFFFFFFFFULL);
                            uint64_t ql = lo / d;
                            r = lo % d;
                            h = qh;
                            l = (qm << 32) | ql;
                            if (r != 0ULL) sticky = true;
                            rem -= step;
                        }
                    }
                    bits = round_u128_to_ieee(h, l, e2, sticky, is_f32);
                }
            }
        }
    }
    out_val = bits;
    out_flags = fl;
}

// Cold diagnostic helpers for lexer errors (ZERO register impact on happy path!)
__device__ __noinline__ uint32_t lex_find_tu_id(const TuDesc* d_tus, uint32_t num_tus, uint32_t pp_off) {
    if (!d_tus || num_tus <= 1u) return 0u;
    uint32_t lo = 0u, hi = num_tus;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1;
        if (d_tus[mid].pp_off <= pp_off) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __noinline__ void lex_emit_simple_diag(
    GpuDiagArena diag, const TuDesc* d_tus, uint32_t num_tus,
    uint32_t off, uint32_t len, const char* msg)
{
    uint32_t tu = lex_find_tu_id(d_tus, num_tus, off);
    diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len, msg);
}

__device__ __noinline__ void lex_emit_stray_diag(
    GpuDiagArena diag, const TuDesc* d_tus, uint32_t num_tus,
    uint32_t off, unsigned char ch)
{
    uint32_t tu = lex_find_tu_id(d_tus, num_tus, off);
    int32_t idx = diag_alloc_slot(diag.d_recs, diag.d_cnt, diag.cap);
    if (idx < 0) return;
    GpuDiagRec& r = diag.d_recs[idx];
    r.tu_id = tu; r.raw_file_id = -1; r.byte_off = off; r.tok_len = 1u;
    r.line_override = 0u; r.col_override = 0u; r.severity = DIAG_ERROR; r.stage = DSTG_LEX; r.code = 0;
    uint32_t pos = 0; r.msg[0] = '\0';
    diag_buf_put_cstr(r.msg, sizeof(r.msg), pos, "stray '");
    if (ch >= 0x20u && ch <= 0x7Eu) {
        diag_buf_put_char(r.msg, sizeof(r.msg), pos, (char)ch);
    } else {
        const char hex[16] = {'0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'};
        diag_buf_put_cstr(r.msg, sizeof(r.msg), pos, "\\x");
        diag_buf_put_char(r.msg, sizeof(r.msg), pos, hex[(ch >> 4) & 0xFu]);
        diag_buf_put_char(r.msg, sizeof(r.msg), pos, hex[ch & 0xFu]);
    }
    diag_buf_put_cstr(r.msg, sizeof(r.msg), pos, "' in program");
}

__device__ __noinline__ void lex_emit_number_diag(
    GpuDiagArena diag, const TuDesc* d_tus, uint32_t num_tus,
    uint32_t off, const char* s, uint32_t len, bool is_float, bool bad_sep = false)
{
    uint32_t tu = lex_find_tu_id(d_tus, num_tus, off);
    if (bad_sep) {
        diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                      "invalid digit separator in numeric constant");
        return;
    }
    bool is_hex = (len >= 2u && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
    bool is_bin = (!is_hex && len >= 2u && s[0] == '0' && (s[1] == 'b' || s[1] == 'B'));

    if (!is_float) {
        if (is_hex) {
            uint32_t i = 2u;
            while (i < len && is_xdigit_ch((unsigned char)s[i])) i++;
            if (i == 2u) {
                diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                              "invalid suffix \"x\" on integer constant: hex literal has no digits");
                return;
            }
            diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                                "invalid suffix \"", s + i, len - i, "\" on integer constant");
            return;
        }
        if (is_bin) {
            uint32_t i = 2u;
            while (i < len && (s[i] == '0' || s[i] == '1')) i++;
            if (i == 2u) {
                diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                              "invalid suffix \"b\" on integer constant: binary literal has no digits");
                return;
            }
            if (i < len && is_digit_ch((unsigned char)s[i])) {
                diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                                    "invalid digit \"", s + i, 1u, "\" in binary constant");
                return;
            }
            diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                                "invalid suffix \"", s + i, len - i, "\" on integer constant");
            return;
        }
        if (s[0] == '0' && len > 1u) {
            uint32_t i = 1u;
            while (i < len && s[i] >= '0' && s[i] <= '7') i++;
            if (i < len && (s[i] == '8' || s[i] == '9')) {
                diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                                    "invalid digit \"", s + i, 1u, "\" in octal constant");
                return;
            }
            diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                                "invalid suffix \"", s + i, len - i, "\" on integer constant");
            return;
        }
        uint32_t i = 0u;
        while (i < len && is_digit_ch((unsigned char)s[i])) i++;
        diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                            "invalid suffix \"", s + i, len - i, "\" on integer constant");
        return;
    }

    // Float error diagnostics
    uint32_t p = is_hex ? 2u : 0u;
    uint32_t pre_d = 0u, post_d = 0u;
    if (is_hex) {
        while (p < len && is_xdigit_ch((unsigned char)s[p])) { pre_d++; p++; }
        if (p < len && s[p] == '.') {
            p++;
            while (p < len && is_xdigit_ch((unsigned char)s[p])) { post_d++; p++; }
        }
        if (p < len && s[p] == '.') {
            diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                          "too many decimal points in number");
            return;
        }
        if (pre_d + post_d == 0u) {
            diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                          "hexadecimal floating constant has no digits");
            return;
        }
        if (p >= len || (s[p] != 'p' && s[p] != 'P')) {
            diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                          "hexadecimal floating constant requires an exponent");
            return;
        }
        p++;
        if (p < len && (s[p] == '+' || s[p] == '-')) p++;
        uint32_t exp_d = 0u;
        while (p < len && is_digit_ch((unsigned char)s[p])) { exp_d++; p++; }
        if (exp_d == 0u) {
            diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                          "exponent has no digits");
            return;
        }
    } else {
        while (p < len && is_digit_ch((unsigned char)s[p])) { pre_d++; p++; }
        if (p < len && s[p] == '.') {
            p++;
            while (p < len && is_digit_ch((unsigned char)s[p])) { post_d++; p++; }
        }
        if (p < len && s[p] == '.') {
            diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                          "too many decimal points in number");
            return;
        }
        if (p < len && (s[p] == 'e' || s[p] == 'E')) {
            p++;
            if (p < len && (s[p] == '+' || s[p] == '-')) p++;
            uint32_t exp_d = 0u;
            while (p < len && is_digit_ch((unsigned char)s[p])) { exp_d++; p++; }
            if (exp_d == 0u) {
                diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                              "exponent has no digits");
                return;
            }
        }
    }
    if (p < len && s[p] == '.') {
        diag_emit_tok(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                      "too many decimal points in number");
        return;
    }
    diag_emit_tok_slice(diag.d_recs, diag.d_cnt, diag.cap, tu, DIAG_ERROR, DSTG_LEX, off, len,
                        "invalid suffix \"", s + p, len - p, "\" on floating constant");
}

__device__ __forceinline__ bool lex_valid_float_suffix(const char* s, uint32_t p, uint32_t len) {
    uint32_t rem = len - p;
    if (rem == 0u) return true;
    char c0 = s[p];
    if (rem == 1u) {
        return c0 == 'f' || c0 == 'F' || c0 == 'l' || c0 == 'L' ||
               c0 == 'i' || c0 == 'I' || c0 == 'j' || c0 == 'J';
    }
    char c1 = s[p + 1u];
    if (rem == 2u) {
        bool c0_fl = (c0 == 'f' || c0 == 'F' || c0 == 'l' || c0 == 'L');
        bool c1_fl = (c1 == 'f' || c1 == 'F' || c1 == 'l' || c1 == 'L');
        bool c0_ij = (c0 == 'i' || c0 == 'I' || c0 == 'j' || c0 == 'J');
        bool c1_ij = (c1 == 'i' || c1 == 'I' || c1 == 'j' || c1 == 'J');
        return (c0_fl && c1_ij) || (c0_ij && c1_fl);
    }
    // TS 18661 _Float32 / _Float64 / _Float128 / _Float32x / _Float64x suffixes (glibc headers)
    if (c0 == 'f' || c0 == 'F') {
        if (rem == 3u && ((c1 == '3' && s[p + 2u] == '2') || (c1 == '6' && s[p + 2u] == '4'))) return true;
        if (rem == 4u && ((c1 == '3' && s[p + 2u] == '2' && (s[p + 3u] == 'x' || s[p + 3u] == 'X')) ||
                          (c1 == '6' && s[p + 2u] == '4' && (s[p + 3u] == 'x' || s[p + 3u] == 'X')) ||
                          (c1 == '1' && s[p + 2u] == '2' && s[p + 3u] == '8'))) return true;
    }
    return false;
}

__device__ __forceinline__ bool lex_check_float_valid(
    const char* s, uint32_t len, bool is_hex, bool* out_has_sep = nullptr, bool* out_bad_sep = nullptr)
{
    uint32_t p = is_hex ? 2u : 0u;
    uint32_t pre_d = 0u, post_d = 0u;
    bool has_sep = false, bad_sep = false;
    auto scan_hex_run = [&](uint32_t& cnt) {
        bool prev_d = false;
        while (p < len) {
            if (is_xdigit_ch((unsigned char)s[p])) { cnt++; p++; prev_d = true; }
            else if (s[p] == '\'') {
                has_sep = true;
                if (!prev_d || p + 1u >= len || !is_xdigit_ch((unsigned char)s[p + 1u])) { bad_sep = true; return; }
                p++; prev_d = false;
            } else break;
        }
    };
    auto scan_dec_run = [&](uint32_t& cnt) {
        bool prev_d = false;
        while (p < len) {
            if (is_digit_ch((unsigned char)s[p])) { cnt++; p++; prev_d = true; }
            else if (s[p] == '\'') {
                has_sep = true;
                if (!prev_d || p + 1u >= len || !is_digit_ch((unsigned char)s[p + 1u])) { bad_sep = true; return; }
                p++; prev_d = false;
            } else break;
        }
    };
    if (is_hex) {
        scan_hex_run(pre_d);
        if (!bad_sep && p < len && s[p] == '.') { p++; scan_hex_run(post_d); }
        if (out_has_sep) *out_has_sep = has_sep;
        if (out_bad_sep) *out_bad_sep = bad_sep;
        if (bad_sep || pre_d + post_d == 0u) return false;
        if (p >= len || (s[p] != 'p' && s[p] != 'P')) return false;
        p++;
        if (p < len && (s[p] == '+' || s[p] == '-')) p++;
        uint32_t exp_d = 0u;
        scan_dec_run(exp_d);
        if (out_has_sep) *out_has_sep = has_sep;
        if (out_bad_sep) *out_bad_sep = bad_sep;
        if (bad_sep || exp_d == 0u) return false;
        return lex_valid_float_suffix(s, p, len);
    }
    scan_dec_run(pre_d);
    if (!bad_sep && p < len && s[p] == '.') { p++; scan_dec_run(post_d); }
    if (!bad_sep && p < len && (s[p] == 'e' || s[p] == 'E')) {
        p++;
        if (p < len && (s[p] == '+' || s[p] == '-')) p++;
        uint32_t exp_d = 0u;
        scan_dec_run(exp_d);
        if (bad_sep || exp_d == 0u) {
            if (out_has_sep) *out_has_sep = has_sep;
            if (out_bad_sep) *out_bad_sep = bad_sep;
            return false;
        }
    }
    if (out_has_sep) *out_has_sep = has_sep;
    if (out_bad_sep) *out_bad_sep = bad_sep;
    if (bad_sep) return false;
    return lex_valid_float_suffix(s, p, len);
}

__device__ __forceinline__ void parse_number_token(
    const char* s, uint32_t len, uint8_t& out_kind, uint64_t& out_val, uint16_t& out_flags,
    bool* out_invalid = nullptr, bool* out_has_sep = nullptr, bool* out_bad_sep = nullptr)
{
    bool is_float = false;
    bool is_hex = (len >= 2 && s[0] == '0' && (s[1] == 'x' || s[1] == 'X'));
    for (uint32_t i = 0; i < len; i++) {
        char c = s[i];
        if (c == '.') { is_float = true; break; }
        if (!is_hex && (c == 'e' || c == 'E')) { is_float = true; break; }
        if (is_hex && (c == 'p' || c == 'P')) { is_float = true; break; }
    }
    if (!is_float) {
        out_kind = TK_INT;
        uint16_t fl = is_hex ? TF_HEX : 0;
        uint64_t v = 0;
        uint32_t i = 0;
        bool bad = false;
        bool has_sep = false;
        bool bad_sep = false;
        if (is_hex) {
            i = 2;
            uint32_t dcnt = 0;
            bool prev_d = false;
            while (i < len) {
                if (is_xdigit_ch((unsigned char)s[i])) {
                    char c = s[i++];
                    uint64_t d = (c >= '0' && c <= '9') ? (c - '0') :
                                 (c >= 'a' && c <= 'f') ? (c - 'a' + 10) : (c - 'A' + 10);
                    v = (v << 4) | d;
                    dcnt++; prev_d = true;
                } else if (s[i] == '\'') {
                    has_sep = true;
                    if (!prev_d || i + 1u >= len || !is_xdigit_ch((unsigned char)s[i + 1u])) { bad = true; bad_sep = true; break; }
                    i++; prev_d = false;
                } else break;
            }
            if (dcnt == 0u) bad = true;
        } else if (len >= 2 && s[0] == '0' && (s[1] == 'b' || s[1] == 'B')) {
            fl |= TF_BINARY;
            i = 2;
            uint32_t dcnt = 0;
            bool prev_d = false;
            while (i < len) {
                if (s[i] == '0' || s[i] == '1') {
                    v = (v << 1) | (s[i++] - '0');
                    dcnt++; prev_d = true;
                } else if (s[i] == '\'') {
                    has_sep = true;
                    if (!prev_d || i + 1u >= len || (s[i + 1u] != '0' && s[i + 1u] != '1')) { bad = true; bad_sep = true; break; }
                    i++; prev_d = false;
                } else break;
            }
            if (dcnt == 0u) bad = true;
        } else if (s[0] == '0' && len > 1) {
            i = 1;
            bool prev_d = true;
            while (i < len) {
                if (s[i] >= '0' && s[i] <= '7') {
                    v = (v << 3) | (s[i++] - '0');
                    prev_d = true;
                } else if (s[i] == '\'') {
                    has_sep = true;
                    if (!prev_d || i + 1u >= len || s[i + 1u] < '0' || s[i + 1u] > '7') { bad = true; bad_sep = true; break; }
                    i++; prev_d = false;
                } else break;
            }
        } else {
            bool prev_d = false;
            while (i < len) {
                if (is_digit_ch((unsigned char)s[i])) {
                    v = v * 10ULL + (uint64_t)(s[i++] - '0');
                    prev_d = true;
                } else if (s[i] == '\'') {
                    has_sep = true;
                    if (!prev_d || i + 1u >= len || !is_digit_ch((unsigned char)s[i + 1u])) { bad = true; bad_sep = true; break; }
                    i++; prev_d = false;
                } else break;
            }
        }
        int ucnt = 0, lcnt = 0, wbcnt = 0;
        char lch = 0;
        bool saw_u_after_l = false;
        while (!bad && i < len) {
            char c = s[i++];
            if (c == 'u' || c == 'U') {
                fl |= TF_UNSIGNED;
                if (ucnt > 0) bad = true;
                if (lcnt > 0 || wbcnt > 0) saw_u_after_l = true;
                ucnt++;
            } else if (c == 'l' || c == 'L') {
                if (saw_u_after_l || wbcnt > 0 || lcnt >= 2 || (lcnt == 1 && lch != c)) bad = true;
                lch = c;
                lcnt++;
            } else if ((c == 'w' && i < len && s[i] == 'b') || (c == 'W' && i < len && s[i] == 'B')) {
                if (saw_u_after_l || lcnt > 0 || wbcnt > 0) bad = true;
                wbcnt++;
                i++;
            } else {
                if (c == '\'') bad_sep = true;
                bad = true;
                break;
            }
        }
        if (lcnt >= 2 || (wbcnt > 0 && v > 0x7fffffffULL)) fl |= TF_LLONG;
        else if (lcnt == 1) fl |= TF_LONG;
        out_val = v;
        out_flags = fl;
        if (out_invalid) *out_invalid = bad;
        if (out_has_sep) *out_has_sep = has_sep;
        if (out_bad_sep) *out_bad_sep = bad_sep;
    } else {
        out_kind = TK_FLOAT;
        parse_float_token(s, len, is_hex, out_val, out_flags);
        bool valid_fl = lex_check_float_valid(s, len, is_hex, out_has_sep, out_bad_sep);
        if (out_invalid) *out_invalid = !valid_fl;
    }
}

// ============================================================
// Safe-Boundary Chunk Tokenizer (handles exact C99 maximal-munch!)
// ============================================================
// Given chunk [cstart, cend) and entry DFA state `st_in` at `cstart`:
// Every chunk `cid > 0` skips ahead from `cstart` until it reaches the FIRST
// safe split point (a byte where DFA state is S_CODE and byte is whitespace or '\0' or ';',
// EXCEPT we check cleanly: a safe boundary is right after whitespace/newline/'\0' in S_CODE!).
// Chunk `cid` then scans from its snapped start up to the snapped start of chunk `cid+1`!
// That guarantees EVERY token (even one straddling a 256-byte chunk boundary, like a 500-byte string
// or a comment or `<<=` or `1.5e-3`) is owned by EXACTLY ONE chunk with ZERO duplication or splitting!

__device__ __forceinline__ uint32_t find_chunk_safe_start(
    const char* __restrict__ src, uint32_t n, uint32_t pos, uint8_t st)
{
    if (pos == 0) return 0;
    while (pos < n) {
        unsigned char c = (unsigned char)__ldg(&src[pos]);
        uint8_t next_st = dfa_apply(lex_dfa_trans_at(src, pos, c), st);
        if (st == S_CODE && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_SLASH && (lex_is_space(c) || c == '\0')) return pos;
        if (st == S_LCOM && c == '\n') return pos;
        if (st == S_BSTAR && c == '/') return pos + 1;
        st = next_st;
        pos++;
    }
    return n;
}

// 1-thread-per-token inline classifier (called inside the coalesced write-out loop while `src` is hot in L1!)
__device__ __forceinline__ void lex_classify_and_store_one(
    const char* __restrict__ src, uint32_t gidx,
    uint8_t k, uint16_t fl, uint32_t off, uint32_t len,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags)
{
    d_off[gidx] = off;
    d_len[gidx] = len;
    if (k == TK_IDENT) {
        const char* s = src + off;
        unsigned char c0 = (unsigned char)__ldg(&s[0]);
        uint64_t h = 14695981039346656037ULL;
        h ^= c0; h *= 1099511628211ULL;
        for (uint32_t q = 1; q < len; q++) {
            h ^= (unsigned char)__ldg(&s[q]); h *= 1099511628211ULL;
        }
        if (h == 0ULL) h = 1ULL;
        TokKind kw = classify_keyword_hash_fast(c0, h, len);
        d_kind[gidx]  = (uint8_t)kw;
        d_flags[gidx] = fl;
        if (kw == TK_IDENT) d_val[gidx] = h;
    } else if (k == TK_INT) {
        uint8_t nk = TK_INT;
        uint64_t nv = 0;
        uint16_t nf = 0;
        parse_number_token(src + off, len, nk, nv, nf);
        d_kind[gidx]  = nk;
        d_flags[gidx] = nf;
        d_val[gidx]   = nv;
    } else if (k == TK_CHAR) {
        const char* s = src + off;
        bool is_wide = (fl & TF_WIDE) != 0;
        uint32_t ci = is_wide ? 2u : 1u;
        uint32_t cend = (len > 0) ? (len - 1u) : 0u;
        uint64_t ch = 0;
        if (is_wide) {
            if (ci < cend) ch = (uint64_t)(uint32_t)decode_utf8_or_escape(s, ci, cend, true);
        } else {
            while (ci < cend) {
                int32_t cv = decode_utf8_or_escape(s, ci, cend, false);
                ch = (ch << 8) | (uint64_t)(cv & 0xFF);
            }
        }
        d_kind[gidx]  = TK_CHAR;
        d_flags[gidx] = fl;
        d_val[gidx]   = ch;
    } else {
        d_kind[gidx]  = k;
        d_flags[gidx] = fl;
    }
}

template <bool EMIT, bool SMEM_OUT = false>
__device__ __forceinline__ uint32_t tokenize_range(
    const char* __restrict__ src, uint32_t n,
    uint32_t p_start, uint32_t p_end,
    uint32_t out_base,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    uint32_t b_src_base = 0,
    uint32_t* s_ol = nullptr,
    uint16_t* s_kf = nullptr)
{
    uint32_t count = 0;
    uint32_t i = p_start;
    while (i < p_end) {
        unsigned char c = (unsigned char)__ldg(&src[i]);
        // 1. Skip whitespace runs in a tight inner loop (eliminates outer-loop redispatch on ~35% of bytes!)
        if (lex_is_space(c)) {
            i++;
            while (i < p_end && lex_is_space((unsigned char)__ldg(&src[i]))) i++;
            continue;
        }
        uint32_t tstart = i;
        uint8_t kind = TK_EOF;
        uint16_t flags = 0;

        // 2. Identifiers (~38% of tokens — checked BEFORE rare comments/strings/directives!)
        if (lex_is_id_s(c)) {
            bool is_lit = false;
            if ((c == 'L' || c == 'u' || c == 'U') && i + 1 < n) {
                unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
                if (c1 == '"' || c1 == '\'') {
                    flags = (c == 'L') ? TF_WIDE : (c == 'u') ? TF_CHAR16 : TF_CHAR32;
                    i++; c = c1; is_lit = true;
                } else if (c == 'u' && c1 == '8' && i + 2 < n) {
                    unsigned char c2 = (unsigned char)__ldg(&src[i + 2]);
                    if (c2 == '"' || c2 == '\'') {
                        flags = TF_UTF8; i += 2; c = c2; is_lit = true;
                    }
                }
            }
            if (!is_lit) {
                kind = TK_IDENT;
                i++;
                while (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
            } else {
                kind = (c == '"') ? TK_STR : TK_CHAR;
                i++;
                while (i < n) {
                    unsigned char cc = (unsigned char)__ldg(&src[i]);
                    if (cc == c || cc == '\n' || cc == '\0') { if (cc == c) i++; break; }
                    if (cc == '\\' && i + 1 < n && __ldg(&src[i + 1]) != '\n' && __ldg(&src[i + 1]) != '\0') i += 2;
                    else i++;
                }
            }
        } else if (c == '(' || c == ')' || c == ',' || c == ';' || c == '{' || c == '}' ||
                   c == '[' || c == ']' || c == ':' || c == '?' || c == '~') {
            // 3. Single-char punctuators (~40% of tokens!)
            i++;
            switch (c) {
                case '(': kind = TK_LPAREN; break;
                case ')': kind = TK_RPAREN; break;
                case ',': kind = TK_COMMA; break;
                case ';': kind = TK_SEMI; break;
                case '{': kind = TK_LBRACE; break;
                case '}': kind = TK_RBRACE; break;
                case '[': kind = TK_LBRACK; break;
                case ']': kind = TK_RBRACK; break;
                case ':': kind = TK_COLON; break;
                case '?': kind = TK_QUEST; break;
                default:  kind = TK_TILDE; break;
            }
        } else if (lex_is_digit(c) || (c == '.' && i + 1 < n && lex_is_digit((unsigned char)__ldg(&src[i + 1])))) {
            kind = TK_INT;
            unsigned char c1 = (i + 1 < n) ? (unsigned char)__ldg(&src[i + 1]) : 0;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                unsigned char nc = (unsigned char)__ldg(&src[i]);
                if (nc == '\'') {
                    i++;
                    if (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
                    continue;
                }
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) {
                            unsigned char sc = (unsigned char)__ldg(&src[i]);
                            if (sc == '+' || sc == '-') i++;
                        }
                        continue;
                    }
                    i++;
                } else {
                    break;
                }
            }
        } else if (c == '\0') {
            kind = TK_EOF;
            i++;
        } else if (c == '"' || c == '\'') {
            kind = (c == '"') ? TK_STR : TK_CHAR;
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)__ldg(&src[i]);
                if (cc == c || cc == '\n' || cc == '\0') { if (cc == c) i++; break; }
                if (cc == '\\' && i + 1 < n && __ldg(&src[i + 1]) != '\n' && __ldg(&src[i + 1]) != '\0') i += 2;
                else i++;
            }
        } else {
            // Comments, line markers, and multi-char operators
            if (c == '/' && i + 1 < n) {
                unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
                if (c1 == '/') {
                    i += 2;
                    while (i < n) { unsigned char cc = (unsigned char)__ldg(&src[i]); if (cc == '\n' || cc == '\0') break; i++; }
                    continue;
                }
                if (c1 == '*') {
                    i += 2;
                    while (i + 1 < n) {
                        unsigned char cc = (unsigned char)__ldg(&src[i]);
                        if (cc == '\0') break;
                        if (cc == '*' && __ldg(&src[i + 1]) == '/') { i += 2; break; }
                        i++;
                    }
                    continue;
                }
            }
            if (c == '#') {
                unsigned char prev = (i > 0) ? (unsigned char)__ldg(&src[i - 1]) : (unsigned char)'\0';
                if (prev == '\n' || prev == '\0') {
                    uint32_t j = i + 1;
                    while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                    bool is_pragma = (j + 6 <= n &&
                        src[j] == 'p' && src[j+1] == 'r' && src[j+2] == 'a' &&
                        src[j+3] == 'g' && src[j+4] == 'm' && src[j+5] == 'a' &&
                        (j + 6 == n || !lex_is_id_c((unsigned char)src[j + 6])));
                    if (!is_pragma) {
                        while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                        continue;
                    }
                }
            }
            i++;
            unsigned char c2 = (i < n) ? (unsigned char)__ldg(&src[i]) : 0;
            switch (c) {
                case '.':
                    if (c2 == '.' && i + 1 < n && __ldg(&src[i + 1]) == '.') { kind = TK_ELLIPSIS; i += 2; }
                    else kind = TK_DOT;
                    break;
                case '-':
                    if (c2 == '>') { kind = TK_ARROW; i++; }
                    else if (c2 == '-') { kind = TK_DEC; i++; }
                    else if (c2 == '=') { kind = TK_SUB_ASSIGN; i++; }
                    else kind = TK_MINUS;
                    break;
                case '+':
                    if (c2 == '+') { kind = TK_INC; i++; }
                    else if (c2 == '=') { kind = TK_ADD_ASSIGN; i++; }
                    else kind = TK_PLUS;
                    break;
                case '*':
                    if (c2 == '=') { kind = TK_MUL_ASSIGN; i++; }
                    else kind = TK_STAR;
                    break;
                case '/':
                    if (c2 == '=') { kind = TK_DIV_ASSIGN; i++; }
                    else kind = TK_SLASH;
                    break;
                case '%':
                    if (c2 == '=') { kind = TK_MOD_ASSIGN; i++; }
                    else kind = TK_PERCENT;
                    break;
                case '&':
                    if (c2 == '&') { kind = TK_LAND; i++; }
                    else if (c2 == '=') { kind = TK_AND_ASSIGN; i++; }
                    else kind = TK_AMP;
                    break;
                case '|':
                    if (c2 == '|') { kind = TK_LOR; i++; }
                    else if (c2 == '=') { kind = TK_OR_ASSIGN; i++; }
                    else kind = TK_PIPE;
                    break;
                case '^':
                    if (c2 == '=') { kind = TK_XOR_ASSIGN; i++; }
                    else kind = TK_CARET;
                    break;
                case '!':
                    if (c2 == '=') { kind = TK_NE; i++; }
                    else kind = TK_BANG;
                    break;
                case '=':
                    if (c2 == '=') { kind = TK_EQ; i++; }
                    else kind = TK_ASSIGN;
                    break;
                case '<':
                    if (c2 == '<') {
                        if (i + 1 < n && __ldg(&src[i + 1]) == '=') { kind = TK_SHL_ASSIGN; i += 2; }
                        else { kind = TK_SHL; i++; }
                    } else if (c2 == '=') { kind = TK_LE; i++; }
                    else kind = TK_LT;
                    break;
                case '>':
                    if (c2 == '>') {
                        if (i + 1 < n && __ldg(&src[i + 1]) == '=') { kind = TK_SHR_ASSIGN; i += 2; }
                        else { kind = TK_SHR; i++; }
                    } else if (c2 == '=') { kind = TK_GE; i++; }
                    else kind = TK_GT;
                    break;
                case '#':
                    if (c2 == '#') { kind = TK_HASHHASH; i++; }
                    else kind = TK_HASH;
                    break;
                default:
                    kind = TK_INVALID;
                    break;
            }
        }

        if constexpr (EMIT) {
            uint32_t idx = out_base + count;
            if constexpr (SMEM_OUT) {
                uint16_t fl_code = (flags == 0u) ? 0u :
                                   (flags == TF_WIDE) ? 1u :
                                   (flags == TF_UTF8) ? 2u :
                                   (flags == TF_CHAR16) ? 3u : 4u;
                s_ol[idx] = ((tstart - b_src_base) << 16) | ((i - tstart) & 0xFFFFu);
                s_kf[idx] = (uint16_t)kind | (uint16_t)(fl_code << 8);
            } else {
                d_kind[idx]  = kind;
                d_off[idx]   = tstart;
                d_len[idx]   = i - tstart;
                d_flags[idx] = flags;
            }
        }
        count++;
    }
    return count;
}

// Pass 1a: 256-thread/block (48 warps/SM, ZERO SMEM, ZERO __syncthreads()!)
__global__ void k_lex_find_starts(
    const char* __restrict__ src, uint32_t n,
    const uint64_t* __restrict__ chunk_prefix,
    uint32_t* __restrict__ chunk_starts,
    uint32_t num_chunks)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks) return;
    if (cid == 0) { chunk_starts[0] = 0; return; }
    uint8_t entry_st = dfa_apply(chunk_prefix[cid], S_CODE);
    chunk_starts[cid] = find_chunk_safe_start(src, n, cid * LEX_CHUNK, entry_st);
}

// Pass 1b: Dedicated ultra-lean token counter (48 warps/SM, 16 regs, ZERO SMEM, ZERO __syncthreads()!)
__global__ void k_lex_count_chunks(
    const char* __restrict__ src, uint32_t n,
    const uint32_t* __restrict__ chunk_starts,
    uint32_t* __restrict__ chunk_counts,
    uint32_t num_chunks)
{
    uint32_t cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_chunks) return;
    uint32_t s = chunk_starts[cid];
    uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
    if (s >= e) { chunk_counts[cid] = 0; return; }

    uint32_t count = 0;
    uint32_t i = s;
    while (i < e) {
        unsigned char c = (unsigned char)__ldg(&src[i]);
        if (lex_is_space(c)) {
            i++;
            while (i < e && lex_is_space((unsigned char)__ldg(&src[i]))) i++;
            continue;
        }
        if (lex_is_id_s(c)) {
            if ((c == 'L' || c == 'u' || c == 'U') && i + 1 < n) {
                unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
                unsigned char qch = 0;
                uint32_t qskip = 0;
                if (c1 == '"' || c1 == '\'') { qch = c1; qskip = 2u; }
                else if (c == 'u' && c1 == '8' && i + 2 < n) {
                    unsigned char c2 = (unsigned char)__ldg(&src[i + 2]);
                    if (c2 == '"' || c2 == '\'') { qch = c2; qskip = 3u; }
                }
                if (qch) {
                    i += qskip;
                    while (i < n) {
                        unsigned char cc = (unsigned char)__ldg(&src[i]);
                        if (cc == qch || cc == '\n' || cc == '\0') { if (cc == qch) i++; break; }
                        i += (cc == '\\' && i + 1 < n && __ldg(&src[i + 1]) != '\n' && __ldg(&src[i + 1]) != '\0') ? 2u : 1u;
                    }
                    count++; continue;
                }
            }
            i++;
            while (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
            count++; continue;
        }
        // 1-char punctuators: ( ) , ; : ? [ ] { } ~
        if (c == '(' || c == ')' || c == ',' || c == ';' || c == '{' || c == '}' ||
            c == '[' || c == ']' || c == ':' || c == '?' || c == '~' || c == '\0') {
            i++; count++; continue;
        }
        if (lex_is_digit(c) || (c == '.' && i + 1 < n && lex_is_digit((unsigned char)__ldg(&src[i + 1])))) {
            unsigned char c1 = (i + 1 < n) ? (unsigned char)__ldg(&src[i + 1]) : 0;
            bool hex = (c == '0' && (c1 == 'x' || c1 == 'X'));
            i++;
            while (i < n) {
                unsigned char nc = (unsigned char)__ldg(&src[i]);
                if (nc == '\'') {
                    i++;
                    if (i < n && lex_is_id_c((unsigned char)__ldg(&src[i]))) i++;
                    continue;
                }
                if (lex_is_id_c(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        i++;
                        if (i < n) { unsigned char sc = (unsigned char)__ldg(&src[i]); if (sc == '+' || sc == '-') i++; }
                        continue;
                    }
                    i++;
                } else break;
            }
            count++; continue;
        }
        if (c == '"' || c == '\'') {
            i++;
            while (i < n) {
                unsigned char cc = (unsigned char)__ldg(&src[i]);
                if (cc == c || cc == '\n' || cc == '\0') { if (cc == c) i++; break; }
                i += (cc == '\\' && i + 1 < n && __ldg(&src[i + 1]) != '\n' && __ldg(&src[i + 1]) != '\0') ? 2u : 1u;
            }
            count++; continue;
        }
        if (c == '/' && i + 1 < n) {
            unsigned char c1 = (unsigned char)__ldg(&src[i + 1]);
            if (c1 == '/') {
                i += 2;
                while (i < n) { unsigned char cc = (unsigned char)__ldg(&src[i]); if (cc == '\n' || cc == '\0') break; i++; }
                continue;
            }
            if (c1 == '*') {
                i += 2;
                while (i + 1 < n) {
                    unsigned char cc = (unsigned char)__ldg(&src[i]);
                    if (cc == '\0') break;
                    if (cc == '*' && __ldg(&src[i + 1]) == '/') { i += 2; break; }
                    i++;
                }
                continue;
            }
        }
        if (c == '#') {
            unsigned char prev = (i > 0) ? (unsigned char)__ldg(&src[i - 1]) : (unsigned char)'\0';
            if (prev == '\n' || prev == '\0') {
                uint32_t j = i + 1;
                while (j < n && (src[j] == ' ' || src[j] == '\t')) j++;
                bool is_pragma = (j + 6 <= n &&
                    src[j] == 'p' && src[j+1] == 'r' && src[j+2] == 'a' &&
                    src[j+3] == 'g' && src[j+4] == 'm' && src[j+5] == 'a' &&
                    (j + 6 == n || !lex_is_id_c((unsigned char)src[j + 6])));
                if (!is_pragma) {
                    while (i < n && src[i] != '\n' && src[i] != '\0') i++;
                    continue;
                }
            }
        }
        // Remaining multi-char operators (. - + * / % & | ^ ! = < > #)
        i++;
        unsigned char c2 = (i < n) ? (unsigned char)__ldg(&src[i]) : 0;
        if (c == '.') { if (c2 == '.' && i + 1 < n && __ldg(&src[i + 1]) == '.') i += 2; count++; }
        else if (c == '-') { if (c2 == '>' || c2 == '-' || c2 == '=') i++; count++; }
        else if (c == '+') { if (c2 == '+' || c2 == '=') i++; count++; }
        else if (c == '*' || c == '/' || c == '%' || c == '^' || c == '!' || c == '=') { if (c2 == '=') i++; count++; }
        else if (c == '&' || c == '|') { if (c2 == c || c2 == '=') i++; count++; }
        else if (c == '<' || c == '>') {
            if (c2 == c) { i += (i + 1 < n && __ldg(&src[i + 1]) == '=') ? 2u : 1u; }
            else if (c2 == '=') i++;
            count++;
        } else if (c == '#') { if (c2 == '#') i++; count++; }
        else { count++; } // stray byte -> TK_INVALID
    }
    chunk_counts[cid] = count;
}

// Single cold outlined handler for multi-char numbers, char literals, and diagnostic checks!
// Keeps fused k_lex_emit_chunks at 0 stack spills and 40 warps/SM!
__device__ __noinline__ void lex_classify_cold_ni(
    const char* __restrict__ src, uint32_t gidx,
    uint8_t k, uint16_t fl, uint32_t off, uint32_t len,
    uint8_t* __restrict__ d_kind,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    GpuDiagArena diag,
    uint32_t compile_flags);

// Inline fused classifier+writer called directly from k_lex_emit_chunks while src is hot in L1!
__device__ __forceinline__ void lex_fused_classify_store(
    const char* __restrict__ src, uint32_t gidx,
    uint8_t k, uint16_t fl, uint32_t off, uint32_t len,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    GpuDiagArena diag,
    uint32_t compile_flags,
    bool write_off_len)
{
    if (write_off_len) {
        d_off[gidx] = off;
        d_len[gidx] = len;
    }
    if (k == TK_IDENT) {
        const char* s = src + off;
        unsigned char c0 = (unsigned char)__ldg(&s[0]);
        uint64_t h = 14695981039346656037ULL;
        h ^= c0; h *= 1099511628211ULL;
        for (uint32_t q = 1; q < len; q++) {
            h ^= (unsigned char)__ldg(&s[q]); h *= 1099511628211ULL;
        }
        if (h == 0ULL) h = 1ULL;
        TokKind kw = classify_keyword_hash_fast(c0, h, len, compile_flags);
        d_kind[gidx]  = (uint8_t)kw;
        d_flags[gidx] = fl;
        if (kw == TK_IDENT) d_val[gidx] = h;
    } else if (k == TK_INT && len == 1u) {
        d_kind[gidx]  = TK_INT;
        d_flags[gidx] = 0u;
        d_val[gidx]   = (uint64_t)((unsigned char)__ldg(&src[off]) - (unsigned char)'0');
    } else if (k == TK_INT || k == TK_CHAR ||
               (diag.d_recs && (k == TK_STR || k == TK_INVALID))) {
        lex_classify_cold_ni(src, gidx, k, fl, off, len,
                             d_kind, d_val, d_flags, d_tus, num_tus, diag, compile_flags);
    } else {
        d_kind[gidx]  = k;
        d_flags[gidx] = fl;
    }
}

// Pass 2+3 FUSED: SMEM-coalesced emit + inline keyword/number/char classifier (40 warps/SM, 0 stack spills!)
__global__ __launch_bounds__(LEX_BLOCK, 10) void k_lex_emit_chunks(
    const char* __restrict__ src, uint32_t n,
    const uint32_t* __restrict__ chunk_starts,
    const uint32_t* __restrict__ chunk_offsets,
    uint32_t num_chunks,
    uint8_t* __restrict__ d_kind,
    uint32_t* __restrict__ d_off,
    uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    GpuDiagArena diag,
    uint32_t compile_flags)
{
    __shared__ uint32_t s_ol[LEX_SMEM_TOKS];
    __shared__ uint16_t s_kf[LEX_SMEM_TOKS];

    uint32_t cid0    = blockIdx.x * LEX_BLOCK;
    uint32_t cid_end = cid0 + LEX_BLOCK;
    if (cid_end > num_chunks) cid_end = num_chunks;
    if (cid0 >= num_chunks) return;

    uint32_t b_base_src = chunk_starts[cid0];
    uint32_t b_end_src  = (cid_end < num_chunks) ? chunk_starts[cid_end] : n;
    uint32_t b_base_tok = chunk_offsets[cid0];
    uint32_t b_toks     = chunk_offsets[cid_end] - b_base_tok;
    if (b_toks == 0) return;

    uint32_t cid = cid0 + threadIdx.x;
    bool use_smem_out = (b_toks <= LEX_SMEM_TOKS && b_end_src >= b_base_src && (b_end_src - b_base_src) < 65000u);

    if (use_smem_out) {
        if (cid < cid_end) {
            uint32_t s = chunk_starts[cid];
            uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
            if (s < e) {
                uint32_t lbase = chunk_offsets[cid] - b_base_tok;
                tokenize_range<true, true>(
                    src, n, s, e, lbase,
                    nullptr, nullptr, nullptr, nullptr, nullptr,
                    b_base_src, s_ol, s_kf);
            }
        }
        __syncthreads();
        for (uint32_t t = threadIdx.x; t < b_toks; t += LEX_BLOCK) {
            uint32_t gidx = b_base_tok + t;
            uint32_t ol   = s_ol[t];
            uint16_t kf   = s_kf[t];
            uint16_t fl_c = kf >> 8;
            uint8_t  k    = (uint8_t)(kf & 0xFFu);
            uint16_t fl   = (fl_c == 0u) ? 0u :
                            (fl_c == 1u) ? TF_WIDE :
                            (fl_c == 2u) ? TF_UTF8 :
                            (fl_c == 3u) ? TF_CHAR16 : TF_CHAR32;
            uint32_t off  = b_base_src + (ol >> 16);
            uint32_t len  = ol & 0xFFFFu;
            lex_fused_classify_store(
                src, gidx, k, fl, off, len,
                d_kind, d_off, d_len, d_val, d_flags,
                d_tus, num_tus, diag, compile_flags, true);
        }
    } else {
        if (cid < cid_end) {
            uint32_t s = chunk_starts[cid];
            uint32_t e = (cid + 1 < num_chunks) ? chunk_starts[cid + 1] : n;
            if (s < e) {
                tokenize_range<true, false>(src, n, s, e, chunk_offsets[cid], d_kind, d_off, d_len, nullptr, d_flags);
            }
        }
        __syncthreads();
        for (uint32_t t = threadIdx.x; t < b_toks; t += LEX_BLOCK) {
            uint32_t gidx = b_base_tok + t;
            uint8_t  k    = d_kind[gidx];
            if (k == TK_IDENT || k == TK_INT || k == TK_CHAR || k == TK_STR || k == TK_INVALID) {
                lex_fused_classify_store(
                    src, gidx, k, d_flags[gidx], d_off[gidx], d_len[gidx],
                    d_kind, d_off, d_len, d_val, d_flags,
                    d_tus, num_tus, diag, compile_flags, false);
            }
        }
    }
}

// Validate & decode \uXXXX / \UXXXXXXXX UCNs inside character literals (cold helper!)
__device__ __noinline__ uint64_t lex_decode_char_literal_ni(
    const char* s, uint32_t off, uint32_t len, uint16_t fl,
    GpuDiagArena diag, const TuDesc* d_tus, uint32_t num_tus)
{
    uint32_t q0 = (fl & TF_UTF8) ? 2u : ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) ? 1u : 0u);
    uint32_t i = q0 + 1u;
    uint32_t end = (len > 0u) ? (len - 1u) : 0u;
    bool is_unicode = (fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) != 0;
    bool is_utf8_ch = (fl & TF_UTF8) != 0;

    if (diag.d_recs) {
        uint32_t p = i;
        while (p < end) {
            if (s[p] == '\\' && p + 1u < end) {
                char ec = s[p + 1u];
                if (ec == 'u' || ec == 'U') {
                    uint32_t need = (ec == 'u') ? 4u : 8u;
                    p += 2u;
                    uint32_t got = 0u;
                    uint32_t cp = 0u;
                    while (got < need && p < end && is_xdigit_ch((unsigned char)s[p])) {
                        char d = s[p++];
                        uint32_t dv = (uint32_t)((d >= '0' && d <= '9') ? (d - '0') :
                                                 (d >= 'a' && d <= 'f') ? (d - 'a' + 10) : (d - 'A' + 10));
                        cp = (cp << 4) | dv;
                        got++;
                    }
                    if (got < need) {
                        lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "incomplete universal character name");
                        return 0ULL;
                    }
                    if ((cp >= 0xD800u && cp <= 0xDFFFu) || cp > 0x10FFFFu) {
                        lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "invalid universal character name");
                        return 0ULL;
                    }
                    if ((fl & TF_CHAR16) && cp > 0xFFFFu) {
                        lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "character too large for enclosing character literal type");
                        return 0ULL;
                    }
                    continue;
                }
                p += 2u; continue;
            }
            p++;
        }
    }

    uint64_t ch = 0;
    if (is_unicode) {
        if (i < end) ch = (uint64_t)(uint32_t)decode_utf8_or_escape(s, i, end, true);
        if (fl & TF_CHAR16) ch &= 0xFFFFULL;
    } else if (is_utf8_ch) {
        if (i < end) ch = (uint64_t)(uint32_t)(decode_utf8_or_escape(s, i, end, true) & 0xFF);
    } else {
        while (i < end) {
            int32_t c = decode_utf8_or_escape(s, i, end, false);
            ch = (ch << 8) | (uint64_t)(c & 0xFF);
        }
    }
    return ch;
}

__device__ __noinline__ void lex_classify_cold_ni(
    const char* __restrict__ src, uint32_t gidx,
    uint8_t k, uint16_t fl, uint32_t off, uint32_t len,
    uint8_t* __restrict__ d_kind,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    GpuDiagArena diag,
    uint32_t compile_flags)
{
    const char* s = src + off;
    if (k == TK_INT) {
        uint8_t nk = TK_INT;
        uint64_t nv = 0;
        uint16_t nf = 0;
        bool bad_num = false;
        bool has_sep = false;
        bool bad_sep = false;
        parse_number_token(s, len, nk, nv, nf,
                           diag.d_recs ? &bad_num : nullptr,
                           diag.d_recs ? &has_sep : nullptr,
                           diag.d_recs ? &bad_sep : nullptr);
        d_kind[gidx]  = nk;
        d_flags[gidx] = nf;
        d_val[gidx]   = nv;
        if (bad_num && diag.d_recs) {
            lex_emit_number_diag(diag, d_tus, num_tus, off, s, len, nk == TK_FLOAT, bad_sep);
        } else if (diag.d_recs && !cf_is_c23(compile_flags) && (compile_flags & CF_PEDANTIC_ERRORS)) {
            if (has_sep) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "digit separators are a C23 extension");
            } else if (nf & TF_BINARY) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "binary constants are a C23 extension");
            }
        }
    } else if (k == TK_CHAR) {
        d_kind[gidx]  = TK_CHAR;
        d_flags[gidx] = fl;
        uint32_t q0 = (fl & TF_UTF8) ? 2u : ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) ? 1u : 0u);
        if (diag.d_recs) {
            if (len < q0 + 2u || __ldg(&s[len - 1u]) != '\'') {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "missing terminating ''' character");
                d_val[gidx] = 0ULL;
                return;
            }
            if (len == q0 + 2u) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "empty character constant");
                d_val[gidx] = 0ULL;
                return;
            }
        }
        d_val[gidx] = lex_decode_char_literal_ni(s, off, len, fl, diag, d_tus, num_tus);
    } else if (k == TK_STR) {
        d_kind[gidx]  = TK_STR;
        d_flags[gidx] = fl;
        uint32_t q0 = (fl & TF_UTF8) ? 2u : ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) ? 1u : 0u);
        if (diag.d_recs && (len < q0 + 2u || __ldg(&s[len - 1u]) != '"')) {
            lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "missing terminating '\"' character");
        }
    } else if (k == TK_INVALID) {
        d_kind[gidx]  = TK_INVALID;
        d_flags[gidx] = fl;
        if (diag.d_recs && len > 0u) {
            lex_emit_stray_diag(diag, d_tus, num_tus, off, (unsigned char)__ldg(&s[0]));
        }
    }
}

// Pass 3: 48-warp/SM parallel classifier (skips 57% non-ident/int/char BEFORE reading d_off/d_len,
// 1-cycle single-digit int fast path, 1-cycle first-char keyword bitmask + conditional d_kind write!)
__global__ void k_lex_classify_tokens(
    const char* __restrict__ src,
    uint8_t* __restrict__ d_kind,
    const uint32_t* __restrict__ d_off,
    const uint32_t* __restrict__ d_len,
    uint64_t* __restrict__ d_val,
    uint16_t* __restrict__ d_flags,
    uint32_t total_tokens,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    GpuDiagArena diag,
    uint32_t compile_flags)
{
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total_tokens) return;

    uint8_t k = d_kind[tid];
    if (k != TK_IDENT && k != TK_INT && k != TK_CHAR && k != TK_STR && k != TK_INVALID) return;

    uint32_t off = d_off[tid];
    uint32_t len = d_len[tid];
    const char* s = src + off;

    if (k == TK_IDENT) {
        unsigned char c0 = (unsigned char)__ldg(&s[0]);
        uint64_t h = 14695981039346656037ULL;
        h ^= c0; h *= 1099511628211ULL;
        for (uint32_t q = 1; q < len; q++) {
            h ^= (unsigned char)__ldg(&s[q]); h *= 1099511628211ULL;
        }
        if (h == 0ULL) h = 1ULL;
        TokKind kw = classify_keyword_hash_fast(c0, h, len, compile_flags);
        if (kw != TK_IDENT) {
            d_kind[tid] = (uint8_t)kw;
        } else {
            d_val[tid] = h;
        }
    } else if (k == TK_INT) {
        if (len == 1u) {
            d_val[tid] = (uint64_t)((unsigned char)__ldg(&s[0]) - (unsigned char)'0');
            return;
        }
        uint8_t nk = TK_INT;
        uint64_t nv = 0;
        uint16_t nf = 0;
        bool bad_num = false;
        bool has_sep = false;
        bool bad_sep = false;
        parse_number_token(s, len, nk, nv, nf,
                           diag.d_recs ? &bad_num : nullptr,
                           diag.d_recs ? &has_sep : nullptr,
                           diag.d_recs ? &bad_sep : nullptr);
        if (nk != TK_INT) d_kind[tid] = nk;
        d_val[tid] = nv;
        if (nf != 0) d_flags[tid] = nf;
        if (bad_num && diag.d_recs) {
            lex_emit_number_diag(diag, d_tus, num_tus, off, s, len, nk == TK_FLOAT, bad_sep);
        } else if (diag.d_recs && !cf_is_c23(compile_flags) && (compile_flags & CF_PEDANTIC_ERRORS)) {
            if (has_sep) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "digit separators are a C23 extension");
            } else if (nf & TF_BINARY) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "binary constants are a C23 extension");
            }
        }
    } else if (k == TK_CHAR) {
        uint16_t fl = d_flags[tid];
        uint32_t q0 = (fl & TF_UTF8) ? 2u : ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) ? 1u : 0u);
        if (diag.d_recs) {
            if (len < q0 + 2u || __ldg(&s[len - 1u]) != '\'') {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "missing terminating ''' character");
                d_val[tid] = 0;
                return;
            }
            if (len == q0 + 2u) {
                lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "empty character constant");
                d_val[tid] = 0;
                return;
            }
        }
        d_val[tid] = lex_decode_char_literal_ni(s, off, len, fl, diag, d_tus, num_tus);
    } else if (k == TK_STR) {
        if (!diag.d_recs) return;
        uint16_t fl = d_flags[tid];
        uint32_t q0 = (fl & TF_UTF8) ? 2u : ((fl & (TF_WIDE | TF_CHAR16 | TF_CHAR32)) ? 1u : 0u);
        if (len < q0 + 2u || __ldg(&s[len - 1u]) != '"') {
            lex_emit_simple_diag(diag, d_tus, num_tus, off, len, "missing terminating '\"' character");
        }
    } else if (k == TK_INVALID) {
        if (diag.d_recs && len > 0u) {
            lex_emit_stray_diag(diag, d_tus, num_tus, off, (unsigned char)__ldg(&s[0]));
        }
    }
}

struct GpuLexCache {
    DevBuf chunk_trans, chunk_prefix, chunk_starts, chunk_counts, chunk_offsets, cub_tmp;
    cudaEvent_t e0 = nullptr, e1 = nullptr, e2 = nullptr;
    void init_events() {
        if (!e0) {
            CUDA_CHECK(cudaEventCreate(&e0));
            cudaFuncSetAttribute(k_dfa_chunk_reduce, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            gpu_prefer_max_l1(k_lex_find_starts);
            gpu_prefer_max_l1(k_lex_count_chunks);
            // 9.2KB SMEM -> 100KB SMEM carveout gives 10 blocks/SM * 4 warps = 40 warps/SM!
            cudaFuncSetAttribute(k_lex_emit_chunks, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
        if (!e2) CUDA_CHECK(cudaEventCreate(&e2));
    }
    void release_all() {
        chunk_trans.release(); chunk_prefix.release(); chunk_starts.release();
        chunk_counts.release(); chunk_offsets.release(); cub_tmp.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
        if (e2) { cudaEventDestroy(e2); e2 = nullptr; }
    }
};
static GpuLexCache g_lex_cache;
void lex_release_cache() { g_lex_cache.release_all(); }

// Host wrapper for Data-Parallel GPU Lexer (returns timing in ms)
void run_gpu_data_parallel_lexer(
    TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    double& out_dfa_ms, double& out_tok_ms,
    const GpuDiagArena* diag,
    uint32_t compile_flags)
{
    GpuLexCache& L = g_lex_cache;
    L.init_events();

    uint32_t n = ts.src_size;
    uint32_t num_chunks = (n + LEX_CHUNK - 1) / LEX_CHUNK;
    if (num_chunks == 0) num_chunks = 1;

    uint64_t* d_chunk_trans   = L.chunk_trans.ensure<uint64_t>(num_chunks);
    uint64_t* d_chunk_prefix  = L.chunk_prefix.ensure<uint64_t>(num_chunks);
    uint32_t* d_chunk_starts  = L.chunk_starts.ensure<uint32_t>(num_chunks);
    uint32_t* d_chunk_counts  = L.chunk_counts.ensure<uint32_t>(num_chunks + 1);
    uint32_t* d_chunk_offsets = L.chunk_offsets.ensure<uint32_t>(num_chunks + 1);

    // Query CUB temp storage sizes
    size_t temp_bytes_dfa = 0, temp_bytes_sum = 0;
    gpu_prim::dfa_exclusive_scan(nullptr, temp_bytes_dfa, d_chunk_trans, d_chunk_prefix, num_chunks);
    gpu_prim::exclusive_sum_u32(nullptr, temp_bytes_sum, d_chunk_counts, d_chunk_offsets, num_chunks + 1);
    size_t temp_bytes = (temp_bytes_dfa > temp_bytes_sum) ? temp_bytes_dfa : temp_bytes_sum;
    void* d_temp = L.cub_tmp.ensure<uint8_t>(temp_bytes + 16);

    uint32_t grid  = (num_chunks + 255) / 256;
    uint32_t bgrid = (num_chunks + LEX_BLOCK - 1) / LEX_BLOCK;

    CUDA_CHECK(cudaEventRecord(L.e0));
    // Stage 2a: Bank-conflict-free 4B-unpack 32B DFA Monoid Prefix Scan -> 48-warp safe-starts!
    k_dfa_chunk_reduce<<<bgrid, LEX_BLOCK>>>(ts.d_src, n, d_chunk_trans, num_chunks);
    gpu_prim::dfa_exclusive_scan(d_temp, temp_bytes_dfa, d_chunk_trans, d_chunk_prefix, num_chunks);
    k_lex_find_starts<<<grid, 256>>>(ts.d_src, n, d_chunk_prefix, d_chunk_starts, num_chunks);
    CUDA_CHECK(cudaEventRecord(L.e1));

    bool tr_lex = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t el_c = nullptr, el_s = nullptr, el_e = nullptr;
    if (tr_lex) { cudaEventCreate(&el_c); cudaEventCreate(&el_s); cudaEventCreate(&el_e); }

    // Stage 2b: Ultra-lean 48-warp Chunk Count -> Prefix Sum -> Fused SMEM-Coalesced Emit+Classify!
    k_lex_count_chunks<<<grid, 256>>>(ts.d_src, n, d_chunk_starts, d_chunk_counts, num_chunks);
    if (tr_lex) cudaEventRecord(el_c);
    CUDA_CHECK(cudaMemsetAsync(d_chunk_counts + num_chunks, 0, sizeof(uint32_t), 0));
    gpu_prim::exclusive_sum_u32(d_temp, temp_bytes_sum, d_chunk_counts, d_chunk_offsets, num_chunks + 1);
    if (tr_lex) cudaEventRecord(el_s);

    uint32_t total_tokens = 0;
    CUDA_CHECK(cudaMemcpy(&total_tokens, d_chunk_offsets + num_chunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    ts.total_tokens = total_tokens;

    if (total_tokens > ts.cap_tokens) {
        if (ts.d_kind) cudaFree(ts.d_kind);
        if (ts.d_off) cudaFree(ts.d_off);
        if (ts.d_len) cudaFree(ts.d_len);
        if (ts.d_val) cudaFree(ts.d_val);
        if (ts.d_flags) cudaFree(ts.d_flags);
        if (ts.d_match) cudaFree(ts.d_match);
        if (ts.d_depth) cudaFree(ts.d_depth);
        if (ts.d_line) cudaFree(ts.d_line);
        // Allocate 12.5% headroom so subsequent waves NEVER reallocate TokenStreamSoA!
        ts.cap_tokens = total_tokens + (total_tokens >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_kind,  sizeof(uint8_t)  * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_off,   sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_len,   sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_val,   sizeof(uint64_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_flags, sizeof(uint16_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_match, sizeof(uint32_t) * ts.cap_tokens));
        CUDA_CHECK(cudaMalloc(&ts.d_depth, sizeof(int32_t)  * ts.cap_tokens));
        ts.d_line = nullptr; // unused (saves ~400MB/wave on Linux!)
    }

    if (total_tokens > 0) {
        GpuDiagArena da = diag ? *diag : GpuDiagArena{};
        k_lex_emit_chunks<<<bgrid, LEX_BLOCK>>>(ts.d_src, n, d_chunk_starts, d_chunk_offsets, num_chunks,
                                                ts.d_kind, ts.d_off, ts.d_len, ts.d_val, ts.d_flags,
                                                d_tus, num_tus, da, compile_flags);
    }
    if (tr_lex) cudaEventRecord(el_e);
    CUDA_CHECK(cudaEventRecord(L.e2));
    CUDA_CHECK(cudaEventSynchronize(L.e2));

    float ms1 = 0, ms2 = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms1, L.e0, L.e1));
    CUDA_CHECK(cudaEventElapsedTime(&ms2, L.e1, L.e2));
    if (tr_lex) {
        float mc = 0, ms = 0, me = 0, mcl = 0;
        cudaEventElapsedTime(&mc, L.e1, el_c);
        cudaEventElapsedTime(&ms, el_c, el_s);
        cudaEventElapsedTime(&me, el_s, el_e);
        cudaEventElapsedTime(&mcl, el_e, L.e2);
        fprintf(stderr, "[TRACE-LEX] dfa=%.2fms | cnt=%.2fms | scan=%.2fms | emit+cls=%.2fms (chunks=%u toks=%u)\n",
                ms1, mc, ms, me + mcl, num_chunks, total_tokens);
        fflush(stderr);
        cudaEventDestroy(el_c); cudaEventDestroy(el_s); cudaEventDestroy(el_e);
    }
    out_dfa_ms = ms1;
    out_tok_ms = ms2;
}
