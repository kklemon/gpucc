#pragma once
#ifdef __CUDACC__
#include "core/dev_utils.cuh"
#else
#include "core/types.hpp"
#endif
#include "core/diag.hpp"
#include <cstdint>

static constexpr uint32_t PP_MAX_PARAMS     = 64;
static constexpr uint32_t PP_MAX_HIDESET    = 16;
static constexpr uint32_t PP_MAX_INC_DEPTH  = 32;
static constexpr uint32_t PP_MAX_IF_DEPTH   = 128;
static constexpr uint32_t PP_CHUNK_TARGET   = 4096;
static constexpr uint32_t PP_BLOOM_WORDS    = 4096;  // 16 KB = 131,072 bits per TU
static constexpr uint32_t PP_BLOOM_MASK     = (PP_BLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_GBLOOM_WORDS   = 16384; // 64 KB = 524,288 bits VFS-wide
static constexpr uint32_t PP_GBLOOM_MASK    = (PP_GBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_UBLOOM_WORDS   = 4096;  // 16 KB = 131,072 bits VFS-wide #undefs
static constexpr uint32_t PP_UBLOOM_MASK    = (PP_UBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t PP_HBLOOM_WORDS   = 8192;  // 32 KB = 262,144 bits heavy macros (<0.05% FP rate!)
static constexpr uint32_t PP_HBLOOM_MASK    = (PP_HBLOOM_WORDS * 32u) - 1u;
static constexpr uint32_t VFS_DFA_CHUNK     = 256;

enum DirKind : uint8_t {
    DIR_OTHER        = 0,
    DIR_DEFINE       = 1,
    DIR_UNDEF        = 2,
    DIR_INCLUDE      = 3,
    DIR_INCLUDE_NEXT = 4,
    DIR_IFDEF        = 5,
    DIR_IFNDEF       = 6,
    DIR_IF           = 7,
    DIR_IF_0         = 8,
    DIR_IF_1         = 9,
    DIR_ELIF         = 10,
    DIR_ELSE         = 11,
    DIR_ENDIF        = 12,
    DIR_PRAGMA_ONCE  = 13,
    DIR_ELIF_0       = 14,
    DIR_ELIF_1       = 15,
    DIR_ELIFDEF      = 16,
    DIR_ELIFNDEF     = 17,
    DIR_PRAGMA_PACK  = 18,
    DIR_LINE         = 19,
    DIR_PRAGMA_PUSH_MACRO = 20,
    DIR_PRAGMA_POP_MACRO  = 21,
    DIR_ERROR             = 22,
    DIR_WARNING           = 23
};

enum DirErrFlags : uint8_t {
    DIR_ERR_NONE            = 0,
    DIR_ERR_ELSE_AFTER_ELSE = 1 << 0,
    DIR_ERR_ELIF_AFTER_ELSE = 1 << 1,
    DIR_ERR_HAS_BAD_ELSE    = 1 << 2,
    DIR_ERR_DEFINE_BAD      = 1 << 3
};

enum GapFlags : uint8_t {
    GAP_WS_ONLY          = 1 << 0, // gap contains only whitespace/comments -> emit 0 chunks!
    GAP_RAW_COPY_SAFE    = 1 << 1, // no macro hits, no comments, no \\\n, no __LINE__/__FILE__/__COUNTER__
    GAP_UNBAL_OPEN_PAREN = 1 << 2, // gap has unclosed '(' (only then does Pass 1 need scan_paren_bal!)
    GAP_HAS_HEAVY        = 1 << 3, // gap references a heavy macro (pre-computed in k_vfs_classify_gaps!)
};

enum VmdFlags : uint8_t {
    VMD_EMPTY          = 1 << 0, // body_len == 0 (e.g. __user, __iomem, __rcu, av_cold)
    VMD_SIMPLE_LIT     = 1 << 1, // object-like, no #, no macro hits in body -> direct puts!
    VMD_HAS_HASH       = 1 << 2, // body contains '#' (stringify or ## token paste)
    VMD_FUNC_NO_RESCAN = 1 << 3, // function-like, no #, no non-param macro hits, no param(...) -> direct to out!
    VMD_PASTE_SUFFIX   = 1 << 4, // 1-param `P ## SFX` (e.g. UINT64_C(c) c ## UL) -> direct numeric paste!
    VMD_SIMPLE_INT     = 1 << 5, // object-like single (optionally parenthesized) integer literal -> direct #if eval!
    VMD_FUNC_CONST     = 1 << 6, // function-like, no #, no macros, uses ZERO params (e.g. __compiletime_assert, trace_*)!
    VMD_CALL_WRAPPER   = 1 << 7, // function-like body is strictly `CALLEE(...)` -> live-collapsible if CALLEE -> VMD_FUNC_CONST!
};

enum ChunkFlags : uint8_t {
    CHK_NORMAL        = 0,
    CHK_RAW_COPY_SAFE = 1 << 0,
    CHK_TMPL_BLOB     = 1 << 1,
    CHK_TU_END        = 1 << 2,
    CHK_CACHEABLE     = 1 << 3,
    CHK_HAS_CONT      = 1 << 4, // leader chunk whose macro/paren arg list continues across #if/#else/#endif
    CHK_CONT_PREV     = 1 << 5, // absorbed into preceding CHK_HAS_CONT leader (emits 0 bytes!)
    CHK_HEAVY         = 1 << 6, // contains heavy macro -> scheduled FIRST (LPT) in Pass 2!
};

struct VfsMacroParam {
    uint64_t hash;
    uint32_t off; // offset in d_vmd_text
    uint32_t len;
};

enum VmdIfKind : uint8_t {
    IFK_NONE         = 0,
    IFK_IS_ENABLED   = 1, // Linux kconfig.h IS_ENABLED(opt)
    IFK_IS_BUILTIN   = 2, // Linux kconfig.h IS_BUILTIN(opt)
    IFK_IS_MODULE    = 3, // Linux kconfig.h IS_MODULE(opt)
    IFK_IS_REACHABLE = 4, // Linux kconfig.h IS_REACHABLE(opt)
    IFK_GNUC_PREREQ  = 5, // glibc __GNUC_PREREQ(maj, min)
    IFK_PREFIX_PASTE = 6, // 1-param `PREFIX ## P0` (e.g. glibc __GLIBC_USE(F) -> __GLIBC_USE_ ## F)
    IFK_GLIBC_PREREQ = 7, // glibc __GLIBC_PREREQ(maj, min)
};

enum VmdExtraFlags : uint8_t {
    VMDX_NONE           = 0,
    VMDX_INT_UNSIGNED   = 1 << 0, // simple_int_val is unsigned
    VMDX_IS_LIT_ONE     = 1 << 1, // trimmed body is literally "1" (for Linux kconfig IS_ENABLED/IS_BUILTIN)
    VMDX_FUNC_CONST_INT = 1 << 2, // VMD_FUNC_CONST whose body is a simple integer literal (simple_int_val valid!)
    VMDX_SINGLE_IDENT   = 1 << 3, // object-like macro whose trimmed body is a single identifier (alias candidate!)
    VMDX_PAREN_ARG      = 1 << 4, // VMD_FUNC_NO_RESCAN whose trimmed body is literally `param_k` or `(param_k)`!
    VMDX_SIMPLE_PASTE   = 1 << 5, // 1-param single `PFX##P` or `P##SFX` template with no other macros -> direct emit!
    VMDX_ERR_PASTE_EDGE = 1 << 6, // invalid '##' at start or end of macro replacement list
    VMDX_ERR_DUP_PARAM  = 1 << 7, // duplicate macro parameter name in #define parameter list
};

// Pre-compiled template segment for VMD_FUNC_NO_RESCAN macros (crushes gf128mul.c / xpmdec.c 5x-10x!)
struct VfsNrSeg {
    uint16_t lit_off;
    uint16_t lit_len;
    int16_t  param_idx; // -1 if trailing literal only
    uint16_t _pad;
};

// Shared immutable macro definition parsed ONCE across entire VFS!
struct VfsMacroDef {
    uint64_t name_hash;
    int64_t  simple_int_val; // pre-parsed integer value for VMD_SIMPLE_INT / VMDX_FUNC_CONST_INT
    uint32_t name_off;       // offset in d_vmd_text
    uint32_t name_len;
    uint32_t body_off;       // offset in d_vmd_text
    uint32_t body_len;
    uint32_t param_start;    // index in d_vmd_params
    uint32_t nr_seg_off;     // index in d_nr_segs (valid when nr_seg_cnt > 0)
    uint16_t nr_seg_cnt;     // number of VfsNrSeg segments for VMD_FUNC_NO_RESCAN
    int16_t  num_params;     // -1 = object-like, >=0 = function-like
    uint8_t  is_variadic;
    uint8_t  has_named_va;
    uint8_t  flags;          // VmdFlags
    uint8_t  paste_sfx_off;
    uint8_t  paste_sfx_len;
    uint8_t  if_kind;        // VmdIfKind
    uint8_t  extra_flags;    // VmdExtraFlags
    uint8_t  _pad_vmd;
};

// Pre-compiled 16-byte #if/#elif bytecode instruction (built ONCE in Pass 0 across 82 SMs!)
enum IfBcOp : uint8_t {
    IBC_END            = 0,
    IBC_PUSH_INT       = 1,  // val = int64_t, flags&1 = is_u
    IBC_PUSH_DEFINED   = 2,  // val = hash, aux = vfs.d_data off, len = ident len, flags&1 = negated (!defined)
    IBC_PUSH_IDENT     = 3,  // val = hash, aux = vfs.d_data off, len = ident len
    IBC_CALL_GNUC_PRQ  = 4,  // val = (maj<<16)|min
    IBC_CALL_KCFG      = 5,  // flags = if_kind (1..4), val = hash(OPT), aux = off(OPT), len = len(OPT); next inst = hash(OPT_MODULE)
    IBC_ARG_HASH2      = 6,  // companion slot for IBC_CALL_KCFG: val = hash(OPT_MODULE)
    IBC_CALL_PFX_PASTE = 7,  // __GLIBC_USE(F): val = hash("__GLIBC_USE_"+F), aux = off(F), len = len(F)
    IBC_CALL_UNDEF_CHK = 8,  // ID(...): val = hash(ID), aux = off(ID), len = len(ID) -> 0 if undef, simple_int if VMDX_FUNC_CONST_INT
    IBC_UNARY          = 9,  // flags: 0=+, 1=-, 2=~, 3=!
    IBC_BINOP          = 10, // flags = PpIfOp (IOP_BOR..IOP_MOD)
    IBC_JZ_KEEP        = 11, // short-circuit &&: if top==0 -> top=0, pc=aux; else pop
    IBC_JNZ_KEEP       = 12, // short-circuit ||: if top!=0 -> top=1, pc=aux; else pop
    IBC_TO_BOOL        = 13, // top = (top != 0) ? 1 : 0
    IBC_TERN_JZ        = 14, // pop cond; if cond==0 -> pc=aux
    IBC_JMP            = 15, // pc=aux
    IBC_CALL_HAS_PRED  = 16, // __has_{builtin,attribute,c_attribute}(ID): flags&1 = const res, val = hash(ID), aux = off(ID), len = len(ID)
};

enum PpIfOp : uint8_t {
    IOP_LPAREN = 0,
    IOP_TERN_Q = 1, IOP_TERN_C = 2,
    IOP_LOR    = 3, IOP_LAND   = 4,
    IOP_BOR    = 5, IOP_BXOR   = 6, IOP_BAND = 7,
    IOP_EQ     = 8, IOP_NE     = 9,
    IOP_LT     = 10, IOP_LE    = 11, IOP_GT  = 12, IOP_GE = 13,
    IOP_SHL    = 14, IOP_SHR   = 15,
    IOP_ADD    = 16, IOP_SUB   = 17,
    IOP_MUL    = 18, IOP_DIV   = 19, IOP_MOD = 20,
    IOP_UPLUS  = 21, IOP_UMINUS = 22, IOP_UBNOT = 23, IOP_ULNOT = 24
};

struct alignas(16) IfBcInst {
    uint64_t val;
    uint32_t aux;
    uint16_t len;
    uint8_t  op;
    uint8_t  flags;
};

static constexpr uint16_t PP_HASH_EMPTY = 0xFFFFu;

// Compact 16-byte per-TU epoch-stamped macro version (separate-chained + 16-bit hash tag!)
struct PpMacroVer {
    uint32_t def_id;      // index in d_vmd_defs
    uint32_t def_epoch;
    uint32_t undef_epoch; // UINT32_MAX while active
    uint16_t next;        // next entry in hash bucket (PP_HASH_EMPTY = end)
    uint16_t tag16;       // (uint16_t)(name_hash >> 32) -> 99.998% collision reject without reading sh.defs!
};

struct PpChunk {
    uint32_t tu_id;
    int32_t  file_id;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t epoch;
    uint32_t flags;       // ChunkFlags
    uint32_t dir_id;      // VfsDirEntry index for d_dir_cache, or UINT32_MAX if uncacheable
};

static constexpr uint32_t PP_MAX_CACHE_DEPS = 256;

struct HdrCacheMeta {
    uint32_t out_off;
    uint32_t out_len;
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint16_t _pad;
};

struct HdrCacheDep {
    uint64_t hash;
    uint32_t def_id;      // active VfsMacroDef id, or UINT32_MAX if undefined
    uint32_t _pad;
};

struct PpHdrCacheDev {
    uint32_t*       state;        // [num_buckets * 2]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    HdrCacheMeta*   meta;         // [num_buckets * 2]
    HdrCacheDep*    deps;         // [deps_cap]
    uint32_t*       deps_bump;
    uint32_t        deps_cap;
    char*           buf;          // [buf_cap]
    uint32_t*       buf_bump;
    uint32_t        buf_cap;
    const uint32_t* global_bloom; // VFS-wide macro Bloom filter
    uint32_t        bucket_mask;  // num_buckets - 1 (power of 2)
    int32_t         hdr_off_bias; // subtract from c.src_off when c.file_id > 0 to get base hcache key
    uint32_t        skip_fid0;    // 1 when fid == 0 changed incrementally -> bypass hcache for fid == 0
};

struct PpDepLog {
    uint64_t hash[PP_MAX_CACHE_DEPS];
    uint32_t def_id[PP_MAX_CACHE_DEPS];
    uint16_t htab[512]; // open-addressed O(1) index into hash[] (0xFFFF = empty)
    uint32_t cnt;
    bool     overflow;

#ifdef __CUDACC__
    __device__ __forceinline__ void reset() {
        cnt = 0;
        overflow = false;
        uint32_t* p32 = (uint32_t*)htab;
        for (uint32_t i = 0; i < 256; i++) p32[i] = 0xFFFFFFFFu;
    }

    __device__ __forceinline__ void record(uint64_t h, uint32_t did) {
        if (overflow) return;
        uint32_t slot = (uint32_t)(h ^ (h >> 17)) & 511u;
        for (uint32_t p = 0; p < 512u; p++) {
            uint16_t idx = htab[(slot + p) & 511u];
            if (idx == 0xFFFFu) {
                if (cnt < PP_MAX_CACHE_DEPS) {
                    htab[(slot + p) & 511u] = (uint16_t)cnt;
                    hash[cnt] = h;
                    def_id[cnt] = did;
                    cnt++;
                } else {
                    overflow = true;
                }
                return;
            }
            if (hash[idx] == h) {
                if (def_id[idx] != did) overflow = true;
                return;
            }
        }
        overflow = true;
    }
#endif
};

struct PpTuState {
    uint16_t*   hash_head;
    uint32_t    hash_cap;
    PpMacroVer* macros;
    uint32_t    num_macros;
    uint32_t    max_macros;
    uint32_t*   bloom;       // [PP_BLOOM_WORDS] = 16 KB per TU
    uint32_t*   pragma_once;
    uint32_t    epoch;
    int32_t     err_code;
};

// ftlc-style Per-Header Pass-1 Macro-Batch Replay Log (16B uint4 actions, persists across waves!)
enum PpP1ActKind : uint8_t {
    P1ACT_DEF         = 0,
    P1ACT_UNDEF       = 1,
    P1ACT_INC         = 2,
    P1ACT_CHUNK       = 3,
    P1ACT_PRAGMA_PACK = 4,
    P1ACT_SET_FID     = 5,
};

struct alignas(16) PpP1Act {
    uint64_t w0; // DEF: name_hash | UNDEF: arg_hash | INC: target_fid | CHUNK/PACK: (src_len<<32)|src_off
    uint32_t w1; // DEF: def_id    | UNDEF: arg_off  | INC: 0          | CHUNK: dir_id | PACK: 0
    uint32_t w2; // bits 0..23: line_start/arg_len | bits 24..27: cflags | bits 28..31: PpP1ActKind
};

struct PpP1HdrMeta {
    uint32_t act_off;
    uint32_t act_cnt;
    uint32_t dep_off;
    uint32_t dep_cnt;
};

struct PpP1HdrCache {
    uint32_t*     state;    // [num_files]: 0=empty, 1=recording, 2=ready, 3=uncacheable
    PpP1HdrMeta*  meta;     // [num_files]
    PpP1Act*      acts;     // [acts_cap]
    HdrCacheDep*  deps;     // [deps_cap]
    uint32_t*     bumps;    // [0]=act_bump, [1]=dep_bump, [2]=replay_hits, [3]=fills
    uint32_t      acts_cap;
    uint32_t      deps_cap;
};

// Dep-verified per-directive #if/#elif fallback memoization cache (eliminates repeated slow #if fallbacks!)
struct PpIfFbMeta {
    uint32_t dep_off;
    uint16_t dep_cnt;
    uint8_t  res_bool;
    uint8_t  _pad;
};

struct PpIfFbCache {
    uint32_t*    state;    // [total_dirs]: 0=empty, 1=filling, 2=ready, 3=uncacheable
    PpIfFbMeta*  meta;     // [total_dirs]
    HdrCacheDep* deps;     // [deps_cap]
    uint32_t*    dep_bump;
    uint32_t     deps_cap;
    const uint32_t* global_bloom;
};

struct PpVFileEntry {
    uint32_t off;
    uint32_t len;
};

struct PpMacroPushEntry {
    uint64_t name_hash;
    uint32_t def_id;   // UINT32_MAX if macro was undefined when pushed
    uint32_t name_len;
};

struct PpVfsShared {
    const VfsMacroDef*   defs;
    const VfsMacroParam* params;
    const char*          text;
    const char*          tmpl_pp_buf;
    uint32_t             tmpl_pp_len;
    const IfBcInst*      if_bc;
    const VfsNrSeg*      nr_segs;
    PpVFileEntry*        vfiles;
    char*                vfile_text;
    uint32_t*            vfile_bumps; // [0]=vfile_cnt, [1]=text_used
    uint32_t             vfile_cap;
    uint32_t             vfile_text_cap;
    GpuDiagArena         diag;
    uint32_t             compile_flags;
};

// Enriched VFS Directive Entry (built ONCE in Pass 0!)
struct VfsDirEntry {
    uint32_t global_start;
    uint32_t global_hash;
    uint32_t global_end;
    uint32_t global_nl;
    uint32_t end_global_nl;
    uint64_t arg_hash;      // pre-hashed ident for IFDEF/IFNDEF/UNDEF
    uint32_t arg_off;       // offset in vfs.d_data (for IFDEF/IFNDEF/UNDEF)
    uint32_t arg_len;
    int32_t  resolved_fid;  // >=0 resolved include, -1 missing, -2 computed macro include
    uint32_t alt_dir_idx;   // O(1) jump to matching #elif/#else/#endif on false branch
    uint32_t endif_dir_idx; // O(1) jump to matching #endif when skipping taken branch
    uint32_t macro_def_id;  // index into d_vmd_defs for DIR_DEFINE
    uint8_t  kind;          // DirKind
    uint8_t  gap_flags;     // GapFlags for gap preceding this directive
    uint8_t  _pad[2];
};

// Lock-free per-thread bump-stack scratchpad in VRAM
struct PpScratch {
    char*    base;
    uint32_t pos;
    uint32_t cap;

#ifdef __CUDACC__
    __device__ __forceinline__ uint32_t mark() const { return pos; }
    __device__ __forceinline__ void restore(uint32_t m) { pos = m; }
    __device__ __forceinline__ char* alloc(uint32_t bytes, uint32_t& out_cap) {
        pos = (pos + 7u) & ~7u;
        uint32_t rem = (pos < cap) ? (cap - pos) : 0;
        uint32_t take = (bytes < rem) ? bytes : rem;
        char* ptr = base + pos;
        pos += (take + 7u) & ~7u;
        out_cap = take;
        return ptr;
    }
#endif
};

static constexpr uint32_t PP_CCACHE_SIZE     = 128;
static constexpr uint32_t PP_CCACHE_MASK     = 127;
static constexpr uint32_t PP_CCACHE_TEXT_CAP = 32768;

struct PpCallCacheEntry {
    uint64_t h1;
    uint64_t h2;
    uint64_t exp_bloom[4]; // 256-bit 2-hash bloom of macro `mid`s expanded inside call (<6% FP at 50 macros, 32B!)
    uint32_t def_id;
    uint32_t arg_len;      // UINT32_MAX for object-like macros
    uint32_t out_off;      // bit 31 = 1 -> root_out_buf + (out_off & 0x7FFFFFFF), bit 31 = 0 -> cc_text + out_off
    uint32_t out_len;
    uint32_t tag;          // chunk sequence counter -> O(1) invalidation between chunks!
    uint32_t _pad;
};

struct PpCallCache {
    PpCallCacheEntry entries[PP_CCACHE_SIZE];
    uint32_t         seq;
    uint32_t         text_pos;
};


struct PpIncFrame {
    int32_t  file_id;
    uint32_t data_off;
    uint32_t len;
    uint32_t pos;
    uint32_t line;
    uint32_t dir_idx;
    uint32_t dir_end;
    uint32_t base_nl;
    uint32_t act_idx; // non-zero act_end => ftlc-style Pass-1 header replay frame!
    uint32_t act_end;
    int32_t  line_bias; // virtual line offset set by #line directive
    int32_t  vfile_id;  // -1 = real VFS file_id, >=0 = index into sh.vfiles
    uint32_t entry_if_sp; // if_sp upon entering this file (prevents cross-file #endif/#else)
};

struct VfsSubChunk {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t line_start;
    uint32_t flags; // CHK_NORMAL or CHK_RAW_COPY_SAFE
};

struct GiantTileDesc {
    uint32_t gi;
    uint32_t gid;
    uint32_t tidx;
    uint32_t ts;
    uint32_t te;
};

struct GiantTileScan {
    int      uc;
    int      uo;
    uint32_t flags; // bit0=has_heavy, bit1=not_raw, bit2=dfa_bad
};

struct GiantGapMeta {
    uint32_t gs;
    uint32_t ge;
    uint32_t line0;
    uint32_t fbase;
    uint32_t target;
    uint32_t flags; // bit0=all_raw, bit1=has_heavy, bit2=dfa_bad
};

static constexpr uint32_t PP_GIANT_TILE_BYTES = 32768u;
static constexpr uint32_t PP_MAX_TILE_CUTS    = 512u;

static constexpr uint32_t STAGE_TAG_VFS    = 0x80000000u;
static constexpr uint32_t STAGE_TAG_HCACHE = 0xA0000000u;
static constexpr uint32_t STAGE_TAG_TMPL   = 0xC0000000u;

struct PpTile {
    uint32_t tu_id;
    uint32_t chunk_start;
    uint32_t chunk_end;
};

#ifdef __CUDACC__

__device__ __forceinline__ uint32_t hc_bucket_of(uint32_t src_off, uint32_t src_len, uint32_t mask) {
    uint64_t k = ((uint64_t)src_off << 24) ^ ((uint64_t)src_len * 0x9e3779b97f4a7c15ULL);
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return (uint32_t)k & mask;
}

__device__ __forceinline__ uint32_t ld_acquire_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ void st_release_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v));
}

__device__ __forceinline__ void bloom_set(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    bloom[b1 >> 5] |= (1u << (b1 & 31));
    bloom[b2 >> 5] |= (1u << (b2 & 31));
}

__device__ __forceinline__ void bloom_set_atomic(uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    atomicOr(&bloom[b1 >> 5], 1u << (b1 & 31));
    atomicOr(&bloom[b2 >> 5], 1u << (b2 & 31));
}

__device__ __forceinline__ bool bloom_test(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((bloom[b1 >> 5] >> (b1 & 31)) & 1u) && ((bloom[b2 >> 5] >> (b2 & 31)) & 1u);
}

__device__ __forceinline__ bool bloom_test_ldg(const uint32_t* bloom, uint32_t mask, uint64_t h) {
    uint32_t b1 = (uint32_t)h & mask;
    uint32_t b2 = (uint32_t)(h >> 32) & mask;
    return ((__ldg(&bloom[b1 >> 5]) >> (b1 & 31)) & 1u) && ((__ldg(&bloom[b2 >> 5]) >> (b2 & 31)) & 1u);
}

__device__ __forceinline__ bool pp_is_cond_dir(uint8_t dk) {
    return (dk >= DIR_IFDEF && dk <= DIR_ENDIF) || (dk >= DIR_ELIF_0 && dk <= DIR_ELIFNDEF);
}

// True if s[pos] == '\'' is a C23 digit separator (follows an ident/digit char other than L/u/U/u8 prefix),
// rather than a character literal opener.
__device__ __forceinline__ bool pp_is_digit_sep_quote(const char* s, uint32_t pos, uint32_t base = 0u) {
    if (pos <= base) return false;
    unsigned char p1 = (unsigned char)s[pos - 1u];
    if (!is_ident_cont_ch(p1)) return false;
    if (p1 == 'L' || p1 == 'u' || p1 == 'U') {
        if (pos <= base + 1u || !is_ident_cont_ch((unsigned char)s[pos - 2u])) return false;
    } else if (p1 == '8' && pos >= base + 2u && s[pos - 2u] == 'u') {
        if (pos <= base + 2u || !is_ident_cont_ch((unsigned char)s[pos - 3u])) return false;
    }
    return true;
}

// Context-aware DFA transition for '\'' that keeps S_CODE/S_SLASH in S_CODE on digit separators
// while still closing S_CHR -> S_CODE inside character literals like 'a' or '1'!
__device__ __forceinline__ uint64_t pp_dfa_trans_at(const char* data, uint32_t pos, unsigned char c) {
    if (c == '\'' && pp_is_digit_sep_quote(data, pos, 0u)) {
        return dfa_pack(S_CODE, S_LCOM, S_BCOM, S_STR, S_STR, S_CODE, S_CHR, S_CODE, S_BCOM);
    }
    return dfa_char_trans(c);
}

__device__ __forceinline__ uint32_t pp_line_splice_len(const char* s, uint32_t i, uint32_t n) {
    if (s[i] != '\\') return 0u;
    if (i + 1u < n && s[i + 1u] == '\n') return 2u;
    if (i + 2u < n && s[i + 1u] == '\r' && s[i + 2u] == '\n') return 3u;
    return 0u;
}

// Returns true if (id, ilen) is a C99/C11/C23 char/string literal encoding prefix
// immediately followed (with no whitespace) by quote character q ('\'' or '"').
__device__ __forceinline__ bool pp_is_lit_prefix_for_quote(const char* id, uint32_t ilen, char q) {
    if (q != '\'' && q != '"') return false;
    if (ilen == 1u) {
        char c0 = id[0];
        return c0 == 'L' || c0 == 'u' || c0 == 'U';
    }
    if (ilen == 2u) {
        return id[0] == 'u' && id[1] == '8';
    }
    return false;
}

// Returns true if adjacent characters p and n would fuse into a single C99 pp-token
__device__ __forceinline__ bool pp_tokens_would_fuse(unsigned char p, unsigned char n) {
    if (p <= ' ' || n <= ' ') return false;
    if ((is_ident_cont_ch(p) || p == '.') && (is_ident_cont_ch(n) || n == '.')) return true;
    if ((p == 'e' || p == 'E' || p == 'p' || p == 'P') && (n == '+' || n == '-')) return true;
    if ((p == 'L' || p == 'u' || p == 'U' || p == '8') && (n == '"' || n == '\'')) return true;
    if (n == '=') {
        return p == '+' || p == '-' || p == '*' || p == '/' || p == '%' ||
               p == '&' || p == '|' || p == '^' || p == '!' || p == '=' ||
               p == '<' || p == '>';
    }
    switch (p) {
        case '+': return n == '+';
        case '-': return n == '-' || n == '>';
        case '<': return n == '<' || n == ':' || n == '%';
        case '>': return n == '>';
        case '&': return n == '&';
        case '|': return n == '|';
        case '/': return n == '/' || n == '*';
        case '#': return n == '#';
        case ':': return n == '>';
        case '%': return n == '>' || n == ':';
        default:  return false;
    }
}

// ============================================================
// VFS Path Normalization & Lookup

inline __device__ __noinline__ void pp_strip_comments_and_splice(
    const char* src, uint32_t slen, char* dst, uint32_t dcap, uint32_t& out_len, bool collapse_ws = false)
{
    uint32_t o = 0, i = 0;
    bool prev_ws = false;
    while (i < slen && o + 1 < dcap) {
        uint32_t spl = pp_line_splice_len(src, i, slen);
        if (spl) { i += spl; continue; }
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '/') break;
        if (src[i] == '/' && i + 1 < slen && src[i + 1] == '*') {
            i += 2;
            if (!collapse_ws || !prev_ws) { dst[o++] = ' '; prev_ws = true; }
            while (i + 1 < slen && !(src[i] == '*' && src[i + 1] == '/')) i++;
            if (i + 1 < slen) i += 2;
            continue;
        }
        if (src[i] == '"' || (src[i] == '\'' && !pp_is_digit_sep_quote(src, i, 0u))) {
            prev_ws = false;
            char q = src[i]; dst[o++] = src[i++];
            while (i < slen && src[i] != q && o + 2 < dcap) {
                uint32_t qspl = pp_line_splice_len(src, i, slen);
                if (qspl) { i += qspl; continue; }
                if (src[i] == '\\' && i + 1 < slen) { dst[o++] = src[i++]; dst[o++] = src[i++]; }
                else dst[o++] = src[i++];
            }
            if (i < slen && o + 1 < dcap) dst[o++] = src[i++];
            continue;
        }
        char ch = src[i++];
        if (collapse_ws && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n')) {
            if (!prev_ws) { dst[o++] = ' '; prev_ws = true; }
            continue;
        }
        prev_ws = false;
        dst[o++] = ch;
    }
    while (o > 0 && (dst[o - 1] == ' ' || dst[o - 1] == '\t' || dst[o - 1] == '\n' || dst[o - 1] == '\r')) o--;
    out_len = o;
}

__device__ __forceinline__ bool pp_is_special_builtin(const char* s, uint32_t ilen) {
    if (ilen < 8u || s[0] != '_' || s[1] != '_') return false;
    if (ilen == 8u)  return dev_streq_cstr(s, 8, "__LINE__") || dev_streq_cstr(s, 8, "__FILE__");
    if (ilen == 11u) return dev_streq_cstr(s, 11, "__COUNTER__");
    if (ilen == 14u) return dev_streq_cstr(s, 14, "__GPUCC_STEM__");
    return false;
}

#endif // __CUDACC__
