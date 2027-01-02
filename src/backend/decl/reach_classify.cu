#include "backend/decl/reach_classify.hpp"
#include "backend/shared/c_type_parser.cuh"
#include <cooperative_groups.h>
#include <mutex>

namespace cg = cooperative_groups;

namespace {
__global__ void k_compact_and_seed_d(
    const FuncJob* __restrict__ d_raw_jobs,
    const uint32_t* __restrict__ d_tu_counts,
    const uint32_t* __restrict__ d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu,
    uint32_t max_syms_tu,
    TuDesc* __restrict__ d_tus,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_jobs,
    uint32_t* __restrict__ d_sym_to_job,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;

    const TuEnv& env = d_envs[tu];
    uint32_t cnt = d_tu_counts[tu];
    uint32_t dst_base = d_tu_offsets[tu];
    if (tid == 0u) d_tus[tu].func_start = dst_base;

    // 1. Clear ONLY [0 .. env.num_syms) in this TU's sym_to_job slice (vectorized uint4!)
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    uint32_t* my_s2j = d_sym_to_job + (size_t)tu * max_syms_tu;
    uint32_t n4 = nsyms >> 2;
    uint4* s2j4 = (uint4*)my_s2j;
    uint4 ff4 = make_uint4(UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX);
    for (uint32_t i = tid; i < n4; i += 256u) s2j4[i] = ff4;
    for (uint32_t i = (n4 << 2) + tid; i < nsyms; i += 256u) my_s2j[i] = UINT32_MAX;
    __syncthreads();

    // 2. Coalesced uint32 raw FuncJob compaction (100% coalesced 128B transactions!)
    const FuncJob* src = d_raw_jobs + (size_t)tu * max_jobs_per_tu;
    uint32_t total_u32 = cnt * (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    const uint32_t* src_u32 = (const uint32_t*)src;
    uint32_t* dst_u32 = (uint32_t*)(d_flat_jobs + dst_base);
    for (uint32_t w = tid; w < total_u32; w += 256u) dst_u32[w] = src_u32[w];

    // 3. Populate sym_to_job + warp-aggregated BFS root push!
    for (uint32_t base = 0u; base < cnt; base += 256u) {
        uint32_t i = base + tid;
        bool alive = false;
        uint32_t gidx = dst_base + i;
        if (i < cnt) {
            uint32_t sym_id = __ldg(&src[i].sym_id);
            uint32_t fflags = __ldg(&src[i].func_flags);
            if (sym_id < nsyms) my_s2j[sym_id] = gidx;
            alive = ((fflags & 1u) == 0u);
            if (!alive && sym_id < nsyms) {
                alive = (__ldg(&env.syms[sym_id].is_referenced) != 0);
            }
            d_job_alive[gidx] = alive ? 1u : 0u;
        }
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive);
        if (mask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(d_q_tail, (uint32_t)__popc(mask));
            wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
            if (alive) {
                uint32_t off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
                d_bfs_queue[wbase + off] = gidx;
            }
        }
    }
}


// ============================================================
// 3-Stage Zero-Stack-Overhead Post-BFS Inline Classifier (ONLY on ~55K live funcs!)
// ============================================================
// Conservative zero-stack O(N) pre-filter for check_const_p_range(s, e):
// Mirrors check_const_p_range's exact top-level ?: / || / && / & 0 semantics,
// strictly requiring `is_inline_asm == 2` for called functions (not all LINK_STATIC wrappers!)
// and properly skipping sizeof/builtin(...) args without falsely accepting non-const siblings!
// Helper for Pass 1: returns true ONLY if [s, e) actually contains a call `fn(...)`
// to at least one function currently marked `is_inline_asm == 2`!
// (Any expression without such a call is guaranteed to return the exact same `false` as Pass 0!)
__device__ __forceinline__ bool range_calls_any_inline2(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    for (uint32_t p = s; p + 1 < e; p++) {
        if (__ldg(f_kind + p) == TK_IDENT && __ldg(f_kind + p + 1) == TK_LPAREN) {
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                         __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
            if (sid >= 0 && __ldg(&env.syms[sid].kind) == SYM_FUNC &&
                __ldg(&env.syms[sid].is_inline_asm) == 2) {
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ bool fast_atom_may_be_const(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, bool allow_nested_sc)
{
    if (s >= e) return false;
    while (s + 1 < e && __ldg(f_kind + s) == TK_BANG) s++;
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }
    if (allow_nested_sc) {
        // Handle 1 nested level of || / && (e.g. `(c>='0' && c<='9') || ...`) without deferring!
        int pd = 0, bd = 0, sd = 0;
        uint32_t n_lor = UINT32_MAX, n_land = UINT32_MAX;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST || tk == TK_AMP) return true;
                if (tk == TK_LOR && n_lor == UINT32_MAX) n_lor = p;
                if (tk == TK_LAND && n_land == UINT32_MAX) n_land = p;
            }
        }
        if (n_lor != UINT32_MAX || n_land != UINT32_MAX) {
            uint8_t want = (n_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? n_lor : n_land;
            pd = 0; bd = 0; sd = 0;
            while (true) {
                if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, false)) {
                    return true;
                }
                if (p >= e) return false;
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }
    }
    for (uint32_t p = s; p < e; p++) {
        uint8_t tk = __ldg(f_kind + p);
        if (tk == TK_IDENT) {
            uint64_t h  = __ldg(f_val + p);
            uint32_t ln = __ldg(f_len + p);
            int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, f_src + __ldg(f_off + p), ln);
            if (sid < 0) return false;
            uint8_t sk = __ldg(&env.syms[sid].kind);
            if (sk == SYM_ENUMVAL || sk == SYM_TYPEDEF) continue;
            if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
                continue;
            }
            return false;
        } else if (tk == TK_SIZEOF || tk == TK_ALIGNOF || tk == TK_BUILTIN_OFFSETOF ||
                   tk == TK_BUILTIN_TYPES_COMPAT || tk == TK_BUILTIN_CONSTANT_P) {
            if (p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                int d = 1; p += 2;
                while (p < e && d > 0) {
                    uint8_t ak = __ldg(f_kind + p);
                    if (ak == TK_LPAREN) d++; else if (ak == TK_RPAREN) d--;
                    p++;
                }
                p--;
            }
        } else if (tk == TK_STR || tk == TK_INC || tk == TK_DEC || tk == TK_ARROW || tk == TK_DOT ||
                   tk == TK_LBRACK || tk == TK_LBRACE || tk == TK_SEMI ||
                   (tk >= TK_ASSIGN && tk <= TK_OR_ASSIGN)) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ bool fast_may_be_const_range(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e)
{
    if (s >= e || e - s > 4096u) return false;
    // O(1) fast-accept for Linux cpu_feature_enabled / static_cpu_has expressions starting with `(__builtin_constant_p(`!
    if (s + 1 < e && (__ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P ||
        (__ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + s + 1) == TK_BUILTIN_CONSTANT_P))) {
        return true;
    }
    while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
        int d = 0; bool enc = true;
        for (uint32_t p = s; p < e - 1; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) d++;
            else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
        }
        if (enc) { s++; e--; } else break;
    }

    uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
    uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
    bool has_top_bin_amp = false;
    {
        int pd = 0, bd = 0, sd = 0, qd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0) {
                if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                else if (tk == TK_AMP && p > s) {
                    uint8_t pk = __ldg(f_kind + p - 1);
                    if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                        pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                        if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                            has_top_bin_amp = true;
                        }
                    }
                }
            }
        }
    }

    if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
        return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, qpos, true);
    }

    if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
        uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
        uint32_t seg_s = s;
        uint32_t p = (want == TK_LOR) ? first_lor : first_land;
        int pd = 0, bd = 0, sd = 0;
        while (true) {
            if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, seg_s, p, true)) {
                return true;
            }
            if (p >= e) return false;
            seg_s = p + 1; p = seg_s;
            while (p < e) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                p++;
            }
        }
    }

    if (has_top_bin_amp) {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t p = s; p < e; p++) {
            uint8_t tk = __ldg(f_kind + p);
            if (tk == TK_LPAREN) pd++; else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++; else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++; else if (tk == TK_RBRACK) sd--;
            else if (pd == 0 && bd == 0 && sd == 0 && tk == TK_AMP && p > s) {
                uint8_t pk = __ldg(f_kind + p - 1);
                if (pk == TK_IDENT || pk == TK_INT || pk == TK_CHAR || pk == TK_RPAREN ||
                    pk == TK_RBRACK || pk == TK_RBRACE || pk == TK_INC || pk == TK_DEC) {
                    if (!(p + 2 == e && __ldg(f_kind + p + 1) == TK_INT && __ldg(f_val + p + 1) != 0ULL)) {
                        if (fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, p + 1, e, true)) {
                            return true;
                        }
                    }
                }
            }
        }
    }

    return fast_atom_may_be_const(f_kind, f_off, f_len, f_val, f_src, wave_src, env, s, e, false);
}

// Stage A1 (ZERO STACK): detects `is_inline_asm == 1` (TK_ASM) and trivial `is_inline_asm == 2`
// ONLY on functions that are ACTUALLY directly called somewhere in their TU (`d_job_alive[jid] & 4u`)!
__global__ void k_classify_trivial(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called -> inlining/const-folding can NEVER fire!
    FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    uint32_t decl_tid = fj.type_id;
    bool is_si = (fj.func_flags & 1u) != 0;

    // 1. Detect `is_inline_asm == 1` (small `static inline` containing `TK_ASM` that ACTUALLY needs inlining!)
    // Simple register/memory-only asm helpers (e.g. `readl`, `writel`, `__ffs`, `fls`) work 100% out-of-line
    // and avoid 58x re-parsing `gen_inline_asm` inside hot callers like `e1000_update_stats` & `arch_show_interrupts`!
    if (is_si && tlen <= 320u && decl_tid < env.max_types && env.types[decl_tid].members_count > 0) {
        uint32_t ms = env.types[decl_tid].members_start;
        uint32_t np = env.types[decl_tid].members_count;
        uint64_t phash[8];
        uint32_t nph = (np <= 8u) ? np : 8u;
        bool param_has_as = false;
        for (uint32_t pi = 0; pi < nph; pi++) {
            if (ms + pi < env.max_params) {
                phash[pi] = env.params[ms + pi].name_hash;
                uint32_t ptid = env.params[ms + pi].type_id;
                if (ptid < env.max_types) {
                    const TypeRec& pt = env.types[ptid];
                    if (pt.addr_space != 0 || (pt.kind == TY_PTR && pt.base < env.max_types && env.types[pt.base].addr_space != 0)) {
                        param_has_as = true;
                    }
                }
            } else {
                phash[pi] = 0ULL;
            }
        }
        bool has_asm = false, asm_uses_param = false, must_inline = param_has_as;
        for (uint32_t ap = body_s; ap <= body_e; ap++) {
            uint8_t ak = __ldg(f_kind + ap);
            if (ak == TK_BUILTIN_CONSTANT_P || ak == TK_IF) {
                must_inline = true;
            } else if (ak == TK_ASM) {
                has_asm = true;
                uint32_t q = ap + 1u;
                while (q <= body_e && __ldg(f_kind + q) != TK_LPAREN && __ldg(f_kind + q) != TK_SEMI) {
                    if (__ldg(f_kind + q) == TK_GOTO) must_inline = true;
                    q++;
                }
                if (q <= body_e && __ldg(f_kind + q) == TK_LPAREN) {
                    int pd = 1; q++;
                    int colon_cnt = 0;
                    while (q <= body_e && pd > 0) {
                        uint8_t qk = __ldg(f_kind + q);
                        if (qk == TK_LPAREN) pd++;
                        else if (qk == TK_RPAREN) pd--;
                        else if (qk == TK_COLON && pd == 1) colon_cnt++;
                        else if (qk == TK_STR && pd == 1 && !must_inline) {
                            uint32_t soff = __ldg(f_off + q);
                            uint32_t slen = __ldg(f_len + q);
                            const char* sp = f_src + soff;
                            if (colon_cnt == 0) {
                                // Asm template: check for %P/%c/%a/%n/%%gs/%%fs/.pushsection
                                for (uint32_t k = 0; k + 1u < slen; k++) {
                                    char c0 = sp[k], c1 = sp[k + 1u];
                                    if (c0 == '%' && (c1 == 'P' || c1 == 'c' || c1 == 'a' || c1 == 'n')) { must_inline = true; break; }
                                    if (c0 == '%' && c1 == '%' && k + 3u < slen &&
                                        ((sp[k + 2u] == 'g' && sp[k + 3u] == 's') || (sp[k + 2u] == 'f' && sp[k + 3u] == 's'))) {
                                        must_inline = true; break;
                                    }
                                    if (c0 == '.' && c1 == 'p' && k + 11u < slen && sp[k + 2u] == 'u' && sp[k + 3u] == 's' && sp[k + 4u] == 'h') {
                                        must_inline = true; break;
                                    }
                                }
                            } else if (colon_cnt == 1 || colon_cnt == 2) {
                                // Operand constraint string: check for immediate/port/symbol/const constraints
                                for (uint32_t k = 0; k < slen; k++) {
                                    char c = sp[k];
                                    if (c == 'i' || c == 'n' || c == 'e' || c == 's' ||
                                        c == 'I' || c == 'J' || c == 'K' || c == 'L' ||
                                        c == 'M' || c == 'N' || c == 'O' || c == 'p' ||
                                        c == 'X' || c == 'g' || c == 'Z') {
                                        must_inline = true; break;
                                    }
                                }
                            }
                        } else if (qk == TK_IDENT && !asm_uses_param) {
                            uint64_t qh = __ldg(f_val + q);
                            for (uint32_t pi = 0; pi < nph; pi++) {
                                if (phash[pi] != 0ULL && qh == phash[pi]) { asm_uses_param = true; break; }
                            }
                        }
                        q++;
                    }
                }
            }
        }
        if (has_asm && must_inline) {
            env.syms[sid].is_inline_asm = 1;
            env.syms[sid].body_start = body_s | pch_body_bit;
            env.syms[sid].body_end   = body_e;
            // Only suppress out-of-line emission when asm() references a parameter (may require constant "i" constraint!)
            if (asm_uses_param) fj.func_flags |= 2u;
            return;
        }
    }

    // 2. Trivial `is_inline_asm == 2`: `{ return INT / -INT / ~INT / !INT / ENUMVAL / (void*)0; }`
    if (tlen >= 4u && tlen <= 16u && __ldg(f_kind + body_s) == TK_LBRACE &&
        __ldg(f_kind + body_s + 1) == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        while (re - rs >= 3u && re - rs <= 8u &&
               __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + re - 1) == TK_RPAREN) {
            int d = 0; bool enc = true;
            for (uint32_t p = rs; p < re - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { rs++; re--; } else break;
        }
        if (re - rs == 1u) {
            uint8_t k0 = __ldg(f_kind + rs);
            if (k0 == TK_INT) {
                uint64_t uv = __ldg(f_val + rs);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                return;
            }
            if (k0 == TK_IDENT) {
                int32_t esid = tu_find_sym_ro(env, ts.d_src, env.sym_hash,
                                              __ldg(f_val + rs), f_src + __ldg(f_off + rs), __ldg(f_len + rs));
                if (esid >= 0 && __ldg(&env.syms[esid].kind) == SYM_ENUMVAL) {
                    uint64_t uv = (uint64_t)env.syms[esid].val;
                    env.syms[sid].is_inline_asm = 2;
                    env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
                    env.syms[sid].body_end   = (uint32_t)(uv >> 32);
                }
                return;
            }
        }
        if (re - rs == 2u && __ldg(f_kind + rs + 1) == TK_INT) {
            uint8_t uo = __ldg(f_kind + rs);
            uint64_t uv = __ldg(f_val + rs + 1);
            if (uo == TK_MINUS || uo == TK_TILDE || uo == TK_BANG) {
                uint64_t cv = (uo == TK_MINUS) ? (uint64_t)(-(int64_t)uv)
                            : ((uo == TK_TILDE) ? ~uv : ((uv == 0ULL) ? 1ULL : 0ULL));
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = (uint32_t)(cv & 0xFFFFFFFFULL);
                env.syms[sid].body_end   = (uint32_t)(cv >> 32);
                return;
            }
        }
        if (re - rs == 5u && __ldg(f_kind + rs) == TK_LPAREN && __ldg(f_kind + rs + 1) == TK_VOID &&
            __ldg(f_kind + rs + 2) == TK_STAR && __ldg(f_kind + rs + 3) == TK_RPAREN &&
            __ldg(f_kind + rs + 4) == TK_INT) {
            uint64_t uv = __ldg(f_val + rs + 4);
            env.syms[sid].is_inline_asm = 2;
            env.syms[sid].body_start = (uint32_t)(uv & 0xFFFFFFFFULL);
            env.syms[sid].body_end   = (uint32_t)(uv >> 32);
            return;
        }
    }
}


// Stage A2 (ZERO STACK): strictly filters directly-called `bfs_alive` using `fast_may_be_const_range`
// AND deduplicates identical PCH functions (`FJ_IN_PCH_TS`) across all TUs so each PCH helper is
// evaluated ONCE instead of 400x!
__global__ void k_classify_filter(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_const_cands,
    uint32_t* __restrict__ d_cand_slots,
    uint32_t* __restrict__ d_cand_cnt,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_pch_dups,
    uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t* __restrict__ d_dup_cnt,
    uint32_t pass1_only_calls_inline2)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called anywhere in this TU!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) return;

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;

    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint32_t tlen   = fj.tok_len;
    if (tlen < 4u || __ldg(f_kind + body_s) != TK_LBRACE) return;

    uint8_t k1 = __ldg(f_kind + body_s + 1);
    bool is_ret_cand = (tlen <= 4096u && k1 == TK_RETURN && __ldg(f_kind + body_e - 1) == TK_SEMI);
    bool is_if_cand  = (!is_ret_cand && k1 == TK_IF && body_s + 2 < body_e && __ldg(f_kind + body_s + 2) == TK_LPAREN);
    if (!is_ret_cand && !is_if_cand) return;

    // Deduplicate identical PCH functions BEFORE running fast_may_be_const_range (400x less filter work!)
    uint32_t pch_slot = UINT32_MAX;
    if (in_pch && d_pch_memo) {
        uint32_t kbs = body_s + 1u;
        uint32_t slot = (body_s * 2654435761u) & (PCH_CLS_MEMO_CAP - 1u);
        bool claimed = false, dup = false;
        for (int pr = 0; pr < 64; pr++) {
            uint32_t cur = atomicCAS(&d_pch_memo[slot].key_bs, 0u, kbs);
            if (cur == 0u) {
                d_pch_memo[slot].key_be = body_e;
                claimed = true;
                break;
            }
            if (cur == kbs) {
                dup = true;
                break;
            }
            slot = (slot + 1u) & (PCH_CLS_MEMO_CAP - 1u);
        }
        if (dup) {
            uint32_t dpos = atomicAdd(d_dup_cnt, 1u);
            d_pch_dups[dpos]      = jid;
            d_pch_dup_slots[dpos] = slot;
            return;
        }
        if (claimed) pch_slot = slot;
    }

    bool accept = false;
    if (is_ret_cand) {
        uint32_t rs = body_s + 2, re = body_e - 1;
        if (!pass1_only_calls_inline2 ||
            range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re)) {
            accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, rs, re);
        }
    } else {
        uint32_t lp = body_s + 2, rp = 0u;
        int pd = 1; uint32_t q = lp + 1;
        while (q < body_e && pd > 0) {
            uint8_t k = __ldg(f_kind + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
            q++;
        }
        if (rp > lp + 1 && rp + 3 < body_e && __ldg(f_kind + rp + 1) == TK_RETURN) {
            uint32_t sp = rp + 2;
            while (sp < body_e && __ldg(f_kind + sp) != TK_SEMI) sp++;
            if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) {
                if (!pass1_only_calls_inline2 ||
                    range_calls_any_inline2(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, sp)) {
                    accept = fast_may_be_const_range(f_kind, f_off, f_len, f_val, f_src, ts.d_src, env, lp + 1, rp);
                }
            }
        }
    }
    if (!accept) return;

    uint32_t pos = atomicAdd(d_cand_cnt, 1u);
    d_const_cands[pos] = jid;
    d_cand_slots[pos]  = pch_slot;
}

// Match `(` <-> `)` and `[` <-> `]` for ONLY the deduplicated `d_const_cands` (~50-1000 funcs, ~0.03ms!)
// Enables O(1) paren peeling and O(1) sub-expression skipping inside `eval_const_cand_range`!
__global__ void k_match_cand_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    uint32_t n_cands)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cands) return;
    const FuncJob fj = d_flat_raw[d_const_cands[idx]];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    // For huge `if (cond) return expr; ...` funcs (e.g. t=9606), only match through the end of the `if` condition + return stmt!
    uint32_t lim = be;
    if (be - bs > 4096u && __ldg(kinds + bs + 1) == TK_IF && bs + 2 < be && __ldg(kinds + bs + 2) == TK_LPAREN) {
        int pd = 1; uint32_t q = bs + 3;
        while (q < be && pd > 0) {
            uint8_t k = __ldg(kinds + q);
            if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) pd--;
            q++;
        }
        uint32_t sp = q;
        while (sp < be && __ldg(kinds + sp) != TK_SEMI && sp - q < 260u) sp++;
        if (sp < be) lim = sp;
    }
    uint32_t pstk[128], bstk[64];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= lim; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_LPAREN) { if (psp < 128) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 128) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 64) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 64) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}

// Fast zero-recursion integer/enum/inline2 arithmetic evaluator for `k_classify_const_eval`
// Kept __noinline__ so recursive `eval_const_cand_range` carries ZERO local array/spill frame!
// Returns: 1 = constant (out_val set), 0 = definitely non-const, -1 = complex (defer to general/ConstEval)
__device__ __noinline__ int cand_try_fast_arith(
    const uint8_t* f_kind, const uint32_t* f_off, const uint32_t* f_len,
    const uint64_t* f_val, const char* f_src, const uint32_t* dm,
    const char* wave_src, const TuEnv& env,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[32] = {};
    uint8_t ost[32] = {}; // 0 = '(', 201 = u+, 202 = u-, 203 = u~, 204 = u!, else binary TK_*
    int vsp = 0, osp = 0;
    bool expect_val = true;

    auto op_prec = [](uint8_t op) -> int {
        switch (op) {
            case 201: case 202: case 203: case 204: return 11;
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS: return 9;
            case TK_SHL:  case TK_SHR:   return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE: return 6;
            case TK_AMP:   return 5;
            case TK_CARET: return 4;
            case TK_PIPE:  return 3;
            case TK_LAND:  return 2;
            case TK_LOR:   return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        if (osp <= 0) return false;
        uint8_t op = ost[--osp];
        if (op >= 201u) {
            if (vsp < 1) return false;
            int64_t a = vst[vsp - 1];
            if (op == 202u) vst[vsp - 1] = -a;
            else if (op == 203u) vst[vsp - 1] = ~a;
            else if (op == 204u) vst[vsp - 1] = (a == 0) ? 1 : 0;
            return true;
        }
        if (vsp < 2) return false;
        int64_t b = vst[--vsp], a = vst[vsp - 1], r = 0;
        switch (op) {
            case TK_STAR:    r = a * b; break;
            case TK_SLASH:   r = b ? (a / b) : 0; break;
            case TK_PERCENT: r = b ? (a % b) : 0; break;
            case TK_PLUS:    r = a + b; break;
            case TK_MINUS:   r = a - b; break;
            case TK_SHL:     r = (int64_t)((uint64_t)a << (b & 63)); break;
            case TK_SHR:     r = a >> (b & 63); break;
            case TK_LT:      r = a < b; break;
            case TK_LE:      r = a <= b; break;
            case TK_GT:      r = a > b; break;
            case TK_GE:      r = a >= b; break;
            case TK_EQ:      r = a == b; break;
            case TK_NE:      r = a != b; break;
            case TK_AMP:     r = a & b; break;
            case TK_CARET:   r = a ^ b; break;
            case TK_PIPE:    r = a | b; break;
            case TK_LAND:    r = (a && b) ? 1 : 0; break;
            case TK_LOR:     r = (a || b) ? 1 : 0; break;
            default: return false;
        }
        vst[vsp - 1] = r;
        return true;
    };

    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(f_kind + p);
        if (expect_val) {
            if (k == TK_INT || k == TK_CHAR) {
                if (vsp >= 32) return -1;
                vst[vsp++] = (int64_t)__ldg(f_val + p);
                expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 32) return -1;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 32) return -1;
                ost[osp++] = (k == TK_PLUS) ? 201u : ((k == TK_MINUS) ? 202u : ((k == TK_TILDE) ? 203u : 204u));
            } else if (k == TK_IDENT) {
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash,
                                             __ldg(f_val + p), f_src + __ldg(f_off + p), __ldg(f_len + p));
                if (sid < 0) return 0; // local/param -> definitely non-const!
                uint8_t sk = __ldg(&env.syms[sid].kind);
                if (sk == SYM_ENUMVAL) {
                    if (vsp >= 32) return -1;
                    vst[vsp++] = env.syms[sid].val;
                    expect_val = false;
                } else if (sk == SYM_FUNC && __ldg(&env.syms[sid].is_inline_asm) == 2 &&
                           p + 1 < e && __ldg(f_kind + p + 1) == TK_LPAREN) {
                    uint32_t rp = dm ? __ldg(dm + p + 1) : UINT32_MAX;
                    if (rp == UINT32_MAX || rp >= e) return -1;
                    if (vsp >= 32) return -1;
                    uint64_t cv = (uint64_t)env.syms[sid].body_start | ((uint64_t)env.syms[sid].body_end << 32);
                    vst[vsp++] = (int64_t)cv;
                    p = rp;
                    expect_val = false;
                } else if (sk == SYM_TYPEDEF) {
                    return -1; // type cast -> fallback
                } else {
                    return 0; // non-const var/func!
                }
            } else if (k == TK_STR || k == TK_INC || k == TK_DEC || k == TK_LBRACE) {
                return 0;
            } else {
                return -1; // sizeof, cast keyword, __builtin_*, etc.
            }
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return -1; }
                if (osp == 0) return -1;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr > 0) {
                    while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                        if (!apply_top()) return -1;
                    }
                    if (osp >= 32) return -1;
                    ost[osp++] = k;
                    expect_val = true;
                } else if (k == TK_ARROW || k == TK_DOT || k == TK_LBRACK || k == TK_LPAREN ||
                           k == TK_INC || k == TK_DEC || k == TK_COMMA ||
                           (k >= TK_ASSIGN && k <= TK_OR_ASSIGN)) {
                    return 0;
                } else {
                    return -1; // TK_QUEST, etc.
                }
            }
        }
    }
    if (expect_val) return -1;
    while (osp > 0) {
        if (ost[osp - 1] == 0u) return -1;
        if (!apply_top()) return -1;
    }
    if (vsp != 1) return -1;
    out_val = vst[0];
    return 1;
}

    // Rare fallback wrapper kept __noinline__ so recursive `eval_const_cand_range` never allocates a ConstEval frame!
__device__ __noinline__ bool cand_fallback_const_eval(
    const TokenStreamSoA& fts, TuEnv& env, uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    TokCursor rc{&fts, s, e, nullptr};
    ConstEval rev{rc, env, 0, nullptr};
    return rev.check_const_p_range(s, e, cdep, &out_val);
}

// Fast d_match-accelerated constant range evaluator (O(top-level tokens) instead of O(3720 * depth)!):
// Evaluates Linux `cpu_feature_enabled` / `DISABLED_MASK_BIT_SET` / `BUILD_BUG_ON_ZERO` in ~2us instead of 4.8ms!
__device__ bool eval_const_cand_range(
    const TokenStreamSoA& fts, const char* wave_src, TuEnv& env,
    uint32_t s, uint32_t e, int cdep, int64_t& out_val)
{
    const uint8_t*  f_kind = fts.d_kind;
    const uint32_t* f_off  = fts.d_off;
    const uint32_t* f_len  = fts.d_len;
    const uint64_t* f_val  = fts.d_val;
    const char*     f_src  = fts.d_src;
    const uint32_t* dm     = fts.d_match;
    bool invert_res = false;

    while (true) {
        if (cdep > 48 || s >= e || e - s > 16384u) return false;

        // 1. O(1) peel outer matching parentheses using d_match!
        while (s + 1 < e && __ldg(f_kind + s) == TK_LPAREN && __ldg(f_kind + e - 1) == TK_RPAREN) {
            if (dm) {
                uint32_t m = __ldg(dm + s);
                if (m == e - 1) { s++; e--; continue; }
                break;
            }
            int d = 0; bool enc = true;
            for (uint32_t p = s; p < e - 1; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN) d++; else if (tk == TK_RPAREN) { d--; if (d == 0) { enc = false; break; } }
            }
            if (enc) { s++; e--; } else break;
        }

        // 2. O(1) fast path for Linux `BUILD_BUG_ON_ZERO(e)` == `(int)sizeof(struct { int : (-!!(e)); })` == 0!
        if (dm && e - s >= 8u) {
            uint32_t ps = s, pe = e;
            if (__ldg(f_kind + ps) == TK_LPAREN && __ldg(f_kind + ps + 1) == TK_INT_KW &&
                __ldg(f_kind + ps + 2) == TK_RPAREN) {
                ps += 3;
                while (ps + 1 < pe && __ldg(f_kind + ps) == TK_LPAREN && __ldg(dm + ps) == pe - 1) { ps++; pe--; }
            }
            if (pe - ps >= 8u && __ldg(f_kind + ps) == TK_SIZEOF &&
                __ldg(f_kind + ps + 1) == TK_LPAREN && __ldg(dm + ps + 1) == pe - 1 &&
                __ldg(f_kind + ps + 2) == TK_STRUCT && __ldg(f_kind + ps + 3) == TK_LBRACE) {
                uint32_t rb = __ldg(dm + ps + 3);
                if (rb == pe - 2 && __ldg(f_kind + ps + 4) == TK_INT_KW &&
                    __ldg(f_kind + ps + 5) == TK_COLON && __ldg(f_kind + rb - 1) == TK_SEMI) {
                    out_val = invert_res ? 1 : 0;
                    return true;
                }
            }
        }

        // 3. O(1) fast path for `__builtin_constant_p(arg)`!
        if (dm && e - s >= 4u && __ldg(f_kind + s) == TK_BUILTIN_CONSTANT_P &&
            __ldg(f_kind + s + 1) == TK_LPAREN && __ldg(dm + s + 1) == e - 1) {
            int64_t dummy = 0;
            int64_t v = eval_const_cand_range(fts, wave_src, env, s + 2, e - 1, cdep + 1, dummy) ? 1 : 0;
            out_val = invert_res ? (v == 0 ? 1 : 0) : v;
            return true;
        }

        // 4. Single O(top-level tokens) scan for `?:`, `||`, `&&`, `&` using O(1) d_match jumps!
        uint32_t qpos = UINT32_MAX, cpos = UINT32_MAX;
        uint32_t first_lor = UINT32_MAX, first_land = UINT32_MAX;
        bool has_top_amp = false;
        {
            int pd = 0, bd = 0, sd = 0, qd = 0;
            for (uint32_t p = s; p < e; p++) {
                uint8_t tk = __ldg(f_kind + p);
                if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                    if (dm) {
                        uint32_t m = __ldg(dm + p);
                        if (m != UINT32_MAX && m < e) { p = m; continue; }
                    }
                    if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                } else if (tk == TK_RPAREN) pd--;
                else if (tk == TK_RBRACE) bd--;
                else if (tk == TK_RBRACK) sd--;
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) { if (qd == 0 && qpos == UINT32_MAX) qpos = p; qd++; }
                    else if (tk == TK_COLON && qd > 0) { qd--; if (qd == 0 && cpos == UINT32_MAX) cpos = p; }
                    else if (tk == TK_LOR && first_lor == UINT32_MAX) first_lor = p;
                    else if (tk == TK_LAND && first_land == UINT32_MAX) first_land = p;
                    else if (tk == TK_AMP && p > s) has_top_amp = true;
                }
            }
        }

        // 5. Top-level ternary `C ? T : F`: evaluate ONLY C, then tail-loop into the taken branch!
        if (qpos != UINT32_MAX && cpos != UINT32_MAX) {
            int64_t cv = 0;
            if (!eval_const_cand_range(fts, wave_src, env, s, qpos, cdep + 1, cv)) return false;
            if (cv != 0) {
                if (qpos + 1 == cpos) { out_val = invert_res ? (cv == 0 ? 1 : 0) : cv; return true; }
                s = qpos + 1; e = cpos; cdep++; continue;
            }
            s = cpos + 1; cdep++; continue;
        }

        // 6. Top-level `||` or `&&` (O(top-level tokens) with O(1) d_match jumps!)
        if (first_lor != UINT32_MAX || first_land != UINT32_MAX) {
            uint8_t want = (first_lor != UINT32_MAX) ? TK_LOR : TK_LAND;
            uint32_t seg_s = s;
            uint32_t p = (want == TK_LOR) ? first_lor : first_land;
            bool all_const = true, all_pure = true;
            int pd = 0, bd = 0, sd = 0;
            while (true) {
                int64_t sv = 0;
                if (eval_const_cand_range(fts, wave_src, env, seg_s, p, cdep + 1, sv)) {
                    if (want == TK_LOR  && sv != 0 && all_pure) { out_val = invert_res ? 0 : 1; return true; }
                    if (want == TK_LAND && sv == 0 && all_pure) { out_val = invert_res ? 1 : 0; return true; }
                } else {
                    all_const = false;
                    if (all_pure) {
                        for (uint32_t q = seg_s; q < p; q++) {
                            uint8_t qk = __ldg(f_kind + q);
                            if (qk == TK_INC || qk == TK_DEC || qk == TK_ASM || qk == TK_LBRACE ||
                                (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                (qk == TK_IDENT && q + 1 < p && __ldg(f_kind + q + 1) == TK_LPAREN)) {
                                all_pure = false; break;
                            }
                        }
                    }
                    if (!all_pure) return false;
                }
                if (p >= e) {
                    if (!all_const) return false;
                    int64_t v = (want == TK_LOR) ? 0 : 1;
                    out_val = invert_res ? (v == 0 ? 1 : 0) : v;
                    return true;
                }
                seg_s = p + 1; p = seg_s;
                while (p < e) {
                    uint8_t tk = __ldg(f_kind + p);
                    if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
                        if (dm) { uint32_t m = __ldg(dm + p); if (m != UINT32_MAX && m < e) { p = m + 1; continue; } }
                        if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
                    } else if (tk == TK_RPAREN) pd--;
                    else if (tk == TK_RBRACE) bd--;
                    else if (tk == TK_RBRACK) sd--;
                    else if (pd == 0 && bd == 0 && sd == 0 && tk == want) break;
                    p++;
                }
            }
        }

        // 7. Leading `!` (tail-loop!)
        if (s + 1 < e && __ldg(f_kind + s) == TK_BANG) {
            invert_res = !invert_res;
            s++; cdep++; continue;
        }

        // 8. Out-of-line zero-recursion fast arithmetic path (keeps recursive frame tiny!)
        int64_t v = 0;
        int fast_r = cand_try_fast_arith(f_kind, f_off, f_len, f_val, f_src, dm, wave_src, env, s, e, v);
        if (fast_r == 1) { out_val = invert_res ? (v == 0 ? 1 : 0) : v; return true; }
        if (fast_r == 0 && !has_top_amp) return false;

        // 9. Rare out-of-line fallback to full ConstEval!
        if (!cand_fallback_const_eval(fts, env, s, e, cdep, v)) return false;
        out_val = invert_res ? (v == 0 ? 1 : 0) : v;
        return true;
    }
}

// Stage B (1-thread/block zero-divergence persistent workers on deduplicated candidates!):
__global__ void k_classify_const_eval(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_const_cands,
    const uint32_t* __restrict__ d_cand_slots,
    uint32_t n_cands,
    uint32_t* __restrict__ d_next_cand,
    TuEnv* __restrict__ d_envs,
    PchClsMemo* __restrict__ d_pch_memo,
    uint32_t* __restrict__ d_found_cnt,
    uint32_t* __restrict__ d_slow_trace = nullptr)
{
    while (true) {
        uint32_t idx = atomicAdd(d_next_cand, 1u);
        if (idx >= n_cands) break;
        uint32_t jid = d_const_cands[idx];
        const FuncJob& fj = d_flat_raw[jid];
        TuEnv& env = d_envs[fj.tu_id];
        uint32_t sid = fj.sym_id;
        if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0) continue;

        uint64_t t0 = d_slow_trace ? clock64() : 0ULL;
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        const TokenStreamSoA& fts = in_pch ? pch_ts : ts;
        uint32_t body_s = fj.body_start;
        uint32_t body_e = fj.body_end;
        uint32_t tlen   = fj.tok_len;

        uint32_t rs = UINT32_MAX, re = UINT32_MAX;
        if (tlen <= 4096u && __ldg(fts.d_kind + body_s + 1) == TK_RETURN && __ldg(fts.d_kind + body_e - 1) == TK_SEMI) {
            rs = body_s + 2; re = body_e - 1;
        } else if (__ldg(fts.d_kind + body_s + 1) == TK_IF && body_s + 2 < body_e && __ldg(fts.d_kind + body_s + 2) == TK_LPAREN) {
            uint32_t lp = body_s + 2;
            uint32_t rp = fts.d_match ? __ldg(fts.d_match + lp) : UINT32_MAX;
            if (rp == UINT32_MAX || rp >= body_e) {
                int pd = 1; uint32_t q = lp + 1;
                while (q < body_e && pd > 0) {
                    uint8_t k = __ldg(fts.d_kind + q);
                    if (k == TK_LPAREN) pd++; else if (k == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                    q++;
                }
            }
            if (rp != UINT32_MAX && rp > lp + 1 && rp + 3 < body_e && __ldg(fts.d_kind + rp + 1) == TK_RETURN) {
                int64_t cond_v = 0;
                if (eval_const_cand_range(fts, ts.d_src, env, lp + 1, rp, 0, cond_v) && cond_v != 0) {
                    uint32_t sp = rp + 2;
                    while (sp < body_e && __ldg(fts.d_kind + sp) != TK_SEMI) sp++;
                    if (sp < body_e && sp > rp + 2 && sp - (rp + 2) <= 256u) { rs = rp + 2; re = sp; }
                }
            }
        }
        if (rs != UINT32_MAX && rs < re) {
            int64_t cv = 0;
            if (eval_const_cand_range(fts, ts.d_src, env, rs, re, 0, cv)) {
                uint32_t vlo = (uint32_t)((uint64_t)cv & 0xFFFFFFFFULL);
                uint32_t vhi = (uint32_t)((uint64_t)cv >> 32);
                env.syms[sid].is_inline_asm = 2;
                env.syms[sid].body_start = vlo;
                env.syms[sid].body_end   = vhi;
                uint32_t slot = d_cand_slots[idx];
                if (slot != UINT32_MAX && d_pch_memo) {
                    d_pch_memo[slot].val_lo   = vlo;
                    d_pch_memo[slot].val_hi   = vhi;
                    d_pch_memo[slot].res_kind = 2u;
                }
                if (d_found_cnt) atomicAdd(d_found_cnt, 1u);
            }
        }
        if (d_slow_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_slow_trace + 0, kclk)) {
                d_slow_trace[1] = fj.tu_id;
                d_slow_trace[2] = sid;
                d_slow_trace[3] = tlen;
            }
        }
    }
}

// Scatter deduplicated PCH const-eval results back to all duplicate TUs in ~0.01ms!
__global__ void k_classify_scatter_pch(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_pch_dups,
    const uint32_t* __restrict__ d_pch_dup_slots,
    uint32_t n_dups,
    const PchClsMemo* __restrict__ d_pch_memo,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_dups) return;
    uint32_t slot = d_pch_dup_slots[idx];
    const PchClsMemo& m = d_pch_memo[slot];
    if (m.res_kind != 2u) return;
    const FuncJob& fj = d_flat_raw[d_pch_dups[idx]];
    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    if (sid < env.max_syms && env.syms[sid].is_inline_asm == 0) {
        env.syms[sid].is_inline_asm = 2;
        env.syms[sid].body_start    = m.val_lo;
        env.syms[sid].body_end      = m.val_hi;
    }
}

// Stage C (ZERO STACK, NO ConstEval, KERNEL-ONLY!): detects `is_inline_asm == 4` on ONLY directly-called live funcs!
__global__ void k_classify_inline4(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    const uint32_t* __restrict__ d_job_alive,
    uint32_t bfs_alive,
    TuEnv* __restrict__ d_envs)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    if ((d_job_alive[jid] & 4u) == 0u) return; // NEVER directly called!
    const FuncJob& fj = d_flat_raw[jid];
    if (!(fj.func_flags & 128u)) return;
    uint32_t tlen = fj.tok_len;
    if (tlen > 1024u) return;

    TuEnv& env = d_envs[fj.tu_id];
    uint32_t sid = fj.sym_id;
    uint32_t decl_tid = fj.type_id;
    if (sid >= env.max_syms || env.syms[sid].is_inline_asm != 0 || decl_tid >= env.max_types) return;
    const TypeRec& dt = env.types[decl_tid];
    if (dt.kind != TY_FUNC || dt.is_variadic || ty_is_agg(env.types[dt.base]) ||
        dt.members_count == 0 || dt.members_count > 8) return;

    uint32_t ms = dt.members_start;
    uint32_t np = dt.members_count;
    uint64_t phash[8];
    for (uint32_t pi = 0; pi < np; pi++) {
        if (ms + pi >= env.max_params || ty_is_agg(env.types[env.params[ms + pi].type_id])) return;
        phash[pi] = env.params[ms + pi].name_hash;
    }

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    uint32_t pch_body_bit = in_pch ? 0x80000000u : 0u;
    uint32_t body_s = fj.body_start;
    uint32_t body_e = fj.body_end;
    uint64_t self_h = env.syms[sid].name_hash;
    uint32_t if_param_mask = 0u;
    bool needs_inline4 = false; // ONLY inline as i4 when body actually has asm / i1 call / guard!

    auto has_sub = [](const char* s, uint32_t n, const char* sub, uint32_t m) -> bool {
        if (m > n) return false;
        for (uint32_t i = 0; i + m <= n; i++) {
            bool ok = true;
            for (uint32_t j = 0; j < m; j++) { if (s[i + j] != sub[j]) { ok = false; break; } }
            if (ok) return true;
        }
        return false;
    };

    for (uint32_t bp = body_s; bp <= body_e; bp++) {
        uint8_t bk = __ldg(f_kind + bp);
        if (bk == TK_IF && bp + 1 <= body_e && __ldg(f_kind + bp + 1) == TK_LPAREN) {
            int pd = 1; uint32_t q = bp + 2;
            while (q <= body_e && pd > 0) {
                uint8_t qk = __ldg(f_kind + q);
                if (qk == TK_LPAREN) pd++;
                else if (qk == TK_RPAREN) pd--;
                else if (qk == TK_BUILTIN_CONSTANT_P) if_param_mask = 0xFFu;
                else if (qk == TK_IDENT) {
                    uint64_t qh = __ldg(f_val + q);
                    for (uint32_t pi = 0; pi < np; pi++) {
                        if (phash[pi] != 0 && qh == phash[pi]) { if_param_mask |= (1u << pi); break; }
                    }
                }
                q++;
            }
        } else if (bk == TK_ASM) {
            needs_inline4 = true;
        } else if (bk == TK_GOTO || bk == TK_STATIC || bk == TK_SWITCH ||
                   bk == TK_WHILE || bk == TK_FOR || bk == TK_DO) {
            return;
        } else if (bk == TK_IDENT) {
            uint64_t bh = __ldg(f_val + bp);
            if (bh == self_h) return;
            // For `static inline`, only inline as i4 if it calls an i1 asm helper or a compiletime-assert/bug/overflow/ia32 guard!
            if (!needs_inline4 && bp + 1u <= body_e && __ldg(f_kind + bp + 1u) == TK_LPAREN) {
                uint32_t nl = __ldg(f_len + bp);
                const char* nm = f_src + __ldg(f_off + bp);
                if (has_sub(nm, nl, "assert", 6) || has_sub(nm, nl, "BUG", 3) ||
                    has_sub(nm, nl, "bad_", 4) || has_sub(nm, nl, "overflow", 8) ||
                    has_sub(nm, nl, "panic", 5) || has_sub(nm, nl, "ia32", 4) ||
                    has_sub(nm, nl, "compat", 6) || has_sub(nm, nl, "fortify", 7) ||
                    has_sub(nm, nl, "invalid", 7) || has_sub(nm, nl, "unsup", 5) ||
                    has_sub(nm, nl, "fxsr", 4) || has_sub(nm, nl, "xstate", 6) ||
                    has_sub(nm, nl, "32bit", 5)) {
                    needs_inline4 = true;
                } else {
                    int32_t csid = tu_find_sym_ro(env, f_src, env.sym_hash, bh, nm, nl);
                    if (csid >= 0 && env.syms[csid].is_inline_asm == 1) needs_inline4 = true;
                }
            }
        }
    }
    if (if_param_mask != 0u && needs_inline4) {
        env.syms[sid].is_inline_asm = 4;
        env.syms[sid].body_start = body_s | pch_body_bit;
        env.syms[sid].body_end   = body_e;
        env.syms[sid].val        = (int64_t)if_param_mask;
    }
}

// ============================================================
// GPU-Parallel Dead `static inline` Function Elimination (BFS)
// ============================================================
// Zero-stack inline function-only hash lookup (raw pointers -> STACK: 0!):
// Skips d_src string fetches for 98% of tokens (locals, typedefs, enums, vars, already-alive calls)!
__global__ void k_reach_expand_block(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_sym_to_job,
    uint32_t max_syms_tu,
    const uint32_t* __restrict__ d_front_curr,
    uint32_t front_cnt,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail,
    uint32_t* __restrict__ d_def_claimed,
    uint32_t* __restrict__ d_live_def_idx,
    uint32_t* __restrict__ d_live_def_cnt,
    uint32_t max_deferred)
{
    uint32_t b = blockIdx.x;
    if (b >= front_cnt) return;
    uint32_t jid = d_front_curr[b];
    const FuncJob fj = d_flat_raw[jid];
    if (fj.body_start + threadIdx.x > fj.body_end) return;

    uint32_t tu_id = fj.tu_id;
    const TuEnv& env = d_envs[tu_id];
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
    const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
    const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
    const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
    const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
    const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
    const uint32_t* my_s2j = d_sym_to_job + (size_t)tu_id * max_syms_tu;
    uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
    const int32_t* sym_hash = env.sym_hash;
    const SymRec*  syms     = env.syms;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;

    // Lazy Phase 3B-Func self-claim: every BFS-alive function claims its DeferredFuncDecl (or syncs on-demand tid)!
    if (threadIdx.x == 0u && fj.sym_id < nsyms) {
        const SymRec& self_s = syms[fj.sym_id];
        if (self_s.type_id == UINT32_MAX && self_s.kind == SYM_FUNC && d_def_claimed) {
            uint32_t didx = (uint32_t)self_s.val;
            if (didx < max_deferred) {
                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                if ((__ldg(d_def_claimed + w) & bit) == 0u &&
                    (atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                }
            }
        } else if (fj.type_id == 0u && self_s.type_id != UINT32_MAX) {
            d_flat_raw[jid].type_id = self_s.type_id;
        }
    }

    for (uint32_t p = bs + threadIdx.x; p <= be; p += blockDim.x) {
        uint8_t tk = __ldg(f_kind + p);
        uint64_t h = 0ULL;
        uint32_t len = 0u;
        const char* tname = nullptr;
        bool is_builtin_fn = false;
        if (tk == TK_IDENT) {
            if (p > bs) {
                uint8_t prev = __ldg(f_kind + p - 1);
                if (prev == TK_DOT || prev == TK_ARROW) continue;
            }
            h   = __ldg(f_val + p);
            len = __ldg(f_len + p);
        } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                   tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
            // ParseIR lowers __builtin_mem*/str* via tu_find_sym("memcpy"/etc.) -> claim its deferred signature!
            static constexpr uint64_t H_MEMCPY  = fnv1a_cstr("memcpy");
            static constexpr uint64_t H_MEMSET  = fnv1a_cstr("memset");
            static constexpr uint64_t H_MEMMOVE = fnv1a_cstr("memmove");
            static constexpr uint64_t H_MEMCMP  = fnv1a_cstr("memcmp");
            static constexpr uint64_t H_STRLEN  = fnv1a_cstr("strlen");
            h     = (tk == TK_BUILTIN_MEMCPY) ? H_MEMCPY : (tk == TK_BUILTIN_MEMSET) ? H_MEMSET :
                    (tk == TK_BUILTIN_MEMMOVE) ? H_MEMMOVE : (tk == TK_BUILTIN_MEMCMP) ? H_MEMCMP : H_STRLEN;
            len   = (tk == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
            tname = (tk == TK_BUILTIN_MEMCPY) ? "memcpy" : (tk == TK_BUILTIN_MEMSET) ? "memset" :
                    (tk == TK_BUILTIN_MEMMOVE) ? "memmove" : (tk == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
            is_builtin_fn = true;
        } else {
            continue;
        }
        int32_t cur  = __ldg(sym_hash + (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)));
        int steps = 0;
        while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
            const SymRec& s = syms[cur];
            if (s.name_hash == h && s.name_len == len) {
                uint32_t tjid = __ldg(my_s2j + cur);
                bool is_def_proto = (tjid == UINT32_MAX) && (s.kind == SYM_FUNC) && (s.type_id == UINT32_MAX) && (d_def_claimed != nullptr);
                if (tjid != UINT32_MAX || is_def_proto) {
                    bool is_direct_call = is_builtin_fn || (p + 1 <= be && __ldg(f_kind + p + 1) == TK_LPAREN);
                    if (tjid != UINT32_MAX && is_direct_call && (d_job_alive[tjid] & 5u) == 5u) break;
                    if (is_def_proto) {
                        uint32_t didx = (uint32_t)s.val;
                        if (didx < max_deferred && (__ldg(d_def_claimed + (didx >> 5)) & (1u << (didx & 31u))) != 0u) break;
                    }
                    const char* sname = tu_str_ptr(env, ts.d_src, s.name_off);
                    const char* cmp_t = is_builtin_fn ? tname : (f_src + __ldg(f_off + p));
                    if (dev_streq(sname, len, cmp_t, len)) {
                        if (tjid != UINT32_MAX) {
                            if (is_direct_call) {
                                if ((d_job_alive[tjid] & 4u) == 0u) atomicOr(&d_job_alive[tjid], 4u);
                            } else {
                                if (env.syms[cur].is_referenced == 0) {
                                    d_envs[tu_id].syms[cur].is_referenced = 1;
                                }
                            }
                            if ((d_job_alive[tjid] & 1u) == 0u && (atomicOr(&d_job_alive[tjid], 1u) & 1u) == 0u) {
                                uint32_t pos = atomicAdd(d_q_tail, 1u);
                                d_bfs_queue[pos] = tjid;
                            }
                        } else {
                            uint32_t didx = (uint32_t)s.val;
                            if (didx < max_deferred) {
                                uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                                if ((atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                    uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                    if (pos < max_deferred) d_live_def_idx[pos] = didx;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            cur = s.next_hash;
        }
    }
}

// Fused Cooperative Adaptive-Chunk Reachability BFS Kernel (replaces up to 32 host-polled kernel+D2H iterations with ONE launch!)
// Uses block-per-job adaptive dynamic chunk stealing (chunk=8 on large frontiers, 1 on small frontiers) for low atomic traffic & balanced load.
__global__ void k_reach_expand_coop(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    FuncJob* __restrict__ d_flat_raw,
    TuEnv* __restrict__ d_envs,
    const uint32_t* __restrict__ d_sym_to_job,
    uint32_t max_syms_tu,
    uint32_t raw_total,
    uint32_t init_q_head,
    uint32_t max_iters,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_bfs_queue,
    uint32_t* __restrict__ d_q_tail,
    uint32_t* __restrict__ d_def_claimed,
    uint32_t* __restrict__ d_live_def_idx,
    uint32_t* __restrict__ d_live_def_cnt,
    uint32_t max_deferred,
    uint32_t* __restrict__ d_bfs_ring,
    uint32_t* __restrict__ d_iters_out)
{
    cg::grid_group grid = cg::this_grid();
    __shared__ uint32_t s_base;
    uint32_t q_head = init_q_head;
    uint32_t iters  = 0u;

    for (uint32_t iter = 0u; iter < max_iters; iter++) {
        uint32_t slot       = iter % 3u;
        uint32_t clear_slot = (iter + 1u) % 3u;
        if (blockIdx.x == 0u && threadIdx.x == 0u) atomicExch(d_bfs_ring + clear_slot, 0u);
        uint32_t q_tail = dev_ld_cg_u32(d_q_tail);
        if (q_tail > raw_total) q_tail = raw_total;
        grid.sync(); // Ensure ALL blocks snapshot identical q_tail & cleared ring slot BEFORE expanding!
        if (q_head >= q_tail) break;
        uint32_t front_cnt = q_tail - q_head;
        iters++;

        uint32_t chunk = (front_cnt >= gridDim.x * 16u) ? 8u : ((front_cnt >= gridDim.x * 4u) ? 2u : 1u);
        while (true) {
            if (threadIdx.x == 0u) s_base = atomicAdd(d_bfs_ring + slot, chunk);
            __syncthreads();
            uint32_t b_start = s_base;
            if (b_start >= front_cnt) break;
            uint32_t b_end = b_start + chunk;
            if (b_end > front_cnt) b_end = front_cnt;

            for (uint32_t b = b_start; b < b_end; b++) {
                uint32_t jid = dev_ld_cg_u32(d_bfs_queue + q_head + b);
                const FuncJob fj = d_flat_raw[jid];
                if (fj.body_start + threadIdx.x > fj.body_end) continue;

                uint32_t tu_id = fj.tu_id;
                const TuEnv& env = d_envs[tu_id];
                bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
                const uint8_t*  f_kind = in_pch ? pch_ts.d_kind : ts.d_kind;
                const uint32_t* f_off  = in_pch ? pch_ts.d_off  : ts.d_off;
                const uint32_t* f_len  = in_pch ? pch_ts.d_len  : ts.d_len;
                const uint64_t* f_val  = in_pch ? pch_ts.d_val  : ts.d_val;
                const char*     f_src  = in_pch ? pch_ts.d_src  : ts.d_src;
                const uint32_t* my_s2j = d_sym_to_job + (size_t)tu_id * max_syms_tu;
                uint32_t nsyms = (env.num_syms <= max_syms_tu) ? env.num_syms : max_syms_tu;
                const int32_t* sym_hash = env.sym_hash;
                const SymRec*  syms     = env.syms;
                uint32_t bs = fj.body_start;
                uint32_t be = fj.body_end;

                if (threadIdx.x == 0u && fj.sym_id < nsyms) {
                    const SymRec& self_s = syms[fj.sym_id];
                    if (self_s.type_id == UINT32_MAX && self_s.kind == SYM_FUNC && d_def_claimed) {
                        uint32_t didx = (uint32_t)self_s.val;
                        if (didx < max_deferred) {
                            uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                            if ((d_def_claimed[w] & bit) == 0u &&
                                (atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                if (pos < max_deferred) d_live_def_idx[pos] = didx;
                            }
                        }
                    } else if (fj.type_id == 0u && self_s.type_id != UINT32_MAX) {
                        d_flat_raw[jid].type_id = self_s.type_id;
                    }
                }

                for (uint32_t p = bs + threadIdx.x; p <= be; p += blockDim.x) {
                    uint8_t tk = __ldg(f_kind + p);
                    uint64_t h = 0ULL;
                    uint32_t len = 0u;
                    const char* tname = nullptr;
                    bool is_builtin_fn = false;
                    if (tk == TK_IDENT) {
                        if (p > bs) {
                            uint8_t prev = __ldg(f_kind + p - 1);
                            if (prev == TK_DOT || prev == TK_ARROW) continue;
                        }
                        h   = __ldg(f_val + p);
                        len = __ldg(f_len + p);
                    } else if (tk == TK_BUILTIN_MEMCPY || tk == TK_BUILTIN_MEMSET ||
                               tk == TK_BUILTIN_MEMMOVE || tk == TK_BUILTIN_MEMCMP || tk == TK_BUILTIN_STRLEN) {
                        static constexpr uint64_t H_MEMCPY  = fnv1a_cstr("memcpy");
                        static constexpr uint64_t H_MEMSET  = fnv1a_cstr("memset");
                        static constexpr uint64_t H_MEMMOVE = fnv1a_cstr("memmove");
                        static constexpr uint64_t H_MEMCMP  = fnv1a_cstr("memcmp");
                        static constexpr uint64_t H_STRLEN  = fnv1a_cstr("strlen");
                        h     = (tk == TK_BUILTIN_MEMCPY) ? H_MEMCPY : (tk == TK_BUILTIN_MEMSET) ? H_MEMSET :
                                (tk == TK_BUILTIN_MEMMOVE) ? H_MEMMOVE : (tk == TK_BUILTIN_MEMCMP) ? H_MEMCMP : H_STRLEN;
                        len   = (tk == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
                        tname = (tk == TK_BUILTIN_MEMCPY) ? "memcpy" : (tk == TK_BUILTIN_MEMSET) ? "memset" :
                                (tk == TK_BUILTIN_MEMMOVE) ? "memmove" : (tk == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
                        is_builtin_fn = true;
                    } else {
                        continue;
                    }
                    int32_t cur = __ldg(sym_hash + (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)));
                    int steps = 0;
                    while (cur >= 0 && (uint32_t)cur < nsyms && steps++ < 4096) {
                        const SymRec& s = syms[cur];
                        if (s.name_hash == h && s.name_len == len) {
                            uint32_t tjid = __ldg(my_s2j + cur);
                            bool is_def_proto = (tjid == UINT32_MAX) && (s.kind == SYM_FUNC) && (s.type_id == UINT32_MAX) && (d_def_claimed != nullptr);
                            if (tjid != UINT32_MAX || is_def_proto) {
                                bool is_direct_call = is_builtin_fn || (p + 1 <= be && __ldg(f_kind + p + 1) == TK_LPAREN);
                                if (tjid != UINT32_MAX && is_direct_call && (d_job_alive[tjid] & 5u) == 5u) break;
                                if (is_def_proto) {
                                    uint32_t didx = (uint32_t)s.val;
                                    if (didx < max_deferred && (d_def_claimed[didx >> 5] & (1u << (didx & 31u))) != 0u) break;
                                }
                                const char* sname = tu_str_ptr(env, ts.d_src, s.name_off);
                                const char* cmp_t = is_builtin_fn ? tname : (f_src + __ldg(f_off + p));
                                if (dev_streq(sname, len, cmp_t, len)) {
                                    if (tjid != UINT32_MAX) {
                                        if (is_direct_call) {
                                            if ((d_job_alive[tjid] & 4u) == 0u) atomicOr(&d_job_alive[tjid], 4u);
                                        } else {
                                            if (env.syms[cur].is_referenced == 0) {
                                                d_envs[tu_id].syms[cur].is_referenced = 1;
                                            }
                                        }
                                        if ((d_job_alive[tjid] & 1u) == 0u && (atomicOr(&d_job_alive[tjid], 1u) & 1u) == 0u) {
                                            uint32_t pos = atomicAdd(d_q_tail, 1u);
                                            if (pos < raw_total) d_bfs_queue[pos] = tjid;
                                        }
                                    } else {
                                        uint32_t didx = (uint32_t)s.val;
                                        if (didx < max_deferred) {
                                            uint32_t w = didx >> 5, bit = 1u << (didx & 31u);
                                            if ((atomicOr(d_def_claimed + w, bit) & bit) == 0u) {
                                                uint32_t pos = atomicAdd(d_live_def_cnt, 1u);
                                                if (pos < max_deferred) d_live_def_idx[pos] = didx;
                                            }
                                        }
                                    }
                                    break;
                                }
                            }
                        }
                        cur = s.next_hash;
                    }
                }
            }
            __syncthreads();
        }
        q_head = q_tail;
        __threadfence();
        grid.sync();
    }

    if (d_iters_out && blockIdx.x == 0u && threadIdx.x == 0u) {
        *d_iters_out = iters;
    }
}

__global__ void k_reach_prune_and_count(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    uint32_t num_tus,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_job_alive,
    uint32_t* __restrict__ d_live_tu_cnt)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t rs  = d_raw_tu_off[tu];
    uint32_t rc  = d_raw_tu_cnt[tu];
    TuEnv& env   = d_envs[tu];
    __shared__ uint32_t s_cnt;
    if (tid == 0u) s_cnt = 0u;
    __syncthreads();
    uint32_t local = 0u;
    for (uint32_t i = tid; i < rc; i += 256u) {
        uint32_t jid = rs + i;
        uint32_t alive = d_job_alive[jid];
        uint32_t sid = d_flat_raw[jid].sym_id;
        if (alive & 1u) {
            bool is_inline_only = ((d_flat_raw[jid].func_flags & 2u) != 0) && (env.syms[sid].is_referenced == 0);
            if (!is_inline_only) {
                d_job_alive[jid] = 2u; // mark standalone live for zero-env coalesced compaction!
                local++;
            } else {
                env.syms[sid].linkage = LINK_LOCAL;
                env.syms[sid].is_defined = 0;
            }
        } else {
            env.syms[sid].linkage = LINK_LOCAL;
            env.syms[sid].is_defined = 0;
        }
    }
    // Warp-shuffle reduce before block atomicAdd
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) local += __shfl_down_sync(0xFFFFFFFFu, local, off);
    if ((tid & 31u) == 0u && local > 0u) atomicAdd(&s_cnt, local);
    __syncthreads();
    if (tid == 0u) d_live_tu_cnt[tu] = s_cnt;
}

// 256-Thread Block-Parallel Order-Preserving Compaction (replaces 1-thread/TU serial loop!)
// Reads ONLY coalesced d_job_alive[rs+i] == 2u (zero d_envs random accesses -> 40x faster!)
__global__ void k_reach_compact_live(
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_raw_tu_off,
    const uint32_t* __restrict__ d_raw_tu_cnt,
    const uint32_t* __restrict__ d_live_tu_off,
    const uint32_t* __restrict__ d_live_tu_cnt,
    uint32_t num_tus,
    const uint32_t* __restrict__ d_job_alive,
    TuDesc* __restrict__ d_tus,
    FuncJob* __restrict__ d_live_jobs,
    uint32_t* __restrict__ d_sort_keys,
    uint32_t* __restrict__ d_sort_vals)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid  = threadIdx.x;
    uint32_t lane = tid & 31u;
    uint32_t wid  = tid >> 5;

    uint32_t rs = d_raw_tu_off[tu];
    uint32_t rc = d_raw_tu_cnt[tu];
    uint32_t dst_cur = d_live_tu_off[tu];
    uint32_t lcnt    = d_live_tu_cnt[tu];
    if (tid == 0u) {
        d_tus[tu].func_start = dst_cur;
        d_tus[tu].func_count = lcnt;
    }
    if (lcnt == 0u) return;

    __shared__ uint32_t s_warp[8];
    for (uint32_t base = 0u; base < rc; base += 256u) {
        uint32_t i = base + tid;
        bool keep = (i < rc) && (__ldg(d_job_alive + rs + i) == 2u);
        uint32_t mask = __ballot_sync(0xFFFFFFFFu, keep);
        uint32_t lane_off = (uint32_t)__popc(mask & ((1u << lane) - 1u));
        if (lane == 31u) s_warp[wid] = (uint32_t)__popc(mask);
        __syncthreads();
        if (wid == 0u) {
            uint32_t wv = (lane < 8u) ? s_warp[lane] : 0u;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wv, off);
                if (lane >= (uint32_t)off) wv += n;
            }
            if (lane < 8u) s_warp[lane] = wv;
        }
        __syncthreads();
        uint32_t w_off = (wid > 0u) ? s_warp[wid - 1u] : 0u;
        uint32_t chunk_tot = s_warp[7];
        if (keep) {
            uint32_t dst = dst_cur + w_off + lane_off;
            FuncJob fj = d_flat_raw[rs + i];
            d_live_jobs[dst] = fj;
            d_sort_keys[dst] = fj.tok_len;
            d_sort_vals[dst] = dst;
        }
        dst_cur += chunk_tot;
        __syncthreads();
    }
}


} // namespace

namespace arch_d {

static void ensure_reach_kernel_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        gpu_prefer_max_l1(k_classify_const_eval);
        gpu_prefer_max_l1(k_reach_expand_block);
    });
}

void launch_compact_and_seed_d(
    const FuncJob* d_raw_jobs, const uint32_t* d_tu_counts, const uint32_t* d_tu_offsets,
    uint32_t num_tus, uint32_t max_jobs_per_tu, uint32_t max_syms_tu,
    TuDesc* d_tus, const TuEnv* d_envs, FuncJob* d_flat_jobs,
    uint32_t* d_sym_to_job, uint32_t* d_job_alive,
    uint32_t* d_bfs_queue, uint32_t* d_q_tail)
{
    k_compact_and_seed_d<<<num_tus, 256>>>(
        d_raw_jobs, d_tu_counts, d_tu_offsets, num_tus, max_jobs_per_tu, max_syms_tu,
        d_tus, d_envs, d_flat_jobs, d_sym_to_job, d_job_alive, d_bfs_queue, d_q_tail);
}

void launch_reach_expand_block(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, TuEnv* d_envs,
    const uint32_t* d_sym_to_job, uint32_t max_syms_tu,
    const uint32_t* d_front_curr, uint32_t front_cnt,
    uint32_t* d_job_alive, uint32_t* d_bfs_queue, uint32_t* d_q_tail,
    uint32_t* d_def_claimed, uint32_t* d_live_def_idx,
    uint32_t* d_live_def_cnt, uint32_t max_deferred)
{
    if (front_cnt == 0u) return;
    ensure_reach_kernel_attrs();
    k_reach_expand_block<<<front_cnt, 128>>>(
        ts, pch_ts, d_flat_raw, d_envs, d_sym_to_job, max_syms_tu,
        d_front_curr, front_cnt, d_job_alive, d_bfs_queue, d_q_tail,
        d_def_claimed, d_live_def_idx, d_live_def_cnt, max_deferred);
}

bool launch_reach_expand_coop(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, TuEnv* d_envs,
    const uint32_t* d_sym_to_job, uint32_t max_syms_tu,
    uint32_t raw_total, uint32_t init_q_head, uint32_t max_iters,
    uint32_t* d_job_alive, uint32_t* d_bfs_queue, uint32_t* d_q_tail,
    uint32_t* d_def_claimed, uint32_t* d_live_def_idx,
    uint32_t* d_live_def_cnt, uint32_t max_deferred,
    uint32_t* d_bfs_ring, uint32_t* d_iters_out)
{
    static int s_coop_supported = 0;
    static int s_max_blocks_per_sm = 0;
    static std::once_flag s_bfs_coop_once;
    std::call_once(s_bfs_coop_once, []() {
        int dev = 0;
        cudaGetDevice(&dev);
        int coop = 0;
        if (cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, dev) == cudaSuccess && coop != 0) {
            gpu_prefer_max_l1(k_reach_expand_coop);
            int mb = 0;
            if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&mb, k_reach_expand_coop, 128, 0) == cudaSuccess && mb >= 1) {
                s_max_blocks_per_sm = mb;
                s_coop_supported = 1;
            }
        }
    });
    if (!s_coop_supported || s_max_blocks_per_sm <= 0 || max_iters == 0u) return false;
    uint32_t bpsm = (s_max_blocks_per_sm > 2) ? 2u : (uint32_t)s_max_blocks_per_sm;
    uint32_t grid_blocks = (uint32_t)gpu_dev_info().sm_count * bpsm;
    if (grid_blocks == 0u) return false;
    void* args[] = {
        &ts, &pch_ts, &d_flat_raw, &d_envs, &d_sym_to_job, &max_syms_tu,
        &raw_total, &init_q_head, &max_iters,
        &d_job_alive, &d_bfs_queue, &d_q_tail,
        &d_def_claimed, &d_live_def_idx, &d_live_def_cnt, &max_deferred, &d_bfs_ring, &d_iters_out
    };
    cudaError_t err = cudaLaunchCooperativeKernel(
        (const void*)k_reach_expand_coop,
        dim3(grid_blocks), dim3(128), args, 0, 0);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}

void launch_classify_trivial(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs)
{
    if (bfs_alive == 0u) return;
    k_classify_trivial<<<(bfs_alive + 127u) / 128u, 128>>>(
        ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
}

void launch_classify_filter(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs,
    uint32_t* d_const_cands, uint32_t* d_cand_slots, uint32_t* d_cand_cnt,
    PchClsMemo* d_pch_memo, uint32_t* d_pch_dups, uint32_t* d_pch_dup_slots,
    uint32_t* d_dup_cnt, uint32_t pass1_only_calls_inline2)
{
    if (bfs_alive == 0u) return;
    k_classify_filter<<<(bfs_alive + 127u) / 128u, 128>>>(
        ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs,
        d_const_cands, d_cand_slots, d_cand_cnt, d_pch_memo, d_pch_dups, d_pch_dup_slots,
        d_dup_cnt, pass1_only_calls_inline2);
}

void launch_match_cand_parens(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_const_cands, uint32_t n_cands)
{
    if (n_cands == 0u) return;
    k_match_cand_parens<<<(n_cands + 63u) / 64u, 64>>>(ts, pch_ts, d_flat_raw, d_const_cands, n_cands);
}

void launch_classify_const_eval(
    uint32_t workers,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_const_cands,
    const uint32_t* d_cand_slots, uint32_t n_cands,
    uint32_t* d_next_cand, TuEnv* d_envs, PchClsMemo* d_pch_memo,
    uint32_t* d_found_cnt, uint32_t* d_slow_trace)
{
    if (n_cands == 0u || workers == 0u) return;
    ensure_reach_kernel_attrs();
    k_classify_const_eval<<<workers, 1>>>(
        ts, pch_ts, d_flat_raw, d_const_cands, d_cand_slots, n_cands,
        d_next_cand, d_envs, d_pch_memo, d_found_cnt, d_slow_trace);
}

void launch_classify_scatter_pch(
    const FuncJob* d_flat_raw, const uint32_t* d_pch_dups,
    const uint32_t* d_pch_dup_slots, uint32_t n_dups,
    const PchClsMemo* d_pch_memo, TuEnv* d_envs)
{
    if (n_dups == 0u) return;
    k_classify_scatter_pch<<<(n_dups + 127u) / 128u, 128>>>(
        d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups, d_pch_memo, d_envs);
}

void launch_classify_inline4(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    const uint32_t* d_job_alive, uint32_t bfs_alive, TuEnv* d_envs)
{
    if (bfs_alive == 0u) return;
    k_classify_inline4<<<(bfs_alive + 127u) / 128u, 128>>>(
        ts, pch_ts, d_flat_raw, d_bfs_queue, d_job_alive, bfs_alive, d_envs);
}

void launch_reach_prune_and_count(
    const FuncJob* d_flat_raw, const uint32_t* d_raw_tu_off, const uint32_t* d_raw_tu_cnt,
    uint32_t num_tus, TuEnv* d_envs, uint32_t* d_job_alive, uint32_t* d_live_tu_cnt)
{
    k_reach_prune_and_count<<<num_tus, 256>>>(
        d_flat_raw, d_raw_tu_off, d_raw_tu_cnt, num_tus, d_envs, d_job_alive, d_live_tu_cnt);
}

void launch_reach_compact_live(
    const FuncJob* d_flat_raw, const uint32_t* d_raw_tu_off, const uint32_t* d_raw_tu_cnt,
    const uint32_t* d_live_tu_off, const uint32_t* d_live_tu_cnt,
    uint32_t num_tus, const uint32_t* d_job_alive, TuDesc* d_tus,
    FuncJob* d_live_jobs, uint32_t* d_sort_keys, uint32_t* d_sort_vals)
{
    k_reach_compact_live<<<num_tus, 256>>>(
        d_flat_raw, d_raw_tu_off, d_raw_tu_cnt, d_live_tu_off, d_live_tu_cnt,
        num_tus, d_job_alive, d_tus, d_live_jobs, d_sort_keys, d_sort_vals);
}

} // namespace arch_d
