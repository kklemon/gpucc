#include "backend/codegen/parse_ir.hpp"
#include "backend/shared/ir_rec.cuh"
#include "backend/shared/global_init.cuh"
#include "backend/codegen/func_compiler.cuh"
#include <mutex>

namespace {
// Kernel D1: Zero-Divergence 1-Warp-Per-Function Parser -> Compact Flat IR Arena!
// Launched as <<<min(total_funcs, 640), 1>>> (up to 640 independent warps across 40 SMs = 16 blocks/SM, ZERO divergence!).
// Warp-cooperative ballot-accelerated `(` <-> `)` and `[` <-> `]` matcher for all live functions!
// Populates `ts.d_match` & `pch_ts.d_match` in <0.4ms so O(1) paren peeling, const_memo, & paren fast-paths fire!
__global__ void k_match_func_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const TuEnv* __restrict__ d_envs,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    const uint32_t* __restrict__ d_job_par_id,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    uint32_t* __restrict__ d_wave_has_asm)
{
    __shared__ uint32_t s_pstack[4][128];
    __shared__ uint32_t s_bstack[4][64];
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t* pstk = s_pstack[wid];
    uint32_t* bstk = s_bstack[wid];

    while (true) {
        uint32_t slot = 0u;
        if (lane == 0u) slot = atomicAdd(d_next_job, 1u);
        slot = __shfl_sync(0xFFFFFFFFu, slot, 0);
        if (slot >= num_jobs) break;
        uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
        const FuncJob fj = d_jobs[jid];
        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
        if (in_pch && (fj.func_flags & 2048u)) continue; // Same-PCH canonical job already matches pch_ts.d_match!
        if (d_job_par_id) {
            uint32_t pst = d_job_par_id[jid];
            if (pst == 0xFFFFFFFCu) {
                // Lean already compiled this job! Only match parens if it may be inlined into a full-compiler caller!
                uint8_t ia = (d_envs && fj.sym_id < d_envs[fj.tu_id].max_syms)
                             ? d_envs[fj.tu_id].syms[fj.sym_id].is_inline_asm : 0u;
                if (ia != 1u && ia != 4u) continue;
            }
        }
        const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
        uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
        uint32_t bs = fj.body_start;
        uint32_t be = fj.body_end;
        if (!match || bs >= be) continue;

        int psp = 0, bsp = 0;
        for (uint32_t base = bs; base <= be; base += 32u) {
            uint32_t p = base + lane;
            uint8_t k = (p <= be) ? __ldg(kinds + p) : 0u;
            uint32_t lp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LPAREN);
            uint32_t rp_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RPAREN);
            uint32_t p_mask  = lp_mask | rp_mask;
            uint32_t lb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_LBRACK);
            uint32_t rb_mask = __ballot_sync(0xFFFFFFFFu, k == TK_RBRACK);
            uint32_t b_mask  = lb_mask | rb_mask;
            if (d_wave_has_asm && __any_sync(0xFFFFFFFFu, k == TK_ASM)) {
                if (lane == 0u) atomicOr(d_wave_has_asm, 1u);
            }
            if (lane == 0u) {
                while (p_mask) {
                    int bit = __ffs(p_mask) - 1;
                    p_mask &= (p_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lp_mask & (1u << bit)) {
                        if (psp < 128) pstk[psp] = idx;
                        psp++;
                    } else if (psp > 0) {
                        psp--;
                        if (psp < 128) {
                            uint32_t lp = pstk[psp];
                            match[lp]  = idx;
                            match[idx] = lp;
                        }
                    }
                }
                while (b_mask) {
                    int bit = __ffs(b_mask) - 1;
                    b_mask &= (b_mask - 1u);
                    uint32_t idx = base + (uint32_t)bit;
                    if (lb_mask & (1u << bit)) {
                        if (bsp < 64) bstk[bsp] = idx;
                        bsp++;
                    } else if (bsp > 0) {
                        bsp--;
                        if (bsp < 64) {
                            uint32_t lb = bstk[bsp];
                            match[lb]  = idx;
                            match[idx] = lb;
                        }
                    }
                }
            }
        }
    }
}

// Match `(` <-> `)` & `[` <-> `]` for pruned inline-only helpers (`is_inline_asm == 1`) that get inlined into callers!
// Runs ONLY on `bfs_alive` functions (~55K instead of 3.04M)!
__global__ void k_match_inline_helper_parens(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_bfs_queue,
    uint32_t bfs_alive,
    uint32_t* __restrict__ d_wave_has_asm)
{
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bfs_alive) return;
    uint32_t jid = d_bfs_queue[idx];
    const FuncJob fj = d_flat_raw[jid];
    if (!(fj.func_flags & 2u)) return; // only pruned inline-only helpers (standalone live funcs matched above!)
    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t* kinds = in_pch ? pch_ts.d_kind : ts.d_kind;
    uint32_t*      match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start, be = fj.body_end;
    if (!match || bs >= be) return;
    uint32_t pstk[64], bstk[32];
    int psp = 0, bsp = 0;
    for (uint32_t p = bs; p <= be; p++) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASM && d_wave_has_asm) atomicOr(d_wave_has_asm, 1u);
        if (k == TK_LPAREN) { if (psp < 64) pstk[psp] = p; psp++; }
        else if (k == TK_RPAREN && psp > 0) { psp--; if (psp < 64) { uint32_t lp = pstk[psp]; match[lp] = p; match[p] = lp; } }
        else if (k == TK_LBRACK) { if (bsp < 32) bstk[bsp] = p; bsp++; }
        else if (k == TK_RBRACK && bsp > 0) { bsp--; if (bsp < 32) { uint32_t lb = bstk[bsp]; match[lb] = p; match[p] = lb; } }
    }
}


// Intra-Function Parallel ParseIR Planner (PAR_SWITCH / PAR_IFCHAIN / PAR_SEQ)
// Scans top <= PAR_MAX_FUNCS heavy functions (>= 2000 toks) in < 0.1ms using O(1) d_match jumps!
// ============================================================
__device__ __forceinline__ bool par_is_possible_decl_start(
    const uint8_t* __restrict__ kinds, uint32_t p, uint32_t be)
{
    uint8_t k = __ldg(kinds + p);
    switch (k) {
        case TK_AUTO: case TK_BOOL: case TK_CHAR_KW: case TK_COMPLEX:
        case TK_CONST: case TK_DOUBLE: case TK_ENUM: case TK_EXTERN:
        case TK_FLOAT_KW: case TK_INLINE: case TK_INT_KW: case TK_LONG:
        case TK_REGISTER: case TK_RESTRICT: case TK_SHORT: case TK_SIGNED:
        case TK_STATIC: case TK_STRUCT: case TK_TYPEDEF: case TK_UNION:
        case TK_UNSIGNED: case TK_VOID: case TK_VOLATILE:
        case TK_ATTRIBUTE: case TK_EXTENSION: case TK_TYPEOF:
        case TK_ALIGNAS: case TK_NORETURN: case TK_THREAD:
        case TK_BUILTIN_VA_LIST: case TK_AUTO_TYPE:
            return true;
        case TK_IDENT:
            if (p + 1u < be) {
                uint8_t k1 = __ldg(kinds + p + 1u);
                if (k1 == TK_IDENT || k1 == TK_STAR || k1 == TK_CONST ||
                    k1 == TK_VOLATILE || k1 == TK_RESTRICT || k1 == TK_ATTRIBUTE) {
                    return true;
                }
            }
            return false;
        default:
            return false;
    }
}

__device__ bool par_advance_stmt(
    const uint8_t* __restrict__ kinds,
    const uint32_t* __restrict__ match,
    uint32_t& p, uint32_t be, int depth)
{
    if (depth > 32 || p >= be) return false;
    // Consume leading `ident:` labels
    while (p + 1u < be && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_COLON) {
        p += 2u;
    }
    if (p >= be) return true;
    uint8_t k = __ldg(kinds + p);
    if (k == TK_SEMI) { p++; return true; }
    if (k == TK_LBRACE) {
        uint32_t rb = __ldg(match + p);
        if (rb == UINT32_MAX || rb >= be) return false;
        p = rb + 1u;
        return true;
    }
    if (k == TK_IF) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        while (p < be && __ldg(kinds + p) == TK_ELSE) {
            p++;
            if (p < be && __ldg(kinds + p) == TK_IF) {
                p++;
                if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
                uint32_t rp2 = __ldg(match + p);
                if (rp2 == UINT32_MAX || rp2 >= be) return false;
                p = rp2 + 1u;
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
            } else {
                if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
                break;
            }
        }
        return true;
    }
    if (k == TK_WHILE || k == TK_FOR || k == TK_SWITCH) {
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        return par_advance_stmt(kinds, match, p, be, depth + 1);
    }
    if (k == TK_DO) {
        p++;
        if (!par_advance_stmt(kinds, match, p, be, depth + 1)) return false;
        if (p >= be || __ldg(kinds + p) != TK_WHILE) return false;
        p++;
        if (p >= be || __ldg(kinds + p) != TK_LPAREN) return false;
        uint32_t rp = __ldg(match + p);
        if (rp == UINT32_MAX || rp >= be) return false;
        p = rp + 1u;
        if (p < be && __ldg(kinds + p) == TK_SEMI) p++;
        return true;
    }
    // Expression statement / declaration / return / goto / asm -> scan to `;` using O(1) match jumps!
    while (p < be) {
        uint8_t tk = __ldg(kinds + p);
        if (tk == TK_SEMI) { p++; return true; }
        if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m == UINT32_MAX || m >= be) return false;
            p = m + 1u;
            continue;
        }
        if (tk == TK_RBRACE) return false;
        p++;
    }
    return false;
}



__global__ void k_par_plan_splits(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    const FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t cand_n,
    uint32_t par_min_toks,
    uint32_t par_min_region,
    ParFuncDesc* __restrict__ d_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t max_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    uint32_t* __restrict__ d_solo_ids,
    uint32_t* __restrict__ d_solo_toks,
    uint32_t* __restrict__ d_par_toks,
    uint32_t* __restrict__ d_par_ctrl) // [0]=n_par_funcs, [1]=n_par_chunks, [2]=sw_cnt, [3]=if_cnt, [4]=seq_cnt, [5]=has_asm, [6]=n_fb, [7]=n_solo
{
    __shared__ uint32_t s_cs[1024];
    __shared__ uint32_t s_ce[1024];
    __shared__ uint32_t s_if_cs[1024];
    __shared__ uint32_t s_if_ce[1024];
    __shared__ uint8_t  s_fl[1024]; // bit0=maybe_decl, bit1=has_term, bit2=starts_with_label

    uint32_t slot = blockIdx.x;
    if (slot >= cand_n || threadIdx.x != 0) return;

    uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[slot] : slot;
    const FuncJob fj = d_jobs[jid];
    if ((fj.func_flags & 512u) || (d_job_par_id && d_job_par_id[jid] != UINT32_MAX)) return; // ICF dup or Lean-completed skipped!
    uint32_t sw_min_toks = par_min_toks;
    if (fj.tok_len < sw_min_toks) {
        if (fj.tok_len >= 1800u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }
    bool allow_seq_split = (fj.tok_len >= par_min_toks);

    bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_kind != nullptr);
    const uint8_t*  kinds = in_pch ? pch_ts.d_kind  : ts.d_kind;
    const uint32_t* match = in_pch ? pch_ts.d_match : ts.d_match;
    uint32_t bs = fj.body_start;
    uint32_t be = fj.body_end;
    if (!match || bs + 2u >= be || __ldg(kinds + bs) != TK_LBRACE || __ldg(kinds + be) != TK_RBRACE) {
        if (fj.tok_len >= 1024u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint8_t  mode = PAR_NONE;
    uint32_t split_lb = bs, split_rb = be;
    uint32_t seq_s = 0, seq_e = 0;
    uint32_t num_chunks = 0;
    uint32_t c_starts[PAR_MAX_CHUNKS_PER_FUNC];
    uint32_t c_ends[PAR_MAX_CHUNKS_PER_FUNC];

    auto partition_items = [&](const uint32_t* cs, const uint32_t* ce, uint32_t n_items, uint32_t total_span) -> uint32_t {
        if (n_items < 2u || total_span < par_min_region) return 0u;
        uint32_t target_chunk = (cand_n <= 64u) ? 256u : PAR_TARGET_CHUNK_TOKS;
        uint32_t k_tgt = total_span / target_chunk;
        if (k_tgt < 2u) k_tgt = 2u;
        if (k_tgt > PAR_MAX_CHUNKS_PER_FUNC) k_tgt = PAR_MAX_CHUNKS_PER_FUNC;
        if (k_tgt > n_items) k_tgt = n_items;
        uint32_t tgt_sz = (total_span + k_tgt - 1u) / k_tgt;
        uint32_t nc = 0;
        uint32_t i = 0;
        while (i < n_items && nc < PAR_MAX_CHUNKS_PER_FUNC) {
            uint32_t st = cs[i];
            uint32_t en = ce[i];
            if (nc + 1u == PAR_MAX_CHUNKS_PER_FUNC) {
                en = ce[n_items - 1u];
                c_starts[nc] = st;
                c_ends[nc]   = en;
                nc++;
                break;
            }
            i++;
            while (i < n_items && (en - st) < tgt_sz) {
                if (nc == 0u && i + 1u == n_items && (en - st) >= 256u) break;
                en = ce[i];
                i++;
            }
            c_starts[nc] = st;
            c_ends[nc]   = en;
            nc++;
        }
        return nc;
    };

    auto try_seq_block = [&](uint32_t blk_lb, uint32_t blk_rb, bool allow_ifchain) -> bool {
        uint32_t n_stmts = 0;
        uint32_t p = blk_lb + 1u;
        bool ok_walk = true;
        uint32_t big_if_s = 0, big_if_e = 0, big_if_len = 0;
        while (p < blk_rb && n_stmts < 1024u) {
            uint32_t st = p;
            uint8_t k0 = __ldg(kinds + st);
            bool starts_lbl = (st + 1u < blk_rb && k0 == TK_IDENT && __ldg(kinds + st + 1u) == TK_COLON);
            uint32_t q = st;
            while (q + 1u < blk_rb && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_COLON) q += 2u;
            uint8_t k_after_lbl = (q < blk_rb) ? __ldg(kinds + q) : TK_EOF;
            bool mdecl = (q < blk_rb) && par_is_possible_decl_start(kinds, q, blk_rb);
            bool is_term = (k_after_lbl == TK_RETURN || k_after_lbl == TK_GOTO || k_after_lbl == TK_BREAK || k_after_lbl == TK_CONTINUE);
            if (!par_advance_stmt(kinds, match, p, blk_rb, 0) || p <= st) { ok_walk = false; break; }
            // Treat `x &= const_zero;` (Linux `ia32_frame &= ...` / `ia32_fxstate &= ...`) as a PAR_SEQ barrier
            // so it executes in the skeleton before snapshot_par_state!
            if (!mdecl && q + 1u < p && __ldg(kinds + q) == TK_IDENT && __ldg(kinds + q + 1u) == TK_AND_ASSIGN) {
                mdecl = true;
            }
            s_cs[n_stmts] = st;
            s_ce[n_stmts] = p;
            s_fl[n_stmts] = (mdecl ? 1u : 0u) | (is_term ? 2u : 0u) | (starts_lbl ? 4u : 0u);
            n_stmts++;
            if (allow_ifchain && !starts_lbl && k_after_lbl == TK_IF && (p - st) > big_if_len) {
                big_if_len = p - st;
                big_if_s   = st;
                big_if_e   = p;
            }
        }
        if (!ok_walk) return false;

        // Giant top-level `if (...) ... else if (...) ...` chain!
        if (allow_ifchain && big_if_len >= par_min_region && big_if_len * 2u >= fj.tok_len) {
            uint32_t n_arms = 0;
            uint32_t ip = big_if_s;
            bool ok_if = true;
            while (ip < big_if_e && __ldg(kinds + ip) == TK_IF && n_arms < 1024u) {
                uint32_t a_if = ip;
                ip++;
                if (ip >= big_if_e || __ldg(kinds + ip) != TK_LPAREN) { ok_if = false; break; }
                uint32_t rp = __ldg(match + ip);
                if (rp == UINT32_MAX || rp >= big_if_e) { ok_if = false; break; }
                ip = rp + 1u;
                if (!par_advance_stmt(kinds, match, ip, big_if_e, 0)) { ok_if = false; break; }
                uint32_t a_end = ip;
                s_if_cs[n_arms] = a_if;
                s_if_ce[n_arms] = a_end;
                n_arms++;
                if (ip < big_if_e && __ldg(kinds + ip) == TK_ELSE) {
                    if (ip + 1u < big_if_e && __ldg(kinds + ip + 1u) == TK_IF) {
                        ip++;
                        continue;
                    } else {
                        s_if_ce[n_arms - 1u] = big_if_e;
                        ip = big_if_e;
                        break;
                    }
                } else {
                    break;
                }
            }
            if (ok_if && n_arms >= 3u) {
                uint32_t nc = partition_items(s_if_cs, s_if_ce, n_arms, big_if_len);
                if (nc >= 2u) {
                    mode       = PAR_IFCHAIN;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = big_if_s;
                    seq_e      = big_if_e;
                    num_chunks = nc;
                    return true;
                }
            }
        }

        // Giant contiguous non-declaration statement run (`PAR_SEQ`)!
        if (n_stmts >= 2u) {
            uint32_t best_r0 = 0, best_r1 = 0, best_rlen = 0;
            uint32_t cur_r0 = 0;
            for (uint32_t i = 0; i <= n_stmts; i++) {
                bool split_here = (i == n_stmts) || ((s_fl[i] & 1u) != 0);
                if (!split_here && i > cur_r0 && (s_fl[i - 1u] & 2u) && !(s_fl[i] & 4u)) {
                    split_here = true;
                }
                if (split_here) {
                    if (i > cur_r0 + 1u) {
                        uint32_t rlen = s_ce[i - 1u] - s_cs[cur_r0];
                        if (rlen > best_rlen) {
                            best_rlen = rlen;
                            best_r0   = cur_r0;
                            best_r1   = i;
                        }
                    }
                    cur_r0 = (i < n_stmts && (s_fl[i] & 1u)) ? (i + 1u) : i;
                }
            }
            if (best_rlen >= par_min_region && best_rlen * 3u >= fj.tok_len && (best_r1 - best_r0) >= 2u) {
                uint32_t m = best_r1 - best_r0;
                for (uint32_t i = 0; i < m; i++) {
                    s_cs[i] = s_cs[best_r0 + i];
                    s_ce[i] = s_ce[best_r0 + i];
                }
                uint32_t nc = partition_items(s_cs, s_ce, m, best_rlen);
                if (nc >= 2u) {
                    mode       = PAR_SEQ;
                    split_lb   = blk_lb;
                    split_rb   = blk_rb;
                    seq_s      = s_cs[0];
                    seq_e      = s_ce[m - 1u];
                    num_chunks = nc;
                    return true;
                }
            }
        }
        return false;
    };

    // Priority 1: Search for largest giant `switch (expr) { ... }` AND largest giant loop `{ ... }` body in ONE fast O(1)-jump scan!
    uint32_t best_sw_lb = 0, best_sw_rb = 0, best_sw_len = 0;
    uint32_t best_lp_lb = 0, best_lp_rb = 0, best_lp_len = 0;
    for (uint32_t p = bs + 1u; p < be; ) {
        uint8_t k = __ldg(kinds + p);
        if (k == TK_ASSIGN && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t rb = __ldg(match + p + 1u);
            if (rb != UINT32_MAX && rb < be) { p = rb + 1u; continue; }
        }
        if (k == TK_SWITCH && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t sl = rb - lb;
                    if (sl > best_sw_len) {
                        best_sw_len = sl;
                        best_sw_lb  = lb;
                        best_sw_rb  = rb;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if ((k == TK_FOR || k == TK_WHILE) && p + 2u < be && __ldg(kinds + p + 1u) == TK_LPAREN) {
            uint32_t rp = __ldg(match + p + 1u);
            if (rp != UINT32_MAX && rp + 1u < be && __ldg(kinds + rp + 1u) == TK_LBRACE) {
                uint32_t lb = rp + 1u;
                uint32_t rb = __ldg(match + lb);
                if (rb != UINT32_MAX && rb < be) {
                    uint32_t ll = rb - lb;
                    if (ll > best_lp_len) {
                        best_lp_len = ll;
                        best_lp_lb  = lb;
                        best_lp_rb  = rb;
                    }
                }
            }
            if (rp != UINT32_MAX && rp < be) { p = rp + 1u; continue; }
        }
        if (k == TK_DO && p + 1u < be && __ldg(kinds + p + 1u) == TK_LBRACE) {
            uint32_t lb = p + 1u;
            uint32_t rb = __ldg(match + lb);
            if (rb != UINT32_MAX && rb < be) {
                uint32_t ll = rb - lb;
                if (ll > best_lp_len) {
                    best_lp_len = ll;
                    best_lp_lb  = lb;
                    best_lp_rb  = rb;
                }
            }
        }
        if (k == TK_LPAREN || k == TK_LBRACK) {
            uint32_t m = __ldg(match + p);
            if (m != UINT32_MAX && m < be) { p = m + 1u; continue; }
        }
        p++;
    }

    if (best_sw_len >= par_min_region && best_sw_len * 2u >= fj.tok_len) {
        auto skip_inner_switch = [&](uint32_t& pos, uint32_t lim) {
            pos++; // consume TK_SWITCH
            if (pos < lim && __ldg(kinds + pos) == TK_LPAREN) {
                uint32_t sp = __ldg(match + pos);
                if (sp != UINT32_MAX && sp < lim) {
                    pos = sp + 1u;
                } else {
                    int pd = 1; pos++;
                    while (pos < lim && pd > 0) {
                        uint8_t pk = __ldg(kinds + pos++);
                        if (pk == TK_LPAREN) pd++;
                        else if (pk == TK_RPAREN) pd--;
                    }
                }
            }
            if (pos < lim && __ldg(kinds + pos) == TK_LBRACE) {
                uint32_t sb = __ldg(match + pos);
                if (sb != UINT32_MAX && sb < lim) { pos = sb + 1u; return; }
            }
            // Single-statement inner `switch (x) case 0: ...;` without `{}`
            while (pos < lim && (__ldg(kinds + pos) == TK_CASE || __ldg(kinds + pos) == TK_DEFAULT)) {
                pos++;
                while (pos < lim && __ldg(kinds + pos) != TK_COLON) {
                    uint8_t ck = __ldg(kinds + pos);
                    if (ck == TK_LPAREN || ck == TK_LBRACK) {
                        uint32_t cm = __ldg(match + pos);
                        if (cm != UINT32_MAX && cm < lim) { pos = cm + 1u; continue; }
                    }
                    pos++;
                }
                if (pos < lim && __ldg(kinds + pos) == TK_COLON) pos++;
            }
        };
        uint32_t n_arms = 0;
        uint32_t p = best_sw_lb + 1u;
        bool prev_was_case_colon = false;
        while (p < best_sw_rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_SWITCH) {
                skip_inner_switch(p, best_sw_rb);
                prev_was_case_colon = false;
                continue;
            }
            if (k == TK_LBRACE || k == TK_LPAREN || k == TK_LBRACK) {
                uint32_t m = __ldg(match + p);
                if (m == UINT32_MAX || m >= best_sw_rb) { n_arms = 0; break; }
                // Abort PAR_SWITCH only if a `{ ... }` BEFORE the first top-level `case` contains `case`/`default`
                // (pre-arm skeleton would drop those cases; post-arm `{ ... case X: ... }` like sqlite3VdbeExec's
                // OP_SorterNext/OP_Prev/OP_Next is compiled inside a single chunk and preserves all nested cases!).
                if (k == TK_LBRACE && n_arms == 0u) {
                    bool duff = false;
                    uint32_t q = p + 1u;
                    while (q < m) {
                        uint8_t qk = __ldg(kinds + q);
                        if (qk == TK_SWITCH) {
                            skip_inner_switch(q, m);
                            continue;
                        } else if (qk == TK_CASE || qk == TK_DEFAULT) {
                            duff = true; break;
                        }
                        q++;
                    }
                    if (duff) { n_arms = 0; break; }
                }
                p = m + 1u;
                prev_was_case_colon = false;
                continue;
            }
            if (k == TK_CASE || k == TK_DEFAULT) {
                if (!prev_was_case_colon && n_arms < 1024u) {
                    s_cs[n_arms++] = p;
                }
                p++;
                while (p < best_sw_rb) {
                    uint8_t ck = __ldg(kinds + p);
                    if (ck == TK_LPAREN || ck == TK_LBRACK) {
                        uint32_t m = __ldg(match + p);
                        if (m == UINT32_MAX || m >= best_sw_rb) { p = best_sw_rb; break; }
                        p = m + 1u; continue;
                    }
                    if (ck == TK_COLON) { p++; break; }
                    p++;
                }
                prev_was_case_colon = true;
                continue;
            }
            prev_was_case_colon = false;
            p++;
        }
        if (n_arms >= 2u) {
            for (uint32_t i = 0; i < n_arms; i++) {
                s_ce[i] = (i + 1u < n_arms) ? s_cs[i + 1u] : best_sw_rb;
            }
            uint32_t span = best_sw_rb - s_cs[0];
            uint32_t nc = partition_items(s_cs, s_ce, n_arms, span);
            if (nc >= 2u) {
                mode       = PAR_SWITCH;
                split_lb   = best_sw_lb;
                split_rb   = best_sw_rb;
                seq_s      = s_cs[0];
                seq_e      = best_sw_rb;
                num_chunks = nc;
            }
        }
    }

    // Priority 2 (PAR_IFCHAIN) & Priority 3 (top-level PAR_SEQ) — gated by `allow_seq_split` (`par_min_toks`)
    // so mid-sized Linux functions relying on sequential local const-prop (`signal.c` `ia32_fxstate`) stay unsplit!
    if (mode == PAR_NONE && allow_seq_split) {
        try_seq_block(bs, be, true);
    }
    // Priority 4 (giant loop `{ ... }` body PAR_SEQ or PAR_IFCHAIN, e.g. blake2s_compress_generic, KeccakF1600Step!)
    if (mode == PAR_NONE && allow_seq_split && best_lp_len >= par_min_region && best_lp_len * 2u >= fj.tok_len) {
        try_seq_block(best_lp_lb, best_lp_rb, true);
    }

    // Priority 5: Iteratively peel single dominant inner `{ ... }` block (up to 4 levels deep!)
    // Splits `xbr_filter` (for -> for -> if/else if) and `planarCopyWrapper` (for -> else -> if -> if/else if)!
    if (mode == PAR_NONE && allow_seq_split) {
        uint32_t cur_lb = bs, cur_rb = be;
        for (int peel = 0; peel < 4 && mode == PAR_NONE; peel++) {
            uint32_t sub_lb = 0, sub_rb = 0, sub_len = 0;
            uint32_t p = cur_lb + 1u;
            while (p < cur_rb) {
                uint8_t k = __ldg(kinds + p);
                if (k == TK_ASSIGN && p + 1u < cur_rb && __ldg(kinds + p + 1u) == TK_LBRACE) {
                    uint32_t m = __ldg(match + p + 1u);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LPAREN || k == TK_LBRACK) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) { p = m + 1u; continue; }
                }
                if (k == TK_LBRACE) {
                    uint32_t m = __ldg(match + p);
                    if (m != UINT32_MAX && m < cur_rb) {
                        uint32_t sl = m - p;
                        if (sl > sub_len) { sub_len = sl; sub_lb = p; sub_rb = m; }
                        p = m + 1u;
                        continue;
                    }
                }
                p++;
            }
            if (sub_len < par_min_region || sub_len * 2u < fj.tok_len) break;
            if (try_seq_block(sub_lb, sub_rb, true)) break;
            cur_lb = sub_lb; cur_rb = sub_rb;
        }
    }

    if (mode == PAR_NONE || num_chunks < 2u) {
        if (fj.tok_len >= 1200u && d_solo_ids && d_solo_toks) {
            uint32_t si = atomicAdd(&d_par_ctrl[7], 1u);
            if (si < SOLO_MAX_ITEMS) {
                d_solo_ids[si]  = jid;
                d_solo_toks[si] = fj.tok_len;
                d_job_par_id[jid] = 0xFFFFFFFEu;
            }
        }
        return;
    }

    uint32_t pfid = atomicAdd(&d_par_ctrl[0], 1u);
    if (pfid >= PAR_MAX_FUNCS) return;
    if (d_par_toks) d_par_toks[pfid] = fj.tok_len;
    uint32_t cbase = atomicAdd(&d_par_ctrl[1], num_chunks);
    if (cbase + num_chunks > max_par_chunks) {
        ParFuncDesc& pd = d_par_funcs[pfid];
        pd.jid = jid; pd.mode = PAR_NONE; pd.num_chunks = 0; pd.chunk_base = 0; pd.skel_ok = 0;
        d_job_par_id[jid] = pfid;
        return;
    }

    if (mode == PAR_SWITCH) atomicAdd(&d_par_ctrl[2], 1u);
    else if (mode == PAR_IFCHAIN) atomicAdd(&d_par_ctrl[3], 1u);
    else atomicAdd(&d_par_ctrl[4], 1u);

    ParFuncDesc& pd = d_par_funcs[pfid];
    pd.jid          = jid;
    pd.mode         = mode;
    pd.has_outer_loop = 0;
    pd.has_const_local = 0;
    pd.split_lbrace = split_lb;
    pd.split_rbrace = split_rb;
    pd.seq_start_tok = seq_s;
    pd.seq_end_tok   = seq_e;
    pd.num_chunks   = num_chunks;
    pd.chunk_base   = cbase;
    pd.skel_ok      = 0;
    for (uint32_t c = 0; c < num_chunks; c++) {
        pd.chunk_start[c] = c_starts[c];
        pd.chunk_end[c]   = c_ends[c];
        uint32_t cid = cbase + c;
        ParChunkResult& cr = d_par_chunks[cid];
        cr.par_fid    = pfid;
        cr.chunk_idx  = c;
        cr.tok_start  = c_starts[c];
        cr.tok_end    = c_ends[c];
        cr.ir_off     = 0;
        cr.ir_len     = 0;
        cr.abort_flag = 0;
        cr.err_code   = 0;
    }
    d_job_par_id[jid] = pfid;
}

// Build `(pch_id, tu_id, desc tok_len)` sort keys for active non-ICF jobs so both `parse_lean` and
// `k_arch_d_parse_to_ir` bulk waves sweep through 1-2 PCHs / ~100 TUs inside GA102's 2 MB dTLB & 6 MB L2!
__global__ void k_build_tu_order(
    const FuncJob* __restrict__ d_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    const uint32_t* __restrict__ d_job_par_id,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_keys_in,
    uint32_t* __restrict__ d_vals_in)
{
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    d_vals_in[jid] = jid;
    if (d_job_par_id && d_job_par_id[jid] != UINT32_MAX) {
        d_keys_in[jid] = 0u; // ICF dup -> sorted to very end, never touched!
        return;
    }
    const FuncJob fj = d_jobs[jid];
    int32_t pid = d_tu_pch_id ? (int32_t)d_tu_pch_id[fj.tu_id] : -1;
    // 4-Tier LPT + `(pch_id, tu_id)` locality key:
    // Heavy/medium tiers run FIRST (zero LPT tail stragglers!), while functions inside each tier stay
    // TU-contiguous so SMEM sym/field caches + GA102 L2/dTLB remain hot across batches of same-TU functions!
    uint32_t tier = (fj.tok_len >= 512u) ? 3u : (fj.tok_len >= 192u) ? 2u : (fj.tok_len >= 64u) ? 1u : 0u;
    uint32_t p_inv  = 63u - ((uint32_t)(pid + 1) & 63u);
    uint32_t tu_inv = 32767u - (fj.tu_id & 32767u);
    uint32_t t_bits = (fj.tok_len >= 1020u) ? 255u : (fj.tok_len >> 2);
    d_keys_in[jid] = 0x80000000u | (tier << 29) | (p_inv << 23) | (tu_inv << 8) | t_bits;
}

// Single-CTA GPU Shared-Memory Bitonic Sort (< 6 us, ZERO D2H+H2D round-trips!)
// Modeled on gpuvm/src/engine_arch_c.cu:67-109.
// CTA 0 sorts d_skel_order[0..n_par_funcs) descending by token length (input in d_skel_order[i] = toks -> output = pfid order).
// CTA 1 sorts d_solo_ids[0..n_solo_total) descending by d_solo_toks[i].
__global__ void k_par_sort_sched(
    uint32_t* __restrict__ d_skel_order,
    uint32_t* __restrict__ d_solo_ids,
    const uint32_t* __restrict__ d_solo_toks,
    const uint32_t* __restrict__ d_par_ctrl)
{
    __shared__ uint32_t s_keys[PAR_MAX_FUNCS];
    __shared__ uint32_t s_vals[PAR_MAX_FUNCS];
    uint32_t tid = threadIdx.x;
    bool is_solo = (blockIdx.x == 1u);
    uint32_t n = is_solo ? d_par_ctrl[7] : d_par_ctrl[0];
    uint32_t lim = is_solo ? SOLO_MAX_ITEMS : PAR_MAX_FUNCS;
    if (n > lim) n = lim;
    if (n == 0u) return;
    if (n == 1u) {
        if (!is_solo && tid == 0u) d_skel_order[0] = 0u;
        return;
    }

    uint32_t pow2 = 1u;
    while (pow2 < n) pow2 <<= 1;
    for (uint32_t i = tid; i < pow2; i += blockDim.x) {
        if (i < n) {
            s_keys[i] = is_solo ? d_solo_toks[i] : d_skel_order[i];
            s_vals[i] = is_solo ? d_solo_ids[i]  : i;
        } else {
            s_keys[i] = 0u;
            s_vals[i] = UINT32_MAX;
        }
    }
    __syncthreads();

    // Parallel Bitonic Sort descending by s_keys[i]
    for (uint32_t k = 2u; k <= pow2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t i = tid; i < pow2; i += blockDim.x) {
                uint32_t ixj = i ^ j;
                if (ixj > i) {
                    bool desc = ((i & k) == 0u);
                    uint32_t ki = s_keys[i], kj = s_keys[ixj];
                    if ((desc && ki < kj) || (!desc && ki > kj)) {
                        s_keys[i] = kj; s_keys[ixj] = ki;
                        uint32_t vi = s_vals[i]; s_vals[i] = s_vals[ixj]; s_vals[ixj] = vi;
                    }
                }
            }
            __syncthreads();
        }
    }

    uint32_t* dst = is_solo ? d_solo_ids : d_skel_order;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        dst[i] = s_vals[i];
    }
}

// O(log2 K) Balanced Binary-Search + Contiguous-Range Switch Dispatch Emitter for PAR_SWITCH at -O2+!
// Identical signed/unsigned/32-bit/64-bit semantics to fc_stmt.cuh; emit=false computes exact IrOp count.
__device__ __noinline__ uint32_t par_emit_switch_bsearch(
    bool emit, IrOp* dst, uint32_t wp_base,
    const SwitchCaseRec* cs, uint32_t nr,
    bool is_u, bool is_32,
    int32_t default_pos, uint32_t miss_target)
{
    uint32_t wp = wp_base;
    auto emit_op = [&](uint8_t op, uint8_t r1, uint8_t r2, uint64_t imm) -> uint32_t {
        uint32_t idx = wp++;
        if (emit) dst[idx] = {op, r1, r2, 0, 0, imm};
        return idx;
    };
    auto emit_cmp_rax = [&](int64_t v) {
        if (is_32) {
            emit_op(IR_CMP_RI32, RAX, 0, (uint64_t)(int64_t)(int32_t)(uint32_t)v);
        } else if (v >= -2147483648LL && v <= 2147483647LL) {
            emit_op(IR_CMP_RI64, RAX, 0, (uint64_t)(int64_t)(int32_t)v);
        } else {
            emit_op(IR_MOV_RI64, RCX, 0, (uint64_t)v);
            emit_op(IR_CMP_RR64, RAX, RCX, 0);
        }
    };
    auto emit_range_test = [&](const SwitchCaseRec& r) {
        if (r.is_default == 0u) {
            emit_cmp_rax(r.val);
            emit_op(IR_JCC, CC_E, 0, r.target_pos);
        } else {
            if (is_32) {
                emit_op(IR_MOV_RR32, RCX, RAX, 0);
                if (r.val != 0) emit_op(IR_SUB_RI32, RCX, 0, (uint64_t)(int64_t)(int32_t)(uint32_t)r.val);
                emit_op(IR_CMP_RI32, RCX, 0, (uint64_t)(int64_t)(int32_t)r.is_default);
            } else {
                emit_op(IR_MOV_RR64, RCX, RAX, 0);
                if (r.val != 0) {
                    if (r.val >= -2147483648LL && r.val <= 2147483647LL) {
                        emit_op(IR_SUB_RI64, RCX, 0, (uint64_t)(int64_t)(int32_t)r.val);
                    } else {
                        emit_op(IR_MOV_RI64, RDX, 0, (uint64_t)r.val);
                        emit_op(IR_SUB_RR64, RCX, RDX, 0);
                    }
                }
                emit_op(IR_CMP_RI64, RCX, 0, (uint64_t)(int64_t)(int32_t)r.is_default);
            }
            emit_op(IR_JCC, CC_BE, 0, r.target_pos);
        }
    };

    uint8_t cc_lt = is_u ? CC_B  : CC_L;
    uint8_t cc_le = is_u ? CC_BE : CC_LE;
    uint8_t cc_gt = is_u ? CC_A  : CC_G;

    struct SwNode { uint16_t lo, hi; uint32_t inc_br; };
    SwNode work[32];
    int wsp = 0;
    work[wsp++] = {0u, (uint16_t)(nr - 1u), UINT32_MAX};
    while (wsp > 0) {
        SwNode nd = work[--wsp];
        if (emit && nd.inc_br != UINT32_MAX) dst[nd.inc_br].imm = wp;
        uint32_t cnt = (uint32_t)nd.hi - (uint32_t)nd.lo + 1u;
        if (cnt <= 3u || wsp >= 29) {
            for (uint32_t idx = nd.lo; idx <= nd.hi; idx++) emit_range_test(cs[idx]);
            if (wsp > 0 || default_pos >= 0) {
                emit_op(IR_JMP, 0, 0, miss_target);
            }
        } else {
            uint16_t mid = (uint16_t)(nd.lo + (cnt >> 1));
            const SwitchCaseRec& pv = cs[mid];
            if (pv.is_default == 0u) {
                emit_cmp_rax(pv.val);
                emit_op(IR_JCC, CC_E, 0, pv.target_pos);
                uint32_t j_gt = emit_op(IR_JCC, cc_gt, 0, UINT32_MAX);
                work[wsp++] = {(uint16_t)(mid + 1u), nd.hi, j_gt};
                work[wsp++] = {nd.lo, (uint16_t)(mid - 1u), UINT32_MAX};
            } else {
                int64_t hi_v = (int64_t)((uint64_t)pv.val + (uint64_t)pv.is_default);
                emit_cmp_rax(pv.val);
                uint32_t j_lt = emit_op(IR_JCC, cc_lt, 0, UINT32_MAX);
                emit_cmp_rax(hi_v);
                emit_op(IR_JCC, cc_le, 0, pv.target_pos);
                work[wsp++] = {nd.lo, (uint16_t)(mid - 1u), j_lt};
                work[wsp++] = {(uint16_t)(mid + 1u), nd.hi, UINT32_MAX};
            }
        }
    }
    return wp - wp_base;
}

// ============================================================
// 128-Thread-Per-Function Parallel IR Stitcher for Split Functions (< 0.15ms!)
// ============================================================
__global__ void k_par_stitch(
    const char* __restrict__ d_src,
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    const ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    const ParChunkResult* __restrict__ d_par_chunks,
    uint32_t* __restrict__ d_fallback_jids,
    uint32_t* __restrict__ d_fallback_cnt,
    uint32_t* __restrict__ d_ir_loc = nullptr)
{
    uint32_t pfid = blockIdx.x;
    if (pfid >= n_par_funcs) return;
    uint32_t tid = threadIdx.x;
    const ParFuncDesc& pd = d_par_funcs[pfid];
    uint32_t jid = pd.jid;

    __shared__ uint32_t s_ok;
    __shared__ uint32_t s_chunk_base[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ int32_t  s_chunk_rbp_delta[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint8_t  s_chunk_drop[PAR_MAX_CHUNKS_PER_FUNC];
    __shared__ uint32_t s_j_after_body;
    __shared__ uint32_t s_disp_pos;
    __shared__ uint32_t s_suffix_base;
    __shared__ uint32_t s_suffix_len;
    __shared__ uint32_t s_final_len;
    __shared__ int32_t  s_suffix_delta;
    __shared__ int32_t  s_max_frame;
    __shared__ uint32_t s_final_ir_off;
    __shared__ int32_t  s_final_default_pos;
    __shared__ SwitchCaseRec s_cases[1024];
    __shared__ uint32_t s_nr;
    __shared__ uint8_t  s_use_bsearch;
    __shared__ uint8_t  s_sw_is_u;
    __shared__ uint8_t  s_sw_is_32;

    if (tid == 0) {
        s_ok = 0u;
        s_use_bsearch = 0u;
        s_nr = 0u;
        if (!pd.skel_ok) {
            // Skeleton never hit split point (e.g. constant switch or dead branch):
            // If skeleton compiled cleanly, d_meta[jid] already holds the complete valid IR!
            if (d_jobs[jid].error_code != 0) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        } else {
            bool all_ok = true;
            uint32_t cur_pos = pd.hole_ir_pos;
            int32_t max_fr = pd.skel_frame_used;
            int32_t def_pos = -1;
            uint32_t disp_ops = 0;
            uint32_t total_cases = 0;

            bool prev_dead = false;
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                if (cr.abort_flag != 0u || cr.err_code != 0) { all_ok = false; break; }
                bool has_top_lbl = false;
                for (uint32_t li = 0; li < cr.num_labels; li++) {
                    if (cr.labels[li].inline_id == 0u) { has_top_lbl = true; break; }
                }
                bool drop = (pd.mode == PAR_SEQ && prev_dead && !has_top_lbl);
                s_chunk_drop[c] = drop ? 1u : 0u;
                s_chunk_base[c] = cur_pos;
                if (drop) continue;
                if (pd.mode == PAR_SWITCH) {
                    if (cr.default_pos >= 0) def_pos = (int32_t)(cur_pos + (uint32_t)cr.default_pos);
                    total_cases += cr.num_cases;
                    for (uint32_t i = 0; i < cr.num_cases; i++) {
                        int64_t v = cr.cases[i].val;
                        disp_ops += (v >= -2147483648LL && v <= 2147483647LL) ? 2u : 3u;
                    }
                }
                cur_pos += cr.ir_len;
                if (cr.frame_used > max_fr) max_fr = cr.frame_used;
                if (pd.mode == PAR_SEQ) prev_dead = (cr.ended_dead != 0u);
            }

            if (all_ok) {
                // Disjoint cross-chunk frame layout at -O2+ (< 24 KB): isolate chunks with escaped/aggregate
                // chunk-private locals into their own 16B-aligned slices so they NEVER poison pure-scalar chunks!
                const TuEnv& st_env = d_envs[d_jobs[jid].tu_id];
                bool isolate_esc = (cf_opt_level(st_env.compile_flags) >= 2u);
                int32_t clean_max_fr = pd.skel_frame_used;
                for (uint32_t c = 0; c < pd.num_chunks; c++) {
                    s_chunk_rbp_delta[c] = 0;
                    if (s_chunk_drop[c]) continue;
                    const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                    if (cr.escaped_frame_hwm <= pd.skel_frame_used && cr.frame_used > clean_max_fr) {
                        clean_max_fr = cr.frame_used;
                    }
                }
                if (isolate_esc) {
                    int32_t cur_esc_base = (clean_max_fr + 15) & ~15;
                    for (uint32_t c = 0; c < pd.num_chunks; c++) {
                        if (s_chunk_drop[c]) continue;
                        const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                        if (cr.escaped_frame_hwm > pd.skel_frame_used && cr.frame_used > pd.skel_frame_used) {
                            int32_t cspan = ((cr.frame_used - pd.skel_frame_used) + 15) & ~15;
                            if (cur_esc_base + cspan <= 24576) {
                                s_chunk_rbp_delta[c] = -(cur_esc_base - pd.skel_frame_used);
                                cur_esc_base += cspan;
                                if (cur_esc_base > max_fr) max_fr = cur_esc_base;
                            }
                        }
                    }
                }

                uint32_t after_chunks = cur_pos;
                if (pd.mode == PAR_SWITCH) {
                    s_j_after_body = after_chunks;
                    s_disp_pos     = after_chunks + 1u;
                    const TuEnv& sw_env = d_envs[d_jobs[jid].tu_id];
                    bool use_bs = (cf_opt_level(sw_env.compile_flags) >= 2u &&
                                   total_cases >= 4u && total_cases <= 1024u &&
                                   pd.sw_expr_tid < sw_env.max_types);
                    if (use_bs) {
                        const TypeRec& sw_et = sw_env.types[pd.sw_expr_tid];
                        bool is_u  = (sw_et.is_unsigned != 0);
                        bool is_32 = (sw_et.size == 4u);
                        uint32_t kcnt = 0u;
                        for (uint32_t c = 0; c < pd.num_chunks; c++) {
                            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                            uint32_t cbase = s_chunk_base[c];
                            for (uint32_t i = 0; i < cr.num_cases; i++) {
                                s_cases[kcnt++] = {cr.cases[i].val, cbase + cr.cases[i].target_pos, 0u};
                            }
                        }
                        auto val_lt = [&](int64_t a_v, int64_t b_v) -> bool {
                            return is_u ? ((uint64_t)a_v < (uint64_t)b_v) : (a_v < b_v);
                        };
                        static const uint16_t GAPS[8] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
                        for (int gi = 0; gi < 8; gi++) {
                            uint32_t g = GAPS[gi];
                            if (g >= kcnt) continue;
                            for (uint32_t i = g; i < kcnt; i++) {
                                SwitchCaseRec tmp = s_cases[i];
                                uint32_t j = i;
                                while (j >= g && val_lt(tmp.val, s_cases[j - g].val)) {
                                    s_cases[j] = s_cases[j - g];
                                    j -= g;
                                }
                                s_cases[j] = tmp;
                            }
                        }
                        uint32_t nr = 0u;
                        for (uint32_t i = 0; i < kcnt; ) {
                            int64_t lo_v = s_cases[i].val;
                            uint32_t tgt = s_cases[i].target_pos;
                            uint32_t span = 0u;
                            uint32_t j = i + 1u;
                            while (j < kcnt && span < 255u && s_cases[j].target_pos == tgt) {
                                int64_t cur_hi = (int64_t)((uint64_t)lo_v + (uint64_t)span);
                                bool next_ok = is_u
                                    ? ((uint64_t)cur_hi < ~0ULL && (uint64_t)s_cases[j].val == (uint64_t)cur_hi + 1ULL)
                                    : (cur_hi < 0x7FFFFFFFFFFFFFFFLL && s_cases[j].val == cur_hi + 1LL);
                                if (!next_ok) break;
                                span++;
                                j++;
                            }
                            s_cases[nr].val        = lo_v;
                            s_cases[nr].target_pos = tgt;
                            s_cases[nr].is_default = (uint8_t)span;
                            nr++;
                            i = j;
                        }
                        uint32_t bs_ops = par_emit_switch_bsearch(
                            false, nullptr, s_disp_pos + 1u, s_cases, nr, is_u, is_32, def_pos, s_j_after_body);
                        s_use_bsearch = 1u;
                        s_nr          = nr;
                        s_sw_is_u     = is_u ? 1u : 0u;
                        s_sw_is_32    = is_32 ? 1u : 0u;
                        s_suffix_base = s_disp_pos + 1u + bs_ops;
                    } else {
                        uint32_t total_disp = 1u + disp_ops + (def_pos >= 0 ? 1u : 0u);
                        s_suffix_base  = s_disp_pos + total_disp;
                    }
                } else {
                    s_j_after_body = UINT32_MAX;
                    s_disp_pos     = UINT32_MAX;
                    s_suffix_base  = after_chunks;
                }
                s_suffix_len        = (pd.skel_ir_len >= pd.suffix_skel_pos) ? (pd.skel_ir_len - pd.suffix_skel_pos) : 0u;
                s_final_len         = s_suffix_base + s_suffix_len;
                s_suffix_delta      = (int32_t)s_suffix_base - (int32_t)pd.suffix_skel_pos;
                s_max_frame         = max_fr;
                s_final_default_pos = def_pos;

                uint32_t foff = atomicAdd(d_ir_bump, s_final_len);
                if (foff + s_final_len <= ir_arena_cap) {
                    s_final_ir_off = foff;
                    s_ok = 1u;
                } else {
                    all_ok = false;
                }
            }

            if (!all_ok) {
                uint32_t fi = atomicAdd(d_fallback_cnt, 1u);
                if (fi < PAR_MAX_FUNCS) d_fallback_jids[fi] = jid;
            }
        }
    }
    __syncthreads();
    if (!s_ok) return;

    const IrOp* skel_ops = d_ir_arena + pd.skel_ir_off;
    IrOp* dst = d_ir_arena + s_final_ir_off;
    const uint32_t* skel_loc = d_ir_loc ? (d_ir_loc + pd.skel_ir_off) : nullptr;
    uint32_t* dst_loc        = d_ir_loc ? (d_ir_loc + s_final_ir_off) : nullptr;

    // 1. Copy PREFIX [0 .. hole_ir_pos) with suffix branch shifting
    for (uint32_t i = tid; i < pd.hole_ir_pos; i += blockDim.x) {
        IrOp o = skel_ops[i];
        if ((o.op == IR_JMP || o.op == IR_JCC || (o.op == IR_LEA && o.r2 == 255u)) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[i] = o;
        if (dst_loc) dst_loc[i] = skel_loc[i];
    }

    // 2. Copy SUFFIX [suffix_skel_pos .. skel_ir_len) with suffix branch shifting
    for (uint32_t i = tid; i < s_suffix_len; i += blockDim.x) {
        IrOp o = skel_ops[pd.suffix_skel_pos + i];
        if ((o.op == IR_JMP || o.op == IR_JCC || (o.op == IR_LEA && o.r2 == 255u)) && o.imm != UINT32_MAX && o.imm >= pd.suffix_skel_pos) {
            o.imm = (uint64_t)((int64_t)o.imm + (int64_t)s_suffix_delta);
        }
        dst[s_suffix_base + i] = o;
        if (dst_loc) dst_loc[s_suffix_base + i] = skel_loc[pd.suffix_skel_pos + i];
    }

    // 3. Copy all K chunk IR arrays with chunk-base branch shifting & disjoint escaped-chunk RBP shifting
    const int32_t skel_neg = -pd.skel_frame_used;
    for (uint32_t c = 0; c < pd.num_chunks; c++) {
        if (s_chunk_drop[c]) continue;
        const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
        const IrOp* c_ops = d_ir_arena + cr.ir_off;
        const uint32_t* c_loc = d_ir_loc ? (d_ir_loc + cr.ir_off) : nullptr;
        uint32_t cbase = s_chunk_base[c];
        int32_t  rbp_d = s_chunk_rbp_delta[c];
        for (uint32_t i = tid; i < cr.ir_len; i += blockDim.x) {
            IrOp o = c_ops[i];
            if ((o.op == IR_JMP || o.op == IR_JCC || (o.op == IR_LEA && o.r2 == 255u)) && o.imm != UINT32_MAX) {
                o.imm += (uint64_t)cbase;
            } else if (rbp_d != 0 && (o.flags & 0x30u) == 0u) {
                uint8_t op = o.op;
                bool is_rbp_slot =
                    ((op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                      op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                      op == IR_MOVSD_XM || op == IR_MOVSS_XM || op == IR_LEA ||
                      op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) && o.r2 == RBP) ||
                    ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                      op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP);
                if (is_rbp_slot) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (d < skel_neg) {
                        o.imm = (uint64_t)(int64_t)(d + rbp_d);
                    }
                }
            }
            dst[cbase + i] = o;
            if (dst_loc) dst_loc[cbase + i] = c_loc[i];
        }
    }
    if (dst_loc && pd.mode == PAR_SWITCH) {
        uint32_t sw_loc = (pd.sw_j_disp < pd.hole_ir_pos) ? (skel_loc[pd.sw_j_disp] & ~DBG_LOC_PROLOGUE_END) : 0u;
        for (uint32_t i = s_j_after_body + tid; i < s_suffix_base; i += blockDim.x) {
            dst_loc[i] = sw_loc;
        }
    }
    __syncthreads();

    // 4. Thread 0 emits switch dispatch, patches frame / break / exit / cont / ret / unified gotos!
    if (tid == 0) {
        auto shift_skel = [&](uint32_t pos) -> uint32_t {
            if (pos == UINT32_MAX) return UINT32_MAX;
            return (pos >= pd.suffix_skel_pos) ? (uint32_t)((int32_t)pos + s_suffix_delta) : pos;
        };

        // Patch prologue stack frame size (16-byte aligned!)
        uint32_t aligned_fr = ((uint32_t)s_max_frame + 15u) & ~15u;
        dst[pd.frame_imm_at].imm = aligned_fr;

        // Emit switch dispatch (O(log K) balanced binary-search + ranges at -O2+, linear otherwise)
        if (pd.mode == PAR_SWITCH) {
            dst[s_j_after_body] = {IR_JMP, 0, 0, 0, 0, s_suffix_base};
            dst[pd.sw_j_disp].imm = s_disp_pos;
            uint32_t wp = s_disp_pos;
            dst[wp++] = {IR_MOV_RM64, RAX, RBP, 0, 0, (uint64_t)(int64_t)pd.sw_expr_slot};
            if (s_use_bsearch) {
                uint32_t miss_target = (s_final_default_pos >= 0) ? (uint32_t)s_final_default_pos : s_suffix_base;
                par_emit_switch_bsearch(true, dst, wp, s_cases, s_nr,
                                        s_sw_is_u != 0u, s_sw_is_32 != 0u,
                                        s_final_default_pos, miss_target);
            } else {
                for (uint32_t c = 0; c < pd.num_chunks; c++) {
                    const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                    uint32_t cbase = s_chunk_base[c];
                    for (uint32_t i = 0; i < cr.num_cases; i++) {
                        int64_t val = cr.cases[i].val;
                        uint32_t tgt = cbase + cr.cases[i].target_pos;
                        if (val >= -2147483648LL && val <= 2147483647LL) {
                            dst[wp++] = {IR_CMP_RI64, RAX, 0, 0, 0, (uint64_t)val};
                        } else {
                            dst[wp++] = {IR_MOV_RI64, RCX, 0, 0, 0, (uint64_t)val};
                            dst[wp++] = {IR_CMP_RR64, RAX, RCX, 0, 0, 0};
                        }
                        dst[wp++] = {IR_JCC, CC_E, 0, 0, 0, tgt};
                    }
                }
                if (s_final_default_pos >= 0) {
                    dst[wp++] = {IR_JMP, 0, 0, 0, 0, (uint64_t)(uint32_t)s_final_default_pos};
                }
            }
        }

        uint32_t final_epi_pos  = shift_skel(pd.skel_epi_pos);
        uint32_t final_cont_pos = shift_skel(pd.skel_cont_pos);
        uint32_t final_brk_pos  = (pd.mode != PAR_SWITCH && pd.has_outer_loop)
                                  ? shift_skel(pd.skel_brk_pos) : s_suffix_base;

        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            if (final_brk_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_breaks; i++) dst[cbase + cr.break_patches[i]].imm = final_brk_pos;
            }
            for (uint32_t i = 0; i < cr.num_exits; i++)  dst[cbase + cr.exit_patches[i]].imm  = s_suffix_base;
            if (final_cont_pos != UINT32_MAX) {
                for (uint32_t i = 0; i < cr.num_conts; i++) dst[cbase + cr.cont_patches[i]].imm = final_cont_pos;
            }
            for (uint32_t i = 0; i < cr.num_rets; i++) dst[cbase + cr.ret_patches[i]].imm = final_epi_pos;
        }

        // Unified Goto Resolution (skeleton unresolved gotos + all chunk unresolved gotos!)
        const TuEnv& env = d_envs[d_jobs[jid].tu_id];
        auto find_lbl = [&](const GotoPatch& gp) -> uint32_t {
            const char* gstr = tu_str_ptr(env, d_src, gp.off);
            for (uint32_t l = 0; l < pd.skel_num_labels; l++) {
                const LabelRec& lr = pd.skel_labels[l];
                if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                    dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                    return shift_skel(lr.code_pos);
                }
            }
            for (uint32_t c = 0; c < pd.num_chunks; c++) {
                if (s_chunk_drop[c]) continue;
                const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
                uint32_t cbase = s_chunk_base[c];
                for (uint32_t l = 0; l < cr.num_labels; l++) {
                    const LabelRec& lr = cr.labels[l];
                    if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                        dev_streq(tu_str_ptr(env, d_src, lr.off), lr.len, gstr, gp.len)) {
                        return cbase + lr.code_pos;
                    }
                }
            }
            return UINT32_MAX;
        };

        int32_t stitch_err = 0;
        for (uint32_t g = 0; g < pd.skel_num_gotos; g++) {
            uint32_t tgt = find_lbl(pd.skel_gotos[g]);
            if (tgt != UINT32_MAX) dst[shift_skel(pd.skel_gotos[g].jmp_disp_at)].imm = tgt;
            else if (pd.skel_gotos[g].inline_id == 0u) {
                const char* gnm = tu_str_ptr(env, d_src, pd.skel_gotos[g].off);
                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_CODEGEN, pd.skel_gotos[g].off, pd.skel_gotos[g].len,
                                   "label '", gnm, pd.skel_gotos[g].len, "' used but not defined");
                stitch_err = 1;
            }
        }
        for (uint32_t c = 0; c < pd.num_chunks; c++) {
            if (s_chunk_drop[c]) continue;
            const ParChunkResult& cr = d_par_chunks[pd.chunk_base + c];
            uint32_t cbase = s_chunk_base[c];
            for (uint32_t g = 0; g < cr.num_gotos; g++) {
                uint32_t tgt = find_lbl(cr.gotos[g]);
                if (tgt != UINT32_MAX) dst[cbase + cr.gotos[g].jmp_disp_at].imm = tgt;
                else if (cr.gotos[g].inline_id == 0u) {
                    const char* gnm = tu_str_ptr(env, d_src, cr.gotos[g].off);
                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_CODEGEN, cr.gotos[g].off, cr.gotos[g].len,
                                       "label '", gnm, cr.gotos[g].len, "' used but not defined");
                    stitch_err = 1;
                }
            }
        }

        d_meta[jid] = {s_final_ir_off, s_final_len, 0, 0};
        d_jobs[jid].error_code = stitch_err;
    }
}

// ============================================================
// 256-Thread-Per-Array GPU-Parallel Deferred Local Static Array Initializer!
// Crushes FFmpeg xbmdec.c:get_nibble & xpmdec.c:hex_char_to_number (75K toks: 98ms -> <0.3ms!)
// ============================================================
__device__ __noinline__ bool par_static_eval_int(
    const TokenStreamSoA& cts, const TuEnv& env, const char* wave_src,
    uint32_t s, uint32_t e, int64_t& out_val)
{
    int64_t vst[24];
    uint8_t ust[24];
    uint8_t ost[24];
    vst[0] = 0; ust[0] = 0; ost[0] = 0;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto op_prec = [](uint8_t op) -> int {
        if (op >= 200u) return 11;
        switch (op) {
            case TK_STAR: case TK_SLASH: case TK_PERCENT: return 10;
            case TK_PLUS: case TK_MINUS:                  return 9;
            case TK_SHL:  case TK_SHR:                    return 8;
            case TK_LT: case TK_LE: case TK_GT: case TK_GE: return 7;
            case TK_EQ: case TK_NE:                       return 6;
            case TK_AMP:                                  return 5;
            case TK_CARET:                                return 4;
            case TK_PIPE:                                 return 3;
            case TK_LAND:                                 return 2;
            case TK_LOR:                                  return 1;
            default: return 0;
        }
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = ~vst[vsp - 1];
            else if (op == 203u) { vst[vsp - 1] = (vst[vsp - 1] == 0) ? 1 : 0; ust[vsp - 1] = 0; }
            return true;
        }
        if (vsp < 2) return false;
        int64_t r = vst[--vsp]; uint8_t ru = ust[vsp];
        int64_t l = vst[vsp - 1]; uint8_t lu = ust[vsp - 1];
        uint8_t cu = lu | ru;
        int64_t res = 0; uint8_t res_u = cu;
        switch (op) {
            case TK_PLUS:    res = l + r; break;
            case TK_MINUS:   res = l - r; break;
            case TK_STAR:    res = l * r; break;
            case TK_SLASH:   if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l / (uint64_t)r) : (l / r); break;
            case TK_PERCENT: if (r == 0) return false; res = cu ? (int64_t)((uint64_t)l % (uint64_t)r) : (l % r); break;
            case TK_SHL:     res = (int64_t)((uint64_t)l << ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_SHR:     res = lu ? (int64_t)((uint64_t)l >> ((uint64_t)r & 63u)) : (l >> ((uint64_t)r & 63u)); res_u = lu; break;
            case TK_AMP:     res = l & r; break;
            case TK_CARET:   res = l ^ r; break;
            case TK_PIPE:    res = l | r; break;
            case TK_EQ:      res = (l == r) ? 1 : 0; res_u = 0; break;
            case TK_NE:      res = (l != r) ? 1 : 0; res_u = 0; break;
            case TK_LT:      res = (cu ? ((uint64_t)l <  (uint64_t)r) : (l <  r)) ? 1 : 0; res_u = 0; break;
            case TK_LE:      res = (cu ? ((uint64_t)l <= (uint64_t)r) : (l <= r)) ? 1 : 0; res_u = 0; break;
            case TK_GT:      res = (cu ? ((uint64_t)l >  (uint64_t)r) : (l >  r)) ? 1 : 0; res_u = 0; break;
            case TK_GE:      res = (cu ? ((uint64_t)l >= (uint64_t)r) : (l >= r)) ? 1 : 0; res_u = 0; break;
            case TK_LAND:    res = (l != 0 && r != 0) ? 1 : 0; res_u = 0; break;
            case TK_LOR:     res = (l != 0 || r != 0) ? 1 : 0; res_u = 0; break;
            default: return false;
        }
        vst[vsp - 1] = res;
        ust[vsp - 1] = res_u;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = (__ldg(cts.d_flags + p) & TF_UNSIGNED) ? 1u : 0u;
                vsp++; expect_val = false;
            } else if (k == TK_CHAR) {
                if (vsp >= 24) return false;
                vst[vsp] = (int64_t)__ldg(cts.d_val + p);
                ust[vsp] = 0u;
                vsp++; expect_val = false;
            } else if (k == TK_LPAREN) {
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS || k == TK_TILDE || k == TK_BANG) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : (k == TK_MINUS) ? 201u : (k == TK_TILDE) ? 202u : 203u;
            } else if (k == TK_IDENT) {
                uint64_t h = __ldg(cts.d_val + p);
                int32_t sid = tu_find_sym_ro(env, wave_src, env.sym_hash, h, cts.d_src + __ldg(cts.d_off + p), __ldg(cts.d_len + p));
                if (sid >= 0 && env.syms[sid].kind == SYM_ENUMVAL) {
                    if (vsp >= 24) return false;
                    vst[vsp] = env.syms[sid].val; ust[vsp] = 0u;
                    vsp++; expect_val = false;
                } else return false;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                int pr = op_prec(k);
                if (pr <= 0) return false;
                while (osp > 0 && ost[osp - 1] != 0u && op_prec(ost[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
                if (osp >= 24) return false;
                ost[osp++] = k; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_val = vst[0];
    return true;
}

__device__ __noinline__ bool par_static_eval_fp(
    const TokenStreamSoA& cts, uint32_t s, uint32_t e, double& out_d)
{
    double vst[24];
    uint8_t ost[24];
    vst[0] = 0.0; ost[0] = 0u;
    int vsp = 0, osp = 0;
    bool expect_val = true;
    auto prec = [](uint8_t op) -> int {
        if (op >= 200u) return 4;
        if (op == 3u || op == 4u) return 3;
        if (op == 1u || op == 2u) return 2;
        return 0;
    };
    auto apply_top = [&]() -> bool {
        uint8_t op = ost[--osp];
        if (op >= 200u) {
            if (vsp < 1) return false;
            if (op == 201u) vst[vsp - 1] = -vst[vsp - 1];
            else if (op == 202u) vst[vsp - 1] = (double)(int64_t)vst[vsp - 1];
            else if (op == 203u) vst[vsp - 1] = (double)(float)vst[vsp - 1];
            return true;
        }
        if (vsp < 2) return false;
        double r = vst[--vsp], l = vst[vsp - 1];
        if (op == 1u) vst[vsp - 1] = l + r;
        else if (op == 2u) vst[vsp - 1] = l - r;
        else if (op == 3u) vst[vsp - 1] = l * r;
        else if (op == 4u) { if (r == 0.0) return false; vst[vsp - 1] = l / r; }
        else return false;
        return true;
    };
    for (uint32_t p = s; p < e; p++) {
        uint8_t k = __ldg(cts.d_kind + p);
        if (expect_val) {
            if (k == TK_FLOAT) {
                if (vsp >= 24) return false;
                uint64_t bits = __ldg(cts.d_val + p);
                double dv; memcpy(&dv, &bits, 8);
                if (__ldg(cts.d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                vst[vsp++] = dv; expect_val = false;
            } else if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp++] = (double)__ldg(cts.d_val + p); expect_val = false;
            } else if (k == TK_LPAREN) {
                if (p + 2u < e && __ldg(cts.d_kind + p + 2u) == TK_RPAREN) {
                    uint8_t tk1 = __ldg(cts.d_kind + p + 1u);
                    if (tk1 == TK_INT_KW || tk1 == TK_FLOAT_KW || tk1 == TK_DOUBLE) {
                        if (osp >= 24) return false;
                        ost[osp++] = (tk1 == TK_INT_KW) ? 202u : (tk1 == TK_FLOAT_KW) ? 203u : 204u;
                        p += 2u; continue;
                    }
                }
                if (osp >= 24) return false;
                ost[osp++] = 0u;
            } else if (k == TK_PLUS || k == TK_MINUS) {
                if (osp >= 24) return false;
                ost[osp++] = (k == TK_PLUS) ? 200u : 201u;
            } else return false;
        } else {
            if (k == TK_RPAREN) {
                while (osp > 0 && ost[osp - 1] != 0u) { if (!apply_top()) return false; }
                if (osp == 0) return false;
                osp--;
            } else {
                uint8_t mop = (k == TK_PLUS) ? 1u : (k == TK_MINUS) ? 2u : (k == TK_STAR) ? 3u : (k == TK_SLASH) ? 4u : 0u;
                if (mop == 0u) return false;
                int pr = prec(mop);
                while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) { if (!apply_top()) return false; }
                if (osp >= 24) return false;
                ost[osp++] = mop; expect_val = true;
            }
        }
    }
    if (expect_val) return false;
    while (osp > 0) { if (ost[osp - 1] == 0u || !apply_top()) return false; }
    if (vsp != 1) return false;
    out_d = vst[0];
    return true;
}

__global__ void k_par_local_static_init(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    const DeferredLocalStaticInit* __restrict__ d_items,
    uint32_t n_items)
{
    uint32_t bi = blockIdx.x;
    if (bi >= n_items) return;
    uint32_t tid = threadIdx.x;

    __shared__ uint32_t s_es[2048];
    __shared__ uint32_t s_ee[2048];
    __shared__ uint32_t s_vs[2048];
    __shared__ int32_t  s_idx[2048];
    __shared__ uint32_t s_seen[128]; // 4096-bit duplicate-index guard for designated inits
    __shared__ uint32_t s_nelems;
    __shared__ uint32_t s_fallback;
    __shared__ uint32_t s_has_desig;

    const DeferredLocalStaticInit it = d_items[bi];
    TuEnv& env = d_envs[it.tu_id];
    const TokenStreamSoA& cts = (it.in_pch && pch_ts.d_kind) ? pch_ts : ts;
    const uint8_t*  kinds = cts.d_kind;
    const uint32_t* dm    = cts.d_match;
    const TypeRec& at = env.types[it.decl_tid];
    const TypeRec& et = env.types[at.base];
    bool is_fp   = (et.kind == TY_F32 || et.kind == TY_F64);
    bool is_bool = (et.kind == TY_BOOL);
    uint32_t esz = et.size;
    uint32_t rb  = it.rb_pos;

    if (tid == 0u) {
        s_nelems    = 0u;
        s_fallback  = 0u;
        s_has_desig = 0u;
        uint32_t p = it.brace_pos + 1u;
        while (p < rb) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT || k == TK_LBRACE) { s_fallback = 1u; break; }
            if (k == TK_LBRACK) s_has_desig = 1u;
            if (s_nelems >= 2048u) { s_fallback = 1u; break; }
            uint32_t es = p;
            int pd = 0, bd = 0, sd = 0;
            while (p < rb) {
                uint8_t vk = __ldg(kinds + p);
                if (vk == TK_LPAREN || vk == TK_LBRACE || vk == TK_LBRACK) {
                    uint32_t m = __ldg(dm + p);
                    if (m != UINT32_MAX && m < rb) { p = m + 1u; continue; }
                    if (vk == TK_LPAREN) pd++; else if (vk == TK_LBRACE) bd++; else sd++;
                } else if (vk == TK_RPAREN) pd--;
                else if (vk == TK_RBRACE) bd--;
                else if (vk == TK_RBRACK) sd--;
                else if (vk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
                p++;
            }
            if (p > es) {
                s_es[s_nelems] = es;
                s_ee[s_nelems] = p;
                s_nelems++;
            }
            if (p < rb && __ldg(kinds + p) == TK_COMMA) p++;
        }
    }
    if (tid < 128u) s_seen[tid] = 0u;
    __syncthreads();

    if (!s_fallback) {
        // Phase 2a: Parse optional `[idx] =` designators in parallel across all 256 threads!
        for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
            uint32_t es = s_es[i], ee = s_ee[i];
            if (__ldg(kinds + es) == TK_LBRACK) {
                uint32_t rbr = __ldg(dm + es);
                if (rbr == UINT32_MAX || rbr >= ee || rbr <= es + 1u) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    int64_t iv = 0;
                    if (!par_static_eval_int(cts, env, ts.d_src, es + 1u, rbr, iv) || iv < 0 || iv > 65536LL) {
                        atomicOr(&s_fallback, 1u);
                    } else {
                        s_idx[i] = (int32_t)iv;
                        uint32_t vp = rbr + 1u;
                        if (vp < ee && __ldg(kinds + vp) == TK_ASSIGN) vp++;
                        s_vs[i] = vp;
                    }
                }
            } else {
                s_idx[i] = -1;
                s_vs[i]  = es;
            }
        }
        __syncthreads();

        // Phase 2b: Resolve final element indices & guard against duplicate designated indices!
        if (tid == 0u && !s_fallback) {
            if (s_has_desig && it.arr_len > 4096u) {
                s_fallback = 1u;
            } else {
                uint32_t cur_i = 0u;
                for (uint32_t i = 0u; i < s_nelems; i++) {
                    if (s_idx[i] >= 0) cur_i = (uint32_t)s_idx[i];
                    else s_idx[i] = (int32_t)cur_i;
                    if (s_has_desig && cur_i < 4096u) {
                        uint32_t w = cur_i >> 5, b = 1u << (cur_i & 31u);
                        if (s_seen[w] & b) { s_fallback = 1u; break; }
                        s_seen[w] |= b;
                    }
                    cur_i++;
                }
            }
        }
        __syncthreads();

        // Phase 2c: ALL 256 threads evaluate element values & write to env.data in parallel!
        if (!s_fallback) {
            for (uint32_t i = tid; i < s_nelems; i += blockDim.x) {
                uint32_t val_s = s_vs[i], val_e = s_ee[i];
                uint64_t uv = 0ULL;
                bool ok = false;
                if (is_fp) {
                    double dv = 0.0;
                    if (par_static_eval_fp(cts, val_s, val_e, dv)) {
                        if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
                        else memcpy(&uv, &dv, 8);
                        ok = true;
                    }
                } else {
                    int64_t ev = 0;
                    uint32_t es = val_s, ee = val_e;
                    for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                        while (es + 1u < ee && __ldg(kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                            es++; ee--;
                        }
                        uint32_t qpos = UINT32_MAX;
                        for (uint32_t q = es; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                qpos = UINT32_MAX; break;
                            }
                            if (qk == TK_QUEST) { qpos = q; break; }
                            q++;
                        }
                        if (qpos == UINT32_MAX) {
                            ok = par_static_eval_int(cts, env, ts.d_src, es, ee, ev);
                            break;
                        }
                        uint32_t colpos = UINT32_MAX;
                        int qd = 0;
                        for (uint32_t q = qpos + 1u; q < ee; ) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                                uint32_t m = __ldg(dm + q);
                                if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                                break;
                            }
                            if (qk == TK_QUEST) qd++;
                            else if (qk == TK_COLON) {
                                if (qd == 0) { colpos = q; break; }
                                qd--;
                            }
                            q++;
                        }
                        if (colpos == UINT32_MAX) break;
                        int64_t cv = 0;
                        if (!par_static_eval_int(cts, env, ts.d_src, es, qpos, cv)) break;
                        if (cv != 0) { es = qpos + 1u; ee = colpos; }
                        else         { es = colpos + 1u; }
                    }
                    if (!ok) {
                        double dv = 0.0;
                        if (par_static_eval_fp(cts, val_s, val_e, dv)) { ev = (int64_t)dv; ok = true; }
                    }
                    if (ok) {
                        if (is_bool) ev = (ev != 0) ? 1 : 0;
                        uv = (uint64_t)ev;
                    }
                }
                if (!ok) {
                    atomicOr(&s_fallback, 1u);
                } else {
                    uint32_t idx = (uint32_t)s_idx[i];
                    if (idx < it.arr_len && it.doff + (idx + 1u) * esz <= env.data_cap) {
                        uint8_t* dst = env.data + it.doff + idx * esz;
                        for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
                    }
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: Rare exact fallback to serial emit_global_init if any element had non-trivial exprs/relocs!
    if (s_fallback && tid == 0u) {
        uint32_t sz = at.size ? at.size : 8u;
        for (uint32_t z = 0; z < sz && it.doff + z < env.data_cap; z++) env.data[it.doff + z] = 0u;
        TokCursor ec{&cts, it.brace_pos, it.rb_pos + 1u, nullptr};
        emit_global_init(ec, env, it.doff, it.decl_tid, 0, it.ssec, nullptr);
    }
}

__device__ __noinline__ void record_parse_trace(
    ParseTraceRec* d_trace,
    uint32_t jid, uint32_t tu_id, uint32_t sym_id,
    uint32_t tok_len, uint32_t ir_len, uint32_t kclk,
    uint8_t phase_tag, const FuncProf& lp)
{
    if (kclk > atomicMax(&d_trace->max_kclk, kclk)) {
        d_trace->tu_id = tu_id;
        d_trace->tok_len = tok_len;
        d_trace->ir_len = ir_len;
        d_trace->sym_id = sym_id;
        d_trace->prof = lp;
    }
    atomicAdd((unsigned long long*)&d_trace->sum_kclk_all, (unsigned long long)kclk);
    if (phase_tag == 2u) atomicAdd(&d_trace->total_chunks_parsed, 1u);
    else atomicAdd(&d_trace->total_jobs_parsed, 1u);
    uint32_t pt = (phase_tag < 6u) ? (uint32_t)phase_tag : 5u;
    atomicAdd((unsigned long long*)&d_trace->sum_kclk_phase[pt], (unsigned long long)kclk);
    atomicAdd(&d_trace->cnt_phase[pt], 1u);

    uint32_t sb = (tok_len < 32u) ? 0u : (tok_len < 128u) ? 1u : (tok_len < 320u) ? 2u :
                  (tok_len < 640u) ? 3u : (tok_len < 1024u) ? 4u : (tok_len < 2048u) ? 5u :
                  (tok_len < 4096u) ? 6u : 7u;
    atomicAdd(&d_trace->sz_cnt[sb], 1u);
    atomicAdd((unsigned long long*)&d_trace->sz_toks[sb], (unsigned long long)tok_len);
    atomicAdd((unsigned long long*)&d_trace->sz_kclk[sb], (unsigned long long)kclk);
    atomicMax(&d_trace->sz_max_kclk[sb], kclk);

    uint8_t rc = (d_trace->d_lean_rej && jid != UINT32_MAX) ? d_trace->d_lean_rej[jid] : 0u;
    if (rc >= PARSE_REJ_BUCKETS) rc = PARSE_REJ_BUCKETS - 1u;
    atomicAdd(&d_trace->rej_cnt[rc], 1u);
    atomicAdd((unsigned long long*)&d_trace->rej_toks[rc], (unsigned long long)tok_len);
    atomicAdd((unsigned long long*)&d_trace->rej_kclk[rc], (unsigned long long)kclk);
    atomicMax(&d_trace->rej_max_kclk[rc], kclk);

    if (lp.clk_const)      { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_const, (unsigned long long)lp.clk_const); atomicAdd(&d_trace->sum_prof.cnt_const, lp.cnt_const); }
    if (lp.clk_inval)      { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_inval, (unsigned long long)lp.clk_inval); atomicAdd(&d_trace->sum_prof.cnt_inval, lp.cnt_inval); atomicAdd(&d_trace->sum_prof.toks_inval, lp.toks_inval); }
    if (lp.clk_inline)     { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_inline, (unsigned long long)lp.clk_inline); atomicAdd(&d_trace->sum_prof.cnt_inl1, lp.cnt_inl1); atomicAdd(&d_trace->sum_prof.cnt_inl4, lp.cnt_inl4); atomicAdd(&d_trace->sum_prof.toks_inl, lp.toks_inl); }
    if (lp.clk_asm)        { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_asm, (unsigned long long)lp.clk_asm); atomicAdd(&d_trace->sum_prof.cnt_asm, lp.cnt_asm); }
    if (lp.clk_assign_rw)  { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_assign_rw, (unsigned long long)lp.clk_assign_rw); atomicAdd(&d_trace->sum_prof.cnt_assign_rw, lp.cnt_assign_rw); }
    if (lp.clk_sym)        { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_sym, (unsigned long long)lp.clk_sym); atomicAdd(&d_trace->sum_prof.cnt_sym, lp.cnt_sym); }
    if (lp.clk_type_probe) { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_type_probe, (unsigned long long)lp.clk_type_probe); atomicAdd(&d_trace->sum_prof.cnt_type_probe, lp.cnt_type_probe); }
    if (lp.clk_sassert)    { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_sassert, (unsigned long long)lp.clk_sassert); atomicAdd(&d_trace->sum_prof.cnt_sassert, lp.cnt_sassert); }
    if (lp.clk_generic)    { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_generic, (unsigned long long)lp.clk_generic); atomicAdd(&d_trace->sum_prof.cnt_generic, lp.cnt_generic); }
    if (lp.clk_typeof)     { atomicAdd((unsigned long long*)&d_trace->sum_prof.clk_typeof, (unsigned long long)lp.clk_typeof); atomicAdd(&d_trace->sum_prof.cnt_typeof, lp.cnt_typeof); }

    if (kclk >= 4000u) {
        uint32_t si = atomicAdd(&d_trace->slow_cnt, 1u);
        if (si < PARSE_SLOW_CAP) {
            d_trace->slow_jobs[si] = {kclk, tu_id, sym_id, tok_len, ir_len, phase_tag, rc, 0u};
        }
    }
}

template <bool ENABLE_ASM, bool KERNEL_MODEL>
__global__ __launch_bounds__(64, 10) void k_arch_d_parse_to_ir(
    TokenStreamSoA ts,
    TokenStreamSoA pch_ts,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    const uint32_t* __restrict__ d_sorted_job_idx,
    uint32_t num_jobs,
    uint32_t* __restrict__ d_next_job,
    FuncScratch* __restrict__ d_scratches,
    IrOp* __restrict__ d_ir_arena,
    uint32_t* __restrict__ d_ir_bump,
    uint32_t ir_arena_cap,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t sm_cnt,
    uint32_t* __restrict__ d_sm_heavy,
    uint32_t* __restrict__ d_heavy_armed,
    uint32_t par_phase, // 0=skeletons, 1=chunks+bulk, 2=fallback
    ParFuncDesc* __restrict__ d_par_funcs,
    uint32_t n_par_funcs,
    ParChunkResult* __restrict__ d_par_chunks,
    uint32_t n_par_chunks,
    uint32_t* __restrict__ d_job_par_id,
    const uint32_t* __restrict__ d_solo_ids,
    uint32_t n_solo_total,
    uint32_t n_solo_cap,
    uint32_t solo_drain_lim,
    const uint32_t* __restrict__ d_fallback_jids,
    uint32_t n_fallback,
    uint32_t* __restrict__ d_par_sched, // [0]=skel_next [1]=skel_done [2..17]=skel_ready_mask[16] [18]=fb_next [32..32+PAR_MAX_FUNCS-1]=pf_chunk_next
    DeferredLocalStaticInit* __restrict__ d_def_static,
    uint32_t* __restrict__ d_def_static_cnt,
    uint32_t lpw = 1u,
    uint32_t use_cas_claim = 0u,
    ParseTraceRec* __restrict__ d_trace = nullptr,
    uint32_t* __restrict__ d_ir_loc = nullptr,
    DbgFuncMetaGPU* __restrict__ d_dbg_func_meta = nullptr,
    DbgLocalVar* __restrict__ d_dbg_vars = nullptr,
    uint32_t* __restrict__ d_dbg_var_bump = nullptr,
    uint32_t dbg_var_cap = 0u,
    uint32_t exp_flags = 0u)
{
    uint32_t lane = threadIdx.x & 31u;
    uint32_t w_in_blk = threadIdx.x >> 5;
    uint32_t warps_per_blk = (blockDim.x >= 64u) ? (blockDim.x >> 5) : 1u;
    uint32_t wid = blockIdx.x * warps_per_blk + w_in_blk;
    if (par_phase == 0u && wid >= n_par_funcs) return;
    // SMEM-resident hot parser state (~5.0 KB/block -> 50 KB at 10 blks/SM inside 64 KB SMEM carveout -> occ=10 + 64 KB L1D!)
    // Keeping lane 0 only + zero local-memory FuncCompilerT copy preserves STACK:256 (2.75x less local-memory spill traffic!).
    __shared__ alignas(16) uint8_t s_fc_raw[2][sizeof(FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>)];
    __shared__ int16_t         s_local_hash[2][256];
    __shared__ SymCacheEntry   s_sym_cache[2][32];
    __shared__ FieldCacheEntry s_field_cache[2][16];

    // 32-lane warp-parallel ONCE-per-worker init (~8 cycles in SMEM + ~16 cycles in VRAM!)
    for (uint32_t i = lane; i < 256u; i += 32u) s_local_hash[w_in_blk][i] = -1;
    s_sym_cache[w_in_blk][lane].epoch = 0u;
    if (lane < 16u) s_field_cache[w_in_blk][lane].pad = 0u;
    FuncScratch* my_sc = &d_scratches[wid];
    for (uint32_t i = lane; i < 256u; i += 32u) my_sc->const_memo[i].epoch = 0u;
    if (lane == 0u) {
        my_sc->memo_epoch  = 1u;
        my_sc->cache_epoch = 1u;
        my_sc->dscr.init();
    }
    __syncwarp();
    if (lane != 0u) return;
    FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>& fc =
        *reinterpret_cast<FuncCompilerT<X64IrRec, ENABLE_ASM, KERNEL_MODEL>*>(s_fc_raw[w_in_blk]);
    int16_t*         my_lhash  = s_local_hash[w_in_blk];
    SymCacheEntry*   my_scache = s_sym_cache[w_in_blk];
    uint32_t         my_smask  = 31u;
    FieldCacheEntry* my_fcache = s_field_cache[w_in_blk];
    uint32_t         my_fmask  = 15u;
    FuncProf& local_prof = my_sc->prof_buf;
    uint32_t last_tu_id = UINT32_MAX;

    auto run_full_func = [&](uint32_t jid, ParFuncDesc* pdesc) {
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        FuncJob& fj = d_jobs[jid];

        uint32_t est_ir = fj.tok_len * 6u + 640u;
        if (est_ir > 512 * 1024u) est_ir = 512 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir);
        if (ir_off + est_ir > ir_arena_cap) {
            fj.error_code = -99;
            d_meta[jid] = {0, 0, 0, 0};
            if (pdesc) pdesc->skel_ok = 0;
            return;
        }

        my_sc->dscr.init(nullptr, nullptr, nullptr, 0u, fj.tu_id);
        my_sc->if_jmp_sp     = 0;
        my_sc->bin_sp        = 0;
        my_sc->call_arg_sp   = 0;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, fj.body_start, fj.body_end + 1, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false, 0, d_ir_loc ? (d_ir_loc + ir_off) : nullptr, 0, 0};
        fc.sc  = my_sc;
        fc.local_hash_ptr   = my_lhash;
        fc.sym_cache_ptr    = my_scache;
        fc.sym_cache_mask   = my_smask;
        fc.field_cache_ptr  = my_fcache;
        fc.field_cache_mask = my_fmask;
        if (fj.tu_id == last_tu_id && my_sc->cache_epoch != 0u) fc.cache_epoch = my_sc->cache_epoch;
        last_tu_id = fj.tu_id;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.d_trace_ptr  = d_trace;
        fc.exp_flags    = (uint8_t)exp_flags;
        fc.par_desc     = pdesc;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_function();

        uint32_t actual_ir = (fc.a.pos <= est_ir) ? fc.a.pos : est_ir;
        if (pdesc) pdesc->skel_ir_off = ir_off;
        d_meta[jid] = {ir_off, actual_ir, 0, 0};
        fj.error_code = fc.a.overflow ? -98 : fc.err_code;
        if (d_dbg_func_meta) {
            uint32_t v_off = 0u, v_cnt = 0u;
            if (d_dbg_vars && d_dbg_var_bump && my_sc->num_dbg_vars > 0u) {
                uint32_t want = my_sc->num_dbg_vars;
                uint32_t off = atomicAdd(d_dbg_var_bump, want);
                if (off <= dbg_var_cap && want <= dbg_var_cap - off) {
                    for (uint32_t vi = 0u; vi < want; vi++) d_dbg_vars[off + vi] = my_sc->dbg_vars[vi];
                    v_off = off;
                    v_cnt = want;
                }
            }
            d_dbg_func_meta[jid] = {fc.dbg_decl_loc, v_off, v_cnt, 0u, 0u, 0u, {0, 0, 0}};
        }
        if (d_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            uint8_t ptag = pdesc ? 1u : (par_phase == 2u ? 3u : (par_phase == 3u ? 4u : 0u));
            record_parse_trace(d_trace, jid, fj.tu_id, fj.sym_id, fj.tok_len, actual_ir, kclk, ptag, local_prof);
        }
    };

    auto run_par_chunk = [&](uint32_t cid) {
        ParChunkResult& cr = d_par_chunks[cid];
        const ParFuncDesc& pd = d_par_funcs[cr.par_fid & 0x7FFFFFFFu];
        if (!pd.skel_ok) {
            cr.abort_flag = 0;
            cr.ir_len = 0;
            return;
        }
        uint64_t t0 = d_trace ? clock64() : 0ULL;
        if (d_trace) local_prof = {};
        const FuncJob& fj = d_jobs[pd.jid];
        uint32_t c_tlen = (cr.tok_end > cr.tok_start) ? (cr.tok_end - cr.tok_start) : 1u;
        uint32_t est_ir = c_tlen * 6u + 640u;
        if (est_ir > 256 * 1024u) est_ir = 256 * 1024u;
        uint32_t ir_off = atomicAdd(d_ir_bump, est_ir);
        if (ir_off + est_ir > ir_arena_cap) {
            cr.abort_flag = 1u;
            cr.err_code   = -99;
            return;
        }
        cr.ir_off = ir_off;
        my_sc->dscr.init(nullptr, nullptr, nullptr, 0u, fj.tu_id);
        my_sc->if_jmp_sp     = 0;
        my_sc->bin_sp        = 0;
        my_sc->call_arg_sp   = 0;

        bool in_pch = ((fj.func_flags & 256u) != 0) && (pch_ts.d_src != nullptr);
        fc = {};
        fc.cur = {in_pch ? &pch_ts : &ts, cr.tok_start, cr.tok_end, &my_sc->dscr};
        fc.wave_ts = &ts;
        fc.pch_ts  = pch_ts.d_src ? &pch_ts : nullptr;
        fc.env = &d_envs[fj.tu_id];
        fc.a   = {d_ir_arena + ir_off, 0, est_ir, 0, false, 0, d_ir_loc ? (d_ir_loc + ir_off) : nullptr, 0, 0};
        fc.sc  = my_sc;
        fc.local_hash_ptr   = my_lhash;
        fc.sym_cache_ptr    = my_scache;
        fc.sym_cache_mask   = my_smask;
        fc.field_cache_ptr  = my_fcache;
        fc.field_cache_mask = my_fmask;
        if (fj.tu_id == last_tu_id && my_sc->cache_epoch != 0u) fc.cache_epoch = my_sc->cache_epoch;
        last_tu_id = fj.tu_id;
        fc.func_sym_id  = fj.sym_id;
        fc.func_type_id = fj.type_id;
        fc.tu_id        = fj.tu_id;
        fc.prof         = d_trace ? &local_prof : nullptr;
        fc.d_trace_ptr  = d_trace;
        fc.exp_flags    = (uint8_t)exp_flags;
        fc.d_def_static     = d_def_static;
        fc.d_def_static_cnt = d_def_static_cnt;

        fc.compile_par_chunk(pd, cr);

        if (d_trace) {
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            record_parse_trace(d_trace, pd.jid, fj.tu_id, fj.sym_id, c_tlen, cr.ir_len, kclk, 2u, local_prof);
        }
    };

    auto run_solo_item = [&](uint32_t packed) {
        if (packed & 0x80000000u) run_par_chunk(packed & 0x7FFFFFFFu);
        else run_full_func(packed, nullptr);
    };

    auto run_skel = [&](uint32_t pf) {
        ParFuncDesc& pd = d_par_funcs[pf];
        run_full_func(pd.jid, &pd);
        __threadfence();
        if (pd.skel_ok && pd.num_chunks > 0u) {
            atomicOr(&d_par_sched[PAR_SCHED_MASK_OFF + (pf >> 5)], 1u << (pf & 31u));
            __threadfence();
        }
        atomicAdd(&d_par_sched[1u], 1u);
    };

    // Phase 0: Legacy standalone skeleton phase (unused when fused in Phase 1!)
    if (par_phase == 0u) {
        if (wid >= n_par_funcs) return;
        ParFuncDesc& pd = d_par_funcs[wid];
        run_full_func(pd.jid, &pd);
        return;
    }

    // Phase 2: Work-stealing fallback for aborted split funcs OR ICF fallback funcs (fine-grained batch=1 -> zero stragglers!)
    if (par_phase == 2u) {
        while (true) {
            uint32_t fi = atomicAdd(&d_par_sched[PAR_SCHED_FB_OFF], 1u);
            if (fi >= n_fallback) break;
            run_full_func(d_fallback_jids[fi], nullptr);
        }
        return;
    }

    // Phase 3 (Launch A): Low-WPS Heavy Tail Stage (skeletons + parallel chunks + heavy unsplit solo funcs)!
    // Runs at 2-4 warps/SM inside GA102's 2 MB dTLB & 6 MB L2 with zero bulk-storm contention (~4x faster per straggler!).
    if (par_phase == 3u) {
        while (true) {
            if (n_par_funcs > 0u && *((volatile uint32_t*)&d_par_sched[0u]) < n_par_funcs) {
                uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
                if (ord_pf < n_par_funcs) {
                    run_skel(d_par_sched[PAR_SCHED_HDR + PAR_MAX_FUNCS + ord_pf]);
                    continue;
                }
            }
            if (n_par_chunks > 0u) {
                uint32_t claimed_cid = UINT32_MAX;
                for (uint32_t w = 0u; w < PAR_SCHED_MASK_WORDS; w++) {
                    uint32_t m = *((volatile uint32_t*)&d_par_sched[PAR_SCHED_MASK_OFF + w]);
                    if (!m) continue;
                    uint32_t b = (uint32_t)(__ffs((int)m) - 1);
                    uint32_t pf = (w << 5) | b;
                    uint32_t c = atomicAdd(&d_par_sched[PAR_SCHED_HDR + pf], 1u);
                    uint32_t nc = d_par_funcs[pf].num_chunks;
                    if (c < nc) {
                        claimed_cid = d_par_funcs[pf].chunk_base + c;
                        if (c + 1u >= nc) atomicAnd(&d_par_sched[PAR_SCHED_MASK_OFF + w], ~(1u << b));
                        break;
                    } else {
                        atomicAnd(&d_par_sched[PAR_SCHED_MASK_OFF + w], ~(1u << b));
                    }
                }
                if (claimed_cid != UINT32_MAX) {
                    run_par_chunk(claimed_cid);
                    continue;
                }
            }
            if (n_solo_total > 0u && d_heavy_armed && *((volatile uint32_t*)&d_heavy_armed[3]) < n_solo_total) {
                uint32_t si = atomicAdd(&d_heavy_armed[3], 1u);
                if (si < n_solo_total) {
                    run_solo_item(d_solo_ids[si]);
                    continue;
                }
            }
            if (*((volatile uint32_t*)&d_par_sched[1u]) >= n_par_funcs &&
                (!d_heavy_armed || *((volatile uint32_t*)&d_heavy_armed[3]) >= n_solo_total)) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < PAR_SCHED_MASK_WORDS; w++) any_m |= *((volatile uint32_t*)&d_par_sched[PAR_SCHED_MASK_OFF + w]);
                if (!any_m) break;
                continue;
            }
            __nanosleep(512u);
        }
        return;
    }

    // Phase 4 (Launch B): `(pch_id, tu_id)`-Tiled Bulk Stage with warp batching & persistent SMEM sym/field caches!
    if (par_phase == 4u) {
        bool has_icf_tail = (lpw & 0x80000000u) != 0u;
        uint32_t raw_b = lpw & 0x7FFFFFFFu;
        uint32_t batch_sz = (raw_b >= 1u && raw_b <= 32u) ? raw_b : 1u;
        while (true) {
            uint32_t base = atomicAdd(d_next_job, batch_sz);
            if (base >= num_jobs) break;
            uint32_t lim = (base + batch_sz < num_jobs) ? (base + batch_sz) : num_jobs;
            bool hit_icf_tail = false;
            for (uint32_t fslot = base; fslot < lim; fslot++) {
                uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[fslot] : fslot;
                if (d_job_par_id) {
                    uint32_t pst = d_job_par_id[jid];
                    if (has_icf_tail && pst == 0xFFFFFFFDu) { hit_icf_tail = true; break; }
                    if (pst != UINT32_MAX) continue;
                }
                run_full_func(jid, nullptr);
            }
            if (hit_icf_tail) { atomicMax(d_next_job, num_jobs); break; }
        }
        return;
    }

    // Phase 1: FUSED Skeletons + Solo-SM Heavy Funcs + Dynamic Chunks + Bulk across ALL 82 SMs AT t=0!
    // Eliminates the entire serial `skel` barrier (~7-10ms/wave)!
    uint32_t smid = 0u;
    asm("mov.u32 %0, %%smid;" : "=r"(smid));
    smid &= 127u;

    uint32_t* d_sm_owner = d_sm_heavy ? (d_sm_heavy + 132) : nullptr;
    bool is_sm_primary = (!d_sm_owner) ? true : (atomicCAS(&d_sm_owner[smid], 0u, 1u) == 0u);
    const uint32_t total_top = n_par_funcs + n_solo_total;
    const uint32_t drain_lim = (n_solo_cap > 0u && solo_drain_lim < n_solo_total) ? solo_drain_lim : ((n_solo_cap > 0u) ? n_solo_total : 0u);

    if (n_solo_cap > 0u && total_top > 0u && d_sm_heavy && d_heavy_armed) {
        if (is_sm_primary) {
            uint32_t h = atomicAdd(&d_heavy_armed[1], 1u);
            if (h < n_solo_cap) {
                atomicAdd(&d_sm_heavy[smid], 1u);
                __threadfence();
                atomicAdd(&d_heavy_armed[0], 1u);
                // ADAPTIVE SOLO-SM DRAIN: run top skeletons + top `drain_lim` unsplit heavy functions
                // at 1 warp/SM (ZERO SM contention -> 4x faster per straggler!), then release SM back to bulk!
                uint32_t skel_solo_cap = (n_par_funcs > 0u) ? ((n_par_funcs < (n_solo_cap >> 1)) ? n_par_funcs : (n_solo_cap >> 1)) : 0u;
                if (skel_solo_cap == 0u && n_par_funcs > 0u) skel_solo_cap = 1u;
                if (h < skel_solo_cap) {
                    uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
                    if (ord_pf < n_par_funcs) run_skel(d_par_sched[PAR_SCHED_HDR + PAR_MAX_FUNCS + ord_pf]);
                }
                while (true) {
                    uint32_t si = atomicAdd(&d_heavy_armed[2], 1u);
                    if (si >= drain_lim) break;
                    run_solo_item(d_solo_ids[si]);
                }
                atomicSub(&d_sm_heavy[smid], 1u);
                __threadfence();
            }
        } else {
            uint64_t w0 = clock64();
            while (*((volatile uint32_t*)&d_heavy_armed[0]) < n_solo_cap && (clock64() - w0) < 131072ULL) {}
        }
    }

    const uint32_t n_arm = (total_top == 0u && num_jobs >= 64u) ? 24u : 0u;
    if (!is_sm_primary && d_sm_heavy && d_heavy_armed && n_arm > 0u) {
        uint64_t w0 = clock64();
        while (*((volatile uint32_t*)d_heavy_armed) < n_arm && (clock64() - w0) < 65536ULL) {}
    }

    const uint32_t rem_solo = (n_solo_total > drain_lim) ? (n_solo_total - drain_lim) : 0u;
    bool first_primary = is_sm_primary;
    while (true) {
        if (!is_sm_primary && d_sm_heavy && *((volatile uint32_t*)&d_sm_heavy[smid]) != 0u) {
            if (*((volatile uint32_t*)d_next_job) >= num_jobs &&
                *((volatile uint32_t*)&d_par_sched[1u]) >= n_par_funcs &&
                *((volatile uint32_t*)&d_heavy_armed[3]) >= rem_solo) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < PAR_SCHED_MASK_WORDS; w++) any_m |= *((volatile uint32_t*)&d_par_sched[PAR_SCHED_MASK_OFF + w]);
                if (!any_m) break;
            }
            __nanosleep(4096u);
            continue;
        }
        // 1. Drain remaining skeletons immediately across all active SMs!
        if (n_par_funcs > 0u && *((volatile uint32_t*)&d_par_sched[0u]) < n_par_funcs) {
            uint32_t ord_pf = atomicAdd(&d_par_sched[0u], 1u);
            if (ord_pf < n_par_funcs) {
                uint32_t pf = d_par_sched[PAR_SCHED_HDR + PAR_MAX_FUNCS + ord_pf];
                run_skel(pf);
                continue;
            }
        }
        // 2. Claim any ready parallel chunks from finished skeletons (~8 cycles check!)
        if (n_par_chunks > 0u) {
            uint32_t claimed_cid = UINT32_MAX;
            for (uint32_t w = 0u; w < PAR_SCHED_MASK_WORDS; w++) {
                uint32_t m = *((volatile uint32_t*)&d_par_sched[PAR_SCHED_MASK_OFF + w]);
                if (!m) continue;
                uint32_t b = (uint32_t)(__ffs((int)m) - 1);
                uint32_t pf = (w << 5) | b;
                uint32_t c = atomicAdd(&d_par_sched[PAR_SCHED_HDR + pf], 1u);
                uint32_t nc = d_par_funcs[pf].num_chunks;
                if (c < nc) {
                    claimed_cid = d_par_funcs[pf].chunk_base + c;
                    if (c + 1u >= nc) atomicAnd(&d_par_sched[PAR_SCHED_MASK_OFF + w], ~(1u << b));
                    break;
                } else {
                    atomicAnd(&d_par_sched[PAR_SCHED_MASK_OFF + w], ~(1u << b));
                }
            }
            if (claimed_cid != UINT32_MAX) {
                run_par_chunk(claimed_cid);
                continue;
            }
        }
        // 3. Drain remaining heavy unsplit solo items [drain_lim .. n_solo_total)!
        if (rem_solo > 0u && d_heavy_armed && *((volatile uint32_t*)&d_heavy_armed[3]) < rem_solo) {
            uint32_t h2 = atomicAdd(&d_heavy_armed[3], 1u);
            if (h2 < rem_solo) {
                run_solo_item(d_solo_ids[drain_lim + h2]);
                continue;
            }
        }
        // 4. Bulk functions (warp-batched TU-contiguous claim when lpw > 1 & d_tu_order is supplied)!
        uint32_t batch_sz = (!use_cas_claim && lpw > 1u && lpw <= 32u) ? lpw : 1u;
        uint32_t fslot_base = atomicAdd(d_next_job, batch_sz);
        if (fslot_base >= num_jobs) {
            // Check if all skeletons finished AND all ready chunks drained
            if (*((volatile uint32_t*)&d_par_sched[1u]) >= n_par_funcs &&
                (!d_heavy_armed || *((volatile uint32_t*)&d_heavy_armed[3]) >= rem_solo)) {
                uint32_t any_m = 0u;
                for (uint32_t w = 0u; w < PAR_SCHED_MASK_WORDS; w++) any_m |= *((volatile uint32_t*)&d_par_sched[PAR_SCHED_MASK_OFF + w]);
                if (!any_m) break;
                continue; // grab remaining chunk right away!
            }
            __nanosleep((num_jobs <= 64u) ? 256u : 2048u);
            continue;
        }
        uint32_t fslot_lim = (fslot_base + batch_sz < num_jobs) ? (fslot_base + batch_sz) : num_jobs;
        for (uint32_t fslot = fslot_base; fslot < fslot_lim; fslot++) {
            bool is_first_arm = (first_primary && fslot < n_arm);
            first_primary = false;

            uint32_t jid = d_sorted_job_idx ? d_sorted_job_idx[fslot] : fslot;
            if (d_job_par_id) {
                if (use_cas_claim) {
                    if (*((volatile uint32_t*)&d_job_par_id[jid]) != UINT32_MAX ||
                        atomicCAS(&d_job_par_id[jid], UINT32_MAX, 0xFFFFFFFBu) != UINT32_MAX) {
                        if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                        continue;
                    }
                } else {
                    uint32_t pst = d_job_par_id[jid];
                    if (pst == 0xFFFFFFFDu && batch_sz > 1u) {
                        atomicMax(d_next_job, num_jobs);
                        break;
                    }
                    if (pst != UINT32_MAX) {
                        if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);
                        continue;
                    }
                }
            }
            FuncJob& fj = d_jobs[jid];
            bool is_heavy = (is_sm_primary && d_sm_heavy != nullptr && total_top == 0u && fslot < 24u && fj.tok_len >= 4000u);
            if (is_heavy) {
                atomicAdd(&d_sm_heavy[smid], 1u);
                __threadfence();
            }
            if (is_first_arm && d_heavy_armed) atomicAdd(d_heavy_armed, 1u);

            run_full_func(jid, nullptr);
            if (is_heavy) atomicSub(&d_sm_heavy[smid], 1u);
        }
    }
}

// Kernel D1b: 32-Lane Warp-Parallel Global Post-IR Dead `static inline` Pruning across ALL 82 SMs!
// Crushes SQLite (2 TUs, 3017 funcs) from 22.84ms -> <0.5ms and FFmpeg from 13.08ms -> ~1.5ms!
__global__ void k_post_ir_seed(
    const char* __restrict__ d_src,
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) {
        if (tid == 0) env.has_real_asm = (env.num_top_asms > 0) ? 1u : 0u;
        return;
    }
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t k = tid; k < env.num_data_relocs; k += blockDim.x) {
        const RelocRec& rr = env.data_relocs[k];
        if (rr.target_kind == REL_SYM && rr.target_id < nsyms) {
            atomicOr((uint32_t*)&env.syms[rr.target_id].is_referenced, 4u);
        }
    }
    for (uint32_t s = tid; s < nsyms; s += blockDim.x) {
        if (env.syms[s].is_alias && env.syms[s].alias_len > 0) {
            const char* anm = tu_str_ptr(env, d_src, env.syms[s].alias_off);
            uint64_t ah = fnv1a_hash(anm, env.syms[s].alias_len);
            int32_t tsid = tu_find_sym_ro(env, d_src, env.sym_hash, ah, anm, env.syms[s].alias_len);
            if (tsid >= 0 && (uint32_t)tsid < nsyms) {
                atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
            }
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        bool is_root = ((fj.func_flags & 32u) != 0) ||
                       (env.num_top_asms > 0 && !(fj.func_flags & 1u)) ||
                       (fj.sym_id < nsyms && (env.syms[fj.sym_id].linkage != LINK_STATIC || (env.syms[fj.sym_id].is_referenced & 6u) != 0));
        if (is_root) fj.func_flags |= 4u;
    }
}

__global__ void k_post_ir_scan(
    const char* __restrict__ d_src,
    TuEnv* __restrict__ d_envs,
    const TuEnv* __restrict__ d_pch_envs,
    const int8_t* __restrict__ d_tu_pch_id,
    FuncJob* __restrict__ d_jobs,
    const IrOp* __restrict__ d_ir_arena,
    const IrFuncMeta* __restrict__ d_meta,
    const uint32_t* __restrict__ d_icf_canon,
    const uint8_t* __restrict__ d_icf_ok,
    uint32_t total_funcs,
    const uint32_t* __restrict__ d_gate = nullptr)
{
    if (d_gate != nullptr && *d_gate == 0u) return;
    uint32_t wid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t stride = (gridDim.x * blockDim.x) >> 5;
    for (uint32_t jid = wid; jid < total_funcs; jid += stride) {
        uint32_t fl = d_jobs[jid].func_flags;
        if (!(fl & 4u) || (fl & 8u)) continue;
        uint32_t tu = d_jobs[jid].tu_id;
        TuEnv& env = d_envs[tu];
        uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
        bool need_remap = false;
        uint32_t can_tu = tu, remap_min_sid = 0u;
        if ((fl & 512u) && d_icf_canon && d_icf_ok) {
            uint32_t cid = d_icf_canon[jid];
            if (cid < total_funcs) {
                uint8_t ok = d_icf_ok[cid];
                if (ok == 2u || ok == 3u) {
                    int32_t dup_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[tu] : -1;
                    int32_t can_pid = (d_pch_envs && d_tu_pch_id) ? (int32_t)d_tu_pch_id[d_jobs[cid].tu_id] : -1;
                    bool same_pch = (dup_pid >= 0 && dup_pid == can_pid);
                    if (ok == 3u || !same_pch) {
                        need_remap = true;
                        can_tu = d_jobs[cid].tu_id;
                        remap_min_sid = same_pch ? d_pch_envs[dup_pid].num_syms : 0u;
                    }
                }
            }
        }
        const IrFuncMeta fm = d_meta[jid];
        const IrOp* ops = d_ir_arena + fm.ir_off;
        uint32_t my_asm = 0u;
        for (uint32_t k = lane; k < fm.ir_len; k += 32u) {
            const IrOp o = ops[k];
            if (o.op == IR_INLINE_ASM) my_asm = 1u;
            if (o.op == IR_CALL_SYM || o.op == IR_MOV_RIP_GOT || o.op == IR_MOV_SYM_32S ||
                (o.op == IR_LEA_RIP_RELOC && o.r2 == REL_SYM)) {
                uint32_t tsid = (uint32_t)o.imm;
                if (need_remap && tsid >= remap_min_sid) {
                    int32_t dsid = icf_remap_sym(d_envs[can_tu], env, d_src, tsid);
                    if (dsid < 0) continue;
                    tsid = (uint32_t)dsid;
                }
                if (tsid < nsyms && !(env.syms[tsid].is_referenced & 4u)) {
                    atomicOr((uint32_t*)&env.syms[tsid].is_referenced, 4u);
                }
            }
        }
        bool any_asm = (__ballot_sync(0xFFFFFFFFu, my_asm != 0u) != 0u);
        if (lane == 0u) {
            d_jobs[jid].func_flags = fl | 8u | (any_asm ? 64u : 0u);
        }
    }
}

__global__ void k_post_ir_mark(
    const TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    uint32_t total_funcs,
    uint32_t* __restrict__ d_changed,
    const uint32_t* __restrict__ d_gate = nullptr)
{
    if (d_gate != nullptr && *d_gate == 0u) return;
    uint32_t jid = blockIdx.x * blockDim.x + threadIdx.x;
    if (jid >= total_funcs) return;
    FuncJob& fj = d_jobs[jid];
    if (fj.func_flags & 4u) return;
    const TuEnv& env = d_envs[fj.tu_id];
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    if (fj.sym_id < nsyms && (env.syms[fj.sym_id].is_referenced & 4u)) {
        fj.func_flags |= 4u;
        atomicOr(d_changed, 1u);
    }
}

__global__ void k_post_ir_finalize(
    const TuDesc* __restrict__ d_tus,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_jobs,
    IrFuncMeta* __restrict__ d_meta,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    uint32_t tid = threadIdx.x;
    uint32_t fs = d_tus[tu].func_start;
    uint32_t fc = d_tus[tu].func_count;
    TuEnv& env = d_envs[tu];
    if (fc == 0) return;
    uint32_t nsyms = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    __shared__ uint32_t s_live_asm;
    if (tid == 0) s_live_asm = 0;
    __syncthreads();
    uint32_t my_asm = 0;
    for (uint32_t i = tid; i < fc; i += blockDim.x) {
        FuncJob& fj = d_jobs[fs + i];
        if (!(fj.func_flags & 4u)) {
            fj.func_flags |= 16u;
            if (!(fj.func_flags & 1024u)) d_meta[fs + i].ir_len = 0; // keep IR alive if live ICF dup needs it!
            if (fj.sym_id < nsyms) {
                env.syms[fj.sym_id].linkage = LINK_LOCAL;
                env.syms[fj.sym_id].is_defined = 0;
            }
        } else if (fj.func_flags & 64u) {
            my_asm++;
            if (fj.sym_id < nsyms) atomicOr((uint32_t*)&env.syms[fj.sym_id].is_referenced, 8u);
        }
    }
    if (my_asm) atomicAdd(&s_live_asm, my_asm);
    __syncthreads();
    if (tid == 0) {
        if (env.num_top_asms > 0 || s_live_asm > 0) env.has_real_asm = 1u;
        else env.has_real_asm = 0u;
    }
}


} // namespace

namespace arch_d {

static void ensure_parse_ir_l1() {
    static std::once_flag once;
    std::call_once(once, []() {
        gpu_prefer_max_l1(k_arch_d_parse_to_ir<false, false>);
        gpu_prefer_max_l1(k_arch_d_parse_to_ir<true, true>);
    });
}

void configure_parse_ir_carveout(int carveout) {
    ensure_parse_ir_l1();
    cudaFuncSetAttribute((const void*)k_arch_d_parse_to_ir<false, false>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
    cudaFuncSetAttribute((const void*)k_arch_d_parse_to_ir<true, true>,
                         cudaFuncAttributePreferredSharedMemoryCarveout, carveout);
}

int parse_ir_max_occ_blocks(bool kern_model) {
    int occ_blks = 0;
    if (!kern_model) {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_arch_d_parse_to_ir<false, false>, 64, 0);
    } else {
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_blks, k_arch_d_parse_to_ir<true, true>, 64, 0);
    }
    return occ_blks;
}

void launch_match_func_parens(
    uint32_t warp_blocks,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const TuEnv* d_envs, const FuncJob* d_jobs,
    const uint32_t* d_sorted_job_idx, const uint32_t* d_job_par_id,
    uint32_t num_jobs, uint32_t* d_next_job, uint32_t* d_wave_has_asm)
{
    k_match_func_parens<<<warp_blocks, 128>>>(
        ts, pch_ts, d_envs, d_jobs, d_sorted_job_idx, d_job_par_id, num_jobs, d_next_job, d_wave_has_asm);
}

void launch_match_inline_helper_parens(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_flat_raw, const uint32_t* d_bfs_queue,
    uint32_t bfs_alive, uint32_t* d_wave_has_asm)
{
    if (bfs_alive == 0u) return;
    k_match_inline_helper_parens<<<(bfs_alive + 255u) / 256u, 256>>>(
        ts, pch_ts, d_flat_raw, d_bfs_queue, bfs_alive, d_wave_has_asm);
}

void launch_par_plan_splits(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    const FuncJob* d_jobs, const uint32_t* d_sorted_job_idx,
    uint32_t cand_n, uint32_t par_min_toks, uint32_t par_min_region,
    ParFuncDesc* d_par_funcs, ParChunkResult* d_par_chunks, uint32_t max_par_chunks,
    uint32_t* d_job_par_id, uint32_t* d_solo_ids, uint32_t* d_solo_toks,
    uint32_t* d_par_toks, uint32_t* d_par_ctrl)
{
    if (cand_n == 0u) return;
    k_par_plan_splits<<<cand_n, 1>>>(
        ts, pch_ts, d_jobs, d_sorted_job_idx, cand_n, par_min_toks, par_min_region,
        d_par_funcs, d_par_chunks, max_par_chunks, d_job_par_id, d_solo_ids, d_solo_toks, d_par_toks, d_par_ctrl);
}

void launch_par_sort_sched(
    uint32_t* d_skel_order, uint32_t* d_solo_ids, const uint32_t* d_solo_toks,
    const uint32_t* d_par_ctrl)
{
    k_par_sort_sched<<<2, 512>>>(d_skel_order, d_solo_ids, d_solo_toks, d_par_ctrl);
}

void launch_build_tu_order(
    const FuncJob* d_jobs, const int8_t* d_tu_pch_id, const uint32_t* d_job_par_id,
    uint32_t total_funcs, uint32_t* d_keys_in, uint32_t* d_vals_in)
{
    if (total_funcs == 0u) return;
    k_build_tu_order<<<(total_funcs + 255u) / 256u, 256>>>(
        d_jobs, d_tu_pch_id, d_job_par_id, total_funcs, d_keys_in, d_vals_in);
}

void launch_parse_to_ir(
    bool kern_model,
    uint32_t grid_n, uint32_t bdim,
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    TuEnv* d_envs, FuncJob* d_jobs, const uint32_t* d_sorted_job_idx,
    uint32_t num_jobs, uint32_t* d_next_job, FuncScratch* d_scratches,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap, IrFuncMeta* d_meta,
    uint32_t sm_cnt, uint32_t* d_sm_heavy, uint32_t* d_heavy_armed, uint32_t par_phase,
    ParFuncDesc* d_par_funcs, uint32_t n_par_funcs,
    ParChunkResult* d_par_chunks, uint32_t n_par_chunks,
    uint32_t* d_job_par_id, const uint32_t* d_solo_ids,
    uint32_t n_solo_total, uint32_t n_solo_cap, uint32_t solo_drain_lim,
    const uint32_t* d_fallback_jids, uint32_t n_fallback,
    uint32_t* d_par_sched, DeferredLocalStaticInit* d_def_static,
    uint32_t* d_def_static_cnt, uint32_t lpw, uint32_t use_cas_claim,
    ParseTraceRec* d_trace,
    uint32_t* d_ir_loc,
    DbgFuncMetaGPU* d_dbg_func_meta,
    DbgLocalVar* d_dbg_vars,
    uint32_t* d_dbg_var_bump,
    uint32_t dbg_var_cap,
    uint32_t exp_flags)
{
    if (grid_n == 0u) return;
    if (kern_model) {
        k_arch_d_parse_to_ir<true, true><<<grid_n, bdim>>>(
            ts, pch_ts, d_envs, d_jobs, d_sorted_job_idx, num_jobs, d_next_job, d_scratches,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, sm_cnt, d_sm_heavy, d_heavy_armed, par_phase,
            d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks, d_job_par_id, d_solo_ids,
            n_solo_total, n_solo_cap, solo_drain_lim, d_fallback_jids, n_fallback, d_par_sched,
            d_def_static, d_def_static_cnt, lpw, use_cas_claim, d_trace,
            d_ir_loc, d_dbg_func_meta, d_dbg_vars, d_dbg_var_bump, dbg_var_cap, exp_flags);
    } else {
        k_arch_d_parse_to_ir<false, false><<<grid_n, bdim>>>(
            ts, pch_ts, d_envs, d_jobs, d_sorted_job_idx, num_jobs, d_next_job, d_scratches,
            d_ir_arena, d_ir_bump, ir_arena_cap, d_meta, sm_cnt, d_sm_heavy, d_heavy_armed, par_phase,
            d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks, d_job_par_id, d_solo_ids,
            n_solo_total, n_solo_cap, solo_drain_lim, d_fallback_jids, n_fallback, d_par_sched,
            d_def_static, d_def_static_cnt, lpw, use_cas_claim, d_trace,
            d_ir_loc, d_dbg_func_meta, d_dbg_vars, d_dbg_var_bump, dbg_var_cap, exp_flags);
    }
}

void launch_par_stitch(
    const char* d_src, const TuEnv* d_envs, FuncJob* d_jobs,
    IrOp* d_ir_arena, uint32_t* d_ir_bump, uint32_t ir_arena_cap,
    IrFuncMeta* d_meta, const ParFuncDesc* d_par_funcs, uint32_t n_par_funcs,
    const ParChunkResult* d_par_chunks, uint32_t* d_fallback_jids,
    uint32_t* d_fallback_cnt,
    uint32_t* d_ir_loc)
{
    if (n_par_funcs == 0u) return;
    k_par_stitch<<<n_par_funcs, 128>>>(
        d_src, d_envs, d_jobs, d_ir_arena, d_ir_bump, ir_arena_cap, d_meta,
        d_par_funcs, n_par_funcs, d_par_chunks, d_fallback_jids, d_fallback_cnt, d_ir_loc);
}

void launch_par_local_static_init(
    TokenStreamSoA ts, TokenStreamSoA pch_ts,
    TuEnv* d_envs, const DeferredLocalStaticInit* d_items, uint32_t n_items)
{
    if (n_items == 0u) return;
    k_par_local_static_init<<<n_items, 256>>>(ts, pch_ts, d_envs, d_items, n_items);
}

void launch_post_ir_seed(
    const char* d_src, const TuDesc* d_tus, TuEnv* d_envs,
    FuncJob* d_jobs, uint32_t num_tus)
{
    k_post_ir_seed<<<num_tus, 128>>>(d_src, d_tus, d_envs, d_jobs, num_tus);
}

void launch_post_ir_scan(
    uint32_t warp_blocks,
    const char* d_src, TuEnv* d_envs, const TuEnv* d_pch_envs,
    const int8_t* d_tu_pch_id, FuncJob* d_jobs,
    const IrOp* d_ir_arena, const IrFuncMeta* d_meta,
    const uint32_t* d_icf_canon, const uint8_t* d_icf_ok, uint32_t total_funcs,
    const uint32_t* d_gate)
{
    k_post_ir_scan<<<warp_blocks, 128>>>(
        d_src, d_envs, d_pch_envs, d_tu_pch_id, d_jobs, d_ir_arena, d_meta, d_icf_canon, d_icf_ok, total_funcs, d_gate);
}

void launch_post_ir_mark(
    const TuEnv* d_envs, FuncJob* d_jobs, uint32_t total_funcs, uint32_t* d_changed,
    const uint32_t* d_gate)
{
    if (total_funcs == 0u) return;
    k_post_ir_mark<<<(total_funcs + 255u) / 256u, 256>>>(d_envs, d_jobs, total_funcs, d_changed, d_gate);
}

void launch_post_ir_finalize(
    const TuDesc* d_tus, TuEnv* d_envs, FuncJob* d_jobs,
    IrFuncMeta* d_meta, uint32_t num_tus)
{
    k_post_ir_finalize<<<num_tus, 128>>>(d_tus, d_envs, d_jobs, d_meta, num_tus);
}

} // namespace arch_d
