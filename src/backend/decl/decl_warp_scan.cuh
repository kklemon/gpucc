#pragma once
#include "backend/decl/decl_top_fast.cuh"
#include "backend/decl/decl_deferred.cuh"

static constexpr uint8_t PRE_STATIC_ASSERT = 11u;

// ============================================================
// Multi-Warp Giant-TU Phase 3A Read-Only Parallel Pre-Scanner
// Splits giant TUs (>=180K toks or <=8 TUs >=32K toks) across GIANT_W=8 warps in parallel!
// ============================================================
// 32-Lane Warp-Parallel Safe Cut Finder (32x faster even when target lands inside a 200K-token array!)
__device__ inline uint32_t find_safe_tu_cut_warp(
    const TokenStreamSoA& ts, uint32_t target, uint32_t tok_start, uint32_t tok_end, uint32_t lane)
{
    if (target <= tok_start) return tok_start;
    if (target >= tok_end) return tok_end;
    const uint8_t* kinds  = ts.d_kind;
    const int32_t* depths = ts.d_depth;
    for (uint32_t base = target; base < tok_end; base += 32u) {
        uint32_t p = base + lane;
        bool ok = false;
        if (p < tok_end && __ldg(depths + p) == 0) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_STATIC || k == TK_EXTERN || k == TK_TYPEDEF || k == TK_INLINE || k == TK_STATIC_ASSERT) {
                uint8_t kp = __ldg(kinds + p - 1u);
                int32_t dp = __ldg(depths + p - 1u);
                if ((kp == TK_SEMI && dp == 0) || (kp == TK_RBRACE && dp == 1)) ok = true;
            }
        }
        uint32_t m = __ballot_sync(0xFFFFFFFFu, ok);
        if (m != 0u) return base + (uint32_t)(__ffs(m) - 1);
    }
    return tok_end;
}

static __device__ __noinline__ void run_giant_tu_prescan_warp(
    const TokenStreamSoA& ts,
    uint32_t chunk_s,
    uint32_t chunk_e,
    PreDeclItem* out_items,
    uint32_t max_items,
    uint32_t& out_cnt,
    uint32_t lane,
    bool exp_decl = false)
{
    using namespace decl_attr_hash;

    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint32_t cur_pos = chunk_s;
    uint32_t n_out   = 0u;

    auto emit_serial_span = [&](uint32_t s, uint32_t e) {
        if (lane == 0 && e > s) {
            if (n_out > 0u && (out_items[n_out - 1u].meta >> 24) == PRE_SERIAL &&
                out_items[n_out - 1u].end_pos == s) {
                out_items[n_out - 1u].end_pos = e;
            } else if (n_out < max_items) {
                out_items[n_out++] = { s, e, 0u, 0u, ((uint32_t)PRE_SERIAL << 24), 0u };
            }
        }
    };

    while (cur_pos < chunk_e) {
        uint8_t fk = __ldg(kinds + cur_pos);
        if (fk == TK_EOF) break;
        if (fk == TK_SEMI) { cur_pos++; continue; }

        // Overflow guard: leave 1 slot so remainder becomes one exact PRE_SERIAL span!
        if (__shfl_sync(0xFFFFFFFFu, n_out, 0) + 2u >= max_items) {
            emit_serial_span(cur_pos, chunk_e);
            break;
        }

        // 1. _Static_assert(...); -> emit PRE_STATIC_ASSERT (deferred to post-3B-Struct parallel check -> ZERO ensure_type_complete cascades on tu=0!)
        if (fk == TK_STATIC_ASSERT) {
            uint32_t nxt = warp_skip_static_assert(kinds, cur_pos, chunk_e, lane);
            if (lane == 0 && nxt > cur_pos) {
                out_items[n_out++] = { cur_pos, nxt, 0u, 0u, ((uint32_t)PRE_STATIC_ASSERT << 24), 0u };
            }
            cur_pos = nxt;
            continue;
        }

        uint8_t fk1 = (cur_pos + 1u < chunk_e) ? __ldg(kinds + cur_pos + 1u) : TK_EOF;
        uint8_t fk2 = (cur_pos + 2u < chunk_e) ? __ldg(kinds + cur_pos + 2u) : TK_EOF;

        // 2. Forward tag decl `struct/union/enum IDENT;`
        if ((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && fk1 == TK_IDENT && fk2 == TK_SEMI) {
            if (lane == 0) {
                out_items[n_out++] = { (uint32_t)fk, 0u, cur_pos + 1u, 0u, ((uint32_t)PRE_FWD_TAG << 24), 0u };
            }
            cur_pos += 3u;
            continue;
        }

        // 2b. Top-level `asm [qualifiers] ( TK_STR+ ) ;` -> PRE_TOP_ASM!
        if (fk == TK_ASM) {
            uint32_t fstr = 0u, astr = 0u, after_s = 0u;
            if (lane == 0) {
                uint32_t p = cur_pos + 1u;
                while (p < chunk_e && (__ldg(kinds + p) == TK_VOLATILE || __ldg(kinds + p) == TK_CONST ||
                                       __ldg(kinds + p) == TK_INLINE || __ldg(kinds + p) == TK_GOTO)) p++;
                if (p + 3u < chunk_e && __ldg(kinds + p) == TK_LPAREN && __ldg(kinds + p + 1u) == TK_STR) {
                    fstr = p + 1u;
                    uint32_t q = fstr;
                    while (q < chunk_e && __ldg(kinds + q) == TK_STR) q++;
                    if (q < chunk_e && __ldg(kinds + q) == TK_RPAREN) {
                        astr = q;
                        uint32_t end_a = q + 1u;
                        if (end_a < chunk_e && __ldg(kinds + end_a) == TK_SEMI) end_a++;
                        after_s = end_a;
                    }
                }
            }
            after_s = __shfl_sync(0xFFFFFFFFu, after_s, 0);
            if (after_s != 0u) {
                if (lane == 0) {
                    out_items[n_out++] = { cur_pos, after_s, fstr, astr, ((uint32_t)PRE_TOP_ASM << 24), 0u };
                }
                cur_pos = after_s;
                continue;
            }
        }

        // 2c. Linux `__ADDRESSABLE(sym)` -> PRE_ADDRESSABLE!
        if (fk == TK_STATIC && fk1 == TK_VOID && fk2 == TK_STAR) {
            uint32_t nt = 0u, tt = 0u, st = 0u, after_s = 0u;
            if (lane == 0 && try_match_addressable_ro(ts, cur_pos, chunk_e, nt, tt, st, after_s)) {
                out_items[n_out++] = { nt, tt, st, cur_pos, ((uint32_t)PRE_ADDRESSABLE << 24), after_s };
            }
            after_s = __shfl_sync(0xFFFFFFFFu, after_s, 0);
            if (after_s != 0u) {
                cur_pos = after_s;
                continue;
            }
        }

        // 3. Deferrable `struct/union TAG { ... } [attrs];` (read-only attrs skip!)
        if ((fk == TK_STRUCT || fk == TK_UNION) && fk1 == TK_IDENT && fk2 == TK_LBRACE) {
            uint32_t lb = cur_pos + 2u;
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                uint32_t after_semi = 0u;
                uint32_t has_attr = 0u;
                if (lane == 0) {
                    uint32_t ap = rb + 1u;
                    while (ap < chunk_e) {
                        uint8_t ak = __ldg(kinds + ap);
                        if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                        if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                            has_attr = 1u; ap++;
                            if (ap < chunk_e && __ldg(kinds + ap) == TK_LPAREN) {
                                int pd = 1; ap++;
                                while (ap < chunk_e && pd > 0) {
                                    uint8_t ck = __ldg(kinds + ap);
                                    if (ck == TK_LPAREN) pd++;
                                    else if (ck == TK_RPAREN) pd--;
                                    ap++;
                                }
                            }
                            continue;
                        }
                        break;
                    }
                    if (ap < chunk_e && __ldg(kinds + ap) == TK_SEMI) after_semi = ap + 1u;
                }
                after_semi = __shfl_sync(0xFFFFFFFFu, after_semi, 0);
                has_attr   = __shfl_sync(0xFFFFFFFFu, has_attr, 0);
                if (after_semi != 0u) {
                    bool defer_ok = warp_struct_body_deferrable(kinds, lb, rb, lane, exp_decl);
                    if (defer_ok) {
                        if (lane == 0) {
                            uint32_t sub = ((fk == TK_UNION) ? 1u : 0u) | 2u | (has_attr ? 8u : 0u);
                            out_items[n_out++] = { cur_pos, lb, rb, cur_pos + 1u, ((uint32_t)PRE_STRUCT << 24) | (sub << 16), after_semi };
                        }
                        cur_pos = after_semi;
                        continue;
                    }
                }
            }
        }

        // 4. Deferrable `typedef struct/union [TAG] { ... } [attrs] NAME;` (read-only attrs skip!)
        if (fk == TK_TYPEDEF && (fk1 == TK_STRUCT || fk1 == TK_UNION)) {
            uint8_t fk3 = (cur_pos + 3u < chunk_e) ? __ldg(kinds + cur_pos + 3u) : TK_EOF;
            bool has_tag = (fk2 == TK_IDENT && fk3 == TK_LBRACE);
            bool is_anon = (fk2 == TK_LBRACE);
            if (has_tag || is_anon) {
                uint32_t lb = has_tag ? (cur_pos + 3u) : (cur_pos + 2u);
                uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
                if (rb != UINT32_MAX && rb > lb && rb - lb <= 16384u) {
                    uint32_t name_p = 0u;
                    uint32_t has_attr = 0u;
                    if (lane == 0) {
                        uint32_t ap = rb + 1u;
                        while (ap < chunk_e) {
                            uint8_t ak = __ldg(kinds + ap);
                            if (ak == TK_EXTENSION) { has_attr = 1u; ap++; continue; }
                            if (ak == TK_ATTRIBUTE || ak == TK_ALIGNAS) {
                                has_attr = 1u; ap++;
                                if (ap < chunk_e && __ldg(kinds + ap) == TK_LPAREN) {
                                    int pd = 1; ap++;
                                    while (ap < chunk_e && pd > 0) {
                                        uint8_t ck = __ldg(kinds + ap);
                                        if (ck == TK_LPAREN) pd++;
                                        else if (ck == TK_RPAREN) pd--;
                                        ap++;
                                    }
                                }
                                continue;
                            }
                            break;
                        }
                        if (ap + 1u < chunk_e && __ldg(kinds + ap) == TK_IDENT && __ldg(kinds + ap + 1u) == TK_SEMI) name_p = ap;
                    }
                    name_p   = __shfl_sync(0xFFFFFFFFu, name_p, 0);
                    has_attr = __shfl_sync(0xFFFFFFFFu, has_attr, 0);
                    if (name_p != 0u) {
                        bool defer_ok = warp_struct_body_deferrable(kinds, lb, rb, lane, exp_decl);
                        if (defer_ok) {
                            if (lane == 0) {
                                uint32_t sub = ((fk1 == TK_UNION) ? 1u : 0u) | (has_tag ? 2u : 0u) | 4u | (has_attr ? 8u : 0u);
                                out_items[n_out++] = { cur_pos, lb, rb, name_p, ((uint32_t)PRE_STRUCT << 24) | (sub << 16),
                                                       has_tag ? (cur_pos + 2u) : 0u };
                            }
                            cur_pos = name_p + 2u;
                            continue;
                        }
                    }
                }
            }
        }

        // 4b. Simple `[__extension__] typedef <type> [*] (IDENT | (*IDENT)(...));` -> PRE_TYPEDEF!
        if (fk == TK_TYPEDEF || (fk == TK_EXTENSION && fk1 == TK_TYPEDEF)) {
            uint32_t pos = cur_pos + 1u + lane;
            bool in32 = (pos < chunk_e);
            uint8_t k0 = in32 ? __ldg(kinds + pos) : TK_EOF;
            uint32_t smask = __ballot_sync(0xFFFFFFFFu, in32 && k0 == TK_SEMI);
            if (smask != 0u) {
                uint32_t slane = (uint32_t)(__ffs(smask) - 1);
                bool bad = in32 && (lane < slane) &&
                           (k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASSIGN ||
                            k0 == TK_ASM || k0 == TK_ATTRIBUTE || k0 == TK_ALIGNAS || k0 == TK_TYPEOF ||
                            k0 == TK_TYPEOF_UNQUAL || k0 == TK_THREAD || k0 == TK_ATOMIC ||
                            k0 == TK_CONSTEXPR || k0 == TK_COLON);
                bool has_paren = (__ballot_sync(0xFFFFFFFFu, in32 && lane < slane && (k0 == TK_LPAREN || k0 == TK_RPAREN)) != 0u);
                bool bad_noparen = !has_paren && in32 && (lane < slane) && (k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_COMMA);
                if (__ballot_sync(0xFFFFFFFFu, bad || bad_noparen) == 0u && slane >= 2u) {
                    uint32_t semi_p = cur_pos + 1u + slane;
                    uint8_t last_k = __ldg(kinds + semi_p - 1u);
                    if ((!has_paren && last_k == TK_IDENT) || (has_paren && last_k == TK_RPAREN)) {
                        if (lane == 0) {
                            out_items[n_out++] = { cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_TYPEDEF << 24), 0u };
                        }
                        cur_pos = semi_p + 1u;
                        continue;
                    }
                }
            }
        }

        // 4c. Top-level `enum [IDENT] { ... };` (literal AND expression enums!) -> PRE_ENUM!
        if (fk == TK_ENUM && (fk1 == TK_LBRACE || (fk1 == TK_IDENT && fk2 == TK_LBRACE))) {
            uint32_t lb = (fk1 == TK_LBRACE) ? (cur_pos + 1u) : (cur_pos + 2u);
            uint32_t rb = (ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < chunk_e) ? ts.d_match[lb] : UINT32_MAX;
            if (rb != UINT32_MAX && rb + 1u < chunk_e && __ldg(kinds + rb + 1u) == TK_SEMI) {
                bool simp = true;
                bool expr_ok = true;
                for (uint32_t p = lb + 1u; p < rb; p += 32u) {
                    uint32_t pos = p + lane;
                    bool in_r = (pos < rb);
                    bool bad_s = false, bad_e = false;
                    if (in_r) {
                        uint8_t k0 = __ldg(kinds + pos);
                        uint8_t kp = (pos > lb + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE;
                        uint8_t kn = (pos + 1u < rb) ? __ldg(kinds + pos + 1u) : TK_RBRACE;
                        if (k0 == TK_IDENT) {
                            if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_COMMA || kn == TK_RBRACE || kn == TK_ASSIGN))) bad_s = true;
                        } else if (k0 == TK_ASSIGN) {
                            if (!(kp == TK_IDENT && (kn == TK_INT || kn == TK_CHAR || kn == TK_MINUS || kn == TK_PLUS))) bad_s = true;
                        } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                            if (!(kp == TK_ASSIGN && (kn == TK_INT || kn == TK_CHAR))) bad_s = true;
                        } else if (k0 == TK_INT || k0 == TK_CHAR) {
                            if (!((kp == TK_ASSIGN || kp == TK_MINUS || kp == TK_PLUS) && (kn == TK_COMMA || kn == TK_RBRACE))) bad_s = true;
                        } else if (k0 == TK_COMMA) {
                            if (!(kp == TK_IDENT || kp == TK_INT || kp == TK_CHAR)) bad_s = true;
                        } else {
                            bad_s = true;
                            if (!(k0 == TK_LPAREN || k0 == TK_RPAREN || k0 == TK_TILDE || k0 == TK_BANG ||
                                  k0 == TK_STAR || k0 == TK_SLASH || k0 == TK_PERCENT ||
                                  k0 == TK_SHL || k0 == TK_SHR || k0 == TK_AMP || k0 == TK_CARET || k0 == TK_PIPE)) {
                                bad_e = true;
                            }
                        }
                    }
                    if (__ballot_sync(0xFFFFFFFFu, bad_s) != 0u) simp = false;
                    if (__ballot_sync(0xFFFFFFFFu, bad_e) != 0u) { expr_ok = false; break; }
                }
                if (expr_ok) {
                    if (lane == 0) {
                        uint32_t ttok = (fk1 == TK_IDENT) ? (cur_pos + 1u) : UINT32_MAX;
                        uint32_t is_e = simp ? 0u : 1u;
                        out_items[n_out++] = { lb, rb, ttok, cur_pos, ((uint32_t)PRE_ENUM << 24) | (is_e << 16), rb + 2u };
                    }
                    cur_pos = rb + 2u;
                    continue;
                }
            }
        }

        // 4d. `extern typeof(SYM) SYM;` (Linux EXPORT_SYMBOL check!) -> PRE_EXTERN_TYPEOF!
        if (fk == TK_EXTERN && fk1 == TK_TYPEOF && cur_pos + 6u < chunk_e &&
            fk2 == TK_LPAREN && __ldg(kinds + cur_pos + 3u) == TK_IDENT &&
            __ldg(kinds + cur_pos + 4u) == TK_RPAREN && __ldg(kinds + cur_pos + 5u) == TK_IDENT &&
            __ldg(kinds + cur_pos + 6u) == TK_SEMI &&
            __ldg(tvals + cur_pos + 3u) == __ldg(tvals + cur_pos + 5u) &&
            __ldg(ts.d_len + cur_pos + 3u) == __ldg(ts.d_len + cur_pos + 5u)) {
            if (lane == 0) {
                out_items[n_out++] = { cur_pos, cur_pos + 7u, cur_pos + 3u, 0u, ((uint32_t)PRE_EXTERN_TYPEOF << 24), 0u };
            }
            cur_pos += 7u;
            continue;
        }

        // 4e. Simple `extern [attrs] <type> [*] [attrs] IDENT [ '[' ... ']' ] [attrs];` -> PRE_EXTERN_VAR!
        if (fk == TK_EXTERN) {
            uint32_t semi_p = 0u;
            bool ok_ext = true;
            int cur_pd = 0;
            uint32_t elim = (cur_pos + 48u < chunk_e) ? (cur_pos + 48u) : chunk_e;
            for (uint32_t bp = cur_pos + 1u; bp < elim; bp += 32u) {
                uint32_t pos = bp + lane;
                bool in_r = (pos < elim);
                uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
                int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
                int pfx = delta;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                    if ((int)lane >= off) pfx += v;
                }
                int pd_after  = cur_pd + pfx;
                int pd_before = pd_after - delta;
                uint32_t smask = __ballot_sync(0xFFFFFFFFu, in_r && pd_before == 0 && k0 == TK_SEMI);
                uint32_t sl = (smask != 0u) ? (uint32_t)(__ffs(smask) - 1) : 32u;
                bool act = in_r && (lane < sl);
                bool bad = false;
                if (act) {
                    if (pd_before < 0 || k0 == TK_LBRACE || k0 == TK_RBRACE || k0 == TK_ASM || k0 == TK_ALIGNAS ||
                        k0 == TK_TYPEOF || k0 == TK_TYPEOF_UNQUAL || k0 == TK_THREAD || k0 == TK_ATOMIC ||
                        k0 == TK_CONSTEXPR || k0 == TK_COLON) bad = true;
                    else if (pd_before == 0) {
                        if (k0 == TK_ASSIGN || k0 == TK_COMMA) bad = true;
                        else if (k0 == TK_LPAREN) {
                            uint8_t kp = (pos > cur_pos) ? __ldg(kinds + pos - 1u) : TK_EOF;
                            if (kp != TK_ATTRIBUTE) bad = true; // only parens inside __attribute__((...)) allowed!
                        }
                    }
                }
                if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok_ext = false; break; }
                if (smask != 0u) { semi_p = bp + sl; break; }
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd_after, 31);
            }
            if (ok_ext && semi_p > cur_pos + 2u && cur_pd == 0) {
                if (lane == 0) {
                    out_items[n_out++] = { cur_pos, semi_p, 0u, 0u, ((uint32_t)PRE_EXTERN_VAR << 24), 0u };
                }
                cur_pos = semi_p + 1u;
                continue;
            }
        }

        // 5. 32-lane Function Prototype / Definition Scanner (exact match to warp_exec_scan_batch!)
        if (fk != TK_TYPEDEF && fk != TK_ASM && fk != TK_HASH &&
            !((fk == TK_STRUCT || fk == TK_UNION || fk == TK_ENUM) && (fk1 == TK_LBRACE || fk2 == TK_LBRACE))) {
            WarpFuncScanResult fs = warp_scan_func_decl(kinds, tvals, cur_pos, chunk_e, lane);
            if (fs.matched) {
                uint8_t  end_kind    = fs.end_kind;
                uint16_t qflags      = fs.qflags;
                uint32_t fn_name_tok = fs.fn_name_tok;
                uint32_t end_tok     = fs.end_tok;
                uint32_t body_e = UINT32_MAX;
                uint32_t next_p = cur_pos;
                bool fn_ok = true;
                if (end_kind == 1) {
                    next_p = end_tok + 1u;
                } else {
                    body_e = (ts.d_match && ts.d_match[end_tok] != UINT32_MAX && ts.d_match[end_tok] < chunk_e)
                             ? ts.d_match[end_tok] : end_tok;
                    if (body_e <= end_tok) fn_ok = false;
                    else next_p = body_e + 1u;
                }
                if (fn_ok) {
                    if (lane == 0) {
                        out_items[n_out++] = { cur_pos, end_tok, fn_name_tok, body_e,
                                               ((uint32_t)PRE_FUNC << 24) | ((uint32_t)end_kind << 16) | (uint32_t)qflags, 0u };
                    }
                    cur_pos = next_p;
                    continue;
                }
            }
        }

        // 6. Non-pre-scannable decl -> advance past it in O(1) via d_match and emit/coalesce PRE_SERIAL span!
        uint32_t span_end = chunk_e;
        if (lane == 0) {
            if (fk == TK_HASH) {
                // `#pragma pack(...)` or `#pragma GCC visibility push(...)|pop`: advance past exact pragma tokens!
                uint32_t p = cur_pos + 1u;
                if (p + 2u < chunk_e && __ldg(kinds + p) == TK_IDENT &&
                    __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_LPAREN) {
                    p += 3u;
                    int pd = 1;
                    while (p < chunk_e && pd > 0) {
                        uint8_t ck = __ldg(kinds + p);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        p++;
                    }
                    span_end = p;
                } else if (p + 3u < chunk_e && __ldg(kinds + p) == TK_IDENT &&
                           __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_IDENT &&
                           __ldg(kinds + p + 3u) == TK_IDENT) {
                    p += 4u;
                    if (p < chunk_e && __ldg(kinds + p) == TK_LPAREN) {
                        p++;
                        int pd = 1;
                        while (p < chunk_e && pd > 0) {
                            uint8_t ck = __ldg(kinds + p);
                            if (ck == TK_LPAREN) pd++;
                            else if (ck == TK_RPAREN) pd--;
                            p++;
                        }
                    }
                    span_end = p;
                }
            } else {
                uint32_t p = cur_pos;
                int pd = 0;
                while (p < chunk_e) {
                    uint8_t k = __ldg(kinds + p);
                    if (k == TK_LPAREN) { pd++; p++; continue; }
                    if (k == TK_RPAREN) { if (pd > 0) pd--; p++; continue; }
                    if (pd == 0 && k == TK_LBRACE) {
                        uint32_t rb = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < chunk_e)
                                      ? ts.d_match[p] : UINT32_MAX;
                        if (rb == UINT32_MAX) { span_end = chunk_e; break; }
                        uint32_t pa = rb + 1u;
                        if (pa >= chunk_e) { span_end = chunk_e; break; }
                        uint8_t ka = __ldg(kinds + pa);
                        if (ka == TK_SEMI) { span_end = pa + 1u; break; }
                        if (ka == TK_STATIC || ka == TK_EXTERN || ka == TK_TYPEDEF || ka == TK_INLINE ||
                            ka == TK_STATIC_ASSERT || ka == TK_VOID || ka == TK_INT_KW || ka == TK_CHAR_KW ||
                            ka == TK_LONG || ka == TK_UNSIGNED || ka == TK_SIGNED || ka == TK_SHORT ||
                            ka == TK_BOOL || ka == TK_DOUBLE || ka == TK_FLOAT_KW || ka == TK_STRUCT ||
                            ka == TK_UNION || ka == TK_ENUM || ka == TK_HASH || ka == TK_ASM) {
                            span_end = pa; break;
                        }
                        p = pa;
                        continue;
                    }
                    if (pd == 0 && k == TK_SEMI) {
                        if (p + 1u < chunk_e && __ldg(kinds + p + 1u) == TK_LBRACE) { p++; continue; }
                        span_end = p + 1u; break;
                    }
                    p++;
                }
            }
        }
        span_end = __shfl_sync(0xFFFFFFFFu, span_end, 0);
        if (span_end <= cur_pos) span_end = chunk_e;
        emit_serial_span(cur_pos, span_end);
        cur_pos = span_end;
    }
    if (lane == 0) out_cnt = n_out;
}

// Low-Register Zero-Spill Multi-Warp Pre-Scan Stream Executor (`CMD = 9`)!
// Processes ALL non-serial PreDeclItems (PRE_FUNC, PRE_FWD_TAG, PRE_STRUCT, PRE_TYPEDEF, PRE_EXTERN_VAR,
// PRE_ENUM, PRE_ADDRESSABLE, PRE_TOP_ASM) in ONE tight 32-lane warp loop! Coalesces PRE_FUNC batches across
// PRE_FWD_TAG & non-typedef PRE_STRUCT (disjoint tag_hash!), returning ONLY on PRE_SERIAL or TU end!
static __device__ __noinline__ void warp_exec_pre_stream(
    const TokenStreamSoA& ts,
    uint32_t tu_id,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& io_n_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs,
    uint32_t* deferred_struct_cnt,
    uint32_t max_deferred_structs,
    DeferredGlobalInit* deferred_inits,
    uint32_t* deferred_init_cnt,
    uint32_t max_deferred_inits,
    const PreDeclItem* pre_items,
    const uint32_t* pre_cnts,
    uint32_t& io_pre_chunk,
    uint32_t& io_pre_idx,
    uint32_t& io_pre_cn,
    uint32_t& io_chunk_base,
    uint32_t& io_chunk_rem,
    uint32_t& io_dstr_base,
    uint32_t& io_dstr_rem,
    uint8_t&  io_cached_addr_vsec,
    uint32_t& io_n_decls,
    uint32_t lane,
    uint64_t* prof_clk = nullptr,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    bool exp_decl = false)
{
    uint32_t pc  = __shfl_sync(0xFFFFFFFFu, io_pre_chunk, 0);
    uint32_t pi  = __shfl_sync(0xFFFFFFFFu, io_pre_idx, 0);
    uint32_t pcn = __shfl_sync(0xFFFFFFFFu, io_pre_cn, 0);
    uint32_t pf_end = 0u;
    if (lane == 0) {
        ws.fb_n = 0u;
        ws.out_ok = 0u;
    }
    __syncwarp();

    auto flush_funcs = [&]() {
        uint32_t fbn = __shfl_sync(0xFFFFFFFFu, ws.fb_n, 0);
        if (fbn > 0u) {
            uint64_t tf0 = (lane == 0 && prof_clk) ? clock64() : 0ULL;
            warp_flush_func_batch_inline(ts, tu_id, env, my_jobs, max_jobs_per_tu, io_n_jobs, ws,
                                         deferred_arr, deferred_count, max_deferred,
                                         io_chunk_base, io_chunk_rem, lane, exp_decl);
            __syncwarp();
            if (lane == 0 && prof_clk) prof_clk[0] += (clock64() - tf0);
        }
    };

    while (pc < GIANT_W) {
        pf_end = 0u;
        while (pi < pcn) {
            const PreDeclItem* base = pre_items + (size_t)pc * pre_stride + pi;
            uint32_t first_meta = __ldg(&base[0].meta);
            uint8_t pk = (uint8_t)(first_meta >> 24);
            uint64_t it_t0 = (lane == 0 && prof_clk) ? clock64() : 0ULL;

            // Fast 32-lane coalesced PRE_FUNC batch load!
            if (pk == PRE_FUNC) {
                uint32_t fbn = __shfl_sync(0xFFFFFFFFu, ws.fb_n, 0);
                uint32_t avail = pcn - pi;
                uint32_t room  = 32u - fbn;
                uint32_t take  = (avail < room) ? avail : room;
                PreDeclItem my_it{};
                uint8_t my_k = 0u;
                if (lane < take) {
                    my_it = base[lane];
                    my_k  = (uint8_t)(my_it.meta >> 24);
                }
                uint32_t stop_m = __ballot_sync(0xFFFFFFFFu, lane >= take || my_k != PRE_FUNC);
                uint32_t bn = (stop_m != 0u) ? (uint32_t)(__ffs(stop_m) - 1) : take;
                if (lane < bn) {
                    uint32_t dst = fbn + lane;
                    ws.fb_start[dst]  = my_it.start_pos;
                    ws.fb_end[dst]    = my_it.end_pos;
                    ws.fb_ntok[dst]   = my_it.aux0;
                    ws.fb_body_e[dst] = my_it.aux1;
                    ws.fb_meta[dst]   = my_it.meta & 0x00FFFFFFu;
                }
                if (lane == 0) {
                    ws.fb_n = fbn + bn;
                    io_n_decls += bn;
                    if (prof_clk) prof_clk[0] += (clock64() - it_t0);
                }
                pi += bn;
                __syncwarp();
                if (fbn + bn == 32u) flush_funcs();
                continue;
            }

            // PRE_STATIC_ASSERT: Defer to Phase 3B-Init (runs across all 82 SMs AFTER Phase 3B-Struct completes all structs!)
            // Eliminates synchronous `ensure_type_complete` cascades on `tu=0` during Phase 3A!
            if (pk == PRE_STATIC_ASSERT) {
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    bool deferred_ok = false;
                    if (deferred_inits && deferred_init_cnt && it.end_pos > it.start_pos &&
                        (it.end_pos - it.start_pos) <= 4096u) {
                        uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                        if (di < max_deferred_inits) {
                            deferred_inits[di] = { tu_id, 0u, 0u, 0u, 0u, 0u, it.start_pos, it.end_pos, 0u, {250u, 0u, 0u} };
                            deferred_ok = true;
                            io_n_decls++;
                        }
                    }
                    if (!deferred_ok) { fb_s = it.start_pos; fb_e = it.end_pos; }
                    if (prof_clk) prof_clk[6] += (clock64() - it_t0);
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // 32-lane Lookahead Hash Prefetcher for upcoming PRE_FWD_TAG / PRE_STRUCT / PRE_TYPEDEF / PRE_EXTERN_VAR!
            if (pi >= pf_end && (pk == PRE_FWD_TAG || pk == PRE_STRUCT || pk == PRE_TYPEDEF || pk == PRE_EXTERN_VAR)) {
                uint32_t avail = pcn - pi;
                if (lane < avail) {
                    const PreDeclItem pit = base[lane];
                    uint8_t ppk = (uint8_t)(pit.meta >> 24);
                    if (ppk == PRE_FWD_TAG) {
                        uint64_t h = __ldg(ts.d_val + pit.aux0);
                        volatile int32_t pf = env.tag_hash[h & (TU_SYM_HASH_CAP - 1u)]; (void)pf;
                    } else if (ppk == PRE_STRUCT) {
                        uint32_t psub = (pit.meta >> 16) & 0xFFu;
                        if (psub & 2u) {
                            uint32_t tt = (psub & 4u) ? pit.extra : pit.aux1;
                            uint64_t th = __ldg(ts.d_val + tt);
                            volatile int32_t pf = env.tag_hash[th & (TU_SYM_HASH_CAP - 1u)]; (void)pf;
                        }
                        if (psub & 4u) {
                            uint64_t nh = __ldg(ts.d_val + pit.aux1);
                            volatile int32_t pf = env.sym_hash[nh & (TU_SYM_HASH_CAP - 1u)]; (void)pf;
                        }
                    } else if (ppk == PRE_TYPEDEF && pit.end_pos > pit.start_pos + 1u) {
                        uint64_t nh = __ldg(ts.d_val + pit.end_pos - 1u);
                        volatile int32_t pf = env.sym_hash[nh & (TU_SYM_HASH_CAP - 1u)]; (void)pf;
                        uint32_t bt = pit.start_pos + 1u;
                        if (__ldg(ts.d_kind + bt) == TK_IDENT) {
                            uint64_t bh = __ldg(ts.d_val + bt);
                            volatile int32_t pf2 = env.sym_hash[bh & (TU_SYM_HASH_CAP - 1u)]; (void)pf2;
                        }
                    } else if (ppk == PRE_EXTERN_VAR && pit.end_pos > pit.start_pos + 1u) {
                        uint64_t nh = __ldg(ts.d_val + pit.end_pos - 1u);
                        volatile int32_t pf = env.sym_hash[nh & (TU_SYM_HASH_CAP - 1u)]; (void)pf;
                    }
                }
                pf_end = pi + 32u;
            }

            // 32-Lane Batched PRE_FWD_TAG (ONLY touches env.tag_hash -> 32x MLP tag lookup + parallel TypeRec/SymRec write!)
            if (pk == PRE_FWD_TAG) {
                uint32_t avail = pcn - pi;
                uint32_t take  = (avail < 32u) ? avail : 32u;
                PreDeclItem my_it{};
                uint8_t my_k = 0u;
                if (lane < take) {
                    my_it = base[lane];
                    my_k  = (uint8_t)(my_it.meta >> 24);
                }
                uint32_t stop_m = __ballot_sync(0xFFFFFFFFu, lane >= take || my_k != PRE_FWD_TAG);
                uint32_t bn = (stop_m != 0u) ? (uint32_t)(__ffs(stop_m) - 1) : take;
                bool act = (lane < bn);
                uint8_t fk = act ? (uint8_t)my_it.start_pos : 0u;
                uint32_t tt = act ? my_it.aux0 : 0u;
                uint64_t h  = act ? __ldg(ts.d_val + tt) : 0ULL;
                uint32_t o  = act ? __ldg(ts.d_off + tt) : 0u;
                uint32_t l  = act ? __ldg(ts.d_len + tt) : 0u;
                // Check intra-batch duplicate tag hash via warp shuffle!
                bool dup_in_b = false;
                for (uint32_t j = 0u; j < bn; j++) {
                    uint64_t hj = __shfl_sync(0xFFFFFFFFu, h, j);
                    if (act && j < lane && hj == h) dup_in_b = true;
                }
                uint32_t dup_m = __ballot_sync(0xFFFFFFFFu, dup_in_b);
                if (dup_m != 0u) {
                    bn = (uint32_t)(__ffs(dup_m) - 1);
                    if (bn == 0u) bn = 1u;
                    act = (lane < bn);
                }
                bool need_new = act && (tu_find_sym_ro(env, ts.d_src, env.tag_hash, h, ts.d_src + o, l) < 0);
                uint32_t new_m = __ballot_sync(0xFFFFFFFFu, need_new);
                uint32_t tot_new = __popc(new_m);
                if (tot_new > 0u) {
                    uint32_t base_ty = __shfl_sync(0xFFFFFFFFu, env.num_types, 0);
                    uint32_t base_sy = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
                    uint32_t rk = __popc(new_m & ((1u << lane) - 1u));
                    uint32_t my_tid = base_ty + rk;
                    uint32_t my_sid = base_sy + rk;
                    bool ok_w = need_new && (my_tid < env.max_types) && (my_sid < env.max_syms);
                    if (ok_w) {
                        TypeRec tr{};
                        tr.kind = (fk == TK_ENUM) ? TY_ENUM : ((fk == TK_UNION) ? TY_UNION : TY_STRUCT);
                        tr.is_complete = (fk == TK_ENUM) ? 1 : 0;
                        tr.align = (fk == TK_ENUM) ? 4 : 1;
                        tr.size  = (fk == TK_ENUM) ? 4 : 0;
                        tr.ptr_tid = UINT32_MAX;
                        env.types[my_tid] = tr;
                        SymRec sr{};
                        sr.name_hash = h; sr.name_off = o; sr.name_len = l;
                        sr.type_id = my_tid; sr.kind = SYM_TAG; sr.is_defined = (fk == TK_ENUM) ? 1 : 0;
                        sr.next_hash = -1;
                        env.syms[my_sid] = sr;
                    }
                    uint32_t ok_m = __ballot_sync(0xFFFFFFFFu, ok_w);
                    __syncwarp();
                    bool fwd_par_link = false;
                    if (exp_decl && ok_m != 0u) {
                        uint32_t my_slot = ok_w ? (uint32_t)(h & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
                        bool slot_col = false;
                        for (uint32_t j = 0u; j < 32u; j++) {
                            uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
                            if (ok_w && j < lane && sj == my_slot) slot_col = true;
                        }
                        if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
                            if (ok_w) {
                                env.syms[my_sid].next_hash = env.tag_hash[my_slot];
                                env.tag_hash[my_slot] = (int32_t)my_sid;
                            }
                            fwd_par_link = true;
                            __syncwarp();
                        }
                    }
                    if (lane == 0u) {
                        DeclHotCache* hc = env.hot_cache;
                        uint32_t rem = ok_m;
                        uint32_t kr = 0u;
                        while (rem != 0u) {
                            int b = __ffs(rem) - 1;
                            (void)b;
                            rem &= rem - 1u;
                            uint32_t sid = base_sy + kr++;
                            uint64_t bh  = env.syms[sid].name_hash;
                            if (!fwd_par_link) {
                                uint32_t slot = (uint32_t)(bh & (TU_SYM_HASH_CAP - 1u));
                                env.syms[sid].next_hash = env.tag_hash[slot];
                                env.tag_hash[slot] = (int32_t)sid;
                            }
                            if (hc) {
                                uint32_t cs = (uint32_t)(bh & (DHC_TAG_CAP - 1u));
                                if (hc->tag_h[cs] == bh) hc->tag_len[cs] = 0u;
                            }
                        }
                        if (base_ty + tot_new <= env.max_types) env.num_types = base_ty + tot_new;
                        else env.num_types = env.max_types;
                        if (base_sy + tot_new <= env.max_syms) env.num_syms = base_sy + tot_new;
                        else env.num_syms = env.max_syms;
                    }
                    __syncwarp();
                }
                if (lane == 0u) {
                    io_n_decls += bn;
                    if (prof_clk) prof_clk[2] += (clock64() - it_t0);
                }
                pi += bn;
                continue;
            }

            // PRE_STRUCT: NEVER references function names (only tag_hash / typedefs) -> keep PRE_FUNC batch open!
            // Under exp_decl: 32-Lane Batched PRE_STRUCT for consecutive named attr-free `struct/union TAG { ... };`!
            if (pk == PRE_STRUCT) {
                if (exp_decl && deferred_structs && deferred_struct_cnt && ((first_meta >> 16) & 0x0Eu) == 2u) {
                    uint32_t avail = pcn - pi;
                    uint32_t take  = (avail < 32u) ? avail : 32u;
                    PreDeclItem my_it{};
                    uint8_t my_k = 0u;
                    uint32_t my_sub = 0u;
                    if (lane < take) {
                        my_it  = base[lane];
                        my_k   = (uint8_t)(my_it.meta >> 24);
                        my_sub = (my_it.meta >> 16) & 0xFFu;
                    }
                    bool eligible = (lane < take) && (my_k == PRE_STRUCT) && ((my_sub & 0x0Eu) == 2u);
                    uint32_t stop_m = __ballot_sync(0xFFFFFFFFu, !eligible);
                    uint32_t bn = (stop_m != 0u) ? (uint32_t)(__ffs(stop_m) - 1) : take;
                    if (bn >= 2u) {
                        bool act = (lane < bn);
                        uint32_t tt = act ? my_it.aux1 : 0u;
                        uint64_t th = act ? __ldg(ts.d_val + tt) : 0ULL;
                        uint32_t to = act ? __ldg(ts.d_off + tt) : 0u;
                        uint32_t tl = act ? __ldg(ts.d_len + tt) : 0u;
                        bool dup_in_b = false;
                        for (uint32_t j = 0u; j < bn; j++) {
                            uint64_t hj = __shfl_sync(0xFFFFFFFFu, th, j);
                            if (act && j < lane && hj == th) dup_in_b = true;
                        }
                        uint32_t dup_m = __ballot_sync(0xFFFFFFFFu, dup_in_b);
                        if (dup_m != 0u) {
                            bn = (uint32_t)(__ffs(dup_m) - 1);
                            act = (lane < bn);
                        }
                        if (bn >= 2u) {
                            int32_t ex_sid = act ? tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + to, tl) : -1;
                            uint32_t ex_tid = (act && ex_sid >= 0) ? env.syms[ex_sid].type_id : UINT32_MAX;
                            bool ex_bad = act && (ex_sid >= 0) &&
                                          (ex_tid >= env.max_types || env.types[ex_tid].is_complete || env.types[ex_tid].base != 0u);
                            uint32_t bad_m = __ballot_sync(0xFFFFFFFFu, ex_bad);
                            if (bad_m != 0u) {
                                bn = (uint32_t)(__ffs(bad_m) - 1);
                                act = (lane < bn);
                            }
                            if (bn >= 2u) {
                                bool need_new = act && (ex_sid < 0);
                                uint32_t below = (1u << lane) - 1u;
                                uint32_t new_m = __ballot_sync(0xFFFFFFFFu, need_new);
                                uint32_t tot_new = __popc(new_m);
                                uint32_t base_ty = __shfl_sync(0xFFFFFFFFu, env.num_types, 0);
                                uint32_t base_sy = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
                                uint32_t d_base0 = 0u, d_rem0 = 0u, d_base1 = 0u;
                                if (lane == 0u) {
                                    if (io_dstr_rem >= bn) {
                                        d_base0 = io_dstr_base; d_rem0 = bn;
                                        io_dstr_base += bn; io_dstr_rem -= bn;
                                    } else {
                                        d_base0 = io_dstr_base; d_rem0 = io_dstr_rem;
                                        uint32_t need2 = bn - d_rem0;
                                        uint32_t b = atomicAdd(deferred_struct_cnt, 32u);
                                        if (b < max_deferred_structs) {
                                            d_base1 = b;
                                            uint32_t av = (b + 32u <= max_deferred_structs) ? 32u : (max_deferred_structs - b);
                                            if (need2 <= av) { io_dstr_base = b + need2; io_dstr_rem = av - need2; }
                                            else { io_dstr_base = b + av; io_dstr_rem = 0u; }
                                        } else {
                                            d_base1 = max_deferred_structs; io_dstr_rem = 0u;
                                        }
                                    }
                                }
                                d_base0 = __shfl_sync(0xFFFFFFFFu, d_base0, 0);
                                d_rem0  = __shfl_sync(0xFFFFFFFFu, d_rem0, 0);
                                d_base1 = __shfl_sync(0xFFFFFFFFu, d_base1, 0);
                                uint32_t ds_idx = (lane < d_rem0) ? (d_base0 + lane) : (d_base1 + (lane - d_rem0));
                                bool cap_ok = !act || (ds_idx < max_deferred_structs &&
                                                       (!need_new || ((base_ty + __popc(new_m & below) < env.max_types) &&
                                                                      (base_sy + __popc(new_m & below) < env.max_syms))));
                                if (__ballot_sync(0xFFFFFFFFu, !cap_ok) == 0u) {
                                    uint32_t my_tid = need_new ? (base_ty + __popc(new_m & below)) : ex_tid;
                                    uint32_t my_sid = need_new ? (base_sy + __popc(new_m & below)) : (uint32_t)ex_sid;
                                    uint8_t is_u = (my_sub & 1u) ? (uint8_t)1 : (uint8_t)0;
                                    if (act) {
                                        if (need_new) {
                                            TypeRec tr{};
                                            tr.kind = is_u ? TY_UNION : TY_STRUCT;
                                            tr.is_complete = 0; tr.align = 1; tr.size = 0; tr.ptr_tid = UINT32_MAX;
                                            tr.base = ds_idx + 1u;
                                            env.types[my_tid] = tr;
                                            SymRec sr{};
                                            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                                            sr.type_id = my_tid; sr.kind = SYM_TAG; sr.is_defined = 0; sr.next_hash = -1;
                                            env.syms[my_sid] = sr;
                                        } else {
                                            env.types[my_tid].base = ds_idx + 1u;
                                        }
                                        deferred_structs[ds_idx] = {
                                            tu_id, my_tid, my_it.end_pos, my_it.aux0, 0u, 0u,
                                            is_u, 0, 0, env.pack_align
                                        };
                                    }
                                    __syncwarp();
                                    bool st_par_link = false;
                                    if (tot_new > 0u) {
                                        uint32_t my_slot = need_new ? (uint32_t)(th & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
                                        bool slot_col = false;
                                        for (uint32_t j = 0u; j < 32u; j++) {
                                            uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
                                            if (need_new && j < lane && sj == my_slot) slot_col = true;
                                        }
                                        if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
                                            if (need_new) {
                                                env.syms[my_sid].next_hash = env.tag_hash[my_slot];
                                                env.tag_hash[my_slot] = (int32_t)my_sid;
                                            }
                                            st_par_link = true;
                                            __syncwarp();
                                        }
                                    }
                                    if (lane == 0u) {
                                        DeclHotCache* hc = env.hot_cache;
                                        uint32_t rem = new_m;
                                        uint32_t kr = 0u;
                                        while (rem != 0u) {
                                            rem &= rem - 1u;
                                            uint32_t sid = base_sy + kr++;
                                            uint64_t bh  = env.syms[sid].name_hash;
                                            if (!st_par_link) {
                                                uint32_t slot = (uint32_t)(bh & (TU_SYM_HASH_CAP - 1u));
                                                env.syms[sid].next_hash = env.tag_hash[slot];
                                                env.tag_hash[slot] = (int32_t)sid;
                                            }
                                            if (hc) {
                                                uint32_t cs = (uint32_t)(bh & (DHC_TAG_CAP - 1u));
                                                if (hc->tag_h[cs] == bh) hc->tag_len[cs] = 0u;
                                            }
                                        }
                                        env.num_types = base_ty + tot_new;
                                        env.num_syms  = base_sy + tot_new;
                                        io_n_decls += bn;
                                        if (prof_clk) prof_clk[1] += (clock64() - it_t0);
                                    }
                                    __syncwarp();
                                    pi += bn;
                                    continue;
                                }
                            }
                        }
                    }
                }
                uint32_t sub = (first_meta >> 16) & 0xFFu;
                bool is_td = (sub & 4u) != 0u;
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    bool is_u     = (sub & 1u) != 0u;
                    bool has_tag  = (sub & 2u) != 0u;
                    bool has_attr = (sub & 8u) != 0u;
                    uint16_t sf = 0u, sa = 0u;
                    if (has_attr) {
                        uint32_t attr_lim = is_td ? it.aux1 : it.extra;
                        TokCursor ac{&ts, it.aux0 + 1u, attr_lim, nullptr};
                        skip_all_attrs(ac, env, sf, sa);
                    }
                    uint32_t tid = 0u;
                    if (has_tag) {
                        uint32_t tt = is_td ? it.extra : it.aux1;
                        uint64_t th = __ldg(ts.d_val + tt);
                        uint32_t to = __ldg(ts.d_off + tt);
                        uint32_t tl = __ldg(ts.d_len + tt);
                        if (!tu_lookup_tag_tid(env, ts.d_src, th, ts.d_src + to, tl, tid)) {
                            TypeRec tr{};
                            tr.kind = is_u ? TY_UNION : TY_STRUCT;
                            tr.is_complete = 0; tr.align = 1; tr.size = 0;
                            tid = tu_alloc_type(env, tr);
                            SymRec sr{};
                            sr.name_hash = th; sr.name_off = to; sr.name_len = tl;
                            sr.type_id = tid; sr.kind = SYM_TAG; sr.is_defined = 0;
                            tu_add_sym(env, env.tag_hash, sr);
                        }
                    } else {
                        TypeRec tr{};
                        tr.kind = is_u ? TY_UNION : TY_STRUCT;
                        tr.is_complete = 0; tr.align = 1; tr.size = 0;
                        tid = tu_alloc_type(env, tr);
                    }
                    bool did_def = false;
                    if (deferred_structs && deferred_struct_cnt && !env.types[tid].is_complete && env.types[tid].base == 0u) {
                        if (io_dstr_rem == 0u) {
                            uint32_t b = atomicAdd(deferred_struct_cnt, 32u);
                            if (b < max_deferred_structs) {
                                io_dstr_base = b;
                                io_dstr_rem  = (b + 32u <= max_deferred_structs) ? 32u : (max_deferred_structs - b);
                            }
                        }
                        if (io_dstr_rem > 0u) {
                            uint32_t ds_idx = io_dstr_base++;
                            io_dstr_rem--;
                            deferred_structs[ds_idx] = {
                                tu_id, tid, it.end_pos, it.aux0, sf, sa,
                                is_u ? (uint8_t)1 : (uint8_t)0, 0, 0, env.pack_align
                            };
                            env.types[tid].base = ds_idx + 1u;
                            did_def = true;
                        }
                    }
                    if (did_def) {
                        if (is_td) {
                            uint32_t np = it.aux1;
                            uint64_t nh = __ldg(ts.d_val + np);
                            uint32_t no = __ldg(ts.d_off + np);
                            uint32_t nl = __ldg(ts.d_len + np);
                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (ex < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                tu_add_sym(env, env.sym_hash, sr);
                            } else if (env.diags && (env.syms[ex].kind != SYM_TYPEDEF || !ty_c99_types_compatible(env, env.syms[ex].type_id, tid))) {
                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                   "conflicting types for '", ts.d_src + no, nl, "'");
                            } else {
                                env.syms[ex].type_id = tid;
                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, tid);
                            }
                        }
                        io_n_decls++;
                    } else {
                        fb_s = it.start_pos;
                        fb_e = is_td ? (it.aux1 + 2u) : it.extra;
                    }
                    if (prof_clk) prof_clk[1] += (clock64() - it_t0);
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // PRE_ENUM, PRE_TYPEDEF, PRE_EXTERN_VAR NEVER look up function names -> keep PRE_FUNC batch open for full 32-lane MLP!
            if (pk == PRE_ENUM) {
                uint32_t lb   = __ldg(&base[0].start_pos);
                uint32_t rb   = __ldg(&base[0].end_pos);
                uint32_t ttok = __ldg(&base[0].aux0);
                bool is_expr  = ((first_meta >> 16) & 0xFFu) != 0u;
                exec_fast_enum_warp_dev(ts, env, lb, rb, ttok, is_expr, lane, exp_decl);
                if (lane == 0) {
                    io_n_decls++;
                    if (prof_clk) prof_clk[3] += (clock64() - it_t0);
                }
                pi++;
                continue;
            }

            // Under exp_decl: 32-Lane Batched PRE_EXTERN_VAR for consecutive simple `extern <type> [*] IDENT;`!
            if (exp_decl && pk == PRE_EXTERN_VAR) {
                uint32_t avail = pcn - pi;
                uint32_t take  = (avail < 32u) ? avail : 32u;
                PreDeclItem my_it{};
                uint8_t my_k = 0u;
                if (lane < take) {
                    my_it = base[lane];
                    my_k  = (uint8_t)(my_it.meta >> 24);
                }
                uint32_t stop_m = __ballot_sync(0xFFFFFFFFu, lane >= take || my_k != PRE_EXTERN_VAR);
                uint32_t bn = (stop_m != 0u) ? (uint32_t)(__ffs(stop_m) - 1) : take;
                if (bn >= 2u) {
                    bool act = (lane < bn);
                    bool lane_ok = false;
                    uint32_t btid = UINT32_MAX;
                    uint32_t ntok = 0u;
                    uint8_t  var_cm = 0u;
                    uint64_t nh = 0ULL;
                    uint32_t no = 0u, nl = 0u;
                    int32_t  ex_sid = -1;
                    if (act) {
                        uint32_t p = my_it.start_pos + 1u;
                        uint32_t semi_p = my_it.end_pos;
                        bool hv=false,hb=false,hc=false,hs=false,hi=false,hf=false,hd=false,hsg=false,hu=false;
                        int lc = 0;
                        uint32_t ctid = UINT32_MAX;
                        uint8_t btd_cm = 0u;
                        bool bad_t = false;
                        while (p < semi_p) {
                            uint8_t k0 = __ldg(ts.d_kind + p);
                            if (k0 == TK_CONST || k0 == TK_VOLATILE || k0 == TK_RESTRICT || k0 == TK_EXTENSION) { p++; continue; }
                            if (k0 == TK_VOID) { hv = true; p++; continue; }
                            if (k0 == TK_BOOL) { hb = true; p++; continue; }
                            if (k0 == TK_CHAR_KW) { hc = true; p++; continue; }
                            if (k0 == TK_SHORT) { hs = true; p++; continue; }
                            if (k0 == TK_INT_KW) { hi = true; p++; continue; }
                            if (k0 == TK_LONG) { lc++; p++; continue; }
                            if (k0 == TK_FLOAT_KW) { hf = true; p++; continue; }
                            if (k0 == TK_DOUBLE) { hd = true; p++; continue; }
                            if (k0 == TK_SIGNED) { hsg = true; p++; continue; }
                            if (k0 == TK_UNSIGNED) { hu = true; p++; continue; }
                            if ((k0 == TK_STRUCT || k0 == TK_UNION || k0 == TK_ENUM) && p + 1u < semi_p &&
                                __ldg(ts.d_kind + p + 1u) == TK_IDENT && ctid == UINT32_MAX) {
                                uint64_t th = __ldg(ts.d_val + p + 1u);
                                uint32_t to = __ldg(ts.d_off + p + 1u);
                                uint32_t tl = __ldg(ts.d_len + p + 1u);
                                int32_t tsid = tu_find_sym_ro(env, ts.d_src, env.tag_hash, th, ts.d_src + to, tl);
                                if (tsid < 0) { bad_t = true; break; }
                                ctid = env.syms[tsid].type_id;
                                p += 2u;
                                continue;
                            }
                            if (k0 == TK_IDENT) {
                                uint64_t ih = __ldg(ts.d_val + p);
                                if (ih == decl_attr_hash::H_WEAK) { bad_t = true; break; }
                                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                                    uint32_t io = __ldg(ts.d_off + p), il = __ldg(ts.d_len + p);
                                    int32_t tdsid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, ih, ts.d_src + io, il);
                                    if (tdsid >= 0 && env.syms[tdsid].kind == SYM_TYPEDEF) {
                                        ctid = env.syms[tdsid].type_id;
                                        btd_cm = env.syms[tdsid].const_mask;
                                        p++;
                                        continue;
                                    }
                                }
                                break;
                            }
                            if (k0 == TK_STAR) break;
                            bad_t = true; break;
                        }
                        if (!bad_t && (ctid != UINT32_MAX || hv || hb || hc || hs || hi || hf || hd || hsg || hu || lc > 0)) {
                            btid = (ctid != UINT32_MAX) ? ctid :
                                   hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                                   hd ? (lc > 0 ? TID_F80 : TID_F64) :
                                   hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                                   hs ? (hu ? TID_U16 : TID_I16) :
                                   (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                                   hu ? TID_U32 : TID_I32;
                            bool ptr_ok = true;
                            while (p < semi_p && __ldg(ts.d_kind + p) == TK_STAR) {
                                if (btid >= env.max_types || env.types[btid].ptr_tid == UINT32_MAX) { ptr_ok = false; break; }
                                btid = env.types[btid].ptr_tid;
                                p++;
                                while (p < semi_p && (__ldg(ts.d_kind + p) == TK_CONST || __ldg(ts.d_kind + p) == TK_VOLATILE || __ldg(ts.d_kind + p) == TK_RESTRICT)) p++;
                            }
                            if (ptr_ok && p + 1u == semi_p && __ldg(ts.d_kind + p) == TK_IDENT &&
                                btid < env.max_types && env.types[btid].kind != TY_FUNC &&
                                !(env.types[btid].kind == TY_VOID && tu_is_pedantic_err(env))) {
                                ntok = p;
                                nh = __ldg(ts.d_val + ntok);
                                no = __ldg(ts.d_off + ntok);
                                nl = __ldg(ts.d_len + ntok);
                                var_cm = compute_decl_const_mask(ts.d_kind, my_it.start_pos, ntok, btd_cm);
                                ex_sid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                                // Only batch brand-new extern vars (zero conflict/diag complexity!)
                                if (ex_sid < 0) lane_ok = true;
                            }
                        }
                    }
                    uint32_t bad_m = __ballot_sync(0xFFFFFFFFu, act && !lane_ok);
                    if (bad_m != 0u) {
                        bn = (uint32_t)(__ffs(bad_m) - 1);
                        act = (lane < bn);
                    }
                    if (bn >= 2u) {
                        bool dup_in_b = false;
                        for (uint32_t j = 0u; j < bn; j++) {
                            uint64_t hj = __shfl_sync(0xFFFFFFFFu, nh, j);
                            if (act && j < lane && hj == nh) dup_in_b = true;
                        }
                        uint32_t dup_m = __ballot_sync(0xFFFFFFFFu, dup_in_b);
                        if (dup_m != 0u) {
                            bn = (uint32_t)(__ffs(dup_m) - 1);
                            act = (lane < bn);
                        }
                        uint32_t base_sy = __shfl_sync(0xFFFFFFFFu, env.num_syms, 0);
                        if (bn >= 2u && base_sy + bn <= env.max_syms) {
                            uint32_t my_sid = base_sy + lane;
                            if (act) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = btid; sr.kind = SYM_VAR; sr.linkage = LINK_EXTERN;
                                sr.const_mask = var_cm; sr.next_hash = -1;
                                env.syms[my_sid] = sr;
                            }
                            __syncwarp();
                            bool ev_par_link = false;
                            {
                                uint32_t my_slot = act ? (uint32_t)(nh & (TU_SYM_HASH_CAP - 1u)) : UINT32_MAX;
                                bool slot_col = false;
                                for (uint32_t j = 0u; j < bn; j++) {
                                    uint32_t sj = __shfl_sync(0xFFFFFFFFu, my_slot, j);
                                    if (act && j < lane && sj == my_slot) slot_col = true;
                                }
                                if (__ballot_sync(0xFFFFFFFFu, slot_col) == 0u) {
                                    if (act) {
                                        env.syms[my_sid].next_hash = env.sym_hash[my_slot];
                                        env.sym_hash[my_slot] = (int32_t)my_sid;
                                    }
                                    ev_par_link = true;
                                    __syncwarp();
                                }
                            }
                            if (lane == 0u) {
                                DeclHotCache* hc = env.hot_cache;
                                for (uint32_t k = 0u; k < bn; k++) {
                                    uint32_t sid = base_sy + k;
                                    uint64_t bh  = env.syms[sid].name_hash;
                                    if (!ev_par_link) {
                                        uint32_t slot = (uint32_t)(bh & (TU_SYM_HASH_CAP - 1u));
                                        env.syms[sid].next_hash = env.sym_hash[slot];
                                        env.sym_hash[slot] = (int32_t)sid;
                                    }
                                    if (hc) {
                                        uint32_t cs = (uint32_t)(bh & (DHC_SYM_CAP - 1u));
                                        if (hc->sym_h[cs] == bh) hc->sym_meta[cs] = 0u;
                                    }
                                }
                                env.num_syms = base_sy + bn;
                                io_n_decls += bn;
                                if (prof_clk) prof_clk[5] += (clock64() - it_t0);
                            }
                            __syncwarp();
                            pi += bn;
                            continue;
                        }
                    }
                }
            }

            if (pk == PRE_TYPEDEF || pk == PRE_EXTERN_VAR) {
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    const PreDeclItem it = base[0];
                    if (pk == PRE_TYPEDEF) {
                        if (try_exec_fast_typedef_dev(ts, env, it.start_pos, it.end_pos)) io_n_decls++;
                        else { fb_s = it.start_pos; fb_e = it.end_pos + 1u; }
                        if (prof_clk) prof_clk[4] += (clock64() - it_t0);
                    } else {
                        if (try_exec_fast_extern_var_dev(ts, env, it.start_pos, it.end_pos)) io_n_decls++;
                        else { fb_s = it.start_pos; fb_e = it.end_pos + 1u; }
                        if (prof_clk) prof_clk[5] += (clock64() - it_t0);
                    }
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    flush_funcs();
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // Remaining kinds (`PRE_ADDRESSABLE`, `PRE_TOP_ASM`, `PRE_EXTERN_TYPEOF`, `PRE_SERIAL`) MAY look up functions -> flush pending PRE_FUNC batch first!
            flush_funcs();

            if (pk == PRE_ADDRESSABLE || pk == PRE_TOP_ASM || pk == PRE_EXTERN_TYPEOF) {
                uint32_t fb_s = 0u, fb_e = 0u;
                if (lane == 0) {
                    uint64_t to0 = prof_clk ? clock64() : 0ULL;
                    const PreDeclItem it = base[0];
                    if (pk == PRE_ADDRESSABLE) {
                        if (try_exec_addressable_dev(ts, env, it.start_pos, it.end_pos, it.aux0, io_cached_addr_vsec)) io_n_decls++;
                        else { fb_s = it.aux1; fb_e = it.extra; }
                    } else if (pk == PRE_EXTERN_TYPEOF) {
                        uint32_t idt = it.aux0;
                        int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                  __ldg(ts.d_val + idt), ts.d_src + __ldg(ts.d_off + idt), __ldg(ts.d_len + idt));
                        if (sid >= 0) io_n_decls++;
                        else { fb_s = it.start_pos; fb_e = it.end_pos; }
                    } else { // PRE_TOP_ASM
                        exec_top_asm_fast_dev(ts, env, it.aux0, it.aux1);
                        io_n_decls++;
                    }
                    if (prof_clk) prof_clk[6] += (clock64() - to0);
                }
                pi++;
                fb_e = __shfl_sync(0xFFFFFFFFu, fb_e, 0);
                if (fb_e != 0u) {
                    if (lane == 0) {
                        ws.out_ok = 1u; ws.out_count = fb_s; ws.out_extra0 = fb_e;
                        io_pre_chunk = pc; io_pre_idx = pi; io_pre_cn = pcn;
                    }
                    return;
                }
                continue;
            }

            // PRE_SERIAL -> return exact serial span [start_pos, end_pos) to serial loop!
            if (lane == 0) {
                const PreDeclItem it = base[0];
                ws.out_ok     = 1u;
                ws.out_count  = it.start_pos;
                ws.out_extra0 = it.end_pos;
                io_pre_chunk  = pc;
                io_pre_idx    = pi + 1u;
                io_pre_cn     = pcn;
            }
            return;
        }
        pc++;
        pi = 0u;
        pcn = (pc < GIANT_W) ? __ldg(pre_cnts + pc) : 0u;
    }

    flush_funcs();
    if (lane == 0) {
        ws.out_ok    = 0u;
        io_pre_chunk = pc;
        io_pre_idx   = 0u;
        io_pre_cn    = 0u;
    }
}

// 32-thread Warp-Cooperative Phase 3A Decl Pass (called from k_arch_d_decl_pass<<<workers, 32>>>)
// Supports both normal 1-warp TUs AND Multi-Warp Pre-Scanned Giant TUs (32-at-a-time coalesced PRE_FUNC replay!)
__device__ inline void run_tu_decl_pass_dev_warp(
    const TokenStreamSoA& ts,
    TuDesc& td,
    TuEnv& env,
    FuncJob* my_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t& out_num_jobs,
    DeclScratch* dscr,
    uint32_t init_num_jobs,
    WarpDeclSmem& ws,
    DeferredFuncDecl* deferred_arr,
    uint32_t* deferred_count,
    uint32_t max_deferred,
    DeferredStructDef* deferred_structs = nullptr,
    uint32_t* deferred_struct_cnt = nullptr,
    uint32_t max_deferred_structs = 0,
    DeferredGlobalInit* deferred_inits = nullptr,
    uint32_t* deferred_init_cnt = nullptr,
    uint32_t max_deferred_inits = 0,
    uint32_t* out_3a_stats = nullptr,
    const PreDeclItem* pre_items = nullptr,
    const uint32_t* pre_cnts = nullptr,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    bool exp_decl = false)
{
    uint32_t lane = threadIdx.x;
    TokCursor cur{};
    uint32_t n_jobs = init_num_jobs;
    uint64_t clk_scan = 0ULL;
    uint32_t n_breaks = 0u;
    uint32_t n_decls_tot = 0u;
    uint64_t pre_prof[7] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    uint64_t ser_t0 = 0ULL;
    uint32_t ser_toks_cur = 0u;
    uint32_t ser_pos_cur = 0u;
    uint32_t max_ser_kclk = 0u;
    uint32_t max_ser_toks = 0u;
    uint32_t max_ser_pos = 0u;

    // Contiguous 32-slot per-TU deferred chunk allocators (cuts L2 atomic contention 32x across all 82 SMs!)
    uint32_t def_chunk_base = 0;
    uint32_t def_chunk_rem  = 0;
    uint32_t dstr_chunk_base = 0;
    uint32_t dstr_chunk_rem  = 0;

    // Multi-Warp Giant-TU Replay cursor (active when pre_items != nullptr!)
    bool     use_pre   = (pre_items != nullptr && pre_cnts != nullptr);
    uint32_t pre_chunk = 0u;
    uint32_t pre_idx   = 0u;
    uint32_t pre_cn    = use_pre ? pre_cnts[0] : 0u;
    uint8_t  cached_addr_vsec = 0u;

    if (lane == 0) {
        if (env.num_types < TID_FIRST_CUSTOM) tu_init_builtin_types(env);
        if (dscr) {
            dscr->init(deferred_arr, deferred_structs, deferred_struct_cnt, max_deferred_structs, td.tu_id);
        }
        cur = TokCursor{&ts, td.tok_start, use_pre ? td.tok_start : (td.tok_start + td.tok_count), dscr};
        ws.cmd             = 0u;
        ws.fb_n            = 0u;
        ws.state           = 0u;
        ws.st_in_decl_list = 0u;
        ws.st_skip_defer   = use_pre ? 1u : 0u;
    }

    while (true) {
        if (lane == 0) {
            uint32_t prev_cmd = ws.cmd;
            ws.cmd = 0;

            // State 3: Resume after 32-lane multi-decl warp scanner + inline batch flusher (`CMD = 5`)!
            if (ws.state == 3u) {
                ws.state = 0u;
                cur.pos = ws.out_count;
                ws.st_skip_defer = 1u; // next decl at cur.pos is guaranteed non-batchable -> go straight to serial!
            }
            // State 6: Resume after low-register Multi-Warp Pre-Scan Stream Executor (`CMD = 9`)!
            else if (ws.state == 6u) {
                ws.state = 0u;
                if (ws.out_ok == 0u) {
                    ws.cmd = 0u;
                    goto tu_done_w;
                }
                cur.pos = ws.out_count;
                cur.end = ws.out_extra0;
                ws.st_skip_defer = 1u;
                n_breaks++;
                if (out_3a_stats) {
                    ser_t0 = clock64();
                    ser_toks_cur = (cur.end > cur.pos) ? (cur.end - cur.pos) : 0u;
                    ser_pos_cur  = cur.pos;
                }
            }
            // State 5: Resume after 32-lane flat incomplete-array counter (`CMD = 8`) -> enqueue DeferredGlobalInit!
            else if (ws.state == 5u) {
                uint32_t cnt = 1u;
                if (ws.out_ok != 0u) {
                    cnt = ws.out_count ? ws.out_count : 1u;
                } else {
                    cur.pos = ws.st_lbrace;
                    cnt = count_init_array_len(cur, env, env.types[ws.st_decl_tid].base);
                }
                uint32_t etid = env.types[ws.st_decl_tid].base;
                ws.st_decl_tid = tu_make_array(env, etid, cnt, true);
                env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                ws.st_doff = tu_alloc_data(env, ws.st_sz, ws.st_al);
                uint32_t di = (deferred_inits && deferred_init_cnt) ? atomicAdd(deferred_init_cnt, 1u) : max_deferred_inits;
                if (di < max_deferred_inits) {
                    deferred_inits[di] = { td.tu_id, (uint32_t)ws.st_sid, ws.st_decl_tid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_lbrace, ws.st_rbrace, ws.st_vsec, {0,0,0} };
                    cur.pos = ws.st_rbrace + 1u;
                } else {
                    cur.pos = ws.st_lbrace;
                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                    ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                    ws.state = 2u;
                    goto dispatch_warp;
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }
            // State 4: Stepping through fields of a giant TY_STRUCT (e.g. twinvqdec.c `tab` with huge int16_t[] members!)
            else if (ws.state == 4u) {
                if (prev_cmd != 0) {
                    if (ws.out_ok != 0u) {
                        cur.pos = ws.gs_cur_rb + 1u;
                    } else {
                        ws.gs_pure_lit = 0u;
                        cur.pos = ws.gs_cur_lb;
                        emit_global_init(cur, env, ws.gs_cur_foff, ws.gs_cur_ftid, 1, ws.st_vsec);
                    }
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) cur.pos = ws.gs_end_rb;
                }
                while (cur.pos < ws.gs_end_rb && cur.kind() != TK_RBRACE && (ws.gs_fidx < ws.gs_nfields || cur.kind() == TK_DOT)) {
                    if (cur.kind() == TK_DOT) {
                        if (cur.kind(1) == TK_IDENT && cur.kind(2) == TK_ASSIGN) {
                            uint64_t fh = cur.tok_val(1);
                            uint32_t fl = cur.tok_len(1);
                            uint32_t found = ws.gs_nfields;
                            for (uint32_t k = 0; k < ws.gs_nfields; k++) {
                                const FieldRec& cf = env.fields[ws.gs_fstart + k];
                                if (cf.name_hash == fh && cf.name_len == fl) { found = k; break; }
                            }
                            if (found < ws.gs_nfields) {
                                ws.gs_fidx = found;
                                cur.pos += 3u;
                            } else {
                                ws.gs_pure_lit = 0u;
                                cur.pos = ws.st_lbrace;
                                emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                break;
                            }
                        } else {
                            ws.gs_pure_lit = 0u;
                            cur.pos = ws.st_lbrace;
                            emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                            break;
                        }
                    }
                    if (ws.gs_fidx >= ws.gs_nfields) break;
                    const FieldRec& f = env.fields[ws.gs_fstart + ws.gs_fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t flb = cur.pos;
                    uint32_t frb = (cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[flb] != UINT32_MAX && ts.d_match[flb] < ws.gs_end_rb)
                                   ? ts.d_match[flb] : UINT32_MAX;
                    if (ft.kind == TY_ARRAY && frb != UINT32_MAX && frb > flb + 64u) {
                        const TypeRec& et = env.types[ft.base];
                        if ((ty_is_int(et) || ty_is_float(et)) &&
                            (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                            ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                            ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                            ws.cmd = 1; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                            ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                            ws.p4 = et.size; ws.p5 = et.kind;
                            ws.out_ok = 0; ws.out_count = 0;
                            goto dispatch_warp;
                        } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                            const TypeRec& st2 = env.types[et.base];
                            if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                ws.cmd = 2; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                ws.p4 = et.size; ws.p5 = st2.kind;
                                ws.out_ok = 0; ws.out_count = 0;
                                goto dispatch_warp;
                            }
                        }
                    }
                    ws.gs_pure_lit = 0u;
                    emit_global_init(cur, env, ws.st_doff + f.offset, f.type_id, 1, ws.st_vsec);
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) break;
                }
                cur.pos = ws.gs_end_rb + 1u;
                if (!ws.gs_pure_lit && cur.pos > ws.st_lbrace + 64u) {
                    ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                    ws.state = 2u;
                    goto dispatch_warp;
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }
            // Resume from warp-parallel array initializer (state == 1) or warp ref_scan (state == 2)
            else if (ws.state == 1u) {
                bool handled = false;
                if (ws.out_ok != 0u) {
                    if (ws.st_is_incomp) {
                        uint32_t cnt = ws.out_count ? ws.out_count : 1u;
                        uint32_t etid = env.types[ws.st_decl_tid].base;
                        ws.st_decl_tid = tu_make_array(env, etid, cnt, true);
                        env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                        tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                        ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                        if (prev_cmd == 6) {
                            // CMD=6 already called tu_alloc_data before running parallel emit_global_init!
                            ws.st_doff = ws.p2;
                        } else {
                            uint32_t old_dsz = env.data_size;
                            uint32_t padded = (ws.st_sz + ws.st_al - 1u) & ~(ws.st_al - 1u);
                            if (padded == 0) padded = ws.st_al;
                            if (ws.st_doff + padded <= env.data_cap) {
                                // Lazy-zero alignment gap [old_dsz, ws.st_doff) & trailing pad [ws.st_doff + ws.st_sz, ws.st_doff + padded)
                                tu_zero_bytes(env.data, old_dsz, ws.st_doff, env.data_cap);
                                tu_zero_bytes(env.data, ws.st_doff + ws.st_sz, ws.st_doff + padded, env.data_cap);
                                env.data_size = ws.st_doff + padded;
                            }
                        }
                    }
                    cur.pos = ws.st_rbrace + 1u;
                    // For general braced arrays (`CMD=6`), run 32-lane ref_scan so all symbol refs get `is_referenced = 1`!
                    if (prev_cmd == 6 && cur.pos > ws.st_lbrace + 64u) {
                        ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                        ws.state = 2u;
                        goto dispatch_warp;
                    }
                    handled = true;
                } else if (!ws.st_tried_expr && prev_cmd == 1 && ws.p4 > 0 && ws.p4 <= 8 &&
                           ty_is_int(env.types[env.types[ws.st_decl_tid].base])) {
                    ws.st_tried_expr = 1u;
                    ws.cmd = 3;
                    ws.out_ok = 0;
                    ws.out_count = 0;
                    goto dispatch_warp;
                } else if (!ws.st_tried_expr && prev_cmd == 2) {
                    // Failed flat 2D/3D/struct fast-path (e.g. plane8_lut `1U << plane`) -> try general 32-lane braced array!
                    uint8_t fk1 = __ldg(ts.d_kind + ws.st_lbrace + 1u);
                    uint32_t etid = env.types[ws.st_decl_tid].base;
                    if ((fk1 == TK_LBRACE || fk1 == TK_LBRACK) && env.types[etid].size > 0) {
                        ws.st_tried_expr = 1u;
                        ws.cmd = 6;
                        ws.p0 = ws.st_lbrace; ws.p1 = ws.st_rbrace; ws.p2 = ws.st_doff;
                        ws.p3 = ws.st_is_incomp ? UINT32_MAX : env.types[ws.st_decl_tid].array_len;
                        ws.p4 = env.types[etid].size;
                        ws.p5 = etid;
                        ws.out_ok = 0; ws.out_count = 0;
                        goto dispatch_warp;
                    }
                }

                if (!handled) {
                    cur.pos = ws.st_lbrace;
                    if (ws.st_is_incomp) {
                        uint32_t cnt = count_init_array_len(cur, env, env.types[ws.st_decl_tid].base);
                        ws.st_decl_tid = tu_make_array(env, env.types[ws.st_decl_tid].base, cnt, true);
                        env.syms[ws.st_sid].type_id = ws.st_decl_tid;
                        tu_hot_update_sym(env, env.syms[ws.st_sid].name_hash, env.syms[ws.st_sid].name_len, ws.st_sid, SYM_VAR, ws.st_decl_tid);
                        ws.st_sz = env.types[ws.st_decl_tid].size ? env.types[ws.st_decl_tid].size : 8u;
                        ws.st_doff = tu_alloc_data(env, ws.st_sz, ws.st_al);
                    }
                    uint32_t gi_start = cur.pos;
                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                    if (cur.pos > gi_start + 64u) {
                        ws.cmd = 4;
                        ws.p0 = gi_start;
                        ws.p1 = cur.pos;
                        ws.state = 2u;
                        goto dispatch_warp;
                    } else {
                        uint64_t last_ref_h = 0;
                        const uint8_t* tkinds = ts.d_kind;
                        for (uint32_t gp = gi_start; gp < cur.pos; gp++) {
                            if (__ldg(tkinds + gp) == TK_IDENT &&
                                (gp == gi_start || (__ldg(tkinds + gp - 1) != TK_DOT && __ldg(tkinds + gp - 1) != TK_ARROW))) {
                                uint64_t rh = __ldg(ts.d_val + gp);
                                if (rh == last_ref_h) continue;
                                last_ref_h = rh;
                                int32_t rsid = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                           rh, ts.d_src + __ldg(ts.d_off + gp), __ldg(ts.d_len + gp));
                                if (rsid >= 0) env.syms[rsid].is_referenced = 1;
                            }
                        }
                    }
                }
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            } else if (ws.state == 2u) {
                env.syms[ws.st_sid].linkage = (ws.st_dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                env.syms[ws.st_sid].section = ws.st_vsec;
                env.syms[ws.st_sid].val = (int64_t)ws.st_doff;
                env.syms[ws.st_sid].is_defined = 1;
                tu_upsert_cdata_item(env, (uint32_t)ws.st_sid, ws.st_doff, ws.st_sz, ws.st_al, ws.st_vsec);
                ws.state = 0u;
                ws.st_in_decl_list = cur.match(TK_COMMA) ? 1u : 0u;
                if (!ws.st_in_decl_list) {
                    cur.match(TK_SEMI);
                    if (cur.pos == ws.st_start_pos) cur.pos++;
                }
            }

            // Main top-level declaration loop (runs until TU done or warp-parallel op queued!)
            while (true) {
                if (use_pre && !ws.st_in_decl_list && cur.pos >= cur.end) {
                    if (out_3a_stats && ser_t0 != 0ULL) {
                        uint32_t sk = (uint32_t)((clock64() - ser_t0) >> 10);
                        if (sk > max_ser_kclk) { max_ser_kclk = sk; max_ser_toks = ser_toks_cur; max_ser_pos = ser_pos_cur; }
                        ser_t0 = 0ULL;
                    }
                    if (pre_chunk >= GIANT_W) break;
                    ws.cmd   = 9u;
                    ws.state = 6u;
                    goto dispatch_warp;
                }
                if (cur.pos >= cur.end || cur.kind() == TK_EOF) {
                    cur.pos = cur.end;
                    ws.st_in_decl_list = 0u;
                    if (use_pre) continue;
                    break;
                }
                if (!ws.st_in_decl_list) {
                    if (!use_pre && !ws.st_skip_defer) {
                        if (cur.match(TK_SEMI)) continue;
                        uint8_t fk = cur.kind();
                        if (fk == TK_STATIC_ASSERT) {
                            parse_and_check_static_assert(cur, env, nullptr);
                            continue;
                        }
                        // Dispatch 32-lane multi-decl batch scanner for any non-ASM/non-pragma/non-static_assert decl!
                        bool is_obvious_serial = (fk == TK_ASM || fk == TK_HASH || fk == TK_STATIC_ASSERT);
                        if (deferred_arr && deferred_count && !is_obvious_serial) {
                            ws.cmd   = 5;
                            ws.p0    = cur.pos;
                            ws.p1    = cur.end;
                            ws.state = 3u;
                            goto dispatch_warp;
                        }
                    }
                    ws.st_skip_defer = 0u;
                    if (cur.pos >= cur.end || cur.kind() == TK_EOF) break;
                    if (cur.match(TK_SEMI)) continue;
                    uint8_t fk = cur.kind();
                    if (fk == TK_STATIC_ASSERT) {
                        parse_and_check_static_assert(cur, env, nullptr);
                        continue;
                    }
                    if (fk == TK_ASM) {
                        cur.pos++;
                        while (cur.kind() == TK_VOLATILE || cur.kind() == TK_CONST || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO) cur.pos++;
                        if (cur.kind() == TK_LPAREN) {
                            uint32_t save_p = cur.pos;
                            cur.pos++;
                            if (cur.kind() == TK_STR && env.asm_text) {
                                uint32_t a_s = cur.pos;
                                while (cur.kind() == TK_STR) cur.pos++;
                                exec_top_asm_fast_dev(ts, env, a_s, cur.pos);
                            }
                            cur.pos = save_p;
                            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                        }
                        cur.match(TK_SEMI);
                        continue;
                    }

                    // Handle preserved `#pragma pack(...)` directives (e.g. Linux ACPICA `include/acpi/acrestyp.h`)
                    if (try_parse_pragma_pack(cur, env)) continue;

                    // Reject stray non-declaration tokens at top level (e.g. `= 42;`, stray `}`, operators, literals)
                    {
                        uint8_t st_k = cur.kind();
                        bool obvious_ok = (st_k == TK_IDENT || st_k == TK_INVALID || st_k == TK_STATIC ||
                                           st_k == TK_EXTERN || st_k == TK_TYPEDEF || st_k == TK_INLINE ||
                                           st_k == TK_CONST || st_k == TK_VOLATILE || st_k == TK_STRUCT ||
                                           st_k == TK_UNION || st_k == TK_ENUM || st_k == TK_VOID ||
                                           st_k == TK_INT_KW || st_k == TK_LONG || st_k == TK_UNSIGNED ||
                                           st_k == TK_SIGNED || st_k == TK_CHAR_KW || st_k == TK_SHORT ||
                                           st_k == TK_BOOL || st_k == TK_ATTRIBUTE || st_k == TK_EXTENSION ||
                                           st_k == TK_FLOAT_KW || st_k == TK_DOUBLE || st_k == TK_TYPEOF ||
                                           st_k == TK_TYPEOF_UNQUAL || st_k == TK_ATOMIC || st_k == TK_CONSTEXPR ||
                                           st_k == TK_THREAD || st_k == TK_ALIGNAS || st_k == TK_NORETURN);
                        if (!obvious_ok && !is_type_start(cur, env) && !is_c23_attr(cur)) {
                            if (env.diags) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.tok_off(), cur.tok_len(),
                                             "expected identifier or '(' before token");
                            }
                            cur.pos++;
                            int pd = 0;
                            while (cur.pos < cur.end) {
                                uint8_t sk = cur.kind();
                                if (sk == TK_EOF) break;
                                if (sk == TK_LPAREN) { pd++; cur.pos++; continue; }
                                if (sk == TK_RPAREN) { if (pd > 0) pd--; cur.pos++; continue; }
                                if (sk == TK_LBRACE) { cur.skip_balanced(TK_LBRACE, TK_RBRACE); break; }
                                if (sk == TK_SEMI && pd == 0) { cur.pos++; break; }
                                if (sk == TK_RBRACE && pd == 0) { cur.pos++; break; }
                                cur.pos++;
                            }
                            continue;
                        }
                        if (st_k == TK_INVALID) { cur.pos++; continue; }
                    }

                    ws.st_start_pos = cur.pos;

                    uint16_t tfl = 0, tal = 0;
                    DeclAttrInfo tattr{};
                    ws.st_base_tid = parse_type_specifiers(cur, env, tfl, tal, 0, nullptr, &tattr);
                    ws.st_flags = tfl; ws.st_align_ov = tal; ws.st_base_attr = tattr;
                    ws.st_base_cm = (uint8_t)(scan_spec_base_td_cm(ts, env, ws.st_start_pos, cur.pos) | ((tfl & SF_CONST) ? 1u : 0u));

                    if (cur.match(TK_SEMI)) {
                        continue;
                    }
                }

                bool first_decl = !ws.st_in_decl_list;
                ws.st_in_decl_list = 0u;
                while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
                    uint32_t decl_s = cur.pos;
                    uint32_t name_tok = UINT32_MAX;
                    DeclAttrInfo dattr = ws.st_base_attr;
                    uint16_t dflags = ws.st_flags;
                    uint16_t dalign = ws.st_align_ov;
                    uint32_t decl_tid = parse_declarator(cur, env, ws.st_base_tid, name_tok, false, 0, nullptr, &dflags, &dalign, &dattr);
                    uint32_t decl_end_p = cur.pos;
                    skip_all_attrs(cur, env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
                    if (dattr.mode_bytes) decl_tid = apply_mode_bytes_attr(env, decl_tid, dattr.mode_bytes);
                    uint32_t attr_end_p = cur.pos;
                    uint32_t asm_off = dattr.asm_off, asm_len = dattr.asm_len;

                    // K&R old-style function parameter declarations before '{'
                    if (first_decl && env.types[decl_tid].kind == TY_FUNC && cur.kind() != TK_LBRACE &&
                        cur.kind() != TK_SEMI && cur.kind() != TK_COMMA && cur.kind() != TK_ASSIGN &&
                        is_type_start(cur, env)) {
                        while (cur.pos < cur.end && cur.kind() != TK_LBRACE && cur.kind() != TK_EOF) {
                            uint32_t kb = cur.pos;
                            uint16_t kf = 0, ka = 0;
                            uint32_t kbase = parse_type_specifiers(cur, env, kf, ka, 0);
                            uint8_t kspec_cm = (uint8_t)(scan_spec_base_td_cm(ts, env, kb, cur.pos) | ((kf & SF_CONST) ? 1u : 0u));
                            while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_LBRACE) {
                                uint32_t kd_s = cur.pos;
                                uint32_t knt = UINT32_MAX;
                                uint32_t ktid = parse_declarator(cur, env, kbase, knt, false, 0);
                                uint8_t kcm = compute_decl_const_mask(ts.d_kind, kd_s, (knt != UINT32_MAX) ? knt : cur.pos, kspec_cm);
                                if (env.types[ktid].kind == TY_ARRAY) { ktid = tu_make_ptr(env, env.types[ktid].base); kcm = (uint8_t)((kcm << 1) & 0x3Fu); }
                                if (knt != UINT32_MAX) {
                                    const TypeRec& ft = env.types[decl_tid];
                                    for (uint32_t p = 0; p < ft.members_count; p++) {
                                        FuncParamRec& pr = env.params[ft.members_start + p];
                                        if (pr.name_hash == ts.d_val[knt] && pr.name_len == ts.d_len[knt]) {
                                            pr.type_id = ktid;
                                            pr.const_mask = kcm;
                                        }
                                    }
                                }
                                if (!cur.match(TK_COMMA)) break;
                            }
                            cur.match(TK_SEMI);
                            if (cur.pos == kb) cur.pos++;
                        }
                    }

                    if (name_tok != UINT32_MAX) {
                        uint64_t nh = ts.d_val[name_tok];
                        uint32_t no = ts.d_off[name_tok];
                        uint32_t nl = ts.d_len[name_tok];
                        uint8_t decl_cm = compute_decl_const_mask(ts.d_kind, decl_s, name_tok, ws.st_base_cm);

                        if (dflags & SF_TYPEDEF) {
                            if (env.diags) {
                                if (dflags & SF_ALIGNAS) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "alignment specified for typedef '", ts.d_src + no, nl, "'");
                                }
                                if (dflags & SF_THREAD) {
                                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                 "'_Thread_local' storage class is not permitted on function or parameter");
                                }
                                if (dflags & SF_CONSTEXPR) {
                                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                 "'constexpr' not permitted on typedef");
                                }
                            }
                            if (dattr.is_transparent_union && decl_tid < env.max_types && env.types[decl_tid].kind == TY_UNION) {
                                env.types[decl_tid].is_variadic = 1;
                            }
                            if (dalign > 0 && decl_tid < env.max_types) {
                                if (!env.types[decl_tid].is_complete &&
                                    (env.types[decl_tid].kind == TY_STRUCT || env.types[decl_tid].kind == TY_UNION)) {
                                    ensure_type_complete(env, &ts, decl_tid, cur.dscr, 0);
                                }
                                if (dalign > env.types[decl_tid].align) {
                                    TypeRec tr = env.types[decl_tid];
                                    tr.align = dalign;
                                    tr.size = (tr.size + dalign - 1) & ~(dalign - 1);
                                    tr.ptr_tid = UINT32_MAX;
                                    if ((tr.kind == TY_STRUCT || tr.kind == TY_UNION || tr.kind == TY_ENUM) && tr.array_len == 0u) {
                                        tr.array_len = decl_tid;
                                    }
                                    decl_tid = tu_alloc_type(env, tr);
                                }
                            }
                            uint8_t td_sflags = (decl_tid < env.max_types && env.types[decl_tid].is_atomic) ? SYMF_ATOMIC : 0u;
                            int32_t ex = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (ex < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_TYPEDEF; sr.is_defined = 1;
                                sr.const_mask = decl_cm;
                                sr.sym_flags = td_sflags;
                                tu_add_sym(env, env.sym_hash, sr);
                            } else if (env.diags && (env.syms[ex].kind != SYM_TYPEDEF || !ty_c99_types_compatible(env, env.syms[ex].type_id, decl_tid))) {
                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                   "conflicting types for '", ts.d_src + no, nl, "'");
                            } else {
                                env.syms[ex].type_id = decl_tid;
                                env.syms[ex].const_mask = decl_cm;
                                env.syms[ex].sym_flags |= td_sflags;
                                tu_hot_update_sym(env, nh, nl, ex, SYM_TYPEDEF, decl_tid);
                            }
                        } else if (first_decl && env.types[decl_tid].kind == TY_FUNC && cur.kind() == TK_LBRACE) {
                            if (env.diags) {
                                if (dflags & SF_ALIGNAS) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "alignment specified for function '", ts.d_src + no, nl, "'");
                                }
                                if (dflags & SF_THREAD) {
                                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                 "'_Thread_local' storage class is not permitted on function or parameter");
                                }
                                if (dflags & SF_CONSTEXPR) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "'constexpr' not permitted on function '", ts.d_src + no, nl, "'");
                                }
                                check_func_def_params_diag_dev(env, decl_tid, no, nl);
                            }
                            if (dalign > 0 && decl_tid < env.max_types && dalign > env.types[decl_tid].align) {
                                env.types[decl_tid].align = dalign;
                            }
                            uint8_t new_pf = classify_func_proto_flags(ts, env, ws.st_start_pos, decl_end_p, name_tok);
                            uint8_t inl_sf2 = 0u;
                            uint8_t inl_sf = (uint8_t)(((dflags & SF_INLINE) ? SYMF_INLINE : 0u) |
                                                       scan_func_inline_attrs_dev(ts, ws.st_start_pos, decl_s, attr_end_p, name_tok, &inl_sf2));
                            bool is_gnu_ext_inl = ((dflags & SF_EXTERN) != 0) && ((dflags & SF_INLINE) != 0);
                            uint8_t link = ((dflags & SF_STATIC) || is_gnu_ext_inl) ? LINK_STATIC : LINK_GLOBAL;
                            uint8_t fsec = (dattr.sec_len > 0)
                                ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, true, false, false, dalign ? dalign : 16)
                                : SEC_TEXT;
                            uint8_t evis = dattr.has_vis ? dattr.vis : (env.vis_sp > 0u ? env.vis_stk[env.vis_sp - 1u] : 0u);
                            uint8_t ehas = (dattr.has_vis || env.vis_sp > 0u) ? 1u : 0u;
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            bool is_redef_err = false;
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_FUNC; sr.linkage = link;
                                sr.section = fsec; sr.is_defined = 1;
                                sr.is_weak = (dflags & SF_WEAK) ? 1 : 0;
                                sr.sym_flags = (uint8_t)(new_pf | inl_sf);
                                sr.pad_sym[0] = inl_sf2;
                                sym_vis_apply(sr.pad_sym[0], evis, ehas);
                                if (is_gnu_ext_inl) sr.sym_flags |= SYMF_GNU_EXT_INLINE;
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                sid = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.syms[sid].kind != SYM_FUNC) {
                                    if (env.diags) {
                                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                           "conflicting types for '", ts.d_src + no, nl, "'");
                                    }
                                    is_redef_err = true;
                                } else if (env.syms[sid].is_defined && env.diags &&
                                           !(env.syms[sid].sym_flags & SYMF_GNU_EXT_INLINE) &&
                                           !env.syms[sid].is_weak && !(dflags & SF_WEAK)) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "redefinition of '", ts.d_src + no, nl, "'");
                                    is_redef_err = true;
                                } else {
                                    if (env.diags) {
                                        check_func_redecl_compat_dev(ts, env, (uint32_t)sid, decl_tid, new_pf, true, no, nl, deferred_arr);
                                    } else if (env.syms[sid].type_id == UINT32_MAX && deferred_arr) {
                                        deferred_arr[(uint32_t)env.syms[sid].val].skip = 1;
                                        env.syms[sid].val = 0;
                                    }
                                    if (env.syms[sid].type_id < env.max_types && decl_tid < env.max_types &&
                                        env.types[env.syms[sid].type_id].align > env.types[decl_tid].align) {
                                        env.types[decl_tid].align = env.types[env.syms[sid].type_id].align;
                                    }
                                    env.syms[sid].type_id = decl_tid;
                                    env.syms[sid].linkage = link;
                                    env.syms[sid].section = fsec;
                                    env.syms[sid].is_defined = 1;
                                    apply_func_proto_flags(env.syms[sid].sym_flags, new_pf);
                                    env.syms[sid].sym_flags |= inl_sf;
                                    env.syms[sid].pad_sym[0] |= inl_sf2;
                                    sym_vis_apply(env.syms[sid].pad_sym[0], evis, ehas);
                                    if (is_gnu_ext_inl) env.syms[sid].sym_flags |= SYMF_GNU_EXT_INLINE;
                                    else env.syms[sid].sym_flags &= (uint8_t)~SYMF_GNU_EXT_INLINE;
                                    if (dflags & SF_WEAK) env.syms[sid].is_weak = 1;
                                    if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                                    tu_hot_update_sym(env, nh, nl, sid, SYM_FUNC, decl_tid);
                                }
                            }
                            uint32_t body_s = cur.pos;
                            uint32_t body_e = (ts.d_match[body_s] != UINT32_MAX && ts.d_match[body_s] < cur.end)
                                              ? ts.d_match[body_s] : body_s;
                            if (body_e == body_s) {
                                cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                                body_e = (cur.pos > body_s) ? (cur.pos - 1) : body_s;
                            } else cur.pos = body_e + 1;
                            if (sid >= 0 && !is_redef_err) {
                                uint32_t tlen = body_e - body_s + 1;
                                bool has_noinl = (env.syms[sid].sym_flags & SYMF_NOINLINE) != 0u;
                                bool is_si = !has_noinl && (((dflags & SF_STATIC) || is_gnu_ext_inl) && ((dflags & SF_INLINE) || (env.syms[sid].sym_flags & SYMF_INLINE)) && !(dflags & SF_USED));
                                bool is_static_cand = !has_noinl && (((dflags & SF_STATIC) || is_gnu_ext_inl) && !(dflags & SF_USED));
                                uint32_t job_cap_lim = (is_si && max_jobs_per_tu > 4096u) ? (max_jobs_per_tu - 4096u) : max_jobs_per_tu;
                                bool is_empty_stub = (!(dflags & SF_WEAK) && !sym_is_pic_preemptible(env.syms[sid], env.compile_flags) && tlen == 2 &&
                                                      __ldg(ts.d_kind + body_s) == TK_LBRACE && __ldg(ts.d_kind + body_e) == TK_RBRACE);
                                if (is_empty_stub) env.syms[sid].is_inline_asm = 3;
                                if (n_jobs < job_cap_lim) {
                                    uint32_t jslot = n_jobs++;
                                    FuncJob& fj = my_jobs[jslot];
                                    fj.tu_id = td.tu_id; fj.sym_id = (uint32_t)sid; fj.type_id = decl_tid;
                                    fj.body_start = body_s; fj.body_end = body_e; fj.tok_len = tlen;
                                    fj.code_off = 0; fj.code_len = 0; fj.reloc_off = 0; fj.reloc_count = 0;
                                    fj.text_sec_off = 0; fj.error_code = 0;
                                    fj.func_flags = (is_si ? 1u : 0u) | ((dflags & SF_USED) ? 32u : 0u) | (is_static_cand ? 128u : 0u);
                                    handle_func_ctor_dtor_dev(ts, env, (uint32_t)sid, ws.st_start_pos, body_s, dflags, true, &fj);
                                } else {
                                    handle_func_ctor_dtor_dev(ts, env, (uint32_t)sid, ws.st_start_pos, body_s, dflags, true, nullptr);
                                }
                            }
                            goto next_top_decl_w;
                        } else if (env.types[decl_tid].kind == TY_FUNC) {
                            if (env.diags) {
                                if (dflags & SF_ALIGNAS) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "alignment specified for function '", ts.d_src + no, nl, "'");
                                }
                                if (dflags & SF_THREAD) {
                                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                 "'_Thread_local' storage class is not permitted on function or parameter");
                                }
                                if (dflags & SF_CONSTEXPR) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "'constexpr' not permitted on function '", ts.d_src + no, nl, "'");
                                }
                            }
                            if (dalign > 0 && decl_tid < env.max_types && dalign > env.types[decl_tid].align) {
                                env.types[decl_tid].align = dalign;
                            }
                            uint8_t new_pf = classify_func_proto_flags(ts, env, ws.st_start_pos, decl_end_p, name_tok);
                            uint8_t inl_sf2 = 0u;
                            uint8_t inl_sf = (uint8_t)(((dflags & SF_INLINE) ? SYMF_INLINE : 0u) |
                                                       scan_func_inline_attrs_dev(ts, ws.st_start_pos, decl_s, attr_end_p, name_tok, &inl_sf2));
                            uint8_t evis = dattr.has_vis ? dattr.vis : (env.vis_sp > 0u ? env.vis_stk[env.vis_sp - 1u] : 0u);
                            uint8_t ehas = (dattr.has_vis || env.vis_sp > 0u) ? 1u : 0u;
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_FUNC;
                                sr.linkage = (dflags & SF_STATIC) ? LINK_STATIC : ((dattr.alias_len > 0) ? LINK_GLOBAL : LINK_EXTERN);
                                sr.section = SEC_UNDEF; sr.is_defined = (dattr.alias_len > 0) ? 1 : 0;
                                sr.is_weak = (dflags & SF_WEAK) ? 1 : 0;
                                sr.sym_flags = (uint8_t)(new_pf | inl_sf);
                                sr.pad_sym[0] = inl_sf2;
                                sym_vis_apply(sr.pad_sym[0], evis, ehas);
                                sr.is_alias = (dattr.alias_len > 0) ? 1 : 0;
                                sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                int32_t nsid = tu_add_sym(env, env.sym_hash, sr);
                                if (nsid >= 0) {
                                    handle_func_ctor_dtor_dev(ts, env, (uint32_t)nsid, ws.st_start_pos, attr_end_p, dflags, false);
                                }
                            } else {
                                env.syms[sid].sym_flags |= inl_sf;
                                env.syms[sid].pad_sym[0] |= inl_sf2;
                                sym_vis_apply(env.syms[sid].pad_sym[0], evis, ehas);
                                handle_func_ctor_dtor_dev(ts, env, (uint32_t)sid, ws.st_start_pos, attr_end_p, dflags, false);
                                if (env.diags) {
                                    if (check_func_redecl_compat_dev(ts, env, (uint32_t)sid, decl_tid, new_pf, false, no, nl, deferred_arr)) {
                                        if ((new_pf & SYMF_HAS_PROTO) && !(env.syms[sid].sym_flags & SYMF_HAS_PROTO)) {
                                            env.syms[sid].type_id = decl_tid;
                                            tu_hot_update_sym(env, nh, nl, sid, SYM_FUNC, decl_tid);
                                        }
                                        apply_func_proto_flags(env.syms[sid].sym_flags, new_pf);
                                    }
                                } else {
                                    apply_func_proto_flags(env.syms[sid].sym_flags, new_pf);
                                }
                                if (dalign > 0 && env.syms[sid].type_id < env.max_types && dalign > env.types[env.syms[sid].type_id].align) {
                                    env.types[env.syms[sid].type_id].align = dalign;
                                }
                                if (dflags & SF_WEAK) env.syms[sid].is_weak = 1;
                                if (dattr.alias_len > 0) {
                                    env.syms[sid].is_alias = 1;
                                    env.syms[sid].alias_off = dattr.alias_off;
                                    env.syms[sid].alias_len = dattr.alias_len;
                                    env.syms[sid].is_defined = 1;
                                    if (!(dflags & SF_STATIC)) env.syms[sid].linkage = LINK_GLOBAL;
                                }
                                if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                            }
                        } else {
                            bool is_tls       = ((dflags & SF_THREAD) != 0);
                            bool is_constexpr = ((dflags & SF_CONSTEXPR) != 0);
                            bool is_atomic_ty = (decl_tid < env.max_types && env.types[decl_tid].is_atomic != 0);
                            if (is_constexpr) {
                                dflags |= SF_CONST;
                                decl_cm |= 1u;
                                if (env.diags) {
                                    if (dflags & SF_VOLATILE) {
                                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                     "invalid qualifiers for 'constexpr' variable (volatile cannot be constexpr)");
                                    }
                                    if ((dflags & SF_ATOMIC) || is_atomic_ty) {
                                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                     "invalid qualifiers for 'constexpr' variable (_Atomic cannot be constexpr)");
                                    }
                                    if (dflags & SF_EXTERN) {
                                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                           "'constexpr' variable '", ts.d_src + no, nl, "' cannot be extern");
                                    }
                                }
                            }
                            if ((dflags & SF_ALIGNAS) && (dflags & SF_REGISTER) && env.diags) {
                                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                   "alignment specified for register variable '", ts.d_src + no, nl, "'");
                            }
                            bool has_init = cur.match(TK_ASSIGN);
                            // C23 file-scope `auto` / `__auto_type` type inference (e.g. `auto x = 42; const auto ci = 100;`)
                            if (cf_is_c23(env.compile_flags) && ws.st_base_tid == TID_I32 && decl_tid == TID_I32) {
                                bool saw_auto_kw = false, saw_explicit_ty = false;
                                for (uint32_t sp = ws.st_start_pos; sp < decl_s; sp++) {
                                    uint8_t sk = __ldg(ts.d_kind + sp);
                                    if (sk == TK_AUTO || sk == TK_AUTO_TYPE) saw_auto_kw = true;
                                    else if (sk == TK_INT_KW || sk == TK_SIGNED || sk == TK_UNSIGNED || sk == TK_LONG ||
                                             sk == TK_SHORT || sk == TK_CHAR_KW || sk == TK_BOOL || sk == TK_FLOAT_KW ||
                                             sk == TK_DOUBLE || sk == TK_VOID || sk == TK_STRUCT || sk == TK_UNION ||
                                             sk == TK_ENUM || sk == TK_TYPEOF || sk == TK_TYPEOF_UNQUAL || sk == TK_IDENT) {
                                        saw_explicit_ty = true;
                                    }
                                }
                                if (saw_auto_kw && !saw_explicit_ty) {
                                    if (!has_init) {
                                        if (env.diags) {
                                            tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                               "type inference with 'auto' for '", ts.d_src + no, nl, "' requires an initializer");
                                        }
                                    } else {
                                        uint32_t ie = cur.pos;
                                        int ipd = 0, ibd = 0, ibr = 0;
                                        while (ie < cur.end) {
                                            uint8_t ik = __ldg(ts.d_kind + ie);
                                            if (ipd == 0 && ibd == 0 && ibr == 0 && (ik == TK_COMMA || ik == TK_SEMI || ik == TK_EOF)) break;
                                            if (ik == TK_LPAREN) ipd++; else if (ik == TK_RPAREN && ipd > 0) ipd--;
                                            else if (ik == TK_LBRACE) ibd++; else if (ik == TK_RBRACE && ibd > 0) ibd--;
                                            else if (ik == TK_LBRACK) ibr++; else if (ik == TK_RBRACK && ibr > 0) ibr--;
                                            ie++;
                                        }
                                        if (ie > cur.pos) {
                                            TokCursor ic{&ts, cur.pos, ie, cur.dscr};
                                            uint32_t inf_tid = resolve_expr_type_id(ic, env, nullptr, 0);
                                            if (inf_tid != UINT32_MAX) {
                                                if (ty_is_int(env.types[inf_tid]) && expr_has_float_tok(ic, &env)) {
                                                    inf_tid = TID_F64;
                                                }
                                                inf_tid = ty_decay(env, tu_strip_atomic(env, inf_tid));
                                                decl_tid = inf_tid;
                                            }
                                        }
                                    }
                                }
                            }
                            if (dattr.is_transparent_union && decl_tid < env.max_types && env.types[decl_tid].kind == TY_UNION) {
                                env.types[decl_tid].is_variadic = 1;
                            }
                            if (dalign > 0 && decl_tid < env.max_types) {
                                if (!env.types[decl_tid].is_complete &&
                                    (env.types[decl_tid].kind == TY_STRUCT || env.types[decl_tid].kind == TY_UNION)) {
                                    ensure_type_complete(env, &ts, decl_tid, cur.dscr, 0);
                                }
                                uint32_t nat_al = env.types[decl_tid].align ? env.types[decl_tid].align : 1u;
                                if ((dflags & SF_ALIGNAS) && dalign < nat_al && env.diags) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "'_Alignas' specifiers cannot reduce alignment of '", ts.d_src + no, nl, "'");
                                }
                                if (dalign > env.types[decl_tid].align) {
                                    TypeRec tr = env.types[decl_tid];
                                    tr.align = dalign;
                                    tr.ptr_tid = UINT32_MAX;
                                    if ((tr.kind == TY_STRUCT || tr.kind == TY_UNION || tr.kind == TY_ENUM) && tr.array_len == 0u) {
                                        tr.array_len = decl_tid;
                                    }
                                    decl_tid = tu_alloc_type(env, tr);
                                }
                            }
                            if (is_constexpr && !has_init && env.diags) {
                                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                             "constexpr variable requires an initialized value");
                            }
                            bool is_alias = (dattr.alias_len > 0);
                            bool is_reg   = ((dflags & SF_REGISTER) != 0);
                            bool is_extern = (((dflags & SF_EXTERN) != 0) && !has_init && !is_alias) || is_reg;
                            uint8_t link = is_reg ? LINK_LOCAL : ((dflags & SF_STATIC) ? LINK_STATIC : (is_extern ? LINK_EXTERN : LINK_GLOBAL));
                            uint8_t var_sflags = (is_tls ? SYMF_TLS : 0u) |
                                                 (is_constexpr ? SYMF_CONSTEXPR : 0u) |
                                                 (is_atomic_ty ? SYMF_ATOMIC : 0u);

                            if (env.diags && decl_tid < env.max_types && env.types[decl_tid].kind == TY_VOID) {
                                if (!is_extern || tu_is_pedantic_err(env)) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "variable or field '", ts.d_src + no, nl, "' declared void");
                                }
                            }

                            bool is_incomp_arr = (has_init && env.types[decl_tid].kind == TY_ARRAY && !env.types[decl_tid].is_complete);
                            uint32_t lb = cur.pos;
                            uint32_t rb = (has_init && cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[lb] != UINT32_MAX && ts.d_match[lb] < cur.end)
                                          ? ts.d_match[lb] : UINT32_MAX;
                            bool want_warp_arr = (!is_constexpr && has_init && env.types[decl_tid].kind == TY_ARRAY && rb != UINT32_MAX && rb > lb + 64u);

                            if (is_incomp_arr && !want_warp_arr) {
                                uint32_t cnt = count_init_array_len(cur, env, env.types[decl_tid].base);
                                decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                                is_incomp_arr = false;
                            }

                            uint8_t evis = dattr.has_vis ? dattr.vis : (env.vis_sp > 0u ? env.vis_stk[env.vis_sp - 1u] : 0u);
                            uint8_t ehas = (dattr.has_vis || env.vis_sp > 0u) ? 1u : 0u;
                            int32_t sid = tu_find_sym(env, ts.d_src, env.sym_hash, nh, ts.d_src + no, nl);
                            bool sym_is_new = (sid < 0);
                            if (sid < 0) {
                                SymRec sr{};
                                sr.name_hash = nh; sr.name_off = no; sr.name_len = nl;
                                sr.type_id = decl_tid; sr.kind = SYM_VAR;
                                sr.linkage = link;
                                sr.is_weak = (dflags & SF_WEAK) ? 1 : 0;
                                sr.const_mask = decl_cm;
                                sr.sym_flags = var_sflags;
                                sym_vis_apply(sr.pad_sym[0], evis, ehas);
                                sr.is_alias = is_alias ? 1 : 0;
                                sr.alias_off = dattr.alias_off; sr.alias_len = dattr.alias_len;
                                sr.asm_name_off = asm_off; sr.asm_name_len = asm_len;
                                if (is_reg) sr.section = SEC_REGVAR;
                                if (is_alias) sr.is_defined = 1;
                                sid = tu_add_sym(env, env.sym_hash, sr);
                            } else {
                                if (env.diags && (env.syms[sid].kind != SYM_VAR || !ty_c99_types_compatible(env, env.syms[sid].type_id, decl_tid))) {
                                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                                                       "conflicting types for '", ts.d_src + no, nl, "'");
                                } else {
                                    if (env.types[decl_tid].is_complete) {
                                        env.syms[sid].type_id = decl_tid;
                                        tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                    }
                                    env.syms[sid].const_mask |= decl_cm;
                                    env.syms[sid].sym_flags |= var_sflags;
                                }
                                sym_vis_apply(env.syms[sid].pad_sym[0], evis, ehas);
                                if (dflags & SF_WEAK) env.syms[sid].is_weak = 1;
                                if (is_reg) { env.syms[sid].section = SEC_REGVAR; env.syms[sid].linkage = LINK_LOCAL; env.syms[sid].is_defined = 0; }
                                if (is_alias) {
                                    env.syms[sid].is_alias = 1;
                                    env.syms[sid].alias_off = dattr.alias_off;
                                    env.syms[sid].alias_len = dattr.alias_len;
                                    env.syms[sid].is_defined = 1;
                                    env.syms[sid].linkage = link;
                                }
                                if (asm_len > 0) { env.syms[sid].asm_name_off = asm_off; env.syms[sid].asm_name_len = asm_len; }
                            }

                            if (has_init && sid >= 0) {
                                // Under exp_decl: defer allocation + init of incomplete deferred structs (and fixed arrays thereof)
                                // until AFTER Phase 3B-Struct completes all layouts in parallel -> ZERO synchronous ensure_type_complete cascades!
                                if (exp_decl && !is_constexpr && !is_tls && !env.syms[sid].is_defined &&
                                    rb != UINT32_MAX && deferred_inits && deferred_init_cnt && decl_tid < env.max_types) {
                                    const TypeRec& raw_vt = env.types[decl_tid];
                                    bool is_def_st = ((raw_vt.kind == TY_STRUCT || raw_vt.kind == TY_UNION) &&
                                                      !raw_vt.is_complete && raw_vt.base > 0u);
                                    bool is_def_arr = (raw_vt.kind == TY_ARRAY && raw_vt.is_complete &&
                                                       raw_vt.base < env.max_types &&
                                                       (env.types[raw_vt.base].kind == TY_STRUCT || env.types[raw_vt.base].kind == TY_UNION) &&
                                                       !env.types[raw_vt.base].is_complete && env.types[raw_vt.base].base > 0u);
                                    if (is_def_st || is_def_arr) {
                                        uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                        if (di < max_deferred_inits) {
                                            uint32_t init_al = (dalign > 8u) ? dalign : 8u;
                                            uint8_t vsec = (dattr.sec_len > 0)
                                                ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, init_al)
                                                : SEC_DATA;
                                            uint32_t cdata_idx = UINT32_MAX;
                                            if (vsec >= SEC_FIRST_CUSTOM && env.cdata_items && env.num_cdata_items < env.max_cdata_items) {
                                                cdata_idx = env.num_cdata_items++;
                                                env.cdata_items[cdata_idx] = {(uint32_t)sid, 0u, 8u, init_al, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
                                            }
                                            deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, cdata_idx, 0u, dalign, lb, rb, vsec, {252u, 0u, 0u} };
                                            env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                            env.syms[sid].section = vsec;
                                            env.syms[sid].val = 0;
                                            env.syms[sid].is_defined = 1;
                                            cur.pos = rb + 1u;
                                            first_decl = false;
                                            if (!cur.match(TK_COMMA)) break;
                                            continue;
                                        }
                                    }
                                }
                                ensure_type_complete(env, &ts, decl_tid, (DeclScratchHdr*)dscr, 0);
                                const TypeRec& vt = env.types[decl_tid];
                                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1);
                                if (is_constexpr) {
                                    // C23 constexpr object: always synchronously initialized into env.rodata so ConstEval can read it!
                                    if (is_incomp_arr) {
                                        uint32_t cnt = count_init_array_len(cur, env, env.types[decl_tid].base);
                                        decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                                        env.syms[sid].type_id = decl_tid;
                                        tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                    }
                                    const TypeRec& vt2 = env.types[decl_tid];
                                    uint32_t sz = vt2.size ? vt2.size : 8u;
                                    uint32_t ro_off = tu_alloc_rodata(env, sz, al);
                                    for (uint32_t z = 0u; z < sz && ro_off + z < env.rodata_cap; z++) env.rodata[ro_off + z] = 0u;
                                    emit_global_init(cur, env, ro_off, decl_tid, 0, SEC_RODATA, nullptr, true);
                                    env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                    env.syms[sid].section = SEC_RODATA;
                                    env.syms[sid].val = (int64_t)ro_off;
                                    env.syms[sid].is_defined = 1;
                                    env.syms[sid].sym_flags |= SYMF_CONSTEXPR;
                                    first_decl = false;
                                    if (!cur.match(TK_COMMA)) break;
                                    continue;
                                }
                                uint8_t vsec = is_tls
                                    ? tu_get_or_add_tls_sec(env, ts.d_src, false, al)
                                    : ((dattr.sec_len > 0)
                                        ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                                        : ((env.syms[sid].is_defined && sec_is_custom(env.syms[sid].section)) ? env.syms[sid].section : SEC_DATA));

                                // Phase 3B-Init Deferral: offload braced struct/array inits (>64 tokens, or >8 tokens in custom sections!) across ALL 82 SMs!
                                if (deferred_inits && deferred_init_cnt && rb != UINT32_MAX &&
                                    (rb > lb + 64u || (sec_is_custom(vsec) && vt.kind == TY_STRUCT && vt.is_complete && rb > lb + 8u))) {
                                    if (vt.kind == TY_STRUCT && vt.is_complete) {
                                        bool has_flex = (vt.members_count > 0 &&
                                                         env.types[env.fields[vt.members_start + vt.members_count - 1].type_id].kind == TY_ARRAY &&
                                                         !env.types[env.fields[vt.members_start + vt.members_count - 1].type_id].is_complete);
                                        if (!has_flex) {
                                            uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                            if (di < max_deferred_inits) {
                                                uint32_t sz = vt.size ? vt.size : 8u;
                                                uint32_t doff = tu_alloc_data(env, sz, al);
                                                deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, doff, sz, al, lb, rb, vsec, {0,0,0} };
                                                env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                                env.syms[sid].section = vsec;
                                                env.syms[sid].val = (int64_t)doff;
                                                env.syms[sid].is_defined = 1;
                                                tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                                                cur.pos = rb + 1u;
                                                first_decl = false;
                                                if (!cur.match(TK_COMMA)) break;
                                                continue;
                                            }
                                        }
                                    } else if (vt.kind == TY_ARRAY) {
                                        if (is_incomp_arr) {
                                            uint8_t fk1 = __ldg(ts.d_kind + lb + 1u);
                                            if (fk1 != TK_LBRACK && (fk1 == TK_LBRACE || ty_is_scalar(env.types[vt.base]))) {
                                                // 32-lane warp flat OR positional braced-array element count (`CMD = 8`, crushes hqxvlc.c!) -> State 5 enqueues DeferredGlobalInit!
                                                ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_al = al;
                                                ws.st_dflags = dflags; ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                                ws.cmd = 8; ws.p0 = lb; ws.p1 = rb;
                                                ws.out_ok = 0; ws.out_count = 0;
                                                ws.state = 5u;
                                                goto dispatch_warp;
                                            }
                                            // Fast O(nelems) d_match count for inner-braced arrays (`{ { ... }, [i]={ ... }, ... }`)!
                                            uint32_t cnt = 0u;
                                            {
                                                bool fok = true;
                                                uint32_t p = lb + 1u, cidx = 0u, max_i = 0u;
                                                while (p < rb) {
                                                    uint8_t kp = __ldg(ts.d_kind + p);
                                                    if (kp == TK_LBRACK) {
                                                        uint32_t q = p + 1u;
                                                        uint32_t qlim = (p + 64u < rb) ? (p + 64u) : rb;
                                                        int brd = 1;
                                                        bool has_ell = false;
                                                        while (q < qlim && brd > 0) {
                                                            uint8_t qk = __ldg(ts.d_kind + q);
                                                            if (qk == TK_LBRACK) brd++;
                                                            else if (qk == TK_RBRACK) brd--;
                                                            else if (qk == TK_ELLIPSIS) has_ell = true;
                                                            if (brd > 0) q++;
                                                        }
                                                        if (brd != 0 || has_ell || q + 2u >= rb || __ldg(ts.d_kind + q + 1u) != TK_ASSIGN) { fok = false; break; }
                                                        TokCursor ic{&ts, p + 1u, q, (DeclScratchHdr*)dscr};
                                                        int64_t idx_v = parse_const_expr(ic, env, 0);
                                                        if (idx_v < 0 || idx_v >= 1000000LL) { fok = false; break; }
                                                        cidx = (uint32_t)idx_v;
                                                        p = q + 2u;
                                                        kp = __ldg(ts.d_kind + p);
                                                    }
                                                    if (kp != TK_LBRACE) { fok = false; break; }
                                                    uint32_t er = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < rb) ? ts.d_match[p] : UINT32_MAX;
                                                    if (er == UINT32_MAX) { fok = false; break; }
                                                    p = er + 1u;
                                                    cidx++;
                                                    if (cidx > max_i) max_i = cidx;
                                                    if (p < rb && __ldg(ts.d_kind + p) == TK_COMMA) p++;
                                                }
                                                cnt = fok ? (max_i ? max_i : 1u) : count_init_array_len(cur, env, vt.base);
                                            }
                                            decl_tid = tu_make_array(env, vt.base, cnt, true);
                                            env.syms[sid].type_id = decl_tid;
                                            tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                            is_incomp_arr = false;
                                        }
                                        uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                        if (di < max_deferred_inits) {
                                            const TypeRec& vt_c = env.types[decl_tid];
                                            uint32_t sz = vt_c.size ? vt_c.size : 8u;
                                            uint32_t doff = tu_alloc_data(env, sz, al);
                                            deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, doff, sz, al, lb, rb, vsec, {0,0,0} };
                                            env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                            env.syms[sid].section = vsec;
                                            env.syms[sid].val = (int64_t)doff;
                                            env.syms[sid].is_defined = 1;
                                            tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                                            cur.pos = rb + 1u;
                                            first_decl = false;
                                            if (!cur.match(TK_COMMA)) break;
                                            continue;
                                        }
                                    }
                                }

                                // Giant struct of big numeric arrays (e.g. twinvqdec.c `tab`, 195K tokens!) -> unwrap fields with warp array init!
                                if (vt.kind == TY_STRUCT && vt.members_count > 0 && rb != UINT32_MAX && rb > lb + 1024u) {
                                    bool has_flex = false;
                                    const FieldRec& last_f = env.fields[vt.members_start + vt.members_count - 1];
                                    if (env.types[last_f.type_id].kind == TY_ARRAY && !env.types[last_f.type_id].is_complete) has_flex = true;
                                    if (!has_flex) {
                                        uint32_t sz = vt.size ? vt.size : 8u;
                                        uint32_t doff = tu_alloc_data(env, sz, al);
                                        ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                        ws.st_al = al; ws.st_dflags = dflags; ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                        ws.gs_fidx = 0; ws.gs_nfields = vt.members_count; ws.gs_fstart = vt.members_start;
                                        ws.gs_end_rb = rb; ws.gs_pure_lit = 1u;
                                        cur.pos = lb + 1u;
                                        ws.state = 4u;
                                        // Process first field (may dispatch warp!)
                                        while (cur.pos < ws.gs_end_rb && cur.kind() != TK_RBRACE && (ws.gs_fidx < ws.gs_nfields || cur.kind() == TK_DOT)) {
                                            if (cur.kind() == TK_DOT) {
                                                if (cur.kind(1) == TK_IDENT && cur.kind(2) == TK_ASSIGN) {
                                                    uint64_t fh = cur.tok_val(1);
                                                    uint32_t fl = cur.tok_len(1);
                                                    uint32_t found = ws.gs_nfields;
                                                    for (uint32_t k = 0; k < ws.gs_nfields; k++) {
                                                        const FieldRec& cf = env.fields[ws.gs_fstart + k];
                                                        if (cf.name_hash == fh && cf.name_len == fl) { found = k; break; }
                                                    }
                                                    if (found < ws.gs_nfields) {
                                                        ws.gs_fidx = found;
                                                        cur.pos += 3u;
                                                    } else {
                                                        ws.gs_pure_lit = 0u;
                                                        cur.pos = ws.st_lbrace;
                                                        emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                                        break;
                                                    }
                                                } else {
                                                    ws.gs_pure_lit = 0u;
                                                    cur.pos = ws.st_lbrace;
                                                    emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                                                    break;
                                                }
                                            }
                                            if (ws.gs_fidx >= ws.gs_nfields) break;
                                            const FieldRec& f = env.fields[ws.gs_fstart + ws.gs_fidx];
                                            const TypeRec& ft = env.types[f.type_id];
                                            uint32_t flb = cur.pos;
                                            uint32_t frb = (cur.kind() == TK_LBRACE && ts.d_match && ts.d_match[flb] != UINT32_MAX && ts.d_match[flb] < ws.gs_end_rb)
                                                           ? ts.d_match[flb] : UINT32_MAX;
                                            if (ft.kind == TY_ARRAY && frb != UINT32_MAX && frb > flb + 64u) {
                                                const TypeRec& et = env.types[ft.base];
                                                if ((ty_is_int(et) || ty_is_float(et)) &&
                                                    (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                                                    ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                                    ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                                    ws.cmd = 1; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                                    ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                                    ws.p4 = et.size; ws.p5 = et.kind;
                                                    ws.out_ok = 0; ws.out_count = 0;
                                                    goto dispatch_warp;
                                                } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                                                    const TypeRec& st2 = env.types[et.base];
                                                    if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                                        (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                                        ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                                        ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                                        ws.cmd = 2; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                                        ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                                        ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                                        ws.p4 = et.size; ws.p5 = st2.kind;
                                                        ws.out_ok = 0; ws.out_count = 0;
                                                        goto dispatch_warp;
                                                    }
                                                }
                                            }
                                            ws.gs_pure_lit = 0u;
                                            emit_global_init(cur, env, ws.st_doff + f.offset, f.type_id, 1, ws.st_vsec);
                                            ws.gs_fidx++;
                                            if (!cur.match(TK_COMMA)) break;
                                        }
                                        cur.pos = ws.gs_end_rb + 1u;
                                        ws.state = 0u;
                                        if (!ws.gs_pure_lit && cur.pos > ws.st_lbrace + 64u) {
                                            ws.cmd = 4; ws.p0 = ws.st_lbrace; ws.p1 = cur.pos;
                                            ws.state = 2u;
                                            goto dispatch_warp;
                                        }
                                        env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                        env.syms[sid].section = vsec;
                                        env.syms[sid].val = (int64_t)doff;
                                        env.syms[sid].is_defined = 1;
                                        tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec);
                                        first_decl = false;
                                        if (!cur.match(TK_COMMA)) break;
                                        continue;
                                    }
                                }

                                if (want_warp_arr) {
                                    const TypeRec& et = env.types[vt.base];
                                    uint32_t wcmd = 0;
                                    if ((ty_is_int(et) || ty_is_float(et)) &&
                                        (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                                        wcmd = 1;
                                        ws.p4 = et.size;
                                        ws.p5 = et.kind;
                                    } else if (et.kind == TY_STRUCT && et.members_count > 0 && et.members_count <= 8) {
                                        bool f_ok = true;
                                        for (uint32_t k = 0; k < et.members_count; k++) {
                                            const FieldRec& f = env.fields[et.members_start + k];
                                            const TypeRec& ft = env.types[f.type_id];
                                            if (f.is_anon || f.name_len == 0 || f.bit_width > 0 || (!ty_is_int(ft) && !ty_is_float(ft)) || ft.size == 0 || ft.size > 8) {
                                                f_ok = false; break;
                                            }
                                            ws.foff[k]  = f.offset;
                                            ws.fkind[k] = ft.kind;
                                            ws.fsz[k]   = (uint8_t)ft.size;
                                        }
                                        if (f_ok) {
                                            wcmd = 2;
                                            ws.is_2d = 0;
                                            ws.nfields = et.members_count;
                                            ws.p4 = et.size;
                                            ws.p5 = 0;
                                        }
                                    } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                                        const TypeRec& st = env.types[et.base];
                                        if ((ty_is_int(st) || ty_is_float(st)) &&
                                            (st.size == 1 || st.size == 2 || st.size == 4 || st.size == 8)) {
                                            wcmd = 2;
                                            ws.is_2d = 1;
                                            ws.nfields = et.array_len;
                                            ws.fsz[0] = (uint8_t)st.size;
                                            ws.p4 = et.size;
                                            ws.p5 = st.kind;
                                        } else if (st.kind == TY_ARRAY && st.is_complete && st.array_len > 0) {
                                            const TypeRec& st3 = env.types[st.base];
                                            if ((ty_is_int(st3) || ty_is_float(st3)) &&
                                                (st3.size == 1 || st3.size == 2 || st3.size == 4 || st3.size == 8)) {
                                                wcmd = 2;
                                                ws.is_2d = 2;
                                                ws.d1_len  = et.array_len;
                                                ws.nfields = st.array_len;
                                                ws.fsz[0]  = (uint8_t)st3.size;
                                                ws.p4 = et.size;
                                                ws.p5 = st3.kind;
                                            }
                                        }
                                    }
                                    // General 32-lane warp-parallel braced-array initializer (`CMD = 6`) for ANY complex struct/2D array!
                                    if (wcmd == 0 && et.size > 0) {
                                        uint8_t fk1 = __ldg(ts.d_kind + lb + 1u);
                                        if (fk1 == TK_LBRACE || fk1 == TK_LBRACK) {
                                            wcmd = 6;
                                            ws.p4 = et.size;
                                            ws.p5 = vt.base;
                                        }
                                    }
                                    if (wcmd != 0) {
                                        uint32_t doff = 0;
                                        uint32_t sz = vt.size ? vt.size : 8u;
                                        if (is_incomp_arr) {
                                            doff = (env.data_size + al - 1u) & ~(al - 1u);
                                        } else {
                                            doff = tu_alloc_data(env, sz, al);
                                        }
                                        ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                        ws.st_al = al; ws.st_dflags = dflags;
                                        ws.st_vsec = vsec; ws.st_lbrace = lb; ws.st_rbrace = rb;
                                        ws.st_is_incomp = is_incomp_arr ? 1u : 0u; ws.st_tried_expr = 0u;
                                        ws.cmd = wcmd;
                                        ws.p0 = lb; ws.p1 = rb; ws.p2 = doff;
                                        ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
                                        ws.out_ok = 0; ws.out_count = 0;
                                        ws.state = 1u;
                                        goto dispatch_warp;
                                    }
                                }

                                if (is_incomp_arr) {
                                    uint32_t cnt = count_init_array_len(cur, env, env.types[decl_tid].base);
                                    decl_tid = tu_make_array(env, env.types[decl_tid].base, cnt, true);
                                    env.syms[sid].type_id = decl_tid;
                                    tu_hot_update_sym(env, nh, nl, sid, SYM_VAR, decl_tid);
                                }
                                const TypeRec& vt2 = env.types[decl_tid];
                                uint32_t sz = vt2.size ? vt2.size : 8u;
                                if (vt2.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, env, decl_tid);
                                uint32_t doff = tu_alloc_data(env, sz, al);
                                uint32_t gi_start = cur.pos;
                                emit_global_init(cur, env, doff, decl_tid, 0, vsec);

                                if (cur.pos > gi_start + 64u) {
                                    ws.st_sid = sid; ws.st_decl_tid = decl_tid; ws.st_doff = doff; ws.st_sz = sz;
                                    ws.st_al = al; ws.st_dflags = dflags;
                                    ws.st_vsec = vsec;
                                    ws.cmd = 4; ws.p0 = gi_start; ws.p1 = cur.pos;
                                    ws.state = 2u;
                                    goto dispatch_warp;
                                } else {
                                    uint64_t last_ref_h = 0;
                                    const uint8_t* tkinds = ts.d_kind;
                                    for (uint32_t gp = gi_start; gp < cur.pos; gp++) {
                                        if (__ldg(tkinds + gp) == TK_IDENT &&
                                            (gp == gi_start || (__ldg(tkinds + gp - 1) != TK_DOT && __ldg(tkinds + gp - 1) != TK_ARROW))) {
                                            uint64_t rh = __ldg(ts.d_val + gp);
                                            if (rh == last_ref_h) continue;
                                            last_ref_h = rh;
                                            int32_t rsid = tu_find_sym(env, ts.d_src, env.sym_hash,
                                                                       rh, ts.d_src + __ldg(ts.d_off + gp), __ldg(ts.d_len + gp));
                                            if (rsid >= 0) env.syms[rsid].is_referenced = 1;
                                        }
                                    }
                                }
                                env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                env.syms[sid].section = vsec;
                                env.syms[sid].val = (int64_t)doff;
                                env.syms[sid].is_defined = 1;
                                tu_upsert_cdata_item(env, (uint32_t)sid, doff, sz, al, vsec, sym_is_new);
                            } else if (!is_extern && !is_alias && sid >= 0 &&
                                       (!env.syms[sid].is_defined || env.syms[sid].section == SEC_COMMON)) {
                                bool use_common = ((env.compile_flags & CF_COMMON) != 0u) &&
                                                  !(dflags & SF_STATIC) && !is_tls &&
                                                  (dattr.sec_len == 0) && !(dflags & SF_CONST);
                                // Under exp_decl: defer .bss / custom-nobits / SEC_COMMON allocation of incomplete deferred structs until post-3Bs!
                                bool did_defer_bss = false;
                                if (exp_decl && !is_tls && !env.syms[sid].is_defined && deferred_inits && deferred_init_cnt && decl_tid < env.max_types) {
                                    const TypeRec& raw_vt = env.types[decl_tid];
                                    bool is_def_st = ((raw_vt.kind == TY_STRUCT || raw_vt.kind == TY_UNION) &&
                                                      !raw_vt.is_complete && raw_vt.base > 0u);
                                    bool is_def_arr = (raw_vt.kind == TY_ARRAY && raw_vt.is_complete &&
                                                       raw_vt.base < env.max_types &&
                                                       (env.types[raw_vt.base].kind == TY_STRUCT || env.types[raw_vt.base].kind == TY_UNION) &&
                                                       !env.types[raw_vt.base].is_complete && env.types[raw_vt.base].base > 0u);
                                    if (is_def_st || is_def_arr) {
                                        uint32_t di = atomicAdd(deferred_init_cnt, 1u);
                                        if (di < max_deferred_inits) {
                                            uint32_t init_al = (dalign > 8u) ? dalign : 8u;
                                            uint8_t vsec = use_common
                                                ? SEC_COMMON
                                                : ((dattr.sec_len > 0)
                                                    ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, init_al)
                                                    : SEC_BSS);
                                            uint32_t cdata_idx = UINT32_MAX;
                                            if (sec_is_custom(vsec) && env.cdata_items && env.num_cdata_items < env.max_cdata_items) {
                                                cdata_idx = env.num_cdata_items++;
                                                env.cdata_items[cdata_idx] = {(uint32_t)sid, UINT32_MAX, 8u, init_al, 0u, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
                                            }
                                            deferred_inits[di] = { td.tu_id, (uint32_t)sid, decl_tid, cdata_idx, 0u, dalign, 0u, 0u, vsec, {251u, 0u, 0u} };
                                            env.syms[sid].linkage = (use_common || !(dflags & SF_STATIC)) ? LINK_GLOBAL : LINK_STATIC;
                                            env.syms[sid].section = vsec;
                                            env.syms[sid].val = -1LL;
                                            env.syms[sid].is_defined = 1;
                                            did_defer_bss = true;
                                        }
                                    }
                                }
                                if (!did_defer_bss) {
                                ensure_type_complete(env, &ts, decl_tid, (DeclScratchHdr*)dscr, 0);
                                const TypeRec& vt = env.types[decl_tid];
                                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1);
                                uint32_t sz = vt.size ? vt.size
                                                      : ((vt.kind == TY_ARRAY && vt.base < env.max_types && env.types[vt.base].size)
                                                             ? env.types[vt.base].size : 8);
                                if (use_common) {
                                    uint32_t c_al = al;
                                    if (vt.kind == TY_ARRAY && sz >= 16u && c_al < 16u) c_al = 16u;
                                    env.syms[sid].linkage = LINK_GLOBAL;
                                    env.syms[sid].section = SEC_COMMON;
                                    env.syms[sid].is_defined = 1;
                                    if (env.syms[sid].val < (int64_t)c_al) env.syms[sid].val = (int64_t)c_al;
                                    if (env.syms[sid].body_end < sz) env.syms[sid].body_end = sz;
                                } else if (!env.syms[sid].is_defined) {
                                    uint8_t vsec = is_tls
                                        ? tu_get_or_add_tls_sec(env, ts.d_src, true, al)
                                        : ((dattr.sec_len > 0)
                                            ? tu_get_or_add_custom_sec(env, ts.d_src, dattr.sec_off, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                                            : SEC_BSS);
                                    env.syms[sid].linkage = (dflags & SF_STATIC) ? LINK_STATIC : LINK_GLOBAL;
                                    env.syms[sid].section = vsec;
                                    env.syms[sid].is_defined = 1;
                                    if (sec_is_custom(vsec) && env.cdata_items && env.num_cdata_items < env.max_cdata_items) {
                                        env.syms[sid].val = 0;
                                        env.cdata_items[env.num_cdata_items++] = {(uint32_t)sid, UINT32_MAX, sz, al, 0, (uint8_t)(vsec - SEC_FIRST_CUSTOM), {0,0,0}};
                                    } else if (vsec == SEC_DATA) {
                                        env.syms[sid].val = (int64_t)tu_alloc_data(env, sz, al);
                                    } else if (vsec == SEC_RODATA) {
                                        env.syms[sid].val = (int64_t)tu_alloc_rodata(env, sz, al);
                                    } else {
                                        env.syms[sid].val = (int64_t)tu_alloc_bss(env, sz, al);
                                    }
                                }
                                }
                            }
                        }
                    }
                    first_decl = false;
                    if (!cur.match(TK_COMMA)) break;
                }
                if (!cur.match(TK_SEMI)) {
                    if (env.diags && cur.kind() != TK_INVALID) {
                        uint32_t ep = (cur.pos < cur.end) ? cur.pos : (cur.end > 0u ? cur.end - 1u : 0u);
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, cur.offs[ep], cur.lens[ep],
                                     "expected ',' or ';' at end of declaration");
                    }
                }
                if (cur.pos == ws.st_start_pos) cur.pos++;
            next_top_decl_w:;
            }
            // Mark any unused slots in the last 32-slot deferred chunks as skip/done!
            tu_done_w:;
            while (def_chunk_rem > 0u) {
                DeferredFuncDecl& pad_df = deferred_arr[def_chunk_base++];
                pad_df.skip = 1;
                pad_df.prev_ref = UINT32_MAX;
                def_chunk_rem--;
            }
            while (dstr_chunk_rem > 0u) {
                DeferredStructDef& pad_ds = deferred_structs[dstr_chunk_base++];
                pad_ds.done = 1;
                pad_ds.parsed = 1;
                dstr_chunk_rem--;
            }
            ws.cmd = 0; // TU finished!
        }

    dispatch_warp:
        __syncwarp();
        uint32_t cmd = ws.cmd;
        if (cmd == 0u) break;
        if (cmd == 1u)      warp_exec_flat_numeric(ts, env, ws, lane);
        else if (cmd == 2u) warp_exec_flat_struct_or_2d(ts, env, ws, lane);
        else if (cmd == 3u) warp_exec_int_expr_array(ts, env, ws, dscr, lane);
        else if (cmd == 4u) warp_exec_ref_scan(ts, env, ws, lane);
        else if (cmd == 5u) {
            uint64_t ts0 = (lane == 0 && out_3a_stats) ? clock64() : 0ULL;
            warp_exec_scan_batch(ts, td.tu_id, env, my_jobs, max_jobs_per_tu, n_jobs, ws,
                                 deferred_arr, deferred_count, max_deferred,
                                 deferred_structs, deferred_struct_cnt, max_deferred_structs,
                                 def_chunk_base, def_chunk_rem, lane);
            if (lane == 0 && out_3a_stats) {
                clk_scan += (clock64() - ts0);
                n_breaks++;
                n_decls_tot += ws.out_extra0;
            }
        }
        else if (cmd == 6u) warp_exec_general_braced_array(ts, env, ws, dscr, lane);
        else if (cmd == 7u) warp_exec_str_ptr_array(ts, env, ws, lane);
        else if (cmd == 8u) warp_exec_count_flat_array(ts, ws, lane);
        else if (cmd == 9u) {
            uint64_t ts0 = (lane == 0 && out_3a_stats) ? clock64() : 0ULL;
            warp_exec_pre_stream(ts, td.tu_id, env, my_jobs, max_jobs_per_tu, n_jobs, ws,
                                 deferred_arr, deferred_count, max_deferred,
                                 deferred_structs, deferred_struct_cnt, max_deferred_structs,
                                 deferred_inits, deferred_init_cnt, max_deferred_inits,
                                 pre_items, pre_cnts, pre_chunk, pre_idx, pre_cn,
                                 def_chunk_base, def_chunk_rem, dstr_chunk_base, dstr_chunk_rem,
                                 cached_addr_vsec, n_decls_tot, lane,
                                 out_3a_stats ? pre_prof : nullptr, pre_stride, exp_decl);
            if (lane == 0 && out_3a_stats) clk_scan += (clock64() - ts0);
        }
        __syncwarp();
    }

    // Under shared-library -fPIC (CF_PIC), non-inline STB_GLOBAL STV_DEFAULT functions are ELF-interposable
    // and must not be inlined across call sites inside the same TU!
    if (cf_is_shared_pic(env.compile_flags)) {
        uint32_t ns = env.num_syms;
        for (uint32_t i = lane; i < ns; i += 32u) {
            SymRec& s = env.syms[i];
            if (s.kind == SYM_FUNC && s.is_defined && s.linkage == LINK_GLOBAL &&
                sym_vis_effective_stv(s, env.compile_flags) == 0u &&
                (s.sym_flags & SYMF_INLINE) == 0u &&
                (s.pad_sym[0] & SYMF2_ALWAYS_INLINE) == 0u) {
                s.sym_flags |= SYMF_NOINLINE;
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        env.single_threaded = 0;
        env.sym_hash_ro     = 1; // sym_hash is immutable during parallel Phase 3B -> L1D-cached reads!
        out_num_jobs = n_jobs;
        if (out_3a_stats) {
            out_3a_stats[0] = (uint32_t)(clk_scan >> 10);
            out_3a_stats[1] = n_breaks;
            out_3a_stats[2] = n_decls_tot;
            for (int pi = 0; pi < 7; pi++) out_3a_stats[3 + pi] = (uint32_t)(pre_prof[pi] >> 10);
            out_3a_stats[10] = max_ser_kclk;
            out_3a_stats[11] = max_ser_toks;
            out_3a_stats[12] = max_ser_pos;
        }
    }
}

