#pragma once
#include "backend/shared/global_init.cuh"

// ============================================================
// 32-Thread Warp-Cooperative Decl Pass + Phase 3A/3B Parallel Function Decls
// ============================================================
struct WarpDeclSmem {
    uint32_t cmd; // 0=DONE, 1=FLAT_NUMERIC, 2=FLAT_STRUCT_OR_ND, 3=INT_EXPR_ARRAY, 4=REF_SCAN, 5=SCAN_BATCH, 6=GENERAL_BRACED_ARR
    uint32_t p0, p1, p2, p3, p4, p5;
    uint32_t is_2d;      // 0=struct, 1=2D numeric, 2=3D numeric
    uint32_t nfields;    // struct members OR inner_len (D1 for 2D, D2 for 3D)
    uint32_t d1_len;     // D1 for 3D numeric arrays
    uint32_t foff[8];
    uint8_t  fkind[8];
    uint8_t  fsz[8];
    uint32_t out_ok;
    uint32_t out_count;  // or next_pos for SCAN_BATCH
    uint32_t out_extra0; // scanned_decls for SCAN_BATCH
    uint32_t out_extra1;
    uint32_t elem_s[32];
    uint32_t elem_e[32];
    // 32-entry batched deferred function buffer (~1.1 KB SMEM -> 32x MLP on tu_find_sym + SymRec + FuncJob writes!)
    uint32_t fb_n;
    uint32_t fb_start[32];
    uint32_t fb_end[32];
    uint32_t fb_ntok[32];
    uint32_t fb_body_e[32];
    uint32_t fb_meta[32]; // (end_kind << 16) | qflags
    uint64_t fb_nh[32];
    int32_t  fb_sid[32];
    // SMEM-persisted lane-0 cross-dispatch state (eliminates ~100 caller-saved register spills across __noinline__ calls!)
    uint32_t st_start_pos;
    uint32_t st_base_tid, st_decl_tid;
    int32_t  st_sid;
    uint32_t st_doff, st_sz, st_al, st_lbrace, st_rbrace;
    uint32_t gs_fidx, gs_nfields, gs_fstart, gs_end_rb;
    uint32_t gs_cur_lb, gs_cur_rb, gs_cur_foff, gs_cur_ftid;
    uint16_t st_flags, st_align_ov, st_dflags;
    uint8_t  state, st_vsec, st_in_decl_list, st_is_incomp, st_tried_expr, st_skip_defer, gs_pure_lit, st_base_cm;
    DeclAttrInfo st_base_attr;
};

__device__ __forceinline__ void warp_store_numeric_val(
    uint8_t* dbase, uint32_t dcap, uint32_t eoff, uint8_t kind, uint32_t esz,
    bool is_float_tok, uint64_t raw_val, bool neg)
{
    if (eoff + esz > dcap) return;
    if (kind == TY_F32) {
        double dv;
        if (is_float_tok) memcpy(&dv, &raw_val, 8);
        else dv = (double)(int64_t)raw_val;
        if (neg) dv = -dv;
        float fv = (float)dv;
        uint32_t b32; memcpy(&b32, &fv, 4);
        memcpy(dbase + eoff, &b32, 4);
    } else if (kind == TY_F64 || kind == TY_F80) {
        double dv;
        if (is_float_tok) memcpy(&dv, &raw_val, 8);
        else dv = (double)(int64_t)raw_val;
        if (neg) dv = -dv;
        uint64_t b64; memcpy(&b64, &dv, 8);
        memcpy(dbase + eoff, &b64, 8);
    } else {
        uint64_t u;
        if (is_float_tok) {
            double dv; memcpy(&dv, &raw_val, 8);
            if (neg) dv = -dv;
            u = (uint64_t)(int64_t)dv;
        } else {
            u = neg ? (uint64_t)(-(int64_t)raw_val) : raw_val;
        }
        if (kind == TY_BOOL) u = (u != 0) ? 1 : 0;
        if (esz == 1)      dbase[eoff] = (uint8_t)u;
        else if (esz == 2) {
            if ((eoff & 1u) == 0) *(uint16_t*)(dbase + eoff) = (uint16_t)u;
            else { dbase[eoff] = (uint8_t)u; dbase[eoff + 1] = (uint8_t)(u >> 8); }
        } else if (esz == 4) {
            uint32_t v32 = (uint32_t)u; memcpy(dbase + eoff, &v32, 4);
        } else if (esz == 8) {
            memcpy(dbase + eoff, &u, 8);
        }
    }
}

static __device__ __noinline__ void warp_exec_flat_numeric(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    uint32_t idx = 0;
    uint32_t ok = 1;
    uint32_t below = (1u << lane) - 1u;

    for (uint32_t p = lbrace + 1; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1) ? __ldg(kinds + pos - 1) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1 < rbrace) ? __ldg(kinds + pos + 1) : TK_RBRACE) : TK_EOF;
        bool is_num = false;
        bool bad = false;
        if (in_r) {
            if (k0 == TK_INT || k0 == TK_FLOAT) {
                if ((kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_num = true;
                } else bad = true;
            } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                if (!((kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_INT || kn == TK_FLOAT))) bad = true;
            } else if (k0 == TK_COMMA) {
                if (!(kp == TK_INT || kp == TK_FLOAT)) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0; break; }
        uint32_t num_mask = __ballot_sync(0xFFFFFFFFu, is_num);
        if (is_num) {
            uint32_t my_idx = idx + __popc(num_mask & below);
            if (my_idx < alen) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz,
                                       k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
            }
        }
        idx += __popc(num_mask);
    }
    if (lane == 0) { ws.out_ok = ok; ws.out_count = idx; }
}

static __device__ __noinline__ void warp_exec_flat_struct_or_2d(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace  = ws.p0;
    uint32_t rbrace  = ws.p1;
    uint32_t doff    = ws.p2;
    uint32_t alen    = ws.p3;
    uint32_t esz     = ws.p4;     // outer stride (struct size, or D1*ssz for 2D, or D1*D2*ssz for 3D)
    uint8_t  skind   = (uint8_t)ws.p5;
    uint32_t mode    = ws.is_2d;  // 0=struct, 1=2D, 2=3D
    uint32_t nfields = ws.nfields;// struct fields, or D1 (2D), or D2 (3D)
    uint32_t d1_len  = ws.d1_len; // D1 (3D)
    uint32_t ssz     = ws.fsz[0]; // scalar size (2D/3D)
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    int      cur_depth = 0;
    uint32_t cur_i0    = 0;
    uint32_t cur_i1    = 0;
    uint32_t cur_fidx  = 0;
    uint32_t ok        = 1;
    uint32_t below     = (1u << lane) - 1u;
    int      leaf_d    = (mode == 2u) ? 2 : 1;

    for (uint32_t p = lbrace + 1; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1) ? __ldg(kinds + pos - 1) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1 < rbrace) ? __ldg(kinds + pos + 1) : TK_RBRACE) : TK_EOF;

        int delta = in_r ? ((k0 == TK_LBRACE) ? 1 : ((k0 == TK_RBRACE) ? -1 : 0)) : 0;
        int pfx = delta;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        int depth = cur_depth + pfx;

        bool is_num = false;
        bool bad = false;
        if (in_r) {
            if (k0 == TK_LBRACE) {
                if (depth < 1 || depth > leaf_d) bad = true;
            } else if (k0 == TK_RBRACE) {
                if (depth < 0 || depth >= leaf_d) bad = true;
            } else if (k0 == TK_INT || k0 == TK_FLOAT) {
                if (depth == leaf_d &&
                    (kp == TK_LBRACE || kp == TK_COMMA || kp == TK_MINUS || kp == TK_PLUS) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_num = true;
                } else bad = true;
            } else if (k0 == TK_MINUS || k0 == TK_PLUS) {
                if (!(depth == leaf_d && (kp == TK_LBRACE || kp == TK_COMMA) && (kn == TK_INT || kn == TK_FLOAT))) bad = true;
            } else if (k0 == TK_COMMA) {
                if (depth < 0 || depth > leaf_d) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0; break; }

        uint32_t lb1_mask = __ballot_sync(0xFFFFFFFFu, in_r && k0 == TK_LBRACE && depth == 1);
        uint32_t lb2_mask = (mode == 2u) ? __ballot_sync(0xFFFFFFFFu, in_r && k0 == TK_LBRACE && depth == 2) : lb1_mask;
        // For incomplete arrays (alen == UINT32_MAX), lazy-zero each element on its opening `{` before writing fields!
        if (alen == UINT32_MAX && lb1_mask != 0u) {
            if (in_r && k0 == TK_LBRACE && depth == 1) {
                uint32_t open_i0 = cur_i0 + __popc(lb1_mask & below);
                uint32_t eo = doff + open_i0 * esz;
                tu_zero_bytes(dbase, eo, eo + esz, dcap);
            }
            __syncwarp();
        }
        uint32_t num_mask = __ballot_sync(0xFFFFFFFFu, is_num);
        if (is_num) {
            uint32_t lb1_before = lb1_mask & below;
            uint32_t lb2_before = lb2_mask & below;
            uint32_t i0 = cur_i0 + __popc(lb1_before) - 1u;
            uint32_t f_idx;
            if (lb2_before != 0u) {
                uint32_t last_lb = 31u - __clz(lb2_before);
                f_idx = __popc(num_mask & below & ~((1u << last_lb) - 1u));
            } else {
                f_idx = cur_fidx + __popc(num_mask & below);
            }
            if (mode == 2u) {
                uint32_t i1;
                if (lb1_before != 0u) {
                    uint32_t last_lb1 = 31u - __clz(lb1_before);
                    i1 = __popc(lb2_before & ~((1u << last_lb1) - 1u)) - 1u;
                } else {
                    i1 = cur_i1 + __popc(lb2_before) - 1u;
                }
                if (i0 < alen && i1 < d1_len && f_idx < nfields) {
                    uint32_t eoff = doff + i0 * esz + (i1 * nfields + f_idx) * ssz;
                    warp_store_numeric_val(dbase, dcap, eoff, skind, ssz,
                                           k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
                }
            } else {
                if (i0 < alen && f_idx < nfields) {
                    uint32_t eoff = (mode == 1u) ? (doff + i0 * esz + f_idx * ssz)
                                                 : (doff + i0 * esz + ws.foff[f_idx]);
                    uint8_t  fk   = (mode == 1u) ? skind : ws.fkind[f_idx];
                    uint32_t fz   = (mode == 1u) ? ssz   : (uint32_t)ws.fsz[f_idx];
                    warp_store_numeric_val(dbase, dcap, eoff, fk, fz,
                                           k0 == TK_FLOAT, __ldg(tvals + pos), kp == TK_MINUS);
                }
            }
        }
        cur_depth = __shfl_sync(0xFFFFFFFFu, depth, 31);
        cur_i0 += __popc(lb1_mask);
        if (mode == 2u) {
            if (lb1_mask != 0u) {
                uint32_t last_lb1 = 31u - __clz(lb1_mask);
                cur_i1 = __popc(lb2_mask & ~((1u << last_lb1) - 1u));
            } else {
                cur_i1 += __popc(lb2_mask);
            }
        }
        if (lb2_mask != 0u) {
            uint32_t last_lb2 = 31u - __clz(lb2_mask);
            cur_fidx = __popc(num_mask & ~((1u << last_lb2) - 1u));
        } else {
            cur_fidx += __popc(num_mask);
        }
    }
    if (cur_depth != 0) ok = 0;
    if (lane == 0) { ws.out_ok = ok; ws.out_count = cur_i0; }
}

static __device__ __noinline__ void warp_exec_int_expr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, DeclScratch* dscr, uint32_t lane,
    bool keep_mt = false, DeferredFuncDecl* all_deferred = nullptr)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t* kinds = ts.d_kind;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    // Step 0: 32-lane parallel scan to pre-complete any deferred struct referenced by offsetof/sizeof/alignof!
    if (!keep_mt) {
        uint64_t last_chk_h = 0;
        for (uint32_t sp0 = lbrace + 1u; sp0 < rbrace; sp0 += 32u) {
            uint32_t pos = sp0 + lane;
            uint8_t k = (pos < rbrace) ? __ldg(kinds + pos) : TK_EOF;
            bool is_sz = (pos + 2u < rbrace) && (k == TK_BUILTIN_OFFSETOF || k == TK_SIZEOF || k == TK_ALIGNOF);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, is_sz);
            if (m != 0u && lane == 0) {
                while (m != 0u) {
                    int b = __ffs(m) - 1;
                    m &= m - 1u;
                    uint32_t sp = sp0 + (uint32_t)b;
                    if (sp + 2u < rbrace && __ldg(kinds + sp + 1u) == TK_LPAREN) {
                        uint8_t k2 = __ldg(kinds + sp + 2u);
                        if (k2 == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 2u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_typedef_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 2u), __ldg(ts.d_len + sp + 2u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        } else if ((k2 == TK_STRUCT || k2 == TK_UNION) && sp + 3u < rbrace && __ldg(kinds + sp + 3u) == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 3u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 3u), __ldg(ts.d_len + sp + 3u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    DeclHotCache* saved_hc = nullptr;
    if (lane == 0 && !keep_mt) {
        saved_hc = env.hot_cache;
        env.hot_cache       = nullptr;
        env.single_threaded = 0;
        env.sym_hash_ro     = 1;
    }
    __syncwarp();

    uint32_t p = lbrace + 1;
    uint32_t base_idx = 0;
    uint32_t ok = 1;

    while (p < rbrace && ok) {
        uint32_t batch_n = 0;
        uint32_t cur_es = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            bool bad_tok = in_r && (k0 == TK_LBRACE || k0 == TK_RBRACE ||
                                    (pd == 0 && (k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_ASSIGN)));
            if (__ballot_sync(0xFFFFFFFFu, bad_tok) != 0u) { ok = 0; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                    cur_es = cpos + 1u;
                    batch_n++;
                    if (batch_n == 32u) {
                        adv = (uint32_t)b + 1u;
                        cur_pd = 0;
                        break;
                    }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok) break;
        __syncwarp();
        bool lane_ok = true;
        int64_t val = 0;
        if (lane < batch_n) {
            uint32_t es = ws.elem_s[lane];
            uint32_t ee = ws.elem_e[lane];
            DeclScratchHdr dsh{};
            dsh.deferred_arr = all_deferred;
            dsh.is_hdr_only  = 1u;
            TokCursor ec{&ts, es, ee, all_deferred ? &dsh : nullptr};
            ConstEval cev{ec, env, 1, nullptr};
            if (!cev.try_fast_eval_int_const(val, false) || ec.pos != ee) {
                ec.pos = es;
                cev.failed = false;
                val = cev.eval_cond();
                lane_ok = (ec.pos == ee && !cev.failed);
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0; break; }
        if (lane < batch_n) {
            uint32_t my_idx = base_idx + lane;
            if (my_idx < alen) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz, false, (uint64_t)val, false);
            }
        }
        base_idx += batch_n;
        __syncwarp();
    }
    if (lane == 0) {
        if (!keep_mt) {
            env.single_threaded = 1;
            env.sym_hash_ro     = 0;
            env.hot_cache       = saved_hc;
        }
        ws.out_ok = ok;
        ws.out_count = base_idx;
    }
}

static __device__ __noinline__ void warp_exec_ref_scan(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t gi_start = ws.p0;
    uint32_t gi_end   = ws.p1;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const DeclHotCache* hc = env.hot_cache;
    // 2-register per-lane non-ref cache (skips repeated `(u64)` typedefs in HWEIGHT64 in 1 cycle!)
    uint64_t skip_h0 = 0, skip_h1 = 0;

    // 32-lane parallel SMEM filter + 32-lane parallel tu_find_sym_ro (32x MLP on HWEIGHT64/big arrays!)
    for (uint32_t p = gi_start; p < gi_end; p += 32u) {
        uint32_t pos = p + lane;
        uint8_t k0 = (pos < gi_end) ? __ldg(kinds + pos) : TK_EOF;
        uint8_t pk = (uint8_t)__shfl_up_sync(0xFFFFFFFFu, (uint32_t)k0, 1);
        if (lane == 0) pk = (pos > gi_start) ? __ldg(kinds + pos - 1u) : TK_EOF;
        bool is_id = (pos < gi_end) && (k0 == TK_IDENT) && (pk != TK_DOT && pk != TK_ARROW);
        if (is_id) {
            uint64_t rh = __ldg(tvals + pos);
            if (rh == skip_h0 || rh == skip_h1) continue;
            uint32_t rl = __ldg(ts.d_len + pos);
            bool resolved = false;
            if (hc) {
                uint32_t cs = (uint32_t)(rh & (DHC_SYM_CAP - 1u));
                uint32_t meta = hc->sym_meta[cs];
                if (hc->sym_h[cs] == rh && (meta >> 8) == rl) {
                    uint8_t sk = (uint8_t)(meta & 0xFFu);
                    if (sk != SYM_TYPEDEF && sk != SYM_ENUMVAL && sk != 0xFFu) {
                        int32_t rsid = hc->sym_id[cs];
                        if (rsid >= 0 && !(env.syms[rsid].is_referenced & 1u)) env.syms[rsid].is_referenced |= 1u;
                    } else {
                        skip_h1 = skip_h0; skip_h0 = rh;
                    }
                    resolved = true;
                }
            }
            if (!resolved) {
                int32_t rsid = tu_find_sym_ro(env, ts.d_src, env.sym_hash, rh,
                                              ts.d_src + __ldg(ts.d_off + pos), rl);
                if (rsid >= 0) {
                    uint8_t sk = env.syms[rsid].kind;
                    if (sk == SYM_TYPEDEF || sk == SYM_ENUMVAL) { skip_h1 = skip_h0; skip_h0 = rh; }
                    else if (!(env.syms[rsid].is_referenced & 1u)) env.syms[rsid].is_referenced |= 1u;
                } else {
                    skip_h1 = skip_h0; skip_h0 = rh;
                }
            }
        }
    }
    if (lane == 0) ws.out_ok = 1;
}

// General 32-Lane Warp-Parallel Braced-Array Initializer (`CMD = 6`)!
// Crushes ANY giant `T arr[N] = { { ... }, { ... }, ... }` (codec_descriptors, avcodec_options, tiff, plane8_lut, core.c, static_ltree!)
static __device__ __noinline__ void warp_exec_general_braced_array(
    const TokenStreamSoA& ts,
    TuEnv& env,
    WarpDeclSmem& ws,
    DeclScratch* dscr,
    uint32_t lane,
    bool keep_mt = false,
    DeferredFuncDecl* all_deferred = nullptr,
    bool is_slice = false)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3; // UINT32_MAX if incomplete array
    uint32_t esz    = ws.p4;
    uint32_t etid   = ws.p5;
    uint8_t  vsec   = ws.st_vsec;
    uint32_t al     = ws.st_al;
    const uint8_t* kinds = ts.d_kind;

    // Step 0: 32-lane parallel scan to pre-complete any deferred struct referenced by offsetof/sizeof/alignof!
    if (!keep_mt) {
        uint64_t last_chk_h = 0;
        for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
            uint32_t pos = p + lane;
            uint8_t k = (pos < rbrace) ? __ldg(kinds + pos) : TK_EOF;
            bool is_sz = (pos + 2u < rbrace) && (k == TK_BUILTIN_OFFSETOF || k == TK_SIZEOF || k == TK_ALIGNOF);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, is_sz);
            if (m != 0u && lane == 0) {
                while (m != 0u) {
                    int b = __ffs(m) - 1;
                    m &= m - 1u;
                    uint32_t sp = p + (uint32_t)b;
                    if (sp + 2u < rbrace && __ldg(kinds + sp + 1u) == TK_LPAREN) {
                        uint8_t k2 = __ldg(kinds + sp + 2u);
                        if (k2 == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 2u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_typedef_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 2u), __ldg(ts.d_len + sp + 2u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        } else if ((k2 == TK_STRUCT || k2 == TK_UNION) && sp + 3u < rbrace && __ldg(kinds + sp + 3u) == TK_IDENT) {
                            uint64_t h = __ldg(ts.d_val + sp + 3u);
                            if (h != last_chk_h) {
                                last_chk_h = h;
                                uint32_t ttid = 0;
                                if (tu_lookup_tag_tid(env, ts.d_src, h, ts.d_src + __ldg(ts.d_off + sp + 3u), __ldg(ts.d_len + sp + 3u), ttid)) {
                                    ensure_type_complete(env, &ts, ttid, (DeclScratchHdr*)dscr, 0);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Step 1: Lane 0 fast O(nelems) d_match validation & incomplete-array length count!
    uint32_t ok = is_slice ? 1u : 0u;
    uint32_t max_idx = 0;
    uint32_t eff_alen = alen;
    uint32_t eff_doff = doff;
    DeclHotCache* saved_hc = nullptr;
    if (lane == 0 && !is_slice) {
        ok = 1;
        uint32_t p = lbrace + 1u;
        uint32_t cur_idx = 0, nelems = 0;
        while (p < rbrace) {
            uint8_t kp = __ldg(kinds + p);
            if (kp == TK_LBRACK) {
                uint32_t q = p + 1u;
                uint32_t qlim = (p + 64u < rbrace) ? (p + 64u) : rbrace;
                int brd = 1;
                bool has_ell = false;
                while (q < qlim && brd > 0) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LBRACK) brd++;
                    else if (qk == TK_RBRACK) brd--;
                    else if (qk == TK_ELLIPSIS) has_ell = true;
                    if (brd > 0) q++;
                }
                if (brd != 0 || has_ell || q + 2u >= rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN) { ok = 0; break; }
                TokCursor ic{&ts, p + 1u, q, (DeclScratchHdr*)dscr};
                int64_t idx_v = parse_const_expr(ic, env, 0);
                if (idx_v < 0 || idx_v >= 1000000LL) { ok = 0; break; }
                cur_idx = (uint32_t)idx_v;
                p = q + 2u;
                kp = __ldg(kinds + p);
            }
            if (kp != TK_LBRACE) { ok = 0; break; }
            uint32_t er = (ts.d_match && ts.d_match[p] != UINT32_MAX && ts.d_match[p] < rbrace) ? ts.d_match[p] : UINT32_MAX;
            if (er == UINT32_MAX) { ok = 0; break; }
            p = er + 1u;
            cur_idx++;
            if (cur_idx > max_idx) max_idx = cur_idx;
            nelems++;
            if (p < rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        uint32_t min_el = (rbrace - lbrace > 2048u) ? 2u : 4u;
        if (nelems < min_el) ok = 0;
        if (ok && eff_alen == UINT32_MAX) {
            eff_alen = max_idx ? max_idx : 1u;
            uint32_t total_sz = eff_alen * esz;
            if (total_sz == 0) total_sz = 8u;
            eff_doff = tu_alloc_data(env, total_sz, al);
            ws.p2 = eff_doff;
            ws.p3 = eff_alen;
        }
        if (ok && !keep_mt) {
            saved_hc = env.hot_cache;
            env.hot_cache       = nullptr;
            env.single_threaded = 0;
            env.sym_hash_ro     = 1;
        }
    }
    ok       = __shfl_sync(0xFFFFFFFFu, ok, 0);
    eff_alen = __shfl_sync(0xFFFFFFFFu, eff_alen, 0);
    eff_doff = __shfl_sync(0xFFFFFFFFu, eff_doff, 0);
    if (!ok) {
        if (lane == 0) { ws.out_ok = 0; ws.out_count = 0; }
        return;
    }

    // Step 2: Process 32 braced elements per batch across ALL 32 LANES in parallel!
    uint32_t p_cur = is_slice ? lbrace : (lbrace + 1u);
    uint32_t cur_idx = 0;
    while (true) {
        uint32_t batch_n = 0;
        if (lane == 0) {
            while (p_cur < rbrace && batch_n < 32u) {
                uint32_t save_p = p_cur;
                uint32_t save_idx = cur_idx;
                if (__ldg(kinds + p_cur) == TK_LBRACK) {
                    uint32_t q = p_cur + 1u;
                    int brd = 1;
                    while (q < rbrace && brd > 0) {
                        uint8_t qk = __ldg(kinds + q);
                        if (qk == TK_LBRACK) brd++;
                        else if (qk == TK_RBRACK) brd--;
                        if (brd > 0) q++;
                    }
                    TokCursor ic{&ts, p_cur + 1u, q, nullptr};
                    cur_idx = (uint32_t)parse_const_expr(ic, env, 0);
                    p_cur = q + 2u;
                }
                // Check for duplicate index within the same 32-element batch (preserves C99 last-write-wins!)
                bool dup = false;
                for (uint32_t j = 0; j < batch_n; j++) {
                    if (ws.fb_ntok[j] == cur_idx) { dup = true; break; }
                }
                if (dup) {
                    p_cur = save_p;
                    cur_idx = save_idx;
                    break;
                }
                uint32_t er = ts.d_match[p_cur];
                ws.elem_s[batch_n]  = p_cur;
                ws.elem_e[batch_n]  = er;
                ws.fb_ntok[batch_n] = cur_idx;
                batch_n++;
                cur_idx++;
                p_cur = er + 1u;
                if (p_cur < rbrace && __ldg(kinds + p_cur) == TK_COMMA) p_cur++;
            }
        }
        batch_n = __shfl_sync(0xFFFFFFFFu, batch_n, 0);
        if (batch_n == 0u) break;
        __syncwarp();
        if (lane < batch_n) {
            uint32_t eidx = ws.fb_ntok[lane];
            if (eidx < eff_alen) {
                DeclScratchHdr dsh{};
                dsh.deferred_arr = all_deferred;
                dsh.is_hdr_only  = 1u;
                TokCursor ec{&ts, ws.elem_s[lane], ws.elem_e[lane] + 1u, all_deferred ? &dsh : nullptr};
                emit_global_init(ec, env, eff_doff + eidx * esz, etid, 1, vsec);
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        if (!keep_mt) {
            env.single_threaded = 1;
            env.sym_hash_ro     = 0;
            env.hot_cache       = saved_hc;
        }
        ws.out_ok           = 1;
        ws.out_count        = max_idx;
    }
}

// 32-Lane Warp-Parallel String-Pointer Array Initializer (`CMD = 7`)!
// Crushes `const char *const arr[] = { "s1", "s2", ..., 0 };` (e.g., FFmpeg tiff.c 1,500 strings -> 1 atomic, 32x decode!)
static __device__ __noinline__ void warp_exec_str_ptr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const uint16_t* flags = ts.d_flags;
    const char*     src   = ts.d_src;

    uint32_t ok = 1u;
    uint32_t total_ro_bytes = 0u;
    uint32_t total_relocs   = 0u;
    uint32_t total_elems    = 0u;

    // Pass 1: 32-lane validation + exact decoded byte length & reloc count (zero writes on fallback!)
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        uint8_t kp = in_r ? ((pos > lbrace + 1u) ? __ldg(kinds + pos - 1u) : TK_LBRACE) : TK_EOF;
        uint8_t kn = in_r ? ((pos + 1u < rbrace) ? __ldg(kinds + pos + 1u) : TK_RBRACE) : TK_EOF;
        bool is_str  = false;
        bool is_zero = false;
        bool bad     = false;
        uint32_t dec_len = 0u;
        if (in_r) {
            if (k0 == TK_STR) {
                if ((__ldg(flags + pos) & TF_WIDE) == 0 &&
                    (kp == TK_LBRACE || kp == TK_COMMA) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_str = true;
                    const char* s = src + __ldg(ts.d_off + pos);
                    uint32_t l = __ldg(ts.d_len + pos);
                    uint32_t i = 1u, e = (l > 0u) ? (l - 1u) : 0u;
                    uint32_t dl = 0u;
                    while (i < e) {
                        if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                        dl++;
                    }
                    dec_len = dl + 1u;
                } else bad = true;
            } else if (k0 == TK_INT) {
                if (__ldg(tvals + pos) == 0ULL &&
                    (kp == TK_LBRACE || kp == TK_COMMA) &&
                    (kn == TK_COMMA || kn == TK_RBRACE)) {
                    is_zero = true;
                } else bad = true;
            } else if (k0 == TK_COMMA) {
                if (!(kp == TK_STR || kp == TK_INT)) bad = true;
            } else {
                bad = true;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_str);
        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_str || is_zero);
        uint32_t bsum = dec_len;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) bsum += __shfl_down_sync(0xFFFFFFFFu, bsum, off);
        bsum = __shfl_sync(0xFFFFFFFFu, bsum, 0);
        total_ro_bytes += bsum;
        total_relocs   += __popc(smask);
        total_elems    += __popc(emask);
    }

    if (!ok || total_elems == 0u || total_elems > alen || total_relocs == 0u) {
        if (lane == 0) { ws.out_ok = 0u; ws.out_count = 0u; }
        return;
    }

    uint32_t base_ro = 0u, base_rel = 0u;
    if (lane == 0) {
        base_ro  = tu_alloc_rodata(env, total_ro_bytes, 1u);
        base_rel = env.single_threaded
                   ? (env.num_data_relocs += total_relocs, env.num_data_relocs - total_relocs)
                   : atomicAdd(&env.num_data_relocs, total_relocs);
    }
    base_ro  = __shfl_sync(0xFFFFFFFFu, base_ro, 0);
    base_rel = __shfl_sync(0xFFFFFFFFu, base_rel, 0);

    // Pass 2: 32-lane parallel string decode into env.rodata + parallel R_X86_64_64 REL_RODATA emit!
    uint32_t ro_cur = 0u, rel_cur = 0u, elem_cur = 0u;
    uint32_t below = (1u << lane) - 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        bool is_str  = in_r && (k0 == TK_STR);
        bool is_zero = in_r && (k0 == TK_INT);
        uint32_t dec_len = 0u;
        const char* s = nullptr;
        uint32_t sl = 0u;
        if (is_str) {
            s  = src + __ldg(ts.d_off + pos);
            sl = __ldg(ts.d_len + pos);
            uint32_t i = 1u, e = (sl > 0u) ? (sl - 1u) : 0u;
            uint32_t dl = 0u;
            while (i < e) {
                if (s[i] == '\\') { i++; decode_escape_char(s, i, e); } else i++;
                dl++;
            }
            dec_len = dl + 1u;
        }
        uint32_t pfx = dec_len;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            uint32_t v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, is_str);
        uint32_t emask = __ballot_sync(0xFFFFFFFFu, is_str || is_zero);
        if (is_str) {
            uint32_t my_ro   = base_ro + ro_cur + (pfx - dec_len);
            uint32_t my_rel  = base_rel + rel_cur + __popc(smask & below);
            uint32_t my_elem = elem_cur + __popc(emask & below);
            uint32_t i = 1u, e = (sl > 0u) ? (sl - 1u) : 0u;
            uint32_t w = 0u;
            while (i < e) {
                int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                if (my_ro + w < env.rodata_cap) env.rodata[my_ro + w] = (uint8_t)ch;
                w++;
            }
            if (my_ro + w < env.rodata_cap) env.rodata[my_ro + w] = 0;
            if (my_rel < env.max_data_relocs) {
                env.data_relocs[my_rel] = {doff + my_elem * 8u, my_ro, 0, R_X86_64_64, REL_RODATA, vsec, 0};
            }
        }
        ro_cur   += __shfl_sync(0xFFFFFFFFu, pfx, 31);
        rel_cur  += __popc(smask);
        elem_cur += __popc(emask);
    }
    if (lane == 0) { ws.out_ok = 1u; ws.out_count = total_elems; }
}

// 32-Lane Warp-Parallel Incomplete-Array Element Counter (`CMD = 8`)!
// Counts exact element count of BOTH flat arrays `T arr[] = { e0, e1, ... };` AND positional braced arrays `{ { ... }, { ... } };` (hqxvlc.c!) in <1 cycle/tok!
static __device__ __noinline__ void warp_exec_count_flat_array(
    const TokenStreamSoA& ts, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    const uint8_t* kinds = ts.d_kind;
    if (rbrace <= lbrace + 1u) {
        if (lane == 0) { ws.out_ok = 1u; ws.out_count = 1u; }
        return;
    }
    if (__ldg(kinds + lbrace + 1u) == TK_LBRACE && ts.d_depth) {
        int32_t d1 = __ldg(ts.d_depth + lbrace) + 1;
        uint32_t elems = 0u;
        uint32_t ok = 1u;
        for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int32_t d  = in_r ? __ldg(ts.d_depth + pos) : 0;
            bool bad = in_r && (d < d1 || (d == d1 && k0 != TK_LBRACE && k0 != TK_COMMA));
            if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
            elems += __popc(__ballot_sync(0xFFFFFFFFu, in_r && d == d1 && k0 == TK_LBRACE));
        }
        if (lane == 0) {
            ws.out_ok    = (ok && elems > 0u) ? 1u : 0u;
            ws.out_count = elems ? elems : 1u;
        }
        return;
    }
    int cur_pd = 0;
    uint32_t commas = 0u;
    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool in_r = (pos < rbrace);
        uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
        int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
        int pfx = delta;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
            if ((int)lane >= off) pfx += v;
        }
        int pd = cur_pd + pfx;
        bool bad = in_r && (pd < 0 || k0 == TK_LBRACE || k0 == TK_RBRACE ||
                            (pd == 0 && (k0 == TK_LBRACK || k0 == TK_RBRACK || k0 == TK_ASSIGN)));
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
        commas += __popc(__ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA));
        cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
    }
    if (cur_pd != 0) ok = 0u;
    if (lane == 0) {
        uint8_t last_k = __ldg(kinds + rbrace - 1u);
        uint32_t cnt = commas + ((last_k == TK_COMMA) ? 0u : 1u);
        ws.out_ok    = ok;
        ws.out_count = cnt ? cnt : 1u;
    }
}

// 32-Lane Warp-Parallel Designated Flat Array Initializer (`{ [idx_expr] = val_expr, ... }`)!
// Crushes Linux `inat_escape_table_2_1`, `x86_cap_flags`, `sdev_bflags_name`, `sof_timestamping_names` (~32x faster!)
// submode: 0 = int/enum scalar (`ws.p4=esz, ws.p5=ekind`), 1 = `char*` string ptr, 2 = `char[N]` string array (`ws.p4=esz`)
static __device__ __noinline__ void warp_exec_designated_flat_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane,
    uint32_t submode, DeferredFuncDecl* all_deferred = nullptr)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t* kinds = ts.d_kind;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    // Pass 0: quick 32-lane sanity check (no nested braces or GNU range `...` designators!)
    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_ELLIPSIS);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) {
        if (lane == 0) ws.out_ok = 0u;
        return;
    }

    uint32_t p = lbrace + 1u;
    while (p < rbrace && ok) {
        uint32_t batch_n = 0u;
        uint32_t cur_es  = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN || k0 == TK_LBRACK) ? 1 :
                                ((k0 == TK_RPAREN || k0 == TK_RBRACK) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (cpos > cur_es) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                        batch_n++;
                    }
                    cur_es = cpos + 1u;
                    if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok || batch_n == 0u) break;
        __syncwarp();

        // All 32 lanes IN PARALLEL evaluate `[idx_expr] = val_expr`!
        bool lane_ok = true;
        uint32_t my_idx = UINT32_MAX;
        uint32_t my_vs = 0u, my_ee = 0u;
        int64_t my_val = 0;
        if (lane < batch_n) {
            uint32_t es = ws.elem_s[lane];
            uint32_t ee = ws.elem_e[lane];
            my_ee = ee;
            if (es >= ee || __ldg(kinds + es) != TK_LBRACK) {
                lane_ok = false;
            } else {
                uint32_t q = es + 1u;
                int brd = 1;
                while (q < ee && brd > 0) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LBRACK) brd++;
                    else if (qk == TK_RBRACK) brd--;
                    if (brd > 0) q++;
                }
                if (brd != 0 || q + 2u >= ee || __ldg(kinds + q + 1u) != TK_ASSIGN) {
                    lane_ok = false;
                } else {
                    DeclScratchHdr dsh{};
                    dsh.deferred_arr = all_deferred;
                    dsh.is_hdr_only  = 1u;
                    TokCursor ic{&ts, es + 1u, q, all_deferred ? &dsh : nullptr};
                    ConstEval icev{ic, env, 1, nullptr};
                    int64_t iv = 0;
                    if (!icev.try_fast_eval_int_const(iv, false) || ic.pos != q) {
                        ic.pos = es + 1u;
                        iv = icev.eval_cond();
                        if (ic.pos != q) lane_ok = false;
                    }
                    if (lane_ok && (iv < 0 || iv >= 1000000LL)) lane_ok = false;
                    if (lane_ok) {
                        my_idx = (uint32_t)iv;
                        my_vs  = q + 2u;
                        if (submode == 0u) {
                            TokCursor vc{&ts, my_vs, ee, all_deferred ? &dsh : nullptr};
                            ConstEval vcev{vc, env, 1, nullptr};
                            if (!vcev.try_fast_eval_int_const(my_val, false) || vc.pos != ee) {
                                vc.pos = my_vs;
                                vcev.failed = false;
                                my_val = vcev.eval_cond();
                                if (vc.pos != ee || vcev.failed) lane_ok = false;
                            }
                        } else {
                            // Verify every token in [my_vs, ee) is TK_STR (or single 0 for char* NULL)!
                            uint8_t vk0 = __ldg(kinds + my_vs);
                            if (vk0 == TK_STR) {
                                for (uint32_t tp = my_vs + 1u; tp < ee; tp++) {
                                    if (__ldg(kinds + tp) != TK_STR) { lane_ok = false; break; }
                                }
                            } else if (!(submode == 1u && my_vs + 1u == ee && vk0 == TK_INT && __ldg(ts.d_val + my_vs) == 0ULL)) {
                                lane_ok = false;
                            }
                        }
                    }
                }
            }
            ws.fb_ntok[lane] = my_idx;
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
        __syncwarp();
        // Check intra-batch duplicate index (preserves C99 last-write-wins!)
        bool has_dup = false;
        if (lane < batch_n) {
            for (uint32_t j = 0; j < lane; j++) {
                if (ws.fb_ntok[j] == my_idx) { has_dup = true; break; }
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, has_dup) != 0u) { ok = 0u; break; }

        // Commit writes IN PARALLEL across all 32 lanes!
        if (lane < batch_n && my_idx < alen) {
            if (submode == 0u) {
                warp_store_numeric_val(dbase, dcap, doff + my_idx * esz, ekind, esz, false, (uint64_t)my_val, false);
            } else if (submode == 2u) {
                // `char[N]` inline string copy
                uint32_t eoff = doff + my_idx * esz;
                uint32_t w = 0u;
                for (uint32_t tp = my_vs; tp < my_ee; tp++) {
                    const char* s = ts.d_src + __ldg(ts.d_off + tp);
                    uint32_t l = __ldg(ts.d_len + tp);
                    uint32_t i = (__ldg(ts.d_flags + tp) & TF_WIDE) ? 2u : 1u;
                    uint32_t e = (l > 0u) ? (l - 1u) : 0u;
                    while (i < e) {
                        int ch = (s[i] == '\\') ? (i++, decode_escape_char(s, i, e)) : (unsigned char)s[i++];
                        if (w < esz && eoff + w < dcap) dbase[eoff + w] = (uint8_t)ch;
                        w++;
                    }
                }
            } else if (__ldg(kinds + my_vs) == TK_STR) {
                // `char*` rodata string + REL_RODATA reloc
                TokCursor sc{&ts, my_vs, my_ee, nullptr};
                uint32_t slen = 0u;
                uint32_t ro_off = emit_string_to_rodata(sc, env, slen);
                uint32_t ridx = atomicAdd(&env.num_data_relocs, 1u);
                if (ridx < env.max_data_relocs) {
                    env.data_relocs[ridx] = {doff + my_idx * 8u, ro_off, 0, R_X86_64_64, REL_RODATA, vsec, 0};
                }
            }
        }
        __syncwarp();
    }
    if (lane == 0) ws.out_ok = ok;
}

// 32-Lane Warp-Parallel Cast/Paren-Wrapped Float Array Initializer (`mode = 14`)!
// Crushes FFmpeg `aacsbr.c` `sbr_qmf_window_us[] = { ((float)(-0.00055f)), ... }` (6.2 ms -> 0.1 ms)!
static __device__ __noinline__ void warp_exec_float_expr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint32_t esz    = ws.p4;
    uint8_t  ekind  = (uint8_t)ws.p5;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    uint8_t* dbase = env.data;
    uint32_t dcap  = env.data_cap;

    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_LBRACK || __ldg(kinds + pos) == TK_ASSIGN);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) { if (lane == 0) ws.out_ok = 0u; return; }

    uint32_t p = lbrace + 1u;
    uint32_t idx = 0u;
    while (p < rbrace && ok) {
        uint32_t batch_n = 0u;
        uint32_t cur_es  = p;
        int cur_pd = 0;
        while (p < rbrace && batch_n < 32u) {
            uint32_t pos = p + lane;
            bool in_r = (pos < rbrace);
            uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
            int delta = in_r ? ((k0 == TK_LPAREN) ? 1 : ((k0 == TK_RPAREN) ? -1 : 0)) : 0;
            int pfx = delta;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                if ((int)lane >= off) pfx += v;
            }
            int pd = cur_pd + pfx;
            if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
            uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
            uint32_t adv = 32u;
            if (cmask != 0u) {
                uint32_t rem = cmask;
                while (rem != 0u && batch_n < 32u) {
                    int b = __ffs(rem) - 1;
                    rem &= rem - 1u;
                    uint32_t cpos = p + (uint32_t)b;
                    if (cpos > cur_es) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                        batch_n++;
                    }
                    cur_es = cpos + 1u;
                    if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                }
            }
            if (batch_n < 32u) {
                cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                p += 32u;
                if (p >= rbrace) {
                    if (cur_es < rbrace) {
                        if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                        batch_n++;
                    }
                    p = rbrace;
                }
            } else {
                p += adv;
            }
        }
        if (!ok || batch_n == 0u) break;
        __syncwarp();

        bool lane_ok = true;
        uint64_t raw = 0ULL;
        if (lane < batch_n) {
            uint32_t s = ws.elem_s[lane], e = ws.elem_e[lane];
            double   vstk[8] = {};
            uint8_t  ostk[8] = {}; // TK_LPAREN, TK_PLUS/TK_MINUS/TK_STAR/TK_SLASH, unary 0x80|TK_MINUS/TK_PLUS/TK_FLOAT_KW
            int vsp = 0, osp = 0;
            bool expect_val = true;
            auto fprec = [](uint8_t o) -> int {
                if (o & 0x80u) return 3;
                if (o == TK_STAR || o == TK_SLASH) return 2;
                if (o == TK_PLUS || o == TK_MINUS) return 1;
                return 0;
            };
            auto fapply = [&]() -> bool {
                if (osp <= 0) return false;
                uint8_t o = ostk[--osp];
                if (o & 0x80u) {
                    if (vsp < 1) return false;
                    uint8_t uo = o & 0x7Fu;
                    if (uo == TK_MINUS) vstk[vsp - 1] = -vstk[vsp - 1];
                    else if (uo == TK_FLOAT_KW) vstk[vsp - 1] = (double)(float)vstk[vsp - 1];
                    return true;
                }
                if (vsp < 2) return false;
                double b = vstk[--vsp];
                double a = vstk[vsp - 1];
                if (o == TK_PLUS) vstk[vsp - 1] = a + b;
                else if (o == TK_MINUS) vstk[vsp - 1] = a - b;
                else if (o == TK_STAR) vstk[vsp - 1] = a * b;
                else if (o == TK_SLASH) { if (b == 0.0) return false; vstk[vsp - 1] = a / b; }
                else return false;
                return true;
            };
            uint32_t q = s;
            while (q < e && lane_ok) {
                uint8_t k = __ldg(kinds + q);
                if (expect_val) {
                    if (k == TK_FLOAT || k == TK_INT) {
                        if (vsp >= 8) { lane_ok = false; break; }
                        double dv = 0.0;
                        uint64_t tv = __ldg(tvals + q);
                        if (k == TK_FLOAT) memcpy(&dv, &tv, 8);
                        else dv = (double)(int64_t)tv;
                        vstk[vsp++] = dv;
                        expect_val = false;
                        q++;
                    } else if (k == TK_MINUS || k == TK_PLUS) {
                        if (osp >= 8) { lane_ok = false; break; }
                        ostk[osp++] = (uint8_t)(k | 0x80u);
                        q++;
                    } else if (k == TK_LPAREN) {
                        // Check `(float)` / `(double)` cast vs grouping `(`
                        uint32_t c = q + 1u;
                        while (c < e && (__ldg(kinds + c) == TK_CONST || __ldg(kinds + c) == TK_VOLATILE)) c++;
                        uint8_t ck = (c < e) ? __ldg(kinds + c) : TK_EOF;
                        if ((ck == TK_FLOAT_KW || ck == TK_DOUBLE || ck == TK_FLOAT32 || ck == TK_FLOAT64) &&
                            c + 1u < e && __ldg(kinds + c + 1u) == TK_RPAREN) {
                            if (ck == TK_FLOAT_KW || ck == TK_FLOAT32) {
                                if (osp >= 8) { lane_ok = false; break; }
                                ostk[osp++] = (uint8_t)(TK_FLOAT_KW | 0x80u);
                            }
                            q = c + 2u;
                        } else {
                            if (osp >= 8) { lane_ok = false; break; }
                            ostk[osp++] = TK_LPAREN;
                            q++;
                        }
                    } else {
                        lane_ok = false;
                    }
                } else {
                    if (k == TK_RPAREN) {
                        while (osp > 0 && ostk[osp - 1] != TK_LPAREN) {
                            if (!fapply()) { lane_ok = false; break; }
                        }
                        if (!lane_ok || osp == 0) { lane_ok = false; break; }
                        osp--;
                        q++;
                    } else {
                        int pr = fprec(k);
                        if (pr == 0) { lane_ok = false; break; }
                        while (osp > 0 && ostk[osp - 1] != TK_LPAREN && fprec(ostk[osp - 1]) >= pr) {
                            if (!fapply()) { lane_ok = false; break; }
                        }
                        if (!lane_ok || osp >= 8) { lane_ok = false; break; }
                        ostk[osp++] = k;
                        expect_val = true;
                        q++;
                    }
                }
            }
            if (lane_ok && !expect_val) {
                while (osp > 0) {
                    if (ostk[osp - 1] == TK_LPAREN || !fapply()) { lane_ok = false; break; }
                }
            } else {
                lane_ok = false;
            }
            if (lane_ok && vsp == 1) {
                double dv = vstk[0];
                memcpy(&raw, &dv, 8);
            } else {
                lane_ok = false;
            }
        }
        if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
        if (lane < batch_n && idx + lane < alen) {
            warp_store_numeric_val(dbase, dcap, doff + (idx + lane) * esz, ekind, esz, true, raw, false);
        }
        idx += batch_n;
        __syncwarp();
    }
    if (lane == 0) { ws.out_ok = ok; ws.out_count = idx; }
}

// 32-Lane Warp-Parallel Symbol/Function-Pointer Array Initializer (`mode = 13`)!
// Crushes Linux `sys_call_table[]`, `struct attribute *attrs[] = { &dev_attr_..., NULL }`, and designated `[__NR_...] = __x64_sys_...`!
// 2-pass zero-write validation + single atomicAdd for relocs -> 100% exact on fallback, 32x MLP on tu_find_sym_ro!
static __device__ __noinline__ void warp_exec_sym_ptr_array(
    const TokenStreamSoA& ts, TuEnv& env, WarpDeclSmem& ws, uint32_t lane)
{
    uint32_t lbrace = ws.p0;
    uint32_t rbrace = ws.p1;
    uint32_t doff   = ws.p2;
    uint32_t alen   = ws.p3;
    uint8_t  vsec   = ws.st_vsec;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;

    uint32_t ok = 1u;
    for (uint32_t p = lbrace + 1u; p < rbrace; p += 32u) {
        uint32_t pos = p + lane;
        bool bad = (pos < rbrace) &&
                   (__ldg(kinds + pos) == TK_LBRACE || __ldg(kinds + pos) == TK_RBRACE ||
                    __ldg(kinds + pos) == TK_ELLIPSIS);
        if (__ballot_sync(0xFFFFFFFFu, bad) != 0u) { ok = 0u; break; }
    }
    if (!ok) {
        if (lane == 0) ws.out_ok = 0u;
        return;
    }

    auto parse_ptr_elem = [&](uint32_t vs, uint32_t ee, int32_t& out_sid) -> bool {
        out_sid = -1;
        // Strip outer matching parens `( ... )` and leading `( [const] void * )` casts
        for (int it = 0; it < 6 && vs < ee; it++) {
            if (__ldg(kinds + vs) == TK_LPAREN && __ldg(kinds + ee - 1u) == TK_RPAREN) {
                int pd = 0; bool enc = true;
                for (uint32_t q = vs; q < ee - 1u; q++) {
                    uint8_t qk = __ldg(kinds + q);
                    if (qk == TK_LPAREN) pd++;
                    else if (qk == TK_RPAREN) { pd--; if (pd == 0) { enc = false; break; } }
                }
                if (enc) { vs++; ee--; continue; }
            }
            if (__ldg(kinds + vs) == TK_LPAREN) {
                uint32_t q = vs + 1u;
                while (q < ee && (__ldg(kinds + q) == TK_CONST || __ldg(kinds + q) == TK_VOLATILE)) q++;
                if (q + 2u < ee && __ldg(kinds + q) == TK_VOID && __ldg(kinds + q + 1u) == TK_STAR) {
                    q += 2u;
                    while (q < ee && (__ldg(kinds + q) == TK_CONST || __ldg(kinds + q) == TK_VOLATILE)) q++;
                    if (q < ee && __ldg(kinds + q) == TK_RPAREN) { vs = q + 1u; continue; }
                }
            }
            break;
        }
        if (vs >= ee) return false;
        uint8_t k0 = __ldg(kinds + vs);
        if (vs + 1u == ee && k0 == TK_INT && __ldg(tvals + vs) == 0ULL) return true; // NULL
        if (k0 == TK_AMP) { vs++; if (vs >= ee) return false; k0 = __ldg(kinds + vs); }
        if (vs + 1u == ee && k0 == TK_IDENT) {
            int32_t sid = tu_find_sym_ro(env, src, env.sym_hash, __ldg(tvals + vs),
                                         src + __ldg(ts.d_off + vs), __ldg(ts.d_len + vs));
            if (sid >= 0 && (env.syms[sid].kind == SYM_VAR || env.syms[sid].kind == SYM_FUNC)) {
                out_sid = sid;
                return true;
            }
        }
        return false;
    };

    uint32_t total_relocs = 0u;
    uint32_t base_rel = 0u;
    uint32_t below = (1u << lane) - 1u;

    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            if (!ok) {
                if (lane == 0) ws.out_ok = 0u;
                return;
            }
            if (total_relocs == 0u) {
                if (lane == 0) ws.out_ok = 1u;
                return;
            }
            if (lane == 0) {
                base_rel = env.single_threaded
                           ? (env.num_data_relocs += total_relocs, env.num_data_relocs - total_relocs)
                           : atomicAdd(&env.num_data_relocs, total_relocs);
            }
            base_rel = __shfl_sync(0xFFFFFFFFu, base_rel, 0);
        }

        uint32_t p = lbrace + 1u;
        uint32_t cur_idx = 0u;
        int64_t  max_seen_idx = -1;
        uint32_t rel_cur = 0u;

        while (p < rbrace && ok) {
            uint32_t batch_n = 0u;
            uint32_t cur_es  = p;
            int cur_pd = 0;
            while (p < rbrace && batch_n < 32u) {
                uint32_t pos = p + lane;
                bool in_r = (pos < rbrace);
                uint8_t k0 = in_r ? __ldg(kinds + pos) : TK_EOF;
                int delta = in_r ? ((k0 == TK_LPAREN || k0 == TK_LBRACK) ? 1 :
                                    ((k0 == TK_RPAREN || k0 == TK_RBRACK) ? -1 : 0)) : 0;
                int pfx = delta;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    int v = __shfl_up_sync(0xFFFFFFFFu, pfx, off);
                    if ((int)lane >= off) pfx += v;
                }
                int pd = cur_pd + pfx;
                if (__ballot_sync(0xFFFFFFFFu, in_r && pd < 0) != 0u) { ok = 0u; break; }
                uint32_t cmask = __ballot_sync(0xFFFFFFFFu, in_r && pd == 0 && k0 == TK_COMMA);
                uint32_t adv = 32u;
                if (cmask != 0u) {
                    uint32_t rem = cmask;
                    while (rem != 0u && batch_n < 32u) {
                        int b = __ffs(rem) - 1;
                        rem &= rem - 1u;
                        uint32_t cpos = p + (uint32_t)b;
                        if (cpos > cur_es) {
                            if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = cpos; }
                            batch_n++;
                        }
                        cur_es = cpos + 1u;
                        if (batch_n == 32u) { adv = (uint32_t)b + 1u; cur_pd = 0; break; }
                    }
                }
                if (batch_n < 32u) {
                    cur_pd = __shfl_sync(0xFFFFFFFFu, pd, 31);
                    p += 32u;
                    if (p >= rbrace) {
                        if (cur_es < rbrace) {
                            if (lane == 0) { ws.elem_s[batch_n] = cur_es; ws.elem_e[batch_n] = rbrace; }
                            batch_n++;
                        }
                        p = rbrace;
                    }
                } else {
                    p += adv;
                }
            }
            if (!ok || batch_n == 0u) break;
            __syncwarp();

            bool lane_ok = true;
            uint32_t my_desig = UINT32_MAX;
            int32_t  my_sid   = -1;
            if (lane < batch_n) {
                uint32_t es = ws.elem_s[lane];
                uint32_t ee = ws.elem_e[lane];
                uint32_t vs = es;
                if (es < ee && __ldg(kinds + es) == TK_LBRACK) {
                    uint32_t q = es + 1u;
                    int brd = 1;
                    while (q < ee && brd > 0) {
                        uint8_t qk = __ldg(kinds + q);
                        if (qk == TK_LBRACK) brd++;
                        else if (qk == TK_RBRACK) brd--;
                        if (brd > 0) q++;
                    }
                    if (brd != 0 || q + 2u >= ee || __ldg(kinds + q + 1u) != TK_ASSIGN) {
                        lane_ok = false;
                    } else {
                        int64_t iv = 0;
                        if (!try_eval_simple_int_expr_dev(ts, env, es + 1u, q, iv) || iv < 0 || iv >= 1000000LL) {
                            lane_ok = false;
                        } else {
                            my_desig = (uint32_t)iv;
                            vs = q + 2u;
                        }
                    }
                }
                if (lane_ok) {
                    if (!parse_ptr_elem(vs, ee, my_sid)) lane_ok = false;
                }
                ws.fb_ntok[lane] = my_desig;
            }
            if (__ballot_sync(0xFFFFFFFFu, !lane_ok) != 0u) { ok = 0u; break; }
            __syncwarp();

            // Resolve exact sequential/designated element indices + enforce strictly increasing indices (zero dup relocs!)
            uint32_t idx_ok = 1u;
            if (lane == 0) {
                uint32_t ci = cur_idx;
                for (uint32_t j = 0u; j < batch_n; j++) {
                    if (ws.fb_ntok[j] != UINT32_MAX) ci = ws.fb_ntok[j];
                    if ((int64_t)ci <= max_seen_idx) { idx_ok = 0u; break; }
                    max_seen_idx = (int64_t)ci;
                    ws.fb_ntok[j] = ci;
                    ci++;
                }
                cur_idx = ci;
            }
            if (!__shfl_sync(0xFFFFFFFFu, idx_ok, 0)) { ok = 0u; break; }
            __syncwarp();

            uint32_t my_idx = (lane < batch_n) ? ws.fb_ntok[lane] : UINT32_MAX;
            bool emit_rel = (lane < batch_n) && (my_sid >= 0) && (my_idx < alen);
            uint32_t rmask = __ballot_sync(0xFFFFFFFFu, emit_rel);
            if (pass == 0) {
                total_relocs += __popc(rmask);
            } else if (emit_rel) {
                uint32_t my_rel = base_rel + rel_cur + __popc(rmask & below);
                if (my_rel < env.max_data_relocs) {
                    env.data_relocs[my_rel] = {doff + my_idx * 8u, (uint32_t)my_sid, 0, R_X86_64_64, REL_SYM, vsec, 0};
                }
                if (!(env.syms[my_sid].is_referenced & 1u)) env.syms[my_sid].is_referenced |= 1u;
            }
            rel_cur += __popc(rmask);
            __syncwarp();
        }
    }
    if (lane == 0) ws.out_ok = ok;
}

// Phase 3B-Init Warp Executor: executes ONE DeferredGlobalInit using all 32 lanes (called across ALL 82 SMs in parallel!)
// Requires: env.single_threaded == 0, env.sym_hash_ro == 1, env.hot_cache == nullptr, Phase 3B-Struct & 3B-Func COMPLETE!
static __device__ __noinline__ void run_deferred_global_init_warp(
    const TokenStreamSoA& ts,
    const DeferredGlobalInit& di,
    TuEnv& env,
    WarpDeclSmem& ws,
    uint32_t lane,
    DeferredFuncDecl* all_deferred = nullptr,
    uint32_t* out_mode_fb = nullptr)
{
    DeclScratchHdr dsh{};
    dsh.deferred_arr = all_deferred;
    dsh.is_hdr_only  = 1u;
    void* dsh_ptr = all_deferred ? (void*)&dsh : nullptr;
    const TypeRec& vt = env.types[di.decl_tid];
    // Multi-warp pre-validated positional braced-array slice (pad[0] == 1): run 32-lane general braced array directly!
    if (di.pad[0] == 1u && vt.kind == TY_ARRAY) {
        const TypeRec& et = env.types[vt.base];
        if (lane == 0) {
            ws.p0 = di.lbrace; ws.p1 = di.rbrace; ws.p2 = di.doff;
            ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
            ws.p4 = et.size; ws.p5 = vt.base;
            ws.st_vsec = di.vsec; ws.st_al = di.al;
            ws.out_ok = 0u; ws.out_count = 0u;
        }
        __syncwarp();
        warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred, true);
        if (lane == 0 && out_mode_fb) *out_mode_fb = (6u << 8) | 0u;
        __syncwarp();
        if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace; }
        __syncwarp();
        warp_exec_ref_scan(ts, env, ws, lane);
        return;
    }
    if (vt.kind == TY_ARRAY) {
        const TypeRec& et = env.types[vt.base];
        uint32_t mode = 0u; // 1=flat_num, 2=flat_struct_nd, 6=general_braced, 7=str_ptr
        if (lane == 0) {
            ws.p0 = di.lbrace; ws.p1 = di.rbrace; ws.p2 = di.doff;
            ws.p3 = vt.is_complete ? vt.array_len : UINT32_MAX;
            ws.st_vsec = di.vsec; ws.st_al = di.al;
            ws.out_ok = 0u; ws.out_count = 0u;
            if ((ty_is_int(et) || ty_is_float(et)) &&
                (et.size == 1 || et.size == 2 || et.size == 4 || et.size == 8 || et.size == 16)) {
                mode = 1u; ws.p4 = et.size; ws.p5 = et.kind;
            } else if (et.kind == TY_PTR &&
                       (env.types[et.base].kind == TY_I8 || env.types[et.base].kind == TY_U8)) {
                mode = 7u; ws.p4 = 8u; ws.p5 = 0u;
            } else if (et.kind == TY_PTR) {
                mode = 13u; ws.p4 = 8u; ws.p5 = 0u;
            } else if (et.kind == TY_STRUCT && et.members_count > 0 && et.members_count <= 8) {
                bool f_ok = true;
                for (uint32_t k = 0; k < et.members_count; k++) {
                    const FieldRec& f = env.fields[et.members_start + k];
                    const TypeRec& ft = env.types[f.type_id];
                    if (f.is_anon || f.name_len == 0 || f.bit_width > 0 || (!ty_is_int(ft) && !ty_is_float(ft)) || ft.size == 0 || ft.size > 8) {
                        f_ok = false; break;
                    }
                    ws.foff[k] = f.offset; ws.fkind[k] = ft.kind; ws.fsz[k] = (uint8_t)ft.size;
                }
                if (f_ok) { mode = 2u; ws.is_2d = 0; ws.nfields = et.members_count; ws.p4 = et.size; ws.p5 = 0; }
            } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                const TypeRec& st = env.types[et.base];
                if ((ty_is_int(st) || ty_is_float(st)) &&
                    (st.size == 1 || st.size == 2 || st.size == 4 || st.size == 8)) {
                    mode = 2u; ws.is_2d = 1; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st.size;
                    ws.p4 = et.size; ws.p5 = st.kind;
                } else if (st.kind == TY_ARRAY && st.is_complete && st.array_len > 0) {
                    const TypeRec& st3 = env.types[st.base];
                    if ((ty_is_int(st3) || ty_is_float(st3)) &&
                        (st3.size == 1 || st3.size == 2 || st3.size == 4 || st3.size == 8)) {
                        mode = 2u; ws.is_2d = 2; ws.d1_len = et.array_len; ws.nfields = st.array_len;
                        ws.fsz[0] = (uint8_t)st3.size; ws.p4 = et.size; ws.p5 = st3.kind;
                    }
                }
            }
            if (mode == 0u && et.size > 0) {
                uint8_t fk1 = __ldg(ts.d_kind + di.lbrace + 1u);
                if (fk1 == TK_LBRACE || fk1 == TK_LBRACK) {
                    mode = 6u; ws.p4 = et.size; ws.p5 = vt.base;
                }
            }
            ws.cmd = mode;
        }
        __syncwarp();
        mode = ws.cmd;
        uint32_t actual_mode = mode;
        bool done = false;
        bool need_ref = false;

        if (mode == 1u) {
            warp_exec_flat_numeric(ts, env, ws, lane);
            __syncwarp();
            if (ws.out_ok) done = true;
            else if (ty_is_float(et) && (et.size == 4 || et.size == 8)) {
                actual_mode = 14u;
                warp_exec_float_expr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            } else if (ty_is_int(et) && et.size > 0 && et.size <= 8) {
                uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
                if (fk1 == TK_LBRACK) {
                    actual_mode = 10u;
                    warp_exec_designated_flat_array(ts, env, ws, lane, 0u, all_deferred);
                } else {
                    actual_mode = 3u;
                    warp_exec_int_expr_array(ts, env, ws, nullptr, lane, true, all_deferred);
                }
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            }
        } else if (mode == 7u) {
            uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
            if (fk1 == TK_LBRACK) {
                actual_mode = 11u;
                warp_exec_designated_flat_array(ts, env, ws, lane, 1u, all_deferred);
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            } else {
                warp_exec_str_ptr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            }
            if (!done) {
                actual_mode = 13u;
                warp_exec_sym_ptr_array(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) done = true;
            }
        } else if (mode == 13u) {
            warp_exec_sym_ptr_array(ts, env, ws, lane);
            __syncwarp();
            if (ws.out_ok) done = true;
        } else if (mode == 2u) {
            uint8_t fk1 = (di.lbrace + 1u < di.rbrace) ? __ldg(ts.d_kind + di.lbrace + 1u) : TK_EOF;
            if (fk1 == TK_LBRACK && et.kind == TY_ARRAY && et.is_complete &&
                (env.types[et.base].kind == TY_I8 || env.types[et.base].kind == TY_U8)) {
                actual_mode = 12u;
                warp_exec_designated_flat_array(ts, env, ws, lane, 2u, all_deferred);
                __syncwarp();
                if (ws.out_ok) { done = true; need_ref = true; }
            } else {
                warp_exec_flat_struct_or_2d(ts, env, ws, lane);
                __syncwarp();
                if (ws.out_ok) {
                    done = true;
                } else if (et.size > 0 && (fk1 == TK_LBRACE || fk1 == TK_LBRACK)) {
                    actual_mode = 6u;
                    if (lane == 0) { ws.p4 = et.size; ws.p5 = vt.base; ws.out_ok = 0u; }
                    __syncwarp();
                    warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred);
                    __syncwarp();
                    if (ws.out_ok) { done = true; need_ref = true; }
                }
            }
        } else if (mode == 6u) {
            warp_exec_general_braced_array(ts, env, ws, nullptr, lane, true, all_deferred);
            __syncwarp();
            if (ws.out_ok) { done = true; need_ref = true; }
        }

        if (!done) {
            if (lane == 0) {
                TokCursor ec{&ts, di.lbrace, di.rbrace + 1u, dsh_ptr};
                emit_global_init(ec, env, di.doff, di.decl_tid, 0, di.vsec);
            }
            need_ref = true;
        }
        if (lane == 0 && out_mode_fb) *out_mode_fb = (actual_mode << 8) | (done ? 0u : 1u);
        __syncwarp();
        if (need_ref) {
            if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u; }
            __syncwarp();
            warp_exec_ref_scan(ts, env, ws, lane);
        }
        return;
    }

    // TY_STRUCT: unwrap giant array fields with 32-lane warp fast-paths (e.g. twinvqdec.c `tab` 195K tokens!)
    if (vt.kind == TY_STRUCT && vt.members_count > 0) {
        if (lane == 0) {
            ws.st_doff = di.doff; ws.st_decl_tid = di.decl_tid; ws.st_vsec = di.vsec;
            ws.st_lbrace = di.lbrace; ws.st_rbrace = di.rbrace;
            ws.gs_fidx = 0u; ws.gs_nfields = vt.members_count; ws.gs_fstart = vt.members_start;
            ws.gs_end_rb = di.rbrace; ws.gs_pure_lit = 1u;
            ws.p0 = di.lbrace + 1u; // cursor pos
            ws.cmd = 0u;
        }
        __syncwarp();
        TokCursor cur{&ts, di.lbrace + 1u, di.rbrace + 1u, dsh_ptr};
        while (true) {
            if (lane == 0) {
                ws.cmd = 0u;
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
                                cur.pos = ws.gs_end_rb;
                                break;
                            }
                        } else {
                            ws.gs_pure_lit = 0u;
                            cur.pos = ws.st_lbrace;
                            emit_global_init(cur, env, ws.st_doff, ws.st_decl_tid, 0, ws.st_vsec);
                            cur.pos = ws.gs_end_rb;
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
                            ws.cmd = 1u; ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                            ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                            ws.p4 = et.size; ws.p5 = et.kind;
                            ws.out_ok = 0u; ws.out_count = 0u;
                            break;
                        } else if (et.kind == TY_ARRAY && et.is_complete && et.array_len > 0) {
                            const TypeRec& st2 = env.types[et.base];
                            if ((ty_is_int(st2) || ty_is_float(st2)) &&
                                (st2.size == 1 || st2.size == 2 || st2.size == 4 || st2.size == 8)) {
                                ws.gs_cur_lb = flb; ws.gs_cur_rb = frb;
                                ws.gs_cur_foff = ws.st_doff + f.offset; ws.gs_cur_ftid = f.type_id;
                                ws.cmd = 2u; ws.is_2d = 1u; ws.nfields = et.array_len; ws.fsz[0] = (uint8_t)st2.size;
                                ws.p0 = flb; ws.p1 = frb; ws.p2 = ws.gs_cur_foff;
                                ws.p3 = ft.is_complete ? ft.array_len : UINT32_MAX;
                                ws.p4 = et.size; ws.p5 = st2.kind;
                                ws.out_ok = 0u; ws.out_count = 0u;
                                break;
                            }
                        }
                    }
                    ws.gs_pure_lit = 0u;
                    emit_global_init(cur, env, ws.st_doff + f.offset, f.type_id, 1, ws.st_vsec);
                    ws.gs_fidx++;
                    if (!cur.match(TK_COMMA)) break;
                }
            }
            __syncwarp();
            uint32_t scmd = ws.cmd;
            if (scmd == 0u) break;
            if (scmd == 1u)      warp_exec_flat_numeric(ts, env, ws, lane);
            else if (scmd == 2u) warp_exec_flat_struct_or_2d(ts, env, ws, lane);
            __syncwarp();
            if (lane == 0) {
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
        }
        if (lane == 0 && out_mode_fb) *out_mode_fb = (8u << 8) | (ws.gs_pure_lit ? 0u : 1u);
        __syncwarp();
        if (!ws.gs_pure_lit) {
            if (lane == 0) { ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u; }
            __syncwarp();
            warp_exec_ref_scan(ts, env, ws, lane);
        }
        return;
    }

    // Generic fallback
    if (lane == 0) {
        TokCursor ec{&ts, di.lbrace, di.rbrace + 1u, dsh_ptr};
        emit_global_init(ec, env, di.doff, di.decl_tid, 0, di.vsec);
        ws.p0 = di.lbrace; ws.p1 = di.rbrace + 1u;
        if (out_mode_fb) *out_mode_fb = (9u << 8) | 1u;
    }
    __syncwarp();
    warp_exec_ref_scan(ts, env, ws, lane);
}

// 32-Lane Batched Warp-Parallel Function Registration (32x MLP on tu_find_sym + SymRec + FuncJob + DeferredFuncDecl!)
// Called INLINE from warp_exec_scan_batch (zero return to caller, zero register spills!)
