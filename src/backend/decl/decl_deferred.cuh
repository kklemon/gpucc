#pragma once
#include "backend/shared/global_init.cuh"

// Phase 3B-Struct Tier 1 FAST PATH (Ultra-Lean, Zero-__noinline__, REG<=51, STACK=0, 8 blocks/SM = 256 thr/SM!)
// Captures ~75% of all C structs (<=12 simple fields, comma multi-decls, literal bitfields, 1D arrays)
// in ~1.5ms/wave with ZERO warp divergence; misses compact to Tier-1B (`run_deferred_struct_parse_fast2_dev`)!
__device__ inline bool run_deferred_struct_parse_fast_dev(
    const TokenStreamSoA& ts,
    DeferredStructDef& def,
    TuEnv& env,
    FieldRec* fbuf,
    uint32_t fcap)
{
    if (def.done || def.parsed) return true;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p     = def.lbrace + 1u;
    uint32_t end_p = def.rbrace;
    uint32_t nf    = 0u;
    bool can_layout = true;

    while (p < end_p) {
        uint8_t fk = __ldg(kinds + p);
        if (fk == TK_SEMI) { p++; continue; }
        if (fk == TK_RBRACE) break;
        if (nf >= fcap) return false;

        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
        bool has_base_const = false;
        uint8_t base_td_cm = 0u;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (p < end_p) {
            uint8_t pk = __ldg(kinds + p);
            if (pk == TK_CONST) { has_base_const = true; p++; continue; }
            if (pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
            if (pk == TK_VOID) { hv = true; p++; continue; }
            if (pk == TK_BOOL) { hb = true; p++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
            if (pk == TK_SHORT) { hs = true; p++; continue; }
            if (pk == TK_INT_KW) { hi = true; p++; continue; }
            if (pk == TK_LONG) { lc++; p++; continue; }
            if (pk == TK_FLOAT_KW) { hf = true; p++; continue; }
            if (pk == TK_DOUBLE) { hd = true; p++; continue; }
            if (pk == TK_SIGNED) { hsg = true; p++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_IDENT) {
                uint8_t k2 = (p + 2u < end_p) ? __ldg(kinds + p + 2u) : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || (pk == TK_ENUM && k2 == TK_COLON) || ctid != UINT32_MAX) return false;
                uint64_t th = __ldg(tvals + p + 1u);
                uint32_t to = __ldg(ts.d_off + p + 1u);
                uint32_t tl = __ldg(ts.d_len + p + 1u);
                uint32_t ttid = 0;
                if (!tu_lookup_tag_tid(env, src, th, src + to, tl, ttid)) return false;
                ctid = ttid;
                p += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                uint64_t ih = __ldg(tvals + p);
                if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return false;
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid_cm(env, src, ih, src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid, base_td_cm)) {
                        ctid = td_tid;
                        p++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COLON) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
        uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                        hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                        hd ? (lc > 0 ? TID_F80 : TID_F64) :
                        hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                        hs ? (hu ? TID_U16 : TID_I16) :
                        (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                        hu ? TID_U32 : TID_I32;

        uint8_t spec_cm = (uint8_t)(base_td_cm | (has_base_const ? 1u : 0u));
        while (true) {
            if (nf >= fcap) return false;
            uint32_t d_s = p;
            uint32_t qtid = btid;
            bool is_ptr = false;
            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                qtid = tu_make_ptr(env, qtid);
                is_ptr = true;
                p++;
                while (p < end_p) {
                    uint8_t qk = __ldg(kinds + p);
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t nt = UINT32_MAX;
            if (p < end_p && __ldg(kinds + p) == TK_IDENT) nt = p++;
            uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            uint32_t ftid = qtid;
            uint8_t bw_enc = 0;
            if (nk == TK_COLON) {
                if (p + 2u >= end_p || __ldg(kinds + p + 1u) != TK_INT) return false;
                uint64_t bw = __ldg(tvals + p + 1u);
                if (bw > 64ULL) return false;
                if (env.diags && qtid < env.max_types) {
                    const TypeRec& qt = env.types[qtid];
                    if (!ty_is_int(qt) && qt.kind != TY_I128 && qt.kind != TY_U128) return false;
                    if (bw == 0ULL && nt != UINT32_MAX) return false;
                    uint32_t mb = (qt.kind == TY_BOOL) ? 1u : (qt.size * 8u);
                    if (mb > 0u && bw > (uint64_t)mb) return false;
                }
                bw_enc = (bw == 0ULL) ? 255u : (uint8_t)bw;
                can_layout = false;
                p += 2u;
                nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            } else if (nt == UINT32_MAX) {
                return false;
            } else if (nk == TK_LBRACK) {
                if (env.diags && qtid < env.max_types) {
                    const TypeRec& qt = env.types[qtid];
                    if (qt.kind == TY_VOID || (!qt.is_complete && !((qt.kind == TY_STRUCT || qt.kind == TY_UNION) && qt.base > 0))) return false;
                }
                if (p + 1u < end_p && __ldg(kinds + p + 1u) == TK_RBRACK) {
                    ftid = tu_make_array(env, qtid, 0u, false);
                    p += 2u;
                } else if (p + 2u < end_p && __ldg(kinds + p + 1u) == TK_INT && __ldg(kinds + p + 2u) == TK_RBRACK) {
                    uint32_t alen = (uint32_t)__ldg(tvals + p + 1u);
                    if (alen == 0u && tu_is_pedantic_err(env)) return false;
                    ftid = tu_make_array(env, qtid, alen, true);
                    p += 3u;
                } else if (p + 2u < end_p && __ldg(kinds + p + 1u) == TK_IDENT && __ldg(kinds + p + 2u) == TK_RBRACK) {
                    uint64_t eh = __ldg(tvals + p + 1u);
                    uint32_t eo = __ldg(ts.d_off + p + 1u);
                    uint32_t el = __ldg(ts.d_len + p + 1u);
                    int32_t esid = tu_find_sym_ro(env, src, env.sym_hash, eh, src + eo, el);
                    if (esid < 0 || env.syms[esid].kind != SYM_ENUMVAL || env.syms[esid].val < 0 || env.syms[esid].val > 10000000LL)
                        return false;
                    if (env.syms[esid].val == 0 && tu_is_pedantic_err(env)) return false;
                    ftid = tu_make_array(env, qtid, (uint32_t)env.syms[esid].val, true);
                    p += 3u;
                } else {
                    return false;
                }
                nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            }
            if (nk != TK_SEMI && nk != TK_COMMA) return false;

            if (can_layout && !is_ptr) {
                if (ftid == TID_VOID) {
                    can_layout = false;
                } else if (ftid >= TID_FIRST_CUSTOM) {
                    const TypeRec& ft = env.types[ftid];
                    if (ft.kind == TY_VOID) {
                        can_layout = false;
                    } else if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                        if (!ft.is_complete || ft.base != 0u) can_layout = false;
                    } else if (ft.kind == TY_ARRAY) {
                        if (!ft.is_complete) can_layout = false;
                        uint32_t bt = ft.base;
                        int cn = 0;
                        while (cn < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY) { bt = env.types[bt].base; cn++; }
                        if (bt < env.max_types) {
                            const TypeRec& btr = env.types[bt];
                            if ((btr.kind == TY_STRUCT || btr.kind == TY_UNION) && (!btr.is_complete || btr.base != 0u)) can_layout = false;
                        }
                    }
                }
            }
            FieldRec f{};
            f.type_id    = ftid;
            f.bit_width  = bw_enc;
            f.const_mask = compute_decl_const_mask(kinds, d_s, (nt != UINT32_MAX) ? nt : p, spec_cm);
            if (nt != UINT32_MAX) {
                f.name_hash = __ldg(tvals + nt);
                f.name_off  = __ldg(ts.d_off + nt);
                f.name_len  = __ldg(ts.d_len + nt);
                if (env.diags) {
                    for (uint32_t j = 0u; j < nf; j++) {
                        if (!fbuf[j].is_anon && fbuf[j].name_hash == f.name_hash && fbuf[j].name_len == f.name_len) {
                            return false;
                        }
                    }
                }
            } else if (bw_enc != 0) {
                f.is_anon = 1;
            }
            fbuf[nf++] = f;
            p++;
            if (nk == TK_SEMI) break;
        }
    }

    if (nf == 0u && tu_is_pedantic_err(env)) return false;

    if (can_layout) {
        bool is_union = (def.is_union != 0);
        bool packed   = ((def.sflags & SF_PACKED) != 0);
        uint32_t cur_off   = 0u;
        uint32_t max_align = (def.salign > 0u) ? def.salign : 1u;
        uint32_t max_size  = 0u;
        for (uint32_t i = 0; i < nf; i++) {
            const TypeRec& ft = env.types[fbuf[i].type_id];
            uint32_t fal = packed ? 1u : (ft.align ? ft.align : 1u);
            if (def.pack_align > 0u && fal > def.pack_align) fal = def.pack_align;
            uint32_t fsz = ft.size;
            if (fal > max_align) max_align = fal;
            if (is_union) {
                fbuf[i].offset = 0u;
                if (fsz > max_size) max_size = fsz;
            } else {
                cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                fbuf[i].offset = cur_off;
                cur_off += fsz;
            }
        }
        max_size = is_union ? ((max_size + max_align - 1u) & ~(max_align - 1u))
                            : ((cur_off + max_align - 1u) & ~(max_align - 1u));
        uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
        for (uint32_t i = 0; i < nf; i++) {
            if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
        }
        uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
            ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
        TypeRec& st = env.types[def.tid];
        st.members_start = (stored_nf > 0u) ? fstart : 0u;
        st.members_count = stored_nf;
        st.kind          = is_union ? TY_UNION : TY_STRUCT;
        st.is_packed     = packed ? 1 : 0;
        st.align         = (uint16_t)max_align;
        st.size          = max_size;
        st.is_complete   = 1;
        def.parsed = 1;
        def.done   = 1;
        return true;
    }

    uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
    for (uint32_t i = 0; i < nf; i++) {
        if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
    }
    uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
        ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
    TypeRec& st = env.types[def.tid];
    st.members_start = (stored_nf > 0u) ? fstart : 0u;
    st.members_count = stored_nf;
    def.parsed = 1;
    return true;
}

static __device__ __noinline__ bool eval_fast_struct_arr_dim_dev(
    const TokenStreamSoA& ts, const TuEnv& env, uint32_t lb, uint32_t rb, int64_t& out_val)
{
    return try_eval_simple_int_expr_dev(ts, env, lb, rb, out_val);
}

// Phase 3B-Struct Tier 1B FAST2 PATH (<=48 fields, fn-ptr fields, 1D/2D expr arrays, unseen tags, __int128!)
// Runs ONLY on the ~20-25% structs that missed ultra-lean Tier 1, using VRAM FieldRec[48] slices from d_decl_scratches!
__device__ inline bool run_deferred_struct_parse_fast2_dev(
    const TokenStreamSoA& ts,
    DeferredStructDef& def,
    TuEnv& env,
    FieldRec* fbuf,
    uint32_t fcap)
{
    if (def.done || def.parsed) return true;
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p     = def.lbrace + 1u;
    uint32_t end_p = def.rbrace;
    uint32_t nf    = 0u;
    bool can_layout = true;

    while (p < end_p) {
        uint8_t fk = __ldg(kinds + p);
        if (fk == TK_SEMI) { p++; continue; }
        if (fk == TK_RBRACE) break;
        if (nf >= fcap) return false;

        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false, h128 = false;
        bool has_base_const = false;
        uint8_t base_td_cm = 0u;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (p < end_p) {
            uint8_t pk = __ldg(kinds + p);
            if (pk == TK_CONST) { has_base_const = true; p++; continue; }
            if (pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_EXTENSION) { p++; continue; }
            if (pk == TK_VOID) { hv = true; p++; continue; }
            if (pk == TK_BOOL) { hb = true; p++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; p++; continue; }
            if (pk == TK_SHORT) { hs = true; p++; continue; }
            if (pk == TK_INT_KW) { hi = true; p++; continue; }
            if (pk == TK_LONG) { lc++; p++; continue; }
            if (pk == TK_INT128) { h128 = true; p++; continue; }
            if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; p++; continue; }
            if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; p++; continue; }
            if (pk == TK_FLOAT64X) { hd = true; lc = 1; p++; continue; }
            if (pk == TK_SIGNED) { hsg = true; p++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; p++; continue; }
            if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; p++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && p + 1u < end_p && __ldg(kinds + p + 1u) == TK_IDENT) {
                uint8_t k2 = (p + 2u < end_p) ? __ldg(kinds + p + 2u) : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || (pk == TK_ENUM && k2 == TK_COLON) || ctid != UINT32_MAX) return false;
                uint64_t th = __ldg(tvals + p + 1u);
                uint32_t to = __ldg(ts.d_off + p + 1u);
                uint32_t tl = __ldg(ts.d_len + p + 1u);
                uint8_t tk_k = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                ctid = tu_get_or_add_tag_tid(env, src, th, to, tl, tk_k);
                p += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                uint64_t ih = __ldg(tvals + p);
                if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return false;
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) {
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid_cm(env, src, ih, src + __ldg(ts.d_off + p), __ldg(ts.d_len + p), td_tid, base_td_cm)) {
                        ctid = td_tid;
                        p++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COLON || pk == TK_LPAREN) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && !h128 && lc == 0) return false;
        uint32_t btid = (ctid != UINT32_MAX) ? ctid :
                        hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                        hd ? (lc > 0 ? TID_F80 : TID_F64) :
                        h128 ? (hu ? TID_U128 : TID_I128) :
                        hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                        hs ? (hu ? TID_U16 : TID_I16) :
                        (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                        hu ? TID_U32 : TID_I32;

        uint8_t spec_cm = (uint8_t)(base_td_cm | (has_base_const ? 1u : 0u));
        while (true) {
            if (nf >= fcap) return false;
            uint32_t d_s = p;
            uint32_t qtid = btid;
            bool is_ptr = false;
            while (p < end_p && __ldg(kinds + p) == TK_STAR) {
                qtid = tu_make_ptr(env, qtid);
                is_ptr = true;
                p++;
                while (p < end_p) {
                    uint8_t qk = __ldg(kinds + p);
                    if (qk == TK_CONST || qk == TK_VOLATILE || qk == TK_RESTRICT) p++;
                    else break;
                }
            }
            uint32_t nt = UINT32_MAX;
            uint32_t ftid = qtid;
            uint8_t bw_enc = 0;
            uint8_t nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            if (nk == TK_LPAREN) {
                // Function-pointer field (e.g. Linux *_ops structs!): call __noinline__ zero-recursion fast parser!
                uint32_t fp_p = p;
                uint32_t fntid = 0u, fnnt = UINT32_MAX;
                if (!try_parse_fast_fnptr_field_dev(ts, env, qtid, fp_p, end_p, false, fntid, fnnt)) return false;
                p = fp_p;
                nt = fnnt;
                ftid = fntid;
                is_ptr = true;
                nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
            } else {
                if (nk == TK_IDENT) { nt = p++; nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF; }
                if (nk == TK_COLON) {
                    if (p + 2u >= end_p || __ldg(kinds + p + 1u) != TK_INT) return false;
                    uint64_t bw = __ldg(tvals + p + 1u);
                    if (bw > 64ULL) return false;
                    // Bail invalid bitfields to Tier-2 slow path so exact diagnostics are emitted!
                    if (env.diags && qtid < env.max_types) {
                        const TypeRec& qt = env.types[qtid];
                        if (!ty_is_int(qt) && qt.kind != TY_I128 && qt.kind != TY_U128) return false;
                        if (bw == 0ULL && nt != UINT32_MAX) return false;
                        uint32_t mb = (qt.kind == TY_BOOL) ? 1u : (qt.size * 8u);
                        if (mb > 0u && bw > (uint64_t)mb) return false;
                    }
                    bw_enc = (bw == 0ULL) ? 255u : (uint8_t)bw;
                    can_layout = false;
                    p += 2u;
                    nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                } else if (nt == UINT32_MAX) {
                    return false;
                } else if (nk == TK_LBRACK) {
                    if (env.diags && qtid < env.max_types) {
                        const TypeRec& qt = env.types[qtid];
                        if (qt.kind == TY_VOID || (!qt.is_complete && !((qt.kind == TY_STRUCT || qt.kind == TY_UNION) && qt.base > 0))) return false;
                    }
                    uint32_t adims[2];
                    uint8_t  acomp[2];
                    uint32_t ndims = 0u;
                    while (p < end_p && __ldg(kinds + p) == TK_LBRACK) {
                        if (ndims >= 2u) return false;
                        if (p + 1u < end_p && __ldg(kinds + p + 1u) == TK_RBRACK) {
                            adims[ndims] = 0u; acomp[ndims] = 0u;
                            p += 2u;
                        } else if (p + 2u < end_p && __ldg(kinds + p + 1u) == TK_INT && __ldg(kinds + p + 2u) == TK_RBRACK) {
                            uint32_t alen = (uint32_t)__ldg(tvals + p + 1u);
                            if (alen == 0u && tu_is_pedantic_err(env)) return false;
                            adims[ndims] = alen; acomp[ndims] = 1u;
                            p += 3u;
                        } else {
                            uint32_t lb = p + 1u, rb = lb;
                            int brd = 1;
                            while (rb < end_p && brd > 0) {
                                uint8_t bk = __ldg(kinds + rb);
                                if (bk == TK_LBRACK) brd++;
                                else if (bk == TK_RBRACK) brd--;
                                if (brd > 0) rb++;
                            }
                            if (brd != 0 || rb <= lb) return false;
                            int64_t av = 0;
                            if (!eval_fast_struct_arr_dim_dev(ts, env, lb, rb, av) || av < 0 || av > 10000000LL) return false;
                            if (av == 0 && tu_is_pedantic_err(env)) return false;
                            adims[ndims] = (uint32_t)av; acomp[ndims] = 1u;
                            p = rb + 1u;
                        }
                        ndims++;
                    }
                    for (int d = (int)ndims - 1; d >= 0; d--) {
                        ftid = tu_make_array(env, ftid, adims[d], acomp[d] != 0u);
                    }
                    nk = (p < end_p) ? __ldg(kinds + p) : TK_EOF;
                }
            }
            if (nk != TK_SEMI && nk != TK_COMMA) return false;

            if (can_layout && !is_ptr) {
                if (ftid == TID_VOID) {
                    can_layout = false;
                } else if (ftid >= TID_FIRST_CUSTOM) {
                    const TypeRec& ft = env.types[ftid];
                    if (ft.kind == TY_VOID) {
                        can_layout = false;
                    } else if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                        if (!ft.is_complete || ft.base != 0u) can_layout = false;
                    } else if (ft.kind == TY_ARRAY) {
                        if (!ft.is_complete) can_layout = false;
                        uint32_t bt = ft.base;
                        int cn = 0;
                        while (cn < 8 && bt < env.max_types && env.types[bt].kind == TY_ARRAY) { bt = env.types[bt].base; cn++; }
                        if (bt < env.max_types) {
                            const TypeRec& btr = env.types[bt];
                            if ((btr.kind == TY_STRUCT || btr.kind == TY_UNION) && (!btr.is_complete || btr.base != 0u)) can_layout = false;
                        }
                    }
                }
            }
            FieldRec f{};
            f.type_id    = ftid;
            f.bit_width  = bw_enc;
            f.const_mask = compute_decl_const_mask(kinds, d_s, (nt != UINT32_MAX) ? nt : p, spec_cm);
            if (nt != UINT32_MAX) {
                f.name_hash = __ldg(tvals + nt);
                f.name_off  = __ldg(ts.d_off + nt);
                f.name_len  = __ldg(ts.d_len + nt);
                if (env.diags) {
                    for (uint32_t j = 0u; j < nf; j++) {
                        if (!fbuf[j].is_anon && fbuf[j].name_hash == f.name_hash && fbuf[j].name_len == f.name_len) {
                            return false; // bail duplicate-candidate to slow/layout path!
                        }
                    }
                }
            } else if (bw_enc != 0) {
                f.is_anon = 1;
            }
            fbuf[nf++] = f;
            p++;
            if (nk == TK_SEMI) break;
        }
    }

    if (nf == 0u && tu_is_pedantic_err(env)) return false;

    if (can_layout) {
        bool is_union = (def.is_union != 0);
        bool packed   = ((def.sflags & SF_PACKED) != 0);
        uint32_t cur_off   = 0u;
        uint32_t max_align = (def.salign > 0u) ? def.salign : 1u;
        uint32_t max_size  = 0u;
        for (uint32_t i = 0; i < nf; i++) {
            const TypeRec& ft = env.types[fbuf[i].type_id];
            uint32_t fal = packed ? 1u : (ft.align ? ft.align : 1u);
            if (def.pack_align > 0u && fal > def.pack_align) fal = def.pack_align;
            uint32_t fsz = ft.size;
            if (fal > max_align) max_align = fal;
            if (is_union) {
                fbuf[i].offset = 0u;
                if (fsz > max_size) max_size = fsz;
            } else {
                cur_off = (cur_off + fal - 1u) & ~(fal - 1u);
                fbuf[i].offset = cur_off;
                cur_off += fsz;
            }
        }
        max_size = is_union ? ((max_size + max_align - 1u) & ~(max_align - 1u))
                            : ((cur_off + max_align - 1u) & ~(max_align - 1u));
        uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
        for (uint32_t i = 0; i < nf; i++) {
            if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
        }
        uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
            ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
        TypeRec& st = env.types[def.tid];
        st.members_start = (stored_nf > 0u) ? fstart : 0u;
        st.members_count = stored_nf;
        st.kind          = is_union ? TY_UNION : TY_STRUCT;
        st.is_packed     = packed ? 1 : 0;
        st.align         = (uint16_t)max_align;
        st.size          = max_size;
        st.is_complete   = 1;
        def.parsed = 1;
        def.done   = 1;
        return true;
    }

    uint32_t fstart = (nf > 0u) ? atomicAdd(&env.num_fields, nf) : 0u;
    for (uint32_t i = 0; i < nf; i++) {
        if (fstart + i < env.max_fields) env.fields[fstart + i] = fbuf[i];
    }
    uint32_t stored_nf = (nf > 0u && fstart < env.max_fields)
        ? ((fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart)) : 0u;
    TypeRec& st = env.types[def.tid];
    st.members_start = (stored_nf > 0u) ? fstart : 0u;
    st.members_count = stored_nf;
    def.parsed = 1;
    return true;
}

// Phase 3B-Struct Part 1: Parallel field-list parser (slow path for complex/>12-field structs!)
__device__ inline void run_deferred_struct_parse_dev(
    const TokenStreamSoA& ts,
    DeferredStructDef& def,
    TuEnv& env,
    DeclScratch* dscr,
    DeferredStructDef* all_dstr,
    uint32_t* dstr_cnt,
    uint32_t max_dstr)
{
    if (def.done || def.parsed) return;
    dscr->init(nullptr, all_dstr, dstr_cnt, max_dstr, def.tu_id);
    parse_struct_body_fields_dev(ts, def, env, (DeclScratchHdr*)dscr);
    def.parsed = 1;
}

// Fast 512-bit bloom helper for anonymous struct/union subfields (replaces saturated 128-bit bloom on >64-field structs!)
__device__ inline void bloom512_add_anon_fields_dev(
    const TuEnv& env, uint32_t anon_tid, uint64_t bloom[8], int depth)
{
    if (depth > 8 || anon_tid >= env.max_types) return;
    const TypeRec& at = env.types[anon_tid];
    if (at.kind != TY_STRUCT && at.kind != TY_UNION) return;
    for (uint32_t k = 0u; k < at.members_count && at.members_start + k < env.max_fields; k++) {
        const FieldRec& af = env.fields[at.members_start + k];
        if (!af.is_anon && af.name_len > 0u) {
            uint32_t b0 = (uint32_t)(af.name_hash & 511u);
            uint32_t b1 = (uint32_t)((af.name_hash >> 9) & 511u);
            uint32_t b2 = (uint32_t)((af.name_hash >> 18) & 511u);
            bloom[b0 >> 6] |= (1ULL << (b0 & 63u));
            bloom[b1 >> 6] |= (1ULL << (b1 & 63u));
            bloom[b2 >> 6] |= (1ULL << (b2 & 63u));
        } else if (af.is_anon && af.type_id < env.max_types) {
            bloom512_add_anon_fields_dev(env, af.type_id, bloom, depth + 1);
        }
    }
}

// Fast O(N) struct field diagnostic checker (512-bit 3-probe bloom + has_anon_agg guard -> ~100x faster on 80..500-field Linux structs!)
static __device__ __noinline__ void check_struct_fields_diag_fast_dev(
    const TuEnv& env, const char* src, const FieldRec* fields, uint32_t nf,
    bool is_union, bool check_incomplete)
{
    if (!env.diags || !fields || nf == 0u) return;
    uint64_t bloom[8] = {0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL, 0ULL};
    bool has_anon_agg = false;
    auto bloom_has = [&](uint64_t h) -> bool {
        uint32_t b0 = (uint32_t)(h & 511u);
        uint32_t b1 = (uint32_t)((h >> 9) & 511u);
        uint32_t b2 = (uint32_t)((h >> 18) & 511u);
        return ((bloom[b0 >> 6] >> (b0 & 63u)) & 1ULL) &&
               ((bloom[b1 >> 6] >> (b1 & 63u)) & 1ULL) &&
               ((bloom[b2 >> 6] >> (b2 & 63u)) & 1ULL);
    };
    auto bloom_set = [&](uint64_t h) {
        uint32_t b0 = (uint32_t)(h & 511u);
        uint32_t b1 = (uint32_t)((h >> 9) & 511u);
        uint32_t b2 = (uint32_t)((h >> 18) & 511u);
        bloom[b0 >> 6] |= (1ULL << (b0 & 63u));
        bloom[b1 >> 6] |= (1ULL << (b1 & 63u));
        bloom[b2 >> 6] |= (1ULL << (b2 & 63u));
    };

    for (uint32_t i = 0u; i < nf; i++) {
        const FieldRec& fi = fields[i];
        if (!fi.is_anon && fi.name_len > 0u) {
            if (bloom_has(fi.name_hash)) {
                const char* nmi = nullptr;
                bool dup = false;
                for (uint32_t j = 0u; j < i; j++) {
                    const FieldRec& fj = fields[j];
                    if (!fj.is_anon) {
                        if (fj.name_hash == fi.name_hash && fj.name_len == fi.name_len) {
                            if (!nmi) nmi = tu_str_ptr(env, src, fi.name_off);
                            if (dev_streq(tu_str_ptr(env, src, fj.name_off), fj.name_len, nmi, fi.name_len)) {
                                dup = true; break;
                            }
                        }
                    } else if (has_anon_agg && fj.type_id < env.max_types &&
                               (env.types[fj.type_id].kind == TY_STRUCT || env.types[fj.type_id].kind == TY_UNION)) {
                        if (!nmi) nmi = tu_str_ptr(env, src, fi.name_off);
                        FieldRec tmp_f{}; uint32_t tmp_ex = 0u;
                        if (tu_find_field(env, src, fj.type_id, fi.name_hash, nmi, fi.name_len, tmp_f, tmp_ex)) {
                            dup = true; break;
                        }
                    }
                }
                if (dup) {
                    if (!nmi) nmi = tu_str_ptr(env, src, fi.name_off);
                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                       "duplicate member '", nmi, fi.name_len, "'");
                }
            }
            bloom_set(fi.name_hash);
        } else if (fi.is_anon && fi.type_id < env.max_types &&
                   (env.types[fi.type_id].kind == TY_STRUCT || env.types[fi.type_id].kind == TY_UNION)) {
            const TypeRec& at = env.types[fi.type_id];
            for (uint32_t k = 0u; k < at.members_count && at.members_start + k < env.max_fields; k++) {
                const FieldRec& af = env.fields[at.members_start + k];
                if (af.is_anon || af.name_len == 0u) continue;
                if (bloom_has(af.name_hash)) {
                    const char* anm = nullptr;
                    bool dup = false;
                    for (uint32_t j = 0u; j < i; j++) {
                        const FieldRec& fj = fields[j];
                        if (!fj.is_anon) {
                            if (fj.name_hash == af.name_hash && fj.name_len == af.name_len) {
                                if (!anm) anm = tu_str_ptr(env, src, af.name_off);
                                if (dev_streq(tu_str_ptr(env, src, fj.name_off), fj.name_len, anm, af.name_len)) {
                                    dup = true; break;
                                }
                            }
                        } else if (has_anon_agg && fj.type_id < env.max_types &&
                                   (env.types[fj.type_id].kind == TY_STRUCT || env.types[fj.type_id].kind == TY_UNION)) {
                            if (!anm) anm = tu_str_ptr(env, src, af.name_off);
                            FieldRec tmp_f{}; uint32_t tmp_ex = 0u;
                            if (tu_find_field(env, src, fj.type_id, af.name_hash, anm, af.name_len, tmp_f, tmp_ex)) {
                                dup = true; break;
                            }
                        }
                    }
                    if (dup) {
                        if (!anm) anm = tu_str_ptr(env, src, af.name_off);
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, af.name_off, af.name_len,
                                           "duplicate member '", anm, af.name_len, "'");
                    }
                }
            }
            bloom512_add_anon_fields_dev(env, fi.type_id, bloom, 0);
            has_anon_agg = true;
        }

        if (check_incomplete && fi.type_id < env.max_types) {
            const TypeRec& ft = env.types[fi.type_id];
            if (ft.kind == TY_VOID) {
                if (!fi.is_anon && fi.name_len > 0u) {
                    tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                       "field '", tu_str_ptr(env, src, fi.name_off), fi.name_len, "' has incomplete type 'void'");
                } else {
                    tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len, "field has incomplete type 'void'");
                }
            } else if (!ft.is_complete) {
                bool is_flex = (ft.kind == TY_ARRAY && ft.array_len == 0u &&
                                (!is_union || !tu_is_pedantic_err(env)) &&
                                (i + 1u == nf || !tu_is_pedantic_err(env)));
                if (is_flex) {
                    if (ft.base < env.max_types &&
                        (!env.types[ft.base].is_complete || env.types[ft.base].kind == TY_VOID)) {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                     "array type has incomplete element type");
                    }
                } else {
                    if (!fi.is_anon && fi.name_len > 0u) {
                        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len,
                                           "field '", tu_str_ptr(env, src, fi.name_off), fi.name_len, "' has incomplete type");
                    } else {
                        tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, fi.name_off, fi.name_len, "field has incomplete type");
                    }
                }
            }
        }
    }
}

// Fast O(N)-diag SysV AMD64 struct/union byte & bitfield layout (identical semantics to layout_struct_fields_dev!)
__device__ inline bool layout_struct_fields_fast_dev(
    TuEnv& env, uint32_t tid, bool is_union, bool packed, uint16_t salign, bool force_complete,
    uint8_t pack_align = 0, const DeferredStructDef* d_def_structs = nullptr, uint8_t pass_tag = 0)
{
    TypeRec& st = env.types[tid];
    uint32_t fstart = st.members_start;
    uint32_t nf     = st.members_count;

    const bool coop_cg = (d_def_structs != nullptr && pass_tag >= 3u);
    auto dep_ready = [&](const TypeRec& tr) -> bool {
        if (tr.kind != TY_STRUCT && tr.kind != TY_UNION) return true;
        if (d_def_structs && pass_tag >= 2u) {
            uint32_t b = coop_cg ? dev_ld_cg_u32(&tr.base) : tr.base;
            if (b == 0u) return true;
            uint8_t dd = coop_cg ? dev_ld_cg_u8(&d_def_structs[b - 1u].done) : d_def_structs[b - 1u].done;
            return (dd >= 1u && dd < pass_tag);
        }
        return tr.is_complete || tr.base == 0u;
    };

    if (!force_complete) {
        for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
            uint32_t ftid = env.fields[fstart + i].type_id;
            if (ftid < TID_FIRST_CUSTOM || ftid >= env.max_types) continue;
            const TypeRec& ft = env.types[ftid];
            if (ft.kind == TY_STRUCT || ft.kind == TY_UNION) {
                if (!dep_ready(ft)) return false;
            } else if (ft.kind == TY_ARRAY) {
                uint32_t cur_t = ftid;
                int cn = 0;
                while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
                    cur_t = env.types[cur_t].base;
                    cn++;
                }
                if (cur_t >= TID_FIRST_CUSTOM && cur_t < env.max_types && !dep_ready(env.types[cur_t])) return false;
            }
        }
    }

    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        uint32_t ftid = env.fields[fstart + i].type_id;
        if (ftid < TID_FIRST_CUSTOM || ftid >= env.max_types || env.types[ftid].kind != TY_ARRAY) continue;
        uint32_t chain[8];
        int cn = 0;
        uint32_t cur_t = ftid;
        while (cn < 8 && cur_t < env.max_types && env.types[cur_t].kind == TY_ARRAY) {
            chain[cn++] = cur_t;
            cur_t = env.types[cur_t].base;
        }
        if (cur_t < env.max_types) {
            bool mut_elem = coop_cg && cur_t >= TID_FIRST_CUSTOM &&
                            (env.types[cur_t].kind == TY_STRUCT || env.types[cur_t].kind == TY_UNION);
            uint32_t bsz = mut_elem ? dev_ld_cg_u32(&env.types[cur_t].size) : env.types[cur_t].size;
            uint16_t bal = mut_elem ? dev_ld_cg_u16(&env.types[cur_t].align) : env.types[cur_t].align;
            for (int c = cn - 1; c >= 0; c--) {
                TypeRec& at = env.types[chain[c]];
                at.align = bal ? bal : 1;
                if (at.is_complete) {
                    bsz = bsz * at.array_len;
                    at.size = bsz;
                } else {
                    bsz = 0u;
                }
                bal = at.align;
            }
        }
    }

    if (env.diags && nf > 0u && fstart < env.max_fields) {
        uint32_t actual_nf = (fstart + nf <= env.max_fields) ? nf : (env.max_fields - fstart);
        check_struct_fields_diag_fast_dev(env, env.wave_src, env.fields + fstart, actual_nf, is_union, true);
    }

    uint32_t cur_off = 0;
    uint32_t cur_bit = 0;
    uint32_t max_align = (salign > 0) ? salign : 1;
    uint32_t max_size = 0;
    bool any_packed_bf = false;

    for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
        FieldRec& f = env.fields[fstart + i];
        uint32_t ftid = f.type_id;
        const TypeRec& ft = env.types[ftid];
        uint32_t field_align_ov = f.offset;
        bool field_packed  = packed || ((f.pad & 1) != 0);
        bool field_alignas = ((f.pad & 2) != 0);
        f.pad = 0;
        bool mut_ft = coop_cg && ftid >= TID_FIRST_CUSTOM &&
                      (ft.kind == TY_STRUCT || ft.kind == TY_UNION || ft.kind == TY_ARRAY);
        uint32_t ft_al_raw = mut_ft ? (uint32_t)dev_ld_cg_u16(&ft.align) : (uint32_t)ft.align;
        uint32_t nat_align = ft_al_raw ? ft_al_raw : 1u;
        if (field_alignas && field_align_ov > 0u && field_align_ov < nat_align && env.diags) {
            if (!f.is_anon && f.name_len > 0u) {
                tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, f.name_off, f.name_len,
                                   "'_Alignas' specifiers cannot reduce alignment of '",
                                   tu_str_ptr(env, env.wave_src, f.name_off), f.name_len, "'");
            } else {
                tu_emit_diag(env, DIAG_ERROR, DSTG_DECL, f.name_off, f.name_len,
                             "'_Alignas' specifiers cannot reduce alignment");
            }
        }
        uint32_t fal = field_packed ? 1 : nat_align;
        if (field_align_ov > fal) fal = field_align_ov;
        if (pack_align > 0 && fal > pack_align) fal = pack_align;
        uint32_t fsz = mut_ft ? dev_ld_cg_u32(&ft.size) : ft.size;
        if (!field_is_unnamed_bitfield(env, f) && fal > max_align) max_align = fal;

        if (is_union) {
            f.offset = 0;
            f.bit_offset = 0;
            if (f.bit_width == 255) f.bit_width = 0;
            if (fsz > max_size) max_size = fsz;
        } else {
            if (f.bit_width != 0) {
                uint32_t unit_bits = (fsz > 0 ? fsz : 4) * 8;
                if (f.bit_width == 255) {
                    if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                    uint32_t zal = (field_align_ov > nat_align) ? field_align_ov : nat_align;
                    cur_off = (cur_off + zal - 1) & ~(zal - 1);
                    f.offset = cur_off; f.bit_offset = 0; f.bit_width = 0;
                } else {
                    uint32_t bw = f.bit_width;
                    uint32_t total_bit = cur_off * 8 + cur_bit;
                    bool bf_packed = field_packed || (pack_align > 0);
                    if (!bf_packed) {
                        uint32_t unit_start_bit = (total_bit / unit_bits) * unit_bits;
                        if (total_bit + bw > unit_start_bit + unit_bits) {
                            total_bit = unit_start_bit + unit_bits;
                        }
                        uint32_t base_byte = (total_bit / unit_bits) * (unit_bits / 8);
                        f.offset = base_byte;
                        f.bit_offset = (uint8_t)(total_bit - base_byte * 8);
                    } else {
                        f.offset = total_bit / 8;
                        f.bit_offset = (uint8_t)(total_bit % 8);
                        any_packed_bf = true;
                    }
                    total_bit += bw;
                    cur_off = total_bit / 8;
                    cur_bit = total_bit % 8;
                }
            } else {
                if (cur_bit > 0) { cur_off += (cur_bit + 7) / 8; cur_bit = 0; }
                cur_off = (cur_off + fal - 1) & ~(fal - 1);
                f.offset = cur_off;
                f.bit_offset = 0;
                cur_off += fsz;
            }
        }
    }

    if (!is_union) {
        if (cur_bit > 0) cur_off += (cur_bit + 7) / 8;
        max_size = (cur_off + max_align - 1) & ~(max_align - 1);
    } else {
        max_size = (max_size + max_align - 1) & ~(max_align - 1);
    }

    if (any_packed_bf && !is_union) {
        uint32_t wide_enum_s8 = UINT32_MAX, wide_enum_u8 = UINT32_MAX;
        for (uint32_t i = 0; i < nf && fstart + i < env.max_fields; i++) {
            FieldRec& f = env.fields[fstart + i];
            if (f.bit_width == 0) continue;
            const TypeRec ft = env.types[f.type_id];
            uint32_t fsz = ft.size ? ft.size : 4;
            uint32_t total_bit = f.offset * 8u + f.bit_offset;
            uint32_t bw = f.bit_width;
            uint32_t last_byte = (total_bit + bw - 1u) / 8u;
            uint32_t need_bytes = last_byte - f.offset + 1u;
            if (need_bytes > fsz) {
                if (need_bytes <= 2u) {
                    f.type_id = ft.is_unsigned ? TID_U16 : TID_I16;
                } else if (need_bytes <= 4u) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 4; etr.align = ft.align ? ft.align : 1;
                    f.type_id = tu_alloc_type(env, etr);
                } else if (need_bytes <= 8u) {
                    uint32_t& slot = ft.is_unsigned ? wide_enum_u8 : wide_enum_s8;
                    if (slot == UINT32_MAX) {
                        TypeRec etr{};
                        etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                        etr.size = 8; etr.align = ft.align ? ft.align : 1;
                        slot = tu_alloc_type(env, etr);
                    }
                    f.type_id = slot;
                }
            }
            uint32_t w_sz = env.types[f.type_id].size ? env.types[f.type_id].size : 4u;
            if (f.offset + w_sz > max_size) {
                if (max_size >= w_sz) {
                    uint32_t clamped = max_size - w_sz;
                    if (total_bit >= clamped * 8u && (total_bit - clamped * 8u) + bw <= w_sz * 8u) {
                        f.offset = clamped;
                        f.bit_offset = (uint8_t)(total_bit - clamped * 8u);
                    }
                } else if (need_bytes <= 1u && w_sz > 1u && ft.kind != TY_BOOL) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 1; etr.align = 1;
                    f.type_id = tu_alloc_type(env, etr);
                } else if (need_bytes <= 2u && w_sz > 2u && max_size >= 2u) {
                    TypeRec etr{};
                    etr.kind = TY_ENUM; etr.is_unsigned = ft.is_unsigned; etr.is_complete = 1;
                    etr.size = 2; etr.align = 1;
                    f.type_id = tu_alloc_type(env, etr);
                    if (f.offset + 2u > max_size) {
                        uint32_t clamped = max_size - 2u;
                        if (total_bit >= clamped * 8u && (total_bit - clamped * 8u) + bw <= 16u) {
                            f.offset = clamped;
                            f.bit_offset = (uint8_t)(total_bit - clamped * 8u);
                        }
                    }
                }
            }
        }
    }

    st.kind        = is_union ? TY_UNION : TY_STRUCT;
    st.is_packed   = packed ? 1 : 0;
    st.align       = (uint16_t)max_align;
    st.size        = max_size;
    if (!d_def_structs) st.base = 0;
    st.is_complete = 1;
    return true;
}

__device__ inline bool run_deferred_struct_layout_fast_dev(
    DeferredStructDef& def,
    TuEnv& env,
    bool force_complete,
    const DeferredStructDef* all_dstr = nullptr,
    uint8_t pass_tag = 2u)
{
    if (def.done) return false;
    if (layout_struct_fields_fast_dev(env, def.tid, def.is_union != 0, (def.sflags & SF_PACKED) != 0,
                                      def.salign, force_complete, def.pack_align, all_dstr, pass_tag)) {
        def.done = pass_tag;
        return true;
    }
    return false;
}

// Phase 3B-Struct Part 2: Parallel iterative SysV AMD64 byte/bitfield layout for deferred structs/unions!
__device__ inline bool run_deferred_struct_layout_dev(
    DeferredStructDef& def,
    TuEnv& env,
    bool force_complete,
    const DeferredStructDef* all_dstr = nullptr,
    uint8_t pass_tag = 2u)
{
    if (def.done) return false;
    if (layout_struct_fields_dev(env, def.tid, def.is_union != 0, (def.sflags & SF_PACKED) != 0,
                                 def.salign, force_complete, def.pack_align, all_dstr, pass_tag)) {
        def.done = pass_tag;
        return true;
    }
    return false;
}

// Phase 3B Slow Fallback: handles complex signatures (>8 params, fn-ptr params, array params, typeof!) with 24-param stack buffer
static __device__ __noinline__ uint32_t parse_deferred_func_sig_slow(
    const TokenStreamSoA& ts,
    uint32_t start_pos,
    uint32_t end_pos,
    TuEnv& env,
    DeferredFuncDecl* all_deferred,
    uint32_t& out_name_tok,
    uint8_t& out_pflags)
{
    FuncParamRec local_p[24];
    DeclScratchHdr dsh{};
    dsh.field_sp     = 0;
    dsh.param_sp     = 0;
    dsh.pbuf         = local_p;
    dsh.param_cap    = 24u;
    dsh.deferred_arr = all_deferred;
    dsh.is_hdr_only  = 1u;
    TokCursor cur{&ts, start_pos, end_pos, &dsh};
    uint16_t flags = 0, align_ov = 0;
    DeclAttrInfo attr{};
    uint32_t base_tid = parse_type_specifiers(cur, env, flags, align_ov, 0, nullptr, &attr);
    uint32_t name_tok = UINT32_MAX;
    uint32_t decl_tid = parse_declarator(cur, env, base_tid, name_tok, false, 0, nullptr, &flags, &align_ov, &attr);
    skip_all_attrs(cur, env, flags, align_ov, &attr.asm_off, &attr.asm_len, &attr);
    if (attr.mode_bytes) decl_tid = apply_mode_bytes_attr(env, decl_tid, attr.mode_bytes);
    if (decl_tid < env.max_types && align_ov > env.types[decl_tid].align) {
        env.types[decl_tid].align = align_ov;
    }
    out_name_tok = name_tok;
    out_pflags   = classify_func_proto_flags(ts, env, start_pos, end_pos, name_tok);
    return decl_tid;
}

// Zero-stack inline 90%+ simple function signature parser (10 blocks/SM = 320 threads/SM!)
__device__ inline uint32_t parse_deferred_func_sig_dev(
    const TokenStreamSoA& ts,
    uint32_t start_pos,
    uint32_t end_pos,
    TuEnv& env,
    FuncParamRec* pbuf,
    uint32_t param_cap,
    DeferredFuncDecl* all_deferred,
    uint32_t& out_name_tok,
    uint8_t& out_pflags)
{
    const uint8_t*  kinds = ts.d_kind;
    const uint64_t* tvals = ts.d_val;
    const char*     src   = ts.d_src;
    uint32_t p   = start_pos;
    uint32_t end = end_pos;

    auto skip_attrs_fast = [&](uint32_t& pos) -> bool {
        while (pos < end) {
            uint8_t k = __ldg(kinds + pos);
            if (k == TK_EXTENSION || k == TK_NORETURN ||
                k == TK_STATIC || k == TK_EXTERN || k == TK_INLINE || k == TK_REGISTER ||
                k == TK_AUTO || k == TK_CONST || k == TK_VOLATILE || k == TK_RESTRICT) {
                pos++; continue;
            }
            if (k == TK_THREAD || k == TK_ALIGNAS || k == TK_ATOMIC || k == TK_CONSTEXPR || k == TK_TYPEOF_UNQUAL) {
                return false;
            }
            if (k == TK_ATTRIBUTE) {
                pos++;
                if (pos < end && __ldg(kinds + pos) == TK_LPAREN) {
                    int pd = 1; pos++;
                    while (pos < end && pd > 0) {
                        uint8_t ck = __ldg(kinds + pos);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        pos++;
                    }
                }
                continue;
            }
            break;
        }
        return true;
    };

    auto parse_simple_type = [&](uint32_t& pos, uint32_t& out_tid, uint8_t& out_td_cm) -> bool {
        out_td_cm = 0u;
        bool hv = false, hb = false, hc = false, hs = false, hi = false, hf = false, hd = false, hsg = false, hu = false;
        int lc = 0;
        uint32_t ctid = UINT32_MAX;
        while (pos < end) {
            uint8_t pk = __ldg(kinds + pos);
            if (pk == TK_CONST || pk == TK_VOLATILE || pk == TK_RESTRICT || pk == TK_REGISTER ||
                pk == TK_STATIC || pk == TK_EXTERN || pk == TK_INLINE || pk == TK_EXTENSION || pk == TK_NORETURN) {
                pos++; continue;
            }
            if (pk == TK_ATTRIBUTE) {
                pos++;
                if (pos < end && __ldg(kinds + pos) == TK_LPAREN) {
                    int pd = 1; pos++;
                    while (pos < end && pd > 0) {
                        uint8_t ck = __ldg(kinds + pos);
                        if (ck == TK_LPAREN) pd++;
                        else if (ck == TK_RPAREN) pd--;
                        pos++;
                    }
                }
                continue;
            }
            if (pk == TK_VOID) { hv = true; pos++; continue; }
            if (pk == TK_BOOL) { hb = true; pos++; continue; }
            if (pk == TK_CHAR_KW) { hc = true; pos++; continue; }
            if (pk == TK_SHORT) { hs = true; pos++; continue; }
            if (pk == TK_INT_KW) { hi = true; pos++; continue; }
            if (pk == TK_LONG) { lc++; pos++; continue; }
            if (pk == TK_FLOAT_KW || pk == TK_FLOAT32) { hf = true; pos++; continue; }
            if (pk == TK_DOUBLE || pk == TK_FLOAT64 || pk == TK_FLOAT32X) { hd = true; pos++; continue; }
            if (pk == TK_FLOAT64X) { hd = true; lc = 1; pos++; continue; }
            if (pk == TK_SIGNED) { hsg = true; pos++; continue; }
            if (pk == TK_UNSIGNED) { hu = true; pos++; continue; }
            if (pk == TK_BUILTIN_VA_LIST) { ctid = TID_VA_LIST; pos++; continue; }
            if ((pk == TK_STRUCT || pk == TK_UNION || pk == TK_ENUM) && pos + 1u < end && __ldg(kinds + pos + 1u) == TK_IDENT) {
                uint8_t k2 = (pos + 2u < end) ? __ldg(kinds + pos + 2u) : TK_EOF;
                if (k2 == TK_LBRACE || k2 == TK_ATTRIBUTE || (pk == TK_ENUM && k2 == TK_COLON) || ctid != UINT32_MAX) return false;
                uint64_t th = __ldg(tvals + pos + 1u);
                uint32_t to = __ldg(ts.d_off + pos + 1u);
                uint32_t tl = __ldg(ts.d_len + pos + 1u);
                uint8_t tk_k = (pk == TK_ENUM) ? TY_ENUM : ((pk == TK_UNION) ? TY_UNION : TY_STRUCT);
                ctid = tu_get_or_add_tag_tid(env, src, th, to, tl, tk_k);
                pos += 2u;
                continue;
            }
            if (pk == TK_IDENT) {
                uint64_t ih = __ldg(tvals + pos);
                if (ih == fnv1a_cstr("__seg_gs") || ih == fnv1a_cstr("__seg_fs")) return false;
                if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) {
                    uint32_t td_tid = 0;
                    if (tu_lookup_typedef_tid_cm(env, src, ih, src + __ldg(ts.d_off + pos), __ldg(ts.d_len + pos), td_tid, out_td_cm)) {
                        ctid = td_tid;
                        pos++;
                        continue;
                    }
                }
                break;
            }
            if (pk == TK_STAR || pk == TK_COMMA || pk == TK_RPAREN) break;
            return false;
        }
        if (ctid == UINT32_MAX && !hv && !hb && !hc && !hs && !hi && !hf && !hd && !hsg && !hu && lc == 0) return false;
        out_tid = (ctid != UINT32_MAX) ? ctid :
                  hv ? TID_VOID : hb ? TID_BOOL : hf ? TID_F32 :
                  hd ? (lc > 0 ? TID_F80 : TID_F64) :
                  hc ? ((hu || (!hsg && (env.compile_flags & CF_UNSIGNED_CHAR))) ? TID_U8 : TID_I8) :
                  hs ? (hu ? TID_U16 : TID_I16) :
                  (lc >= 1) ? (hu ? TID_U64 : TID_I64) :
                  hu ? TID_U32 : TID_I32;
        while (pos < end && __ldg(kinds + pos) == TK_STAR) {
            out_tid = tu_make_ptr(env, out_tid);
            pos++;
            if (!skip_attrs_fast(pos)) return false;
        }
        return true;
    };

    uint32_t ret_tid = TID_I32;
    uint8_t  ret_td_cm = 0u;
    if (parse_simple_type(p, ret_tid, ret_td_cm) && p + 2u < end && __ldg(kinds + p) == TK_IDENT && __ldg(kinds + p + 1u) == TK_LPAREN) {
        uint32_t fn_ntok = p;
        p += 2u; // consume fn_name and '('
        uint32_t np = 0;
        bool variadic = false;
        bool has_proto = false;
        bool ok = true;
        if (p < end && __ldg(kinds + p) == TK_RPAREN) {
            has_proto = cf_is_c23(env.compile_flags);
            p++;
        } else if (p + 1u < end && __ldg(kinds + p) == TK_VOID && __ldg(kinds + p + 1u) == TK_RPAREN) {
            has_proto = true;
            p += 2u;
        } else {
            has_proto = true;
            while (p < end && __ldg(kinds + p) != TK_RPAREN) {
                if (__ldg(kinds + p) == TK_ELLIPSIS) {
                    variadic = true; p++;
                    if (p < end && __ldg(kinds + p) == TK_RPAREN) p++;
                    else ok = false;
                    break;
                }
                uint32_t ps = p;
                uint32_t ptid = 0;
                uint8_t  p_td_cm = 0u;
                if (!parse_simple_type(p, ptid, p_td_cm)) { ok = false; break; }
                uint32_t pntok = UINT32_MAX;
                if (p < end && __ldg(kinds + p) == TK_IDENT) {
                    pntok = p++;
                    if (!skip_attrs_fast(p)) { ok = false; break; }
                }
                uint8_t ek = (p < end) ? __ldg(kinds + p) : TK_EOF;
                if (ek != TK_COMMA && ek != TK_RPAREN) { ok = false; break; }
                if (np >= param_cap) { ok = false; break; }
                uint8_t pcm = compute_decl_const_mask(kinds, ps, (pntok != UINT32_MAX) ? pntok : p, p_td_cm);
                // Parameter decay (C99 §6.7.5.3)
                uint8_t pk = env.types[ptid].kind;
                if (pk == TY_ARRAY) { ptid = tu_make_ptr(env, env.types[ptid].base); pcm = (uint8_t)((pcm << 1) & 0x3Fu); }
                else if (pk == TY_FUNC) ptid = tu_make_ptr(env, ptid);
                else if (pk == TY_VA_LIST) ptid = TID_VOIDPTR;
                FuncParamRec pr{};
                pr.type_id    = ptid;
                pr.const_mask = pcm;
                if (pntok != UINT32_MAX) {
                    pr.name_hash = __ldg(tvals + pntok);
                    pr.name_off  = __ldg(ts.d_off + pntok);
                    pr.name_len  = __ldg(ts.d_len + pntok);
                } else if (ps < end) {
                    pr.name_off  = __ldg(ts.d_off + ps);
                }
                pbuf[np++] = pr;
                if (ek == TK_COMMA) { p++; continue; }
                p++; // consume ')'
                break;
            }
        }
        if (ok) {
            uint32_t pstart = 0;
            if (np > 0u) {
                pstart = atomicAdd(&env.num_params, np);
                for (uint32_t k = 0; k < np; k++) {
                    if (pstart + k < env.max_params) env.params[pstart + k] = pbuf[k];
                }
            }
            uint32_t stored_np = (np > 0u && pstart < env.max_params)
                ? ((pstart + np <= env.max_params) ? np : (env.max_params - pstart)) : 0u;
            TypeRec ft{};
            ft.kind = TY_FUNC; ft.is_complete = 1; ft.size = 8; ft.align = 8;
            ft.base = ret_tid;
            ft.members_start = (stored_np > 0u) ? pstart : 0u;
            ft.members_count = stored_np;
            ft.is_variadic = variadic ? 1 : 0;
            uint32_t decl_tid = tu_alloc_type(env, ft);
            out_name_tok = fn_ntok;
            out_pflags   = has_proto ? SYMF_HAS_PROTO : SYMF_KR_EMPTY;
            return decl_tid;
        }
    }
    return parse_deferred_func_sig_slow(ts, start_pos, end_pos, env, all_deferred, out_name_tok, out_pflags);
}

// Phase 3B Fast Path: Zero-stack inline 90% simple function signature parser (10 blocks/SM = 320 threads/SM!)
__device__ inline void run_deferred_func_decl_dev(
    const TokenStreamSoA& ts,
    const DeferredFuncDecl& df,
    TuEnv& env,
    FuncJob* my_jobs,
    FuncParamRec* pbuf,
    uint32_t param_cap,
    DeferredFuncDecl* all_deferred = nullptr)
{
    if (df.skip) return;
    if (env.syms[df.sym_id].type_id != UINT32_MAX) {
        if (df.job_slot != UINT32_MAX && my_jobs) my_jobs[df.job_slot].type_id = env.syms[df.sym_id].type_id;
        env.syms[df.sym_id].val = 0;
        return;
    }
    uint32_t name_tok = UINT32_MAX;
    uint8_t  pflags   = 0u;
    uint32_t decl_tid = parse_deferred_func_sig_dev(ts, df.start_pos, df.end_pos, env, pbuf, param_cap, all_deferred, name_tok, pflags);
    env.syms[df.sym_id].type_id = decl_tid;
    env.syms[df.sym_id].val = 0;
    apply_func_proto_flags(env.syms[df.sym_id].sym_flags, pflags);
    if (df.is_def) {
        uint32_t fn_off = (name_tok != UINT32_MAX) ? __ldg(ts.d_off + name_tok) : env.syms[df.sym_id].name_off;
        uint32_t fn_len = (name_tok != UINT32_MAX) ? __ldg(ts.d_len + name_tok) : env.syms[df.sym_id].name_len;
        check_func_def_params_diag_dev(env, decl_tid, fn_off, fn_len);
    }
    if (df.job_slot != UINT32_MAX && my_jobs) my_jobs[df.job_slot].type_id = decl_tid;
}

// Lock-free aligned data/bss allocator for post-3Bs deferred variable allocation
__device__ inline uint32_t tu_alloc_aligned_atomic(
    uint32_t* p_sz, uint32_t cap, uint32_t sz, uint32_t al, uint8_t* buf)
{
    if (al < 1u) al = 1u;
    uint32_t padded = (sz + al - 1u) & ~(al - 1u);
    if (padded == 0u) padded = al;
    uint32_t old = *p_sz;
    while (true) {
        uint32_t off = (old + al - 1u) & ~(al - 1u);
        if (off + padded > cap) return UINT32_MAX;
        uint32_t prev = atomicCAS(p_sz, old, off + padded);
        if (prev == old) {
            if (buf) {
                for (uint32_t z = old; z < off + padded; z++) buf[z] = 0u;
            }
            return off;
        }
        old = prev;
    }
}

// Massively Parallel 82-SM Function Redeclaration C99 Compatibility Checker
__device__ inline void check_deferred_func_redecl_dev(
    const TokenStreamSoA& ts,
    const DeferredFuncDecl& df,
    TuEnv& env,
    FuncParamRec* pbuf,
    uint32_t param_cap,
    DeferredFuncDecl* all_deferred)
{
    if (df.prev_ref == UINT32_MAX || !env.diags || df.sym_id >= env.max_syms) return;

    uint8_t  old_pf  = (uint8_t)((df.prev_ref >> 29) & 3u);
    uint32_t old_tid = UINT32_MAX;
    if ((df.prev_ref & 0x80000000u) == 0u) {
        old_tid = df.prev_ref & 0x1FFFFFFFu;
    } else {
        uint32_t old_didx = df.prev_ref & 0x1FFFFFFFu;
        const DeferredFuncDecl& odf = all_deferred[old_didx];
        uint32_t dummy_nt = UINT32_MAX;
        uint8_t  parsed_opf = 0u;
        old_tid = parse_deferred_func_sig_dev(ts, odf.start_pos, odf.end_pos, env, pbuf, param_cap, all_deferred, dummy_nt, parsed_opf);
        if (old_pf == 0u) old_pf = parsed_opf;
    }

    uint32_t new_name_tok = UINT32_MAX;
    uint8_t  new_pf       = 0u;
    uint32_t new_tid      = UINT32_MAX;
    const SymRec& os = env.syms[df.sym_id];
    if (df.is_def && df.skip == 0u && os.type_id != UINT32_MAX) {
        // Already parsed by launch_decl_deferred_funcs_lazy -> zero redundant parsing!
        new_tid = os.type_id;
        new_pf  = os.sym_flags & 3u;
    } else {
        new_tid = parse_deferred_func_sig_dev(ts, df.start_pos, df.end_pos, env, pbuf, param_cap, all_deferred, new_name_tok, new_pf);
    }

    if (old_tid >= env.max_types || new_tid >= env.max_types) return;
    const TypeRec& ot = env.types[old_tid];
    const TypeRec& nt = env.types[new_tid];
    if (ot.kind != TY_FUNC || nt.kind != TY_FUNC) return;

    bool compat = ty_c99_types_compatible(env, ot.base, nt.base);
    if (compat) {
        bool old_has_p = (old_pf & SYMF_HAS_PROTO) != 0u;
        bool new_has_p = (new_pf & SYMF_HAS_PROTO) != 0u;
        if (old_has_p && new_has_p) {
            compat = ty_c99_types_compatible(env, old_tid, new_tid);
        } else if (old_has_p && df.is_def && nt.members_count == 0u && ot.members_count > 0u) {
            compat = false;
        }
    }
    if (!compat) {
        if (new_name_tok == UINT32_MAX) {
            uint8_t dummy_pf = 0u;
            parse_deferred_func_sig_dev(ts, df.start_pos, df.end_pos, env, pbuf, param_cap, all_deferred, new_name_tok, dummy_pf);
        }
        uint32_t no = (new_name_tok != UINT32_MAX) ? __ldg(ts.d_off + new_name_tok) : os.name_off;
        uint32_t nl = (new_name_tok != UINT32_MAX) ? __ldg(ts.d_len + new_name_tok) : os.name_len;
        tu_emit_diag_slice(env, DIAG_ERROR, DSTG_DECL, no, nl,
                           "conflicting types for '", ts.d_src + no, nl, "'");
    }
}

// Fast token-equality shortcut for redeclaration checking (zero parsing/allocations for identical header protos!)
__device__ inline void check_deferred_func_redecl_fast_dev(
    const TokenStreamSoA& ts,
    const DeferredFuncDecl& df,
    TuEnv& env,
    FuncParamRec* pbuf,
    uint32_t param_cap,
    DeferredFuncDecl* all_deferred)
{
    if (df.prev_ref == UINT32_MAX || !env.diags || df.sym_id >= env.max_syms) return;
    if ((df.prev_ref & 0x80000000u) != 0u && all_deferred) {
        uint32_t old_didx = df.prev_ref & 0x1FFFFFFFu;
        const DeferredFuncDecl& odf = all_deferred[old_didx];
        const uint8_t*  kinds = ts.d_kind;
        const uint64_t* vals  = ts.d_val;
        const uint32_t* lens  = ts.d_len;
        uint32_t s1 = odf.start_pos, e1 = odf.end_pos;
        uint32_t s2 = df.start_pos,  e2 = df.end_pos;
        while (s1 < e1 && (__ldg(kinds + s1) == TK_EXTERN || __ldg(kinds + s1) == TK_EXTENSION || __ldg(kinds + s1) == TK_INLINE)) s1++;
        while (s2 < e2 && (__ldg(kinds + s2) == TK_EXTERN || __ldg(kinds + s2) == TK_EXTENSION || __ldg(kinds + s2) == TK_INLINE)) s2++;
        while (e1 > s1 && __ldg(kinds + e1 - 1u) == TK_SEMI) e1--;
        while (e2 > s2 && __ldg(kinds + e2 - 1u) == TK_SEMI) e2--;
        uint32_t n1 = (e1 > s1) ? (e1 - s1) : 0u;
        uint32_t n2 = (e2 > s2) ? (e2 - s2) : 0u;
        if (n1 > 0u && n1 == n2 && n1 <= 128u) {
            bool same = true;
            for (uint32_t k = 0u; k < n1; k++) {
                uint8_t k1 = __ldg(kinds + s1 + k);
                uint8_t k2 = __ldg(kinds + s2 + k);
                if (k1 != k2 || k1 == TK_STR || k1 == TK_FLOAT) { same = false; break; }
                if (k1 == TK_IDENT || k1 == TK_INT || k1 == TK_CHAR) {
                    if (__ldg(vals + s1 + k) != __ldg(vals + s2 + k) ||
                        __ldg(lens + s1 + k) != __ldg(lens + s2 + k)) {
                        same = false; break;
                    }
                }
            }
            if (same) return;
        }
    }
    check_deferred_func_redecl_dev(ts, df, env, pbuf, param_cap, all_deferred);
}

