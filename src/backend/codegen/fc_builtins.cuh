#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_primary_stmt_expr(int depth) {
    cur.pos += 2;
    push_scope();
    bool saved_term = stmt_terminated;
    ExprVal last = {TID_VOID, false, 0, 0};
    while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
        uint32_t before = cur.pos;
        if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
        if (cur.kind() == TK_IDENT && cur.tok_len() == 9u && dev_streq_cstr(cur.tok_str(), 9u, "__label__")) {
            cur.pos++;
            while (cur.pos < cur.end && cur.kind() == TK_IDENT) {
                declare_local_label(cur.tok_val(), cur.tok_off(), cur.tok_len());
                cur.pos++;
                if (!cur.match(TK_COMMA)) break;
            }
            expect_tok(TK_SEMI, "expected ';' after __label__ declaration");
            continue;
        }
        while (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON) {
            uint64_t lh = cur.tok_val();
            uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
            uint32_t lo = tag_cur_off(lo_raw);
            uint32_t lbl_sid = resolve_label_scope_id(lh, cur.src + lo_raw, ll);
            bool dup_lbl = false;
            for (uint32_t li = 0; li < num_labels; li++) {
                if (sc->labels[li].inline_id == lbl_sid && sc->labels[li].hash == lh && sc->labels[li].len == ll &&
                    dev_streq(tu_str_ptr(*env, cur.src, sc->labels[li].off), sc->labels[li].len, cur.src + lo_raw, ll)) {
                    dup_lbl = true; break;
                }
            }
            if (dup_lbl) {
                emit_err_slice_at(cur.pos, "duplicate label '", cur.src + lo_raw, ll, "'");
            }
            if (num_labels < FC_MAX_LABELS) sc->labels[num_labels++] = {lh, lo, ll, a.pos, lbl_sid};
            if (!dup_lbl) a.clabel(lo, ll, lbl_sid);
            cur.pos += 2;
        }
        if (cur.kind() == TK_RBRACE || cur.kind() == TK_EOF) break;
        if (cur.kind() == TK_SEMI) { cur.pos++; continue; }
        if (is_local_or_global_type_start()) {
            gen_local_decl(depth + 1);
        } else {
            bool is_ctrl = (cur.kind() == TK_IF || cur.kind() == TK_WHILE || cur.kind() == TK_FOR ||
                            cur.kind() == TK_DO || cur.kind() == TK_SWITCH || cur.kind() == TK_RETURN ||
                            cur.kind() == TK_GOTO || cur.kind() == TK_BREAK || cur.kind() == TK_CONTINUE ||
                            cur.kind() == TK_LBRACE || cur.kind() == TK_ASM || cur.kind() == TK_STATIC_ASSERT);
            if (is_ctrl) gen_stmt(depth + 1);
            else { last = gen_expr(depth + 1); cur.match(TK_SEMI); }
        }
        if (cur.pos == before) cur.pos++;
    }
    if (scope_depth > 0 && !stmt_terminated && has_cleanup_in(sc->scope_base[scope_depth - 1])) {
        uint32_t ldt = ty_decay(*env, last.type_id);
        bool lf = ty_is_float(env->types[ldt]);
        int32_t ctmp = alloc_stack(8, 8);
        if (lf) a.movsd_mx(RBP, ctmp, XMM0); else a.mov_mr64(RBP, ctmp, RAX);
        pop_scope(true, false);
        if (lf) a.movsd_xm(XMM0, RBP, ctmp); else a.mov_rm64(RAX, RBP, ctmp);
    } else {
        bool keep_agg = (last.type_id < env->max_types) &&
                        (ty_is_agg(env->types[last.type_id]) || env->types[last.type_id].kind == TY_ARRAY);
        pop_scope(false, !keep_agg);
    }
    stmt_terminated = saved_term;
    cur.match(TK_RBRACE);
    cur.match(TK_RPAREN);
    return last;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_gen_primary_complit(int depth, ExprVal& out) {
    TokCursor probe{cur.ts, cur.pos + 1, cur.end};
    LocalTypedefTable lt_p = get_ltabs();
    uint8_t pk0 = probe.kind();
    if (pk0 != TK_ATOMIC && pk0 != TK_TYPEOF_UNQUAL && !is_type_start(probe, *env, &lt_p)) return false;
    uint32_t save_p = cur.pos;
    uint32_t tid = parse_local_type_name(probe, 0, &lt_p);
    cur.pos = probe.pos;
    if (cur.kind() == TK_RPAREN && cur.kind(1) == TK_LBRACE) {
        cur.pos++; // consume ')'
        if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
            uint32_t cnt = count_init_array_len(cur, *env);
            tid = tu_make_array(*env, env->types[tid].base, cnt, true);
        }
        int32_t slot = (ty_is_agg(env->types[tid]) || env->types[tid].kind == TY_ARRAY || env->types[tid].size > 8u)
                           ? alloc_stack_escaped(env->types[tid].size, env->types[tid].align)
                           : alloc_stack(env->types[tid].size, env->types[tid].align);
        gen_local_init(tid, slot, false, depth + 1);
        if (ty_is_agg(env->types[tid]) || env->types[tid].kind == TY_ARRAY) a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
        else emit_load(tid, RBP, slot);
        out = {tid, true, 0, 0};
        return true;
    }
    cur.pos = save_p;
    return false;
}


// Shared C11 _Generic selection resolver (used by BOTH gen_primary_builtin AND gen_primary_addr for lvalue preservation!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::resolve_generic_selection(
    int depth, uint32_t& out_win_s, uint32_t& out_win_e, uint32_t& out_after)
{
    uint64_t pt_gen0 = prof ? clock64() : 0ULL;
    uint32_t gen_tok = cur.pos;
    cur.pos++; // consume _Generic
    expect_tok(TK_LPAREN, "expected '(' after '_Generic'");

    // Dry-run controlling expression under diag_suppress + rewind to obtain exact type & const_mask!
    // O(1) Fast-path for simple local identifier `_Generic(sk, ...)` (99% of Linux `container_of_const`!)
    uint32_t ctrl_s = cur.pos;
    uint32_t ctrl_e = ctrl_s;
    ExprVal ctrl{};
    bool fast_ctrl = false;
    if (cur.kind() == TK_IDENT && cur.kind(1) == TK_COMMA) {
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0 && (sc->locals[li].kind == 0 || sc->locals[li].kind == 1 || sc->locals[li].kind == 4)) {
            ctrl = {sc->locals[li].type_id, true, 0, 0, 0, 0, sc->local_const_mask[li] & 0x3Fu, sc->local_flags[li], cur.pos};
            cur.pos++;
            ctrl_e = cur.pos;
            fast_ctrl = true;
        }
    }
    if (!fast_ctrl) {
        uint32_t save_a = a.pos, save_r = a.num_relocs;
        bool save_ov = a.overflow;
        diag_suppress++;
        ctrl = gen_assign(depth + 1);
        diag_suppress--;
        ctrl_e = cur.pos;
        a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
    }

    // Lvalue conversion (ISO C11 §6.5.1.1p2): decay arrays/functions, strip top-level const and _Atomic!
    uint32_t ctrl_tid = ty_decay(*env, ctrl.type_id);
    ctrl_tid = tu_strip_atomic(*env, ctrl_tid);
    uint8_t ctrl_const = decay_const_mask(ctrl.type_id, ctrl.const_mask);
    ctrl_const &= ~1u;

    // Char, volatile, atomic-pointee & long-rank distinction:
    // ck: 0=non-ambiguous/typedef, 1=signed char, 2=plain char, 3=unsigned char, 4=long, 5=long long
    uint8_t ctrl_ck = 0u;
    uint8_t ctrl_vol = 0u;
    auto ptr_atom_mask = [&](uint32_t t) -> uint8_t {
        uint8_t m = 0u;
        int d = 0;
        while (d < 6 && t < env->max_types && env->types[t].kind == TY_PTR) {
            t = env->types[t].base;
            d++;
            if (t < env->max_types && env->types[t].is_atomic) m |= (uint8_t)(1u << d);
        }
        return m;
    };
    uint8_t ctrl_pam = ptr_atom_mask(ctrl_tid);

    auto scan_type_quals = [&](uint32_t ts, uint32_t te, uint8_t& out_cm, uint8_t& out_vm, uint8_t& out_ck) {
        uint8_t btd_cm = find_typedef_const_mask(ts, te);
        bool base_c = (btd_cm & 1u) != 0u, base_v = false;
        bool has_signed = false, has_unsigned = false, has_char = false, has_double = false;
        int nlong = 0;
        uint8_t p_const[6] = {0, 0, 0, 0, 0, 0};
        uint8_t p_vol[6]   = {0, 0, 0, 0, 0, 0};
        int nstars = 0, pd = 0, brd = 0;
        for (uint32_t p = ts; p < te; p++) {
            uint8_t tk = __ldg(cur.kinds + p);
            if (tk == TK_TYPEOF || tk == TK_TYPEOF_UNQUAL || tk == TK_ATOMIC || tk == TK_ALIGNAS || tk == TK_ATTRIBUTE) {
                if (p + 1u < te && __ldg(cur.kinds + p + 1u) == TK_LPAREN) {
                    int ad = 1; p += 2u;
                    while (p < te && ad > 0) {
                        uint8_t ak = __ldg(cur.kinds + p);
                        if (ak == TK_LPAREN) ad++; else if (ak == TK_RPAREN) ad--;
                        p++;
                    }
                    p--;
                }
                continue;
            }
            if (tk == TK_LPAREN) { pd++; continue; }
            if (tk == TK_RPAREN) { if (pd > 0) pd--; continue; }
            if (tk == TK_LBRACK) { brd++; continue; }
            if (tk == TK_RBRACK) { if (brd > 0) brd--; continue; }
            if (pd > 0 || brd > 0) continue;
            if (tk == TK_STAR) { if (nstars < 6) nstars++; }
            else if (tk == TK_CONST) {
                if (nstars == 0) base_c = true;
                else if (nstars <= 6) p_const[nstars - 1] = 1u;
            }
            else if (tk == TK_VOLATILE) {
                if (nstars == 0) base_v = true;
                else if (nstars <= 6) p_vol[nstars - 1] = 1u;
            }
            else if (tk == TK_SIGNED) has_signed = true;
            else if (tk == TK_UNSIGNED) has_unsigned = true;
            else if (tk == TK_CHAR_KW) has_char = true;
            else if (tk == TK_LONG) nlong++;
            else if (tk == TK_DOUBLE) has_double = true;
        }
        uint8_t cm = (nstars < 6) ? (uint8_t)((btd_cm << nstars) & 0x3Fu) : 0u;
        uint8_t vm = 0u;
        if (base_c && nstars < 6) cm |= (uint8_t)(1u << nstars);
        if (base_v && nstars < 6) vm |= (uint8_t)(1u << nstars);
        for (int si = 0; si < nstars; si++) {
            int depth_from_top = nstars - 1 - si;
            if (p_const[si] && depth_from_top < 6) cm |= (uint8_t)(1u << depth_from_top);
            if (p_vol[si]   && depth_from_top < 6) vm |= (uint8_t)(1u << depth_from_top);
        }
        out_cm = cm & 0x3Fu;
        out_vm = vm & 0x3Fu;
        if (has_char) out_ck = has_signed ? 1u : (has_unsigned ? 3u : 2u);
        else if (nlong >= 2 && !has_double) out_ck = 5u;
        else if (nlong == 1 && !has_double) out_ck = 4u;
        else out_ck = 0u;
    };

    {
        uint32_t ps = ctrl_s, pe = ctrl_e;
        peel_outer_parens(ps, pe);
        if (ps + 1u == pe) {
            uint8_t ck0 = __ldg(cur.kinds + ps);
            if (ck0 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + ps), cur.src + __ldg(cur.offs + ps), __ldg(cur.lens + ps));
                if (li >= 0) {
                    uint8_t lm = sc->local_const_mask[li];
                    uint8_t lf = sc->local_flags[li];
                    if (ctrl_const == 0u) ctrl_const = decay_const_mask(ctrl.type_id, lm & 0x3Fu) & ~1u;
                    ctrl_vol = decay_const_mask(ctrl.type_id, sc->local_vol_mask[li] & 0x3Fu) & ~1u;
                    ctrl_ck = (lm >> 6) & 3u;
                    if (ctrl_ck == 0u) {
                        if (lf & LVF_LLONG) ctrl_ck = 5u;
                        else if (lf & LVF_LONG) ctrl_ck = 4u;
                    }
                }
            } else if (ck0 == TK_STR) {
                uint16_t sfl = scan_str_concat_kind(ps);
                if (sfl & TF_UTF8) ctrl_ck = cf_is_c23(env->compile_flags) ? 3u : 2u;
                else if (!(sfl & (TF_WIDE | TF_CHAR16 | TF_CHAR32))) ctrl_ck = 2u;
            } else if (ck0 == TK_CHAR) {
                uint16_t cfl = __ldg(cur.ts->d_flags + ps);
                if (cfl & TF_UTF8) ctrl_ck = 3u;
            } else if (ck0 == TK_INT) {
                uint16_t ifl = __ldg(cur.ts->d_flags + ps);
                if (ifl & TF_LLONG) ctrl_ck = 5u;
                else if (ifl & TF_LONG) ctrl_ck = 4u;
            }
        } else if (ps + 2u == pe && __ldg(cur.kinds + ps) == TK_AMP && __ldg(cur.kinds + ps + 1u) == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + ps + 1u), cur.src + __ldg(cur.offs + ps + 1u), __ldg(cur.lens + ps + 1u));
            if (li >= 0) {
                uint8_t lm = sc->local_const_mask[li];
                uint8_t lf = sc->local_flags[li];
                ctrl_vol = (uint8_t)((sc->local_vol_mask[li] << 1) & 0x3Fu);
                ctrl_ck = (lm >> 6) & 3u;
                if (ctrl_ck == 0u) {
                    if (lf & LVF_LLONG) ctrl_ck = 5u;
                    else if (lf & LVF_LONG) ctrl_ck = 4u;
                }
            }
        } else if (ps < pe && __ldg(cur.kinds + ps) == TK_LPAREN && cur.ts->d_match) {
            uint32_t rp = __ldg(cur.ts->d_match + ps);
            if (rp != UINT32_MAX && rp + 1u < pe) {
                uint8_t dummy_cm = 0u, cast_vm = 0u;
                scan_type_quals(ps + 1u, rp, dummy_cm, cast_vm, ctrl_ck);
                ctrl_vol = cast_vm & ~1u;
            }
        }
        // Distinguish `long` vs `long long` for 64-bit integer expressions (e.g. `i + 2L` vs `i + 2LL`)
        if (ctrl_ck == 0u && (ctrl_tid == TID_I64 || ctrl_tid == TID_U64)) {
            bool saw_ll = false, saw_l = false;
            for (uint32_t qp = ps; qp < pe; qp++) {
                if (__ldg(cur.kinds + qp) == TK_INT) {
                    uint16_t ifl = __ldg(cur.ts->d_flags + qp);
                    if (ifl & TF_LLONG) saw_ll = true;
                    else if (ifl & TF_LONG) saw_l = true;
                }
            }
            if (saw_ll) ctrl_ck = 5u;
            else if (saw_l) ctrl_ck = 4u;
        }
        // If ctrl_tid is TY_U8 or ptr-to-TY_U8 and not already marked plain char, treat as unsigned char (3)
        if (ctrl_ck == 0u) {
            uint32_t base_c_tid = (env->types[ctrl_tid].kind == TY_PTR) ? env->types[ctrl_tid].base : ctrl_tid;
            if (base_c_tid < env->max_types && env->types[base_c_tid].kind == TY_U8) ctrl_ck = 3u;
        }
    }

    expect_tok(TK_COMMA, "expected ',' in '_Generic'");

    struct GenAssocRec { uint32_t tid; uint8_t cm; uint8_t vm; uint8_t pam; uint8_t ck; uint8_t is_atom; };
    GenAssocRec seen[32];
    uint32_t n_seen = 0;

    uint32_t win_s = UINT32_MAX, win_e = UINT32_MAX;
    uint32_t def_s = UINT32_MAX, def_e = UINT32_MAX;
    bool has_default = false;
    LocalTypedefTable lt = get_ltabs();

    while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
        uint32_t assoc_tok = cur.pos;
        bool is_def = cur.match(TK_DEFAULT);
        uint32_t cand_tid = TID_VOID;
        uint8_t cand_cm = 0u, cand_vm = 0u, cand_pam = 0u, cand_ck = 0u, cand_atom = 0u;
        if (is_def) {
            if (has_default) {
                emit_err_at(assoc_tok, "duplicate 'default' association in generic selection");
            }
            has_default = true;
        } else {
            uint32_t ts = cur.pos;
            TokCursor tc = cur;
            cand_tid = parse_local_type_name(tc, 0, &lt, &cand_cm);
            cur.pos = tc.pos;
            uint32_t te = cur.pos;
            uint8_t scanned_cm = 0u;
            scan_type_quals(ts, te, scanned_cm, cand_vm, cand_ck);
            cand_cm |= scanned_cm;
            cand_atom = (cand_tid < env->max_types) ? env->types[cand_tid].is_atomic : 0u;
            cand_pam  = ptr_atom_mask(cand_tid);
            // Check duplicate / compatible association (ISO C11 §6.5.1.1p2)
            for (uint32_t si = 0; si < n_seen; si++) {
                if (seen[si].is_atom == cand_atom &&
                    seen[si].cm == cand_cm &&
                    seen[si].vm == cand_vm &&
                    seen[si].pam == cand_pam &&
                    ty_are_compatible(*env, seen[si].tid, cand_tid) &&
                    (seen[si].ck == 0u || cand_ck == 0u || seen[si].ck == cand_ck)) {
                    emit_err_at(assoc_tok, "type in _Generic association is compatible with previously specified type");
                    break;
                }
            }
            if (n_seen < 32u) seen[n_seen++] = {cand_tid, cand_cm, cand_vm, cand_pam, cand_ck, cand_atom};
        }
        expect_tok(TK_COLON, "expected ':' in generic association");
        uint32_t es = cur.pos;
        skip_dead_expr(TK_COMMA, TK_RPAREN);
        uint32_t ee = cur.pos;
        if (is_def) {
            if (def_s == UINT32_MAX) { def_s = es; def_e = ee; }
        } else if (win_s == UINT32_MAX &&
                   cand_atom == 0u &&
                   ty_are_compatible(*env, ctrl_tid, cand_tid) &&
                   ctrl_const == cand_cm &&
                   ctrl_vol == cand_vm &&
                   ctrl_pam == cand_pam &&
                   (ctrl_ck == 0u || cand_ck == 0u || ctrl_ck == cand_ck)) {
            win_s = es;
            win_e = ee;
        }
        if (!cur.match(TK_COMMA)) break;
    }
    expect_tok(TK_RPAREN, "expected ')' at end of '_Generic'");
    out_after = cur.pos;

    if (win_s == UINT32_MAX) {
        if (def_s != UINT32_MAX) {
            win_s = def_s;
            win_e = def_e;
        } else {
            emit_err_at(gen_tok, "controlling expression type is not compatible with any generic association type");
            return false;
        }
    }
    out_win_s = win_s;
    out_win_e = win_e;
    if (prof) { prof->clk_generic += (clock64() - pt_gen0); prof->cnt_generic++; }
    return true;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_primary_builtin(uint8_t k, int depth) {
    // ---- Compiler Builtins (va_start, va_arg, va_end, va_copy, offsetof, expect, bswap, clz, ctz, popcount) ----
    if (k == TK_BUILTIN_VA_START) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal ap = gen_assign(depth + 1); // evaluates va_list address (decays to ptr!) in RAX
        (void)ap;
        cur.match(TK_COMMA);
        // Skip `last` parameter expression without clobbering RAX!
        int pd = 0;
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
            cur.pos++;
        }
        cur.match(TK_RPAREN);
        // SysV va_list layout: { uint32 gp_offset; uint32 fp_offset; void* overflow_arg_area; void* reg_save_area; }
        a.mov_ri32(RCX, va_gp_start);
        a.mov_mr32(RAX, 0, RCX);
        a.mov_ri32(RCX, va_fp_start);
        a.mov_mr32(RAX, 4, RCX);
        if (rsa_rbp_off != 0) {
            a.mov_rm64(RCX, RBP, rsa_rbp_off + 176);
            a.add_ri64(RCX, va_overflow_off);
        } else {
            a.lea(RCX, RBP, va_overflow_off);
        }
        a.mov_mr64(RAX, 8, RCX);
        a.lea(RCX, RBP, rsa_rbp_off, 176u);
        a.mov_mr64(RAX, 16, RCX);
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_VA_END) {
        cur.pos++;
        if (cur.match(TK_LPAREN)) {
            if (cur.kind() != TK_RPAREN) gen_assign(depth + 1);
            cur.match(TK_RPAREN);
        }
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_VA_COPY) {
        cur.pos++; cur.match(TK_LPAREN);
        gen_assign(depth + 1); // dst ptr in RAX
        a.push(RAX);
        cur.match(TK_COMMA);
        gen_assign(depth + 1); // src ptr in RAX
        a.pop(RCX);            // dst in RCX
        for (int off = 0; off < 24; off += 8) {
            a.mov_rm64(RDX, RAX, off);
            a.mov_mr64(RCX, off, RDX);
        }
        cur.match(TK_RPAREN);
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_VA_ARG) {
        cur.pos++; cur.match(TK_LPAREN);
        gen_assign(depth + 1); // ap pointer in RAX
        a.push(RAX);
        cur.match(TK_COMMA);
        LocalTypedefTable lt = get_ltabs();
        uint32_t vtid = parse_type_name(cur, *env, 0, &lt);
        cur.match(TK_RPAREN);
        a.pop(R10); // ap pointer in R10

        const TypeRec& vt = env->types[vtid];
        if (ty_is_float(vt)) {
            if (vt.kind == TY_F80) {
                // long double (16B, align 16) is passed in memory (overflow_arg_area) in SysV AMD64
                a.mov_rm64(RDX, R10, 8);
                a.add_ri64(RDX, 15);
                a.and_ri64(RDX, -16);
                a.lea(RCX, RDX, 16);
                a.mov_mr64(R10, 8, RCX);
                emit_load(vtid, RDX, 0);
            } else {
                // Check fp_offset ([R10+4]) <= 160
                a.mov_rm32(RCX, R10, 4);
                a.cmp_ri32(RCX, 160);
                uint32_t j_ovf = a.jcc_rel32(CC_A);
                a.mov_rm64(RDX, R10, 16); // reg_save_area
                a.add_rr64(RDX, RCX);
                a.add_ri64(RCX, 16);
                a.mov_mr32(R10, 4, RCX);
                uint32_t j_load = a.jmp_rel32();
                a.patch_branch(j_ovf, a.pos);
                a.mov_rm64(RDX, R10, 8);  // overflow_arg_area
                a.lea(RCX, RDX, 8);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_load, a.pos);
                emit_load(vtid, RDX, 0);
            }
        } else if (!ty_is_agg(vt)) {
            // Integer/pointer: check gp_offset ([R10+0]) <= 40
            a.mov_rm32(RCX, R10, 0);
            a.cmp_ri32(RCX, 40);
            uint32_t j_ovf = a.jcc_rel32(CC_A);
            a.mov_rm64(RDX, R10, 16); // reg_save_area
            a.add_rr64(RDX, RCX);
            a.add_ri64(RCX, 8);
            a.mov_mr32(R10, 0, RCX);
            uint32_t j_load = a.jmp_rel32();
            a.patch_branch(j_ovf, a.pos);
            a.mov_rm64(RDX, R10, 8);
            a.lea(RCX, RDX, 8);
            a.mov_mr64(R10, 8, RCX);
            a.patch_branch(j_load, a.pos);
            emit_load(vtid, RDX, 0);
        } else if (vt.size == 0) {
            // Empty struct: leave ap unchanged, return valid stack address
            int32_t tmp_slot = alloc_stack(8, 8);
            a.lea(RAX, RBP, tmp_slot, 8u);
        } else {
            // System V AMD64 §3.5.7 Aggregate va_arg: register-passed <=16B structs vs overflow_arg_area!
            SysvClass cls = classify_sysv_agg(*env, vtid);
            uint32_t step = (vt.size + 7u) & ~7u;
            if (cls.n_eightbytes == 1 || cls.n_eightbytes == 2) {
                int n_gp = (cls.lo == SYSV_INT ? 1 : 0) + (cls.n_eightbytes == 2 && cls.hi == SYSV_INT ? 1 : 0);
                int n_fp = (cls.lo == SYSV_SSE ? 1 : 0) + (cls.n_eightbytes == 2 && cls.hi == SYSV_SSE ? 1 : 0);
                int32_t tmp_slot = alloc_stack(16, 16);
                uint32_t j_ovf1 = UINT32_MAX, j_ovf2 = UINT32_MAX;
                if (n_gp > 0) {
                    a.mov_rm32(RCX, R10, 0);
                    a.cmp_ri32(RCX, (int32_t)(48 - n_gp * 8));
                    j_ovf1 = a.jcc_rel32(CC_A);
                }
                if (n_fp > 0) {
                    a.mov_rm32(RDX, R10, 4);
                    a.cmp_ri32(RDX, (int32_t)(176 - n_fp * 16));
                    j_ovf2 = a.jcc_rel32(CC_A);
                }
                // Both GP and FP slots fit in reg_save_area!
                a.mov_rm64(R11, R10, 16); // reg_save_area
                // Eightbyte 0 -> [RBP + tmp_slot]
                if (cls.lo == SYSV_INT) {
                    a.mov_rm32(RCX, R10, 0);
                    a.mov_rr64(RAX, R11); a.add_rr64(RAX, RCX);
                    a.mov_rm64(RAX, RAX, 0);
                    a.mov_mr64(RBP, tmp_slot, RAX);
                    a.add_ri32(RCX, 8);
                    a.mov_mr32(R10, 0, RCX);
                } else {
                    a.mov_rm32(RDX, R10, 4);
                    a.mov_rr64(RAX, R11); a.add_rr64(RAX, RDX);
                    a.mov_rm64(RAX, RAX, 0);
                    a.mov_mr64(RBP, tmp_slot, RAX);
                    a.add_ri32(RDX, 16);
                    a.mov_mr32(R10, 4, RDX);
                }
                // Eightbyte 1 -> [RBP + tmp_slot + 8]
                if (cls.n_eightbytes == 2) {
                    if (cls.hi == SYSV_INT) {
                        a.mov_rm32(RCX, R10, 0);
                        a.mov_rr64(RAX, R11); a.add_rr64(RAX, RCX);
                        a.mov_rm64(RAX, RAX, 0);
                        a.mov_mr64(RBP, tmp_slot + 8, RAX);
                        a.add_ri32(RCX, 8);
                        a.mov_mr32(R10, 0, RCX);
                    } else {
                        a.mov_rm32(RDX, R10, 4);
                        a.mov_rr64(RAX, R11); a.add_rr64(RAX, RDX);
                        a.mov_rm64(RAX, RAX, 0);
                        a.mov_mr64(RBP, tmp_slot + 8, RAX);
                        a.add_ri32(RDX, 16);
                        a.mov_mr32(R10, 4, RDX);
                    }
                }
                a.lea(RAX, RBP, tmp_slot, 16u);
                uint32_t j_done = a.jmp_rel32();
                // Overflow branch: read from overflow_arg_area
                if (j_ovf1 != UINT32_MAX) a.patch_branch(j_ovf1, a.pos);
                if (j_ovf2 != UINT32_MAX) a.patch_branch(j_ovf2, a.pos);
                a.mov_rm64(RAX, R10, 8);
                if (vt.align > 8) {
                    uint32_t al = vt.align;
                    a.add_ri64(RAX, (int32_t)(al - 1u));
                    a.and_ri64(RAX, -(int32_t)al);
                }
                a.lea(RCX, RAX, (int32_t)step);
                a.mov_mr64(R10, 8, RCX);
                a.patch_branch(j_done, a.pos);
            } else {
                // >16B or SYSV_MEM aggregate: always via overflow_arg_area
                a.mov_rm64(RAX, R10, 8);
                if (vt.align > 8) {
                    uint32_t al = vt.align;
                    a.add_ri64(RAX, (int32_t)(al - 1u));
                    a.and_ri64(RAX, -(int32_t)al);
                }
                a.lea(RCX, RAX, (int32_t)step);
                a.mov_mr64(R10, 8, RCX);
            }
        }
        return {vtid, false, 0, 0};
    }
    if (k == TK_BUILTIN_OFFSETOF) {
        cur.pos++;
        cur.match(TK_LPAREN);
        LocalTypedefTable lt = get_ltabs();
        uint32_t cur_tid = parse_type_name(cur, *env, 0, &lt);
        cur.match(TK_COMMA);
        uint64_t const_off = 0;
        bool has_dyn = false;
        while (cur.pos < cur.end && cur.kind() != TK_RPAREN) {
            if (cur.kind() == TK_DOT) cur.pos++;
            if (cur.kind() == TK_IDENT) {
                FieldRec f{}; uint32_t ex = 0;
                if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex)) {
                    const_off += (uint64_t)(f.offset + ex);
                    cur_tid = f.type_id;
                }
                cur.pos++;
            } else if (cur.kind() == TK_LBRACK) {
                cur.pos++;
                uint32_t elem_sz = 1;
                if (env->types[cur_tid].kind == TY_ARRAY) {
                    cur_tid = env->types[cur_tid].base;
                    elem_sz = env->types[cur_tid].size;
                }
                uint32_t idx_s = cur.pos, idx_e = idx_s;
                {
                    int bd = 1;
                    while (idx_e < cur.end && bd > 0) {
                        uint8_t tk = cur.kinds[idx_e];
                        if (tk == TK_LBRACK) bd++;
                        else if (tk == TK_RBRACK) { bd--; if (bd == 0) break; }
                        idx_e++;
                    }
                }
                int64_t cidx = 0;
                if (is_range_pure_const(idx_s, idx_e, cidx)) {
                    const_off += (uint64_t)(cidx * (int64_t)elem_sz);
                    cur.pos = (idx_e < cur.end) ? (idx_e + 1) : idx_e;
                } else {
                    if (has_dyn) a.push(RAX);
                    ExprVal iv = gen_expr(depth + 1);
                    cur.match(TK_RBRACK);
                    emit_cast(iv.type_id, TID_U64);
                    if (elem_sz == 0) a.mov_ri64(RAX, 0);
                    else if (elem_sz > 1) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                    if (has_dyn) {
                        a.pop(RCX);
                        a.add_rr64(RAX, RCX);
                    }
                    has_dyn = true;
                }
            } else break;
        }
        cur.match(TK_RPAREN);
        if (!has_dyn) {
            a.mov_ri64(RAX, const_off);
        } else if (const_off != 0) {
            if (const_off <= 0x7FFFFFFFULL) a.add_ri64(RAX, (int32_t)const_off);
            else { a.mov_ri64(RCX, const_off); a.add_rr64(RAX, RCX); }
        }
        return {TID_U64, false, 0, 0};
    }
    if (k == TK_BUILTIN_EXPECT) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        if (cur.match(TK_COMMA)) {
            uint32_t e2_s = cur.pos;
            uint32_t e2_e = e2_s;
            {
                int pd = 0;
                while (e2_e < cur.end) {
                    uint8_t tk = __ldg(cur.kinds + e2_e);
                    if (tk == TK_LPAREN) pd++;
                    else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
                    e2_e++;
                }
            }
            int64_t dummy_exp = 0;
            if (e2_s < e2_e && is_range_pure_const(e2_s, e2_e, dummy_exp)) {
                cur.pos = e2_e;
            } else {
                a.push(RAX);
                gen_assign(depth + 1);
                a.pop(RAX);
            }
        }
        cur.match(TK_RPAREN);
        return v;
    }
    if (k == TK_BUILTIN_CONSTANT_P) {
        cur.pos++;
        int64_t is_c = 0;
        if (cur.kind() == TK_LPAREN) {
            uint32_t arg_s = cur.pos + 1;
            cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            uint32_t arg_e = (cur.pos > arg_s) ? (cur.pos - 1) : arg_s;
            int64_t dummy = 0;
            if (is_range_pure_const(arg_s, arg_e, dummy)) is_c = 1;
        }
        a.mov_ri64(RAX, (uint64_t)is_c);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_BUILTIN_CHOOSE_EXPR) {
        cur.pos++; cur.match(TK_LPAREN);
        int64_t cond = parse_const_expr(cur, *env, 0);
        cur.match(TK_COMMA);
        ExprVal res{TID_I32, false, 0, 0};
        if (cond) {
            res = gen_assign(depth + 1);
            cur.match(TK_COMMA);
            skip_dead_expr(TK_RPAREN);
        } else {
            skip_dead_expr(TK_COMMA, TK_RPAREN);
            cur.match(TK_COMMA);
            res = gen_assign(depth + 1);
        }
        cur.match(TK_RPAREN);
        return res;
    }
    if (k == TK_BUILTIN_TYPES_COMPAT) {
        cur.pos++; cur.match(TK_LPAREN);
        LocalTypedefTable lt = get_ltabs();
        uint32_t ts1 = cur.pos;
        uint32_t t1 = parse_type_name(cur, *env, 0, &lt);
        uint32_t te1 = cur.pos;
        cur.match(TK_COMMA);
        uint32_t ts2 = cur.pos;
        uint32_t t2 = parse_type_name(cur, *env, 0, &lt);
        uint32_t te2 = cur.pos;
        cur.match(TK_RPAREN);
        bool compat = ty_are_compatible(*env, t1, t2) &&
                      (scan_type_ptr_quals(cur, ts1, te1) == scan_type_ptr_quals(cur, ts2, te2));
        a.mov_ri64(RAX, compat ? 1ULL : 0ULL);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_GENERIC) {
        uint32_t ws = 0, we = 0, after_generic = 0;
        if (!resolve_generic_selection(depth, ws, we, after_generic)) {
            cur.pos = after_generic;
            return {TID_I32, false, 0, 0};
        }
        TokCursor saved_c = cur;
        cur.pos = ws;
        cur.end = we;
        ExprVal res = gen_assign(depth + 1);
        cur = saved_c;
        cur.pos = after_generic;
        return res;
    }
    if (k == TK_BUILTIN_UNREACHABLE) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_TRAP) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        a.ud2();
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_PREFETCH) {
        cur.pos++;
        if (cur.match(TK_LPAREN)) {
            while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
                uint32_t bp = cur.pos;
                gen_assign(depth + 1);
                if (!cur.match(TK_COMMA)) break;
                if (cur.pos == bp) cur.pos++;
            }
            cur.match(TK_RPAREN);
        }
        return {TID_VOID, false, 0, 0};
    }
    if (k == TK_BUILTIN_EXTRACT_RET) {
        cur.pos++; cur.match(TK_LPAREN);
        gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        return {tu_make_ptr(*env, TID_VOID), false, 0, 0};
    }
    if (k == TK_BUILTIN_FFS || k == TK_BUILTIN_FFSLL) {
        cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
        if (k == TK_BUILTIN_FFS) a.test_rr32(RAX, RAX); else a.test_rr64(RAX, RAX);
        uint32_t jz = a.jcc_rel32(CC_E);
        if (k == TK_BUILTIN_FFS) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
        a.add_ri32(RAX, 1);
        uint32_t je = a.jmp_rel32();
        a.patch_branch(jz, a.pos);
        a.mov_ri32(RAX, 0);
        a.patch_branch(je, a.pos);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_BUILTIN_OBJ_SIZE) {
        cur.pos++; cur.match(TK_LPAREN);
        uint32_t arg_s = cur.pos;
        skip_dead_expr(TK_COMMA, TK_RPAREN);
        uint32_t arg_e = cur.pos;
        int64_t os_type = 0;
        if (cur.match(TK_COMMA)) os_type = parse_const_expr(cur, *env, 0);
        cur.match(TK_RPAREN);
        uint64_t os_size = (os_type & 2) ? 0ULL : ~0ULL;  // unknown
        if (os_type & 1) {
            // The closest object that the pointer is in: known here if the operand is an array.
            // Outside of the kernel the last array of a struct behind a pointer can be longer than declared.
            bool by_ptr = false;
            for (uint32_t p = arg_s; p < arg_e; p++) {
                uint8_t ak = cur.kinds[p];
                if (ak == TK_ARROW || ak == TK_STAR || ak == TK_LBRACK) by_ptr = true;
            }
            if (!by_ptr || is_kernel_model()) {
                // The operand is not evaluated: only its type is used, and its code is dropped.
                TokCursor after = cur;
                uint32_t save_a = a.pos, save_r = a.num_relocs;
                bool save_ov = a.overflow;
                cur.pos = arg_s; cur.end = arg_e;
                diag_suppress++;
                ExprVal v = gen_unary(depth + 1);
                diag_suppress--;
                const TypeRec& vt = env->types[v.type_id];
                if (cur.pos == arg_e && vt.kind == TY_ARRAY && vt.is_complete && vt.size > 0) os_size = vt.size;
                a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
                cur = after;
            }
        }
        a.mov_ri64(RAX, os_size);
        return {TID_U64, false, 0, 0};
    }
    if (k == TK_BUILTIN_RET_ADDR) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        a.mov_rm64(RAX, RBP, 8);
        return {TID_VOIDPTR, false, 0, 0};
    }
    if (k == TK_BUILTIN_FRAME_ADDR) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        a.mov_rr64(RAX, RBP);
        return {TID_VOIDPTR, false, 0, 0};
    }
    if (k == TK_BUILTIN_ALLOCA) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal szv = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, szv.type_id), TID_U64);
        a.add_ri64(RAX, 15);
        a.and_ri64(RAX, -16);
        a.sub_rr64(RSP, RAX);
        a.mov_rr64(RAX, RSP);
        return {TID_VOIDPTR, false, 0, 0};
    }
    if (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMMOVE ||
        k == TK_BUILTIN_MEMCMP || k == TK_BUILTIN_STRLEN) {
        uint32_t bi_tok = cur.pos;
        cur.pos++;
        uint32_t rt = (k == TK_BUILTIN_MEMCMP) ? TID_I32 :
                      (k == TK_BUILTIN_STRLEN) ? TID_U64 : TID_VOIDPTR;
        if (cf_opt_level(env->compile_flags) >= 2u && cur.kind() == TK_LPAREN &&
            (k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET || k == TK_BUILTIN_MEMCMP)) {
            uint8_t mop = (k == TK_BUILTIN_MEMCPY) ? 1u : ((k == TK_BUILTIN_MEMSET) ? 2u : 3u);
            ExprVal mv{};
            if (try_inline_mem_builtin(mop, rt, bi_tok, depth, mv)) return mv;
        }
        const char* fn = (k == TK_BUILTIN_MEMCPY) ? "memcpy" :
                         (k == TK_BUILTIN_MEMSET) ? "memset" :
                         (k == TK_BUILTIN_MEMMOVE) ? "memmove" :
                         (k == TK_BUILTIN_MEMCMP) ? "memcmp" : "strlen";
        uint32_t flen = (k == TK_BUILTIN_MEMMOVE) ? 7u : 6u;
        int32_t sid = find_or_add_extern_func(fn, flen, rt);
        if (sid >= 0) return gen_call(env->syms[sid].type_id, sid, depth + 1, bi_tok);
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        return {rt, false, 0, 0};
    }
    if (k == TK_BUILTIN_ADD_OVF || k == TK_BUILTIN_SUB_OVF || k == TK_BUILTIN_MUL_OVF) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal va = gen_assign(depth + 1);
        uint32_t ta = ty_decay(*env, va.type_id);
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal vb = gen_assign(depth + 1);
        uint32_t tb = ty_decay(*env, vb.type_id);
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal vp = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t dt = ty_decay(*env, vp.type_id);
        uint32_t res_tid = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_U64;
        const TypeRec& rt = env->types[res_tid];
        bool a_u = (env->types[ta].is_unsigned != 0 || env->types[ta].kind == TY_BOOL);
        bool b_u = (env->types[tb].is_unsigned != 0 || env->types[tb].kind == TY_BOOL);
        a.mov_rr64(R10, RAX); // res_ptr
        a.pop(R11);           // b_lo
        a.pop(R8);            // a_lo
        // Sign/zero-extend a -> (R9:R8) and b -> (RDX:R11) into exact 128-bit signed two's complement!
        if (a_u) a.xor_rr32(R9, R9);
        else { a.mov_rr64(R9, R8); a.sar_i64(R9, 63); }
        if (b_u) a.xor_rr32(RDX, RDX);
        else { a.mov_rr64(RDX, R11); a.sar_i64(RDX, 63); }

        // Compute exact 128-bit signed result in (RCX:RAX) = (res_hi:res_lo)
        if (k == TK_BUILTIN_ADD_OVF) {
            a.mov_rr64(RAX, R8);
            a.add_rr64(RAX, R11);
            a.setcc(CC_B, RCX);
            a.add_rr64(RCX, R9);
            a.add_rr64(RCX, RDX);
        } else if (k == TK_BUILTIN_SUB_OVF) {
            a.mov_rr64(RAX, R8);
            a.sub_rr64(RAX, R11);
            a.setcc(CC_B, RCX);
            a.sub_rr64(R9, RDX);
            a.sub_rr64(R9, RCX);
            a.mov_rr64(RCX, R9);
        } else {
            // Exact 128-bit signed product: (u_hi + a_hi*b_lo + b_hi*a_lo) : u_lo
            a.imul_rr64(R9, R11);
            a.imul_rr64(RDX, R8);
            a.add_rr64(R9, RDX);
            a.mov_rr64(RAX, R8);
            a.mul64(R11);
            a.mov_rr64(RCX, RDX);
            a.add_rr64(RCX, R9);
        }

        // Store wrapped result into *res_ptr and test exact representability in res_tid!
        if (rt.kind == TY_BOOL) {
            a.mov_rr64(RDX, RAX);
            a.and_ri32(RDX, 1);
            a.mov_mr8(R10, 0, RDX);
            a.mov_rr64(RDX, RAX);
            a.shr_i64(RDX, 1);
            a.or_rr64(RCX, RDX);
            a.test_rr64(RCX, RCX);
            a.setcc(CC_NE, RAX);
        } else {
            emit_store(res_tid, R10, 0);
            uint32_t rw = rt.size;
            if (rt.is_unsigned) {
                if (rw == 1) { a.shr_i64(RAX, 8);  a.or_rr64(RCX, RAX); }
                else if (rw == 2) { a.shr_i64(RAX, 16); a.or_rr64(RCX, RAX); }
                else if (rw == 4) { a.shr_i64(RAX, 32); a.or_rr64(RCX, RAX); }
                a.test_rr64(RCX, RCX);
                a.setcc(CC_NE, RAX);
            } else {
                if (rw == 1) a.movsx_rr8(RDX, RAX);
                else if (rw == 2) a.movsx_rr16(RDX, RAX);
                else if (rw == 4) a.movsxd_rr(RDX, RAX);
                else a.mov_rr64(RDX, RAX);
                a.xor_rr64(RAX, RDX);
                a.sar_i64(RDX, 63);
                a.xor_rr64(RCX, RDX);
                a.or_rr64(RAX, RCX);
                a.test_rr64(RAX, RAX);
                a.setcc(CC_NE, RAX);
            }
        }
        return {TID_BOOL, false, 0, 0};
    }
    if (k == TK_BUILTIN_BSWAP16 || k == TK_BUILTIN_BSWAP32 || k == TK_BUILTIN_BSWAP64) {
        cur.pos++; cur.match(TK_LPAREN);
        gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        if (k == TK_BUILTIN_BSWAP16) {
            a.movzx_rr16(RAX, RAX);
            a.bswap32(RAX);
            a.shr_i32(RAX, 16);
            return {TID_U16, false, 0, 0};
        } else if (k == TK_BUILTIN_BSWAP32) {
            a.bswap32(RAX); return {TID_U32, false, 0, 0};
        } else {
            a.bswap64(RAX); return {TID_U64, false, 0, 0};
        }
    }
    if (k == TK_BUILTIN_CLZ || k == TK_BUILTIN_CLZLL) {
        cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
        if (k == TK_BUILTIN_CLZ) { a.bsr32(RAX, RAX); a.xor_ri64(RAX, 31); }
        else { a.bsr64(RAX, RAX); a.xor_ri64(RAX, 63); }
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_BUILTIN_CTZ || k == TK_BUILTIN_CTZLL) {
        cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
        if (k == TK_BUILTIN_CTZ) a.bsf32(RAX, RAX); else a.bsf64(RAX, RAX);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_BUILTIN_POPCOUNT || k == TK_BUILTIN_POPCOUNTLL) {
        cur.pos++; cur.match(TK_LPAREN); gen_assign(depth + 1); cur.match(TK_RPAREN);
        if (k == TK_BUILTIN_POPCOUNT) a.popcnt32(RAX, RAX); else a.popcnt64(RAX, RAX);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_BUILTIN_INF) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        emit_float_imm(0x7FF0000000000000ULL, false);
        return {TID_F64, false, 0, 0};
    }
    if (k == TK_BUILTIN_NAN) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        emit_float_imm(0x7FF8000000000000ULL, false);
        return {TID_F64, false, 0, 0};
    }

    if (k == TK_INVALID) {
        err_code = 1;
    } else {
        emit_err_at(cur.pos, "expected expression");
    }
    return {TID_I32, false, 0, 0};
}


// GCC __builtin_classify_type integer classification codes
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ int64_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::classify_type_gcc(uint32_t tid) const {
    if (tid >= env->max_types) return 1;
    uint8_t tk = env->types[tid].kind;
    if (tk == TY_ARRAY || tk == TY_FUNC || tk == TY_PTR || tk == TY_VA_LIST) return 5;
    if (tk == TY_VOID) return 0;
    if ((tk >= TY_BOOL && tk <= TY_U64) || tk == TY_ENUM || tk == TY_I128 || tk == TY_U128) return 1;
    if (tk == TY_F32 || tk == TY_F64 || tk == TY_F80) return 8;
    if (tk == TY_STRUCT) return 12;
    if (tk == TY_UNION) return 13;
    return -1;
}


// Hardware x86-64 lowering for all GCC/Clang/C11 `__atomic_*` and legacy `__sync_*` intrinsics!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_gen_atomic_builtin(
    const char* nm, uint32_t nl, int depth, ExprVal& out_val)
{
    bool is_c11_pfx    = (nl > 13u && dev_streq_cstr(nm, 13u, "__c11_atomic_"));
    bool is_atomic_pfx = (is_c11_pfx || (nl > 9u && dev_streq_cstr(nm, 9u, "__atomic_")));
    bool is_sync_pfx   = (!is_atomic_pfx && nl > 7u && dev_streq_cstr(nm, 7u, "__sync_"));
    if (!is_atomic_pfx && !is_sync_pfx) return false;

    auto get_pointee_tid = [&](uint32_t ptr_tid) -> uint32_t {
        uint32_t dt = ty_decay(*env, ptr_tid);
        if (dt < env->max_types && env->types[dt].kind == TY_PTR) {
            return tu_strip_atomic(*env, env->types[dt].base);
        }
        return TID_I64;
    };
    auto normalize_rax_to = [&](uint32_t tid) {
        const TypeRec& t = env->types[tid];
        if (t.kind == TY_F32) { a.movd_xr(XMM0, RAX); return; }
        if (t.kind == TY_F64) { a.movq_xr(XMM0, RAX); return; }
        if (t.kind == TY_BOOL) { a.movzx_rr8(RAX, RAX); a.test_rr32(RAX, RAX); a.setcc(CC_NE, RAX); }
        else if (t.kind == TY_I8)  a.movsx_rr8(RAX, RAX);
        else if (t.kind == TY_U8)  a.movzx_rr8(RAX, RAX);
        else if (t.kind == TY_I16) a.movsx_rr16(RAX, RAX);
        else if (t.kind == TY_U16) a.movzx_rr16(RAX, RAX);
        else if (t.kind == TY_I32 || (t.kind == TY_ENUM && !t.is_unsigned && t.size == 4u)) a.movsxd_rr(RAX, RAX);
        else if (t.kind == TY_U32 || (t.kind == TY_ENUM && t.is_unsigned && t.size == 4u))  a.mov_rr32(RAX, RAX);
    };
    auto skip_trailing_args = [&]() {
        while (cur.match(TK_COMMA)) {
            gen_assign(depth + 1);
        }
        cur.match(TK_RPAREN);
    };

    if (is_atomic_pfx) {
        uint32_t pfx_len = is_c11_pfx ? 13u : 9u;
        const char* an = nm + pfx_len;
        uint32_t al = nl - pfx_len;

        // __atomic_thread_fence(mo) / __atomic_signal_fence(mo)
        if ((al == 12u && dev_streq_cstr(an, 12u, "thread_fence")) ||
            (al == 12u && dev_streq_cstr(an, 12u, "signal_fence"))) {
            bool is_thread = (an[0] == 't');
            cur.pos++; cur.match(TK_LPAREN);
            if (cur.kind() != TK_RPAREN) gen_assign(depth + 1);
            cur.match(TK_RPAREN);
            if (is_thread) emit_mfence();
            else a.asm_barrier();
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_always_lock_free(size, ptr) / __atomic_is_lock_free(size, ptr)
        if ((al == 16u && dev_streq_cstr(an, 16u, "always_lock_free")) ||
            (al == 12u && dev_streq_cstr(an, 12u, "is_lock_free"))) {
            cur.pos++; cur.match(TK_LPAREN);
            uint32_t sz_s = cur.pos;
            ExprVal sv = gen_assign(depth + 1);
            uint32_t sz_e = cur.pos;
            a.push(RAX);
            if (cur.match(TK_COMMA)) {
                if (al == 16u) skip_dead_expr(TK_RPAREN); // ptr unevaluated in always_lock_free
                else gen_assign(depth + 1);
            }
            cur.match(TK_RPAREN);
            a.pop(RAX);
            int64_t csz = 0;
            if (is_range_pure_const(sz_s, sz_e, csz)) {
                a.mov_ri32(RAX, (csz == 1 || csz == 2 || csz == 4 || csz == 8) ? 1u : 0u);
            } else {
                emit_cast(ty_decay(*env, sv.type_id), TID_U64);
                // Check sz in {1, 2, 4, 8}: (sz <= 8) && (sz != 0) && ((sz & (sz - 1)) == 0)
                a.cmp_ri64(RAX, 8);
                uint32_t j_no1 = a.jcc_rel32(CC_A);
                a.test_rr64(RAX, RAX);
                uint32_t j_no2 = a.jcc_rel32(CC_E);
                a.lea(RCX, RAX, -1);
                a.test_rr64(RAX, RCX);
                a.setcc(CC_E, RAX);
                uint32_t j_end = a.jmp_rel32();
                a.patch_branch(j_no1, a.pos);
                a.patch_branch(j_no2, a.pos);
                a.xor_rr32(RAX, RAX);
                a.patch_branch(j_end, a.pos);
            }
            out_val = {TID_BOOL, false, 0, 0};
            return true;
        }
        // __atomic_test_and_set(ptr, mo)
        if (al == 12u && dev_streq_cstr(an, 12u, "test_and_set")) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RCX);
            a.mov_ri32(RAX, 1u);
            emit_xchg_mr(1u, RCX, 0, RAX);
            a.movzx_rr8(RAX, RAX);
            a.test_rr32(RAX, RAX);
            a.setcc(CC_NE, RAX);
            out_val = {TID_BOOL, false, 0, 0};
            return true;
        }
        // __atomic_clear(ptr, mo)
        if (al == 5u && dev_streq_cstr(an, 5u, "clear")) {
            cur.pos++; cur.match(TK_LPAREN);
            gen_assign(depth + 1);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RCX);
            a.xor_rr32(RAX, RAX);
            emit_xchg_mr(1u, RCX, 0, RAX);
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_load_n(ptr, mo)
        if (al == 6u && dev_streq_cstr(an, 6u, "load_n")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RCX);
            emit_load(etid, RCX, 0);
            out_val = {etid, false, 0, 0};
            return true;
        }
        // __atomic_load(ptr, ret_ptr, mo)
        if (al == 4u && dev_streq_cstr(an, 4u, "load")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RDX); // ret_ptr
            a.pop(RCX); // ptr
            uint32_t sz = env->types[etid].size;
            if (sz == 1u || sz == 2u || sz == 4u || sz == 8u) {
                emit_load_raw_nbytes(RAX, RCX, 0, sz, 0, R10);
                emit_store_raw_nbytes(RAX, RDX, 0, sz, 0, R10);
            } else if (sz > 0u) {
                a.push(RDI); a.push(RSI); a.push(RCX);
                a.mov_rr64(RSI, RCX); a.mov_rr64(RDI, RDX); a.mov_ri64(RCX, sz);
                a.rep_movsb();
                a.pop(RCX); a.pop(RSI); a.pop(RDI);
                emit_mfence();
            }
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_store_n(ptr, val, mo)
        if (al == 7u && dev_streq_cstr(an, 7u, "store_n")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vv = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, vv.type_id), etid);
            if (env->types[etid].kind == TY_F32) a.movd_rx(RAX, XMM0);
            else if (env->types[etid].kind == TY_F64) a.movq_rx(RAX, XMM0);
            a.push(RAX);
            bool need_seq_cst = true;
            if (cur.match(TK_COMMA)) {
                uint32_t ms = cur.pos;
                gen_assign(depth + 1);
                uint32_t me = cur.pos;
                int64_t moval = 5;
                if (is_range_pure_const(ms, me, moval) && moval < 5) need_seq_cst = false;
            }
            cur.match(TK_RPAREN);
            a.pop(RAX); // val
            a.pop(RCX); // ptr
            uint32_t sz = env->types[etid].size;
            if (env->types[etid].kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); }
            if (sz == 1u || sz == 2u || sz == 4u || sz == 8u) {
                if (need_seq_cst) emit_xchg_mr((uint8_t)sz, RCX, 0, RAX);
                else emit_store_raw_nbytes(RAX, RCX, 0, sz, 0, R10);
            } else {
                emit_store(etid, RCX, 0);
                emit_mfence();
            }
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_store(ptr, val_ptr, mo)
        if (al == 5u && dev_streq_cstr(an, 5u, "store")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RDX); // val_ptr
            a.pop(RCX); // ptr
            uint32_t sz = env->types[etid].size;
            if (sz == 1u || sz == 2u || sz == 4u || sz == 8u) {
                emit_load_raw_nbytes(RAX, RDX, 0, sz, 0, R10);
                emit_xchg_mr((uint8_t)sz, RCX, 0, RAX);
            } else if (sz > 0u) {
                a.push(RDI); a.push(RSI); a.push(RCX);
                a.mov_rr64(RSI, RDX); a.mov_rr64(RDI, RCX); a.mov_ri64(RCX, sz);
                a.rep_movsb();
                a.pop(RCX); a.pop(RSI); a.pop(RDI);
                emit_mfence();
            }
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_exchange_n(ptr, val, mo)
        if (al == 10u && dev_streq_cstr(an, 10u, "exchange_n")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vv = gen_assign(depth + 1);
            emit_cast(ty_decay(*env, vv.type_id), etid);
            if (env->types[etid].kind == TY_F32) a.movd_rx(RAX, XMM0);
            else if (env->types[etid].kind == TY_F64) a.movq_rx(RAX, XMM0);
            a.push(RAX);
            skip_trailing_args();
            a.pop(RAX); // val
            a.pop(RCX); // ptr
            uint32_t sz = env->types[etid].size;
            if (env->types[etid].kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); }
            emit_xchg_mr((sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u, RCX, 0, RAX);
            normalize_rax_to(etid);
            out_val = {etid, false, 0, 0};
            return true;
        }
        // __atomic_exchange(ptr, val_ptr, ret_ptr, mo)
        if (al == 8u && dev_streq_cstr(an, 8u, "exchange")) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1);
            a.push(RAX);
            cur.match(TK_COMMA);
            gen_assign(depth + 1);
            a.push(RAX);
            skip_trailing_args();
            a.pop(R8);  // ret_ptr
            a.pop(RDX); // val_ptr
            a.pop(RCX); // ptr
            uint32_t sz = env->types[etid].size;
            if (sz == 1u || sz == 2u || sz == 4u || sz == 8u) {
                emit_load_raw_nbytes(RAX, RDX, 0, sz, 0, R10);
                emit_xchg_mr((uint8_t)sz, RCX, 0, RAX);
                emit_store_raw_nbytes(RAX, R8, 0, sz, 0, R10);
            }
            out_val = {TID_VOID, false, 0, 0};
            return true;
        }
        // __atomic_compare_exchange_n / __atomic_compare_exchange
        if ((al == 18u && dev_streq_cstr(an, 18u, "compare_exchange_n")) ||
            (al == 16u && dev_streq_cstr(an, 16u, "compare_exchange"))) {
            bool is_val_desired = (al == 18u);
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            uint32_t sz = env->types[etid].size;
            uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
            a.push(RAX); // ptr
            cur.match(TK_COMMA);
            gen_assign(depth + 1);
            a.push(RAX); // expected_ptr
            cur.match(TK_COMMA);
            ExprVal dv = gen_assign(depth + 1);
            if (is_val_desired) {
                emit_cast(ty_decay(*env, dv.type_id), etid);
                if (env->types[etid].kind == TY_F32) a.movd_rx(RAX, XMM0);
                else if (env->types[etid].kind == TY_F64) a.movq_rx(RAX, XMM0);
                else if (env->types[etid].kind == TY_BOOL) { a.test_rr64(RAX, RAX); a.setcc(CC_NE, RAX); }
            }
            a.push(RAX); // desired val or desired_ptr
            skip_trailing_args();
            a.pop(RDX); // desired (or desired_ptr)
            a.pop(R8);  // expected_ptr
            a.pop(RCX); // ptr
            if (!is_val_desired) {
                emit_load_raw_nbytes(RDX, RDX, 0, wsz, 0, R10);
            }
            emit_load_raw_nbytes(RAX, R8, 0, wsz, 0, R10); // RAX = *expected_ptr
            emit_lock_cmpxchg_mr(wsz, RCX, 0, RDX);
            uint32_t j_ok = a.jcc_rel32(CC_E);
            // Failure: update *expected_ptr with actual value read into RAX by CMPXCHG!
            emit_store_raw_nbytes(RAX, R8, 0, wsz, 0, R10);
            a.xor_rr32(RAX, RAX);
            uint32_t j_done = a.jmp_rel32();
            a.patch_branch(j_ok, a.pos);
            a.mov_ri32(RAX, 1u);
            a.patch_branch(j_done, a.pos);
            out_val = {TID_BOOL, false, 0, 0};
            return true;
        }
        // __atomic_fetch_{add,sub,and,or,xor,nand} & __atomic_{add,sub,and,or,xor,nand}_fetch
        int op_kind = -1; // 0=add, 1=sub, 2=and, 3=or, 4=xor, 5=nand
        bool want_new = false;
        if (al > 6u && dev_streq_cstr(an, 6u, "fetch_")) {
            const char* op = an + 6u; uint32_t opl = al - 6u;
            if (opl == 3u && dev_streq_cstr(op, 3u, "add")) op_kind = 0;
            else if (opl == 3u && dev_streq_cstr(op, 3u, "sub")) op_kind = 1;
            else if (opl == 3u && dev_streq_cstr(op, 3u, "and")) op_kind = 2;
            else if (opl == 2u && dev_streq_cstr(op, 2u, "or"))  op_kind = 3;
            else if (opl == 3u && dev_streq_cstr(op, 3u, "xor")) op_kind = 4;
            else if (opl == 4u && dev_streq_cstr(op, 4u, "nand")) op_kind = 5;
        } else if (al > 6u && dev_streq_cstr(an + al - 6u, 6u, "_fetch")) {
            want_new = true;
            uint32_t opl = al - 6u;
            if (opl == 3u && dev_streq_cstr(an, 3u, "add")) op_kind = 0;
            else if (opl == 3u && dev_streq_cstr(an, 3u, "sub")) op_kind = 1;
            else if (opl == 3u && dev_streq_cstr(an, 3u, "and")) op_kind = 2;
            else if (opl == 2u && dev_streq_cstr(an, 2u, "or"))  op_kind = 3;
            else if (opl == 3u && dev_streq_cstr(an, 3u, "xor")) op_kind = 4;
            else if (opl == 4u && dev_streq_cstr(an, 4u, "nand")) op_kind = 5;
        }
        if (op_kind >= 0) {
            cur.pos++; cur.match(TK_LPAREN);
            ExprVal pv = gen_assign(depth + 1);
            uint32_t etid = get_pointee_tid(pv.type_id);
            uint32_t sz = env->types[etid].size;
            uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
            a.push(RAX);
            cur.match(TK_COMMA);
            ExprVal vv = gen_assign(depth + 1);
            if (env->types[etid].kind != TY_PTR) emit_cast(ty_decay(*env, vv.type_id), etid);
            else emit_cast(ty_decay(*env, vv.type_id), TID_I64);
            a.push(RAX);
            skip_trailing_args();
            a.pop(R9);  // rhs
            a.pop(RCX); // ptr
            if (op_kind == 0 || op_kind == 1) {
                a.mov_rr64(RAX, R9);
                if (is_c11_pfx && env->types[etid].kind == TY_PTR) {
                    uint32_t elem_sz = env->types[env->types[etid].base].size;
                    if (elem_sz > 1u) a.imul_rri64(RAX, RAX, (int32_t)elem_sz);
                }
                if (op_kind == 1) a.neg64(RAX);
                a.mov_rr64(RDX, RAX);
                emit_lock_xadd_mr(wsz, RCX, 0, RAX);
                if (want_new) a.add_rr64(RAX, RDX);
                normalize_rax_to(etid);
            } else {
                uint32_t retry_pos = a.pos;
                emit_load_raw_nbytes(RAX, RCX, 0, wsz, 0, R10);
                a.mov_rr64(R8, RAX);  // old
                a.mov_rr64(RDX, RAX); // desired
                if (op_kind == 2) a.and_rr64(RDX, R9);
                else if (op_kind == 3) a.or_rr64(RDX, R9);
                else if (op_kind == 4) a.xor_rr64(RDX, R9);
                else { a.and_rr64(RDX, R9); a.not64(RDX); }
                a.mov_rr64(R10, RDX); // new
                emit_lock_cmpxchg_mr(wsz, RCX, 0, RDX);
                uint32_t j_retry = a.jcc_rel32(CC_NE);
                a.patch_branch(j_retry, retry_pos);
                a.mov_rr64(RAX, want_new ? R10 : R8);
                normalize_rax_to(etid);
            }
            out_val = {etid, false, 0, 0};
            return true;
        }
        return false;
    }

    // Legacy `__sync_*` builtins
    const char* sn = nm + 7u;
    uint32_t sl = nl - 7u;
    if (sl == 11u && dev_streq_cstr(sn, 11u, "synchronize")) {
        cur.pos++; cur.match(TK_LPAREN);
        if (cur.kind() != TK_RPAREN) skip_trailing_args();
        else cur.match(TK_RPAREN);
        emit_mfence();
        out_val = {TID_VOID, false, 0, 0};
        return true;
    }
    if (sl == 12u && dev_streq_cstr(sn, 12u, "lock_release")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal pv = gen_assign(depth + 1);
        uint32_t etid = get_pointee_tid(pv.type_id);
        uint32_t sz = env->types[etid].size;
        uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
        a.push(RAX);
        skip_trailing_args();
        a.pop(RCX);
        a.xor_rr32(RAX, RAX);
        emit_xchg_mr(wsz, RCX, 0, RAX);
        out_val = {TID_VOID, false, 0, 0};
        return true;
    }
    if (sl == 17u && dev_streq_cstr(sn, 17u, "lock_test_and_set")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal pv = gen_assign(depth + 1);
        uint32_t etid = get_pointee_tid(pv.type_id);
        uint32_t sz = env->types[etid].size;
        uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal vv = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, vv.type_id), etid);
        a.push(RAX);
        skip_trailing_args();
        a.pop(RAX);
        a.pop(RCX);
        emit_xchg_mr(wsz, RCX, 0, RAX);
        normalize_rax_to(etid);
        out_val = {etid, false, 0, 0};
        return true;
    }
    if ((sl == 21u && dev_streq_cstr(sn, 21u, "bool_compare_and_swap")) ||
        (sl == 20u && dev_streq_cstr(sn, 20u, "val_compare_and_swap"))) {
        bool ret_bool = (sl == 21u);
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal pv = gen_assign(depth + 1);
        uint32_t etid = get_pointee_tid(pv.type_id);
        uint32_t sz = env->types[etid].size;
        uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
        a.push(RAX); // ptr
        cur.match(TK_COMMA);
        ExprVal ov = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, ov.type_id), etid);
        a.push(RAX); // oldval
        cur.match(TK_COMMA);
        ExprVal nv = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, nv.type_id), etid);
        a.push(RAX); // newval
        skip_trailing_args();
        a.pop(RDX); // newval
        a.pop(RAX); // oldval
        a.pop(RCX); // ptr
        emit_lock_cmpxchg_mr(wsz, RCX, 0, RDX);
        if (ret_bool) {
            a.setcc(CC_E, RAX);
            out_val = {TID_BOOL, false, 0, 0};
        } else {
            normalize_rax_to(etid);
            out_val = {etid, false, 0, 0};
        }
        return true;
    }
    // __sync_fetch_and_{add,sub,or,and,xor,nand} & __sync_{add,sub,or,and,xor,nand}_and_fetch
    int op_kind = -1;
    bool want_new = false;
    if (sl > 10u && dev_streq_cstr(sn, 10u, "fetch_and_")) {
        const char* op = sn + 10u; uint32_t opl = sl - 10u;
        if (opl == 3u && dev_streq_cstr(op, 3u, "add")) op_kind = 0;
        else if (opl == 3u && dev_streq_cstr(op, 3u, "sub")) op_kind = 1;
        else if (opl == 3u && dev_streq_cstr(op, 3u, "and")) op_kind = 2;
        else if (opl == 2u && dev_streq_cstr(op, 2u, "or"))  op_kind = 3;
        else if (opl == 3u && dev_streq_cstr(op, 3u, "xor")) op_kind = 4;
        else if (opl == 4u && dev_streq_cstr(op, 4u, "nand")) op_kind = 5;
    } else if (sl > 10u && dev_streq_cstr(sn + sl - 10u, 10u, "_and_fetch")) {
        want_new = true;
        uint32_t opl = sl - 10u;
        if (opl == 3u && dev_streq_cstr(sn, 3u, "add")) op_kind = 0;
        else if (opl == 3u && dev_streq_cstr(sn, 3u, "sub")) op_kind = 1;
        else if (opl == 3u && dev_streq_cstr(sn, 3u, "and")) op_kind = 2;
        else if (opl == 2u && dev_streq_cstr(sn, 2u, "or"))  op_kind = 3;
        else if (opl == 3u && dev_streq_cstr(sn, 3u, "xor")) op_kind = 4;
        else if (opl == 4u && dev_streq_cstr(sn, 4u, "nand")) op_kind = 5;
    }
    if (op_kind >= 0) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal pv = gen_assign(depth + 1);
        uint32_t etid = get_pointee_tid(pv.type_id);
        uint32_t sz = env->types[etid].size;
        uint8_t wsz = (sz == 1u || sz == 2u || sz == 4u || sz == 8u) ? (uint8_t)sz : 8u;
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal vv = gen_assign(depth + 1);
        if (env->types[etid].kind != TY_PTR) emit_cast(ty_decay(*env, vv.type_id), etid);
        else emit_cast(ty_decay(*env, vv.type_id), TID_I64);
        a.push(RAX);
        skip_trailing_args();
        a.pop(R9);  // rhs
        a.pop(RCX); // ptr
        if (op_kind == 0 || op_kind == 1) {
            a.mov_rr64(RAX, R9);
            if (op_kind == 1) a.neg64(RAX);
            a.mov_rr64(RDX, RAX);
            emit_lock_xadd_mr(wsz, RCX, 0, RAX);
            if (want_new) a.add_rr64(RAX, RDX);
            normalize_rax_to(etid);
        } else {
            uint32_t retry_pos = a.pos;
            emit_load_raw_nbytes(RAX, RCX, 0, wsz, 0, R10);
            a.mov_rr64(R8, RAX);
            a.mov_rr64(RDX, RAX);
            if (op_kind == 2) a.and_rr64(RDX, R9);
            else if (op_kind == 3) a.or_rr64(RDX, R9);
            else if (op_kind == 4) a.xor_rr64(RDX, R9);
            else { a.and_rr64(RDX, R9); a.not64(RDX); }
            a.mov_rr64(R10, RDX);
            emit_lock_cmpxchg_mr(wsz, RCX, 0, RDX);
            uint32_t j_retry = a.jcc_rel32(CC_NE);
            a.patch_branch(j_retry, retry_pos);
            a.mov_rr64(RAX, want_new ? R10 : R8);
            normalize_rax_to(etid);
        }
        out_val = {etid, false, 0, 0};
        return true;
    }
    return false;
}


// Unified lowering for `alloca(...)`, `__atomic_*`, `__sync_*`, and ANY `__builtin_*` identifier calls!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_gen_named_builtin(
    uint64_t h, const char* nm, uint32_t nl, int depth, ExprVal& out_val)
{
    if (nl > 7u && nm[0] == '_' && nm[1] == '_' && (nm[2] == 'a' || nm[2] == 's' || nm[2] == 'c')) {
        if (try_gen_atomic_builtin(nm, nl, depth, out_val)) return true;
    }
    // 1. `alloca(sz)` & `__builtin_alloca_with_align(sz, align)`
    if ((nl == 6u && h == fnv1a_cstr("alloca") && dev_streq_cstr(nm, 6u, "alloca")) ||
        (nl == 27u && dev_streq_cstr(nm, 27u, "__builtin_alloca_with_align"))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal szv = gen_assign(depth + 1);
        while (cur.match(TK_COMMA)) skip_dead_expr(TK_COMMA, TK_RPAREN);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, szv.type_id), TID_U64);
        a.add_ri64(RAX, 15);
        a.and_ri64(RAX, -16);
        a.sub_rr64(RSP, RAX);
        a.mov_rr64(RAX, RSP);
        out_val = {TID_VOIDPTR, false, 0, 0};
        return true;
    }

    if (nl <= 10u || !dev_streq_cstr(nm, 10u, "__builtin_")) return false;
    const char* cname = nm + 10u;
    uint32_t clen = nl - 10u;
    uint64_t ch = fnv1a_hash(cname, clen);

    // 2. `__builtin_classify_type(expr)` (zero side-effect type probe!)
    if (clen == 13u && ch == fnv1a_cstr("classify_type") && dev_streq_cstr(cname, 13u, "classify_type")) {
        cur.pos++; cur.match(TK_LPAREN);
        uint32_t save_a = a.pos, save_r = a.num_relocs;
        bool save_ov = a.overflow;
        ExprVal ev = gen_assign(depth + 1);
        a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
        cur.match(TK_RPAREN);
        int64_t cls = classify_type_gcc(ev.type_id);
        a.mov_ri32(RAX, (uint32_t)cls);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }

    // 3. Bit-manipulation builtins: parity, clrsb, clzl, ctzl, popcountl, ffsl
    if ((clen == 6u && dev_streq_cstr(cname, 6u, "parity")) ||
        (clen == 7u && dev_streq_cstr(cname, 7u, "parityl")) ||
        (clen == 8u && dev_streq_cstr(cname, 8u, "parityll"))) {
        bool is64 = (clen > 6u);
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, v.type_id), is64 ? TID_U64 : TID_U32);
        if (is64) a.popcnt64(RAX, RAX); else a.popcnt32(RAX, RAX);
        a.and_ri32(RAX, 1);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 5u && dev_streq_cstr(cname, 5u, "clrsb")) ||
        (clen == 6u && dev_streq_cstr(cname, 6u, "clrsbl")) ||
        (clen == 7u && dev_streq_cstr(cname, 7u, "clrsbll"))) {
        bool is64 = (clen > 5u);
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, v.type_id), is64 ? TID_I64 : TID_I32);
        a.mov_rr64(RCX, RAX);
        a.sar_i64(RCX, 63);
        if (is64) {
            a.xor_rr64(RAX, RCX);
            a.test_rr64(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            a.bsr64(RAX, RAX);
            a.xor_ri64(RAX, 63);
            a.sub_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 63);
            a.patch_branch(je, a.pos);
        } else {
            a.xor_rr32(RAX, RCX);
            a.test_rr32(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            a.bsr32(RAX, RAX);
            a.xor_ri32(RAX, 31);
            a.sub_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 31);
            a.patch_branch(je, a.pos);
        }
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 4u && dev_streq_cstr(cname, 4u, "clzl")) ||
        (clen == 4u && dev_streq_cstr(cname, 4u, "ctzl")) ||
        (clen == 9u && dev_streq_cstr(cname, 9u, "popcountl")) ||
        (clen == 4u && dev_streq_cstr(cname, 4u, "ffsl"))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, v.type_id), TID_U64);
        if (cname[0] == 'c' && cname[1] == 'l') { a.bsr64(RAX, RAX); a.xor_ri64(RAX, 63); }
        else if (cname[0] == 'c') { a.bsf64(RAX, RAX); }
        else if (cname[0] == 'p') { a.popcnt64(RAX, RAX); }
        else {
            a.test_rr64(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            a.bsf64(RAX, RAX);
            a.add_ri32(RAX, 1);
            uint32_t je = a.jmp_rel32();
            a.patch_branch(jz, a.pos);
            a.mov_ri32(RAX, 0);
            a.patch_branch(je, a.pos);
        }
        out_val = {TID_I32, false, 0, 0};
        return true;
    }

    // 4. Floating-point signbit / classify / unordered compare / inf / nan / fabs / copysign
    if ((clen == 7u && dev_streq_cstr(cname, 7u, "signbit")) ||
        (clen == 8u && (dev_streq_cstr(cname, 8u, "signbitf") || dev_streq_cstr(cname, 8u, "signbitl")))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t vt = ty_decay(*env, v.type_id);
        bool is_f32 = (clen == 8u && cname[7] == 'f') || (clen == 7u && env->types[vt].kind == TY_F32);
        emit_cast(vt, is_f32 ? TID_F32 : TID_F64);
        if (is_f32) { a.movd_rx(RAX, XMM0); a.shr_i64(RAX, 31); }
        else        { a.movq_rx(RAX, XMM0); a.shr_i64(RAX, 63); }
        a.and_ri32(RAX, 1);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 5u && dev_streq_cstr(cname, 5u, "isnan")) ||
        (clen == 6u && (dev_streq_cstr(cname, 6u, "isnanf") || dev_streq_cstr(cname, 6u, "isnanl")))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t vt = ty_decay(*env, v.type_id);
        bool is_f32 = (clen == 6u && cname[5] == 'f') || (clen == 5u && env->types[vt].kind == TY_F32);
        emit_cast(vt, is_f32 ? TID_F32 : TID_F64);
        if (is_f32) a.ucomiss(XMM0, XMM0); else a.ucomisd(XMM0, XMM0);
        a.setcc(CC_P, RAX);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 5u && dev_streq_cstr(cname, 5u, "isinf")) ||
        (clen == 6u && (dev_streq_cstr(cname, 6u, "isinff") || dev_streq_cstr(cname, 6u, "isinfl"))) ||
        (clen == 10u && dev_streq_cstr(cname, 10u, "isinf_sign"))) {
        bool want_sign = (clen == 10u);
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t vt = ty_decay(*env, v.type_id);
        bool is_f32 = (clen == 6u && cname[5] == 'f') || ((clen == 5u || want_sign) && env->types[vt].kind == TY_F32);
        emit_cast(vt, is_f32 ? TID_F32 : TID_F64);
        if (is_f32) {
            a.movd_rx(RAX, XMM0);
            if (want_sign) a.mov_rr32(RDX, RAX);
            a.and_ri32(RAX, 0x7FFFFFFF);
            a.cmp_ri32(RAX, 0x7F800000);
        } else {
            a.movq_rx(RAX, XMM0);
            if (want_sign) a.mov_rr64(RDX, RAX);
            a.mov_ri64(RCX, 0x7FFFFFFFFFFFFFFFULL);
            a.and_rr64(RAX, RCX);
            a.mov_ri64(RCX, 0x7FF0000000000000ULL);
            a.cmp_rr64(RAX, RCX);
        }
        a.setcc(CC_E, RAX);
        if (want_sign) {
            a.test_rr32(RAX, RAX);
            uint32_t jz = a.jcc_rel32(CC_E);
            if (is_f32) a.test_rr32(RDX, RDX); else a.test_rr64(RDX, RDX);
            uint32_t jp = a.jcc_rel32(CC_NS);
            a.mov_ri32(RAX, (uint32_t)-1);
            a.movsxd_rr(RAX, RAX);
            a.patch_branch(jp, a.pos);
            a.patch_branch(jz, a.pos);
        }
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 8u && dev_streq_cstr(cname, 8u, "isfinite")) ||
        (clen == 6u && dev_streq_cstr(cname, 6u, "finite")) ||
        (clen == 7u && (dev_streq_cstr(cname, 7u, "finitef") || dev_streq_cstr(cname, 7u, "finitel")))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t vt = ty_decay(*env, v.type_id);
        bool is_f32 = (clen == 7u && cname[6] == 'f') || (clen == 8u && env->types[vt].kind == TY_F32);
        emit_cast(vt, is_f32 ? TID_F32 : TID_F64);
        if (is_f32) {
            a.movd_rx(RAX, XMM0);
            a.and_ri32(RAX, 0x7FFFFFFF);
            a.cmp_ri32(RAX, 0x7F800000);
        } else {
            a.movq_rx(RAX, XMM0);
            a.mov_ri64(RCX, 0x7FFFFFFFFFFFFFFFULL);
            a.and_rr64(RAX, RCX);
            a.mov_ri64(RCX, 0x7FF0000000000000ULL);
            a.cmp_rr64(RAX, RCX);
        }
        a.setcc(CC_B, RAX);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if (clen == 8u && dev_streq_cstr(cname, 8u, "isnormal")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        uint32_t vt = ty_decay(*env, v.type_id);
        bool is_f32 = (env->types[vt].kind == TY_F32);
        emit_cast(vt, is_f32 ? TID_F32 : TID_F64);
        if (is_f32) {
            a.movd_rx(RAX, XMM0);
            a.and_ri32(RAX, 0x7FFFFFFF);
            a.sub_ri32(RAX, 0x00800000);
            a.cmp_ri32(RAX, 0x7F000000);
        } else {
            a.movq_rx(RAX, XMM0);
            a.mov_ri64(RCX, 0x7FFFFFFFFFFFFFFFULL);
            a.and_rr64(RAX, RCX);
            a.mov_ri64(RCX, 0x0010000000000000ULL);
            a.sub_rr64(RAX, RCX);
            a.mov_ri64(RCX, 0x7FE0000000000000ULL);
            a.cmp_rr64(RAX, RCX);
        }
        a.setcc(CC_B, RAX);
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 11u && dev_streq_cstr(cname, 11u, "isunordered")) ||
        (clen == 9u  && dev_streq_cstr(cname, 9u,  "isgreater")) ||
        (clen == 14u && dev_streq_cstr(cname, 14u, "isgreaterequal")) ||
        (clen == 6u  && dev_streq_cstr(cname, 6u,  "isless")) ||
        (clen == 11u && dev_streq_cstr(cname, 11u, "islessequal")) ||
        (clen == 13u && dev_streq_cstr(cname, 13u, "islessgreater"))) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal va = gen_assign(depth + 1);
        uint32_t ta = ty_decay(*env, va.type_id);
        emit_cast(ta, TID_F64);
        a.sub_ri64(RSP, 8); a.movsd_mx(RSP, 0, XMM0);
        cur.match(TK_COMMA);
        ExprVal vb = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, vb.type_id), TID_F64);
        a.movsd_xm(XMM1, RSP, 0); a.add_ri64(RSP, 8);
        // XMM1 = a, XMM0 = b
        if (clen == 11u && cname[2] == 'u')      { a.ucomisd(XMM1, XMM0); a.setcc(CC_P, RAX); }
        else if (clen == 9u)                     { a.ucomisd(XMM1, XMM0); a.setcc(CC_A, RAX); }
        else if (clen == 14u)                    { a.ucomisd(XMM1, XMM0); a.setcc(CC_AE, RAX); }
        else if (clen == 6u)                     { a.ucomisd(XMM0, XMM1); a.setcc(CC_A, RAX); }
        else if (clen == 11u)                    { a.ucomisd(XMM0, XMM1); a.setcc(CC_AE, RAX); }
        else { a.ucomisd(XMM1, XMM0); a.setcc(CC_NE, RAX); a.setcc(CC_NP, RCX); a.and_rr64(RAX, RCX); }
        out_val = {TID_I32, false, 0, 0};
        return true;
    }
    if ((clen == 4u && (dev_streq_cstr(cname, 4u, "inff") || dev_streq_cstr(cname, 4u, "infl"))) ||
        (clen == 8u && dev_streq_cstr(cname, 8u, "huge_val")) ||
        (clen == 9u && (dev_streq_cstr(cname, 9u, "huge_valf") || dev_streq_cstr(cname, 9u, "huge_vall")))) {
        bool is_f32 = (cname[clen - 1u] == 'f');
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        emit_float_imm(0x7FF0000000000000ULL, is_f32);
        out_val = {is_f32 ? TID_F32 : TID_F64, false, 0, 0};
        return true;
    }
    if ((clen == 4u && (dev_streq_cstr(cname, 4u, "nanf") || dev_streq_cstr(cname, 4u, "nanl") || dev_streq_cstr(cname, 4u, "nans"))) ||
        (clen == 5u && (dev_streq_cstr(cname, 5u, "nansf") || dev_streq_cstr(cname, 5u, "nansl")))) {
        bool is_f32 = (cname[clen - 1u] == 'f');
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        emit_float_imm(0x7FF8000000000000ULL, is_f32);
        out_val = {is_f32 ? TID_F32 : TID_F64, false, 0, 0};
        return true;
    }
    if ((clen == 4u && dev_streq_cstr(cname, 4u, "fabs")) ||
        (clen == 5u && (dev_streq_cstr(cname, 5u, "fabsf") || dev_streq_cstr(cname, 5u, "fabsl")))) {
        bool is_f32 = (clen == 5u && cname[4] == 'f');
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, v.type_id), is_f32 ? TID_F32 : TID_F64);
        if (is_f32) {
            a.movd_rx(RAX, XMM0); a.and_ri32(RAX, 0x7FFFFFFF); a.movd_xr(XMM0, RAX);
        } else {
            a.movq_rx(RAX, XMM0); a.mov_ri64(RCX, 0x7FFFFFFFFFFFFFFFULL); a.and_rr64(RAX, RCX); a.movq_xr(XMM0, RAX);
        }
        out_val = {is_f32 ? TID_F32 : TID_F64, false, 0, 0};
        return true;
    }
    if ((clen == 8u && dev_streq_cstr(cname, 8u, "copysign")) ||
        (clen == 9u && (dev_streq_cstr(cname, 9u, "copysignf") || dev_streq_cstr(cname, 9u, "copysignl")))) {
        bool is_f32 = (clen == 9u && cname[8] == 'f');
        uint32_t ft = is_f32 ? TID_F32 : TID_F64;
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal vx = gen_assign(depth + 1);
        emit_cast(ty_decay(*env, vx.type_id), ft);
        if (is_f32) a.movd_rx(RAX, XMM0); else a.movq_rx(RAX, XMM0);
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal vy = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, vy.type_id), ft);
        if (is_f32) {
            a.movd_rx(RAX, XMM0);
            a.and_ri32(RAX, (int32_t)0x80000000u);
            a.pop(RCX);
            a.and_ri32(RCX, 0x7FFFFFFF);
            a.or_rr32(RAX, RCX);
            a.movd_xr(XMM0, RAX);
        } else {
            a.movq_rx(RAX, XMM0);
            a.mov_ri64(RDX, 0x8000000000000000ULL);
            a.and_rr64(RAX, RDX);
            a.pop(RCX);
            a.mov_ri64(RDX, 0x7FFFFFFFFFFFFFFFULL);
            a.and_rr64(RCX, RDX);
            a.or_rr64(RAX, RCX);
            a.movq_xr(XMM0, RAX);
        }
        out_val = {ft, false, 0, 0};
        return true;
    }

    // 5. Integer abs / labs / llabs / imaxabs
    if ((clen == 3u && dev_streq_cstr(cname, 3u, "abs")) ||
        (clen == 4u && dev_streq_cstr(cname, 4u, "labs")) ||
        (clen == 5u && dev_streq_cstr(cname, 5u, "llabs")) ||
        (clen == 7u && dev_streq_cstr(cname, 7u, "imaxabs"))) {
        bool is64 = (clen > 3u);
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, v.type_id), is64 ? TID_I64 : TID_I32);
        a.mov_rr64(RCX, RAX);
        a.sar_i64(RCX, 63);
        a.xor_rr64(RAX, RCX);
        a.sub_rr64(RAX, RCX);
        if (!is64) a.movsxd_rr(RAX, RAX);
        out_val = {is64 ? TID_I64 : TID_I32, false, 0, 0};
        return true;
    }

    // 6. `__builtin_bzero`, `__builtin_assume`, `__builtin_assume_aligned`, `__builtin_expect_with_probability`, `__builtin_*clear_cache`
    if (clen == 5u && dev_streq_cstr(cname, 5u, "bzero")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal dst = gen_assign(depth + 1);
        a.push(RAX);
        cur.match(TK_COMMA);
        ExprVal len = gen_assign(depth + 1);
        cur.match(TK_RPAREN);
        emit_cast(ty_decay(*env, len.type_id), TID_U64);
        a.pop(R10); // dst
        a.push(RDI); a.push(RCX);
        a.mov_rr64(RDI, R10);
        a.mov_rr64(RCX, RAX);
        a.xor_rr32(RAX, RAX);
        a.rep_stosb();
        a.pop(RCX); a.pop(RDI);
        (void)dst;
        out_val = {TID_VOID, false, 0, 0};
        return true;
    }
    if ((clen == 6u && dev_streq_cstr(cname, 6u, "assume")) ||
        (clen == 11u && dev_streq_cstr(cname, 11u, "clear_cache")) ||
        (clen == 13u && dev_streq_cstr(cname, 13u, "__clear_cache"))) {
        cur.pos++; cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        out_val = {TID_VOID, false, 0, 0};
        return true;
    }
    if (clen == 14u && dev_streq_cstr(cname, 14u, "assume_aligned")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal ptr = gen_assign(depth + 1);
        if (cur.kind() == TK_COMMA) {
            a.push(RAX);
            while (cur.match(TK_COMMA)) skip_dead_expr(TK_COMMA, TK_RPAREN);
            a.pop(RAX);
        }
        cur.match(TK_RPAREN);
        (void)ptr;
        out_val = {TID_VOIDPTR, false, 0, 0};
        return true;
    }
    if (clen == 23u && dev_streq_cstr(cname, 23u, "expect_with_probability")) {
        cur.pos++; cur.match(TK_LPAREN);
        ExprVal v = gen_assign(depth + 1);
        if (cur.kind() == TK_COMMA) {
            a.push(RAX);
            while (cur.match(TK_COMMA)) skip_dead_expr(TK_COMMA, TK_RPAREN);
            a.pop(RAX);
        }
        cur.match(TK_RPAREN);
        out_val = v;
        return true;
    }

    // 7. Generic `__builtin_<libc_or_libm_fn>` Fallback!
    // Strip `__builtin_`, reuse existing declared symbol if present, otherwise intern extern with exact C99 return type!
    cur.pos++; // consume `__builtin_<foo>` ident so cur points at '('
    int32_t sid = find_global_sym_cached(ch, cname, clen);
    if (sid >= 0 && env->syms[sid].kind == SYM_FUNC && env->syms[sid].type_id < env->max_types) {
        out_val = gen_call(env->syms[sid].type_id, sid, depth + 1);
        return true;
    }

    uint32_t ret_t = TID_I32;
    bool is_var = false;
    if ((clen == 5u && dev_streq_cstr(cname, 5u, "abort")) ||
        (clen == 4u && (dev_streq_cstr(cname, 4u, "exit") || dev_streq_cstr(cname, 4u, "free"))) ||
        (clen == 5u && (dev_streq_cstr(cname, 5u, "_Exit") || dev_streq_cstr(cname, 5u, "bcopy") || dev_streq_cstr(cname, 5u, "bzero"))) ||
        (clen == 7u && dev_streq_cstr(cname, 7u, "longjmp")) ||
        (clen == 8u && dev_streq_cstr(cname, 8u, "_longjmp"))) {
        ret_t = TID_VOID;
    } else if ((clen == 6u && (dev_streq_cstr(cname, 6u, "malloc") || dev_streq_cstr(cname, 6u, "calloc") ||
                               dev_streq_cstr(cname, 6u, "memcpy") || dev_streq_cstr(cname, 6u, "memset") ||
                               dev_streq_cstr(cname, 6u, "memchr"))) ||
               (clen == 7u && (dev_streq_cstr(cname, 7u, "realloc") || dev_streq_cstr(cname, 7u, "mempcpy") ||
                               dev_streq_cstr(cname, 7u, "memmove") || dev_streq_cstr(cname, 7u, "memrchr"))) ||
               (clen == 13u && dev_streq_cstr(cname, 13u, "aligned_alloc"))) {
        ret_t = TID_VOIDPTR;
    } else if ((clen == 6u && (dev_streq_cstr(cname, 6u, "strcpy") || dev_streq_cstr(cname, 6u, "stpcpy") ||
                               dev_streq_cstr(cname, 6u, "strcat") || dev_streq_cstr(cname, 6u, "strchr") ||
                               dev_streq_cstr(cname, 6u, "strstr") || dev_streq_cstr(cname, 6u, "strdup"))) ||
               (clen == 7u && (dev_streq_cstr(cname, 7u, "stpncpy") || dev_streq_cstr(cname, 7u, "strncpy") ||
                               dev_streq_cstr(cname, 7u, "strncat") || dev_streq_cstr(cname, 7u, "strrchr") ||
                               dev_streq_cstr(cname, 7u, "strndup") || dev_streq_cstr(cname, 7u, "strpbrk"))) ||
               (clen == 5u && dev_streq_cstr(cname, 5u, "index")) ||
               (clen == 6u && dev_streq_cstr(cname, 6u, "rindex"))) {
        ret_t = TID_CHARPTR;
    } else if ((clen == 6u && (dev_streq_cstr(cname, 6u, "strlen") || dev_streq_cstr(cname, 6u, "strspn") ||
                               dev_streq_cstr(cname, 6u, "fwrite"))) ||
               (clen == 5u && dev_streq_cstr(cname, 5u, "fread")) ||
               (clen == 7u && (dev_streq_cstr(cname, 7u, "strnlen") || dev_streq_cstr(cname, 7u, "strcspn")))) {
        ret_t = TID_U64;
    } else if ((clen == 6u && (dev_streq_cstr(cname, 6u, "printf") || dev_streq_cstr(cname, 6u, "sscanf"))) ||
               (clen == 7u && (dev_streq_cstr(cname, 7u, "fprintf") || dev_streq_cstr(cname, 7u, "sprintf"))) ||
               (clen == 8u && dev_streq_cstr(cname, 8u, "snprintf")) ||
               (clen == 5u && dev_streq_cstr(cname, 5u, "scanf")) ||
               (clen == 6u && dev_streq_cstr(cname, 6u, "fscanf"))) {
        ret_t = TID_I32;
        is_var = true;
    } else {
        // Check libm float (f suffix) and double math functions
        bool is_f32_math = (clen >= 4u && cname[clen - 1u] == 'f');
        const char* mbase = cname;
        uint32_t mlen = is_f32_math ? (clen - 1u) : clen;
        bool is_math =
            (mlen == 3u && (dev_streq_cstr(mbase, 3u, "sin") || dev_streq_cstr(mbase, 3u, "cos") ||
                            dev_streq_cstr(mbase, 3u, "tan") || dev_streq_cstr(mbase, 3u, "exp") ||
                            dev_streq_cstr(mbase, 3u, "log") || dev_streq_cstr(mbase, 3u, "pow") ||
                            dev_streq_cstr(mbase, 3u, "erf") || dev_streq_cstr(mbase, 3u, "fma"))) ||
            (mlen == 4u && (dev_streq_cstr(mbase, 4u, "sqrt") || dev_streq_cstr(mbase, 4u, "asin") ||
                            dev_streq_cstr(mbase, 4u, "acos") || dev_streq_cstr(mbase, 4u, "atan") ||
                            dev_streq_cstr(mbase, 4u, "sinh") || dev_streq_cstr(mbase, 4u, "cosh") ||
                            dev_streq_cstr(mbase, 4u, "tanh") || dev_streq_cstr(mbase, 4u, "exp2") ||
                            dev_streq_cstr(mbase, 4u, "log2") || dev_streq_cstr(mbase, 4u, "ceil") ||
                            dev_streq_cstr(mbase, 4u, "rint") || dev_streq_cstr(mbase, 4u, "fmod") ||
                            dev_streq_cstr(mbase, 4u, "fmin") || dev_streq_cstr(mbase, 4u, "fmax") ||
                            dev_streq_cstr(mbase, 4u, "modf") || dev_streq_cstr(mbase, 4u, "cbrt") ||
                            dev_streq_cstr(mbase, 4u, "erfc"))) ||
            (mlen == 5u && (dev_streq_cstr(mbase, 5u, "atan2") || dev_streq_cstr(mbase, 5u, "expm1") ||
                            dev_streq_cstr(mbase, 5u, "log10") || dev_streq_cstr(mbase, 5u, "log1p") ||
                            dev_streq_cstr(mbase, 5u, "floor") || dev_streq_cstr(mbase, 5u, "trunc") ||
                            dev_streq_cstr(mbase, 5u, "round") || dev_streq_cstr(mbase, 5u, "hypot") ||
                            dev_streq_cstr(mbase, 5u, "ldexp") || dev_streq_cstr(mbase, 5u, "frexp"))) ||
            (mlen == 6u && (dev_streq_cstr(mbase, 6u, "tgamma") || dev_streq_cstr(mbase, 6u, "lgamma"))) ||
            (mlen == 9u && (dev_streq_cstr(mbase, 9u, "nearbyint") || dev_streq_cstr(mbase, 9u, "remainder")));
        if (is_math) ret_t = is_f32_math ? TID_F32 : TID_F64;
    }

    sid = find_or_add_extern_func(cname, clen, ret_t, is_var);
    if (sid >= 0) {
        out_val = gen_call(env->syms[sid].type_id, sid, depth + 1);
        return true;
    }
    cur.skip_balanced(TK_LPAREN, TK_RPAREN);
    out_val = {ret_t, false, 0, 0};
    return true;
}


// Detect trivial static 3-parameter forwarding wrappers around memcpy/memset/memcmp (e.g. XXH_memcpy in xxHash!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ uint8_t FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::detect_mem_wrapper_func(
    int32_t sym_id, uint32_t& out_ret_tid) const
{
    if (sym_id < 0 || (uint32_t)sym_id >= env->num_syms) return 0u;
    SymRec& sr = env->syms[sym_id];
    if (sr.kind != SYM_FUNC || !sr.is_defined || sr.linkage != LINK_STATIC) return 0u;
    if (sr.type_id >= env->max_types) return 0u;
    const TypeRec& ft = env->types[sr.type_id];
    if (ft.kind != TY_FUNC || ft.members_count != 3u || ft.is_variadic) return 0u;

    // O(1) per-symbol memoization in SymRec::pad_sym[1]: 0=unchecked, 1=not_wrapper, 2..4=mop+1
    uint8_t cached = *((volatile uint8_t*)&sr.pad_sym[1]);
    if (cached != 0u) {
        if (cached == 1u) return 0u;
        uint8_t mop = cached - 1u;
        uint32_t rtid = (ft.base < env->max_types) ? ft.base : TID_VOID;
        const TypeRec& rt = env->types[rtid];
        if (rt.kind == TY_VOID) out_ret_tid = TID_VOID;
        else if (mop == 3u) out_ret_tid = TID_I32;
        else out_ret_tid = rtid;
        return mop;
    }

    auto cache_ret = [&](uint8_t mop) -> uint8_t {
        *((volatile uint8_t*)&sr.pad_sym[1]) = (uint8_t)(mop + 1u);
        return mop;
    };

    if (ft.members_start + 3u > env->max_params) return cache_ret(0u);
    if (sr.body_end > sr.body_start && (sr.body_end - sr.body_start) > 32u) return cache_ret(0u);

    const FuncParamRec& pr2 = env->params[ft.members_start + 2u];
    if (pr2.name_len == 0u || (pr2.name_off & 0x80000000u) != 0u) return cache_ret(0u);
    bool in_pch = (pr2.name_off & 0x40000000u) != 0u;
    const TokenStreamSoA* hts = in_pch ? pch_ts : (wave_ts ? wave_ts : cur.ts);
    if (!hts || !hts->d_src) return cache_ret(0u);
    uint32_t pos = (pr2.name_off & 0x3FFFFFFFu) + pr2.name_len;
    uint32_t lim = hts->src_size;
    if (pos >= lim) return cache_ret(0u);
    uint32_t scan_lim = (pos + 256u < lim) ? (pos + 256u) : lim;
    const char* s = hts->d_src;

    auto is_id_c = [](char c) -> bool {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
               (c >= '0' && c <= '9') || c == '_';
    };
    auto skip_ws = [&]() {
        while (pos < scan_lim) {
            char c = s[pos];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v') {
                pos++;
            } else if (c == '#') {
                while (pos < scan_lim && s[pos] != '\n') pos++;
            } else {
                break;
            }
        }
    };
    auto read_ident = [&](uint32_t& id_s, uint32_t& id_len) -> bool {
        skip_ws();
        if (pos >= scan_lim || !is_id_c(s[pos]) || (s[pos] >= '0' && s[pos] <= '9')) return false;
        id_s = pos;
        while (pos < scan_lim && is_id_c(s[pos])) pos++;
        id_len = pos - id_s;
        return id_len > 0u;
    };

    // Match: `) { [return] <callee> ( <p0> , <p1> , <p2> ) ; }`
    skip_ws();
    if (pos >= scan_lim || s[pos] != ')') return cache_ret(0u);
    pos++;
    skip_ws();
    if (pos >= scan_lim || s[pos] != '{') return cache_ret(0u);
    pos++;

    uint32_t id_s = 0u, id_len = 0u;
    if (!read_ident(id_s, id_len)) return cache_ret(0u);
    if (id_len == 6u && dev_streq_cstr(s + id_s, 6u, "return")) {
        if (!read_ident(id_s, id_len)) return cache_ret(0u);
    }

    uint8_t mop = 0u;
    bool is_bi = false;
    if (id_len == 16u) {
        if (dev_streq_cstr(s + id_s, 16u, "__builtin_memcpy")) { mop = 1u; is_bi = true; }
        else if (dev_streq_cstr(s + id_s, 16u, "__builtin_memset")) { mop = 2u; is_bi = true; }
        else if (dev_streq_cstr(s + id_s, 16u, "__builtin_memcmp")) { mop = 3u; is_bi = true; }
    } else if (id_len == 6u) {
        if (dev_streq_cstr(s + id_s, 6u, "memcpy")) mop = 1u;
        else if (dev_streq_cstr(s + id_s, 6u, "memset")) mop = 2u;
        else if (dev_streq_cstr(s + id_s, 6u, "memcmp")) mop = 3u;
    }
    if (mop == 0u) return cache_ret(0u);
    if (!is_bi) {
        uint64_t ch = fnv1a_hash(s + id_s, 6u);
        int32_t csid = tu_find_sym(*env, s, env->sym_hash, ch, s + id_s, 6u);
        if (csid < 0 || env->syms[csid].kind != SYM_FUNC || env->syms[csid].is_defined) return cache_ret(0u);
    }

    skip_ws();
    if (pos >= scan_lim || s[pos] != '(') return cache_ret(0u);
    pos++;
    for (uint32_t pi = 0; pi < 3u; pi++) {
        uint32_t as_p = 0u, al_p = 0u;
        if (!read_ident(as_p, al_p)) return cache_ret(0u);
        const FuncParamRec& pr = env->params[ft.members_start + pi];
        if (pr.name_len == 0u || al_p != pr.name_len) return cache_ret(0u);
        if (!dev_streq(s + as_p, al_p, tu_str_ptr(*env, s, pr.name_off), pr.name_len)) return cache_ret(0u);
        skip_ws();
        if (pi < 2u) {
            if (pos >= scan_lim || s[pos] != ',') return cache_ret(0u);
            pos++;
        } else {
            if (pos >= scan_lim || s[pos] != ')') return cache_ret(0u);
            pos++;
        }
    }
    skip_ws();
    if (pos >= scan_lim || s[pos] != ';') return cache_ret(0u);
    pos++;
    skip_ws();
    if (pos >= scan_lim || s[pos] != '}') return cache_ret(0u);

    uint32_t rtid = (ft.base < env->max_types) ? ft.base : TID_VOID;
    const TypeRec& rt = env->types[rtid];
    if (rt.kind == TY_VOID) { out_ret_tid = TID_VOID; return cache_ret(mop); }
    if (mop == 3u && rt.kind == TY_I32) { out_ret_tid = TID_I32; return cache_ret(mop); }
    if ((mop == 1u || mop == 2u) && rt.kind == TY_PTR) { out_ret_tid = rtid; return cache_ret(mop); }
    return cache_ret(0u);
}


// Inline constant-size memcpy(<=32B), memset(<=32B), and memcmp(0,1,2,4,8B) at -O2+!
// Preserves exact side effects (each arg evaluated once) and avoids IR_LEA on `&local_var` so RegAlloc/SROA promotes locals!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_inline_mem_builtin(
    uint8_t mem_op, uint32_t ret_tid_override, uint32_t call_tok, int depth, ExprVal& out_val)
{
    if (a.overflow || cur.kind() != TK_LPAREN) return false;
    uint32_t lp = cur.pos;
    uint32_t rp = UINT32_MAX;
    if (cur.ts->d_match) {
        uint32_t m = __ldg(cur.ts->d_match + lp);
        if (m != UINT32_MAX && m < cur.end) rp = m;
    }
    if (rp == UINT32_MAX) {
        int pd = 1;
        uint32_t q = lp + 1u;
        while (q < cur.end && pd > 0) {
            uint8_t tk = __ldg(cur.kinds + q);
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
            q++;
        }
    }
    if (rp == UINT32_MAX || rp <= lp + 4u) return false;

    // Split top-level 3 arguments inside `(a0, a1, a2)`
    uint32_t as[3], ae[3];
    int nargs = 0;
    uint32_t seg = lp + 1u;
    {
        int pd = 0, bd = 0, sd = 0;
        for (uint32_t q = lp + 1u; q < rp; q++) {
            uint8_t tk = __ldg(cur.kinds + q);
            if (tk == TK_LPAREN) pd++;
            else if (tk == TK_RPAREN) pd--;
            else if (tk == TK_LBRACE) bd++;
            else if (tk == TK_RBRACE) bd--;
            else if (tk == TK_LBRACK) sd++;
            else if (tk == TK_RBRACK) sd--;
            else if (tk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) {
                if (nargs >= 2 || q <= seg) return false;
                as[nargs] = seg; ae[nargs] = q; nargs++;
                seg = q + 1u;
            }
        }
        if (nargs != 2 || rp <= seg) return false;
        as[2] = seg; ae[2] = rp;
        nargs = 3;
    }

    // Evaluate constant size `N` (`arg2`)
    int64_t n_val = -1;
    bool got_n = is_range_pure_const(as[2], ae[2], n_val);
    if (!got_n) {
        // Also support `sizeof var` (no parens)
        uint32_t s2 = as[2], e2 = ae[2];
        peel_outer_parens(s2, e2);
        if (e2 == s2 + 2u && __ldg(cur.kinds + s2) == TK_SIZEOF && __ldg(cur.kinds + s2 + 1u) == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + s2 + 1u), cur.src + __ldg(cur.offs + s2 + 1u), __ldg(cur.lens + s2 + 1u));
            if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].type_id < env->max_types) {
                const TypeRec& st = env->types[sc->locals[li].type_id];
                if (st.is_complete && st.size > 0u) { n_val = (int64_t)st.size; got_n = true; }
            }
        }
    }
    if (!got_n || n_val < 0) return false;
    if (mem_op == 3u) {
        if (n_val != 0 && n_val != 1 && n_val != 2 && n_val != 4 && n_val != 8) return false;
    } else {
        if (n_val > 32) return false;
    }

    uint32_t n = (uint32_t)n_val;
    bool result_unused = (ret_tid_override == TID_VOID) || (call_tok != UINT32_MAX && call_tok == discard_call_tok);
    discard_call_tok = UINT32_MAX;
    bool no_sse = (env->compile_flags & CF_NO_SSE) != 0u;

    // Match simple non-volatile, non-atomic stack-local `&local_var` or `(T*)&local_var`
    auto try_match_local_addr = [&](uint32_t s, uint32_t e, int32_t& out_li) -> bool {
        peel_outer_parens(s, e);
        if (s < e && __ldg(cur.kinds + s) == TK_LPAREN && cur.ts->d_match) {
            uint32_t crp = __ldg(cur.ts->d_match + s);
            if (crp != UINT32_MAX && crp + 2u <= e) {
                bool has_star = false, bad = false;
                for (uint32_t p = s + 1u; p < crp; p++) {
                    uint8_t pk = __ldg(cur.kinds + p);
                    if (pk == TK_STAR) has_star = true;
                    else if (pk == TK_COMMA || pk == TK_SEMI || pk == TK_LBRACE) { bad = true; break; }
                }
                if (has_star && !bad) {
                    s = crp + 1u;
                    peel_outer_parens(s, e);
                }
            }
        }
        if (s + 2u != e || __ldg(cur.kinds + s) != TK_AMP || __ldg(cur.kinds + s + 1u) != TK_IDENT) return false;
        int32_t li = find_local(__ldg(cur.vals + s + 1u), cur.src + __ldg(cur.offs + s + 1u), __ldg(cur.lens + s + 1u));
        if (li < 0 || sc->locals[li].kind != 0) return false;
        if ((sc->local_vol_mask[li] & 1u) != 0u) return false;
        if ((sc->local_flags[li] & LVF_REGISTER) != 0u) return false;
        uint32_t ltid = sc->locals[li].type_id;
        if (ltid >= env->max_types || env->types[ltid].is_atomic) return false;
        out_li = li;
        return true;
    };

    auto eval_arg = [&](int idx) -> ExprVal {
        TokCursor saved = cur;
        cur.pos = as[idx];
        cur.end = ae[idx];
        ExprVal ev = gen_assign(depth + 1);
        cur = saved;
        return ev;
    };

    // Helper: check if arg[idx] is a single non-float local scalar/ptr leaf (avoids PUSH/POP!)
    auto try_arg_local_scalar = [&](int idx, int32_t& out_slot, uint32_t& out_tid) -> bool {
        TokCursor saved = cur;
        cur.pos = as[idx];
        cur.end = ae[idx];
        uint32_t np = 0;
        bool ok = try_peek_local_scalar_leaf(np, out_slot, out_tid) && (np == ae[idx]);
        cur = saved;
        return ok;
    };

    auto emit_store_reg_to_mem = [&](uint8_t base, int32_t disp, uint8_t reg, uint32_t nb) {
        if (nb == 1u) a.mov_mr8(base, disp, reg);
        else if (nb == 2u) a.mov_mr16(base, disp, reg);
        else if (nb == 4u) a.mov_mr32(base, disp, reg);
        else a.mov_mr64(base, disp, reg);
    };
    auto emit_load_mem_to_reg = [&](uint8_t dst_r, uint8_t base, int32_t disp, uint32_t nb) {
        if (nb == 1u) a.movzx_rm8(dst_r, base, disp);
        else if (nb == 2u) a.movzx_rm16(dst_r, base, disp);
        else if (nb == 4u) a.mov_rm32(dst_r, base, disp);
        else a.mov_rm64(dst_r, base, disp);
    };
    // Emit unaligned copy of `nb` (0..32) bytes from [sbase + sdisp] -> [dbase + ddisp]
    // All loads happen BEFORE any store (overlap-safe!); clobbers RAX, RCX, RDX, R8.
    auto emit_copy_block = [&](uint8_t dbase, int32_t ddisp, uint8_t sbase, int32_t sdisp, uint32_t nb) {
        if (nb == 0u) return;
        if (nb == 1u || nb == 2u || nb == 4u || nb == 8u) {
            emit_load_mem_to_reg(RAX, sbase, sdisp, nb);
            emit_store_reg_to_mem(dbase, ddisp, RAX, nb);
        } else if (nb == 3u) {
            a.movzx_rm16(RAX, sbase, sdisp);
            a.movzx_rm16(RCX, sbase, sdisp + 1);
            a.mov_mr16(dbase, ddisp, RAX);
            a.mov_mr16(dbase, ddisp + 1, RCX);
        } else if (nb <= 7u) {
            int32_t tail = (int32_t)(nb - 4u);
            a.mov_rm32(RAX, sbase, sdisp);
            a.mov_rm32(RCX, sbase, sdisp + tail);
            a.mov_mr32(dbase, ddisp, RAX);
            a.mov_mr32(dbase, ddisp + tail, RCX);
        } else if (nb <= 15u) {
            int32_t tail = (int32_t)(nb - 8u);
            a.mov_rm64(RAX, sbase, sdisp);
            a.mov_rm64(RCX, sbase, sdisp + tail);
            a.mov_mr64(dbase, ddisp, RAX);
            a.mov_mr64(dbase, ddisp + tail, RCX);
        } else if (nb == 16u) {
            a.mov_rm64(RAX, sbase, sdisp);
            a.mov_rm64(RCX, sbase, sdisp + 8);
            a.mov_mr64(dbase, ddisp, RAX);
            a.mov_mr64(dbase, ddisp + 8, RCX);
        } else if (nb <= 24u) {
            int32_t tail = (int32_t)(nb - 8u);
            a.mov_rm64(RAX, sbase, sdisp);
            a.mov_rm64(RCX, sbase, sdisp + 8);
            a.mov_rm64(RDX, sbase, sdisp + tail);
            a.mov_mr64(dbase, ddisp, RAX);
            a.mov_mr64(dbase, ddisp + 8, RCX);
            a.mov_mr64(dbase, ddisp + tail, RDX);
        } else {
            int32_t tail = (int32_t)(nb - 8u);
            a.mov_rm64(RAX, sbase, sdisp);
            a.mov_rm64(RCX, sbase, sdisp + 8);
            a.mov_rm64(RDX, sbase, sdisp + 16);
            a.mov_rm64(R8,  sbase, sdisp + tail);
            a.mov_mr64(dbase, ddisp, RAX);
            a.mov_mr64(dbase, ddisp + 8, RCX);
            a.mov_mr64(dbase, ddisp + 16, RDX);
            a.mov_mr64(dbase, ddisp + tail, R8);
        }
    };

    // ==================== 1. MEMCPY (N <= 32) ====================
    if (mem_op == 1u) {
        int32_t dst_li = -1, src_li = -1;
        bool dst_is_loc = (n > 0u) && try_match_local_addr(as[0], ae[0], dst_li) &&
                          (env->types[sc->locals[dst_li].type_id].size >= n);
        bool src_is_loc = (n > 0u) && try_match_local_addr(as[1], ae[1], src_li) &&
                          (env->types[sc->locals[src_li].type_id].size >= n);

        // Scalar exact-size fast paths (1/2/4/8B): match RegAlloc slot kinds (GP/XMM) with ZERO IR_LEA!
        auto is_exact_scalar_loc = [&](int32_t li) -> bool {
            if (li < 0) return false;
            const TypeRec& lt = env->types[sc->locals[li].type_id];
            return (lt.size == n) && ty_is_scalar(lt) && lt.kind != TY_F80 && lt.kind != TY_BOOL;
        };
        bool dst_exact_sc = dst_is_loc && (n == 1u || n == 2u || n == 4u || n == 8u) && is_exact_scalar_loc(dst_li);
        bool src_exact_sc = src_is_loc && (n == 1u || n == 2u || n == 4u || n == 8u) && is_exact_scalar_loc(src_li);

        if (dst_is_loc) {
            if (sc->locals[dst_li].known_kind == 1 && (sc->local_flags[dst_li] & LVF_CONSTEXPR) == 0u) {
                sc->locals[dst_li].known_kind = 0;
                const_memo_epoch++;
            }
        }

        if (dst_exact_sc && src_exact_sc) {
            // Case 1A: memcpy(&local_dst, &local_src, 1|2|4|8) -> e.g. double<->uint64 bitcast in yyjson!
            uint32_t dtid = sc->locals[dst_li].type_id, stid = sc->locals[src_li].type_id;
            int32_t  dslt = sc->locals[dst_li].rbp_off, sslt = sc->locals[src_li].rbp_off;
            uint8_t  dk = env->types[dtid].kind, sk = env->types[stid].kind;
            bool dfp = (!no_sse && (dk == TY_F32 || dk == TY_F64));
            bool sfp = (!no_sse && (sk == TY_F32 || sk == TY_F64));
            if (dfp && sfp) {
                if (n == 4u) { a.movss_xm(XMM0, RBP, sslt); a.movss_mx(RBP, dslt, XMM0); }
                else         { a.movsd_xm(XMM0, RBP, sslt); a.movsd_mx(RBP, dslt, XMM0); }
            } else if (dfp && !sfp) {
                emit_load(stid, RBP, sslt);
                if (n == 4u) { a.movd_xr(XMM0, RAX); a.movss_mx(RBP, dslt, XMM0); }
                else         { a.movq_xr(XMM0, RAX); a.movsd_mx(RBP, dslt, XMM0); }
            } else if (!dfp && sfp) {
                if (n == 4u) { a.movss_xm(XMM0, RBP, sslt); a.movd_rx(RAX, XMM0); a.mov_mr32(RBP, dslt, RAX); }
                else         { a.movsd_xm(XMM0, RBP, sslt); a.movq_rx(RAX, XMM0); a.mov_mr64(RBP, dslt, RAX); }
            } else {
                emit_load(stid, RBP, sslt);
                emit_store_reg_to_mem(RBP, dslt, RAX, n);
            }
            if (!result_unused) a.lea(RAX, RBP, dslt, n);
        } else if (dst_exact_sc) {
            // Case 1B: memcpy(&local_dst, src_expr, 1|2|4|8) -> XXH_read64 / LZ4_read32 / MEM_read64!
            uint32_t dtid = sc->locals[dst_li].type_id;
            int32_t  dslt = sc->locals[dst_li].rbp_off;
            uint8_t  dk = env->types[dtid].kind;
            eval_arg(1); // src pointer in RAX
            if (!no_sse && dk == TY_F64)      { a.movsd_xm(XMM0, RAX, 0); a.movsd_mx(RBP, dslt, XMM0); }
            else if (!no_sse && dk == TY_F32) { a.movss_xm(XMM0, RAX, 0); a.movss_mx(RBP, dslt, XMM0); }
            else {
                emit_load_mem_to_reg(RAX, RAX, 0, n);
                emit_store_reg_to_mem(RBP, dslt, RAX, n);
            }
            if (!result_unused) a.lea(RAX, RBP, dslt, n);
        } else if (src_exact_sc) {
            // Case 1C: memcpy(dst_expr, &local_src, 1|2|4|8) -> LZ4_write32 / MEM_write64!
            uint32_t stid = sc->locals[src_li].type_id;
            int32_t  sslt = sc->locals[src_li].rbp_off;
            uint8_t  sk = env->types[stid].kind;
            eval_arg(0); // dst pointer in RAX
            a.mov_rr64(R10, RAX);
            if (!no_sse && sk == TY_F64)      { a.movsd_xm(XMM0, RBP, sslt); a.movsd_mx(R10, 0, XMM0); }
            else if (!no_sse && sk == TY_F32) { a.movss_xm(XMM0, RBP, sslt); a.movss_mx(R10, 0, XMM0); }
            else {
                emit_load(stid, RBP, sslt);
                emit_store_reg_to_mem(R10, 0, RAX, n);
            }
            if (!result_unused) a.mov_rr64(RAX, R10);
        } else if (dst_is_loc && result_unused && n > 0u) {
            // Case 1D: memcpy(&local_agg_or_arr, src_expr, N<=32) with unused return -> direct [RBP + dslt] (SROA!)
            int32_t dslt = sc->locals[dst_li].rbp_off;
            if (src_is_loc) {
                emit_copy_block(RBP, dslt, RBP, sc->locals[src_li].rbp_off, n);
            } else {
                eval_arg(1); // src pointer in RAX
                a.mov_rr64(R11, RAX);
                emit_copy_block(RBP, dslt, R11, 0, n);
            }
        } else if (src_is_loc && n > 0u) {
            // Case 1E: memcpy(dst_expr, &local_agg_or_arr, N<=32) -> zero IR_LEA on src!
            int32_t sslt = sc->locals[src_li].rbp_off;
            eval_arg(0);
            a.mov_rr64(R10, RAX);
            emit_copy_block(R10, 0, RBP, sslt, n);
            if (!result_unused) a.mov_rr64(RAX, R10);
        } else {
            // Case 1F: general memcpy(dst_expr, src_expr, 0..32)
            eval_arg(0); // dst in RAX
            int32_t s_slot = 0; uint32_t s_tid = 0;
            if (try_arg_local_scalar(1, s_slot, s_tid)) {
                a.mov_rr64(R10, RAX);
                emit_load(s_tid, RBP, s_slot);
                a.mov_rr64(R11, RAX);
            } else {
                a.push(RAX);
                eval_arg(1);
                a.mov_rr64(R11, RAX);
                a.pop(R10);
            }
            emit_copy_block(R10, 0, R11, 0, n);
            if (!result_unused) a.mov_rr64(RAX, R10);
        }
        cur.pos = rp + 1u;
        out_val = {ret_tid_override, false, 0, 0};
        return true;
    }

    // ==================== 2. MEMSET (N <= 32) ====================
    if (mem_op == 2u) {
        int64_t c_const = 0;
        bool c_is_const = is_range_pure_const(as[1], ae[1], c_const);
        int32_t dst_li = -1;
        bool dst_is_loc = (n > 0u) && result_unused && try_match_local_addr(as[0], ae[0], dst_li) &&
                          (env->types[sc->locals[dst_li].type_id].size >= n);
        if (dst_is_loc) {
            if (sc->locals[dst_li].known_kind == 1 && (sc->local_flags[dst_li] & LVF_CONSTEXPR) == 0u) {
                sc->locals[dst_li].known_kind = 0;
                const_memo_epoch++;
            }
            if (!c_is_const) {
                ExprVal cv = eval_arg(1);
                emit_cast(ty_decay(*env, cv.type_id), TID_I32);
            }
        } else {
            eval_arg(0); // dst in RAX
            if (c_is_const) {
                a.mov_rr64(R10, RAX);
            } else {
                int32_t c_slot = 0; uint32_t c_tid = 0;
                if (try_arg_local_scalar(1, c_slot, c_tid)) {
                    a.mov_rr64(R10, RAX);
                    emit_load(c_tid, RBP, c_slot);
                    emit_cast(c_tid, TID_I32);
                } else {
                    a.push(RAX);
                    ExprVal cv = eval_arg(1);
                    emit_cast(ty_decay(*env, cv.type_id), TID_I32);
                    a.pop(R10);
                }
            }
        }

        if (n > 0u) {
            // Broadcast fill byte into RCX
            if (c_is_const) {
                uint8_t cb = (uint8_t)c_const;
                uint64_t pat64 = (uint64_t)cb * 0x0101010101010101ULL;
                if (n == 1u) {
                    if (cb == 0u) a.xor_rr32(RCX, RCX); else a.mov_ri32(RCX, cb);
                } else if (n <= 7u) {
                    uint32_t pat32 = (uint32_t)pat64;
                    if (pat32 == 0u) a.xor_rr32(RCX, RCX); else a.mov_ri32(RCX, pat32);
                } else {
                    if (pat64 == 0ULL) a.xor_rr32(RCX, RCX); else a.mov_ri64(RCX, pat64);
                }
            } else {
                if (n == 1u) {
                    a.mov_rr32(RCX, RAX);
                } else {
                    a.movzx_rr8(RCX, RAX);
                    if (n <= 7u) a.imul_rri32(RCX, RCX, 0x01010101);
                    else { a.mov_ri64(RDX, 0x0101010101010101ULL); a.imul_rr64(RCX, RDX); }
                }
            }
            uint8_t dbase = dst_is_loc ? RBP : R10;
            int32_t ddisp = dst_is_loc ? sc->locals[dst_li].rbp_off : 0;
            if (dst_is_loc && !no_sse && env->types[sc->locals[dst_li].type_id].size == n &&
                (env->types[sc->locals[dst_li].type_id].kind == TY_F64 || env->types[sc->locals[dst_li].type_id].kind == TY_F32)) {
                if (n == 4u) { a.movd_xr(XMM0, RCX); a.movss_mx(RBP, ddisp, XMM0); }
                else         { a.movq_xr(XMM0, RCX); a.movsd_mx(RBP, ddisp, XMM0); }
            } else if (n == 1u) {
                a.mov_mr8(dbase, ddisp, RCX);
            } else if (n == 2u) {
                a.mov_mr16(dbase, ddisp, RCX);
            } else if (n == 3u) {
                a.mov_mr16(dbase, ddisp, RCX);
                a.mov_mr8(dbase, ddisp + 2, RCX);
            } else if (n == 4u) {
                a.mov_mr32(dbase, ddisp, RCX);
            } else if (n <= 7u) {
                a.mov_mr32(dbase, ddisp, RCX);
                a.mov_mr32(dbase, ddisp + (int32_t)(n - 4u), RCX);
            } else if (n == 8u) {
                a.mov_mr64(dbase, ddisp, RCX);
            } else if (n <= 15u) {
                a.mov_mr64(dbase, ddisp, RCX);
                a.mov_mr64(dbase, ddisp + (int32_t)(n - 8u), RCX);
            } else if (n == 16u) {
                a.mov_mr64(dbase, ddisp, RCX);
                a.mov_mr64(dbase, ddisp + 8, RCX);
            } else if (n <= 24u) {
                a.mov_mr64(dbase, ddisp, RCX);
                a.mov_mr64(dbase, ddisp + 8, RCX);
                a.mov_mr64(dbase, ddisp + (int32_t)(n - 8u), RCX);
            } else {
                a.mov_mr64(dbase, ddisp, RCX);
                a.mov_mr64(dbase, ddisp + 8, RCX);
                a.mov_mr64(dbase, ddisp + 16, RCX);
                a.mov_mr64(dbase, ddisp + (int32_t)(n - 8u), RCX);
            }
        }
        if (!result_unused && !dst_is_loc) a.mov_rr64(RAX, R10);
        cur.pos = rp + 1u;
        out_val = {ret_tid_override, false, 0, 0};
        return true;
    }

    // ==================== 3. MEMCMP (N in {0, 1, 2, 4, 8}) ====================
    {
        eval_arg(0); // a in RAX
        int32_t b_slot = 0; uint32_t b_tid = 0;
        if (try_arg_local_scalar(1, b_slot, b_tid)) {
            a.mov_rr64(R10, RAX);
            emit_load(b_tid, RBP, b_slot);
            a.mov_rr64(R11, RAX);
        } else {
            a.push(RAX);
            eval_arg(1);
            a.mov_rr64(R11, RAX);
            a.pop(R10);
        }
        if (n == 0u) {
            a.xor_rr32(RAX, RAX);
        } else if (n == 1u) {
            a.movzx_rm8(RAX, R10, 0);
            a.movzx_rm8(RCX, R11, 0);
            a.sub_rr32(RAX, RCX);
            a.movsxd_rr(RAX, RAX);
        } else if (n == 2u) {
            a.movzx_rm16(RAX, R10, 0);
            a.bswap32(RAX);
            a.movzx_rm16(RCX, R11, 0);
            a.bswap32(RCX);
            a.cmp_rr32(RAX, RCX);
            a.setcc(CC_A, RAX);
            a.setcc(CC_B, RCX);
            a.sub_rr32(RAX, RCX);
            a.movsxd_rr(RAX, RAX);
        } else if (n == 4u) {
            a.mov_rm32(RAX, R10, 0);
            a.bswap32(RAX);
            a.mov_rm32(RCX, R11, 0);
            a.bswap32(RCX);
            a.cmp_rr32(RAX, RCX);
            a.setcc(CC_A, RAX);
            a.setcc(CC_B, RCX);
            a.sub_rr32(RAX, RCX);
            a.movsxd_rr(RAX, RAX);
        } else { // n == 8u
            a.mov_rm64(RAX, R10, 0);
            a.bswap64(RAX);
            a.mov_rm64(RCX, R11, 0);
            a.bswap64(RCX);
            a.cmp_rr64(RAX, RCX);
            a.setcc(CC_A, RAX);
            a.setcc(CC_B, RCX);
            a.sub_rr32(RAX, RCX);
            a.movsxd_rr(RAX, RAX);
        }
        cur.pos = rp + 1u;
        out_val = {ret_tid_override, false, 0, 0};
        return true;
    }
}

