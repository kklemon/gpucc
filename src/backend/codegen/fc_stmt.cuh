#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)


// O(1) inline fast-reject for obviously-runtime `if (cond)` expressions (avoids ABI call to is_range_const_bool!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::if_cond_maybe_const(uint32_t cs, uint32_t ce) const {
    peel_outer_parens(cs, ce);
    uint32_t n = ce - cs;
    if (n == 0) return false;
    if (n == 1) {
        uint8_t k0 = __ldg(cur.kinds + cs);
        if (k0 == TK_INT || k0 == TK_CHAR || k0 == TK_TRUE || k0 == TK_FALSE || k0 == TK_NULLPTR) return true;
        if (k0 == TK_IDENT) {
            int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
            if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
            return true;
        }
        return false;
    }
    if (n == 2) {
        uint8_t k0 = __ldg(cur.kinds + cs);
        if (k0 == TK_STAR) return false;
        if (k0 == TK_BANG) {
            uint8_t k1 = __ldg(cur.kinds + cs + 1u);
            if (k1 == TK_IDENT) {
                int32_t li = find_local(__ldg(cur.vals + cs + 1u), cur.src + __ldg(cur.offs + cs + 1u), __ldg(cur.lens + cs + 1u));
                if (li >= 0) return (sc->locals[li].kind == 3) || (sc->locals[li].kind == 0 && sc->locals[li].known_kind == 1);
            }
            return true;
        }
    }
    if (n == 3 && __ldg(cur.kinds + cs) == TK_IDENT) {
        uint8_t k1 = __ldg(cur.kinds + cs + 1u);
        if (k1 == TK_ARROW || k1 == TK_DOT) return false;
        if (k1 >= TK_LT && k1 <= TK_NE) {
            int32_t li = find_local(__ldg(cur.vals + cs), cur.src + __ldg(cur.offs + cs), __ldg(cur.lens + cs));
            if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind == 0) return false;
        }
    }
    // Fast-reject `!p->field`, `p->field == x`, `a[i] == x` (100% runtime in both C99 and kernel!)
    if (n == 4 && __ldg(cur.kinds + cs) == TK_BANG && __ldg(cur.kinds + cs + 1u) == TK_IDENT) {
        uint8_t k2 = __ldg(cur.kinds + cs + 2u);
        if (k2 == TK_ARROW || k2 == TK_DOT) return false;
    }
    if (n == 5 && __ldg(cur.kinds + cs) == TK_IDENT) {
        uint8_t k1 = __ldg(cur.kinds + cs + 1u);
        uint8_t k3 = __ldg(cur.kinds + cs + 3u);
        if ((k1 == TK_ARROW || k1 == TK_DOT) && k3 >= TK_LT && k3 <= TK_NE) return false;
    }
    // In pure-C99 non-kernel builds, skip full recursive is_range_const_bool on multi-clause runtime expressions
    // unless they contain a standalone boolean literal (`0`/`1`), `sizeof`/`__builtin_constant_p`, `int cmp int`,
    // or a known-const local (checked in O(1) via 64-bit const_local_bloom)!
    if (!is_kernel_model() && (!has_any_const_local || num_const_locals <= 64u) && n >= 4u) {
        uint64_t bloom = has_any_const_local ? const_local_bloom : 0ULL;
        for (uint32_t p = cs; p < ce; p++) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_IDENT && bloom != 0ULL) {
                if (bloom & (1ULL << (__ldg(cur.vals + p) & 63u))) return true;
            }
            if (k == TK_SIZEOF || k == TK_ALIGNOF || k == TK_BUILTIN_CONSTANT_P ||
                k == TK_BUILTIN_CHOOSE_EXPR || k == TK_GENERIC || k == TK_BUILTIN_OFFSETOF) {
                return true;
            }
            if (k == TK_INT || k == TK_CHAR) {
                uint8_t pk = (p > cs) ? __ldg(cur.kinds + p - 1u) : TK_LPAREN;
                uint8_t nk = (p + 1u < ce) ? __ldg(cur.kinds + p + 1u) : TK_RPAREN;
                if ((pk == TK_LPAREN || pk == TK_BANG || pk == TK_LAND || pk == TK_LOR) &&
                    (nk == TK_RPAREN || nk == TK_LAND || nk == TK_LOR)) {
                    return true;
                }
                if (p + 2u < ce && nk >= TK_LT && nk <= TK_NE) {
                    uint8_t k2 = __ldg(cur.kinds + p + 2u);
                    if (k2 == TK_INT || k2 == TK_CHAR) return true;
                }
            }
        }
        return false;
    }
    return true;
}


// Outlined `switch (expr) stmt` handler (keeps gen_stmt compact in L1I!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_switch(int depth) {
    cur.pos++;
    if (is_kernel_model() && !tu_is_strict_c99(*env) && cur.kind() == TK_LPAREN) {
        uint32_t cond_s = cur.pos + 1;
        uint32_t save_lp = cur.pos;
        cur.skip_balanced(TK_LPAREN, TK_RPAREN);
        uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
        int64_t sw_val = 0;
        if (cur.kind() == TK_LBRACE && if_cond_maybe_const(cond_s, cond_e) && is_range_pure_const(cond_s, cond_e, sw_val)) {
            uint32_t body_lbrace = cur.pos;
            uint32_t body_rbrace = (cur.ts->d_match[body_lbrace] != UINT32_MAX && cur.ts->d_match[body_lbrace] < cur.end)
                                   ? cur.ts->d_match[body_lbrace] : cur.end;
            uint32_t match_pos = UINT32_MAX, def_pos = UINT32_MAX;
            uint32_t p = body_lbrace + 1;
            int bdep = 0;
            bool has_nested_case = false;
            while (p < body_rbrace) {
                uint8_t tk = cur.kinds[p];
                if (tk == TK_LBRACE) { bdep++; p++; continue; }
                if (tk == TK_RBRACE) { if (bdep > 0) bdep--; p++; continue; }
                if (tk == TK_SWITCH) {
                    TokCursor swc{cur.ts, p + 1u, body_rbrace, cur.dscr};
                    if (swc.kind() == TK_LPAREN) {
                        swc.skip_balanced(TK_LPAREN, TK_RPAREN);
                        if (swc.kind() == TK_LBRACE &&
                            cur.ts->d_match[swc.pos] != UINT32_MAX &&
                            cur.ts->d_match[swc.pos] < body_rbrace) {
                            p = cur.ts->d_match[swc.pos] + 1u;
                            continue;
                        }
                    }
                    has_nested_case = true;
                    break;
                }
                if (bdep > 0 && (tk == TK_CASE || tk == TK_DEFAULT)) {
                    // Duff's device or `if (0) { case ...: }` nested inside block/loop!
                    // Must use full runtime switch dispatch, never constant-switch slice!
                    has_nested_case = true;
                    break;
                }
                if (bdep == 0 && tk == TK_CASE) {
                    TokCursor cc{cur.ts, p + 1, body_rbrace, cur.dscr};
                    int64_t cv = parse_const_expr(cc, *env, 0);
                    int64_t cv_hi = cv;
                    if (cc.match(TK_ELLIPSIS)) cv_hi = parse_const_expr(cc, *env, 0);
                    cc.match(TK_COLON);
                    if (sw_val >= cv && sw_val <= cv_hi && match_pos == UINT32_MAX) match_pos = cc.pos;
                    p = cc.pos;
                    continue;
                }
                if (bdep == 0 && tk == TK_DEFAULT) {
                    p++;
                    if (p < body_rbrace && cur.kinds[p] == TK_COLON) p++;
                    if (def_pos == UINT32_MAX) def_pos = p;
                    continue;
                }
                p++;
            }
            if (!has_nested_case) {
            uint32_t pick = (match_pos != UINT32_MAX) ? match_pos : def_pos;
            uint32_t b_start = num_breaks;
            if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals, scope_depth};
            if (pick != UINT32_MAX) {
                TokCursor saved = cur;
                cur.pos = pick;
                cur.end = body_rbrace;
                push_scope();
                bool broke = false;
                while (cur.pos < cur.end && !broke) {
                    uint8_t nk = cur.kind();
                    if (nk == TK_CASE || nk == TK_DEFAULT) {
                        if (num_breaks > b_start) { broke = true; break; }
                        if (nk == TK_CASE) {
                            cur.pos++; parse_const_expr(cur, *env, 0);
                            if (cur.match(TK_ELLIPSIS)) parse_const_expr(cur, *env, 0);
                            cur.match(TK_COLON);
                        } else { cur.pos++; cur.match(TK_COLON); }
                        continue;
                    }
                    if (nk == TK_BREAK) { cur.pos++; cur.match(TK_SEMI); broke = true; break; }
                    uint32_t bf = cur.pos;
                    uint32_t r_before = num_rets;
                    if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                    else gen_stmt(depth + 1);
                    if (num_breaks > b_start || num_rets > r_before) {
                        uint8_t after_k = cur.kind();
                        if (after_k == TK_CASE || after_k == TK_DEFAULT || after_k == TK_RBRACE) { broke = true; break; }
                    }
                    if (cur.pos == bf) cur.pos++;
                }
                pop_scope();
                cur = saved;
            }
            if (loop_depth > 0) loop_depth--;
            uint32_t exit_pos = a.pos;
            for (uint32_t bi = b_start; bi < num_breaks; bi++) a.patch_branch(sc->break_patches[bi], exit_pos);
            num_breaks = b_start;
            cur.pos = (body_rbrace < cur.end) ? (body_rbrace + 1) : cur.end;
            stmt_terminated = false;
            return;
            }
        }
        cur.pos = save_lp;
    }
    expect_tok(TK_LPAREN, "expected '(' after 'switch'");
    uint32_t cond_tok = cur.pos;
    ExprVal ev = gen_expr(depth + 1);
    expect_tok(TK_RPAREN, "expected ')' after switch expression");
    uint32_t raw_t = ty_decay(*env, ev.type_id);
    if (raw_t < env->max_types && !ty_is_int(env->types[raw_t]) &&
        env->types[raw_t].kind != TY_I128 && env->types[raw_t].kind != TY_U128) {
        emit_err_at(cond_tok, "switch quantity not an integer");
    }
    uint32_t etid = ty_int_promote(*env, raw_t);
    bool sw128 = (env->types[etid].kind == TY_I128 || env->types[etid].kind == TY_U128);
    int32_t slot = 0;
    if (sw128) {
        slot = alloc_stack(16, 16);
        a.mov_rm64(RCX, RAX, 0);
        a.mov_rm64(RDX, RAX, 8);
        a.mov_mr64(RBP, slot, RCX);
        a.mov_mr64(RBP, slot + 8, RDX);
    } else {
        emit_cast(ev.type_id, etid);
        slot = alloc_stack(8, 8);
        a.mov_mr64(RBP, slot, RAX);
    }

    uint32_t j_disp = a.jmp_rel32();
    uint32_t b_start = num_breaks;
    uint32_t c_start = num_cases;

    if (switch_depth < FC_MAX_SWITCHES) {
        sc->switches[switch_depth++] = {j_disp, c_start, 0, -1, b_start, etid, slot};
    }
    if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, num_conts, true, num_locals, scope_depth};

    invalidate_mutated_locals(cur.pos, cur.end);
    if (par_desc && par_desc->mode == PAR_SWITCH && !par_desc->skel_ok &&
        !sw128 &&
        max_frame_align <= 16u && !inline_depth && cur.pos == par_desc->split_lbrace &&
        !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth > 0 && loop_depth > 0) {
        push_scope();
        if (par_desc->seq_start_tok > par_desc->split_lbrace + 1u) {
            TokCursor saved_sw = cur;
            cur.pos = par_desc->split_lbrace + 1u;
            cur.end = par_desc->seq_start_tok;
            while (cur.pos < cur.end && cur.kind() != TK_EOF) {
                uint32_t bf = cur.pos;
                if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
                else gen_stmt(depth + 1);
                if (cur.pos == bf) cur.pos++;
            }
            cur = saved_sw;
            invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->split_rbrace);
        }
        branch_depth++;
        snapshot_par_state(*par_desc);
        branch_depth--;
        par_desc->hole_ir_pos = a.pos;
        par_desc->sw_j_disp = j_disp;
        par_desc->sw_expr_slot = slot;
        par_desc->sw_expr_tid = etid;
        bool has_ol = false;
        for (int32_t li = (int32_t)loop_depth - 2; li >= 0; li--) {
            if (!sc->loops[li].is_switch) { has_ol = true; break; }
        }
        par_desc->has_outer_loop = has_ol ? 1u : 0u;
        uint32_t d_brk = a.jmp_rel32();
        if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
        uint32_t d_cnt = a.jmp_rel32();
        if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
        uint32_t d_ret = a.jmp_rel32();
        if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
        par_desc->suffix_skel_pos = a.pos;
        par_desc->skel_ok = (!has_any_cleanup && num_locals < FC_MAX_LOCALS) ? 1u : 0u;
        pop_scope(false);
        cur.pos = (par_desc->split_rbrace < cur.end) ? (par_desc->split_rbrace + 1u) : cur.end;
        if (loop_depth > 0) loop_depth--;
        if (switch_depth > 0) {
            SwitchFrame sf = sc->switches[--switch_depth];
            num_cases = sf.case_start;
        }
        uint32_t exit_pos = a.pos;
        par_desc->skel_brk_pos = exit_pos;
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
        num_breaks = b_start;
        stmt_terminated = false;
        return;
    }
    branch_depth++;
    gen_stmt(depth + 1);
    branch_depth--;

    if (loop_depth > 0) loop_depth--;
    uint32_t j_after_body = a.jmp_rel32();

    a.patch_branch(j_disp, a.pos);
    if (switch_depth > 0) {
        SwitchFrame sf = sc->switches[--switch_depth];
        const TypeRec& sw_et = env->types[sf.expr_tid];
        bool is_sf128 = (sw_et.kind == TY_I128 || sw_et.kind == TY_U128);
        a.mov_rm64(RAX, RBP, sf.expr_slot);
        if (is_sf128) a.mov_rm64(RDX, RBP, sf.expr_slot + 8);

        if (cf_opt_level(env->compile_flags) >= 2u && !is_sf128 && sf.case_count >= 4u) {
            // O(log2 K) Balanced Binary-Search Decision Tree + Contiguous Range Merging!
            SwitchCaseRec* cs = sc->cases + sf.case_start;
            uint32_t kcnt = sf.case_count;
            bool is_u = (sw_et.is_unsigned != 0);
            bool is_32 = (sw_et.size == 4u);

            auto val_lt = [&](int64_t a_v, int64_t b_v) -> bool {
                return is_u ? ((uint64_t)a_v < (uint64_t)b_v) : (a_v < b_v);
            };
            // In-place Shell sort (Ciura gaps, O(K log K), zero recursion, zero extra memory)
            static const uint16_t GAPS[8] = {701u, 301u, 132u, 57u, 23u, 10u, 4u, 1u};
            for (int gi = 0; gi < 8; gi++) {
                uint32_t g = GAPS[gi];
                if (g >= kcnt) continue;
                for (uint32_t i = g; i < kcnt; i++) {
                    SwitchCaseRec tmp = cs[i];
                    uint32_t j = i;
                    while (j >= g && val_lt(tmp.val, cs[j - g].val)) {
                        cs[j] = cs[j - g];
                        j -= g;
                    }
                    cs[j] = tmp;
                }
            }

            // Contiguous range merging in-place (store span = hi - lo in `is_default`, max 255)
            // Only merges consecutive values that share the EXACT SAME `target_pos`!
            uint32_t nr = 0u;
            for (uint32_t i = 0; i < kcnt; ) {
                int64_t lo_v = cs[i].val;
                uint32_t tgt = cs[i].target_pos;
                uint32_t span = 0u;
                uint32_t j = i + 1u;
                while (j < kcnt && span < 255u && cs[j].target_pos == tgt) {
                    int64_t cur_hi = (int64_t)((uint64_t)lo_v + (uint64_t)span);
                    bool next_ok = is_u
                        ? ((uint64_t)cur_hi < ~0ULL && (uint64_t)cs[j].val == (uint64_t)cur_hi + 1ULL)
                        : (cur_hi < 0x7FFFFFFFFFFFFFFFLL && cs[j].val == cur_hi + 1LL);
                    if (!next_ok) break;
                    span++;
                    j++;
                }
                cs[nr].val = lo_v;
                cs[nr].target_pos = tgt;
                cs[nr].is_default = (uint8_t)span;
                nr++;
                i = j;
            }

            uint8_t cc_lt = is_u ? CC_B  : CC_L;
            uint8_t cc_le = is_u ? CC_BE : CC_LE;
            uint8_t cc_gt = is_u ? CC_A  : CC_G;
            // Miss target: jump to default_pos if present, else jump to j_after_body (JMP exit_pos; threaded by CFG opt!)
            uint32_t miss_target = (sf.default_pos >= 0) ? (uint32_t)sf.default_pos : j_after_body;

            auto emit_cmp_rax = [&](int64_t v) {
                if (is_32) {
                    a.cmp_ri32(RAX, (int32_t)(uint32_t)v);
                } else if (v >= -2147483648LL && v <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)v);
                } else {
                    a.mov_ri64(RCX, (uint64_t)v);
                    a.cmp_rr64(RAX, RCX);
                }
            };
            auto emit_range_test = [&](const SwitchCaseRec& r) {
                if (r.is_default == 0u) {
                    emit_cmp_rax(r.val);
                    uint32_t jm = a.jcc_rel32(CC_E);
                    a.patch_branch(jm, r.target_pos);
                } else {
                    if (is_32) {
                        a.mov_rr32(RCX, RAX);
                        if (r.val != 0) a.sub_ri32(RCX, (int32_t)(uint32_t)r.val);
                        a.cmp_ri32(RCX, (int32_t)r.is_default);
                    } else {
                        a.mov_rr64(RCX, RAX);
                        if (r.val != 0) {
                            if (r.val >= -2147483648LL && r.val <= 2147483647LL) a.sub_ri64(RCX, (int32_t)r.val);
                            else { a.mov_ri64(RDX, (uint64_t)r.val); a.sub_rr64(RCX, RDX); }
                        }
                        a.cmp_ri64(RCX, (int32_t)r.is_default);
                    }
                    uint32_t jm = a.jcc_rel32(CC_BE);
                    a.patch_branch(jm, r.target_pos);
                }
            };

            // Iterative balanced binary search tree (depth <= 10 for <= 1024 cases!)
            struct SwNode { uint16_t lo, hi; uint32_t inc_br; };
            SwNode work[32];
            int wsp = 0;
            work[wsp++] = {0u, (uint16_t)(nr - 1u), UINT32_MAX};
            while (wsp > 0) {
                SwNode nd = work[--wsp];
                if (nd.inc_br != UINT32_MAX) a.patch_branch(nd.inc_br, a.pos);
                uint32_t cnt = (uint32_t)nd.hi - (uint32_t)nd.lo + 1u;
                if (cnt <= 3u || wsp >= 29) {
                    for (uint32_t idx = nd.lo; idx <= nd.hi; idx++) emit_range_test(cs[idx]);
                    if (wsp > 0 || sf.default_pos >= 0) {
                        uint32_t jd = a.jmp_rel32();
                        a.patch_branch(jd, miss_target);
                    }
                } else {
                    uint16_t mid = (uint16_t)(nd.lo + (cnt >> 1));
                    const SwitchCaseRec& pv = cs[mid];
                    if (pv.is_default == 0u) {
                        emit_cmp_rax(pv.val);
                        uint32_t j_eq = a.jcc_rel32(CC_E);
                        a.patch_branch(j_eq, pv.target_pos);
                        uint32_t j_gt = a.jcc_rel32(cc_gt);
                        // Push right subtree (taken), then left subtree (fall-through immediately next!)
                        work[wsp++] = {(uint16_t)(mid + 1u), nd.hi, j_gt};
                        work[wsp++] = {nd.lo, (uint16_t)(mid - 1u), UINT32_MAX};
                    } else {
                        int64_t hi_v = (int64_t)((uint64_t)pv.val + (uint64_t)pv.is_default);
                        emit_cmp_rax(pv.val);
                        uint32_t j_lt = a.jcc_rel32(cc_lt);
                        emit_cmp_rax(hi_v);
                        uint32_t j_le = a.jcc_rel32(cc_le);
                        a.patch_branch(j_le, pv.target_pos);
                        // Push left subtree (taken), then right subtree (fall-through immediately next!)
                        work[wsp++] = {nd.lo, (uint16_t)(mid - 1u), j_lt};
                        work[wsp++] = {(uint16_t)(mid + 1u), nd.hi, UINT32_MAX};
                    }
                }
            }
        } else {
            bool is_32 = (sw_et.size == 4u);
            bool is_u  = (sw_et.is_unsigned != 0);
            uint32_t c_end = sf.case_start + sf.case_count;
            for (uint32_t i = sf.case_start; i < c_end; ) {
                const SwitchCaseRec& cr = sc->cases[i];
                if (!is_sf128) {
                    // Coalesce contiguous runs with identical target_pos (e.g. GNU `case lo ... hi:`)
                    // into a single `(uint)(RAX - lo) <= span` range test -> prevents IR cap overflow on small funcs!
                    uint32_t span = 0u;
                    uint32_t j = i + 1u;
                    while (j < c_end && span < 255u && sc->cases[j].target_pos == cr.target_pos) {
                        int64_t cur_hi = (int64_t)((uint64_t)cr.val + (uint64_t)span);
                        bool next_ok = is_u
                            ? ((uint64_t)cur_hi < ~0ULL && (uint64_t)sc->cases[j].val == (uint64_t)cur_hi + 1ULL)
                            : (cur_hi < 0x7FFFFFFFFFFFFFFFLL && sc->cases[j].val == cur_hi + 1LL);
                        if (!next_ok) break;
                        span++;
                        j++;
                    }
                    if (span >= 2u) {
                        if (is_32) {
                            a.mov_rr32(RCX, RAX);
                            if (cr.val != 0) a.sub_ri32(RCX, (int32_t)(uint32_t)cr.val);
                            a.cmp_ri32(RCX, (int32_t)span);
                        } else {
                            a.mov_rr64(RCX, RAX);
                            if (cr.val != 0) {
                                if (cr.val >= -2147483648LL && cr.val <= 2147483647LL) a.sub_ri64(RCX, (int32_t)cr.val);
                                else { a.mov_ri64(RDX, (uint64_t)cr.val); a.sub_rr64(RCX, RDX); }
                            }
                            a.cmp_ri64(RCX, (int32_t)span);
                        }
                        uint32_t jm = a.jcc_rel32(CC_BE);
                        a.patch_branch(jm, cr.target_pos);
                        i = j;
                        continue;
                    }
                }
                uint32_t j_skip_hi = UINT32_MAX;
                if (is_sf128) {
                    uint64_t exp_hi = (cr.val < 0) ? ~0ULL : 0ULL;
                    if (exp_hi == 0ULL) a.cmp_ri64(RDX, 0);
                    else a.cmp_ri64(RDX, -1);
                    j_skip_hi = a.jcc_rel32(CC_NE);
                }
                if (cr.val >= -2147483648LL && cr.val <= 2147483647LL) {
                    a.cmp_ri64(RAX, (int32_t)cr.val);
                } else {
                    a.mov_ri64(RCX, (uint64_t)cr.val);
                    a.cmp_rr64(RAX, RCX);
                }
                uint32_t jm = a.jcc_rel32(CC_E);
                a.patch_branch(jm, cr.target_pos);
                if (j_skip_hi != UINT32_MAX) a.patch_branch(j_skip_hi, a.pos);
                i++;
            }
            if (sf.default_pos >= 0) {
                uint32_t jd = a.jmp_rel32();
                a.patch_branch(jd, (uint32_t)sf.default_pos);
            }
        }
        num_cases = sf.case_start;
    }

    uint32_t exit_pos = a.pos;
    a.patch_branch(j_after_body, exit_pos);
    for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
    num_breaks = b_start;
    stmt_terminated = false;
}


// ---- Decomposed Statement Helpers (__forceinline__ -> zero extra recursion stack!) ----

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_compound(int depth) {
    uint32_t lbrace_pos = cur.pos;
    cur.pos++;
    push_scope();
    bool block_dead = false;
    while (cur.pos < cur.end && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF) {
        if (par_desc && par_desc->mode == PAR_SEQ && !par_desc->skel_ok &&
            max_frame_align <= 16u && !inline_depth && lbrace_pos == par_desc->split_lbrace && cur.pos == par_desc->seq_start_tok) {
            bool skip_kern_bool = false;
            if (is_kernel_model() && has_any_const_local &&
                (par_desc->seq_end_tok - par_desc->seq_start_tok) < 3000u) {
                uint32_t nchk = (num_const_locals <= 64u) ? num_const_locals : num_locals;
                for (uint32_t ci = 0; ci < nchk; ci++) {
                    uint32_t li = (num_const_locals <= 64u) ? sc->const_local_list[ci] : ci;
                    if (li < num_locals && sc->locals[li].known_kind == 1 &&
                        env->types[sc->locals[li].type_id].kind == TY_BOOL) {
                        skip_kern_bool = true;
                        break;
                    }
                }
            }
            if (!skip_kern_bool && !block_dead && !has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
                invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
                snapshot_par_state(*par_desc);
                par_desc->hole_ir_pos = a.pos;
                par_desc->sw_j_disp = UINT32_MAX;
                bool has_ol = (loop_depth > 0);
                par_desc->has_outer_loop = has_ol ? 1u : 0u;
                uint32_t d_brk = a.jmp_rel32();
                if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
                uint32_t d_cnt = a.jmp_rel32();
                if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
                uint32_t d_ret = a.jmp_rel32();
                if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
                par_desc->suffix_skel_pos = a.pos;
                par_desc->skel_brk_pos = a.pos;
                par_desc->skel_ok = 1;
                cur.pos = par_desc->seq_end_tok;
                stmt_terminated = false;
                block_dead = false;
                continue;
            }
        }
        uint32_t before = cur.pos;
        if (block_dead) {
            uint8_t dk = cur.kind();
            if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                block_dead = false;
            } else {
                // Check if this skipped statement (including do/while/for/if/switch/block!) contains ANY internal C label!
                // Critical for `goto inside; do { ... inside: ... } while (...);` (Linux fs/namei.c `hashlen_string`)!
                uint32_t save_p = cur.pos;
                skip_dead_stmt(0);
                uint32_t probe_end = cur.pos;
                cur.pos = save_p;
                bool has_inner_lbl = range_has_label(save_p, probe_end);
                if (!has_inner_lbl && switch_depth > 0) {
                    for (uint32_t p = save_p; p < probe_end; p++) {
                        if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                    }
                }
                if (!has_inner_lbl) {
                    cur.pos = probe_end;
                    if (cur.pos == before) cur.pos++;
                    continue;
                }
                block_dead = false;
            }
        }
        if (is_local_or_global_type_start()) {
            gen_local_decl(depth + 1);
            stmt_terminated = false;
        } else {
            gen_stmt(depth + 1);
            if (stmt_terminated) block_dead = true;
        }
        if (cur.pos == before) cur.pos++; // progress guarantee
    }
    pop_scope(!block_dead);
    expect_tok(TK_RBRACE, "expected '}' before end of input");
    stmt_terminated = block_dead;
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_labels(int depth) {
    invalidate_mutated_locals(cur.pos, cur.end);
    while (cur.pos < cur.end) {
        uint8_t lk = cur.kind();
        if (lk == TK_IDENT && cur.kind(1) == TK_COLON) {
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
            if (num_labels < FC_MAX_LABELS) {
                sc->label_vla_cnt[num_labels] = num_vla_sp;
                sc->labels[num_labels++] = {lh, lo, ll, a.pos, lbl_sid};
            }
            if (!dup_lbl) a.clabel(lo, ll, lbl_sid);
            // A label may be a backward goto target: invalidate ONLY locals mutated after this label!
            invalidate_mutated_locals(cur.pos, cur.end);
            cur.pos += 2;
            continue;
        }
        if (lk == TK_CASE) {
            uint32_t case_tok = cur.pos;
            cur.pos++;
            uint32_t expr_s = cur.pos;
            uint32_t ell_pos = UINT32_MAX;
            int pd = 0, bd = 0, sd = 0, qd = 0;
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_LPAREN) pd++;
                else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                else if (tk == TK_LBRACE) bd++;
                else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                else if (tk == TK_LBRACK) sd++;
                else if (tk == TK_RBRACK) { if (sd > 0) sd--; else break; }
                else if (pd == 0 && bd == 0 && sd == 0) {
                    if (tk == TK_QUEST) qd++;
                    else if (tk == TK_COLON) {
                        if (qd > 0) qd--;
                        else break;
                    } else if (tk == TK_ELLIPSIS && qd == 0 && ell_pos == UINT32_MAX) {
                        ell_pos = cur.pos;
                    } else if (tk == TK_SEMI) break;
                }
                cur.pos++;
            }
            uint32_t expr_e = cur.pos;
            expect_tok(TK_COLON, "expected ':' after case expression");
            if (switch_depth == 0) {
                emit_err_at(case_tok, "case label not within a switch statement");
            } else {
                int64_t val = 0, val_hi = 0;
                bool ok = false;
                if (ell_pos != UINT32_MAX) {
                    ok = eval_strict_int_const_expr(expr_s, ell_pos, val) &&
                         eval_strict_int_const_expr(ell_pos + 1u, expr_e, val_hi);
                } else {
                    ok = eval_strict_int_const_expr(expr_s, expr_e, val);
                    val_hi = val;
                }
                if (!ok) {
                    emit_err_at(expr_s, "case label does not reduce to an integer constant");
                } else {
                    SwitchFrame& sw = sc->switches[switch_depth - 1];
                    if (sw.expr_tid < env->max_types && env->types[sw.expr_tid].size == 4u) {
                        if (env->types[sw.expr_tid].is_unsigned) {
                            val = (int64_t)(uint32_t)val;
                            val_hi = (int64_t)(uint32_t)val_hi;
                        } else {
                            val = (int64_t)(int32_t)val;
                            val_hi = (int64_t)(int32_t)val_hi;
                        }
                    }
                    if (val_hi - val > 256) val_hi = val + 256;
                    bool dup_case = false;
                    for (int64_t cv = val; cv <= val_hi; cv++) {
                        for (uint32_t ci = sw.case_start; ci < sw.case_start + sw.case_count; ci++) {
                            if (sc->cases[ci].val == cv) { dup_case = true; break; }
                        }
                        if (dup_case) break;
                    }
                    if (dup_case) {
                        emit_err_at(case_tok, "duplicate case value");
                    } else {
                        for (int64_t cv = val; cv <= val_hi && num_cases < FC_MAX_CASES; cv++) {
                            sc->cases[num_cases++] = {cv, a.pos, 0};
                            sw.case_count++;
                        }
                    }
                }
            }
            continue;
        }
        if (lk == TK_DEFAULT) {
            uint32_t def_tok = cur.pos;
            cur.pos++;
            expect_tok(TK_COLON, "expected ':' after 'default'");
            if (switch_depth == 0) {
                emit_err_at(def_tok, "'default' label not within a switch statement");
            } else if (sc->switches[switch_depth - 1].default_pos >= 0) {
                emit_err_at(def_tok, "multiple default labels in one switch");
            } else {
                sc->switches[switch_depth - 1].default_pos = (int32_t)a.pos;
            }
            continue;
        }
        break;
    }
    if (cur.pos < cur.end && cur.kind() == TK_RBRACE) {
        // C23 §6.8.1: label at end of compound statement (implicit null statement)
        if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
            emit_err_at(cur.pos, "label at end of compound statement is a C23 extension");
        }
        return;
    }
    if (cur.pos < cur.end && cur.kind() != TK_EOF) {
        if (is_local_or_global_type_start()) {
            if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
                emit_err_at(cur.pos, "a label can only be part of a statement and a declaration is not a statement");
            }
            gen_local_decl(depth + 1);
        } else {
            gen_stmt(depth + 1);
        }
    }
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_if(int depth) {
    if (par_desc && par_desc->mode == PAR_IFCHAIN && !par_desc->skel_ok &&
        max_frame_align <= 16u && !inline_depth && cur.pos == par_desc->seq_start_tok) {
        if (!has_any_cleanup && num_locals < FC_MAX_LOCALS && switch_depth == 0) {
            invalidate_mutated_locals(par_desc->seq_start_tok, par_desc->seq_end_tok);
            snapshot_par_state(*par_desc);
            par_desc->hole_ir_pos = a.pos;
            par_desc->sw_j_disp = UINT32_MAX;
            bool has_ol = (loop_depth > 0);
            par_desc->has_outer_loop = has_ol ? 1u : 0u;
            uint32_t d_brk = a.jmp_rel32();
            if (has_ol && num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = d_brk;
            uint32_t d_cnt = a.jmp_rel32();
            if (has_ol && num_conts < FC_MAX_CONTS) sc->cont_patches[num_conts++] = d_cnt;
            uint32_t d_ret = a.jmp_rel32();
            if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = d_ret;
            par_desc->suffix_skel_pos = a.pos;
            par_desc->skel_brk_pos = a.pos;
            par_desc->skel_ok = 1;
            cur.pos = par_desc->seq_end_tok;
            stmt_terminated = false;
            return;
        }
    }
    bool is_par_if = par_in_chunk && par_ifchain_top;
    if (is_par_if) par_ifchain_top = false;
    uint32_t jmp_base = sc->if_jmp_sp;
    int n_end_jmps = 0;
    while (cur.pos < cur.end) {
        a.set_loc(tag_cur_off(cur.tok_off()));
        cur.pos++; // consume 'if'
        if (cur.kind() == TK_LPAREN) {
            uint32_t cond_s = cur.pos + 1;
            uint32_t save_lp = cur.pos;
            uint32_t m_rp = cur.ts->d_match ? __ldg(cur.ts->d_match + save_lp) : UINT32_MAX;
            if (m_rp != UINT32_MAX && m_rp < cur.end) cur.pos = m_rp + 1u;
            else cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            uint32_t cond_e = (cur.pos > cond_s) ? (cur.pos - 1) : cond_s;
            int64_t cval = 0;
            bool cond_has_se = false;
            if (if_cond_maybe_const(cond_s, cond_e)) {
                if (has_any_const_local) {
                    bool any_c = false;
                    for (uint32_t p = cond_s; p < cond_e; p++) {
                        if (__ldg(cur.kinds + p) == TK_IDENT) {
                            uint8_t pk = (p > cond_s) ? __ldg(cur.kinds + p - 1u) : 0u;
                            uint8_t nk = (p + 1u < cond_e) ? __ldg(cur.kinds + p + 1u) : 0u;
                            if (pk == TK_AMP || pk == TK_INC || pk == TK_DEC ||
                                nk == TK_INC || nk == TK_DEC || (nk >= TK_ASSIGN && nk <= TK_OR_ASSIGN)) {
                                int32_t li = find_local(__ldg(cur.vals + p), cur.src + __ldg(cur.offs + p), __ldg(cur.lens + p));
                                if (li >= 0 && sc->locals[li].known_kind == 1 && (sc->local_flags[li] & LVF_CONSTEXPR) == 0u) {
                                    sc->locals[li].known_kind = 0;
                                    any_c = true;
                                }
                            }
                        }
                    }
                    if (any_c) const_memo_epoch++;
                }
            }
            if (if_cond_maybe_const(cond_s, cond_e) && is_range_const_bool(cond_s, cond_e, cval, 0, &cond_has_se)) {
                // Do NOT dead-branch-skip if the skipped branch contains a C label (`goto _label;` in Linux `scoped_guard`)!
                bool dead_has_label = false;
                {
                    uint32_t save_after = cur.pos;
                    if (cval == 0) {
                        uint32_t ds = cur.pos;
                        skip_dead_stmt(0);
                        dead_has_label = range_has_label(ds, cur.pos);
                    } else {
                        skip_dead_stmt(0);
                        if (cur.match(TK_ELSE)) {
                            uint32_t ds = cur.pos;
                            skip_dead_stmt(0);
                            dead_has_label = range_has_label(ds, cur.pos);
                        }
                    }
                    cur.pos = save_after;
                }
                if (!dead_has_label) {
                    if (cond_has_se) {
                        uint32_t after_cond = cur.pos;
                        cur.pos = save_lp;
                        cur.match(TK_LPAREN);
                        gen_expr(depth + 1);
                        cur.match(TK_RPAREN);
                        cur.pos = after_cond;
                    }
                    if (cval != 0) {
                        gen_stmt(depth + 1);
                        if (cur.match(TK_ELSE)) skip_dead_stmt(0);
                        if (is_par_if && par_ifchain_has_more) {
                            uint32_t j_end = a.jmp_rel32();
                            if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                            else par_chunk_abort = true;
                        }
                    } else {
                        skip_dead_stmt(0);
                        if (cur.match(TK_ELSE)) {
                            if (cur.kind() == TK_IF) continue;
                            gen_stmt(depth + 1);
                        } else {
                            stmt_terminated = false;
                        }
                    }
                    break;
                }
            }
            cur.pos = save_lp;
        }
        expect_tok(TK_LPAREN, "expected '(' after 'if'");
        uint32_t j_else = 0u;
        bool fast_if = false;
        {
            uint8_t ik0 = cur.kind();
            // Fast-path: `if (local)` / `if (!local)` / `if (local == 0)` / `if (local != 0)` for scalar int/ptr stack locals!
            uint32_t loc_p = UINT32_MAX, end_p = UINT32_MAX;
            bool neg_cond = false;
            if (ik0 == TK_IDENT) {
                uint8_t ik1 = cur.kind(1);
                if (ik1 == TK_RPAREN) {
                    loc_p = cur.pos; end_p = cur.pos + 2u; neg_cond = false;
                } else if ((ik1 == TK_EQ || ik1 == TK_NE) && cur.kind(2) == TK_INT &&
                           cur.tok_val(2) == 0ULL && cur.kind(3) == TK_RPAREN) {
                    loc_p = cur.pos; end_p = cur.pos + 4u; neg_cond = (ik1 == TK_EQ);
                }
            } else if (ik0 == TK_BANG && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                loc_p = cur.pos + 1u; end_p = cur.pos + 3u; neg_cond = true;
            }
            if (loc_p != UINT32_MAX) {
                int32_t li = find_local(__ldg(cur.vals + loc_p), nullptr, __ldg(cur.lens + loc_p));
                if (li >= 0 && sc->locals[li].kind == 0 && sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
                    uint32_t ltid = sc->locals[li].type_id;
                    uint8_t ltk = env->types[ltid].kind;
                    if ((ltk >= TY_BOOL && ltk <= TY_U64) || ltk == TY_PTR || ltk == TY_ENUM) {
                        emit_load(ltid, RBP, sc->locals[li].rbp_off);
                        a.test_rr64(RAX, RAX);
                        j_else = a.jcc_rel32(neg_cond ? CC_NE : CC_E);
                        cur.pos = end_p;
                        fast_if = true;
                    }
                }
            }
        }
        if (!fast_if) {
            uint32_t cond_tok = cur.pos;
            ExprVal cv = gen_expr(depth + 1);
            expect_tok(TK_RPAREN, "expected ')' before token");
            uint32_t cdt = ty_decay(*env, cv.type_id);
            check_scalar_cond(cdt, cond_tok);
            j_else = emit_branch_cond(cdt, true);
        }
        branch_depth++;
        gen_stmt(depth + 1);
        if (cur.match(TK_ELSE)) {
            uint32_t j_end = a.jmp_rel32();
            if (is_par_if && par_ifchain_has_more) {
                if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                else par_chunk_abort = true;
            } else
            if (sc->if_jmp_sp < 512) {
                sc->if_end_jmps[sc->if_jmp_sp++] = j_end;
                n_end_jmps++;
            }
            a.patch_branch(j_else, a.pos);
            if (cur.kind() == TK_IF && (sc->if_jmp_sp < 511
                || (is_par_if && par_ifchain_has_more)
            )) {
                branch_depth--;
                continue; // iterate instead of recursing!
            }
            gen_stmt(depth + 1);
            branch_depth--;
            stmt_terminated = false;
            break;
        } else {
            if (is_par_if && par_ifchain_has_more) {
                uint32_t j_end = a.jmp_rel32();
                if (par_chunk_res->num_exits < 128u) par_chunk_res->exit_patches[par_chunk_res->num_exits++] = j_end;
                else par_chunk_abort = true;
            }
            branch_depth--;
            a.patch_branch(j_else, a.pos);
            stmt_terminated = false;
            break;
        }
    }
    for (int i = 0; i < n_end_jmps; i++) a.patch_branch(sc->if_end_jmps[jmp_base + (uint32_t)i], a.pos);
    sc->if_jmp_sp = jmp_base;
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_while(int depth) {
    if (cur.pos < cur.end) a.set_loc(tag_cur_off(cur.tok_off()));
    invalidate_mutated_locals(cur.pos, cur.end);
    cur.pos++; expect_tok(TK_LPAREN, "expected '(' after 'while'");
    uint32_t loop_top = a.pos;
    uint32_t cond_tok = cur.pos;
    ExprVal cv = gen_expr(depth + 1);
    expect_tok(TK_RPAREN, "expected ')' before token");
    uint32_t cdt = ty_decay(*env, cv.type_id);
    check_scalar_cond(cdt, cond_tok);
    uint32_t j_exit = emit_branch_cond(cdt, true);

    uint32_t b_start = num_breaks, c_start = num_conts;
    if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, scope_depth};
    branch_depth++;
    gen_stmt(depth + 1);
    branch_depth--;
    if (loop_depth > 0) loop_depth--;

    uint32_t j_back = a.jmp_rel32();
    a.patch_branch(j_back, loop_top);
    uint32_t exit_pos = a.pos;
    a.patch_branch(j_exit, exit_pos);
    for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], loop_top);
    for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
    num_conts = c_start; num_breaks = b_start;
    stmt_terminated = false;
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_do(int depth) {
    invalidate_mutated_locals(cur.pos, cur.end);
    cur.pos++;
    uint32_t loop_top = a.pos;
    uint32_t b_start = num_breaks, c_start = num_conts;
    if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, scope_depth};
    branch_depth++;
    gen_stmt(depth + 1);
    branch_depth--;
    if (loop_depth > 0) loop_depth--;

    uint32_t cont_pos = a.pos;
    for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
    num_conts = c_start;

    if (!expect_tok(TK_WHILE, "expected 'while' in do/while statement")) {
        cur.match(TK_SEMI);
        uint32_t exit_pos = a.pos;
        for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
        num_breaks = b_start;
        stmt_terminated = false;
        return;
    }
    if (cur.pos < cur.end) a.set_loc(tag_cur_off(cur.tok_off()));
    expect_tok(TK_LPAREN, "expected '(' after 'while'");
    uint32_t cond_tok = cur.pos;
    ExprVal cv = gen_expr(depth + 1);
    expect_tok(TK_RPAREN, "expected ')' before token");
    expect_tok(TK_SEMI, "expected ';' before token");
    uint32_t cdt = ty_decay(*env, cv.type_id);
    check_scalar_cond(cdt, cond_tok);
    uint32_t j_back = emit_branch_cond(cdt, false);
    a.patch_branch(j_back, loop_top);

    uint32_t exit_pos = a.pos;
    for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
    num_breaks = b_start;
    stmt_terminated = false;
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_for(int depth) {
    invalidate_mutated_locals(cur.pos, cur.end);
    cur.pos++; expect_tok(TK_LPAREN, "expected '(' after 'for'");
    push_scope();
    if (cur.kind() != TK_SEMI) {
        a.set_loc(tag_cur_off(cur.tok_off()));
        if (is_local_or_global_type_start()) gen_local_decl(depth + 1);
        else { gen_expr(depth + 1); expect_tok(TK_SEMI, "expected ';' in 'for' statement"); }
    } else cur.pos++;
    invalidate_mutated_locals(cur.pos, cur.end);

    uint32_t cond_pos = a.pos;
    uint32_t j_exit = UINT32_MAX;
    if (cur.kind() != TK_SEMI) {
        a.set_loc(tag_cur_off(cur.tok_off()));
        uint32_t cond_tok = cur.pos;
        ExprVal cv = gen_expr(depth + 1);
        uint32_t cdt = ty_decay(*env, cv.type_id);
        check_scalar_cond(cdt, cond_tok);
        j_exit = emit_branch_cond(cdt, true);
    }
    expect_tok(TK_SEMI, "expected ';' in 'for' statement");

    // Jump over inc to body, emit inc after body!
    uint32_t inc_tok_start = cur.pos;
    // Skip inc tokens cleanly until matching ')'
    int pd = 0;
    while (cur.pos < cur.end) {
        uint8_t tk = cur.kind();
        if (tk == TK_LPAREN) pd++;
        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
        cur.pos++;
    }
    uint32_t inc_tok_end = cur.pos;
    expect_tok(TK_RPAREN, "expected ')' before token");

    uint32_t b_start = num_breaks, c_start = num_conts;
    if (loop_depth < FC_MAX_LOOPS) sc->loops[loop_depth++] = {b_start, c_start, false, num_locals, scope_depth};
    branch_depth++;
    gen_stmt(depth + 1);
    if (loop_depth > 0) loop_depth--;

    uint32_t cont_pos = a.pos;
    for (uint32_t i = c_start; i < num_conts; i++) a.patch_branch(sc->cont_patches[i], cont_pos);
    num_conts = c_start;

    if (inc_tok_start < inc_tok_end) {
        TokCursor saved = cur;
        cur.pos = inc_tok_start;
        cur.end = inc_tok_end;
        a.set_loc(tag_cur_off(cur.tok_off()));
        gen_expr(depth + 1);
        cur = saved;
    }
    branch_depth--;
    uint32_t j_back = a.jmp_rel32();
    a.patch_branch(j_back, cond_pos);

    uint32_t exit_pos = a.pos;
    if (j_exit != UINT32_MAX) a.patch_branch(j_exit, exit_pos);
    for (uint32_t i = b_start; i < num_breaks; i++) a.patch_branch(sc->break_patches[i], exit_pos);
    num_breaks = b_start;
    stmt_terminated = false;
    pop_scope(true);
    return;
}

template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __forceinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt_return(int depth) {
    uint32_t ret_tok = cur.pos;
    if (cur.pos < cur.end) a.set_loc(tag_cur_off(cur.tok_off()));
    cur.pos++;
    bool has_rv = (cur.kind() != TK_SEMI && cur.kind() != TK_RBRACE && cur.kind() != TK_EOF);
    bool ret_is_void = (ret_tid < env->max_types && env->types[ret_tid].kind == TY_VOID);
    if (has_rv) {
        uint32_t expr_tok = cur.pos;
        bool fast_ret = false;
        if (!ret_is_void && !ty_is_agg(env->types[ret_tid])) {
            uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0, r_li = -1;
            if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                ExprVal iev{r_tid, false, 0, 0, 0, 0, 0, (r_iv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                check_assign_compat(ret_tid, 0u, iev, expr_tok, true);
                a.mov_ri64(RAX, (uint64_t)r_iv);
                emit_cast(r_tid, ret_tid);
                cur.pos = r_next;
                fast_ret = true;
            } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid, &r_li) &&
                       r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                uint8_t rcm = (r_li >= 0) ? (sc->local_const_mask[r_li] & 0x3Fu) : 0u;
                ExprVal lev{r_tid, true, 0, 0, 0, 0, rcm, 0, expr_tok};
                check_assign_compat(ret_tid, 0u, lev, expr_tok, true);
                emit_load(r_tid, RBP, r_slot);
                emit_cast(r_tid, ret_tid);
                cur.pos = r_next;
                fast_ret = true;
            }
        }
        if (!fast_ret) {
            ExprVal rv = gen_expr(depth + 1);
            uint32_t rvt = ty_decay(*env, rv.type_id);
            if (ret_is_void) {
                if ((rvt < env->max_types && env->types[rvt].kind != TY_VOID) || tu_is_pedantic_err(*env)) {
                    emit_err_at(ret_tok, "'return' with a value, in function returning void");
                }
            } else {
                check_assign_compat(ret_tid, 0u, rv, expr_tok, true);
                if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0) {
                    if (!ty_is_agg(env->types[rvt])) {
                        // Already scalar value in RAX (e.g. cast/bit-pattern return of <=8B struct) — do NOT deref!
                    } else if (sret_rbp_off != 0) {
                        // Copy struct at [RAX] to hidden sret ptr at [rbp + sret_rbp_off] and return sret ptr in RAX!
                        uint32_t ssz = env->types[ret_tid].size;
                        if constexpr (!KERNEL_MODEL) {
                            uint32_t opt_lv = cf_opt_level(env->compile_flags);
                            uint32_t max_direct = (opt_lv >= 1u) ? (cf_is_opt_size(env->compile_flags) ? 16u : 64u) : 0u;
                            if (ssz <= max_direct) {
                                a.mov_rm64(R10, RBP, sret_rbp_off);
                                uint32_t off = 0u;
                                while (off + 8u <= ssz) { a.mov_rm64(RDX, RAX, (int32_t)off); a.mov_mr64(R10, (int32_t)off, RDX); off += 8u; }
                                if (off + 4u <= ssz) { a.mov_rm32(RDX, RAX, (int32_t)off); a.mov_mr32(R10, (int32_t)off, RDX); off += 4u; }
                                if (off + 2u <= ssz) { a.movzx_rm16(RDX, RAX, (int32_t)off); a.mov_mr16(R10, (int32_t)off, RDX); off += 2u; }
                                if (off + 1u <= ssz) { a.movzx_rm8(RDX, RAX, (int32_t)off); a.mov_mr8(R10, (int32_t)off, RDX); }
                                a.mov_rr64(RAX, R10);
                            } else {
                                a.mov_rm64(RDI, RBP, sret_rbp_off);
                                a.mov_rr64(RSI, RAX);
                                a.mov_ri64(RCX, ssz);
                                a.rep_movsb();
                                a.mov_rm64(RAX, RBP, sret_rbp_off);
                            }
                        } else {
                            a.mov_rm64(RDI, RBP, sret_rbp_off);
                            a.mov_rr64(RSI, RAX);
                            a.mov_ri64(RCX, ssz);
                            a.rep_movsb();
                            a.mov_rm64(RAX, RBP, sret_rbp_off);
                        }
                    } else {
                        SysvClass rc = classify_sysv_agg(*env, ret_tid);
                        a.mov_rr64(R10, RAX);
                        int gp_r = 0, fp_r = 0;
                        if (rc.lo == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 0); gp_r++; }
                        else if (rc.lo == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 0); }
                        if (rc.n_eightbytes == 2) {
                            if (rc.hi == SYSV_INT) { a.mov_rm64(gp_r == 0 ? RAX : RDX, R10, 8); gp_r++; }
                            else if (rc.hi == SYSV_SSE) { a.movsd_xm((uint8_t)fp_r++, R10, 8); }
                        }
                    }
                } else {
                    emit_cast(rvt, ret_tid);
                }
            }
        }
    } else if (!ret_is_void) {
        emit_err_at(ret_tok, "'return' with no value, in function returning non-void");
    }
    expect_tok(TK_SEMI, "expected ';' before token");
    if (has_cleanup_in(fn_local_base)) {
        if (has_rv && env->types[ret_tid].kind != TY_VOID) {
            bool rf = ty_is_float(env->types[ret_tid]);
            int32_t s1 = alloc_stack(8, 8);
            int32_t s2 = alloc_stack(8, 8);
            if (rf) { a.movsd_mx(RBP, s1, XMM0); a.movsd_mx(RBP, s2, XMM1); }
            else { a.mov_mr64(RBP, s1, RAX); a.mov_mr64(RBP, s2, RDX); }
            emit_cleanups_down_to(fn_local_base);
            if (rf) { a.movsd_xm(XMM0, RBP, s1); a.movsd_xm(XMM1, RBP, s2); }
            else { a.mov_rm64(RAX, RBP, s1); a.mov_rm64(RDX, RBP, s2); }
        } else {
            emit_cleanups_down_to(fn_local_base);
        }
    }
    if (num_rets < FC_MAX_RETS) sc->ret_patches[num_rets++] = a.jmp_rel32();
    stmt_terminated = true;
    return;
}

// Block-scope C11/C23 `_Static_assert` / `static_assert` (2-arg & C23 1-arg forms)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_static_assert() {
    uint32_t sa_tok = cur.pos;
    cur.pos++; // consume _Static_assert
    if (!expect_tok(TK_LPAREN, "expected '(' after '_Static_assert'")) {
        cur.match(TK_SEMI);
        return;
    }
    uint32_t expr_s = cur.pos;
    const uint32_t* dm_sa = cur.ts->d_match;
    int pd = 0, bd = 0, sd = 0;
    while (cur.pos < cur.end) {
        uint8_t tk = cur.kind();
        if (tk == TK_LPAREN || tk == TK_LBRACE || tk == TK_LBRACK) {
            if (dm_sa) { uint32_t m = __ldg(dm_sa + cur.pos); if (m != UINT32_MAX && m < cur.end) { cur.pos = m + 1u; continue; } }
            if (tk == TK_LPAREN) pd++; else if (tk == TK_LBRACE) bd++; else sd++;
        }
        else if (tk == TK_RPAREN) { if (pd == 0) break; pd--; }
        else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
        else if (tk == TK_RBRACK) { if (sd > 0) sd--; else break; }
        else if (tk == TK_COMMA && pd == 0 && bd == 0 && sd == 0) break;
        cur.pos++;
    }
    uint32_t expr_e = cur.pos;
    bool has_msg = cur.match(TK_COMMA);
    uint32_t msg_tok = UINT32_MAX;
    if (has_msg) {
        if (cur.kind() == TK_STR) msg_tok = cur.pos;
        int mpd = 0;
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_LPAREN) mpd++;
            else if (tk == TK_RPAREN) { if (mpd == 0) break; mpd--; }
            cur.pos++;
        }
    } else if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
        emit_err_at(sa_tok, "'_Static_assert' with no message is a C23 extension");
    }
    expect_tok(TK_RPAREN, "expected ')' after '_Static_assert'");
    expect_tok(TK_SEMI, "expected ';' after '_Static_assert'");

    int64_t val = 0;
    if (!eval_strict_int_const_expr(expr_s, expr_e, val)) {
        emit_err_at(expr_s, "expression in static assertion is not constant");
    } else if (val == 0) {
        if (msg_tok != UINT32_MAX) {
            emit_err_slice_at(sa_tok, "static assertion failed: ",
                              cur.src + __ldg(cur.offs + msg_tok),
                              __ldg(cur.lens + msg_tok), "");
        } else {
            emit_err_at(sa_tok, "static assertion failed");
        }
    }
}

// ---- Statement Codegen Dispatcher ----
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_stmt(int depth) {
    stmt_terminated = false;
    if (depth > 128 || cur.pos >= cur.end) return;
    uint8_t k = cur.kind();

    while (k == TK_LBRACK && cur.kind(1) == TK_LBRACK) {
        cur.skip_balanced(TK_LBRACK, TK_RBRACK);
        if (cur.pos >= cur.end) return;
        k = cur.kind();
    }
    if (k == TK_SEMI) { cur.pos++; return; }
    if (k != TK_LBRACE) a.set_loc(tag_cur_off(cur.tok_off()));
    if (k == TK_STATIC_ASSERT) {
        uint64_t pt0 = prof ? clock64() : 0ULL;
        gen_static_assert();
        if (prof) { prof->clk_sassert += (clock64() - pt0); prof->cnt_sassert++; }
        return;
    }
    if (k == TK_IDENT && cur.tok_len() == 9u && dev_streq_cstr(cur.tok_str(), 9u, "__label__")) {
        cur.pos++;
        while (cur.pos < cur.end && cur.kind() == TK_IDENT) {
            declare_local_label(cur.tok_val(), cur.tok_off(), cur.tok_len());
            cur.pos++;
            if (!cur.match(TK_COMMA)) break;
        }
        expect_tok(TK_SEMI, "expected ';' after __label__ declaration");
        return;
    }
    if (k == TK_ASM) {
        if constexpr (ENABLE_INLINE_ASM) {
            uint64_t pt_asm0 = prof ? clock64() : 0ULL;
            gen_inline_asm(depth + 1);
            if (prof) { prof->clk_asm += (clock64() - pt_asm0); prof->cnt_asm++; }
        } else {
            cur.pos++;
            while (cur.pos < cur.end && (cur.kind() == TK_VOLATILE || cur.kind() == TK_INLINE || cur.kind() == TK_GOTO)) cur.pos++;
            if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
            cur.match(TK_SEMI);
        }
        return;
    }
    if (k == TK_LBRACE) { gen_stmt_compound(depth); return; }
    if ((k == TK_IDENT && cur.kind(1) == TK_COLON) || k == TK_CASE || k == TK_DEFAULT) { gen_stmt_labels(depth); return; }
    if (k == TK_IF)     { gen_stmt_if(depth);     return; }
    if (k == TK_WHILE)  { gen_stmt_while(depth);  return; }
    if (k == TK_DO)     { gen_stmt_do(depth);     return; }
    if (k == TK_FOR)    { gen_stmt_for(depth);    return; }
    if (k == TK_RETURN) { gen_stmt_return(depth); return; }
    // `switch (expr) stmt` (outlined!)
    if (k == TK_SWITCH) {
        gen_stmt_switch(depth);
        return;
    }

    if (k == TK_ELSE) {
        emit_err_at(cur.pos, "'else' without a previous 'if'");
        cur.pos++;
        if (cur.pos < cur.end && cur.kind() != TK_RBRACE) gen_stmt(depth + 1);
        return;
    }

    if (k == TK_BREAK) {
        uint32_t brk_tok = cur.pos;
        cur.pos++;
        expect_tok(TK_SEMI, "expected ';' before token");
        if (loop_depth == 0) {
            emit_err_at(brk_tok, "break statement not within loop or switch");
        } else {
            if (has_cleanup_in(sc->loops[loop_depth - 1].local_base)) emit_cleanups_down_to(sc->loops[loop_depth - 1].local_base);
            emit_vla_restore_down_to_scope(sc->loops[loop_depth - 1].scope_depth);
            if (num_breaks < FC_MAX_BREAKS) sc->break_patches[num_breaks++] = a.jmp_rel32();
        }
        stmt_terminated = true;
        return;
    }
    if (k == TK_CONTINUE) {
        uint32_t cnt_tok = cur.pos;
        cur.pos++;
        expect_tok(TK_SEMI, "expected ';' before token");
        bool found_loop = false;
        for (int32_t li = (int32_t)loop_depth - 1; li >= 0; li--) {
            if (!sc->loops[li].is_switch) {
                found_loop = true;
                if (has_cleanup_in(sc->loops[li].local_base)) emit_cleanups_down_to(sc->loops[li].local_base);
                emit_vla_restore_down_to_scope(sc->loops[li].scope_depth);
                break;
            }
        }
        if (!found_loop) {
            emit_err_at(cnt_tok, "continue statement not within a loop");
        } else if (num_conts < FC_MAX_CONTS) {
            sc->cont_patches[num_conts++] = a.jmp_rel32();
        }
        stmt_terminated = true;
        return;
    }
    if (k == TK_GOTO) {
        cur.pos++;
        if (cur.kind() == TK_STAR) {
            // GNU C computed goto: `goto *expr;`
            cur.pos++;
            gen_expr(depth + 1);
            a.emit_ir(IR_CALL_R64, RAX, 1); // r2 == 1 sentinel -> `jmp *%rax`
        } else if (cur.kind() == TK_IDENT) {
            uint64_t gh = cur.tok_val();
            uint32_t go_raw = cur.tok_off(), gl = cur.tok_len();
            uint32_t lbl_sid = resolve_label_scope_id(gh, cur.src + go_raw, gl);
            // If jumping backward to an already-seen label that precedes active VLAs, restore RSP!
            if (num_vla_sp > 0) {
                for (uint32_t li = 0; li < num_labels; li++) {
                    const LabelRec& lr = sc->labels[li];
                    if (lr.inline_id == lbl_sid && lr.hash == gh && lr.len == gl &&
                        dev_streq(tu_str_ptr(*env, cur.src, lr.off), lr.len, cur.src + go_raw, gl)) {
                        uint32_t tv = sc->label_vla_cnt[li];
                        if (num_vla_sp > tv) a.mov_rm64(RSP, RBP, sc->vla_sp_slots[tv]);
                        break;
                    }
                }
            }
            uint32_t jp = a.jmp_rel32();
            if (num_gotos < FC_MAX_GOTOS) sc->gotos[num_gotos++] = {gh, tag_cur_off(go_raw), gl, jp, lbl_sid};
            cur.pos++;
        } else {
            emit_err_at(cur.pos, "expected label identifier after 'goto'");
        }
        expect_tok(TK_SEMI, "expected ';' before token");
        stmt_terminated = true;
        return;
    }
    // Fast-path: `local++;` / `local--;` / `++local;` / `--local;` for 32/64-bit integer stack locals!
    if ((k == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC) && cur.kind(2) == TK_SEMI) ||
        ((k == TK_INC || k == TK_DEC) && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_SEMI)) {
        uint32_t idp = (k == TK_IDENT) ? cur.pos : (cur.pos + 1u);
        uint8_t  opk = (k == TK_IDENT) ? cur.kind(1) : k;
        int32_t li = find_local(__ldg(cur.vals + idp), nullptr, __ldg(cur.lens + idp));
        if (li >= 0 && sc->locals[li].kind == 0 && (sc->local_const_mask[li] & 1u) == 0u &&
            sc->locals[li].known_kind != 3 && sc->locals[li].known_kind != 4) {
            uint32_t ltid = sc->locals[li].type_id;
            const TypeRec& lt_s = env->types[ltid];
            uint8_t ltk = lt_s.kind;
            if (!lt_s.is_atomic && (ltk == TY_I32 || ltk == TY_U32 || ltk == TY_I64 || ltk == TY_U64)) {
                if (sc->locals[li].known_kind == 1) const_memo_epoch++;
                sc->locals[li].known_kind = 0;
                int32_t slot = sc->locals[li].rbp_off;
                emit_load(ltid, RBP, slot);
                if (opk == TK_INC) a.add_ri64(RAX, 1); else a.sub_ri64(RAX, 1);
                emit_store(ltid, RBP, slot);
                cur.pos += 3u;
                stmt_terminated = false;
                return;
            }
        }
    }

    // Expression statement (mark standalone `fn(...);` return value as discarded for zero-LEA memcpy(&local, ...))
    uint32_t prev_disc = discard_call_tok;
    if ((k == TK_IDENT || k == TK_BUILTIN_MEMCPY || k == TK_BUILTIN_MEMSET) &&
        cur.kind(1) == TK_LPAREN && cur.ts->d_match) {
        uint32_t mrp = __ldg(cur.ts->d_match + cur.pos + 1u);
        if (mrp != UINT32_MAX && mrp + 1u < cur.end && __ldg(cur.kinds + mrp + 1u) == TK_SEMI) {
            discard_call_tok = cur.pos;
        }
    }
    gen_expr(depth + 1);
    discard_call_tok = prev_disc;
    expect_tok(TK_SEMI, "expected ';' before token");
    stmt_terminated = false;
}


// ---- Top-Level Function Compilation Entry ----
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::compile_function() {
    const TypeRec& ft = env->types[func_type_id];
    ret_tid = ft.base;
    frame_used = 0;
    max_frame_used = 0;
    escaped_frame_hwm = 0;
    max_frame_align = 16u;
    num_locals = num_ltypedefs = num_ltags = scope_depth = num_breaks = num_conts = num_cases = 0;
    sc->bin_sp = 0;
    sc->call_arg_sp = 0;
    switch_depth = loop_depth = num_labels = num_gotos = num_rets = num_vla_sp = num_local_labels = next_local_lbl_id = 0;
    sret_rbp_off = rsa_rbp_off = 0;
    va_gp_start = va_fp_start = 0;
    va_overflow_off = 16;
    static_seq = 0;
    asm_seq = 0;
    inline_depth = 0;
    inline_seq = 0;
    cur_inline_id = 0;
    fn_local_base = 0;
    branch_depth = 0;
    has_any_const_local = false;
    has_any_cleanup = false;
    num_const_locals = 0;
    const_local_bloom = 0ULL;
    const_local_gen = 1;
    last_inval_gen = 0;
    last_inval_end = 0;
    err_code = 0;
    diag_suppress = 0;
    last_member_tok = UINT32_MAX;
    discard_call_tok = UINT32_MAX;
    lv_addr_slots[0] = lv_addr_slots[1] = lv_addr_slots[2] = lv_addr_slots[3] = 0;
    lv_addr_depth = 0;
    func_has_volatile = false;
    sc->num_dbg_vars = 0u;
    dbg_decl_loc = (cur.pos < cur.end) ? tag_cur_off(cur.tok_off()) : 0u;
    a.set_loc(dbg_decl_loc);
    if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
    if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
    if (!tag_cache_ptr)   { tag_cache_ptr = sc->tag_cache; tag_cache_mask = 15u; }
    if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
    // Epoch-based O(1) cache invalidation (eliminates 640 strided global stores = 10.7KB per function!)
    const_memo_epoch = ++sc->memo_epoch;
    if (const_memo_epoch == 0u) {
        for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
        const_memo_epoch = sc->memo_epoch = 1u;
    }
    if (cache_epoch == 0u) {
        cache_epoch = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            for (uint32_t c = 0; c <= tag_cache_mask; c++) tag_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
    }

    // Prologue: push rbp; mov rbp, rsp; sub rsp, <imm32 patched at end>
    a.push(RBP);
    a.mov_rr64(RBP, RSP);
    a.rex(true, 0, 0, RSP); a.emit8(0x81); a.modrm(3, 5, RSP); // sub rsp, imm32
    uint32_t frame_imm_at = a.pos;
    a.emit32(0);

    // Save Register Save Area (176 bytes + 8-byte original caller RBP at +176) for variadic functions
    bool has_stack_params = false;
    if (ft.is_variadic) {
        has_stack_params = true;
        rsa_rbp_off = alloc_stack(192, 16);
        a.mov_mr64(RBP, rsa_rbp_off + 0,  RDI);
        a.mov_mr64(RBP, rsa_rbp_off + 8,  RSI);
        a.mov_mr64(RBP, rsa_rbp_off + 16, RDX);
        a.mov_mr64(RBP, rsa_rbp_off + 24, RCX);
        a.mov_mr64(RBP, rsa_rbp_off + 32, R8);
        a.mov_mr64(RBP, rsa_rbp_off + 40, R9);
        a.mov_mr64(RBP, rsa_rbp_off + 176, R11);
        if (!(env->compile_flags & CF_NO_SSE)) {
            for (int x = 0; x < 8; x++) a.movsd_mx(RBP, rsa_rbp_off + 48 + x * 16, (uint8_t)x);
        }
    }

    static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
    int gp_idx = 0, fp_idx = 0;
    int32_t caller_stk_off = 16; // first stack arg is at [old_rbp + 16] (R11 holds old_rbp when stack args exist!)

    // Hidden sret pointer in RDI if returning >16B struct
    if (ty_is_agg(env->types[ret_tid]) && env->types[ret_tid].size > 0 &&
        classify_sysv_agg(*env, ret_tid).n_eightbytes == 0) {
        sret_rbp_off = alloc_stack(8, 8);
        a.mov_mr64(RBP, sret_rbp_off, GP_REGS[gp_idx++]);
    }

    // Bind named function parameters to local stack slots!
    for (uint32_t i = 0; i < ft.members_count; i++) {
        const FuncParamRec& pr = env->params[ft.members_start + i];
        const TypeRec& pt = env->types[pr.type_id];
        uint32_t alloc_sz = pt.size ? (ty_is_agg(pt) ? ((pt.size + 7u) & ~7u) : pt.size) : 8u;
        int32_t slot = alloc_stack(alloc_sz, pt.align ? pt.align : 8);

        if (ty_is_agg(pt)) {
            SysvClass pc = classify_sysv_agg(*env, pr.type_id);
            int need_gp = (pc.lo == SYSV_INT ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_INT ? 1 : 0);
            int need_fp = (pc.lo == SYSV_SSE ? 1 : 0) + (pc.n_eightbytes == 2 && pc.hi == SYSV_SSE ? 1 : 0);
            if (pc.n_eightbytes > 0 && gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                if (pc.lo == SYSV_INT) a.mov_mr64(RBP, slot, GP_REGS[gp_idx++]);
                else if (pc.lo == SYSV_SSE) a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
                if (pc.n_eightbytes == 2) {
                    if (pc.hi == SYSV_INT) a.mov_mr64(RBP, slot + 8, GP_REGS[gp_idx++]);
                    else if (pc.hi == SYSV_SSE) a.movsd_mx(RBP, slot + 8, (uint8_t)fp_idx++);
                }
            } else {
                has_stack_params = true;
                if (pt.align >= 16) {
                    int32_t pal = (int32_t)(pt.align > 64 ? 64 : pt.align);
                    caller_stk_off = 16 + (((caller_stk_off - 16) + pal - 1) & ~(pal - 1));
                }
                int nq = (int)((pt.size + 7) / 8);
                if (nq <= 8) {
                    for (int q = 0; q < nq; q++) {
                        a.mov_rm64(R10, R11, caller_stk_off + q * 8);
                        a.mov_mr64(RBP, slot + q * 8, R10);
                    }
                } else {
                    a.push(RDI); a.push(RSI); a.push(RCX);
                    a.lea(RSI, R11, caller_stk_off);
                    a.lea(RDI, RBP, slot, pt.size);
                    a.mov_ri64(RCX, pt.size);
                    a.rep_movsb();
                    a.pop(RCX); a.pop(RSI); a.pop(RDI);
                }
                caller_stk_off += nq * 8;
            }
        } else if (ty_is_float(pt)) {
            if (pt.kind == TY_F80) {
                has_stack_params = true;
                caller_stk_off = 16 + (((caller_stk_off - 16) + 15) & ~15);
                a.mov_rm64(R10, R11, caller_stk_off);
                a.mov_mr64(RBP, slot, R10);
                caller_stk_off += 16;
            } else if (fp_idx < 8) {
                if (pt.kind == TY_F32) a.movss_mx(RBP, slot, (uint8_t)fp_idx++);
                else a.movsd_mx(RBP, slot, (uint8_t)fp_idx++);
            } else {
                has_stack_params = true;
                a.mov_rm64(R10, R11, caller_stk_off);
                a.mov_mr64(RBP, slot, R10);
                caller_stk_off += 8;
            }
        } else {
            uint32_t psz = pt.size ? pt.size : 8u;
            if (gp_idx < 6) {
                uint8_t gr = GP_REGS[gp_idx++];
                if (psz == 1u) a.mov_mr8(RBP, slot, gr);
                else if (psz == 2u) a.mov_mr16(RBP, slot, gr);
                else if (psz == 4u) a.mov_mr32(RBP, slot, gr);
                else a.mov_mr64(RBP, slot, gr);
            } else {
                has_stack_params = true;
                a.mov_rm64(R10, R11, caller_stk_off);
                if (psz == 1u) a.mov_mr8(RBP, slot, R10);
                else if (psz == 2u) a.mov_mr16(RBP, slot, R10);
                else if (psz == 4u) a.mov_mr32(RBP, slot, R10);
                else a.mov_mr64(RBP, slot, R10);
                caller_stk_off += 8;
            }
        }

        if (pr.name_len > 0) {
            uint32_t prev_dv = sc->num_dbg_vars;
            add_local(pr.name_hash, pr.name_off, pr.name_len, pr.type_id, slot, 0);
            if (num_locals > 0) {
                sc->local_const_mask[num_locals - 1] = pr.const_mask & 0x3Fu;
                sc->local_flags[num_locals - 1]      = LVF_PARAM;
            }
            if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv) {
                sc->dbg_vars[sc->num_dbg_vars - 1u].kind        = (uint8_t)DBG_VAR_PARAM;
                sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask  = pr.const_mask & 0x3Fu;
                sc->dbg_vars[sc->num_dbg_vars - 1u].scope_depth = 1u;
            }
        }
    }

    va_gp_start = (uint32_t)(gp_idx * 8);
    va_fp_start = (uint32_t)(48 + fp_idx * 16);
    va_overflow_off = caller_stk_off;

    // Scan parameter list tokens before `{` for:
    //  1) fallback const/register qualifier propagation (when pr.const_mask == 0), and
    //  2) C99 §6.7.5.3 VLA parameter array bound side effects (`int a[i++]`)!
    if (ft.members_count > 0 && cur.pos > 2u && __ldg(cur.kinds + cur.pos - 1u) == TK_RPAREN) {
        uint32_t rp = cur.pos - 1u;
        uint32_t lp = rp;
        int pd = 1;
        uint32_t scan_lim = (rp > 512u) ? (rp - 512u) : 0u;
        while (lp > scan_lim && pd > 0) {
            lp--;
            uint8_t pk = __ldg(cur.kinds + lp);
            if (pk == TK_RPAREN) pd++;
            else if (pk == TK_LPAREN) pd--;
        }
        if (pd == 0 && lp < rp) {
            bool has_brack_se = false;
            bool has_param_qual = false;
            int bd = 0;
            for (uint32_t q = lp + 1u; q < rp; q++) {
                uint8_t qk = __ldg(cur.kinds + q);
                if (qk == TK_CONST || qk == TK_REGISTER) has_param_qual = true;
                if (qk == TK_LBRACK) bd++;
                else if (qk == TK_RBRACK && bd > 0) bd--;
                else if (bd > 0 && (qk == TK_INC || qk == TK_DEC || (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                                    (qk == TK_IDENT && q + 1u < rp && __ldg(cur.kinds + q + 1u) == TK_LPAREN))) {
                    has_brack_se = true;
                }
            }
            if (has_param_qual) {
                uint32_t ps = lp + 1u;
                uint32_t pi = 0u;
                int sub_pd = 0, sub_bd = 0;
                for (uint32_t q = lp + 1u; q <= rp && pi < ft.members_count; q++) {
                    bool at_end = (q == rp);
                    uint8_t qk = at_end ? TK_COMMA : __ldg(cur.kinds + q);
                    if (!at_end) {
                        if (qk == TK_LPAREN) { sub_pd++; continue; }
                        if (qk == TK_RPAREN) { if (sub_pd > 0) sub_pd--; continue; }
                        if (qk == TK_LBRACK) { sub_bd++; continue; }
                        if (qk == TK_RBRACK) { if (sub_bd > 0) sub_bd--; continue; }
                    }
                    if ((at_end || (qk == TK_COMMA && sub_pd == 0 && sub_bd == 0)) && q >= ps) {
                        const FuncParamRec& pr = env->params[ft.members_start + pi];
                        if (pr.name_len > 0) {
                            int32_t pli = find_local(pr.name_hash, nullptr, pr.name_len);
                            if (pli >= 0) {
                                if ((sc->local_const_mask[pli] & 0x3Fu) == 0u) {
                                    uint8_t btd = find_typedef_const_mask(ps, q);
                                    uint8_t pcm = compute_decl_const_mask(cur.kinds, ps, q, btd);
                                    sc->local_const_mask[pli] = pcm;
                                    if (cf_has_full_debug(env->compile_flags) && (uint32_t)pli < sc->num_dbg_vars) {
                                        sc->dbg_vars[pli].const_mask = pcm & 0x3Fu;
                                    }
                                }
                                int rpd = 0;
                                for (uint32_t rq = ps; rq < q; rq++) {
                                    uint8_t rk = __ldg(cur.kinds + rq);
                                    if (rk == TK_LPAREN) rpd++;
                                    else if (rk == TK_RPAREN && rpd > 0) rpd--;
                                    else if (rpd == 0 && rk == TK_REGISTER) {
                                        sc->local_flags[pli] |= LVF_REGISTER;
                                        break;
                                    }
                                }
                            }
                        }
                        pi++;
                        ps = q + 1u;
                    }
                }
            }
            if (has_brack_se) {
                TokCursor saved_c = cur;
                uint32_t q = lp + 1u;
                while (q < rp) {
                    if (__ldg(cur.kinds + q) == TK_LBRACK) {
                        uint32_t bs = q + 1u;
                        int d = 1; q++;
                        while (q < rp && d > 0) {
                            uint8_t qk = __ldg(cur.kinds + q);
                            if (qk == TK_LBRACK) d++;
                            else if (qk == TK_RBRACK) { d--; if (d == 0) break; }
                            q++;
                        }
                        uint32_t be = q;
                        if (q < rp) q++;
                        bool se = false;
                        for (uint32_t s = bs; s < be; s++) {
                            uint8_t sk = __ldg(cur.kinds + s);
                            if (sk == TK_INC || sk == TK_DEC || (sk >= TK_ASSIGN && sk <= TK_OR_ASSIGN) ||
                                (sk == TK_IDENT && s + 1u < be && __ldg(cur.kinds + s + 1u) == TK_LPAREN)) {
                                se = true; break;
                            }
                        }
                        if (se) {
                            cur.pos = bs;
                            cur.end = be;
                            while (cur.pos < cur.end && (cur.kind() == TK_STATIC || cur.kind() == TK_CONST ||
                                                         cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT)) cur.pos++;
                            if (cur.pos < cur.end && cur.kind() != TK_STAR) gen_expr(1);
                        }
                    } else {
                        q++;
                    }
                }
                cur = saved_c;
            }
        }
    }

    // Parse and compile function body `{ ... }`!
    a.mark_prologue_end();
    gen_stmt(0);

    // Patch all goto statements to their target labels (scoped by inline_id so multiple inlined helpers don't collide!)
    for (uint32_t g = 0; g < num_gotos; g++) {
        const GotoPatch& gp = sc->gotos[g];
        bool resolved = false;
        for (uint32_t l = 0; l < num_labels; l++) {
            const LabelRec& lr = sc->labels[l];
            if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                resolved = true;
                break;
            }
        }
        if (!resolved && gp.inline_id == 0u && !(par_desc && par_desc->skel_ok)) {
            const char* gnm = tu_str_ptr(*env, cur.ts->d_src, gp.off);
            emit_err_slice_at_off(gp.off, gp.len, "label '", gnm, gp.len, "' used but not defined");
        }
    }

    // ISO C99 §5.1.2.2.3: reaching the closing `}` of `main()` implicitly returns 0!
    // Emitted BEFORE epi_pos so explicit `return expr;` jumps skip this and preserve RAX.
    if (func_sym_id < env->max_syms && ret_tid < env->max_types && ty_is_int(env->types[ret_tid])) {
        const SymRec& msr = env->syms[func_sym_id];
        if (msr.name_len == 4u && msr.name_hash == fnv1a_cstr("main") &&
            dev_streq_cstr(tu_str_ptr(*env, cur.ts->d_src, msr.name_off), 4u, "main")) {
            a.mov_ri32(RAX, 0u);
        }
    }

    // Epilogue (all return statements jump here!)
    if (cur.end > 0u) a.set_loc(tag_cur_off(__ldg(cur.offs + cur.end - 1u)));
    uint32_t epi_pos = a.pos;
    for (uint32_t r = 0; r < num_rets; r++) a.patch_branch(sc->ret_patches[r], epi_pos);
    uint32_t leave_at = a.pos;
    a.leave();
    a.ret();

    // Patch stack frame allocation (16-byte aligned, or dynamically >16B-aligned when max_frame_align > 16!)
    uint32_t aligned_frame = ((uint32_t)max_frame_used + 15u) & ~15u;
    a.patch32(frame_imm_at, aligned_frame);
    if (frame_imm_at < a.cap) {
        if (has_stack_params) a.ops[frame_imm_at].r2 = 1u;
        if (max_frame_align > 16u) a.ops[frame_imm_at].aux = max_frame_align;
    }
    if (max_frame_align > 16u && leave_at < a.cap) {
        a.ops[leave_at].aux = max_frame_align;
    }

    // Persist const_memo_epoch back to scratch (may have incremented during function!)
    sc->memo_epoch = const_memo_epoch;
    // Restore local_hash[] to all -1 in O(num_locals) (~2-4 writes instead of 256!)
    for (uint32_t i = 0; i < num_locals; i++) {
        local_hash_ptr[(uint32_t)(sc->locals[i].name_hash & 255u)] = -1;
    }
    if (par_desc && par_desc->skel_ok) {
        uint32_t hpos = par_desc->hole_ir_pos;
        if (max_frame_align > 16u && err_code == 0) err_code = -2;
        if (a.overflow || err_code != 0 || max_frame_align > 16u || num_labels > FC_MAX_LABELS || num_gotos > FC_MAX_GOTOS ||
            hpos + 3u > a.cap) {
            par_desc->skel_ok = 0;
        } else {
            uint32_t epi_from_d  = (uint32_t)a.ops[hpos + 2u].imm;
            uint32_t cont_from_d = par_desc->has_outer_loop ? (uint32_t)a.ops[hpos + 1u].imm : UINT32_MAX;
            uint32_t brk_from_d  = (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop)
                                   ? (uint32_t)a.ops[hpos + 0u].imm : par_desc->skel_brk_pos;
            if (epi_from_d == UINT32_MAX ||
                (par_desc->has_outer_loop && cont_from_d == UINT32_MAX) ||
                (par_desc->mode != PAR_SWITCH && par_desc->has_outer_loop && brk_from_d == UINT32_MAX)) {
                par_desc->skel_ok = 0;
            } else {
                par_desc->skel_ir_len     = a.pos;
                par_desc->skel_frame_used = max_frame_used;
                par_desc->frame_imm_at    = frame_imm_at;
                par_desc->skel_epi_pos    = epi_from_d;
                par_desc->skel_cont_pos   = cont_from_d;
                par_desc->skel_brk_pos    = brk_from_d;
                par_desc->skel_num_labels = num_labels;
                for (uint32_t l = 0; l < num_labels; l++) par_desc->skel_labels[l] = sc->labels[l];
                uint32_t ug = 0;
                for (uint32_t g = 0; g < num_gotos; g++) {
                    uint32_t jp = sc->gotos[g].jmp_disp_at;
                    if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
                        par_desc->skel_gotos[ug++] = sc->gotos[g];
                    }
                }
                par_desc->skel_num_gotos = ug;
            }
        }
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::snapshot_par_state(ParFuncDesc& pd) {
    pd.ret_tid               = ret_tid;
    pd.sret_rbp_off          = sret_rbp_off;
    pd.rsa_rbp_off           = rsa_rbp_off;
    pd.va_gp_start           = va_gp_start;
    pd.va_fp_start           = va_fp_start;
    pd.va_overflow_off       = va_overflow_off;
    pd.snap_num_locals       = num_locals;
    pd.snap_num_ltypedefs    = num_ltypedefs;
    pd.snap_scope_depth      = scope_depth;
    pd.snap_num_const_locals = num_const_locals;
    pd.has_const_local       = has_any_const_local ? 1u : 0u;
    pd.snap_branch_depth     = branch_depth;
    for (uint32_t i = 0; i < num_locals; i++) {
        pd.snap_locals[i]           = sc->locals[i];
        pd.snap_local_const_mask[i] = sc->local_const_mask[i];
        pd.snap_local_vol_mask[i]   = sc->local_vol_mask[i];
        pd.snap_local_flags[i]      = sc->local_flags[i];
    }
    for (uint32_t b = 0; b < 256u; b++) pd.snap_local_hash[b] = local_hash_ptr[b];
    for (uint32_t i = 0; i < num_ltypedefs; i++) pd.snap_ltypedefs[i] = sc->ltypedefs[i];
    for (uint32_t i = 0; i < scope_depth; i++) {
        pd.snap_scope_base[i]    = sc->scope_base[i];
        pd.snap_ltypedef_base[i] = sc->ltypedef_base[i];
    }
    uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
    for (uint32_t i = 0; i < ncl; i++) pd.snap_const_local_list[i] = sc->const_local_list[i];
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::compile_par_chunk(const ParFuncDesc& pd, ParChunkResult& res) {
    ret_tid               = pd.ret_tid;
    sret_rbp_off          = pd.sret_rbp_off;
    rsa_rbp_off           = pd.rsa_rbp_off;
    va_gp_start           = pd.va_gp_start;
    va_fp_start           = pd.va_fp_start;
    va_overflow_off       = pd.va_overflow_off;
    frame_used            = pd.skel_frame_used;
    max_frame_used        = pd.skel_frame_used;
    escaped_frame_hwm     = pd.skel_frame_used;
    max_frame_align       = 16u;
    num_locals            = pd.snap_num_locals;
    num_ltypedefs         = pd.snap_num_ltypedefs;
    num_ltags             = 0;
    sc->bin_sp            = 0;
    sc->call_arg_sp       = 0;
    scope_depth           = pd.snap_scope_depth;
    num_breaks = num_conts = num_cases = num_labels = num_gotos = num_rets = num_vla_sp = num_local_labels = 0;
    next_local_lbl_id     = (res.chunk_idx + 1u) * 10000u;
    switch_depth = loop_depth = 0;
    static_seq            = (res.chunk_idx + 1u) * 10000u;
    asm_seq               = (res.chunk_idx + 1u) * 10000u;
    inline_seq            = (res.chunk_idx + 1u) * 10000u;
    inline_depth          = 0;
    cur_inline_id         = 0;
    fn_local_base         = 0;
    branch_depth          = pd.snap_branch_depth;
    stmt_terminated       = false;
    has_any_const_local   = (pd.has_const_local != 0u);
    has_any_cleanup       = false;
    num_const_locals      = pd.snap_num_const_locals;
    const_local_gen       = 1;
    last_inval_gen        = 0;
    last_inval_end        = 0;
    const_memo_epoch      = ++sc->memo_epoch;
    if (const_memo_epoch == 0u) {
        for (int m = 0; m < 256; m++) sc->const_memo[m].epoch = 0;
        const_memo_epoch = sc->memo_epoch = 1u;
    }
    if (!local_hash_ptr)  local_hash_ptr = sc->local_hash;
    if (!sym_cache_ptr)   { sym_cache_ptr = sc->sym_cache; sym_cache_mask = 63u; }
    if (!tag_cache_ptr)   { tag_cache_ptr = sc->tag_cache; tag_cache_mask = 15u; }
    if (!field_cache_ptr) { field_cache_ptr = sc->field_cache; field_cache_mask = 63u; }
    if (cache_epoch == 0u) {
        cache_epoch = ++sc->cache_epoch;
        if (cache_epoch == 0u) {
            for (uint32_t c = 0; c <= field_cache_mask; c++) field_cache_ptr[c].pad = 0;
            for (uint32_t c = 0; c <= sym_cache_mask; c++) sym_cache_ptr[c].epoch = 0;
            for (uint32_t c = 0; c <= tag_cache_mask; c++) tag_cache_ptr[c].epoch = 0;
            cache_epoch = sc->cache_epoch = 1u;
        }
    }
    err_code              = 0;
    diag_suppress         = 0;
    last_member_tok       = UINT32_MAX;
    par_desc              = nullptr;
    par_chunk_res         = &res;
    par_root_scope_depth  = scope_depth;
    par_in_chunk          = true;
    par_chunk_abort       = false;
    discard_call_tok      = UINT32_MAX;
    lv_addr_slots[0] = lv_addr_slots[1] = lv_addr_slots[2] = lv_addr_slots[3] = 0;
    lv_addr_depth         = 0;
    func_has_volatile     = false;
    par_ifchain_top       = (pd.mode == PAR_IFCHAIN) && (cur.kind() == TK_IF);
    par_ifchain_has_more  = (pd.mode == PAR_IFCHAIN) && (res.chunk_idx + 1u < pd.num_chunks);

    for (uint32_t i = 0; i < num_locals; i++) {
        sc->locals[i]           = pd.snap_locals[i];
        sc->local_const_mask[i] = pd.snap_local_const_mask[i];
        sc->local_vol_mask[i]   = pd.snap_local_vol_mask[i];
        if (pd.snap_local_vol_mask[i] != 0u) func_has_volatile = true;
        sc->local_flags[i]      = pd.snap_local_flags[i];
    }
    for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = pd.snap_local_hash[b];
    for (uint32_t i = 0; i < num_ltypedefs; i++) sc->ltypedefs[i] = pd.snap_ltypedefs[i];
    for (uint32_t i = 0; i < scope_depth; i++) {
        sc->scope_base[i]       = pd.snap_scope_base[i];
        sc->ltypedef_base[i]    = pd.snap_ltypedef_base[i];
        sc->scope_frame_base[i] = pd.skel_frame_used;
        sc->scope_label_base[i] = 0u;
    }
    const_local_bloom = 0ULL;
    uint32_t ncl = (num_const_locals < 64u) ? num_const_locals : 64u;
    for (uint32_t i = 0; i < ncl; i++) {
        uint16_t li = pd.snap_const_local_list[i];
        sc->const_local_list[i] = li;
        if (li < num_locals) const_local_bloom |= (1ULL << (sc->locals[li].name_hash & 63u));
    }

    res.num_exits   = 0;
    res.default_pos = -1;
    res.abort_flag  = 0;

    if (pd.mode == PAR_SWITCH) {
        switch_depth = 1;
        sc->switches[0] = {UINT32_MAX, 0, 0, -1, 0, pd.sw_expr_tid, pd.sw_expr_slot};
        if (pd.has_outer_loop) {
            sc->loops[loop_depth++] = {0, 0, false, num_locals, scope_depth};
        }
        sc->loops[loop_depth++] = {0, 0, true, num_locals, scope_depth};
    } else if (pd.has_outer_loop) {
        loop_depth = 1;
        sc->loops[0] = {0, 0, false, num_locals, scope_depth};
    }

    bool ended_dead = false;
    if (pd.mode == PAR_IFCHAIN) {
        gen_stmt(1);
        if (cur.pos < cur.end) par_chunk_abort = true;
        ended_dead = stmt_terminated;
    } else {
        bool block_dead = false;
        while (cur.pos < cur.end && cur.kind() != TK_EOF && !par_chunk_abort) {
            uint32_t before = cur.pos;
            if (block_dead) {
                uint8_t dk = cur.kind();
                if ((dk == TK_IDENT && cur.kind(1) == TK_COLON) || dk == TK_CASE || dk == TK_DEFAULT) {
                    block_dead = false;
                } else {
                    uint32_t save_p = cur.pos;
                    skip_dead_stmt(0);
                    uint32_t probe_end = cur.pos;
                    cur.pos = save_p;
                    bool has_inner_lbl = range_has_label(save_p, probe_end);
                    if (!has_inner_lbl && switch_depth > 0) {
                        for (uint32_t p = save_p; p < probe_end; p++) {
                            if (cur.kinds[p] == TK_CASE || cur.kinds[p] == TK_DEFAULT) { has_inner_lbl = true; break; }
                        }
                    }
                    if (!has_inner_lbl) {
                        cur.pos = probe_end;
                        if (cur.pos == before) cur.pos++;
                        continue;
                    }
                    block_dead = false;
                }
            }
            if ((exp_flags & 1u) && cur.kind() == TK_ATTRIBUTE) {
                uint32_t save_ap = cur.pos;
                while (cur.kind() == TK_ATTRIBUTE) {
                    cur.pos++;
                    if (cur.kind() == TK_LPAREN) cur.skip_balanced(TK_LPAREN, TK_RPAREN);
                }
                if (cur.kind() == TK_SEMI) {
                    cur.pos++;
                    continue;
                }
                cur.pos = save_ap;
            }
            if (is_local_or_global_type_start()) {
                par_chunk_abort = true;
                break;
            }
            gen_stmt(1);
            if (stmt_terminated) block_dead = true;
            if (cur.pos == before) cur.pos++;
        }
        ended_dead = block_dead;
    }

    // Resolve intra-chunk gotos immediately!
    for (uint32_t g = 0; g < num_gotos; g++) {
        const GotoPatch& gp = sc->gotos[g];
        for (uint32_t l = 0; l < num_labels; l++) {
            const LabelRec& lr = sc->labels[l];
            if (lr.inline_id == gp.inline_id && lr.hash == gp.hash && lr.len == gp.len &&
                dev_streq(tu_str_ptr(*env, cur.ts->d_src, lr.off), lr.len, tu_str_ptr(*env, cur.ts->d_src, gp.off), gp.len)) {
                a.patch_branch(gp.jmp_disp_at, lr.code_pos);
                break;
            }
        }
    }

    // Count unresolved gotos
    uint32_t ug = 0;
    for (uint32_t g = 0; g < num_gotos; g++) {
        uint32_t jp = sc->gotos[g].jmp_disp_at;
        if (jp < a.cap && a.ops[jp].imm == UINT32_MAX) {
            if (ug < 256u) res.gotos[ug++] = sc->gotos[g];
            else { par_chunk_abort = true; break; }
        }
    }

    uint32_t nc = (pd.mode == PAR_SWITCH) ? num_cases : 0u;
    sc->memo_epoch = const_memo_epoch;
    // Restore local_hash[] to all -1 so subsequent compile_function() calls on this worker see a clean table!
    for (uint32_t b = 0; b < 256u; b++) local_hash_ptr[b] = -1;
    if (par_chunk_abort || has_any_cleanup || a.overflow || err_code != 0 ||
        nc > 256u || num_breaks > 256u || num_conts > 128u || num_rets > 128u || num_labels > 128u) {
        res.abort_flag = 1u;
        res.ir_len     = 0;
        res.err_code   = a.overflow ? -98 : err_code;
        return;
    }

    if constexpr (!KERNEL_MODEL) {
        if (escaped_frame_hwm <= pd.skel_frame_used && cf_opt_level(env->compile_flags) >= 2u && !a.overflow) {
            int32_t skel_neg = -pd.skel_frame_used;
            for (uint32_t k = 0u; k < a.pos; k++) {
                const IrOp& o = a.ops[k];
                if ((o.flags & 0x30u) != 0u) continue;
                uint8_t op = o.op;
                if ((op == IR_LEA || op == IR_XCHG_MR || op == IR_LOCK_XADD_MR || op == IR_LOCK_CMPXCHG_MR) &&
                    o.r2 == RBP && (int32_t)(int64_t)o.imm < skel_neg) {
                    escaped_frame_hwm = max_frame_used;
                    break;
                }
                bool is_rbp_mem =
                    ((op == IR_MOV_RM64 || op == IR_MOV_RM32 || op == IR_MOVSXD_RM ||
                      op == IR_MOVSX_RM8 || op == IR_MOVZX_RM8 || op == IR_MOVSX_RM16 || op == IR_MOVZX_RM16 ||
                      op == IR_MOVSD_XM || op == IR_MOVSS_XM) && o.r2 == RBP) ||
                    ((op == IR_MOV_MR64 || op == IR_MOV_MR32 || op == IR_MOV_MR16 || op == IR_MOV_MR8 ||
                      op == IR_MOVSD_MX || op == IR_MOVSS_MX) && o.r1 == RBP);
                if (is_rbp_mem) {
                    int32_t d = (int32_t)(int64_t)o.imm;
                    if (d < skel_neg && ((-d) & 7) != 0) {
                        escaped_frame_hwm = max_frame_used;
                        break;
                    }
                }
            }
        }
    }

    res.ir_len            = a.pos;
    res.frame_used        = max_frame_used;
    res.escaped_frame_hwm = escaped_frame_hwm;
    res.default_pos = (pd.mode == PAR_SWITCH) ? sc->switches[0].default_pos : -1;
    res.num_cases   = nc;
    res.num_breaks  = num_breaks;
    res.num_conts   = num_conts;
    res.num_rets    = num_rets;
    res.num_labels  = num_labels;
    res.num_gotos   = ug;
    res.err_code    = 0;
    res.ended_dead  = ended_dead ? 1u : 0u;
    for (uint32_t i = 0; i < nc; i++) res.cases[i] = sc->cases[i];
    for (uint32_t i = 0; i < num_breaks; i++) res.break_patches[i] = sc->break_patches[i];
    for (uint32_t i = 0; i < num_conts; i++) res.cont_patches[i] = sc->cont_patches[i];
    for (uint32_t i = 0; i < num_rets; i++) res.ret_patches[i] = sc->ret_patches[i];
    for (uint32_t i = 0; i < num_labels; i++) res.labels[i] = sc->labels[i];
}

