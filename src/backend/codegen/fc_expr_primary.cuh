#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)
#include "backend/codegen/fc_opt_arith.cuh"


// ---- Expression Parser & Codegen (Precedence Climbing!) ----
// Emit function call! `fn_val` has either callee function type or fn-ptr type;
// If `direct_sym >= 0`, emit direct `call sym@PLT`, else callee addr is pushed on stack!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_call(uint32_t fn_tid, int32_t direct_sym, int depth, uint32_t call_tok) {
    // -O2+ Inline small constant-size memcpy/memset/memcmp (and trivial static wrappers like XXH_memcpy!)
    if (cf_opt_level(env->compile_flags) >= 2u && direct_sym >= 0 &&
        (uint32_t)direct_sym < env->num_syms && cur.kind() == TK_LPAREN) {
        const SymRec& msr = env->syms[direct_sym];
        if (msr.kind == SYM_FUNC) {
            uint8_t mop = 0u;
            uint32_t mrt = TID_VOIDPTR;
            if (!msr.is_defined && msr.name_len == 6u) {
                const char* mnm = tu_str_ptr(*env, cur.ts->d_src, msr.name_off);
                if (msr.name_hash == fnv1a_cstr("memcpy") && dev_streq_cstr(mnm, 6u, "memcpy")) { mop = 1u; mrt = TID_VOIDPTR; }
                else if (msr.name_hash == fnv1a_cstr("memset") && dev_streq_cstr(mnm, 6u, "memset")) { mop = 2u; mrt = TID_VOIDPTR; }
                else if (msr.name_hash == fnv1a_cstr("memcmp") && dev_streq_cstr(mnm, 6u, "memcmp")) { mop = 3u; mrt = TID_I32; }
            } else if (msr.is_defined && msr.linkage == LINK_STATIC &&
                       msr.type_id < env->max_types && env->types[msr.type_id].members_count == 3u) {
                mop = detect_mem_wrapper_func(direct_sym, mrt);
            }
            if (mop != 0u) {
                ExprVal mv{};
                if (try_inline_mem_builtin(mop, mrt, call_tok, depth, mv)) return mv;
            }
        }
    }
    // Skip calls to empty `[static inline] void foo(...) {}` (`is_inline_asm == 3`) when args have no side effects!
    // Prevents references to undefined linker symbols like `__retpoline_sites` / `__cfi_sites` passed to disabled stubs!
    if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
        env->syms[direct_sym].is_inline_asm == 3 && cur.kind() == TK_LPAREN &&
        fn_tid < env->max_types && env->types[fn_tid].kind == TY_FUNC &&
        env->types[fn_tid].base == TID_VOID && !tu_is_strict_c99(*env)) {
        uint32_t lp = cur.pos;
        uint32_t rp = 0;
        {
            int pd = 1; uint32_t q = lp + 1;
            while (q < cur.end && pd > 0) {
                if (cur.kinds[q] == TK_LPAREN) pd++;
                else if (cur.kinds[q] == TK_RPAREN) { pd--; if (pd == 0) { rp = q; break; } }
                q++;
            }
        }
        if (rp > lp) {
            bool pure_args = true;
            for (uint32_t ap = lp + 1; ap < rp; ap++) {
                uint8_t ak = cur.kinds[ap];
                if (ak == TK_INC || ak == TK_DEC || ak == TK_ASM || ak == TK_LBRACE ||
                    (ak >= TK_ASSIGN && ak <= TK_OR_ASSIGN)) { pure_args = false; break; }
                if (ak == TK_IDENT && ap + 1 < rp && cur.kinds[ap + 1] == TK_LPAREN) {
                    int32_t asid = tu_find_sym(*env, cur.src, env->sym_hash, cur.vals[ap], cur.src + cur.offs[ap], cur.lens[ap]);
                    if (asid < 0 || (env->syms[asid].is_inline_asm != 2 && env->syms[asid].is_inline_asm != 3)) { pure_args = false; break; }
                }
            }
            if (pure_args) {
                cur.pos = rp + 1;
                return {TID_VOID, false, 0, 0};
            }
        }
    }
    // Outlined GPU-side constant/symbol-propagating inlining for `is_inline_asm == 1` & `is_inline_asm == 4`!
    if constexpr (ENABLE_INLINE_ASM) {
        if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
            direct_sym != (int32_t)func_sym_id &&
            (env->syms[direct_sym].is_inline_asm == 1 || env->syms[direct_sym].is_inline_asm == 4) &&
            inline_depth < 8 && depth < 112) {
            ExprVal inl_res{};
            if (try_gen_call_inline(direct_sym, depth, inl_res)) return inl_res;
        }
    }
    TypeRec fallback_ft{};
    fallback_ft.kind = TY_FUNC; fallback_ft.is_complete = 1; fallback_ft.size = 8; fallback_ft.align = 8; fallback_ft.base = TID_I32;
    const TypeRec& ft = (fn_tid < env->max_types) ? env->types[fn_tid] : fallback_ft;
    uint32_t rtid = (ft.kind == TY_FUNC && ft.base < env->max_types) ? ft.base : TID_I32;
    bool is_var = (ft.kind == TY_FUNC && ft.is_variadic != 0);
    uint32_t nparams = (ft.kind == TY_FUNC) ? ft.members_count : 0;

    bool ret_mem = (ty_is_agg(env->types[rtid]) && classify_sysv_agg(*env, rtid).n_eightbytes == 0 && env->types[rtid].size > 0);
    int32_t ret_slot = 0;
    if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
        ret_slot = alloc_stack_escaped(env->types[rtid].size, env->types[rtid].align);
    }

    // Parse and evaluate arguments left-to-right into temp stack slots
    // using per-worker VRAM sc->call_args[] (LIFO-safe across nested calls -> saves ~600B CUDA stack per call!)
    uint32_t arg_base = sc->call_arg_sp;
    int nargs = 0;
    int32_t f_before_args = frame_used;
    bool any_arg_expr_alloc = false;

    uint32_t lp_tok = cur.pos;
    bool args_pure_no_se = false;
    if (cf_opt_level(env->compile_flags) >= 2u && !is_var && nparams > 0u &&
        cur.kind() == TK_LPAREN && cur.ts->d_match) {
        uint32_t mrp = __ldg(cur.ts->d_match + cur.pos);
        if (mrp != UINT32_MAX && mrp < cur.end && mrp > cur.pos + 1u && mrp - cur.pos <= 128u) {
            bool pure = true;
            for (uint32_t q = cur.pos + 1u; q < mrp; q++) {
                uint8_t qk = __ldg(cur.kinds + q);
                if (qk == TK_INC || qk == TK_DEC || (qk >= TK_ASSIGN && qk <= TK_OR_ASSIGN) ||
                    qk == TK_LBRACE || qk == TK_ASM || qk == TK_AMP) {
                    pure = false; break;
                }
                if (qk == TK_LPAREN && q > cur.pos + 1u) {
                    uint8_t pk = __ldg(cur.kinds + q - 1u);
                    if (pk == TK_IDENT || pk == TK_RPAREN || pk == TK_RBRACK) {
                        pure = false; break;
                    }
                }
            }
            args_pure_no_se = pure;
        }
    }
    cur.match(TK_LPAREN);
    while (cur.pos < cur.end && cur.kind() != TK_RPAREN && cur.kind() != TK_EOF) {
        uint32_t arg_before = cur.pos;
        int32_t f_pre_arg = frame_used;
        ExprVal av;
        uint8_t ak0 = cur.kind();
        uint8_t ak1 = cur.kind(1);
        bool arg_fast = false;
        int32_t direct_loc_slot = 0;
        if (ak1 == TK_COMMA || ak1 == TK_RPAREN) {
            if (ak0 == TK_INT) {
                uint64_t val = cur.tok_val();
                a.mov_ri64(RAX, val);
                av = {int_lit_type(val, cur.tok_flags()), false, 0, 0, 0, 0, 0, (val == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                cur.pos++; arg_fast = true;
            } else if (ak0 == TK_CHAR) {
                uint64_t cv = cur.tok_val();
                a.mov_ri64(RAX, cv);
                av = {char_lit_type(cur.tok_flags()), false, 0, 0, 0, 0, 0, (cv == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                cur.pos++; arg_fast = true;
            } else if (ak0 == TK_TRUE || ak0 == TK_FALSE) {
                uint64_t bv = (ak0 == TK_TRUE) ? 1ULL : 0ULL;
                a.mov_ri64(RAX, bv);
                av = {TID_BOOL, false, 0, 0, 0, 0, 0, (bv == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                cur.pos++; arg_fast = true;
            } else if (ak0 == TK_STR && !(cur.tok_flags() & (TF_WIDE | TF_UTF8 | TF_CHAR16 | TF_CHAR32))) {
                uint32_t slen = 0;
                uint32_t roff = emit_string_to_rodata(cur, *env, slen);
                a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
                av = {tu_make_array(*env, TID_I8, slen, true), true, 0, 0};
                arg_fast = true;
            } else if (ak0 == TK_IDENT) {
                int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
                if (li >= 0) {
                    const LocalVar& lv = sc->locals[li];
                    if (lv.kind == 3) {
                        a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                        av = {lv.type_id ? lv.type_id : TID_I32, false, 0, 0, 0, 0, 0, (lv.enum_val == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                        cur.pos++; arg_fast = true;
                    } else if (lv.kind == 0) {
                        const TypeRec& lt = env->types[lv.type_id];
                        if (!ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                            lt.kind != TY_I128 && lt.kind != TY_U128 && lt.kind != TY_VOID && lt.kind != TY_FUNC) {
                            // Pure-arg zero-copy forwarding: skip temp stack slot when exact-type 4B/8B non-volatile local!
                            if (args_pure_no_se && nargs < (int)nparams && !lt.is_atomic &&
                                (sc->local_vol_mask[li] & 1u) == 0u && lv.rbp_off < 0 &&
                                (lt.size == 4u || lt.size == 8u) && lt.kind != TY_F80 &&
                                env->params[ft.members_start + nargs].type_id == lv.type_id) {
                                direct_loc_slot = lv.rbp_off;
                            } else {
                                emit_load(lv.type_id, RBP, lv.rbp_off);
                            }
                            av = {lv.type_id, true, 0, 0, 0, 0, (uint8_t)(sc->local_const_mask[li] & 0x3Fu), sc->local_flags[li], arg_before};
                            cur.pos++; arg_fast = true;
                        }
                    }
                }
            }
        }
        if (!arg_fast) av = gen_assign(depth + 1);
        if (frame_used != f_pre_arg) any_arg_expr_alloc = true;
        uint32_t atid = ty_decay(*env, av.type_id);
        if (atid < env->max_types && env->types[atid].kind == TY_VOID) {
            emit_err_at(arg_before, "invalid use of void expression");
        }

        // Convert argument to parameter type (or default argument promotions for variadics!)
        if (nargs < (int)nparams) {
            const FuncParamRec& fpar = env->params[ft.members_start + nargs];
            uint32_t ptid = fpar.type_id;
            check_assign_compat(ptid, fpar.const_mask, av, arg_before, false, true);
            if (direct_loc_slot == 0 &&
                (!ty_is_agg(env->types[ptid]) || env->types[ptid].kind == TY_I128 || env->types[ptid].kind == TY_U128)) {
                emit_cast(atid, ptid);
                atid = ptid;
            }
        } else {
            // Default argument promotions (C99 §6.5.2.2): float -> double, small ints -> int
            if (env->types[atid].kind == TY_F32) { emit_cast(atid, TID_F64); atid = TID_F64; }
            else if (ty_is_int(env->types[atid]) && env->types[atid].size < 4) {
                uint32_t p = ty_int_promote(*env, atid);
                emit_cast(atid, p);
                atid = p;
            }
        }

        if (sc->call_arg_sp < FC_MAX_CALL_ARGS) {
            CallArgSlot& as = sc->call_args[sc->call_arg_sp++];
            nargs++;
            as.tid = atid;
            as.cls_lo = as.cls_hi = as.n_eb = 0;
            as.flags = 0;
            if (direct_loc_slot != 0) {
                as.rbp_off = direct_loc_slot;
                as.flags   = 4u; // direct local slot (load at exact type width)
            } else if (ty_is_agg(env->types[atid])) {
                uint32_t sz = env->types[atid].size;
                as.rbp_off = alloc_stack_escaped(sz ? ((sz + 7u) & ~7u) : 8u, 8);
                emit_store(atid, RBP, as.rbp_off);
                SysvClass sc_cls = classify_sysv_agg(*env, atid);
                as.cls_lo = sc_cls.lo; as.cls_hi = sc_cls.hi; as.n_eb = sc_cls.n_eightbytes;
                if (sc_cls.n_eightbytes == 0 && sz > 0) as.flags |= 1u;
            } else {
                as.rbp_off = alloc_stack(8, 8);
                if (ty_is_float(env->types[atid])) {
                    if (env->types[atid].kind == TY_F32) a.movss_mx(RBP, as.rbp_off, XMM0);
                    else a.movsd_mx(RBP, as.rbp_off, XMM0);
                } else {
                    a.mov_mr64(RBP, as.rbp_off, RAX);
                }
            }
        }
        if (cur.kind() == TK_COMMA) {
            cur.pos++;
            if (cur.kind() == TK_RPAREN) {
                emit_err_at(cur.pos, "expected expression");
                break;
            }
        } else if (cur.kind() == TK_RPAREN) {
            break;
        } else {
            emit_err_at(cur.pos, "expected ')' before token");
            int pd = 0;
            while (cur.pos < cur.end) {
                uint8_t rk = cur.kind();
                if (rk == TK_LPAREN) pd++;
                else if (rk == TK_RPAREN) { if (pd == 0) break; pd--; }
                else if ((rk == TK_SEMI || rk == TK_RBRACE) && pd == 0) break;
                cur.pos++;
            }
            break;
        }
        if (cur.pos == arg_before) break;
    }
    expect_tok(TK_RPAREN, "expected ')' before token");

    // Check prototype argument count (C99 §6.5.2.2p2)
    bool has_proto = (ft.kind == TY_FUNC) &&
                     (nparams > 0u || is_var ||
                      (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms &&
                       (env->syms[direct_sym].sym_flags & SYMF_HAS_PROTO) != 0u));
    if (has_proto) {
        uint32_t err_t = (call_tok != UINT32_MAX) ? call_tok : lp_tok;
        if (nargs < (int)nparams) {
            emit_err_at(err_t, "too few arguments to function call");
        } else if (!is_var && nargs > (int)nparams) {
            emit_err_at(err_t, "too many arguments to function call");
        }
    }

    // Save indirect callee function pointer if not direct call
    int32_t fn_ptr_slot = 0;
    if (direct_sym < 0) {
        fn_ptr_slot = alloc_stack(8, 8);
        a.pop(RAX);
        a.mov_mr64(RBP, fn_ptr_slot, RAX);
    }

    // SysV AMD64 register assignment pass
    static const uint8_t GP_REGS[6] = {RDI, RSI, RDX, RCX, R8, R9};
    int gp_idx = ret_mem ? 1 : 0;
    int fp_idx = 0;
    int stack_qwords = 0;
    uint32_t max_stk_align = 16u;
    CallArgSlot* args = sc->call_args + arg_base;

    for (int i = 0; i < nargs; i++) {
        args[i].flags &= ~2u;
        const TypeRec& at = env->types[args[i].tid];
        if (ty_is_agg(at)) {
            if (args[i].flags & 1u) {
                args[i].flags |= 2u;
                if (at.align >= 16) {
                    uint32_t al = (at.align > 64u) ? 64u : (uint32_t)at.align;
                    if (al > max_stk_align) max_stk_align = al;
                    int aq = (int)(al >> 3);
                    stack_qwords = (stack_qwords + aq - 1) & ~(aq - 1);
                }
                stack_qwords += (int)((at.size + 7) / 8);
            } else {
                int need_gp = (args[i].cls_lo == SYSV_INT ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_INT ? 1 : 0);
                int need_fp = (args[i].cls_lo == SYSV_SSE ? 1 : 0) + (args[i].n_eb == 2 && args[i].cls_hi == SYSV_SSE ? 1 : 0);
                if (gp_idx + need_gp <= 6 && fp_idx + need_fp <= 8) {
                    gp_idx += need_gp;
                    fp_idx += need_fp;
                } else {
                    args[i].flags |= 2u;
                    if (at.align >= 16) {
                        uint32_t al = (at.align > 64u) ? 64u : (uint32_t)at.align;
                        if (al > max_stk_align) max_stk_align = al;
                        int aq = (int)(al >> 3);
                        stack_qwords = (stack_qwords + aq - 1) & ~(aq - 1);
                    }
                    stack_qwords += (int)((at.size + 7) / 8);
                }
            }
        } else if (ty_is_float(at)) {
            if (at.kind == TY_F80) {
                args[i].flags |= 2u;
                if (stack_qwords & 1) stack_qwords++;
                stack_qwords += 2;
            } else if (fp_idx < 8) fp_idx++;
            else { args[i].flags |= 2u; stack_qwords++; }
        } else {
            if (gp_idx < 6) gp_idx++;
            else { args[i].flags |= 2u; stack_qwords++; }
        }
    }

    // Dynamic 16/32/64-byte stack alignment + stack arg space!
    // Skip dynamic alignment on loop-nested statement-level self-recursive calls where RSP is already 16B-aligned
    // (preserves R11/RSP wrapper for non-recursive calls -> inliner & loop_depth==0 self-calls -> TCO!).
    int32_t stk_al = (int32_t)max_stk_align;
    int32_t stack_bytes = ((stack_qwords * 8 + stk_al - 1) & ~(stk_al - 1));
    bool fast_self_rec_align =
        (cf_opt_level(env->compile_flags) >= 2u &&
         direct_sym >= 0 && direct_sym == (int32_t)func_sym_id &&
         loop_depth > 0u && call_tok != UINT32_MAX && call_tok == discard_call_tok &&
         sc->bin_sp == 0u && arg_base == 0u && stk_al == 16 &&
         num_vla_sp == 0u && max_frame_align <= 16u && !par_in_chunk);
    if (!fast_self_rec_align) {
        a.mov_rr64(R11, RSP);
        a.sub_ri64(RSP, stk_al);
        a.and_ri64(RSP, -stk_al);
        a.mov_mr64(RSP, 0, R11); // saved original RSP at [rsp + stack_bytes]!
    }
    if (stack_bytes > 0) a.sub_ri64(RSP, stack_bytes);

    // Populate stack arguments at [rsp + off]
    int32_t stk_off = 0;
    for (int i = 0; i < nargs; i++) {
        if (!(args[i].flags & 2u)) continue;
        const TypeRec& at = env->types[args[i].tid];
        if (ty_is_agg(at)) {
            if (at.align >= 16) {
                int32_t al = (int32_t)((at.align > 64u) ? 64u : (uint32_t)at.align);
                stk_off = (stk_off + al - 1) & ~(al - 1);
            }
            int nq = (int)((at.size + 7) / 8);
            if (nq <= 8) {
                for (int q = 0; q < nq; q++) {
                    a.mov_rm64(RAX, RBP, args[i].rbp_off + q * 8);
                    a.mov_mr64(RSP, stk_off + q * 8, RAX);
                }
            } else {
                a.lea(RSI, RBP, args[i].rbp_off, at.size);
                a.lea(RDI, RSP, stk_off);
                a.mov_ri64(RCX, at.size);
                a.rep_movsb();
            }
            stk_off += nq * 8;
        } else if (at.kind == TY_F80) {
            stk_off = (stk_off + 15) & ~15;
            if (direct_sym >= 0 && (uint32_t)direct_sym < env->num_syms && !env->syms[direct_sym].is_defined) {
                // Extern libc call (e.g. printf("%Lf")): convert internal 64-bit IEEE-754 double to x87 80-bit extended!
                a.lea(RAX, RBP, args[i].rbp_off, 16u);
                a.lea(RCX, RSP, stk_off);
                static const uint8_t f64_to_f80[4] = {0xDD, 0x00, 0xDB, 0x39}; // fldl (%rax); fstpt (%rcx)
                a.raw_bytes(f64_to_f80, 4);
            } else {
                a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
            }
            stk_off += 16;
        } else {
            if ((args[i].flags & 4u) && at.size == 4u && !ty_is_float(at)) {
                if (at.is_unsigned) a.mov_rm32(RAX, RBP, args[i].rbp_off);
                else a.movsxd_rm(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
            } else if ((args[i].flags & 4u) && at.kind == TY_F32) {
                a.movss_xm(XMM0, RBP, args[i].rbp_off);
                a.movss_mx(RSP, stk_off, XMM0);
            } else {
                a.mov_rm64(RAX, RBP, args[i].rbp_off);
                a.mov_mr64(RSP, stk_off, RAX);
            }
            stk_off += 8;
        }
    }

    // Populate register arguments
    gp_idx = 0;
    fp_idx = 0;
    if (ret_mem) {
        a.lea(GP_REGS[gp_idx++], RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
    }
    for (int i = 0; i < nargs; i++) {
        if (args[i].flags & 2u) continue;
        const TypeRec& at = env->types[args[i].tid];
        if (ty_is_agg(at)) {
            if (args[i].cls_lo == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off);
            else if (args[i].cls_lo == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
            if (args[i].n_eb == 2) {
                if (args[i].cls_hi == SYSV_INT) a.mov_rm64(GP_REGS[gp_idx++], RBP, args[i].rbp_off + 8);
                else if (args[i].cls_hi == SYSV_SSE) a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off + 8);
            }
        } else if (ty_is_float(at)) {
            if (at.kind == TY_F32) a.movss_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
            else a.movsd_xm((uint8_t)fp_idx++, RBP, args[i].rbp_off);
        } else {
            uint8_t gr = GP_REGS[gp_idx++];
            if ((args[i].flags & 4u) && at.size == 4u) {
                if (at.is_unsigned) a.mov_rm32(gr, RBP, args[i].rbp_off);
                else a.movsxd_rm(gr, RBP, args[i].rbp_off);
            } else {
                a.mov_rm64(gr, RBP, args[i].rbp_off);
            }
        }
    }
    sc->call_arg_sp = arg_base;

    // SysV AMD64 variadic rule: AL = number of XMM registers passed (0..8)
    if (is_var || nparams == 0) {
        a.mov_ri32(RAX, (uint32_t)fp_idx);
    }

    if (direct_sym >= 0) {
        a.call_sym((uint32_t)direct_sym);
    } else {
        a.mov_rm64(R10, RBP, fn_ptr_slot);
        a.call_r64(R10);
    }

    // Restore original RSP!
    if (stack_bytes > 0) a.add_ri64(RSP, stack_bytes);
    if (!fast_self_rec_align) a.mov_rm64(RSP, RSP, 0);
    // Reclaim dead call-argument & fn-ptr temp slots (cuts kernel stack frame sizes ~2-3x!)
    if (!any_arg_expr_alloc) {
        int32_t rewind_to = f_before_args;
        if constexpr (!KERNEL_MODEL) {
            if (cf_opt_level(env->compile_flags) >= 2u &&
                escaped_frame_hwm > rewind_to && escaped_frame_hwm < 24576) {
                rewind_to = escaped_frame_hwm;
            }
        }
        if (frame_used > rewind_to) {
            frame_used = rewind_to;
            if constexpr (!KERNEL_MODEL) {
                for (int d = 0; d < 4; d++) {
                    if (lv_addr_slots[d] < -frame_used) lv_addr_slots[d] = 0;
                }
            }
        }
    }

    // Handle struct return values (copy from rax:rdx / xmm0:xmm1 into ret_slot and return addr in RAX!)
    if (ty_is_agg(env->types[rtid]) && env->types[rtid].size > 0) {
        if (!ret_mem) {
            SysvClass rc = classify_sysv_agg(*env, rtid);
            int gp_r = 0, fp_r = 0;
            if (rc.lo == SYSV_INT) { a.mov_mr64(RBP, ret_slot, gp_r == 0 ? RAX : RDX); gp_r++; }
            else if (rc.lo == SYSV_SSE) { a.movsd_mx(RBP, ret_slot, (uint8_t)fp_r++); }
            if (rc.n_eightbytes == 2) {
                if (rc.hi == SYSV_INT) { a.mov_mr64(RBP, ret_slot + 8, gp_r == 0 ? RAX : RDX); gp_r++; }
                else if (rc.hi == SYSV_SSE) { a.movsd_mx(RBP, ret_slot + 8, (uint8_t)fp_r++); }
            }
        }
        a.lea(RAX, RBP, ret_slot, env->types[rtid].size ? env->types[rtid].size : 8);
    } else {
        // Normalize small return types (SysV allows upper bits of RAX to be garbage for <32b returns!)
        const TypeRec& rt = env->types[rtid];
        if (rt.kind == TY_I8) a.movsx_rr8(RAX, RAX);
        else if (rt.kind == TY_U8 || rt.kind == TY_BOOL) a.movzx_rr8(RAX, RAX);
        else if (rt.kind == TY_I16) a.movsx_rr16(RAX, RAX);
        else if (rt.kind == TY_U16) a.movzx_rr16(RAX, RAX);
        else if (rt.kind == TY_I32) a.movsxd_rr(RAX, RAX);
        else if (rt.kind == TY_ENUM) {
            if (rt.size == 1) { if (rt.is_unsigned) a.movzx_rr8(RAX, RAX); else a.movsx_rr8(RAX, RAX); }
            else if (rt.size == 2) { if (rt.is_unsigned) a.movzx_rr16(RAX, RAX); else a.movsx_rr16(RAX, RAX); }
            else if (rt.size == 4) { if (rt.is_unsigned) a.mov_rr32(RAX, RAX); else a.movsxd_rr(RAX, RAX); }
        }
        else if (rt.kind == TY_U32) a.mov_rr32(RAX, RAX);
    }

    return {rtid, false, 0, 0};
}


// Evaluate lvalue address into RAX (does NOT dereference final object!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_addr(int depth) {
    if (depth > 256) return {TID_I32, true, 0, 0};
    uint8_t k = cur.kind();
    if (k == TK_STAR) {
        uint32_t star_tok = cur.pos;
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t dt = ty_decay(*env, v.type_id);
        uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
        if (env->types[dt].kind != TY_PTR) {
            emit_err_at(star_tok, "invalid type argument of unary '*' (indirection requires pointer operand)");
        }
        uint32_t elem = (env->types[dt].kind == TY_PTR) ? env->types[dt].base : TID_I8;
        return {elem, true, 0, 0, env->types[elem].addr_space, 0, (uint8_t)((dcm >> 1) & 0x3Fu), LVF_DEREF, star_tok};
    }
    if (k == TK_LPAREN) {
        // GNU statement expression `({ ...; ptr; })->field` (e.g. `&PF_NO_TAIL(page, 1)->flags`!)
        if (cur.kind(1) == TK_LBRACE) {
            ExprVal v = gen_primary(depth + 1);
            v.is_lval = false; // RAX already holds the evaluated rvalue pointer, NOT ptr-to-ptr!
            return gen_postfix_addr(v, depth + 1);
        }
        // Check compound literal `(Type){ ... }` or cast `(Type)expr` vs grouped expr `(expr)`
        TokCursor probe{cur.ts, cur.pos + 1, cur.end};
        LocalTypedefTable lt = get_ltabs();
        bool probe_is_ty = is_type_start(probe, *env) ||
            (probe.kind() == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
        if (!probe_is_ty) {
            uint8_t k1 = cur.kind(1);
            bool can_be_lval = !(k1 == TK_INC || k1 == TK_DEC || k1 == TK_AMP ||
                                 k1 == TK_PLUS || k1 == TK_MINUS || k1 == TK_TILDE ||
                                 k1 == TK_BANG || k1 == TK_SIZEOF || k1 == TK_ALIGNOF);
            uint32_t save_p = cur.pos + 1;
            uint32_t save_c = a.pos;
            uint32_t save_r = a.num_relocs;
            cur.pos++;
            ExprVal v{};
            if (can_be_lval) {
                diag_suppress++;
                v = gen_addr(depth + 1);
                diag_suppress--;
            }
            if (!can_be_lval || cur.kind() != TK_RPAREN) {
                // Inner expression was a non-lvalue like `(p + 4)`, `(--p)`, or `(c ? p : q)` -> evaluate as rvalue!
                cur.pos = save_p;
                a.pos = save_c;
                a.num_relocs = save_r;
                v = gen_expr(depth + 1);
                v.is_lval = false;
            }
            expect_tok(TK_RPAREN, "expected ')' before token");
            return gen_postfix_addr(v, depth + 1);
        }
    }
    // Start with primary lvalue (ident / string / compound literal) then postfix `.`, `->`, `[]`
    ExprVal base = gen_primary_addr(depth + 1);
    return gen_postfix_addr(base, depth + 1);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_primary_addr(int depth) {
    if (cur.kind() == TK_GENERIC) {
        uint32_t ws = 0, we = 0, after_generic = 0;
        if (!resolve_generic_selection(depth, ws, we, after_generic)) {
            cur.pos = after_generic;
            return {TID_I32, false, 0, 0};
        }
        TokCursor saved_c = cur;
        cur.pos = ws;
        cur.end = we;
        ExprVal res = gen_addr(depth + 1);
        cur = saved_c;
        cur.pos = after_generic;
        return res;
    }
    if (cur.kind() == TK_IDENT) {
        uint32_t id_tok = cur.pos;
        uint64_t h = cur.tok_val();
        const char* nm = cur.tok_str();
        uint32_t nl = cur.tok_len();
        cur.pos++;
        int32_t li = find_local(h, nm, nl);
        if (li >= 0) {
            LocalVar& lv = sc->locals[li];
            uint8_t lcm = sc->local_const_mask[li] & 0x3Fu;
            uint8_t lfl = sc->local_flags[li];
            if (lv.kind == 0) {
                if (lv.known_kind == 1 && (lfl & LVF_CONSTEXPR) == 0u) { lv.known_kind = 0; const_memo_epoch++; } // address taken / mutated via pointer!
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                a.lea(RAX, RBP, lv.rbp_off, lsz);
                return {lv.type_id, true, 0, 0, 0, 0, lcm, lfl, id_tok};
            } else if (lv.kind == 4) {
                // VLA: stack slot holds base pointer to VLA buffer (already a value, not ptr-to-ptr!)
                a.mov_rm64(RAX, RBP, lv.rbp_off);
                int32_t stride_s = (lv.known_kind == 5) ? (int32_t)lv.enum_val : 0;
                return {lv.type_id, false, 0, 0, 0, stride_s, lcm, lfl, id_tok};
            } else if (lv.kind == 1) {
                emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                return {lv.type_id, true, 0, 0, 0, 0, lcm, lfl, id_tok};
            } else if (lv.kind == 3) {
                a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                return {lv.type_id ? lv.type_id : TID_I32, false, 0, 0};
            }
        }
        uint64_t pt_sym0 = prof ? clock64() : 0ULL;
        int32_t sid = find_global_sym_cached(h, nm, nl);
        if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
        if (sid >= 0) {
            const SymRec& sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL) {
                a.mov_ri64(RAX, (uint64_t)sr.val);
                return {TID_I32, false, 0, 0};
            }
            if (sr.kind == SYM_FUNC && cur.kind() == TK_LPAREN) {
                ExprVal rv = gen_call(sr.type_id, sid, depth + 1, id_tok);
                rv.is_lval = false;
                return rv;
            }
            emit_sym_addr(RAX, (uint32_t)sid);
            uint8_t gcm = sr.const_mask & 0x3Fu;
            if (gcm == 0u && sr.kind == SYM_VAR && sr.section == SEC_RODATA) gcm = 1u;
            return {sr.type_id, true, 0, 0, 0, 0, gcm, LVF_NONE, id_tok};
        }
        emit_err_slice_at(id_tok, "use of undeclared identifier '", nm, nl, "'");
        a.mov_ri64(RAX, 0);
        return {TID_I32, false, 0, 0};
    }
    if (cur.kind() == TK_STR) {
        return emit_str_lit_expr();
    }
    if (cur.kind() == TK_LPAREN) {
        TokCursor probe{cur.ts, cur.pos + 1, cur.end};
        LocalTypedefTable lt = get_ltabs();
        uint8_t pk0 = probe.kind();
        bool probe_is_ty = (pk0 == TK_ATOMIC || pk0 == TK_TYPEOF_UNQUAL) || is_type_start(probe, *env) ||
            (pk0 == TK_IDENT && lt.find(cur.ts->d_src, probe.tok_val(), probe.tok_str(), probe.tok_len()) >= 0);
        if (probe_is_ty) {
            uint32_t tid = parse_local_type_name(probe, 0, &lt);
            cur.pos = probe.pos;
            cur.match(TK_RPAREN);
            if (cur.kind() == TK_LBRACE) {
                if (env->types[tid].kind == TY_ARRAY && !env->types[tid].is_complete) {
                    uint32_t cnt = count_init_array_len(cur, *env);
                    tid = tu_make_array(*env, env->types[tid].base, cnt, true);
                }
                int32_t slot = alloc_stack_escaped(env->types[tid].size, env->types[tid].align);
                gen_local_init(tid, slot, false, depth + 1);
                a.lea(RAX, RBP, slot, env->types[tid].size ? env->types[tid].size : 8);
                return {tid, true, 0, 0};
            }
            // Cast expression `(Type*)expr` used as base of `((Type*)expr)[i]` or `((Type*)expr)->f`!
            // RAX holds the cast pointer VALUE (NOT an lvalue pointer-to-pointer!).
            ExprVal v = gen_unary(depth + 1);
            emit_cast(ty_decay(*env, v.type_id), tid);
            return {tid, false, 0, 0};
        }
    }
    // Fallback: evaluate as value (RAX holds value, NOT address-of-pointer!)
    ExprVal fv = gen_primary(depth + 1);
    fv.is_lval = false;
    return fv;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_postfix_addr(ExprVal v, int depth) {
    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_LBRACK) {
            uint32_t lb_tok = cur.pos;
            cur.pos++;
            if (v.vla_stride_slot != 0) {
                // 2D VLA outer subscript `M[i]` -> `base + i * runtime_row_stride`, returns row pointer!
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                expect_tok(TK_RBRACK, "expected ']' before token");
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                a.mov_rm64(RCX, RBP, v.vla_stride_slot);
                a.imul_rr64(RAX, RCX);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                v = {v.type_id, false, 0, 0, 0, 0, v.const_mask, 0, lb_tok};
                continue;
            }
            bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
            // If v is a pointer lvalue (not array), load pointer value first!
            if (was_ptr && v.is_lval) {
                if (v.addr_space == 0 && !a.overflow && a.pos > 0u && a.pos <= a.cap &&
                    a.ops[a.pos - 1u].op == IR_LEA && a.ops[a.pos - 1u].r1 == RAX &&
                    a.ops[a.pos - 1u].r2 == RBP && (a.ops[a.pos - 1u].flags & 0x31u) == 0u) {
                    a.ops[a.pos - 1u] = {IR_MOV_RM64, RAX, RBP, 0u, 0u, a.ops[a.pos - 1u].imm};
                } else {
                    if (v.addr_space) a.set_next_seg(v.addr_space);
                    a.mov_rm64(RAX, RAX, 0);
                }
            }
            uint32_t ptid = ty_decay(*env, v.type_id);
            uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
            uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
            uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
            bool bt_is_ptr = (env->types[v.type_id].kind == TY_PTR || env->types[v.type_id].kind == TY_ARRAY);
            // Fast-path: ptr[imm] or ptr[local_scalar] without PUSH/POP!
            bool fast_idx = false;
            if (bt_is_ptr) {
                uint32_t in_next = 0, in_tid = 0;
                int64_t  in_val = 0;
                int32_t  in_slot = 0;
                uint32_t esz = env->types[elem_tid].size;
                if (try_peek_imm_leaf(in_next, in_val, in_tid) && in_next < cur.end && __ldg(cur.kinds + in_next) == TK_RBRACK) {
                    int64_t off = in_val * (int64_t)(esz ? esz : 1u);
                    if (off >= -2147483648LL && off <= 2147483647LL) {
                        check_ptr_arith_pointee(ptid, lb_tok);
                        if (off != 0) a.add_ri64(RAX, (int32_t)off);
                        cur.pos = in_next + 1u;
                        fast_idx = true;
                    }
                } else if (try_peek_local_scalar_leaf(in_next, in_slot, in_tid) &&
                           in_next < cur.end && __ldg(cur.kinds + in_next) == TK_RBRACK &&
                           ty_is_int(env->types[in_tid])) {
                    check_ptr_arith_pointee(ptid, lb_tok);
                    a.mov_rr64(RCX, RAX);
                    emit_load(in_tid, RBP, in_slot);
                    if (cf_opt_level(env->compile_flags) >= 2u && (esz == 1u || esz == 2u || esz == 4u || esz == 8u)) {
                        uint8_t sc_sh = (esz == 8u) ? 3u : ((esz == 4u) ? 2u : ((esz == 2u) ? 1u : 0u));
                        a.lea_sib(RAX, RCX, RAX, sc_sh, 0);
                    } else {
                        if (esz > 1u) {
                            if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                                a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                            else
                                a.imul_rri64(RAX, RAX, (int32_t)esz);
                        }
                        a.add_rr64(RAX, RCX);
                    }
                    cur.pos = in_next + 1u;
                    fast_idx = true;
                }
            }
            if (!fast_idx) {
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                expect_tok(TK_RBRACK, "expected ']' before token");
                bool iv_is_ptr = (env->types[iv.type_id].kind == TY_PTR || env->types[iv.type_id].kind == TY_ARRAY);
                if (!bt_is_ptr && !iv_is_ptr) {
                    emit_err_at(lb_tok, "subscripted value is neither array nor pointer");
                } else if (bt_is_ptr && !ty_is_int(env->types[iv.type_id])) {
                    emit_err_at(lb_tok, "array subscript is not an integer");
                } else if (iv_is_ptr && !ty_is_int(env->types[v.type_id])) {
                    emit_err_at(lb_tok, "array subscript is not an integer");
                } else {
                    check_ptr_arith_pointee(bt_is_ptr ? ptid : ty_decay(*env, iv.type_id), lb_tok);
                }
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                uint32_t esz = env->types[elem_tid].size;
                a.pop(RCX);
                if (cf_opt_level(env->compile_flags) >= 2u && (esz == 1u || esz == 2u || esz == 4u || esz == 8u)) {
                    uint8_t sc_sh = (esz == 8u) ? 3u : ((esz == 4u) ? 2u : ((esz == 2u) ? 1u : 0u));
                    a.lea_sib(RAX, RCX, RAX, sc_sh, 0);
                } else {
                    if (esz > 1u) {
                        if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                            a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                        else
                            a.imul_rri64(RAX, RAX, (int32_t)esz);
                    }
                    a.add_rr64(RAX, RCX);
                }
            }
            v = {elem_tid, true, 0, 0, new_as, 0, (uint8_t)((dcm >> 1) & 0x3Fu), LVF_DEREF, lb_tok};
        } else if (k == TK_DOT || k == TK_ARROW) {
            bool is_arrow = (k == TK_ARROW);
            uint32_t op_tok = cur.pos;
            cur.pos++;
            uint8_t new_as = v.addr_space;
            uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
            bool base_ok = true;
            if (is_arrow) {
                if (v.is_lval && env->types[v.type_id].kind == TY_PTR) {
                    if (v.addr_space == 0 && !a.overflow && a.pos > 0u && a.pos <= a.cap &&
                        a.ops[a.pos - 1u].op == IR_LEA && a.ops[a.pos - 1u].r1 == RAX &&
                        a.ops[a.pos - 1u].r2 == RBP && (a.ops[a.pos - 1u].flags & 0x31u) == 0u) {
                        a.ops[a.pos - 1u] = {IR_MOV_RM64, RAX, RBP, 0u, 0u, a.ops[a.pos - 1u].imm};
                    } else {
                        if (v.addr_space) a.set_next_seg(v.addr_space);
                        a.mov_rm64(RAX, RAX, 0);
                    }
                }
                uint32_t dt = ty_decay(*env, v.type_id);
                if (env->types[dt].kind != TY_PTR ||
                    (env->types[env->types[dt].base].kind != TY_STRUCT && env->types[env->types[dt].base].kind != TY_UNION)) {
                    emit_err_at(op_tok, "invalid type argument of '->' (member reference type is not a pointer to struct/union)");
                    base_ok = false;
                } else {
                    v.type_id = env->types[dt].base;
                }
                new_as = env->types[v.type_id].addr_space;
            } else {
                if (env->types[v.type_id].kind != TY_STRUCT && env->types[v.type_id].kind != TY_UNION) {
                    emit_err_at(op_tok, "request for member in something not a structure or union");
                    base_ok = false;
                }
            }
            FieldRec f{}; uint32_t ex = 0;
            uint32_t field_tok = cur.pos;
            if (cur.kind() == TK_IDENT) {
                bool found = find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                if (!found && base_ok) {
                    emit_err_slice_at(field_tok, "struct/union has no member named '", cur.tok_str(), cur.tok_len(), "'");
                }
                cur.pos++;
            } else {
                emit_err_at(op_tok, "expected identifier after '.' or '->'");
            }
            uint32_t off = f.offset + ex;
            if (off > 0) a.add_ri64(RAX, (int32_t)off);
            if (!new_as) new_as = env->types[f.type_id].addr_space;
            uint8_t obj_c = is_arrow ? ((dcm >> 1) & 1u) : (v.const_mask & 1u);
            uint8_t res_cm = (uint8_t)(obj_c | (f.const_mask & 0x3Fu));
            last_member_tok = field_tok;
            v = {f.type_id, is_arrow ? true : (bool)v.is_lval, f.bit_offset, f.bit_width, new_as, 0, res_cm, LVF_MEMBER, field_tok};
        } else if (k == TK_LPAREN) {
            // Function call returning struct or pointer used as base of .field or [i]!
            uint32_t lp_tok = cur.pos;
            uint32_t ftid = v.type_id;
            if (env->types[ftid].kind == TY_PTR) {
                if (v.is_lval) a.mov_rm64(RAX, RAX, 0);
                ftid = env->types[ftid].base;
            }
            if (env->types[ftid].kind != TY_FUNC) {
                emit_err_at(lp_tok, "called object type is not a function or function pointer");
            }
            a.push(RAX);
            v = gen_call(ftid, -1, depth + 1, lp_tok);
        } else {
            break;
        }
    }
    return v;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_primary(int depth) {
    if (depth > 256) return {TID_I32, false, 0, 0};
    uint8_t k = cur.kind();

    if (k == TK_INT) {
        uint64_t val = cur.tok_val();
        uint16_t fl  = cur.tok_flags();
        cur.pos++;
        a.mov_ri64(RAX, val);
        uint32_t tid = TID_I32;
        bool is_u = (fl & TF_UNSIGNED) != 0;
        bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
        if (is_l) tid = (is_u || val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
        else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
        else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
        return {tid, false, 0, 0, 0, 0, 0, (val == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
    }
    if (k == TK_CHAR) {
        uint64_t val = cur.tok_val();
        uint16_t fl  = cur.tok_flags();
        cur.pos++;
        a.mov_ri64(RAX, val);
        return {char_lit_type(fl), false, 0, 0, 0, 0, 0, (val == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
    }
    if (k == TK_TRUE) {
        cur.pos++;
        a.mov_ri64(RAX, 1);
        return {TID_BOOL, false, 0, 0};
    }
    if (k == TK_FALSE) {
        cur.pos++;
        a.mov_ri64(RAX, 0);
        return {TID_BOOL, false, 0, 0, 0, 0, 0, LVF_NULL_CONST, UINT32_MAX};
    }
    if (k == TK_NULLPTR) {
        cur.pos++;
        a.mov_ri64(RAX, 0);
        return {TID_NULLPTR, false, 0, 0, 0, 0, 0, LVF_NULL_CONST, UINT32_MAX};
    }
    if (k == TK_FLOAT) {
        uint64_t bits = cur.tok_val();
        uint16_t fl   = cur.tok_flags();
        cur.pos++;
        bool is_f32 = (fl & TF_FLOAT32) != 0;
        emit_float_imm(bits, is_f32);
        return {is_f32 ? TID_F32 : ((fl & TF_LDOUBLE) ? TID_F80 : TID_F64), false, 0, 0};
    }
    if (k == TK_STR) {
        return emit_str_lit_expr();
    }
    if (k == TK_IDENT) {
        uint32_t id_tok = cur.pos;
        uint64_t h = cur.tok_val();
        const char* nm = cur.tok_str();
        uint32_t nl = cur.tok_len();
        // Unified `alloca(...)`, `__atomic_*`, `__sync_*`, & `__builtin_*(...)` lowering (fast O(1) prefix pre-filter!)
        if (cur.kind(1) == TK_LPAREN &&
            ((nl == 6u && h == fnv1a_cstr("alloca")) ||
             (nl > 10u && nm[0] == '_' && nm[1] == '_' && nm[2] == 'b') ||
             (nl > 9u  && nm[0] == '_' && nm[1] == '_' && nm[2] == 'a') ||
             (nl > 13u && nm[0] == '_' && nm[1] == '_' && nm[2] == 'c') ||
             (nl > 7u  && nm[0] == '_' && nm[1] == '_' && nm[2] == 's'))) {
            ExprVal bv{};
            if (try_gen_named_builtin(h, nm, nl, depth, bv)) return bv;
        }
        // C99 __func__ / __FUNCTION__ / __PRETTY_FUNCTION__ (hash-filtered: 0 d_src reads for 99.9% of idents!)
        constexpr uint64_t H_FUNC   = fnv1a_cstr("__func__");
        constexpr uint64_t H_FN     = fnv1a_cstr("__FUNCTION__");
        constexpr uint64_t H_PFN    = fnv1a_cstr("__PRETTY_FUNCTION__");
        if ((h == H_FUNC && nl == 8 && dev_streq_cstr(nm, 8, "__func__")) ||
            (h == H_FN && nl == 12 && dev_streq_cstr(nm, 12, "__FUNCTION__")) ||
            (h == H_PFN && nl == 19 && dev_streq_cstr(nm, 19, "__PRETTY_FUNCTION__"))) {
            cur.pos++;
            const SymRec& fs = env->syms[func_sym_id];
            const char* fnm_p = tu_str_ptr(*env, cur.ts->d_src, fs.name_off);
            uint32_t roff = tu_alloc_rodata(*env, fs.name_len + 1, 1);
            for (uint32_t i = 0; i < fs.name_len && roff + i < env->rodata_cap; i++)
                env->rodata[roff + i] = (uint8_t)fnm_p[i];
            if (roff + fs.name_len < env->rodata_cap) env->rodata[roff + fs.name_len] = 0;
            a.lea_rip_reloc(RAX, roff, 0, REL_RODATA);
            return {tu_make_array(*env, TID_I8, fs.name_len + 1, true), true, 0, 0, 0, 0, 1u, LVF_NONE, id_tok};
        }
        cur.pos++;

        int32_t li = find_local(h, nm, nl);
        if (li >= 0) {
            const LocalVar& lv = sc->locals[li];
            uint8_t lcm = sc->local_const_mask[li] & 0x3Fu;
            uint8_t lfl = sc->local_flags[li];
            if (lv.kind == 3) { // local enumval
                a.mov_ri64(RAX, (uint64_t)lv.enum_val);
                return {lv.type_id ? lv.type_id : TID_I32, false, 0, 0, 0, 0, 0, (lv.enum_val == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
            }
            if (lv.kind == 4) { // VLA
                a.mov_rm64(RAX, RBP, lv.rbp_off);
                int32_t stride_s = (lv.known_kind == 5) ? (int32_t)lv.enum_val : 0;
                return {lv.type_id, true, 0, 0, 0, stride_s, lcm, lfl, id_tok};
            }
            if (lv.kind == 1) { // static local
                emit_sym_addr(RAX, (uint32_t)lv.rbp_off);
                if (env->types[lv.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[lv.type_id]) && env->types[lv.type_id].kind != TY_VA_LIST) {
                    emit_load(lv.type_id, RAX, 0);
                }
                return {lv.type_id, true, 0, 0, 0, 0, lcm, lfl, id_tok};
            }
            // Stack local
            if (env->types[lv.type_id].kind == TY_ARRAY || ty_is_agg(env->types[lv.type_id]) || env->types[lv.type_id].kind == TY_VA_LIST) {
                uint32_t lsz = env->types[lv.type_id].size ? env->types[lv.type_id].size : 8;
                a.lea(RAX, RBP, lv.rbp_off, lsz);
            } else {
                emit_load(lv.type_id, RBP, lv.rbp_off);
            }
            return {lv.type_id, true, 0, 0, 0, 0, lcm, lfl, id_tok};
        }

        uint64_t pt_sym0 = prof ? clock64() : 0ULL;
        int32_t sid = find_global_sym_cached(h, nm, nl);
        if (prof) { prof->clk_sym += (clock64() - pt_sym0); prof->cnt_sym++; }
        if (sid >= 0) {
            const SymRec& sr = env->syms[sid];
            if (sr.kind == SYM_ENUMVAL) {
                a.mov_ri64(RAX, (uint64_t)sr.val);
                return {TID_I32, false, 0, 0, 0, 0, 0, (sr.val == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
            }
            if (sr.kind == SYM_FUNC) {
                // Direct call fast-path if followed immediately by '('!
                if (cur.kind() == TK_LPAREN) {
                    return gen_call(sr.type_id, sid, depth + 1, id_tok);
                }
                emit_sym_addr(RAX, (uint32_t)sid);
                return {sr.type_id, false, 0, 0};
            }
            // Global register variable (e.g. `register unsigned long current_stack_pointer asm("rsp");`)
            if (sr.section == SEC_REGVAR) {
                uint8_t rr = RSP;
                if (sr.asm_name_len > 0) {
                    const char* rn = tu_str_ptr(*env, cur.src, sr.asm_name_off);
                    uint32_t rl = sr.asm_name_len;
                    if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                    if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                    else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                    else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx")) rr = RBX;
                }
                a.mov_rr64(RAX, rr);
                return {sr.type_id, false, 0, 0};
            }
            // Global variable
            emit_sym_addr(RAX, (uint32_t)sid);
            if (env->types[sr.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[sr.type_id]) && env->types[sr.type_id].kind != TY_VA_LIST) {
                emit_load(sr.type_id, RAX, 0);
            }
            uint8_t gcm = sr.const_mask & 0x3Fu;
            if (gcm == 0u && sr.section == SEC_RODATA) gcm = 1u;
            return {sr.type_id, true, 0, 0, 0, 0, gcm, LVF_NONE, id_tok};
        }

        // Implicit external function call (rejected in strict C99, allowed in legacy GNU/C89)
        if (cur.kind() == TK_LPAREN) {
            if (tu_is_strict_c99(*env)) {
                emit_err_slice_at(id_tok, "implicit declaration of function '", nm, nl, "' is invalid in C99");
            }
            SymRec sr{};
            sr.name_hash = h; sr.name_off = tag_cur_off(cur.ts->d_off[cur.pos - 1]); sr.name_len = nl;
            TypeRec ft{}; ft.kind = TY_FUNC; ft.base = TID_I32; ft.is_complete = 1; ft.size = 8; ft.align = 8;
            sr.type_id = tu_alloc_type(*env, ft);
            sr.kind = SYM_FUNC; sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
            sid = tu_add_sym(*env, env->sym_hash, sr);
            return gen_call(sr.type_id, sid, depth + 1, id_tok);
        }
        emit_err_slice_at(id_tok, "use of undeclared identifier '", nm, nl, "'");
        a.mov_ri64(RAX, 0);
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_LPAREN) {
        // GNU statement expression `({ ... })` (cold -> __noinline__!)
        if (cur.kind(1) == TK_LBRACE) return gen_primary_stmt_expr(depth);
        // Compound literal `(Type){ ... }`: O(1) pre-filter via d_match so 99.99% of `(` skip is_type_start!
        uint32_t rp_m = cur.ts->d_match ? __ldg(cur.ts->d_match + cur.pos) : UINT32_MAX;
        if (rp_m == UINT32_MAX || (rp_m + 1 < cur.end && __ldg(cur.kinds + rp_m + 1) == TK_LBRACE)) {
            ExprVal clv{};
            if (try_gen_primary_complit(depth, clv)) return clv;
        }
        // O(1) Memo shortcut for pure compile-time boolean parenthesized expressions (e.g. Linux REQUIRED_MASK_BIT_SET!)
        if (rp_m != UINT32_MAX && rp_m < cur.end && rp_m > cur.pos + 16u) {
            const ConstMemoEntry& m1 = sc->const_memo[memo_idx(cur.pos, rp_m + 1u)];
            if (m1.epoch == const_memo_epoch && m1.s == cur.pos && m1.e == rp_m + 1u &&
                m1.status == 1u && m1.is_bool_expr == 1u) {
                a.mov_ri32(RAX, (uint32_t)m1.val);
                cur.pos = rp_m + 1u;
                return {TID_I32, false, 0, 0};
            }
            const ConstMemoEntry& m2 = sc->const_memo[memo_idx(cur.pos + 1u, rp_m)];
            if (m2.epoch == const_memo_epoch && m2.s == cur.pos + 1u && m2.e == rp_m &&
                m2.status == 1u && m2.is_bool_expr == 1u) {
                a.mov_ri32(RAX, (uint32_t)m2.val);
                cur.pos = rp_m + 1u;
                return {TID_I32, false, 0, 0};
            }
        }
        // Peel redundant nested parentheses `((((expr))))` in 0 recursive calls
        uint32_t peeled = 1;
        cur.pos++;
        if (cur.ts->d_match && rp_m != UINT32_MAX) {
            uint32_t cur_rp = rp_m;
            while (cur.kind() == TK_LPAREN && cur.kind(1) != TK_LBRACE) {
                uint32_t inner_rp = __ldg(cur.ts->d_match + cur.pos);
                if (inner_rp + 1 == cur_rp) {
                    cur.pos++;
                    cur_rp = inner_rp;
                    peeled++;
                } else break;
            }
        }
        // Zero-recursion fast-path for parenthesized integer literal `(28)`!
        if (cur.kind() == TK_INT && cur.kind(1) == TK_RPAREN) {
            uint64_t val = cur.tok_val();
            uint16_t fl  = cur.tok_flags();
            uint32_t tid = TID_I32;
            bool is_u = (fl & TF_UNSIGNED) != 0;
            bool is_l = (fl & (TF_LONG | TF_LLONG)) != 0;
            if (is_l) tid = (is_u || val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64;
            else if (is_u) tid = (val > 0xFFFFFFFFULL) ? TID_U64 : TID_U32;
            else if (val > 0x7FFFFFFFULL) tid = (val > 0xFFFFFFFFULL || !(fl & TF_HEX)) ? ((val > 0x7FFFFFFFFFFFFFFFULL) ? TID_U64 : TID_I64) : TID_U32;
            if ((tid == TID_I32 || tid == TID_U32) && val <= 0xFFFFFFFFULL) a.mov_ri32(RAX, (uint32_t)val);
            else a.mov_ri64(RAX, val);
            cur.pos += 1 + peeled;
            return {tid, false, 0, 0, 0, 0, 0, (val == 0ULL) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
        }
        ExprVal v = gen_expr(depth + 1);
        for (uint32_t pi = 0; pi < peeled; pi++) expect_tok(TK_RPAREN, "expected ')' before token");
        return v;
    }

    // Cold compiler builtins -> separated into __noinline__ helper so gen_primary fits in L1 I-cache!
    return gen_primary_builtin(k, depth);
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_postfix(int depth) {
    // Arch E Fast-Path: direct stack-local scalar `i++` / `i--` (ZERO IR_LEA, ZERO PUSH/POP -> unblocks RegAlloc!)
    if (cur.kind() == TK_IDENT && (cur.kind(1) == TK_INC || cur.kind(1) == TK_DEC)) {
        uint8_t k2_peek = cur.kind(2);
        int32_t li = find_local(cur.tok_val(), cur.tok_str(), cur.tok_len());
        if (li >= 0 && sc->locals[li].kind == 0 && (sc->local_const_mask[li] & 1u) == 0u &&
            k2_peek != TK_LBRACK && k2_peek != TK_DOT && k2_peek != TK_ARROW && k2_peek != TK_LPAREN) {
            uint32_t ltid = sc->locals[li].type_id;
            const TypeRec& lt = env->types[ltid];
            if (!lt.is_atomic && lt.kind != TY_NULLPTR &&
                !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                if (lt.kind == TY_PTR) check_ptr_arith_pointee(ltid, cur.pos + 1u);
                if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                bool is_inc = (cur.kind(1) == TK_INC);
                int32_t slot = sc->locals[li].rbp_off;
                cur.pos += 2;
                emit_load(ltid, RBP, slot);
                a.mov_rr64(R11, RAX); // preserve old value in R11 (no stack push/pop!)
                int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                if (!is_inc) step = -step;
                a.add_ri64(RAX, (int32_t)step);
                emit_cast(TID_I64, ltid);
                emit_store(ltid, RBP, slot);
                a.mov_rr64(RAX, R11); // return old value!
                return {ltid, false, 0, 0, 0, 0, (uint8_t)(sc->local_const_mask[li] & ~1u & 0x3Fu), 0, UINT32_MAX};
            }
        }
    }

    uint32_t save_pos = cur.pos;
    uint32_t save_code = a.pos;
    uint32_t save_rel = a.num_relocs;

    ExprVal v = gen_primary(depth);

    while (cur.pos < cur.end) {
        uint8_t k = cur.kind();
        if (k == TK_LBRACK) {
            uint32_t lb_tok = cur.pos;
            cur.pos++;
            if (v.vla_stride_slot != 0) {
                // 2D VLA outer subscript `M[i]` -> `base + i * runtime_row_stride`, returns row pointer!
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                expect_tok(TK_RBRACK, "expected ']' before token");
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                a.mov_rm64(RCX, RBP, v.vla_stride_slot);
                a.imul_rr64(RAX, RCX);
                a.pop(RCX);
                a.add_rr64(RAX, RCX);
                v = {v.type_id, false, 0, 0, 0, 0, v.const_mask, 0, lb_tok};
                continue;
            }
            bool was_ptr = (env->types[v.type_id].kind == TY_PTR);
            uint32_t ptid = ty_decay(*env, v.type_id);
            uint32_t elem_tid = (env->types[ptid].kind == TY_PTR) ? env->types[ptid].base : TID_I8;
            uint8_t new_as = was_ptr ? env->types[elem_tid].addr_space : (v.addr_space ? v.addr_space : env->types[elem_tid].addr_space);
            bool bt_is_ptr = (env->types[v.type_id].kind == TY_PTR || env->types[v.type_id].kind == TY_ARRAY);
            uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
            bool fast_idx = false;
            if (bt_is_ptr) {
                uint32_t in_next = 0, in_tid = 0;
                int64_t  in_val = 0;
                int32_t  in_slot = 0;
                uint32_t esz = env->types[elem_tid].size;
                if (try_peek_imm_leaf(in_next, in_val, in_tid) && in_next < cur.end && __ldg(cur.kinds + in_next) == TK_RBRACK) {
                    int64_t off = in_val * (int64_t)(esz ? esz : 1u);
                    if (off >= -2147483648LL && off <= 2147483647LL) {
                        check_ptr_arith_pointee(ptid, lb_tok);
                        if (off != 0) a.add_ri64(RAX, (int32_t)off);
                        cur.pos = in_next + 1u;
                        fast_idx = true;
                    }
                } else if (try_peek_local_scalar_leaf(in_next, in_slot, in_tid) &&
                           in_next < cur.end && __ldg(cur.kinds + in_next) == TK_RBRACK &&
                           ty_is_int(env->types[in_tid])) {
                    check_ptr_arith_pointee(ptid, lb_tok);
                    a.mov_rr64(RCX, RAX);
                    emit_load(in_tid, RBP, in_slot);
                    if (cf_opt_level(env->compile_flags) >= 2u && (esz == 1u || esz == 2u || esz == 4u || esz == 8u)) {
                        uint8_t sc_sh = (esz == 8u) ? 3u : ((esz == 4u) ? 2u : ((esz == 2u) ? 1u : 0u));
                        a.lea_sib(RAX, RCX, RAX, sc_sh, 0);
                    } else {
                        if (esz > 1u) {
                            if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                                a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                            else
                                a.imul_rri64(RAX, RAX, (int32_t)esz);
                        }
                        a.add_rr64(RAX, RCX);
                    }
                    cur.pos = in_next + 1u;
                    fast_idx = true;
                }
            }
            if (!fast_idx) {
                a.push(RAX);
                ExprVal iv = gen_expr(depth + 1);
                expect_tok(TK_RBRACK, "expected ']' before token");
                bool iv_is_ptr = (env->types[iv.type_id].kind == TY_PTR || env->types[iv.type_id].kind == TY_ARRAY);
                if (!bt_is_ptr && !iv_is_ptr) {
                    emit_err_at(lb_tok, "subscripted value is neither array nor pointer");
                } else if (bt_is_ptr && !ty_is_int(env->types[iv.type_id])) {
                    emit_err_at(lb_tok, "array subscript is not an integer");
                } else if (iv_is_ptr && !ty_is_int(env->types[v.type_id])) {
                    emit_err_at(lb_tok, "array subscript is not an integer");
                } else {
                    check_ptr_arith_pointee(bt_is_ptr ? ptid : ty_decay(*env, iv.type_id), lb_tok);
                }
                dcm = bt_is_ptr ? decay_const_mask(v.type_id, v.const_mask)
                                : decay_const_mask(iv.type_id, iv.const_mask);
                if (ty_is_float(env->types[iv.type_id])) emit_cast(iv.type_id, TID_I64);
                // Handle reversed `idx[ptr]` too!
                if (!bt_is_ptr && iv_is_ptr) {
                    uint32_t dt = ty_decay(*env, iv.type_id);
                    elem_tid = env->types[dt].base;
                    new_as = env->types[elem_tid].addr_space;
                    uint32_t esz = env->types[elem_tid].size;
                    a.pop(RCX);
                    if (esz > 1) a.imul_rri64(RCX, RCX, (int32_t)esz);
                    a.add_rr64(RAX, RCX);
                } else {
                    uint32_t esz = env->types[elem_tid].size;
                    a.pop(RCX);
                    if (cf_opt_level(env->compile_flags) >= 2u && (esz == 1u || esz == 2u || esz == 4u || esz == 8u)) {
                        uint8_t sc_sh = (esz == 8u) ? 3u : ((esz == 4u) ? 2u : ((esz == 2u) ? 1u : 0u));
                        a.lea_sib(RAX, RCX, RAX, sc_sh, 0);
                    } else {
                        if (esz > 1u) {
                            if (cf_opt_level(env->compile_flags) >= 2u && (esz & (esz - 1u)) == 0u)
                                a.shl_i64(RAX, (uint8_t)(__ffs((int)esz) - 1));
                            else
                                a.imul_rri64(RAX, RAX, (int32_t)esz);
                        }
                        a.add_rr64(RAX, RCX);
                    }
                }
            }
            if (env->types[elem_tid].kind != TY_ARRAY && !ty_is_agg(env->types[elem_tid])) {
                emit_load(elem_tid, RAX, 0, new_as);
            }
            v = {elem_tid, true, 0, 0, new_as, 0, (uint8_t)((dcm >> 1) & 0x3Fu), LVF_DEREF, lb_tok};
        } else if (k == TK_DOT || k == TK_ARROW) {
            bool is_arrow = (k == TK_ARROW);
            uint32_t op_tok = cur.pos;
            cur.pos++;
            uint8_t new_as = v.addr_space;
            uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
            bool base_ok = true;
            if (is_arrow) {
                uint32_t dt = ty_decay(*env, v.type_id);
                if (env->types[dt].kind != TY_PTR ||
                    (env->types[env->types[dt].base].kind != TY_STRUCT && env->types[env->types[dt].base].kind != TY_UNION)) {
                    emit_err_at(op_tok, "invalid type argument of '->' (member reference type is not a pointer to struct/union)");
                    base_ok = false;
                } else {
                    v.type_id = env->types[dt].base;
                }
                new_as = env->types[v.type_id].addr_space;
            } else {
                if (env->types[v.type_id].kind != TY_STRUCT && env->types[v.type_id].kind != TY_UNION) {
                    emit_err_at(op_tok, "request for member in something not a structure or union");
                    base_ok = false;
                }
            }
            FieldRec f{}; uint32_t ex = 0;
            uint32_t field_tok = cur.pos;
            if (cur.kind() == TK_IDENT) {
                bool found = find_field_cached(v.type_id, cur.tok_val(), cur.tok_str(), cur.tok_len(), f, ex);
                if (!found && base_ok) {
                    emit_err_slice_at(field_tok, "struct/union has no member named '", cur.tok_str(), cur.tok_len(), "'");
                }
                cur.pos++;
            } else {
                emit_err_at(op_tok, "expected identifier after '.' or '->'");
            }
            uint32_t off = f.offset + ex;
            if (!new_as) new_as = env->types[f.type_id].addr_space;
            bool is_scalar_fld = (env->types[f.type_id].kind != TY_ARRAY && !ty_is_agg(env->types[f.type_id]));
            uint8_t next_k = cur.kind();
            bool will_mut_fld = (next_k == TK_INC || next_k == TK_DEC ||
                                 (next_k >= TK_ASSIGN && next_k <= TK_OR_ASSIGN));
            if (is_arrow && base_ok && is_scalar_fld && f.bit_width == 0 && !new_as &&
                !will_mut_fld && off <= 0x7FFFFFFFu) {
                emit_load(f.type_id, RAX, (int32_t)off, 0);
                const TypeRec& st_tr = env->types[v.type_id];
                const TypeRec& fl_tr = env->types[f.type_id];
                if (st_tr.kind == TY_STRUCT && st_tr.size > 0u && st_tr.size <= 64u &&
                    fl_tr.size > 0u && off + fl_tr.size <= st_tr.size &&
                    !a.overflow && a.pos > 0u && a.pos <= a.cap) {
                    a.ops[a.pos - 1u].aux = st_tr.size;
                }
            } else {
                if (off > 0) a.add_ri64(RAX, (int32_t)off);
                if (is_scalar_fld) {
                    if (f.bit_width > 0) emit_bitfield_load_mem(f.type_id, RAX, 0, f.bit_offset, f.bit_width, new_as);
                    else emit_load(f.type_id, RAX, 0, new_as);
                }
            }
            uint32_t f_res_tid = (f.bit_width > 0) ? bitfield_promoted_tid(f.type_id, f.bit_width) : f.type_id;
            uint8_t obj_c = is_arrow ? ((dcm >> 1) & 1u) : (v.const_mask & 1u);
            uint8_t res_cm = (uint8_t)(obj_c | (f.const_mask & 0x3Fu));
            last_member_tok = field_tok;
            v = {f_res_tid, is_arrow ? true : (bool)v.is_lval, f.bit_offset, f.bit_width, new_as, 0, res_cm, LVF_MEMBER, field_tok};
        } else if (k == TK_LPAREN) {
            // Indirect call (function pointer or computed callee in RAX)
            uint32_t lp_tok = cur.pos;
            uint32_t ftid = v.type_id;
            bool valid_callee = false;
            if (env->types[ftid].kind == TY_FUNC) {
                valid_callee = true;
            } else if (env->types[ftid].kind == TY_PTR && env->types[env->types[ftid].base].kind == TY_FUNC) {
                ftid = env->types[ftid].base;
                valid_callee = true;
            }
            if (!valid_callee) {
                emit_err_at(lp_tok, "called object type is not a function or function pointer");
            }
            a.push(RAX);
            v = gen_call(ftid, -1, depth + 1, lp_tok);
        } else if (k == TK_INC || k == TK_DEC) {
            bool is_inc = (k == TK_INC);
            uint32_t op_tok = cur.pos;
            ExprVal lv = v;
            const TypeRec& vt_inc = env->types[v.type_id];
            if (!v.is_lval) {
                emit_err_at(op_tok, "lvalue required as increment operand");
                cur.pos++;
                break;
            }
            if (vt_inc.kind == TY_NULLPTR) {
                emit_err_at(op_tok, "invalid operand of type 'nullptr_t' to increment/decrement");
                cur.pos++;
                break;
            }
            if (vt_inc.kind == TY_ARRAY ||
                (!ty_is_scalar(vt_inc) && vt_inc.kind != TY_I128 && vt_inc.kind != TY_U128)) {
                emit_err_at(op_tok, "lvalue required as increment operand (cannot increment array or non-scalar type)");
                cur.pos++;
                break;
            }
            check_readonly_lval(v, op_tok);
            if (vt_inc.kind == TY_PTR) check_ptr_arith_pointee(v.type_id, op_tok);
            bool popped_addr = (v.is_lval && v.bit_width == 0 &&
                                !ty_is_agg(vt_inc) && vt_inc.kind != TY_ARRAY &&
                                vt_inc.kind != TY_VA_LIST && vt_inc.kind != TY_FUNC &&
                                a.try_pop_rax_load(save_code));
            if (!popped_addr) {
                // Fallback: re-evaluate lvalue address cleanly by rewinding to save_pos!
                cur.pos = save_pos;
                a.pos = save_code;
                a.num_relocs = save_rel;
                diag_suppress++;
                lv = gen_addr(depth + 1);
                diag_suppress--;
            }
            cur.pos++; // consume ++/--
            if (env->types[lv.type_id].is_atomic && lv.bit_width == 0) {
                a.mov_rr64(RCX, RAX);
                int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                if (!is_inc) step = -step;
                uint32_t res_t = emit_atomic_rmw(is_inc ? TK_PLUS : TK_MINUS, lv.type_id, TID_I64, true, step);
                v = {res_t, false, 0, 0};
                break;
            }
            a.push(RAX); // save lvalue address
            if (env->types[lv.type_id].kind == TY_I128 || env->types[lv.type_id].kind == TY_U128) {
                int32_t old_s = alloc_stack(16, 16);
                a.mov_rm64(R8, RAX, 0);
                a.mov_rm64(R9, RAX, 8);
                a.mov_mr64(RBP, old_s, R8);
                a.mov_mr64(RBP, old_s + 8, R9);
                if (is_inc) { a.add_ri64(R8, 1); a.setcc(CC_B, RCX); a.add_rr64(R9, RCX); }
                else { a.sub_ri64(R8, 1); a.setcc(CC_B, RCX); a.sub_rr64(R9, RCX); }
                a.pop(RCX);
                a.mov_mr64(RCX, 0, R8);
                a.mov_mr64(RCX, 8, R9);
                a.lea(RAX, RBP, old_s, 16);
            } else if (ty_is_float(env->types[lv.type_id])) {
                emit_load(lv.type_id, RAX, 0);
                a.movsd_rr(XMM2, XMM0); // old value
                emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32); // 1.0 in XMM0
                if (env->types[lv.type_id].kind == TY_F32) {
                    a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                    if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
                } else {
                    a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                    if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
                }
                a.pop(RCX);
                emit_store(lv.type_id, RCX, 0);
                a.movsd_rr(XMM0, XMM2); // return OLD value!
            } else {
                if (lv.bit_width > 0) emit_bitfield_load_mem(lv.type_id, RAX, 0, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_load(lv.type_id, RAX, 0, lv.addr_space);
                a.mov_rr64(R11, RAX); // save OLD value
                int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
                if (!is_inc) step = -step;
                a.add_ri64(RAX, (int32_t)step);
                a.pop(RCX); // lvalue addr
                a.push(R11);
                if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
                else emit_store(lv.type_id, RCX, 0, lv.addr_space);
                a.pop(RAX); // return OLD value!
            }
            v = {lv.bit_width > 0 ? bitfield_promoted_tid(lv.type_id, lv.bit_width) : lv.type_id, false, 0, 0};
            break;
        } else {
            break;
        }
    }
    return v;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ ExprVal FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_unary(int depth) {
    if (depth > 256) return {TID_I32, false, 0, 0};
    uint8_t k = cur.kind();
    if (k == TK_EXTENSION) { cur.pos++; return gen_unary(depth); }

    // Cast `(Type)unary` vs compound literal `(Type){...}` vs grouped expr `(expr)`
    if (k == TK_LPAREN) {
        uint8_t k1 = cur.kind(1);
        bool maybe_type = false;
        if (k1 == TK_IDENT) {
            // Fast local check: if `k1` is a local variable/enum (not typedef), it's NEVER a cast -> skip global tu_find_sym!
            int32_t li = find_local(cur.tok_val(1), cur.tok_str(1), cur.tok_len(1));
            maybe_type = (li < 0 || sc->locals[li].kind == 2);
        } else if (k1 != TK_LPAREN && k1 != TK_LBRACE && k1 != TK_INT && k1 != TK_CHAR && k1 != TK_FLOAT &&
                   k1 != TK_STR && k1 != TK_MINUS && k1 != TK_PLUS && k1 != TK_TILDE && k1 != TK_BANG &&
                   k1 != TK_STAR && k1 != TK_AMP && k1 != TK_INC && k1 != TK_DEC && k1 != TK_SIZEOF) {
            maybe_type = true;
        }
        if (maybe_type) {
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt_u = get_ltabs();
            uint8_t pk0 = probe.kind();
            if (pk0 == TK_ATOMIC || pk0 == TK_TYPEOF_UNQUAL || is_type_start(probe, *env, &lt_u)) {
                uint32_t save = cur.pos;
                uint8_t cast_cm_p = 0u;
                uint32_t tid = parse_local_type_name(probe, 0, &lt_u, &cast_cm_p);
                cur.pos = probe.pos;
                if (cur.kind() == TK_RPAREN) {
                    uint32_t rp_tok = cur.pos;
                    cur.pos++;
                    if (cur.kind() == TK_LBRACE) {
                        // Compound literal -> handle in gen_postfix!
                        cur.pos = save;
                        return gen_postfix(depth + 1);
                    }
                    uint8_t base_td_cm = find_typedef_const_mask(save + 1u, rp_tok);
                    uint8_t cast_cm = (pk0 == TK_TYPEOF_UNQUAL) ? cast_cm_p : compute_decl_const_mask(cur.kinds, save + 1u, rp_tok, base_td_cm);
                    uint32_t prev_disc = discard_call_tok;
                    if (env->types[tid].kind == TY_VOID && cur.ts->d_match &&
                        (cur.kind() == TK_IDENT || cur.kind() == TK_BUILTIN_MEMCPY || cur.kind() == TK_BUILTIN_MEMSET) &&
                        cur.kind(1) == TK_LPAREN) {
                        uint32_t mrp = __ldg(cur.ts->d_match + cur.pos + 1u);
                        if (mrp != UINT32_MAX && mrp < cur.end) {
                            uint8_t ak = (mrp + 1u < cur.end) ? __ldg(cur.kinds + mrp + 1u) : TK_EOF;
                            if (ak != TK_LBRACK && ak != TK_DOT && ak != TK_ARROW && ak != TK_LPAREN && ak != TK_INC && ak != TK_DEC) {
                                discard_call_tok = cur.pos;
                            }
                        }
                    }
                    uint32_t cast_un_ir_s = a.pos;
                    ExprVal v = gen_unary(depth + 1);
                    discard_call_tok = prev_disc;
                    uint32_t from = ty_decay(*env, v.type_id);
                    const TypeRec& dst_t = env->types[tid];
                    const TypeRec& src_t = env->types[from];
                    if (dst_t.kind != TY_VOID) {
                        if (src_t.kind == TY_NULLPTR && dst_t.kind != TY_BOOL && dst_t.kind != TY_PTR && dst_t.kind != TY_NULLPTR) {
                            emit_err_at(save, "incompatible types: cannot convert 'nullptr_t' to integer/arithmetic type");
                        } else if (dst_t.kind == TY_NULLPTR && src_t.kind != TY_NULLPTR && (v.lval_flags & LVF_NULL_CONST) == 0u) {
                            emit_err_at(save, "cannot convert non-null expression to 'nullptr_t'");
                        }
                        bool allow_gnu_agg_cast = !tu_is_pedantic_err(*env) &&
                            ((dst_t.kind == TY_STRUCT && src_t.kind == TY_STRUCT && tid == from) ||
                             dst_t.kind == TY_UNION);
                        if (!allow_gnu_agg_cast) {
                            if (dst_t.kind == TY_STRUCT || dst_t.kind == TY_UNION ||
                                (!ty_is_scalar(dst_t) && dst_t.kind != TY_I128 && dst_t.kind != TY_U128)) {
                                emit_err_at(save, "conversion to non-scalar type requested");
                            } else if (!ty_is_scalar(src_t) && src_t.kind != TY_I128 && src_t.kind != TY_U128) {
                                emit_err_at(save, "used non-scalar type where arithmetic or pointer type is required");
                            }
                        }
                    }
                    uint8_t lf = 0u;
                    if ((v.lval_flags & LVF_NULL_CONST) &&
                        (ty_is_int(dst_t) || dst_t.kind == TY_NULLPTR || (dst_t.kind == TY_PTR && dst_t.base == TID_VOID))) {
                        lf = LVF_NULL_CONST;
                    }
                    uint32_t res_tid = tu_strip_atomic(*env, tid);
                    if constexpr (!KERNEL_MODEL) {
                        if (cf_opt_level(env->compile_flags) >= 2u &&
                            (src_t.kind == TY_I128 || src_t.kind == TY_U128) && ty_is_int(dst_t) && dst_t.kind != TY_BOOL &&
                            (fc_opt_arith::try_fold_i128_shr_to_scalar(a, cast_un_ir_s, src_t.kind == TY_U128) ||
                             fc_opt_arith::try_fold_i128_lea_load(a, cast_un_ir_s, 0))) {
                            emit_cast((src_t.kind == TY_U128) ? TID_U64 : TID_I64, res_tid);
                        } else {
                            emit_cast(from, res_tid);
                        }
                    } else {
                        emit_cast(from, res_tid);
                    }
                    return {res_tid, false, 0, 0, 0, 0, cast_cm, lf, UINT32_MAX};
                }
                cur.pos = save;
            }
        }
    }

    if (k == TK_SIZEOF || k == TK_ALIGNOF) {
        bool is_al = (k == TK_ALIGNOF);
        uint32_t sz_tok = cur.pos;
        cur.pos++;
        auto check_sizeof_tid = [&](uint32_t chk_tid) {
            if (chk_tid >= env->max_types) return;
            const TypeRec& st = env->types[chk_tid];
            if (st.kind == TY_VOID || st.kind == TY_FUNC) {
                if (tu_is_pedantic_err(*env)) {
                    emit_err_at(sz_tok, "invalid application of 'sizeof' to a void type");
                }
            } else if (!st.is_complete) {
                if (!(is_al && st.kind == TY_ARRAY && st.base < env->max_types && env->types[st.base].is_complete)) {
                    emit_err_at(sz_tok, "invalid application of 'sizeof' to incomplete type");
                }
            }
        };
        // Dynamic `sizeof(vla_typedef)` or `sizeof(vla_var)` / `sizeof vla_var` (C99 §6.5.3.4p2)
        if (!is_al) {
            uint32_t idp = UINT32_MAX, endp = UINT32_MAX;
            if (cur.kind() == TK_LPAREN && cur.kind(1) == TK_IDENT && cur.kind(2) == TK_RPAREN) {
                idp = cur.pos + 1u; endp = cur.pos + 3u;
            } else if (cur.kind() == TK_IDENT) {
                idp = cur.pos; endp = cur.pos + 1u;
            }
            if (idp != UINT32_MAX) {
                int32_t li = find_local(__ldg(cur.vals + idp), cur.src + __ldg(cur.offs + idp), __ldg(cur.lens + idp));
                if (li >= 0) {
                    const LocalVar& lv = sc->locals[li];
                    if (lv.kind == 2 && lv.rbp_off != 0) {
                        a.mov_rm64(RAX, RBP, lv.rbp_off);
                        cur.pos = endp;
                        return {TID_U64, false, 0, 0};
                    }
                    if (lv.kind == 4 && lv.known_sym_id != 0) {
                        a.mov_rm64(RAX, RBP, lv.known_sym_id);
                        cur.pos = endp;
                        return {TID_U64, false, 0, 0};
                    }
                }
            }
        }
        uint32_t tid = TID_I32;
        if (cur.kind() == TK_LPAREN) {
            TokCursor probe{cur.ts, cur.pos + 1, cur.end};
            LocalTypedefTable lt_s = get_ltabs();
            uint8_t spk = probe.kind();
            if (spk == TK_ATOMIC || spk == TK_TYPEOF_UNQUAL || is_type_start(probe, *env, &lt_s)) {
                uint32_t save = cur.pos;
                tid = parse_local_type_name(probe, 0, &lt_s);
                cur.pos = probe.pos;
                if (cur.kind() == TK_RPAREN) {
                    cur.pos++;
                    check_sizeof_tid(tid);
                    uint32_t sz_val = is_al ? env->types[tid].align
                                            : ((env->types[tid].kind == TY_VOID) ? 1u : env->types[tid].size);
                    a.mov_ri64(RAX, sz_val);
                    return {TID_U64, false, 0, 0};
                }
                cur.pos = save;
            }
        }
        // sizeof(expr): parse expression for its type WITHOUT emitting code!
        uint32_t save_code = a.pos;
        uint32_t save_rel  = a.num_relocs;
        ExprVal v = gen_unary(depth + 1);
        a.pos = save_code;
        a.num_relocs = save_rel;
        tid = v.type_id;
        check_sizeof_tid(tid);
        uint32_t sz_val = is_al ? env->types[tid].align
                                : ((env->types[tid].kind == TY_VOID) ? 1u : env->types[tid].size);
        a.mov_ri64(RAX, sz_val);
        return {TID_U64, false, 0, 0};
    }

    if (k == TK_LAND && cur.kind(1) == TK_IDENT) {
        // GNU C computed goto label address `&&label`!
        cur.pos++;
        uint32_t lea_ir = a.pos;
        a.lea(RAX, 255, (int32_t)UINT32_MAX);
        if (num_gotos < FC_MAX_GOTOS) {
            uint64_t lh = cur.tok_val();
            uint32_t lo_raw = cur.tok_off(), ll = cur.tok_len();
            uint32_t lbl_sid = resolve_label_scope_id(lh, cur.src + lo_raw, ll);
            sc->gotos[num_gotos++] = {lh, tag_cur_off(lo_raw), ll, lea_ir, lbl_sid};
        }
        cur.pos++;
        return {TID_VOIDPTR, false, 0, 0};
    }
    if (k == TK_AMP) {
        uint32_t amp_tok = cur.pos;
        cur.pos++;
        ExprVal lv = gen_addr(depth + 1);
        if constexpr (!KERNEL_MODEL) {
            if (cf_opt_level(env->compile_flags) >= 2u && !a.overflow && a.pos > 0u && a.pos <= a.cap) {
                const IrOp& lo = a.ops[a.pos - 1u];
                if (lo.op == IR_LEA && lo.r2 == RBP && (lo.flags & 0x30u) == 0u) {
                    int32_t ld = (int32_t)(int64_t)lo.imm;
                    if (ld < 0 && -ld > escaped_frame_hwm && -ld < 24576) escaped_frame_hwm = -ld;
                }
            }
        }
        if (lv.bit_width > 0) {
            emit_err_at(amp_tok, "cannot take address of bit-field");
        } else if ((lv.lval_flags & LVF_REGISTER) != 0u) {
            emit_err_at(amp_tok, "address of register variable requested");
        } else if (!lv.is_lval) {
            emit_err_at(amp_tok, "lvalue required as unary '&' operand");
        }
        uint32_t ptid = lv.addr_space ? tu_make_ptr(*env, tu_make_addr_space(*env, lv.type_id, lv.addr_space))
                                      : tu_make_ptr(*env, lv.type_id);
        uint8_t ptr_cm = (uint8_t)((lv.const_mask << 1) & 0x3Fu);
        return {ptid, false, 0, 0, 0, 0, ptr_cm, 0, UINT32_MAX};
    }
    if (k == TK_STAR) {
        uint32_t star_tok = cur.pos;
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t pt = ty_decay(*env, v.type_id);
        uint8_t dcm = decay_const_mask(v.type_id, v.const_mask);
        if (env->types[pt].kind != TY_PTR) {
            emit_err_at(star_tok, "invalid type argument of unary '*' (indirection requires pointer operand)");
        }
        uint32_t elem = (env->types[pt].kind == TY_PTR) ? env->types[pt].base : TID_I8;
        uint8_t as = env->types[elem].addr_space;
        if (env->types[elem].kind != TY_ARRAY && !ty_is_agg(env->types[elem]) && env->types[elem].kind != TY_FUNC) {
            if (as == 0 && env->types[elem].kind != TY_VA_LIST && !a.overflow && a.pos > 0u && a.pos <= a.cap &&
                a.ops[a.pos - 1u].op == IR_LEA && a.ops[a.pos - 1u].r1 == RAX &&
                a.ops[a.pos - 1u].r2 == RBP && (a.ops[a.pos - 1u].flags & 0x31u) == 0u &&
                (int32_t)(int64_t)a.ops[a.pos - 1u].imm < 0 &&
                env->types[elem].size > 0u && env->types[elem].size == a.ops[a.pos - 1u].aux) {
                int32_t ldisp = (int32_t)(int64_t)a.ops[a.pos - 1u].imm;
                a.pos--;
                emit_load(elem, RBP, ldisp, 0);
            } else {
                emit_load(elem, RAX, 0, as);
            }
        }
        return {elem, true, 0, 0, as, 0, (uint8_t)((dcm >> 1) & 0x3Fu), LVF_DEREF, star_tok};
    }
    if (k == TK_PLUS) {
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t dt = ty_decay(*env, v.type_id);
        if (ty_is_int(env->types[dt])) { uint32_t pt = ty_int_promote(*env, dt); emit_cast(dt, pt); dt = pt; }
        return {dt, false, 0, 0};
    }
    if (k == TK_MINUS) {
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t dt = ty_decay(*env, v.type_id);
        if (env->types[dt].kind == TY_I128 || env->types[dt].kind == TY_U128) {
            a.mov_rm64(R8, RAX, 0);
            a.mov_rm64(R9, RAX, 8);
            a.xor_rr32(RAX, RAX);
            a.sub_rr64(RAX, R8);
            a.setcc(CC_B, RCX);
            a.xor_rr32(RDX, RDX);
            a.sub_rr64(RDX, R9);
            a.sub_rr64(RDX, RCX);
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, RAX);
            a.mov_mr64(RBP, s + 8, RDX);
            a.lea(RAX, RBP, s, 16);
            return {dt, false, 0, 0};
        }
        if (ty_is_float(env->types[dt])) {
            // IEEE-754 exact sign-bit flip (preserves -0.0 and -NaN, unlike `0.0 - x`!)
            a.movq_rx(RAX, XMM0);
            if (env->types[dt].kind == TY_F32) {
                a.xor_ri32(RAX, (int32_t)0x80000000u);
            } else {
                a.mov_ri64(RCX, 0x8000000000000000ULL);
                a.xor_rr64(RAX, RCX);
            }
            a.movq_xr(XMM0, RAX);
        } else {
            uint32_t pt = ty_int_promote(*env, dt);
            emit_cast(dt, pt);
            dt = pt;
            if (env->types[dt].size <= 4) { a.neg32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
            else a.neg64(RAX);
        }
        return {dt, false, 0, 0};
    }
    if (k == TK_TILDE) {
        uint32_t op_tok = cur.pos;
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t vt = ty_decay(*env, v.type_id);
        if (!ty_is_int(env->types[vt]) && env->types[vt].kind != TY_I128 && env->types[vt].kind != TY_U128) {
            emit_err_at(op_tok, "wrong type argument to bit-complement");
        }
        if (env->types[vt].kind == TY_I128 || env->types[vt].kind == TY_U128) {
            a.mov_rm64(R8, RAX, 0);
            a.mov_rm64(R9, RAX, 8);
            a.not64(R8);
            a.not64(R9);
            int32_t s = alloc_stack(16, 16);
            a.mov_mr64(RBP, s, R8);
            a.mov_mr64(RBP, s + 8, R9);
            a.lea(RAX, RBP, s, 16);
            return {vt, false, 0, 0};
        }
        uint32_t dt = ty_int_promote(*env, vt);
        emit_cast(v.type_id, dt);
        if (env->types[dt].size <= 4) { a.not32(RAX); if (!env->types[dt].is_unsigned) a.movsxd_rr(RAX, RAX); }
        else a.not64(RAX);
        return {dt, false, 0, 0};
    }
    if (k == TK_BANG) {
        uint32_t op_tok = cur.pos;
        cur.pos++;
        ExprVal v = gen_unary(depth + 1);
        uint32_t dt = ty_decay(*env, v.type_id);
        check_scalar_cond(dt, op_tok);
        if (env->types[dt].kind == TY_I128 || env->types[dt].kind == TY_U128) {
            a.mov_rm64(RCX, RAX, 8);
            a.mov_rm64(RAX, RAX, 0);
            a.or_rr64(RAX, RCX);
            a.test_rr64(RAX, RAX);
            a.setcc(CC_E, RAX);
            return {TID_I32, false, 0, 0};
        }
        if (ty_is_float(env->types[dt])) {
            a.pxor_xx(XMM1, XMM1);
            if (env->types[dt].kind == TY_F32) a.ucomiss(XMM0, XMM1);
            else a.ucomisd(XMM0, XMM1);
            a.setcc(CC_E, RAX);
            a.setcc(CC_NP, RCX);
            a.and_rr64(RAX, RCX);
        } else {
            a.test_rr64(RAX, RAX);
            a.setcc(CC_E, RAX);
        }
        return {TID_I32, false, 0, 0};
    }
    if (k == TK_INC || k == TK_DEC) {
        bool is_inc = (k == TK_INC);
        uint32_t op_tok = cur.pos;
        // Arch E Fast-Path: direct stack-local scalar `++i` / `--i` (ZERO IR_LEA, ZERO PUSH/POP!)
        if (cur.kind(1) == TK_IDENT) {
            uint8_t nk = cur.kind(2);
            if (nk != TK_LBRACK && nk != TK_DOT && nk != TK_ARROW && nk != TK_LPAREN) {
                uint32_t ip = cur.pos + 1;
                int32_t li = find_local(cur.ts->d_val[ip], cur.ts->d_src + cur.ts->d_off[ip], cur.ts->d_len[ip]);
                if (li >= 0 && sc->locals[li].kind == 0 && (sc->local_const_mask[li] & 1u) == 0u) {
                    uint32_t ltid = sc->locals[li].type_id;
                    const TypeRec& lt = env->types[ltid];
                    if (!lt.is_atomic && lt.kind != TY_NULLPTR &&
                        !ty_is_agg(lt) && lt.kind != TY_ARRAY && lt.kind != TY_VA_LIST &&
                        lt.kind != TY_FUNC && lt.kind != TY_VOID && !ty_is_float(lt)) {
                        if (lt.kind == TY_PTR) check_ptr_arith_pointee(ltid, op_tok);
                        if (sc->locals[li].known_kind == 1) { sc->locals[li].known_kind = 0; const_memo_epoch++; }
                        int32_t slot = sc->locals[li].rbp_off;
                        cur.pos += 2;
                        emit_load(ltid, RBP, slot);
                        int64_t step = (lt.kind == TY_PTR) ? (int64_t)(env->types[lt.base].size ? env->types[lt.base].size : 1) : 1;
                        if (!is_inc) step = -step;
                        a.add_ri64(RAX, (int32_t)step);
                        emit_cast(TID_I64, ltid);
                        emit_store(ltid, RBP, slot);
                        return {ltid, false, 0, 0};
                    }
                }
            }
        }
        cur.pos++;
        ExprVal lv = gen_addr(depth + 1);
        if (!lv.is_lval) {
            emit_err_at(op_tok, "lvalue required as increment operand");
            return {lv.type_id, false, 0, 0};
        }
        const TypeRec& lvt = env->types[lv.type_id];
        if (lvt.kind == TY_NULLPTR) {
            emit_err_at(op_tok, "invalid operand of type 'nullptr_t' to increment/decrement");
            return {lv.type_id, false, 0, 0};
        }
        if (lvt.kind == TY_ARRAY ||
            (!ty_is_scalar(lvt) && lvt.kind != TY_I128 && lvt.kind != TY_U128)) {
            emit_err_at(op_tok, "lvalue required as increment operand (cannot increment array or non-scalar type)");
            return {lv.type_id, false, 0, 0};
        }
        check_readonly_lval(lv, op_tok);
        if (lvt.kind == TY_PTR) check_ptr_arith_pointee(lv.type_id, op_tok);
        if (lvt.is_atomic && lv.bit_width == 0) {
            a.mov_rr64(RCX, RAX);
            int64_t step = (lvt.kind == TY_PTR) ? (int64_t)(env->types[lvt.base].size ? env->types[lvt.base].size : 1) : 1;
            if (!is_inc) step = -step;
            uint32_t res_t = emit_atomic_rmw(is_inc ? TK_PLUS : TK_MINUS, lv.type_id, TID_I64, false, step);
            return {res_t, false, 0, 0};
        }
        a.push(RAX);
        if (env->types[lv.type_id].kind == TY_I128 || env->types[lv.type_id].kind == TY_U128) {
            a.mov_rm64(R8, RAX, 0);
            a.mov_rm64(R9, RAX, 8);
            if (is_inc) { a.add_ri64(R8, 1); a.setcc(CC_B, RCX); a.add_rr64(R9, RCX); }
            else { a.sub_ri64(R8, 1); a.setcc(CC_B, RCX); a.sub_rr64(R9, RCX); }
            a.pop(RCX);
            a.mov_mr64(RCX, 0, R8);
            a.mov_mr64(RCX, 8, R9);
            a.mov_rr64(RAX, RCX);
        } else if (ty_is_float(env->types[lv.type_id])) {
            emit_load(lv.type_id, RAX, 0);
            a.movsd_rr(XMM2, XMM0);
            emit_float_imm(0x3FF0000000000000ULL, env->types[lv.type_id].kind == TY_F32);
            if (env->types[lv.type_id].kind == TY_F32) {
                a.movss_rr(XMM1, XMM0); a.movss_rr(XMM0, XMM2);
                if (is_inc) a.addss(XMM0, XMM1); else a.subss(XMM0, XMM1);
            } else {
                a.movsd_rr(XMM1, XMM0); a.movsd_rr(XMM0, XMM2);
                if (is_inc) a.addsd(XMM0, XMM1); else a.subsd(XMM0, XMM1);
            }
            a.pop(RCX);
            emit_store(lv.type_id, RCX, 0);
        } else {
            if (lv.bit_width > 0) emit_bitfield_load_mem(lv.type_id, RAX, 0, lv.bit_off, lv.bit_width, lv.addr_space);
            else emit_load(lv.type_id, RAX, 0, lv.addr_space);
            int64_t step = (env->types[lv.type_id].kind == TY_PTR) ? (int64_t)(env->types[env->types[lv.type_id].base].size ? env->types[env->types[lv.type_id].base].size : 1) : 1;
            if (!is_inc) step = -step;
            a.add_ri64(RAX, (int32_t)step);
            emit_cast(TID_I64, lv.type_id);
            a.pop(RCX);
            if (lv.bit_width > 0) emit_bitfield_store(lv.type_id, RCX, lv.bit_off, lv.bit_width, lv.addr_space);
            else emit_store(lv.type_id, RCX, 0, lv.addr_space);
        }
        return {lv.bit_width > 0 ? bitfield_promoted_tid(lv.type_id, lv.bit_width) : lv.type_id, false, 0, 0};
    }
    return gen_postfix(depth);
}

