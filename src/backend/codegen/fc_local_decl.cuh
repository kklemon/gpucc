#pragma once
// Included by backend/codegen/func_compiler.cuh (out-of-class template members)


// ---- Local Aggregate / Scalar / Designated Initializer Codegen ----
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::emit_zero_stack(int32_t rbp_off, uint32_t sz) {
    if (sz == 0) return;
    if (sz <= 32) {
        a.xor_rr32(RAX, RAX);
        uint32_t off = 0;
        while (off + 8 <= sz) { a.mov_mr64(RBP, rbp_off + (int32_t)off, RAX); off += 8; }
        while (off + 4 <= sz) { a.mov_mr32(RBP, rbp_off + (int32_t)off, RAX); off += 4; }
        while (off < sz) { a.mov_mr8(RBP, rbp_off + (int32_t)off, RAX); off++; }
    } else {
        a.push(RDI); a.push(RCX);
        a.lea(RDI, RBP, rbp_off, sz);
        a.xor_rr32(RAX, RAX);
        a.mov_ri64(RCX, sz);
        a.rep_stosb();
        a.pop(RCX); a.pop(RDI);
    }
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_local_init(uint32_t tid, int32_t base_rbp_off, bool zero_done, int depth) {
    if (depth > 256) return;
    // Strip C99 compound literal prefix `(raw_spinlock_t){...}` and parenthesized `((kernel_cap_t){...})`!
    // ONLY when initializing an aggregate/array AND the compound literal is the ENTIRE initializer (no trailing `.field` or binary ops!).
    const TypeRec& t = env->types[tid];
    int clit_parens = 0;
    if (cur.kind() == TK_LPAREN && (ty_is_agg(t) || t.kind == TY_ARRAY)) {
        TokCursor probe{cur.ts, cur.pos, cur.end, cur.dscr};
        LocalTypedefTable lt_c = get_ltabs();
        int np = 0;
        while (probe.kind() == TK_LPAREN) {
            TokCursor tp{probe.ts, probe.pos + 1, probe.end, probe.dscr};
            if (is_type_start(tp, *env, &lt_c)) {
                probe.pos++;
                uint32_t ctid = parse_type_name(probe, *env, depth + 1, &lt_c);
                if (probe.match(TK_RPAREN) && probe.kind() == TK_LBRACE) {
                    uint32_t lb_pos = probe.pos;
                    probe.skip_balanced(TK_LBRACE, TK_RBRACE);
                    bool ok_p = true;
                    for (int pk = 0; pk < np; pk++) {
                        if (!probe.match(TK_RPAREN)) { ok_p = false; break; }
                    }
                    uint8_t ak = probe.kind();
                    if (ok_p && (ak == TK_COMMA || ak == TK_RBRACE || ak == TK_SEMI || ak == TK_EOF) &&
                        ctid < env->max_types && env->types[ctid].kind == t.kind &&
                        (t.kind == TY_ARRAY || env->types[ctid].size == t.size)) {
                        cur.pos = lb_pos;
                        clit_parens = np;
                    }
                }
                break;
            }
            probe.pos++;
            np++;
        }
    }

    // String literal (unbraced or braced `{ "..." }`) initializing char[] or wchar_t[]
    if (t.kind == TY_ARRAY) {
        const TypeRec& et = env->types[t.base];
        bool is_char_arr = (et.kind == TY_I8 || et.kind == TY_U8);
        bool is_u16_arr  = ty_is_int(et) && (et.size == 2);
        bool is_wide_arr = ty_is_int(et) && (et.size == 4);
        bool braced_str = false;
        uint32_t str_start = cur.pos;
        if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR) {
            uint32_t p = cur.pos + 1u;
            while (p < cur.end && __ldg(cur.kinds + p) == TK_STR) p++;
            if (p < cur.end && __ldg(cur.kinds + p) == TK_COMMA) p++;
            if (p < cur.end && __ldg(cur.kinds + p) == TK_RBRACE) {
                braced_str = true;
                str_start = cur.pos + 1u;
            }
        }
        if (is_char_arr && (cur.kind() == TK_STR || braced_str)) {
            if (braced_str) cur.pos = str_start;
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            uint32_t slen = 0;
            uint16_t sfl = scan_str_concat_kind(cur.pos);
            uint32_t roff = (sfl & TF_UTF8) ? emit_utf8_str_rodata(slen) : emit_string_to_rodata(cur, *env, slen);
            uint32_t copy_n = (slen < t.size) ? slen : t.size;
            a.push(RDI); a.push(RSI); a.push(RCX);
            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
            a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
            a.mov_ri64(RCX, copy_n);
            a.rep_movsb();
            a.pop(RCX); a.pop(RSI); a.pop(RDI);
            if (braced_str) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }
        if (is_u16_arr && ((cur.kind() == TK_STR && (scan_str_concat_kind(cur.pos) & TF_CHAR16)) ||
                           (braced_str && (scan_str_concat_kind(str_start) & TF_CHAR16)))) {
            if (braced_str) cur.pos = str_start;
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            uint32_t ulen = 0;
            uint32_t roff = emit_utf16_str_rodata(ulen);
            uint32_t total_bytes = ulen * 2u;
            uint32_t copy_n = (total_bytes < t.size) ? total_bytes : t.size;
            a.push(RDI); a.push(RSI); a.push(RCX);
            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
            a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
            a.mov_ri64(RCX, copy_n);
            a.rep_movsb();
            a.pop(RCX); a.pop(RSI); a.pop(RDI);
            if (braced_str) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }
        if (is_wide_arr && ((cur.kind() == TK_STR && (scan_str_concat_kind(cur.pos) & (TF_WIDE | TF_CHAR32))) ||
                            (braced_str && (scan_str_concat_kind(str_start) & (TF_WIDE | TF_CHAR32))))) {
            if (braced_str) cur.pos = str_start;
            if (!zero_done) emit_zero_stack(base_rbp_off, t.size);
            auto decode_next_cp = [](const char* s, uint32_t& i, uint32_t e) -> uint32_t {
                if (s[i] == '\\') {
                    i++;
                    if (i < e && (s[i] == 'u' || s[i] == 'U')) {
                        int nd = (s[i] == 'u') ? 4 : 8;
                        i++;
                        uint32_t cp = 0;
                        for (int d = 0; d < nd && i < e; d++) {
                            char c = s[i];
                            uint32_t hv = 0;
                            if (c >= '0' && c <= '9') hv = (uint32_t)(c - '0');
                            else if (c >= 'a' && c <= 'f') hv = (uint32_t)(c - 'a' + 10);
                            else if (c >= 'A' && c <= 'F') hv = (uint32_t)(c - 'A' + 10);
                            else break;
                            cp = (cp << 4) | hv;
                            i++;
                        }
                        return cp;
                    }
                    int esc = decode_escape_char(s, i, e);
                    return (uint32_t)(esc & 0xFF);
                }
                uint8_t b0 = (uint8_t)s[i++];
                if (b0 < 0x80u) return b0;
                if ((b0 & 0xE0u) == 0xC0u && i < e) {
                    uint8_t b1 = (uint8_t)s[i++];
                    return ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
                }
                if ((b0 & 0xF0u) == 0xE0u && i + 1u < e) {
                    uint8_t b1 = (uint8_t)s[i++];
                    uint8_t b2 = (uint8_t)s[i++];
                    return ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
                }
                if ((b0 & 0xF8u) == 0xF0u && i + 2u < e) {
                    uint8_t b1 = (uint8_t)s[i++];
                    uint8_t b2 = (uint8_t)s[i++];
                    uint8_t b3 = (uint8_t)s[i++];
                    return ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12) |
                           ((uint32_t)(b2 & 0x3Fu) << 6) | (uint32_t)(b3 & 0x3Fu);
                }
                return b0;
            };
            uint32_t p0 = cur.pos;
            uint32_t n_cp = 0;
            while (cur.pos < cur.end && cur.kind() == TK_STR) {
                const char* s = cur.tok_str();
                uint32_t l = cur.tok_len();
                uint32_t i = 0;
                while (i < l && s[i] != '"') i++;
                if (i < l) i++;
                uint32_t e = (l > 0) ? (l - 1u) : 0u;
                while (i < e) { (void)decode_next_cp(s, i, e); n_cp++; }
                cur.pos++;
            }
            uint32_t p1 = cur.pos;
            uint32_t total_bytes = (n_cp + 1u) * 4u;
            uint32_t roff = tu_alloc_rodata(*env, total_bytes, 4u);
            if (roff + total_bytes <= env->rodata_cap) {
                uint32_t w = 0;
                for (uint32_t p = p0; p < p1; p++) {
                    const char* s = cur.src + __ldg(cur.offs + p);
                    uint32_t l = __ldg(cur.lens + p);
                    uint32_t i = 0;
                    while (i < l && s[i] != '"') i++;
                    if (i < l) i++;
                    uint32_t e = (l > 0) ? (l - 1u) : 0u;
                    while (i < e) {
                        uint32_t cp = decode_next_cp(s, i, e);
                        env->rodata[roff + w + 0] = (uint8_t)(cp & 0xFFu);
                        env->rodata[roff + w + 1] = (uint8_t)((cp >> 8) & 0xFFu);
                        env->rodata[roff + w + 2] = (uint8_t)((cp >> 16) & 0xFFu);
                        env->rodata[roff + w + 3] = (uint8_t)((cp >> 24) & 0xFFu);
                        w += 4u;
                    }
                }
                env->rodata[roff + w + 0] = 0u;
                env->rodata[roff + w + 1] = 0u;
                env->rodata[roff + w + 2] = 0u;
                env->rodata[roff + w + 3] = 0u;
                uint32_t copy_n = (total_bytes < t.size) ? total_bytes : t.size;
                a.push(RDI); a.push(RSI); a.push(RCX);
                a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
                a.lea(RDI, RBP, base_rbp_off, t.size ? t.size : 8);
                a.mov_ri64(RCX, copy_n);
                a.rep_movsb();
                a.pop(RCX); a.pop(RSI); a.pop(RDI);
            }
            if (braced_str) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
            while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
            return;
        }
    }

    if (cur.kind() == TK_LBRACE) {
        if (cur.kind(1) == TK_RBRACE && !cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
            emit_err_at(cur.pos, "ISO C forbids empty initializer braces before C23");
        }
        if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
        cur.pos++;
        if (t.kind == TY_ARRAY) {
            uint32_t esz = env->types[t.base].size;
            uint32_t idx = 0;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                uint32_t range_hi = UINT32_MAX;
                if (cur.kind() == TK_LBRACK) {
                    cur.pos++;
                    idx = (uint32_t)parse_const_expr(cur, *env, 0);
                    if (cur.match(TK_ELLIPSIS)) range_hi = (uint32_t)parse_const_expr(cur, *env, 0);
                    cur.match(TK_RBRACK);
                    if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                        int32_t cur_off = base_rbp_off + (int32_t)(idx * esz);
                        uint32_t cur_tid = t.base;
                        while (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) {
                            if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                FieldRec sf{}; uint32_t sex = 0;
                                if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                    cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id;
                                }
                                cur.pos++;
                            } else if (cur.match(TK_LBRACK)) {
                                uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                cur.match(TK_RBRACK);
                                if (env->types[cur_tid].kind == TY_ARRAY) {
                                    cur_tid = env->types[cur_tid].base;
                                    cur_off += (int32_t)(si * env->types[cur_tid].size);
                                }
                            }
                        }
                        cur.match(TK_ASSIGN);
                        gen_local_init(cur_tid, cur_off, true, depth + 1);
                        idx++;
                        if (!cur.match(TK_COMMA)) break;
                        continue;
                    }
                    cur.match(TK_ASSIGN);
                }
                if (range_hi != UINT32_MAX && range_hi >= idx) {
                    uint32_t save_v = cur.pos, after_v = save_v;
                    uint32_t lim = (range_hi < t.array_len) ? range_hi : (t.array_len ? t.array_len - 1 : 0);
                    for (uint32_t ri = idx; ri <= lim && ri < idx + 256u; ri++) {
                        cur.pos = save_v;
                        gen_local_init(t.base, base_rbp_off + (int32_t)(ri * esz), true, depth + 1);
                        after_v = cur.pos;
                    }
                    if (after_v == save_v) {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    } else cur.pos = after_v;
                    idx = range_hi + 1;
                    if (!cur.match(TK_COMMA)) break;
                    continue;
                }
                if (idx < t.array_len) {
                    gen_local_init(t.base, base_rbp_off + (int32_t)(idx * esz), true, depth + 1);
                } else {
                    if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    else gen_assign(depth + 1);
                }
                idx++;
                if (!cur.match(TK_COMMA)) break;
            }
        } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            uint32_t fidx = 0;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                bool gnu_desig = (cur.kind() == TK_IDENT && cur.kind(1) == TK_COLON);
                if (cur.kind() == TK_DOT || gnu_desig) {
                    if (cur.kind() == TK_DOT) cur.pos++;
                    FieldRec df{}; uint32_t dex = 0;
                    bool found_f = false, direct_f = false;
                    if (cur.kind() == TK_IDENT) {
                        for (uint32_t k = 0; k < t.members_count; k++) {
                            const FieldRec& cf = env->fields[t.members_start + k];
                            if (!cf.is_anon && cf.name_hash == cur.tok_val() && cf.name_len == cur.tok_len() &&
                                dev_streq(tu_str_ptr(*env, cur.ts->d_src, cf.name_off), cf.name_len, cur.tok_str(), cur.tok_len())) {
                                fidx = k; df = cf; dex = 0; found_f = true; direct_f = true; break;
                            }
                        }
                        if (!found_f) {
                            found_f = tu_find_field(*env, cur.ts->d_src, tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), df, dex);
                        }
                        cur.pos++;
                    }
                    if (gnu_desig) cur.match(TK_COLON);
                    if ((!gnu_desig && (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK)) || (found_f && !direct_f)) {
                        int32_t cur_off = base_rbp_off + (found_f ? (int32_t)(df.offset + dex) : 0);
                        uint32_t cur_tid = found_f ? df.type_id : TID_I32;
                        uint8_t bw = found_f ? df.bit_width : 0;
                        uint8_t bo = found_f ? df.bit_offset : 0;
                        while (!gnu_desig && (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK)) {
                            if (cur.match(TK_DOT) && cur.kind() == TK_IDENT) {
                                FieldRec sf{}; uint32_t sex = 0;
                                if (tu_find_field(*env, cur.ts->d_src, cur_tid, cur.tok_val(), cur.tok_str(), cur.tok_len(), sf, sex)) {
                                    cur_off += (int32_t)(sf.offset + sex); cur_tid = sf.type_id; bw = sf.bit_width; bo = sf.bit_offset;
                                }
                                cur.pos++;
                            } else if (cur.match(TK_LBRACK)) {
                                uint32_t si = (uint32_t)parse_const_expr(cur, *env, 0);
                                cur.match(TK_RBRACK);
                                if (env->types[cur_tid].kind == TY_ARRAY) {
                                    cur_tid = env->types[cur_tid].base;
                                    cur_off += (int32_t)(si * env->types[cur_tid].size);
                                    bw = 0; bo = 0;
                                }
                            }
                        }
                        if (!gnu_desig) cur.match(TK_ASSIGN);
                        if (found_f) {
                            if (bw > 0) {
                                ExprVal ev = gen_assign(depth + 1);
                                emit_cast(ty_decay(*env, ev.type_id), cur_tid);
                                uint32_t bf_span = ((uint32_t)bo + (uint32_t)bw + 7u) >> 3;
                                uint32_t f_sz = env->types[cur_tid].size;
                                if (bf_span > f_sz) f_sz = bf_span;
                                a.lea(RCX, RBP, cur_off, f_sz ? f_sz : 8);
                                emit_bitfield_store(cur_tid, RCX, bo, bw);
                            } else {
                                gen_local_init(cur_tid, cur_off, true, depth + 1);
                            }
                        } else {
                            if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                            else gen_assign(depth + 1);
                        }
                        if (!cur.match(TK_COMMA)) break;
                        continue;
                    }
                    if (!gnu_desig) cur.match(TK_ASSIGN);
                }
                // Skip unnamed bitfields (C99 §6.7.8p9: unnamed bitfields do not participate in initialization!)
                while (fidx < t.members_count) {
                    const FieldRec& cf = env->fields[t.members_start + fidx];
                    bool is_anon_agg = (cf.is_anon != 0) && cf.type_id < env->max_types &&
                                       (env->types[cf.type_id].kind == TY_STRUCT || env->types[cf.type_id].kind == TY_UNION);
                    if (cf.name_len == 0 && !is_anon_agg) { fidx++; continue; }
                    break;
                }
                if (fidx < t.members_count) {
                    const FieldRec& f = env->fields[t.members_start + fidx];
                    if (f.bit_width > 0) {
                        ExprVal ev = gen_assign(depth + 1);
                        emit_cast(ty_decay(*env, ev.type_id), f.type_id);
                        uint32_t bf_span = ((uint32_t)f.bit_offset + (uint32_t)f.bit_width + 7u) >> 3;
                        uint32_t f_sz = env->types[f.type_id].size;
                        if (bf_span > f_sz) f_sz = bf_span;
                        a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, f_sz ? f_sz : 8);
                        emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
                    } else {
                        gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
                    }
                    fidx++;
                } else {
                    if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    else gen_assign(depth + 1);
                }
                if (!cur.match(TK_COMMA)) break;
            }
        } else {
            if (cur.kind() != TK_RBRACE) {
                uint32_t init_tok = cur.pos;
                ExprVal ev = gen_assign(depth + 1);
                check_assign_compat(tid, 0u, ev, init_tok, false);
                emit_cast(ty_decay(*env, ev.type_id), tid);
                emit_store(tid, RBP, base_rbp_off);
                if (cur.match(TK_COMMA) && cur.kind() != TK_RBRACE) {
                    emit_err_at(cur.pos, "excess elements in scalar initializer");
                    while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else cur.pos++;
                    }
                }
            }
        }
        cur.match(TK_RBRACE);
        while (clit_parens > 0 && cur.match(TK_RPAREN)) clit_parens--;
        return;
    }

    // Brace-elided subobject initialization for nested arrays
    if (t.kind == TY_ARRAY) {
        if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
        uint32_t esz = env->types[t.base].size;
        for (uint32_t ai = 0; ai < t.array_len && cur.pos < cur.end && cur.kind() != TK_RBRACE; ai++) {
            if (cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) break;
            gen_local_init(t.base, base_rbp_off + (int32_t)(ai * esz), true, depth + 1);
            if (ai + 1u < t.array_len) {
                if (!cur.match(TK_COMMA)) break;
                if (cur.kind() == TK_RBRACE || cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) break;
            }
        }
        return;
    }

    // Scalar or struct copy initialization (with brace-elided subobject fallback for struct/union!)
    uint32_t save_p = cur.pos, save_a = a.pos, save_r = a.num_relocs;
    bool save_ov = a.overflow;
    ExprVal ev = gen_assign(depth + 1);
    uint32_t etid = ty_decay(*env, ev.type_id);
    if ((t.kind == TY_STRUCT || t.kind == TY_UNION) &&
        (env->types[etid].kind == TY_STRUCT || env->types[etid].kind == TY_UNION) &&
        etid != tid) {
        emit_err_at(save_p, "incompatible types when initializing");
        return;
    }
    if ((t.kind == TY_STRUCT || t.kind == TY_UNION) &&
        !(ty_is_agg(env->types[etid]) && env->types[etid].size == t.size)) {
        cur.pos = save_p; a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
        if (!zero_done && t.size > 0) emit_zero_stack(base_rbp_off, t.size);
        uint32_t fidx = 0;
        bool inited_any = false;
        while (fidx < t.members_count && cur.pos < cur.end && cur.kind() != TK_RBRACE) {
            const FieldRec& f = env->fields[t.members_start + fidx];
            bool is_anon_agg = (f.is_anon != 0) && f.type_id < env->max_types &&
                               (env->types[f.type_id].kind == TY_STRUCT || env->types[f.type_id].kind == TY_UNION);
            if (f.name_len == 0 && !is_anon_agg) { fidx++; continue; }
            if (inited_any) {
                if (!cur.match(TK_COMMA)) break;
                if (cur.kind() == TK_RBRACE || cur.kind() == TK_DOT || cur.kind() == TK_LBRACK) break;
            }
            if (f.bit_width > 0) {
                ExprVal fv = gen_assign(depth + 1);
                emit_cast(ty_decay(*env, fv.type_id), f.type_id);
                uint32_t bf_span = ((uint32_t)f.bit_offset + (uint32_t)f.bit_width + 7u) >> 3;
                uint32_t f_sz = env->types[f.type_id].size;
                if (bf_span > f_sz) f_sz = bf_span;
                a.lea(RCX, RBP, base_rbp_off + (int32_t)f.offset, f_sz ? f_sz : 8);
                emit_bitfield_store(f.type_id, RCX, f.bit_offset, f.bit_width);
            } else {
                gen_local_init(f.type_id, base_rbp_off + (int32_t)f.offset, true, depth + 1);
            }
            inited_any = true;
            fidx++;
            if (t.kind == TY_UNION) break;
        }
        return;
    }
    if (!ty_is_agg(t) && t.kind != TY_ARRAY) {
        check_assign_compat(tid, 0u, ev, save_p, false);
    }
    if (!ty_is_agg(t) || t.kind == TY_I128 || t.kind == TY_U128) emit_cast(etid, tid);
    emit_store(tid, RBP, base_rbp_off);
}


// ---- Local Declaration Parser inside Function Bodies ----
// O(N) fast counter & emitter for large static local integer array initializers (e.g. FFmpeg xpmdec.c TIMES256(0) 75K toks!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_count_static_int_array_fast(uint32_t& out_cnt) const {
    const uint32_t* dm = cur.ts->d_match;
    if (!dm || cur.kind() != TK_LBRACE) return false;
    uint32_t rb = __ldg(dm + cur.pos);
    if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
    uint32_t p = cur.pos + 1u;
    uint32_t cur_idx = 0u, max_len = 0u;
    while (p < rb) {
        uint8_t k = __ldg(cur.kinds + p);
        if (k == TK_LBRACK) {
            uint32_t rbr = __ldg(dm + p);
            if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
            int64_t iv = 0;
            if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
            cur_idx = (uint32_t)iv;
            p = rbr + 1u;
            if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
        } else if (k == TK_DOT || k == TK_LBRACE) {
            return false;
        }
        if (p >= rb) break;
        // Skip value expression to top-level `,` or `rb` using O(1) d_match jumps!
        int pd = 0, bd = 0, sd = 0;
        while (p < rb) {
            uint8_t vk = __ldg(cur.kinds + p);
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
        cur_idx++;
        if (cur_idx > max_len) max_len = cur_idx;
        if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
    }
    out_cnt = max_len;
    return true;
}


// Fast iterative Shunting-Yard double evaluator for static float/Q30 table initializers (e.g. FFmpeg ps_tableinit!)
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_eval_fast_const_fp(uint32_t s, uint32_t e, double& out_d) const {
    double vst[24];
    uint8_t ost[24]; // 0='(', 1='+', 2='-', 3='*', 4='/', 200=u+, 201=u-, 202=(int), 203=(float), 204=(double)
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
        uint8_t k = __ldg(cur.kinds + p);
        if (expect_val) {
            if (k == TK_FLOAT) {
                if (vsp >= 24) return false;
                uint64_t bits = __ldg(cur.vals + p);
                double dv; memcpy(&dv, &bits, 8);
                if (__ldg(cur.ts->d_flags + p) & TF_FLOAT32) dv = (double)(float)dv;
                vst[vsp++] = dv; expect_val = false;
            } else if (k == TK_INT) {
                if (vsp >= 24) return false;
                vst[vsp++] = (double)__ldg(cur.vals + p); expect_val = false;
            } else if (k == TK_LPAREN) {
                // Check simple scalar cast: `(int)`, `(float)`, `(double)`
                if (p + 2u < e && __ldg(cur.kinds + p + 2u) == TK_RPAREN) {
                    uint8_t tk1 = __ldg(cur.kinds + p + 1u);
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
                while (osp > 0 && ost[osp - 1] != 0u && prec(ost[osp - 1]) >= pr) {
                    if (!apply_top()) return false;
                }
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


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::try_emit_static_int_array_fast(uint32_t doff, uint32_t decl_tid) {
    const uint32_t* dm = cur.ts->d_match;
    if (!dm || cur.kind() != TK_LBRACE) return false;
    const TypeRec& at = env->types[decl_tid];
    if (at.kind != TY_ARRAY) return false;
    const TypeRec& et = env->types[at.base];
    bool is_fp = (et.kind == TY_F32 || et.kind == TY_F64);
    if (!is_fp && (!ty_is_int(et) || (et.size != 1 && et.size != 2 && et.size != 4 && et.size != 8))) return false;
    uint32_t rb = __ldg(dm + cur.pos);
    if (rb == UINT32_MAX || rb >= cur.end || (rb - cur.pos) < 64u) return false;
    uint32_t esz = et.size;
    uint32_t arr_len = at.array_len;
    bool is_bool = (et.kind == TY_BOOL);
    uint32_t p = cur.pos + 1u;
    uint32_t cur_idx = 0u;
    while (p < rb) {
        uint8_t k = __ldg(cur.kinds + p);
        if (k == TK_LBRACK) {
            uint32_t rbr = __ldg(dm + p);
            if (rbr == UINT32_MAX || rbr >= rb || rbr <= p + 1u) return false;
            int64_t iv = 0;
            if (try_eval_fast_const(p + 1u, rbr, iv) != 1 || iv < 0 || iv > 65536LL) return false;
            cur_idx = (uint32_t)iv;
            p = rbr + 1u;
            if (p < rb && __ldg(cur.kinds + p) == TK_ASSIGN) p++;
        } else if (k == TK_DOT || k == TK_LBRACE) {
            return false;
        }
        if (p >= rb) break;
        uint32_t val_s = p;
        int pd = 0, bd = 0, sd = 0;
        while (p < rb) {
            uint8_t vk = __ldg(cur.kinds + p);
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
        uint32_t val_e = p;
        uint64_t uv = 0;
        if (is_fp) {
            double dv = 0.0;
            if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
            if (et.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; }
            else memcpy(&uv, &dv, 8);
        } else {
            int64_t ev = 0;
            // Iterative short-circuit ternary `cond ? a : b` evaluator using fast Shunting-Yard!
            uint32_t es = val_s, ee = val_e;
            bool fast_ok = false;
            for (int t_iter = 0; t_iter < 32 && es < ee; t_iter++) {
                // Peel outer balanced parentheses
                while (es + 1u < ee && __ldg(cur.kinds + es) == TK_LPAREN && __ldg(dm + es) == ee - 1u) {
                    es++; ee--;
                }
                // Scan for top-level '?' using O(1) d_match jumps!
                uint32_t qpos = UINT32_MAX;
                for (uint32_t q = es; q < ee; ) {
                    uint8_t qk = __ldg(cur.kinds + q);
                    if (qk == TK_LPAREN || qk == TK_LBRACE || qk == TK_LBRACK) {
                        uint32_t m = __ldg(dm + q);
                        if (m != UINT32_MAX && m < ee) { q = m + 1u; continue; }
                        qpos = UINT32_MAX; break;
                    }
                    if (qk == TK_QUEST) { qpos = q; break; }
                    q++;
                }
                if (qpos == UINT32_MAX) {
                    if (try_eval_fast_const(es, ee, ev) == 1) fast_ok = true;
                    break;
                }
                // Find matching ':' at ternary depth 0
                uint32_t colpos = UINT32_MAX;
                int qd = 0;
                for (uint32_t q = qpos + 1u; q < ee; ) {
                    uint8_t qk = __ldg(cur.kinds + q);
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
                if (try_eval_fast_const(es, qpos, cv) != 1) break;
                if (cv != 0) { es = qpos + 1u; ee = colpos; }
                else         { es = colpos + 1u; }
            }
            if (!fast_ok && !is_range_pure_const(val_s, val_e, ev)) {
                double dv = 0.0;
                if (!try_eval_fast_const_fp(val_s, val_e, dv)) return false;
                ev = (int64_t)dv;
            }
            if (is_bool) ev = (ev != 0) ? 1 : 0;
            uv = (uint64_t)ev;
        }
        if (cur_idx < arr_len && doff + (cur_idx + 1u) * esz <= env->data_cap) {
            uint8_t* dst = env->data + doff + cur_idx * esz;
            for (uint32_t b = 0; b < esz; b++) dst[b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
        }
        cur_idx++;
        if (p < rb && __ldg(cur.kinds + p) == TK_COMMA) p++;
    }
    cur.pos = rb + 1u;
    return true;
}


// Compile-time evaluator for C23 local `constexpr` aggregate/array/scalar initializers into a raw byte buffer!
template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ bool FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::eval_constexpr_init_bytes(
    uint32_t tid, uint8_t* dst, uint32_t max_sz, uint32_t base_off, int depth)
{
    if (depth > 24 || tid >= env->max_types) return false;
    const TypeRec& t = env->types[tid];
    auto write_le = [&](uint32_t off, uint32_t sz, uint64_t uv) {
        if (off + sz <= max_sz) {
            for (uint32_t b = 0; b < sz; b++) dst[off + b] = (uint8_t)((uv >> (b * 8u)) & 0xFFu);
        }
    };
    auto scan_expr_end = [&]() -> uint32_t {
        uint32_t p = cur.pos;
        int pd = 0, bd = 0, sd = 0;
        while (p < cur.end) {
            uint8_t k = __ldg(cur.kinds + p);
            if (k == TK_LPAREN) pd++;
            else if (k == TK_RPAREN) { if (pd > 0) pd--; else break; }
            else if (k == TK_LBRACE) bd++;
            else if (k == TK_RBRACE) { if (bd > 0) bd--; else break; }
            else if (k == TK_LBRACK) sd++;
            else if (k == TK_RBRACK) { if (sd > 0) sd--; else break; }
            else if (pd == 0 && bd == 0 && sd == 0 && (k == TK_COMMA || k == TK_SEMI)) break;
            p++;
        }
        return p;
    };
    if (cur.kind() == TK_LBRACE) {
        cur.pos++;
        if (cur.kind() == TK_RBRACE) { cur.pos++; return true; }
        if (t.kind == TY_ARRAY) {
            uint32_t esz = env->types[t.base].size;
            uint32_t idx = 0;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                if (cur.match(TK_LBRACK)) {
                    uint32_t is = cur.pos;
                    while (cur.pos < cur.end && cur.kind() != TK_RBRACK) cur.pos++;
                    int64_t iv = 0;
                    if (!eval_strict_int_const_expr(is, cur.pos, iv) || iv < 0) return false;
                    idx = (uint32_t)iv;
                    cur.match(TK_RBRACK);
                    cur.match(TK_ASSIGN);
                }
                if (idx < t.array_len) {
                    if (!eval_constexpr_init_bytes(t.base, dst, max_sz, base_off + idx * esz, depth + 1)) return false;
                } else {
                    if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    else cur.pos = scan_expr_end();
                }
                idx++;
                if (!cur.match(TK_COMMA)) break;
            }
        } else if (t.kind == TY_STRUCT || t.kind == TY_UNION) {
            uint32_t fidx = 0;
            while (cur.pos < cur.end && cur.kind() != TK_RBRACE) {
                if (cur.kind() == TK_DOT) {
                    cur.pos++;
                    if (cur.kind() == TK_IDENT) {
                        for (uint32_t k = 0; k < t.members_count; k++) {
                            const FieldRec& cf = env->fields[t.members_start + k];
                            if (!cf.is_anon && cf.name_hash == cur.tok_val() && cf.name_len == cur.tok_len() &&
                                dev_streq(tu_str_ptr(*env, cur.ts->d_src, cf.name_off), cf.name_len, cur.tok_str(), cur.tok_len())) {
                                fidx = k; break;
                            }
                        }
                        cur.pos++;
                    }
                    cur.match(TK_ASSIGN);
                }
                while (fidx < t.members_count) {
                    const FieldRec& cf = env->fields[t.members_start + fidx];
                    bool is_anon_agg = (cf.is_anon != 0) && cf.type_id < env->max_types &&
                                       (env->types[cf.type_id].kind == TY_STRUCT || env->types[cf.type_id].kind == TY_UNION);
                    if (cf.name_len == 0 && !is_anon_agg) { fidx++; continue; }
                    break;
                }
                if (fidx < t.members_count) {
                    const FieldRec& f = env->fields[t.members_start + fidx];
                    if (!eval_constexpr_init_bytes(f.type_id, dst, max_sz, base_off + f.offset, depth + 1)) return false;
                    fidx++;
                } else {
                    if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                    else cur.pos = scan_expr_end();
                }
                if (!cur.match(TK_COMMA)) break;
            }
        } else {
            if (!eval_constexpr_init_bytes(tid, dst, max_sz, base_off, depth + 1)) return false;
            cur.match(TK_COMMA);
        }
        cur.match(TK_RBRACE);
        return true;
    }
    uint32_t es = cur.pos;
    uint32_t ee = scan_expr_end();
    cur.pos = ee;
    if (ty_is_float(t)) {
        double dv = 0.0;
        if (!try_eval_fast_const_fp(es, ee, dv)) return false;
        uint64_t uv = 0;
        if (t.kind == TY_F32) { float fv = (float)dv; uint32_t fb; memcpy(&fb, &fv, 4); uv = fb; write_le(base_off, 4u, uv); }
        else { memcpy(&uv, &dv, 8); write_le(base_off, 8u, uv); }
        return true;
    }
    int64_t iv = 0;
    if (!eval_strict_int_const_expr(es, ee, iv)) return false;
    if (t.kind == TY_BOOL) iv = (iv != 0) ? 1 : 0;
    write_le(base_off, t.size ? t.size : 4u, (uint64_t)iv);
    return true;
}


template <typename AsmT, bool ENABLE_INLINE_ASM, bool KERNEL_MODEL>
__device__ __noinline__ void FuncCompilerT<AsmT, ENABLE_INLINE_ASM, KERNEL_MODEL>::gen_local_decl(int depth) {
    if (cur.pos < cur.end) a.set_loc(tag_cur_off(cur.tok_off()));
    if (par_in_chunk && scope_depth <= par_root_scope_depth) {
        par_chunk_abort = true;
        return;
    }
    while (cur.kind() == TK_LBRACK && cur.kind(1) == TK_LBRACK) {
        cur.skip_balanced(TK_LBRACK, TK_RBRACK);
    }
    // GNU `__auto_type x = expr;` AND C23 `[const|static|constexpr|register] auto x = expr;` type inference!
    {
        uint32_t ap = cur.pos;
        bool at_const = false, at_static = false, at_constexpr = false, at_reg = false;
        bool is_auto_infer = false;
        if (cur.kind() == TK_AUTO_TYPE || (cur.kind() == TK_CONST && cur.kind(1) == TK_AUTO_TYPE)) {
            at_const = (cur.kind() == TK_CONST);
            ap = cur.pos + (at_const ? 2u : 1u);
            is_auto_infer = true;
        } else if (cf_is_c23(env->compile_flags)) {
            bool saw_auto = false;
            while (ap < cur.end) {
                uint8_t ak = __ldg(cur.kinds + ap);
                if (ak == TK_AUTO) { saw_auto = true; ap++; continue; }
                if (ak == TK_CONST) { at_const = true; ap++; continue; }
                if (ak == TK_STATIC) { at_static = true; ap++; continue; }
                if (ak == TK_CONSTEXPR) { at_constexpr = true; at_const = true; ap++; continue; }
                if (ak == TK_REGISTER) { at_reg = true; ap++; continue; }
                if (ak == TK_VOLATILE || ak == TK_RESTRICT) { ap++; continue; }
                break;
            }
            if (saw_auto && ap + 1u < cur.end && __ldg(cur.kinds + ap) == TK_IDENT && __ldg(cur.kinds + ap + 1u) == TK_ASSIGN) {
                is_auto_infer = true;
            }
        }
        if (is_auto_infer) {
            cur.pos = ap;
            if (cur.kind() == TK_IDENT) {
                uint32_t nt = cur.pos++;
                check_dup_local(nt);
                cur.match(TK_ASSIGN);
                uint32_t is = cur.pos;
                uint32_t save_a = a.pos, save_r = a.num_relocs;
                bool save_ov = a.overflow;
                ExprVal rhs = gen_assign(depth + 1);
                uint32_t ie = cur.pos;
                uint32_t decl_tid = tu_strip_atomic(*env, ty_decay(*env, rhs.type_id));
                const TypeRec& vt = env->types[decl_tid];
                uint8_t acm = (uint8_t)((decay_const_mask(rhs.type_id, rhs.const_mask) & 0x3Fu) | (at_const ? 1u : 0u));
                if (at_static) {
                    a.pos = save_a; a.num_relocs = save_r; a.overflow = save_ov;
                    uint32_t sz = vt.size ? vt.size : 8u;
                    uint32_t al = vt.align ? vt.align : 8u;
                    uint32_t doff = tu_alloc_data(*env, sz, al);
                    for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                    uint32_t seq = static_seq++;
                    char nbuf[64]; int npos = 0;
                    nbuf[npos++] = '.'; nbuf[npos++] = 'L'; nbuf[npos++] = 's';
                    uint32_t v1 = func_sym_id, v2 = seq;
                    char tmp[16]; int k = 0;
                    do { tmp[k++] = '0' + (v1 % 10); v1 /= 10; } while (v1);
                    while (k--) nbuf[npos++] = tmp[k];
                    nbuf[npos++] = '_'; k = 0;
                    do { tmp[k++] = '0' + (v2 % 10); v2 /= 10; } while (v2);
                    while (k--) nbuf[npos++] = tmp[k];
                    uint32_t soff = atomicAdd(&env->synth_used, (uint32_t)npos + 1);
                    if (soff + npos < env->synth_cap) {
                        for (int c = 0; c < npos; c++) env->synth_names[soff + c] = nbuf[c];
                        env->synth_names[soff + npos] = '\0';
                    }
                    SymRec sr{};
                    sr.name_hash = fnv1a_hash(nbuf, (uint32_t)npos);
                    sr.name_off = soff | 0x80000000u; sr.name_len = (uint32_t)npos;
                    sr.type_id = decl_tid; sr.kind = SYM_VAR; sr.linkage = LINK_STATIC;
                    sr.section = SEC_DATA; sr.is_defined = 1; sr.val = (int64_t)doff;
                    if (at_constexpr) sr.sym_flags |= SYMF_CONSTEXPR;
                    uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                    if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                    // Rewind emitted runtime code and evaluate static initializer into .data
                    TokCursor saved_c = cur;
                    cur.pos = is; cur.end = ie;
                    LocalTypedefTable lt_g = get_ltabs();
                    emit_global_init(cur, *env, doff, decl_tid, 0, SEC_DATA, &lt_g);
                    cur = saved_c;
                    uint32_t prev_dv_s = sc->num_dbg_vars;
                    add_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, (int32_t)sym_idx, 1);
                    if (num_locals > 0) sc->local_const_mask[num_locals - 1] = acm;
                    if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_s) {
                        sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = acm & 0x3Fu;
                    }
                } else {
                    bool is_esc_a = ty_is_agg(vt) || vt.kind == TY_ARRAY || vt.kind == TY_VA_LIST ||
                                    vt.size > 8u || vt.is_atomic ||
                                    local_addr_taken_ahead(cur.pos, cur.vals[nt], cur.lens[nt]);
                    int32_t slot = is_esc_a ? alloc_stack_escaped(vt.size ? vt.size : 8, vt.align ? vt.align : 8)
                                            : alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    emit_store(decl_tid, RBP, slot);
                    int64_t l_kval = 0; uint8_t l_kk = 0;
                    if (at_constexpr) {
                        if (!ty_is_agg(vt) && !ty_is_float(vt)) {
                            if (eval_strict_int_const_expr(is, ie, l_kval)) l_kk = 1;
                            else emit_err_at(is, "constexpr initializer element is not constant");
                        }
                    } else if (is < ie && !ty_is_agg(vt) && !ty_is_float(vt) && is_range_pure_const(is, ie, l_kval)) {
                        l_kk = 1;
                    }
                    uint32_t prev_dv_a = sc->num_dbg_vars;
                    add_local(cur.vals[nt], cur.offs[nt], cur.lens[nt], decl_tid, slot, 0, l_kval, l_kk, -1);
                    if (num_locals > 0) {
                        sc->local_const_mask[num_locals - 1] = acm;
                        if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_a) {
                            sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = acm & 0x3Fu;
                        }
                        if (at_reg) sc->local_flags[num_locals - 1] |= LVF_REGISTER;
                        if (at_constexpr) {
                            sc->local_flags[num_locals - 1] |= LVF_CONSTEXPR;
                            if (cf_has_full_debug(env->compile_flags) && l_kk == 1u && sc->num_dbg_vars > 0u) {
                                sc->dbg_vars[sc->num_dbg_vars - 1u].kind = (uint8_t)DBG_VAR_CONST_VAL;
                                sc->dbg_vars[sc->num_dbg_vars - 1u].const_val = l_kval;
                            }
                        }
                    }
                }
            }
            expect_tok(TK_SEMI, "expected ',' or ';' at end of declaration");
            return;
        }
    }
    // Fast-path: simple primitive scalar local decl `[const] (int|unsigned int|long|unsigned long|float|double|bool) name ( ; | = imm/local ; )`!
    // Skips parse_type_specifiers (75KB) + VLA scan + parse_declarator (98KB) + skip_gnu_attrs + gen_local_init (64KB)!
    {
        uint32_t fp = cur.pos;
        bool fp_const = false;
        bool fp_is_long = false;
        if (fp < cur.end && __ldg(cur.kinds + fp) == TK_CONST) { fp_const = true; fp++; }
        uint32_t ftid = UINT32_MAX;
        if (fp < cur.end) {
            uint8_t fk0 = __ldg(cur.kinds + fp);
            if (fk0 == TK_INT_KW)        { ftid = TID_I32; fp++; }
            else if (fk0 == TK_LONG)     { ftid = TID_I64; fp_is_long = true; fp++; }
            else if (fk0 == TK_FLOAT_KW) { ftid = TID_F32; fp++; }
            else if (fk0 == TK_DOUBLE)   { ftid = TID_F64; fp++; }
            else if (fk0 == TK_BOOL)     { ftid = TID_BOOL; fp++; }
            else if (fk0 == TK_UNSIGNED && fp + 1u < cur.end) {
                uint8_t fk1 = __ldg(cur.kinds + fp + 1u);
                if (fk1 == TK_INT_KW)   { ftid = TID_U32; fp += 2u; }
                else if (fk1 == TK_LONG){ ftid = TID_U64; fp_is_long = true; fp += 2u; }
            }
        }
        if (ftid != UINT32_MAX && fp + 1u < cur.end && __ldg(cur.kinds + fp) == TK_IDENT) {
            uint8_t fk_after = __ldg(cur.kinds + fp + 1u);
            if (fk_after == TK_SEMI) {
                check_dup_local(fp);
                const TypeRec& vt = env->types[ftid];
                bool is_esc_fp = local_addr_taken_ahead(fp + 2u, __ldg(cur.vals + fp), __ldg(cur.lens + fp));
                int32_t slot = is_esc_fp ? alloc_stack_escaped(vt.size ? vt.size : 8, vt.align ? vt.align : 8)
                                         : alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                uint32_t prev_dv_fp0 = sc->num_dbg_vars;
                add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                if (num_locals > 0) {
                    if (fp_const) {
                        sc->local_const_mask[num_locals - 1] = 1u;
                        if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_fp0) {
                            sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = 1u;
                        }
                    }
                    if (fp_is_long) sc->local_flags[num_locals - 1] |= LVF_LONG;
                }
                cur.pos = fp + 2u;
                return;
            }
            if (fk_after == TK_ASSIGN) {
                uint32_t save_p = cur.pos;
                cur.pos = fp + 2u;
                uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0;
                if (try_peek_imm_leaf(r_next, r_iv, r_tid) &&
                    r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI &&
                    (ftid != TID_BOOL || r_iv == 0 || r_iv == 1)) {
                    check_dup_local(fp);
                    const TypeRec& vt = env->types[ftid];
                    bool is_esc_fp = local_addr_taken_ahead(r_next + 1u, __ldg(cur.vals + fp), __ldg(cur.lens + fp));
                    int32_t slot = is_esc_fp ? alloc_stack_escaped(vt.size ? vt.size : 8, vt.align ? vt.align : 8)
                                             : alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    uint8_t l_kk = (!ty_is_float(vt)) ? 1u : 0u;
                    uint32_t prev_dv_fp1 = sc->num_dbg_vars;
                    add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, r_iv, l_kk, -1);
                    if (num_locals > 0) {
                        if (fp_const) {
                            sc->local_const_mask[num_locals - 1] = 1u;
                            if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_fp1) {
                                sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = 1u;
                            }
                        }
                        if (fp_is_long) sc->local_flags[num_locals - 1] |= LVF_LONG;
                    }
                    a.mov_ri64(RAX, (uint64_t)r_iv);
                    emit_cast(r_tid, ftid);
                    emit_store(ftid, RBP, slot);
                    cur.pos = r_next + 1u;
                    return;
                }
                if (!is_kernel_model() && try_peek_local_scalar_leaf(r_next, r_slot, r_tid) &&
                    r_next < cur.end && __ldg(cur.kinds + r_next) == TK_SEMI) {
                    check_dup_local(fp);
                    if (env->types[r_tid].kind == TY_PTR && ftid != TID_BOOL && tu_is_pedantic_err(*env)) {
                        ExprVal pev{r_tid, true, 0, 0};
                        check_assign_compat(ftid, fp_const ? 1u : 0u, pev, fp + 2u, false);
                    }
                    const TypeRec& vt = env->types[ftid];
                    bool is_esc_fp = local_addr_taken_ahead(r_next + 1u, __ldg(cur.vals + fp), __ldg(cur.lens + fp));
                    int32_t slot = is_esc_fp ? alloc_stack_escaped(vt.size ? vt.size : 8, vt.align ? vt.align : 8)
                                             : alloc_stack(vt.size ? vt.size : 8, vt.align ? vt.align : 8);
                    uint32_t prev_dv_fp2 = sc->num_dbg_vars;
                    add_local(__ldg(cur.vals + fp), __ldg(cur.offs + fp), __ldg(cur.lens + fp), ftid, slot, 0, 0, 0, -1);
                    if (num_locals > 0) {
                        if (fp_const) {
                            sc->local_const_mask[num_locals - 1] = 1u;
                            if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_fp2) {
                                sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = 1u;
                            }
                        }
                        if (fp_is_long) sc->local_flags[num_locals - 1] |= LVF_LONG;
                    }
                    emit_load(r_tid, RBP, r_slot);
                    emit_cast(r_tid, ftid);
                    emit_store(ftid, RBP, slot);
                    cur.pos = r_next + 1u;
                    return;
                }
                cur.pos = save_p;
            }
        }
    }
    uint16_t flags = 0, align_ov = 0;
    DeclAttrInfo base_attr{};
    LocalTypedefTable lt = get_ltabs();
    uint32_t spec_start = cur.pos;
    uint32_t base_tid = UINT32_MAX;
    bool is_tls = false;
    bool is_constexpr = false;
    bool has_atomic_qual = false;
    uint8_t typeof_cm = 0u;
    int32_t typeof_vla_li = -1;
    uint32_t tls_tok = UINT32_MAX;
    uint32_t ce_tok = UINT32_MAX;

    // Pre-scan/consume leading C11/C23 specifiers (`constexpr`, `_Thread_local`, `_Atomic`, `typeof`, `typeof_unqual`)
    // so local declarations work seamlessly before AND after shared type-parser updates!
    {
        uint32_t save_pre = cur.pos;
        uint16_t pre_fl = 0;
        bool saw_c23_lead = false;
        while (cur.pos < cur.end) {
            uint8_t pk = cur.kind();
            if (pk == TK_CONST)       { pre_fl |= SF_CONST; cur.pos++; continue; }
            if (pk == TK_VOLATILE)    { pre_fl |= SF_VOLATILE; cur.pos++; continue; }
            if (pk == TK_RESTRICT || pk == TK_AUTO || pk == TK_INLINE) { cur.pos++; continue; }
            if (pk == TK_STATIC)      { pre_fl |= SF_STATIC; cur.pos++; continue; }
            if (pk == TK_EXTERN)      { pre_fl |= SF_EXTERN; cur.pos++; continue; }
            if (pk == TK_REGISTER)    { pre_fl |= SF_REGISTER; cur.pos++; continue; }
            if (pk == TK_TYPEDEF)     { pre_fl |= SF_TYPEDEF; cur.pos++; continue; }
            if (pk == TK_THREAD)      { is_tls = true; tls_tok = cur.pos; cur.pos++; saw_c23_lead = true; continue; }
            if (pk == TK_CONSTEXPR)   { is_constexpr = true; ce_tok = cur.pos; pre_fl |= SF_CONST; cur.pos++; saw_c23_lead = true; continue; }
            if (pk == TK_ATOMIC) {
                saw_c23_lead = true;
                cur.pos++;
                if (cur.kind() == TK_LPAREN) {
                    cur.pos++;
                    uint32_t inner = parse_local_type_name(cur, 0, &lt, &typeof_cm);
                    cur.match(TK_RPAREN);
                    base_tid = tu_make_atomic(*env, inner);
                } else {
                    has_atomic_qual = true;
                }
                continue;
            }
            if (pk == TK_TYPEOF || pk == TK_TYPEOF_UNQUAL) {
                saw_c23_lead = true;
                cur.pos++;
                // Check if typeof(...) wraps a local VLA variable so runtime byte size is preserved!
                if (cur.kind() == TK_LPAREN) {
                    uint32_t ts = cur.pos + 1u;
                    TokCursor probe = cur;
                    probe.skip_balanced(TK_LPAREN, TK_RPAREN);
                    uint32_t te = (probe.pos > ts) ? (probe.pos - 1u) : ts;
                    peel_outer_parens(ts, te);
                    if (ts + 1u == te && __ldg(cur.kinds + ts) == TK_IDENT) {
                        int32_t vli = find_local(__ldg(cur.vals + ts), cur.src + __ldg(cur.offs + ts), __ldg(cur.lens + ts));
                        if (vli >= 0 && sc->locals[vli].kind == 4) typeof_vla_li = vli;
                    }
                }
                base_tid = resolve_typeof_type(cur, pk == TK_TYPEOF_UNQUAL, depth + 1, &typeof_cm);
                continue;
            }
            break;
        }
        if (saw_c23_lead) {
            flags |= pre_fl;
            if (base_tid == UINT32_MAX) {
                uint16_t p_fl = 0;
                base_tid = parse_type_specifiers(cur, *env, p_fl, align_ov, 0, &lt, &base_attr);
                flags |= p_fl;
            }
            // Consume any trailing specifiers/qualifiers (`int _Atomic x`, `int constexpr x`, `int _Thread_local x`)
            while (cur.pos < cur.end) {
                uint8_t tk = cur.kind();
                if (tk == TK_CONST)       { flags |= SF_CONST; cur.pos++; continue; }
                if (tk == TK_VOLATILE)    { flags |= SF_VOLATILE; cur.pos++; continue; }
                if (tk == TK_RESTRICT)    { cur.pos++; continue; }
                if (tk == TK_STATIC)      { flags |= SF_STATIC; cur.pos++; continue; }
                if (tk == TK_EXTERN)      { flags |= SF_EXTERN; cur.pos++; continue; }
                if (tk == TK_THREAD)      { is_tls = true; if (tls_tok == UINT32_MAX) tls_tok = cur.pos; cur.pos++; continue; }
                if (tk == TK_CONSTEXPR)   { is_constexpr = true; if (ce_tok == UINT32_MAX) ce_tok = cur.pos; flags |= SF_CONST; cur.pos++; continue; }
                if (tk == TK_ATOMIC)      { has_atomic_qual = true; cur.pos++; continue; }
                if (tk == TK_ATTRIBUTE || is_c23_attr(cur)) {
                    skip_all_attrs(cur, *env, flags, align_ov, &base_attr.asm_off, &base_attr.asm_len, &base_attr, &lt);
                    continue;
                }
                if (tk == TK_IDENT) {
                    uint64_t ih = cur.tok_val();
                    if (ih == decl_attr_hash::H_SEG_GS) { flags |= SF_SEG_GS; cur.pos++; continue; }
                    if (ih == decl_attr_hash::H_SEG_FS) { flags |= SF_SEG_FS; cur.pos++; continue; }
                }
                break;
            }
            if (base_tid != UINT32_MAX && (flags & (SF_SEG_GS | SF_SEG_FS))) {
                if (base_tid < env->max_types && !env->types[base_tid].is_complete &&
                    (env->types[base_tid].kind == TY_STRUCT || env->types[base_tid].kind == TY_UNION)) {
                    ensure_type_complete(*env, cur.ts, base_tid, cur.dscr, 0);
                }
                base_tid = tu_make_addr_space(*env, base_tid, (flags & SF_SEG_GS) ? 1 : 2);
            }
            if (has_atomic_qual && base_tid != UINT32_MAX) base_tid = tu_make_atomic(*env, base_tid);
        } else {
            cur.pos = save_pre;
        }
    }

    // Block-scoped struct/union tag shadowing (C99 §6.2.1 / §6.7.2.3):
    // Keep inner `{ struct T { int z; }; }` private to the current block without mutating global env->tag_hash!
    {
        uint32_t p = cur.pos;
        uint16_t pre_fl = 0;
        while (p < cur.end) {
            uint8_t pk = __ldg(cur.kinds + p);
            if (pk == TK_CONST)    { pre_fl |= SF_CONST; p++; }
            else if (pk == TK_VOLATILE) { pre_fl |= SF_VOLATILE; p++; }
            else if (pk == TK_RESTRICT || pk == TK_INLINE) { p++; }
            else if (pk == TK_STATIC)   { pre_fl |= SF_STATIC; p++; }
            else if (pk == TK_EXTERN)   { pre_fl |= SF_EXTERN; p++; }
            else if (pk == TK_REGISTER) { pre_fl |= SF_REGISTER; p++; }
            else if (pk == TK_TYPEDEF)  { pre_fl |= SF_TYPEDEF; p++; }
            else break;
        }
        if (p + 1u < cur.end && (__ldg(cur.kinds + p) == TK_STRUCT || __ldg(cur.kinds + p) == TK_UNION) &&
            __ldg(cur.kinds + p + 1u) == TK_IDENT) {
            bool is_u = (__ldg(cur.kinds + p) == TK_UNION);
            uint32_t tag_p = p + 1u;
            uint32_t aft_p = p + 2u;
            uint8_t aft_k = (aft_p < cur.end) ? __ldg(cur.kinds + aft_p) : TK_EOF;
            if (aft_k == TK_LBRACE) {
                // Only shadow privately if this tag ALREADY exists in an outer scope (e.g., c-testsuite/00044.c)!
                // If it does NOT exist in outer env->tag_hash, let normal parse_type_specifiers register it
                // so self-referential local structs `struct S { struct S *p; int x; } s;` (00019.c) resolve cleanly!
                int32_t outer_tsid = tu_find_sym(*env, cur.src, env->tag_hash,
                                                 __ldg(cur.vals + tag_p), cur.src + __ldg(cur.offs + tag_p), __ldg(cur.lens + tag_p));
                if (outer_tsid >= 0) {
                    flags = pre_fl;
                    // Position cursor AT tag_p so parse_struct_or_union's `cur.pos++` skips the tag name
                    // and parses `{ ... }` into a fresh private TypeRec without clobbering env->tag_hash!
                    cur.pos = tag_p;
                    base_tid = parse_struct_or_union(cur, *env, is_u, flags, 1);
                    add_local_tag(__ldg(cur.vals + tag_p), __ldg(cur.offs + tag_p), __ldg(cur.lens + tag_p), base_tid, is_u ? 1u : 0u);
                    while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) {
                        if (cur.kind() == TK_CONST) flags |= SF_CONST;
                        if (cur.kind() == TK_VOLATILE) flags |= SF_VOLATILE;
                        cur.pos++;
                    }
                    skip_gnu_attrs(cur, *env, flags, align_ov, &base_attr.asm_off, &base_attr.asm_len, &base_attr);
                }
            } else if (aft_k == TK_SEMI && !(pre_fl & (SF_TYPEDEF | SF_EXTERN | SF_STATIC))) {
                uint32_t ntid = atomicAdd(&env->num_types, 1u);
                if (ntid < env->max_types) {
                    TypeRec tr{};
                    tr.kind = is_u ? TY_UNION : TY_STRUCT;
                    tr.is_complete = 0;
                    env->types[ntid] = tr;
                    add_local_tag(__ldg(cur.vals + tag_p), __ldg(cur.offs + tag_p), __ldg(cur.lens + tag_p), ntid, is_u ? 1u : 0u);
                }
                cur.pos = aft_p + 1u;
                return;
            } else if (num_ltags > 0) {
                int32_t lti = find_local_tag(__ldg(cur.vals + tag_p), cur.src + __ldg(cur.offs + tag_p), __ldg(cur.lens + tag_p));
                if (lti >= 0) {
                    flags = pre_fl;
                    base_tid = sc->ltags[lti].type_id;
                    cur.pos = aft_p;
                    while (cur.kind() == TK_CONST || cur.kind() == TK_VOLATILE || cur.kind() == TK_RESTRICT) {
                        if (cur.kind() == TK_CONST) flags |= SF_CONST;
                        if (cur.kind() == TK_VOLATILE) flags |= SF_VOLATILE;
                        cur.pos++;
                    }
                    skip_gnu_attrs(cur, *env, flags, align_ov, &base_attr.asm_off, &base_attr.asm_len, &base_attr);
                }
            }
        }
    }
    if (base_tid == UINT32_MAX) {
        base_tid = parse_type_specifiers(cur, *env, flags, align_ov, 0, &lt, &base_attr);
        // Handle trailing `_Atomic` / `constexpr` / `_Thread_local` after type specifier (`int _Atomic x;`)
        while (cur.pos < cur.end) {
            uint8_t tk = cur.kind();
            if (tk == TK_ATOMIC)    { has_atomic_qual = true; cur.pos++; continue; }
            if (tk == TK_CONSTEXPR) { is_constexpr = true; ce_tok = cur.pos; flags |= SF_CONST; cur.pos++; continue; }
            if (tk == TK_THREAD)    { is_tls = true; tls_tok = cur.pos; cur.pos++; continue; }
            if (tk == TK_CONST)     { flags |= SF_CONST; cur.pos++; continue; }
            if (tk == TK_VOLATILE)  { flags |= SF_VOLATILE; cur.pos++; continue; }
            if (tk == TK_RESTRICT)  { cur.pos++; continue; }
            break;
        }
        if (has_atomic_qual) base_tid = tu_make_atomic(*env, base_tid);
    }
    uint32_t spec_end = cur.pos;
    // Also detect TK_THREAD / TK_CONSTEXPR if parse_type_specifiers consumed them directly
    if (!is_tls || !is_constexpr) {
        int sbd = 0, spd = 0, sbrd = 0;
        for (uint32_t qp = spec_start; qp < spec_end; qp++) {
            uint8_t qk = __ldg(cur.kinds + qp);
            if (qk == TK_LBRACE) { sbd++; continue; }
            if (qk == TK_RBRACE) { if (sbd > 0) sbd--; continue; }
            if (qk == TK_LPAREN) { spd++; continue; }
            if (qk == TK_RPAREN) { if (spd > 0) spd--; continue; }
            if (qk == TK_LBRACK) { sbrd++; continue; }
            if (qk == TK_RBRACK) { if (sbrd > 0) sbrd--; continue; }
            if (sbd > 0 || spd > 0 || sbrd > 0) continue;
            if (qk == TK_THREAD)    { is_tls = true; if (tls_tok == UINT32_MAX) tls_tok = qp; }
            if (qk == TK_CONSTEXPR) { is_constexpr = true; if (ce_tok == UINT32_MAX) ce_tok = qp; flags |= SF_CONST; }
        }
    }
    if (is_tls && !(flags & (SF_STATIC | SF_EXTERN))) {
        emit_err_at(tls_tok != UINT32_MAX ? tls_tok : spec_start,
                    "function-scope '_Thread_local' variable must be 'static' or 'extern'");
    }
    if (is_constexpr) {
        uint32_t et = (ce_tok != UINT32_MAX) ? ce_tok : spec_start;
        if (flags & SF_EXTERN)   emit_err_at(et, "constexpr variable cannot be 'extern'");
        if (is_tls)              emit_err_at(et, "constexpr variable cannot be '_Thread_local'");
        if (flags & SF_VOLATILE) emit_err_at(et, "invalid qualifiers for 'constexpr' variable (volatile cannot be constexpr)");
        if (has_atomic_qual || (base_tid < env->max_types && env->types[base_tid].is_atomic)) {
            emit_err_at(et, "invalid qualifiers for 'constexpr' variable (_Atomic cannot be constexpr)");
        }
    }
    uint8_t base_td_cm = (uint8_t)(find_typedef_const_mask(spec_start, spec_end) | typeof_cm);
    if (cur.match(TK_SEMI)) return;

    while (cur.pos < cur.end && cur.kind() != TK_SEMI && cur.kind() != TK_EOF) {
        // Handle `typeof(vla) vla2;` preserving runtime VLA byte size & dynamic stack allocation!
        if (typeof_vla_li >= 0 && cur.kind() == TK_IDENT &&
            (cur.kind(1) == TK_SEMI || cur.kind(1) == TK_COMMA || cur.kind(1) == TK_ASSIGN)) {
            uint32_t vnt = cur.pos++;
            check_dup_local(vnt);
            const LocalVar& src_vla = sc->locals[typeof_vla_li];
            int32_t sz_slot = src_vla.known_sym_id;
            int32_t stride_slot = (src_vla.known_kind == 5u) ? (int32_t)src_vla.enum_val : 0;
            uint32_t vla_ptr_tid = src_vla.type_id;
            uint64_t nh = cur.ts->d_val[vnt];
            uint32_t no = cur.ts->d_off[vnt];
            uint32_t nl = cur.ts->d_len[vnt];
            if (flags & SF_TYPEDEF) {
                uint32_t elem_tid = (vla_ptr_tid < env->max_types && env->types[vla_ptr_tid].kind == TY_PTR)
                                    ? env->types[vla_ptr_tid].base : TID_I32;
                uint32_t td_tid = tu_make_array(*env, elem_tid, 1, true);
                add_local(nh, no, nl, td_tid, sz_slot, 2);
                if (num_ltypedefs < 128) sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, td_tid};
            } else {
                if (num_vla_sp < 32u) {
                    int32_t sp_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, sp_slot, RSP);
                    sc->vla_sp_slots[num_vla_sp] = sp_slot;
                    sc->vla_scope[num_vla_sp]    = scope_depth;
                    num_vla_sp++;
                }
                a.mov_rm64(RAX, RBP, sz_slot);
                a.add_ri64(RAX, 15);
                a.and_ri64(RAX, -16);
                a.sub_rr64(RSP, RAX);
                int32_t ptr_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, ptr_slot, RSP);
                add_local(nh, no, nl, vla_ptr_tid, ptr_slot, 4, (int64_t)stride_slot, stride_slot ? 5u : 0u, sz_slot);
                if (cur.match(TK_ASSIGN)) {
                    uint32_t init_tok = cur.pos;
                    if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_RBRACE) {
                        if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
                            emit_err_at(init_tok, "variable-sized object may not be initialized before C23");
                        }
                        cur.pos += 2u;
                        a.push(RDI); a.push(RCX);
                        a.mov_rm64(RDI, RBP, ptr_slot);
                        a.mov_rm64(RCX, RBP, sz_slot);
                        a.xor_rr32(RAX, RAX);
                        a.rep_stosb();
                        a.pop(RCX); a.pop(RDI);
                    } else {
                        emit_err_at(init_tok, "variable-sized object may not be initialized");
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
            continue;
        }
        // Check for C99 1D/2D VLA `Type name[runtime_expr]` or `Type name[d0][d1]` (and VLA `typedef`)!
        uint32_t name_tok = UINT32_MAX;
        bool is_vla = false;
        uint32_t vla_ndims = 0;
        uint32_t decl_tid = base_tid;
        if (cur.kind() == TK_IDENT && cur.kind(1) == TK_LBRACK && cur.kind(2) != TK_RBRACK) {
            // Probe all consecutive `[...]` dimensions after `IDENT` for any runtime expression (local/global var)
            uint32_t p = cur.pos + 1;
            while (p < cur.end && cur.ts->d_kind[p] == TK_LBRACK && vla_ndims < 2u) {
                p++; // skip '['
                int bd = 1;
                while (p < cur.end && bd > 0) {
                    uint8_t pk = cur.ts->d_kind[p];
                    if (pk == TK_LBRACK) bd++;
                    else if (pk == TK_RBRACK) { bd--; if (bd == 0) { p++; break; } }
                    else if (pk == TK_SIZEOF || pk == TK_ALIGNOF || pk == TK_BUILTIN_OFFSETOF || pk == TK_TYPEOF) {
                        p++;
                        if (p < cur.end && cur.ts->d_kind[p] == TK_LPAREN) {
                            int pd = 1; p++;
                            while (p < cur.end && pd > 0) {
                                uint8_t qk = cur.ts->d_kind[p];
                                if (qk == TK_LPAREN) pd++;
                                else if (qk == TK_RPAREN) pd--;
                                p++;
                            }
                            continue;
                        } else if (p < cur.end && cur.ts->d_kind[p] == TK_IDENT) {
                            p++;
                            continue;
                        }
                        continue;
                    }
                    else if (pk == TK_IDENT) {
                        int32_t li = find_local(cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                        if (li >= 0 && sc->locals[li].kind != 2 && sc->locals[li].kind != 3 &&
                            (sc->local_flags[li] & LVF_CONSTEXPR) == 0u) is_vla = true;
                        else if (li < 0) {
                            int32_t gs = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, cur.ts->d_val[p], cur.ts->d_src + cur.ts->d_off[p], cur.ts->d_len[p]);
                            if (gs >= 0 && env->syms[gs].kind == SYM_VAR && (env->syms[gs].sym_flags & SYMF_CONSTEXPR) == 0u) is_vla = true;
                        }
                    }
                    p++;
                }
                vla_ndims++;
            }
        }

        if (is_vla) {
            name_tok = cur.pos++;
            check_dup_local(name_tok);
            uint32_t esz = env->types[base_tid].size ? env->types[base_tid].size : 1;
            int32_t stride_slot = 0;
            cur.match(TK_LBRACK);
            gen_expr(depth + 1); // d0 in RAX
            cur.match(TK_RBRACK);
            if (vla_ndims == 2u && cur.match(TK_LBRACK)) {
                a.push(RAX); // save d0
                gen_expr(depth + 1); // d1 in RAX
                cur.match(TK_RBRACK);
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
                stride_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, stride_slot, RAX); // runtime row byte-stride = d1 * esz!
                a.pop(RCX);                        // d0
                a.imul_rr64(RAX, RCX);             // total bytes = d0 * row_stride
            } else {
                if (esz > 1) a.imul_rri64(RAX, RAX, (int32_t)esz);
            }
            int32_t sz_slot = alloc_stack(8, 8);
            a.mov_mr64(RBP, sz_slot, RAX); // save exact dynamic byte size for sizeof!
            uint64_t nh = cur.ts->d_val[name_tok];
            uint32_t no = cur.ts->d_off[name_tok];
            uint32_t nl = cur.ts->d_len[name_tok];
            if (flags & SF_TYPEDEF) {
                uint32_t td_tid = tu_make_array(*env, base_tid, 1, true);
                add_local(nh, no, nl, td_tid, sz_slot, 2);
                if (num_ltypedefs < 128) {
                    sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, td_tid};
                }
            } else {
                // Save RSP before VLA allocation for automatic restoration on scope exit / break / continue / backward goto!
                if (num_vla_sp < 32u) {
                    int32_t sp_slot = alloc_stack(8, 8);
                    a.mov_mr64(RBP, sp_slot, RSP);
                    sc->vla_sp_slots[num_vla_sp] = sp_slot;
                    sc->vla_scope[num_vla_sp]    = scope_depth;
                    num_vla_sp++;
                }
                a.add_ri64(RAX, 15);
                a.and_ri64(RAX, -16);
                a.sub_rr64(RSP, RAX);
                int32_t ptr_slot = alloc_stack(8, 8);
                a.mov_mr64(RBP, ptr_slot, RSP);
                uint8_t  vla_kk = (stride_slot != 0) ? 5u : 0u;
                add_local(nh, no, nl, tu_make_ptr(*env, base_tid), ptr_slot, 4, (int64_t)stride_slot, vla_kk, sz_slot);
                // C23 §6.7.10: VLA empty `{}` zero-initialization (`int a[n] = {};`)
                if (cur.match(TK_ASSIGN)) {
                    uint32_t init_tok = cur.pos;
                    if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_RBRACE) {
                        if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
                            emit_err_at(init_tok, "variable-sized object may not be initialized before C23");
                        }
                        cur.pos += 2u;
                        a.push(RDI); a.push(RCX);
                        a.mov_rm64(RDI, RBP, ptr_slot);
                        a.mov_rm64(RCX, RBP, sz_slot);
                        a.xor_rr32(RAX, RAX);
                        a.rep_stosb();
                        a.pop(RCX); a.pop(RDI);
                    } else {
                        emit_err_at(init_tok, "variable-sized object may not be initialized");
                        if (cur.kind() == TK_LBRACE) cur.skip_balanced(TK_LBRACE, TK_RBRACE);
                        else gen_assign(depth + 1);
                    }
                }
            }
            if (!cur.match(TK_COMMA)) break;
            continue;
        }

        uint32_t decl_tok_start = cur.pos;
        decl_tid = parse_declarator(cur, *env, base_tid, name_tok, false, 0, &lt);
        uint32_t decl_tok_end = cur.pos;
        DeclAttrInfo dattr = base_attr;
        uint16_t dflags = flags, dalign = align_ov;
        skip_gnu_attrs(cur, *env, dflags, dalign, &dattr.asm_off, &dattr.asm_len, &dattr);
        if ((dflags & SF_REGISTER) && ((dflags & SF_ALIGNAS) || dalign > 0)) {
            emit_err_at(name_tok != UINT32_MAX ? name_tok : spec_start,
                        "'_Alignas' cannot be specified on 'register' variable");
        }

        if (name_tok != UINT32_MAX) {
            uint64_t nh = cur.ts->d_val[name_tok];
            uint32_t no = cur.ts->d_off[name_tok];
            uint32_t nl = cur.ts->d_len[name_tok];

            if (flags & SF_TYPEDEF) {
                check_dup_local(name_tok);
                add_local(nh, no, nl, decl_tid, 0, 2);
                uint8_t td_cm = compute_decl_const_mask(cur.kinds, spec_start, decl_tok_end, base_td_cm);
                if (num_ltypedefs < 128) {
                    sc->ltypedefs[num_ltypedefs++] = {nh, tag_cur_off(no), nl, decl_tid, td_cm, {0, 0, 0}};
                }
            } else if (flags & SF_EXTERN || env->types[decl_tid].kind == TY_FUNC) {
                // Extern local declaration -> ensure global sym exists AND shadow any enclosing local variable!
                int32_t sid = tu_find_sym(*env, cur.ts->d_src, env->sym_hash, nh, cur.ts->d_src + no, nl);
                if (sid < 0) {
                    SymRec sr{};
                    sr.name_hash = nh; sr.name_off = tag_cur_off(no); sr.name_len = nl;
                    sr.type_id = decl_tid;
                    sr.kind = (env->types[decl_tid].kind == TY_FUNC) ? SYM_FUNC : SYM_VAR;
                    sr.linkage = LINK_EXTERN; sr.section = SEC_UNDEF;
                    if (is_tls) sr.sym_flags |= SYMF_TLS;
                    sid = tu_add_sym(*env, env->sym_hash, sr);
                } else if (is_tls) {
                    env->syms[sid].sym_flags |= SYMF_TLS;
                }
                if (sid >= 0 && (flags & SF_EXTERN) && env->types[decl_tid].kind != TY_FUNC) {
                    uint32_t use_tid = decl_tid;
                    if (!env->types[use_tid].is_complete && env->syms[sid].type_id < env->max_types &&
                        env->types[env->syms[sid].type_id].is_complete) {
                        use_tid = env->syms[sid].type_id;
                    }
                    add_local(nh, no, nl, use_tid, sid, 1);
                }
            } else if (flags & SF_STATIC) {
                // Static local variable -> emit into TU .data / .bss with unique synthetic name!
                check_dup_local(name_tok);
                bool has_init = cur.match(TK_ASSIGN);
                if (decl_tid < env->max_types && env->types[decl_tid].kind == TY_VOID) {
                    emit_err_slice_at(name_tok, "variable or field '", cur.src + no, nl, "' declared void");
                } else if (decl_tid < env->max_types && env->types[decl_tid].kind == TY_ARRAY &&
                           env->types[decl_tid].base < env->max_types &&
                           (!env->types[env->types[decl_tid].base].is_complete || env->types[env->types[decl_tid].base].kind == TY_VOID)) {
                    emit_err_at(name_tok, "array has incomplete element type");
                } else if (decl_tid < env->max_types && !env->types[decl_tid].is_complete &&
                           !(env->types[decl_tid].kind == TY_ARRAY && has_init)) {
                    emit_err_at(name_tok, "storage size of variable isn't known (incomplete type)");
                }
                if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                    uint32_t cnt = 0;
                    const TypeRec& bt = env->types[env->types[decl_tid].base];
                    if ((!ty_is_int(bt) && !ty_is_float(bt)) || !try_count_static_int_array_fast(cnt)) {
                        cnt = count_init_array_len(cur, *env);
                    }
                    decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                }
                const TypeRec& vt = env->types[decl_tid];
                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 1);
                if (dalign > vt.align) {
                    TypeRec tr = vt;
                    tr.align = dalign;
                    tr.ptr_tid = UINT32_MAX;
                    decl_tid = tu_alloc_type(*env, tr);
                }
                uint32_t sz = vt.size ? vt.size : 8;
                if (has_init && vt.kind == TY_STRUCT) sz += struct_flex_extra_bytes(cur, *env, decl_tid);

                // Create unique synthetic name "L$<func_sym>$<seq>" in env->synth_names
                uint32_t seq = static_seq++;
                char nbuf[64];
                int npos = 0;
                nbuf[npos++] = '.'; nbuf[npos++] = 'L'; nbuf[npos++] = 's';
                uint32_t v1 = func_sym_id, v2 = seq;
                char tmp[16]; int k = 0;
                do { tmp[k++] = '0' + (v1 % 10); v1 /= 10; } while (v1);
                while (k--) nbuf[npos++] = tmp[k];
                nbuf[npos++] = '_'; k = 0;
                do { tmp[k++] = '0' + (v2 % 10); v2 /= 10; } while (v2);
                while (k--) nbuf[npos++] = tmp[k];

                uint32_t soff = atomicAdd(&env->synth_used, (uint32_t)npos + 1);
                if (soff + npos < env->synth_cap) {
                    for (int c = 0; c < npos; c++) env->synth_names[soff + c] = nbuf[c];
                    env->synth_names[soff + npos] = '\0';
                }

                SymRec sr{};
                sr.name_hash = fnv1a_hash(nbuf, (uint32_t)npos);
                sr.name_off  = soff | 0x80000000u; // flag: lives in env->synth_names!
                sr.name_len  = (uint32_t)npos;
                sr.type_id   = decl_tid;
                sr.kind      = SYM_VAR;
                sr.linkage   = LINK_STATIC;
                sr.is_defined = 1;
                if (is_tls) sr.sym_flags |= SYMF_TLS;
                if (is_constexpr) sr.sym_flags |= SYMF_CONSTEXPR;
                if (decl_tid < env->max_types && env->types[decl_tid].is_atomic) sr.sym_flags |= SYMF_ATOMIC;
                if (is_constexpr && !has_init) {
                    emit_err_at(ce_tok != UINT32_MAX ? ce_tok : name_tok, "constexpr variable requires an initialized value");
                }

                if (has_init) {
                    // Check for GNU computed-goto label-address initializer (`static void *tab[] = { &&x, &&y };` or `{ &&a - &&b }`)!
                    bool has_lbl_addr = false;
                    if (cur.kind() == TK_LBRACE && cur.ts->d_match) {
                        uint32_t irb = __ldg(cur.ts->d_match + cur.pos);
                        if (irb != UINT32_MAX && irb < cur.end && (irb - cur.pos) < 32768u) {
                            for (uint32_t lp = cur.pos + 1u; lp + 1u < irb; lp++) {
                                if (__ldg(cur.kinds + lp) == TK_LAND && __ldg(cur.kinds + lp + 1u) == TK_IDENT) {
                                    has_lbl_addr = true; break;
                                }
                            }
                        }
                    } else if (cur.kind() == TK_LAND && cur.kind(1) == TK_IDENT) {
                        has_lbl_addr = true;
                    }
                    if (has_lbl_addr) {
                        // Place in .bss so static address persists across calls (e.g. `return l;`) and runtime-init on entry!
                        sr.section = SEC_BSS;
                        sr.val = (int64_t)tu_alloc_bss(*env, sz, al);
                        uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                        if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                        add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                        int32_t tmp_slot = alloc_stack(sz, al);
                        gen_local_init(decl_tid, tmp_slot, false, depth + 1);
                        a.push(RDI); a.push(RSI); a.push(RCX);
                        emit_sym_addr(RDI, sym_idx);
                        a.lea(RSI, RBP, tmp_slot, sz);
                        a.mov_ri64(RCX, sz);
                        a.rep_movsb();
                        a.pop(RCX); a.pop(RSI); a.pop(RDI);
                    } else {
                    uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                    uint8_t ssec = is_tls
                        ? tu_get_or_add_tls_sec(*env, cur.src, false, al)
                        : ((dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, false, al)
                            : SEC_DATA);
                    uint32_t doff = tu_alloc_data(*env, sz, al);
                    for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                    // Register symbol & local BEFORE emit_global_init so self-referential initializers
                    // (e.g. `LIST_HEAD_INIT(fn##_na.list)` in `register_nmi_handler`) resolve to `sym_idx`!
                    sr.section = ssec;
                    sr.val = (int64_t)doff;
                    uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                    if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                    if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                        uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                        if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, doff, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                    }
                    add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                    if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_RBRACE) {
                        if (!cf_is_c23(env->compile_flags) && tu_is_pedantic_err(*env)) {
                            emit_err_at(cur.pos, "ISO C forbids empty initializer braces before C23");
                        }
                        cur.pos += 2u;
                    } else {
                    bool deferred_init = false;
                    if (d_def_static && d_def_static_cnt && num_ltypedefs == 0 && cur.ts->d_match &&
                        cur.kind() == TK_LBRACE && env->types[decl_tid].kind == TY_ARRAY) {
                        const TypeRec& dat = env->types[decl_tid];
                        const TypeRec& det = env->types[dat.base];
                        bool d_fp = (det.kind == TY_F32 || det.kind == TY_F64);
                        uint32_t drb = __ldg(cur.ts->d_match + cur.pos);
                        if ((d_fp || (ty_is_int(det) && (det.size == 1 || det.size == 2 || det.size == 4 || det.size == 8))) &&
                            drb != UINT32_MAX && drb < cur.end && (drb - cur.pos) >= 8192u) {
                            uint32_t di = atomicAdd(d_def_static_cnt, 1u);
                            if (di < DEF_STATIC_CAP) {
                                uint8_t is_pch_ts = (pch_ts && cur.ts == pch_ts) ? 1u : 0u;
                                d_def_static[di] = { tu_id, doff, decl_tid, cur.pos, drb, dat.array_len, is_pch_ts, ssec, 0u };
                                cur.pos = drb + 1u;
                                deferred_init = true;
                            }
                        }
                    }
                    if (!deferred_init) {
                        uint32_t save_init_p = cur.pos;
                        if (!try_emit_static_int_array_fast(doff, decl_tid)) {
                            cur.pos = save_init_p;
                            for (uint32_t z = 0; z < sz && doff + z < env->data_cap; z++) env->data[doff + z] = 0;
                            LocalTypedefTable lt_g = get_ltabs();
                            emit_global_init(cur, *env, doff, decl_tid, 0, ssec, &lt_g);
                        }
                    }
                    }
                    }
                } else {
                    uint32_t sec_off_t = tag_cur_off(dattr.sec_off);
                    uint8_t ssec = is_tls
                        ? tu_get_or_add_tls_sec(*env, cur.src, true, al)
                        : ((dattr.sec_len > 0)
                            ? tu_get_or_add_custom_sec(*env, cur.src, sec_off_t, dattr.sec_len, false, (dflags & SF_CONST) != 0, true, al)
                            : SEC_BSS);
                    sr.section = ssec;
                    if (ssec >= SEC_FIRST_CUSTOM) sr.val = 0LL;
                    else if (ssec == SEC_DATA) sr.val = (int64_t)tu_alloc_data(*env, sz, al);
                    else if (ssec == SEC_RODATA) sr.val = (int64_t)tu_alloc_rodata(*env, sz, al);
                    else sr.val = (int64_t)tu_alloc_bss(*env, sz, al);
                    uint32_t sym_idx = atomicAdd(&env->num_syms, 1u);
                    if (sym_idx < env->max_syms) env->syms[sym_idx] = sr;
                    if (ssec >= SEC_FIRST_CUSTOM && env->cdata_items) {
                        uint32_t ci = atomicAdd(&env->num_cdata_items, 1u);
                        if (ci < env->max_cdata_items) env->cdata_items[ci] = {sym_idx, UINT32_MAX, sz, al, 0, (uint8_t)(ssec - SEC_FIRST_CUSTOM), {0,0,0}};
                    }
                    add_local(nh, no, nl, decl_tid, (int32_t)sym_idx, 1);
                }
                uint32_t prev_dv_st = sc->num_dbg_vars;
                if (num_locals > 0) {
                    uint8_t scm = compute_decl_const_mask(cur.kinds, spec_start, decl_tok_end, base_td_cm);
                    sc->local_const_mask[num_locals - 1] = scm & 0x3Fu;
                    if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > 0u &&
                        sc->dbg_vars[sc->num_dbg_vars - 1u].kind == (uint8_t)DBG_VAR_STATIC_SYM &&
                        sc->num_dbg_vars >= prev_dv_st) {
                        sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = scm & 0x3Fu;
                    }
                }
            } else {
                // Normal stack local variable
                check_dup_local(name_tok);
                bool has_init = cur.match(TK_ASSIGN);
                if (decl_tid < env->max_types && env->types[decl_tid].kind == TY_VOID) {
                    emit_err_slice_at(name_tok, "variable or field '", cur.src + no, nl, "' declared void");
                } else if (decl_tid < env->max_types && env->types[decl_tid].kind == TY_ARRAY &&
                           env->types[decl_tid].base < env->max_types &&
                           (!env->types[env->types[decl_tid].base].is_complete || env->types[env->types[decl_tid].base].kind == TY_VOID)) {
                    emit_err_at(name_tok, "array has incomplete element type");
                } else if (decl_tid < env->max_types && !env->types[decl_tid].is_complete &&
                           !(env->types[decl_tid].kind == TY_ARRAY && has_init)) {
                    emit_err_at(name_tok, "storage size of variable isn't known (incomplete type)");
                }
                if (has_init && env->types[decl_tid].kind == TY_ARRAY && !env->types[decl_tid].is_complete) {
                    uint32_t cnt = 0;
                    const TypeRec& bt = env->types[env->types[decl_tid].base];
                    bool wide_str_init = ty_is_int(bt) && (bt.size == 4) &&
                        ((cur.kind() == TK_STR && (scan_str_concat_kind(cur.pos) & (TF_WIDE | TF_CHAR32))) ||
                         (cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR && (scan_str_concat_kind(cur.pos + 1u) & (TF_WIDE | TF_CHAR32))));
                    bool u16_str_init = ty_is_int(bt) && (bt.size == 2) &&
                        ((cur.kind() == TK_STR && (scan_str_concat_kind(cur.pos) & TF_CHAR16)) ||
                         (cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR && (scan_str_concat_kind(cur.pos + 1u) & TF_CHAR16)));
                    bool u8_str_init = (bt.kind == TY_I8 || bt.kind == TY_U8) &&
                        ((cur.kind() == TK_STR && (scan_str_concat_kind(cur.pos) & TF_UTF8)) ||
                         (cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR && (scan_str_concat_kind(cur.pos + 1u) & TF_UTF8)));
                    bool braced_char_init = !u8_str_init && (bt.kind == TY_I8 || bt.kind == TY_U8) &&
                        (cur.kind() == TK_LBRACE && cur.kind(1) == TK_STR);
                    if (u16_str_init) {
                        uint32_t save_p = cur.pos;
                        if (cur.kind() == TK_LBRACE) cur.pos++;
                        uint32_t ulen = 0;
                        emit_utf16_str_rodata(ulen);
                        cnt = ulen;
                        cur.pos = save_p;
                    } else if (u8_str_init) {
                        uint32_t save_p = cur.pos;
                        if (cur.kind() == TK_LBRACE) cur.pos++;
                        uint32_t slen = 0;
                        emit_utf8_str_rodata(slen);
                        cnt = slen;
                        cur.pos = save_p;
                    } else if (wide_str_init) {
                        uint32_t sp = (cur.kind() == TK_LBRACE) ? (cur.pos + 1u) : cur.pos;
                        while (sp < cur.end && __ldg(cur.kinds + sp) == TK_STR) {
                            const char* s = cur.src + __ldg(cur.offs + sp);
                            uint32_t l = __ldg(cur.lens + sp);
                            uint32_t i = 0;
                            while (i < l && s[i] != '"') i++;
                            if (i < l) i++;
                            uint32_t e = (l > 0) ? (l - 1u) : 0u;
                            while (i < e) {
                                if (s[i] == '\\') {
                                    i++;
                                    if (i < e && (s[i] == 'u' || s[i] == 'U')) {
                                        int nd = (s[i] == 'u') ? 4 : 8;
                                        i++;
                                        for (int d = 0; d < nd && i < e; d++) {
                                            char c = s[i];
                                            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F')) i++;
                                            else break;
                                        }
                                    } else {
                                        (void)decode_escape_char(s, i, e);
                                    }
                                } else {
                                    uint8_t b0 = (uint8_t)s[i++];
                                    if ((b0 & 0xE0u) == 0xC0u && i < e) i++;
                                    else if ((b0 & 0xF0u) == 0xE0u && i + 1u < e) i += 2u;
                                    else if ((b0 & 0xF8u) == 0xF0u && i + 2u < e) i += 3u;
                                }
                                cnt++;
                            }
                            sp++;
                        }
                        cnt++; // NUL terminator
                    } else if (braced_char_init) {
                        uint32_t sp = cur.pos + 1u;
                        while (sp < cur.end && __ldg(cur.kinds + sp) == TK_STR) {
                            const char* s = cur.src + __ldg(cur.offs + sp);
                            uint32_t l = __ldg(cur.lens + sp);
                            uint32_t i = 1u, e = (l > 0) ? (l - 1u) : 0u;
                            while (i < e) {
                                if (s[i] == '\\') { i++; (void)decode_escape_char(s, i, e); }
                                else i++;
                                cnt++;
                            }
                            sp++;
                        }
                        cnt++; // NUL terminator
                    } else {
                        cnt = count_init_array_len(cur, *env);
                    }
                    decl_tid = tu_make_array(*env, env->types[decl_tid].base, cnt, true);
                }
                const TypeRec& vt = env->types[decl_tid];
                uint32_t al = (dalign > vt.align) ? dalign : (vt.align ? vt.align : 8);
                bool is_esc_loc = ty_is_agg(vt) || vt.kind == TY_ARRAY || vt.kind == TY_VA_LIST ||
                                  vt.size > 8u || (dflags & SF_VOLATILE) != 0 || vt.is_atomic ||
                                  local_addr_taken_ahead(cur.pos, nh, nl);
                int32_t slot = is_esc_loc ? alloc_stack_escaped(vt.size ? vt.size : 8, al)
                                          : alloc_stack(vt.size ? vt.size : 8, al);
                if ((dflags & SF_VOLATILE) || vt.is_atomic) {
                    // Mark volatile / _Atomic slot as address-taken so GPU RegAlloc NEVER promotes it!
                    a.lea(R11, RBP, slot, vt.size ? vt.size : 8);
                }
                uint8_t l_kk = 0;
                int32_t l_ksym = -1;
                int64_t l_kval = 0;
                // Local explicit register variable: `register unsigned long __val_gu asm("%rdx");` (get_user/put_user!)
                if ((dflags & SF_REGISTER) && dattr.asm_len > 0) {
                    const char* rn = tu_str_ptr(*env, cur.src, dattr.asm_off);
                    uint32_t rl = dattr.asm_len;
                    if (rl > 0 && rn[0] == '%') { rn++; rl--; }
                    int8_t rr = -1;
                    if (dev_streq_cstr(rn, rl, "rax") || dev_streq_cstr(rn, rl, "eax") || dev_streq_cstr(rn, rl, "ax") || dev_streq_cstr(rn, rl, "al")) rr = RAX;
                    else if (dev_streq_cstr(rn, rl, "rcx") || dev_streq_cstr(rn, rl, "ecx") || dev_streq_cstr(rn, rl, "cx") || dev_streq_cstr(rn, rl, "cl")) rr = RCX;
                    else if (dev_streq_cstr(rn, rl, "rdx") || dev_streq_cstr(rn, rl, "edx") || dev_streq_cstr(rn, rl, "dx") || dev_streq_cstr(rn, rl, "dl")) rr = RDX;
                    else if (dev_streq_cstr(rn, rl, "rbx") || dev_streq_cstr(rn, rl, "ebx") || dev_streq_cstr(rn, rl, "bx") || dev_streq_cstr(rn, rl, "bl")) rr = RBX;
                    else if (dev_streq_cstr(rn, rl, "rsi") || dev_streq_cstr(rn, rl, "esi") || dev_streq_cstr(rn, rl, "si")) rr = RSI;
                    else if (dev_streq_cstr(rn, rl, "rdi") || dev_streq_cstr(rn, rl, "edi") || dev_streq_cstr(rn, rl, "di")) rr = RDI;
                    else if (dev_streq_cstr(rn, rl, "rsp") || dev_streq_cstr(rn, rl, "esp")) rr = RSP;
                    else if (dev_streq_cstr(rn, rl, "rbp") || dev_streq_cstr(rn, rl, "ebp")) rr = RBP;
                    else if (dev_streq_cstr(rn, rl, "r8")  || dev_streq_cstr(rn, rl, "r8d"))  rr = R8;
                    else if (dev_streq_cstr(rn, rl, "r9")  || dev_streq_cstr(rn, rl, "r9d"))  rr = R9;
                    else if (dev_streq_cstr(rn, rl, "r10") || dev_streq_cstr(rn, rl, "r10d")) rr = R10;
                    else if (dev_streq_cstr(rn, rl, "r11") || dev_streq_cstr(rn, rl, "r11d")) rr = R11;
                    else if (dev_streq_cstr(rn, rl, "r12") || dev_streq_cstr(rn, rl, "r12d")) rr = R12;
                    else if (dev_streq_cstr(rn, rl, "r13") || dev_streq_cstr(rn, rl, "r13d")) rr = R13;
                    else if (dev_streq_cstr(rn, rl, "r14") || dev_streq_cstr(rn, rl, "r14d")) rr = R14;
                    else if (dev_streq_cstr(rn, rl, "r15") || dev_streq_cstr(rn, rl, "r15d")) rr = R15;
                    if (rr >= 0) { l_kk = 3; l_ksym = (int32_t)rr; }
                }
                // GNU `__attribute__((cleanup(fn)))` (Linux 6.12 `guard()` / `scoped_guard()` / `CLASS()`!)
                if (l_kk == 0 && dattr.cleanup_len > 0) {
                    int32_t csid = tu_find_sym(*env, cur.src, env->sym_hash,
                                               dattr.cleanup_hash, cur.src + dattr.cleanup_off, dattr.cleanup_len);
                    if (csid >= 0) {
                        l_kk = 4;
                        l_ksym = csid;
                        env->syms[csid].is_referenced |= 1u;
                    }
                }
                if (l_kk == 0 && has_init && !ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                    if (!is_kernel_model()) {
                        uint8_t ik0 = cur.kind();
                        uint8_t ik1 = cur.kind(1);
                        if ((ik0 == TK_INT || ik0 == TK_CHAR) && (ik1 == TK_SEMI || ik1 == TK_COMMA) &&
                            !ty_is_float(vt) && !(dflags & SF_VOLATILE) && !vt.is_atomic) {
                            l_kk = 1; l_kval = (int64_t)cur.tok_val();
                        }
                    } else {
                    uint32_t is = cur.pos, ie = cur.pos;
                    int pd = 0, bd = 0;
                    while (ie < cur.end) {
                        uint8_t tk = cur.kinds[ie];
                        if (tk == TK_LPAREN) pd++;
                        else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                        else if (tk == TK_LBRACE) bd++;
                        else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                        else if ((tk == TK_COMMA || tk == TK_SEMI) && pd == 0 && bd == 0) break;
                        ie++;
                    }
                    uint32_t gsid = 0; int64_t gadd = 0;
                    int64_t cval = 0;
                    if (!ty_is_float(vt) && !(dflags & SF_VOLATILE) && !vt.is_atomic && if_cond_maybe_const(is, ie) && is_range_const_bool(is, ie, cval)) {
                        l_kk = 1; l_kval = cval;
                    } else if ((vt.kind == TY_I8 || vt.kind == TY_I16 || vt.kind == TY_I32 || vt.kind == TY_I64) && !(dflags & SF_VOLATILE) && !vt.is_atomic &&
                               is < ie && cur.kinds[is] == TK_BUILTIN_OBJ_SIZE && is + 1 < ie && cur.kinds[is + 1] == TK_LPAREN) {
                        // `int sz = __builtin_object_size(addr, type)`: fold unknown size to -1 (type 0/1) or 0 (type 2/3)
                        // for signed integer locals (e.g. Linux `check_copy_size` eliminating `__bad_copy_from`/`__bad_copy_to`).
                        TokCursor oc{cur.ts, is + 2, ie, cur.dscr};
                        int d = 0;
                        while (oc.pos < oc.end) {
                            uint8_t tk = oc.kind();
                            if (tk == TK_LPAREN) d++;
                            else if (tk == TK_RPAREN) { if (d == 0) break; d--; }
                            else if (tk == TK_COMMA && d == 0) break;
                            oc.pos++;
                        }
                        int64_t os_type = 0;
                        if (oc.match(TK_COMMA)) os_type = parse_const_expr(oc, *env, 0);
                        if (!(os_type & 1)) {  // type 1/3 can be known: see TK_BUILTIN_OBJ_SIZE
                            l_kk = 1;
                            l_kval = (os_type & 2) ? 0LL : -1LL;
                        }
                    } else if (try_extract_global_sym_expr(is, ie, false, gsid, gadd)) {
                        l_kk = 2; l_ksym = (int32_t)gsid; l_kval = gadd;
                    }
                    }
                }
                uint32_t prev_dv_loc = sc->num_dbg_vars;
                add_local(nh, no, nl, decl_tid, slot, 0, l_kval, l_kk, l_ksym);
                // Record const qualifier mask, register flag, & char-signedness kind for C11 _Generic & diagnostics!
                uint8_t local_cm = 0u;
                if (num_locals > 0) {
                    bool base_c = ((dflags & SF_CONST) != 0) || ((base_td_cm & 1u) != 0u);
                    bool base_v = ((dflags & SF_VOLATILE) != 0);
                    bool has_signed = false, has_unsigned = false, has_char = false, has_double = false;
                    int nlong = 0;
                    int sp_bd = 0, sp_pd = 0, sp_brd = 0;
                    for (uint32_t qp = spec_start; qp < spec_end; qp++) {
                        uint8_t qk = __ldg(cur.kinds + qp);
                        if (qk == TK_LBRACE) { sp_bd++; continue; }
                        if (qk == TK_RBRACE) { if (sp_bd > 0) sp_bd--; continue; }
                        if (qk == TK_LPAREN) { sp_pd++; continue; }
                        if (qk == TK_RPAREN) { if (sp_pd > 0) sp_pd--; continue; }
                        if (qk == TK_LBRACK) { sp_brd++; continue; }
                        if (qk == TK_RBRACK) { if (sp_brd > 0) sp_brd--; continue; }
                        if (sp_bd > 0 || sp_pd > 0 || sp_brd > 0) continue;
                        if (qk == TK_CONST) base_c = true;
                        else if (qk == TK_VOLATILE) base_v = true;
                        else if (qk == TK_SIGNED) has_signed = true;
                        else if (qk == TK_UNSIGNED) has_unsigned = true;
                        else if (qk == TK_CHAR_KW) has_char = true;
                        else if (qk == TK_LONG) nlong++;
                        else if (qk == TK_DOUBLE) has_double = true;
                    }
                    uint8_t p_const[6] = {0, 0, 0, 0, 0, 0};
                    uint8_t p_vol[6]   = {0, 0, 0, 0, 0, 0};
                    int nstars = 0, pd = 0, brd = 0;
                    for (uint32_t qp = decl_tok_start; qp < decl_tok_end; qp++) {
                        uint8_t qk = __ldg(cur.kinds + qp);
                        if (qk == TK_LPAREN) { pd++; continue; }
                        if (qk == TK_RPAREN) { if (pd > 0) pd--; continue; }
                        if (qk == TK_LBRACK) { brd++; continue; }
                        if (qk == TK_RBRACK) { if (brd > 0) brd--; continue; }
                        if (pd > 0 || brd > 0) continue;
                        if (qk == TK_STAR) { if (nstars < 6) nstars++; }
                        else if (qk == TK_CONST) {
                            if (nstars == 0) base_c = true;
                            else if (nstars <= 6) p_const[nstars - 1] = 1u;
                        }
                        else if (qk == TK_VOLATILE) {
                            if (nstars == 0) base_v = true;
                            else if (nstars <= 6) p_vol[nstars - 1] = 1u;
                        }
                    }
                    uint8_t cm = (nstars < 6) ? (uint8_t)((base_td_cm << nstars) & 0x3Fu) : 0u;
                    uint8_t vm = 0u;
                    if (base_c && nstars < 6) cm |= (uint8_t)(1u << nstars);
                    if (base_v && nstars < 6) vm |= (uint8_t)(1u << nstars);
                    for (int si = 0; si < nstars; si++) {
                        int depth_from_top = nstars - 1 - si;
                        if (p_const[si] && depth_from_top < 6) cm |= (uint8_t)(1u << depth_from_top);
                        if (p_vol[si]   && depth_from_top < 6) vm |= (uint8_t)(1u << depth_from_top);
                    }
                    local_cm = (cm & 0x3Fu) | (is_constexpr ? 1u : 0u);
                    uint8_t ck = has_char ? (has_signed ? 1u : (has_unsigned ? 3u : 2u)) : 0u;
                    sc->local_const_mask[num_locals - 1] = (uint8_t)((ck << 6) | local_cm);
                    if (cf_has_full_debug(env->compile_flags) && sc->num_dbg_vars > prev_dv_loc) {
                        sc->dbg_vars[sc->num_dbg_vars - 1u].const_mask = local_cm & 0x3Fu;
                    }
                    sc->local_vol_mask[num_locals - 1]   = (uint8_t)(vm & 0x3Fu);
                    if (vm != 0u || (dflags & SF_VOLATILE) != 0u) func_has_volatile = true;
                    if (dflags & SF_REGISTER) sc->local_flags[num_locals - 1] |= LVF_REGISTER;
                    if (is_constexpr) {
                        sc->local_flags[num_locals - 1] |= LVF_CONSTEXPR;
                        if (cf_has_full_debug(env->compile_flags) && l_kk == 1u && sc->num_dbg_vars > 0u) {
                            sc->dbg_vars[sc->num_dbg_vars - 1u].kind = (uint8_t)DBG_VAR_CONST_VAL;
                            sc->dbg_vars[sc->num_dbg_vars - 1u].const_val = l_kval;
                        }
                    }
                    if (!has_double && nstars == 0) {
                        if (nlong >= 2) sc->local_flags[num_locals - 1] |= LVF_LLONG;
                        else if (nlong == 1) sc->local_flags[num_locals - 1] |= LVF_LONG;
                    }
                }
                if (is_constexpr) {
                    if (!has_init) {
                        emit_err_at(ce_tok != UINT32_MAX ? ce_tok : name_tok, "constexpr variable requires an initialized value");
                    } else if (!ty_is_agg(vt) && vt.kind != TY_ARRAY && !ty_is_float(vt)) {
                        uint32_t init_tok = cur.pos;
                        int64_t ce_val = 0;
                        bool ce_ok = false;
                        if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_RBRACE) {
                            cur.pos += 2u;
                            ce_val = 0;
                            ce_ok = true;
                        } else {
                            bool braced = cur.match(TK_LBRACE);
                            uint32_t is = cur.pos, ie = cur.pos;
                            int pd = 0, bd = 0, sd = 0;
                            while (ie < cur.end) {
                                uint8_t tk = __ldg(cur.kinds + ie);
                                if (tk == TK_LPAREN) pd++;
                                else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                                else if (tk == TK_LBRACE) bd++;
                                else if (tk == TK_RBRACE) { if (bd > 0) bd--; else break; }
                                else if (tk == TK_LBRACK) sd++;
                                else if (tk == TK_RBRACK) { if (sd > 0) sd--; else break; }
                                else if (pd == 0 && bd == 0 && sd == 0 && (tk == TK_COMMA || tk == TK_SEMI)) break;
                                ie++;
                            }
                            cur.pos = ie;
                            if (braced) { cur.match(TK_COMMA); cur.match(TK_RBRACE); }
                            ce_ok = eval_strict_int_const_expr(is, ie, ce_val);
                        }
                        if (!ce_ok) {
                            emit_err_at(init_tok, "constexpr initializer element is not constant");
                        } else {
                            if (vt.kind == TY_BOOL) ce_val = (ce_val != 0) ? 1 : 0;
                            else if (vt.kind == TY_I8) ce_val = (int8_t)ce_val;
                            else if (vt.kind == TY_U8) ce_val = (uint8_t)ce_val;
                            else if (vt.kind == TY_I16) ce_val = (int16_t)ce_val;
                            else if (vt.kind == TY_U16) ce_val = (uint16_t)ce_val;
                            else if (vt.kind == TY_I32) ce_val = (int32_t)ce_val;
                            else if (vt.kind == TY_U32) ce_val = (uint32_t)ce_val;
                            if (num_locals > 0) {
                                uint32_t li = num_locals - 1u;
                                sc->locals[li].known_kind = 1;
                                sc->locals[li].enum_val   = ce_val;
                                register_const_local(li);
                            }
                            a.mov_ri64(RAX, (uint64_t)ce_val);
                            emit_store(decl_tid, RBP, slot);
                        }
                    } else if (ty_is_agg(vt) || vt.kind == TY_ARRAY) {
                        uint32_t init_tok = cur.pos;
                        uint32_t csz = vt.size ? vt.size : 8u;
                        uint32_t roff = tu_alloc_rodata(*env, csz, al);
                        for (uint32_t z = 0; z < csz && roff + z < env->rodata_cap; z++) env->rodata[roff + z] = 0;
                        if (!eval_constexpr_init_bytes(decl_tid, env->rodata, env->rodata_cap, roff, 0)) {
                            emit_err_at(init_tok, "constexpr initializer element is not constant");
                        } else {
                            if (num_locals > 0) {
                                uint32_t li = num_locals - 1u;
                                sc->locals[li].known_kind   = 7;
                                sc->locals[li].known_sym_id = (int32_t)roff;
                            }
                            a.push(RDI); a.push(RSI); a.push(RCX);
                            a.lea_rip_reloc(RSI, roff, 0, REL_RODATA);
                            a.lea(RDI, RBP, slot, csz);
                            a.mov_ri64(RCX, csz);
                            a.rep_movsb();
                            a.pop(RCX); a.pop(RSI); a.pop(RDI);
                        }
                    } else {
                        // Float/double constexpr
                        uint32_t init_tok = cur.pos;
                        double dv = 0.0;
                        bool fp_ok = false;
                        if (cur.kind() == TK_LBRACE && cur.kind(1) == TK_RBRACE) { cur.pos += 2u; dv = 0.0; fp_ok = true; }
                        else {
                            uint32_t is = cur.pos, ie = cur.pos;
                            int pd = 0;
                            while (ie < cur.end) {
                                uint8_t tk = __ldg(cur.kinds + ie);
                                if (tk == TK_LPAREN) pd++;
                                else if (tk == TK_RPAREN) { if (pd > 0) pd--; else break; }
                                else if (pd == 0 && (tk == TK_COMMA || tk == TK_SEMI)) break;
                                ie++;
                            }
                            cur.pos = ie;
                            fp_ok = try_eval_fast_const_fp(is, ie, dv);
                        }
                        if (!fp_ok) emit_err_at(init_tok, "constexpr initializer element is not constant");
                        else {
                            uint64_t bits = 0; memcpy(&bits, &dv, 8);
                            emit_float_imm(bits, vt.kind == TY_F32);
                            emit_store(decl_tid, RBP, slot);
                        }
                    }
                } else if (has_init) {
                    bool fast_init_done = false;
                    uint32_t init_tok = cur.pos;
                    if (!ty_is_agg(vt) && vt.kind != TY_ARRAY && cur.kind() != TK_LBRACE) {
                        uint32_t r_next = 0, r_tid = 0; int64_t r_iv = 0; int32_t r_slot = 0, r_li = -1;
                        if (try_peek_imm_leaf(r_next, r_iv, r_tid)) {
                            uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA) {
                                ExprVal iev{r_tid, false, 0, 0, 0, 0, 0, (r_iv == 0) ? (uint8_t)LVF_NULL_CONST : (uint8_t)0u, UINT32_MAX};
                                check_assign_compat(decl_tid, local_cm, iev, init_tok, false);
                                a.mov_ri64(RAX, (uint64_t)r_iv);
                                emit_cast(r_tid, decl_tid);
                                emit_store(decl_tid, RBP, slot);
                                cur.pos = r_next;
                                fast_init_done = true;
                            }
                        } else if (try_peek_local_scalar_leaf(r_next, r_slot, r_tid, &r_li)) {
                            uint8_t nk = (r_next < cur.end) ? __ldg(cur.kinds + r_next) : TK_EOF;
                            if (nk == TK_SEMI || nk == TK_COMMA) {
                                uint8_t rcm = (r_li >= 0) ? (sc->local_const_mask[r_li] & 0x3Fu) : 0u;
                                ExprVal lev{r_tid, true, 0, 0, 0, 0, rcm, 0, init_tok};
                                check_assign_compat(decl_tid, local_cm, lev, init_tok, false);
                                emit_load(r_tid, RBP, r_slot);
                                emit_cast(r_tid, decl_tid);
                                emit_store(decl_tid, RBP, slot);
                                cur.pos = r_next;
                                fast_init_done = true;
                            }
                        }
                    }
                    if (!fast_init_done) gen_local_init(decl_tid, slot, false, depth + 1);
                }
            }
        }
        if (!cur.match(TK_COMMA)) break;
    }
    expect_tok(TK_SEMI, "expected ',' or ';' at end of declaration");
}

