#pragma once
#include "frontend/preprocess/pp_expand_common.cuh"

template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips = nullptr, int num_skips = 0);


template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_expand_nr_segs(
    PpExpCtx& ctx, uint32_t line_no, const VfsMacroDef& m,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth)
{
    const PpVfsShared& sh = *ctx.sh;
    const char* body = sh.text + m.body_off;
    const VfsNrSeg* segs = sh.nr_segs + m.nr_seg_off;
    uint32_t nseg = m.nr_seg_cnt;
    const char* p_ptr[8];
    uint32_t    p_off[8];
    uint32_t    p_len[8];
    uint8_t     p_st[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (uint32_t s = 0; s < nseg; s++) {
        VfsNrSeg sg = segs[s];
        if (sg.lit_len) {
            if (s > 0u && out.len > 0 && out.len <= out.cap &&
                pp_tokens_would_fuse((unsigned char)out.buf[out.len - 1], (unsigned char)body[sg.lit_off])) {
                out.putc(' ');
            }
            out.puts(body + sg.lit_off, sg.lit_len);
        }
        int pidx = sg.param_idx;
        if (pidx >= 0 && pidx < nargs) {
            if (pidx < 8 && p_st[pidx] == 1) {
                if (p_len[pidx]) {
                    if (out.len > 0 && out.len <= out.cap &&
                        pp_tokens_would_fuse((unsigned char)out.buf[out.len - 1], (unsigned char)p_ptr[pidx][0])) {
                        out.putc(' ');
                    }
                    out.puts(p_ptr[pidx], p_len[pidx]);
                }
            } else if (pidx < 8 && p_st[pidx] == 2) {
                if (p_len[pidx] && out.len > 0 && out.len <= out.cap &&
                    pp_tokens_would_fuse((unsigned char)out.buf[out.len - 1], (unsigned char)out.buf[p_off[pidx]])) {
                    out.putc(' ');
                }
                out.puts(out.buf + p_off[pidx], p_len[pidx]);
            } else {
                const char* a = arg_buf + arg_off[pidx];
                uint32_t al = arg_len[pidx];
                while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                if (al == 0) {
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = 0; p_st[pidx] = 1; }
                } else if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                    if (out.len > 0 && out.len <= out.cap &&
                        pp_tokens_would_fuse((unsigned char)out.buf[out.len - 1], (unsigned char)a[0])) {
                        out.putc(' ');
                    }
                    out.puts(a, al);
                    if (pidx < 8) { p_ptr[pidx] = a; p_len[pidx] = al; p_st[pidx] = 1; }
                } else {
                    if (out.len > 0 && out.len <= out.cap) {
                        unsigned char prev_c = (unsigned char)out.buf[out.len - 1];
                        if (!is_space_ch(prev_c) && prev_c != '(' && prev_c != ',' && prev_c != ';') out.putc(' ');
                    }
                    uint32_t s0 = out.len;
                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                    if (pidx < 8 && !out.overflow && out.len <= out.cap) {
                        p_off[pidx] = s0;
                        p_len[pidx] = out.len - s0;
                        p_st[pidx]  = 2;
                    }
                }
            }
        }
    }
}

// Substitute params, handle # and ##, then rescan with hideset U {mid}
template <bool TRACK_MUT = false>
__device__ __noinline__ void pp_substitute_and_expand(
    PpExpCtx& ctx, uint32_t line_no, int32_t mid,
    const char* arg_buf, const uint32_t* arg_off, const uint32_t* arg_len, int nargs,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    uint32_t pre_exp_mask = 0u)
{
    const PpVfsShared& sh = *ctx.sh;
    PpScratch& scr = *ctx.scr;

    const VfsMacroDef& m = sh.defs[ctx.st->macros[mid].def_id];
    const char* body = sh.text + m.body_off;
    uint32_t blen = m.body_len;
    if (blen == 0) return;

    // Ultra-fast path 1: 1-param numeric paste suffix (e.g. UINT64_C(0x1000001) -> 0x1000001UL)!
    if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1) {
        const char* a = arg_buf + arg_off[0];
        uint32_t al = arg_len[0];
        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
        if (al > 0 && is_digit_ch((unsigned char)a[0])) {
            bool simple_num = true;
            for (uint32_t q = 1; q < al; q++) {
                if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
            }
            if (simple_num) {
                out.puts(a, al);
                out.puts(body + m.paste_sfx_off, m.paste_sfx_len);
                return;
            }
        }
    }

    // Ultra-fast path 2: VMD_FUNC_NO_RESCAN -> emit directly into `out`!
    if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr) {
        if (sh.nr_segs && m.nr_seg_cnt > 0) {
            pp_expand_nr_segs<TRACK_MUT>(ctx, line_no, m, arg_buf, arg_off, arg_len, nargs, out, hideset, hs_len, depth);
            return;
        }
        uint64_t p_fchar_mask = 0;
        {
            int tot = m.num_params + (m.has_named_va ? 1 : 0);
            for (int k = 0; k < tot; k++) {
                unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
                p_fchar_mask |= (1ULL << (fc & 63u));
            }
            if (m.is_variadic && !m.has_named_va) p_fchar_mask |= (1ULL << ('_' & 63u));
        }
        uint32_t arg_memo_off[4];
        uint32_t arg_memo_len[4];
        uint8_t  arg_memo_st[4] = {0, 0, 0, 0};
        bool is_1p = (m.num_params == 1 && !m.is_variadic);
        const char*   p0_str = nullptr;
        uint32_t      p0_len = 0u;
        unsigned char p0_fc  = 0;
        if (is_1p) {
            const VfsMacroParam& pr = sh.params[m.param_start];
            p0_str = sh.text + pr.off;
            p0_len = pr.len;
            p0_fc  = (unsigned char)p0_str[0];
        }
        uint32_t i = 0;
        while (i < blen) {
            unsigned char c = (unsigned char)body[i];
            uint8_t cc = PP_CC[c];
            if (cc == 0) {
                uint32_t s = i++;
                while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
                out.puts(body + s, i - s);
                continue;
            }
            if (cc == 1) {
                int pidx = -1;
                uint32_t j = i + 1;
                if (is_1p) {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                    if (!(j < blen && pp_is_lit_prefix_for_quote(body + i, j - i, body[j])) &&
                        c == p0_fc && (j - i) == p0_len && (p0_len == 1u || dev_streq(p0_str, p0_len, body + i, p0_len))) {
                        pidx = 0;
                    }
                } else if (p_fchar_mask & (1ULL << (c & 63u))) {
                    uint64_t ih = 14695981039346656037ULL;
                    ih ^= c; ih *= 1099511628211ULL;
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                        ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                    }
                    if (!(j < blen && pp_is_lit_prefix_for_quote(body + i, j - i, body[j]))) {
                        pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                    }
                } else {
                    while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                }
                if (j < blen && pp_is_lit_prefix_for_quote(body + i, j - i, body[j])) {
                    char q = body[j++];
                    while (j < blen && body[j] != q) {
                        if (body[j] == '\\' && j + 1 < blen) j += 2;
                        else j++;
                    }
                    if (j < blen) j++;
                    out.puts(body + i, j - i);
                    i = j;
                    continue;
                }
                if (pidx >= 0) {
                    if (pidx < nargs) {
                        if (pidx < 4 && arg_memo_st[pidx]) {
                            out.puts(out.buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        } else {
                            const char* a = arg_buf + arg_off[pidx];
                            uint32_t al = arg_len[pidx];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            uint32_t s0 = out.len;
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, out, hideset, hs_len, depth + 1);
                                }
                            }
                            if (pidx < 4 && !out.overflow && out.len <= out.cap) {
                                arg_memo_off[pidx] = s0;
                                arg_memo_len[pidx] = out.len - s0;
                                arg_memo_st[pidx]  = 1;
                            }
                        }
                    }
                } else {
                    out.puts(body + i, j - i);
                }
                i = j;
                continue;
            }
            if (cc == 2) {
                uint32_t j = i + 1;
                while (j < blen && (is_ident_cont_ch((unsigned char)body[j]) || body[j] == '.')) j++;
                out.puts(body + i, j - i);
                i = j;
                continue;
            }
            if (c == '"' || c == '\'') {
                char q = (char)c;
                uint32_t s = i++;
                while (i < blen && body[i] != q) {
                    if (body[i] == '\\' && i + 1 < blen) i += 2;
                    else i++;
                }
                if (i < blen) i++;
                out.puts(body + s, i - s);
                continue;
            }
            out.putc((char)c);
            i++;
        }
        return;
    }

    // Build 64-bit first-char bitmask of parameter names: rejects non-param identifiers in 1 cycle (ZERO FNV-1a)!
    uint64_t p_fchar_mask = 0;
    if (m.num_params >= 0) {
        int tot = m.num_params + (m.has_named_va ? 1 : 0);
        for (int k = 0; k < tot; k++) {
            unsigned char fc = (unsigned char)sh.text[sh.params[m.param_start + k].off];
            p_fchar_mask |= (1ULL << (fc & 63u));
        }
        if (m.is_variadic) p_fchar_mask |= (1ULL << ('_' & 63u));
    }

    int8_t va_opt_st = 0; // 0=unknown, 1=empty, 2=non-empty
    auto check_va_nonempty = [&]() -> bool {
        if (va_opt_st != 0) return (va_opt_st == 2);
        int va_idx = m.num_params;
        if (va_idx >= nargs) { va_opt_st = 1; return false; }
        const char* vp = arg_buf + arg_off[va_idx];
        uint32_t vl = arg_len[va_idx];
        if (!pp_slice_has_tokens_ni(vp, vl)) { va_opt_st = 1; return false; }
        if (!pp_slice_needs_expand<TRACK_MUT>(vp, vl, ctx.bloom, ctx.gbloom, false, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
            va_opt_st = 2; return true;
        }
        uint32_t vm = scr.mark(), vcap = 0;
        char* vbuf = scr.alloc(2048u, vcap);
        if (vcap > 1u) {
            PpOutBuf vout{vbuf, vcap - 1u, 0u, false};
            pp_expand_buffer<TRACK_MUT>(ctx, line_no, vp, vl, vout, hideset, hs_len, depth + 1);
            uint32_t vlen = (vout.len < vcap) ? vout.len : (vcap - 1u);
            va_opt_st = pp_slice_has_tokens_ni(vbuf, vlen) ? 2 : 1;
        } else {
            va_opt_st = 2;
        }
        scr.restore(vm);
        return (va_opt_st == 2);
    };

    auto subst_va_opt_slice = [&](uint32_t os, uint32_t oe, PpOutBuf& dst, bool init_paste = false, bool trail_paste = false) {
        uint32_t p = os;
        bool p_paste = init_paste;
        while (p < oe) {
            unsigned char ch = (unsigned char)body[p];
            if (is_space_ch(ch)) {
                uint32_t q = p + 1u;
                while (q < oe && is_space_ch((unsigned char)body[q])) q++;
                bool nxp = (q + 1u < oe && body[q] == '#' && body[q + 1u] == '#');
                if (!p_paste && !nxp) dst.putc(' ');
                p = q; continue;
            }
            if (ch == '#' && p + 1u < oe && body[p + 1u] == '#') {
                p += 2u;
                while (p < oe && (body[p] == ' ' || body[p] == '\t')) p++;
                while (dst.len > 0 && dst.len <= dst.cap && (dst.buf[dst.len - 1u] == ' ' || dst.buf[dst.len - 1u] == '\t')) dst.len--;
                p_paste = true; continue;
            }
            if (ch == '#') {
                p_paste = false; p++;
                while (p < oe && (body[p] == ' ' || body[p] == '\t')) p++;
                if (p < oe && is_ident_start_ch((unsigned char)body[p])) {
                    uint32_t q = p + 1u;
                    while (q < oe && is_ident_cont_ch((unsigned char)body[q])) q++;
                    int pi = pp_find_param_idx(m, sh, body + p, q - p, fnv1a_hash(body + p, q - p));
                    if (pi >= 0) {
                        bool v = (pi < nargs);
                        pp_emit_arg_stringified(arg_buf, v ? arg_off[pi] : 0u, v ? arg_len[pi] : 0u, v, dst);
                        p = q; continue;
                    }
                }
                dst.putc('#'); continue;
            }
            if (ch == '"' || (ch == '\'' && !pp_is_digit_sep_quote(body, p, os))) {
                p_paste = false;
                uint32_t ss = p++;
                while (p < oe && body[p] != (char)ch) { if (body[p] == '\\' && p + 1u < oe) p += 2u; else p++; }
                if (p < oe) p++;
                dst.puts(body + ss, p - ss); continue;
            }
            if (is_ident_start_ch(ch)) {
                uint32_t q = p + 1u;
                while (q < oe && is_ident_cont_ch((unsigned char)body[q])) q++;
                int pi = pp_find_param_idx(m, sh, body + p, q - p, fnv1a_hash(body + p, q - p));
                uint32_t rq = q;
                while (rq < oe && (body[rq] == ' ' || body[rq] == '\t')) rq++;
                bool nxp = (rq + 1u < oe && body[rq] == '#' && body[rq + 1u] == '#') || (trail_paste && rq >= oe);
                bool padj = p_paste || nxp;
                p_paste = false;
                if (pi >= 0) {
                    if (pi < nargs) {
                        const char* a = arg_buf + arg_off[pi];
                        uint32_t al = arg_len[pi];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1u])) al--;
                        if (padj) {
                            dst.puts(a, al);
                        } else if (al > 0) {
                            if (dst.len > 0 && dst.len <= dst.cap && pp_tokens_would_fuse((unsigned char)dst.buf[dst.len - 1u], (unsigned char)a[0])) dst.putc(' ');
                            pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, dst, hideset, hs_len, depth + 1);
                        }
                    }
                } else {
                    dst.puts(body + p, q - p);
                }
                p = q; continue;
            }
            p_paste = false;
            dst.putc((char)ch); p++;
        }
    };

    // Per-invocation memoization of expanded parameters (4 slots -> compact stack frame!)
    uint32_t arg_memo_off[4];
    uint32_t arg_memo_len[4];
    uint8_t  arg_memo_st[4] = {0, 0, 0, 0};

    uint32_t smark = scr.mark();
    uint32_t sub_cap = 0;
    uint32_t arg_bytes = 0;
    for (int k = 0; k < nargs; k++) arg_bytes += arg_len[k];
    uint32_t avail = (scr.pos < scr.cap) ? (scr.cap - scr.pos) : 0;
    uint32_t want = blen * 2u + arg_bytes * 4u + 65536u;
    if (want > 196608u) want = 196608u;
    if (avail > 8192u && want > (avail * 3u) / 4u) want = (avail * 3u) / 4u;
    char* sub_buf = scr.alloc(want, sub_cap);
    if (sub_cap < 16) { scr.restore(smark); return; }
    PpOutBuf sub{sub_buf, sub_cap - 1, 0, false};

    bool has_hash = (m.flags & VMD_HAS_HASH) != 0;
    bool prev_was_paste = false;
    bool lhs_placemarker = false;
    PpSpanSkip* skips = nullptr;
    int n_skips = 0;
    bool can_skip = (!TRACK_MUT && !ctx.for_if_expr);
    uint32_t i = 0;
    while (i < blen) {
        unsigned char c = (unsigned char)body[i];
        if (!has_hash && PP_CC[c] == 0) {
            uint32_t s = i++;
            while (i < blen && PP_CC[(unsigned char)body[i]] == 0) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            bool np = false;
            if (has_hash) {
                uint32_t q = i;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            if (!prev_was_paste && !np) sub.putc(' ');
            while (i < blen && is_space_ch((unsigned char)body[i])) i++;
            continue;
        }
        if (c == '"' || (c == '\'' && !pp_is_digit_sep_quote(body, i, 0u))) {
            if (lhs_placemarker && sub.len > 0 && sub.len <= sub.cap &&
                pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], c)) sub.putc(' ');
            prev_was_paste = false;
            lhs_placemarker = false;
            char q = (char)c;
            uint32_t s = i++;
            while (i < blen && body[i] != q) {
                if (body[i] == '\\' && i + 1 < blen) i += 2;
                else i++;
            }
            if (i < blen) i++;
            sub.puts(body + s, i - s);
            continue;
        }
        if (c == '#' && i + 1 < blen && body[i + 1] == '#') {
            i += 2;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            if (!lhs_placemarker) {
                while (sub.len > 0 && sub.len <= sub.cap && (sub_buf[sub.len - 1] == ' ' || sub_buf[sub.len - 1] == '\t')) sub.len--;
            }
            if (m.is_variadic && sub.len > 0 && sub.len <= sub.cap && sub_buf[sub.len - 1] == ',' &&
                i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx == m.num_params) {
                    bool va_empty = (pidx >= nargs);
                    if (!va_empty) {
                        uint32_t k = 0;
                        while (k < arg_len[pidx] && is_space_ch((unsigned char)arg_buf[arg_off[pidx] + k])) k++;
                        if (k == arg_len[pidx]) va_empty = true;
                    }
                    if (va_empty) { sub.len--; i = j; prev_was_paste = false; lhs_placemarker = false; continue; }
                }
            }
            prev_was_paste = true;
            continue;
        }
        if (c == '#' && m.num_params >= 0) {
            prev_was_paste = false;
            lhs_placemarker = false;
            i++;
            while (i < blen && (body[i] == ' ' || body[i] == '\t')) i++;
            if (i < blen && is_ident_start_ch((unsigned char)body[i])) {
                uint32_t j = i;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
                if (m.is_variadic && (j - i) == 10u && dev_streq_cstr(body + i, 10u, "__VA_OPT__")) {
                    uint32_t os = 0, oe = 0, ao = 0;
                    int rc = pp_parse_va_opt_ni(body, blen, j, os, oe, ao);
                    if (rc != 0) {
                        pp_emit_va_opt_diag_ni(ctx, line_no, rc);
                        i = ao; continue;
                    }
                    if (!check_va_nonempty() || os >= oe) {
                        sub.puts("\"\"", 2u);
                    } else {
                        uint32_t tm = scr.mark(), tcap = 0;
                        char* tbuf = scr.alloc(2048u, tcap);
                        if (tcap > 1u) {
                            PpOutBuf tout{tbuf, tcap - 1u, 0u, false};
                            subst_va_opt_slice(os, oe, tout);
                            uint32_t tl = (tout.len < tcap) ? tout.len : (tcap - 1u);
                            pp_emit_arg_stringified(tbuf, 0u, tl, true, sub);
                        } else {
                            sub.puts("\"\"", 2u);
                        }
                        scr.restore(tm);
                    }
                    i = ao; continue;
                }
                int pidx = pp_find_param_idx(m, sh, body + i, j - i, fnv1a_hash(body + i, j - i));
                if (pidx >= 0) {
                    bool v = (pidx < nargs);
                    pp_emit_arg_stringified(arg_buf, v ? arg_off[pidx] : 0u, v ? arg_len[pidx] : 0u, v, sub);
                    i = j; continue;
                }
            }
            sub.putc('#');
            continue;
        }
        if (is_ident_start_ch(c)) {
            int pidx = -1;
            uint32_t j = i + 1;
            if (p_fchar_mask & (1ULL << (c & 63u))) {
                uint64_t ih = 14695981039346656037ULL;
                ih ^= c; ih *= 1099511628211ULL;
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) {
                    ih ^= (unsigned char)body[j++]; ih *= 1099511628211ULL;
                }
                if (!(j < blen && pp_is_lit_prefix_for_quote(body + i, j - i, body[j]))) {
                    pidx = pp_find_param_idx(m, sh, body + i, j - i, ih);
                }
            } else {
                while (j < blen && is_ident_cont_ch((unsigned char)body[j])) j++;
            }
            if (j < blen && pp_is_lit_prefix_for_quote(body + i, j - i, body[j])) {
                if (lhs_placemarker && sub.len > 0 && sub.len <= sub.cap &&
                    pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], c)) sub.putc(' ');
                prev_was_paste = false;
                lhs_placemarker = false;
                char q = body[j++];
                while (j < blen && body[j] != q) {
                    if (body[j] == '\\' && j + 1 < blen) j += 2;
                    else j++;
                }
                if (j < blen) j++;
                sub.puts(body + i, j - i);
                i = j;
                continue;
            }
            if (m.is_variadic && c == '_' && (j - i) == 10u && dev_streq_cstr(body + i, 10u, "__VA_OPT__")) {
                uint32_t os = 0, oe = 0, ao = 0;
                int rc = pp_parse_va_opt_ni(body, blen, j, os, oe, ao);
                if (rc != 0) {
                    pp_emit_va_opt_diag_ni(ctx, line_no, rc);
                    i = ao; continue;
                }
                bool np = false;
                if (has_hash) {
                    uint32_t q = ao;
                    while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                    np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
                }
                bool had_prev_paste = prev_was_paste;
                bool was_lhs_pm = lhs_placemarker;
                prev_was_paste = false;
                lhs_placemarker = false;
                if (!check_va_nonempty() || os >= oe) {
                    if (!had_prev_paste && np) lhs_placemarker = true;
                } else {
                    uint32_t before_l = sub.len;
                    if ((!had_prev_paste || was_lhs_pm) && sub.len > 0 && sub.len <= sub.cap &&
                        pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)body[os])) {
                        sub.putc(' ');
                        before_l = sub.len;
                    }
                    subst_va_opt_slice(os, oe, sub, had_prev_paste, np);
                    if (sub.len == before_l) {
                        if (!had_prev_paste && np) lhs_placemarker = true;
                    } else if (!np && ao < blen && sub.len > 0 && sub.len <= sub.cap &&
                               pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)body[ao])) {
                        sub.putc(' ');
                    }
                }
                i = ao;
                continue;
            }
            bool np = false;
            if (has_hash) {
                uint32_t q = j;
                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                np = (q + 1 < blen && body[q] == '#' && body[q + 1] == '#');
            }
            bool paste_adj = prev_was_paste || np;
            bool had_prev_paste = prev_was_paste;
            bool was_lhs_pm = lhs_placemarker;
            prev_was_paste = false;
            lhs_placemarker = false;
            if (pidx >= 0) {
                if (pidx < nargs) {
                    if (paste_adj) {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        if (al == 0) {
                            if (!had_prev_paste && np) lhs_placemarker = true;
                        } else {
                            if ((!had_prev_paste || was_lhs_pm) && sub.len > 0 && sub.len <= sub.cap &&
                                pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)a[0])) {
                                sub.putc(' ');
                            }
                            sub.puts(a, al);
                        }
                    } else if (pidx < 4 && arg_memo_st[pidx]) {
                        if (arg_memo_len[pidx] > 0 && sub.len > 0 && sub.len <= sub.cap &&
                            pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)sub_buf[arg_memo_off[pidx]])) {
                            sub.putc(' ');
                        }
                        uint32_t ms = sub.len;
                        sub.puts(sub_buf + arg_memo_off[pidx], arg_memo_len[pidx]);
                        if (can_skip && arg_memo_st[pidx] == 2 && !sub.overflow && sub.len <= sub.cap && n_skips < 16) {
                            uint32_t q = j;
                            while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                            if (q >= blen || body[q] != '(') {
                                if (!skips) {
                                    uint32_t scap = 0;
                                    skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                    if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                }
                                if (skips) skips[n_skips++] = {ms, sub.len};
                            }
                        }
                    } else {
                        const char* a = arg_buf + arg_off[pidx];
                        uint32_t al = arg_len[pidx];
                        while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                        while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                        uint32_t s0 = sub.len;
                        bool was_pre = (pidx < 32 && (pre_exp_mask & (1u << pidx)) != 0u);
                        if (al > 0) {
                            if (was_pre || !pp_slice_needs_expand<TRACK_MUT>(a, al, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                if (sub.len > 0 && sub.len <= sub.cap &&
                                    pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)a[0])) {
                                    sub.putc(' ');
                                    s0 = sub.len;
                                }
                                sub.puts(a, al);
                            } else {
                                if (sub.len > 0 && sub.len <= sub.cap) {
                                    unsigned char prev_c = (unsigned char)sub_buf[sub.len - 1];
                                    if (!is_space_ch(prev_c) && prev_c != '(' && prev_c != ',' && prev_c != ';') {
                                        sub.putc(' ');
                                        s0 = sub.len;
                                    }
                                }
                                pp_expand_buffer<TRACK_MUT>(ctx, line_no, a, al, sub, hideset, hs_len, depth + 1);
                            }
                        }
                        if (pidx < 4 && !sub.overflow && sub.len <= sub.cap) {
                            uint32_t alen = sub.len - s0;
                            uint8_t mst = 1;
                            if (can_skip && alen >= 128u && (was_pre || pp_is_clean_span(sub_buf + s0, alen))) {
                                mst = 2;
                                uint32_t q = j;
                                while (q < blen && (body[q] == ' ' || body[q] == '\t')) q++;
                                if ((q >= blen || body[q] != '(') && n_skips < 16) {
                                    if (!skips) {
                                        uint32_t scap = 0;
                                        skips = (PpSpanSkip*)scr.alloc(16u * sizeof(PpSpanSkip), scap);
                                        if (scap < 16u * sizeof(PpSpanSkip)) skips = nullptr;
                                    }
                                    if (skips) skips[n_skips++] = {s0, sub.len};
                                }
                            }
                            arg_memo_off[pidx] = s0;
                            arg_memo_len[pidx] = alen;
                            arg_memo_st[pidx]  = mst;
                        }
                    }
                } else if (!had_prev_paste && np) {
                    lhs_placemarker = true;
                }
                if (!np && j < blen && sub.len > 0 && sub.len <= sub.cap &&
                    pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], (unsigned char)body[j])) {
                    sub.putc(' ');
                }
            } else {
                if (was_lhs_pm && sub.len > 0 && sub.len <= sub.cap &&
                    pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], c)) {
                    sub.putc(' ');
                }
                sub.puts(body + i, j - i);
            }
            i = j;
            continue;
        }
        if (is_digit_ch(c)) {
            if (lhs_placemarker && sub.len > 0 && sub.len <= sub.cap &&
                pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], c)) sub.putc(' ');
            prev_was_paste = false;
            lhs_placemarker = false;
            uint32_t j = i + 1;
            while (j < blen) {
                unsigned char nc = (unsigned char)body[j];
                if (nc == '\'' && j + 1 < blen && is_ident_cont_ch((unsigned char)body[j + 1])) { j += 2; continue; }
                if (is_ident_cont_ch(nc) || nc == '.') j++;
                else break;
            }
            sub.puts(body + i, j - i);
            i = j;
            continue;
        }
        if (lhs_placemarker && sub.len > 0 && sub.len <= sub.cap &&
            pp_tokens_would_fuse((unsigned char)sub_buf[sub.len - 1], c)) sub.putc(' ');
        prev_was_paste = false;
        lhs_placemarker = false;
        sub.putc((char)c);
        i++;
    }

    uint32_t sub_actual = (sub.len < sub_cap) ? sub.len : (sub_cap - 1);
    if (!skips) scr.pos = smark + ((sub_actual + 7u) & ~7u);

    if (sub_actual <= 64u && !pp_slice_needs_expand<TRACK_MUT>(sub_buf, sub_actual, ctx.bloom, ctx.gbloom, ctx.for_if_expr, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
        out.puts(sub_buf, sub_actual);
        scr.restore(smark);
        return;
    }

    uint32_t hcap = 0;
    int32_t* new_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
    int new_hs_len = hs_len;
    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
        for (int k = 0; k < hs_len && k < PP_MAX_HIDESET; k++) new_hs[k] = hideset[k];
        if (new_hs_len < PP_MAX_HIDESET) new_hs[new_hs_len++] = mid;
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, new_hs, new_hs_len, depth + 1, skips, n_skips);
    } else {
        pp_expand_buffer<TRACK_MUT>(ctx, line_no, sub_buf, sub_actual, out, hideset, hs_len, depth + 1, skips, n_skips);
    }
    scr.restore(smark);
}


template <bool TRACK_MUT>
__device__ __noinline__ void pp_expand_trailing_chain(
    PpExpCtx& ctx, uint32_t& cur_line,
    const char* in, uint32_t in_len, uint32_t& i,
    uint32_t out_mark, PpOutBuf& out,
    const int32_t* eff_hs, int eff_hs_len, int depth,
    uint32_t& extra_lines)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;
    PpDepLog* deps = ctx.deps;
    for (int chain = 0; chain < 8 && i < in_len; chain++) {
        uint32_t pk = i;
        while (pk < in_len && is_space_ch((unsigned char)in[pk])) pk++;
        if (pk >= in_len || in[pk] != '(' || out.len <= out_mark || out.overflow) break;
        uint32_t te = out.len;
        while (te > out_mark && is_space_ch((unsigned char)out.buf[te - 1])) te--;
        uint32_t ts = te;
        while (ts > out_mark && is_ident_cont_ch((unsigned char)out.buf[ts - 1])) ts--;
        if (ts >= te || !is_ident_start_ch((unsigned char)out.buf[ts])) break;
        uint32_t tlen = te - ts;
        uint64_t th = fnv1a_hash(out.buf + ts, tlen);
        int32_t tmid = (bloom_test(bloom, PP_BLOOM_MASK, th) &&
                        st.hash_head[(uint32_t)(th & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                       ? pp_find_macro_epoch(st, sh, out.buf + ts, tlen, th, epoch) : -1;
        if (tmid < 0 || hideset_contains(eff_hs, eff_hs_len, tmid)) break;
        const VfsMacroDef& tm = sh.defs[st.macros[tmid].def_id];
        if (tm.num_params < 0) break;
        if (deps) deps->record(th, st.macros[tmid].def_id);
        out.len = ts;
        uint32_t ck = pk + 1;
        uint32_t cam = scr.mark();
        uint32_t cac = 0;
        uint32_t* caa = (uint32_t*)scr.alloc((PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t), cac);
        uint32_t csf[16];
        uint32_t* cao = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? caa : csf;
        uint32_t* cal = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (caa + PP_MAX_PARAMS + 2) : (csf + 8);
        int cma = (cac >= (PP_MAX_PARAMS + 2) * 2 * sizeof(uint32_t)) ? (int)(PP_MAX_PARAMS + 1) : 8;
        uint32_t calines = 0;
        int cna = pp_collect_func_args(in, in_len, ck, tm, cao, cal, cma, calines);
        pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, tmid, in, cao, cal, cna, out, eff_hs, eff_hs_len, depth + 1);
        scr.restore(cam);
        extra_lines += calines;
        i = ck;
    }
}

template <bool TRACK_MUT>
__device__ __noinline__ void pp_expand_buffer(
    PpExpCtx& ctx, uint32_t line_no,
    const char* in, uint32_t in_len,
    PpOutBuf& out, const int32_t* hideset, int hs_len, int depth,
    const PpSpanSkip* skips, int num_skips)
{
    const PpTuState& st = *ctx.st;
    const PpVfsShared& sh = *ctx.sh;
    const uint32_t* bloom = ctx.bloom;
    PpScratch& scr = *ctx.scr;
    uint32_t epoch = ctx.epoch;

    if constexpr (TRACK_MUT) {
        if (ctx.hit_mut && *ctx.hit_mut) return;
        if (depth > 18) { if (ctx.hit_mut) *ctx.hit_mut = true; return; }
    }
    if (depth > 20) { out.puts(in, in_len); return; }

    uint32_t cur_line = line_no;
    // 1-entry identical-call memoization (turns binary-tree RPT_1024 -> RPT_512 -> ... -> RPT_2 from O(N) into O(log N)!)
    int32_t  last_fmid   = -1;
    uint32_t last_farg_s = 0, last_farg_l = 0;
    uint32_t last_fout_s = 0, last_fout_l = 0;
    uint32_t last_fline  = 0;
    int sk_idx = 0;
    uint32_t next_sk_s = (skips && num_skips > 0) ? skips[0].s : UINT32_MAX;
    uint32_t i = 0;
    while (i < in_len) {
        if (i >= next_sk_s) {
            if (i == next_sk_s) {
                uint32_t se = skips[sk_idx].e;
                if (se > in_len) se = in_len;
                out.puts(in + i, se - i);
                i = se;
                sk_idx++;
                next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
                continue;
            }
            while (sk_idx < num_skips && skips[sk_idx].s < i) sk_idx++;
            next_sk_s = (sk_idx < num_skips) ? skips[sk_idx].s : UINT32_MAX;
        }
        unsigned char c = (unsigned char)in[i];
        uint8_t cc = PP_CC[c];
        // Fast-path 1: batch-copy runs of whitespace & punctuation via 1-cycle LUT!
        if (cc == 0) {
            uint32_t s = i++;
            uint32_t lim0 = (next_sk_s < in_len) ? next_sk_s : in_len;
            while (i < lim0 && PP_CC[(unsigned char)in[i]] == 0) i++;
            out.puts(in + s, i - s);
            continue;
        }
        // Fast-path 2: identifiers (macros or normal tokens)
        if (cc == 1) {
            uint64_t ih = 14695981039346656037ULL;
            ih ^= c; ih *= 1099511628211ULL;
            uint32_t j = i + 1;
            while (j < in_len && is_ident_cont_ch((unsigned char)in[j])) {
                ih ^= (unsigned char)in[j++]; ih *= 1099511628211ULL;
            }
            uint32_t ilen = j - i;
            const char* id = in + i;
            char sp_id[128];
            if (j < in_len && in[j] == '\\' && pp_line_splice_len(in, j, in_len) > 0u) {
                uint32_t sl = 0;
                for (uint32_t q = i; q < j && sl < sizeof(sp_id); q++) sp_id[sl++] = in[q];
                while (j < in_len) {
                    uint32_t spl = pp_line_splice_len(in, j, in_len);
                    if (spl) { j += spl; cur_line++; continue; }
                    unsigned char ch = (unsigned char)in[j];
                    if (!is_ident_cont_ch(ch)) break;
                    ih ^= ch; ih *= 1099511628211ULL;
                    if (sl < sizeof(sp_id)) sp_id[sl++] = (char)ch;
                    j++;
                }
                id = sp_id;
                ilen = sl;
            }
            if (j < in_len && pp_is_lit_prefix_for_quote(id, ilen, in[j])) {
                out.puts(id, ilen);
                char q = in[j++];
                out.putc(q);
                while (j < in_len && in[j] != q) {
                    uint32_t qspl = pp_line_splice_len(in, j, in_len);
                    if (qspl) { cur_line++; j += qspl; continue; }
                    if (in[j] == '\\' && j + 1 < in_len) {
                        out.putc(in[j++]); out.putc(in[j++]);
                    } else {
                        if (in[j] == '\n') cur_line++;
                        out.putc(in[j++]);
                    }
                }
                if (j < in_len) out.putc(in[j++]);
                i = j; continue;
            }

            if (c == '_' && ilen >= 8 && id[1] == '_') {
                if constexpr (TRACK_MUT) {
                    if (ctx.hit_mut && (
                        (ilen == 8 && (dev_streq_cstr(id, 8, "__LINE__") || dev_streq_cstr(id, 8, "__FILE__"))) ||
                        (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) ||
                        (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) ||
                        (ilen == 13 && dev_streq_cstr(id, 13, "__has_include")) ||
                        (pp_has_pred_kind(id, ilen) != 0u) ||
                        (ilen == 18 && dev_streq_cstr(id, 18, "__has_include_next")) ||
                        (ilen == 17 && dev_streq_cstr(id, 17, "__INCLUDE_LEVEL__")))) {
                        *ctx.hit_mut = true; return;
                    }
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__LINE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line); i = j; continue;
                }
                if (ilen == 8 && dev_streq_cstr(id, 8, "__FILE__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        out.puts(vfs.d_paths + f.path_off, f.path_len);
                    } else if (ctx.file_id <= -2 && ctx.sh && ctx.sh->vfiles && ctx.sh->vfile_text) {
                        uint32_t vid = (uint32_t)(-ctx.file_id - 2);
                        if (vid < ctx.sh->vfile_cap) {
                            PpVFileEntry vf = ctx.sh->vfiles[vid];
                            out.puts(ctx.sh->vfile_text + vf.off, vf.len);
                        }
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 14 && dev_streq_cstr(id, 14, "__GPUCC_STEM__")) {
                    ctx.used_dynamic_builtin = true;
                    out.putc('"');
                    const GpuVfs& vfs = *ctx.vfs;
                    if (ctx.file_id >= 0 && ctx.file_id < (int32_t)vfs.num_files) {
                        const VfsFileEntry& f = vfs.d_files[ctx.file_id];
                        const char* p = vfs.d_paths + f.path_off;
                        uint32_t s0 = 0, e0 = f.path_len;
                        for (uint32_t q = 0; q < f.path_len; q++) if (p[q] == '/') s0 = q + 1;
                        for (uint32_t q = f.path_len; q > s0; q--) if (p[q - 1] == '.') { e0 = q - 1; break; }
                        for (uint32_t q = s0; q < e0; q++) out.putc(p[q] == '-' ? '_' : p[q]);
                    }
                    out.putc('"'); i = j; continue;
                }
                if (ilen == 11 && dev_streq_cstr(id, 11, "__COUNTER__")) {
                    ctx.used_dynamic_builtin = true;
                    out.put_uint(cur_line * 31u + i); i = j; continue;
                }
                uint8_t hpk = ctx.for_if_expr ? pp_has_pred_kind(id, ilen) : 0u;
                if (hpk != 0u) {
                    uint32_t k = j;
                    while (k < in_len && is_space_ch((unsigned char)in[k])) k++;
                    if (k < in_len && in[k] == '(') {
                        uint32_t as = ++k;
                        int pd = 1;
                        while (k < in_len && pd > 0) {
                            if (in[k] == '(') pd++;
                            else if (in[k] == ')') pd--;
                            k++;
                        }
                        if (pd == 0) {
                            uint32_t ae = k - 1u;
                            uint32_t am = scr.mark(), acap = 0;
                            char* abuf = scr.alloc(256u, acap);
                            const char* ep = in + as;
                            uint32_t el = ae - as;
                            if (acap > 1u && pp_slice_needs_expand<TRACK_MUT>(ep, el, ctx.bloom, ctx.gbloom, false, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                PpOutBuf aout{abuf, acap - 1u, 0u, false};
                                pp_expand_buffer<TRACK_MUT>(ctx, cur_line, ep, el, aout, hideset, hs_len, depth + 1);
                                ep = abuf;
                                el = (aout.len < acap) ? aout.len : (acap - 1u);
                            }
                            int64_t val = pp_eval_has_pred(hpk, ep, el);
                            scr.restore(am);
                            out.put_uint((uint32_t)val);
                            i = k; continue;
                        }
                    }
                }
            }
            if (ctx.for_if_expr && ilen == 7 && c == 'd' && dev_streq_cstr(id, 7, "defined")) {
                uint32_t k = j;
                while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                bool paren = false;
                if (k < in_len && in[k] == '(') {
                    paren = true; k++;
                    while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                }
                uint32_t ns = k;
                while (k < in_len && is_ident_cont_ch((unsigned char)in[k])) k++;
                uint32_t ne = k;
                if (paren) {
                    while (k < in_len && (in[k] == ' ' || in[k] == '\t')) k++;
                    if (k < in_len && in[k] == ')') k++;
                }
                bool is_def = false;
                if (ne > ns) {
                    uint64_t nh = fnv1a_hash(in + ns, ne - ns);
                    if constexpr (TRACK_MUT) {
                        if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, nh)) {
                            if (ctx.hit_mut) *ctx.hit_mut = true;
                            return;
                        }
                    }
                    int32_t dmid = (bloom_test(bloom, PP_BLOOM_MASK, nh))
                                   ? pp_find_macro_epoch(st, sh, in + ns, ne - ns, nh, epoch) : -1;
                    if (ctx.deps) {
                        if (dmid >= 0) ctx.deps->record(nh, st.macros[dmid].def_id);
                        else if (ctx.gbloom && bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, nh)) ctx.deps->record(nh, UINT32_MAX);
                    }
                    is_def = (dmid >= 0) ||
                             dev_streq_cstr(in + ns, ne - ns, "__LINE__") ||
                             dev_streq_cstr(in + ns, ne - ns, "__FILE__") ||
                             (pp_has_pred_kind(in + ns, ne - ns) != 0u);
                }
                out.putc(is_def ? '1' : '0');
                i = k; continue;
            }

            if constexpr (TRACK_MUT) {
                if (ctx.mut_bloom && bloom_test_ldg(ctx.mut_bloom, PP_GBLOOM_MASK, ih)) {
                    if (ctx.hit_mut) *ctx.hit_mut = true;
                    return;
                }
            }

            int32_t mid = -1;
            if ((!ctx.gbloom || bloom_test_ldg(ctx.gbloom, PP_GBLOOM_MASK, ih)) &&
                bloom_test(bloom, PP_BLOOM_MASK, ih) &&
                st.hash_head[(uint32_t)(ih & (st.hash_cap - 1))] != PP_HASH_EMPTY) {
                mid = pp_find_macro_epoch(st, sh, id, ilen, ih, epoch);
            }
            if (ctx.deps) {
                if (mid >= 0) ctx.deps->record(ih, st.macros[mid].def_id);
                else if (ctx.gbloom && bloom_test(ctx.gbloom, PP_GBLOOM_MASK, ih)) ctx.deps->record(ih, UINT32_MAX);
            }
            if (mid >= 0) {
                int hidx = hideset_index(hideset, hs_len, mid);
                if (hidx >= 0) {
                    if (hidx < ctx.min_hs_hit) ctx.min_hs_hit = hidx;
                } else {
                if (ctx.ccache) pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                const VfsMacroDef& m0 = sh.defs[st.macros[mid].def_id];
                if (m0.num_params < 0) {
                    if (m0.flags & VMD_EMPTY) {
                        out.putc(' '); i = j; continue;
                    }
                    if (m0.flags & VMD_SIMPLE_LIT) {
                        out.putc(' ');
                        out.puts(sh.text + m0.body_off, m0.body_len);
                        out.putc(' ');
                        i = j; continue;
                    }
                }

                const int32_t* eff_hs = hideset;
                int eff_hs_len = hs_len;
                uint32_t alias_hs_mark = scr.mark();
                if (m0.num_params < 0 && (m0.extra_flags & VMDX_SINGLE_IDENT)) {
                    uint32_t hcap = 0;
                    int32_t* hop_hs = (int32_t*)scr.alloc(PP_MAX_HIDESET * sizeof(int32_t), hcap);
                    if (hcap >= PP_MAX_HIDESET * sizeof(int32_t)) {
                        for (int h_i = 0; h_i < hs_len && h_i < PP_MAX_HIDESET; h_i++) hop_hs[h_i] = hideset[h_i];
                        eff_hs = hop_hs;
                        pp_follow_obj_alias<TRACK_MUT>(ctx, in, in_len, j, mid, hop_hs, eff_hs_len);
                        if constexpr (TRACK_MUT) { if (ctx.hit_mut && *ctx.hit_mut) { scr.restore(alias_hs_mark); return; } }
                    }
                }
                const VfsMacroDef& m = sh.defs[st.macros[mid].def_id];
                if (m.num_params < 0) {
                    if (m.flags & VMD_EMPTY) { scr.restore(alias_hs_mark); out.putc(' '); i = j; continue; }
                    if (m.flags & VMD_SIMPLE_LIT) {
                        scr.restore(alias_hs_mark);
                        out.putc(' '); out.puts(sh.text + m.body_off, m.body_len); out.putc(' ');
                        i = j; continue;
                    }
                    uint32_t pk_chk = j;
                    while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                    bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');
                    // 1-entry object-like macro memoization (e.g. FFmpeg sha512.c `R512_16; R512_16; R512_16; R512_16;`!)
                    if (!ctx.for_if_expr && !out.overflow && no_trail_paren &&
                        mid == last_fmid && cur_line == last_fline && last_farg_l == UINT32_MAX && last_fout_l > 0) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(out.buf + last_fout_s, last_fout_l);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    // Cross-frame 64-entry hideset-independent call memoization for non-simple object-like macros
                    // (works EVEN inside sub_buf -> collapses mm/debug.c gfpflag_names GFP_*/__GFP_*/___GFP_*!)
                    bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                   ctx.ccache != nullptr && m.body_len >= 12u);
                    uint64_t cc_h1 = 0, cc_h2 = 0;
                    uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                    const char* cc_ptr = nullptr;
                    if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, nullptr, UINT32_MAX, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        out.puts(cc_ptr, cc_len);
                        out.putc(' ');
                        i = j;
                        continue;
                    }
                    uint32_t out_mark = out.len;
                    out.putc(' ');
                    uint32_t body_out_s = out.len;
                    bool prev_dyn = ctx.used_dynamic_builtin;
                    int  prev_mhs = ctx.min_hs_hit;
                    uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                    if (use_cc) {
                        prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                        prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                        ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                        ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                        pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                    }
                    ctx.used_dynamic_builtin = false;
                    ctx.min_hs_hit = 9999;
                    pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, nullptr, nullptr, nullptr, 0, out, eff_hs, eff_hs_len, depth);
                    bool call_dyn = ctx.used_dynamic_builtin;
                    int  call_mhs = ctx.min_hs_hit;
                    ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                    ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                    if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap && no_trail_paren) {
                        uint32_t out_l = out.len - body_out_s;
                        if (out_l >= 32u) {
                            last_fmid   = mid;
                            last_farg_s = 0;
                            last_farg_l = UINT32_MAX;
                            last_fout_s = body_out_s;
                            last_fout_l = out_l;
                            last_fline  = cur_line;
                        }
                        if (use_cc && call_mhs >= eff_hs_len && out_l >= 16u) {
                            pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, UINT32_MAX, out.buf, body_out_s, out_l);
                        }
                    }
                    if (use_cc) {
                        ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                        ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                    }
                    i = j;
                    if (!no_trail_paren && out.len > out_mark) {
                        uint32_t extra_lines = 0;
                        pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, extra_lines);
                        for (uint32_t nl = 0; nl < extra_lines; nl++) out.putc('\n');
                        cur_line += extra_lines;
                    }
                    scr.restore(alias_hs_mark);
                    out.putc(' ');
                    continue;
                } else {
                    uint32_t k = j;
                    while (k < in_len) {
                        if (is_space_ch((unsigned char)in[k])) { k++; continue; }
                        if (in[k] == '\\' && k + 1 < in_len && in[k + 1] == '\n') { k += 2; continue; }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '*') {
                            k += 2;
                            while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) k++;
                            if (k + 1 < in_len) k += 2;
                            continue;
                        }
                        if (in[k] == '/' && k + 1 < in_len && in[k + 1] == '/') {
                            k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                        }
                        break;
                    }
                    if (k < in_len && in[k] == '(') {
                        // Ultra-fast path: VMD_FUNC_CONST or live VMD_CALL_WRAPPER chain terminating in VMD_FUNC_CONST or VMDX_PAREN_ARG
                        // (collapses BUILD_BUG_ON -> __compiletime_assert AND FFmpeg AV_LE2NE64C(x) -> AV_LE2NEC(64, x) -> (x)!)
                        const VfsMacroDef* const_m = nullptr;
                        int8_t paren_wrap_mode = -1; // 0 = direct `arg`, 1 = `(arg)`
                        if (!ctx.for_if_expr) {
                            if (m.flags & VMD_FUNC_CONST) {
                                const_m = &m;
                            } else if ((m.extra_flags & VMDX_PAREN_ARG) && m.num_params == 1 && !m.is_variadic && m.paste_sfx_off == 0u) {
                                paren_wrap_mode = (int8_t)m.paste_sfx_len;
                            } else if (m.flags & VMD_CALL_WRAPPER) {
                                int32_t cmid = mid;
                                for (int hop = 0; hop < 6; hop++) {
                                    const VfsMacroDef& cm = sh.defs[st.macros[cmid].def_id];
                                    const char* cn = sh.text + cm.body_off + cm.paste_sfx_off;
                                    uint32_t cl = cm.paste_sfx_len;
                                    uint64_t ch = fnv1a_hash(cn, cl);
                                    int32_t nmid = (bloom_test(bloom, PP_BLOOM_MASK, ch) &&
                                                    st.hash_head[(uint32_t)(ch & (st.hash_cap - 1))] != PP_HASH_EMPTY)
                                                   ? pp_find_macro_epoch(st, sh, cn, cl, ch, epoch) : -1;
                                    if (nmid < 0 || nmid == cmid || hideset_contains(eff_hs, eff_hs_len, nmid)) break;
                                    const VfsMacroDef& nm = sh.defs[st.macros[nmid].def_id];
                                    if (nm.num_params < 0) break;
                                    if (nm.flags & VMD_FUNC_CONST) {
                                        if (ctx.deps) {
                                            int32_t rmid = mid;
                                            for (int rh = 0; rh <= hop; rh++) {
                                                const VfsMacroDef& rm = sh.defs[st.macros[rmid].def_id];
                                                const char* rn = sh.text + rm.body_off + rm.paste_sfx_off;
                                                uint32_t rl = rm.paste_sfx_len;
                                                uint64_t rh_h = fnv1a_hash(rn, rl);
                                                int32_t rnmid = pp_find_macro_epoch(st, sh, rn, rl, rh_h, epoch);
                                                if (rnmid < 0) break;
                                                ctx.deps->record(rh_h, st.macros[rnmid].def_id);
                                                rmid = rnmid;
                                            }
                                        }
                                        const_m = &nm;
                                        break;
                                    }
                                    if (hop == 0 && (nm.extra_flags & VMDX_PAREN_ARG) && m._pad_vmd > 0 &&
                                        nm.paste_sfx_off == (uint8_t)(m._pad_vmd - 1u)) {
                                        if (ctx.deps) ctx.deps->record(ch, st.macros[nmid].def_id);
                                        paren_wrap_mode = (int8_t)nm.paste_sfx_len;
                                        break;
                                    }
                                    if (!(nm.flags & VMD_CALL_WRAPPER)) break;
                                    cmid = nmid;
                                }
                            }
                        }
                        if (const_m) {
                            k++;
                            int pd = 1;
                            uint32_t alines = 0;
                            while (k < in_len && pd > 0) {
                                char ac = in[k];
                                if (ac == '\n') { alines++; k++; continue; }
                                if (ac == '\\' && k + 1 < in_len && in[k + 1] == '\n') { alines++; k += 2; continue; }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '/') {
                                    k += 2; while (k < in_len && in[k] != '\n') k++; continue;
                                }
                                if (ac == '/' && k + 1 < in_len && in[k + 1] == '*') {
                                    k += 2;
                                    while (k + 1 < in_len && !(in[k] == '*' && in[k + 1] == '/')) {
                                        if (in[k] == '\n') alines++;
                                        k++;
                                    }
                                    if (k + 1 < in_len) k += 2;
                                    continue;
                                }
                                if (ac == '"' || ac == '\'') {
                                    char q = ac; k++;
                                    while (k < in_len && in[k] != q) {
                                        if (in[k] == '\\' && k + 1 < in_len) { if (in[k + 1] == '\n') alines++; k += 2; }
                                        else { if (in[k] == '\n') alines++; k++; }
                                    }
                                    if (k < in_len) k++;
                                    continue;
                                }
                                if (ac == '(') pd++;
                                else if (ac == ')') pd--;
                                k++;
                            }
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            if (const_m->body_len > 0) out.puts(sh.text + const_m->body_off, const_m->body_len);
                            out.putc(' ');
                            for (uint32_t nl = 0; nl < alines; nl++) out.putc('\n');
                            cur_line += alines;
                            i = k;
                            continue;
                        }
                        k++;
                        uint32_t raw_a_s = k;
                        uint32_t arg_mark = scr.mark();
                        uint32_t s_aoff[2];
                        uint32_t s_alen[2];
                        uint32_t* arg_off = s_aoff;
                        uint32_t* arg_len = s_alen;
                        uint32_t arg_lines = 0;
                        int nargs = 0;
                        bool fast_1p_done = false;
                        if (m.num_params == 1 && !m.is_variadic) {
                            // Zero-scratch-alloc inline single-arg scanner (hits TIMES256/ENTRY/HWEIGHT/BIT/UINT64_C!)
                            uint32_t fk = k;
                            int pd = 1;
                            bool simple = true;
                            while (fk < in_len && pd > 0) {
                                char ac = in[fk];
                                if (ac == '(') { pd++; fk++; }
                                else if (ac == ')') { pd--; fk++; }
                                else if (ac == '"' || ac == '\'' || ac == '/' || ac == '\\' || ac == '\n' || (ac == ',' && pd == 1)) {
                                    simple = false; break;
                                } else fk++;
                            }
                            if (simple && pd == 0) {
                                s_aoff[0] = k;
                                s_alen[0] = (fk > k + 1u) ? (fk - 1u - k) : 0u;
                                nargs = 1;
                                k = fk;
                                fast_1p_done = true;
                            }
                        }
                        if (!fast_1p_done) {
                            uint32_t acap = 0;
                            uint32_t need_a = (uint32_t)(m.num_params + 2);
                            if (need_a < 8u) need_a = 8u;
                            if (need_a > PP_MAX_PARAMS + 2u) need_a = PP_MAX_PARAMS + 2u;
                            uint32_t* arg_arr = (uint32_t*)scr.alloc(need_a * 2u * sizeof(uint32_t), acap);
                            int max_args = (int)(acap / (2u * sizeof(uint32_t)));
                            if (max_args > (int)(PP_MAX_PARAMS + 1)) max_args = (int)(PP_MAX_PARAMS + 1);
                            arg_off = arg_arr;
                            arg_len = arg_arr + max_args;
                            nargs = pp_collect_func_args(in, in_len, k, m, arg_off, arg_len, max_args, arg_lines);
                        }
                        uint32_t raw_a_l = (k > raw_a_s) ? (k - 1u - raw_a_s) : 0u;
                        uint32_t pk_chk = k;
                        while (pk_chk < in_len && is_space_ch((unsigned char)in[pk_chk])) pk_chk++;
                        bool no_trail_paren = (pk_chk >= in_len || in[pk_chk] != '(');

                        // Inline VMD_PASTE_SUFFIX fast path (e.g. UINT64_C(0x1010101) -> 0x1010101UL): ZERO pp_substitute_and_expand call!
                        if ((m.flags & VMD_PASTE_SUFFIX) && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            if (al > 0 && is_digit_ch((unsigned char)a[0])) {
                                bool simple_num = true;
                                for (uint32_t q = 1; q < al; q++) {
                                    if (!is_ident_cont_ch((unsigned char)a[q])) { simple_num = false; break; }
                                }
                                if (simple_num) {
                                    out.putc(' ');
                                    out.puts(a, al);
                                    out.puts(sh.text + m.body_off + m.paste_sfx_off, m.paste_sfx_len);
                                    out.putc(' ');
                                    scr.restore(arg_mark);
                                    scr.restore(alias_hs_mark);
                                    i = k;
                                    continue;
                                }
                            }
                        }

                        // Inline VMDX_PAREN_ARG / VMD_CALL_WRAPPER->VMDX_PAREN_ARG fast path (e.g. AV_LE2NE64C(x) -> (x)): ZERO sub_buf/rescan!
                        if (paren_wrap_mode >= 0 && nargs >= 1 && no_trail_paren && arg_lines == 0) {
                            const char* a = in + arg_off[0];
                            uint32_t al = arg_len[0];
                            while (al > 0 && is_space_ch((unsigned char)*a)) { a++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)a[al - 1])) al--;
                            out.putc(' ');
                            if (paren_wrap_mode) out.putc('(');
                            if (al > 0) {
                                if (!pp_slice_needs_expand<TRACK_MUT>(a, al, bloom, ctx.gbloom, false, ctx.mut_bloom, ctx.hit_mut, ctx.deps)) {
                                    out.puts(a, al);
                                } else {
                                    pp_expand_buffer<TRACK_MUT>(ctx, cur_line, a, al, out, eff_hs, eff_hs_len, depth + 1);
                                }
                            }
                            if (paren_wrap_mode) out.putc(')');
                            out.putc(' ');
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            i = k;
                            continue;
                        }

                        if (!ctx.for_if_expr && !out.overflow && no_trail_paren && arg_lines == 0 &&
                            mid == last_fmid && cur_line == last_fline && raw_a_l == last_farg_l &&
                            last_fout_l > 0 && dev_streq(in + raw_a_s, raw_a_l, in + last_farg_s, raw_a_l)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(out.buf + last_fout_s, last_fout_l);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        // Cross-frame 64-entry hideset-independent call memoization
                        // (caches heavy calls body_len>=48 AND tiny 1-arg calls like UL(1)/_UL(1)/BIT(nr); skips unique-arg tiny wrappers like AV_LE2NE64C!)
                        bool tiny_1p_cc = (m.num_params == 1 && !m.is_variadic && raw_a_l <= 12u);
                        bool use_cc = (!TRACK_MUT && !ctx.for_if_expr && !out.overflow && no_trail_paren &&
                                       arg_lines == 0 && raw_a_l <= 512u && ctx.ccache != nullptr &&
                                       !(m.flags & (VMD_FUNC_NO_RESCAN | VMD_PASTE_SUFFIX)) &&
                                       (m.body_len >= 48u || tiny_1p_cc));
                        uint64_t cc_h1 = 0, cc_h2 = 0;
                        uint32_t cc_slot = 0, cc_len = 0, cc_def = st.macros[mid].def_id;
                        const char* cc_ptr = nullptr;
                        if (use_cc && pp_ccache_lookup(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_def, in + raw_a_s, raw_a_l, eff_hs, eff_hs_len, cc_h1, cc_h2, cc_slot, cc_ptr, cc_len)) {
                            scr.restore(arg_mark);
                            scr.restore(alias_hs_mark);
                            out.putc(' ');
                            out.puts(cc_ptr, cc_len);
                            out.putc(' ');
                            i = k;
                            continue;
                        }

                        uint32_t out_mark = out.len;
                        out.putc(' ');
                        uint32_t body_out_s = out.len;
                        bool prev_dyn = ctx.used_dynamic_builtin;
                        int  prev_mhs = ctx.min_hs_hit;
                        uint64_t prev_eb0 = 0, prev_eb1 = 0, prev_eb2 = 0, prev_eb3 = 0;
                        if (use_cc) {
                            prev_eb0 = ctx.call_exp_bloom[0]; prev_eb1 = ctx.call_exp_bloom[1];
                            prev_eb2 = ctx.call_exp_bloom[2]; prev_eb3 = ctx.call_exp_bloom[3];
                            ctx.call_exp_bloom[0] = 0ULL; ctx.call_exp_bloom[1] = 0ULL;
                            ctx.call_exp_bloom[2] = 0ULL; ctx.call_exp_bloom[3] = 0ULL;
                            pp_exp_bloom_set(ctx.call_exp_bloom, mid);
                        }
                        ctx.used_dynamic_builtin = false;
                        ctx.min_hs_hit = 9999;
                        if (m.body_len > 0) {
                            if ((m.flags & VMD_FUNC_NO_RESCAN) && !ctx.for_if_expr && sh.nr_segs && m.nr_seg_cnt > 0) {
                                pp_expand_nr_segs<TRACK_MUT>(ctx, cur_line, m, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth);
                            } else {
                                uint32_t c_pre_mask = 0u;
                                if (!TRACK_MUT && !ctx.for_if_expr && skips && sk_idx < num_skips) {
                                    int lim_a = (nargs < 32) ? nargs : 32;
                                    for (int ai = 0; ai < lim_a; ai++) {
                                        uint32_t ts = arg_off[ai];
                                        uint32_t te = ts + arg_len[ai];
                                        while (ts < te && is_space_ch((unsigned char)in[ts])) ts++;
                                        while (te > ts && is_space_ch((unsigned char)in[te - 1])) te--;
                                        if (te >= ts + 32u) {
                                            for (int si = sk_idx; si < num_skips; si++) {
                                                if (skips[si].s <= ts && te <= skips[si].e) { c_pre_mask |= (1u << ai); break; }
                                                if (skips[si].s > ts) break;
                                            }
                                        }
                                    }
                                }
                                pp_substitute_and_expand<TRACK_MUT>(ctx, cur_line, mid, in, arg_off, arg_len, nargs, out, eff_hs, eff_hs_len, depth, c_pre_mask);
                            }
                        }
                        bool call_dyn = ctx.used_dynamic_builtin;
                        int  call_mhs = ctx.min_hs_hit;
                        ctx.used_dynamic_builtin = prev_dyn || call_dyn;
                        ctx.min_hs_hit           = (prev_mhs < call_mhs) ? prev_mhs : call_mhs;
                        if (!call_dyn && !ctx.for_if_expr && !out.overflow && out.len <= out.cap &&
                            no_trail_paren && arg_lines == 0) {
                            uint32_t out_l = out.len - body_out_s;
                            if (out_l >= 8u) {
                                last_fmid   = mid;
                                last_farg_s = raw_a_s;
                                last_farg_l = raw_a_l;
                                last_fout_s = body_out_s;
                                last_fout_l = out_l;
                                last_fline  = cur_line;
                            }
                            if (use_cc && call_mhs >= eff_hs_len && out_l >= (tiny_1p_cc ? 5u : 32u)) {
                                pp_ccache_store(ctx.ccache, ctx.cc_text, ctx.root_out_buf, cc_slot, cc_h1, cc_h2, ctx.call_exp_bloom, cc_def, raw_a_l, out.buf, body_out_s, out_l);
                            }
                        }
                        if (use_cc) {
                            ctx.call_exp_bloom[0] |= prev_eb0; ctx.call_exp_bloom[1] |= prev_eb1;
                            ctx.call_exp_bloom[2] |= prev_eb2; ctx.call_exp_bloom[3] |= prev_eb3;
                        }
                        scr.restore(arg_mark);
                        i = k;
                        if (!no_trail_paren && out.len > out_mark) {
                            pp_expand_trailing_chain<TRACK_MUT>(ctx, cur_line, in, in_len, i, out_mark, out, eff_hs, eff_hs_len, depth, arg_lines);
                        }
                        scr.restore(alias_hs_mark);
                        out.putc(' ');
                        for (uint32_t nl = 0; nl < arg_lines; nl++) out.putc('\n');
                        cur_line += arg_lines;
                        continue;
                    }
                    scr.restore(alias_hs_mark);
                }
                }
            }
            out.puts(id, ilen);
            i = j; continue;
        }
        // Fast-path 3: numeric literals
        if (cc == 2) {
            uint32_t j = i + 1;
            bool hex = (c == '0' && j < in_len && (in[j] == 'x' || in[j] == 'X'));
            while (j < in_len) {
                unsigned char nc = (unsigned char)in[j];
                if (nc == '\'' && j + 1 < in_len && is_ident_cont_ch((unsigned char)in[j + 1])) {
                    j += 2; continue;
                }
                if (is_ident_cont_ch(nc) || nc == '.') {
                    if ((!hex && (nc == 'e' || nc == 'E')) || (hex && (nc == 'p' || nc == 'P'))) {
                        j++;
                        if (j < in_len && (in[j] == '+' || in[j] == '-')) j++;
                        continue;
                    }
                    j++;
                } else break;
            }
            out.puts(in + i, j - i);
            i = j;
            continue;
        }
        // Special characters (\0, \n, \, /, ", ')
        if (c == '\n') { cur_line++; out.putc('\n'); i++; continue; }
        if (c == '\0') { i++; continue; }
        uint32_t spl = pp_line_splice_len(in, i, in_len);
        if (spl) { cur_line++; i += spl; continue; }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '/') {
            i += 2; while (i < in_len && in[i] != '\n') i++;
            out.putc(' '); continue;
        }
        if (c == '/' && i + 1 < in_len && in[i + 1] == '*') {
            i += 2; out.putc(' ');
            uint32_t nl_cnt = 0;
            while (i + 1 < in_len) {
                // 8-byte borrow-free SWAR fast-skip for large block comments (e.g. Linux bpf.h 165KB doc comment!)
                if (i + 9 < in_len && (((uintptr_t)(in + i) & 7u) == 0u)) {
                    while (i + 9 < in_len) {
                        uint64_t w = *(const uint64_t*)(in + i);
                        uint64_t x1 = w ^ 0x2A2A2A2A2A2A2A2AULL; // '*'
                        uint64_t m1 = ~(((x1 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x1 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m1 != 0ULL) {
                            uint64_t x3 = w ^ 0x2F2F2F2F2F2F2F2FULL; // '/'
                            uint64_t m3 = ~(((x3 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x3 | 0x7F7F7F7F7F7F7F7FULL);
                            if (m3 != 0ULL || in[i + 8] == '/') break;
                        }
                        uint64_t x2 = w ^ 0x0A0A0A0A0A0A0A0AULL; // '\n'
                        uint64_t m2 = ~(((x2 & 0x7F7F7F7F7F7F7F7FULL) + 0x7F7F7F7F7F7F7F7FULL) | x2 | 0x7F7F7F7F7F7F7F7FULL);
                        if (m2 != 0ULL) nl_cnt += (uint32_t)__popcll(m2);
                        i += 8;
                    }
                }
                char ch = in[i];
                if (ch == '*' && in[i + 1] == '/') { i += 2; break; }
                if (ch == '\n') nl_cnt++;
                i++;
            }
            if (nl_cnt > 0) {
                cur_line += nl_cnt;
                uint32_t can = (out.len < out.cap) ? (out.cap - out.len) : 0u;
                uint32_t wr = (nl_cnt < can) ? nl_cnt : can;
                for (uint32_t q = 0; q < wr; q++) out.buf[out.len + q] = '\n';
                if (nl_cnt > can) out.overflow = true;
                out.len += nl_cnt;
            }
            continue;
        }
        if (c == '"' || (c == '\'' && !pp_is_digit_sep_quote(in, i, 0u))) {
            char q = (char)c;
            out.putc(q); i++;
            while (i < in_len && in[i] != q) {
                uint32_t qspl = pp_line_splice_len(in, i, in_len);
                if (qspl) { cur_line++; i += qspl; continue; }
                if (in[i] == '\\' && i + 1 < in_len) {
                    out.putc(in[i++]); out.putc(in[i++]);
                } else {
                    if (in[i] == '\n') cur_line++;
                    out.putc(in[i++]);
                }
            }
            if (i < in_len) out.putc(in[i++]);
            continue;
        }
        out.putc((char)c);
        i++;
    }
}


