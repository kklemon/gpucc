#include "frontend/preprocess/pp_stages.hpp"
#include "frontend/preprocess/pp_if_expr.cuh"
#include <mutex>

namespace {

__device__ __noinline__ void pp_eval_and_record_if_fb(
    const PpTuState& st, const PpVfsShared& sh, const GpuVfs& vfs,
    int32_t file_id, uint32_t line_no,
    const char* expr, uint32_t expr_len, PpScratch& scr,
    PpIfFbCache iffb, uint32_t dir_idx, int64_t res_val)
{
    if (!iffb.state || !iffb.global_bloom) return;
    // 2-way associative per-directive cache (handles directives evaluated under 2 macro contexts!)
    uint32_t slot = UINT32_MAX;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t s = dir_idx * 2u + w;
        uint32_t stv = ld_acquire_u32(iffb.state + s);
        if (stv == 0u) {
            if (atomicCAS(iffb.state + s, 0u, 1u) == 0u) { slot = s; break; }
        }
    }
    if (slot == UINT32_MAX) return;
    uint32_t smark = scr.mark();
    uint32_t lcap = 0, ecap = 0;
    char* lptr = scr.alloc((uint32_t)((sizeof(PpDepLog) + 7u) & ~7u), lcap);
    char* exp_buf = scr.alloc(4096u, ecap);
    if (lcap < sizeof(PpDepLog) || ecap < 64u) {
        scr.restore(smark);
        st_release_u32(iffb.state + slot, 3u);
        return;
    }
    PpDepLog* dlog = (PpDepLog*)lptr;
    dlog->reset();
    PpOutBuf out{exp_buf, ecap - 1u, 0, false};
    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, dlog, iffb.global_bloom, nullptr, nullptr, file_id, st.epoch, true, false, nullptr, nullptr, nullptr, 9999, {}};
    pp_expand_buffer<false>(ectx, line_no, expr, expr_len, out, nullptr, 0, 0);
    bool ok = (!out.overflow && !dlog->overflow && !ectx.used_dynamic_builtin && dlog->cnt <= PP_MAX_CACHE_DEPS);
    if (ok) {
        uint32_t doff = (dlog->cnt > 0) ? atomicAdd(iffb.dep_bump, dlog->cnt) : 0u;
        if (doff + dlog->cnt <= iffb.deps_cap) {
            for (uint32_t k = 0; k < dlog->cnt; k++) {
                iffb.deps[doff + k] = {dlog->hash[k], dlog->def_id[k], 0u};
            }
            iffb.meta[slot] = {doff, (uint16_t)dlog->cnt, (uint8_t)(res_val != 0 ? 1 : 0), 0u};
            __threadfence();
            st_release_u32(iffb.state + slot, 2u);
        } else {
            st_release_u32(iffb.state + slot, 3u);
        }
    } else {
        st_release_u32(iffb.state + slot, 3u);
    }
    scr.restore(smark);
}

__device__ __noinline__ void run_pp_skeleton_one(
    uint32_t tu,
    int32_t root_fid,
    bool is_template_build,
    const GpuVfs& vfs,
    const PpVfsShared& sh,
    PpTuState& st,
    PpScratch& scr,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* my_chunks,
    uint32_t max_chunks_per_tu,
    uint32_t& out_nchunks,
    PpIncFrame* inc_stk,
    uint32_t* if_endif_stk,
    uint32_t* d_tmpl_fids = nullptr,
    bool skip_tmpl_blob = false,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    int64_t* s_if_vals = nullptr,
    PpIfFbCache iffb = {},
    PpMacroPushEntry* push_stk = nullptr,
    uint32_t* d_tu_inc_bits = nullptr,
    uint32_t inc_words_per_tu = 0u)
{
    uint32_t nchunks = 0;
    int      push_sp = 0;
    static constexpr int PP_MAX_PUSH_MACRO = 64;
    uint64_t t_tu0 = d_p1_prof ? clock64() : 0ULL;
    uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0, t_if_fb = 0;
    uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0, n_if_fb = 0;
    uint32_t max_fb_kclk = 0, max_fb_off = 0, max_fb_len = 0, max_fb_fid = 0;

    // ftlc-style Per-Header Pass-1 recording state (records 1 pure-guarded header at a time!)
    int32_t      rec_fid         = -1;
    int          rec_sp          = -1;
    int          rec_entry_if_sp = 0;
    uint32_t     rec_entry_epoch = 0;
    uint32_t     rec_smark       = 0;
    PpP1Act*     rec_acts        = nullptr;
    HdrCacheDep* rec_deps        = nullptr;
    uint32_t     rec_nacts       = 0;
    uint32_t     rec_ndeps       = 0;
    bool         rec_ok          = false;
    bool         rec_child_inc   = false;
    bool         rec_had_undef   = false;
    static constexpr uint32_t P1_MAX_REC_ACTS = 2048u;
    static constexpr uint32_t P1_MAX_REC_DEPS = 64u;

    auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
        if (!rec_ok) return;
        if (rec_nacts < P1_MAX_REC_ACTS) {
            rec_acts[rec_nacts++] = {w0, w1, w2};
        } else {
            rec_ok = false;
        }
    };
    auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
        if (!rec_ok) return;
        for (uint32_t k = 0; k < rec_ndeps; k++) {
            if (rec_deps[k].hash == dh) {
                if (rec_deps[k].def_id != ddid) rec_ok = false;
                return;
            }
        }
        if (rec_ndeps < P1_MAX_REC_DEPS) {
            rec_deps[rec_ndeps++] = {dh, ddid, 0u};
        } else {
            rec_ok = false;
        }
    };

    auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
        if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
        uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : (max_chunks_per_tu > 0 ? max_chunks_per_tu - 1 : 0);
        if (nchunks < limit) {
            PpChunk& c = my_chunks[nchunks++];
            c.tu_id      = tu;
            c.file_id    = fid;
            c.src_off    = global_off;
            c.src_len    = len;
            c.line_start = lstart;
            c.epoch      = st.epoch;
            c.flags      = cflags;
            c.dir_id     = cache_did;
        }
    };

    // O(1) gap emission! ZERO byte scanning in Pass 1 — all chunk splitting runs in parallel Pass 1.5 across 82 SMs!
    auto emit_active_gap = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
        if (!is_template_build && fr.file_id >= 0 && fr.vfile_id < 0 && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
        int32_t chunk_fid = (fr.vfile_id >= 0) ? -(fr.vfile_id + 2) : fr.file_id;
        emit_chunk(chunk_fid, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
    };

    int inc_sp = 0;
    int if_sp  = 0;
    uint32_t total_includes = 0;
    PpIfFastCache if_fc;
    if_fc.init();

    // Cross-#if/#else/#endif unbalanced-paren macro continuation state (e.g. malloc(\n#ifdef...\n#else...\n#endif\n);)
    int      cont_pbal   = 0;
    int32_t  cont_fid    = -1;
    uint32_t cont_leader = UINT32_MAX;
    uint32_t cont_bytes  = 0;

    auto scan_paren_bal = [&](const char* s, uint32_t len, int bal, uint32_t& out_close_pos) -> int {
        out_close_pos = UINT32_MAX;
        bool in_lcom = false, in_bcom = false, in_str = false, in_chr = false;
        for (uint32_t p = 0; p < len; p++) {
            char ch = s[p];
            if (in_lcom) { if (ch == '\n') in_lcom = false; continue; }
            if (in_bcom) { if (ch == '*' && p + 1 < len && s[p + 1] == '/') { in_bcom = false; p++; } continue; }
            if (in_str || in_chr) {
                if (ch == '\\' && p + 1 < len) { p++; continue; }
                if ((in_str && ch == '"') || (in_chr && ch == '\'')) { in_str = false; in_chr = false; }
                continue;
            }
            if (ch == '/' && p + 1 < len && s[p + 1] == '/') { in_lcom = true; p++; continue; }
            if (ch == '/' && p + 1 < len && s[p + 1] == '*') { in_bcom = true; p++; continue; }
            if (ch == '"') { in_str = true; continue; }
            if (ch == '\'') { in_chr = true; continue; }
            if (ch == '(') { bal++; }
            else if (ch == ')') {
                if (bal > 0) {
                    bal--;
                    if (bal == 0 && out_close_pos == UINT32_MAX) {
                        uint32_t q = p + 1;
                        while (q < len && s[q] != '\n') q++;
                        if (q < len) q++;
                        out_close_pos = q;
                        return 0;
                    }
                }
            }
        }
        return bal;
    };

    auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
        if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
        const char* fdata = vfs.d_data + fr.data_off;
        if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            uint32_t close_rel = UINT32_MAX;
            int nbal = scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
            if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                rel_s += close_rel;
                cur_did = UINT32_MAX;
                gflags = before_cond_dir ? GAP_UNBAL_OPEN_PAREN : 0;
                if (rel_s >= rel_e) return;
                // Fall through to emit remainder normally (and check if it opens a new unbalanced paren!)
            } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                my_chunks[cont_leader].epoch = st.epoch;
                cont_pbal = nbal;
                cont_bytes += (rel_e - rel_s);
                return;
            } else {
                cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
            }
        }
        uint32_t prev_nc = nchunks;
        emit_active_gap(fr, rel_s, rel_e, line_s, gflags, cur_did);
        if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc &&
            ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            PpChunk& lc = my_chunks[nchunks - 1];
            if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                // O(1) exact pbal from k_vfs_classify_gaps upper 4 bits (eliminates 5M+ clk scan_paren_bal on sqlite3.c!)
                int b = (int)(gflags >> 4);
                if (b == 0 || b >= 15) {
                    uint32_t dummy_close = UINT32_MAX;
                    b = scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                    if (dummy_close != UINT32_MAX) {
                        uint32_t pos = dummy_close;
                        b = 0;
                        while (pos < lc.src_len) {
                            uint32_t sub_c = UINT32_MAX;
                            b = scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                            if (sub_c == UINT32_MAX) break;
                            pos += sub_c;
                            b = 0;
                        }
                    }
                }
                if (b > 0) {
                    lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                    lc.dir_id = UINT32_MAX;
                    cont_pbal   = b;
                    cont_fid    = fr.file_id;
                    cont_leader = nchunks - 1;
                    cont_bytes  = lc.src_len;
                }
            }
        }
        if (rec_ok && inc_sp - 1 == rec_sp && nchunks > prev_nc) {
            const PpChunk& ec = my_chunks[nchunks - 1];
            if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                rec_push_act(w0, ec.dir_id, w2);
            } else {
                rec_ok = false;
            }
        }
    };

    auto verify_p1_deps = [&](const PpP1HdrMeta& meta) -> bool {
        uint32_t d0 = meta.dep_off, dc = meta.dep_cnt & 0x7FFFFFFFu;
        for (uint32_t k = 0; k < dc; k++) {
            HdrCacheDep dep = p1h.deps[d0 + k];
            if (dep.def_id == UINT32_MAX) {
                if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                    uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                    uint16_t tag = (uint16_t)(dep.hash >> 32);
                    while (cur != PP_HASH_EMPTY) {
                        const PpMacroVer& mv = st.macros[cur];
                        if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && sh.defs[mv.def_id].name_hash == dep.hash) {
                            return false;
                        }
                        cur = mv.next;
                    }
                }
            } else {
                if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) return false;
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & (st.hash_cap - 1u))];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                bool found = false;
                while (cur != PP_HASH_EMPTY) {
                    const PpMacroVer& mv = st.macros[cur];
                    if (mv.undef_epoch == UINT32_MAX && mv.tag16 == tag && mv.def_id == dep.def_id) {
                        found = true; break;
                    }
                    cur = mv.next;
                }
                if (!found) return false;
            }
        }
        return true;
    };

    auto push_file = [&](int32_t fid) {
        if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
            int same_cnt = 0;
            for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
            if (same_cnt >= 2) return;
            total_includes++;
            if (d_tmpl_fids && fid >= 0) d_tmpl_fids[(uint32_t)fid >> 5] |= (1u << ((uint32_t)fid & 31));
            const VfsFileEntry& f = vfs.d_files[fid];
            uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
            if (!is_template_build && p1h.state && !d_tu_inc_bits && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                uint32_t base_sl = (uint32_t)fid * 2u;
                for (uint32_t w = 0u; w < 2u; w++) {
                    if (ld_acquire_u32(p1h.state + base_sl + w) == 2u) {
                        PpP1HdrMeta meta = p1h.meta[base_sl + w];
                        if (verify_p1_deps(meta)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt, 0, -1, (uint32_t)if_sp};
                            }
                            return;
                        }
                    }
                }
                if (ld_acquire_u32(p1h.state + base_sl) == 0u && rec_fid < 0 && (de - ds) >= 8u && atomicCAS(p1h.state + base_sl, 0u, 1u) == 0u) {
                    rec_smark = scr.mark();
                    uint32_t acap = 0, dcap = 0;
                    rec_acts = (PpP1Act*)scr.alloc(P1_MAX_REC_ACTS * sizeof(PpP1Act), acap);
                    rec_deps = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                    if (acap >= P1_MAX_REC_ACTS * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                        rec_fid         = fid;
                        rec_sp          = inc_sp;
                        rec_entry_if_sp = if_sp;
                        rec_entry_epoch = st.epoch;
                        rec_nacts       = 0;
                        rec_ndeps       = 0;
                        rec_ok          = true;
                        rec_child_inc   = false;
                        rec_had_undef   = false;
                    } else {
                        scr.restore(rec_smark);
                        st_release_u32(p1h.state + base_sl, 3u);
                    }
                }
            }
            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u, 0, -1, (uint32_t)if_sp};
        }
    };

    if (is_template_build) {
        for (uint32_t i = 0; i < num_predefs; i++) {
            pp_install_macro_def(st, sh, d_predef_ids[i]);
        }
        for (int fi = (int)vfs.num_force_inc - 1; fi >= 0; fi--) {
            if (vfs.force_inc_fids[fi] >= 0) push_file(vfs.force_inc_fids[fi]);
        }
    } else {
        // Emit cached pre-expanded forced-header blob as chunk 0 (skipped if cloned from a Multi-PCH!)
        if (!skip_tmpl_blob && sh.tmpl_pp_len > 0) {
            emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
        }
        push_file(root_fid);
    }

    auto emit_pp_err = [&](const PpIncFrame& ef, uint32_t g_off, uint32_t line_ov, const char* msg) {
        if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
        if (is_template_build || !sh.diag.d_recs) return;
        int32_t rfid = (ef.vfile_id >= 0) ? -(ef.vfile_id + 2) : ef.file_id;
        diag_emit_raw(sh.diag.d_recs, sh.diag.d_cnt, sh.diag.cap, tu, DIAG_ERROR, DSTG_PP_RAW,
                      rfid, g_off, 1u, (ef.line_bias != 0) ? line_ov : 0u, 0u, msg);
    };
    auto emit_pp_diag_slice = [&](const PpIncFrame& ef, uint32_t g_off, uint32_t line_ov,
                                  uint8_t sev, const char* pfx, const char* sp, uint32_t sl, const char* sfx) {
        if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
        if (is_template_build || !sh.diag.d_recs) return;
        int32_t idx = diag_alloc_slot(sh.diag.d_recs, sh.diag.d_cnt, sh.diag.cap);
        if (idx < 0) return;
        GpuDiagRec& r = sh.diag.d_recs[idx];
        r.tu_id         = tu;
        r.raw_file_id   = (ef.vfile_id >= 0) ? -(ef.vfile_id + 2) : ef.file_id;
        r.byte_off      = g_off;
        r.tok_len       = 1u;
        r.line_override = (ef.line_bias != 0) ? line_ov : 0u;
        r.col_override  = 0u;
        r.severity      = sev;
        r.stage         = DSTG_PP_RAW;
        r.code          = 0;
        uint32_t pos    = 0;
        r.msg[0]        = '\0';
        diag_buf_put_cstr(r.msg, sizeof(r.msg), pos, pfx);
        diag_buf_put_slice(r.msg, sizeof(r.msg), pos, sp, sl, 96u);
        diag_buf_put_cstr(r.msg, sizeof(r.msg), pos, sfx);
    };
    auto emit_pp_err_slice = [&](const PpIncFrame& ef, uint32_t g_off, uint32_t line_ov,
                                 const char* pfx, const char* sp, uint32_t sl, const char* sfx) {
        emit_pp_diag_slice(ef, g_off, line_ov, DIAG_ERROR, pfx, sp, sl, sfx);
    };

    while (inc_sp > 0) {
        PpIncFrame& fr = inc_stk[inc_sp - 1];

        // Ultra-fast tight-loop ftlc-style header macro-batch replay (ZERO d_dirs reads, ZERO #if evals!)
        if (fr.act_end > 0u) {
            uint32_t aidx = fr.act_idx;
            uint32_t aend = fr.act_end;
            int32_t  rfid = fr.file_id;
            const PpP1Act* acts = p1h.acts;
            bool pushed_child = false;
            while (aidx < aend) {
                PpP1Act act = acts[aidx++];
                uint8_t ak = (uint8_t)(act.w2 >> 28);
                if (ak == P1ACT_DEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_install_macro_def(st, sh, act.w1, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_CHUNK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    uint32_t lstart  = act.w2 & 0xFFFFFFu;
                    uint32_t cflags  = (act.w2 >> 24) & 0xFu;
                    emit_chunk(rfid, src_off, src_len, lstart, cflags, act.w1);
                } else if (ak == P1ACT_INC) {
                    rfid = fr.file_id;
                    uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
                    if (d_p1_prof) n_inc_vis++;
                    int32_t target = (int32_t)(uint32_t)act.w0;
                    uint32_t word = (uint32_t)target >> 5;
                    uint32_t bit  = 1u << ((uint32_t)target & 31);
                    if (!(st.pragma_once[word] & bit)) {
                        const VfsFileEntry& tf = vfs.d_files[target];
                        bool guarded = (tf.guard_hash != 0 &&
                                        pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                        if (guarded) {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                        } else {
                            if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                            fr.act_idx = aidx;
                            push_file(target);
                            if (d_p1_prof) t_inc += clock64() - ti0;
                            pushed_child = true;
                            break;
                        }
                    }
                    if (d_p1_prof) t_inc += clock64() - ti0;
                } else if (ak == P1ACT_UNDEF) {
                    uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                    pp_undef_macro(st, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                    if (d_p1_prof) t_def += clock64() - td0;
                } else if (ak == P1ACT_PRAGMA_PACK) {
                    uint32_t src_off = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                    uint32_t src_len = (uint32_t)(act.w0 >> 32);
                    emit_chunk(rfid, src_off, src_len, act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                } else if (ak == P1ACT_SET_FID) {
                    rfid = (int32_t)(uint32_t)act.w0;
                }
            }
            if (!pushed_child) inc_sp--;
            continue;
        }

        if (fr.dir_idx >= fr.dir_end) {
            if (fr.pos < fr.len) {
                uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
            }
            if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
            if (rec_fid >= 0 && inc_sp - 1 == rec_sp) {
                uint32_t rec_sl = (uint32_t)rec_fid * 2u;
                if (rec_ok && if_sp == rec_entry_if_sp && cont_pbal == 0) {
                    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
                    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
                    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
                        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
                        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
                        p1h.meta[rec_sl] = {aoff, rec_nacts, doff, rec_ndeps};
                        __threadfence();
                        st_release_u32(p1h.state + rec_sl, 2u);
                        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
                    } else {
                        st_release_u32(p1h.state + rec_sl, 3u);
                    }
                } else {
                    st_release_u32(p1h.state + rec_sl, 3u);
                }
                scr.restore(rec_smark);
                rec_fid = -1; rec_sp = -1; rec_ok = false;
            }
            inc_sp--;
            continue;
        }

        uint32_t cur_did = fr.dir_idx++;
        const VfsDirEntry& dir = d_dirs[cur_did];
        uint32_t rel_ls  = dir.global_start - fr.data_off;
        uint32_t rel_end = dir.global_end   - fr.data_off;
        if (rel_end > fr.len) rel_end = fr.len;
        uint32_t phys_start_no = (dir.global_nl - fr.base_nl) + 1u;
        uint32_t phys_end_no   = (dir.end_global_nl - fr.base_nl) + 1u;
        uint32_t line_start_no = (uint32_t)((int32_t)phys_start_no + fr.line_bias);
        uint32_t end_line_no   = (uint32_t)((int32_t)phys_end_no   + fr.line_bias);

        uint8_t dk = dir.kind;
        bool is_cond_dir = pp_is_cond_dir(dk);

        if (rel_ls > fr.pos) {
            uint64_t tg0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_gap_bytes += (rel_ls - fr.pos);
            emit_gap_with_cont(fr, fr.pos, rel_ls, fr.line, dir.gap_flags, cur_did, is_cond_dir);
            if (d_p1_prof) t_gap += clock64() - tg0;
        }
        fr.pos  = rel_end;
        fr.line = end_line_no;
        if (d_p1_prof) n_dirs_vis++;

        // O(1) fast path: #define installs pre-parsed shared VfsMacroDef in 1 global load!
        if (dk == DIR_DEFINE) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.macro_def_id != UINT32_MAX) {
                if (dir._pad[1] & DIR_ERR_DEFINE_BAD) {
                    uint8_t ef = sh.defs[dir.macro_def_id].extra_flags;
                    if (ef & VMDX_ERR_PASTE_EDGE) {
                        emit_pp_err(fr, dir.global_hash, line_start_no,
                                    "'##' cannot appear at either end of a macro expansion");
                    }
                    if (ef & VMDX_ERR_DUP_PARAM) {
                        emit_pp_err(fr, dir.global_hash, line_start_no,
                                    "duplicate macro parameter name");
                    }
                }
                pp_install_macro_def(st, sh, dir.macro_def_id, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_UNDEF) {
            uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
            if (dir.arg_len > 0) {
                pp_undef_macro(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_had_undef = true;
                    if (dir.arg_len < 0x1000000u) {
                        rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                    } else rec_ok = false;
                }
            }
            if (d_p1_prof) t_def += clock64() - td0;
            continue;
        }
        if (dk == DIR_INCLUDE || dk == DIR_INCLUDE_NEXT) {
            uint64_t ti0 = d_p1_prof ? clock64() : 0ULL;
            if (d_p1_prof) n_inc_vis++;
            int32_t target = dir.resolved_fid;
            if (target == -2) {
                if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
                // Rare computed `#include MACRO`
                const char* s = vfs.d_data + fr.data_off;
                uint32_t dp = (dir.global_hash - fr.data_off) + 1;
                while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                uint32_t rest_e = rel_end;
                if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                uint32_t rlen = rest_e - dp;
                uint32_t sm = scr.mark(), cap = 0, cap2 = 0;
                char* cl = scr.alloc(rlen + 32, cap);
                char* exp_inc = scr.alloc(512, cap2);
                uint32_t cln = 0;
                pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                uint32_t k = 0; while (k < cln && is_space_ch((unsigned char)cl[k])) k++;
                PpOutBuf ob{exp_inc, cap2 > 0 ? (cap2 - 1) : 0, 0, false};
                PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, fr.file_id, st.epoch, false, false, nullptr, nullptr, nullptr, 9999, {}};
                pp_expand_buffer<false>(ectx, line_start_no, cl + k, cln - k, ob, nullptr, 0, 0);
                uint32_t inc_l = (ob.len < cap2) ? ob.len : (cap2 > 0 ? cap2 - 1 : 0);
                uint32_t z = 0; while (z < inc_l && is_space_ch((unsigned char)exp_inc[z])) z++;
                const char* inc_s = exp_inc + z; inc_l -= z;
                if (inc_l >= 2 && (inc_s[0] == '"' || inc_s[0] == '<')) {
                    bool quoted = (inc_s[0] == '"');
                    char close = quoted ? '"' : '>';
                    uint32_t e = 1; while (e < inc_l && inc_s[e] != close) e++;
                    if (e > 1) {
                        target = vfs_resolve_include(vfs, fr.file_id, inc_s + 1, e - 1, quoted, dk == DIR_INCLUDE_NEXT);
                        if (target < 0) {
                            // C99 §6.10.2p4: macro-expanded computed `#include` (e.g. Linux `TRACE_INCLUDE(TRACE_INCLUDE_FILE)`
                            // -> `<trace/events/ initcall .h>` or `"../../arch/x86/include/asm/trace / msr .h"`) may contain
                            // token-separator spaces around `/` or `.` inserted by macro substitution -> compact and retry!
                            char compact[384];
                            uint32_t clen = 0u;
                            for (uint32_t q = 1u; q < e && clen < 383u; q++) {
                                char ch = inc_s[q];
                                if (ch == ' ' || ch == '\t') continue;
                                compact[clen++] = ch;
                            }
                            if (clen > 0u && clen != e - 1u) {
                                target = vfs_resolve_include(vfs, fr.file_id, compact, clen, quoted, dk == DIR_INCLUDE_NEXT);
                            }
                            // Quoted computed include (e.g. Linux `define_trace.h` `#define TRACE_INCLUDE_PATH .`):
                            // fallback to parent includer's directory when per-file `-I` was not passed in a single-batch build.
                            if (target < 0 && quoted && dk == DIR_INCLUDE && inc_sp >= 2) {
                                int32_t pfid = inc_stk[inc_sp - 2].file_id;
                                target = vfs_resolve_include(vfs, pfid, inc_s + 1, e - 1, true, false);
                                if (target < 0 && clen > 0u && clen != e - 1u) {
                                    target = vfs_resolve_include(vfs, pfid, compact, clen, true, false);
                                }
                            }
                        }
                    }
                }
                scr.restore(sm);
            }
            if (target >= 0) {
                if (is_template_build && d_tmpl_fids) {
                    d_tmpl_fids[(uint32_t)target >> 5] |= (1u << ((uint32_t)target & 31u));
                } else if (!is_template_build && d_tu_inc_bits && (uint32_t)target < inc_words_per_tu * 32u) {
                    d_tu_inc_bits[(size_t)tu * inc_words_per_tu + ((uint32_t)target >> 5)] |= (1u << ((uint32_t)target & 31u));
                }
                if (rec_ok && inc_sp - 1 == rec_sp) {
                    rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                }
                uint32_t word = (uint32_t)target >> 5;
                uint32_t bit  = 1u << ((uint32_t)target & 31);
                if (st.pragma_once[word] & bit) {
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue; // 1-bit O(1) skip!
                }
                const VfsFileEntry& tf = vfs.d_files[target];
                bool guarded = (tf.guard_hash != 0 &&
                                pp_bc_lookup_global(st, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                if (guarded) {
                    if (d_file_pure_guard[target]) st.pragma_once[word] |= bit;
                    if (d_p1_prof) t_inc += clock64() - ti0;
                    continue;
                }
                if (d_file_pure_guard[target]) st.pragma_once[word] |= bit; // promote pure guard to 1-bit!
                if (rec_ok && inc_sp - 1 == rec_sp) rec_child_inc = true;
                push_file(target);
            } else {
                // Missing header in active #include directive
                const char* hs = vfs.d_data + dir.arg_off;
                uint32_t hl = dir.arg_len;
                uint32_t k = 0;
                while (k < hl && (hs[k] == ' ' || hs[k] == '\t')) k++;
                const char* nm_p = hs + k;
                uint32_t nm_l = (hl > k) ? (hl - k) : 0u;
                if (k < hl && (hs[k] == '"' || hs[k] == '<')) {
                    char clc = (hs[k] == '"') ? '"' : '>';
                    uint32_t e = k + 1u;
                    while (e < hl && hs[e] != clc && hs[e] != '\n') e++;
                    nm_p = hs + k + 1u;
                    nm_l = (e > k + 1u) ? (e - (k + 1u)) : 0u;
                }
                emit_pp_err_slice(fr, dir.global_hash, line_start_no, "'", nm_p, nm_l, "' file not found");
            }
            if (d_p1_prof) t_inc += clock64() - ti0;
            continue;
        }
        if (dk == DIR_ERROR || dk == DIR_WARNING) {
            const char* es = vfs.d_data + dir.arg_off;
            uint32_t el = dir.arg_len;
            uint32_t k = 0;
            while (k < el && (es[k] == ' ' || es[k] == '\t')) k++;
            // Trim trailing whitespace and trailing // comment outside quotes
            uint32_t ee = k;
            bool in_q = false;
            for (uint32_t q = k; q < el; q++) {
                char ch = es[q];
                if (ch == '\n' || ch == '\r') break;
                if (ch == '"' && (q == k || es[q - 1] != '\\')) in_q = !in_q;
                if (!in_q && ch == '/' && q + 1 < el && es[q + 1] == '/') break;
                ee = q + 1u;
            }
            while (ee > k && (es[ee - 1] == ' ' || es[ee - 1] == '\t')) ee--;
            if (dk == DIR_ERROR) {
                emit_pp_err_slice(fr, dir.global_hash, line_start_no, "#error ", es + k, ee - k, "");
            } else {
                bool as_err = ((sh.compile_flags & CF_WERROR) != 0u) ||
                              (!cf_is_c23(sh.compile_flags) && ((sh.compile_flags & CF_PEDANTIC_ERRORS) != 0u));
                emit_pp_diag_slice(fr, dir.global_hash, line_start_no,
                                   as_err ? DIAG_ERROR : DIAG_WARNING, "#warning ", es + k, ee - k, "");
            }
            continue;
        }
        if (dk == DIR_PRAGMA_ONCE) {
            uint32_t word = (uint32_t)fr.file_id >> 5;
            uint32_t bit  = 1u << ((uint32_t)fr.file_id & 31);
            st.pragma_once[word] |= bit;
            continue;
        }
        if (dk == DIR_PRAGMA_PACK) {
            uint32_t plen = dir.global_end - dir.global_start;
            emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
            if (rec_ok && inc_sp - 1 == rec_sp) {
                if (line_start_no < 0x1000000u) {
                    rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                 (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                } else rec_ok = false;
            }
            continue;
        }
        if (dk == DIR_LINE) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            if (dir.arg_len > 0) {
                uint32_t sm = scr.mark(), cap = 0;
                char* cl = scr.alloc(dir.arg_len + 32u, cap);
                uint32_t cln = 0;
                pp_strip_comments_and_splice(vfs.d_data + dir.arg_off, dir.arg_len, cl, cap, cln);
                // Check if any identifier exists outside string literals -> C99 §6.10.4 macro expansion!
                bool has_ident = false;
                bool in_q = false;
                for (uint32_t q = 0; q < cln; q++) {
                    char ch = cl[q];
                    if (ch == '"' && (q == 0 || cl[q - 1] != '\\')) in_q = !in_q;
                    else if (!in_q && is_ident_start_ch((unsigned char)ch)) { has_ident = true; break; }
                }
                const char* ls_ptr = cl;
                uint32_t ls_len = cln;
                if (has_ident) {
                    uint32_t ecap = 0;
                    char* exp_ln = scr.alloc(512u, ecap);
                    PpOutBuf ob{exp_ln, ecap > 0 ? (ecap - 1u) : 0u, 0, false};
                    int32_t cur_cfid = (fr.vfile_id >= 0) ? -(fr.vfile_id + 2) : fr.file_id;
                    PpExpCtx ectx{&st, &sh, &vfs, st.bloom, &scr, nullptr, nullptr, nullptr, nullptr, cur_cfid, st.epoch, false, false, nullptr, nullptr, nullptr, 9999, {}};
                    pp_expand_buffer<false>(ectx, line_start_no, cl, cln, ob, nullptr, 0, 0);
                    ls_ptr = exp_ln;
                    ls_len = (ob.len < ecap) ? ob.len : (ecap > 0 ? ecap - 1u : 0u);
                }
                uint32_t k = 0;
                while (k < ls_len && is_space_ch((unsigned char)ls_ptr[k])) k++;
                if (k < ls_len && is_digit_ch((unsigned char)ls_ptr[k])) {
                    uint32_t new_line = 0;
                    while (k < ls_len && is_digit_ch((unsigned char)ls_ptr[k])) {
                        new_line = new_line * 10u + (uint32_t)(ls_ptr[k++] - '0');
                    }
                    fr.line_bias = (int32_t)new_line - (int32_t)phys_end_no;
                    fr.line = new_line;
                    while (k < ls_len && is_space_ch((unsigned char)ls_ptr[k])) k++;
                    if (k < ls_len && ls_ptr[k] == '"' && sh.vfiles && sh.vfile_text && sh.vfile_bumps) {
                        uint32_t fs = ++k;
                        while (k < ls_len && ls_ptr[k] != '"') {
                            if (ls_ptr[k] == '\\' && k + 1u < ls_len) k += 2u;
                            else k++;
                        }
                        if (k < ls_len) {
                            uint32_t flen = k - fs;
                            uint32_t vid  = atomicAdd(sh.vfile_bumps + 0, 1u);
                            uint32_t toff = atomicAdd(sh.vfile_bumps + 1, flen + 1u);
                            if (vid < sh.vfile_cap && toff + flen + 1u <= sh.vfile_text_cap) {
                                for (uint32_t q = 0; q < flen; q++) sh.vfile_text[toff + q] = ls_ptr[fs + q];
                                sh.vfile_text[toff + flen] = '\0';
                                sh.vfiles[vid] = {toff, flen};
                                fr.vfile_id = (int32_t)vid;
                            }
                        }
                    }
                }
                scr.restore(sm);
            }
            continue;
        }
        if (dk == DIR_PRAGMA_PUSH_MACRO) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            if (push_stk && dir.arg_len > 0 && push_sp < PP_MAX_PUSH_MACRO) {
                int32_t mid = pp_bc_lookup_global(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                uint32_t saved_def_id = (mid >= 0) ? st.macros[mid].def_id : UINT32_MAX;
                push_stk[push_sp++] = {dir.arg_hash, saved_def_id, dir.arg_len};
            }
            continue;
        }
        if (dk == DIR_PRAGMA_POP_MACRO) {
            if (rec_ok && inc_sp - 1 == rec_sp) rec_ok = false;
            if (push_stk && dir.arg_len > 0) {
                for (int idx = push_sp - 1; idx >= 0; idx--) {
                    if (push_stk[idx].name_hash == dir.arg_hash && push_stk[idx].name_len == dir.arg_len) {
                        uint32_t saved_def_id = push_stk[idx].def_id;
                        for (int q = idx; q + 1 < push_sp; q++) push_stk[q] = push_stk[q + 1];
                        push_sp--;
                        if (saved_def_id == UINT32_MAX) {
                            pp_undef_macro(st, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                        } else {
                            pp_install_macro_def(st, sh, saved_def_id, dir.arg_hash);
                        }
                        break;
                    }
                }
            }
            continue;
        }
        if (dk == DIR_ENDIF) {
            if (if_sp > (int)fr.entry_if_sp) {
                if_sp--;
            } else {
                emit_pp_err(fr, dir.global_hash, line_start_no, "#endif without #if");
            }
            continue;
        }
        if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELIFDEF || dk == DIR_ELIFNDEF || dk == DIR_ELSE) {
            // We were executing the TAKEN branch! Jump O(1) directly past matching #endif!
            if (if_sp > (int)fr.entry_if_sp) {
                if ((dk == DIR_ELIFDEF || dk == DIR_ELIFNDEF) &&
                    !cf_is_c23(sh.compile_flags) && (sh.compile_flags & CF_PEDANTIC_ERRORS)) {
                    emit_pp_err(fr, dir.global_hash, line_start_no,
                                (dk == DIR_ELIFDEF) ? "#elifdef is a C23 extension" : "#elifndef is a C23 extension");
                }
                uint32_t end_i = if_endif_stk[--if_sp];
                if (end_i < fr.dir_end) {
                    const VfsDirEntry& ed = d_dirs[end_i];
                    uint32_t er = ed.global_end - fr.data_off;
                    if (er > fr.len) er = fr.len;
                    fr.pos = er;
                    fr.line = (uint32_t)((int32_t)((ed.end_global_nl - fr.base_nl) + 1u) + fr.line_bias);
                    fr.dir_idx = end_i + 1;
                } else {
                    fr.pos = fr.len;
                    fr.dir_idx = fr.dir_end;
                }
            } else {
                const char* emsg = (dk == DIR_ELSE)     ? "#else without #if" :
                                   (dk == DIR_ELIFDEF)  ? "#elifdef without #if" :
                                   (dk == DIR_ELIFNDEF) ? "#elifndef without #if" :
                                                          "#elif without #if";
                emit_pp_err(fr, dir.global_hash, line_start_no, emsg);
            }
            continue;
        }
        if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
            uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
            // Evaluate branch chain iteratively with O(1) alt_dir_idx jumps when false!
            uint32_t b_idx = cur_did;
            uint32_t end_i = dir.endif_dir_idx;
            if (end_i >= fr.dir_end) {
                emit_pp_err(fr, dir.global_hash, line_start_no, "unterminated conditional directive");
            }
            if (dir._pad[1] & DIR_ERR_HAS_BAD_ELSE) {
                uint32_t cx = dir.alt_dir_idx;
                int cguard = 0;
                while (cx > cur_did && cx < end_i && cx < fr.dir_end && cguard++ < 256) {
                    const VfsDirEntry& cd = d_dirs[cx];
                    uint32_t cline = (uint32_t)((int32_t)((cd.global_nl - fr.base_nl) + 1u) + fr.line_bias);
                    if (cd._pad[1] & DIR_ERR_ELSE_AFTER_ELSE) {
                        emit_pp_err(fr, cd.global_hash, cline, "#else after #else");
                    } else if (cd._pad[1] & DIR_ERR_ELIF_AFTER_ELSE) {
                        const char* emsg = (cd.kind == DIR_ELIFDEF)  ? "#elifdef after #else" :
                                           (cd.kind == DIR_ELIFNDEF) ? "#elifndef after #else" :
                                                                       "#elif after #else";
                        emit_pp_err(fr, cd.global_hash, cline, emsg);
                    }
                    uint32_t nx = cd.alt_dir_idx;
                    if (nx <= cx || nx >= end_i) break;
                    cx = nx;
                }
            }
            bool taken = false;
            while (b_idx < end_i && b_idx < fr.dir_end) {
                const VfsDirEntry& bd = d_dirs[b_idx];
                uint8_t bk = bd.kind;
                bool cond = false;
                if (bk == DIR_IF_1 || bk == DIR_ELIF_1 || bk == DIR_ELSE) {
                    cond = true;
                } else if (bk == DIR_IF_0 || bk == DIR_ELIF_0) {
                    cond = false;
                } else if (bk == DIR_IFDEF || bk == DIR_IFNDEF || bk == DIR_ELIFDEF || bk == DIR_ELIFNDEF) {
                    uint32_t bline = (uint32_t)((int32_t)((bd.global_nl - fr.base_nl) + 1u) + fr.line_bias);
                    if ((bk == DIR_ELIFDEF || bk == DIR_ELIFNDEF) &&
                        !cf_is_c23(sh.compile_flags) && (sh.compile_flags & CF_PEDANTIC_ERRORS)) {
                        emit_pp_err(fr, bd.global_hash, bline,
                                    (bk == DIR_ELIFDEF) ? "#elifdef is a C23 extension" : "#elifndef is a C23 extension");
                    }
                    if ((bk == DIR_ELIFDEF || bk == DIR_ELIFNDEF) && bd.arg_len == 0) {
                        emit_pp_err(fr, bd.global_hash, bline,
                                    (bk == DIR_ELIFDEF) ? "macro name missing after #elifdef" : "macro name missing after #elifndef");
                        cond = false;
                    } else {
                        int32_t mid = (bd.arg_len > 0)
                                      ? pp_bc_lookup_global(st, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                        bool is_def = (mid >= 0) ||
                                      (pp_has_pred_kind(vfs.d_data + bd.arg_off, bd.arg_len) != 0u);
                        cond = (bk == DIR_IFDEF || bk == DIR_ELIFDEF) ? is_def : !is_def;
                        if (rec_ok && inc_sp - 1 == rec_sp) {
                            bool is_own_guard = (bk == DIR_IFNDEF && b_idx == d_fdir_start[rec_fid]);
                            if (!is_own_guard) {
                                if (rec_child_inc || rec_had_undef) {
                                    rec_ok = false;
                                } else if (mid >= 0) {
                                    if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                        rec_push_dep(bd.arg_hash, st.macros[mid].def_id);
                                    }
                                } else {
                                    rec_push_dep(bd.arg_hash, UINT32_MAX);
                                }
                            }
                        }
                    }
                } else if (bk == DIR_IF || bk == DIR_ELIF) {
                    bool rec_this_if = (rec_ok && inc_sp - 1 == rec_sp);
                    uint32_t* p_dc = d_p1_prof ? &n_if_dir : nullptr;
                    uint32_t* p_fc = d_p1_prof ? &n_if_fb  : nullptr;
                    uint64_t* p_fk = d_p1_prof ? &t_if_fb  : nullptr;
                    uint64_t prev_fk = t_if_fb;
                    int64_t bc_val = 0;
                    if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                        pp_eval_if_bc(st, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                        cond = (bc_val != 0);
                        if (p_dc) (*p_dc)++;
                        if (rec_this_if) {
                            if (rec_child_inc || rec_had_undef) {
                                rec_ok = false;
                            } else {
                                // Record external macro dependencies of all bytecode ops in this #if!
                                const IfBcInst* bc = sh.if_bc + bd.macro_def_id;
                                for (uint32_t q = 0; rec_ok; q++) {
                                    IfBcInst bi = bc[q];
                                    if (bi.op == IBC_END) break;
                                    if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
                                        int32_t mid = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (mid >= 0) {
                                            const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                                            if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) {
                                                rec_ok = false; // alias chain -> abort conservatively
                                            } else if (st.macros[mid].def_epoch <= rec_entry_epoch) {
                                                rec_push_dep(bi.val, st.macros[mid].def_id);
                                            }
                                        } else {
                                            rec_push_dep(bi.val, UINT32_MAX);
                                        }
                                    } else if (bi.op == IBC_CALL_GNUC_PRQ) {
                                        if (bi.flags == 0u) {
                                            if (if_fc.mid_gnuc_prereq >= 0 && st.macros[if_fc.mid_gnuc_prereq].def_epoch <= rec_entry_epoch)
                                                rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc_prereq].def_id].name_hash, st.macros[if_fc.mid_gnuc_prereq].def_id);
                                            if (if_fc.mid_gnuc != -2) {
                                                if (if_fc.mid_gnuc >= 0 && st.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                                                    rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc].def_id].name_hash, st.macros[if_fc.mid_gnuc].def_id);
                                                else if (if_fc.mid_gnuc < 0)
                                                    rec_push_dep(fnv1a_hash("__GNUC__", 8u), UINT32_MAX);
                                                if (if_fc.mid_gnuc_minor >= 0 && st.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                                                    rec_push_dep(sh.defs[st.macros[if_fc.mid_gnuc_minor].def_id].name_hash, st.macros[if_fc.mid_gnuc_minor].def_id);
                                                else if (if_fc.mid_gnuc_minor < 0)
                                                    rec_push_dep(fnv1a_hash("__GNUC_MINOR__", 14u), UINT32_MAX);
                                            }
                                        } else {
                                            if (if_fc.mid_glibc_prereq >= 0 && st.macros[if_fc.mid_glibc_prereq].def_epoch <= rec_entry_epoch)
                                                rec_push_dep(sh.defs[st.macros[if_fc.mid_glibc_prereq].def_id].name_hash, st.macros[if_fc.mid_glibc_prereq].def_id);
                                            if (if_fc.mid_glibc != -2) {
                                                if (if_fc.mid_glibc >= 0 && st.macros[if_fc.mid_glibc].def_epoch <= rec_entry_epoch)
                                                    rec_push_dep(sh.defs[st.macros[if_fc.mid_glibc].def_id].name_hash, st.macros[if_fc.mid_glibc].def_id);
                                                else if (if_fc.mid_glibc < 0)
                                                    rec_push_dep(fnv1a_hash("__GLIBC__", 9u), UINT32_MAX);
                                                if (if_fc.mid_glibc_minor >= 0 && st.macros[if_fc.mid_glibc_minor].def_epoch <= rec_entry_epoch)
                                                    rec_push_dep(sh.defs[st.macros[if_fc.mid_glibc_minor].def_id].name_hash, st.macros[if_fc.mid_glibc_minor].def_id);
                                                else if (if_fc.mid_glibc_minor < 0)
                                                    rec_push_dep(fnv1a_hash("__GLIBC_MINOR__", 15u), UINT32_MAX);
                                            }
                                        }
                                    } else if (bi.op == IBC_CALL_KCFG) {
                                        uint64_t h_mod = bc[++q].val;
                                        int32_t m1 = pp_bc_lookup_global(st, sh, vfs.d_data + bi.aux, bi.len, bi.val);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                        int32_t m2 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, h_mod, false);
                                        if (m2 >= 0) { if (st.macros[m2].def_epoch <= rec_entry_epoch) rec_push_dep(h_mod, st.macros[m2].def_id); }
                                        else rec_push_dep(h_mod, UINT32_MAX);
                                        if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
                                    } else if (bi.op == IBC_CALL_PFX_PASTE) {
                                        int32_t m1 = pp_bc_lookup_joined(st, sh, vfs.d_data + bi.aux, bi.len, bi.val, true);
                                        if (m1 >= 0) { if (st.macros[m1].def_epoch <= rec_entry_epoch) rec_push_dep(bi.val, st.macros[m1].def_id); }
                                        else rec_push_dep(bi.val, UINT32_MAX);
                                    } else if (bi.op == IBC_CALL_HAS_PRED) {
                                        rec_push_dep(bi.val, UINT32_MAX);
                                    }
                                }
                            }
                        }
                    } else if (bd._pad[0] != 0) {
                        if (rec_this_if) rec_ok = false;
                        // Clean single-line #if/#elif (no comments, no \\\n): ZERO scr.alloc, ZERO pp_strip_comments_and_splice!
                        bool if_syn_err = false;
                        uint32_t bd_line = (uint32_t)((int32_t)((bd.global_nl - fr.base_nl) + 1u) + fr.line_bias);
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, bd_line,
                                                     vfs.d_data + bd.arg_off, bd.arg_len, scr, p_dc, p_fc, p_fk, &if_syn_err);
                        cond = (ev != 0);
                        if (if_syn_err) {
                            emit_pp_err(fr, bd.global_hash, bd_line,
                                        "invalid token in #if expression: expected expression");
                        } else if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, bd_line,
                                                         vfs.d_data + bd.arg_off, bd.arg_len, scr, iffb, b_idx, ev);
                            }
                        }
                    } else {
                        if (rec_this_if) rec_ok = false;
                        const char* s = vfs.d_data + fr.data_off;
                        uint32_t b_re = bd.global_end - fr.data_off;
                        if (b_re > fr.len) b_re = fr.len;
                        uint32_t dp = (bd.global_hash - fr.data_off) + 1;
                        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
                        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
                        uint32_t rest_e = b_re;
                        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
                        uint32_t rlen = rest_e - dp;
                        uint32_t sm = scr.mark(), cap = 0;
                        char* cl = scr.alloc(rlen + 32, cap);
                        uint32_t cln = 0;
                        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);
                        bool if_syn_err = false;
                        uint32_t bd_line = (uint32_t)((int32_t)((bd.global_nl - fr.base_nl) + 1u) + fr.line_bias);
                        int64_t ev = pp_eval_if_expr(st, sh, vfs, fr.file_id, bd_line, cl, cln, scr, p_dc, p_fc, p_fk, &if_syn_err);
                        cond = (ev != 0);
                        if (if_syn_err) {
                            emit_pp_err(fr, bd.global_hash, bd_line,
                                        "invalid token in #if expression: expected expression");
                        } else if (!is_template_build && iffb.state) {
                            bool already = false;
                            for (uint32_t w = 0; w < 2u; w++) {
                                uint32_t sl = b_idx * 2u + w;
                                if (ld_acquire_u32(iffb.state + sl) == 2u) {
                                    PpIfFbMeta fm = iffb.meta[sl];
                                    if (pp_verify_dep_list_serial(st, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) { already = true; break; }
                                }
                            }
                            if (!already) {
                                pp_eval_and_record_if_fb(st, sh, vfs, fr.file_id, bd_line, cl, cln, scr, iffb, b_idx, ev);
                            }
                        }
                        scr.restore(sm);
                    }
                    if (d_p1_prof && t_if_fb > prev_fk) {
                        uint32_t dfk = (uint32_t)((t_if_fb - prev_fk) >> 10);
                        if (dfk > max_fb_kclk) {
                            max_fb_kclk = dfk;
                            max_fb_off  = bd.arg_off;
                            max_fb_len  = bd.arg_len;
                            max_fb_fid  = (uint32_t)fr.file_id;
                        }
                    }
                }
                if (cond) {
                    // Enter taken branch!
                    uint32_t b_re = bd.global_end - fr.data_off;
                    if (b_re > fr.len) b_re = fr.len;
                    fr.pos = b_re;
                    fr.line = (uint32_t)((int32_t)((bd.end_global_nl - fr.base_nl) + 1u) + fr.line_bias);
                    fr.dir_idx = b_idx + 1;
                    if (if_sp < (int)PP_MAX_IF_DEPTH) if_endif_stk[if_sp++] = end_i;
                    taken = true;
                    break;
                }
                // False -> O(1) jump straight to next #elif / #else / #endif!
                uint32_t next_b = bd.alt_dir_idx;
                if (next_b <= b_idx || next_b >= end_i) break;
                b_idx = next_b;
            }
            if (!taken) {
                if (end_i < fr.dir_end) {
                    // Entire #if..#endif block skipped in O(1)!
                    const VfsDirEntry& ed = d_dirs[end_i];
                    uint32_t er = ed.global_end - fr.data_off;
                    if (er > fr.len) er = fr.len;
                    fr.pos = er;
                    fr.line = (uint32_t)((int32_t)((ed.end_global_nl - fr.base_nl) + 1u) + fr.line_bias);
                    fr.dir_idx = end_i + 1;
                } else {
                    fr.pos = fr.len;
                    fr.dir_idx = fr.dir_end;
                }
            }
            if (d_p1_prof) t_if += clock64() - tif0;
            continue;
        }
    }

    if (rec_fid >= 0 && p1h.state) {
        st_release_u32(p1h.state + rec_fid, 3u);
    }
    if (!is_template_build) {
        emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
    }
    out_nchunks = nchunks;
    if (d_p1_prof) {
        uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
        uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
        if (dt_kclk > old_mx) {
            d_p1_prof[1] = (uint32_t)root_fid;
            d_p1_prof[2] = (uint32_t)(t_gap >> 10);
            d_p1_prof[3] = (uint32_t)(t_def >> 10);
            d_p1_prof[4] = (uint32_t)(t_inc >> 10);
            d_p1_prof[5] = (uint32_t)(t_if >> 10);
            d_p1_prof[6] = n_dirs_vis;
            d_p1_prof[7] = n_gap_bytes;
            d_p1_prof[8] = nchunks;
            d_p1_prof[9] = n_if_dir;
            d_p1_prof[10] = n_if_fb;
            d_p1_prof[11] = (uint32_t)(t_if_fb >> 10);
            d_p1_prof[12] = max_fb_kclk;
            d_p1_prof[13] = max_fb_off;
            d_p1_prof[14] = max_fb_len;
            d_p1_prof[15] = max_fb_fid;
        }
    }
}

__global__ void k_pp_build_template(
    GpuVfs vfs, PpVfsShared sh,
    PpTuState* __restrict__ d_tmpl_state,
    char* __restrict__ d_scr, uint32_t scr_sz,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_s,
    const uint32_t* __restrict__ d_fdir_e,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    const uint32_t* __restrict__ d_predef_ids,
    uint32_t num_predefs,
    PpChunk* __restrict__ d_tmpl_chunks,
    uint32_t max_tmpl_chunks,
    uint32_t* __restrict__ d_tmpl_nchunks,
    uint32_t* __restrict__ d_tmpl_fids)
{
    __shared__ PpIncFrame inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t   if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ int64_t    s_if_vals[16];
    __shared__ PpMacroPushEntry s_push_stk[64];
    PpScratch scr{d_scr, 0, scr_sz};
    uint32_t nc = 0;
    run_pp_skeleton_one(0, -1, true, vfs, sh, d_tmpl_state[0], scr,
                        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_file_pure_guard,
                        d_predef_ids, num_predefs, d_tmpl_chunks, max_tmpl_chunks, nc,
                        inc_stk, if_endif_stk, d_tmpl_fids, false, nullptr, {}, s_if_vals, {}, s_push_stk);
    *d_tmpl_nchunks = nc;
}

// Pass 0.5a: Mark every macro #define'd or #undef'd outside template files into d_mut_bloom!

// Pass 0.5c: Zero-divergence work-stealing evaluator folding template-pure #if/#elif (e.g. IS_ENABLED(CONFIG_*))!
__global__ __launch_bounds__(1, 16) void k_vfs_fold_tmpl_ifs(
    GpuVfs vfs, PpVfsShared sh,
    const PpTuState* __restrict__ d_tmpl_state,
    VfsDirEntry* __restrict__ d_dirs,
    const int32_t* __restrict__ d_owner_fid,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint32_t* __restrict__ d_gbloom,
    const uint32_t* __restrict__ d_mut_bloom,
    const uint32_t* __restrict__ d_if_list,
    uint32_t num_ifs,
    uint32_t* __restrict__ d_next_if,
    char* __restrict__ d_scr_all,
    uint32_t scr_per_worker,
    uint32_t* __restrict__ d_folded_cnt)
{
    uint32_t wid = blockIdx.x;
    PpScratch scr{d_scr_all + (size_t)wid * scr_per_worker, 0, scr_per_worker};
    const PpTuState& ts = d_tmpl_state[0];

    while (true) {
        uint32_t slot = atomicAdd(d_next_if, 1u);
        if (slot >= num_ifs) break;
        uint32_t did = d_if_list[slot];
        VfsDirEntry& d = d_dirs[did];
        int32_t fid = d_owner_fid[did];
        if (fid < 0) continue;

        const VfsFileEntry& f = vfs.d_files[fid];
        const char* s = vfs.d_data + f.data_off;
        uint32_t b_re = d.global_end - f.data_off;
        if (b_re > f.data_len) b_re = f.data_len;
        uint32_t dp = (d.global_hash - f.data_off) + 1;
        while (dp < b_re && (s[dp] == ' ' || s[dp] == '\t')) dp++;
        while (dp < b_re && is_ident_cont_ch((unsigned char)s[dp])) dp++;
        uint32_t rest_e = b_re;
        if (rest_e > dp && s[rest_e - 1] == '\n') rest_e--;
        uint32_t rlen = (rest_e > dp) ? (rest_e - dp) : 0;

        scr.pos = 0;
        uint32_t cap = 0;
        char* cl = scr.alloc(rlen + 32, cap);
        uint32_t cln = 0;
        pp_strip_comments_and_splice(s + dp, rlen, cl, cap, cln);

        bool hit_mut = false;
        int64_t val = pp_eval_if_expr_track_mut(ts, sh, vfs, fid, (d.global_nl - d_fbase_nl[fid]) + 1,
                                                cl, cln, scr, d_gbloom, d_mut_bloom, hit_mut);
        if (!hit_mut) {
            if (d.kind == DIR_IF) d.kind = (val != 0) ? DIR_IF_1 : DIR_IF_0;
            else if (d.kind == DIR_ELIF) d.kind = (val != 0) ? DIR_ELIF_1 : DIR_ELIF_0;
            if (d_folded_cnt) atomicAdd(d_folded_cnt, 1u);
        }
    }
}


// 1 warp (32 lanes) per block: all 32 lanes coalesced-uint4 load/flush SMEM in ~0.001ms; lane 0 runs at 20-cycle SMEM latency!
__global__ __launch_bounds__(32, 2) void k_pp_skeleton(
    GpuVfs vfs, PpVfsShared sh,
    const TuDesc* __restrict__ d_tus,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    PpTuState* __restrict__ d_states,
    char* __restrict__ d_scratch_all,
    uint32_t scratch_per_worker,
    const VfsDirEntry* __restrict__ d_dirs,
    uint32_t total_dirs,
    const uint32_t* __restrict__ d_fdir_start,
    const uint32_t* __restrict__ d_fdir_end,
    const uint32_t* __restrict__ d_fbase_nl,
    const uint8_t* __restrict__ d_file_pure_guard,
    PpChunk* __restrict__ d_chunks,
    uint32_t* __restrict__ d_tu_chunk_counts,
    uint32_t max_chunks_per_tu,
    const int8_t* __restrict__ d_tu_pch_id = nullptr,
    uint32_t* d_p1_prof = nullptr,
    PpP1HdrCache p1h = {},
    uint32_t once_words = 0u,
    PpIfFbCache iffb = {},
    const uint32_t* __restrict__ d_tu_list = nullptr,
    const uint32_t* __restrict__ d_tu_list_cnt = nullptr,
    uint32_t* __restrict__ d_tu_inc_bits = nullptr,
    uint32_t inc_words_per_tu = 0u)
{
    uint32_t eff_tus = d_tu_list_cnt ? *d_tu_list_cnt : num_tus;
    if (eff_tus == 0u) return; // Warp-0 CTA Early-Cull (zero SMEM init when 0 fallback TUs!)

    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ PpMacroPushEntry     s_push_stk[64];
    __shared__ uint32_t             s_tu;

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t idx = s_tu;
        if (idx >= eff_tus) break;
        uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);

        // 100% coalesced 16-byte uint4 load of hash_head + bloom + pragma_once into on-chip SMEM!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
        }
        __syncwarp();

        if (lane == 0) {
            PpTuState lst = g_st;
            if (use_shash) lst.hash_head = s_hash_head;
            lst.bloom = s_bloom;
            if (use_sonce) lst.pragma_once = s_once;
            scr.pos = 0;
            uint32_t nc = 0;
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            run_pp_skeleton_one(tu, d_tus[tu].vfs_file_id, false, vfs, sh, lst, scr,
                                d_dirs, total_dirs, d_fdir_start, d_fdir_end, d_fbase_nl, d_file_pure_guard,
                                nullptr, 0,
                                d_chunks + (size_t)tu * max_chunks_per_tu, max_chunks_per_tu, nc,
                                inc_stk, if_endif_stk, nullptr, skip_tmpl, d_p1_prof, p1h, s_if_vals, iffb, s_push_stk,
                                d_tu_inc_bits, inc_words_per_tu);
            d_tu_chunk_counts[tu]   = nc;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
        }
        __syncwarp();

        // 100% coalesced 16-byte uint4 flush back to global d_states[tu] for Pass 2!
        if (use_shash) {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
        }
        {
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
        }
        if (use_sonce) {
            for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
        }
        __syncwarp();
    }
}

// ============================================================
// Pass 2: Single-Pass Parallel Macro Expansion + SMEM Bloom + uint4 Gather!

} // namespace

namespace pp {

void launch_pp_build_template(GpuVfs vfs, PpVfsShared sh, PpTuState* d_tmpl_state, char* d_scr, uint32_t scr_sz, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, const uint32_t* d_pids, uint32_t num_predefs, PpChunk* d_tmpl_chunks, uint32_t max_tmpl_chunks, uint32_t* d_tmpl_nchunks, uint32_t* d_tmpl_fids) {
    k_pp_build_template<<<1, 1>>>(
        vfs, sh, d_tmpl_state, d_scr, scr_sz, d_dirs, total_dirs,
        d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g, d_pids, num_predefs,
        d_tmpl_chunks, max_tmpl_chunks, d_tmpl_nchunks, d_tmpl_fids);
}

void launch_vfs_fold_tmpl_ifs(uint32_t fw, GpuVfs vfs, PpVfsShared sh, const PpTuState* d_tmpl_state, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fbase_nl, const uint32_t* d_gbloom, const uint32_t* d_mut_bloom, const uint32_t* d_if_list, uint32_t num_ifs, uint32_t* d_next_if, char* d_scr_all, uint32_t scr_per_worker, uint32_t* d_folded_cnt) {
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() { gpu_prefer_max_l1(k_vfs_fold_tmpl_ifs); });
    k_vfs_fold_tmpl_ifs<<<fw, 1>>>(
        vfs, sh, d_tmpl_state, d_dirs, d_owner_fid, d_fbase_nl, d_gbloom, d_mut_bloom,
        d_if_list, num_ifs, d_next_if, d_scr_all, scr_per_worker, d_folded_cnt);
}

void launch_pp_skeleton(uint32_t workers, GpuVfs vfs, PpVfsShared sh, const TuDesc* d_tus, uint32_t num_tus, uint32_t* d_next_tu, PpTuState* d_states, char* d_scratch_all, uint32_t scratch_per_worker, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, PpChunk* d_chunks, uint32_t* d_tu_ccnt, uint32_t max_chunks_per_tu, const int8_t* d_tu_pch_id, uint32_t* d_p1_prof, PpP1HdrCache p1h, uint32_t once_words, PpIfFbCache iffb, const uint32_t* d_tu_list, const uint32_t* d_tu_list_cnt, uint32_t* d_tu_inc_bits, uint32_t inc_words_per_tu) {
    if (workers == 0u) return;
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        cudaFuncSetAttribute(k_pp_skeleton, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    k_pp_skeleton<<<workers, 32>>>(
        vfs, sh, d_tus, num_tus, d_next_tu, d_states, d_scratch_all, scratch_per_worker,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_chunks, d_tu_ccnt, max_chunks_per_tu, d_tu_pch_id, d_p1_prof,
        p1h, once_words, iffb, d_tu_list, d_tu_list_cnt, d_tu_inc_bits, inc_words_per_tu);
}

} // namespace pp
