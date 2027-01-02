#include "frontend/preprocess/pp_stages.hpp"
#include "frontend/preprocess/pp_if_bc.cuh"
#include <mutex>

namespace {

// Vectorized 240 GB/s template/PCH clone into all TUs in wave (1 block per TU, CTA early-cull on d_tu_list_cnt!)
__global__ void k_pp_clone_template(
    const PpTuState* __restrict__ d_tmpl,
    const PpTuState* __restrict__ d_pch_states,
    const int8_t* __restrict__ d_tu_pch_id,
    PpTuState* __restrict__ d_states,
    uint32_t num_tus,
    uint32_t once_words,
    const uint32_t* __restrict__ d_tu_list = nullptr,
    const uint32_t* __restrict__ d_tu_list_cnt = nullptr)
{
    uint32_t total = d_tu_list_cnt ? *d_tu_list_cnt : num_tus;
    if (total == 0u) return;

    for (uint32_t idx = blockIdx.x; idx < total; idx += gridDim.x) {
        uint32_t tu = d_tu_list ? d_tu_list[idx] : idx;
        int8_t pid = d_tu_pch_id ? d_tu_pch_id[tu] : -1;
        const PpTuState& src = (pid >= 0 && d_pch_states) ? d_pch_states[(uint32_t)pid] : d_tmpl[0];
        PpTuState& dst = d_states[tu];

        // Copy hash_head (uint4 vectorized)
        uint32_t h8 = src.hash_cap >> 3;
        const uint4* hs = (const uint4*)src.hash_head;
        uint4*       hd = (uint4*)dst.hash_head;
        for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

        // Copy active PpMacroVer entries (16B each == uint4!, clamped to dst.max_macros)
        uint32_t nm = (src.num_macros < dst.max_macros) ? src.num_macros : dst.max_macros;
        const uint4* ms = (const uint4*)src.macros;
        uint4*       md = (uint4*)dst.macros;
        for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

        // Copy 16KB Bloom filter (uint4 vectorized)
        uint32_t b4 = PP_BLOOM_WORDS >> 2;
        const uint4* bs = (const uint4*)src.bloom;
        uint4*       bd = (uint4*)dst.bloom;
        for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

        // Copy pragma_once bitset
        for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

        if (threadIdx.x == 0) {
            dst.num_macros = nm;
            dst.epoch      = src.epoch;
            dst.err_code   = 0;
        }
    }
}

// Save built PCH PpTuState snapshots into persistent cache (1 block per PCH!)
__global__ void k_pp_save_pch_states(
    const PpTuState* __restrict__ d_src_states,
    PpTuState* __restrict__ d_pch_states,
    uint32_t num_pchs,
    uint32_t once_words)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    const PpTuState& src = d_src_states[k];
    PpTuState& dst = d_pch_states[k];

    uint32_t h8 = src.hash_cap >> 3;
    const uint4* hs = (const uint4*)src.hash_head;
    uint4*       hd = (uint4*)dst.hash_head;
    for (uint32_t i = threadIdx.x; i < h8; i += blockDim.x) hd[i] = hs[i];

    uint32_t nm = (src.num_macros < dst.max_macros) ? src.num_macros : dst.max_macros;
    const uint4* ms = (const uint4*)src.macros;
    uint4*       md = (uint4*)dst.macros;
    for (uint32_t i = threadIdx.x; i < nm; i += blockDim.x) md[i] = ms[i];

    uint32_t b4 = PP_BLOOM_WORDS >> 2;
    const uint4* bs = (const uint4*)src.bloom;
    uint4*       bd = (uint4*)dst.bloom;
    for (uint32_t i = threadIdx.x; i < b4; i += blockDim.x) bd[i] = bs[i];

    for (uint32_t i = threadIdx.x; i < once_words; i += blockDim.x) dst.pragma_once[i] = src.pragma_once[i];

    if (threadIdx.x == 0) {
        dst.num_macros = nm;
        dst.epoch      = src.epoch;
        dst.err_code   = src.err_code;
    }
}

// Zero-recursion fast resolver for common computed `#include MACRO` patterns
// (1) Linux `#include TRACE_INCLUDE(TRACE_INCLUDE_FILE)` (2) `#include SINGLE_OBJ_MACRO` -> `"..."` or `<...>`
// Returns true and sets out_target if resolved soundly, else false (cleanly aborts to k_pp_skeleton).
__device__ __noinline__ bool pp_try_resolve_computed_inc_fast(
    const GpuVfs& vfs, const PpVfsShared& sh, const PpTuState& st,
    int32_t cur_fid, int32_t parent_fid, const VfsDirEntry& dir, uint32_t f_data_off, uint32_t f_len,
    bool is_next, int32_t& out_target)
{
    const char* s = vfs.d_data + f_data_off;
    uint32_t rel_end = dir.global_end - f_data_off;
    if (rel_end > f_len) rel_end = f_len;
    uint32_t dp = (dir.global_hash - f_data_off) + 1u;
    while (dp < rel_end && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    while (dp < rel_end && is_ident_cont_ch((unsigned char)s[dp])) dp++;
    uint32_t pe = rel_end;
    while (pe > dp && (s[pe - 1] == '\n' || s[pe - 1] == '\r' || s[pe - 1] == ' ' || s[pe - 1] == '\t')) pe--;
    while (dp < pe && (s[dp] == ' ' || s[dp] == '\t')) dp++;
    if (dp >= pe) return false;
    // Reject comments or line splices conservatively
    for (uint32_t q = dp; q < pe; q++) if (s[q] == '/' || s[q] == '\\') return false;
    uint32_t elen = pe - dp;
    const char* expr = s + dp;

    // Pattern 1: Linux `TRACE_INCLUDE(TRACE_INCLUDE_FILE)`
    if (elen == 33u && dev_streq_cstr(expr, 33u, "TRACE_INCLUDE(TRACE_INCLUDE_FILE)")) {
        int32_t m_ti = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE", 13u, fnv1a_hash("TRACE_INCLUDE", 13u));
        int32_t m_ti2 = pp_bc_lookup_global(st, sh, "__TRACE_INCLUDE", 15u, fnv1a_hash("__TRACE_INCLUDE", 15u));
        int32_t m_tif = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_FILE", 18u, fnv1a_hash("TRACE_INCLUDE_FILE", 18u));
        if (m_ti < 0 || m_ti2 < 0 || m_tif < 0) return false;
        const VfsMacroDef& d_ti = sh.defs[st.macros[m_ti].def_id];
        const VfsMacroDef& d_ti2 = sh.defs[st.macros[m_ti2].def_id];
        if (d_ti.num_params != 1 || d_ti2.num_params != 1) return false;
        const char* b_ti = sh.text + d_ti.body_off;
        uint32_t bl_ti = d_ti.body_len;
        while (bl_ti > 0 && is_space_ch((unsigned char)*b_ti)) { b_ti++; bl_ti--; }
        while (bl_ti > 0 && is_space_ch((unsigned char)b_ti[bl_ti - 1])) bl_ti--;
        if (bl_ti != 23u || !dev_streq_cstr(b_ti, 23u, "__TRACE_INCLUDE(system)")) return false;

        // Resolve TRACE_INCLUDE_FILE (follow up to 3 single-ident aliases, e.g. TRACE_INCLUDE_FILE -> TRACE_SYSTEM -> sched)
        int32_t cur_m = m_tif;
        const char* sys_s = nullptr;
        uint32_t sys_l = 0u;
        for (int hop = 0; hop < 4; hop++) {
            const VfsMacroDef& dm = sh.defs[st.macros[cur_m].def_id];
            if (dm.num_params >= 0) return false;
            const char* b = sh.text + dm.body_off;
            uint32_t bl = dm.body_len;
            while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
            while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
            if (bl == 0) return false;
            if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                if (nm >= 0 && nm != cur_m && sh.defs[st.macros[nm].def_id].num_params < 0) { cur_m = nm; continue; }
            }
            // Verify simple path/ident token (no nested macros)
            for (uint32_t q = 0; q < bl; q++) {
                unsigned char ch = (unsigned char)b[q];
                if (!is_ident_cont_ch(ch) && ch != '/' && ch != '-' && ch != '.') return false;
            }
            sys_s = b; sys_l = bl;
            break;
        }
        if (!sys_s || sys_l == 0 || sys_l > 128u) return false;

        const char* b2 = sh.text + d_ti2.body_off;
        uint32_t bl2 = d_ti2.body_len;
        while (bl2 > 0 && is_space_ch((unsigned char)*b2)) { b2++; bl2--; }
        while (bl2 > 0 && is_space_ch((unsigned char)b2[bl2 - 1])) bl2--;

        char path[256];
        uint32_t plen = 0u;
        bool quoted = false;
        if (bl2 == 23u && dev_streq_cstr(b2, 23u, "<trace/events/system.h>")) {
            const char* pfx = "trace/events/";
            for (uint32_t q = 0; q < 13u; q++) path[plen++] = pfx[q];
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = false;
        } else if (bl2 == 40u && dev_streq_cstr(b2, 40u, "__stringify(TRACE_INCLUDE_PATH/system.h)")) {
            int32_t m_tip = pp_bc_lookup_global(st, sh, "TRACE_INCLUDE_PATH", 18u, fnv1a_hash("TRACE_INCLUDE_PATH", 18u));
            if (m_tip < 0) return false;
            const VfsMacroDef& d_tip = sh.defs[st.macros[m_tip].def_id];
            if (d_tip.num_params >= 0) return false;
            const char* ps = sh.text + d_tip.body_off;
            uint32_t pl = d_tip.body_len;
            while (pl > 0 && is_space_ch((unsigned char)*ps)) { ps++; pl--; }
            while (pl > 0 && is_space_ch((unsigned char)ps[pl - 1])) pl--;
            if (pl == 0 || pl + sys_l + 6u >= 256u) return false;
            for (uint32_t q = 0; q < pl; ) {
                unsigned char ch = (unsigned char)ps[q];
                if (is_ident_start_ch(ch)) {
                    uint32_t j = q + 1;
                    while (j < pl && is_ident_cont_ch((unsigned char)ps[j])) j++;
                    if (pp_bc_lookup_global(st, sh, ps + q, j - q, fnv1a_hash(ps + q, j - q)) >= 0) return false;
                    q = j;
                } else if (ch == '/' || ch == '.' || ch == '-' || is_digit_ch(ch)) {
                    q++;
                } else {
                    return false;
                }
            }
            for (uint32_t q = 0; q < pl; q++) path[plen++] = ps[q];
            path[plen++] = '/';
            for (uint32_t q = 0; q < sys_l; q++) path[plen++] = sys_s[q];
            path[plen++] = '.'; path[plen++] = 'h';
            quoted = true;
        } else {
            return false;
        }
        out_target = vfs_resolve_include(vfs, cur_fid, path, plen, quoted, is_next);
        if (out_target < 0 && quoted && !is_next && parent_fid >= 0) {
            out_target = vfs_resolve_include(vfs, parent_fid, path, plen, true, false);
        }
        return true;
    }

    // Pattern 2: Single identifier object-like macro expanding to `"..."` or `<...>`
    if (is_ident_start_ch((unsigned char)expr[0])) {
        uint32_t q = 1;
        while (q < elen && is_ident_cont_ch((unsigned char)expr[q])) q++;
        if (q == elen) {
            int32_t mid = pp_bc_lookup_global(st, sh, expr, elen, fnv1a_hash(expr, elen));
            for (int hop = 0; hop < 4 && mid >= 0; hop++) {
                const VfsMacroDef& dm = sh.defs[st.macros[mid].def_id];
                if (dm.num_params >= 0) return false;
                const char* b = sh.text + dm.body_off;
                uint32_t bl = dm.body_len;
                while (bl > 0 && is_space_ch((unsigned char)*b)) { b++; bl--; }
                while (bl > 0 && is_space_ch((unsigned char)b[bl - 1])) bl--;
                if (bl >= 3u && ((b[0] == '"' && b[bl - 1] == '"') || (b[0] == '<' && b[bl - 1] == '>'))) {
                    bool quoted = (b[0] == '"');
                    out_target = vfs_resolve_include(vfs, cur_fid, b + 1, bl - 2u, quoted, is_next);
                    if (out_target < 0 && quoted && !is_next && parent_fid >= 0) {
                        out_target = vfs_resolve_include(vfs, parent_fid, b + 1, bl - 2u, true, false);
                    }
                    return true;
                }
                if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                    int32_t nm = pp_bc_lookup_global(st, sh, b, bl, fnv1a_hash(b, bl));
                    if (nm >= 0 && nm != mid) { mid = nm; continue; }
                }
                break;
            }
        }
    }
    return false;
}

// Outlined cold helper for unbalanced-paren continuation scan (keeps k_pp_skeleton_fast hot loop tiny!)
__device__ __noinline__ int pp_scan_paren_bal(const char* s, uint32_t len, int bal, uint32_t& out_close_pos) {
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
}

// 32-lane warp-parallel dep verification for cached p1hdr headers!
__device__ __forceinline__ bool pp_verify_deps_warp(
    uint32_t lane, const PpTuState& st, const PpVfsShared& sh,
    const HdrCacheDep* deps, uint32_t d0, uint32_t dc)
{
    bool ok = true;
    uint32_t hmask = st.hash_cap - 1u;
    for (uint32_t k = lane; k < dc; k += 32u) {
        if (!ok) continue;
        HdrCacheDep dep = deps[d0 + k];
        if (dep.def_id == UINT32_MAX) {
            if (bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) {
                uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
                uint16_t tag = (uint16_t)(dep.hash >> 32);
                while (cur != PP_HASH_EMPTY) {
                    uint4 raw = *(const uint4*)(st.macros + cur);
                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && sh.defs[raw.x].name_hash == dep.hash) {
                        ok = false; break;
                    }
                    cur = (uint16_t)(raw.w & 0xFFFFu);
                }
            }
        } else {
            if (!bloom_test(st.bloom, PP_BLOOM_MASK, dep.hash)) { ok = false; continue; }
            uint16_t cur = st.hash_head[(uint32_t)(dep.hash & hmask)];
            uint16_t tag = (uint16_t)(dep.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(st.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dep.def_id) {
                    found = true; break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) ok = false;
        }
    }
    return __all_sync(0xFFFFFFFFu, ok);
}

// Outlined cold Pass 1 recording helpers (keeps k_pp_skeleton_fast main directive loop <40KB for 32KB L0 I-cache!)
__device__ __forceinline__ void pp_rec_push_dep_h(
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, uint64_t dh, uint32_t ddid)
{
    if (!rec_ok) return;
    for (uint32_t k = 0; k < rec_ndeps; k++) {
        if (rec_deps[k].hash == dh) { if (rec_deps[k].def_id != ddid) rec_ok = false; return; }
    }
    if (rec_ndeps < max_deps) rec_deps[rec_ndeps++] = {dh, ddid, 0u};
    else rec_ok = false;
}

__device__ __forceinline__ bool pp_rec_acts_had_undef(const PpP1Act* acts, uint32_t nacts, uint64_t h) {
    for (uint32_t k = 0; k < nacts; k++) {
        if ((acts[k].w2 >> 28) == P1ACT_UNDEF && acts[k].w0 == h) return true;
    }
    return false;
}

__device__ __forceinline__ bool pp_was_undefd_in_range(
    const PpTuState& lst, const PpVfsShared& sh,
    uint64_t h, uint32_t lo_epoch, uint32_t hi_epoch)
{
    if (!bloom_test(lst.bloom, PP_BLOOM_MASK, h)) return false;
    uint16_t cur = lst.hash_head[(uint32_t)(h & (lst.hash_cap - 1u))];
    uint16_t tag = (uint16_t)(h >> 32);
    while (cur != PP_HASH_EMPTY) {
        uint4 raw = *(const uint4*)(lst.macros + cur);
        if ((uint16_t)(raw.w >> 16) == tag &&
            raw.z > lo_epoch && raw.z <= hi_epoch && raw.z != UINT32_MAX) {
            if (sh.defs[raw.x].name_hash == h) return true;
        }
        cur = (uint16_t)(raw.w & 0xFFFFu);
    }
    return false;
}

__device__ __noinline__ void pp_rec_if_bc_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const char* vfs_data,
    const PpIfFastCache& if_fc, uint32_t bc_off, uint32_t rec_entry_epoch,
    bool rec_had_undef, const PpP1Act* rec_acts, uint32_t rec_nacts,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok)
{
    auto push_undef_dep = [&](uint64_t dh) {
        if (!pp_was_undefd_in_range(lst, sh, dh, rec_entry_epoch, lst.epoch) &&
            (!rec_had_undef || !pp_rec_acts_had_undef(rec_acts, rec_nacts, dh))) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dh, UINT32_MAX);
        }
    };
    const IfBcInst* bc = sh.if_bc + bc_off;
    for (uint32_t q = 0; rec_ok; q++) {
        IfBcInst bi = bc[q];
        if (bi.op == IBC_END) break;
        if (bi.op == IBC_PUSH_DEFINED || bi.op == IBC_PUSH_IDENT || bi.op == IBC_CALL_UNDEF_CHK) {
            int32_t mid = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (mid >= 0) {
                const VfsMacroDef& dm = sh.defs[lst.macros[mid].def_id];
                if (bi.op == IBC_PUSH_IDENT && dm.num_params < 0 && !(dm.flags & VMD_SIMPLE_INT)) {
                    if (dm.extra_flags & VMDX_SINGLE_IDENT) {
                        if (lst.macros[mid].def_epoch <= rec_entry_epoch)
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
                        int32_t cmid = mid;
                        const VfsMacroDef* pm = &dm;
                        for (int hop = 0; hop < 2 && rec_ok && pm && pm->num_params < 0 && (pm->extra_flags & VMDX_SINGLE_IDENT); hop++) {
                            const char* ab = sh.text + pm->body_off;
                            uint32_t al = pm->body_len;
                            while (al > 0 && is_space_ch((unsigned char)*ab)) { ab++; al--; }
                            while (al > 0 && is_space_ch((unsigned char)ab[al - 1])) al--;
                            if (al == 0 || !is_ident_start_ch((unsigned char)ab[0])) { rec_ok = false; break; }
                            uint32_t k = 1u;
                            while (k < al && is_ident_cont_ch((unsigned char)ab[k])) k++;
                            if (k != al) { rec_ok = false; break; }
                            uint64_t ah = fnv1a_hash(ab, al);
                            int32_t nmid = pp_bc_lookup_global(lst, sh, ab, al, ah);
                            if (nmid < 0) { push_undef_dep(ah); pm = nullptr; break; }
                            if (lst.macros[nmid].def_epoch <= rec_entry_epoch)
                                pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, ah, lst.macros[nmid].def_id);
                            if (nmid == cmid) break;
                            cmid = nmid;
                            pm = &sh.defs[lst.macros[cmid].def_id];
                        }
                        if (pm && pm->num_params < 0 && !(pm->flags & VMD_SIMPLE_INT)) rec_ok = false;
                    } else {
                        rec_ok = false;
                    }
                } else if (bi.op == IBC_CALL_UNDEF_CHK && (dm.flags & VMD_CALL_WRAPPER) && !(dm.flags & VMD_FUNC_CONST)) {
                    if (lst.macros[mid].def_epoch <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
                    const VfsMacroDef* pm = &dm;
                    for (int hop = 0; hop < 2 && rec_ok && pm && (pm->flags & VMD_CALL_WRAPPER) && !(pm->flags & VMD_FUNC_CONST); hop++) {
                        const char* cn = sh.text + pm->body_off + pm->paste_sfx_off;
                        uint32_t cl = pm->paste_sfx_len;
                        uint64_t ch = fnv1a_hash(cn, cl);
                        int32_t cmid = pp_bc_lookup_global(lst, sh, cn, cl, ch);
                        if (cmid < 0) { rec_ok = false; pm = nullptr; break; }
                        if (lst.macros[cmid].def_epoch <= rec_entry_epoch)
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, ch, lst.macros[cmid].def_id);
                        pm = &sh.defs[lst.macros[cmid].def_id];
                    }
                    if (!pm || !(pm->flags & VMD_FUNC_CONST) || !(pm->extra_flags & VMDX_FUNC_CONST_INT)) rec_ok = false;
                } else if (lst.macros[mid].def_epoch <= rec_entry_epoch) {
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[mid].def_id);
                }
            } else push_undef_dep(bi.val);
        } else if (bi.op == IBC_CALL_GNUC_PRQ) {
            if (bi.flags == 0u) {
                if (if_fc.mid_gnuc_prereq >= 0 && lst.macros[if_fc.mid_gnuc_prereq].def_epoch <= rec_entry_epoch)
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc_prereq].def_id].name_hash, lst.macros[if_fc.mid_gnuc_prereq].def_id);
                if (if_fc.mid_gnuc != -2) {
                    if (if_fc.mid_gnuc >= 0 && lst.macros[if_fc.mid_gnuc].def_epoch <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc].def_id].name_hash, lst.macros[if_fc.mid_gnuc].def_id);
                    else if (if_fc.mid_gnuc < 0)
                        push_undef_dep(fnv1a_hash("__GNUC__", 8u));
                    if (if_fc.mid_gnuc_minor >= 0 && lst.macros[if_fc.mid_gnuc_minor].def_epoch <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_gnuc_minor].def_id].name_hash, lst.macros[if_fc.mid_gnuc_minor].def_id);
                    else if (if_fc.mid_gnuc_minor < 0)
                        push_undef_dep(fnv1a_hash("__GNUC_MINOR__", 14u));
                }
            } else {
                if (if_fc.mid_glibc_prereq >= 0 && lst.macros[if_fc.mid_glibc_prereq].def_epoch <= rec_entry_epoch)
                    pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_glibc_prereq].def_id].name_hash, lst.macros[if_fc.mid_glibc_prereq].def_id);
                if (if_fc.mid_glibc != -2) {
                    if (if_fc.mid_glibc >= 0 && lst.macros[if_fc.mid_glibc].def_epoch <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_glibc].def_id].name_hash, lst.macros[if_fc.mid_glibc].def_id);
                    else if (if_fc.mid_glibc < 0)
                        push_undef_dep(fnv1a_hash("__GLIBC__", 9u));
                    if (if_fc.mid_glibc_minor >= 0 && lst.macros[if_fc.mid_glibc_minor].def_epoch <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, sh.defs[lst.macros[if_fc.mid_glibc_minor].def_id].name_hash, lst.macros[if_fc.mid_glibc_minor].def_id);
                    else if (if_fc.mid_glibc_minor < 0)
                        push_undef_dep(fnv1a_hash("__GLIBC_MINOR__", 15u));
                }
            }
        } else if (bi.op == IBC_CALL_KCFG) {
            uint64_t h_mod = bc[++q].val;
            int32_t m1 = pp_bc_lookup_global(lst, sh, vfs_data + bi.aux, bi.len, bi.val);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else push_undef_dep(bi.val);
            int32_t m2 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, h_mod, false);
            if (m2 >= 0) { if (lst.macros[m2].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, h_mod, lst.macros[m2].def_id); }
            else push_undef_dep(h_mod);
            if (bi.flags == IFK_IS_REACHABLE) rec_ok = false;
        } else if (bi.op == IBC_CALL_PFX_PASTE) {
            int32_t m1 = pp_bc_lookup_joined(lst, sh, vfs_data + bi.aux, bi.len, bi.val, true);
            if (m1 >= 0) { if (lst.macros[m1].def_epoch <= rec_entry_epoch) pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, bi.val, lst.macros[m1].def_id); }
            else push_undef_dep(bi.val);
        } else if (bi.op == IBC_CALL_HAS_PRED) {
            push_undef_dep(bi.val);
        }
    }
}

__device__ __noinline__ bool pp_check_if_fb_cache_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpIfFbCache& iffb, uint32_t b_idx,
    bool rec_this_if, bool rec_child_inc, bool rec_had_undef, uint32_t rec_entry_epoch,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps, bool& rec_ok, bool& out_cond)
{
    if (!iffb.state) return false;
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t w = 0; w < 2u; w++) {
        uint32_t sl = b_idx * 2u + w;
        if (ld_acquire_u32(iffb.state + sl) != 2u) continue;
        PpIfFbMeta fm = iffb.meta[sl];
        if (pp_verify_dep_list_serial(lst, sh, iffb.deps, fm.dep_off, fm.dep_cnt)) {
            out_cond = (fm.res_bool != 0);
            if (rec_this_if) {
                if (rec_child_inc || rec_had_undef) rec_ok = false;
                else {
                    for (uint32_t dk_i = 0; dk_i < fm.dep_cnt && rec_ok; dk_i++) {
                        HdrCacheDep dp = iffb.deps[fm.dep_off + dk_i];
                        if (dp.def_id == UINT32_MAX) {
                            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, UINT32_MAX);
                        } else {
                            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
                            uint16_t tag = (uint16_t)(dp.hash >> 32);
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(lst.macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                                    if (raw.y <= rec_entry_epoch)
                                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                                    break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                }
            }
            return true;
        }
    }
    return false;
}

__device__ __noinline__ bool pp_rec_child_p1_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpP1HdrCache& p1h,
    uint32_t target_slot, uint64_t guard_hash, uint32_t rec_entry_epoch,
    bool rec_had_undef, const PpP1Act* rec_acts, uint32_t rec_nacts,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps,
    bool& rec_ok, bool& rec_had_undef_out)
{
    PpP1HdrMeta tm = p1h.meta[target_slot];
    uint32_t tdc = tm.dep_cnt & 0x7FFFFFFFu;
    if (!pp_verify_dep_list_serial(lst, sh, p1h.deps, tm.dep_off, tdc)) return false;
    if (tm.dep_cnt & 0x80000000u) { rec_had_undef_out = true; }
    auto push_undef_dep = [&](uint64_t dh) {
        if (!pp_was_undefd_in_range(lst, sh, dh, rec_entry_epoch, lst.epoch) &&
            (!rec_had_undef || !pp_rec_acts_had_undef(rec_acts, rec_nacts, dh))) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dh, UINT32_MAX);
        }
    };
    push_undef_dep(guard_hash);
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t dk_i = 0; dk_i < tdc && rec_ok; dk_i++) {
        HdrCacheDep dp = p1h.deps[tm.dep_off + dk_i];
        if (dp.def_id == UINT32_MAX) {
            push_undef_dep(dp.hash);
        } else {
            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
            uint16_t tag = (uint16_t)(dp.hash >> 32);
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(lst.macros + cur);
                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id) {
                    if (raw.y <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
        }
    }
    return true;
}

__device__ __noinline__ bool pp_merge_finished_child_p1_deps_ni(
    const PpTuState& lst, const PpVfsShared& sh, const PpP1HdrCache& p1h,
    uint32_t target_slot, uint64_t guard_hash, uint32_t rec_entry_epoch, uint32_t child_entry_epoch,
    bool rec_had_undef, const PpP1Act* rec_acts, uint32_t rec_nacts,
    HdrCacheDep* rec_deps, uint32_t& rec_ndeps, uint32_t max_deps,
    bool& rec_ok, bool& rec_had_undef_out)
{
    PpP1HdrMeta tm = p1h.meta[target_slot];
    uint32_t tdc = tm.dep_cnt & 0x7FFFFFFFu;
    if (tm.dep_cnt & 0x80000000u) { rec_had_undef_out = true; }
    auto push_undef_dep = [&](uint64_t dh) {
        if (!pp_was_undefd_in_range(lst, sh, dh, rec_entry_epoch, child_entry_epoch) &&
            (!rec_had_undef || !pp_rec_acts_had_undef(rec_acts, rec_nacts, dh))) {
            pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dh, UINT32_MAX);
        }
    };
    push_undef_dep(guard_hash);
    uint32_t hmask = lst.hash_cap - 1u;
    for (uint32_t dk_i = 0; dk_i < tdc && rec_ok; dk_i++) {
        HdrCacheDep dp = p1h.deps[tm.dep_off + dk_i];
        if (dp.def_id == UINT32_MAX) {
            push_undef_dep(dp.hash);
        } else {
            uint16_t cur = lst.hash_head[(uint32_t)(dp.hash & hmask)];
            uint16_t tag = (uint16_t)(dp.hash >> 32);
            bool found = false;
            while (cur != PP_HASH_EMPTY) {
                uint4 raw = *(const uint4*)(lst.macros + cur);
                if ((uint16_t)(raw.w >> 16) == tag && raw.x == dp.def_id && raw.y <= child_entry_epoch) {
                    found = true;
                    if (raw.y <= rec_entry_epoch)
                        pp_rec_push_dep_h(rec_deps, rec_ndeps, max_deps, rec_ok, dp.hash, dp.def_id);
                    break;
                }
                cur = (uint16_t)(raw.w & 0xFFFFu);
            }
            if (!found) { rec_ok = false; return false; }
        }
    }
    return rec_ok;
}

__device__ __noinline__ void pp_commit_p1hdr_ni(
    PpP1HdrCache p1h, uint32_t rec_slot, const PpP1Act* rec_acts, uint32_t rec_nacts,
    const HdrCacheDep* rec_deps, uint32_t rec_ndeps, bool rec_had_undef)
{
    uint32_t aoff = (rec_nacts > 0) ? atomicAdd(p1h.bumps + 0, rec_nacts) : 0u;
    uint32_t doff = (rec_ndeps > 0) ? atomicAdd(p1h.bumps + 1, rec_ndeps) : 0u;
    if (aoff + rec_nacts <= p1h.acts_cap && doff + rec_ndeps <= p1h.deps_cap) {
        for (uint32_t k = 0; k < rec_nacts; k++) p1h.acts[aoff + k] = rec_acts[k];
        for (uint32_t k = 0; k < rec_ndeps; k++) p1h.deps[doff + k] = rec_deps[k];
        p1h.meta[rec_slot] = {aoff, rec_nacts, doff, rec_ndeps | (rec_had_undef ? 0x80000000u : 0u)};
        __threadfence();
        st_release_u32(p1h.state + rec_slot, 2u);
        if (p1h.bumps) atomicAdd(p1h.bumps + 3, 1u);
    } else {
        st_release_u32(p1h.state + rec_slot, 3u);
    }
}

// ============================================================
// ULTRA-LEAN Pass 1 Fast Kernel (~30KB SASS vs 608KB! ZERO macro-expander bloat!
// 32-lane Warp-Parallel p1hdr DEF+CHUNK Batch Replay + Dep-Verified IfFbCache!)
// Any TU hitting computed #include MACRO or uncached #if fallback cleanly aborts to k_pp_skeleton!
// ============================================================
__global__ __launch_bounds__(32, 2) void k_pp_skeleton_fast(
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
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t* d_p1_prof,
    PpP1HdrCache p1h,
    PpIfFbCache iffb,
    uint32_t once_words,
    uint32_t* __restrict__ d_fb_tus,
    uint32_t* __restrict__ d_num_fb,
    uint32_t* __restrict__ d_fb_diag = nullptr,
    uint32_t* __restrict__ d_tu_inc_bits = nullptr,
    uint32_t inc_words_per_tu = 0u)
{
    __shared__ alignas(16) uint16_t s_hash_head[8192];
    __shared__ alignas(16) uint32_t s_bloom[PP_BLOOM_WORDS];
    __shared__ uint32_t             s_once[256];
    __shared__ int64_t              s_if_vals[16];
    __shared__ PpIncFrame           inc_stk[PP_MAX_INC_DEPTH];
    __shared__ uint32_t             if_endif_stk[PP_MAX_IF_DEPTH];
    __shared__ uint32_t             s_tu;
    __shared__ uint32_t             s_ctrl[8]; // [0]=inc_sp, [1]=nchunks, [2]=epoch, [3]=num_macros, [4]=err_code, [5]=abort_fb, [6]=pending_push_fid, [7]=warp_dep_ok

    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    PpScratch scr{d_scratch_all + (size_t)wid * scratch_per_worker, 0, scratch_per_worker};

    while (true) {
        if (lane == 0) s_tu = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t tu = s_tu;
        if (tu >= num_tus) break;

        PpTuState g_st = d_states[tu];
        bool use_shash = (g_st.hash_cap <= 8192u && (g_st.hash_cap & 7u) == 0u);
        bool use_sonce = (once_words > 0u && once_words <= 256u);
        if (!use_shash) {
            if (lane == 0) d_fb_tus[atomicAdd(d_num_fb, 1u)] = tu;
            __syncwarp();
            continue;
        }

        // 100% coalesced uint4 SMEM load
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)g_st.hash_head;
            uint4*       dst_h = (uint4*)s_hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)g_st.bloom;
            uint4*       dst_b = (uint4*)s_bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) s_once[i] = g_st.pragma_once[i];
            }
        }
        __syncwarp();

        PpTuState lst = g_st;
        lst.hash_head = s_hash_head;
        lst.bloom     = s_bloom;
        if (use_sonce) lst.pragma_once = s_once;
        PpChunk* my_chunks = d_chunks + (size_t)tu * max_chunks_per_tu;
        int32_t  root_fid  = d_tus[tu].vfs_file_id;
        uint32_t chunk_lim = (max_chunks_per_tu > 0) ? (max_chunks_per_tu - 1u) : 0u;
        uint32_t hmask     = lst.hash_cap - 1u;

        // Per-TU scalar state (lane 0 owns during scalar mode; synced across warp via s_ctrl)
        uint64_t t_tu0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
        uint64_t t_gap = 0, t_def = 0, t_inc = 0, t_if = 0;
        uint32_t n_dirs_vis = 0, n_inc_vis = 0, n_gap_bytes = 0, n_if_dir = 0;
        int      inc_sp = 0, if_sp = 0;
        uint32_t nchunks = 0, total_includes = 0;
        PpIfFastCache if_fc;
        if_fc.init();

        int      cont_pbal   = 0;
        int32_t  cont_fid    = -1;
        uint32_t cont_leader = UINT32_MAX;
        uint32_t cont_bytes  = 0;

        static constexpr int      P1_MAX_REC_DEPTH    = 6;
        static constexpr uint32_t P1_MAX_REC_ACTS_0   = 4096u;
        static constexpr uint32_t P1_MAX_REC_ACTS_SUB = 1024u;
        static constexpr uint32_t P1_MAX_REC_DEPS     = 384u;
        struct P1RecFrame {
            int32_t      fid;
            uint32_t     slot; // 2-way p1hdr slot = fid * 2u + way
            int32_t      cur_chunk_fid;
            int          sp;
            int          pause_sp;
            int          entry_if_sp;
            uint32_t     entry_epoch;
            uint32_t     smark;
            PpP1Act*     acts;
            HdrCacheDep* deps;
            uint32_t     max_acts;
            uint32_t     nacts;
            uint32_t     ndeps;
            bool         ok;
            bool         child_inc;
            bool         had_undef;
            bool         retry_child;
            int32_t      pend_child_fid;
            uint32_t     pend_child_epoch;
            uint64_t     pend_child_guard_hash;
        };
        P1RecFrame rec_stk[P1_MAX_REC_DEPTH] = {};
        int rec_top = -1;

        auto rec_is_active_here = [&]() -> bool {
            if (rec_top < 0 || !rec_stk[rec_top].ok) return false;
            P1RecFrame& rf = rec_stk[rec_top];
            int cur_slot = inc_sp - 1;
            if (cur_slot < rf.sp || cur_slot >= rf.pause_sp) return false;
            rf.pause_sp = 255;
            return true;
        };
        auto rec_push_act = [&](uint64_t w0, uint32_t w1, uint32_t w2) {
            if (rec_top < 0 || !rec_stk[rec_top].ok) return;
            P1RecFrame& rf = rec_stk[rec_top];
            if (rf.nacts < rf.max_acts) rf.acts[rf.nacts++] = {w0, w1, w2};
            else rf.ok = false;
        };
        auto rec_ensure_chunk_fid = [&](int32_t cfid) {
            if (rec_top < 0 || !rec_stk[rec_top].ok) return;
            P1RecFrame& rf = rec_stk[rec_top];
            if (rf.cur_chunk_fid != cfid) {
                rec_push_act((uint64_t)(uint32_t)cfid, 0u, ((uint32_t)P1ACT_SET_FID << 28));
                rf.cur_chunk_fid = cfid;
            }
        };
        auto rec_push_dep = [&](uint64_t dh, uint32_t ddid) {
            if (rec_top < 0 || !rec_stk[rec_top].ok) return;
            P1RecFrame& rf = rec_stk[rec_top];
            for (uint32_t k = 0; k < rf.ndeps; k++) {
                if (rf.deps[k].hash == dh) { if (rf.deps[k].def_id != ddid) rf.ok = false; return; }
            }
            if (rf.ndeps < P1_MAX_REC_DEPS) rf.deps[rf.ndeps++] = {dh, ddid, 0u};
            else rf.ok = false;
        };
        auto rec_release_all = [&](uint32_t st_val) {
            while (rec_top >= 0) {
                if (p1h.state) st_release_u32(p1h.state + rec_stk[rec_top].slot, st_val);
                scr.restore(rec_stk[rec_top].smark);
                rec_top--;
            }
        };
        auto emit_chunk = [&](int32_t fid, uint32_t global_off, uint32_t len, uint32_t lstart, uint32_t cflags, uint32_t cache_did = UINT32_MAX) {
            if (!(cflags & (CHK_TU_END | CHK_TMPL_BLOB)) && len == 0) return;
            uint32_t limit = (cflags & CHK_TU_END) ? max_chunks_per_tu : chunk_lim;
            if (nchunks < limit) {
                PpChunk& c = my_chunks[nchunks++];
                c.tu_id = tu; c.file_id = fid; c.src_off = global_off; c.src_len = len;
                c.line_start = lstart; c.epoch = lst.epoch; c.flags = cflags; c.dir_id = cache_did;
            }
        };
        auto emit_gap_with_cont = [&](const PpIncFrame& fr, uint32_t rel_s, uint32_t rel_e, uint32_t line_s, uint8_t gflags, uint32_t cur_did, bool before_cond_dir) {
            if (rel_e <= rel_s || (gflags & GAP_WS_ONLY)) return;
            const char* fdata = vfs.d_data + fr.data_off;
            if (cont_pbal > 0 && fr.file_id == cont_fid && cont_leader < nchunks) {
                if (rec_is_active_here()) rec_stk[rec_top].ok = false;
                uint32_t close_rel = UINT32_MAX;
                int nbal = pp_scan_paren_bal(fdata + rel_s, rel_e - rel_s, cont_pbal, close_rel);
                if (close_rel != UINT32_MAX && cont_bytes + close_rel <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, close_rel, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                    for (uint32_t p = rel_s; p < rel_s + close_rel; p++) if (fdata[p] == '\n') line_s++;
                    rel_s += close_rel;
                    cur_did = UINT32_MAX; gflags = before_cond_dir ? GAP_UNBAL_OPEN_PAREN : 0;
                    if (rel_s >= rel_e) return;
                } else if (close_rel == UINT32_MAX && cont_bytes + (rel_e - rel_s) <= 49152u) {
                    emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, CHK_CONT_PREV, UINT32_MAX);
                    my_chunks[cont_leader].epoch = lst.epoch;
                    cont_pbal = nbal;
                    cont_bytes += (rel_e - rel_s);
                    return;
                } else {
                    cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0;
                }
            }
            uint32_t prev_nc = nchunks;
            {
                uint32_t cflags = (gflags & GAP_RAW_COPY_SAFE) ? CHK_RAW_COPY_SAFE : CHK_NORMAL;
                if (fr.file_id >= 0 && fr.vfile_id < 0 && !(cflags & CHK_RAW_COPY_SAFE)) cflags |= CHK_CACHEABLE;
                emit_chunk(fr.file_id, fr.data_off + rel_s, rel_e - rel_s, line_s, cflags, cur_did);
            }
            if (before_cond_dir && cont_pbal == 0 && nchunks > prev_nc && ((gflags & GAP_UNBAL_OPEN_PAREN) != 0)) {
                if (rec_is_active_here()) rec_stk[rec_top].ok = false;
                PpChunk& lc = my_chunks[nchunks - 1];
                if (lc.src_len > 0 && lc.src_len <= 49152u && !(lc.flags & (CHK_TMPL_BLOB | CHK_TU_END))) {
                    int b = (int)(gflags >> 4);
                    if (b == 0 || b >= 15) {
                        uint32_t dummy_close = UINT32_MAX;
                        b = pp_scan_paren_bal(vfs.d_data + lc.src_off, lc.src_len, 0, dummy_close);
                        if (dummy_close != UINT32_MAX) {
                            uint32_t pos = dummy_close; b = 0;
                            while (pos < lc.src_len) {
                                uint32_t sub_c = UINT32_MAX;
                                b = pp_scan_paren_bal(vfs.d_data + lc.src_off + pos, lc.src_len - pos, 0, sub_c);
                                if (sub_c == UINT32_MAX) break;
                                pos += sub_c; b = 0;
                            }
                        }
                    }
                    if (b > 0) {
                        lc.flags  = (lc.flags & ~(CHK_RAW_COPY_SAFE | CHK_CACHEABLE)) | CHK_HAS_CONT;
                        lc.dir_id = UINT32_MAX;
                        cont_pbal = b; cont_fid = fr.file_id; cont_leader = nchunks - 1; cont_bytes = lc.src_len;
                    }
                }
            }
            if (rec_is_active_here() && nchunks > prev_nc) {
                const PpChunk& ec = my_chunks[nchunks - 1];
                if (ec.line_start < 0x1000000u && !(ec.flags & (CHK_HAS_CONT | CHK_CONT_PREV | CHK_TU_END | CHK_TMPL_BLOB))) {
                    rec_ensure_chunk_fid(fr.file_id);
                    uint64_t w0 = ((uint64_t)ec.src_len << 32) | (uint64_t)ec.src_off;
                    uint32_t w2 = (ec.line_start & 0xFFFFFFu) | ((ec.flags & 0xFu) << 24) | ((uint32_t)P1ACT_CHUNK << 28);
                    rec_push_act(w0, ec.dir_id, w2);
                } else {
                    rec_stk[rec_top].ok = false;
                }
            }
        };
        auto push_file_scalar = [&](int32_t fid, int warp_hit_way = -1) {
            if (inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
                int same_cnt = 0;
                for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == fid) same_cnt++;
                if (same_cnt >= 2) return;
                total_includes++;
                const VfsFileEntry& f = vfs.d_files[fid];
                uint32_t ds = d_fdir_start[fid], de = d_fdir_end[fid];
                if (p1h.state && !d_tu_inc_bits && cont_pbal == 0 && fid >= 0 && fid != root_fid && d_file_pure_guard[fid]) {
                    uint32_t base_sl = (uint32_t)fid * 2u;
                    if (warp_hit_way >= 0) {
                        PpP1HdrMeta meta = p1h.meta[base_sl + (uint32_t)warp_hit_way];
                        if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                        if (meta.act_cnt > 0) {
                            inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt, 0, -1, (uint32_t)if_sp};
                        }
                        return;
                    }
                    uint32_t st0 = ld_acquire_u32(p1h.state + base_sl);
                    if (st0 == 2u) {
                        PpP1HdrMeta meta = p1h.meta[base_sl];
                        uint32_t dc = meta.dep_cnt & 0x7FFFFFFFu;
                        if (pp_verify_dep_list_serial(lst, sh, p1h.deps, meta.dep_off, dc)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt, 0, -1, (uint32_t)if_sp};
                            }
                            return;
                        }
                    }
                    uint32_t st1 = (st0 == 2u) ? ld_acquire_u32(p1h.state + base_sl + 1u) : 3u;
                    if (st1 == 2u) {
                        PpP1HdrMeta meta = p1h.meta[base_sl + 1u];
                        uint32_t dc = meta.dep_cnt & 0x7FFFFFFFu;
                        if (pp_verify_dep_list_serial(lst, sh, p1h.deps, meta.dep_off, dc)) {
                            if (p1h.bumps) atomicAdd(p1h.bumps + 2, 1u);
                            if (meta.act_cnt > 0) {
                                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, 0, 0, 0, meta.act_off, meta.act_off + meta.act_cnt, 0, -1, (uint32_t)if_sp};
                            }
                            return;
                        }
                    }
                    uint32_t claim_sl = UINT32_MAX;
                    if (st0 == 0u) claim_sl = base_sl;
                    else if (st0 == 2u && st1 == 0u) claim_sl = base_sl + 1u;
                    if (claim_sl != UINT32_MAX && rec_top + 1 < P1_MAX_REC_DEPTH && (de - ds) >= 2u &&
                        atomicCAS(p1h.state + claim_sl, 0u, 1u) == 0u) {
                        uint32_t smark = scr.mark();
                        uint32_t want_acts = (rec_top < 0) ? P1_MAX_REC_ACTS_0 : P1_MAX_REC_ACTS_SUB;
                        uint32_t acap = 0, dcap = 0;
                        PpP1Act*     a_ptr = (PpP1Act*)scr.alloc(want_acts * sizeof(PpP1Act), acap);
                        HdrCacheDep* d_ptr = (HdrCacheDep*)scr.alloc(P1_MAX_REC_DEPS * sizeof(HdrCacheDep), dcap);
                        if (acap >= want_acts * sizeof(PpP1Act) && dcap >= P1_MAX_REC_DEPS * sizeof(HdrCacheDep)) {
                            P1RecFrame& rf = rec_stk[++rec_top];
                            rf.fid = fid; rf.slot = claim_sl; rf.cur_chunk_fid = fid; rf.sp = inc_sp; rf.pause_sp = 255; rf.entry_if_sp = if_sp; rf.entry_epoch = lst.epoch;
                            rf.smark = smark; rf.acts = a_ptr; rf.deps = d_ptr; rf.max_acts = want_acts;
                            rf.nacts = 0; rf.ndeps = 0; rf.ok = true; rf.child_inc = false;
                            rf.had_undef = false; rf.retry_child = false;
                            rf.pend_child_fid = -1; rf.pend_child_epoch = 0u; rf.pend_child_guard_hash = 0ULL;
                        } else {
                            scr.restore(smark);
                            st_release_u32(p1h.state + claim_sl, 3u);
                        }
                    }
                }
                inc_stk[inc_sp++] = {fid, f.data_off, f.data_len, 0, 1, ds, de, d_fbase_nl[fid], 0u, 0u, 0, -1, (uint32_t)if_sp};
            }
        };

        if (lane == 0) {
            scr.pos = 0;
            bool skip_tmpl = (d_tu_pch_id && d_tu_pch_id[tu] >= 0);
            if (!skip_tmpl && sh.tmpl_pp_len > 0) emit_chunk(-1, 0, sh.tmpl_pp_len, 1, CHK_TMPL_BLOB);
            push_file_scalar(root_fid);
            s_ctrl[0] = (uint32_t)inc_sp;
            s_ctrl[1] = nchunks;
            s_ctrl[2] = lst.epoch;
            s_ctrl[3] = lst.num_macros;
            s_ctrl[4] = (uint32_t)lst.err_code;
            s_ctrl[5] = 0u; // abort_fb
            s_ctrl[6] = 0u; // warp_def_mode
        }
        __syncwarp();

        // Main warp-cooperative loop: uniform dispatch between Warp-Parallel p1hdr Replay, Warp-Parallel DIR_DEFINE Batch & Scalar VFS Directives!
        while (s_ctrl[0] > 0u && s_ctrl[5] == 0u) {
            int cur_sp = (int)s_ctrl[0];
            uint32_t top_aend = inc_stk[cur_sp - 1].act_end;

            if (s_ctrl[6] != 0u) {
                // ===== 32-LANE WARP-PARALLEL CONSECUTIVE DIR_DEFINE BATCH ENGINE (non-p1hdr files like sqlite3.c!) =====
                PpIncFrame& fr = inc_stk[cur_sp - 1];
                uint32_t didx   = fr.dir_idx;
                uint32_t dend   = fr.dir_end;
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                PpMacroVer* macros = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool first_batch = true;
                uint32_t last_did = UINT32_MAX;

                while (didx < dend) {
                    bool in_r = (didx + lane < dend);
                    VfsDirEntry d{};
                    bool is_def = false;
                    if (in_r) {
                        d = d_dirs[didx + lane];
                        is_def = (d.kind == DIR_DEFINE && d.macro_def_id != UINT32_MAX && d._pad[1] == 0 &&
                                  ((first_batch && lane == 0u) || (d.gap_flags & GAP_WS_ONLY)));
                    }
                    uint32_t non_def_m = __ballot_sync(0xFFFFFFFFu, !is_def);
                    uint32_t run = non_def_m ? (uint32_t)(__ffs(non_def_m) - 1) : 32u;
                    if (run < 2u) break;

                    uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                    bool active = (lane < run);
                    uint64_t nh = d.arg_hash;
                    uint32_t b  = (uint32_t)(nh & hmask);
                    uint16_t head = PP_HASH_EMPTY;
                    uint16_t tag  = (uint16_t)(nh >> 32);
                    bool bad_def = false;
                    if (active) {
                        head = s_hash_head[b];
                        if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                            uint16_t cur = head;
                            while (cur != PP_HASH_EMPTY) {
                                uint4 raw = *(const uint4*)(macros + cur);
                                if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                    bad_def = true; break;
                                }
                                cur = (uint16_t)(raw.w & 0xFFFFu);
                            }
                        }
                    }
                    uint32_t bkey   = active ? b : (0x80000000u | lane);
                    uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                    uint32_t lt_m   = (1u << lane) - 1u;
                    bool dup_b      = active && ((same_b & lt_m) != 0u);
                    uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (!active) || bad_def || dup_b);
                    uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                    if (par_cnt == 0u || cur_nm + par_cnt > max_m) break;
                    __syncwarp();

                    if (lane < par_cnt) {
                        uint32_t ep  = cur_ep + 1u + lane;
                        uint32_t mid = cur_nm + lane;
                        *(uint4*)&macros[mid] = make_uint4(d.macro_def_id, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                        s_hash_head[b] = (uint16_t)mid;
                        bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                    }
                    cur_ep += par_cnt;
                    cur_nm += par_cnt;
                    last_did = didx + par_cnt - 1u;
                    didx += par_cnt;
                    first_batch = false;
                    if (lane == 0 && d_p1_prof) {
                        t_def += clock64() - t0;
                        n_dirs_vis += par_cnt;
                    }
                    __syncwarp();
                    if (par_cnt < 32u) break;
                }
                __syncwarp();
                if (lane == 0) {
                    if (last_did != UINT32_MAX) {
                        const VfsDirEntry& ld = d_dirs[last_did];
                        uint32_t rel_end = ld.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (ld.end_global_nl - fr.base_nl) + 1u;
                        fr.dir_idx = didx;
                    } else {
                        // Collision on very first define -> install serially so scalar loop makes progress!
                        uint32_t cur_did = fr.dir_idx++;
                        const VfsDirEntry& d0 = d_dirs[cur_did];
                        uint32_t rel_end = d0.global_end - fr.data_off;
                        if (rel_end > fr.len) rel_end = fr.len;
                        fr.pos = rel_end;
                        fr.line = (d0.end_global_nl - fr.base_nl) + 1u;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm;
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        pp_install_macro_def(lst, sh, d0.macro_def_id, d0.arg_hash);
                        if (d_p1_prof) { t_def += clock64() - td0; n_dirs_vis++; }
                        cur_ep = lst.epoch; cur_nm = lst.num_macros;
                    }
                    lst.epoch = cur_ep; lst.num_macros = cur_nm;
                    s_ctrl[2] = cur_ep;
                    s_ctrl[3] = cur_nm;
                    s_ctrl[6] = 0u;
                }
                __syncwarp();
                continue;
            }

            if (top_aend > 0u) {
                // ===== 32-LANE WARP-PARALLEL p1hdr REPLAY ENGINE =====
                uint32_t aidx   = inc_stk[cur_sp - 1].act_idx;
                uint32_t aend   = top_aend;
                int32_t  rfid   = inc_stk[cur_sp - 1].file_id;
                uint32_t cur_nc = s_ctrl[1];
                uint32_t cur_ep = s_ctrl[2];
                uint32_t cur_nm = s_ctrl[3];
                const PpP1Act* acts = p1h.acts;
                PpMacroVer* macros  = lst.macros;
                uint32_t max_m = (lst.max_macros < 65534u) ? lst.max_macros : 65534u;
                bool pushed_child = false;

                while (aidx < aend) {
                    // Coalesced 32-lane uint4 load of up to 32 consecutive PpP1Acts!
                    bool in_r = (aidx + lane < aend);
                    PpP1Act act = in_r ? acts[aidx + lane] : PpP1Act{0ULL, 0u, 0xF0000000u};
                    uint8_t ak  = in_r ? (uint8_t)(act.w2 >> 28) : 255u;
                    bool is_par = (ak == P1ACT_DEF || ak == P1ACT_CHUNK);
                    uint32_t non_par_m = __ballot_sync(0xFFFFFFFFu, !is_par);
                    uint32_t run = non_par_m ? (uint32_t)(__ffs(non_par_m) - 1) : 32u;

                    if (run >= 2u) {
                        uint64_t t0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        bool is_def = (lane < run && ak == P1ACT_DEF);
                        uint64_t nh = act.w0;
                        uint32_t b  = (uint32_t)(nh & hmask);
                        uint16_t head = PP_HASH_EMPTY;
                        uint16_t tag  = (uint16_t)(nh >> 32);
                        bool bad_def = false;
                        if (is_def) {
                            head = s_hash_head[b];
                            if (head != PP_HASH_EMPTY && bloom_test(s_bloom, PP_BLOOM_MASK, nh)) {
                                // Parallel chain tag check: rejects 99.998% of Bloom FPs without sh.defs loads!
                                uint16_t cur = head;
                                while (cur != PP_HASH_EMPTY) {
                                    uint4 raw = *(const uint4*)(macros + cur);
                                    if (raw.z == UINT32_MAX && (uint16_t)(raw.w >> 16) == tag) {
                                        bad_def = true; break;
                                    }
                                    cur = (uint16_t)(raw.w & 0xFFFFu);
                                }
                            }
                        }
                        // Intra-batch hash-bucket collision check via Ampere __match_any_sync!
                        uint32_t bkey   = is_def ? b : (0x80000000u | lane);
                        uint32_t same_b = __match_any_sync(0xFFFFFFFFu, bkey);
                        uint32_t lt_m   = (1u << lane) - 1u;
                        bool dup_b      = is_def && ((same_b & lt_m) != 0u);
                        uint32_t bad_m  = __ballot_sync(0xFFFFFFFFu, (lane >= run) || bad_def || dup_b);
                        uint32_t par_cnt = bad_m ? (uint32_t)(__ffs(bad_m) - 1) : 32u;

                        if (par_cnt >= 1u) {
                            uint32_t def_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_DEF);
                            uint32_t chk_m = __ballot_sync(0xFFFFFFFFu, lane < par_cnt && ak == P1ACT_CHUNK);
                            uint32_t tot_d = (uint32_t)__popc(def_m);
                            uint32_t tot_c = (uint32_t)__popc(chk_m);
                            if (cur_nm + tot_d <= max_m) {
                                __syncwarp();
                                uint32_t d_bef = (uint32_t)__popc(def_m & lt_m);
                                uint32_t c_bef = (uint32_t)__popc(chk_m & lt_m);
                                if (lane < par_cnt && ak == P1ACT_DEF) {
                                    uint32_t ep  = cur_ep + 1u + d_bef;
                                    uint32_t mid = cur_nm + d_bef;
                                    *(uint4*)&macros[mid] = make_uint4(act.w1, ep, UINT32_MAX, (uint32_t)head | ((uint32_t)tag << 16));
                                    s_hash_head[b] = (uint16_t)mid;
                                    bloom_set_atomic(s_bloom, PP_BLOOM_MASK, nh);
                                } else if (lane < par_cnt && ak == P1ACT_CHUNK) {
                                    uint32_t cidx = cur_nc + c_bef;
                                    if (cidx < chunk_lim) {
                                        PpChunk& c = my_chunks[cidx];
                                        c.tu_id      = tu;
                                        c.file_id    = rfid;
                                        c.src_off    = (uint32_t)(act.w0 & 0xFFFFFFFFULL);
                                        c.src_len    = (uint32_t)(act.w0 >> 32);
                                        c.line_start = act.w2 & 0xFFFFFFu;
                                        c.epoch      = cur_ep + d_bef;
                                        c.flags      = (act.w2 >> 24) & 0xFu;
                                        c.dir_id     = act.w1;
                                    }
                                }
                                cur_ep += tot_d;
                                cur_nm += tot_d;
                                if (cur_nc + tot_c <= chunk_lim) cur_nc += tot_c;
                                else cur_nc = chunk_lim;
                                aidx += par_cnt;
                                if (lane == 0 && d_p1_prof && tot_d > 0u) t_def += clock64() - t0;
                                __syncwarp();
                                continue;
                            }
                        }
                    }

                    // Scalar fallback for 1 action at `aidx` (P1ACT_INC, P1ACT_UNDEF, P1ACT_PRAGMA_PACK, P1ACT_SET_FID, or colliding DEF)
                    uint8_t ak0 = (uint8_t)(__shfl_sync(0xFFFFFFFFu, (uint32_t)ak, 0));
                    if (ak0 == P1ACT_SET_FID) {
                        rfid = (int32_t)(uint32_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)act.w0, 0);
                        aidx++;
                        __syncwarp();
                    } else if (ak0 == P1ACT_INC) {
                        rfid = inc_stk[cur_sp - 1].file_id;
                        int32_t target = (int32_t)(uint32_t)__shfl_sync(0xFFFFFFFFu, (uint32_t)act.w0, 0);
                        uint32_t w2_0  = __shfl_sync(0xFFFFFFFFu, act.w2, 0);
                        bool pre_verified = ((w2_0 & (1u << 27)) != 0u);
                        uint32_t pre_way  = (w2_0 >> 26) & 1u;
                        uint32_t need_push = 0u;
                        uint32_t p1_ready  = 0u;
                        uint32_t dep_off0 = 0u, dep_cnt0 = 0u;
                        uint32_t dep_off1 = 0u, dep_cnt1 = 0u;
                        uint64_t ti0 = (lane == 0 && d_p1_prof) ? clock64() : 0ULL;
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (d_p1_prof) n_inc_vis++;
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            if (pre_verified && !(lst.pragma_once[word] & bit)) {
                                // Parent p1hdr deps ALREADY proved target guard absent & target[pre_way] deps match!
                                if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                need_push = 2u + pre_way; // 2 = way 0, 3 = way 1!
                            } else if (!(lst.pragma_once[word] & bit)) {
                                const VfsFileEntry& tf = vfs.d_files[target];
                                bool guarded = (tf.guard_hash != 0 &&
                                                pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash) >= 0);
                                if (guarded) {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                } else {
                                    if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                    need_push = 1u;
                                    if (p1h.state && cont_pbal == 0 && target >= 0 && target != root_fid && d_file_pure_guard[target]) {
                                        uint32_t bsl = (uint32_t)target * 2u;
                                        if (ld_acquire_u32(p1h.state + bsl) == 2u) {
                                            PpP1HdrMeta m0 = p1h.meta[bsl];
                                            p1_ready |= 1u; dep_off0 = m0.dep_off; dep_cnt0 = m0.dep_cnt & 0x7FFFFFFFu;
                                        }
                                        if (ld_acquire_u32(p1h.state + bsl + 1u) == 2u) {
                                            PpP1HdrMeta m1 = p1h.meta[bsl + 1u];
                                            p1_ready |= 2u; dep_off1 = m1.dep_off; dep_cnt1 = m1.dep_cnt & 0x7FFFFFFFu;
                                        }
                                    }
                                }
                            }
                        }
                        need_push = __shfl_sync(0xFFFFFFFFu, need_push, 0);
                        aidx++;
                        if (need_push) {
                            int hit_way = (need_push >= 2u) ? (int)(need_push - 2u) : -1;
                            if (hit_way < 0) {
                                p1_ready = __shfl_sync(0xFFFFFFFFu, p1_ready, 0);
                                if (p1_ready & 1u) {
                                    dep_off0 = __shfl_sync(0xFFFFFFFFu, dep_off0, 0);
                                    dep_cnt0 = __shfl_sync(0xFFFFFFFFu, dep_cnt0, 0);
                                    if (dep_cnt0 == 0u || pp_verify_deps_warp(lane, lst, sh, p1h.deps, dep_off0, dep_cnt0)) {
                                        hit_way = 0;
                                    }
                                }
                                if (hit_way < 0 && (p1_ready & 2u)) {
                                    dep_off1 = __shfl_sync(0xFFFFFFFFu, dep_off1, 0);
                                    dep_cnt1 = __shfl_sync(0xFFFFFFFFu, dep_cnt1, 0);
                                    if (dep_cnt1 == 0u || pp_verify_deps_warp(lane, lst, sh, p1h.deps, dep_off1, dep_cnt1)) {
                                        hit_way = 1;
                                    }
                                }
                            }
                            if (lane == 0) {
                                inc_stk[cur_sp - 1].act_idx = aidx;
                                push_file_scalar(target, hit_way);
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                s_ctrl[0] = (uint32_t)inc_sp;
                                s_ctrl[1] = nchunks;
                                s_ctrl[2] = lst.epoch;
                                s_ctrl[3] = lst.num_macros;
                            }
                            __syncwarp();
                            pushed_child = true;
                            break;
                        } else {
                            if (lane == 0 && d_p1_prof) t_inc += clock64() - ti0;
                        }
                    } else {
                        if (lane == 0) {
                            lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                            if (ak0 == P1ACT_DEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_install_macro_def(lst, sh, act.w1, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_CHUNK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, (act.w2 >> 24) & 0xFu, act.w1);
                            } else if (ak0 == P1ACT_UNDEF) {
                                uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                                pp_undef_macro(lst, sh, vfs.d_data + act.w1, act.w2 & 0xFFFFFFu, act.w0);
                                if (d_p1_prof) t_def += clock64() - td0;
                            } else if (ak0 == P1ACT_PRAGMA_PACK) {
                                emit_chunk(rfid, (uint32_t)(act.w0 & 0xFFFFFFFFULL), (uint32_t)(act.w0 >> 32),
                                           act.w2 & 0xFFFFFFu, CHK_RAW_COPY_SAFE, UINT32_MAX);
                            }
                            cur_ep = lst.epoch; cur_nm = lst.num_macros; cur_nc = nchunks;
                        }
                        cur_ep = __shfl_sync(0xFFFFFFFFu, cur_ep, 0);
                        cur_nm = __shfl_sync(0xFFFFFFFFu, cur_nm, 0);
                        cur_nc = __shfl_sync(0xFFFFFFFFu, cur_nc, 0);
                        aidx++;
                        __syncwarp();
                    }
                }
                if (!pushed_child) {
                    __syncwarp();
                    if (lane == 0) {
                        inc_sp--;
                        if (rec_top >= 0 && inc_sp <= rec_stk[rec_top].pause_sp) rec_stk[rec_top].pause_sp = 255;
                        lst.epoch = cur_ep; lst.num_macros = cur_nm; nchunks = cur_nc;
                        s_ctrl[0] = (uint32_t)inc_sp;
                        s_ctrl[1] = nchunks;
                        s_ctrl[2] = lst.epoch;
                        s_ctrl[3] = lst.num_macros;
                    }
                    __syncwarp();
                }
                continue;
            }

            // ===== SCALAR VFS DIRECTIVE LOOP (lane 0 runs until inc_sp==0, top becomes p1hdr, or fallback abort) =====
            __syncwarp();
            if (lane == 0) {
                bool abort_fb = false;
                uint32_t fb_reason = 0u, fb_dir = 0u, fb_st = 0u;
                while (inc_sp > 0 && inc_stk[inc_sp - 1].act_end == 0u) {
                    PpIncFrame& fr = inc_stk[inc_sp - 1];
                    if (fr.dir_idx >= fr.dir_end) {
                        if (if_sp > (int)fr.entry_if_sp) {
                            abort_fb = true; fb_reason = 4u; fb_dir = fr.dir_idx; fb_st = 1u;
                            break;
                        }
                        if (fr.pos < fr.len) {
                            uint32_t tail_did = (fr.file_id >= 0) ? (total_dirs + (uint32_t)fr.file_id) : UINT32_MAX;
                            emit_gap_with_cont(fr, fr.pos, fr.len, fr.line, 0, tail_did, false);
                        }
                        if (fr.file_id == cont_fid) { cont_pbal = 0; cont_fid = -1; cont_leader = UINT32_MAX; cont_bytes = 0; }
                        if (rec_top >= 0 && inc_sp - 1 == rec_stk[rec_top].sp) {
                            P1RecFrame& rf = rec_stk[rec_top];
                            int32_t  finished_fid  = rf.fid;
                            uint32_t finished_slot = rf.slot;
                            bool committed = false;
                            if (rf.ok && if_sp == rf.entry_if_sp && cont_pbal == 0) {
                                pp_commit_p1hdr_ni(p1h, finished_slot, rf.acts, rf.nacts, rf.deps, rf.ndeps, rf.had_undef);
                                committed = (ld_acquire_u32(p1h.state + finished_slot) == 2u);
                            } else {
                                p1h.meta[finished_slot].act_cnt = (rf.nacts << 16) | (rf.ndeps & 0xFFFFu);
                                p1h.meta[finished_slot].dep_cnt = (rf.child_inc ? 1u : 0u) | (rf.retry_child ? 2u : 0u) | ((uint32_t)(!rf.ok) << 2);
                                st_release_u32(p1h.state + finished_slot, rf.retry_child ? 0u : 3u);
                            }
                            scr.restore(rf.smark);
                            rec_top--;
                            // Bottom-up propagation into parent recording frame in the SAME pass!
                            if (rec_top >= 0 && rec_stk[rec_top].pend_child_fid == finished_fid) {
                                P1RecFrame& pf = rec_stk[rec_top];
                                uint64_t cgh = pf.pend_child_guard_hash;
                                uint32_t cep = pf.pend_child_epoch;
                                pf.pend_child_fid = -1;
                                bool pre_ok = false;
                                if (committed && pf.ok) {
                                    pre_ok = pp_merge_finished_child_p1_deps_ni(
                                        lst, sh, p1h, finished_slot, cgh, pf.entry_epoch, cep,
                                        pf.had_undef, pf.acts, pf.nacts,
                                        pf.deps, pf.ndeps, P1_MAX_REC_DEPS, pf.ok, pf.had_undef);
                                }
                                if (!pre_ok) pf.child_inc = true;
                                if (pf.ok) {
                                    uint32_t way_bit = (finished_slot & 1u) ? (1u << 26) : 0u;
                                    rec_push_act((uint64_t)(uint32_t)finished_fid, 0u,
                                                 ((uint32_t)P1ACT_INC << 28) | (pre_ok ? ((1u << 27) | way_bit) : 0u));
                                    pf.cur_chunk_fid = pf.fid;
                                }
                            }
                        }
                        inc_sp--;
                        if (rec_top >= 0 && inc_sp <= rec_stk[rec_top].pause_sp) rec_stk[rec_top].pause_sp = 255;
                        continue;
                    }

                    uint32_t cur_did = fr.dir_idx++;
                    const VfsDirEntry& dir = d_dirs[cur_did];
                    uint32_t rel_ls  = dir.global_start - fr.data_off;
                    uint32_t rel_end = dir.global_end   - fr.data_off;
                    if (rel_end > fr.len) rel_end = fr.len;
                    uint32_t line_start_no = (dir.global_nl - fr.base_nl) + 1;
                    uint32_t end_line_no   = (dir.end_global_nl - fr.base_nl) + 1;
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

                    if (dk == DIR_DEFINE) {
                        if (dir._pad[1] & DIR_ERR_DEFINE_BAD) {
                            abort_fb = true; fb_reason = 4u; fb_dir = cur_did; fb_st = dir._pad[1];
                            break;
                        }
                        if (rec_top < 0 && cont_pbal == 0 && dir.macro_def_id != UINT32_MAX &&
                            cur_did + 3u < fr.dir_end) {
                            const VfsDirEntry& d1 = d_dirs[cur_did + 1u];
                            const VfsDirEntry& d2 = d_dirs[cur_did + 2u];
                            if (d1.kind == DIR_DEFINE && (d1.gap_flags & GAP_WS_ONLY) && d1.macro_def_id != UINT32_MAX && d1._pad[1] == 0 &&
                                d2.kind == DIR_DEFINE && (d2.gap_flags & GAP_WS_ONLY) && d2.macro_def_id != UINT32_MAX && d2._pad[1] == 0) {
                                fr.dir_idx = cur_did;
                                if (d_p1_prof) n_dirs_vis--; // will be counted in warp batch
                                s_ctrl[6] = 1u;
                                break;
                            }
                        }
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.macro_def_id != UINT32_MAX) {
                            pp_install_macro_def(lst, sh, dir.macro_def_id, dir.arg_hash);
                            if (rec_is_active_here()) {
                                rec_push_act(dir.arg_hash, dir.macro_def_id, ((uint32_t)P1ACT_DEF << 28));
                            }
                        }
                        if (d_p1_prof) t_def += clock64() - td0;
                        continue;
                    }
                    if (dk == DIR_UNDEF) {
                        uint64_t td0 = d_p1_prof ? clock64() : 0ULL;
                        if (dir.arg_len > 0) {
                            pp_undef_macro(lst, sh, vfs.d_data + dir.arg_off, dir.arg_len, dir.arg_hash);
                            if (rec_is_active_here()) {
                                rec_stk[rec_top].had_undef = true;
                                if (dir.arg_len < 0x1000000u) {
                                    rec_push_act(dir.arg_hash, dir.arg_off, (dir.arg_len & 0xFFFFFFu) | ((uint32_t)P1ACT_UNDEF << 28));
                                } else rec_stk[rec_top].ok = false;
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
                            if (rec_is_active_here()) rec_stk[rec_top].ok = false;
                            int32_t parent_fid = (inc_sp >= 2) ? inc_stk[inc_sp - 2].file_id : -1;
                            if (!pp_try_resolve_computed_inc_fast(vfs, sh, lst, fr.file_id, parent_fid, dir, fr.data_off, fr.len, dk == DIR_INCLUDE_NEXT, target)) {
                                // Rare complex computed `#include MACRO` -> cleanly abort TU to k_pp_skeleton slow path!
                                abort_fb = true; fb_reason = 1u; fb_dir = cur_did; fb_st = 0u;
                                break;
                            }
                        }
                        if (target < 0) {
                            abort_fb = true; fb_reason = 4u; fb_dir = cur_did; fb_st = 2u;
                            break;
                        }
                        if (target >= 0) {
                            if (d_tu_inc_bits && (uint32_t)target < inc_words_per_tu * 32u) {
                                d_tu_inc_bits[(size_t)tu * inc_words_per_tu + ((uint32_t)target >> 5)] |= (1u << ((uint32_t)target & 31u));
                            }
                            bool rec_here = rec_is_active_here();
                            uint32_t word = (uint32_t)target >> 5;
                            uint32_t bit  = 1u << ((uint32_t)target & 31);
                            const VfsFileEntry& tf = vfs.d_files[target];
                            bool already_once = ((lst.pragma_once[word] & bit) != 0u);
                            int32_t gmid = -1;
                            bool guarded = false;
                            if (!already_once && tf.guard_hash != 0) {
                                gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                guarded = (gmid >= 0);
                            }
                            if (already_once || guarded) {
                                if (guarded && d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                                if (rec_here) {
                                    P1RecFrame& rf = rec_stk[rec_top];
                                    // 100% sound guard dep propagation: omit skipped guarded P1ACT_INC completely (only when !rf.child_inc)!
                                    if (!rf.child_inc && d_file_pure_guard[target] && tf.guard_hash != 0) {
                                        if (already_once) {
                                            gmid = pp_bc_lookup_global(lst, sh, vfs.d_paths + tf.guard_off, tf.guard_len, tf.guard_hash);
                                        }
                                        if (gmid >= 0) {
                                            if (lst.macros[gmid].def_epoch <= rf.entry_epoch) {
                                                rec_push_dep(tf.guard_hash, lst.macros[gmid].def_id);
                                            }
                                        } else {
                                            rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                            rf.cur_chunk_fid = rf.fid;
                                            rf.child_inc = true;
                                        }
                                    } else if (!rf.child_inc && !already_once && guarded && gmid >= 0) {
                                        if (lst.macros[gmid].def_epoch <= rf.entry_epoch) {
                                            rec_push_dep(tf.guard_hash, lst.macros[gmid].def_id);
                                        }
                                    } else {
                                        rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                        rf.cur_chunk_fid = rf.fid;
                                        rf.child_inc = true;
                                    }
                                }
                                if (d_p1_prof) t_inc += clock64() - ti0;
                                continue;
                            }
                            if (d_file_pure_guard[target]) lst.pragma_once[word] |= bit;
                            bool pre_p1_hit = false;
                            int  pre_p1_way = 0;
                            bool defer_inc_act = false;
                            bool inline_child = false;
                            if (rec_here) {
                                P1RecFrame& rf = rec_stk[rec_top];
                                if (p1h.state && cont_pbal == 0 && target != root_fid &&
                                    d_file_pure_guard[target] && tf.guard_hash != 0) {
                                    uint32_t tsl0 = (uint32_t)target * 2u;
                                    uint32_t tst = ld_acquire_u32(p1h.state + tsl0);
                                    if (tst == 2u) {
                                        if (!rf.child_inc &&
                                            pp_rec_child_p1_deps_ni(lst, sh, p1h, tsl0, tf.guard_hash, rf.entry_epoch,
                                                                    rf.had_undef, rf.acts, rf.nacts,
                                                                    rf.deps, rf.ndeps, P1_MAX_REC_DEPS, rf.ok, rf.had_undef)) {
                                            pre_p1_hit = true;
                                            pre_p1_way = 0;
                                        } else if (!rf.child_inc && rf.ok) {
                                            // Way 0 had incompatible macro context (e.g. DEBUG); try Way 1!
                                            uint32_t tst1 = ld_acquire_u32(p1h.state + tsl0 + 1u);
                                            if (tst1 == 2u) {
                                                if (pp_rec_child_p1_deps_ni(lst, sh, p1h, tsl0 + 1u, tf.guard_hash, rf.entry_epoch,
                                                                            rf.had_undef, rf.acts, rf.nacts,
                                                                            rf.deps, rf.ndeps, P1_MAX_REC_DEPS, rf.ok, rf.had_undef)) {
                                                    pre_p1_hit = true;
                                                    pre_p1_way = 1;
                                                } else {
                                                    rf.child_inc = true;
                                                }
                                            } else if (tst1 == 0u || tst1 == 1u) {
                                                uint32_t cds = d_fdir_start[target], cde = d_fdir_end[target];
                                                if (tst1 == 0u && (cde - cds) >= 2u && rec_top + 1 < P1_MAX_REC_DEPTH) {
                                                    rf.pend_child_fid        = target;
                                                    rf.pend_child_epoch      = lst.epoch;
                                                    rf.pend_child_guard_hash = tf.guard_hash;
                                                    defer_inc_act = true;
                                                } else {
                                                    rf.child_inc = true;
                                                    rf.retry_child = true;
                                                }
                                            } else {
                                                rf.child_inc = true;
                                            }
                                        } else {
                                            rf.child_inc = true;
                                        }
                                    } else if (tst == 0u || tst == 1u) {
                                        uint32_t cds = d_fdir_start[target], cde = d_fdir_end[target];
                                        if (!rf.child_inc && tst == 0u && (cde - cds) >= 2u && rec_top + 1 < P1_MAX_REC_DEPTH) {
                                            // Nested recording! Keep parent alive and merge child deps when child commits!
                                            rf.pend_child_fid        = target;
                                            rf.pend_child_epoch      = lst.epoch;
                                            rf.pend_child_guard_hash = tf.guard_hash;
                                            defer_inc_act = true;
                                        } else {
                                            rf.child_inc = true;
                                            rf.retry_child = true;
                                        }
                                    } else {
                                        rf.child_inc = true;
                                    }
                                } else if (!rf.child_inc && !d_file_pure_guard[target] && cont_pbal == 0 && target != root_fid &&
                                           inc_sp < (int)PP_MAX_INC_DEPTH && total_includes < 8192) {
                                    int same_c = 0;
                                    for (int k = 0; k < inc_sp; k++) if (inc_stk[k].file_id == target) same_c++;
                                    if (same_c < 2) {
                                        // Inline non-pure-guard child (<bits/libc-header-start.h>, <stddef.h>, etc.) directly into rf!
                                        inline_child = true;
                                    } else {
                                        rf.ok = false;
                                    }
                                } else {
                                    rf.child_inc = true;
                                }
                                if (rec_here && !defer_inc_act && !inline_child && rec_stk[rec_top].ok) {
                                    // Bit 27 = pre_verified child p1hdr, Bit 26 = pre_p1_way (0 or 1)!
                                    uint32_t pre_bits = pre_p1_hit ? ((1u << 27) | ((uint32_t)pre_p1_way << 26)) : 0u;
                                    rec_push_act((uint64_t)(uint32_t)target, 0u,
                                                 ((uint32_t)P1ACT_INC << 28) | pre_bits);
                                    rf.cur_chunk_fid = rf.fid;
                                }
                            }
                            int prev_top = rec_top;
                            int pre_sp = inc_sp;
                            if (rec_here && !defer_inc_act && !inline_child) {
                                rec_stk[rec_top].pause_sp = pre_sp;
                            }
                            push_file_scalar(target, pre_p1_hit ? pre_p1_way : -1);
                            if (defer_inc_act && rec_top == prev_top) {
                                // Child did NOT start recording (e.g., another worker claimed it or scratch full)
                                P1RecFrame& pf = rec_stk[rec_top];
                                pf.pend_child_fid = -1;
                                pf.child_inc = true;
                                pf.retry_child = true;
                                if (inc_sp > pre_sp) pf.pause_sp = pre_sp;
                                if (pf.ok) {
                                    rec_push_act((uint64_t)(uint32_t)target, 0u, ((uint32_t)P1ACT_INC << 28));
                                    pf.cur_chunk_fid = pf.fid;
                                }
                            }
                        }
                        if (d_p1_prof) t_inc += clock64() - ti0;
                        continue;
                    }
                    if (dk == DIR_PRAGMA_ONCE) {
                        uint32_t word = (uint32_t)fr.file_id >> 5;
                        lst.pragma_once[word] |= (1u << ((uint32_t)fr.file_id & 31));
                        if (rec_is_active_here() && inc_sp - 1 > rec_stk[rec_top].sp) {
                            rec_stk[rec_top].ok = false;
                        }
                        continue;
                    }
                    if (dk == DIR_PRAGMA_PACK) {
                        uint32_t plen = dir.global_end - dir.global_start;
                        emit_chunk(fr.file_id, dir.global_start, plen, line_start_no, CHK_RAW_COPY_SAFE, UINT32_MAX);
                        if (rec_is_active_here()) {
                            if (line_start_no < 0x1000000u) {
                                rec_ensure_chunk_fid(fr.file_id);
                                rec_push_act(((uint64_t)plen << 32) | (uint64_t)dir.global_start, 0u,
                                             (line_start_no & 0xFFFFFFu) | ((uint32_t)P1ACT_PRAGMA_PACK << 28));
                            } else rec_stk[rec_top].ok = false;
                        }
                        continue;
                    }
                    if (dk == DIR_LINE || dk == DIR_PRAGMA_PUSH_MACRO || dk == DIR_PRAGMA_POP_MACRO || dk == DIR_ERROR || dk == DIR_WARNING) {
                        abort_fb = true; fb_reason = (dk == DIR_ERROR || dk == DIR_WARNING) ? 4u : 3u; fb_dir = cur_did; fb_st = dk;
                        break;
                    }
                    if (dk == DIR_ENDIF) {
                        if (if_sp <= (int)fr.entry_if_sp) {
                            abort_fb = true; fb_reason = 4u; fb_dir = cur_did; fb_st = dk;
                            break;
                        }
                        if_sp--;
                        continue;
                    }
                    if (dk == DIR_ELIF || dk == DIR_ELIF_0 || dk == DIR_ELIF_1 || dk == DIR_ELIFDEF || dk == DIR_ELIFNDEF || dk == DIR_ELSE) {
                        if (if_sp <= (int)fr.entry_if_sp ||
                            (dir._pad[1] & (DIR_ERR_ELSE_AFTER_ELSE | DIR_ERR_ELIF_AFTER_ELSE)) ||
                            ((dk == DIR_ELIFDEF || dk == DIR_ELIFNDEF) &&
                             !cf_is_c23(sh.compile_flags) && (sh.compile_flags & CF_PEDANTIC_ERRORS))) {
                            abort_fb = true; fb_reason = 4u; fb_dir = cur_did; fb_st = dk;
                            break;
                        }
                        uint32_t end_i = if_endif_stk[--if_sp];
                        if (end_i < fr.dir_end) {
                            const VfsDirEntry& ed = d_dirs[end_i];
                            uint32_t er = ed.global_end - fr.data_off;
                            if (er > fr.len) er = fr.len;
                            fr.pos = er;
                            fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                            fr.dir_idx = end_i + 1;
                        }
                        continue;
                    }
                    if (dk == DIR_IF || dk == DIR_IF_0 || dk == DIR_IF_1 || dk == DIR_IFDEF || dk == DIR_IFNDEF) {
                        uint64_t tif0 = d_p1_prof ? clock64() : 0ULL;
                        uint32_t b_idx = cur_did;
                        uint32_t end_i = dir.endif_dir_idx;
                        if (end_i >= fr.dir_end || (dir._pad[1] & DIR_ERR_HAS_BAD_ELSE)) {
                            abort_fb = true; fb_reason = 4u; fb_dir = cur_did; fb_st = dir._pad[1];
                            break;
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
                                if ((bk == DIR_ELIFDEF || bk == DIR_ELIFNDEF) &&
                                    (bd.arg_len == 0 || (!cf_is_c23(sh.compile_flags) && (sh.compile_flags & CF_PEDANTIC_ERRORS)))) {
                                    abort_fb = true; fb_reason = 4u; fb_dir = b_idx; fb_st = bk;
                                    break;
                                }
                                int32_t mid = (bd.arg_len > 0)
                                              ? pp_bc_lookup_global(lst, sh, vfs.d_data + bd.arg_off, bd.arg_len, bd.arg_hash) : -1;
                                bool is_def = (mid >= 0) ||
                                              (pp_has_pred_kind(vfs.d_data + bd.arg_off, bd.arg_len) != 0u);
                                cond = (bk == DIR_IFDEF || bk == DIR_ELIFDEF) ? is_def : !is_def;
                                if (rec_is_active_here()) {
                                    P1RecFrame& rf = rec_stk[rec_top];
                                    bool is_own_guard = (inc_sp - 1 == rf.sp && bk == DIR_IFNDEF && b_idx == d_fdir_start[rf.fid]);
                                    if (!is_own_guard) {
                                        if (rf.child_inc) rf.ok = false;
                                        else if (mid >= 0) { if (lst.macros[mid].def_epoch <= rf.entry_epoch) rec_push_dep(bd.arg_hash, lst.macros[mid].def_id); }
                                        else if (!pp_was_undefd_in_range(lst, sh, bd.arg_hash, rf.entry_epoch, lst.epoch) &&
                                                 (!rf.had_undef || !pp_rec_acts_had_undef(rf.acts, rf.nacts, bd.arg_hash))) rec_push_dep(bd.arg_hash, UINT32_MAX);
                                    }
                                }
                            } else if (bk == DIR_IF || bk == DIR_ELIF) {
                                bool rec_this_if = rec_is_active_here();
                                int64_t bc_val = 0;
                                if (sh.if_bc && bd.macro_def_id != UINT32_MAX &&
                                    pp_eval_if_bc(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, bc_val, s_if_vals)) {
                                    cond = (bc_val != 0);
                                    if (d_p1_prof) n_if_dir++;
                                    if (rec_this_if) {
                                        P1RecFrame& rf = rec_stk[rec_top];
                                        if (rf.child_inc) rf.ok = false;
                                        else pp_rec_if_bc_deps_ni(lst, sh, vfs.d_data, if_fc, bd.macro_def_id, rf.entry_epoch,
                                                                  rf.had_undef, rf.acts, rf.nacts,
                                                                  rf.deps, rf.ndeps, P1_MAX_REC_DEPS, rf.ok);
                                    }
                                } else {
                                    P1RecFrame* prf = rec_this_if ? &rec_stk[rec_top] : nullptr;
                                    HdrCacheDep* dummy_d = nullptr; uint32_t dummy_nd = 0u; bool dummy_ok = false;
                                    bool hit_fb_cache = pp_check_if_fb_cache_ni(
                                        lst, sh, iffb, b_idx, rec_this_if,
                                        prf ? prf->child_inc : false, prf ? prf->had_undef : false,
                                        prf ? prf->entry_epoch : 0u,
                                        prf ? prf->deps : dummy_d, prf ? prf->ndeps : dummy_nd,
                                        P1_MAX_REC_DEPS, prf ? prf->ok : dummy_ok, cond);
                                    if (hit_fb_cache) {
                                        if (d_p1_prof) n_if_dir++;
                                    } else {
                                        abort_fb = true;
                                        fb_reason = 2u;
                                        fb_dir = b_idx;
                                        fb_st = iffb.state ? ld_acquire_u32(iffb.state + b_idx * 2u) : 99u;
                                        break;
                                    }
                                }
                            }
                            if (cond) {
                                uint32_t b_re = bd.global_end - fr.data_off;
                                if (b_re > fr.len) b_re = fr.len;
                                fr.pos = b_re;
                                fr.line = (bd.end_global_nl - fr.base_nl) + 1;
                                fr.dir_idx = b_idx + 1;
                                if (if_sp < (int)PP_MAX_IF_DEPTH) if_endif_stk[if_sp++] = end_i;
                                taken = true;
                                break;
                            }
                            uint32_t next_b = bd.alt_dir_idx;
                            if (next_b <= b_idx || next_b >= end_i) break;
                            b_idx = next_b;
                        }
                        if (abort_fb) break;
                        if (!taken && end_i < fr.dir_end) {
                            const VfsDirEntry& ed = d_dirs[end_i];
                            uint32_t er = ed.global_end - fr.data_off;
                            if (er > fr.len) er = fr.len;
                            fr.pos = er;
                            fr.line = (ed.end_global_nl - fr.base_nl) + 1;
                            fr.dir_idx = end_i + 1;
                        }
                        if (d_p1_prof) t_if += clock64() - tif0;
                        continue;
                    }
                }
                if (abort_fb) {
                    rec_release_all((fb_reason == 4u) ? 3u : 0u);
                    if (d_tu_inc_bits) {
                        uint32_t* row = d_tu_inc_bits + (size_t)tu * inc_words_per_tu;
                        for (uint32_t w = 0u; w < inc_words_per_tu; w++) row[w] = 0u;
                    }
                    uint32_t fpos = atomicAdd(d_num_fb, 1u);
                    d_fb_tus[fpos] = tu;
                    if (d_fb_diag && fpos == 0u) {
                        d_fb_diag[0] = (uint32_t)root_fid;
                        d_fb_diag[1] = fb_reason;
                        d_fb_diag[2] = fb_dir;
                        d_fb_diag[3] = fb_st;
                    }
                    d_tu_chunk_counts[tu] = 0u;
                    s_ctrl[5] = 1u;
                } else {
                    s_ctrl[0] = (uint32_t)inc_sp;
                    s_ctrl[1] = nchunks;
                    s_ctrl[2] = lst.epoch;
                    s_ctrl[3] = lst.num_macros;
                    s_ctrl[4] = (uint32_t)lst.err_code;
                }
            }
            __syncwarp();
        }

        if (s_ctrl[5] != 0u) {
            __syncwarp();
            continue; // Aborted to fallback list; host will re-clone and run k_pp_skeleton on this TU!
        }

        if (lane == 0) {
            rec_release_all(3u);
            emit_chunk(root_fid, 0, 1, 1, CHK_TU_END);
            d_tu_chunk_counts[tu]   = nchunks;
            d_states[tu].num_macros = lst.num_macros;
            d_states[tu].epoch      = lst.epoch;
            d_states[tu].err_code   = lst.err_code;
            if (d_p1_prof) {
                uint32_t dt_kclk = (uint32_t)((clock64() - t_tu0) >> 10);
                uint32_t old_mx = atomicMax(d_p1_prof + 0, dt_kclk);
                if (dt_kclk > old_mx) {
                    d_p1_prof[1]  = (uint32_t)root_fid;
                    d_p1_prof[2]  = (uint32_t)(t_gap >> 10);
                    d_p1_prof[3]  = (uint32_t)(t_def >> 10);
                    d_p1_prof[4]  = (uint32_t)(t_inc >> 10);
                    d_p1_prof[5]  = (uint32_t)(t_if >> 10);
                    d_p1_prof[6]  = n_dirs_vis;
                    d_p1_prof[7]  = n_gap_bytes;
                    d_p1_prof[8]  = nchunks;
                    d_p1_prof[9]  = n_if_dir;
                    d_p1_prof[10] = 0u;
                    d_p1_prof[11] = 0u;
                    d_p1_prof[12] = 0u;
                    d_p1_prof[13] = 0u;
                    d_p1_prof[14] = 0u;
                    d_p1_prof[15] = 0u;
                }
            }
        }
        __syncwarp();

        // 100% coalesced uint4 SMEM flush back to global d_states[tu] for Pass 2!
        {
            uint32_t nh16 = g_st.hash_cap >> 3;
            const uint4* src_h = (const uint4*)s_hash_head;
            uint4*       dst_h = (uint4*)g_st.hash_head;
            for (uint32_t i = lane; i < nh16; i += 32u) dst_h[i] = src_h[i];
            const uint4* src_b = (const uint4*)s_bloom;
            uint4*       dst_b = (uint4*)g_st.bloom;
            for (uint32_t i = lane; i < (PP_BLOOM_WORDS >> 2); i += 32u) dst_b[i] = src_b[i];
            if (use_sonce) {
                for (uint32_t i = lane; i < once_words; i += 32u) g_st.pragma_once[i] = s_once[i];
            }
        }
        __syncwarp();
    }
}

// Persistent work-stealing Pass 1 kernel (full fallback with computed #include & arbitrary #if expansion)

} // namespace

namespace pp {

void launch_pp_clone_template(uint32_t num_tus, const PpTuState* d_tmpl, const PpTuState* d_pch_states, const int8_t* d_tu_pch_id, PpTuState* d_states, uint32_t once_words, const uint32_t* d_tu_list, const uint32_t* d_tu_list_cnt) {
    if (num_tus == 0u) return;
    k_pp_clone_template<<<num_tus, 256>>>(d_tmpl, d_pch_states, d_tu_pch_id, d_states, num_tus, once_words, d_tu_list, d_tu_list_cnt);
}

void launch_pp_save_pch_states(uint32_t num_pchs, const PpTuState* d_src_states, PpTuState* d_pch_states, uint32_t once_words) {
    k_pp_save_pch_states<<<num_pchs, 256>>>(d_src_states, d_pch_states, num_pchs, once_words);
}

void launch_pp_skeleton_fast(uint32_t skel_workers, GpuVfs vfs, PpVfsShared sh, const TuDesc* d_tus, uint32_t num_tus, uint32_t* d_next_tu, PpTuState* d_states, char* d_scratch_all, uint32_t scratch_per_worker, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, PpChunk* d_chunks, uint32_t* d_tu_ccnt, uint32_t max_chunks_per_tu, const int8_t* d_tu_pch_id, uint32_t* d_p1_prof, PpP1HdrCache p1h, PpIfFbCache iffb, uint32_t once_words, uint32_t* d_fb_tus, uint32_t* d_num_fb, uint32_t* d_fb_diag, uint32_t* d_tu_inc_bits, uint32_t inc_words_per_tu) {
    static std::once_flag s_attr_once;
    std::call_once(s_attr_once, []() {
        cudaFuncSetAttribute(k_pp_skeleton_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    });
    k_pp_skeleton_fast<<<skel_workers, 32>>>(
        vfs, sh, d_tus, num_tus, d_next_tu, d_states, d_scratch_all, scratch_per_worker,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        d_chunks, d_tu_ccnt, max_chunks_per_tu, d_tu_pch_id, d_p1_prof,
        p1h, iffb, once_words, d_fb_tus, d_num_fb, d_fb_diag, d_tu_inc_bits, inc_words_per_tu);
}

} // namespace pp
