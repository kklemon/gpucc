#pragma once
#include "core/dev_utils.cuh"
#include <cstdint>

struct GpuPpCache {
    const char* cached_vfs_data = nullptr;
    uint32_t    cached_num_files = 0;
    uint32_t    cached_predefs_len = 0;

    // Pass 0 VFS-wide artifacts (built ONCE per process/VFS)
    uint32_t total_dirs = 0;
    uint32_t num_vfs_gaps = 0;
    uint32_t num_vmd_defs = 0;
    uint32_t tmpl_hash_cap = 0;
    uint32_t tmpl_once_words = 0;
    uint32_t tmpl_pp_len = 0;

    DevBuf dirs, fdir_s, fdir_e, fbase_nl, file_pure_guard, chunk_st, chunk_nl;
    DevBuf p0_vdfa, p0_vdfa_pre, p0_vnl, p0_vdcnt, p0_vdoff, p0_dir_keys, p0_owner_fid, p0_tmpl_fids, p0_reinc_tmpl;
    DevBuf gap_sub_cnt, gap_sub_off, vfs_subchunks;
    DevBuf gtile_cnt, gtile_off, gtile_desc, gtile_scan, gtile_pbal, ggap_meta;
    DevBuf gtile_ccnt, gtile_coff, gtile_cuts, gflat_cuts;
    DevBuf vmd_defs, vmd_params, vmd_text, vmd_nr_segs;
    DevBuf global_bloom, undef_bloom, mut_bloom, heavy_bloom, heavy_bloom2, sheavy_bloom;
    DevBuf predef_ids, if_bc;
    DevBuf tmpl_hash, tmpl_macros, tmpl_bloom, tmpl_once, tmpl_state, tmpl_pp_buf;

    // Persistent ftlc-style Pass-1 per-header macro-batch replay cache
    DevBuf p1_hdr_state, p1_hdr_meta, p1_hdr_acts, p1_hdr_deps, p1_hdr_bumps;
    uint32_t p1_hdr_acts_cap = 0;
    uint32_t p1_hdr_deps_cap = 0;

    // Persistent dep-verified per-directive #if fallback cache
    DevBuf if_fb_state, if_fb_meta, if_fb_deps, if_fb_bump;
    uint32_t if_fb_deps_cap = 0;
    DevBuf fb_tus;

    // Persistent Multi-PCH PpTuState snapshots
    uint32_t num_pch_states = 0;
    DevBuf pch_hash, pch_macros, pch_bloom, pch_once, pch_states;

    // Persistent cross-wave content-keyed 2-way header expansion cache
    DevBuf hcache_state, hcache_meta, hcache_deps, hcache_buf, hcache_bumps;
    uint32_t hcache_buckets  = 0;
    uint32_t hcache_deps_cap = 0;
    uint32_t hcache_buf_cap  = 0;
    bool     pphc_loaded_from_disk  = false;
    uint32_t pphc_loaded_hc_buf     = 0;
    uint32_t pphc_loaded_p1_acts    = 0;

    // Incremental Header-Suffix Pass-0 + p1_hdr + hcache Snapshot (keeps fid=1..N-1 across different fid=0 TUs!)
    bool     hdr_snap_valid      = false;
    uint32_t base_num_files      = 0;
    uint32_t base_predefs_len    = 0;
    uint32_t base_num_inc_dirs   = 0;
    uint32_t base_inc_bytes      = 0;
    uint32_t base_compile_flags  = 0;
    uint32_t base_hdr_data_off   = 0;
    uint32_t base_hdr_tail_len   = 0;
    uint32_t cur_hdr_data_off    = 0;
    uint32_t cur_hdr_fbase_nl1   = 0;
    uint32_t hdr_dir_start       = 0;
    uint32_t hdr_dir_end         = 0;
    uint32_t fid0_dir_base       = 0;
    uint32_t fid0_dir_cap        = 0;
    uint32_t base_vmd_cnts[4]    = {}; // [0]=defs, [1]=params, [2]=text, [3]=nr_segs
    uint32_t base_vmd_caps[4]    = {};
    uint32_t base_if_bc_used     = 0;
    uint32_t base_if_bc_cap      = 0;
    uint32_t base_total_vfs_sub  = 0;
    uint32_t base_vfs_sub_cap    = 0;
    int32_t  hc_hdr_off_bias     = 0;
    uint32_t hc_skip_fid0        = 0;
    DevBuf   hdr_files, hdr_predefs, hdr_inc_buf, hdr_block_hashes;
    DevBuf   hdr_gbloom, hdr_ubloom, hdr_hbloom, hdr_shbloom, inc_res;

    // Virtual filenames from #line N "filename" directives (reset per wave)
    DevBuf vfiles, vfile_text, vfile_bumps;

    // Reusable per-wave buffers
    DevBuf all_hash, all_macros, all_bloom, all_once, states;
    DevBuf skel_scr, raw_chunks, tu_ccnt, tu_coff, raw_flat_chunks;
    DevBuf split_cnt, split_off, giant_rids, tu_ccnt_final, tu_coff_final, flat_chunks;
    DevBuf tiles, miss_cids, dedup_ht, heavy_cids, uniq_cids, dup_cids, rem_cids;
    DevBuf cout_len, cout_off, stage_off, stage_buf, exp_scr, worker_out, exp_ccache, exp_cc_text;
    DevBuf tu_mcnt, tu_hcnt, tu_moff, tu_hoff, tu_hpos, tu_upos, sorted_cids;
    DevBuf cub_tmp, counters, p1_prof, fb_diag;

    // Last non-PCH wave metadata for cold-path diagnostic source-map resolution
    uint32_t last_num_tus = 0;
    uint32_t last_total_chunks = 0;
    uint32_t hcache_gen = 0;
    bool     last_heavy_hdrs = false;
    bool     stage_off_deferred_release = false;

    cudaEvent_t e0 = nullptr, e1 = nullptr;

    void init_events() {
        if (!e0) CUDA_CHECK(cudaEventCreate(&e0));
        if (!e1) CUDA_CHECK(cudaEventCreate(&e1));
    }

    void release_all() {
        cached_vfs_data = nullptr;
        dirs.release(); fdir_s.release(); fdir_e.release(); fbase_nl.release(); file_pure_guard.release();
        chunk_st.release(); chunk_nl.release();
        p0_vdfa.release(); p0_vdfa_pre.release(); p0_vnl.release(); p0_vdcnt.release(); p0_vdoff.release();
        p0_dir_keys.release(); p0_owner_fid.release(); p0_tmpl_fids.release(); p0_reinc_tmpl.release();
        gap_sub_cnt.release(); gap_sub_off.release(); vfs_subchunks.release();
        gtile_cnt.release(); gtile_off.release(); gtile_desc.release(); gtile_scan.release();
        gtile_pbal.release(); ggap_meta.release(); gtile_ccnt.release(); gtile_coff.release();
        gtile_cuts.release(); gflat_cuts.release();
        vmd_defs.release(); vmd_params.release(); vmd_text.release(); vmd_nr_segs.release();
        global_bloom.release(); undef_bloom.release(); mut_bloom.release();
        heavy_bloom.release(); heavy_bloom2.release(); sheavy_bloom.release();
        predef_ids.release(); if_bc.release();
        tmpl_hash.release(); tmpl_macros.release(); tmpl_bloom.release();
        tmpl_once.release(); tmpl_state.release(); tmpl_pp_buf.release();
        p1_hdr_state.release(); p1_hdr_meta.release(); p1_hdr_acts.release();
        p1_hdr_deps.release(); p1_hdr_bumps.release();
        if_fb_state.release(); if_fb_meta.release(); if_fb_deps.release();
        if_fb_bump.release(); fb_tus.release();
        num_pch_states = 0;
        pch_hash.release(); pch_macros.release(); pch_bloom.release();
        pch_once.release(); pch_states.release();
        hcache_state.release(); hcache_meta.release(); hcache_deps.release();
        hcache_buf.release(); hcache_bumps.release();
        hdr_snap_valid = false;
        hdr_files.release(); hdr_predefs.release(); hdr_inc_buf.release(); hdr_block_hashes.release();
        hdr_gbloom.release(); hdr_ubloom.release(); hdr_hbloom.release(); hdr_shbloom.release();
        inc_res.release();
        vfiles.release(); vfile_text.release(); vfile_bumps.release();
        all_hash.release(); all_macros.release(); all_bloom.release();
        all_once.release(); states.release();
        skel_scr.release(); raw_chunks.release(); tu_ccnt.release(); tu_coff.release();
        raw_flat_chunks.release(); split_cnt.release(); split_off.release(); giant_rids.release();
        tu_ccnt_final.release(); tu_coff_final.release(); flat_chunks.release();
        tiles.release(); miss_cids.release(); dedup_ht.release();
        heavy_cids.release(); uniq_cids.release(); dup_cids.release(); rem_cids.release();
        cout_len.release(); cout_off.release(); stage_off.release(); stage_buf.release();
        exp_scr.release(); worker_out.release(); exp_ccache.release(); exp_cc_text.release();
        tu_mcnt.release(); tu_hcnt.release(); tu_moff.release(); tu_hoff.release();
        tu_hpos.release(); tu_upos.release(); sorted_cids.release();
        cub_tmp.release(); counters.release(); p1_prof.release(); fb_diag.release();
        if (e0) { cudaEventDestroy(e0); e0 = nullptr; }
        if (e1) { cudaEventDestroy(e1); e1 = nullptr; }
    }
};
