#pragma once
#include "frontend/preprocess/pp_types.cuh"
#include <cstdint>

namespace pp {

// ---- Pass 0: VFS DFA, Directive Index, Macro Decode/Classify, If-Link & Bytecode Compile (pp_pass0.cu) ----
void launch_vfs_dfa_reduce(uint32_t vgrid64, const char* data, uint32_t n, uint64_t* chunk_trans, uint32_t* chunk_nl, uint32_t num_chunks);
void launch_vfs_dir_count(uint32_t vgrid64, const char* data, uint32_t n, const uint64_t* chunk_prefix, const uint32_t* chunk_nl_pre, uint32_t* dir_counts, uint8_t* chunk_st, uint32_t num_chunks);
void launch_vfs_dir_emit(uint32_t vgrid, const char* data, uint32_t n, const uint64_t* chunk_prefix, const uint32_t* chunk_nl_pre, const uint32_t* dir_counts, const uint32_t* dir_offsets, uint32_t num_chunks, VfsDirEntry* dirs, uint32_t* dir_keys);
void launch_vfs_map_file_dirs(uint32_t num_files, const VfsFileEntry* d_files, const uint32_t* d_dir_keys, uint32_t total_dirs, const uint32_t* d_chunk_nl_pre, const char* d_data, uint32_t* d_fdir_s, uint32_t* d_fdir_e, uint32_t* d_fbase_nl);
void launch_vfs_dir_owner(uint32_t total_dirs, const VfsFileEntry* d_files, uint32_t num_files, const uint32_t* d_dir_keys, int32_t* d_owner_fid);
void launch_vfs_predecode_dirs(uint32_t total_dirs, GpuVfs vfs, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, VfsMacroDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, VfsMacroParam* d_params, uint32_t* d_param_cnt, uint32_t max_params, char* d_text, uint32_t* d_text_cnt, uint32_t max_text, uint32_t* d_gbloom, uint32_t* d_ubloom);
void launch_vfs_parse_predefs(const char* d_predefs, uint32_t predefs_len, VfsMacroDef* d_defs, uint32_t* d_def_cnt, uint32_t max_defs, VfsMacroParam* d_params, uint32_t* d_param_cnt, uint32_t max_params, char* d_text, uint32_t* d_text_cnt, uint32_t max_text, uint32_t* d_gbloom, uint32_t* d_pids, uint32_t* d_num_pids, uint32_t max_pids);
void launch_vfs_classify_macros(uint32_t num_defs, VfsMacroDef* d_defs, const VfsMacroParam* d_params, const char* d_text, const uint32_t* d_gbloom, uint32_t* d_hbloom, VfsNrSeg* d_nr_segs, uint32_t* d_nr_cnt, uint32_t max_nr_segs, uint32_t* d_shbloom);
void launch_vfs_propagate_heavy_macros(uint32_t num_defs, const VfsMacroDef* d_defs, const char* d_text, const uint32_t* d_hbloom_in, uint32_t* d_hbloom_out);
void launch_vfs_classify_gaps(uint32_t total_dirs, GpuVfs vfs, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_gbloom, const uint32_t* d_hbloom);
void launch_vfs_link_if_and_guards(uint32_t num_files, GpuVfs vfs, VfsDirEntry* d_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_ubloom, uint8_t* d_pure_g);
void launch_vfs_mark_mutable_macros(uint32_t total_dirs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const VfsMacroDef* d_defs, const uint32_t* d_tmpl_fids, const PpTuState* d_tmpl_state, uint32_t* d_mut_bloom, uint32_t* d_reinc_tmpl);
void launch_vfs_mark_reinc_tmpl_macros(uint32_t total_dirs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const VfsMacroDef* d_defs, const uint32_t* d_reinc_tmpl, uint32_t* d_mut_bloom);
void launch_vfs_fold_tmpl_ifdefs(uint32_t total_dirs, GpuVfs vfs, PpVfsShared sh, const PpTuState* d_tmpl_state, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_tmpl_fids, const uint32_t* d_mut_bloom, uint32_t* d_if_list, uint32_t* d_num_ifs, uint32_t* d_folded_cnt);
void launch_vfs_compile_ifs(uint32_t num_ifs, GpuVfs vfs, VfsDirEntry* d_dirs, const uint32_t* d_if_list, IfBcInst* d_if_bc, uint32_t* d_bc_bump, uint32_t max_if_bc);

// ---- Incremental Header-Suffix Pass-0 Snapshot & Fast Rebase (pp_pass0.cu + pp_presplit.cu) ----
void launch_vfs_capture_hdr_snap(
    GpuVfs vfs, const VfsDirEntry* d_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e,
    const uint32_t* d_fbase_nl, uint32_t raw_total_dirs,
    VfsFileEntry* d_hdr_files, char* d_hdr_predefs, char* d_hdr_inc_buf, uint32_t inc_buf_cap,
    uint64_t* d_hdr_block_hashes, uint32_t* d_out_res);
void launch_vfs_inc_probe_and_scan_fid0(
    GpuVfs vfs, const VfsFileEntry* d_hdr_files, const char* d_hdr_predefs,
    const char* d_hdr_inc_buf, uint32_t base_inc_bytes,
    const uint64_t* d_hdr_block_hashes, uint32_t base_hdr_data_off, uint32_t base_hdr_tail_len,
    VfsDirEntry* d_dirs, uint32_t fid0_dir_base, uint32_t fid0_dir_cap,
    uint32_t* d_out_res);
void launch_vfs_inc_restore_blooms(
    const uint32_t* d_res, uint32_t fid0_dir_cap,
    uint32_t* d_gbloom, const uint32_t* d_hdr_gbloom,
    uint32_t* d_ubloom, const uint32_t* d_hdr_ubloom,
    uint32_t* d_hbloom, const uint32_t* d_hdr_hbloom,
    uint32_t* d_shbloom, const uint32_t* d_hdr_shbloom);
void launch_vfs_inc_process_fid0(
    GpuVfs vfs, VfsDirEntry* d_dirs, int32_t* d_owner_fid,
    uint32_t* d_fdir_s, uint32_t* d_fdir_e, uint32_t* d_fbase_nl, uint8_t* d_pure_g,
    uint32_t* d_p1_hdr_state, uint32_t* d_if_fb_state,
    uint32_t fid0_dir_base, uint32_t fid0_dir_cap, const uint32_t* d_res,
    VfsMacroDef* d_defs, uint32_t max_defs,
    VfsMacroParam* d_params, uint32_t max_params,
    char* d_text, uint32_t max_text,
    VfsNrSeg* d_nr_segs, uint32_t max_nr_segs,
    IfBcInst* d_if_bc, uint32_t max_if_bc,
    uint32_t* d_gbloom, uint32_t* d_ubloom, uint32_t* d_hbloom, uint32_t* d_shbloom,
    uint32_t base_num_defs, uint32_t* d_cnts, uint32_t* d_abort_flag);
void launch_vfs_inc_rebase_headers(
    VfsDirEntry* d_dirs, uint32_t hdr_dir_start, uint32_t hdr_dir_end,
    uint32_t* d_fbase_nl, uint32_t num_files,
    VfsSubChunk* d_vsub, uint32_t base_total_vfs_sub,
    IfBcInst* d_if_bc, uint32_t base_if_bc_used,
    PpP1Act* d_p1_acts, const uint32_t* d_p1_bumps, uint32_t p1_acts_cap,
    const uint32_t* d_res, uint32_t fid0_dir_cap,
    uint32_t prev_hdr_data_off, uint32_t prev_hdr_fbase_nl1);
void launch_vfs_inc_presplit_fid0(
    GpuVfs vfs, const VfsDirEntry* d_dirs, const uint32_t* d_hbloom,
    uint32_t fid0_dir_base, uint32_t fid0_dir_cap, const uint32_t* d_res, uint32_t total_dirs, uint32_t norm_tgt,
    uint32_t* d_gap_sub_cnt, uint32_t* d_gap_sub_off,
    VfsSubChunk* d_vsub, uint32_t base_total_vfs_sub, uint32_t vsub_cap,
    uint32_t* d_abort_flag);

// ---- Pass 0 Static Gap Pre-Splitting (pp_presplit.cu) ----
void launch_vfs_presplit_small_count(uint32_t num_vfs_gaps, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint32_t* d_hbloom, uint32_t total_dirs, uint32_t norm_tgt, uint32_t* d_gcnt, uint32_t* d_ggid, uint32_t* d_ngiants);
void launch_vfs_presplit_small_emit(uint32_t num_vfs_gaps, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint32_t* d_hbloom, uint32_t total_dirs, uint32_t norm_tgt, const uint32_t* d_goff, VfsSubChunk* d_vsub);
void launch_vfs_giant_count_tiles(uint32_t num_vfs_giants, GpuVfs vfs, const VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_chunk_st, uint32_t total_dirs, const uint32_t* d_ggid, uint32_t* d_gt_cnt, GiantGapMeta* d_gg_meta);
void launch_vfs_giant_build_tiles(uint32_t num_vfs_giants, const uint32_t* d_ggid, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const GiantGapMeta* d_gg_meta, GiantTileDesc* d_gt_desc);
void launch_vfs_giant_tile_scan(uint32_t total_gtiles, const char* d_data, const uint8_t* d_chunk_st, const uint32_t* d_gbloom, const uint32_t* d_hbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, GiantTileScan* d_gt_scan);
void launch_vfs_giant_reduce(uint32_t num_vfs_giants, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const GiantTileScan* d_gt_scan, uint32_t norm_tgt, GiantGapMeta* d_gg_meta, int* d_gt_pbal);
void launch_vfs_giant_tile_split(uint32_t total_gtiles, const char* d_data, const uint8_t* d_chunk_st, const uint32_t* d_hbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, const int* d_gt_pbal, uint32_t* d_gt_ccnt, uint32_t* d_gt_cuts);
void launch_vfs_giant_compact_cuts(uint32_t total_gtiles, const uint32_t* d_gt_ccnt, const uint32_t* d_gt_coff, const uint32_t* d_gt_cuts, uint32_t* d_gflat);
void launch_vfs_giant_fill_gap_cnt(uint32_t num_vfs_giants, const uint32_t* d_ggid, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const uint32_t* d_gt_coff, uint32_t* d_gcnt);
void launch_vfs_giant_tile_emit(uint32_t total_gtiles, const char* d_data, const uint32_t* d_vnl_pre, const uint32_t* d_gbloom, const GiantTileDesc* d_gt_desc, const GiantGapMeta* d_gg_meta, const uint32_t* d_gt_cnt, const uint32_t* d_gt_off, const uint32_t* d_gt_ccnt, const uint32_t* d_gt_coff, const uint32_t* d_gflat, const uint32_t* d_goff, VfsSubChunk* d_vsub);

// ---- Pass 1 Fast Skeleton & Template/PCH Clone (pp_pass1_fast.cu — isolated ~30KB SASS!) ----
void launch_pp_clone_template(uint32_t num_tus, const PpTuState* d_tmpl, const PpTuState* d_pch_states, const int8_t* d_tu_pch_id, PpTuState* d_states, uint32_t once_words, const uint32_t* d_tu_list = nullptr, const uint32_t* d_tu_list_cnt = nullptr);
void launch_pp_save_pch_states(uint32_t num_pchs, const PpTuState* d_src_states, PpTuState* d_pch_states, uint32_t once_words);
void launch_pp_skeleton_fast(uint32_t skel_workers, GpuVfs vfs, PpVfsShared sh, const TuDesc* d_tus, uint32_t num_tus, uint32_t* d_next_tu, PpTuState* d_states, char* d_scratch_all, uint32_t scratch_per_worker, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, PpChunk* d_chunks, uint32_t* d_tu_ccnt, uint32_t max_chunks_per_tu, const int8_t* d_tu_pch_id, uint32_t* d_p1_prof, PpP1HdrCache p1h, PpIfFbCache iffb, uint32_t once_words, uint32_t* d_fb_tus, uint32_t* d_num_fb, uint32_t* d_fb_diag, uint32_t* d_tu_inc_bits = nullptr, uint32_t inc_words_per_tu = 0u);

// ---- Pass 1 Full Fallback + Template Build + Template #if Fold (pp_pass1_fallback.cu) ----
void launch_pp_build_template(GpuVfs vfs, PpVfsShared sh, PpTuState* d_tmpl_state, char* d_scr, uint32_t scr_sz, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, const uint32_t* d_pids, uint32_t num_predefs, PpChunk* d_tmpl_chunks, uint32_t max_tmpl_chunks, uint32_t* d_tmpl_nchunks, uint32_t* d_tmpl_fids);
void launch_vfs_fold_tmpl_ifs(uint32_t fw, GpuVfs vfs, PpVfsShared sh, const PpTuState* d_tmpl_state, VfsDirEntry* d_dirs, const int32_t* d_owner_fid, const uint32_t* d_fbase_nl, const uint32_t* d_gbloom, const uint32_t* d_mut_bloom, const uint32_t* d_if_list, uint32_t num_ifs, uint32_t* d_next_if, char* d_scr_all, uint32_t scr_per_worker, uint32_t* d_folded_cnt);
void launch_pp_skeleton(uint32_t workers, GpuVfs vfs, PpVfsShared sh, const TuDesc* d_tus, uint32_t num_tus, uint32_t* d_next_tu, PpTuState* d_states, char* d_scratch_all, uint32_t scratch_per_worker, const VfsDirEntry* d_dirs, uint32_t total_dirs, const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl, const uint8_t* d_pure_g, PpChunk* d_chunks, uint32_t* d_tu_ccnt, uint32_t max_chunks_per_tu, const int8_t* d_tu_pch_id, uint32_t* d_p1_prof, PpP1HdrCache p1h, uint32_t once_words, PpIfFbCache iffb, const uint32_t* d_tu_list = nullptr, const uint32_t* d_tu_list_cnt = nullptr, uint32_t* d_tu_inc_bits = nullptr, uint32_t inc_words_per_tu = 0u);

// ---- Pass 1.5 + Pass 2: Chunk Compact, Fast Resolve, Dedup, Expand, Gather (pp_pass2.cu) ----
void launch_pp_compact_chunks(uint32_t num_tus, const PpChunk* d_raw_chunks, const uint32_t* d_tu_counts, const uint32_t* d_tu_offsets, uint32_t max_chunks_per_tu, PpChunk* d_flat_chunks);
void launch_pp_presplit_count(uint32_t raw_total, const PpChunk* d_raw_flat, const uint32_t* d_gap_sub_cnt, uint32_t num_vfs_gaps, uint32_t* d_split_cnt);
void launch_pp_presplit_emit(uint32_t raw_total, const PpChunk* d_raw_flat, const uint32_t* d_gap_sub_off, const uint32_t* d_gap_sub_cnt, const VfsSubChunk* d_vsub, uint32_t num_vfs_gaps, const uint32_t* d_split_off, PpChunk* d_out_chunks);
void launch_pp_remap_tu_chunks(uint32_t num_tus, const uint32_t* d_tu_coff_raw, const uint32_t* d_split_off, uint32_t* d_tu_coff_final, uint32_t* d_tu_ccnt_final);
void launch_pp_build_tiles(uint32_t num_tus, const uint32_t* d_tu_coff, const uint32_t* d_tu_ccnt, PpTile* d_tiles, uint32_t* d_num_tiles);
void launch_pp_fast_resolve(uint32_t wblocks, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const PpTile* d_tiles, uint32_t num_tiles, const uint32_t* d_num_tiles, uint32_t* d_next_tile, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_miss_cids, uint32_t* d_num_misses, uint32_t* d_hcache_stats);
void launch_pp_count_tu_misses(uint32_t tot_m, const PpChunk* d_chunks, const uint32_t* d_h, uint32_t n_h, const uint32_t* d_u, uint32_t n_u, const uint32_t* d_e, uint32_t n_e, uint32_t* d_hcnt, uint32_t* d_ucnt);
void launch_pp_scatter_tu_misses(uint32_t tot_m, const PpChunk* d_chunks, const uint32_t* d_h, uint32_t n_h, const uint32_t* d_u, uint32_t n_u, const uint32_t* d_e, uint32_t n_e, const uint32_t* d_hoff, const uint32_t* d_uoff, uint32_t* d_hpos, uint32_t* d_upos, uint32_t* d_scid);
void launch_pp_expand_misses(uint32_t workers, GpuVfs vfs, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const uint32_t* d_miss_cids, uint32_t num_misses, uint32_t* d_next_miss, char* d_exp_scr, uint32_t exp_scratch_sz, char* d_wout, uint32_t worker_out_cap, char* d_stage_buf, uint64_t* d_stage_bump, uint64_t stage_cap, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_hcache_stats, PpCallCache* d_cc = nullptr, char* d_cct = nullptr);
void launch_pp_dedup_misses(uint32_t num_misses, const char* d_vfs_data, const uint32_t* d_sheavy_bloom, const PpChunk* d_chunks, const uint32_t* d_miss_cids, uint32_t* d_dht, uint32_t* d_heavy, uint32_t* d_nheavy, uint32_t* d_uniq, uint32_t* d_nuniq, uint32_t* d_dup, uint32_t* d_ndup);
void launch_pp_recheck_dups(uint32_t n_dup, PpVfsShared sh, PpHdrCacheDev hc, const PpTuState* d_states, const PpChunk* d_chunks, const uint32_t* d_dup_cids, uint32_t* d_cout_len, uint64_t* d_stage_off, uint32_t* d_rem_cids, uint32_t* d_rem_cnt, uint32_t* d_hcache_stats);
void launch_pp_gather_chunks(uint32_t grid, const char* d_vfs_data, const char* d_tmpl_pp, const char* d_hcache_buf, const char* d_stage_buf, const PpChunk* d_chunks, const uint32_t* d_cout_len, const uint32_t* d_cout_off, const uint64_t* d_stage_off, uint32_t total_chunks, char* d_out_src);
void launch_pp_fill_tu_offsets(uint32_t num_tus, const uint32_t* d_tu_coff, const uint32_t* d_tu_ccnt, const uint32_t* d_cout_off, TuDesc* d_tus);

} // namespace pp
