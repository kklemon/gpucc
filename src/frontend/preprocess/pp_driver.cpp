#include "frontend/preprocess/preprocess.hpp"
#include "frontend/preprocess/pp_cache.hpp"
#include "frontend/preprocess/pp_stages.hpp"
#include "core/gpu_primitives.hpp"
#include "driver/experiments_i.hpp"
#include "driver/startup_trace.hpp"
#include "host/vfs/persistent_cache.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

static void pp_init_cuda_mempool() {
    static bool inited = false;
    if (inited) return;
    inited = true;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool) {
        uint64_t thresh = UINT64_MAX;
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &thresh);
    }
}

template <typename T>
static T* pp_ensure_pooled(DevBuf& b, size_t count) {
    pp_init_cuda_mempool();
    size_t bytes = count * sizeof(T);
    if (bytes == 0) bytes = 16;
    if (bytes > b.cap) {
        if (b.ptr) CUDA_CHECK(cudaFreeAsync(b.ptr, 0));
        CUDA_CHECK(cudaMallocAsync(&b.ptr, bytes, 0));
        b.cap = bytes;
    }
    return (T*)b.ptr;
}

static void pp_release_pooled(DevBuf& b) {
    if (b.ptr) {
        cudaFreeAsync(b.ptr, 0);
        b.ptr = nullptr;
        b.cap = 0;
    }
}

GpuPpCache g_pp_cache;
uint32_t   g_pp_max_seen_tus = 0;
DevBuf     g_pp_tu_inc_bits;
std::vector<uint32_t> g_pp_tmpl_fids_host;
std::vector<uint64_t> g_pp_obs_stage_off;

// Helper to build the device PpVfsShared descriptor from GpuPpCache
PpVfsShared make_vfs_shared(const GpuPpCache& C, const GpuDiagArena* diag = nullptr, uint32_t compile_flags = 0) {
    return PpVfsShared{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        (const char*)C.tmpl_pp_buf.ptr,
        C.tmpl_pp_len,
        (const IfBcInst*)C.if_bc.ptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr,
        (PpVFileEntry*)C.vfiles.ptr,
        (char*)C.vfile_text.ptr,
        (uint32_t*)C.vfile_bumps.ptr,
        4096u,
        65536u,
        diag ? *diag : GpuDiagArena{},
        compile_flags
    };
}

PpP1HdrCache make_p1_hdr_cache(const GpuPpCache& C) {
    return PpP1HdrCache{
        (uint32_t*)C.p1_hdr_state.ptr,
        (PpP1HdrMeta*)C.p1_hdr_meta.ptr,
        (PpP1Act*)C.p1_hdr_acts.ptr,
        (HdrCacheDep*)C.p1_hdr_deps.ptr,
        (uint32_t*)C.p1_hdr_bumps.ptr,
        C.p1_hdr_acts_cap,
        C.p1_hdr_deps_cap
    };
}

PpIfFbCache make_if_fb_cache(const GpuPpCache& C) {
    return PpIfFbCache{
        (uint32_t*)C.if_fb_state.ptr,
        (PpIfFbMeta*)C.if_fb_meta.ptr,
        (HdrCacheDep*)C.if_fb_deps.ptr,
        (uint32_t*)C.if_fb_bump.ptr,
        C.if_fb_deps_cap,
        (const uint32_t*)C.global_bloom.ptr
    };
}

void init_wave_tu_states(
    GpuPpCache& C, uint32_t num_tus,
    uint32_t hash_cap_per_tu, uint32_t max_macros_per_tu, uint32_t once_words,
    PpTuState*& out_d_states)
{
    uint16_t*   d_all_hash   = pp_ensure_pooled<uint16_t>(C.all_hash, (size_t)num_tus * hash_cap_per_tu);
    PpMacroVer* d_all_macros = pp_ensure_pooled<PpMacroVer>(C.all_macros, (size_t)num_tus * max_macros_per_tu);
    uint32_t*   d_all_bloom  = C.all_bloom.ensure<uint32_t>((size_t)num_tus * PP_BLOOM_WORDS);
    uint32_t*   d_all_once   = C.all_once.ensure<uint32_t>((size_t)num_tus * once_words);
    out_d_states             = C.states.ensure<PpTuState>(num_tus);

    std::vector<PpTuState> h_states(num_tus);
    for (uint32_t t = 0; t < num_tus; t++) {
        PpTuState& s = h_states[t];
        memset(&s, 0, sizeof(s));
        s.hash_head   = d_all_hash   + (size_t)t * hash_cap_per_tu;
        s.hash_cap    = hash_cap_per_tu;
        s.macros      = d_all_macros + (size_t)t * max_macros_per_tu;
        s.max_macros  = max_macros_per_tu;
        s.bloom       = d_all_bloom  + (size_t)t * PP_BLOOM_WORDS;
        s.pragma_once = d_all_once   + (size_t)t * once_words;
    }
    CUDA_CHECK(cudaMemcpy(out_d_states, h_states.data(), sizeof(PpTuState) * num_tus, cudaMemcpyHostToDevice));
}

void save_pch_tu_states(
    GpuPpCache& C, const PpTuState* d_states, uint32_t num_pchs,
    uint32_t hash_cap_per_tu, uint32_t max_macros_per_tu, uint32_t once_words)
{
    uint16_t*   dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_pchs * hash_cap_per_tu);
    PpMacroVer* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_pchs * max_macros_per_tu);
    uint32_t*   dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    uint32_t*   dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_pchs * once_words);
    PpTuState*  dp_states = C.pch_states.ensure<PpTuState>(num_pchs);
    std::vector<PpTuState> hp_st(num_pchs);
    for (uint32_t k = 0; k < num_pchs; k++) {
        memset(&hp_st[k], 0, sizeof(PpTuState));
        hp_st[k].hash_head   = dp_hash   + (size_t)k * hash_cap_per_tu;
        hp_st[k].hash_cap    = hash_cap_per_tu;
        hp_st[k].macros      = dp_macros + (size_t)k * max_macros_per_tu;
        hp_st[k].max_macros  = max_macros_per_tu;
        hp_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
        hp_st[k].pragma_once = dp_once   + (size_t)k * once_words;
    }
    CUDA_CHECK(cudaMemcpy(dp_states, hp_st.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice));
    pp::launch_pp_save_pch_states(num_pchs, d_states, dp_states, once_words);
    C.num_pch_states = num_pchs;
}

// ---- Pass 0 Sub-Stage 1: VFS DFA + Directive Indexing ----
void run_pass0_dfa_and_dirs(
    GpuPpCache& C, const GpuVfs& vfs, uint32_t spare_fid0_dirs,
    uint32_t& out_raw_total_dirs,
    uint32_t*& d_vnl_pre, uint8_t*& d_chunk_st,
    VfsDirEntry*& d_dirs, uint32_t*& d_fdir_s, uint32_t*& d_fdir_e,
    uint32_t*& d_fbase_nl, uint8_t*& d_pure_g, int32_t*& d_owner_fid)
{
    uint32_t vn = vfs.data_size;
    uint32_t vchunks = (vn + VFS_DFA_CHUNK - 1) / VFS_DFA_CHUNK;
    if (vchunks < 1) vchunks = 1;

    uint64_t* d_vdfa     = C.p0_vdfa.ensure<uint64_t>(vchunks);
    uint64_t* d_vdfa_pre = C.p0_vdfa_pre.ensure<uint64_t>(vchunks);
    uint32_t* d_vnl      = C.p0_vnl.ensure<uint32_t>(vchunks + 1);
    uint32_t* d_vdcnt    = C.p0_vdcnt.ensure<uint32_t>(vchunks + 1);
    uint32_t* d_vdoff    = C.p0_vdoff.ensure<uint32_t>(vchunks + 1);
    d_vnl_pre  = C.chunk_nl.ensure<uint32_t>(vchunks + 1);
    d_chunk_st = C.chunk_st.ensure<uint8_t>(vchunks + 1);
    CUDA_CHECK(cudaMemsetAsync(d_vnl + vchunks, 0, sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_vdcnt + vchunks, 0, sizeof(uint32_t), 0));

    uint32_t vgrid64 = (vchunks + 63u) / 64u;
    uint32_t vgrid   = (vchunks + 255u) / 256u;
    pp::launch_vfs_dfa_reduce(vgrid64, vfs.d_data, vn, d_vdfa, d_vnl, vchunks);

    size_t tb1 = 0, tb2 = 0;
    gpu_prim::dfa_exclusive_scan(nullptr, tb1, d_vdfa, d_vdfa_pre, vchunks);
    gpu_prim::exclusive_sum_u32(nullptr, tb2, d_vnl, d_vnl_pre, vchunks + 1);
    void* d_vtmp = C.cub_tmp.ensure<uint8_t>((tb1 > tb2 ? tb1 : tb2) + 16);
    gpu_prim::dfa_exclusive_scan(d_vtmp, tb1, d_vdfa, d_vdfa_pre, vchunks);
    gpu_prim::exclusive_sum_u32(d_vtmp, tb2, d_vnl, d_vnl_pre, vchunks + 1);

    pp::launch_vfs_dir_count(vgrid64, vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_chunk_st, vchunks);
    gpu_prim::exclusive_sum_u32(d_vtmp, tb2, d_vdcnt, d_vdoff, vchunks + 1);
    uint32_t raw_total_dirs = 0;
    CUDA_CHECK(cudaMemcpy(&raw_total_dirs, d_vdoff + vchunks, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    out_raw_total_dirs = raw_total_dirs;
    uint32_t alloc_total_dirs = raw_total_dirs + spare_fid0_dirs;
    C.total_dirs = alloc_total_dirs;

    d_dirs     = C.dirs.ensure<VfsDirEntry>(alloc_total_dirs + 1);
    d_fdir_s   = C.fdir_s.ensure<uint32_t>(vfs.num_files + 1);
    d_fdir_e   = C.fdir_e.ensure<uint32_t>(vfs.num_files + 1);
    d_fbase_nl = C.fbase_nl.ensure<uint32_t>(vfs.num_files + 1);
    d_pure_g   = C.file_pure_guard.ensure<uint8_t>(vfs.num_files + 1);

    uint32_t* d_dir_keys = C.p0_dir_keys.ensure<uint32_t>(raw_total_dirs + 1);
    d_owner_fid          = C.p0_owner_fid.ensure<int32_t>(alloc_total_dirs + 1);
    CUDA_CHECK(cudaMemsetAsync(d_owner_fid, 0xFF, sizeof(int32_t) * (alloc_total_dirs + 1), 0));
    if (spare_fid0_dirs > 0u) {
        CUDA_CHECK(cudaMemsetAsync(d_dirs + raw_total_dirs, 0, sizeof(VfsDirEntry) * (spare_fid0_dirs + 1u), 0));
    }

    pp::launch_vfs_dir_emit(vgrid, vfs.d_data, vn, d_vdfa_pre, d_vnl_pre, d_vdcnt, d_vdoff, vchunks, d_dirs, d_dir_keys);
    pp::launch_vfs_map_file_dirs(vfs.num_files, vfs.d_files, d_dir_keys, raw_total_dirs, d_vnl_pre, vfs.d_data,
                                 d_fdir_s, d_fdir_e, d_fbase_nl);
    if (raw_total_dirs > 0) {
        pp::launch_vfs_dir_owner(raw_total_dirs, vfs.d_files, vfs.num_files, d_dir_keys, d_owner_fid);
    }
}

// ---- Pass 0 Sub-Stage 2: Predecode Macros, Parse Predefs & Classify Heavy Macros ----
void run_pass0_decode_and_classify_macros(
    GpuPpCache& C, const GpuVfs& vfs, uint32_t raw_total_dirs,
    VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    uint32_t* d_cnts, uint32_t& out_num_predefs,
    bool tr0, cudaEvent_t p0e2, cudaEvent_t p0c0)
{
    uint32_t total_dirs = raw_total_dirs;
    uint32_t max_defs   = total_dirs + 2048u;
    uint32_t max_params = max_defs * 2u + 4096u;
    uint32_t max_text   = vfs.data_size + vfs.predefs_len + 65536u;
    if (max_text < 4 * 1024 * 1024u) max_text = 4 * 1024 * 1024u;

    VfsMacroDef*   d_defs    = C.vmd_defs.ensure<VfsMacroDef>(max_defs);
    VfsMacroParam* d_params  = C.vmd_params.ensure<VfsMacroParam>(max_params);
    char*          d_text    = C.vmd_text.ensure<char>(max_text + 16u);
    uint32_t*      d_gbloom  = C.global_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
    uint32_t*      d_ubloom  = C.undef_bloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
    uint32_t*      d_hbloom  = C.heavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_shbloom = C.sheavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    uint32_t*      d_pids    = C.predef_ids.ensure<uint32_t>(2048);

    CUDA_CHECK(cudaMemsetAsync(d_gbloom,  0, PP_GBLOOM_WORDS * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_ubloom,  0, PP_UBLOOM_WORDS * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_hbloom,  0, PP_HBLOOM_WORDS * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_shbloom, 0, PP_HBLOOM_WORDS * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_cnts,    0, 16 * sizeof(uint32_t), 0));

    if (total_dirs > 0) {
        pp::launch_vfs_predecode_dirs(
            total_dirs, vfs, d_dirs, d_owner_fid,
            d_defs, d_cnts + 0, max_defs,
            d_params, d_cnts + 1, max_params,
            d_text, d_cnts + 2, max_text,
            d_gbloom, d_ubloom);
    }

    pp::launch_vfs_parse_predefs(
        vfs.d_predefs, vfs.predefs_len,
        d_defs, d_cnts + 0, max_defs,
        d_params, d_cnts + 1, max_params,
        d_text, d_cnts + 2, max_text,
        d_gbloom, d_pids, d_cnts + 3, 2048);

    uint32_t h_cnts[4] = {};
    CUDA_CHECK(cudaMemcpy(h_cnts, d_cnts, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
    if (tr0) cudaEventRecord(p0e2);
    C.num_vmd_defs = h_cnts[0];
    out_num_predefs = h_cnts[3];
    C.base_vmd_cnts[0] = h_cnts[0];
    C.base_vmd_cnts[1] = h_cnts[1];
    C.base_vmd_cnts[2] = h_cnts[2];
    C.base_vmd_cnts[3] = 0u;
    C.base_vmd_caps[0] = max_defs;
    C.base_vmd_caps[1] = max_params;
    C.base_vmd_caps[2] = max_text;
    C.base_vmd_caps[3] = 0u;

    if (C.num_vmd_defs > 0) {
        uint32_t max_nr_segs = C.num_vmd_defs * 4u + 4096u;
        VfsNrSeg* d_nr_segs = C.vmd_nr_segs.ensure<VfsNrSeg>(max_nr_segs);
        C.base_vmd_caps[3] = max_nr_segs;
        CUDA_CHECK(cudaMemsetAsync(d_cnts + 5, 0, sizeof(uint32_t), 0));
        pp::launch_vfs_classify_macros(
            C.num_vmd_defs, d_defs, d_params, d_text, d_gbloom, d_hbloom,
            d_nr_segs, d_cnts + 5, max_nr_segs, d_shbloom);
        CUDA_CHECK(cudaMemcpy(&C.base_vmd_cnts[3], d_cnts + 5, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // Propagate super-heavy & heavy Bloom filters 4 hops
        uint32_t* d_hbloom2 = C.heavy_bloom2.ensure<uint32_t>(PP_HBLOOM_WORDS);
        for (int pass = 0; pass < 2; pass++) {
            uint32_t* target = (pass == 0) ? d_shbloom : d_hbloom;
            for (int hop = 0; hop < 2; hop++) {
                CUDA_CHECK(cudaMemcpyAsync(d_hbloom2, target, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));
                pp::launch_vfs_propagate_heavy_macros(C.num_vmd_defs, d_defs, d_text, target, d_hbloom2);
                CUDA_CHECK(cudaMemcpyAsync(target, d_hbloom2, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));
                pp::launch_vfs_propagate_heavy_macros(C.num_vmd_defs, d_defs, d_text, d_hbloom2, target);
            }
        }
    }
    if (tr0) cudaEventRecord(p0c0);
}

// ---- Pass 0 Sub-Stage 3: Classify & Pre-Split Static VFS Gaps ----
void run_pass0_presplit_gaps(
    GpuPpCache& C, const GpuVfs& vfs, bool heavy_hdrs, uint32_t raw_total_dirs, uint32_t spare_vsub,
    VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    const uint32_t* d_fdir_s, const uint32_t* d_fdir_e, const uint32_t* d_fbase_nl,
    const uint32_t* d_vnl_pre, const uint8_t* d_chunk_st, uint32_t* d_cnts,
    bool tr0, cudaEvent_t p0c[5])
{
    uint32_t total_dirs = C.total_dirs;
    const uint32_t* d_gbloom = (const uint32_t*)C.global_bloom.ptr;
    const uint32_t* d_hbloom = (const uint32_t*)C.heavy_bloom.ptr;

    if (raw_total_dirs > 0) {
        pp::launch_vfs_classify_gaps(raw_total_dirs, vfs, d_dirs, d_owner_fid, d_fdir_s, d_gbloom, d_hbloom);
    }
    if (tr0) cudaEventRecord(p0c[1]);

    uint32_t num_vfs_gaps = total_dirs + vfs.num_files;
    C.num_vfs_gaps = num_vfs_gaps;
    if (num_vfs_gaps == 0) {
        if (tr0) { cudaEventRecord(p0c[2]); cudaEventRecord(p0c[3]); cudaEventRecord(p0c[4]); }
        return;
    }

    uint32_t norm_tgt = heavy_hdrs ? 1024u : 512u;
    uint32_t* d_gcnt = C.gap_sub_cnt.ensure<uint32_t>(num_vfs_gaps + 1);
    uint32_t* d_goff = C.gap_sub_off.ensure<uint32_t>(num_vfs_gaps + 1);
    uint32_t* d_ggid = C.giant_rids.ensure<uint32_t>(num_vfs_gaps + 1);
    CUDA_CHECK(cudaMemsetAsync(d_gcnt + num_vfs_gaps, 0, sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_cnts + 6, 0, sizeof(uint32_t), 0));

    pp::launch_vfs_presplit_small_count(
        num_vfs_gaps, vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
        total_dirs, norm_tgt, d_gcnt, d_ggid, d_cnts + 6);
    uint32_t num_vfs_giants = 0;
    CUDA_CHECK(cudaMemcpy(&num_vfs_giants, d_cnts + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (tr0) cudaEventRecord(p0c[2]);

    uint32_t total_gtiles = 0;
    uint32_t*      d_gt_cnt  = nullptr;
    uint32_t*      d_gt_off  = nullptr;
    GiantGapMeta*  d_gg_meta = nullptr;
    GiantTileDesc* d_gt_desc = nullptr;
    uint32_t*      d_gt_ccnt = nullptr;
    uint32_t*      d_gt_coff = nullptr;
    uint32_t*      d_gflat   = nullptr;
    if (num_vfs_giants > 0) {
        d_gt_cnt  = C.gtile_cnt.ensure<uint32_t>(num_vfs_giants + 1);
        d_gt_off  = C.gtile_off.ensure<uint32_t>(num_vfs_giants + 1);
        d_gg_meta = C.ggap_meta.ensure<GiantGapMeta>(num_vfs_giants);
        CUDA_CHECK(cudaMemset(d_gt_cnt + num_vfs_giants, 0, sizeof(uint32_t)));

        pp::launch_vfs_giant_count_tiles(
            num_vfs_giants, vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_chunk_st,
            total_dirs, d_ggid, d_gt_cnt, d_gg_meta);
        gpu_prim::exclusive_sum(C.cub_tmp, d_gt_cnt, d_gt_off, num_vfs_giants + 1);
        CUDA_CHECK(cudaMemcpy(&total_gtiles, d_gt_off + num_vfs_giants, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        d_gt_desc = C.gtile_desc.ensure<GiantTileDesc>(total_gtiles + 1);
        GiantTileScan* d_gt_scan = C.gtile_scan.ensure<GiantTileScan>(total_gtiles + 1);
        int*           d_gt_pbal = C.gtile_pbal.ensure<int>(total_gtiles + 1);
        d_gt_ccnt = C.gtile_ccnt.ensure<uint32_t>(total_gtiles + 1);
        d_gt_coff = C.gtile_coff.ensure<uint32_t>(total_gtiles + 1);
        uint32_t* d_gt_cuts = C.gtile_cuts.ensure<uint32_t>((size_t)total_gtiles * PP_MAX_TILE_CUTS + 16);
        CUDA_CHECK(cudaMemset(d_gt_ccnt + total_gtiles, 0, sizeof(uint32_t)));

        pp::launch_vfs_giant_build_tiles(num_vfs_giants, d_ggid, d_gt_cnt, d_gt_off, d_gg_meta, d_gt_desc);
        pp::launch_vfs_giant_tile_scan(total_gtiles, vfs.d_data, d_chunk_st, d_gbloom, d_hbloom, d_gt_desc, d_gg_meta, d_gt_scan);
        pp::launch_vfs_giant_reduce(num_vfs_giants, d_gt_cnt, d_gt_off, d_gt_scan, norm_tgt, d_gg_meta, d_gt_pbal);
        pp::launch_vfs_giant_tile_split(total_gtiles, vfs.d_data, d_chunk_st, d_hbloom, d_gt_desc, d_gg_meta, d_gt_pbal, d_gt_ccnt, d_gt_cuts);

        gpu_prim::exclusive_sum(C.cub_tmp, d_gt_ccnt, d_gt_coff, total_gtiles + 1);
        uint32_t total_gcuts = 0;
        CUDA_CHECK(cudaMemcpy(&total_gcuts, d_gt_coff + total_gtiles, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        d_gflat = C.gflat_cuts.ensure<uint32_t>(total_gcuts + 1);
        pp::launch_vfs_giant_compact_cuts(total_gtiles, d_gt_ccnt, d_gt_coff, d_gt_cuts, d_gflat);
        pp::launch_vfs_giant_fill_gap_cnt(num_vfs_giants, d_ggid, d_gt_cnt, d_gt_off, d_gt_coff, d_gcnt);
    }
    if (tr0) cudaEventRecord(p0c[3]);

    gpu_prim::exclusive_sum(C.cub_tmp, d_gcnt, d_goff, num_vfs_gaps + 1);
    uint32_t total_vfs_sub = 0;
    CUDA_CHECK(cudaMemcpy(&total_vfs_sub, d_goff + num_vfs_gaps, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.base_total_vfs_sub = total_vfs_sub;
    C.base_vfs_sub_cap   = total_vfs_sub + spare_vsub + 1u;
    VfsSubChunk* d_vsub = C.vfs_subchunks.ensure<VfsSubChunk>(C.base_vfs_sub_cap);
    pp::launch_vfs_presplit_small_emit(
        num_vfs_gaps, vfs, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl, d_hbloom,
        total_dirs, norm_tgt, d_goff, d_vsub);
    if (tr0) cudaEventRecord(p0c[4]);
    if (total_gtiles > 0) {
        pp::launch_vfs_giant_tile_emit(
            total_gtiles, vfs.d_data, d_vnl_pre, d_gbloom, d_gt_desc, d_gg_meta, d_gt_cnt, d_gt_off,
            d_gt_ccnt, d_gt_coff, d_gflat, d_goff, d_vsub);
    }
}

// ---- Pass 0 Sub-Stage 4: Build Template, Fold Constant #ifs, Compile Bytecode & Pre-Expand Template ----
void run_pass0_template_and_fold(
    GpuPpCache& C, const GpuVfs& vfs, bool linux_hdrs, uint32_t want_hash_cap, uint32_t raw_total_dirs,
    VfsDirEntry* d_dirs, const int32_t* d_owner_fid,
    const uint32_t* d_fdir_s, const uint32_t* d_fdir_e,
    const uint32_t* d_fbase_nl, const uint8_t* d_pure_g,
    uint32_t num_predefs, uint32_t* d_cnts,
    uint32_t& out_h_folded, uint32_t& out_h_num_ifs, uint32_t& out_tmpl_nc,
    bool tr0, cudaEvent_t p0e5, uint32_t compile_flags = 0)
{
    uint32_t total_dirs = raw_total_dirs;
    C.base_if_bc_used = 0u;
    C.base_if_bc_cap  = 0u;
    uint32_t once_words = (vfs.num_files + 31) / 32 + 1;
    uint32_t tmpl_max_macros = linux_hdrs ? 49152u : 16384u;
    C.tmpl_hash_cap   = want_hash_cap;
    C.tmpl_once_words = once_words;

    uint16_t*   d_thash   = C.tmpl_hash.ensure<uint16_t>(want_hash_cap);
    PpMacroVer* d_tmacros = C.tmpl_macros.ensure<PpMacroVer>(tmpl_max_macros);
    uint32_t*   d_tbloom  = C.tmpl_bloom.ensure<uint32_t>(PP_BLOOM_WORDS);
    uint32_t*   d_tonce   = C.tmpl_once.ensure<uint32_t>(once_words);
    PpTuState*  d_tstate  = C.tmpl_state.ensure<PpTuState>(1);
    CUDA_CHECK(cudaMemsetAsync(d_thash,  0xFF, want_hash_cap * sizeof(uint16_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_tbloom, 0,    PP_BLOOM_WORDS * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_tonce,  0,    once_words * sizeof(uint32_t), 0));

    PpTuState h_ts{};
    h_ts.hash_head   = d_thash;
    h_ts.hash_cap    = want_hash_cap;
    h_ts.macros      = d_tmacros;
    h_ts.max_macros  = tmpl_max_macros;
    h_ts.bloom       = d_tbloom;
    h_ts.pragma_once = d_tonce;
    CUDA_CHECK(cudaMemcpyAsync(d_tstate, &h_ts, sizeof(PpTuState), cudaMemcpyHostToDevice, 0));

    uint32_t* d_tmpl_fids  = C.p0_tmpl_fids.ensure<uint32_t>(once_words);
    uint32_t* d_reinc_tmpl = C.p0_reinc_tmpl.ensure<uint32_t>(once_words);
    CUDA_CHECK(cudaMemsetAsync(d_tmpl_fids,  0, once_words * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_reinc_tmpl, 0, once_words * sizeof(uint32_t), 0));

    PpVfsShared sh{
        (const VfsMacroDef*)C.vmd_defs.ptr,
        (const VfsMacroParam*)C.vmd_params.ptr,
        (const char*)C.vmd_text.ptr,
        nullptr, 0, nullptr,
        (const VfsNrSeg*)C.vmd_nr_segs.ptr,
        nullptr, nullptr, nullptr, 0u, 0u,
        GpuDiagArena{},
        compile_flags
    };
    char* d_tscr = C.skel_scr.ensure<char>(65536);
    PpChunk* d_tchunks = C.raw_chunks.ensure<PpChunk>(4096);
    pp::launch_pp_build_template(
        vfs, sh, d_tstate, d_tscr, 65536,
        d_dirs, total_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g,
        (const uint32_t*)C.predef_ids.ptr, num_predefs, d_tchunks, 4096, d_cnts + 4, d_tmpl_fids);
    if (vfs.num_force_inc > 0u) {
        g_pp_tmpl_fids_host.resize(once_words);
        CUDA_CHECK(cudaMemcpy(g_pp_tmpl_fids_host.data(), d_tmpl_fids,
                              sizeof(uint32_t) * once_words, cudaMemcpyDeviceToHost));
    } else {
        g_pp_tmpl_fids_host.clear();
    }
    if (tr0) cudaEventRecord(p0e5);

    out_h_folded = 0;
    out_h_num_ifs = 0;
    if (total_dirs > 0) {
        uint32_t* d_mbloom = C.mut_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
        CUDA_CHECK(cudaMemset(d_mbloom, 0, PP_GBLOOM_WORDS * sizeof(uint32_t)));
        pp::launch_vfs_mark_mutable_macros(total_dirs, d_dirs, d_owner_fid, (const VfsMacroDef*)C.vmd_defs.ptr, d_tmpl_fids, d_tstate, d_mbloom, d_reinc_tmpl);
        pp::launch_vfs_mark_reinc_tmpl_macros(total_dirs, d_dirs, d_owner_fid, (const VfsMacroDef*)C.vmd_defs.ptr, d_reinc_tmpl, d_mbloom);

        uint32_t* d_if_list = C.miss_cids.ensure<uint32_t>(total_dirs + 1);
        CUDA_CHECK(cudaMemset(d_cnts + 12, 0, 4 * sizeof(uint32_t)));
        pp::launch_vfs_fold_tmpl_ifdefs(
            total_dirs, vfs, sh, d_tstate, d_dirs, d_owner_fid, d_tmpl_fids, d_mbloom,
            d_if_list, d_cnts + 12, d_cnts + 14);
        CUDA_CHECK(cudaMemcpy(&out_h_num_ifs, d_cnts + 12, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (out_h_num_ifs > 0) {
            uint32_t max_fw = (uint32_t)gpu_dev_info().sm_count * 16u;
            uint32_t fw = (out_h_num_ifs < max_fw) ? out_h_num_ifs : max_fw;
            const uint32_t fscr_sz = 16384u;
            char* d_fscr = C.skel_scr.ensure<char>((size_t)fw * fscr_sz);
            pp::launch_vfs_fold_tmpl_ifs(
                fw, vfs, sh, d_tstate, d_dirs, d_owner_fid, d_fbase_nl,
                (const uint32_t*)C.global_bloom.ptr, d_mbloom,
                d_if_list, out_h_num_ifs, d_cnts + 13, d_fscr, fscr_sz, d_cnts + 14);
            uint32_t max_if_bc = out_h_num_ifs * 16u + 4096u;
            IfBcInst* d_if_bc = C.if_bc.ensure<IfBcInst>(max_if_bc);
            CUDA_CHECK(cudaMemsetAsync(d_cnts + 15, 0, sizeof(uint32_t), 0));
            pp::launch_vfs_compile_ifs(out_h_num_ifs, vfs, d_dirs, d_if_list, d_if_bc, d_cnts + 15, max_if_bc);
            CUDA_CHECK(cudaMemcpy(&C.base_if_bc_used, d_cnts + 15, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            C.base_if_bc_cap = max_if_bc;
        } else {
            uint32_t max_if_bc = 4096u;
            C.if_bc.ensure<IfBcInst>(max_if_bc);
            C.base_if_bc_used = 0u;
            C.base_if_bc_cap  = max_if_bc;
        }
        if (getenv("GPUCC_TRACE")) {
            CUDA_CHECK(cudaMemcpy(&out_h_folded, d_cnts + 14, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        }
    }

    out_tmpl_nc = 0;
    CUDA_CHECK(cudaMemcpy(&out_tmpl_nc, d_cnts + 4, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    C.tmpl_pp_len = 0;
    if (out_tmpl_nc > 0) {
        PpTile h_tile{0, 0, out_tmpl_nc};
        PpTile* d_tile = C.tiles.ensure<PpTile>(1);
        CUDA_CHECK(cudaMemcpy(d_tile, &h_tile, sizeof(PpTile), cudaMemcpyHostToDevice));
        uint32_t* d_clen = C.cout_len.ensure<uint32_t>(out_tmpl_nc + 1);
        uint32_t* d_coff = C.cout_off.ensure<uint32_t>(out_tmpl_nc + 1);
        uint64_t* d_soff = C.stage_off.ensure<uint64_t>(out_tmpl_nc + 1);
        char* d_sbuf = C.stage_buf.ensure<char>(8 * 1024 * 1024);
        PpHdrCacheDev no_hc{};
        uint32_t tw = (out_tmpl_nc < 64u) ? out_tmpl_nc : 64u;
        char* d_escr = C.exp_scr.ensure<char>((size_t)tw * 262144u);
        char* d_wout = C.worker_out.ensure<char>((size_t)tw * 262144u);
        uint64_t* d_sbump = (uint64_t*)(d_cnts + 8);
        CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 11 * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_clen, 0, (out_tmpl_nc + 1) * sizeof(uint32_t)));

        pp::launch_pp_expand_misses(
            tw, vfs, sh, no_hc, d_tstate, d_tchunks, nullptr, out_tmpl_nc, d_cnts + 5,
            d_escr, 262144u, d_wout, 262144u, d_sbuf, d_sbump, 8ULL * 1024 * 1024, d_clen, d_soff, nullptr);

        gpu_prim::exclusive_sum(C.cub_tmp, d_clen, d_coff, out_tmpl_nc + 1);
        uint32_t tbytes = 0;
        CUDA_CHECK(cudaMemcpy(&tbytes, d_coff + out_tmpl_nc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        C.tmpl_pp_len = tbytes;
        if (tbytes > 0) {
            char* d_tpp = C.tmpl_pp_buf.ensure<char>(tbytes + 16);
            pp::launch_pp_gather_chunks(16, vfs.d_data, nullptr, nullptr, d_sbuf, d_tchunks, d_clen, d_coff, d_soff, out_tmpl_nc, d_tpp);
        }
    }
}

void init_pass0_caches(GpuPpCache& C, const GpuVfs& vfs, bool heavy_hdrs, bool skip_zero_for_pphc = false) {
    bool big_vram = (gpu_dev_info().vram_bytes >= (16ULL << 30));
    C.hcache_buckets  = heavy_hdrs ? (big_vram ? 524288u : 262144u) : (big_vram ? 65536u : 16384u);
    C.hcache_deps_cap = heavy_hdrs ? 4500000u : (big_vram ? 1500000u : 500000u);
    C.hcache_buf_cap  = heavy_hdrs ? (128u * 1024 * 1024) : (big_vram ? (48u * 1024 * 1024) : (16u * 1024 * 1024));
    size_t hc_slots = (size_t)C.hcache_buckets * 2u;
    uint32_t* d_hcs = C.hcache_state.ensure<uint32_t>(hc_slots);
    C.hcache_meta.ensure<HdrCacheMeta>(hc_slots);
    C.hcache_deps.ensure<HdrCacheDep>(C.hcache_deps_cap);
    C.hcache_buf.ensure<char>(C.hcache_buf_cap);
    uint32_t* d_hcb = C.hcache_bumps.ensure<uint32_t>(16);
    if (!skip_zero_for_pphc) {
        CUDA_CHECK(cudaMemsetAsync(d_hcs, 0, sizeof(uint32_t) * hc_slots, 0));
        CUDA_CHECK(cudaMemsetAsync(d_hcb, 0, sizeof(uint32_t) * 16, 0));
    }

    C.p1_hdr_acts_cap = heavy_hdrs ? 1572864u : 262144u;
    C.p1_hdr_deps_cap = heavy_hdrs ? 262144u  : 32768u;
    size_t p1_slots = ((size_t)vfs.num_files + 1u) * 2u;
    uint32_t* d_p1s = C.p1_hdr_state.ensure<uint32_t>(p1_slots);
    C.p1_hdr_meta.ensure<PpP1HdrMeta>(p1_slots);
    C.p1_hdr_acts.ensure<PpP1Act>(C.p1_hdr_acts_cap);
    C.p1_hdr_deps.ensure<HdrCacheDep>(C.p1_hdr_deps_cap);
    uint32_t* d_p1b = C.p1_hdr_bumps.ensure<uint32_t>(8);
    if (!skip_zero_for_pphc) {
        CUDA_CHECK(cudaMemsetAsync(d_p1s, 0, sizeof(uint32_t) * p1_slots, 0));
        CUDA_CHECK(cudaMemsetAsync(d_p1b, 0, sizeof(uint32_t) * 8, 0));
    }

    C.if_fb_deps_cap = heavy_hdrs ? 32768u : 8192u;
    size_t iffb_slots = ((size_t)C.total_dirs + 1u) * 2u;
    uint32_t* d_iffbs = C.if_fb_state.ensure<uint32_t>(iffb_slots);
    C.if_fb_meta.ensure<PpIfFbMeta>(iffb_slots);
    C.if_fb_deps.ensure<HdrCacheDep>(C.if_fb_deps_cap);
    uint32_t* d_iffbb = C.if_fb_bump.ensure<uint32_t>(4);
    if (!skip_zero_for_pphc) {
        CUDA_CHECK(cudaMemsetAsync(d_iffbs, 0, sizeof(uint32_t) * iffb_slots, 0));
        CUDA_CHECK(cudaMemsetAsync(d_iffbb, 0, sizeof(uint32_t) * 4, 0));
    }

    C.hcache_gen++;
    C.vfiles.ensure<PpVFileEntry>(4096u);
    C.vfile_text.ensure<char>(65536u);
    uint32_t* d_vfb = C.vfile_bumps.ensure<uint32_t>(2u);
    CUDA_CHECK(cudaMemsetAsync(d_vfb, 0, sizeof(uint32_t) * 2u, 0));
}

static constexpr uint32_t PP_SNAP_FLAG_MASK =
    CF_STD_MASK | CF_PEDANTIC_ERRORS | CF_WERROR | CF_KERNEL_MODEL | CF_STRICT_C99 | CF_PIC | CF_PIE;

bool try_incremental_hdr_suffix_pass0(
    GpuPpCache& C, const GpuVfs& vfs, bool heavy_hdrs, bool linux_hdrs,
    uint32_t want_hash_cap, uint32_t compile_flags)
{
    if (!C.hdr_snap_valid || heavy_hdrs || linux_hdrs || vfs.num_force_inc != 0u) return false;
    if (vfs.num_files != C.base_num_files || vfs.num_files < 2u ||
        vfs.predefs_len != C.base_predefs_len ||
        vfs.num_inc_dirs != C.base_num_inc_dirs ||
        C.tmpl_hash_cap != want_hash_cap ||
        ((compile_flags ^ C.base_compile_flags) & PP_SNAP_FLAG_MASK) != 0u) {
        return false;
    }

    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t ie[6]{};
    if (tr) { for (int i = 0; i < 6; i++) cudaEventCreate(&ie[i]); cudaEventRecord(ie[0]); }

    uint32_t* d_res = C.inc_res.ensure<uint32_t>(8);
    CUDA_CHECK(cudaMemsetAsync(d_res, 0, sizeof(uint32_t) * 8u, 0));

    // Single-sync pipelined GPU chain: probe+scan -> restore_blooms -> process_fid0 -> presplit_fid0 -> rebase_headers!
    pp::launch_vfs_inc_probe_and_scan_fid0(
        vfs,
        (const VfsFileEntry*)C.hdr_files.ptr,
        (const char*)C.hdr_predefs.ptr,
        (const char*)C.hdr_inc_buf.ptr,
        C.base_inc_bytes,
        (const uint64_t*)C.hdr_block_hashes.ptr,
        C.base_hdr_data_off,
        C.base_hdr_tail_len,
        (VfsDirEntry*)C.dirs.ptr,
        C.fid0_dir_base,
        C.fid0_dir_cap,
        d_res);
    if (tr) cudaEventRecord(ie[1]);

    // Restore clean header-only blooms in 1 fused GPU kernel (skips if mismatch)
    pp::launch_vfs_inc_restore_blooms(
        d_res, C.fid0_dir_cap,
        (uint32_t*)C.global_bloom.ptr, (const uint32_t*)C.hdr_gbloom.ptr,
        (uint32_t*)C.undef_bloom.ptr,  (const uint32_t*)C.hdr_ubloom.ptr,
        (uint32_t*)C.heavy_bloom.ptr,  (const uint32_t*)C.hdr_hbloom.ptr,
        (uint32_t*)C.sheavy_bloom.ptr, (const uint32_t*)C.hdr_shbloom.ptr);
    if (tr) cudaEventRecord(ie[2]);

    uint32_t* d_cnts = C.counters.ensure<uint32_t>(20);
    uint32_t h_init_cnts[5] = {
        C.base_vmd_cnts[0], C.base_vmd_cnts[1], C.base_vmd_cnts[2],
        C.base_vmd_cnts[3], C.base_if_bc_used
    };
    CUDA_CHECK(cudaMemcpyAsync(d_cnts, h_init_cnts, sizeof(h_init_cnts), cudaMemcpyHostToDevice, 0));

    pp::launch_vfs_inc_process_fid0(
        vfs,
        (VfsDirEntry*)C.dirs.ptr,
        (int32_t*)C.p0_owner_fid.ptr,
        (uint32_t*)C.fdir_s.ptr,
        (uint32_t*)C.fdir_e.ptr,
        (uint32_t*)C.fbase_nl.ptr,
        (uint8_t*)C.file_pure_guard.ptr,
        (uint32_t*)C.p1_hdr_state.ptr,
        (uint32_t*)C.if_fb_state.ptr,
        C.fid0_dir_base, C.fid0_dir_cap, d_res,
        (VfsMacroDef*)C.vmd_defs.ptr, C.base_vmd_caps[0],
        (VfsMacroParam*)C.vmd_params.ptr, C.base_vmd_caps[1],
        (char*)C.vmd_text.ptr, C.base_vmd_caps[2],
        (VfsNrSeg*)C.vmd_nr_segs.ptr, C.base_vmd_caps[3],
        (IfBcInst*)C.if_bc.ptr, C.base_if_bc_cap,
        (uint32_t*)C.global_bloom.ptr,
        (uint32_t*)C.undef_bloom.ptr,
        (uint32_t*)C.heavy_bloom.ptr,
        (uint32_t*)C.sheavy_bloom.ptr,
        C.base_vmd_cnts[0],
        d_cnts, d_res + 5);
    if (tr) cudaEventRecord(ie[3]);

    pp::launch_vfs_inc_presplit_fid0(
        vfs,
        (const VfsDirEntry*)C.dirs.ptr,
        (const uint32_t*)C.heavy_bloom.ptr,
        C.fid0_dir_base, C.fid0_dir_cap, d_res, C.total_dirs, 512u,
        (uint32_t*)C.gap_sub_cnt.ptr,
        (uint32_t*)C.gap_sub_off.ptr,
        (VfsSubChunk*)C.vfs_subchunks.ptr,
        C.base_total_vfs_sub, C.base_vfs_sub_cap,
        d_res + 5);
    if (tr) cudaEventRecord(ie[4]);

    pp::launch_vfs_inc_rebase_headers(
        (VfsDirEntry*)C.dirs.ptr, C.hdr_dir_start, C.hdr_dir_end,
        (uint32_t*)C.fbase_nl.ptr, vfs.num_files,
        (VfsSubChunk*)C.vfs_subchunks.ptr, C.base_total_vfs_sub,
        (IfBcInst*)C.if_bc.ptr, C.base_if_bc_used,
        (PpP1Act*)C.p1_hdr_acts.ptr, (const uint32_t*)C.p1_hdr_bumps.ptr, C.p1_hdr_acts_cap,
        d_res, C.fid0_dir_cap,
        C.cur_hdr_data_off, C.cur_hdr_fbase_nl1);
    if (tr) cudaEventRecord(ie[5]);

    // Single 24-byte D2H sync for the entire incremental Pass-0!
    uint32_t h_res[6] = {};
    CUDA_CHECK(cudaMemcpy(h_res, d_res, sizeof(uint32_t) * 6u, cudaMemcpyDeviceToHost));
    uint32_t mismatch   = h_res[0];
    uint32_t new_d0     = h_res[1];
    uint32_t nl_in_fid0 = h_res[2];
    uint32_t cur_off1   = h_res[3];
    uint32_t cur_len0   = h_res[4];
    uint32_t inc_abort  = h_res[5];
    if (mismatch != 0u || inc_abort != 0u || cur_len0 > 65536u || new_d0 > C.fid0_dir_cap) {
        if (tr) for (int i = 0; i < 6; i++) cudaEventDestroy(ie[i]);
        return false;
    }

    int32_t data_delta = (int32_t)cur_off1 - (int32_t)C.cur_hdr_data_off;
    int32_t nl_delta   = (int32_t)nl_in_fid0 - (int32_t)C.cur_hdr_fbase_nl1;
    C.cur_hdr_data_off   = cur_off1;
    C.cur_hdr_fbase_nl1  = nl_in_fid0;
    C.hc_hdr_off_bias    = (int32_t)cur_off1 - (int32_t)C.base_hdr_data_off;
    C.hc_skip_fid0       = 1u;
    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;

    if (tr) {
        float t_pr=0, t_bl=0, t_pc=0, t_sp=0, t_rb=0;
        cudaEventElapsedTime(&t_pr, ie[0], ie[1]);
        cudaEventElapsedTime(&t_bl, ie[1], ie[2]);
        cudaEventElapsedTime(&t_pc, ie[2], ie[3]);
        cudaEventElapsedTime(&t_sp, ie[3], ie[4]);
        cudaEventElapsedTime(&t_rb, ie[4], ie[5]);
        fprintf(stderr, "[TRACE-PP] Pass0 INCREMENTAL Header-Suffix HIT (vfs_files=%u fid0_dirs=%u data_delta=%d nl_delta=%d hc_bias=%d) [probe=%.2f bloom=%.2f proc=%.2f split=%.2f rebase=%.2f]\n",
                vfs.num_files, new_d0, data_delta, nl_delta, C.hc_hdr_off_bias, t_pr, t_bl, t_pc, t_sp, t_rb);
        fflush(stderr);
        for (int i = 0; i < 6; i++) cudaEventDestroy(ie[i]);
    }
    return true;
}

void pp_ensure_vfs_pass0(const GpuVfs& vfs, bool heavy_hdrs, bool linux_hdrs, uint32_t compile_flags = 0, bool skip_inc_pass0 = false) {
    GpuPpCache& C = g_pp_cache;
    uint32_t want_hash_cap = linux_hdrs ? 8192u : 4096u;
    if (C.cached_vfs_data == vfs.d_data && C.cached_num_files == vfs.num_files &&
        C.cached_predefs_len == vfs.predefs_len && C.tmpl_hash_cap == want_hash_cap &&
        (!skip_inc_pass0 || C.hc_skip_fid0 == 0u)) {
        return;
    }

    if (!skip_inc_pass0 && try_incremental_hdr_suffix_pass0(C, vfs, heavy_hdrs, linux_hdrs, want_hash_cap, compile_flags)) {
        return;
    }

    C.hdr_snap_valid  = false;
    C.hc_hdr_off_bias = 0;
    C.hc_skip_fid0    = 0u;

    bool tr0 = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t p0e[8]{}, p0c[5]{};
    if (tr0) {
        for (int i = 0; i < 8; i++) cudaEventCreate(&p0e[i]);
        for (int i = 0; i < 5; i++) cudaEventCreate(&p0c[i]);
        cudaEventRecord(p0e[0]);
    }

    bool want_inc_snap = (!heavy_hdrs && !linux_hdrs && vfs.num_force_inc == 0u &&
                          vfs.num_files >= 2u && vfs.num_files <= 1024u);
    uint32_t spare_fid0_dirs = want_inc_snap ? 256u : 0u;
    uint32_t spare_vsub      = want_inc_snap ? 1024u : 0u;
    uint32_t raw_total_dirs  = 0u;

    uint32_t* d_vnl_pre = nullptr;
    uint8_t*  d_chunk_st = nullptr;
    VfsDirEntry* d_dirs = nullptr;
    uint32_t *d_fdir_s = nullptr, *d_fdir_e = nullptr, *d_fbase_nl = nullptr;
    uint8_t*  d_pure_g = nullptr;
    int32_t*  d_owner_fid = nullptr;

    run_pass0_dfa_and_dirs(C, vfs, spare_fid0_dirs, raw_total_dirs,
                           d_vnl_pre, d_chunk_st, d_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g, d_owner_fid);
    if (tr0) cudaEventRecord(p0e[1]);

    uint32_t* d_cnts = C.counters.ensure<uint32_t>(20);
    uint32_t num_predefs = 0;
    run_pass0_decode_and_classify_macros(C, vfs, raw_total_dirs, d_dirs, d_owner_fid, d_cnts, num_predefs, tr0, p0e[2], p0c[0]);

    run_pass0_presplit_gaps(C, vfs, heavy_hdrs, raw_total_dirs, spare_vsub, d_dirs, d_owner_fid, d_fdir_s, d_fdir_e, d_fbase_nl,
                            d_vnl_pre, d_chunk_st, d_cnts, tr0, p0c);
    if (tr0) cudaEventRecord(p0e[3]);

    pp::launch_vfs_link_if_and_guards(vfs.num_files, vfs, d_dirs, d_fdir_s, d_fdir_e,
                                      (const uint32_t*)C.undef_bloom.ptr, d_pure_g);
    if (tr0) cudaEventRecord(p0e[4]);

    uint32_t h_folded = 0, h_num_ifs = 0, tmpl_nc = 0;
    run_pass0_template_and_fold(C, vfs, linux_hdrs, want_hash_cap, raw_total_dirs, d_dirs, d_owner_fid,
                                d_fdir_s, d_fdir_e, d_fbase_nl, d_pure_g, num_predefs, d_cnts,
                                h_folded, h_num_ifs, tmpl_nc, tr0, p0e[5], compile_flags);

    init_pass0_caches(C, vfs, heavy_hdrs);

    if (want_inc_snap && C.tmpl_pp_len == 0u) {
        const uint32_t inc_buf_cap = 16384u;
        VfsFileEntry* d_hfiles = C.hdr_files.ensure<VfsFileEntry>(vfs.num_files);
        char*         d_hpre   = C.hdr_predefs.ensure<char>(vfs.predefs_len + 16u);
        char*         d_hinc   = C.hdr_inc_buf.ensure<char>(inc_buf_cap);
        uint64_t*     d_hbhash = C.hdr_block_hashes.ensure<uint64_t>(64u);
        uint32_t*     d_res    = C.inc_res.ensure<uint32_t>(8u);

        C.hdr_gbloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
        C.hdr_ubloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
        C.hdr_hbloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
        C.hdr_shbloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
        CUDA_CHECK(cudaMemcpyAsync(C.hdr_gbloom.ptr,  C.global_bloom.ptr, PP_GBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(C.hdr_ubloom.ptr,  C.undef_bloom.ptr,  PP_UBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(C.hdr_hbloom.ptr,  C.heavy_bloom.ptr,  PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));
        CUDA_CHECK(cudaMemcpyAsync(C.hdr_shbloom.ptr, C.sheavy_bloom.ptr, PP_HBLOOM_WORDS * sizeof(uint32_t), cudaMemcpyDeviceToDevice, 0));

        pp::launch_vfs_capture_hdr_snap(
            vfs, d_dirs, d_fdir_s, d_fdir_e, d_fbase_nl, raw_total_dirs,
            d_hfiles, d_hpre, d_hinc, inc_buf_cap, d_hbhash, d_res);

        uint32_t h_cap[6] = {};
        CUDA_CHECK(cudaMemcpy(h_cap, d_res, sizeof(uint32_t) * 6u, cudaMemcpyDeviceToHost));
        if (h_cap[0] == 1u) {
            C.hdr_snap_valid     = true;
            C.base_num_files     = vfs.num_files;
            C.base_predefs_len   = vfs.predefs_len;
            C.base_num_inc_dirs  = vfs.num_inc_dirs;
            C.base_inc_bytes     = h_cap[4];
            C.base_compile_flags = compile_flags;
            C.base_hdr_data_off  = h_cap[2];
            C.cur_hdr_data_off   = h_cap[2];
            C.cur_hdr_fbase_nl1  = h_cap[3];
            C.base_hdr_tail_len  = h_cap[5];
            C.hdr_dir_start      = h_cap[1];
            C.hdr_dir_end        = raw_total_dirs;
            C.fid0_dir_base      = raw_total_dirs;
            C.fid0_dir_cap       = spare_fid0_dirs;
        }
    }

    if (heavy_hdrs) {
        C.p0_vdfa.release();
        C.p0_vdfa_pre.release();
        C.p0_vnl.release();
        C.p0_vdcnt.release();
        C.p0_vdoff.release();
        C.p0_dir_keys.release();
        C.p0_owner_fid.release();
        C.p0_tmpl_fids.release();
        C.p0_reinc_tmpl.release();
    }

    if (tr0) {
        cudaEventRecord(p0e[6]);
        CUDA_CHECK(cudaDeviceSynchronize());
        float dfa_ms=0, pre_ms=0, cls_ms=0, lnk_ms=0, tmp_ms=0, fld_ms=0;
        float cm_ms=0, cg_ms=0, psc_ms=0, pgc_ms=0, pse_ms=0, pge_ms=0;
        cudaEventElapsedTime(&dfa_ms, p0e[0], p0e[1]);
        cudaEventElapsedTime(&pre_ms, p0e[1], p0e[2]);
        cudaEventElapsedTime(&cls_ms, p0e[2], p0e[3]);
        cudaEventElapsedTime(&lnk_ms, p0e[3], p0e[4]);
        cudaEventElapsedTime(&tmp_ms, p0e[4], p0e[5]);
        cudaEventElapsedTime(&fld_ms, p0e[5], p0e[6]);
        cudaEventElapsedTime(&cm_ms,  p0e[2], p0c[0]);
        cudaEventElapsedTime(&cg_ms,  p0c[0], p0c[1]);
        cudaEventElapsedTime(&psc_ms, p0c[1], p0c[2]);
        cudaEventElapsedTime(&pgc_ms, p0c[2], p0c[3]);
        cudaEventElapsedTime(&pse_ms, p0c[3], p0c[4]);
        cudaEventElapsedTime(&pge_ms, p0c[4], p0e[3]);
        fprintf(stderr, "[TRACE-PP] Pass0+Template cached ONCE (vfs_files=%u dirs=%u vmd_defs=%u folded_ifs=%u/%u tmpl_nc=%u tmpl_pp=%uB) [dfa=%.2f pre=%.2f cls=%.2f(cm=%.2f cg=%.2f psc=%.2f pgc=%.2f pse=%.2f pge=%.2f) lnk=%.2f tmpl=%.2f fold=%.2f]\n",
                vfs.num_files, C.total_dirs, C.num_vmd_defs, h_folded, h_num_ifs, tmpl_nc, C.tmpl_pp_len,
                dfa_ms, pre_ms, cls_ms, cm_ms, cg_ms, psc_ms, pgc_ms, pse_ms, pge_ms, lnk_ms, tmp_ms, fld_ms);
        fflush(stderr);
        for (int i = 0; i < 8; i++) cudaEventDestroy(p0e[i]);
        for (int i = 0; i < 5; i++) cudaEventDestroy(p0c[i]);
    }

    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;
}

} // namespace

void pp_invalidate_cache() {
    g_pp_cache.cached_vfs_data = nullptr;
    g_pp_cache.cached_num_files = 0;
    g_pp_cache.cached_predefs_len = 0;
    g_pp_cache.num_pch_states = 0;
    g_pp_tmpl_fids_host.clear();
    g_pp_cache.hcache_gen++;
    g_pp_cache.pphc_loaded_from_disk = false;
    g_pp_cache.pphc_loaded_hc_buf = 0;
    g_pp_cache.pphc_loaded_p1_acts = 0;
}

void pp_release_cache() {
    g_pp_cache.last_num_tus = 0;
    g_pp_cache.last_total_chunks = 0;
    g_pp_cache.stage_off_deferred_release = false;
    g_pp_cache.hcache_gen++;
    g_pp_cache.pphc_loaded_from_disk = false;
    g_pp_cache.pphc_loaded_hc_buf = 0;
    g_pp_cache.pphc_loaded_p1_acts = 0;
    g_pp_max_seen_tus = 0;
    g_pp_tu_inc_bits.release();
    g_pp_tmpl_fids_host.clear();
    g_pp_cache.release_all();
}

bool pp_dump_live_macros(uint32_t tu_idx, std::string& out_text) {
    out_text.clear();
    const GpuPpCache& C = g_pp_cache;
    if (!C.states.ptr || !C.vmd_defs.ptr || !C.vmd_text.ptr) return false;
    if (tu_idx >= C.last_num_tus) return false;

    PpTuState h_st{};
    CUDA_CHECK(cudaMemcpy(&h_st, (const PpTuState*)C.states.ptr + tu_idx, sizeof(PpTuState), cudaMemcpyDeviceToHost));
    if (h_st.num_macros == 0 || !h_st.macros) return true;

    std::vector<PpMacroVer> h_mvs(h_st.num_macros);
    CUDA_CHECK(cudaMemcpy(h_mvs.data(), h_st.macros, sizeof(PpMacroVer) * h_st.num_macros, cudaMemcpyDeviceToHost));

    uint32_t max_def_id = 0;
    bool any_live = false;
    for (const auto& mv : h_mvs) {
        if (mv.undef_epoch == UINT32_MAX) {
            any_live = true;
            if (mv.def_id > max_def_id) max_def_id = mv.def_id;
        }
    }
    if (!any_live) return true;

    size_t cap_defs = C.vmd_defs.cap / sizeof(VfsMacroDef);
    if (max_def_id >= cap_defs) return false;
    std::vector<VfsMacroDef> h_defs((size_t)max_def_id + 1u);
    CUDA_CHECK(cudaMemcpy(h_defs.data(), C.vmd_defs.ptr, sizeof(VfsMacroDef) * h_defs.size(), cudaMemcpyDeviceToHost));

    uint32_t max_param_end = 0;
    uint32_t max_text_end = 0;
    for (const auto& mv : h_mvs) {
        if (mv.undef_epoch != UINT32_MAX || mv.def_id > max_def_id) continue;
        const VfsMacroDef& d = h_defs[mv.def_id];
        if (d.name_off + d.name_len > max_text_end) max_text_end = d.name_off + d.name_len;
        if (d.body_len > 0 && d.body_off + d.body_len > max_text_end) max_text_end = d.body_off + d.body_len;
        if (d.num_params >= 0) {
            uint32_t tot_p = (uint32_t)d.num_params + (d.has_named_va ? 1u : 0u);
            if (tot_p > 0 && d.param_start + tot_p > max_param_end) max_param_end = d.param_start + tot_p;
        }
    }

    std::vector<VfsMacroParam> h_params;
    if (max_param_end > 0 && C.vmd_params.ptr) {
        h_params.resize(max_param_end);
        CUDA_CHECK(cudaMemcpy(h_params.data(), C.vmd_params.ptr, sizeof(VfsMacroParam) * max_param_end, cudaMemcpyDeviceToHost));
        for (const auto& p : h_params) {
            if (p.off + p.len > max_text_end) max_text_end = p.off + p.len;
        }
    }

    std::vector<char> h_text;
    if (max_text_end > 0) {
        h_text.resize((size_t)max_text_end + 1u, '\0');
        CUDA_CHECK(cudaMemcpy(h_text.data(), C.vmd_text.ptr, max_text_end, cudaMemcpyDeviceToHost));
    }

    // Deduplicate active macros by name (keeping latest def_epoch)
    struct LiveMacro {
        uint32_t def_id;
        uint32_t def_epoch;
    };
    std::unordered_map<std::string, LiveMacro> live_by_name;
    live_by_name.reserve(h_mvs.size());
    for (const auto& mv : h_mvs) {
        if (mv.undef_epoch != UINT32_MAX || mv.def_id > max_def_id) continue;
        const VfsMacroDef& d = h_defs[mv.def_id];
        if (d.name_len == 0 || d.name_off + d.name_len > max_text_end) continue;
        std::string nm(h_text.data() + d.name_off, d.name_len);
        auto it = live_by_name.find(nm);
        if (it == live_by_name.end() || mv.def_epoch >= it->second.def_epoch) {
            live_by_name[std::move(nm)] = {mv.def_id, mv.def_epoch};
        }
    }

    std::vector<std::string> lines;
    lines.reserve(live_by_name.size());
    for (const auto& kv : live_by_name) {
        const VfsMacroDef& d = h_defs[kv.second.def_id];
        std::string line = "#define ";
        line.append(kv.first);
        if (d.num_params >= 0) {
            line.push_back('(');
            uint32_t tot_p = (uint32_t)d.num_params + (d.has_named_va ? 1u : 0u);
            for (uint32_t p = 0; p < tot_p; p++) {
                if (p > 0) line.append(", ");
                if (d.param_start + p < h_params.size()) {
                    const auto& pr = h_params[d.param_start + p];
                    if (pr.off + pr.len <= max_text_end) {
                        line.append(h_text.data() + pr.off, pr.len);
                    }
                }
                if (d.has_named_va && p + 1u == tot_p) line.append("...");
            }
            if (d.is_variadic && !d.has_named_va) {
                if (tot_p > 0) line.append(", ");
                line.append("...");
            }
            line.push_back(')');
        }
        if (d.body_len > 0 && d.body_off + d.body_len <= max_text_end) {
            line.push_back(' ');
            line.append(h_text.data() + d.body_off, d.body_len);
        }
        line.push_back('\n');
        lines.push_back(std::move(line));
    }
    std::sort(lines.begin(), lines.end());
    size_t tot_sz = 0;
    for (const auto& l : lines) tot_sz += l.size();
    out_text.reserve(tot_sz);
    for (const auto& l : lines) out_text.append(l);
    return true;
}

bool pp_get_chunk_lex_input(PpChunkLexInput& out) {
    const GpuPpCache& C = g_pp_cache;
    out = PpChunkLexInput{};
    if (C.last_num_tus == 0 || C.last_total_chunks == 0 ||
        !C.flat_chunks.ptr || !C.cout_off.ptr || !C.cout_len.ptr ||
        !C.stage_off.ptr || !C.tu_coff_final.ptr || !C.tu_ccnt_final.ptr) {
        return false;
    }
    out.vfs_data        = C.cached_vfs_data;
    out.hcache_buf      = (const char*)C.hcache_buf.ptr;
    out.hcache_gen      = C.hcache_gen;
    out.hc_hdr_off_bias = C.hc_hdr_off_bias;
    out.hc_skip_fid0    = C.hc_skip_fid0;
    out.num_tus         = C.last_num_tus;
    out.total_chunks    = C.last_total_chunks;
    out.heavy_hdrs      = C.last_heavy_hdrs;
    out.d_flat_chunks   = (const PpChunk*)C.flat_chunks.ptr;
    out.d_cout_off      = (const uint32_t*)C.cout_off.ptr;
    out.d_cout_len      = (const uint32_t*)C.cout_len.ptr;
    out.d_stage_off     = (const uint64_t*)C.stage_off.ptr;
    out.d_tu_coff       = (const uint32_t*)C.tu_coff_final.ptr;
    out.d_tu_ccnt       = (const uint32_t*)C.tu_ccnt_final.ptr;
    return true;
}

void pp_release_transient_after_lex() {
    GpuPpCache& C = g_pp_cache;
    if (C.stage_off_deferred_release) {
        pp_release_pooled(C.stage_off);
        C.stage_off_deferred_release = false;
    }
}

bool pp_obs_get_last_stage_off(std::vector<uint64_t>& out) {
    if (g_pp_obs_stage_off.empty()) return false;
    out = g_pp_obs_stage_off;
    return true;
}

bool pp_fetch_source_map_snapshot(PpSourceMapSnapshot& out) {
    const GpuPpCache& C = g_pp_cache;
    out = PpSourceMapSnapshot{};
    out.num_tus = C.last_num_tus;
    out.total_chunks = C.last_total_chunks;
    if (out.num_tus == 0 || !C.tu_coff_final.ptr) return false;

    out.tu_coff.resize(out.num_tus + 1u);
    CUDA_CHECK(cudaMemcpy(out.tu_coff.data(), C.tu_coff_final.ptr,
                          sizeof(uint32_t) * (out.num_tus + 1u), cudaMemcpyDeviceToHost));
    if (out.total_chunks > 0 && C.flat_chunks.ptr && C.cout_off.ptr && C.cout_len.ptr) {
        out.flat_chunks.resize(out.total_chunks);
        out.cout_off.resize(out.total_chunks + 1u);
        out.cout_len.resize(out.total_chunks);
        CUDA_CHECK(cudaMemcpy(out.flat_chunks.data(), C.flat_chunks.ptr,
                              sizeof(PpChunk) * out.total_chunks, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.cout_off.data(), C.cout_off.ptr,
                              sizeof(uint32_t) * (out.total_chunks + 1u), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(out.cout_len.data(), C.cout_len.ptr,
                              sizeof(uint32_t) * out.total_chunks, cudaMemcpyDeviceToHost));
    }
    if (C.vfile_bumps.ptr && C.vfiles.ptr && C.vfile_text.ptr) {
        uint32_t bumps[2] = {0u, 0u};
        CUDA_CHECK(cudaMemcpy(bumps, C.vfile_bumps.ptr, sizeof(bumps), cudaMemcpyDeviceToHost));
        uint32_t nvf = (bumps[0] < 4096u) ? bumps[0] : 4096u;
        uint32_t vtxt = (bumps[1] < 65536u) ? bumps[1] : 65536u;
        if (nvf > 0) {
            out.vfiles.resize(nvf);
            CUDA_CHECK(cudaMemcpy(out.vfiles.data(), C.vfiles.ptr,
                                  sizeof(PpVFileEntry) * nvf, cudaMemcpyDeviceToHost));
        }
        if (vtxt > 0) {
            out.vfile_text.resize(vtxt);
            CUDA_CHECK(cudaMemcpy(out.vfile_text.data(), C.vfile_text.ptr,
                                  vtxt, cudaMemcpyDeviceToHost));
        }
    }
    return true;
}

void run_gpu_preprocessor(
    const GpuVfs& vfs,
    TuDesc* d_tus, uint32_t num_tus,
    TokenStreamSoA& ts,
    double& out_ms,
    bool save_as_pchs,
    const int8_t* d_tu_pch_id,
    const GpuDiagArena* diag,
    uint32_t compile_flags,
    PpDepCapture* dep_cap)
{
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    const bool keep_macros = (dep_cap && dep_cap->keep_macros_for_dM);
    const bool rec_incs    = (dep_cap && dep_cap->record_includes && !save_as_pchs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    bool tr = (getenv("GPUCC_TRACE") != nullptr);
    bool obs = (!save_as_pchs && getenv("GPUCC_OBS_FRONTEND") != nullptr);
    cudaEvent_t et0{}, et1{}, et2{}, et3{};
    cudaEvent_t eo_cl{}, eo_fast{}, eo_fb{}, eo_bt{}, eo_sc{}, eo_gath{};
    if (tr) { cudaEventCreate(&et0); cudaEventCreate(&et1); cudaEventCreate(&et2); cudaEventCreate(&et3); }
    if (obs) {
        cudaEventCreate(&eo_cl); cudaEventCreate(&eo_fast); cudaEventCreate(&eo_fb);
        cudaEventCreate(&eo_bt); cudaEventCreate(&eo_sc); cudaEventCreate(&eo_gath);
    }

    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs, compile_flags, keep_macros);
    if (tr) cudaEventRecord(et0);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = (linux_hdrs && num_tus >= 256u) ? 32768u : (linux_hdrs ? 49152u : 16384u);
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = (num_tus <= 16u) ? 65536u : ((linux_hdrs && num_tus >= 256u) ? 8192u : (linux_hdrs ? 16384u : 8192u));
    const uint32_t sm_cnt            = (uint32_t)gpu_dev_info().sm_count;
    const uint32_t max_w2            = sm_cnt * 2u;
    const uint32_t max_w16           = sm_cnt * 16u;
    const uint32_t max_exp_w         = (gpu_dev_info().vram_bytes >= (20ULL << 30)) ? max_w16 : ((sm_cnt * 8u < 512u) ? (sm_cnt * 8u) : 512u);
    const uint32_t skel_workers      = (num_tus < max_w2) ? num_tus : max_w2;
    const uint32_t skel_scratch_sz   = 196608u;

    PpTuState* d_states = nullptr;
    init_wave_tu_states(C, num_tus, hash_cap_per_tu, max_macros_per_tu, once_words, d_states);
    char*     d_skel_scr   = C.skel_scr.ensure<char>((size_t)skel_workers * skel_scratch_sz);
    PpChunk*  d_raw_chunks = pp_ensure_pooled<PpChunk>(C.raw_chunks, (size_t)num_tus * max_chunks_per_tu);
    uint32_t* d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_tu_coff    = C.tu_coff.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_cnts       = C.counters.ensure<uint32_t>(24);

    CUDA_CHECK(cudaMemsetAsync(d_tu_ccnt, 0, (num_tus + 1) * sizeof(uint32_t), 0));
    CUDA_CHECK(cudaMemsetAsync(d_cnts + 5, 0, 15 * sizeof(uint32_t), 0));
    if (C.vfile_bumps.ptr) CUDA_CHECK(cudaMemsetAsync(C.vfile_bumps.ptr, 0, 2 * sizeof(uint32_t), 0));

    const PpTuState* d_pch_st = (!save_as_pchs && C.num_pch_states > 0 && d_tu_pch_id)
                                ? (const PpTuState*)C.pch_states.ptr : nullptr;
    pp::launch_pp_clone_template(
        num_tus, (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
        d_states, once_words);
    if (obs) cudaEventRecord(eo_cl);

    PpVfsShared  sh   = make_vfs_shared(C, save_as_pchs ? nullptr : diag, compile_flags);
    PpP1HdrCache p1h  = make_p1_hdr_cache(C);
    PpIfFbCache  iffb = make_if_fb_cache(C);
    uint32_t* d_fb_tus = C.fb_tus.ensure<uint32_t>(num_tus + 1);

    // Pass 1: Lean ~30KB SASS k_pp_skeleton_fast + zero-sync CTA-early-cull fallback for rare TUs
    uint32_t* d_p1_prof = nullptr;
    uint32_t* d_fb_diag = nullptr;
    uint32_t* d_inc_bits = nullptr;
    uint32_t  inc_words  = 0u;
    if (rec_incs) {
        inc_words = (vfs.num_files + 31u) / 32u;
        if (inc_words == 0u) inc_words = 1u;
        d_inc_bits = g_pp_tu_inc_bits.ensure<uint32_t>((size_t)num_tus * inc_words);
        CUDA_CHECK(cudaMemsetAsync(d_inc_bits, 0, sizeof(uint32_t) * (size_t)num_tus * inc_words, 0));
    }
    if (tr) {
        d_p1_prof = C.p1_prof.ensure<uint32_t>(16);
        d_fb_diag = C.fb_diag.ensure<uint32_t>(4);
        CUDA_CHECK(cudaMemsetAsync(d_p1_prof, 0, 16 * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync(d_fb_diag, 0, 4 * sizeof(uint32_t), 0));
        CUDA_CHECK(cudaMemsetAsync((uint32_t*)C.p1_hdr_bumps.ptr + 2, 0, 2 * sizeof(uint32_t), 0));
    }
    pp::launch_pp_skeleton_fast(
        skel_workers, vfs, sh, d_tus, num_tus, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
        d_p1_prof, p1h, iffb, once_words, d_fb_tus, d_cnts + 16, d_fb_diag, d_inc_bits, inc_words);
    if (obs) cudaEventRecord(eo_fast);
    if (tr) {
        uint32_t h_num_fb = 0;
        CUDA_CHECK(cudaMemcpy(&h_num_fb, d_cnts + 16, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_num_fb > 0 && d_fb_diag) {
            uint32_t fd[4] = {};
            CUDA_CHECK(cudaMemcpy(fd, d_fb_diag, sizeof(fd), cudaMemcpyDeviceToHost));
            char dtxt[96] = "";
            if (fd[2] < C.total_dirs) {
                VfsDirEntry de{};
                CUDA_CHECK(cudaMemcpy(&de, (const VfsDirEntry*)C.dirs.ptr + fd[2], sizeof(de), cudaMemcpyDeviceToHost));
                uint32_t dl = (de.global_end > de.global_start) ? (de.global_end - de.global_start) : 0;
                if (dl > 95) dl = 95;
                if (de.global_start + dl <= vfs.data_size) {
                    CUDA_CHECK(cudaMemcpy(dtxt, vfs.d_data + de.global_start, dl, cudaMemcpyDeviceToHost));
                    for (uint32_t q = 0; q < dl; q++) if (dtxt[q] == '\n' || dtxt[q] == '\r') dtxt[q] = ' ';
                    dtxt[dl] = '\0';
                }
            }
            fprintf(stderr, "[TRACE-PP-P1-FB] h_num_fb=%u/%u first(fid=%u reason=%u dir=%u iffb_st=%u txt=\"%s\")\n",
                    h_num_fb, num_tus, fd[0], fd[1], fd[2], fd[3], dtxt);
        }
        if (h_num_fb > 0) {
            pp::launch_pp_clone_template(
                h_num_fb, (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
                d_states, once_words, d_fb_tus);
            uint32_t fb_workers = (h_num_fb < max_w2) ? h_num_fb : max_w2;
            pp::launch_pp_skeleton(
                fb_workers, vfs, sh, d_tus, h_num_fb, d_cnts + 17, d_states, d_skel_scr, skel_scratch_sz,
                (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
                (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
                (const uint8_t*)C.file_pure_guard.ptr,
                d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
                d_p1_prof, p1h, once_words, iffb, d_fb_tus, nullptr, d_inc_bits, inc_words);
        }
    } else {
        // Zero-sync GPU CTA Early-Cull: when *d_num_fb == 0 (99.9% of warm waves), both kernels exit in <2us!
        uint32_t fb_grid = (num_tus < max_w2) ? num_tus : max_w2;
        pp::launch_pp_clone_template(
            fb_grid, (const PpTuState*)C.tmpl_state.ptr, d_pch_st, d_pch_st ? d_tu_pch_id : nullptr,
            d_states, once_words, d_fb_tus, d_cnts + 16);
        pp::launch_pp_skeleton(
            fb_grid, vfs, sh, d_tus, num_tus, d_cnts + 17, d_states, d_skel_scr, skel_scratch_sz,
            (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
            (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
            (const uint8_t*)C.file_pure_guard.ptr,
            d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, d_pch_st ? d_tu_pch_id : nullptr,
            nullptr, p1h, once_words, iffb, d_fb_tus, d_cnts + 16, d_inc_bits, inc_words);
    }
    if (save_as_pchs && num_tus > 0) {
        save_pch_tu_states(C, d_states, num_tus, hash_cap_per_tu, max_macros_per_tu, once_words);
    }
    if (obs) cudaEventRecord(eo_fb);
    if (tr) cudaEventRecord(et1);

    // Pass 1.5: Compact raw chunks & O(1) lookup pre-split VfsSubChunks
    uint32_t raw_total = 0;
    if (num_tus == 1u) {
        GPUCC_TIMED_SYNC("pp.p15_raw_total", 4, "D2H", CUDA_CHECK(cudaMemcpy(&raw_total, d_tu_ccnt, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        uint32_t h_off2[2] = {0u, raw_total};
        CUDA_CHECK(cudaMemcpyAsync(d_tu_coff, h_off2, sizeof(h_off2), cudaMemcpyHostToDevice, 0));
    } else {
        gpu_prim::exclusive_sum(C.cub_tmp, d_tu_ccnt, d_tu_coff, num_tus + 1);
        GPUCC_TIMED_SYNC("pp.p15_raw_total", 4, "D2H", CUDA_CHECK(cudaMemcpy(&raw_total, d_tu_coff + num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
    }

    PpChunk*  d_raw_flat  = pp_ensure_pooled<PpChunk>(C.raw_flat_chunks, raw_total + 1);
    uint32_t* d_split_cnt = pp_ensure_pooled<uint32_t>(C.split_cnt, raw_total + 1);
    uint32_t* d_split_off = pp_ensure_pooled<uint32_t>(C.split_off, raw_total + 1);
    uint32_t* d_tu_ccnt_f = C.tu_ccnt_final.ensure<uint32_t>(num_tus + 1);
    uint32_t* d_tu_coff_f = C.tu_coff_final.ensure<uint32_t>(num_tus + 1);
    CUDA_CHECK(cudaMemsetAsync(d_split_cnt + raw_total, 0, sizeof(uint32_t), 0));

    pp::launch_pp_compact_chunks(num_tus, d_raw_chunks, d_tu_ccnt, d_tu_coff, max_chunks_per_tu, d_raw_flat);

    uint32_t total_chunks = 0;
    if (raw_total > 0) {
        pp::launch_pp_presplit_count(raw_total, d_raw_flat, (const uint32_t*)C.gap_sub_cnt.ptr, C.num_vfs_gaps, d_split_cnt);
        gpu_prim::exclusive_sum(C.cub_tmp, d_split_cnt, d_split_off, raw_total + 1);

        GPUCC_TIMED_SYNC("pp.p15_total_chunks", 4, "D2H", CUDA_CHECK(cudaMemcpy(&total_chunks, d_split_off + raw_total, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        PpChunk* d_fc_tmp = C.flat_chunks.ensure<PpChunk>(total_chunks + 1);
        pp::launch_pp_presplit_emit(
            raw_total, d_raw_flat, (const uint32_t*)C.gap_sub_off.ptr, (const uint32_t*)C.gap_sub_cnt.ptr,
            (const VfsSubChunk*)C.vfs_subchunks.ptr, C.num_vfs_gaps, d_split_off, d_fc_tmp);
        pp::launch_pp_remap_tu_chunks(num_tus, d_tu_coff, d_split_off, d_tu_coff_f, d_tu_ccnt_f);
    } else {
        CUDA_CHECK(cudaMemsetAsync(d_tu_coff_f, 0, sizeof(uint32_t) * (num_tus + 1), 0));
        CUDA_CHECK(cudaMemsetAsync(d_tu_ccnt_f, 0, sizeof(uint32_t) * (num_tus + 1), 0));
    }
    if (tr) cudaEventRecord(et3);

    if (!save_as_pchs) {
        C.last_num_tus = num_tus;
        C.last_total_chunks = total_chunks;
        C.last_heavy_hdrs = heavy_hdrs;
    }

    PpChunk*  d_flat_chunks = C.flat_chunks.ensure<PpChunk>(total_chunks + 1);
    uint32_t* d_cout_len    = C.cout_len.ensure<uint32_t>(total_chunks + 1);
    uint32_t* d_cout_off    = C.cout_off.ensure<uint32_t>(total_chunks + 1);
    uint64_t* d_stage_off   = pp_ensure_pooled<uint64_t>(C.stage_off, total_chunks + 1);
    CUDA_CHECK(cudaMemsetAsync(d_cout_len, 0, sizeof(uint32_t) * (total_chunks + 1), 0));
    d_tu_coff = d_tu_coff_f;
    d_tu_ccnt = d_tu_ccnt_f;

    // 100% GPU Tile Construction (ZERO h_tu_coff D2H sync, ZERO CPU loop, ZERO h_tiles H2D copy!)
    uint32_t max_tiles = (total_chunks >> 7) + num_tus + 1u;
    PpTile* d_tiles = C.tiles.ensure<PpTile>(max_tiles);
    CUDA_CHECK(cudaMemsetAsync(d_cnts + 18, 0, sizeof(uint32_t), 0));
    if (total_chunks > 0) {
        pp::launch_pp_build_tiles(num_tus, d_tu_coff, d_tu_ccnt, d_tiles, d_cnts + 18);
    }
    if (obs) cudaEventRecord(eo_bt);

    // Pass 2: Fast Resolve + Dedup + Expand Misses + Gather
    uint32_t max_wb  = sm_cnt * 6u;
    uint32_t wblocks = (max_tiles < max_wb) ? max_tiles : max_wb;
    if (wblocks < 1) wblocks = 1;
    uint32_t* d_miss_cids  = pp_ensure_pooled<uint32_t>(C.miss_cids, total_chunks + 1);
    uint64_t* d_stage_bump = (uint64_t*)(d_cnts + 8);
    CUDA_CHECK(cudaMemsetAsync(d_cnts + 6, 0, 10 * sizeof(uint32_t), 0));

    uint32_t* d_hcb = (uint32_t*)C.hcache_bumps.ptr;
    PpHdrCacheDev hc{
        (uint32_t*)C.hcache_state.ptr,
        (HdrCacheMeta*)C.hcache_meta.ptr,
        (HdrCacheDep*)C.hcache_deps.ptr,
        d_hcb + 1,
        C.hcache_deps_cap,
        (char*)C.hcache_buf.ptr,
        d_hcb + 0,
        C.hcache_buf_cap,
        (const uint32_t*)C.global_bloom.ptr,
        C.hcache_buckets - 1u,
        C.hc_hdr_off_bias,
        C.hc_skip_fid0
    };
    if (tr) CUDA_CHECK(cudaMemsetAsync(d_hcb + 2, 0, sizeof(uint32_t) * 14, 0));

    uint32_t num_misses = 0;
    uint32_t tr_nh = 0, tr_nu = 0, tr_nd = 0, tr_nr = 0;
    cudaEvent_t et_fr = nullptr, et_exp1 = nullptr;
    if (tr) { cudaEventCreate(&et_fr); cudaEventCreate(&et_exp1); }
    char* d_stage_buf = (char*)C.stage_buf.ptr;

    if (total_chunks > 0) {
        pp::launch_pp_fast_resolve(
            wblocks, sh, hc, d_states, d_flat_chunks, d_tiles, 0u, d_cnts + 18, d_cnts + 6,
            d_cout_len, d_stage_off, d_miss_cids, d_cnts + 7, tr ? (d_hcb + 2) : nullptr);
        if (tr) cudaEventRecord(et_fr);
        GPUCC_TIMED_SYNC("pp.p2_num_misses", 4, "D2H", CUDA_CHECK(cudaMemcpy(&num_misses, d_cnts + 7, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        if (num_misses > 0) {
            uint64_t stage_cap = (uint64_t)num_misses * 8192ULL + (64ULL * 1024 * 1024);
            if (stage_cap < 128ULL * 1024 * 1024) stage_cap = 128ULL * 1024 * 1024;
            if (stage_cap > 512ULL * 1024 * 1024) stage_cap = 512ULL * 1024 * 1024;
            d_stage_buf = pp_ensure_pooled<char>(C.stage_buf, stage_cap);
            const uint32_t exp_scratch_sz = 524288u;
            const uint32_t worker_out_cap = 393216u;

            auto launch_expand_tu_sorted = [&](const uint32_t* d_h, uint32_t n_h,
                                               const uint32_t* d_u, uint32_t n_u,
                                               const uint32_t* d_e, uint32_t n_e,
                                               uint32_t* d_next_m) {
                uint32_t tot_m = n_h + n_u + n_e;
                if (tot_m == 0u) return;
                const uint32_t* d_feed = d_u;
                if (num_tus > 1u && tot_m > 256u) {
                    uint32_t* d_hcnt = C.tu_hcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_ucnt = C.tu_mcnt.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hoff = C.tu_hoff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_uoff = C.tu_moff.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_hpos = C.tu_hpos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_upos = C.tu_upos.ensure<uint32_t>(num_tus + 1);
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    CUDA_CHECK(cudaMemsetAsync(d_hcnt, 0, sizeof(uint32_t) * (num_tus + 1), 0));
                    CUDA_CHECK(cudaMemsetAsync(d_ucnt, 0, sizeof(uint32_t) * (num_tus + 1), 0));
                    CUDA_CHECK(cudaMemsetAsync(d_hpos, 0, sizeof(uint32_t) * (num_tus + 1), 0));
                    CUDA_CHECK(cudaMemsetAsync(d_upos, 0, sizeof(uint32_t) * (num_tus + 1), 0));

                    pp::launch_pp_count_tu_misses(tot_m, d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hcnt, d_ucnt);
                    size_t tbm = 0;
                    gpu_prim::exclusive_sum_u32(nullptr, tbm, d_ucnt, d_uoff, num_tus + 1);
                    void* d_tmpm = C.cub_tmp.ensure<uint8_t>(tbm + 16);
                    if (n_h > 0u) gpu_prim::exclusive_sum_u32(d_tmpm, tbm, d_hcnt, d_hoff, num_tus + 1);
                    gpu_prim::exclusive_sum_u32(d_tmpm, tbm, d_ucnt, d_uoff, num_tus + 1);
                    pp::launch_pp_scatter_tu_misses(tot_m, d_flat_chunks, d_h, n_h, d_u, n_u, d_e, n_e, d_hoff, d_uoff, d_hpos, d_upos, d_scid);
                    d_feed = d_scid;
                } else if (n_h > 0u || n_e > 0u) {
                    uint32_t* d_scid = C.sorted_cids.ensure<uint32_t>(tot_m + 1);
                    if (n_h > 0u) CUDA_CHECK(cudaMemcpyAsync(d_scid, d_h, sizeof(uint32_t) * n_h, cudaMemcpyDeviceToDevice, 0));
                    if (n_u > 0u) CUDA_CHECK(cudaMemcpyAsync(d_scid + n_h, d_u, sizeof(uint32_t) * n_u, cudaMemcpyDeviceToDevice, 0));
                    if (n_e > 0u) CUDA_CHECK(cudaMemcpyAsync(d_scid + n_h + n_u, d_e, sizeof(uint32_t) * n_e, cudaMemcpyDeviceToDevice, 0));
                    d_feed = d_scid;
                }

                uint32_t ew = (tot_m < max_exp_w) ? tot_m : max_exp_w;
                char* d_exp_scr   = pp_ensure_pooled<char>(C.exp_scr, (size_t)ew * exp_scratch_sz);
                char* d_wout      = pp_ensure_pooled<char>(C.worker_out, (size_t)ew * worker_out_cap);
                PpCallCache* d_cc = pp_ensure_pooled<PpCallCache>(C.exp_ccache, ew);
                char* d_cct       = pp_ensure_pooled<char>(C.exp_cc_text, (size_t)ew * PP_CCACHE_TEXT_CAP);
                CUDA_CHECK(cudaMemsetAsync(d_cc, 0, sizeof(PpCallCache) * ew, 0));
                pp::launch_pp_expand_misses(
                    ew, vfs, sh, hc, d_states, d_flat_chunks, d_feed, tot_m, d_next_m,
                    d_exp_scr, exp_scratch_sz, d_wout, worker_out_cap, d_stage_buf, d_stage_bump, stage_cap,
                    d_cout_len, d_stage_off, tr ? (d_hcb + 2) : nullptr, d_cc, d_cct);
            };

            if (num_misses > 256u) {
                uint32_t* d_dht   = C.dedup_ht.ensure<uint32_t>(65536u);
                uint32_t* d_heavy = pp_ensure_pooled<uint32_t>(C.heavy_cids, num_misses);
                uint32_t* d_uniq  = pp_ensure_pooled<uint32_t>(C.uniq_cids, num_misses);
                uint32_t* d_dup   = pp_ensure_pooled<uint32_t>(C.dup_cids, num_misses);
                uint32_t* d_rem   = pp_ensure_pooled<uint32_t>(C.rem_cids, num_misses);
                CUDA_CHECK(cudaMemsetAsync(d_dht, 0, 65536u * sizeof(uint32_t), 0));
                CUDA_CHECK(cudaMemsetAsync(d_cnts + 11, 0, 6 * sizeof(uint32_t), 0));

                pp::launch_pp_dedup_misses(
                    num_misses, vfs.d_data, (const uint32_t*)C.sheavy_bloom.ptr,
                    d_flat_chunks, d_miss_cids, d_dht,
                    d_heavy, d_cnts + 15, d_uniq, d_cnts + 11, d_dup, d_cnts + 12);
                uint32_t h_ud[5] = {};
                GPUCC_TIMED_SYNC("pp.p2_dedup_cnts", 20, "D2H", CUDA_CHECK(cudaMemcpy(h_ud, d_cnts + 11, sizeof(uint32_t) * 5, cudaMemcpyDeviceToHost)));
                uint32_t n_uniq = h_ud[0], n_dup = h_ud[1], n_heavy = h_ud[4];
                tr_nh = n_heavy; tr_nu = n_uniq; tr_nd = n_dup;

                bool two_stage_dup = (n_dup >= 2048u);
                uint32_t n_extra1 = two_stage_dup ? 0u : n_dup;
                launch_expand_tu_sorted(d_heavy, n_heavy, d_uniq, n_uniq, n_extra1 ? d_dup : nullptr, n_extra1, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
                if (two_stage_dup) {
                    pp::launch_pp_recheck_dups(
                        n_dup, sh, hc, d_states, d_flat_chunks, d_dup,
                        d_cout_len, d_stage_off, d_rem, d_cnts + 13, tr ? (d_hcb + 2) : nullptr);
                    uint32_t n_rem = 0;
                    CUDA_CHECK(cudaMemcpy(&n_rem, d_cnts + 13, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    tr_nr = n_rem;
                    if (n_rem > 0) {
                        launch_expand_tu_sorted(nullptr, 0u, d_rem, n_rem, nullptr, 0u, d_cnts + 14);
                    }
                }
            } else {
                launch_expand_tu_sorted(nullptr, 0u, d_miss_cids, num_misses, nullptr, 0u, d_cnts + 10);
                if (tr) cudaEventRecord(et_exp1);
            }
        } else {
            if (tr) cudaEventRecord(et_exp1);
        }
    } else {
        if (tr) { cudaEventRecord(et_fr); cudaEventRecord(et_exp1); }
    }
    if (tr) cudaEventRecord(et2);

    gpu_prim::exclusive_sum(C.cub_tmp, d_cout_len, d_cout_off, total_chunks + 1);
    if (obs) cudaEventRecord(eo_sc);
    uint32_t total_pp_bytes = 0;
    GPUCC_TIMED_SYNC("pp.gather_total_bytes", 4, "D2H", CUDA_CHECK(cudaMemcpy(&total_pp_bytes, d_cout_off + total_chunks, sizeof(uint32_t), cudaMemcpyDeviceToHost)));

    if (total_pp_bytes + 64u > ts.src_cap) {
        if (ts.d_src) cudaFree(ts.d_src);
        ts.src_cap = total_pp_bytes + (total_pp_bytes >> 3) + 65536u;
        CUDA_CHECK(cudaMalloc(&ts.d_src, ts.src_cap));
    }
    ts.src_size = total_pp_bytes;

    if (total_chunks > 0) {
        pp::launch_pp_gather_chunks(
            sm_cnt * 4u, vfs.d_data, sh.tmpl_pp_buf, hc.buf, d_stage_buf,
            d_flat_chunks, d_cout_len, d_cout_off, d_stage_off, total_chunks, ts.d_src);
    }
    if (obs) cudaEventRecord(eo_gath);
    pp::launch_pp_fill_tu_offsets(num_tus, d_tu_coff, d_tu_ccnt, d_cout_off, d_tus);

    CUDA_CHECK(cudaEventRecord(C.e1));
    GPUCC_TIMED_SYNC("pp.end_ev_sync", 0, "EvSync", CUDA_CHECK(cudaEventSynchronize(C.e1)));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    if (rec_incs && d_inc_bits && dep_cap) {
        dep_cap->inc_words_per_tu = inc_words;
        dep_cap->tu_inc_bits.resize((size_t)num_tus * inc_words);
        CUDA_CHECK(cudaMemcpy(dep_cap->tu_inc_bits.data(), d_inc_bits,
                              sizeof(uint32_t) * (size_t)num_tus * inc_words, cudaMemcpyDeviceToHost));
        if (!g_pp_tmpl_fids_host.empty()) {
            uint32_t copy_w = (inc_words < (uint32_t)g_pp_tmpl_fids_host.size())
                                  ? inc_words : (uint32_t)g_pp_tmpl_fids_host.size();
            for (uint32_t t = 0; t < num_tus; t++) {
                uint32_t* row = dep_cap->tu_inc_bits.data() + (size_t)t * inc_words;
                for (uint32_t w = 0; w < copy_w; w++) row[w] |= g_pp_tmpl_fids_host[w];
            }
        }
    }

    if (obs) {
        g_pp_obs_stage_off.resize(total_chunks);
        if (total_chunks > 0) {
            CUDA_CHECK(cudaMemcpy(g_pp_obs_stage_off.data(), d_stage_off,
                                  sizeof(uint64_t) * total_chunks, cudaMemcpyDeviceToHost));
        }
        uint32_t h_num_fb_obs = 0;
        CUDA_CHECK(cudaMemcpy(&h_num_fb_obs, d_cnts + 16, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        float o_cl=0, o_fa=0, o_fb=0, o_p15=0, o_bt=0, o_p2=0, o_sc=0, o_ga=0, o_ft=0;
        cudaEventElapsedTime(&o_cl, C.e0, eo_cl);
        cudaEventElapsedTime(&o_fa, eo_cl, eo_fast);
        cudaEventElapsedTime(&o_fb, eo_fast, eo_fb);
        if (tr) {
            cudaEventElapsedTime(&o_p15, eo_fb, et3);
            cudaEventElapsedTime(&o_bt, et3, eo_bt);
            cudaEventElapsedTime(&o_p2, eo_bt, et2);
            cudaEventElapsedTime(&o_sc, et2, eo_sc);
        } else {
            cudaEventElapsedTime(&o_bt, eo_fb, eo_bt);
            cudaEventElapsedTime(&o_sc, eo_bt, eo_sc);
        }
        cudaEventElapsedTime(&o_ga, eo_sc, eo_gath);
        cudaEventElapsedTime(&o_ft, eo_gath, C.e1);
        uint32_t h_hcb2[2] = {};
        CUDA_CHECK(cudaMemcpy(h_hcb2, d_hcb, sizeof(h_hcb2), cudaMemcpyDeviceToHost));
        fprintf(stderr, "[OBS-PP] tus=%u raw_chunks=%u flat_chunks=%u pp_bytes=%u (%.2fMB) num_fb=%u num_misses=%u hcache_buf=%.2fMB hcache_deps=%u | clone=%.2fms fast=%.2fms fb=%.2fms p1.5=%.2fms tiles=%.2fms p2=%.2fms cscan=%.2fms gather=%.2fms fill_tu=%.2fms tot=%.2fms\n",
                num_tus, raw_total, total_chunks, total_pp_bytes, total_pp_bytes / 1048576.0,
                h_num_fb_obs, num_misses, h_hcb2[0] / 1048576.0, h_hcb2[1],
                o_cl, o_fa, o_fb, o_p15, o_bt, o_p2, o_sc, o_ga, o_ft, ms);
        fflush(stderr);
        cudaEventDestroy(eo_cl); cudaEventDestroy(eo_fast); cudaEventDestroy(eo_fb);
        cudaEventDestroy(eo_bt); cudaEventDestroy(eo_sc); cudaEventDestroy(eo_gath);
    }
    // Reclaim large PP-only transient scratch buffers asynchronously via CUDA mempool (zero OS page teardown!)
    if (!save_as_pchs && !keep_macros && num_tus >= 256u) {
        const bool keep_stage_off = gpucc_exp_headers_enabled();
        pp_release_pooled(C.all_macros);
        pp_release_pooled(C.all_hash);
        pp_release_pooled(C.raw_chunks);
        pp_release_pooled(C.raw_flat_chunks);
        pp_release_pooled(C.stage_buf);
        if (!keep_stage_off) {
            pp_release_pooled(C.stage_off);
            C.stage_off_deferred_release = false;
        } else {
            C.stage_off_deferred_release = true;
        }
        pp_release_pooled(C.exp_scr);
        pp_release_pooled(C.worker_out);
        pp_release_pooled(C.exp_ccache);
        pp_release_pooled(C.exp_cc_text);
        pp_release_pooled(C.miss_cids);
        pp_release_pooled(C.heavy_cids);
        pp_release_pooled(C.uniq_cids);
        pp_release_pooled(C.dup_cids);
        pp_release_pooled(C.rem_cids);
        pp_release_pooled(C.split_cnt);
        pp_release_pooled(C.split_off);
        if (num_tus > g_pp_max_seen_tus) {
            g_pp_max_seen_tus = num_tus;
            size_t mfree = 0, mtotal = 0;
            if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess && mfree < (4096ULL << 20)) {
                cudaMemPool_t pool = nullptr;
                if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool) {
                    uint64_t used = 0;
                    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
                    cudaMemPoolTrimTo(pool, (size_t)(used + (256ULL << 20)));
                }
            }
        }
    }
    if (tr) {
        float m0 = 0, m1 = 0, m15 = 0, m2 = 0, m3 = 0, m2_fr = 0, m2_e1 = 0, m2_e2 = 0;
        cudaEventElapsedTime(&m0, C.e0, et0);
        cudaEventElapsedTime(&m1, et0, et1);
        cudaEventElapsedTime(&m15, et1, et3);
        cudaEventElapsedTime(&m2, et3, et2);
        cudaEventElapsedTime(&m2_fr, et3, et_fr);
        cudaEventElapsedTime(&m2_e1, et_fr, et_exp1);
        cudaEventElapsedTime(&m2_e2, et_exp1, et2);
        cudaEventElapsedTime(&m3, et2, C.e1);
        cudaEventDestroy(et_fr); cudaEventDestroy(et_exp1);
        uint32_t hcs[16] = {};
        CUDA_CHECK(cudaMemcpy(hcs, d_hcb, sizeof(uint32_t) * 16, cudaMemcpyDeviceToHost));
        char slow_path[256] = "?";
        if (hcs[11] < vfs.num_files) {
            VfsFileEntry fe{};
            CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + hcs[11], sizeof(fe), cudaMemcpyDeviceToHost));
            uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
            CUDA_CHECK(cudaMemcpy(slow_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
            slow_path[pl] = '\0';
        }
        fprintf(stderr, "[TRACE-PP-SPLIT] Pass0=%.2fms | Pass1=%.2fms | Pass1.5=%.2fms | Pass2=%.2fms[fr=%.2f e1=%.2f e2=%.2f H=%u U=%u D=%u R=%u] | Gather=%.2fms (chunks=%u pp=%uB hit=%u fill=%u raw=%u vfail=%u dovf=%u st3=%u nhdr=%u busy=%u slow=%uKclk@fid=%u:%u(%u->%uB)[%s] buf=%.1fMB deps=%u)\n",
                m0, m1, m15, m2, m2_fr, m2_e1, m2_e2, tr_nh, tr_nu, tr_nd, tr_nr, m3, total_chunks, total_pp_bytes,
                hcs[2], hcs[3], hcs[8], hcs[4], hcs[5], hcs[6], hcs[7], hcs[9],
                hcs[10], hcs[11], hcs[14], hcs[12], hcs[13], slow_path,
                hcs[0] / 1048576.0, hcs[1]);
        if (d_p1_prof) {
            uint32_t p1[16] = {};
            CUDA_CHECK(cudaMemcpy(p1, d_p1_prof, sizeof(p1), cudaMemcpyDeviceToHost));
            char p1_path[256] = "?";
            if (p1[1] < vfs.num_files) {
                VfsFileEntry fe{};
                CUDA_CHECK(cudaMemcpy(&fe, vfs.d_files + p1[1], sizeof(fe), cudaMemcpyDeviceToHost));
                uint32_t pl = fe.path_len < 255 ? fe.path_len : 255;
                CUDA_CHECK(cudaMemcpy(p1_path, vfs.d_paths + fe.path_off, pl, cudaMemcpyDeviceToHost));
                p1_path[pl] = '\0';
            }
            char fb_txt[96] = "";
            if (p1[12] > 0 && p1[13] < vfs.data_size && p1[14] > 0) {
                uint32_t fl = p1[14] < 95 ? p1[14] : 95;
                if (p1[13] + fl > vfs.data_size) fl = vfs.data_size - p1[13];
                CUDA_CHECK(cudaMemcpy(fb_txt, vfs.d_data + p1[13], fl, cudaMemcpyDeviceToHost));
                for (uint32_t k = 0; k < fl; k++) if (fb_txt[k] == '\n' || fb_txt[k] == '\r') fb_txt[k] = ' ';
                fb_txt[fl] = '\0';
            }
            uint32_t p1b[4] = {};
            if (C.p1_hdr_bumps.ptr) CUDA_CHECK(cudaMemcpy(p1b, C.p1_hdr_bumps.ptr, sizeof(p1b), cudaMemcpyDeviceToHost));
            fprintf(stderr, "[TRACE-PP-P1] slow_tu=%uKclk@fid=%u[%s] (gap=%uKclk def=%uKclk inc=%uKclk if=%uKclk[dir=%u fb=%u fbKclk=%u maxFb=%uKclk:\"%s\"] dirs=%u gapB=%u chunks=%u p1hdr[hit=%u fill=%u acts=%u])\n",
                    p1[0], p1[1], p1_path, p1[2], p1[3], p1[4], p1[5], p1[9], p1[10], p1[11], p1[12], fb_txt, p1[6], p1[7], p1[8], p1b[2], p1b[3], p1b[0]);
            if (getenv("GPUCC_TRACE_P1HDR") && C.p1_hdr_state.ptr && vfs.num_files <= 256) {
                std::vector<uint32_t> hst(vfs.num_files);
                std::vector<PpP1HdrMeta> hmt(vfs.num_files);
                std::vector<uint8_t> hpg(vfs.num_files);
                std::vector<VfsFileEntry> hfe(vfs.num_files);
                CUDA_CHECK(cudaMemcpy(hst.data(), C.p1_hdr_state.ptr, vfs.num_files * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hmt.data(), C.p1_hdr_meta.ptr, vfs.num_files * sizeof(PpP1HdrMeta), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hpg.data(), C.file_pure_guard.ptr, vfs.num_files, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hfe.data(), vfs.d_files, vfs.num_files * sizeof(VfsFileEntry), cudaMemcpyDeviceToHost));
                for (uint32_t fi = 1; fi < vfs.num_files; fi++) {
                    if (hst[fi] == 3u || (hst[fi] == 0u && hpg[fi] == 0)) {
                        char fp[256] = {};
                        uint32_t pl = hfe[fi].path_len < 255 ? hfe[fi].path_len : 255;
                        CUDA_CHECK(cudaMemcpy(fp, vfs.d_paths + hfe[fi].path_off, pl, cudaMemcpyDeviceToHost));
                        fprintf(stderr, "  [P1HDR] fid=%u st=%u pg=%u gh=%llx act_cnt=0x%x dep_cnt=0x%x %s\n",
                                fi, hst[fi], (unsigned)hpg[fi], (unsigned long long)hfe[fi].guard_hash,
                                hmt[fi].act_cnt, hmt[fi].dep_cnt, fp);
                    }
                }
            }
        }
        fflush(stderr);
        cudaEventDestroy(et0); cudaEventDestroy(et1); cudaEventDestroy(et2); cudaEventDestroy(et3);
    }
    out_ms = ms;
}

void run_gpu_pp_refresh_pch_states(
    const GpuVfs& vfs,
    TuDesc* d_pch_tus, uint32_t num_pchs,
    double& out_ms)
{
    out_ms = 0.0;
    if (num_pchs == 0) return;
    GpuPpCache& C = g_pp_cache;
    C.init_events();

    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);
    CUDA_CHECK(cudaEventRecord(C.e0));

    pp_ensure_vfs_pass0(vfs, heavy_hdrs, linux_hdrs, 0u);

    const uint32_t hash_cap_per_tu   = C.tmpl_hash_cap;
    const uint32_t max_macros_per_tu = linux_hdrs ? 49152u : 16384u;
    const uint32_t once_words        = C.tmpl_once_words;
    const uint32_t max_chunks_per_tu = 65536u;
    const uint32_t skel_scratch_sz   = 65536u;

    PpTuState* d_states = nullptr;
    init_wave_tu_states(C, num_pchs, hash_cap_per_tu, max_macros_per_tu, once_words, d_states);
    char*     d_skel_scr   = C.skel_scr.ensure<char>((size_t)num_pchs * skel_scratch_sz);
    PpChunk*  d_raw_chunks = C.raw_chunks.ensure<PpChunk>((size_t)num_pchs * max_chunks_per_tu);
    uint32_t* d_tu_ccnt    = C.tu_ccnt.ensure<uint32_t>(num_pchs + 1);
    uint32_t* d_cnts       = C.counters.ensure<uint32_t>(20);

    CUDA_CHECK(cudaMemset(d_tu_ccnt, 0, (num_pchs + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_cnts + 5, 0, 15 * sizeof(uint32_t)));

    pp::launch_pp_clone_template(
        num_pchs, (const PpTuState*)C.tmpl_state.ptr, nullptr, nullptr, d_states, once_words);

    PpVfsShared  sh   = make_vfs_shared(C);
    PpP1HdrCache p1h  = make_p1_hdr_cache(C);
    PpIfFbCache  iffb = make_if_fb_cache(C);

    pp::launch_pp_skeleton(
        num_pchs, vfs, sh, d_pch_tus, num_pchs, d_cnts + 5, d_states, d_skel_scr, skel_scratch_sz,
        (const VfsDirEntry*)C.dirs.ptr, C.total_dirs, (const uint32_t*)C.fdir_s.ptr,
        (const uint32_t*)C.fdir_e.ptr, (const uint32_t*)C.fbase_nl.ptr,
        (const uint8_t*)C.file_pure_guard.ptr,
        d_raw_chunks, d_tu_ccnt, max_chunks_per_tu, nullptr, nullptr, p1h, once_words, iffb);

    save_pch_tu_states(C, d_states, num_pchs, hash_cap_per_tu, max_macros_per_tu, once_words);

    CUDA_CHECK(cudaEventRecord(C.e1));
    GPUCC_TIMED_SYNC("pp.end_ev_sync", 0, "EvSync", CUDA_CHECK(cudaEventSynchronize(C.e1)));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, C.e0, C.e1));
    out_ms = ms;
}

namespace {

static constexpr uint32_t PP0_CACHE_MAGIC   = 0x30505047u; // "GPP0"
static constexpr uint32_t PP0_CACHE_VERSION = 2u;
static constexpr uint32_t PPHC_CACHE_MAGIC   = 0x43485047u; // "GPHC"
static constexpr uint32_t PPHC_CACHE_VERSION = 3u;

struct PphcCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_files;
    uint32_t total_dirs;
    uint32_t hcache_buckets;
    uint32_t hcache_buf_used;
    uint32_t hcache_deps_used;
    uint32_t p1_acts_used;
    uint32_t p1_deps_used;
    uint32_t iffb_deps_used;
    uint64_t ext_offs[11];
    uint64_t ext_lens[11];
    uint64_t total_file_size;
};

struct Pp0CacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_files;
    uint32_t data_size;
    uint32_t predefs_len;
    uint32_t num_pchs;
    uint32_t total_dirs;
    uint32_t num_vfs_gaps;
    uint32_t num_vmd_defs;
    uint32_t tmpl_hash_cap;
    uint32_t tmpl_once_words;
    uint32_t tmpl_pp_len;
    uint32_t base_vmd_cnts[4];
    uint32_t base_vmd_caps[4];
    uint32_t base_if_bc_used;
    uint32_t base_if_bc_cap;
    uint32_t base_total_vfs_sub;
    uint32_t base_vfs_sub_cap;
    uint32_t pch_max_macros;
    uint32_t num_extents;
    uint64_t total_file_size;
};

struct Pp0ExtentDesc {
    uint32_t buf_id;
    uint32_t sub_idx; // for buf_id == 22 (pch_macros per-PCH slice)
    uint64_t file_off;
    uint64_t byte_len;
};

inline uint64_t pp0_align64(uint64_t v, uint64_t a) { return (v + (a - 1u)) & ~(a - 1u); }

} // namespace

bool pp_try_load_persistent_pass0_and_pchs(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi,
    double& out_ms)
{
    out_ms = 0.0;
    if (num_pchs == 0 || !gpucc::cache::is_cache_enabled() || gpucc::cache::is_cold_cache()) return false;
    if (vfs_stat_hash == 0) return false;

    auto t0 = std::chrono::high_resolution_clock::now();
    std::string hex = gpucc::cache::make_pp0_hex_key(
        compile_flags, num_pchs, vfs.num_files, vfs.data_size, vfs.predefs_len,
        vfs_stat_hash, pch_sig_lo, pch_sig_hi);
    std::string fname = "pp0_" + hex + ".gpp0";
    bool from_l2 = false;
    std::string l2_path;
    int fd = gpucc::cache::open_two_tier_read(fname, from_l2, l2_path);
    if (fd < 0) return false;

    struct stat st{};
    Pp0CacheHeader hdr{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        (uint64_t)st.st_size < sizeof(hdr) ||
        !gpucc::cache::pread_exact(fd, &hdr, sizeof(hdr), 0) ||
        hdr.magic != PP0_CACHE_MAGIC ||
        hdr.version != PP0_CACHE_VERSION ||
        hdr.num_files != vfs.num_files ||
        hdr.data_size != vfs.data_size ||
        hdr.predefs_len != vfs.predefs_len ||
        hdr.num_pchs != num_pchs ||
        hdr.total_file_size != (uint64_t)st.st_size ||
        hdr.num_extents > 1024u) {
        ::close(fd);
        return false;
    }

    PpTuState h_tmpl_st{};
    std::vector<PpTuState> h_pch_st(num_pchs);
    std::vector<Pp0ExtentDesc> descs(hdr.num_extents);
    uint64_t off = sizeof(hdr);
    if (!gpucc::cache::pread_exact(fd, &h_tmpl_st, sizeof(PpTuState), off)) { ::close(fd); return false; }
    off += sizeof(PpTuState);
    if (!gpucc::cache::pread_exact(fd, h_pch_st.data(), sizeof(PpTuState) * num_pchs, off)) { ::close(fd); return false; }
    off += sizeof(PpTuState) * num_pchs;
    if (hdr.num_extents > 0 &&
        !gpucc::cache::pread_exact(fd, descs.data(), sizeof(Pp0ExtentDesc) * hdr.num_extents, off)) {
        ::close(fd);
        return false;
    }

    GpuPpCache& C = g_pp_cache;
    C.init_events();
    bool linux_hdrs = (vfs.num_force_inc > 0);
    bool heavy_hdrs = (vfs.num_files > 400 || linux_hdrs);

    C.total_dirs        = hdr.total_dirs;
    C.num_vfs_gaps      = hdr.num_vfs_gaps;
    C.num_vmd_defs      = hdr.num_vmd_defs;
    C.tmpl_hash_cap     = hdr.tmpl_hash_cap;
    C.tmpl_once_words   = hdr.tmpl_once_words;
    C.tmpl_pp_len       = hdr.tmpl_pp_len;
    for (int i = 0; i < 4; i++) {
        C.base_vmd_cnts[i] = hdr.base_vmd_cnts[i];
        C.base_vmd_caps[i] = hdr.base_vmd_caps[i];
    }
    C.base_if_bc_used    = hdr.base_if_bc_used;
    C.base_if_bc_cap     = hdr.base_if_bc_cap;
    C.base_total_vfs_sub = hdr.base_total_vfs_sub;
    C.base_vfs_sub_cap   = hdr.base_vfs_sub_cap;
    C.hdr_snap_valid     = false;
    C.hc_hdr_off_bias    = 0;
    C.hc_skip_fid0       = 0u;

    // Ensure all Pass-0 + Template + PCH PpTuState VRAM buffers
    auto* d_dirs    = C.dirs.ensure<VfsDirEntry>(hdr.total_dirs + 1u);
    auto* d_fdir_s  = C.fdir_s.ensure<uint32_t>(vfs.num_files + 1u);
    auto* d_fdir_e  = C.fdir_e.ensure<uint32_t>(vfs.num_files + 1u);
    auto* d_fbase   = C.fbase_nl.ensure<uint32_t>(vfs.num_files + 1u);
    auto* d_pure_g  = C.file_pure_guard.ensure<uint8_t>(vfs.num_files + 1u);
    auto* d_gcnt    = C.gap_sub_cnt.ensure<uint32_t>(hdr.num_vfs_gaps + 1u);
    auto* d_goff    = C.gap_sub_off.ensure<uint32_t>(hdr.num_vfs_gaps + 1u);
    auto* d_vsub    = C.vfs_subchunks.ensure<VfsSubChunk>(hdr.base_vfs_sub_cap ? hdr.base_vfs_sub_cap : 1u);
    auto* d_defs    = C.vmd_defs.ensure<VfsMacroDef>(hdr.base_vmd_caps[0] ? hdr.base_vmd_caps[0] : 1u);
    auto* d_params  = C.vmd_params.ensure<VfsMacroParam>(hdr.base_vmd_caps[1] ? hdr.base_vmd_caps[1] : 1u);
    auto* d_text    = C.vmd_text.ensure<char>((hdr.base_vmd_caps[2] ? hdr.base_vmd_caps[2] : 16u) + 16u);
    auto* d_nr_segs = C.vmd_nr_segs.ensure<VfsNrSeg>(hdr.base_vmd_caps[3] ? hdr.base_vmd_caps[3] : 1u);
    auto* d_gbloom  = C.global_bloom.ensure<uint32_t>(PP_GBLOOM_WORDS);
    auto* d_ubloom  = C.undef_bloom.ensure<uint32_t>(PP_UBLOOM_WORDS);
    auto* d_hbloom  = C.heavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    auto* d_shbloom = C.sheavy_bloom.ensure<uint32_t>(PP_HBLOOM_WORDS);
    auto* d_if_bc   = C.if_bc.ensure<IfBcInst>(hdr.base_if_bc_cap ? hdr.base_if_bc_cap : 1u);
    auto* d_thash   = C.tmpl_hash.ensure<uint16_t>(hdr.tmpl_hash_cap);
    auto* d_tmacros = C.tmpl_macros.ensure<PpMacroVer>(h_tmpl_st.max_macros ? h_tmpl_st.max_macros : 1u);
    auto* d_tbloom  = C.tmpl_bloom.ensure<uint32_t>(PP_BLOOM_WORDS);
    auto* d_tonce   = C.tmpl_once.ensure<uint32_t>(hdr.tmpl_once_words);
    auto* d_tstate  = C.tmpl_state.ensure<PpTuState>(1);
    char* d_tpp     = (hdr.tmpl_pp_len > 0u) ? C.tmpl_pp_buf.ensure<char>(hdr.tmpl_pp_len + 16u) : nullptr;

    auto* dp_hash   = C.pch_hash.ensure<uint16_t>((size_t)num_pchs * hdr.tmpl_hash_cap);
    auto* dp_macros = C.pch_macros.ensure<PpMacroVer>((size_t)num_pchs * hdr.pch_max_macros);
    auto* dp_bloom  = C.pch_bloom.ensure<uint32_t>((size_t)num_pchs * PP_BLOOM_WORDS);
    auto* dp_once   = C.pch_once.ensure<uint32_t>((size_t)num_pchs * hdr.tmpl_once_words);
    auto* dp_states = C.pch_states.ensure<PpTuState>(num_pchs);

    std::vector<gpucc::cache::VramExtent> exts;
    exts.reserve(descs.size());
    auto map_ptr = [&](const Pp0ExtentDesc& d) -> uint8_t* {
        switch (d.buf_id) {
            case 0:  return (uint8_t*)d_dirs;
            case 1:  return (uint8_t*)d_fdir_s;
            case 2:  return (uint8_t*)d_fdir_e;
            case 3:  return (uint8_t*)d_fbase;
            case 4:  return (uint8_t*)d_pure_g;
            case 5:  return (uint8_t*)d_gcnt;
            case 6:  return (uint8_t*)d_goff;
            case 7:  return (uint8_t*)d_vsub;
            case 8:  return (uint8_t*)d_defs;
            case 9:  return (uint8_t*)d_params;
            case 10: return (uint8_t*)d_text;
            case 11: return (uint8_t*)d_nr_segs;
            case 12: return (uint8_t*)d_gbloom;
            case 13: return (uint8_t*)d_ubloom;
            case 14: return (uint8_t*)d_hbloom;
            case 15: return (uint8_t*)d_shbloom;
            case 16: return (uint8_t*)d_if_bc;
            case 17: return (uint8_t*)d_thash;
            case 18: return (uint8_t*)d_tmacros;
            case 19: return (uint8_t*)d_tbloom;
            case 20: return (uint8_t*)d_tonce;
            case 21: return (uint8_t*)d_tpp;
            case 22: return (uint8_t*)dp_hash;
            case 23: return (d.sub_idx < num_pchs) ? (uint8_t*)(dp_macros + (size_t)d.sub_idx * hdr.pch_max_macros) : nullptr;
            case 24: return (uint8_t*)dp_bloom;
            case 25: return (uint8_t*)dp_once;
            default: return nullptr;
        }
    };
    for (const auto& d : descs) {
        if (d.byte_len == 0) continue;
        uint8_t* dst = map_ptr(d);
        if (!dst) { ::close(fd); return false; }
        exts.push_back({d.file_off, dst, (size_t)d.byte_len});
    }

    // Rebase 4 pointers inside tmpl_state and pch_states[0..K-1] on CPU (~1 us!)
    h_tmpl_st.hash_head   = d_thash;
    h_tmpl_st.macros      = d_tmacros;
    h_tmpl_st.bloom       = d_tbloom;
    h_tmpl_st.pragma_once = d_tonce;
    for (uint32_t k = 0; k < num_pchs; k++) {
        h_pch_st[k].hash_head   = dp_hash   + (size_t)k * hdr.tmpl_hash_cap;
        h_pch_st[k].macros      = dp_macros + (size_t)k * hdr.pch_max_macros;
        h_pch_st[k].bloom       = dp_bloom  + (size_t)k * PP_BLOOM_WORDS;
        h_pch_st[k].pragma_once = dp_once   + (size_t)k * hdr.tmpl_once_words;
    }

    const bool fast_startup = gpucc::exp_i::startup_enabled();
    C.pphc_loaded_from_disk = false;
    C.pphc_loaded_hc_buf = 0;
    C.pphc_loaded_p1_acts = 0;

    // Pre-probe pphc_*.gphc header under startup mode so we skip redundant 136MB memset + stream sync
    std::string hc_fname = "pphc_" + hex + ".gphc";
    bool hc_l2 = false;
    std::string hc_l2_path;
    int hfd = fast_startup ? gpucc::cache::open_two_tier_read(hc_fname, hc_l2, hc_l2_path) : -1;
    PphcCacheHeader hhdr{};
    bool pre_valid_hc = false;
    if (hfd >= 0) {
        init_pass0_caches(C, vfs, heavy_hdrs, true);
        struct stat hst{};
        const size_t exp_p1_slots = ((size_t)vfs.num_files + 1u) * 2u;
        pre_valid_hc =
            (::fstat(hfd, &hst) == 0 && S_ISREG(hst.st_mode) &&
             (uint64_t)hst.st_size >= sizeof(hhdr) &&
             gpucc::cache::pread_exact(hfd, &hhdr, sizeof(hhdr), 0) &&
             hhdr.magic == PPHC_CACHE_MAGIC &&
             hhdr.version == PPHC_CACHE_VERSION &&
             hhdr.total_file_size == (uint64_t)hst.st_size &&
             hhdr.num_files == vfs.num_files &&
             hhdr.total_dirs == C.total_dirs &&
             hhdr.hcache_buckets == C.hcache_buckets &&
             hhdr.ext_lens[4] == exp_p1_slots * sizeof(uint32_t) &&
             hhdr.ext_lens[5] == exp_p1_slots * sizeof(PpP1HdrMeta) &&
             hhdr.hcache_buf_used <= C.hcache_buf_cap &&
             hhdr.hcache_deps_used <= C.hcache_deps_cap &&
             hhdr.p1_acts_used <= C.p1_hdr_acts_cap &&
             hhdr.p1_deps_used <= C.p1_hdr_deps_cap &&
             hhdr.iffb_deps_used <= C.if_fb_deps_cap);
        if (!pre_valid_hc) {
            ::close(hfd);
            hfd = -1;
            init_pass0_caches(C, vfs, heavy_hdrs, false);
        }
    } else {
        init_pass0_caches(C, vfs, heavy_hdrs, false);
    }

    CUDA_CHECK(cudaMemcpyAsync(d_tstate, &h_tmpl_st, sizeof(PpTuState), cudaMemcpyHostToDevice, 0));
    CUDA_CHECK(cudaMemcpyAsync(dp_states, h_pch_st.data(), sizeof(PpTuState) * num_pchs, cudaMemcpyHostToDevice, 0));

    bool ok = gpucc::cache::pread_to_vram_parallel(fd, exts, hdr.total_file_size);
    ::close(fd);
    if (!ok) {
        if (hfd >= 0) ::close(hfd);
        pp_invalidate_cache();
        return false;
    }
    if (from_l2) gpucc::cache::promote_l2_to_l1(l2_path, fname);

    // Opportunistically load warm Pass-1/Pass-2 header caches (p1_hdr + hcache + if_fb) if persisted!
    {
        if (!fast_startup) {
            hfd = gpucc::cache::open_two_tier_read(hc_fname, hc_l2, hc_l2_path);
        }
        if (hfd >= 0) {
            bool valid_hc = pre_valid_hc;
            if (!fast_startup) {
                struct stat hst{};
                const size_t exp_p1_slots = ((size_t)vfs.num_files + 1u) * 2u;
                valid_hc =
                    (::fstat(hfd, &hst) == 0 && S_ISREG(hst.st_mode) &&
                     (uint64_t)hst.st_size >= sizeof(hhdr) &&
                     gpucc::cache::pread_exact(hfd, &hhdr, sizeof(hhdr), 0) &&
                     hhdr.magic == PPHC_CACHE_MAGIC &&
                     hhdr.version == PPHC_CACHE_VERSION &&
                     hhdr.total_file_size == (uint64_t)hst.st_size &&
                     hhdr.num_files == vfs.num_files &&
                     hhdr.total_dirs == C.total_dirs &&
                     hhdr.hcache_buckets == C.hcache_buckets &&
                     hhdr.ext_lens[4] == exp_p1_slots * sizeof(uint32_t) &&
                     hhdr.ext_lens[5] == exp_p1_slots * sizeof(PpP1HdrMeta) &&
                     hhdr.hcache_buf_used <= C.hcache_buf_cap &&
                     hhdr.hcache_deps_used <= C.hcache_deps_cap &&
                     hhdr.p1_acts_used <= C.p1_hdr_acts_cap &&
                     hhdr.p1_deps_used <= C.p1_hdr_deps_cap &&
                     hhdr.iffb_deps_used <= C.if_fb_deps_cap);
            }
            if (valid_hc) {
                uint8_t* ptrs[11] = {
                    (uint8_t*)C.hcache_state.ptr,
                    (uint8_t*)C.hcache_meta.ptr,
                    (uint8_t*)C.hcache_deps.ptr,
                    (uint8_t*)C.hcache_buf.ptr,
                    (uint8_t*)C.p1_hdr_state.ptr,
                    (uint8_t*)C.p1_hdr_meta.ptr,
                    (uint8_t*)C.p1_hdr_acts.ptr,
                    (uint8_t*)C.p1_hdr_deps.ptr,
                    (uint8_t*)C.if_fb_state.ptr,
                    (uint8_t*)C.if_fb_meta.ptr,
                    (uint8_t*)C.if_fb_deps.ptr
                };
                std::vector<gpucc::cache::VramExtent> hc_exts;
                hc_exts.reserve(11);
                for (int i = 0; i < 11; i++) {
                    if (hhdr.ext_lens[i] > 0 && ptrs[i]) {
                        hc_exts.push_back({hhdr.ext_offs[i], ptrs[i], (size_t)hhdr.ext_lens[i]});
                    }
                }
                if (!pre_valid_hc) {
                    // Wait for init_pass0_caches async memsets before overwriting via non-blocking copy streams
                    CUDA_CHECK(cudaStreamSynchronize(0));
                }
                if (gpucc::cache::pread_to_vram_parallel(hfd, hc_exts, hhdr.total_file_size)) {
                    uint32_t hcb[16] = {};
                    hcb[0] = hhdr.hcache_buf_used;
                    hcb[1] = hhdr.hcache_deps_used;
                    uint32_t p1b[8] = {};
                    p1b[0] = hhdr.p1_acts_used;
                    p1b[1] = hhdr.p1_deps_used;
                    uint32_t ifb[4] = {};
                    ifb[0] = hhdr.iffb_deps_used;
                    CUDA_CHECK(cudaMemcpyAsync(C.hcache_bumps.ptr, hcb, sizeof(hcb), cudaMemcpyHostToDevice, 0));
                    CUDA_CHECK(cudaMemcpyAsync(C.p1_hdr_bumps.ptr, p1b, sizeof(p1b), cudaMemcpyHostToDevice, 0));
                    CUDA_CHECK(cudaMemcpyAsync(C.if_fb_bump.ptr,   ifb, sizeof(ifb), cudaMemcpyHostToDevice, 0));
                    C.pphc_loaded_from_disk = true;
                    C.pphc_loaded_hc_buf    = hhdr.hcache_buf_used;
                    C.pphc_loaded_p1_acts   = hhdr.p1_acts_used;
                    if (hc_l2) gpucc::cache::promote_l2_to_l1(hc_l2_path, hc_fname);
                } else {
                    // Clean reset on partial failure
                    init_pass0_caches(C, vfs, heavy_hdrs, false);
                }
            }
            ::close(hfd);
        }
    }

    C.cached_vfs_data    = vfs.d_data;
    C.cached_num_files   = vfs.num_files;
    C.cached_predefs_len = vfs.predefs_len;
    C.num_pch_states     = num_pchs;

    auto t1 = std::chrono::high_resolution_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return true;
}

void pp_save_persistent_pass0_and_pchs(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi)
{
    GpuPpCache& C = g_pp_cache;
    if (num_pchs == 0 || !gpucc::cache::is_cache_enabled() || vfs_stat_hash == 0) return;
    if (C.cached_vfs_data != vfs.d_data || C.num_pch_states != num_pchs) return;

    PpTuState h_tmpl_st{};
    std::vector<PpTuState> h_pch_st(num_pchs);
    if (cudaMemcpy(&h_tmpl_st, C.tmpl_state.ptr, sizeof(PpTuState), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(h_pch_st.data(), C.pch_states.ptr, sizeof(PpTuState) * num_pchs, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    uint32_t pch_max_macros = h_pch_st[0].max_macros;
    if (pch_max_macros == 0) return;

    std::string hex = gpucc::cache::make_pp0_hex_key(
        compile_flags, num_pchs, vfs.num_files, vfs.data_size, vfs.predefs_len,
        vfs_stat_hash, pch_sig_lo, pch_sig_hi);
    std::string fname = "pp0_" + hex + ".gpp0";

    std::vector<Pp0ExtentDesc> descs;
    std::vector<gpucc::cache::VramExtent> exts;
    auto add_buf = [&](uint32_t id, uint32_t sub, const void* ptr, size_t nbytes) {
        if (!ptr || nbytes == 0) return;
        descs.push_back({id, sub, 0u, (uint64_t)nbytes});
        exts.push_back({0u, (uint8_t*)ptr, nbytes});
    };

    add_buf(0,  0, C.dirs.ptr,            sizeof(VfsDirEntry) * (C.total_dirs + 1u));
    add_buf(1,  0, C.fdir_s.ptr,          sizeof(uint32_t) * (vfs.num_files + 1u));
    add_buf(2,  0, C.fdir_e.ptr,          sizeof(uint32_t) * (vfs.num_files + 1u));
    add_buf(3,  0, C.fbase_nl.ptr,        sizeof(uint32_t) * (vfs.num_files + 1u));
    add_buf(4,  0, C.file_pure_guard.ptr, sizeof(uint8_t)  * (vfs.num_files + 1u));
    add_buf(5,  0, C.gap_sub_cnt.ptr,     sizeof(uint32_t) * (C.num_vfs_gaps + 1u));
    add_buf(6,  0, C.gap_sub_off.ptr,     sizeof(uint32_t) * (C.num_vfs_gaps + 1u));
    add_buf(7,  0, C.vfs_subchunks.ptr,   sizeof(VfsSubChunk) * (C.base_total_vfs_sub + 1u));
    add_buf(8,  0, C.vmd_defs.ptr,        sizeof(VfsMacroDef) * C.base_vmd_cnts[0]);
    add_buf(9,  0, C.vmd_params.ptr,      sizeof(VfsMacroParam) * C.base_vmd_cnts[1]);
    add_buf(10, 0, C.vmd_text.ptr,        (size_t)C.base_vmd_cnts[2] + 16u);
    add_buf(11, 0, C.vmd_nr_segs.ptr,     sizeof(VfsNrSeg) * C.base_vmd_cnts[3]);
    add_buf(12, 0, C.global_bloom.ptr,    sizeof(uint32_t) * PP_GBLOOM_WORDS);
    add_buf(13, 0, C.undef_bloom.ptr,     sizeof(uint32_t) * PP_UBLOOM_WORDS);
    add_buf(14, 0, C.heavy_bloom.ptr,     sizeof(uint32_t) * PP_HBLOOM_WORDS);
    add_buf(15, 0, C.sheavy_bloom.ptr,    sizeof(uint32_t) * PP_HBLOOM_WORDS);
    add_buf(16, 0, C.if_bc.ptr,           sizeof(IfBcInst) * C.base_if_bc_used);
    add_buf(17, 0, C.tmpl_hash.ptr,       sizeof(uint16_t) * C.tmpl_hash_cap);
    uint32_t t_nm = (h_tmpl_st.num_macros <= h_tmpl_st.max_macros) ? h_tmpl_st.num_macros : h_tmpl_st.max_macros;
    add_buf(18, 0, C.tmpl_macros.ptr,     sizeof(PpMacroVer) * t_nm);
    add_buf(19, 0, C.tmpl_bloom.ptr,      sizeof(uint32_t) * PP_BLOOM_WORDS);
    add_buf(20, 0, C.tmpl_once.ptr,       sizeof(uint32_t) * C.tmpl_once_words);
    if (C.tmpl_pp_len > 0u) add_buf(21, 0, C.tmpl_pp_buf.ptr, C.tmpl_pp_len);
    add_buf(22, 0, C.pch_hash.ptr,        sizeof(uint16_t) * (size_t)num_pchs * C.tmpl_hash_cap);
    for (uint32_t k = 0; k < num_pchs; k++) {
        uint32_t nm = (h_pch_st[k].num_macros <= pch_max_macros) ? h_pch_st[k].num_macros : pch_max_macros;
        const PpMacroVer* p = (const PpMacroVer*)C.pch_macros.ptr + (size_t)k * pch_max_macros;
        add_buf(23, k, p, sizeof(PpMacroVer) * nm);
    }
    add_buf(24, 0, C.pch_bloom.ptr,       sizeof(uint32_t) * (size_t)num_pchs * PP_BLOOM_WORDS);
    add_buf(25, 0, C.pch_once.ptr,        sizeof(uint32_t) * (size_t)num_pchs * C.tmpl_once_words);

    size_t meta_sz = sizeof(Pp0CacheHeader) + sizeof(PpTuState) + sizeof(PpTuState) * num_pchs +
                     sizeof(Pp0ExtentDesc) * descs.size();
    uint64_t cur_off = pp0_align64(meta_sz, 4096u);
    for (size_t i = 0; i < descs.size(); i++) {
        descs[i].file_off = cur_off;
        exts[i].file_off  = cur_off;
        cur_off = pp0_align64(cur_off + descs[i].byte_len, 64u);
    }

    Pp0CacheHeader hdr{};
    hdr.magic              = PP0_CACHE_MAGIC;
    hdr.version            = PP0_CACHE_VERSION;
    hdr.num_files          = vfs.num_files;
    hdr.data_size          = vfs.data_size;
    hdr.predefs_len        = vfs.predefs_len;
    hdr.num_pchs           = num_pchs;
    hdr.total_dirs         = C.total_dirs;
    hdr.num_vfs_gaps       = C.num_vfs_gaps;
    hdr.num_vmd_defs       = C.num_vmd_defs;
    hdr.tmpl_hash_cap      = C.tmpl_hash_cap;
    hdr.tmpl_once_words    = C.tmpl_once_words;
    hdr.tmpl_pp_len        = C.tmpl_pp_len;
    for (int i = 0; i < 4; i++) {
        hdr.base_vmd_cnts[i] = C.base_vmd_cnts[i];
        hdr.base_vmd_caps[i] = C.base_vmd_caps[i];
    }
    hdr.base_if_bc_used    = C.base_if_bc_used;
    hdr.base_if_bc_cap     = C.base_if_bc_cap;
    hdr.base_total_vfs_sub = C.base_total_vfs_sub;
    hdr.base_vfs_sub_cap   = C.base_vfs_sub_cap;
    hdr.pch_max_macros     = pch_max_macros;
    hdr.num_extents        = (uint32_t)descs.size();
    hdr.total_file_size    = cur_off;

    std::vector<uint8_t> hbuf(meta_sz);
    size_t pos = 0;
    memcpy(hbuf.data() + pos, &hdr, sizeof(hdr)); pos += sizeof(hdr);
    memcpy(hbuf.data() + pos, &h_tmpl_st, sizeof(PpTuState)); pos += sizeof(PpTuState);
    memcpy(hbuf.data() + pos, h_pch_st.data(), sizeof(PpTuState) * num_pchs); pos += sizeof(PpTuState) * num_pchs;
    if (!descs.empty()) memcpy(hbuf.data() + pos, descs.data(), sizeof(Pp0ExtentDesc) * descs.size());

    gpucc::cache::write_two_tier_vram_file(fname, hbuf.data(), hbuf.size(), exts, cur_off);
}

void pp_save_persistent_hdr_caches(
    const GpuVfs& vfs,
    uint32_t num_pchs,
    uint32_t compile_flags,
    uint64_t vfs_stat_hash,
    uint64_t pch_sig_lo,
    uint64_t pch_sig_hi)
{
    GpuPpCache& C = g_pp_cache;
    if (num_pchs == 0 || !gpucc::cache::is_cache_enabled() || vfs_stat_hash == 0) return;
    if (C.cached_vfs_data != vfs.d_data || C.num_pch_states != num_pchs) return;
    if (!C.hcache_bumps.ptr || !C.p1_hdr_bumps.ptr || !C.if_fb_bump.ptr) return;

    uint32_t hcb[4] = {}, p1b[4] = {}, ifb[4] = {};
    if (cudaMemcpy(hcb, C.hcache_bumps.ptr, sizeof(hcb), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(p1b, C.p1_hdr_bumps.ptr, sizeof(p1b), cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(ifb, C.if_fb_bump.ptr,   sizeof(ifb), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    uint32_t hc_buf_used  = (hcb[0] <= C.hcache_buf_cap)  ? hcb[0] : C.hcache_buf_cap;
    uint32_t hc_deps_used = (hcb[1] <= C.hcache_deps_cap) ? hcb[1] : C.hcache_deps_cap;
    uint32_t p1_acts_used = (p1b[0] <= C.p1_hdr_acts_cap) ? p1b[0] : C.p1_hdr_acts_cap;
    uint32_t p1_deps_used = (p1b[1] <= C.p1_hdr_deps_cap) ? p1b[1] : C.p1_hdr_deps_cap;
    uint32_t if_deps_used = (ifb[0] <= C.if_fb_deps_cap)  ? ifb[0] : C.if_fb_deps_cap;
    if (hc_buf_used < (1u << 20)) return; // Only persist substantial warm header caches (>= 1 MiB)
    if (gpucc::exp_i::startup_enabled() && C.pphc_loaded_from_disk) {
        // Warm cache hit: skip re-downloading & rewriting 136MB pphc unless header caches grew substantially
        if (hc_buf_used <= C.pphc_loaded_hc_buf + (512u << 10) &&
            p1_acts_used <= C.pphc_loaded_p1_acts + 4096u) {
            return;
        }
    }

    std::string hex = gpucc::cache::make_pp0_hex_key(
        compile_flags, num_pchs, vfs.num_files, vfs.data_size, vfs.predefs_len,
        vfs_stat_hash, pch_sig_lo, pch_sig_hi);
    std::string fname = "pphc_" + hex + ".gphc";

    PphcCacheHeader hdr{};
    hdr.magic            = PPHC_CACHE_MAGIC;
    hdr.version          = PPHC_CACHE_VERSION;
    hdr.num_files        = vfs.num_files;
    hdr.total_dirs       = C.total_dirs;
    hdr.hcache_buckets   = C.hcache_buckets;
    hdr.hcache_buf_used  = hc_buf_used;
    hdr.hcache_deps_used = hc_deps_used;
    hdr.p1_acts_used     = p1_acts_used;
    hdr.p1_deps_used     = p1_deps_used;
    hdr.iffb_deps_used   = if_deps_used;

    const size_t hc_slots   = (size_t)C.hcache_buckets * 2u;
    const size_t p1_slots   = ((size_t)vfs.num_files + 1u) * 2u;
    const size_t iffb_slots = ((size_t)C.total_dirs + 1u) * 2u;
    const void* ptrs[11] = {
        C.hcache_state.ptr, C.hcache_meta.ptr, C.hcache_deps.ptr, C.hcache_buf.ptr,
        C.p1_hdr_state.ptr, C.p1_hdr_meta.ptr, C.p1_hdr_acts.ptr, C.p1_hdr_deps.ptr,
        C.if_fb_state.ptr,  C.if_fb_meta.ptr,  C.if_fb_deps.ptr
    };
    size_t lens[11] = {
        hc_slots * sizeof(uint32_t),
        hc_slots * sizeof(HdrCacheMeta),
        (size_t)hc_deps_used * sizeof(HdrCacheDep),
        (size_t)hc_buf_used,
        p1_slots * sizeof(uint32_t),
        p1_slots * sizeof(PpP1HdrMeta),
        (size_t)p1_acts_used * sizeof(PpP1Act),
        (size_t)p1_deps_used * sizeof(HdrCacheDep),
        iffb_slots * sizeof(uint32_t),
        iffb_slots * sizeof(PpIfFbMeta),
        (size_t)if_deps_used * sizeof(HdrCacheDep)
    };

    uint64_t cur_off = pp0_align64(sizeof(hdr), 4096u);
    std::vector<gpucc::cache::VramExtent> exts;
    exts.reserve(11);
    for (int i = 0; i < 11; i++) {
        hdr.ext_offs[i] = cur_off;
        hdr.ext_lens[i] = (uint64_t)lens[i];
        if (lens[i] > 0 && ptrs[i]) {
            exts.push_back({cur_off, (uint8_t*)ptrs[i], lens[i]});
            cur_off = pp0_align64(cur_off + lens[i], 64u);
        }
    }
    hdr.total_file_size = cur_off;
    gpucc::cache::write_two_tier_vram_file(fname, &hdr, sizeof(hdr), exts, cur_off);
}
