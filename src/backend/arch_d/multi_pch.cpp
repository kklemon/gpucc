#include "core/compiler_api.hpp"
#include "core/dev_utils.cuh"
#include "core/macros.hpp"
#include "backend/arch_d/arch_d_pool.hpp"
#include "backend/decl/decl_pass.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

void gpu_build_multi_pch(
    const GpuVfs& vfs,
    const std::vector<int32_t>& synth_pch_fids,
    uint32_t compile_flags,
    GpuPchContext& out_pch,
    double& out_ms)
{
    out_ms = 0.0;
    uint32_t K = (uint32_t)synth_pch_fids.size();
    if (K == 0) return;
    auto t0 = std::chrono::high_resolution_clock::now();

    std::vector<TuDesc> h_ptus(K);
    for (uint32_t k = 0; k < K; k++) {
        memset(&h_ptus[k], 0, sizeof(TuDesc));
        h_ptus[k].tu_id = k;
        h_ptus[k].vfs_file_id = synth_pch_fids[k];
    }
    TuDesc* d_ptus = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ptus, sizeof(TuDesc) * K));
    CUDA_CHECK(cudaMemcpy(d_ptus, h_ptus.data(), sizeof(TuDesc) * K, cudaMemcpyHostToDevice));

    double fe_ms = 0.0;
    gpu_run_frontend_pchs(vfs, d_ptus, K, out_pch.pch_ts, fe_ms);

    // Single-slab VRAM allocation for ALL K PCH TuEnvs (per-PCH token average + compact K>=8 sizing!)
    auto ta0 = std::chrono::high_resolution_clock::now();
    uint32_t avg_pch_toks = out_pch.pch_ts.total_tokens / (K ? K : 1u);
    bool small_pch = (avg_pch_toks < 60000u);
    bool wide_pch  = (!small_pch && K >= 8u);
    const uint32_t P_TYPES  = small_pch ? 8192  : (wide_pch ? 40960 : 49152);
    const uint32_t P_FIELDS = small_pch ? 16384 : (wide_pch ? 49152 : 98304);
    const uint32_t P_PARAMS = small_pch ? 16384 : (wide_pch ? 57344 : 98304);
    const uint32_t P_SYMS   = small_pch ? 8192  : (wide_pch ? 45056 : 49152);
    const uint32_t P_RODATA = small_pch ? (64 * 1024) : (wide_pch ? (64 * 1024) : (256 * 1024));
    const uint32_t P_DATA   = small_pch ? (64 * 1024) : (wide_pch ? (128 * 1024) : (256 * 1024));
    const uint32_t P_DRELOC = small_pch ? 2048  : (wide_pch ? 4096 : 8192);
    const uint32_t P_SYNTH  = small_pch ? (16 * 1024) : (wide_pch ? (32 * 1024) : (64 * 1024));
    const uint32_t P_ASMTXT = small_pch ? (16 * 1024) : (wide_pch ? (48 * 1024) : (64 * 1024));
    const uint32_t P_JOBS   = small_pch ? 4096  : (wide_pch ? 20480 : 24576);

    auto align256 = [](size_t v) -> size_t { return (v + 255u) & ~size_t(255u); };
    size_t off_types   = 0;
    size_t off_fields  = align256(off_types   + sizeof(TypeRec) * K * P_TYPES);
    size_t off_params  = align256(off_fields  + sizeof(FieldRec) * K * P_FIELDS);
    size_t off_rodata  = align256(off_params  + sizeof(FuncParamRec) * K * P_PARAMS);
    size_t off_drelocs = align256(off_rodata  + (size_t)K * P_RODATA);
    size_t off_synth   = align256(off_drelocs + sizeof(RelocRec) * K * P_DRELOC);
    size_t off_csecs   = align256(off_synth   + (size_t)K * P_SYNTH);
    size_t off_cdata   = align256(off_csecs   + sizeof(CustomSecRec) * K * MAX_CUSTOM_SECS_TU);
    size_t off_asmtxt  = align256(off_cdata   + sizeof(CustomDataItem) * K * MAX_CDATA_ITEMS_TU);
    size_t off_envs    = align256(off_asmtxt  + (size_t)K * P_ASMTXT);
    size_t off_jobs    = align256(off_envs    + sizeof(TuEnv) * K);
    // Group 0xFF-initialized hash tables contiguously -> ONE cudaMemsetAsync!
    size_t off_shash   = align256(off_jobs    + sizeof(FuncJob) * K * P_JOBS);
    size_t off_thash   = align256(off_shash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    size_t end_ff      = align256(off_thash   + sizeof(int32_t) * K * TU_SYM_HASH_CAP);
    // Group 0x00-initialized slabs contiguously -> ONE cudaMemsetAsync!
    size_t off_data    = end_ff;
    size_t off_syms    = align256(off_data    + (size_t)K * P_DATA);
    size_t off_fcnt    = align256(off_syms    + sizeof(SymRec) * K * P_SYMS);
    size_t total_slab  = align256(off_fcnt    + sizeof(uint32_t) * K);

    uint8_t* d_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, total_slab));
    out_pch.d_slab_types   = d_slab + off_types;
    out_pch.d_slab_fields  = d_slab + off_fields;
    out_pch.d_slab_params  = d_slab + off_params;
    out_pch.d_slab_rodata  = d_slab + off_rodata;
    out_pch.d_slab_drelocs = d_slab + off_drelocs;
    out_pch.d_slab_synth   = d_slab + off_synth;
    out_pch.d_slab_csecs   = d_slab + off_csecs;
    out_pch.d_slab_cdata   = d_slab + off_cdata;
    out_pch.d_slab_asmtxt  = d_slab + off_asmtxt;
    out_pch.d_pch_envs     = d_slab + off_envs;
    out_pch.d_pch_raw_jobs = d_slab + off_jobs;
    out_pch.d_slab_shash   = d_slab + off_shash;
    out_pch.d_slab_thash   = d_slab + off_thash;
    out_pch.d_slab_data    = d_slab + off_data;
    out_pch.d_slab_syms    = d_slab + off_syms;
    out_pch.d_pch_fcnt     = (uint32_t*)(d_slab + off_fcnt);

    // Lazy-zero discipline: rodata/data/syms are initialized on allocation; only hash tables & fcnt need memset!
    CUDA_CHECK(cudaMemsetAsync(d_slab + off_shash, 0xFF, end_ff - off_shash));
    CUDA_CHECK(cudaMemsetAsync(out_pch.d_pch_fcnt, 0x00, sizeof(uint32_t) * K));

    std::vector<TuEnv> hp(K);
    for (uint32_t k = 0; k < K; k++) {
        TuEnv& e = hp[k];
        memset(&e, 0, sizeof(e));
        e.types           = (TypeRec*)out_pch.d_slab_types     + (size_t)k * P_TYPES;   e.max_types       = P_TYPES;
        e.fields          = (FieldRec*)out_pch.d_slab_fields   + (size_t)k * P_FIELDS;  e.max_fields      = P_FIELDS;
        e.params          = (FuncParamRec*)out_pch.d_slab_params + (size_t)k * P_PARAMS; e.max_params     = P_PARAMS;
        e.syms            = (SymRec*)out_pch.d_slab_syms       + (size_t)k * P_SYMS;    e.max_syms        = P_SYMS;
        e.sym_hash        = (int32_t*)out_pch.d_slab_shash     + (size_t)k * TU_SYM_HASH_CAP;
        e.tag_hash        = (int32_t*)out_pch.d_slab_thash     + (size_t)k * TU_SYM_HASH_CAP;
        e.rodata          = (uint8_t*)out_pch.d_slab_rodata    + (size_t)k * P_RODATA;  e.rodata_cap      = P_RODATA;
        e.data            = (uint8_t*)out_pch.d_slab_data      + (size_t)k * P_DATA;    e.data_cap        = P_DATA;
        e.data_relocs     = (RelocRec*)out_pch.d_slab_drelocs  + (size_t)k * P_DRELOC;  e.max_data_relocs = P_DRELOC;
        e.synth_names     = (char*)out_pch.d_slab_synth        + (size_t)k * P_SYNTH;   e.synth_cap       = P_SYNTH;
        e.single_threaded = 1u;
        e.compile_flags   = compile_flags;
        e.custom_secs     = (CustomSecRec*)out_pch.d_slab_csecs  + (size_t)k * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = (CustomDataItem*)out_pch.d_slab_cdata + (size_t)k * MAX_CDATA_ITEMS_TU; e.max_cdata_items = MAX_CDATA_ITEMS_TU;
        e.asm_text        = (char*)out_pch.d_slab_asmtxt       + (size_t)k * P_ASMTXT;  e.asm_text_cap    = P_ASMTXT;
        e.wave_src        = out_pch.pch_ts.d_src;
        e.pch_src         = out_pch.pch_ts.d_src;
    }
    CUDA_CHECK(cudaMemcpy(out_pch.d_pch_envs, hp.data(), sizeof(TuEnv) * K, cudaMemcpyHostToDevice));

    arch_d::ArchDPool& P = arch_d::g_arch_d_pool;
    const uint32_t sm_cnt_p = (uint32_t)gpu_dev_info().sm_count;
    uint32_t p_struct_w = small_pch ? ((sm_cnt_p < 64u) ? sm_cnt_p : 64u) : (sm_cnt_p * 4u);
    uint32_t p_scr_cnt  = (K > p_struct_w) ? K : p_struct_w;
    if (p_scr_cnt < 16u) p_scr_cnt = 16u;
    DeclScratch* d_dscr = P.decl_scratches.ensure<DeclScratch>(p_scr_cnt);
    uint32_t* d_next = P.bumps.ensure<uint32_t>(32);
    uint32_t max_pch_def = (out_pch.pch_ts.total_tokens / 8u) + 8192u;
    if (max_pch_def > 1024u * 1024u) max_pch_def = 1024u * 1024u;
    DeferredFuncDecl* d_pch_def = P.deferred_decls.ensure<DeferredFuncDecl>(max_pch_def);
    uint32_t max_pch_dstr = (out_pch.pch_ts.total_tokens / 16u) + 4096u;
    if (max_pch_dstr > 262144u) max_pch_dstr = 262144u;
    DeferredStructDef* d_pch_dstr = P.deferred_structs.ensure<DeferredStructDef>(max_pch_dstr);
    uint32_t* d_pch_pa = P.pend_a.ensure<uint32_t>(max_pch_dstr);
    uint32_t* d_pch_pb = P.pend_b.ensure<uint32_t>(max_pch_dstr);
    uint32_t max_pch_dinit = 8192u;
    DeferredGlobalInit* d_pch_dinit = P.deferred_inits.ensure<DeferredGlobalInit>(max_pch_dinit);
    CUDA_CHECK(cudaMemsetAsync(d_next + 8, 0, sizeof(uint32_t) * 24));
    auto ta1 = std::chrono::high_resolution_clock::now();
    bool tr_p = (getenv("GPUCC_TRACE") != nullptr);
    cudaEvent_t pe0 = nullptr, pe1 = nullptr, pe2 = nullptr, pe3 = nullptr;
    if (tr_p) {
        CUDA_CHECK(cudaEventCreate(&pe0)); CUDA_CHECK(cudaEventCreate(&pe1));
        CUDA_CHECK(cudaEventCreate(&pe2)); CUDA_CHECK(cudaEventCreate(&pe3));
        CUDA_CHECK(cudaEventRecord(pe0));
    }
    ensure_cuda_stack_size(GPUCC_DECL_STACK_SIZE);
    arch_d::launch_decl_pass(
        K, out_pch.pch_ts, d_ptus, nullptr, K, d_next + 8,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS,
        out_pch.d_pch_fcnt, d_dscr, d_pch_def, d_next + 9, max_pch_def,
        d_pch_dstr, d_next + 10, max_pch_dstr, nullptr,
        d_pch_dinit, d_next + 17, max_pch_dinit);
    if (tr_p) CUDA_CHECK(cudaEventRecord(pe1));
    arch_d::launch_decl_deferred_structs(
        p_struct_w, out_pch.pch_ts, d_pch_dstr, d_next + 10, max_pch_dstr, d_next + 16,
        (TuEnv*)out_pch.d_pch_envs, d_dscr);
    arch_d::launch_layout_deferred_structs(
        (max_pch_dstr + 127u) / 128u, d_pch_dstr, d_next + 10, max_pch_dstr,
        (TuEnv*)out_pch.d_pch_envs, 2u, 0u, d_pch_pa, d_next + 20);
    uint32_t h_pch_pend = 0u;
    CUDA_CHECK(cudaMemcpy(&h_pch_pend, d_next + 20, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_pch_pend > max_pch_dstr) h_pch_pend = max_pch_dstr;
    uint32_t* d_ppin = d_pch_pa;
    uint32_t* d_ppout = d_pch_pb;
    uint32_t* d_ppcnt = d_next + 21;
    for (uint32_t lp = 1u; lp < 32u && h_pch_pend > 0u; lp++) {
        CUDA_CHECK(cudaMemsetAsync(d_ppcnt, 0, sizeof(uint32_t)));
        arch_d::launch_layout_deferred_structs_list(
            (h_pch_pend + 127u) / 128u, d_pch_dstr, d_ppin, h_pch_pend, max_pch_dstr,
            (TuEnv*)out_pch.d_pch_envs, lp + 2u, (lp == 31u) ? 1u : 0u,
            (lp == 31u) ? nullptr : d_ppout, (lp == 31u) ? nullptr : d_ppcnt);
        if (lp == 31u) break;
        CUDA_CHECK(cudaMemcpy(&h_pch_pend, d_ppcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (h_pch_pend > max_pch_dstr) h_pch_pend = max_pch_dstr;
        std::swap(d_ppin, d_ppout);
        d_ppcnt = (d_ppcnt == d_next + 21) ? (d_next + 20) : (d_next + 21);
    }
    if (tr_p) CUDA_CHECK(cudaEventRecord(pe2));
    arch_d::launch_decl_deferred_funcs(
        sm_cnt_p * 16u, out_pch.pch_ts, d_pch_def, d_next + 9, max_pch_def,
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, P_JOBS);
    arch_d::launch_decl_deferred_inits(
        sm_cnt_p * 6u, out_pch.pch_ts, d_pch_dinit, nullptr, d_next + 17, max_pch_dinit, d_next + 18,
        (TuEnv*)out_pch.d_pch_envs);
    arch_d::launch_clear_sym_hash_ro((TuEnv*)out_pch.d_pch_envs, K);
    if (tr_p) {
        CUDA_CHECK(cudaEventRecord(pe3));
        CUDA_CHECK(cudaEventSynchronize(pe3));
        float m3a = 0, m3s = 0, m3f = 0;
        CUDA_CHECK(cudaEventElapsedTime(&m3a, pe0, pe1));
        CUDA_CHECK(cudaEventElapsedTime(&m3s, pe1, pe2));
        CUDA_CHECK(cudaEventElapsedTime(&m3f, pe2, pe3));
        double alloc_ms = std::chrono::duration<double, std::milli>(ta1 - ta0).count();
        uint32_t h_cnts[2] = {};
        CUDA_CHECK(cudaMemcpy(h_cnts, d_next + 9, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE-PCH-SPLIT] alloc=%.2fms | 3A=%.2fms | 3B-Struct=%.2fms(n=%u) | 3B-Func=%.2fms(n=%u)\n",
                alloc_ms, m3a, m3s, h_cnts[1], m3f, h_cnts[0]);
        fflush(stderr);
        cudaEventDestroy(pe0); cudaEventDestroy(pe1); cudaEventDestroy(pe2); cudaEventDestroy(pe3);
    }
    arch_d::launch_tag_pch_env_offsets(
        (TuEnv*)out_pch.d_pch_envs, (FuncJob*)out_pch.d_pch_raw_jobs, out_pch.d_pch_fcnt, K, P_JOBS);

    std::vector<TuEnv> hp_post(K);
    CUDA_CHECK(cudaMemcpy(hp_post.data(), out_pch.d_pch_envs, sizeof(TuEnv) * K, cudaMemcpyDeviceToHost));
    uint32_t max_syms = 0;
    for (uint32_t k = 0; k < K; k++) {
        if (hp_post[k].num_syms > max_syms) max_syms = hp_post[k].num_syms;
    }
    out_pch.h_pch_src.clear();
    cudaFree(d_ptus);

    out_pch.num_pchs     = K;
    out_pch.pch_max_jobs = P_JOBS;
    out_pch.max_pch_syms = max_syms;
    auto t1 = std::chrono::high_resolution_clock::now();
    out_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (getenv("GPUCC_TRACE")) {
        fprintf(stderr, "[TRACE-PCH] Built %u PCHs in %.2fms (fe=%.2fms, decl=%.2fms, pch_toks=%u, pch_src=%.2fMB, max_syms=%u)\n",
                K, out_ms, fe_ms, out_ms - fe_ms, out_pch.pch_ts.total_tokens, out_pch.pch_ts.src_size / 1048576.0, max_syms);
        fflush(stderr);
    }
}

void gpu_release_multi_pch(GpuPchContext& p) {
    if (p.pch_ts.d_src) cudaFree(p.pch_ts.d_src);
    if (p.pch_ts.d_kind) {
        cudaFree(p.pch_ts.d_kind); cudaFree(p.pch_ts.d_off); cudaFree(p.pch_ts.d_len); cudaFree(p.pch_ts.d_val);
        cudaFree(p.pch_ts.d_flags); cudaFree(p.pch_ts.d_match); cudaFree(p.pch_ts.d_depth); cudaFree(p.pch_ts.d_line);
    }
    if (p.d_slab_types) cudaFree(p.d_slab_types);
    p.d_pch_envs = nullptr; p.d_pch_raw_jobs = nullptr; p.d_pch_fcnt = nullptr;
    p.d_slab_types = nullptr; p.d_slab_fields = nullptr; p.d_slab_params = nullptr; p.d_slab_syms = nullptr;
    p.d_slab_shash = nullptr; p.d_slab_thash = nullptr; p.d_slab_rodata = nullptr; p.d_slab_data = nullptr;
    p.d_slab_drelocs = nullptr; p.d_slab_synth = nullptr; p.d_slab_csecs = nullptr; p.d_slab_cdata = nullptr;
    p.d_slab_asmtxt = nullptr;
    p.h_pch_src.clear();
    p.pch_ts = {};
    p.num_pchs = 0;
}
