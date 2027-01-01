#include "backend/decl/decl_pass.hpp"
#include "backend/decl/decl_warp_scan.cuh"
#include <mutex>

namespace {
__global__ void k_extract_tu_toks(
    const TuDesc* __restrict__ d_tus, uint32_t num_tus,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu >= num_tus) return;
    d_keys[tu] = d_tus[tu].tok_count;
    d_vals[tu] = tu;
}

// Tag all non-synth string offsets in built Multi-PCH TuEnvs with 0x40000000u (pch_src)
// and mark all PCH FuncJobs with FJ_IN_PCH_TS (256u)!
__global__ void k_tag_pch_env_offsets(
    TuEnv* __restrict__ d_pch_envs,
    FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t num_pchs,
    uint32_t pch_max_jobs)
{
    uint32_t k = blockIdx.x;
    if (k >= num_pchs) return;
    TuEnv& env = d_pch_envs[k];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    auto tag = [](uint32_t& off, uint32_t len) {
        if (len > 0 && !(off & 0x80000000u)) off |= 0x40000000u;
    };
    uint32_t nt = (env.num_types <= env.max_types) ? env.num_types : env.max_types;
    for (uint32_t i = tid; i < nt; i += bsz) {
        uint8_t tk = env.types[i].kind;
        if (tk == TY_STRUCT || tk == TY_UNION) env.types[i].base = 0u;
    }
    uint32_t ns = (env.num_syms <= env.max_syms) ? env.num_syms : env.max_syms;
    for (uint32_t i = tid; i < ns; i += bsz) {
        tag(env.syms[i].name_off, env.syms[i].name_len);
        tag(env.syms[i].asm_name_off, env.syms[i].asm_name_len);
        tag(env.syms[i].alias_off, env.syms[i].alias_len);
    }
    uint32_t nf = (env.num_fields <= env.max_fields) ? env.num_fields : env.max_fields;
    for (uint32_t i = tid; i < nf; i += bsz) {
        tag(env.fields[i].name_off, env.fields[i].name_len);
    }
    uint32_t np = (env.num_params <= env.max_params) ? env.num_params : env.max_params;
    for (uint32_t i = tid; i < np; i += bsz) {
        tag(env.params[i].name_off, env.params[i].name_len);
    }
    uint32_t nc = (env.num_custom_secs <= env.max_custom_secs) ? env.num_custom_secs : env.max_custom_secs;
    for (uint32_t i = tid; i < nc; i += bsz) {
        tag(env.custom_secs[i].name_off, env.custom_secs[i].name_len);
    }
    uint32_t nj = d_pch_fcnt[k];
    FuncJob* jobs = d_pch_raw_jobs + (size_t)k * pch_max_jobs;
    for (uint32_t i = tid; i < nj; i += bsz) {
        jobs[i].func_flags |= 256u; // FJ_IN_PCH_TS
    }
}

// Alignment-safe vectorized 128-bit block zeroing for [byte_off, byte_end)
static __device__ __forceinline__ void block_zero_bytes(
    void* ptr, size_t byte_off, size_t byte_end, uint32_t tid, uint32_t bsz)
{
    if (byte_off >= byte_end) return;
    uint8_t* base = (uint8_t*)ptr;
    uintptr_t p0 = (uintptr_t)(base + byte_off);
    uintptr_t p1 = (uintptr_t)(base + byte_end);
    uintptr_t a0 = (p0 + 15u) & ~uintptr_t(15u);
    uintptr_t a1 = p1 & ~uintptr_t(15u);
    if (a0 < a1) {
        for (uintptr_t p = p0 + tid; p < a0; p += bsz) *(uint8_t*)p = 0u;
        uint4* v4 = (uint4*)a0;
        size_t n4 = (a1 - a0) >> 4;
        uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        for (size_t i = tid; i < n4; i += bsz) v4[i] = z4;
        for (uintptr_t p = a1 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    } else {
        for (uintptr_t p = p0 + tid; p < p1; p += bsz) *(uint8_t*)p = 0u;
    }
}

// Coalesced 250+ GB/s Multi-PCH TuEnv + raw FuncJob clone + exact-tail zeroing (1 block per TU!)
// Also initializes non-PCH TUs (pid < 0) so ZERO pre-Decl giant cudaMemsets are needed!
__global__ void k_clone_pch_envs(
    const TuEnv* __restrict__ d_pch_envs,
    const FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t pch_max_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    uint32_t num_tus)
{
    uint32_t tu = blockIdx.x;
    if (tu >= num_tus) return;
    int8_t pid = d_tu_pch_id[tu];
    TuEnv& dst = d_envs[tu];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    uint32_t h4 = TU_SYM_HASH_CAP >> 2;
    uint4* shd = (uint4*)dst.sym_hash;
    uint4* thd = (uint4*)dst.tag_hash;

    if (pid < 0) {
        uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = ff4; thd[i] = ff4; }
        block_zero_bytes(dst.syms, 0, (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);
        block_zero_bytes(dst.data, 0, (size_t)dst.data_cap, tid, bsz);
        return;
    }
    const TuEnv& src = d_pch_envs[(uint32_t)pid];

    uint32_t nt = (src.num_types  < dst.max_types)  ? src.num_types  : dst.max_types;
    uint32_t nf = (src.num_fields < dst.max_fields) ? src.num_fields : dst.max_fields;
    uint32_t np = (src.num_params < dst.max_params) ? src.num_params : dst.max_params;
    uint32_t ns = (src.num_syms   < dst.max_syms)   ? src.num_syms   : dst.max_syms;
    for (uint32_t i = tid; i < nt; i += bsz) dst.types[i]  = src.types[i];
    for (uint32_t i = tid; i < nf; i += bsz) dst.fields[i] = src.fields[i];
    for (uint32_t i = tid; i < np; i += bsz) dst.params[i] = src.params[i];
    for (uint32_t i = tid; i < ns; i += bsz) dst.syms[i]   = src.syms[i];
    // Zero ONLY the unused tail [ns .. dst.max_syms) instead of double-writing all of d_all_syms!
    block_zero_bytes(dst.syms, (size_t)ns * sizeof(SymRec), (size_t)dst.max_syms * sizeof(SymRec), tid, bsz);

    // Copy sym_hash & tag_hash (uint4 vectorized!)
    const uint4* shs = (const uint4*)src.sym_hash;
    const uint4* ths = (const uint4*)src.tag_hash;
    for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = shs[i]; thd[i] = ths[i]; }

    uint32_t rsz = (src.rodata_size <= dst.rodata_cap) ? src.rodata_size : dst.rodata_cap;
    for (uint32_t i = tid; i < rsz; i += bsz) dst.rodata[i] = src.rodata[i];
    uint32_t dsz = (src.data_size <= dst.data_cap) ? src.data_size : dst.data_cap;
    for (uint32_t i = tid; i < dsz; i += bsz) dst.data[i] = src.data[i];
    block_zero_bytes(dst.data, (size_t)dsz, (size_t)dst.data_cap, tid, bsz);
    uint32_t ndr = (src.num_data_relocs <= dst.max_data_relocs) ? src.num_data_relocs : dst.max_data_relocs;
    for (uint32_t i = tid; i < ndr; i += bsz) dst.data_relocs[i] = src.data_relocs[i];
    uint32_t ssz = (src.synth_used <= dst.synth_cap) ? src.synth_used : dst.synth_cap;
    for (uint32_t i = tid; i < ssz; i += bsz) dst.synth_names[i] = src.synth_names[i];
    uint32_t ncs = (src.num_custom_secs <= dst.max_custom_secs) ? src.num_custom_secs : dst.max_custom_secs;
    for (uint32_t i = tid; i < ncs; i += bsz) dst.custom_secs[i] = src.custom_secs[i];
    uint32_t ncd = (src.num_cdata_items <= dst.max_cdata_items) ? src.num_cdata_items : dst.max_cdata_items;
    for (uint32_t i = tid; i < ncd; i += bsz) dst.cdata_items[i] = src.cdata_items[i];
    uint32_t asz = (src.asm_text_used <= dst.asm_text_cap) ? src.asm_text_used : dst.asm_text_cap;
    for (uint32_t i = tid; i < asz; i += bsz) dst.asm_text[i] = src.asm_text[i];

    uint32_t nj = d_pch_fcnt[(uint32_t)pid];
    if (nj > max_jobs_per_tu) nj = max_jobs_per_tu;
    const FuncJob* sj = d_pch_raw_jobs + (size_t)((uint32_t)pid) * pch_max_jobs;
    FuncJob*       dj = d_raw_jobs     + (size_t)tu * max_jobs_per_tu;
    for (uint32_t i = tid; i < nj; i += bsz) {
        FuncJob fj = sj[i];
        fj.tu_id = tu;
        dj[i] = fj;
    }

    if (tid == 0) {
        dst.num_types       = nt;
        dst.num_fields      = nf;
        dst.num_params      = np;
        dst.num_syms        = ns;
        dst.rodata_size     = rsz;
        dst.data_size       = dsz;
        dst.bss_size        = src.bss_size;
        dst.num_data_relocs = ndr;
        dst.synth_used      = ssz;
        dst.num_custom_secs = ncs;
        dst.num_cdata_items = ncd;
        dst.asm_text_used   = asz;
        dst.num_top_asms    = src.num_top_asms;
        for (uint32_t i = 0; i < src.num_top_asms && i < 64u; i++) {
            dst.top_asm_offs[i] = src.top_asm_offs[i];
            dst.top_asm_lens[i] = src.top_asm_lens[i];
        }
        dst.has_real_asm    = src.has_real_asm;
        dst.pack_align      = src.pack_align;
        dst.pack_sp         = src.pack_sp;
        for (int i = 0; i < 8; i++) dst.pack_stk[i] = src.pack_stk[i];
        d_tu_func_counts[tu] = nj;
    }
}

// Multi-Warp Giant-TU Phase 3A Parallel Read-Only Pre-Scanner (GIANT_W=8 warps per giant TU across all 82 SMs!)
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_prescan_giant(
    TokenStreamSoA ts,
    const TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_giant_tus,
    uint32_t n_giant,
    PreDeclItem* __restrict__ d_pre_items,
    uint32_t* __restrict__ d_pre_cnts)
{
    uint32_t g = blockIdx.x / GIANT_W;
    uint32_t w = blockIdx.x % GIANT_W;
    if (g >= n_giant) return;
    uint32_t lane = threadIdx.x;
    uint32_t tu = d_giant_tus[g];
    uint32_t t_start = d_tus[tu].tok_start;
    uint32_t t_count = d_tus[tu].tok_count;
    uint32_t t_end   = t_start + t_count;
    uint32_t cs = t_start, ce = t_start;
    if (t_count < GIANT_W * 32u) {
        if (w == 0u) { cs = t_start; ce = t_end; }
    } else {
        uint32_t step = t_count / GIANT_W;
        cs = (w == 0u) ? t_start : find_safe_tu_cut_warp(ts, t_start + w * step, t_start, t_end, lane);
        ce = (w + 1u == GIANT_W) ? t_end : find_safe_tu_cut_warp(ts, t_start + (w + 1u) * step, t_start, t_end, lane);
    }
    uint32_t cnt = 0u;
    if (cs < ce) {
        PreDeclItem* my_out = d_pre_items + (size_t)(g * GIANT_W + w) * MAX_PRE_PER_CHUNK;
        run_giant_tu_prescan_warp(ts, cs, ce, my_out, MAX_PRE_PER_CHUNK, cnt, lane);
    }
    if (lane == 0) d_pre_cnts[g * GIANT_W + w] = cnt;
}

// Persistent LPT work-stealing 32-Thread Warp-Cooperative Phase 3A Decl Pass!
// Uses ~9 KB SMEM (256 sym + 128 tag + ConstEval stacks + 32-func batch) -> 7 blocks/SM at 50% carveout (64KB SMEM + 64KB L1D)!
__global__ __launch_bounds__(32, 7) void k_arch_d_decl_pass(
    TokenStreamSoA ts,
    TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_tu_order,
    uint32_t num_tus,
    uint32_t* __restrict__ d_next_tu,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    DeclScratch* __restrict__ d_decl_scratches,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_trace = nullptr,
    DeferredGlobalInit* __restrict__ d_def_inits = nullptr,
    uint32_t* __restrict__ d_def_init_cnt = nullptr,
    uint32_t max_def_inits = 0,
    const int32_t* __restrict__ d_tu_giant_idx = nullptr,
    const PreDeclItem* __restrict__ d_pre_items = nullptr,
    const uint32_t* __restrict__ d_pre_cnts = nullptr)
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        uint64_t t0 = (lane == 0 && d_trace) ? clock64() : 0ULL;
        // 32-lane parallel SMEM hot-cache clear (~12 cycles!)
        for (uint32_t i = lane; i < DHC_SYM_CAP; i += 32u) s_hot.sym_meta[i] = 0u;
        for (uint32_t i = lane; i < DHC_TAG_CAP; i += 32u) s_hot.tag_len[i]  = 0u;
        __syncwarp();
        uint32_t init_jobs = 0;
        uint32_t cnt = 0;
        if (lane == 0) {
            d_envs[tu].hot_cache = &s_hot;
            init_jobs = d_tu_func_counts[tu];
            cnt = init_jobs;
        }
        int32_t gidx = (d_tu_giant_idx && d_pre_items && d_pre_cnts) ? d_tu_giant_idx[tu] : -1;
        const PreDeclItem* my_pre = (gidx >= 0) ? (d_pre_items + (size_t)gidx * GIANT_W * MAX_PRE_PER_CHUNK) : nullptr;
        const uint32_t*    my_pc  = (gidx >= 0) ? (d_pre_cnts  + (size_t)gidx * GIANT_W) : nullptr;
        uint32_t stats3a[3] = {0u, 0u, 0u};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + (size_t)tu * max_jobs_per_tu,
            max_jobs_per_tu, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            d_trace ? stats3a : nullptr, my_pre, my_pc);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (d_trace) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
            }
        }
        __syncwarp();
    }
}

// Phase 3B-Struct Part 1A (TIER-1 FAST PATH): Ultra-Lean 32-Thread SMEM Parser (REG<=51, STACK=0, 8 blocks/SM = 256 thr/SM!)
// Captures ~78% of all structs (<=12 simple fields) in ~1.3ms/wave with ZERO warp divergence!
__global__ __launch_bounds__(32, 8) void k_arch_d_decl_deferred_structs_fast(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_slow_structs,
    uint32_t* __restrict__ d_slow_cnt)
{
    __shared__ FieldRec s_fbuf[32 * 12]; // 12,288 B SMEM -> 8 blocks/SM = 98 KB SMEM (256 threads/SM, STACK=0)!
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    uint32_t n_chunks = (n + 31u) >> 5;
    uint32_t lane = threadIdx.x;
    FieldRec* my_fbuf = s_fbuf + lane * 12u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t idx = (c << 5) + lane;
        bool need_slow = false;
        if (idx < n) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                if (!run_deferred_struct_parse_fast_dev(ts, def, d_envs[def.tu_id], my_fbuf, 12u)) {
                    need_slow = true;
                }
            }
        }
        uint32_t smask = __ballot_sync(0xFFFFFFFFu, need_slow);
        if (smask != 0u) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(d_slow_cnt, (uint32_t)__popc(smask));
            base = __shfl_sync(0xFFFFFFFFu, base, 0);
            if (need_slow) {
                uint32_t off = (uint32_t)__popc(smask & ((1u << lane) - 1u));
                if (base + off < max_def_structs) d_slow_structs[base + off] = idx;
            }
        }
    }
}

// Phase 3B-Struct Part 1B (SLOW PATH): Zero-divergence 1-thread-per-block parser (16 blocks/SM = 1,312 workers across 82 SMs!)
__global__ void k_arch_d_decl_deferred_structs_slow(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_slow_structs,
    uint32_t n_slow,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    if (n_slow == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    uint32_t step = (n_slow > 512u) ? 4u : 1u;
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, step);
        if (base >= n_slow) break;
        uint32_t end = (base + step < n_slow) ? (base + step) : n_slow;
        for (uint32_t slot = base; slot < end; slot++) {
            uint32_t idx = d_slow_structs[slot];
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 1 (legacy all-in-one, kept for PCH): Zero-divergence 1-thread-per-block parallel field-list parser
__global__ void k_arch_d_decl_deferred_structs(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    uint32_t* __restrict__ d_next_struct,
    TuEnv* __restrict__ d_envs,
    DeclScratch* __restrict__ d_decl_scratches)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    if (n == 0u) return;
    DeclScratch* my_dscr = &d_decl_scratches[blockIdx.x];
    while (true) {
        uint32_t base = atomicAdd(d_next_struct, 8u);
        if (base >= n) break;
        uint32_t end = (base + 8u < n) ? (base + 8u) : n;
        for (uint32_t idx = base; idx < end; idx++) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done && !def.parsed) {
                run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                              d_def_structs, d_def_struct_cnt, max_def_structs);
            }
        }
    }
}

// Phase 3B-Struct Part 2 (Pass 0): Parallel SysV AMD64 byte/bitfield layout + compact active-list emission!
__global__ void k_arch_d_layout_deferred_structs(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out = nullptr,
    uint32_t* __restrict__ d_pend_cnt = nullptr)
{
    uint32_t n = *d_def_struct_cnt;
    if (n > max_def_structs) n = max_def_structs;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n; base += gridDim.x * blockDim.x) {
        uint32_t i = base + lane;
        bool still_pend = false;
        if (i < n) {
            DeferredStructDef& def = d_def_structs[i];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
            }
        }
        if (d_pend_out && d_pend_cnt) {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = i;
                }
            }
        }
    }
}

// Phase 3B-Struct Part 2 (Passes 1..9): Active-list-only layout pass (reads ONLY still-incomplete structs!)
__global__ void k_arch_d_layout_deferred_structs_list(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t pass_tag,
    uint32_t force_complete,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < n_in; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : 0u;
        bool still_pend = false;
        if (slot < n_in) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
                if (!def.done) still_pend = true;
            }
        }
        if (d_pend_out && d_pend_cnt) {
            uint32_t pm = __ballot_sync(0xFFFFFFFFu, still_pend);
            if (pm != 0u) {
                uint32_t wbase = 0u;
                if (lane == 0u) wbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pm));
                wbase = __shfl_sync(0xFFFFFFFFu, wbase, 0);
                if (still_pend) {
                    uint32_t off = (uint32_t)__popc(pm & ((1u << lane) - 1u));
                    if (wbase + off < max_def_structs) d_pend_out[wbase + off] = idx;
                }
            }
        }
    }
}

// Phase 3B (PCH eager): Massively parallel high-occupancy TU-chunked deferred function signature parser across ALL 82 SMs!
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_deferred_funcs(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_deferred_cnt,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_def = *d_deferred_cnt;
    if (n_def > max_deferred) n_def = max_deferred;
    uint32_t n_chunks = (n_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t i = (c << 5) + threadIdx.x;
        if (i >= n_def) continue;
        const DeferredFuncDecl& df = d_deferred[i];
        if (df.skip) continue;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id],
                                   d_raw_jobs + (size_t)df.tu_id * max_jobs_per_tu, my_pbuf, 8u, d_deferred);
    }
}

// Phase 3B-Func LAZY (Post-BFS!): Parses signatures ONLY for BFS-alive functions & prototypes actually referenced by live code!
// Cuts 4.87M raw deferred funcs down to ~200K (~20x fewer signatures parsed & TypeRec/ParamRec writes!)
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_deferred_funcs_lazy(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    const uint32_t* __restrict__ d_live_def_idx,
    uint32_t n_live_def,
    uint32_t max_deferred,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_flat_raw,
    const uint32_t* __restrict__ d_foff)
{
    __shared__ FuncParamRec s_pbuf[32 * 8]; // 6,144 B SMEM -> 10 blocks/SM = 320 threads/SM!
    uint32_t n_chunks = (n_live_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t slot = (c << 5) + threadIdx.x;
        if (slot >= n_live_def) continue;
        uint32_t didx = d_live_def_idx[slot];
        if (didx >= max_deferred) continue;
        const DeferredFuncDecl& df = d_deferred[didx];
        if (df.skip) continue;
        FuncJob* tu_jobs = (df.job_slot != UINT32_MAX) ? (d_flat_raw + d_foff[df.tu_id]) : nullptr;
        run_deferred_func_decl_dev(ts, df, d_envs[df.tu_id], tu_jobs, my_pbuf, 8u, d_deferred);
    }
}

__global__ __launch_bounds__(32, 10) void k_arch_d_check_func_redecls(
    TokenStreamSoA ts,
    DeferredFuncDecl* __restrict__ d_deferred,
    uint32_t n_def,
    TuEnv* __restrict__ d_envs)
{
    __shared__ FuncParamRec s_pbuf[32 * 8];
    uint32_t n_chunks = (n_def + 31u) >> 5;
    FuncParamRec* my_pbuf = s_pbuf + threadIdx.x * 8u;
    for (uint32_t c = blockIdx.x; c < n_chunks; c += gridDim.x) {
        uint32_t i = (c << 5) + threadIdx.x;
        if (i >= n_def) continue;
        const DeferredFuncDecl df = d_deferred[i];
        if (df.prev_ref == UINT32_MAX) continue;
        check_deferred_func_redecl_dev(ts, df, d_envs[df.tu_id], my_pbuf, 8u, d_deferred);
    }
}

// Multi-Warp Expansion for Giant Phase 3B-Init Arrays & Structs (>4096 tokens):
// 1. Giant TY_STRUCT of braced array fields (e.g. FFmpeg `twinvqdec.c` `tab`, 195K tokens, 79 fields!) -> 1 warp per field across all 82 SMs!
// 2. 2D int-expr arrays (e.g. Linux `crc32table_be[8][256]`) -> expand into R independent 1D row sub-jobs!
// 3. 1D positional braced arrays (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-parallel slice sub-jobs!
__global__ void k_expand_big_inits(
    TokenStreamSoA ts,
    DeferredGlobalInit* __restrict__ d_inits,
    uint32_t orig_n,
    uint32_t* __restrict__ d_init_cnt,
    uint32_t max_def_inits,
    const TuEnv* __restrict__ d_envs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= orig_n) return;
    DeferredGlobalInit di = d_inits[i];
    if (di.pad[0] != 0u || di.rbrace <= di.lbrace + 4096u) return;

    const TuEnv& env = d_envs[di.tu_id];
    if (di.decl_tid >= env.max_types) return;
    const TypeRec& vt = env.types[di.decl_tid];
    const uint8_t* kinds = ts.d_kind;
    if (!ts.d_match) return;

    // Case 0: Giant TY_STRUCT of braced fields (e.g. FFmpeg twinvqdec.c `tab`, 79 designated array fields = 195K tokens!)
    if (vt.kind == TY_STRUCT && vt.is_complete && vt.members_count >= 2u) {
        uint32_t p = di.lbrace + 1u;
        uint32_t fidx = 0u;
        uint32_t n_sub = 0u;
        uint64_t seen0 = 0ULL, seen1 = 0ULL;
        int32_t  last_fidx = -1;
        bool ok = true;
        while (p < di.rbrace) {
            uint8_t k = __ldg(kinds + p);
            if (k == TK_DOT) {
                if (p + 3u >= di.rbrace || __ldg(kinds + p + 1u) != TK_IDENT || __ldg(kinds + p + 2u) != TK_ASSIGN) {
                    ok = false; break;
                }
                uint64_t fh = __ldg(ts.d_val + p + 1u);
                uint32_t fl = __ldg(ts.d_len + p + 1u);
                uint32_t found = vt.members_count;
                for (uint32_t m = 0u; m < vt.members_count; m++) {
                    const FieldRec& cf = env.fields[vt.members_start + m];
                    if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { found = m; break; }
                }
                if (found >= vt.members_count) { ok = false; break; }
                fidx = found;
                p += 3u;
            }
            if (fidx >= vt.members_count) { ok = false; break; }
            const FieldRec& f = env.fields[vt.members_start + fidx];
            if (f.bit_width > 0 || f.is_anon || f.type_id >= env.max_types) { ok = false; break; }
            const TypeRec& ft = env.types[f.type_id];
            if (!ft.is_complete || ft.size == 0u) { ok = false; break; }
            if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[p];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            // Guarantee zero duplicate writes to the same field!
            if (fidx < 64u) {
                uint64_t bit = 1ULL << fidx;
                if (seen0 & bit) { ok = false; break; }
                seen0 |= bit;
            } else if (fidx < 128u) {
                uint64_t bit = 1ULL << (fidx - 64u);
                if (seen1 & bit) { ok = false; break; }
                seen1 |= bit;
            } else {
                if ((int32_t)fidx <= last_fidx) { ok = false; break; }
            }
            last_fidx = (int32_t)fidx;
            n_sub++;
            fidx++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && n_sub >= 2u) {
            uint32_t base = atomicAdd(d_init_cnt, n_sub);
            if (base + n_sub <= max_def_inits) {
                p = di.lbrace + 1u;
                fidx = 0u;
                uint32_t k = 0u;
                while (p < di.rbrace && k < n_sub) {
                    if (__ldg(kinds + p) == TK_DOT) {
                        uint64_t fh = __ldg(ts.d_val + p + 1u);
                        uint32_t fl = __ldg(ts.d_len + p + 1u);
                        for (uint32_t m = 0u; m < vt.members_count; m++) {
                            const FieldRec& cf = env.fields[vt.members_start + m];
                            if (!cf.is_anon && cf.name_hash == fh && cf.name_len == fl) { fidx = m; break; }
                        }
                        p += 3u;
                    }
                    const FieldRec& f = env.fields[vt.members_start + fidx];
                    const TypeRec& ft = env.types[f.type_id];
                    uint32_t er = ts.d_match[p];
                    d_inits[base + k++] = { di.tu_id, di.sid, f.type_id, di.doff + f.offset,
                                            ft.size, di.al, p, er, di.vsec, {0, 0, 0} };
                    fidx++;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                }
                d_inits[i].pad[0] = 255u; // mark original struct init expanded!
            }
        }
        return;
    }

    if (vt.kind != TY_ARRAY || !vt.is_complete || vt.base >= env.max_types) return;
    const TypeRec& et = env.types[vt.base];
    if (et.size == 0u) return;

    uint8_t fk1 = __ldg(kinds + di.lbrace + 1u);

    // Case 2b: Designated braced STRUCT array `[idx] = { ... }, [idx] = { ... }` (e.g. FFmpeg `av_pix_fmt_descriptors`, 18K tokens!)
    // Every element has its own explicit `[idx] =` designator -> every slice shares `di.doff` and runs across 8-16 warps in parallel!
    if (fk1 == TK_LBRACK && et.kind == TY_STRUCT) {
        uint32_t p = di.lbrace + 1u;
        uint32_t nelems = 0u;
        bool ok = true;
        while (p < di.rbrace) {
            if (__ldg(kinds + p) != TK_LBRACK) { ok = false; break; }
            uint32_t q = p + 1u;
            uint32_t qlim = (p + 64u < di.rbrace) ? (p + 64u) : di.rbrace;
            int brd = 1;
            while (q < qlim && brd > 0) {
                uint8_t qk = __ldg(kinds + q);
                if (qk == TK_LBRACK) brd++;
                else if (qk == TK_RBRACK) brd--;
                else if (qk == TK_ELLIPSIS) { ok = false; break; }
                if (brd > 0) q++;
            }
            if (!ok || brd != 0 || q + 2u >= di.rbrace || __ldg(kinds + q + 1u) != TK_ASSIGN ||
                __ldg(kinds + q + 2u) != TK_LBRACE) { ok = false; break; }
            uint32_t er = ts.d_match[q + 2u];
            if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
            nelems++;
            p = er + 1u;
            if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
        }
        if (ok && nelems >= 32u) {
            uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 12288u) ? 16u : 8u;
            uint32_t per = (nelems + S - 1u) / S;
            uint32_t actual_s = (nelems + per - 1u) / per;
            uint32_t base = atomicAdd(d_init_cnt, actual_s);
            if (base + actual_s <= max_def_inits) {
                p = di.lbrace + 1u;
                uint32_t el = 0u;
                for (uint32_t s = 0u; s < actual_s; s++) {
                    uint32_t s_tok_start = p;
                    uint32_t s_tok_end   = p;
                    uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                    while (el < target) {
                        uint32_t q = p + 1u;
                        int brd = 1;
                        while (q < di.rbrace && brd > 0) {
                            uint8_t qk = __ldg(kinds + q);
                            if (qk == TK_LBRACK) brd++; else if (qk == TK_RBRACK) brd--;
                            if (brd > 0) q++;
                        }
                        uint32_t er = ts.d_match[q + 2u];
                        s_tok_end = er + 1u;
                        p = er + 1u;
                        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                        el++;
                    }
                    d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff,
                                          di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
                }
                d_inits[i].pad[0] = 255u; // mark original expanded!
            }
        }
        return;
    }

    if (fk1 != TK_LBRACE) return;

    // Validate all outer elements are positional `{ ... }` with valid d_match (no `[idx]=` designators!)
    uint32_t p = di.lbrace + 1u;
    uint32_t nelems = 0u;
    bool ok = true;
    while (p < di.rbrace) {
        if (__ldg(kinds + p) != TK_LBRACE) { ok = false; break; }
        uint32_t er = ts.d_match[p];
        if (er == UINT32_MAX || er >= di.rbrace) { ok = false; break; }
        nelems++;
        p = er + 1u;
        if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
    }
    if (!ok || nelems == 0u || nelems > vt.array_len) return;

    // Case 1: 2D/3D positional array with <=16 outer rows (e.g. Linux `crc32table_be[8][256]`, FFmpeg `long_codes_def[3][125][224]`)!
    if (et.kind == TY_ARRAY && et.is_complete && nelems >= 2u && nelems <= 16u) {
        uint32_t base = atomicAdd(d_init_cnt, nelems);
        if (base + nelems <= max_def_inits) {
            p = di.lbrace + 1u;
            for (uint32_t r = 0; r < nelems; r++) {
                uint32_t er = ts.d_match[p];
                d_inits[base + r] = { di.tu_id, di.sid, vt.base, di.doff + r * et.size,
                                      et.size, di.al, p, er, di.vsec, {0, 0, 0} };
                p = er + 1u;
                if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
        return;
    }

    // Case 2: 1D positional braced STRUCT array (e.g. FFmpeg `avcodec_options[]`) -> split into 8-16 warp-sized slices!
    // (Skip pure-numeric 2D arrays so they stay on fast 32-lane `warp_exec_flat_struct_or_2d`!)
    if (et.kind == TY_STRUCT && nelems >= 32u) {
        uint32_t S = (nelems >= 64u && (di.rbrace - di.lbrace) > 16384u) ? 16u : 8u;
        uint32_t per = (nelems + S - 1u) / S;
        uint32_t actual_s = (nelems + per - 1u) / per;
        uint32_t base = atomicAdd(d_init_cnt, actual_s);
        if (base + actual_s <= max_def_inits) {
            p = di.lbrace + 1u;
            uint32_t el = 0u;
            for (uint32_t s = 0; s < actual_s; s++) {
                uint32_t s_start_el = el;
                uint32_t s_tok_start = p;
                uint32_t s_tok_end = p;
                uint32_t target = (el + per < nelems) ? (el + per) : nelems;
                while (el < target) {
                    uint32_t er = ts.d_match[p];
                    s_tok_end = er + 1u;
                    p = er + 1u;
                    if (p < di.rbrace && __ldg(kinds + p) == TK_COMMA) p++;
                    el++;
                }
                d_inits[base + s] = { di.tu_id, di.sid, di.decl_tid, di.doff + s_start_el * et.size,
                                      di.sz, di.al, s_tok_start, s_tok_end, di.vsec, {1, 0, 0} };
            }
            d_inits[i].pad[0] = 255u; // mark original expanded!
        }
    }
}

__global__ void k_extract_init_lens(
    const DeferredGlobalInit* __restrict__ d_inits, uint32_t n,
    uint32_t* __restrict__ d_keys, uint32_t* __restrict__ d_vals)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d_keys[i] = (d_inits[i].pad[0] == 255u) ? 0u : (d_inits[i].rbrace - d_inits[i].lbrace);
        d_vals[i] = i;
    }
}

// Phase 3B-Init: Massively parallel 32-lane warp-cooperative global initializer pass across ALL 82 SMs!
// Runs AFTER Phase 3B-Struct so all struct layouts are complete and sym_hash is RO!
__global__ __launch_bounds__(32, 7) void k_arch_d_decl_deferred_inits(
    TokenStreamSoA ts,
    const DeferredGlobalInit* __restrict__ d_def_inits,
    const uint32_t* __restrict__ d_init_order,
    const uint32_t* __restrict__ d_def_init_cnt,
    uint32_t max_def_inits,
    uint32_t* __restrict__ d_next_init,
    TuEnv* __restrict__ d_envs,
    DeferredFuncDecl* __restrict__ d_deferred = nullptr,
    uint32_t* __restrict__ d_init_trace = nullptr)
{
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_idx;
    uint32_t n = *d_def_init_cnt;
    if (n > max_def_inits) n = max_def_inits;
    if (n == 0u) return;
    uint32_t lane = threadIdx.x;
    while (true) {
        if (lane == 0) s_idx = atomicAdd(d_next_init, 1u);
        __syncwarp();
        uint32_t slot = s_idx;
        if (slot >= n) break;
        uint32_t idx = d_init_order ? d_init_order[slot] : slot;
        const DeferredGlobalInit di = d_def_inits[idx];
        if (di.pad[0] == 255u) continue;
        uint64_t t0 = (lane == 0 && d_init_trace) ? clock64() : 0ULL;
        uint32_t mode_fb = 0u;
        run_deferred_global_init_warp(ts, di, d_envs[di.tu_id], s_ws, lane, d_deferred,
                                      d_init_trace ? &mode_fb : nullptr);
        if (lane == 0 && d_init_trace) {
            if (mode_fb & 1u) atomicAdd(d_init_trace + 6, 1u);
            uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
            if (kclk > atomicMax(d_init_trace + 0, kclk)) {
                const TuEnv& te = d_envs[di.tu_id];
                uint32_t vtk = (di.decl_tid < te.max_types) ? te.types[di.decl_tid].kind : 255u;
                uint32_t etk = (vtk == TY_ARRAY && te.types[di.decl_tid].base < te.max_types)
                               ? te.types[te.types[di.decl_tid].base].kind : 255u;
                d_init_trace[1] = di.tu_id;
                d_init_trace[2] = di.sid;
                d_init_trace[3] = di.rbrace - di.lbrace;
                d_init_trace[4] = (vtk << 8) | etk;
                d_init_trace[5] = mode_fb;
            }
        }
        __syncwarp();
    }
}

__global__ void k_clear_sym_hash_ro(TuEnv* __restrict__ d_envs, uint32_t num_tus) {
    uint32_t tu = blockIdx.x * blockDim.x + threadIdx.x;
    if (tu < num_tus) d_envs[tu].sym_hash_ro = 0u;
}


} // namespace

namespace arch_d {

static void ensure_decl_kernel_attrs() {
    static std::once_flag once;
    std::call_once(once, []() {
        cudaFuncSetAttribute((const void*)k_arch_d_decl_pass, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        cudaFuncSetAttribute((const void*)k_arch_d_decl_deferred_inits, cudaFuncAttributePreferredSharedMemoryCarveout, 50);
        cudaFuncSetAttribute((const void*)k_arch_d_decl_deferred_structs_fast, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        gpu_prefer_max_l1(k_arch_d_decl_deferred_structs);
        gpu_prefer_max_l1(k_arch_d_decl_deferred_structs_slow);
    });
}

void launch_extract_tu_toks(
    const TuDesc* d_tus, uint32_t num_tus,
    uint32_t* d_keys, uint32_t* d_vals)
{
    k_extract_tu_toks<<<(num_tus + 63u) / 64u, 64>>>(d_tus, num_tus, d_keys, d_vals);
}

void launch_tag_pch_env_offsets(
    TuEnv* d_pch_envs, FuncJob* d_pch_raw_jobs,
    const uint32_t* d_pch_fcnt, uint32_t num_pchs, uint32_t pch_max_jobs)
{
    k_tag_pch_env_offsets<<<num_pchs, 256>>>(d_pch_envs, d_pch_raw_jobs, d_pch_fcnt, num_pchs, pch_max_jobs);
}

void launch_clone_pch_envs(
    const TuEnv* d_pch_envs, const FuncJob* d_pch_raw_jobs,
    const uint32_t* d_pch_fcnt, uint32_t pch_max_jobs,
    const int8_t* d_tu_pch_id, TuEnv* d_envs,
    FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu,
    uint32_t* d_tu_func_counts, uint32_t num_tus)
{
    k_clone_pch_envs<<<num_tus, 256>>>(
        d_pch_envs, d_pch_raw_jobs, d_pch_fcnt, pch_max_jobs, d_tu_pch_id,
        d_envs, d_raw_jobs, max_jobs_per_tu, d_tu_func_counts, num_tus);
}

void launch_decl_prescan_giant(
    TokenStreamSoA ts, const TuDesc* d_tus,
    const uint32_t* d_giant_tus, uint32_t n_giant,
    PreDeclItem* d_pre_items, uint32_t* d_pre_cnts)
{
    if (n_giant == 0u) return;
    k_arch_d_decl_prescan_giant<<<n_giant * GIANT_W, 32>>>(ts, d_tus, d_giant_tus, n_giant, d_pre_items, d_pre_cnts);
}

void launch_decl_pass(
    uint32_t workers,
    TokenStreamSoA ts, TuDesc* d_tus, const uint32_t* d_tu_order,
    uint32_t num_tus, uint32_t* d_next_tu, TuEnv* d_envs,
    FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu,
    uint32_t* d_tu_func_counts, DeclScratch* d_decl_scratches,
    DeferredFuncDecl* d_deferred, uint32_t* d_deferred_cnt, uint32_t max_deferred,
    DeferredStructDef* d_def_structs, uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_trace,
    DeferredGlobalInit* d_def_inits, uint32_t* d_def_init_cnt, uint32_t max_def_inits,
    const int32_t* d_tu_giant_idx, const PreDeclItem* d_pre_items,
    const uint32_t* d_pre_cnts)
{
    ensure_decl_kernel_attrs();
    // Small-wave (1..4 TUs, >= 2048 tokens) 16-warp parallel read-only pre-scan acceleration!
    // Cuts single-TU glibc header scanning in Phase 3A from ~2.0ms -> ~0.7ms!
    if (d_tu_giant_idx == nullptr && num_tus >= 1u && num_tus <= 4u && ts.total_tokens >= 2048u) {
        static uint32_t*    s_small_gtus  = nullptr;
        static int32_t*     s_small_gidx  = nullptr;
        static PreDeclItem* s_small_items = nullptr;
        static uint32_t*    s_small_cnts  = nullptr;
        static std::once_flag s_small_once;
        std::call_once(s_small_once, []() {
            uint32_t h_id[4] = {0u, 1u, 2u, 3u};
            int32_t  h_ix[4] = {0, 1, 2, 3};
            CUDA_CHECK(cudaMalloc(&s_small_gtus,  4u * sizeof(uint32_t)));
            CUDA_CHECK(cudaMalloc(&s_small_gidx,  4u * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&s_small_items, (size_t)4u * GIANT_W * MAX_PRE_PER_CHUNK * sizeof(PreDeclItem)));
            CUDA_CHECK(cudaMalloc(&s_small_cnts,  4u * GIANT_W * sizeof(uint32_t)));
            CUDA_CHECK(cudaMemcpy(s_small_gtus, h_id, sizeof(h_id), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(s_small_gidx, h_ix, sizeof(h_ix), cudaMemcpyHostToDevice));
        });
        k_arch_d_decl_prescan_giant<<<num_tus * GIANT_W, 32>>>(
            ts, d_tus, s_small_gtus, num_tus, s_small_items, s_small_cnts);
        d_tu_giant_idx = s_small_gidx;
        d_pre_items    = s_small_items;
        d_pre_cnts     = s_small_cnts;
    }
    k_arch_d_decl_pass<<<workers, 32>>>(
        ts, d_tus, d_tu_order, num_tus, d_next_tu, d_envs, d_raw_jobs, max_jobs_per_tu,
        d_tu_func_counts, d_decl_scratches, d_deferred, d_deferred_cnt, max_deferred,
        d_def_structs, d_def_struct_cnt, max_def_structs, d_trace,
        d_def_inits, d_def_init_cnt, max_def_inits, d_tu_giant_idx, d_pre_items, d_pre_cnts);
}

void launch_decl_deferred_structs_fast(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_slow_structs, uint32_t* d_slow_cnt)
{
    ensure_decl_kernel_attrs();
    // Right-size grid for small waves (grid-stride loop handles any count cleanly!)
    uint32_t cap_blocks = (ts.total_tokens >> 9) + 8u;
    if (cap_blocks < blocks) blocks = cap_blocks;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_decl_deferred_structs_fast<<<blocks, 32>>>(
        ts, d_def_structs, d_def_struct_cnt, max_def_structs, d_envs, d_slow_structs, d_slow_cnt);
}

void launch_decl_deferred_structs_slow(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_slow_structs, uint32_t n_slow,
    uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_next_struct, TuEnv* d_envs, DeclScratch* d_decl_scratches)
{
    ensure_decl_kernel_attrs();
    k_arch_d_decl_deferred_structs_slow<<<blocks, 1>>>(
        ts, d_def_structs, d_slow_structs, n_slow, d_def_struct_cnt, max_def_structs,
        d_next_struct, d_envs, d_decl_scratches);
}

void launch_decl_deferred_structs(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_next_struct, TuEnv* d_envs, DeclScratch* d_decl_scratches)
{
    ensure_decl_kernel_attrs();
    k_arch_d_decl_deferred_structs<<<blocks, 1>>>(
        ts, d_def_structs, d_def_struct_cnt, max_def_structs, d_next_struct, d_envs, d_decl_scratches);
}

void launch_layout_deferred_structs(
    uint32_t blocks,
    DeferredStructDef* d_def_structs,
    const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t pass_tag, uint32_t force_complete,
    uint32_t* d_pend_out, uint32_t* d_pend_cnt)
{
    k_arch_d_layout_deferred_structs<<<blocks, 128>>>(
        d_def_structs, d_def_struct_cnt, max_def_structs, d_envs, pass_tag, force_complete, d_pend_out, d_pend_cnt);
}

void launch_layout_deferred_structs_list(
    uint32_t blocks,
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t pass_tag, uint32_t force_complete,
    uint32_t* d_pend_out, uint32_t* d_pend_cnt)
{
    if (n_in == 0u) return;
    uint32_t need = (n_in + 127u) / 128u;
    if (need < blocks) blocks = need;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_layout_deferred_structs_list<<<blocks, 128>>>(
        d_def_structs, d_pend_in, n_in, max_def_structs, d_envs, pass_tag, force_complete, d_pend_out, d_pend_cnt);
}

void launch_decl_deferred_funcs(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    const uint32_t* d_deferred_cnt, uint32_t max_deferred,
    TuEnv* d_envs, FuncJob* d_raw_jobs, uint32_t max_jobs_per_tu)
{
    k_arch_d_decl_deferred_funcs<<<blocks, 32>>>(
        ts, d_deferred, d_deferred_cnt, max_deferred, d_envs, d_raw_jobs, max_jobs_per_tu);
}

void launch_decl_deferred_funcs_lazy(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    const uint32_t* d_live_def_idx, uint32_t n_live_def, uint32_t max_deferred,
    TuEnv* d_envs, FuncJob* d_flat_raw, const uint32_t* d_foff)
{
    if (n_live_def == 0u) return;
    uint32_t need = (n_live_def + 31u) / 32u;
    if (need < blocks) blocks = need;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_decl_deferred_funcs_lazy<<<blocks, 32>>>(
        ts, d_deferred, d_live_def_idx, n_live_def, max_deferred, d_envs, d_flat_raw, d_foff);
}

void launch_check_func_redecls(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    uint32_t n_def, TuEnv* d_envs)
{
    if (n_def == 0u) return;
    uint32_t need = (n_def + 31u) / 32u;
    if (need < blocks) blocks = need;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_check_func_redecls<<<blocks, 32>>>(ts, d_deferred, n_def, d_envs);
}

void launch_expand_big_inits(
    TokenStreamSoA ts, DeferredGlobalInit* d_inits,
    uint32_t orig_n, uint32_t* d_init_cnt, uint32_t max_def_inits,
    const TuEnv* d_envs)
{
    k_expand_big_inits<<<(orig_n + 63u) / 64u, 64>>>(ts, d_inits, orig_n, d_init_cnt, max_def_inits, d_envs);
}

void launch_extract_init_lens(
    const DeferredGlobalInit* d_inits, uint32_t n,
    uint32_t* d_keys, uint32_t* d_vals)
{
    k_extract_init_lens<<<(n + 63u) / 64u, 64>>>(d_inits, n, d_keys, d_vals);
}

void launch_decl_deferred_inits(
    uint32_t blocks,
    TokenStreamSoA ts, const DeferredGlobalInit* d_def_inits,
    const uint32_t* d_init_order, const uint32_t* d_def_init_cnt, uint32_t max_def_inits,
    uint32_t* d_next_init, TuEnv* d_envs,
    DeferredFuncDecl* d_deferred, uint32_t* d_init_trace)
{
    ensure_decl_kernel_attrs();
    k_arch_d_decl_deferred_inits<<<blocks, 32>>>(
        ts, d_def_inits, d_init_order, d_def_init_cnt, max_def_inits,
        d_next_init, d_envs, d_deferred, d_init_trace);
}

void launch_clear_sym_hash_ro(TuEnv* d_envs, uint32_t num_tus) {
    k_clear_sym_hash_ro<<<(num_tus + 63u) / 64u, 64>>>(d_envs, num_tus);
}

} // namespace arch_d
