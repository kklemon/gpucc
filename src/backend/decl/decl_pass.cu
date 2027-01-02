#include "backend/decl/decl_pass.hpp"
#include "backend/decl/decl_warp_scan.cuh"
#include <cooperative_groups.h>
#include <cstddef>
#include <mutex>

namespace cg = cooperative_groups;

static_assert(sizeof(FuncJob) % 4 == 0 && offsetof(FuncJob, tu_id) == 0,
              "FuncJob must be 4-byte aligned with tu_id at offset 0 for coalesced clone");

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

// Alignment-safe vectorized 128-bit block copy for [0, bytes) with __ldg read-only source!
static __device__ __forceinline__ void block_copy_bytes(
    void* dst_ptr, const void* src_ptr, size_t bytes, uint32_t tid, uint32_t bsz)
{
    if (bytes == 0) return;
    uint8_t*       dst = (uint8_t*)dst_ptr;
    const uint8_t* src = (const uint8_t*)src_ptr;
    if ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        size_t n4 = bytes >> 4;
        uint4*       d4 = (uint4*)dst;
        const uint4* s4 = (const uint4*)src;
        for (size_t i = tid; i < n4; i += bsz) d4[i] = __ldg(s4 + i);
        for (size_t i = (n4 << 4) + tid; i < bytes; i += bsz) dst[i] = __ldg(src + i);
    } else if ((((uintptr_t)dst | (uintptr_t)src) & 3u) == 0u) {
        size_t n1 = bytes >> 2;
        uint32_t*       d1 = (uint32_t*)dst;
        const uint32_t* s1 = (const uint32_t*)src;
        for (size_t i = tid; i < n1; i += bsz) d1[i] = __ldg(s1 + i);
        for (size_t i = (n1 << 2) + tid; i < bytes; i += bsz) dst[i] = __ldg(src + i);
    } else {
        for (size_t i = tid; i < bytes; i += bsz) dst[i] = __ldg(src + i);
    }
}

// 1-block GPU counting sort grouping TU indices by PCH ID so all 82 SMs share ONE 3MB PCH hot in the 6MB L2 cache!
__global__ void k_group_tus_by_pch(
    const int8_t* __restrict__ d_tu_pch_id,
    uint32_t num_tus,
    uint32_t* __restrict__ d_order)
{
    __shared__ uint32_t s_cnt[66]; // bucket 0 = pid < 0; bucket 1..64 = pid 0..63; bucket 65 = pid >= 64
    uint32_t tid = threadIdx.x;
    if (tid < 66u) s_cnt[tid] = 0u;
    __syncthreads();
    for (uint32_t t = tid; t < num_tus; t += blockDim.x) {
        int8_t pid = d_tu_pch_id[t];
        uint32_t b = (pid < 0) ? 0u : ((pid < 64) ? (uint32_t)(pid + 1) : 65u);
        atomicAdd(&s_cnt[b], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t sum = 0u;
        for (uint32_t b = 0u; b < 66u; b++) {
            uint32_t c = s_cnt[b];
            s_cnt[b] = sum;
            sum += c;
        }
    }
    __syncthreads();
    for (uint32_t t = tid; t < num_tus; t += blockDim.x) {
        int8_t pid = d_tu_pch_id[t];
        uint32_t b = (pid < 0) ? 0u : ((pid < 64) ? (uint32_t)(pid + 1) : 65u);
        uint32_t pos = atomicAdd(&s_cnt[b], 1u);
        d_order[pos] = t;
    }
}

// Coalesced 128-bit L2-Grouped Multi-PCH TuEnv + raw FuncJob clone (ZERO upfront syms/data/rodata zeroing!)
__global__ void k_clone_pch_envs(
    const TuEnv* __restrict__ d_pch_envs,
    const FuncJob* __restrict__ d_pch_raw_jobs,
    const uint32_t* __restrict__ d_pch_fcnt,
    uint32_t pch_max_jobs,
    const int8_t* __restrict__ d_tu_pch_id,
    const uint32_t* __restrict__ d_tu_order,
    TuEnv* __restrict__ d_envs,
    FuncJob* __restrict__ d_raw_jobs,
    uint32_t max_jobs_per_tu,
    uint32_t* __restrict__ d_tu_func_counts,
    uint32_t num_tus)
{
    if (blockIdx.x >= num_tus) return;
    uint32_t tu = d_tu_order ? d_tu_order[blockIdx.x] : blockIdx.x;
    int8_t pid = d_tu_pch_id[tu];
    TuEnv& dst = d_envs[tu];
    uint32_t tid = threadIdx.x;
    uint32_t bsz = blockDim.x;
    uint32_t h4 = TU_SYM_HASH_CAP >> 2;
    uint4* shd = (uint4*)dst.sym_hash;
    uint4* thd = (uint4*)dst.tag_hash;

    if (pid < 0) {
        // Lazy-zero discipline: syms/data/rodata are initialized on allocation; only hash tables need 0xFF!
        uint4 ff4 = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
        for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = ff4; thd[i] = ff4; }
        return;
    }
    const TuEnv& src = d_pch_envs[(uint32_t)pid];

    uint32_t nt = (src.num_types  < dst.max_types)  ? src.num_types  : dst.max_types;
    uint32_t nf = (src.num_fields < dst.max_fields) ? src.num_fields : dst.max_fields;
    uint32_t np = (src.num_params < dst.max_params) ? src.num_params : dst.max_params;
    uint32_t ns = (src.num_syms   < dst.max_syms)   ? src.num_syms   : dst.max_syms;
    block_copy_bytes(dst.types,  src.types,  (size_t)nt * sizeof(TypeRec),      tid, bsz);
    block_copy_bytes(dst.fields, src.fields, (size_t)nf * sizeof(FieldRec),     tid, bsz);
    block_copy_bytes(dst.params, src.params, (size_t)np * sizeof(FuncParamRec), tid, bsz);
    block_copy_bytes(dst.syms,   src.syms,   (size_t)ns * sizeof(SymRec),       tid, bsz);

    // Copy sym_hash & tag_hash (uint4 vectorized with __ldg!)
    const uint4* shs = (const uint4*)src.sym_hash;
    const uint4* ths = (const uint4*)src.tag_hash;
    for (uint32_t i = tid; i < h4; i += bsz) { shd[i] = __ldg(shs + i); thd[i] = __ldg(ths + i); }

    uint32_t rsz = (src.rodata_size <= dst.rodata_cap) ? src.rodata_size : dst.rodata_cap;
    block_copy_bytes(dst.rodata, src.rodata, (size_t)rsz, tid, bsz);
    uint32_t dsz = (src.data_size <= dst.data_cap) ? src.data_size : dst.data_cap;
    block_copy_bytes(dst.data, src.data, (size_t)dsz, tid, bsz);
    uint32_t ndr = (src.num_data_relocs <= dst.max_data_relocs) ? src.num_data_relocs : dst.max_data_relocs;
    block_copy_bytes(dst.data_relocs, src.data_relocs, (size_t)ndr * sizeof(RelocRec), tid, bsz);
    uint32_t ssz = (src.synth_used <= dst.synth_cap) ? src.synth_used : dst.synth_cap;
    block_copy_bytes(dst.synth_names, src.synth_names, (size_t)ssz, tid, bsz);
    uint32_t ncs = (src.num_custom_secs <= dst.max_custom_secs) ? src.num_custom_secs : dst.max_custom_secs;
    block_copy_bytes(dst.custom_secs, src.custom_secs, (size_t)ncs * sizeof(CustomSecRec), tid, bsz);
    uint32_t ncd = (src.num_cdata_items <= dst.max_cdata_items) ? src.num_cdata_items : dst.max_cdata_items;
    block_copy_bytes(dst.cdata_items, src.cdata_items, (size_t)ncd * sizeof(CustomDataItem), tid, bsz);
    uint32_t asz = (src.asm_text_used <= dst.asm_text_cap) ? src.asm_text_used : dst.asm_text_cap;
    block_copy_bytes(dst.asm_text, src.asm_text, (size_t)asz, tid, bsz);

    uint32_t nj = d_pch_fcnt[(uint32_t)pid];
    if (nj > max_jobs_per_tu) nj = max_jobs_per_tu;
    const uint32_t* sj_u32 = (const uint32_t*)(d_pch_raw_jobs + (size_t)((uint32_t)pid) * pch_max_jobs);
    uint32_t*       dj_u32 = (uint32_t*)(d_raw_jobs + (size_t)tu * max_jobs_per_tu);
    constexpr uint32_t FJ_U32 = (uint32_t)(sizeof(FuncJob) / sizeof(uint32_t));
    uint32_t tot_u32 = nj * FJ_U32;
    for (uint32_t w = tid; w < tot_u32; w += bsz) {
        dj_u32[w] = ((w % FJ_U32) == 0u) ? tu : __ldg(sj_u32 + w);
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
        dst.vis_sp          = src.vis_sp;
        for (int i = 0; i < 8; i++) dst.vis_stk[i]  = src.vis_stk[i];
        d_tu_func_counts[tu] = nj;
    }
}

// GPU-only Giant-TU Selector (eliminates host D2H + CPU loop + H2D sync in Decl setup!)
__global__ void k_select_giant_tus(
    const uint32_t* __restrict__ d_sorted_toks,
    const uint32_t* __restrict__ d_sorted_tus,
    uint32_t num_tus,
    uint32_t giant_thresh,
    uint32_t top_n,
    uint32_t* __restrict__ d_giant_tus,
    int32_t* __restrict__ d_tu_giant_idx,
    uint32_t* __restrict__ d_n_giant)
{
    uint32_t tid = threadIdx.x;
    for (uint32_t t = tid; t < num_tus; t += blockDim.x) d_tu_giant_idx[t] = -1;
    __syncthreads();
    if (tid == 0u) {
        uint32_t ng = 0u;
        for (uint32_t i = 0u; i < top_n; i++) {
            if (d_sorted_toks[i] >= giant_thresh) {
                uint32_t tu = d_sorted_tus[i];
                d_giant_tus[ng] = tu;
                d_tu_giant_idx[tu] = (int32_t)ng;
                ng++;
            } else {
                break;
            }
        }
        *d_n_giant = ng;
    }
}

// Multi-Warp Giant-TU Phase 3A Parallel Read-Only Pre-Scanner (CTA Early-Cull on *d_n_giant!)
__global__ __launch_bounds__(32, 10) void k_arch_d_decl_prescan_giant(
    TokenStreamSoA ts,
    const TuDesc* __restrict__ d_tus,
    const uint32_t* __restrict__ d_giant_tus,
    uint32_t max_giant,
    const uint32_t* __restrict__ d_n_giant,
    PreDeclItem* __restrict__ d_pre_items,
    uint32_t* __restrict__ d_pre_cnts,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    uint32_t decl_exp_flags = 0u)
{
    uint32_t ng = d_n_giant ? *d_n_giant : max_giant;
    if (ng > max_giant) ng = max_giant;
    uint32_t g = blockIdx.x / GIANT_W;
    uint32_t w = blockIdx.x % GIANT_W;
    if (g >= ng) return;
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
        PreDeclItem* my_out = d_pre_items + (size_t)(g * GIANT_W + w) * pre_stride;
        run_giant_tu_prescan_warp(ts, cs, ce, my_out, pre_stride, cnt, lane, (decl_exp_flags & 1u) != 0u);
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
    const uint32_t* __restrict__ d_pre_cnts = nullptr,
    uint32_t* __restrict__ d_tu_prof = nullptr,
    uint32_t pre_stride = MAX_PRE_PER_CHUNK,
    uint32_t decl_exp_flags = 0u)
{
    __shared__ DeclHotCache s_hot;
    __shared__ WarpDeclSmem s_ws;
    __shared__ uint32_t     s_slot;
    uint32_t wid  = blockIdx.x;
    uint32_t lane = threadIdx.x;
    DeclScratch* my_dscr = &d_decl_scratches[wid];
    bool exp_decl = (decl_exp_flags & 1u) != 0u;
    while (true) {
        if (lane == 0) s_slot = atomicAdd(d_next_tu, 1u);
        __syncwarp();
        uint32_t slot = s_slot;
        if (slot >= num_tus) break;
        uint32_t tu = d_tu_order ? d_tu_order[slot] : slot;
        bool want_prof = (d_trace != nullptr || d_tu_prof != nullptr);
        uint64_t t0 = (lane == 0 && want_prof) ? clock64() : 0ULL;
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
        const PreDeclItem* my_pre = (gidx >= 0) ? (d_pre_items + (size_t)gidx * GIANT_W * pre_stride) : nullptr;
        const uint32_t*    my_pc  = (gidx >= 0) ? (d_pre_cnts  + (size_t)gidx * GIANT_W) : nullptr;
        uint32_t stats3a[13] = {};
        run_tu_decl_pass_dev_warp(
            ts, d_tus[tu], d_envs[tu], d_raw_jobs + (size_t)tu * max_jobs_per_tu,
            max_jobs_per_tu, cnt, my_dscr, init_jobs, s_ws,
            d_deferred, d_deferred_cnt, max_deferred,
            d_def_structs, d_def_struct_cnt, max_def_structs,
            d_def_inits, d_def_init_cnt, max_def_inits,
            want_prof ? stats3a : nullptr, my_pre, my_pc, pre_stride, exp_decl);
        if (lane == 0) {
            d_envs[tu].hot_cache = nullptr;
            d_tu_func_counts[tu] = cnt;
            d_tus[tu].func_count = cnt;
            if (want_prof) {
                uint32_t kclk = (uint32_t)((clock64() - t0) >> 10);
                if (d_trace && kclk > atomicMax(d_trace + 0, kclk)) {
                    d_trace[1] = tu;
                    d_trace[2] = d_tus[tu].tok_count;
                    d_trace[3] = stats3a[0];
                    d_trace[4] = stats3a[1];
                    d_trace[5] = stats3a[2];
                }
                if (d_tu_prof) {
                    uint32_t* tp = d_tu_prof + (size_t)tu * 16u;
                    tp[0]  = kclk;
                    tp[1]  = d_tus[tu].tok_count;
                    tp[2]  = (gidx >= 0) ? (uint32_t)(gidx + 1) : 0u;
                    tp[3]  = stats3a[0];
                    tp[4]  = stats3a[1];
                    tp[5]  = stats3a[2];
                    for (int pi = 0; pi < 7; pi++) tp[6 + pi] = stats3a[3 + pi];
                    tp[13] = stats3a[10];
                    tp[14] = stats3a[11];
                    tp[15] = stats3a[12];
                }
            }
        }
        __syncwarp();
    }
}

// Phase 3B-Struct Part 1A (TIER-1 FAST PATH): Ultra-Lean 32-Thread SMEM Parser (REG<=51, STACK=0, 8 blocks/SM = 256 thr/SM!)
// Captures ~75% of all structs (<=12 simple fields) in ~1.5ms/wave AND compacts ALL !def.done structs for Pass-0 layout!
__global__ __launch_bounds__(32, 8) void k_arch_d_decl_deferred_structs_fast(
    TokenStreamSoA ts,
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_slow_structs,
    uint32_t* __restrict__ d_slow_cnt,
    uint32_t* __restrict__ d_pend_out = nullptr,
    uint32_t* __restrict__ d_pend_cnt = nullptr)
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
        bool need_lay  = false;
        if (idx < n) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                if (!def.parsed) {
                    if (!run_deferred_struct_parse_fast_dev(ts, def, d_envs[def.tu_id], my_fbuf, 12u)) {
                        need_slow = true;
                    }
                }
                if (!def.done) need_lay = true;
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
        if (d_pend_out && d_pend_cnt) {
            uint32_t pmask = __ballot_sync(0xFFFFFFFFu, need_lay);
            if (pmask != 0u) {
                uint32_t pbase = 0u;
                if (lane == 0u) pbase = atomicAdd(d_pend_cnt, (uint32_t)__popc(pmask));
                pbase = __shfl_sync(0xFFFFFFFFu, pbase, 0);
                if (need_lay) {
                    uint32_t off = (uint32_t)__popc(pmask & ((1u << lane) - 1u));
                    if (pbase + off < max_def_structs) d_pend_out[pbase + off] = idx;
                }
            }
        }
    }
}

// Phase 3B-Struct Part 1B (TIER-2 SLOW PATH): Zero-divergence 1-thread-per-block parser (16 warps/SM = 1,312 independent workers!)
// Runs ONLY on the ~7% truly complex structs (nested anonymous structs/unions, >48 fields, __attribute__((aligned)))!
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
    while (true) {
        uint32_t slot = atomicAdd(d_next_struct, 1u);
        if (slot >= n_slow) break;
        uint32_t idx = d_slow_structs[slot];
        DeferredStructDef& def = d_def_structs[idx];
        if (!def.done && !def.parsed) {
            run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                          d_def_structs, d_def_struct_cnt, max_def_structs);
        }
    }
}

// Phase 3B-Struct Part 1 (all-in-one for PCH): Zero-divergence 1-thread-per-block parallel field-list parser!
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
        uint32_t idx = atomicAdd(d_next_struct, 1u);
        if (idx >= n) break;
        DeferredStructDef& def = d_def_structs[idx];
        if (!def.done && !def.parsed) {
            run_deferred_struct_parse_dev(ts, def, d_envs[def.tu_id], my_dscr,
                                          d_def_structs, d_def_struct_cnt, max_def_structs);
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

// Phase 3B-Struct Part 2 (Compact Pass 0): Runs ONLY on the ~25% !def.done structs from Tier-1 + nested structs from Tier-2!
// 100% warp utilization (no 75% idle lanes!), compile-time pass_tag=2u -> coop_cg=false dead-code-eliminated!
__global__ void k_arch_d_layout_deferred_structs_pass0_compact(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t orig_n,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t cur_tot = *d_def_struct_cnt;
    if (cur_tot > max_def_structs) cur_tot = max_def_structs;
    uint32_t extra = (cur_tot > orig_n) ? (cur_tot - orig_n) : 0u;
    uint32_t total = n_in + extra;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < total; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : ((slot < total) ? (orig_n + (slot - n_in)) : 0u);
        bool still_pend = false;
        if (slot < total) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_dev(def, d_envs[def.tu_id], false, d_def_structs, 2u);
                if (!def.done) still_pend = true;
            }
        }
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

// Phase 3B-Struct Part 2 (Passes 1..31): L1D-coherent active-list-only layout pass (~1.5ms across 7 passes!)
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

// Fast O(N)-diag Compact Pass 0 & Active-List Passes 1..31 (512-bit bloom + has_anon_agg guard!)
__global__ void k_arch_d_layout_deferred_structs_pass0_fast(
    DeferredStructDef* __restrict__ d_def_structs,
    const uint32_t* __restrict__ d_pend_in,
    uint32_t n_in,
    uint32_t orig_n,
    const uint32_t* __restrict__ d_def_struct_cnt,
    uint32_t max_def_structs,
    TuEnv* __restrict__ d_envs,
    uint32_t* __restrict__ d_pend_out,
    uint32_t* __restrict__ d_pend_cnt)
{
    uint32_t cur_tot = *d_def_struct_cnt;
    if (cur_tot > max_def_structs) cur_tot = max_def_structs;
    uint32_t extra = (cur_tot > orig_n) ? (cur_tot - orig_n) : 0u;
    uint32_t total = n_in + extra;
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t base = (blockIdx.x * blockDim.x) + (threadIdx.x & ~31u); base < total; base += gridDim.x * blockDim.x) {
        uint32_t slot = base + lane;
        uint32_t idx = (slot < n_in) ? d_pend_in[slot] : ((slot < total) ? (orig_n + (slot - n_in)) : 0u);
        bool still_pend = false;
        if (slot < total) {
            DeferredStructDef& def = d_def_structs[idx];
            if (!def.done) {
                run_deferred_struct_layout_fast_dev(def, d_envs[def.tu_id], false, d_def_structs, 2u);
                if (!def.done) still_pend = true;
            }
        }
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

__global__ void k_arch_d_layout_deferred_structs_list_fast(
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
                run_deferred_struct_layout_fast_dev(def, d_envs[def.tu_id], force_complete != 0u, d_def_structs, (uint8_t)pass_tag);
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

// Post-3Bs Lock-Free Allocator for deferred-struct .bss (pad[0]==251) & braced .data (pad[0]==252) variables!
__global__ void k_finalize_deferred_var_allocs(
    TokenStreamSoA ts,
    DeferredGlobalInit* __restrict__ d_inits,
    uint32_t n_inits,
    TuEnv* __restrict__ d_envs)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_inits) return;
    DeferredGlobalInit di = d_inits[i];
    if (di.pad[0] != 251u && di.pad[0] != 252u) return;

    TuEnv& env = d_envs[di.tu_id];
    if (di.decl_tid >= env.max_types || di.sid >= env.max_syms) {
        d_inits[i].pad[0] = 255u;
        return;
    }
    TypeRec& vt = env.types[di.decl_tid];
    if (vt.kind == TY_ARRAY && vt.is_complete && vt.base < env.max_types) {
        const TypeRec& et = env.types[vt.base];
        uint16_t eal = et.align ? et.align : 1u;
        if (eal > vt.align) vt.align = eal;
        vt.size = et.size * vt.array_len;
    }
    uint32_t al = (di.al > vt.align) ? di.al : (vt.align ? vt.align : 1u);
    uint32_t sz = vt.size ? vt.size : 8u;
    uint32_t cdata_idx = di.doff;

    if (di.pad[0] == 251u) {
        // Guard against a later initialized definition superseding this tentative definition!
        if (env.syms[di.sid].val != -1LL) {
            d_inits[i].pad[0] = 255u;
            return;
        }
        if (di.vsec == SEC_COMMON) {
            uint32_t c_al = al;
            if (vt.kind == TY_ARRAY && sz >= 16u && c_al < 16u) c_al = 16u;
            env.syms[di.sid].val = (int64_t)c_al;
            if (env.syms[di.sid].body_end < sz) env.syms[di.sid].body_end = sz;
        } else if (sec_is_custom(di.vsec)) {
            uint32_t cs_i = (uint32_t)(di.vsec - SEC_FIRST_CUSTOM);
            if (env.custom_secs && cs_i < env.max_custom_secs) atomicMax(&env.custom_secs[cs_i].align, al);
            if (env.cdata_items && cdata_idx != UINT32_MAX && cdata_idx < env.max_cdata_items) {
                env.cdata_items[cdata_idx].data_off = UINT32_MAX;
                env.cdata_items[cdata_idx].size     = sz;
                env.cdata_items[cdata_idx].align    = al;
            }
            env.syms[di.sid].val = 0;
        } else if (di.vsec == SEC_DATA) {
            uint32_t doff = tu_alloc_aligned_atomic(&env.data_size, env.data_cap, sz, al, env.data);
            if (doff == UINT32_MAX) doff = 0u;
            env.syms[di.sid].val = (int64_t)doff;
        } else if (di.vsec == SEC_RODATA) {
            uint32_t roff = tu_alloc_aligned_atomic(&env.rodata_size, env.rodata_cap, sz, al, env.rodata);
            if (roff == UINT32_MAX) roff = 0u;
            env.syms[di.sid].val = (int64_t)roff;
        } else {
            uint32_t boff = tu_alloc_aligned_atomic(&env.bss_size, 0x7FFFFFFFu, sz, al, nullptr);
            if (boff == UINT32_MAX) boff = 0u;
            env.syms[di.sid].val = (int64_t)boff;
        }
        d_inits[i].pad[0] = 255u;
        return;
    }

    // pad[0] == 252u: braced .data initializer -> compute flex size if needed, allocate .data, hand off to Phase 3B-Init!
    bool need_exact_struct_init = false;
    if (vt.kind == TY_STRUCT) {
        if (vt.members_count > 0u) {
            TokCursor fc{&ts, di.lbrace, di.rbrace + 1u, nullptr};
            sz += struct_flex_extra_bytes(fc, env, di.decl_tid);
        }
        if (di.rbrace <= di.lbrace + 64u) {
            need_exact_struct_init = true;
        } else {
            for (uint32_t m = 0u; m < vt.members_count && vt.members_start + m < env.max_fields; m++) {
                const FieldRec& f = env.fields[vt.members_start + m];
                if (f.bit_width > 0u || f.is_anon) { need_exact_struct_init = true; break; }
            }
        }
    }
    uint32_t doff = tu_alloc_aligned_atomic(&env.data_size, env.data_cap, sz, al, env.data);
    if (doff == UINT32_MAX) doff = 0u;
    env.syms[di.sid].val = (int64_t)doff;
    if (sec_is_custom(di.vsec)) {
        uint32_t cs_i = (uint32_t)(di.vsec - SEC_FIRST_CUSTOM);
        if (env.custom_secs && cs_i < env.max_custom_secs) atomicMax(&env.custom_secs[cs_i].align, al);
        if (env.cdata_items && cdata_idx != UINT32_MAX && cdata_idx < env.max_cdata_items) {
            env.cdata_items[cdata_idx].data_off = doff;
            env.cdata_items[cdata_idx].size     = sz;
            env.cdata_items[cdata_idx].align    = al;
        }
    }
    d_inits[i].doff   = doff;
    d_inits[i].sz     = sz;
    d_inits[i].al     = al;
    d_inits[i].pad[0] = need_exact_struct_init ? 2u : 0u;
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

__global__ __launch_bounds__(32, 10) void k_arch_d_check_func_redecls_fast(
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
        if (__ldg(&d_deferred[i].prev_ref) == UINT32_MAX) continue;
        const DeferredFuncDecl df = d_deferred[i];
        check_deferred_func_redecl_fast_dev(ts, df, d_envs[df.tu_id], my_pbuf, 8u, d_deferred);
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
        if (di.pad[0] == 250u) {
            // Deferred _Static_assert(...) evaluated in parallel AFTER Phase 3B-Struct!
            // Pass d_deferred via DeclScratchHdr so __same_type(..., &lazy_func) resolves lazy signatures!
            if (lane == 0) {
                DeclScratchHdr dsh{};
                dsh.deferred_arr = d_deferred;
                dsh.is_hdr_only  = 1u;
                TokCursor sc{&ts, di.lbrace, di.rbrace, &dsh};
                parse_and_check_static_assert(sc, d_envs[di.tu_id], nullptr);
            }
            __syncwarp();
            continue;
        }
        if (di.pad[0] == 2u) {
            // Exact full-struct emit_global_init (preserves bitfields, anon structs/unions, flex arrays!)
            if (lane == 0) {
                DeclScratchHdr dsh{};
                dsh.deferred_arr = d_deferred;
                dsh.is_hdr_only  = 1u;
                TokCursor ec{&ts, di.lbrace, di.rbrace + 1u, &dsh};
                emit_global_init(ec, d_envs[di.tu_id], di.doff, di.decl_tid, 0, di.vsec);
                s_ws.p0 = di.lbrace; s_ws.p1 = di.rbrace + 1u;
            }
            __syncwarp();
            warp_exec_ref_scan(ts, d_envs[di.tu_id], s_ws, lane);
            continue;
        }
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
    uint32_t* d_tu_func_counts, uint32_t num_tus,
    uint32_t* d_pch_order_scratch)
{
    if (num_tus == 0u) return;
    const uint32_t* d_order = nullptr;
    if (d_pch_order_scratch && num_tus > 32u) {
        k_group_tus_by_pch<<<1, 256>>>(d_tu_pch_id, num_tus, d_pch_order_scratch);
        d_order = d_pch_order_scratch;
    }
    k_clone_pch_envs<<<num_tus, 256>>>(
        d_pch_envs, d_pch_raw_jobs, d_pch_fcnt, pch_max_jobs, d_tu_pch_id, d_order,
        d_envs, d_raw_jobs, max_jobs_per_tu, d_tu_func_counts, num_tus);
}

void launch_select_giant_tus(
    const uint32_t* d_sorted_toks, const uint32_t* d_sorted_tus,
    uint32_t num_tus, uint32_t giant_thresh, uint32_t top_n,
    uint32_t* d_giant_tus, int32_t* d_tu_giant_idx, uint32_t* d_n_giant)
{
    if (num_tus == 0u) return;
    k_select_giant_tus<<<1, 256>>>(
        d_sorted_toks, d_sorted_tus, num_tus, giant_thresh, top_n,
        d_giant_tus, d_tu_giant_idx, d_n_giant);
}

void launch_decl_prescan_giant(
    TokenStreamSoA ts, const TuDesc* d_tus,
    const uint32_t* d_giant_tus, uint32_t max_giant,
    const uint32_t* d_n_giant,
    PreDeclItem* d_pre_items, uint32_t* d_pre_cnts,
    uint32_t pre_stride, uint32_t decl_exp_flags)
{
    if (max_giant == 0u) return;
    k_arch_d_decl_prescan_giant<<<max_giant * GIANT_W, 32>>>(
        ts, d_tus, d_giant_tus, max_giant, d_n_giant, d_pre_items, d_pre_cnts, pre_stride, decl_exp_flags);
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
    const uint32_t* d_pre_cnts,
    uint32_t* d_tu_prof,
    uint32_t pre_stride, uint32_t decl_exp_flags)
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
            ts, d_tus, s_small_gtus, num_tus, nullptr, s_small_items, s_small_cnts, MAX_PRE_PER_CHUNK, decl_exp_flags);
        d_tu_giant_idx = s_small_gidx;
        d_pre_items    = s_small_items;
        d_pre_cnts     = s_small_cnts;
        pre_stride     = MAX_PRE_PER_CHUNK;
    }
    k_arch_d_decl_pass<<<workers, 32>>>(
        ts, d_tus, d_tu_order, num_tus, d_next_tu, d_envs, d_raw_jobs, max_jobs_per_tu,
        d_tu_func_counts, d_decl_scratches, d_deferred, d_deferred_cnt, max_deferred,
        d_def_structs, d_def_struct_cnt, max_def_structs, d_trace,
        d_def_inits, d_def_init_cnt, max_def_inits, d_tu_giant_idx, d_pre_items, d_pre_cnts,
        d_tu_prof, pre_stride, decl_exp_flags);
}

void launch_decl_deferred_structs_fast(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_slow_structs, uint32_t* d_slow_cnt,
    uint32_t* d_pend_out, uint32_t* d_pend_cnt)
{
    ensure_decl_kernel_attrs();
    // Right-size grid for small waves (grid-stride loop handles any count cleanly!)
    uint32_t cap_blocks = (ts.total_tokens >> 9) + 8u;
    if (cap_blocks < blocks) blocks = cap_blocks;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_decl_deferred_structs_fast<<<blocks, 32>>>(
        ts, d_def_structs, d_def_struct_cnt, max_def_structs, d_envs, d_slow_structs, d_slow_cnt,
        d_pend_out, d_pend_cnt);
}

void launch_decl_deferred_structs_slow(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredStructDef* d_def_structs,
    const uint32_t* d_slow_structs, uint32_t n_slow,
    uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    uint32_t* d_next_struct, TuEnv* d_envs, DeclScratch* d_decl_scratches)
{
    if (n_slow == 0u || blocks == 0u) return;
    ensure_decl_kernel_attrs();
    if (n_slow < blocks) blocks = n_slow;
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
    if (blocks == 0u) return;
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

void launch_layout_deferred_structs_pass0_compact(
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in,
    uint32_t orig_n, const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_pend_out, uint32_t* d_pend_cnt)
{
    // Extra budget for any nested anonymous structs appended by slow parser beyond orig_n
    uint32_t est_tot = n_in + 4096u;
    uint32_t blocks = (est_tot + 127u) / 128u;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_layout_deferred_structs_pass0_compact<<<blocks, 128>>>(
        d_def_structs, d_pend_in, n_in, orig_n, d_def_struct_cnt, max_def_structs,
        d_envs, d_pend_out, d_pend_cnt);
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

void launch_layout_deferred_structs_pass0_fast(
    DeferredStructDef* d_def_structs,
    const uint32_t* d_pend_in, uint32_t n_in,
    uint32_t orig_n, const uint32_t* d_def_struct_cnt, uint32_t max_def_structs,
    TuEnv* d_envs, uint32_t* d_pend_out, uint32_t* d_pend_cnt)
{
    uint32_t est_tot = n_in + 4096u;
    uint32_t blocks = (est_tot + 127u) / 128u;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_layout_deferred_structs_pass0_fast<<<blocks, 128>>>(
        d_def_structs, d_pend_in, n_in, orig_n, d_def_struct_cnt, max_def_structs,
        d_envs, d_pend_out, d_pend_cnt);
}

void launch_layout_deferred_structs_list_fast(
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
    k_arch_d_layout_deferred_structs_list_fast<<<blocks, 128>>>(
        d_def_structs, d_pend_in, n_in, max_def_structs, d_envs, pass_tag, force_complete, d_pend_out, d_pend_cnt);
}

void launch_finalize_deferred_var_allocs(
    TokenStreamSoA ts, DeferredGlobalInit* d_inits,
    uint32_t n_inits, TuEnv* d_envs)
{
    if (n_inits == 0u) return;
    k_finalize_deferred_var_allocs<<<(n_inits + 127u) / 128u, 128>>>(ts, d_inits, n_inits, d_envs);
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

void launch_check_func_redecls_fast(
    uint32_t blocks,
    TokenStreamSoA ts, DeferredFuncDecl* d_deferred,
    uint32_t n_def, TuEnv* d_envs)
{
    if (n_def == 0u) return;
    uint32_t need = (n_def + 31u) / 32u;
    if (need < blocks) blocks = need;
    if (blocks < 1u) blocks = 1u;
    k_arch_d_check_func_redecls_fast<<<blocks, 32>>>(ts, d_deferred, n_def, d_envs);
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
