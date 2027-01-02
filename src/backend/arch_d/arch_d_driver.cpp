#include "core/compiler_api.hpp"
#include "core/dbg_ir.hpp"
#include "driver/experiments_i.hpp"
#include "driver/gpu_link_bridge.hpp"
#include "driver/startup_trace.hpp"
#include "core/gpu_primitives.hpp"
#include "backend/arch_d/arch_d_pool.hpp"
#include "backend/arch_d/hybrid_finalize.hpp"
#include "backend/decl/decl_pass.hpp"
#include "backend/decl/reach_classify.hpp"
#include "backend/decl/icf.hpp"
#include "backend/codegen/parse_lean.hpp"
#include "backend/codegen/parse_ir.hpp"
#include "backend/codegen/mini_gas_pack.hpp"
#include "backend/ir/ir_opt_inline_sroa.hpp"
#include "backend/ir/ir_opt_unroll.hpp"
#include "backend/ir/ir_opt_loop_tco.hpp"
#include "backend/ir/ir_opt_cfg.hpp"
#include "backend/ir/ir_opt_o3_select.hpp"
#include "backend/ir/ir_opt_simd.hpp"
#include "backend/ir/ir_passes.hpp"
#include "backend/elf/elf_emit.hpp"
#include "host/verify/ir_elf_verify.hpp"
#include "host/vfs/persistent_cache.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace arch_d {
ArchDPool g_arch_d_pool;
} // namespace arch_d

namespace {
static uint8_t* s_wide_pinned[2]      = {nullptr, nullptr};
static size_t   s_wide_pinned_cap[2]  = {0, 0};
static bool     s_wide_pinned_thp[2]  = {false, false};
static uint32_t s_wide_pinned_slot    = 0;
static uint8_t* s_view_mini_pin[2]    = {nullptr, nullptr};
static size_t   s_view_mini_cap[2]    = {0, 0};
static bool     s_view_mini_thp[2]    = {false, false};
static uint32_t s_view_mini_slot      = 0;
static DevBuf   s_view_is_pure_buf;
static DevBuf   s_view_layouts_buf;
static DevBuf   s_view_meta_buf;
static std::atomic<uint64_t> s_next_vram_view_id{1u};

static uint8_t* ad_ensure_view_mini_pinned(uint32_t sl_idx, size_t need_bytes) {
    if (need_bytes == 0) return nullptr;
    if (s_view_mini_pin[sl_idx] && need_bytes <= s_view_mini_cap[sl_idx]) {
        return s_view_mini_pin[sl_idx];
    }
    if (s_view_mini_pin[sl_idx]) {
        if (s_view_mini_thp[sl_idx]) {
            cudaHostUnregister(s_view_mini_pin[sl_idx]);
            std::free(s_view_mini_pin[sl_idx]);
        } else {
            cudaFreeHost(s_view_mini_pin[sl_idx]);
        }
        s_view_mini_pin[sl_idx] = nullptr;
        s_view_mini_cap[sl_idx] = 0;
        s_view_mini_thp[sl_idx] = false;
    }
    size_t want = (need_bytes + (8ULL << 20)) & ~(size_t(4095));
    if (want >= (2ULL << 20)) {
        size_t thp_sz = (want + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        void* p = nullptr;
        if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
            ::madvise(p, thp_sz, MADV_HUGEPAGE);
            volatile char* vp = static_cast<volatile char*>(p);
            for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
            if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                s_view_mini_pin[sl_idx] = static_cast<uint8_t*>(p);
                s_view_mini_cap[sl_idx] = thp_sz;
                s_view_mini_thp[sl_idx] = true;
                return s_view_mini_pin[sl_idx];
            }
            std::free(p);
        }
    }
    if (cudaMallocHost(&s_view_mini_pin[sl_idx], want) == cudaSuccess) {
        s_view_mini_cap[sl_idx] = want;
        s_view_mini_thp[sl_idx] = false;
        return s_view_mini_pin[sl_idx];
    }
    return nullptr;
}
static std::shared_ptr<std::vector<char>> s_cached_pch_src;
static const char*                        s_cached_pch_dptr = nullptr;
static uint32_t                           s_cached_pch_sz   = 0;

static uint8_t* ensure_wide_pinned_slot(uint32_t sl_idx, size_t need_bytes, size_t extra_pad) {
    if (need_bytes <= s_wide_pinned_cap[sl_idx] && s_wide_pinned[sl_idx]) return s_wide_pinned[sl_idx];
    if (s_wide_pinned[sl_idx]) {
        if (s_wide_pinned_thp[sl_idx]) {
            cudaHostUnregister(s_wide_pinned[sl_idx]);
            std::free(s_wide_pinned[sl_idx]);
        } else {
            cudaFreeHost(s_wide_pinned[sl_idx]);
        }
        s_wide_pinned[sl_idx] = nullptr;
        s_wide_pinned_cap[sl_idx] = 0;
        s_wide_pinned_thp[sl_idx] = false;
    }
    size_t want = (need_bytes + extra_pad) & ~(size_t(4095));
    if (gpucc::exp_i::startup_enabled() && want >= (2ULL << 20)) {
        size_t thp_sz = (want + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
        void* p = nullptr;
        if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
            arch_d::hint_transparent_hugepage(p, thp_sz);
            volatile char* vp = static_cast<volatile char*>(p);
            for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
            if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                s_wide_pinned[sl_idx] = static_cast<uint8_t*>(p);
                s_wide_pinned_cap[sl_idx] = thp_sz;
                s_wide_pinned_thp[sl_idx] = true;
                return s_wide_pinned[sl_idx];
            }
            std::free(p);
        }
    }
    if (cudaMallocHost(&s_wide_pinned[sl_idx], want) == cudaSuccess) {
        s_wide_pinned_cap[sl_idx] = want;
        s_wide_pinned_thp[sl_idx] = false;
        return s_wide_pinned[sl_idx];
    }
    return nullptr;
}

static std::mutex s_parse_carveout_mu;
static int        s_parse_carveout_val = -1;

static void ensure_parse_ir_carveout_configured(int carveout) {
    std::lock_guard<std::mutex> lk(s_parse_carveout_mu);
    if (s_parse_carveout_val == carveout) return;
    arch_d::configure_parse_ir_carveout(carveout);
    s_parse_carveout_val = carveout;
}

static void ad_init_cuda_mempool() {
    static uint64_t last_thresh = 0;
    const bool pipe = gpucc::exp_i::pipeline_enabled();
    const bool high_vram = (gpu_dev_info().vram_bytes >= (20ULL << 30));
    uint64_t want_thresh = pipe ? (high_vram ? (8ULL << 30) : (2ULL << 30)) : (1ULL << 30);
    if (last_thresh == want_thresh) return;
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool) {
        cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &want_thresh);
        last_thresh = want_thresh;
    }
}

template <typename T>
static T* ad_ensure_pooled(DevBuf& b, size_t count) {
    ad_init_cuda_mempool();
    size_t bytes = count * sizeof(T);
    if (bytes == 0) bytes = 16;
    if (bytes > b.cap) {
        if (b.ptr) CUDA_CHECK(cudaFreeAsync(b.ptr, 0));
        CUDA_CHECK(cudaMallocAsync(&b.ptr, bytes, 0));
        b.cap = bytes;
    }
    return (T*)b.ptr;
}

static void ad_release_pooled(DevBuf& b) {
    if (b.ptr) {
        cudaFreeAsync(b.ptr, 0);
        b.ptr = nullptr;
        b.cap = 0;
    }
}
} // namespace

static size_t g_prepaid_stack_vram = 0;

size_t gpu_arch_d_prepaid_stack_vram_bytes() {
    return g_prepaid_stack_vram;
}

size_t gpu_arch_d_reusable_vram_bytes() {
    size_t sum = arch_d::g_arch_d_pool.total_cap_bytes();
    int dev = 0;
    cudaGetDevice(&dev);
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
        uint64_t reserved = 0, used = 0;
        if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved) == cudaSuccess &&
            cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used) == cudaSuccess &&
            reserved > used) {
            sum += (size_t)(reserved - used);
        }
    }
    return sum;
}

void gpu_arch_d_preload_parse_ir() {
    cudaSetDevice(0);
    int parse_carveout = 50;
    if (const char* cv_env = getenv("GPUCC_PARSE_CARVEOUT")) {
        int v = atoi(cv_env);
        if (v >= 0 && v <= 100) parse_carveout = v;
    }
    auto t0 = gpucc::strace::Clock::now();
    ensure_parse_ir_carveout_configured(parse_carveout);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("bg.preload_parse_ir_cubin",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t0).count());
    }
}

void gpu_arch_d_release_pool() {
    arch_d::g_arch_d_pool.release_all();
    CUDA_CHECK(cudaStreamSynchronize(0));
    int dev = 0;
    cudaGetDevice(&dev);
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&pool, dev) == cudaSuccess && pool) {
        cudaMemPoolTrimTo(pool, 0);
    }
    for (int i = 0; i < 2; i++) {
        if (s_wide_pinned[i]) {
            if (s_wide_pinned_thp[i]) {
                cudaHostUnregister(s_wide_pinned[i]);
                std::free(s_wide_pinned[i]);
            } else {
                cudaFreeHost(s_wide_pinned[i]);
            }
            s_wide_pinned[i] = nullptr; s_wide_pinned_cap[i] = 0; s_wide_pinned_thp[i] = false;
        }
    }
    s_cached_pch_src.reset();
    s_cached_pch_dptr = nullptr;
    s_cached_pch_sz   = 0;
}

namespace {

struct ArchDWaveState {
    const TokenStreamSoA& ts;
    TokenStreamSoA        pch_ts{};
    TuDesc*               d_tus = nullptr;
    uint32_t              num_tus = 0;
    uint32_t              compile_flags = 0;
    const GpuPchContext*  pch = nullptr;
    const int8_t*         d_tu_pch_id = nullptr;
    GpuDiagArena          diag{};
    bool                  use_pch = false;
    bool                  tr = false;
    uint32_t              sm_cnt = 0;
    arch_d::ArchDPool&    P;

    uint32_t max_syms_tu = 0;
    uint32_t max_jobs_tu = 0;

    std::vector<TuEnv> h_envs{};
    TuEnv*             d_envs = nullptr;
    FuncJob*           d_raw_jobs = nullptr;
    uint32_t*          d_fcnt = nullptr;
    uint32_t*          d_foff = nullptr;
    DeferredFuncDecl*  d_deferred = nullptr;
    uint32_t*          d_bumps = nullptr;

    uint32_t  raw_total = 0;
    uint32_t  total_funcs = 0;
    uint32_t  h_n_def_pre = 0;
    uint32_t  bfs_alive = 0;

    FuncJob*  d_flat_raw = nullptr;
    FuncJob*  d_jobs = nullptr;
    uint32_t* d_bfs_queue = nullptr;
    uint32_t* d_keys_in = nullptr;
    uint32_t* d_keys_out = nullptr;
    uint32_t* d_vals_in = nullptr;
    uint32_t* d_vals_out = nullptr;
    uint32_t* d_sym_map = nullptr;

    uint32_t    warp_blocks = 1;
    uint32_t    ir_arena_cap = 0;
    uint32_t    code_arena_cap = 0;
    uint32_t    reloc_arena_cap = 0;
    IrOp*       d_ir_arena = nullptr;
    IrFuncMeta* d_meta = nullptr;
    uint8_t*    d_code_arena = nullptr;
    RelocRec*   d_reloc_arena = nullptr;

    bool      enable_icf = false;
    uint32_t* d_icf_canon = nullptr;
    uint8_t*  d_icf_ok = nullptr;

    // Optional debug sidecars (ALL nullptr when !cf_has_debug(compile_flags))
    uint32_t*       d_ir_loc        = nullptr;
    DbgFuncMetaGPU* d_dbg_func_meta = nullptr;
    DbgLocalVar*    d_dbg_vars      = nullptr;
    uint32_t        dbg_var_cap     = 0u;
    uint32_t*       d_ir_to_byte    = nullptr;
};

static void read_sym_name_for_trace(
    const ArchDWaveState& S, uint32_t tu_id, uint32_t sym_id, char* buf, size_t cap)
{
    if (tu_id >= S.num_tus || sym_id >= S.max_syms_tu) return;
    SymRec sr{};
    CUDA_CHECK(cudaMemcpy(&sr, S.h_envs[tu_id].syms + sym_id, sizeof(SymRec), cudaMemcpyDeviceToHost));
    uint32_t nl = (sr.name_len < cap - 1) ? sr.name_len : (uint32_t)(cap - 1);
    if (nl > 0 && !(sr.name_off & 0xC0000000u)) {
        CUDA_CHECK(cudaMemcpy(buf, S.ts.d_src + sr.name_off, nl, cudaMemcpyDeviceToHost));
        buf[nl] = 0;
    } else if (nl > 0 && (sr.name_off & 0x40000000u) && S.pch_ts.d_src) {
        CUDA_CHECK(cudaMemcpy(buf, S.pch_ts.d_src + (sr.name_off & 0x3FFFFFFFu), nl, cudaMemcpyDeviceToHost));
        buf[nl] = 0;
    } else if (nl > 0 && (sr.name_off & 0x80000000u) && S.h_envs[tu_id].synth_names) {
        uint32_t off = sr.name_off & 0x3FFFFFFFu;
        if (off + nl <= S.h_envs[tu_id].synth_cap) {
            CUDA_CHECK(cudaMemcpy(buf, S.h_envs[tu_id].synth_names + off, nl, cudaMemcpyDeviceToHost));
            buf[nl] = 0;
        }
    }
}

static void run_ir_dump_and_verify(const ArchDWaveState& S, BackendOpts& bopt) {
    if (S.total_funcs == 0) {
        if (bopt.dump_ir) fflush(stdout);
        return;
    }

    std::vector<FuncJob> h_jobs(S.total_funcs);
    std::vector<IrFuncMeta> h_meta(S.total_funcs);
    CUDA_CHECK(cudaMemcpy(h_jobs.data(), S.d_jobs, sizeof(FuncJob) * S.total_funcs, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_meta.data(), S.d_meta, sizeof(IrFuncMeta) * S.total_funcs, cudaMemcpyDeviceToHost));

    std::vector<IrOp> h_ops;
    for (uint32_t jid = 0; jid < S.total_funcs; jid++) {
        const FuncJob& fj = h_jobs[jid];
        const IrFuncMeta& fm = h_meta[jid];
        if (fj.func_flags & 16u) continue; // dead function eliminated post-IR

        char fnm[128] = "<anon>";
        read_sym_name_for_trace(S, fj.tu_id, fj.sym_id, fnm, sizeof(fnm));

        bool in_bounds = (fm.ir_off <= S.ir_arena_cap && fm.ir_len <= S.ir_arena_cap - fm.ir_off);
        h_ops.clear();
        if (in_bounds && fm.ir_len > 0) {
            h_ops.resize(fm.ir_len);
            CUDA_CHECK(cudaMemcpy(h_ops.data(), S.d_ir_arena + fm.ir_off,
                                  sizeof(IrOp) * fm.ir_len, cudaMemcpyDeviceToHost));
        }

        if (bopt.verify_ir) {
            std::string err;
            const IrOp* ops_ptr = (fm.ir_len > 0 && h_ops.size() == fm.ir_len) ? h_ops.data() : nullptr;
            if (!verify_ir_function(fnm, fm, S.ir_arena_cap, ops_ptr, err)) {
                fprintf(stderr, "[GPUCC_VERIFY_FAIL] %s\n", err.c_str());
                fflush(stderr);
                bopt.verify_failed = true;
            }
        }

        if (bopt.dump_ir && fm.ir_len > 0 && h_ops.size() == fm.ir_len) {
            printf("=== FUNC %s (tu=%u ir_len=%u callee_mask=0x%x) ===\n",
                   fnm, fj.tu_id, fm.ir_len, (unsigned)fm.used_callee_mask);
            for (uint32_t k = 0; k < fm.ir_len; k++) {
                const IrOp& o = h_ops[k];
                printf("  %04u: %s r1=%u r2=%u flags=0x%02x aux=%u imm=0x%llx\n",
                       k, ir_opcode_name(o.op), (unsigned)o.r1, (unsigned)o.r2,
                       (unsigned)o.flags, o.aux, (unsigned long long)o.imm);
            }
        }
    }
    if (bopt.dump_ir) fflush(stdout);
}

static void init_tu_envs(ArchDWaveState& S, const int8_t* h_wave_pch_ids = nullptr) {
    uint32_t avg_tok = S.ts.total_tokens / (S.num_tus ? S.num_tus : 1);
    bool heavy_tu = (avg_tok > 120000) || (S.use_pch && S.pch->max_pch_syms > 6000) ||
                    (S.num_tus <= 8 && S.ts.total_tokens > 200000);
    bool single_giant = (S.num_tus <= 8 && S.ts.total_tokens > 200000);
    bool wide_heavy = heavy_tu && (S.num_tus >= 200);
    bool ultra_wide = heavy_tu && (S.num_tus >= 256);

    const uint32_t MAX_TYPES_TU   = single_giant ? 65536 : (ultra_wide ? 45056 : (wide_heavy ? 45056 : (heavy_tu ? 49152 : 8192)));
    const uint32_t MAX_FIELDS_TU  = single_giant ? 131072 : (ultra_wide ? 57344 : (wide_heavy ? 57344 : (heavy_tu ? 98304 : 16384)));
    const uint32_t MAX_PARAMS_TU  = single_giant ? 131072 : (ultra_wide ? 65536 : (wide_heavy ? 65536 : (heavy_tu ? 98304 : 16384)));
    const uint32_t MAX_SYMS_TU    = single_giant ? 65536 : (ultra_wide ? 49152 : (wide_heavy ? 49152 : (heavy_tu ? 49152 : 8192)));
    const uint32_t MAX_RODATA_TU  = single_giant ? (8 * 1024 * 1024) : (ultra_wide ? (96 * 1024) : (wide_heavy ? (128 * 1024) : (256 * 1024)));
    const uint32_t MAX_DATA_TU    = single_giant ? (8 * 1024 * 1024) : (ultra_wide ? (480 * 1024) : (wide_heavy ? (512 * 1024) : (640 * 1024)));
    const uint32_t MAX_DRELOC_TU  = single_giant ? 65536 : (ultra_wide ? 3072 : (wide_heavy ? 8192 : (heavy_tu ? 16384 : 4096)));
    const uint32_t MAX_SYNTH_TU   = single_giant ? (1024 * 1024) : (ultra_wide ? (32 * 1024) : (wide_heavy ? (32 * 1024) : (64 * 1024)));
    const uint32_t MAX_ASM_TXT_TU = (S.compile_flags & CF_KERNEL_MODEL)
                                    ? (ultra_wide ? (192 * 1024) : (wide_heavy ? (256 * 1024) : (512 * 1024))) : (16 * 1024);
    const uint32_t MAX_JOBS_TU    = ultra_wide ? 20480 : (wide_heavy ? 20480 : (heavy_tu ? 28672 : 4096));

    S.max_syms_tu = MAX_SYMS_TU;
    S.max_jobs_tu = MAX_JOBS_TU;

    // Per-TU right-sized slab capacities for wide waves (>= 650 TUs) based on exact PCH base + delta token count!
    std::vector<uint32_t> v_ty(S.num_tus, MAX_TYPES_TU);
    std::vector<uint32_t> v_fi(S.num_tus, MAX_FIELDS_TU);
    std::vector<uint32_t> v_pa(S.num_tus, MAX_PARAMS_TU);
    std::vector<uint32_t> v_sy(S.num_tus, MAX_SYMS_TU);
    std::vector<uint32_t> v_da(S.num_tus, MAX_DATA_TU);
    size_t tot_ty = 0, tot_fi = 0, tot_pa = 0, tot_sy = 0, tot_da = 0;

    if (ultra_wide && S.use_pch && S.pch && S.pch->num_pchs > 0u) {
        std::vector<TuDesc> h_tus(S.num_tus);
        CUDA_CHECK(cudaMemcpy(h_tus.data(), S.d_tus, sizeof(TuDesc) * S.num_tus, cudaMemcpyDeviceToHost));
        std::vector<int8_t> h_pid_storage;
        const int8_t* h_pid = nullptr;
        if (gpucc::exp_i::pipeline_enabled() && h_wave_pch_ids != nullptr) {
            h_pid = h_wave_pch_ids;
        } else {
            h_pid_storage.assign(S.num_tus, -1);
            CUDA_CHECK(cudaMemcpy(h_pid_storage.data(), S.d_tu_pch_id, sizeof(int8_t) * S.num_tus, cudaMemcpyDeviceToHost));
            h_pid = h_pid_storage.data();
        }
        static const void* s_cached_penvs_dptr = nullptr;
        static uint32_t    s_cached_penvs_k    = 0;
        static std::vector<TuEnv> s_cached_penvs;
        const TuEnv* h_penvs_ptr = nullptr;
        std::vector<TuEnv> h_penvs_tmp;
        if (gpucc::exp_i::pipeline_enabled() &&
            s_cached_penvs_dptr == S.pch->d_pch_envs &&
            s_cached_penvs_k == S.pch->num_pchs &&
            s_cached_penvs.size() == S.pch->num_pchs) {
            h_penvs_ptr = s_cached_penvs.data();
        } else {
            h_penvs_tmp.resize(S.pch->num_pchs);
            CUDA_CHECK(cudaMemcpy(h_penvs_tmp.data(), S.pch->d_pch_envs, sizeof(TuEnv) * S.pch->num_pchs, cudaMemcpyDeviceToHost));
            if (gpucc::exp_i::pipeline_enabled()) {
                s_cached_penvs = h_penvs_tmp;
                s_cached_penvs_dptr = S.pch->d_pch_envs;
                s_cached_penvs_k = S.pch->num_pchs;
                h_penvs_ptr = s_cached_penvs.data();
            } else {
                h_penvs_ptr = h_penvs_tmp.data();
            }
        }
        const TuEnv* h_penvs = h_penvs_ptr;

        auto clamp_al = [](uint32_t v, uint32_t lo, uint32_t hi, uint32_t al) -> uint32_t {
            if (v < lo) v = lo;
            if (v > hi) v = hi;
            v = (v + al - 1u) & ~(al - 1u);
            return (v > hi) ? hi : v;
        };
        uint32_t real_max_sy = 0u;
        for (uint32_t t = 0; t < S.num_tus; t++) {
            int pid = (int)h_pid[t];
            uint32_t tk = h_tus[t].tok_count;
            uint32_t p_ty = 0, p_fi = 0, p_pa = 0, p_sy = 0;
            if (pid >= 0 && (uint32_t)pid < S.pch->num_pchs) {
                const TuEnv& pe = h_penvs[pid];
                p_ty = pe.num_types; p_fi = pe.num_fields; p_pa = pe.num_params;
                p_sy = pe.num_syms;
            }
            // Generous safety margin covering Decl + post-Decl lazy3Bf + ParseIR type/param/sym allocations!
            v_ty[t] = clamp_al(p_ty + std::max(2560u, tk / 12u + 2560u), 4096u, MAX_TYPES_TU, 64u);
            v_fi[t] = clamp_al(p_fi + std::max(2048u, tk / 14u + 2048u), 4096u, MAX_FIELDS_TU, 64u);
            v_pa[t] = clamp_al(p_pa + std::max(3072u, tk / 10u + 3072u), 4096u, MAX_PARAMS_TU, 64u);
            v_sy[t] = clamp_al(p_sy + std::max(2560u, tk / 10u + 2560u), 4096u, MAX_SYMS_TU, 64u);
            v_da[t] = MAX_DATA_TU;
            if (v_sy[t] > real_max_sy) real_max_sy = v_sy[t];
            tot_ty += v_ty[t]; tot_fi += v_fi[t]; tot_pa += v_pa[t]; tot_sy += v_sy[t]; tot_da += v_da[t];
        }
        if (real_max_sy > 0u) S.max_syms_tu = real_max_sy;
    } else {
        tot_ty = (size_t)S.num_tus * MAX_TYPES_TU;
        tot_fi = (size_t)S.num_tus * MAX_FIELDS_TU;
        tot_pa = (size_t)S.num_tus * MAX_PARAMS_TU;
        tot_sy = (size_t)S.num_tus * MAX_SYMS_TU;
        tot_da = (size_t)S.num_tus * MAX_DATA_TU;
    }

    TypeRec*        d_all_types   = S.P.types.ensure<TypeRec>(tot_ty);
    FieldRec*       d_all_fields  = ad_ensure_pooled<FieldRec>(S.P.fields, tot_fi);
    FuncParamRec*   d_all_params  = ad_ensure_pooled<FuncParamRec>(S.P.params, tot_pa);
    SymRec*         d_all_syms    = S.P.syms.ensure<SymRec>(tot_sy);
    int32_t*        d_all_shash   = S.P.shash.ensure<int32_t>((size_t)S.num_tus * TU_SYM_HASH_CAP);
    int32_t*        d_all_thash   = S.P.thash.ensure<int32_t>((size_t)S.num_tus * TU_SYM_HASH_CAP);
    uint8_t*        d_all_rodata  = S.P.rodata.ensure<uint8_t>((size_t)S.num_tus * MAX_RODATA_TU);
    uint8_t*        d_all_data    = S.P.data.ensure<uint8_t>(tot_da);
    RelocRec*       d_all_drelocs = S.P.drelocs.ensure<RelocRec>((size_t)S.num_tus * MAX_DRELOC_TU);
    char*           d_all_synth   = S.P.synth.ensure<char>((size_t)S.num_tus * MAX_SYNTH_TU);
    CustomSecRec*   d_all_csecs   = S.P.csecs.ensure<CustomSecRec>((size_t)S.num_tus * MAX_CUSTOM_SECS_TU);
    const uint32_t MAX_CDATA_TU   = 1536u;
    CustomDataItem* d_all_cdata   = S.P.cdata.ensure<CustomDataItem>((size_t)S.num_tus * MAX_CDATA_TU);
    char*           d_all_asm_txt = ad_ensure_pooled<char>(S.P.asm_text, (size_t)S.num_tus * MAX_ASM_TXT_TU);
    S.d_envs                      = S.P.envs.ensure<TuEnv>(S.num_tus);

    // Lazy-zero discipline: .rodata/.data/.syms are zeroed on allocation — zero 1.95 GB upfront GDDR6X writes!
    if (!S.use_pch) {
        CUDA_CHECK(cudaMemsetAsync(d_all_shash, 0xFF, (size_t)S.num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_all_thash, 0xFF, (size_t)S.num_tus * TU_SYM_HASH_CAP * sizeof(int32_t)));
    }

    S.h_envs.resize(S.num_tus);
    size_t off_ty = 0, off_fi = 0, off_pa = 0, off_sy = 0, off_da = 0;
    for (uint32_t t = 0; t < S.num_tus; t++) {
        TuEnv& e = S.h_envs[t];
        memset(&e, 0, sizeof(e));
        e.types           = d_all_types   + off_ty; e.max_types       = v_ty[t]; off_ty += v_ty[t];
        e.fields          = d_all_fields  + off_fi; e.max_fields      = v_fi[t]; off_fi += v_fi[t];
        e.params          = d_all_params  + off_pa; e.max_params      = v_pa[t]; off_pa += v_pa[t];
        e.syms            = d_all_syms    + off_sy; e.max_syms        = v_sy[t]; off_sy += v_sy[t];
        e.sym_hash        = d_all_shash   + (size_t)t * TU_SYM_HASH_CAP;
        e.tag_hash        = d_all_thash   + (size_t)t * TU_SYM_HASH_CAP;
        e.rodata          = d_all_rodata  + (size_t)t * MAX_RODATA_TU;  e.rodata_cap      = MAX_RODATA_TU;
        e.data            = d_all_data    + off_da; e.data_cap        = v_da[t]; off_da += v_da[t];
        e.data_relocs     = d_all_drelocs + (size_t)t * MAX_DRELOC_TU;  e.max_data_relocs = MAX_DRELOC_TU;
        e.synth_names     = d_all_synth   + (size_t)t * MAX_SYNTH_TU;   e.synth_cap       = MAX_SYNTH_TU;
        e.single_threaded = 1u;
        e.compile_flags   = S.compile_flags;
        e.custom_secs     = d_all_csecs   + (size_t)t * MAX_CUSTOM_SECS_TU; e.max_custom_secs = MAX_CUSTOM_SECS_TU;
        e.cdata_items     = d_all_cdata   + (size_t)t * MAX_CDATA_TU; e.max_cdata_items = MAX_CDATA_TU;
        e.asm_text        = d_all_asm_txt + (size_t)t * MAX_ASM_TXT_TU;     e.asm_text_cap    = MAX_ASM_TXT_TU;
        e.wave_src        = S.ts.d_src;
        e.pch_src         = S.pch_ts.d_src;
        e.tu_id           = t;
        e.diags           = S.diag.d_recs;
        e.diag_cnt        = S.diag.d_cnt;
        e.diag_cap        = S.diag.cap;
    }
    static TuEnv* s_pinned_envs     = nullptr;
    static size_t s_pinned_envs_cap = 0;
    if (S.num_tus > s_pinned_envs_cap) {
        if (s_pinned_envs) { cudaFreeHost(s_pinned_envs); s_pinned_envs = nullptr; s_pinned_envs_cap = 0; }
        size_t want = (S.num_tus < 2048u) ? 2048u : ((size_t)S.num_tus + 256u);
        if (cudaMallocHost(&s_pinned_envs, sizeof(TuEnv) * want) == cudaSuccess) {
            s_pinned_envs_cap = want;
        }
    }
    if (s_pinned_envs && S.num_tus <= s_pinned_envs_cap) {
        memcpy(s_pinned_envs, S.h_envs.data(), sizeof(TuEnv) * S.num_tus);
        CUDA_CHECK(cudaMemcpyAsync(S.d_envs, s_pinned_envs, sizeof(TuEnv) * S.num_tus, cudaMemcpyHostToDevice, 0));
    } else {
        CUDA_CHECK(cudaMemcpy(S.d_envs, S.h_envs.data(), sizeof(TuEnv) * S.num_tus, cudaMemcpyHostToDevice));
    }
}

struct DeclBfsExpFlags {
    bool decl = false;
    bool bfs  = false;
};

static DeclBfsExpFlags parse_decl_bfs_experiments() {
    DeclBfsExpFlags f{};
    const char* ev = getenv("GPUCC_EXPERIMENTS");
    if (!ev || !ev[0]) return f;
    const char* p = ev;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        if (!*p) break;
        const char* s = p;
        while (*p && *p != ',' && *p != ' ' && *p != '\t') p++;
        size_t n = (size_t)(p - s);
        if (n == 4 && memcmp(s, "none", 4) == 0) {
            f.decl = false;
            f.bfs  = false;
            return f;
        }
        if (n == 4 && memcmp(s, "decl", 4) == 0) f.decl = true;
        else if (n == 3 && memcmp(s, "bfs", 3) == 0) f.bfs = true;
    }
    return f;
}

static void run_d0_decl_pass(ArchDWaveState& S, CompileProfile& prof, CompiledObjResult& out) {
    auto be_t0 = std::chrono::high_resolution_clock::now();
    const DeclBfsExpFlags exp = parse_decl_bfs_experiments();
    (void)exp;
    S.d_raw_jobs = ad_ensure_pooled<FuncJob>(S.P.raw_jobs, (size_t)S.num_tus * S.max_jobs_tu);
    S.d_fcnt     = S.P.fcnt.ensure<uint32_t>(S.num_tus + 1);
    S.d_foff     = S.P.foff.ensure<uint32_t>(S.num_tus + 1);

    uint32_t max_decl_w = S.sm_cnt * 7u;
    uint32_t decl_workers = (S.num_tus < max_decl_w) ? S.num_tus : max_decl_w;
    if (decl_workers < 1) decl_workers = 1;
    uint32_t struct_workers = S.sm_cnt * 16u;
    uint32_t scr_cnt = (decl_workers > struct_workers) ? decl_workers : struct_workers;
    DeclScratch* d_decl_scratches = ad_ensure_pooled<DeclScratch>(S.P.decl_scratches, scr_cnt);

    uint32_t max_deferred = (S.ts.total_tokens / 32u) + S.num_tus * 64u + 16384u;
    if (max_deferred > 3200000u) max_deferred = 3200000u;
    S.d_deferred = ad_ensure_pooled<DeferredFuncDecl>(S.P.deferred_decls, max_deferred);

    uint32_t max_def_structs = (S.ts.total_tokens / 128u) + S.num_tus * 32u + 8192u;
    if (max_def_structs > 512000u) max_def_structs = 512000u;
    DeferredStructDef* d_def_structs = ad_ensure_pooled<DeferredStructDef>(S.P.deferred_structs, max_def_structs);

    uint32_t max_def_inits = S.num_tus * 64u + 16384u;
    if (max_def_inits > 262144u) max_def_inits = 262144u;
    DeferredGlobalInit* d_def_inits = S.P.deferred_inits.ensure<DeferredGlobalInit>(max_def_inits);

    S.d_bumps = S.P.bumps.ensure<uint32_t>(64);
    uint32_t* d_slow_structs = ad_ensure_pooled<uint32_t>(S.P.slow_structs, max_def_structs);
    uint32_t* d_pend_a       = ad_ensure_pooled<uint32_t>(S.P.pend_a, max_def_structs);
    uint32_t* d_pend_b       = ad_ensure_pooled<uint32_t>(S.P.pend_b, max_def_structs);
    CUDA_CHECK(cudaMemsetAsync(S.d_fcnt, 0, (S.num_tus + 1) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 8, 0, sizeof(uint32_t) * 56));

    // LPT order for Decl pass + Zero-D2H GPU Giant-TU selection for multi-warp prescan
    cudaEvent_t de_s0 = nullptr, de_s1 = nullptr;
    if (S.tr) {
        CUDA_CHECK(cudaEventCreate(&de_s0));
        CUDA_CHECK(cudaEventCreate(&de_s1));
        CUDA_CHECK(cudaEventRecord(de_s0));
    }
    uint32_t*    d_tu_order     = nullptr;
    uint32_t*    d_pch_ord_tmp  = nullptr;
    uint32_t     max_giant      = 0u;
    uint32_t*    d_giant_tus    = nullptr;
    int32_t*     d_tu_giant_idx = nullptr;
    PreDeclItem* d_pre_items    = nullptr;
    uint32_t*    d_pre_cnts     = nullptr;
    uint32_t*    d_n_giant_dev  = nullptr;
    uint32_t giant_thresh = exp.decl
        ? ((S.num_tus <= 8u) ? 32000u : ((S.compile_flags & CF_KERNEL_MODEL) ? 40000u : 25000u))
        : ((S.num_tus <= 8u) ? 32000u : ((S.compile_flags & CF_KERNEL_MODEL) ? 100000u : 40000u));
    const uint32_t max_giant_cap = exp.decl ? 288u : MAX_GIANT_TUS;
    const uint32_t pre_stride    = exp.decl ? 2048u : MAX_PRE_PER_CHUNK;
    const uint32_t decl_exp_flags = exp.decl ? 1u : 0u;
    if (S.num_tus > 1) {
        uint32_t* d_tk_in  = S.P.keys_in.ensure<uint32_t>(S.num_tus);
        uint32_t* d_tk_out = S.P.keys_out.ensure<uint32_t>(S.num_tus);
        uint32_t* d_tv_in  = S.P.vals_in.ensure<uint32_t>(S.num_tus);
        uint32_t* d_tv_out = S.P.vals_out.ensure<uint32_t>(S.num_tus);
        arch_d::launch_extract_tu_toks(S.d_tus, S.num_tus, d_tk_in, d_tv_in);
        gpu_prim::sort_pairs_desc(S.P.cub_tmp, d_tk_in, d_tk_out, d_tv_in, d_tv_out, S.num_tus);
        d_tu_order    = d_tv_out;
        d_pch_ord_tmp = d_tk_in;
        uint32_t top_n = (S.num_tus < max_giant_cap) ? S.num_tus : max_giant_cap;
        if (S.ts.total_tokens >= giant_thresh) {
            max_giant      = top_n;
            d_n_giant_dev  = S.d_bumps + 23;
            d_giant_tus    = S.P.giant_tus.ensure<uint32_t>(max_giant);
            d_tu_giant_idx = S.P.tu_giant_idx.ensure<int32_t>(S.num_tus);
            d_pre_items    = ad_ensure_pooled<PreDeclItem>(S.P.pre_items, (size_t)max_giant * GIANT_W * pre_stride);
            d_pre_cnts     = ad_ensure_pooled<uint32_t>(S.P.pre_cnts, max_giant * GIANT_W);
            arch_d::launch_select_giant_tus(
                d_tk_out, d_tv_out, S.num_tus, giant_thresh, top_n,
                d_giant_tus, d_tu_giant_idx, d_n_giant_dev);
        }
    } else if (S.num_tus == 1 && S.ts.total_tokens >= giant_thresh) {
        max_giant      = 1u;
        d_giant_tus    = S.P.giant_tus.ensure<uint32_t>(1u);
        d_tu_giant_idx = S.P.tu_giant_idx.ensure<int32_t>(1u);
        d_pre_items    = ad_ensure_pooled<PreDeclItem>(S.P.pre_items, (size_t)GIANT_W * pre_stride);
        d_pre_cnts     = ad_ensure_pooled<uint32_t>(S.P.pre_cnts, GIANT_W);
        CUDA_CHECK(cudaMemsetAsync(d_giant_tus, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_tu_giant_idx, 0, sizeof(int32_t)));
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_s1));

    if (out.start_bg_pin) out.start_bg_pin();
    if (S.tr) {
        double setup_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - be_t0).count();
        fprintf(stderr, "[TRACE] Decl start (setup=%.2fms)\n", setup_ms); fflush(stderr);
    }

    CUDA_CHECK(cudaEventRecord(S.P.ev0));
    cudaEvent_t de_cl = nullptr, de_pre = nullptr, de_3a = nullptr, de_3sf = nullptr,
                de_3ss = nullptr, de_3s = nullptr, de_3f = nullptr, de_3i = nullptr;
    if (S.tr) {
        CUDA_CHECK(cudaEventCreate(&de_cl));  CUDA_CHECK(cudaEventCreate(&de_pre));
        CUDA_CHECK(cudaEventCreate(&de_3a));  CUDA_CHECK(cudaEventCreate(&de_3sf));
        CUDA_CHECK(cudaEventCreate(&de_3ss)); CUDA_CHECK(cudaEventCreate(&de_3s));
        CUDA_CHECK(cudaEventCreate(&de_3f));  CUDA_CHECK(cudaEventCreate(&de_3i));
    }

    if (S.use_pch) {
        arch_d::launch_clone_pch_envs(
            (const TuEnv*)S.pch->d_pch_envs, (const FuncJob*)S.pch->d_pch_raw_jobs,
            S.pch->d_pch_fcnt, S.pch->pch_max_jobs, S.d_tu_pch_id,
            S.d_envs, S.d_raw_jobs, S.max_jobs_tu, S.d_fcnt, S.num_tus, d_pch_ord_tmp);
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_cl));
    if (max_giant > 0u) {
        arch_d::launch_decl_prescan_giant(S.ts, S.d_tus, d_giant_tus, max_giant, d_n_giant_dev, d_pre_items, d_pre_cnts,
                                          pre_stride, decl_exp_flags);
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_pre));

    bool decl_diag = S.tr && (getenv("GPUCC_DECL_DIAG") != nullptr);
    uint32_t* d_tu_prof = nullptr;
    if (decl_diag && S.num_tus > 0u) {
        CUDA_CHECK(cudaMalloc(&d_tu_prof, (size_t)S.num_tus * 16u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(d_tu_prof, 0, (size_t)S.num_tus * 16u * sizeof(uint32_t)));
    }

    arch_d::launch_decl_pass(
        decl_workers, S.ts, S.d_tus, d_tu_order, S.num_tus, S.d_bumps + 8, S.d_envs,
        S.d_raw_jobs, S.max_jobs_tu, S.d_fcnt, d_decl_scratches,
        S.d_deferred, S.d_bumps + 9, max_deferred,
        d_def_structs, S.d_bumps + 10, max_def_structs,
        S.tr ? (S.d_bumps + 24) : nullptr,
        d_def_inits, S.d_bumps + 17, max_def_inits,
        d_tu_giant_idx, d_pre_items, d_pre_cnts, d_tu_prof,
        pre_stride, decl_exp_flags);
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3a));

    arch_d::launch_decl_deferred_structs_fast(
        S.sm_cnt * 8u, S.ts, d_def_structs, S.d_bumps + 10, max_def_structs,
        S.d_envs, d_slow_structs, S.d_bumps + 19, d_pend_a, S.d_bumps + 20);

    uint32_t h_3a_cnts[16] = {};
    GPUCC_TIMED_SYNC("decl.h_3a_cnts", 60, "D2H", CUDA_CHECK(cudaMemcpy(h_3a_cnts, S.d_bumps + 9, sizeof(uint32_t) * 15, cudaMemcpyDeviceToHost)));
    S.h_n_def_pre         = (h_3a_cnts[0]  < max_deferred)    ? h_3a_cnts[0]  : max_deferred;
    uint32_t h_n_str_pre  = (h_3a_cnts[1]  < max_def_structs) ? h_3a_cnts[1]  : max_def_structs;
    uint32_t h_ni_pre     = (h_3a_cnts[8]  < max_def_inits)   ? h_3a_cnts[8]  : max_def_inits;
    uint32_t h_n_slow_str = (h_3a_cnts[10] < max_def_structs) ? h_3a_cnts[10] : max_def_structs;
    uint32_t h_n_pend0    = (h_3a_cnts[11] < max_def_structs) ? h_3a_cnts[11] : max_def_structs;
    uint32_t n_giant      = d_n_giant_dev ? h_3a_cnts[14] : max_giant;
    if (n_giant > max_giant) n_giant = max_giant;
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3sf));

    uint32_t h_n_slow_after_f2 = h_n_slow_str;
    if (h_n_slow_str > 0u) {
        uint32_t sw = (h_n_slow_str < struct_workers) ? h_n_slow_str : struct_workers;
        arch_d::launch_decl_deferred_structs_slow(
            sw, S.ts, d_def_structs, d_slow_structs, h_n_slow_str,
            S.d_bumps + 10, max_def_structs, S.d_bumps + 16, S.d_envs, d_decl_scratches);
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3ss));

    // Stage 1A diagnostic: inspect giant-TU prescan counts, overflows & item-kind breakdown ONLY if GPUCC_DECL_DIAG=1!
    if (S.tr && getenv("GPUCC_DECL_DIAG") && max_giant > 0u && n_giant > 0u && d_pre_cnts && d_pre_items && d_giant_tus) {
        std::vector<uint32_t> h_gtus(n_giant);
        std::vector<uint32_t> h_pcnts((size_t)n_giant * GIANT_W);
        std::vector<TuDesc>   h_td(S.num_tus);
        CUDA_CHECK(cudaMemcpy(h_gtus.data(), d_giant_tus, sizeof(uint32_t) * n_giant, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_pcnts.data(), d_pre_cnts, sizeof(uint32_t) * n_giant * GIANT_W, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_td.data(), S.d_tus, sizeof(TuDesc) * S.num_tus, cudaMemcpyDeviceToHost));
        uint32_t ovf_chunks = 0u, ovf_tus = 0u, max_chunk_cnt = 0u;
        uint64_t kind_cnt[16] = {};
        uint64_t ser_toks = 0ULL, tot_giant_toks = 0ULL;
        std::vector<PreDeclItem> h_chunk(pre_stride);
        for (uint32_t g = 0u; g < n_giant; g++) {
            tot_giant_toks += h_td[h_gtus[g]].tok_count;
            bool tu_ovf = false;
            for (uint32_t w = 0u; w < GIANT_W; w++) {
                uint32_t cn = h_pcnts[g * GIANT_W + w];
                if (cn > max_chunk_cnt) max_chunk_cnt = cn;
                if (cn + 2u >= pre_stride) { ovf_chunks++; tu_ovf = true; }
                if (cn > 0u && cn <= pre_stride) {
                    CUDA_CHECK(cudaMemcpy(h_chunk.data(),
                        d_pre_items + (size_t)(g * GIANT_W + w) * pre_stride,
                        sizeof(PreDeclItem) * cn, cudaMemcpyDeviceToHost));
                    for (uint32_t k = 0u; k < cn; k++) {
                        uint8_t pk = (uint8_t)(h_chunk[k].meta >> 24);
                        if (pk < 16u) kind_cnt[pk]++;
                        if (pk == PRE_SERIAL && h_chunk[k].end_pos > h_chunk[k].start_pos) {
                            ser_toks += (h_chunk[k].end_pos - h_chunk[k].start_pos);
                        }
                    }
                }
            }
            if (tu_ovf) ovf_tus++;
        }
        uint32_t sub_50_100 = 0u, sub_20_50 = 0u, sub_10_20 = 0u, sub_lt10 = 0u;
        uint64_t tok_50_100 = 0ULL, tok_20_50 = 0ULL, tok_10_20 = 0ULL, tok_lt10 = 0ULL;
        for (uint32_t t = 0u; t < S.num_tus; t++) {
            uint32_t tk = h_td[t].tok_count;
            if (tk >= giant_thresh) continue;
            if (tk >= 50000u)      { sub_50_100++; tok_50_100 += tk; }
            else if (tk >= 20000u) { sub_20_50++;  tok_20_50  += tk; }
            else if (tk >= 10000u) { sub_10_20++;  tok_10_20  += tk; }
            else                   { sub_lt10++;   tok_lt10   += tk; }
        }
        fprintf(stderr, "[TRACE-DECL-PRE] giant=%u/%u (thresh=%u, ovf_tus=%u, ovf_chunks=%u, max_chunk=%u/%u) | giant_toks=%.2fM ser_toks=%.2fM(%.1f%%) | kinds: fn=%llu st=%llu fwd=%llu ser=%llu td=%llu ev=%llu en=%llu addr=%llu asm=%llu eto=%llu sa=%llu\n",
                n_giant, max_giant, giant_thresh, ovf_tus, ovf_chunks, max_chunk_cnt, pre_stride,
                tot_giant_toks / 1e6, ser_toks / 1e6,
                tot_giant_toks ? (100.0 * (double)ser_toks / (double)tot_giant_toks) : 0.0,
                (unsigned long long)kind_cnt[PRE_FUNC], (unsigned long long)kind_cnt[PRE_STRUCT],
                (unsigned long long)kind_cnt[PRE_FWD_TAG], (unsigned long long)kind_cnt[PRE_SERIAL],
                (unsigned long long)kind_cnt[PRE_TYPEDEF], (unsigned long long)kind_cnt[PRE_EXTERN_VAR],
                (unsigned long long)kind_cnt[PRE_ENUM], (unsigned long long)kind_cnt[PRE_ADDRESSABLE],
                (unsigned long long)kind_cnt[PRE_TOP_ASM], (unsigned long long)kind_cnt[PRE_EXTERN_TYPEOF],
                (unsigned long long)kind_cnt[11]);
        fprintf(stderr, "[TRACE-DECL-BUCKETS] >=%uK: %u(%.2fM) | 50-100K: %u(%.2fM) | 20-50K: %u(%.2fM) | 10-20K: %u(%.2fM) | <10K: %u(%.2fM)\n",
                giant_thresh / 1000u, n_giant, tot_giant_toks / 1e6,
                sub_50_100, tok_50_100 / 1e6, sub_20_50, tok_20_50 / 1e6,
                sub_10_20, tok_10_20 / 1e6, sub_lt10, tok_lt10 / 1e6);
        fflush(stderr);
    }

    if (S.num_tus >= 256u) {
        ad_release_pooled(S.P.pre_items);
        ad_release_pooled(S.P.pre_cnts);
    }
    uint32_t layout_passes = 0u, layout_p0_rem = 0u;
    if (h_n_str_pre > 0u) {
        // Pass 0 on compact !def.done list (~25% of structs -> 100% warp utilization!),
        // followed by L1D-coherent active-list Passes 1..31 (~1.5ms total, 100% L1D-cached!)
        layout_passes = 1u;
        if (exp.decl) {
            arch_d::launch_layout_deferred_structs_pass0_fast(
                d_def_structs, d_pend_a, h_n_pend0, h_n_str_pre, S.d_bumps + 10, max_def_structs,
                S.d_envs, d_pend_b, S.d_bumps + 21);
        } else {
            arch_d::launch_layout_deferred_structs_pass0_compact(
                d_def_structs, d_pend_a, h_n_pend0, h_n_str_pre, S.d_bumps + 10, max_def_structs,
                S.d_envs, d_pend_b, S.d_bumps + 21);
        }
        uint32_t h_pend = 0u;
        GPUCC_TIMED_SYNC("decl.layout_p0_pend", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_pend, S.d_bumps + 21, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        if (h_pend > max_def_structs) h_pend = max_def_structs;
        layout_p0_rem = h_pend;
        uint32_t* d_pin = d_pend_b;
        uint32_t* d_pout = d_pend_a;
        uint32_t* d_pcnt = S.d_bumps + 20;
        for (uint32_t lp = 1u; lp < 32u && h_pend > 0u; lp++) {
            layout_passes++;
            CUDA_CHECK(cudaMemsetAsync(d_pcnt, 0, sizeof(uint32_t)));
            if (exp.decl) {
                arch_d::launch_layout_deferred_structs_list_fast(
                    (h_pend + 127u) / 128u, d_def_structs, d_pin, h_pend, max_def_structs,
                    S.d_envs, lp + 2u, (lp == 31u) ? 1u : 0u,
                    (lp == 31u) ? nullptr : d_pout, (lp == 31u) ? nullptr : d_pcnt);
            } else {
                arch_d::launch_layout_deferred_structs_list(
                    (h_pend + 127u) / 128u, d_def_structs, d_pin, h_pend, max_def_structs,
                    S.d_envs, lp + 2u, (lp == 31u) ? 1u : 0u,
                    (lp == 31u) ? nullptr : d_pout, (lp == 31u) ? nullptr : d_pcnt);
            }
            if (lp == 31u) break;
            GPUCC_TIMED_SYNC("decl.layout_loop_pend", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_pend, d_pcnt, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            if (h_pend > max_def_structs) h_pend = max_def_structs;
            std::swap(d_pin, d_pout);
            d_pcnt = (d_pcnt == S.d_bumps + 20) ? (S.d_bumps + 21) : (S.d_bumps + 20);
        }
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3s));
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3f));

    if (h_ni_pre > 0u) {
        if (exp.decl) {
            arch_d::launch_finalize_deferred_var_allocs(S.ts, d_def_inits, h_ni_pre, S.d_envs);
        }
        arch_d::launch_expand_big_inits(S.ts, d_def_inits, h_ni_pre, S.d_bumps + 17, max_def_inits, S.d_envs);
        GPUCC_TIMED_SYNC("decl.expand_inits_cnt", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_ni_pre, S.d_bumps + 17, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        if (h_ni_pre > max_def_inits) h_ni_pre = max_def_inits;
        uint32_t* d_init_order = nullptr;
        if (h_ni_pre > 32u) {
            uint32_t* d_ik_in  = S.P.keys_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_ik_out = S.P.keys_out.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_in  = S.P.vals_in.ensure<uint32_t>(h_ni_pre);
            uint32_t* d_iv_out = S.P.vals_out.ensure<uint32_t>(h_ni_pre);
            arch_d::launch_extract_init_lens(d_def_inits, h_ni_pre, d_ik_in, d_iv_in);
            gpu_prim::sort_pairs_desc(S.P.cub_tmp, d_ik_in, d_ik_out, d_iv_in, d_iv_out, h_ni_pre);
            d_init_order = d_iv_out;
        }
        uint32_t init_w = (h_ni_pre < S.sm_cnt * 6u) ? h_ni_pre : (S.sm_cnt * 6u);
        arch_d::launch_decl_deferred_inits(
            init_w, S.ts, d_def_inits, d_init_order, S.d_bumps + 17, max_def_inits,
            S.d_bumps + 18, S.d_envs, S.d_deferred, S.tr ? (S.d_bumps + 32) : nullptr);
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(de_3i));

    gpu_prim::exclusive_sum(S.P.cub_tmp, S.d_fcnt, S.d_foff, S.num_tus + 1);
    GPUCC_TIMED_SYNC("decl.total_funcs", 4, "D2H", CUDA_CHECK(cudaMemcpy(&S.total_funcs, S.d_foff + S.num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
    CUDA_CHECK(cudaEventRecord(S.P.ev1));
    GPUCC_TIMED_SYNC("decl.end_ev_sync", 0, "EvSync", CUDA_CHECK(cudaEventSynchronize(S.P.ev1)));
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
    prof.gpu_decl_pass_ms = fms;
    prof.total_funcs = S.total_funcs;
    S.raw_total = S.total_funcs;

    if (S.tr) {
        size_t mfree = 0, mtotal = 0;
        cudaMemGetInfo(&mfree, &mtotal);
        std::vector<TuEnv> h_post(S.num_tus);
        CUDA_CHECK(cudaMemcpy(h_post.data(), S.d_envs, sizeof(TuEnv) * S.num_tus, cudaMemcpyDeviceToHost));
        uint32_t mx_ty=0, mx_fi=0, mx_pa=0, mx_sy=0, mx_ro=0, mx_da=0, mx_dr=0, mx_sn=0, mx_as=0;
        uint32_t pct_ty=0, pct_fi=0, pct_pa=0, pct_sy=0, pct_da=0;
        for (uint32_t t = 0; t < S.num_tus; t++) {
            mx_ty = std::max(mx_ty, h_post[t].num_types);
            mx_fi = std::max(mx_fi, h_post[t].num_fields);
            mx_pa = std::max(mx_pa, h_post[t].num_params);
            mx_sy = std::max(mx_sy, h_post[t].num_syms);
            mx_ro = std::max(mx_ro, h_post[t].rodata_size);
            mx_da = std::max(mx_da, h_post[t].data_size);
            mx_dr = std::max(mx_dr, h_post[t].num_data_relocs);
            mx_sn = std::max(mx_sn, h_post[t].synth_used);
            mx_as = std::max(mx_as, h_post[t].asm_text_used);
            if (h_post[t].max_types)  pct_ty = std::max(pct_ty, (uint32_t)((100ULL * h_post[t].num_types)  / h_post[t].max_types));
            if (h_post[t].max_fields) pct_fi = std::max(pct_fi, (uint32_t)((100ULL * h_post[t].num_fields) / h_post[t].max_fields));
            if (h_post[t].max_params) pct_pa = std::max(pct_pa, (uint32_t)((100ULL * h_post[t].num_params) / h_post[t].max_params));
            if (h_post[t].max_syms)   pct_sy = std::max(pct_sy, (uint32_t)((100ULL * h_post[t].num_syms)   / h_post[t].max_syms));
            if (h_post[t].data_cap)   pct_da = std::max(pct_da, (uint32_t)((100ULL * h_post[t].data_size)  / h_post[t].data_cap));
        }
        fprintf(stderr, "[TRACE-PEAK] tus=%u vram_free=%.0f/%.0fMB | ty=%u(%u%%) fi=%u(%u%%) pa=%u(%u%%) sy=%u(%u%%) ro=%uK/%uK da=%uK(%u%%) dr=%u/%u sn=%uK/%uK as=%uK/%uK\n",
                S.num_tus, mfree / 1048576.0, mtotal / 1048576.0,
                mx_ty, pct_ty, mx_fi, pct_fi, mx_pa, pct_pa,
                mx_sy, pct_sy, mx_ro>>10, S.h_envs[0].rodata_cap>>10,
                mx_da>>10, pct_da, mx_dr, S.h_envs[0].max_data_relocs,
                mx_sn>>10, S.h_envs[0].synth_cap>>10, mx_as>>10, S.h_envs[0].asm_text_cap>>10);
        fflush(stderr);
    }

    if (S.tr) {
        uint32_t dt[6] = {};
        CUDA_CHECK(cudaMemcpy(dt, S.d_bumps + 24, sizeof(uint32_t) * 6, cudaMemcpyDeviceToHost));
        uint32_t it[7] = {};
        if (h_ni_pre > 0u) CUDA_CHECK(cudaMemcpy(it, S.d_bumps + 32, sizeof(uint32_t) * 7, cudaMemcpyDeviceToHost));
        float msort = 0, mcl = 0, mpre = 0, m3a = 0, m3sf = 0, m3ss = 0, m3sl = 0, m3s = 0, m3f = 0, m3i = 0, mfoff = 0;
        CUDA_CHECK(cudaEventElapsedTime(&msort, de_s0,  de_s1));
        CUDA_CHECK(cudaEventElapsedTime(&mcl,   S.P.ev0, de_cl));
        CUDA_CHECK(cudaEventElapsedTime(&mpre,  de_cl,   de_pre));
        CUDA_CHECK(cudaEventElapsedTime(&m3a,   de_pre,  de_3a));
        CUDA_CHECK(cudaEventElapsedTime(&m3sf,  de_3a,   de_3sf));
        CUDA_CHECK(cudaEventElapsedTime(&m3ss,  de_3sf,  de_3ss));
        CUDA_CHECK(cudaEventElapsedTime(&m3sl,  de_3ss,  de_3s));
        CUDA_CHECK(cudaEventElapsedTime(&m3s,   de_3a,   de_3s));
        CUDA_CHECK(cudaEventElapsedTime(&m3f,   de_3s,   de_3f));
        CUDA_CHECK(cudaEventElapsedTime(&m3i,   de_3f,   de_3i));
        CUDA_CHECK(cudaEventElapsedTime(&mfoff, de_3i,   S.P.ev1));
        fprintf(stderr, "[TRACE] Decl done (%.2fms [sort+sel=%.2f cl=%.2f pre=%.2f(g=%u) 3A=%.2f 3Bs=%.2f(n=%u f=%.2f s=%.2f(%u->%u) lay=%.2f(p=%u,r0=%u)) 3Bf=LAZY(raw=%u) 3Bi=%.2f(n=%u) foff=%.2f] funcs=%u slow_decl=%uKclk@tu=%u(%u toks,scan=%uK,brk=%u,d=%u))\n",
                fms, msort, mcl, mpre, n_giant, m3a, m3s, h_n_str_pre, m3sf, m3ss, h_n_slow_str, h_n_slow_after_f2, m3sl, layout_passes, layout_p0_rem, S.h_n_def_pre, m3i, h_ni_pre, mfoff, S.total_funcs, dt[0], dt[1], dt[2], dt[3], dt[4], dt[5]);
        if (h_ni_pre > 0u && it[0] > 0u) {
            char iname[96] = "-";
            read_sym_name_for_trace(S, it[1], it[2], iname, sizeof(iname));
            fprintf(stderr, "[TRACE-3BI] slow=%uKclk@tu=%u sym=%s ntoks=%u vt=%u et=%u mode=%u fb=%u tot_fb=%u\n",
                    it[0], it[1], iname, it[3], it[4] >> 8, it[4] & 0xFFu, it[5] >> 8, it[5] & 0xFFu, it[6]);
        }
        if (decl_diag && d_tu_prof) {
            std::vector<uint32_t> h_tp((size_t)S.num_tus * 16u);
            CUDA_CHECK(cudaMemcpy(h_tp.data(), d_tu_prof, sizeof(uint32_t) * S.num_tus * 16u, cudaMemcpyDeviceToHost));
            cudaFree(d_tu_prof);
            d_tu_prof = nullptr;

            std::vector<uint32_t> ord(S.num_tus);
            for (uint32_t t = 0u; t < S.num_tus; t++) ord[t] = t;
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return h_tp[(size_t)a * 16u] > h_tp[(size_t)b * 16u];
            });
            fprintf(stderr, "[TRACE-DECL-TOP15] (tus=%u, giant_thresh=%u)\n", S.num_tus, giant_thresh);
            uint32_t topk = (S.num_tus < 15u) ? S.num_tus : 15u;
            for (uint32_t r = 0u; r < topk; r++) {
                uint32_t tu = ord[r];
                const uint32_t* p = &h_tp[(size_t)tu * 16u];
                uint32_t tot_k = p[0], toks = p[1], g1 = p[2], scan_k = p[3], brk = p[4], nd = p[5];
                uint32_t ser_k = (tot_k > scan_k) ? (tot_k - scan_k) : 0u;
                char snip[88] = "";
                if (p[13] > 0u && p[15] < S.ts.total_tokens) {
                    uint32_t off0 = 0u;
                    CUDA_CHECK(cudaMemcpy(&off0, S.ts.d_off + p[15], sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    if (off0 < S.ts.src_size) {
                        uint32_t sl = (S.ts.src_size - off0 < 72u) ? (S.ts.src_size - off0) : 72u;
                        CUDA_CHECK(cudaMemcpy(snip, S.ts.d_src + off0, sl, cudaMemcpyDeviceToHost));
                        snip[sl] = 0;
                        for (uint32_t c = 0u; c < sl; c++) {
                            if (snip[c] == '\n' || snip[c] == '\r' || snip[c] == '\t') snip[c] = ' ';
                        }
                    }
                }
                fprintf(stderr, "  #%2u tu=%4u %c toks=%7u tot=%6uK(scan=%5uK ser=%5uK) brk=%3u d=%5u | pre[fn=%4uK st=%4uK fw=%3uK en=%4uK td=%4uK ev=%4uK ot=%3uK] maxSer=%5uK(%5u toks) \"%s\"\n",
                        r + 1u, tu, g1 ? 'G' : 'N', toks, tot_k, scan_k, ser_k, brk, nd,
                        p[6], p[7], p[8], p[9], p[10], p[11], p[12], p[13], p[14], snip);
            }
            fprintf(stderr, "[TRACE-DECL-TOP5-NONGIANT]\n");
            uint32_t ng_shown = 0u;
            for (uint32_t r = 0u; r < S.num_tus && ng_shown < 5u; r++) {
                uint32_t tu = ord[r];
                const uint32_t* p = &h_tp[(size_t)tu * 16u];
                if (p[2] != 0u) continue;
                uint32_t tot_k = p[0], toks = p[1], scan_k = p[3], brk = p[4], nd = p[5];
                uint32_t ser_k = (tot_k > scan_k) ? (tot_k - scan_k) : 0u;
                fprintf(stderr, "  NG#%u tu=%4u toks=%7u tot=%6uK(scan=%5uK ser=%5uK) brk=%3u d=%5u\n",
                        ++ng_shown, tu, toks, tot_k, scan_k, ser_k, brk, nd);
            }
            // PCH clone bytes & redecl count diagnostic
            if (S.use_pch && S.pch && S.pch->num_pchs > 0u) {
                std::vector<int8_t> h_pid(S.num_tus, -1);
                std::vector<TuEnv>  h_penvs(S.pch->num_pchs);
                std::vector<uint32_t> h_pfcnt(S.pch->num_pchs, 0u);
                CUDA_CHECK(cudaMemcpy(h_pid.data(), S.d_tu_pch_id, sizeof(int8_t) * S.num_tus, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_penvs.data(), S.pch->d_pch_envs, sizeof(TuEnv) * S.pch->num_pchs, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(h_pfcnt.data(), S.pch->d_pch_fcnt, sizeof(uint32_t) * S.pch->num_pchs, cudaMemcpyDeviceToHost));
                uint64_t b_ty=0, b_fi=0, b_pa=0, b_sy=0, b_ht=0, b_dr=0, b_fj=0, n_pch_tus=0;
                for (uint32_t t = 0u; t < S.num_tus; t++) {
                    int pid = (int)h_pid[t];
                    if (pid < 0 || (uint32_t)pid >= S.pch->num_pchs) continue;
                    n_pch_tus++;
                    const TuEnv& pe = h_penvs[pid];
                    b_ty += (uint64_t)pe.num_types  * sizeof(TypeRec);
                    b_fi += (uint64_t)pe.num_fields * sizeof(FieldRec);
                    b_pa += (uint64_t)pe.num_params * sizeof(FuncParamRec);
                    b_sy += (uint64_t)pe.num_syms   * sizeof(SymRec);
                    b_ht += (uint64_t)TU_SYM_HASH_CAP * 2ULL * sizeof(int32_t);
                    b_dr += (uint64_t)pe.rodata_size + pe.data_size + pe.num_data_relocs * sizeof(RelocRec) + pe.synth_used + pe.asm_text_used;
                    b_fj += (uint64_t)h_pfcnt[pid] * sizeof(FuncJob);
                }
                uint64_t b_tot = b_ty + b_fi + b_pa + b_sy + b_ht + b_dr + b_fj;
                fprintf(stderr, "[TRACE-PCH-CLONE] pch_tus=%llu/%u total=%.1fMB (ty=%.1f fi=%.1f pa=%.1f sy=%.1f hash=%.1f data=%.1f jobs=%.1f)\n",
                        (unsigned long long)n_pch_tus, S.num_tus, b_tot / 1e6,
                        b_ty / 1e6, b_fi / 1e6, b_pa / 1e6, b_sy / 1e6, b_ht / 1e6, b_dr / 1e6, b_fj / 1e6);
            }
            if (S.h_n_def_pre > 0u) {
                std::vector<DeferredFuncDecl> h_def(S.h_n_def_pre);
                CUDA_CHECK(cudaMemcpy(h_def.data(), S.d_deferred, sizeof(DeferredFuncDecl) * S.h_n_def_pre, cudaMemcpyDeviceToHost));
                uint32_t n_redecl = 0u, n_skip1 = 0u, n_skip2 = 0u;
                for (uint32_t i = 0u; i < S.h_n_def_pre; i++) {
                    if (h_def[i].prev_ref != UINT32_MAX) n_redecl++;
                    if (h_def[i].skip == 1u) n_skip1++;
                    else if (h_def[i].skip == 2u) n_skip2++;
                }
                fprintf(stderr, "[TRACE-DECL-REDECL] total_def=%u prev_ref_set=%u (%.1f%%) skip1=%u skip2=%u\n",
                        S.h_n_def_pre, n_redecl, 100.0 * (double)n_redecl / (double)S.h_n_def_pre, n_skip1, n_skip2);
            }
            fflush(stderr);
        } else if (d_tu_prof) {
            cudaFree(d_tu_prof);
            d_tu_prof = nullptr;
        }
        fflush(stderr);
        cudaEventDestroy(de_s0); cudaEventDestroy(de_s1);
        cudaEventDestroy(de_cl); cudaEventDestroy(de_pre); cudaEventDestroy(de_3a); cudaEventDestroy(de_3sf);
        cudaEventDestroy(de_3ss); cudaEventDestroy(de_3s); cudaEventDestroy(de_3f); cudaEventDestroy(de_3i);
    }
}

static void run_d0_bfs_classify_sort(ArchDWaveState& S, CompileProfile& prof) {
    const DeclBfsExpFlags exp = parse_decl_bfs_experiments();
    uint32_t raw_alloc = S.raw_total ? S.raw_total : 1;
    S.d_flat_raw = ad_ensure_pooled<FuncJob>(S.P.raw_flat_jobs, raw_alloc);
    S.d_keys_in  = S.P.keys_in.ensure<uint32_t>(raw_alloc);
    S.d_keys_out = S.P.keys_out.ensure<uint32_t>(raw_alloc);
    S.d_vals_in  = S.P.vals_in.ensure<uint32_t>(raw_alloc);
    S.d_vals_out = S.P.vals_out.ensure<uint32_t>(raw_alloc);
    S.d_sym_map  = S.P.sym_map.ensure<uint32_t>((size_t)S.num_tus * S.max_syms_tu);

    cudaEvent_t se_0, se_1, se_2, se_2f, se_3, se_4, se_4p, se_5, se_5r, se_6, se_c1, se_c2;
    if (S.tr) {
        cudaEventCreate(&se_0); cudaEventCreate(&se_1); cudaEventCreate(&se_2); cudaEventCreate(&se_2f);
        cudaEventCreate(&se_3); cudaEventCreate(&se_4); cudaEventCreate(&se_4p); cudaEventCreate(&se_5);
        cudaEventCreate(&se_5r); cudaEventCreate(&se_6); cudaEventCreate(&se_c1); cudaEventCreate(&se_c2);
    }
    int bfs_iters = 0;
    int bfs_d2h_cnt = 0;
    bool bfs_used_coop = false;
    uint32_t n_live_def = 0;
    uint32_t n_const_cands = 0;
    uint32_t n_const_found = 0;

    CUDA_CHECK(cudaEventRecord(S.P.ev0));
    if (S.tr) CUDA_CHECK(cudaEventRecord(se_0));

    S.d_jobs = S.d_flat_raw;
    if (S.raw_total > 0) {
        uint32_t* d_job_alive   = S.P.job_alive.ensure<uint32_t>(raw_alloc);
        S.d_bfs_queue           = S.P.front_a.ensure<uint32_t>(raw_alloc);
        uint32_t* d_const_cands = S.P.front_b.ensure<uint32_t>(raw_alloc);
        uint32_t* d_live_cnt    = S.P.live_cnt.ensure<uint32_t>(S.num_tus + 1);
        uint32_t* d_live_off    = S.P.live_off.ensure<uint32_t>(S.num_tus + 1);
        uint32_t* d_def_claimed = nullptr;
        uint32_t* d_live_def_idx = nullptr;
        if (S.h_n_def_pre > 0u) {
            uint32_t claim_words = (S.h_n_def_pre + 31u) >> 5;
            d_def_claimed  = S.P.def_claimed.ensure<uint32_t>(claim_words);
            d_live_def_idx = S.P.live_def_idx.ensure<uint32_t>(S.h_n_def_pre);
            CUDA_CHECK(cudaMemsetAsync(d_def_claimed, 0, sizeof(uint32_t) * claim_words));
            CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 22, 0, sizeof(uint32_t)));
        }

        CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 6, 0, sizeof(uint32_t) * 5));
        CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 22, 0, sizeof(uint32_t) * 5));
        CUDA_CHECK(cudaMemsetAsync(d_live_cnt, 0, sizeof(uint32_t) * (S.num_tus + 1)));

        arch_d::launch_compact_and_seed_d(
            S.d_raw_jobs, S.d_fcnt, S.d_foff, S.num_tus, S.max_jobs_tu, S.max_syms_tu,
            S.d_tus, S.d_envs, S.d_flat_raw, S.d_sym_map, d_job_alive, S.d_bfs_queue, S.d_bumps + 6);
        if (S.num_tus >= 256u) {
            ad_release_pooled(S.P.raw_jobs);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_1));

        if (exp.bfs) {
            // Adaptive Tail-Cooperative BFS:
            // - Hardware-scheduled k_reach_expand_block handles wide frontiers (>1024 funcs) at full SM occupancy,
            //   then hands off ALL remaining tail levels (front_cnt <= 1024) to ONE zero-host-roundtrip cooperative kernel!
            // - Eliminates 7..10 host D2H sync roundtrips on small frontiers with clean fallback if coop is unsupported!
            uint32_t q_head = 0u;
            uint32_t q_tail = 0u;
            GPUCC_TIMED_SYNC("bfs.seed_q_tail", 4, "D2H", CUDA_CHECK(cudaMemcpy(&q_tail, S.d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            bfs_d2h_cnt = 1;
            while (q_head < q_tail && bfs_iters < 32) {
                uint32_t front_cnt = q_tail - q_head;
                if (front_cnt <= 1024u) {
                    if (arch_d::launch_reach_expand_coop(
                            S.ts, S.pch_ts, S.d_flat_raw, S.d_envs, S.d_sym_map, S.max_syms_tu,
                            S.raw_total, q_head, (uint32_t)(32 - bfs_iters),
                            d_job_alive, S.d_bfs_queue, S.d_bumps + 6,
                            d_def_claimed, d_live_def_idx, S.d_bumps + 22, S.h_n_def_pre,
                            S.d_bumps + 23, S.d_bumps + 26)) {
                        bfs_used_coop = true;
                        uint32_t h_bfs_out[21] = {};
                        GPUCC_TIMED_SYNC("bfs.coop_out", sizeof(h_bfs_out), "D2H", CUDA_CHECK(cudaMemcpy(h_bfs_out, S.d_bumps + 6, sizeof(h_bfs_out), cudaMemcpyDeviceToHost)));
                        bfs_d2h_cnt++;
                        q_tail     = h_bfs_out[0];
                        if (q_tail > S.raw_total) q_tail = S.raw_total;
                        n_live_def = (S.h_n_def_pre > 0u) ? h_bfs_out[16] : 0u;
                        if (n_live_def > S.h_n_def_pre) n_live_def = S.h_n_def_pre;
                        bfs_iters += (int)h_bfs_out[20];
                        break;
                    }
                }
                arch_d::launch_reach_expand_block(
                    S.ts, S.pch_ts, S.d_flat_raw, S.d_envs, S.d_sym_map, S.max_syms_tu,
                    S.d_bfs_queue + q_head, front_cnt, d_job_alive, S.d_bfs_queue, S.d_bumps + 6,
                    d_def_claimed, d_live_def_idx, S.d_bumps + 22, S.h_n_def_pre);
                q_head = q_tail;
                GPUCC_TIMED_SYNC("bfs.iter_q_tail", 4, "D2H", CUDA_CHECK(cudaMemcpy(&q_tail, S.d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
                bfs_d2h_cnt++;
                bfs_iters++;
            }
            S.bfs_alive = q_tail;
            if (S.tr) CUDA_CHECK(cudaEventRecord(se_2));
            if (!bfs_used_coop && S.h_n_def_pre > 0u) {
                GPUCC_TIMED_SYNC("bfs.n_live_def", 4, "D2H", CUDA_CHECK(cudaMemcpy(&n_live_def, S.d_bumps + 22, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
                if (n_live_def > S.h_n_def_pre) n_live_def = S.h_n_def_pre;
            }
        } else {
            uint32_t q_head = 0u;
            uint32_t q_tail = 0u;
            GPUCC_TIMED_SYNC("bfs.seed_q_tail", 4, "D2H", CUDA_CHECK(cudaMemcpy(&q_tail, S.d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            bfs_d2h_cnt++;
            while (q_head < q_tail && bfs_iters < 32) {
                uint32_t front_cnt = q_tail - q_head;
                arch_d::launch_reach_expand_block(
                    S.ts, S.pch_ts, S.d_flat_raw, S.d_envs, S.d_sym_map, S.max_syms_tu,
                    S.d_bfs_queue + q_head, front_cnt, d_job_alive, S.d_bfs_queue, S.d_bumps + 6,
                    d_def_claimed, d_live_def_idx, S.d_bumps + 22, S.h_n_def_pre);
                q_head = q_tail;
                GPUCC_TIMED_SYNC("bfs.iter_q_tail", 4, "D2H", CUDA_CHECK(cudaMemcpy(&q_tail, S.d_bumps + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
                bfs_d2h_cnt++;
                bfs_iters++;
            }
            S.bfs_alive = q_tail;
            if (S.tr) CUDA_CHECK(cudaEventRecord(se_2));

            if (S.h_n_def_pre > 0u) {
                CUDA_CHECK(cudaMemcpy(&n_live_def, S.d_bumps + 22, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (n_live_def > S.h_n_def_pre) n_live_def = S.h_n_def_pre;
            }
        }

        if (n_live_def > 0u) {
            uint32_t n_chunks = (n_live_def + 31u) >> 5;
            uint32_t fg = (n_chunks < S.sm_cnt * 16u) ? n_chunks : (S.sm_cnt * 16u);
            arch_d::launch_decl_deferred_funcs_lazy(
                fg, S.ts, S.d_deferred, d_live_def_idx, n_live_def, S.h_n_def_pre,
                S.d_envs, S.d_flat_raw, S.d_foff);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_2f));

        PchClsMemo* d_pch_memo = S.pch_ts.d_src ? S.P.pch_memo.ensure<PchClsMemo>(PCH_CLS_MEMO_CAP) : nullptr;
        if (d_pch_memo) CUDA_CHECK(cudaMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
        if (S.tr) CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 11, 0, sizeof(uint32_t) * 4));
        if (S.bfs_alive > 0u) {
            uint32_t* d_cand_slots    = S.d_keys_in;
            uint32_t* d_pch_dups      = S.d_keys_out;
            uint32_t* d_pch_dup_slots = S.d_vals_in;

            arch_d::launch_classify_trivial(
                S.ts, S.pch_ts, S.d_flat_raw, S.d_bfs_queue, d_job_alive, S.bfs_alive, S.d_envs);
            arch_d::launch_classify_filter(
                S.ts, S.pch_ts, S.d_flat_raw, S.d_bfs_queue, d_job_alive, S.bfs_alive, S.d_envs,
                d_const_cands, d_cand_slots, S.d_bumps + 7,
                d_pch_memo, d_pch_dups, d_pch_dup_slots, S.d_bumps + 10, 0u);
            uint32_t h_cd[4] = {};
            CUDA_CHECK(cudaMemcpy(h_cd, S.d_bumps + 7, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
            n_const_cands    = h_cd[0];
            uint32_t n_dups0 = h_cd[3];
            if (S.tr) CUDA_CHECK(cudaEventRecord(se_c1));

            if (n_const_cands > 0u) {
                arch_d::launch_match_cand_parens(S.ts, S.pch_ts, S.d_flat_raw, d_const_cands, n_const_cands);
                uint32_t cw = (n_const_cands < S.sm_cnt * 8u) ? n_const_cands : (S.sm_cnt * 8u);
                arch_d::launch_classify_const_eval(
                    cw, S.ts, S.pch_ts, S.d_flat_raw, d_const_cands, d_cand_slots, n_const_cands,
                    S.d_bumps + 9, S.d_envs, d_pch_memo, S.d_bumps + 8, S.tr ? (S.d_bumps + 11) : nullptr);
                CUDA_CHECK(cudaMemcpy(&n_const_found, S.d_bumps + 8, sizeof(uint32_t), cudaMemcpyDeviceToHost));
                if (n_const_found > 0u) {
                    if (n_dups0 > 0u && d_pch_memo) {
                        arch_d::launch_classify_scatter_pch(
                            S.d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups0, d_pch_memo, S.d_envs);
                    }
                    CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 7, 0, sizeof(uint32_t) * 4));
                    if (d_pch_memo) CUDA_CHECK(cudaMemsetAsync(d_pch_memo, 0, sizeof(PchClsMemo) * PCH_CLS_MEMO_CAP));
                    arch_d::launch_classify_filter(
                        S.ts, S.pch_ts, S.d_flat_raw, S.d_bfs_queue, d_job_alive, S.bfs_alive, S.d_envs,
                        d_const_cands, d_cand_slots, S.d_bumps + 7,
                        d_pch_memo, d_pch_dups, d_pch_dup_slots, S.d_bumps + 10, 1u);
                    uint32_t h_cd1[4] = {};
                    CUDA_CHECK(cudaMemcpy(h_cd1, S.d_bumps + 7, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
                    uint32_t n_cands_p1 = h_cd1[0];
                    uint32_t n_dups1    = h_cd1[3];
                    if (n_cands_p1 > 0u) {
                        arch_d::launch_match_cand_parens(S.ts, S.pch_ts, S.d_flat_raw, d_const_cands, n_cands_p1);
                        uint32_t cw1 = (n_cands_p1 < S.sm_cnt * 8u) ? n_cands_p1 : (S.sm_cnt * 8u);
                        arch_d::launch_classify_const_eval(
                            cw1, S.ts, S.pch_ts, S.d_flat_raw, d_const_cands, d_cand_slots, n_cands_p1,
                            S.d_bumps + 9, S.d_envs, d_pch_memo, S.d_bumps + 8, S.tr ? (S.d_bumps + 11) : nullptr);
                        if (n_dups1 > 0u && d_pch_memo) {
                            arch_d::launch_classify_scatter_pch(
                                S.d_flat_raw, d_pch_dups, d_pch_dup_slots, n_dups1, d_pch_memo, S.d_envs);
                        }
                    }
                }
            }
            if (S.tr) CUDA_CHECK(cudaEventRecord(se_c2));
            if (S.compile_flags & CF_KERNEL_MODEL) {
                arch_d::launch_classify_inline4(
                    S.ts, S.pch_ts, S.d_flat_raw, S.d_bfs_queue, d_job_alive, S.bfs_alive, S.d_envs);
            }
        } else if (S.tr) {
            CUDA_CHECK(cudaEventRecord(se_c1));
            CUDA_CHECK(cudaEventRecord(se_c2));
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_3));

        arch_d::launch_reach_prune_and_count(
            S.d_flat_raw, S.d_foff, S.d_fcnt, S.num_tus, S.d_envs, d_job_alive, d_live_cnt);
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_4p));
        gpu_prim::exclusive_sum(S.P.cub_tmp, d_live_cnt, d_live_off, S.num_tus + 1);
        CUDA_CHECK(cudaMemcpy(&S.total_funcs, d_live_off + S.num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_4));

        uint32_t live_alloc = S.total_funcs ? S.total_funcs : 1;
        S.d_jobs = S.P.jobs.ensure<FuncJob>(live_alloc);
        arch_d::launch_reach_compact_live(
            S.d_flat_raw, S.d_foff, S.d_fcnt, d_live_off, d_live_cnt, S.num_tus,
            d_job_alive, S.d_tus, S.d_jobs, S.d_keys_in, S.d_vals_in);
        if (S.tr) CUDA_CHECK(cudaEventRecord(se_5));
    } else if (S.tr) {
        CUDA_CHECK(cudaEventRecord(se_1)); CUDA_CHECK(cudaEventRecord(se_2)); CUDA_CHECK(cudaEventRecord(se_2f));
        CUDA_CHECK(cudaEventRecord(se_c1)); CUDA_CHECK(cudaEventRecord(se_c2));
        CUDA_CHECK(cudaEventRecord(se_3)); CUDA_CHECK(cudaEventRecord(se_4p)); CUDA_CHECK(cudaEventRecord(se_4));
        CUDA_CHECK(cudaEventRecord(se_5));
    }
    if (S.h_n_def_pre > 0u && S.diag.d_recs != nullptr) {
        uint32_t n_chunks = (S.h_n_def_pre + 31u) >> 5;
        uint32_t fg = (n_chunks < S.sm_cnt * 16u) ? n_chunks : (S.sm_cnt * 16u);
        if (exp.decl) {
            arch_d::launch_check_func_redecls_fast(fg, S.ts, S.d_deferred, S.h_n_def_pre, S.d_envs);
        } else {
            arch_d::launch_check_func_redecls(fg, S.ts, S.d_deferred, S.h_n_def_pre, S.d_envs);
        }
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(se_5r));
    prof.total_funcs = S.total_funcs;

    if (S.total_funcs > 1) {
        gpu_prim::sort_pairs_desc(S.P.cub_tmp, S.d_keys_in, S.d_keys_out, S.d_vals_in, S.d_vals_out, S.total_funcs);
    } else if (S.total_funcs == 1) {
        CUDA_CHECK(cudaMemcpy(S.d_vals_out, S.d_vals_in, sizeof(uint32_t), cudaMemcpyDeviceToDevice));
    }
    if (S.tr) CUDA_CHECK(cudaEventRecord(se_6));
    CUDA_CHECK(cudaEventRecord(S.P.ev1));
    CUDA_CHECK(cudaEventSynchronize(S.P.ev1));
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
    prof.gpu_func_sort_ms = fms;

    if (S.tr) {
        float m1=0, m2=0, m2f=0, m3=0, m4p=0, m4s=0, m5=0, m5r=0, m6=0, mc1=0, mc2=0, mc3=0;
        cudaEventElapsedTime(&m1,  se_0,  se_1);  cudaEventElapsedTime(&m2,  se_1,  se_2);
        cudaEventElapsedTime(&m2f, se_2,  se_2f); cudaEventElapsedTime(&m3,  se_2f, se_3);
        cudaEventElapsedTime(&m4p, se_3,  se_4p); cudaEventElapsedTime(&m4s, se_4p, se_4);
        cudaEventElapsedTime(&m5,  se_4,  se_5);  cudaEventElapsedTime(&m5r, se_5,  se_5r);
        cudaEventElapsedTime(&m6,  se_5r, se_6);  cudaEventElapsedTime(&mc1, se_2f, se_c1);
        cudaEventElapsedTime(&mc2, se_c1, se_c2); cudaEventElapsedTime(&mc3, se_c2, se_3);
        uint32_t st[4] = {};
        CUDA_CHECK(cudaMemcpy(st, S.d_bumps + 11, sizeof(uint32_t) * 4, cudaMemcpyDeviceToHost));
        char sfn[96] = "-";
        if (st[0] > 0) read_sym_name_for_trace(S, st[1], st[2], sfn, sizeof(sfn));
        fprintf(stderr, "[TRACE] Sort done (%.2fms [comp+seed=%.2f bfs=%.2f(mode=%s,it=%d,d2h=%d,vis=%u) lazy3Bf=%.2f(n=%u/%u) cls=%.2f(f=%.2f ev=%.2f i4=%.2f c0=%u fnd=%u slow=%uKclk@tu=%u:%s(t=%u)) prune=%.2f+scan=%.2f compLive=%.2f redecl=%.2f rsort=%.2f] raw=%u live=%u)\n",
                fms, m1, m2, bfs_used_coop ? "coop" : "host", bfs_iters, bfs_d2h_cnt, S.bfs_alive,
                m2f, n_live_def, S.h_n_def_pre, m3, mc1, mc2, mc3,
                n_const_cands, n_const_found, st[0], st[1], sfn, st[3], m4p, m4s, m5, m5r, m6, S.raw_total, S.total_funcs);
        fflush(stderr);
        cudaEventDestroy(se_0); cudaEventDestroy(se_1); cudaEventDestroy(se_2); cudaEventDestroy(se_2f);
        cudaEventDestroy(se_3); cudaEventDestroy(se_4p); cudaEventDestroy(se_4); cudaEventDestroy(se_5);
        cudaEventDestroy(se_5r); cudaEventDestroy(se_6); cudaEventDestroy(se_c1); cudaEventDestroy(se_c2);
    }

    arch_d::launch_clear_sym_hash_ro(S.d_envs, S.num_tus);
}

static void run_d1_parse_to_ir(ArchDWaveState& S, CompileProfile& prof) {
    uint32_t job_alloc = S.total_funcs ? S.total_funcs : 1;
    uint64_t exact_ir_need = 0;
    uint64_t exact_rel_need = 0;
    if (S.total_funcs > 0) {
        uint32_t* d_sum_toks = S.d_bumps + 10;
        gpu_prim::reduce_sum(S.P.cub_tmp, S.d_keys_in, d_sum_toks, S.total_funcs);
        uint32_t sum_toks = 0;
        GPUCC_TIMED_SYNC("parse.sum_toks", 4, "D2H", CUDA_CHECK(cudaMemcpy(&sum_toks, d_sum_toks, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
        exact_ir_need  = (uint64_t)sum_toks * 6ULL + (uint64_t)S.total_funcs * 680ULL + 12ULL * 1024 * 1024;
        if (cf_opt_level(S.compile_flags) >= 2u) {
            exact_ir_need += (uint64_t)sum_toks * 4ULL + (uint64_t)S.total_funcs * 1024ULL;
        }
        exact_rel_need = (uint64_t)sum_toks / 2ULL + (uint64_t)S.total_funcs * 64ULL  + 4096ULL;
    }
    uint64_t max_ir_cap = (gpu_dev_info().vram_bytes >= (20ULL << 30)) ? (224ULL * 1024 * 1024) : (144ULL * 1024 * 1024);
    if (exact_ir_need > 32ULL * 1024 * 1024 && S.P.ir_arena.cap < exact_ir_need * sizeof(IrOp)) {
        size_t mfree = 0, mtotal = 0;
        if (cudaMemGetInfo(&mfree, &mtotal) == cudaSuccess) {
            size_t pool_free = 0;
            cudaMemPool_t pool = nullptr;
            if (cudaDeviceGetDefaultMemPool(&pool, 0) == cudaSuccess && pool) {
                uint64_t res = 0, used = 0;
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &res);
                cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
                if (res > used) pool_free = (size_t)(res - used);
            }
            size_t avail = mfree + pool_free + S.P.ir_arena.cap;
            if (avail > (1024ULL << 20)) {
                uint64_t safe_ops = (avail - (1024ULL << 20)) / sizeof(IrOp);
                if (safe_ops < max_ir_cap && safe_ops >= (16ULL << 20)) max_ir_cap = safe_ops;
            }
        }
    }
    S.ir_arena_cap    = (exact_ir_need  < 4ULL * 1024 * 1024) ? (4u * 1024u * 1024u) :
                        ((exact_ir_need  > max_ir_cap) ? (uint32_t)max_ir_cap : (uint32_t)exact_ir_need);
    uint64_t est_code = (uint64_t)S.total_funcs * 4096ULL + 16ULL * 1024 * 1024;
    S.code_arena_cap  = (est_code < 64ULL * 1024 * 1024) ? (64u * 1024u * 1024u) :
                        ((est_code > 256ULL * 1024 * 1024) ? (256u * 1024u * 1024u) : (uint32_t)est_code);
    S.reloc_arena_cap = (exact_rel_need < 2ULL * 1024 * 1024) ? (2u * 1024u * 1024u) :
                        ((exact_rel_need > 16ULL * 1024 * 1024) ? (16u * 1024u * 1024u) : (uint32_t)exact_rel_need);

    S.d_ir_arena = ad_ensure_pooled<IrOp>(S.P.ir_arena, S.ir_arena_cap);
    S.d_meta     = S.P.meta.ensure<IrFuncMeta>(job_alloc);
    CUDA_CHECK(cudaMemsetAsync(S.d_meta, 0, sizeof(IrFuncMeta) * job_alloc));
    CUDA_CHECK(cudaMemsetAsync(S.d_bumps, 0, sizeof(uint32_t) * 6));
    CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 9, 0, sizeof(uint32_t)));

    if (cf_has_debug(S.compile_flags)) {
        S.d_ir_loc        = ad_ensure_pooled<uint32_t>(S.P.ir_loc, S.ir_arena_cap);
        S.d_dbg_func_meta = S.P.dbg_func_meta.ensure<DbgFuncMetaGPU>(job_alloc);
        CUDA_CHECK(cudaMemsetAsync(S.d_dbg_func_meta, 0, sizeof(DbgFuncMetaGPU) * job_alloc));
        CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 40, 0, sizeof(uint32_t) * 2u));
        if (cf_has_full_debug(S.compile_flags)) {
            uint64_t want_v = (uint64_t)S.total_funcs * 32ULL + 16384ULL;
            if (want_v > 16ULL * 1024ULL * 1024ULL) want_v = 16ULL * 1024ULL * 1024ULL;
            S.dbg_var_cap = (uint32_t)want_v;
            S.d_dbg_vars  = ad_ensure_pooled<DbgLocalVar>(S.P.dbg_vars, S.dbg_var_cap);
        }
    }

    auto t_carve0 = gpucc::strace::Clock::now();
    int parse_carveout = 50;
    if (const char* cv_env = getenv("GPUCC_PARSE_CARVEOUT")) {
        int v = atoi(cv_env);
        if (v >= 0 && v <= 100) parse_carveout = v;
    }
    ensure_parse_ir_carveout_configured(parse_carveout);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("parse_ir.configure_carveout",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t_carve0).count());
    }

    uint32_t parse_wps = 16u;
    if (const char* wps_env = getenv("GPUCC_PARSE_WPS")) {
        int v = atoi(wps_env);
        if (v >= 2 && v <= 24) parse_wps = (uint32_t)v;
    }
    uint32_t heavy_wps = 0u;
    if (const char* hw_env = getenv("GPUCC_HEAVY_WPS")) {
        int v = atoi(hw_env);
        if (v >= 0 && v <= 20) heavy_wps = (uint32_t)v;
    }
    uint32_t bulk_batch = 1u;
    if (const char* bb_env = getenv("GPUCC_BULK_BATCH")) {
        int v = atoi(bb_env);
        if (v >= 1 && v <= 32) bulk_batch = (uint32_t)v;
    }
    const uint32_t max_parse_w = S.sm_cnt * parse_wps;
    uint32_t num_workers = (S.total_funcs < max_parse_w) ? S.total_funcs : max_parse_w;
    if (num_workers < 1) num_workers = 1;
    uint32_t min_sc = (S.sm_cnt * heavy_wps > PAR_MAX_FUNCS) ? (S.sm_cnt * heavy_wps) : PAR_MAX_FUNCS;
    uint32_t scratch_cnt = (num_workers < min_sc) ? min_sc : num_workers;
    if (scratch_cnt & 1u) scratch_cnt++;
    FuncScratch* d_scratches = ad_ensure_pooled<FuncScratch>(S.P.scratches, scratch_cnt);
    uint32_t* d_sm_heavy = S.P.sm_heavy.ensure<uint32_t>(264);
    CUDA_CHECK(cudaMemsetAsync(d_sm_heavy, 0, sizeof(uint32_t) * 264));
    uint32_t* d_heavy_armed = d_sm_heavy + 128;

    const uint32_t max_warp_blocks = S.sm_cnt * 8u;
    S.warp_blocks = ((S.total_funcs + 3u) / 4u < max_warp_blocks) ? ((S.total_funcs + 3u) / 4u) : max_warp_blocks;
    if (S.warp_blocks < 1) S.warp_blocks = 1;

    uint32_t* d_par_ctrl = S.P.par_ctrl.ensure<uint32_t>(12);
    CUDA_CHECK(cudaMemsetAsync(d_par_ctrl, 0, sizeof(uint32_t) * 12));
    uint32_t* d_job_par_id = S.P.job_par_id.ensure<uint32_t>(job_alloc);
    CUDA_CHECK(cudaMemsetAsync(d_job_par_id, 0xFF, sizeof(uint32_t) * job_alloc));

    const uint32_t max_par_chunks = 8192u;
    ParFuncDesc*             d_par_funcs    = nullptr;
    ParChunkResult*          d_par_chunks   = nullptr;
    uint32_t*                d_par_fallback = nullptr;
    uint32_t*                d_solo_ids     = nullptr;
    uint32_t*                d_solo_toks    = nullptr;
    DeferredLocalStaticInit* d_def_static   = nullptr;
    const bool enable_par_split = (getenv("GPUCC_NO_PAR_SPLIT") == nullptr) && (S.total_funcs > 0);
    {
        uint32_t fb_words = (PAR_MAX_FUNCS + SOLO_MAX_ITEMS * 2u + 3u) & ~3u;
        uint32_t ds_words = (uint32_t)((sizeof(DeferredLocalStaticInit) * DEF_STATIC_CAP + 3u) / 4u);
        d_par_fallback = S.P.par_fallback.ensure<uint32_t>(fb_words + ds_words);
        d_def_static   = reinterpret_cast<DeferredLocalStaticInit*>(d_par_fallback + fb_words);
        if (enable_par_split) {
            d_par_funcs  = ad_ensure_pooled<ParFuncDesc>(S.P.par_funcs, PAR_MAX_FUNCS);
            d_par_chunks = ad_ensure_pooled<ParChunkResult>(S.P.par_chunks, max_par_chunks);
            d_solo_ids   = d_par_fallback + PAR_MAX_FUNCS;
            d_solo_toks  = d_par_fallback + PAR_MAX_FUNCS + SOLO_MAX_ITEMS;
        }
    }

    uint32_t* d_par_sched = S.P.par_sched.ensure<uint32_t>(PAR_SCHED_HDR + PAR_MAX_FUNCS * 2u);
    CUDA_CHECK(cudaMemsetAsync(d_par_sched, 0, sizeof(uint32_t) * (PAR_SCHED_HDR + PAR_MAX_FUNCS * 2u)));
    uint32_t* d_skel_order = d_par_sched + PAR_SCHED_HDR + PAR_MAX_FUNCS;

    S.enable_icf = !cf_has_debug(S.compile_flags) && (getenv("GPUCC_NO_ICF") == nullptr) && (S.num_tus > 1u) && (S.total_funcs > 0u);
    IcfHtEntry* d_icf_ht      = nullptr;
    uint64_t*   d_icf_keys    = nullptr;
    uint8_t*    d_icf_has_dup = nullptr;
    uint32_t*   d_icf_fb      = nullptr;
    uint32_t*   d_icf_stats   = nullptr;
    if (S.enable_icf) {
        d_icf_ht      = ad_ensure_pooled<IcfHtEntry>(S.P.icf_ht, ICF_HT_CAP);
        d_icf_keys    = S.P.icf_keys.ensure<uint64_t>(job_alloc * 2u);
        S.d_icf_canon = S.P.icf_canon.ensure<uint32_t>(job_alloc);
        d_icf_has_dup = S.P.icf_has_dup.ensure<uint8_t>(job_alloc);
        S.d_icf_ok    = S.P.icf_ok.ensure<uint8_t>(job_alloc);
        d_icf_fb      = S.P.icf_fb.ensure<uint32_t>(job_alloc);
        d_icf_stats   = S.P.icf_stats.ensure<uint32_t>(4u);
        CUDA_CHECK(cudaMemsetAsync(d_icf_ht,      0, sizeof(IcfHtEntry) * ICF_HT_CAP));
        CUDA_CHECK(cudaMemsetAsync(d_icf_has_dup, 0, sizeof(uint8_t) * job_alloc));
        CUDA_CHECK(cudaMemsetAsync(S.d_icf_ok,    0, sizeof(uint8_t) * job_alloc));
        CUDA_CHECK(cudaMemsetAsync(d_icf_stats,   0, sizeof(uint32_t) * 4u));
    }

    auto has_exp = [](const char* name) -> bool {
        const char* ev = getenv("GPUCC_EXPERIMENTS");
        if (!ev || !*ev) return false;
        size_t nlen = strlen(name);
        bool found = false;
        const char* p = ev;
        while (*p) {
            while (*p == ',' || *p == ' ' || *p == '\t') p++;
            const char* s = p;
            while (*p && *p != ',' && *p != ' ' && *p != '\t') p++;
            size_t len = (size_t)(p - s);
            if (len == 4u && memcmp(s, "none", 4u) == 0) return false;
            if (len == nlen && memcmp(s, name, nlen) == 0) found = true;
        }
        return found;
    };
    const bool exp_parse = has_exp("parse");
    const uint32_t lean_ext_flags = exp_parse ? 1u : 0u;

    // Empirically, at -O2/-O3/-Os, bulk parse_ir is straggler-bound on single large functions
    // (e.g., yyjson:read_number 26.6ms, sqlite3:sqlite3RegisterBuiltinFunctions 18.9ms,
    // Linux-683:mtrr_ioctl 74.2ms), so a serialized pre-pass parse_lean adds +lean_ms while
    // saving <lean_ms in bulk and increasing downstream OptRA IR volume (+1.5..8.6ms, +2.1% .text).
    // Keep parse_lean opt-in at -O2/-O3/-Os via GPUCC_ENABLE_LEAN=1 (now 100% semantically safe
    // and unlocked down to >=16 funcs with right-sized lean_lpw), while default -O0/-O1 uses >=256.
    const bool no_o3_fast = (getenv("GPUCC_NO_O3_FAST") != nullptr);
    const bool explicit_lean = (getenv("GPUCC_ENABLE_LEAN") != nullptr);
    const bool enable_dual_lean = (getenv("GPUCC_DUAL_LEAN") != nullptr) && (S.total_funcs >= 256u);
    const bool enable_lean = !enable_dual_lean && (getenv("GPUCC_NO_LEAN") == nullptr) &&
                             (explicit_lean
                                  ? (S.total_funcs >= (no_o3_fast ? 256u : 16u))
                                  : (S.total_funcs >= 256u && cf_opt_level(S.compile_flags) < 2u));
    uint32_t lean_lpw = enable_dual_lean ? 4u : 8u;
    if (const char* llpw = getenv("GPUCC_LEAN_LPW")) {
        int v = atoi(llpw);
        if (v >= 1 && v <= 32) lean_lpw = (uint32_t)v;
    } else if (!no_o3_fast && !enable_dual_lean) {
        // Right-size lanes-per-warp so ALL SMs are saturated with minimal SIMT divergence:
        // < 4 funcs/SM -> 1 lane/warp (32-lane cooperative pre-filter + coalesced IR copy, 0 divergence!)
        // < 16 funcs/SM -> 4 lanes/warp; >= 16 funcs/SM -> 8 lanes/warp (Linux kernel bulk throughput).
        if (S.total_funcs < S.sm_cnt * 4u)       lean_lpw = 1u;
        else if (S.total_funcs < S.sm_cnt * 16u) lean_lpw = 4u;
    }
    uint32_t dual_lean_max_toks = exp_parse ? 768u : 640u;
    if (const char* dmt = getenv("GPUCC_DUAL_LEAN_TOKS")) {
        int v = atoi(dmt);
        if (v >= 64 && v <= 4096) dual_lean_max_toks = (uint32_t)v;
    }
    void*     d_lean_bufs  = nullptr;
    uint32_t* d_lean_stats = nullptr;
    uint32_t* d_lean_bail  = nullptr;
    uint32_t  lean_blocks  = 0u;
    if (enable_lean || enable_dual_lean) {
        uint32_t lean_wps = 8u;
        if (const char* lw = getenv("GPUCC_LEAN_WPS")) {
            int v = atoi(lw);
            if (v >= 2 && v <= 32) lean_wps = (uint32_t)v;
        } else if (enable_dual_lean) {
            if (const char* dw = getenv("GPUCC_DUAL_LEAN_WPS")) {
                int v = atoi(dw);
                if (v >= 2 && v <= 32) lean_wps = (uint32_t)v;
            }
        }
        uint32_t max_lean_w = S.sm_cnt * lean_wps;
        uint32_t lean_w = (S.total_funcs < max_lean_w) ? S.total_funcs : max_lean_w;
        if (lean_w < 2u) lean_w = 2u;
        lean_blocks  = (lean_w + 1u) >> 1;
        d_lean_bufs  = S.P.lean_buf.ensure<uint8_t>((size_t)lean_blocks * 2u * lean_lpw * arch_d::lean_warp_buf_size());
        d_lean_stats = S.P.lean_stats.ensure<uint32_t>(20u + (enable_dual_lean ? job_alloc : 0u));
        CUDA_CHECK(cudaMemsetAsync(d_lean_stats, 0, sizeof(uint32_t) * 20u));
        if (enable_dual_lean) d_lean_bail = d_lean_stats + 20u;
    }

    ParseTraceRec* d_ptr = nullptr;
    uint8_t*       d_lean_rej = nullptr;
    if (S.tr) {
        size_t tr_bytes = ((sizeof(ParseTraceRec) + 63u) & ~size_t(63u)) + (size_t)job_alloc;
        uint8_t* tr_raw = S.P.parse_trace.ensure<uint8_t>(tr_bytes);
        CUDA_CHECK(cudaMemsetAsync(tr_raw, 0, tr_bytes));
        d_ptr = reinterpret_cast<ParseTraceRec*>(tr_raw);
        d_lean_rej = tr_raw + ((sizeof(ParseTraceRec) + 63u) & ~size_t(63u));
        CUDA_CHECK(cudaMemcpyAsync(&d_ptr->d_lean_rej, &d_lean_rej, sizeof(uint8_t*), cudaMemcpyHostToDevice));
    }
    cudaEvent_t pe_icf = nullptr, pe_ord = nullptr, pe_lean = nullptr, pe_par = nullptr,
                pe_plan = nullptr, pe_heavy = nullptr, pe_bulk = nullptr, pe_stitch = nullptr,
                pe_parfb = nullptr, pe_icfver = nullptr, pe_icffb = nullptr, pe_defst = nullptr;
    if (S.tr) {
        CUDA_CHECK(cudaEventCreate(&pe_icf));    CUDA_CHECK(cudaEventCreate(&pe_ord));
        CUDA_CHECK(cudaEventCreate(&pe_lean));   CUDA_CHECK(cudaEventCreate(&pe_par));
        CUDA_CHECK(cudaEventCreate(&pe_plan));   CUDA_CHECK(cudaEventCreate(&pe_heavy));
        CUDA_CHECK(cudaEventCreate(&pe_bulk));   CUDA_CHECK(cudaEventCreate(&pe_stitch));
        CUDA_CHECK(cudaEventCreate(&pe_parfb));  CUDA_CHECK(cudaEventCreate(&pe_icfver));
        CUDA_CHECK(cudaEventCreate(&pe_icffb));  CUDA_CHECK(cudaEventCreate(&pe_defst));
    }
    uint32_t h_par_ctrl[10] = {};
    uint32_t h_icf_stats[4] = {};
    uint32_t h_lean_stats[20] = {};

    CUDA_CHECK(cudaEventRecord(S.P.ev0));
    if (S.total_funcs > 0) {
        auto t_stk0 = gpucc::strace::Clock::now();
        size_t cur_stk = 0;
        bool need_grow = (cudaDeviceGetLimit(&cur_stk, cudaLimitStackSize) != cudaSuccess || cur_stk < 57344u);
        size_t mf0 = 0, mf1 = 0, mt = 0;
        if (need_grow) cudaMemGetInfo(&mf0, &mt);
        ensure_cuda_stack_size(57344u);
        if (need_grow && cudaMemGetInfo(&mf1, &mt) == cudaSuccess && mf0 > mf1) {
            g_prepaid_stack_vram += (mf0 - mf1);
        }
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("parse_ir.ensure_stack_57k",
                std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - t_stk0).count());
        }
        const TuEnv* d_pch_envs_ptr = S.use_pch ? (const TuEnv*)S.pch->d_pch_envs : nullptr;

        if (S.enable_icf) {
            uint32_t num_pchs = (S.use_pch && S.pch) ? S.pch->num_pchs : 0u;
            uint32_t pch_type_stride = (num_pchs > 0u) ? 45056u : 0u;
            uint64_t* d_pch_type_hash = (num_pchs > 0u)
                ? S.P.cub_tmp.ensure<uint64_t>((size_t)num_pchs * pch_type_stride) : nullptr;
            arch_d::launch_icf_claim(
                S.ts, S.pch_ts, S.d_envs, d_pch_envs_ptr, S.d_tu_pch_id, S.d_jobs, S.total_funcs,
                d_icf_ht, d_icf_keys, d_pch_type_hash, num_pchs, pch_type_stride);
            arch_d::launch_icf_assign(
                S.d_jobs, S.d_tu_pch_id, S.total_funcs, d_icf_ht, d_icf_keys, d_job_par_id, S.d_icf_canon, d_icf_has_dup, d_icf_stats);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_icf));

        // Optional `(pch_id, tu_id)` TU-locality order (`GPUCC_TU_ORDER=1`); strict descending LPT `S.d_vals_out`
        // is default because it delivers better global tail balance AND skips the extra sort pass.
        const uint32_t* d_tu_order = S.d_vals_out;
        if (S.total_funcs >= 256u && getenv("GPUCC_TU_ORDER") != nullptr) {
            uint32_t* d_tu_buf = d_icf_fb ? d_icf_fb : S.P.icf_fb.ensure<uint32_t>(job_alloc);
            arch_d::launch_build_tu_order(S.d_jobs, S.d_tu_pch_id, d_job_par_id, S.total_funcs, S.d_keys_in, S.d_vals_in);
            gpu_prim::sort_pairs_desc(S.P.cub_tmp, S.d_keys_in, S.d_keys_out, S.d_vals_in, d_tu_buf, S.total_funcs);
            d_tu_order = d_tu_buf;
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_ord));

        if (enable_lean) {
            uint32_t lean_mode = (d_tu_order != S.d_vals_out) ? 2u : 0u;
            arch_d::launch_parse_lean(
                lean_blocks, 0,
                S.ts, S.pch_ts, S.d_envs, S.d_jobs, d_tu_order, S.total_funcs,
                d_lean_stats + 18u, d_job_par_id, d_lean_bufs,
                S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, lean_lpw, S.tr ? d_lean_stats : nullptr,
                dual_lean_max_toks, lean_mode, nullptr, nullptr, nullptr,
                S.d_ir_loc, S.d_dbg_func_meta, S.d_dbg_vars,
                S.d_dbg_vars ? (S.d_bumps + 40) : nullptr, S.dbg_var_cap,
                d_lean_rej, lean_ext_flags);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_lean));

        arch_d::launch_match_func_parens(
            S.warp_blocks, S.ts, S.pch_ts, S.d_envs, S.d_jobs, S.d_vals_out, d_job_par_id,
            S.total_funcs, S.d_bumps + 9, d_par_ctrl + 5);
        if (S.bfs_alive > 0u && S.d_bfs_queue) {
            arch_d::launch_match_inline_helper_parens(
                S.ts, S.pch_ts, S.d_flat_raw, S.d_bfs_queue, S.bfs_alive, d_par_ctrl + 5);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_par));

        uint32_t par_cand_cap = exp_parse ? 384u : 256u;
        if (const char* pcc = getenv("GPUCC_PAR_CAND")) {
            int v = atoi(pcc);
            if (v >= 32 && v <= (int)SOLO_MAX_ITEMS) par_cand_cap = (uint32_t)v;
        }
        uint32_t cand_n = (S.total_funcs < par_cand_cap) ? S.total_funcs : par_cand_cap;
        if (enable_par_split) {
            uint32_t par_min_toks   = (S.total_funcs > 4000u) ? (exp_parse ? 4050u : 4000u) : 1500u;
            uint32_t par_min_region = 600u;
            if (const char* pmt = getenv("GPUCC_PAR_MIN_TOKS")) {
                int v = atoi(pmt);
                if (v >= 500 && v <= 65536) par_min_toks = (uint32_t)v;
            }
            if (const char* pmr = getenv("GPUCC_PAR_MIN_REGION")) {
                int v = atoi(pmr);
                if (v >= 200 && v <= 8000) par_min_region = (uint32_t)v;
            }
            arch_d::launch_par_plan_splits(
                S.ts, S.pch_ts, S.d_jobs, S.d_vals_out, cand_n, par_min_toks, par_min_region,
                d_par_funcs, d_par_chunks, max_par_chunks, d_job_par_id, d_solo_ids, d_solo_toks,
                d_skel_order, d_par_ctrl);
            arch_d::launch_par_sort_sched(d_skel_order, d_solo_ids, d_solo_toks, d_par_ctrl);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_plan));
        GPUCC_TIMED_SYNC("parse.par_ctrl", 32, "D2H", CUDA_CHECK(cudaMemcpy(h_par_ctrl, d_par_ctrl, sizeof(uint32_t) * 8, cudaMemcpyDeviceToHost)));
        uint32_t raw_n_par_funcs = (h_par_ctrl[0] < PAR_MAX_FUNCS) ? h_par_ctrl[0] : PAR_MAX_FUNCS;
        uint32_t n_par_funcs     = raw_n_par_funcs;
        uint32_t n_par_chunks    = (h_par_ctrl[1] < max_par_chunks) ? h_par_ctrl[1] : max_par_chunks;
        uint32_t n_solo_total    = (h_par_ctrl[7] < SOLO_MAX_ITEMS) ? h_par_ctrl[7] : SOLO_MAX_ITEMS;
        bool use_kern_parse      = ((S.compile_flags & CF_KERNEL_MODEL) != 0) || (h_par_ctrl[5] != 0);

        uint32_t total_w = S.total_funcs + n_par_chunks;
        uint32_t main_workers = (total_w < max_parse_w) ? total_w : max_parse_w;
        if (main_workers < 2u) main_workers = 2u;
        uint32_t main_blocks = (main_workers + 1u) >> 1;
        uint32_t need_sc = main_blocks * 2u;
        if (need_sc > scratch_cnt) {
            d_scratches = ad_ensure_pooled<FuncScratch>(S.P.scratches, need_sc);
        }
        uint32_t max_solo_sms = exp_parse ? ((S.sm_cnt > 16u) ? 16u : (S.sm_cnt / 2u))
                                : ((S.total_funcs >= 80000u && S.sm_cnt >= 48u) ? 32u
                                   : ((S.total_funcs >= 40000u && S.sm_cnt >= 48u) ? 24u
                                      : ((S.sm_cnt > 16u) ? 16u : (S.sm_cnt / 2u))));
        if (const char* ss_env = getenv("GPUCC_SOLO_SMS")) {
            int v = atoi(ss_env);
            if (v >= 0 && v <= (int)S.sm_cnt) max_solo_sms = (uint32_t)v;
        }
        uint32_t solo_drain_cap = exp_parse ? 24u
                                  : ((S.total_funcs >= 80000u) ? 256u : ((S.total_funcs >= 40000u) ? 64u : 16u));
        if (const char* sd_env = getenv("GPUCC_SOLO_DRAIN")) {
            int v = atoi(sd_env);
            if (v >= 0 && v <= (int)SOLO_MAX_ITEMS) solo_drain_cap = (uint32_t)v;
        }
        uint32_t drain_lim = (n_solo_total < solo_drain_cap) ? n_solo_total : solo_drain_cap;
        uint32_t skel_need = (n_par_funcs > 0u) ? ((n_par_funcs < (max_solo_sms >> 2)) ? n_par_funcs : (max_solo_sms >> 2)) : 0u;
        if (skel_need == 0u && n_par_funcs > 0u) skel_need = 1u;
        uint32_t want_solo = (drain_lim > skel_need) ? drain_lim : skel_need;
        uint32_t n_solo_cap = (main_blocks >= S.sm_cnt * 2u && max_solo_sms > 0u)
                              ? ((want_solo < max_solo_sms) ? want_solo : max_solo_sms)
                              : 0u;
        if (n_solo_cap == 0u) drain_lim = 0u;

        auto launch_parse = [&](uint32_t grid_n, uint32_t bdim, uint32_t phase, const uint32_t* fb_ptr, uint32_t n_fb,
                                const uint32_t* job_order = nullptr, uint32_t phase_arg = 1u) {
            if (grid_n == 0) return;
            uint32_t cas_cl = (phase == 1u && enable_dual_lean) ? 1u : 0u;
            arch_d::launch_parse_to_ir(
                use_kern_parse, grid_n, bdim,
                S.ts, S.pch_ts, S.d_envs, S.d_jobs, job_order ? job_order : S.d_vals_out, S.total_funcs,
                S.d_bumps, d_scratches, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta,
                S.sm_cnt, d_sm_heavy, d_heavy_armed, phase,
                d_par_funcs, n_par_funcs, d_par_chunks, n_par_chunks,
                d_job_par_id, d_solo_ids, n_solo_total, n_solo_cap, drain_lim, fb_ptr, n_fb, d_par_sched,
                d_def_static, d_par_ctrl + 9, phase_arg, cas_cl, d_ptr,
                S.d_ir_loc, S.d_dbg_func_meta, S.d_dbg_vars,
                S.d_dbg_vars ? (S.d_bumps + 40) : nullptr, S.dbg_var_cap,
                exp_parse ? 1u : 0u);
        };

        static cudaStream_t s_lean_stream = nullptr;
        static cudaEvent_t  s_lean_done   = nullptr;
        if (enable_dual_lean) {
            if (!s_lean_stream) {
                CUDA_CHECK(cudaStreamCreateWithFlags(&s_lean_stream, cudaStreamNonBlocking));
                CUDA_CHECK(cudaEventCreateWithFlags(&s_lean_done, cudaEventDisableTiming));
            }
            arch_d::launch_parse_lean(
                lean_blocks, s_lean_stream,
                S.ts, S.pch_ts, S.d_envs, S.d_jobs, S.d_vals_out, S.total_funcs,
                d_lean_stats + 18u, d_job_par_id, d_lean_bufs,
                S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, lean_lpw, S.tr ? d_lean_stats : nullptr,
                dual_lean_max_toks, 1u, S.d_bumps, d_lean_bail, d_lean_stats + 19u,
                S.d_ir_loc, S.d_dbg_func_meta, S.d_dbg_vars,
                S.d_dbg_vars ? (S.d_bumps + 40) : nullptr, S.dbg_var_cap,
                d_lean_rej, lean_ext_flags);
            CUDA_CHECK(cudaEventRecord(s_lean_done, s_lean_stream));
        }
        bool use_two_stage = !enable_dual_lean && (heavy_wps > 0u) && (S.total_funcs >= 256u) &&
                             (n_par_funcs + n_par_chunks + n_solo_total > 0u);
        if (use_two_stage) {
            // Launch A (Low-WPS Heavy Tail): skeletons + parallel chunks + heavy unsplit solo funcs (`tok_len >= 1024`)
            // at 3 warps/SM -> fits inside GA102's 2 MB dTLB & 6 MB L2 with zero bulk-storm contention!
            uint32_t heavy_work = n_par_funcs + n_par_chunks + n_solo_total;
            uint32_t max_heavy_w = S.sm_cnt * heavy_wps;
            uint32_t heavy_w = (heavy_work < max_heavy_w) ? heavy_work : max_heavy_w;
            if (heavy_w < 2u) heavy_w = 2u;
            uint32_t heavy_blks = (heavy_w + 1u) >> 1;
            launch_parse(heavy_blks, 64u, 3u, d_par_fallback, 0u, S.d_vals_out, 1u);
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_heavy));
            // Launch B (Full-WPS Bulk): pass high bit on phase_arg iff d_tu_order has compacted ICF tail!
            uint32_t p4_arg = bulk_batch | ((d_tu_order != S.d_vals_out) ? 0x80000000u : 0u);
            launch_parse(main_blocks, 64u, 4u, d_par_fallback, 0u, d_tu_order, p4_arg);
        } else if (!enable_dual_lean && d_tu_order != S.d_vals_out && (n_par_funcs + n_par_chunks + n_solo_total == 0u)) {
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_heavy));
            launch_parse(main_blocks, 64u, 4u, d_par_fallback, 0u, d_tu_order, bulk_batch | 0x80000000u);
        } else {
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_heavy));
            bool use_tu = (!enable_dual_lean && d_tu_order != S.d_vals_out);
            launch_parse(main_blocks, 64u, 1u, d_par_fallback, 0u, use_tu ? d_tu_order : S.d_vals_out, use_tu ? bulk_batch : 1u);
        }
        if (enable_dual_lean) {
            CUDA_CHECK(cudaStreamWaitEvent(0, s_lean_done, 0));
            uint32_t h_lean_bails = 0u;
            CUDA_CHECK(cudaMemcpy(&h_lean_bails, d_lean_stats + 19u, sizeof(uint32_t), cudaMemcpyDeviceToHost));
            if (h_lean_bails > 0u) {
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + PAR_SCHED_FB_OFF, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((h_lean_bails + 1u) >> 1 < main_blocks) ? ((h_lean_bails + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, d_lean_bail, h_lean_bails);
            }
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_bulk));

        if (n_par_funcs > 0) {
            arch_d::launch_par_stitch(
                S.ts.d_src, S.d_envs, S.d_jobs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta,
                d_par_funcs, raw_n_par_funcs, d_par_chunks, d_par_fallback, d_par_ctrl + 6, S.d_ir_loc);
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_stitch));
            GPUCC_TIMED_SYNC("parse.par_stitch_fb", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_par_ctrl[6], d_par_ctrl + 6, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            uint32_t n_fb = (h_par_ctrl[6] < PAR_MAX_FUNCS) ? h_par_ctrl[6] : PAR_MAX_FUNCS;
            if (n_fb > 0) {
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + PAR_SCHED_FB_OFF, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_fb + 1u) >> 1 < main_blocks) ? ((n_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, d_par_fallback, n_fb);
            }
        } else {
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_stitch));
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_parfb));

        if (S.enable_icf) {
            arch_d::launch_icf_verify_canons(
                S.warp_blocks, S.d_envs, d_pch_envs_ptr, S.d_tu_pch_id, S.d_jobs,
                S.d_ir_arena, S.d_meta, d_icf_has_dup, S.d_icf_ok, S.total_funcs);
            arch_d::launch_icf_resolve_dups(
                S.ts.d_src, S.d_envs, d_pch_envs_ptr, S.d_tu_pch_id, S.d_jobs,
                S.d_ir_arena, S.d_meta, S.d_icf_canon, S.d_icf_ok, d_icf_fb, d_icf_stats + 2u, S.total_funcs,
                S.d_keys_in);
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_icfver));
            GPUCC_TIMED_SYNC("parse.icf_stats", 12, "D2H", CUDA_CHECK(cudaMemcpy(h_icf_stats, d_icf_stats, sizeof(uint32_t) * 3u, cudaMemcpyDeviceToHost)));
            uint32_t n_icf_fb = h_icf_stats[2];
            if (n_icf_fb > 0u) {
                const uint32_t* fb_ids = d_icf_fb;
                if (n_icf_fb > 1u) {
                    gpu_prim::sort_pairs_desc(S.P.cub_tmp, S.d_keys_in, S.d_keys_out, d_icf_fb, S.d_vals_in, n_icf_fb);
                    fb_ids = S.d_vals_in;
                }
                CUDA_CHECK(cudaMemsetAsync(d_par_sched + PAR_SCHED_FB_OFF, 0, sizeof(uint32_t)));
                uint32_t fb_blks = ((n_icf_fb + 1u) >> 1 < main_blocks) ? ((n_icf_fb + 1u) >> 1) : main_blocks;
                if (fb_blks < 1u) fb_blks = 1u;
                launch_parse(fb_blks, 64u, 2u, fb_ids, n_icf_fb);
            }
        } else {
            if (S.tr) CUDA_CHECK(cudaEventRecord(pe_icfver));
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_icffb));

        {
            uint32_t h_def_static = 0u;
            GPUCC_TIMED_SYNC("parse.def_static_cnt", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_def_static, d_par_ctrl + 9, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            uint32_t n_def_s = (h_def_static < DEF_STATIC_CAP) ? h_def_static : DEF_STATIC_CAP;
            if (n_def_s > 0u) {
                arch_d::launch_par_local_static_init(S.ts, S.pch_ts, S.d_envs, d_def_static, n_def_s);
            }
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(pe_defst));

        arch_d::launch_post_ir_seed(S.ts.d_src, S.d_tus, S.d_envs, S.d_jobs, S.num_tus);
        // Device-gated 4x ping-pong batched post-IR reachability (4 GPU steps per host sync -> eliminates ~75% of D2H stalls!)
        uint32_t* d_gate_a = d_par_ctrl + 8u;
        uint32_t* d_gate_b = d_par_ctrl + 10u;
        const uint32_t h_one = 1u;
        CUDA_CHECK(cudaMemcpyAsync(d_gate_a, &h_one, sizeof(uint32_t), cudaMemcpyHostToDevice));
        for (int round = 0; round < 16; round++) {
            for (int sub = 0; sub < 4; sub++) {
                uint32_t* in_g  = (sub & 1) ? d_gate_b : d_gate_a;
                uint32_t* out_g = (sub & 1) ? d_gate_a : d_gate_b;
                arch_d::launch_post_ir_scan(
                    S.warp_blocks, S.ts.d_src, S.d_envs, d_pch_envs_ptr, S.d_tu_pch_id, S.d_jobs,
                    S.d_ir_arena, S.d_meta, S.enable_icf ? S.d_icf_canon : nullptr,
                    S.enable_icf ? S.d_icf_ok : nullptr, S.total_funcs, in_g);
                CUDA_CHECK(cudaMemsetAsync(out_g, 0, sizeof(uint32_t)));
                arch_d::launch_post_ir_mark(S.d_envs, S.d_jobs, S.total_funcs, out_g, in_g);
            }
            uint32_t h_chg = 0;
            GPUCC_TIMED_SYNC("parse.post_ir_chg", 4, "D2H", CUDA_CHECK(cudaMemcpy(&h_chg, d_gate_a, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
            if (!h_chg) break;
        }
        if (S.enable_icf) {
            arch_d::launch_icf_mark_keep(S.d_jobs, S.d_icf_canon, S.total_funcs);
        }
        arch_d::launch_post_ir_finalize(S.d_tus, S.d_envs, S.d_jobs, S.d_meta, S.num_tus);
    }

    CUDA_CHECK(cudaEventRecord(S.P.ev1));
    CUDA_CHECK(cudaEventSynchronize(S.P.ev1));
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
    prof.gpu_func_parse_ir_ms = fms;

    if (S.tr) {
        float m_icf = 0, m_ord = 0, m_lean = 0, m_par = 0, m_plan = 0;
        float m_heavy = 0, m_bulk = 0, m_stitch = 0, m_parfb = 0, m_icfver = 0, m_icffb = 0, m_defst = 0, m_pr = 0;
        if (S.total_funcs > 0) {
            CUDA_CHECK(cudaEventElapsedTime(&m_icf,    S.P.ev0,   pe_icf));
            CUDA_CHECK(cudaEventElapsedTime(&m_ord,    pe_icf,    pe_ord));
            CUDA_CHECK(cudaEventElapsedTime(&m_lean,   pe_ord,    pe_lean));
            CUDA_CHECK(cudaEventElapsedTime(&m_par,    pe_lean,   pe_par));
            CUDA_CHECK(cudaEventElapsedTime(&m_plan,   pe_par,    pe_plan));
            CUDA_CHECK(cudaEventElapsedTime(&m_heavy,  pe_plan,   pe_heavy));
            CUDA_CHECK(cudaEventElapsedTime(&m_bulk,   pe_heavy,  pe_bulk));
            CUDA_CHECK(cudaEventElapsedTime(&m_stitch, pe_bulk,   pe_stitch));
            CUDA_CHECK(cudaEventElapsedTime(&m_parfb,  pe_stitch, pe_parfb));
            CUDA_CHECK(cudaEventElapsedTime(&m_icfver, pe_parfb,  pe_icfver));
            CUDA_CHECK(cudaEventElapsedTime(&m_icffb,  pe_icfver, pe_icffb));
            CUDA_CHECK(cudaEventElapsedTime(&m_defst,  pe_icffb,  pe_defst));
            CUDA_CHECK(cudaEventElapsedTime(&m_pr,     pe_defst,  S.P.ev1));
        }
        cudaEventDestroy(pe_icf);    cudaEventDestroy(pe_ord);
        cudaEventDestroy(pe_lean);   cudaEventDestroy(pe_par);
        cudaEventDestroy(pe_plan);   cudaEventDestroy(pe_heavy);
        cudaEventDestroy(pe_bulk);   cudaEventDestroy(pe_stitch);
        cudaEventDestroy(pe_parfb);  cudaEventDestroy(pe_icfver);
        cudaEventDestroy(pe_icffb);  cudaEventDestroy(pe_defst);
        ParseTraceRec pt{};
        CUDA_CHECK(cudaMemcpy(&pt, d_ptr, sizeof(ParseTraceRec), cudaMemcpyDeviceToHost));
        char fnm[96] = "?";
        read_sym_name_for_trace(S, pt.tu_id, pt.sym_id, fnm, sizeof(fnm));
        bool is_c99 = ((S.compile_flags & CF_KERNEL_MODEL) == 0 && h_par_ctrl[5] == 0);
        int occ_blks = arch_d::parse_ir_max_occ_blocks(!is_c99);
        fprintf(stderr, "[TRACE] ParseIR done (%.2fms [icf=%.2f ord=%.2f lean=%.2f parens=%.2f plan=%.2f heavy=%.2f bulk=%.2f stitch=%.2f parfb=%.2f icfver=%.2f icffb=%.2f defst=%.2f pr=%.2f] par=%u(sw=%u,if=%u,seq=%u) ch=%u solo=%u fb=%u c99=%u occ=%d slow_fn=%uKclk@tu=%u:%s(%u toks -> %u ir))\n",
                fms, m_icf, m_ord, m_lean, m_par, m_plan, m_heavy, m_bulk, m_stitch, m_parfb, m_icfver, m_icffb, m_defst, m_pr,
                h_par_ctrl[0], h_par_ctrl[2], h_par_ctrl[3], h_par_ctrl[4],
                h_par_ctrl[1], h_par_ctrl[7], h_par_ctrl[6], is_c99 ? 1u : 0u,
                occ_blks, pt.max_kclk, pt.tu_id, fnm, pt.tok_len, pt.ir_len);
        fprintf(stderr, "  [PROF-PARSE] const=%lluK(%u) inval=%lluK(%u,%utoks) inl=%lluK(i1=%u,i4=%u,%utoks) asm=%lluK(%u) rw=%lluK(%u) sym=%lluK(%u) typep=%lluK(%u) sassert=%lluK(%u) gen=%lluK(%u) typeof=%lluK(%u)\n",
                (unsigned long long)(pt.prof.clk_const >> 10), pt.prof.cnt_const,
                (unsigned long long)(pt.prof.clk_inval >> 10), pt.prof.cnt_inval, pt.prof.toks_inval,
                (unsigned long long)(pt.prof.clk_inline >> 10), pt.prof.cnt_inl1, pt.prof.cnt_inl4, pt.prof.toks_inl,
                (unsigned long long)(pt.prof.clk_asm >> 10), pt.prof.cnt_asm,
                (unsigned long long)(pt.prof.clk_assign_rw >> 10), pt.prof.cnt_assign_rw,
                (unsigned long long)(pt.prof.clk_sym >> 10), pt.prof.cnt_sym,
                (unsigned long long)(pt.prof.clk_type_probe >> 10), pt.prof.cnt_type_probe,
                (unsigned long long)(pt.prof.clk_sassert >> 10), pt.prof.cnt_sassert,
                (unsigned long long)(pt.prof.clk_generic >> 10), pt.prof.cnt_generic,
                (unsigned long long)(pt.prof.clk_typeof >> 10), pt.prof.cnt_typeof);
        fprintf(stderr, "  [PROF-PARSE-ALL] jobs=%u chunks=%u sum_kclk=%lluK (bulk=%lluK/%u skel=%lluK/%u ch=%lluK/%u fb=%lluK/%u heavy=%lluK/%u) | const=%lluK(%u) inval=%lluK(%u,%utoks) inl=%lluK(i1=%u,i4=%u,%utoks) asm=%lluK(%u) rw=%lluK(%u) sym=%lluK(%u) typep=%lluK(%u) sassert=%lluK(%u) gen=%lluK(%u) typeof=%lluK(%u)\n",
                pt.total_jobs_parsed, pt.total_chunks_parsed, (unsigned long long)pt.sum_kclk_all,
                (unsigned long long)pt.sum_kclk_phase[0], pt.cnt_phase[0],
                (unsigned long long)pt.sum_kclk_phase[1], pt.cnt_phase[1],
                (unsigned long long)pt.sum_kclk_phase[2], pt.cnt_phase[2],
                (unsigned long long)pt.sum_kclk_phase[3], pt.cnt_phase[3],
                (unsigned long long)pt.sum_kclk_phase[4], pt.cnt_phase[4],
                (unsigned long long)(pt.sum_prof.clk_const >> 10), pt.sum_prof.cnt_const,
                (unsigned long long)(pt.sum_prof.clk_inval >> 10), pt.sum_prof.cnt_inval, pt.sum_prof.toks_inval,
                (unsigned long long)(pt.sum_prof.clk_inline >> 10), pt.sum_prof.cnt_inl1, pt.sum_prof.cnt_inl4, pt.sum_prof.toks_inl,
                (unsigned long long)(pt.sum_prof.clk_asm >> 10), pt.sum_prof.cnt_asm,
                (unsigned long long)(pt.sum_prof.clk_assign_rw >> 10), pt.sum_prof.cnt_assign_rw,
                (unsigned long long)(pt.sum_prof.clk_sym >> 10), pt.sum_prof.cnt_sym,
                (unsigned long long)(pt.sum_prof.clk_type_probe >> 10), pt.sum_prof.cnt_type_probe,
                (unsigned long long)(pt.sum_prof.clk_sassert >> 10), pt.sum_prof.cnt_sassert,
                (unsigned long long)(pt.sum_prof.clk_generic >> 10), pt.sum_prof.cnt_generic,
                (unsigned long long)(pt.sum_prof.clk_typeof >> 10), pt.sum_prof.cnt_typeof);
        if (pt.sum_kclk_all > 0ULL) {
            static const char* SZ_NAMES[PARSE_SZ_BUCKETS] = {
                "<32", "32..127", "128..319", "320..639", "640..1023", "1024..2047", "2048..4095", "4096+"
            };
            fprintf(stderr, "  [PROF-SIZE]");
            for (uint32_t b = 0u; b < PARSE_SZ_BUCKETS; b++) {
                if (!pt.sz_cnt[b]) continue;
                fprintf(stderr, " %s:%u(%.1f%%,%lluK,max=%uK)", SZ_NAMES[b], pt.sz_cnt[b],
                        100.0 * (double)pt.sz_kclk[b] / (double)pt.sum_kclk_all,
                        (unsigned long long)pt.sz_kclk[b], pt.sz_max_kclk[b]);
            }
            fprintf(stderr, "\n");
            static const char* REJ_NAMES[PARSE_REJ_BUCKETS] = {
                "none/icffb", "tok>max", "tok<4", "sig", "pre:asm", "pre:typeof", "pre:static",
                "pre:builtin", "pre:fp_i128", "pre:other_kw", "pre:extra",
                "bail:sig_ty", "bail:decl", "bail:lval_ovf", "bail:stmt_expr", "bail:prim_oth",
                "bail:inl_hlp", "bail:sym_oth", "bail:call", "bail:post", "bail:cnst", "bail:other", "r22", "r23"
            };
            uint32_t rord[PARSE_REJ_BUCKETS];
            for (uint32_t r = 0u; r < PARSE_REJ_BUCKETS; r++) rord[r] = r;
            std::sort(rord, rord + PARSE_REJ_BUCKETS, [&](uint32_t a, uint32_t b) { return pt.rej_kclk[a] > pt.rej_kclk[b]; });
            fprintf(stderr, "  [PROF-LEAN-REJ]");
            for (uint32_t ri = 0u; ri < PARSE_REJ_BUCKETS; ri++) {
                uint32_t r = rord[ri];
                if (!pt.rej_cnt[r]) continue;
                fprintf(stderr, " %s=%u(%.1f%%,%lluK,%lluKt,max=%uK)", REJ_NAMES[r], pt.rej_cnt[r],
                        100.0 * (double)pt.rej_kclk[r] / (double)pt.sum_kclk_all,
                        (unsigned long long)pt.rej_kclk[r], (unsigned long long)(pt.rej_toks[r] >> 10),
                        pt.rej_max_kclk[r]);
            }
            fprintf(stderr, "\n");
            uint32_t nsl = (pt.slow_cnt < PARSE_SLOW_CAP) ? pt.slow_cnt : PARSE_SLOW_CAP;
            if (nsl > 0u) {
                std::sort(pt.slow_jobs, pt.slow_jobs + nsl, [](const ParseSlowJob& a, const ParseSlowJob& b) { return a.kclk > b.kclk; });
                uint32_t show = (nsl < 20u) ? nsl : 20u;
                static const char* PH_NAMES[6] = {"bulk", "skel", "chunk", "fb", "heavy", "oth"};
                fprintf(stderr, "  [PROF-TOP-SLOW] (total>=4Mclk: %u)\n", pt.slow_cnt);
                for (uint32_t si = 0u; si < show; si++) {
                    const ParseSlowJob& sj = pt.slow_jobs[si];
                    char sfnm[80] = "?";
                    read_sym_name_for_trace(S, sj.tu_id, sj.sym_id, sfnm, sizeof(sfnm));
                    fprintf(stderr, "    #%02u %7uKclk (~%5.1fms) ph=%-5s rej=%-14s tu=%-4u %s (%u toks -> %u ir)\n",
                            si + 1u, sj.kclk, (double)sj.kclk / 1750.0,
                            PH_NAMES[(sj.phase < 6u) ? sj.phase : 5u],
                            REJ_NAMES[(sj.rej_code < PARSE_REJ_BUCKETS) ? sj.rej_code : 0u],
                            sj.tu_id, sfnm, sj.tok_len, sj.ir_len);
                }
            }
            std::vector<ParseInlHot> hot;
            for (uint32_t hi = 0u; hi < PARSE_INL_HT_CAP; hi++) {
                if (pt.inl_ht[hi].calls > 0u) hot.push_back(pt.inl_ht[hi]);
            }
            if (!hot.empty()) {
                std::sort(hot.begin(), hot.end(), [](const ParseInlHot& a, const ParseInlHot& b) { return a.kclk > b.kclk; });
                uint32_t show = (hot.size() < 15u) ? (uint32_t)hot.size() : 15u;
                fprintf(stderr, "  [PROF-INLINE-HOT] (unique=%zu)\n", hot.size());
                for (uint32_t hi = 0u; hi < show; hi++) {
                    char hnm[80] = "?";
                    read_sym_name_for_trace(S, hot[hi].tu_id, hot[hi].sym_id, hnm, sizeof(hnm));
                    fprintf(stderr, "    #%02u %8lluKclk calls=%-6u toks=%-8u %s\n",
                            hi + 1u, (unsigned long long)hot[hi].kclk, hot[hi].calls, hot[hi].toks, hnm);
                }
            }
        }
        if (S.enable_icf && S.total_funcs > 0u) {
            uint32_t tot_dup = h_icf_stats[0] + h_icf_stats[1];
            uint32_t net_dup = (tot_dup > h_icf_stats[2]) ? (tot_dup - h_icf_stats[2]) : 0u;
            fprintf(stderr, "  [TRACE-ICF] pch_dup=%u nonpch_dup=%u fb=%u net_saved=%u/%u (%.1f%%)\n",
                    h_icf_stats[0], h_icf_stats[1], h_icf_stats[2], net_dup, S.total_funcs,
                    100.0 * (double)net_dup / (double)S.total_funcs);
        }
        if ((enable_lean || enable_dual_lean) && S.total_funcs > 0u) {
            CUDA_CHECK(cudaMemcpy(h_lean_stats, d_lean_stats, sizeof(uint32_t) * 20u, cudaMemcpyDeviceToHost));
            fprintf(stderr, "  [TRACE-LEAN%s] ok=%u/%u (%.1f%% of total, lean_ms=%.2f, dual_bails=%u) bails: sig=%u tok=%u ty=%u decl=%u lval=%u ovf=%u prim=%u sym=%u call=%u post=%u un=%u bin=%u cnst=%u\n",
                    enable_dual_lean ? "-DUAL" : "",
                    h_lean_stats[0], h_lean_stats[1], 100.0 * (double)h_lean_stats[0] / (double)S.total_funcs, m_lean, h_lean_stats[19],
                    h_lean_stats[3], h_lean_stats[4], h_lean_stats[5], h_lean_stats[8], h_lean_stats[9],
                    h_lean_stats[10], h_lean_stats[11], h_lean_stats[12], h_lean_stats[13], h_lean_stats[14],
                    h_lean_stats[15], h_lean_stats[16], h_lean_stats[17]);
        }
        fflush(stderr);
    }
}

static cudaEvent_t s_ev_opt0 = nullptr;
static cudaEvent_t s_ev_opt1 = nullptr;
static bool        s_ev_opt_pending = false;

static void run_d2_opt_regalloc(ArchDWaveState& S, CompileProfile& prof) {
    OptTraceRec* d_otr = S.tr ? S.P.opt_trace.ensure<OptTraceRec>(1) : nullptr;
    if (S.tr) CUDA_CHECK(cudaMemsetAsync(d_otr, 0, sizeof(OptTraceRec)));

    cudaEvent_t oe_sroa = nullptr, oe_ltco = nullptr, oe_unr = nullptr,
                oe_cfg = nullptr, oe_cmov = nullptr, oe_ra = nullptr, oe_post = nullptr;
    if (S.tr) {
        CUDA_CHECK(cudaEventCreate(&oe_sroa));
        CUDA_CHECK(cudaEventCreate(&oe_ltco));
        CUDA_CHECK(cudaEventCreate(&oe_unr));
        CUDA_CHECK(cudaEventCreate(&oe_cfg));
        CUDA_CHECK(cudaEventCreate(&oe_cmov));
        CUDA_CHECK(cudaEventCreate(&oe_ra));
        CUDA_CHECK(cudaEventCreate(&oe_post));
    } else if (!s_ev_opt0) {
        CUDA_CHECK(cudaEventCreate(&s_ev_opt0));
        CUDA_CHECK(cudaEventCreate(&s_ev_opt1));
    }

    CUDA_CHECK(cudaEventRecord(S.tr ? S.P.ev0 : s_ev_opt0));
    if (S.total_funcs > 0) {
        const uint32_t* icf_canon = S.enable_icf ? S.d_icf_canon : nullptr;
        if (cf_opt_level(S.compile_flags) >= 2u) {
            arch_d::launch_ir_opt_inline_sroa(
                S.warp_blocks, S.d_tus, S.num_tus, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, S.P.opt_scratch,
                S.compile_flags, icf_canon, S.d_ir_loc);
            if (S.tr) CUDA_CHECK(cudaEventRecord(oe_sroa));
            arch_d::launch_ir_opt_loop_tco(
                S.warp_blocks, S.ts, S.pch_ts, S.d_tus, S.num_tus, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, S.P.opt_scratch,
                S.compile_flags, S.d_ir_loc);
            if (S.tr) CUDA_CHECK(cudaEventRecord(oe_ltco));
            if (cf_opt_level(S.compile_flags) >= 3u &&
                !(S.compile_flags & CF_NO_UNROLL_LOOPS) &&
                !cf_is_opt_size(S.compile_flags)) {
                arch_d::launch_ir_opt_unroll(
                    S.warp_blocks, S.d_jobs, S.d_vals_out, S.d_envs,
                    S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, S.P.opt_scratch,
                    S.compile_flags, S.d_ir_loc);
            }
            if (S.tr) CUDA_CHECK(cudaEventRecord(oe_unr));
            arch_d::launch_ir_opt_cfg(
                S.warp_blocks, S.ts, S.pch_ts, S.d_tus, S.num_tus, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, S.P.opt_scratch,
                S.compile_flags, S.d_ir_loc);
            if (S.tr) CUDA_CHECK(cudaEventRecord(oe_cfg));
            arch_d::launch_ir_opt_cmov_select(
                S.warp_blocks, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta, S.P.opt_scratch,
                S.d_ir_loc);
            if (S.tr) CUDA_CHECK(cudaEventRecord(oe_cmov));
        } else if (S.tr) {
            CUDA_CHECK(cudaEventRecord(oe_sroa));
            CUDA_CHECK(cudaEventRecord(oe_ltco));
            CUDA_CHECK(cudaEventRecord(oe_unr));
            CUDA_CHECK(cudaEventRecord(oe_cfg));
            CUDA_CHECK(cudaEventRecord(oe_cmov));
        }
        arch_d::launch_opt_regalloc(
            S.warp_blocks, S.d_jobs, S.d_vals_out, S.d_envs, S.ts.d_src, S.total_funcs,
            S.d_bumps + 4, S.d_ir_arena, S.d_meta, d_otr, S.d_dbg_vars, S.d_dbg_func_meta);
        if (S.tr) CUDA_CHECK(cudaEventRecord(oe_ra));
        if (cf_opt_level(S.compile_flags) >= 2u) {
            arch_d::launch_ir_opt_post_ra_finish(
                S.warp_blocks, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_meta, icf_canon, S.d_ir_loc);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(oe_post));
        if (cf_opt_level(S.compile_flags) >= 2u &&
            !cf_is_opt_size(S.compile_flags)) {
            arch_d::launch_ir_opt_simd(
                S.warp_blocks, S.d_jobs, S.d_vals_out, S.d_envs,
                S.total_funcs, S.d_ir_arena, S.d_bumps + 1, S.ir_arena_cap, S.d_meta,
                S.P.opt_scratch, S.compile_flags, icf_canon, S.d_ir_loc);
        }
    } else if (S.tr) {
        CUDA_CHECK(cudaEventRecord(oe_sroa));
        CUDA_CHECK(cudaEventRecord(oe_ltco));
        CUDA_CHECK(cudaEventRecord(oe_unr));
        CUDA_CHECK(cudaEventRecord(oe_cfg));
        CUDA_CHECK(cudaEventRecord(oe_cmov));
        CUDA_CHECK(cudaEventRecord(oe_ra));
        CUDA_CHECK(cudaEventRecord(oe_post));
    }
    if (S.tr) {
        CUDA_CHECK(cudaEventRecord(S.P.ev1));
        CUDA_CHECK(cudaEventSynchronize(S.P.ev1));
        float fms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
        prof.gpu_ir_opt_regalloc_ms = fms;
        s_ev_opt_pending = false;
        float t_sroa = 0, t_ltco = 0, t_unr = 0, t_cfg = 0, t_cmov = 0, t_ra = 0, t_post = 0, t_simd = 0;
        CUDA_CHECK(cudaEventElapsedTime(&t_sroa, S.P.ev0, oe_sroa));
        CUDA_CHECK(cudaEventElapsedTime(&t_ltco, oe_sroa, oe_ltco));
        CUDA_CHECK(cudaEventElapsedTime(&t_unr,  oe_ltco, oe_unr));
        CUDA_CHECK(cudaEventElapsedTime(&t_cfg,  oe_unr,  oe_cfg));
        CUDA_CHECK(cudaEventElapsedTime(&t_cmov, oe_cfg,  oe_cmov));
        CUDA_CHECK(cudaEventElapsedTime(&t_ra,   oe_cmov, oe_ra));
        CUDA_CHECK(cudaEventElapsedTime(&t_post, oe_ra,   oe_post));
        CUDA_CHECK(cudaEventElapsedTime(&t_simd, oe_post, S.P.ev1));
        cudaEventDestroy(oe_sroa); cudaEventDestroy(oe_ltco); cudaEventDestroy(oe_unr);
        cudaEventDestroy(oe_cfg);  cudaEventDestroy(oe_cmov); cudaEventDestroy(oe_ra);
        cudaEventDestroy(oe_post);
        OptTraceRec ot{};
        CUDA_CHECK(cudaMemcpy(&ot, d_otr, sizeof(OptTraceRec), cudaMemcpyDeviceToHost));
        fprintf(stderr, "[TRACE] OptRA done (%.2fms [sroa=%.2f ltco=%.2f unr=%.2f cfg=%.2f cmov=%.2f ra=%.2f post=%.2f simd=%.2f] slow_opt=%uKclk@tu=%u(%u ir, nc=%u): s0=%uK s1=%uK sj=%uK cand=%uK lea=%uK rew=%uK s3=%uK)\n",
                fms, t_sroa, t_ltco, t_unr, t_cfg, t_cmov, t_ra, t_post, t_simd,
                ot.max_kclk, ot.tu_id, ot.ir_len, ot.nc,
                ot.s0_kclk, ot.s1_kclk, ot.s2_setjmp_kclk, ot.s2_cand_kclk, ot.s2_lea_kclk, ot.s2_rew_kclk, ot.s3_kclk);
        fflush(stderr);
    } else {
        CUDA_CHECK(cudaEventRecord(s_ev_opt1));
        s_ev_opt_pending = true;
    }
}

static void launch_d3_lower_x86_async(ArchDWaveState& S, cudaEvent_t ev0, cudaEvent_t ev1) {
    // Zero-sync dispatch: size d_ir_to_byte directly from S.ir_arena_cap so OptRA -> Lower
    // streams continuously without a mid-pipeline CPU sync, while async MiniPack runs concurrently!
    S.d_ir_to_byte  = ad_ensure_pooled<uint32_t>(S.P.ir_to_byte, S.ir_arena_cap + 16);
    S.d_code_arena  = ad_ensure_pooled<uint8_t>(S.P.code_arena, S.code_arena_cap);
    S.d_reloc_arena = ad_ensure_pooled<RelocRec>(S.P.reloc_arena, S.reloc_arena_cap);

    CUDA_CHECK(cudaEventRecord(ev0, 0));
    if (S.total_funcs > 0) {
        arch_d::launch_lower_x86(
            S.warp_blocks, S.d_jobs, S.d_vals_out, S.total_funcs, S.d_bumps + 5, S.d_ir_arena, S.d_meta,
            S.d_ir_to_byte, S.d_code_arena, S.d_bumps + 2, S.code_arena_cap,
            S.d_reloc_arena, S.d_bumps + 3, S.reloc_arena_cap,
            cf_has_debug(S.compile_flags));
        if (S.enable_icf) {
            const TuEnv* d_pch_envs_ptr = S.use_pch ? (const TuEnv*)S.pch->d_pch_envs : nullptr;
            arch_d::launch_icf_scatter_code(
                S.ts.d_src, S.d_envs, d_pch_envs_ptr, S.d_tu_pch_id, S.d_jobs, S.d_meta,
                S.d_icf_canon, S.d_icf_ok, S.d_reloc_arena, S.d_bumps + 3, S.reloc_arena_cap, S.total_funcs);
            arch_d::launch_icf_clear_dead_canons(S.d_jobs, S.d_meta, S.total_funcs);
        }
    }
    CUDA_CHECK(cudaEventRecord(ev1, 0));
}

static void finish_d3_lower_x86(ArchDWaveState& S, CompileProfile& prof, cudaEvent_t ev0, cudaEvent_t ev1, bool already_synced = false) {
    if (!already_synced) CUDA_CHECK(cudaEventSynchronize(ev1));
    if (s_ev_opt_pending) {
        float oms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&oms, s_ev_opt0, s_ev_opt1));
        prof.gpu_ir_opt_regalloc_ms = oms;
        s_ev_opt_pending = false;
    }
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, ev0, ev1));
    prof.gpu_x86_lower_ms = fms;
    {
        uint32_t h_bumps[3] = {0, 0, 0};
        CUDA_CHECK(cudaMemcpy(h_bumps, S.d_bumps + 1, sizeof(uint32_t) * 3, cudaMemcpyDeviceToHost));
        if (h_bumps[0] > S.ir_arena_cap)    fprintf(stderr, "gpucc WARNING: IR_ARENA_CAP overflow (%u > %u)!\n", h_bumps[0], S.ir_arena_cap);
        if (h_bumps[1] > S.code_arena_cap)  fprintf(stderr, "gpucc WARNING: CODE_ARENA_CAP overflow (%u > %u)!\n", h_bumps[1], S.code_arena_cap);
        if (h_bumps[2] > S.reloc_arena_cap) fprintf(stderr, "gpucc WARNING: RELOC_ARENA_CAP overflow (%u > %u)!\n", h_bumps[2], S.reloc_arena_cap);
    }
}

static void run_d3_lower_x86(ArchDWaveState& S, CompileProfile& prof) {
    launch_d3_lower_x86_async(S, S.P.ev0, S.P.ev1);
    finish_d3_lower_x86(S, prof, S.P.ev0, S.P.ev1, false);
}

// Persistent non-blocking CUDA stream & double-buffered zero-copy pinned pools for MiniPack overlap!
struct MiniPackAsyncState {
    cudaStream_t stream = nullptr;
    cudaEvent_t  ev_pack_done = nullptr;
    cudaEvent_t  ev_d2h_done = nullptr;
    cudaEvent_t  ev_low0 = nullptr;
    cudaEvent_t  ev_low1 = nullptr;

    uint8_t* pinned_buf[2] = {nullptr, nullptr};
    size_t   pinned_cap[2] = {0, 0};
    bool     pinned_thp[2] = {false, false};
    uint32_t slot = 0;

    arch_d::MiniTuCounts* h_mc_pin = nullptr;
    arch_d::MiniTuCounts* h_mo_pin = nullptr;
    size_t   h_mc_cap = 0;
    uint32_t* h_flags_pin = nullptr;

    void ensure_init(uint32_t num_tus) {
        if (!stream)       CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        if (!ev_pack_done) CUDA_CHECK(cudaEventCreateWithFlags(&ev_pack_done, cudaEventDisableTiming));
        if (!ev_d2h_done)  CUDA_CHECK(cudaEventCreateWithFlags(&ev_d2h_done, cudaEventDisableTiming));
        if (!ev_low0)      CUDA_CHECK(cudaEventCreate(&ev_low0));
        if (!ev_low1)      CUDA_CHECK(cudaEventCreate(&ev_low1));
        if (!h_flags_pin)  CUDA_CHECK(cudaHostAlloc(&h_flags_pin, 64, cudaHostAllocDefault));
        if (num_tus > h_mc_cap) {
            if (h_mc_pin) { cudaFreeHost(h_mc_pin); h_mc_pin = nullptr; }
            if (h_mo_pin) { cudaFreeHost(h_mo_pin); h_mo_pin = nullptr; }
            size_t want = ((size_t)num_tus + 255u) & ~size_t(255u);
            CUDA_CHECK(cudaHostAlloc(&h_mc_pin, want * sizeof(arch_d::MiniTuCounts), cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h_mo_pin, want * sizeof(arch_d::MiniTuCounts), cudaHostAllocWriteCombined));
            h_mc_cap = want;
        }
    }

    uint8_t* ensure_pinned_slot(uint32_t sl, size_t need) {
        if (need <= pinned_cap[sl] && pinned_buf[sl]) return pinned_buf[sl];
        if (pinned_buf[sl]) {
            if (pinned_thp[sl]) { cudaHostUnregister(pinned_buf[sl]); std::free(pinned_buf[sl]); }
            else { cudaFreeHost(pinned_buf[sl]); }
            pinned_buf[sl] = nullptr; pinned_cap[sl] = 0; pinned_thp[sl] = false;
        }
        size_t want = (need + (4ULL << 20)) & ~size_t(4095);
        if (want >= (2ULL << 20)) {
            size_t thp_sz = (want + (2ULL << 20) - 1) & ~((2ULL << 20) - 1);
            void* p = nullptr;
            if (::posix_memalign(&p, 2ULL << 20, thp_sz) == 0 && p) {
                arch_d::hint_transparent_hugepage(p, thp_sz);
                volatile char* vp = static_cast<volatile char*>(p);
                for (size_t off = 0; off < thp_sz; off += (2ULL << 20)) vp[off] = 0;
                if (cudaHostRegister(p, thp_sz, cudaHostRegisterDefault) == cudaSuccess) {
                    pinned_buf[sl] = static_cast<uint8_t*>(p);
                    pinned_cap[sl] = thp_sz;
                    pinned_thp[sl] = true;
                    return pinned_buf[sl];
                }
                std::free(p);
            }
        }
        if (cudaHostAlloc(&pinned_buf[sl], want, cudaHostAllocDefault) == cudaSuccess) {
            pinned_cap[sl] = want;
            pinned_thp[sl] = false;
            return pinned_buf[sl];
        }
        return nullptr;
    }

    ~MiniPackAsyncState() {
        for (int i = 0; i < 2; i++) {
            if (pinned_buf[i]) {
                if (pinned_thp[i]) { cudaHostUnregister(pinned_buf[i]); std::free(pinned_buf[i]); }
                else { cudaFreeHost(pinned_buf[i]); }
            }
        }
        if (h_mc_pin) cudaFreeHost(h_mc_pin);
        if (h_mo_pin) cudaFreeHost(h_mo_pin);
        if (h_flags_pin) cudaFreeHost(h_flags_pin);
        if (ev_pack_done) cudaEventDestroy(ev_pack_done);
        if (ev_d2h_done) cudaEventDestroy(ev_d2h_done);
        if (ev_low0) cudaEventDestroy(ev_low0);
        if (ev_low1) cudaEventDestroy(ev_low1);
        if (stream) cudaStreamDestroy(stream);
    }

    static MiniPackAsyncState& instance() {
        static MiniPackAsyncState st;
        return st;
    }
};

template <typename T>
static T* ad_ensure_pooled_on_stream(DevBuf& b, size_t count, cudaStream_t st) {
    ad_init_cuda_mempool();
    size_t bytes = count * sizeof(T);
    if (bytes == 0) bytes = 16;
    if (bytes > b.cap) {
        if (b.ptr) CUDA_CHECK(cudaFreeAsync(b.ptr, st));
        CUDA_CHECK(cudaMallocAsync(&b.ptr, bytes, st));
        b.cap = bytes;
    }
    return (T*)b.ptr;
}

static void collect_asm_fallback_packs(
    ArchDWaveState& S,
    host_asm::MiniGasWavePack& mini_pack,
    std::vector<host_asm::TuAsmInput>& full_asm_inputs,
    std::shared_ptr<std::vector<char>>& lazy_pch_src,
    bool async_nonblocking = false)
{
    auto tm_t0 = std::chrono::high_resolution_clock::now();
    auto& mp_st = MiniPackAsyncState::instance();
    mp_st.ensure_init(S.num_tus);
    cudaStream_t st = async_nonblocking ? mp_st.stream : (cudaStream_t)0;

    arch_d::MiniTuCounts* d_mc = ad_ensure_pooled_on_stream<arch_d::MiniTuCounts>(S.P.mini_cnts, S.num_tus, st);
    CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 20, 0, sizeof(uint32_t) * 2, st));
    arch_d::launch_mini_gas_count(
        S.ts.d_src, S.d_tus, S.d_envs, S.d_jobs, S.d_ir_arena, S.d_meta,
        S.num_tus, S.d_bumps + 20, d_mc, st);
    CUDA_CHECK(cudaMemcpyAsync(mp_st.h_flags_pin, S.d_bumps + 20, sizeof(uint32_t) * 2, cudaMemcpyDeviceToHost, st));
    CUDA_CHECK(cudaMemcpyAsync(mp_st.h_mc_pin, d_mc, sizeof(arch_d::MiniTuCounts) * S.num_tus, cudaMemcpyDeviceToHost, st));
    GPUCC_TIMED_SYNC("minipack.count_sync", sizeof(arch_d::MiniTuCounts) * S.num_tus + 8, "StSync", CUDA_CHECK(cudaStreamSynchronize(st)));

    uint32_t mini_cnt = mp_st.h_flags_pin[0];
    uint32_t full_cnt = mp_st.h_flags_pin[1];

    if (mini_cnt > 0u) {
        arch_d::MiniTuCounts tot{0, 0, 0, 0, 0, 0, 0, 0};
        mini_pack.tus.reserve(mini_cnt);
        for (uint32_t t = 0; t < S.num_tus; t++) {
            mp_st.h_mo_pin[t] = tot;
            const auto& mc = mp_st.h_mc_pin[t];
            if (mc.has_real_asm == 1u && (mc.n_funcs > 0 || mc.n_top_asm_bytes > 0)) {
                mini_pack.tus.push_back(host_asm::MiniTuSlice{
                    t, mc.compile_flags,
                    tot.n_funcs, mc.n_funcs,
                    tot.n_aliases, mc.n_aliases,
                    tot.n_asm_bytes, mc.n_top_asm_bytes
                });
            }
            tot.n_funcs         += mc.n_funcs;
            tot.n_aliases       += mc.n_aliases;
            tot.n_ops           += mc.n_ops;
            tot.n_str_bytes     += mc.n_str_bytes;
            tot.n_asm_bytes     += mc.n_asm_bytes;
            tot.n_top_asm_bytes += mc.n_top_asm_bytes;
        }
        if (tot.n_funcs > 0 || tot.n_top_asm_bytes > 0) {
            arch_d::MiniTuCounts* d_mo = ad_ensure_pooled_on_stream<arch_d::MiniTuCounts>(S.P.mini_offs, S.num_tus, st);
            CUDA_CHECK(cudaMemcpyAsync(d_mo, mp_st.h_mo_pin, sizeof(arch_d::MiniTuCounts) * S.num_tus, cudaMemcpyHostToDevice, st));
            auto* d_mf = ad_ensure_pooled_on_stream<host_asm::MiniFuncDesc>(S.P.mini_funcs, tot.n_funcs ? tot.n_funcs : 1u, st);
            auto* d_ma = ad_ensure_pooled_on_stream<host_asm::MiniAliasDesc>(S.P.mini_aliases, tot.n_aliases ? tot.n_aliases : 1u, st);
            auto* d_mp = ad_ensure_pooled_on_stream<IrOp>(S.P.mini_ops, tot.n_ops ? tot.n_ops : 1u, st);
            auto* d_ms = ad_ensure_pooled_on_stream<char>(S.P.mini_strs, tot.n_str_bytes ? tot.n_str_bytes : 1u, st);
            auto* d_mm = ad_ensure_pooled_on_stream<char>(S.P.mini_asms, tot.n_asm_bytes ? tot.n_asm_bytes : 1u, st);

            arch_d::launch_mini_gas_pack(
                S.ts.d_src, S.d_tus, S.d_envs, S.d_jobs, S.d_ir_arena, S.d_meta, S.num_tus,
                d_mc, d_mo, d_mf, d_ma, d_mp, d_ms, d_mm, st);
            if (async_nonblocking) CUDA_CHECK(cudaEventRecord(mp_st.ev_pack_done, st));

            auto a16 = [](size_t v) -> size_t { return (v + 15u) & ~size_t(15u); };
            size_t b_fn = sizeof(host_asm::MiniFuncDesc) * tot.n_funcs;
            size_t b_al = sizeof(host_asm::MiniAliasDesc) * tot.n_aliases;
            size_t b_op = sizeof(IrOp) * tot.n_ops;
            size_t b_st = tot.n_str_bytes;
            size_t b_as = tot.n_asm_bytes;
            size_t off_al = a16(b_fn);
            size_t off_op = off_al + a16(b_al);
            size_t off_st = off_op + a16(b_op);
            size_t off_as = off_st + a16(b_st);
            size_t b_tot  = off_as + a16(b_as);

            uint32_t sl = (mp_st.slot++) & 1u;
            uint8_t* pin_base = mp_st.ensure_pinned_slot(sl, b_tot ? b_tot : 64u);
            if (pin_base) {
                uint8_t* p_fn = pin_base;
                uint8_t* p_al = pin_base + off_al;
                uint8_t* p_op = pin_base + off_op;
                uint8_t* p_st = pin_base + off_st;
                uint8_t* p_as = pin_base + off_as;
                if (b_fn) CUDA_CHECK(cudaMemcpyAsync(p_fn, d_mf, b_fn, cudaMemcpyDeviceToHost, st));
                if (b_al) CUDA_CHECK(cudaMemcpyAsync(p_al, d_ma, b_al, cudaMemcpyDeviceToHost, st));
                if (b_op) CUDA_CHECK(cudaMemcpyAsync(p_op, d_mp, b_op, cudaMemcpyDeviceToHost, st));
                if (b_st) CUDA_CHECK(cudaMemcpyAsync(p_st, d_ms, b_st, cudaMemcpyDeviceToHost, st));
                if (b_as) CUDA_CHECK(cudaMemcpyAsync(p_as, d_mm, b_as, cudaMemcpyDeviceToHost, st));
                // Zero-copy view pointers into double-buffered pinned host memory!
                mini_pack.funcs_ptr   = reinterpret_cast<const host_asm::MiniFuncDesc*>(p_fn);
                mini_pack.funcs_cnt   = tot.n_funcs;
                mini_pack.aliases_ptr = reinterpret_cast<const host_asm::MiniAliasDesc*>(p_al);
                mini_pack.aliases_cnt = tot.n_aliases;
                mini_pack.ops_ptr     = reinterpret_cast<const IrOp*>(p_op);
                mini_pack.ops_cnt     = tot.n_ops;
                mini_pack.strs_ptr    = reinterpret_cast<const char*>(p_st);
                mini_pack.strs_cnt    = tot.n_str_bytes;
                mini_pack.asms_ptr    = reinterpret_cast<const char*>(p_as);
                mini_pack.asms_cnt    = tot.n_asm_bytes;
                if (async_nonblocking) {
                    CUDA_CHECK(cudaEventRecord(mp_st.ev_d2h_done, st));
                } else {
                    CUDA_CHECK(cudaStreamSynchronize(st));
                }
            } else {
                mini_pack.funcs.resize(tot.n_funcs);
                mini_pack.aliases.resize(tot.n_aliases);
                mini_pack.ops.resize(tot.n_ops);
                mini_pack.strs.resize(tot.n_str_bytes);
                mini_pack.asms.resize(tot.n_asm_bytes);
                if (b_fn) CUDA_CHECK(cudaMemcpyAsync(mini_pack.funcs.data(), d_mf, b_fn, cudaMemcpyDeviceToHost, st));
                if (b_al) CUDA_CHECK(cudaMemcpyAsync(mini_pack.aliases.data(), d_ma, b_al, cudaMemcpyDeviceToHost, st));
                if (b_op) CUDA_CHECK(cudaMemcpyAsync(mini_pack.ops.data(), d_mp, b_op, cudaMemcpyDeviceToHost, st));
                if (b_st) CUDA_CHECK(cudaMemcpyAsync(mini_pack.strs.data(), d_ms, b_st, cudaMemcpyDeviceToHost, st));
                if (b_as) CUDA_CHECK(cudaMemcpyAsync(mini_pack.asms.data(), d_mm, b_as, cudaMemcpyDeviceToHost, st));
                if (async_nonblocking) CUDA_CHECK(cudaEventRecord(mp_st.ev_d2h_done, st));
                else CUDA_CHECK(cudaStreamSynchronize(st));
            }
        } else if (async_nonblocking) {
            CUDA_CHECK(cudaEventRecord(mp_st.ev_pack_done, st));
            CUDA_CHECK(cudaEventRecord(mp_st.ev_d2h_done, st));
        }
    } else if (async_nonblocking) {
        CUDA_CHECK(cudaEventRecord(mp_st.ev_pack_done, st));
        CUDA_CHECK(cudaEventRecord(mp_st.ev_d2h_done, st));
    }

    if (S.tr && (mini_cnt > 0u || full_cnt > 0u)) {
        double mpack_ms = std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - tm_t0).count();
        fprintf(stderr, "[TRACE] MiniPack done (%.2fms mini=%u full=%u%s)\n",
                mpack_ms, mini_cnt, full_cnt, async_nonblocking ? " async" : "");
        fflush(stderr);
    }

    if (full_cnt > 0u) {
        std::vector<TuEnv> h_envs_post(S.num_tus);
        CUDA_CHECK(cudaMemcpy(h_envs_post.data(), S.d_envs, sizeof(TuEnv) * S.num_tus, cudaMemcpyDeviceToHost));
        std::vector<uint32_t> full_asm_tus;
        full_asm_tus.reserve(full_cnt);
        for (uint32_t t = 0; t < S.num_tus; t++) {
            if (h_envs_post[t].has_real_asm == 2u) full_asm_tus.push_back(t);
        }
        if (S.pch && S.pch->pch_ts.src_size > 0 && S.pch->pch_ts.d_src) {
            if (s_cached_pch_src && s_cached_pch_dptr == S.pch->pch_ts.d_src &&
                s_cached_pch_sz == S.pch->pch_ts.src_size) {
                lazy_pch_src = s_cached_pch_src;
            } else {
                lazy_pch_src = std::make_shared<std::vector<char>>(S.pch->pch_ts.src_size + 16);
                CUDA_CHECK(cudaMemcpy(lazy_pch_src->data(), S.pch->pch_ts.d_src, S.pch->pch_ts.src_size, cudaMemcpyDeviceToHost));
                s_cached_pch_src  = lazy_pch_src;
                s_cached_pch_dptr = S.pch->pch_ts.d_src;
                s_cached_pch_sz   = S.pch->pch_ts.src_size;
            }
        }
        std::vector<TuDesc> h_tus_post(S.num_tus);
        CUDA_CHECK(cudaMemcpy(h_tus_post.data(), S.d_tus, sizeof(TuDesc) * S.num_tus, cudaMemcpyDeviceToHost));
        full_asm_inputs.resize(full_asm_tus.size());
        for (size_t ai = 0; ai < full_asm_tus.size(); ai++) {
            uint32_t t = full_asm_tus[ai];
            const TuEnv& e = h_envs_post[t];
            const TuDesc& td = h_tus_post[t];
            host_asm::TuAsmInput& inp = full_asm_inputs[ai];
            inp.tu_id = t;
            inp.compile_flags = e.compile_flags;
            inp.pp_off = td.pp_off;
            inp.pch_src = lazy_pch_src ? lazy_pch_src.get() : nullptr;
            inp.src_slice.resize(td.pp_len + 16);
            if (td.pp_len > 0) CUDA_CHECK(cudaMemcpy(inp.src_slice.data(), S.ts.d_src + td.pp_off, td.pp_len, cudaMemcpyDeviceToHost));
            inp.bss_size = e.bss_size;

            uint32_t nsyms = (e.num_syms <= e.max_syms) ? e.num_syms : e.max_syms;
            inp.syms.resize(nsyms);
            if (nsyms > 0) CUDA_CHECK(cudaMemcpy(inp.syms.data(), e.syms, sizeof(SymRec) * nsyms, cudaMemcpyDeviceToHost));
            uint32_t rsz = (e.rodata_size <= e.rodata_cap) ? e.rodata_size : e.rodata_cap;
            inp.rodata.resize(rsz);
            if (rsz > 0) CUDA_CHECK(cudaMemcpy(inp.rodata.data(), e.rodata, rsz, cudaMemcpyDeviceToHost));
            uint32_t dsz = (e.data_size <= e.data_cap) ? e.data_size : e.data_cap;
            inp.data.resize(dsz);
            if (dsz > 0) CUDA_CHECK(cudaMemcpy(inp.data.data(), e.data, dsz, cudaMemcpyDeviceToHost));
            uint32_t ndr = (e.num_data_relocs <= e.max_data_relocs) ? e.num_data_relocs : e.max_data_relocs;
            inp.data_relocs.resize(ndr);
            if (ndr > 0) CUDA_CHECK(cudaMemcpy(inp.data_relocs.data(), e.data_relocs, sizeof(RelocRec) * ndr, cudaMemcpyDeviceToHost));
            uint32_t ssz = (e.synth_used <= e.synth_cap) ? e.synth_used : e.synth_cap;
            inp.synth_names.resize(ssz);
            if (ssz > 0) CUDA_CHECK(cudaMemcpy(inp.synth_names.data(), e.synth_names, ssz, cudaMemcpyDeviceToHost));
            uint32_t ncs = (e.num_custom_secs <= e.max_custom_secs) ? e.num_custom_secs : e.max_custom_secs;
            inp.custom_secs.resize(ncs);
            if (ncs > 0) CUDA_CHECK(cudaMemcpy(inp.custom_secs.data(), e.custom_secs, sizeof(CustomSecRec) * ncs, cudaMemcpyDeviceToHost));
            uint32_t ncd = (e.num_cdata_items <= e.max_cdata_items) ? e.num_cdata_items : e.max_cdata_items;
            inp.cdata_items.resize(ncd);
            if (ncd > 0) CUDA_CHECK(cudaMemcpy(inp.cdata_items.data(), e.cdata_items, sizeof(CustomDataItem) * ncd, cudaMemcpyDeviceToHost));
            uint32_t asz = (e.asm_text_used <= e.asm_text_cap) ? e.asm_text_used : e.asm_text_cap;
            inp.asm_text.resize(asz);
            if (asz > 0) CUDA_CHECK(cudaMemcpy(inp.asm_text.data(), e.asm_text, asz, cudaMemcpyDeviceToHost));
            for (uint32_t k = 0; k < e.num_top_asms && k < 64; k++) inp.top_asms.push_back({e.top_asm_offs[k], e.top_asm_lens[k]});

            inp.jobs.resize(td.func_count);
            inp.metas.resize(td.func_count);
            inp.func_op_offs.resize(td.func_count);
            if (td.func_count > 0) {
                CUDA_CHECK(cudaMemcpy(inp.jobs.data(), S.d_jobs + td.func_start, sizeof(FuncJob) * td.func_count, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(inp.metas.data(), S.d_meta + td.func_start, sizeof(IrFuncMeta) * td.func_count, cudaMemcpyDeviceToHost));
            }
            uint32_t total_fops = 0;
            for (uint32_t j = 0; j < td.func_count; j++) {
                inp.func_op_offs[j] = total_fops;
                total_fops += inp.metas[j].ir_len;
            }
            inp.all_ops.resize(total_fops);
            for (uint32_t j = 0; j < td.func_count; j++) {
                uint32_t ir_n = inp.metas[j].ir_len;
                if (ir_n > 0) {
                    CUDA_CHECK(cudaMemcpy(inp.all_ops.data() + inp.func_op_offs[j],
                                          S.d_ir_arena + inp.metas[j].ir_off,
                                          sizeof(IrOp) * ir_n, cudaMemcpyDeviceToHost));
                }
            }
        }
    }
}

static void run_d4_emit_elf_and_d2h(
    ArchDWaveState& S,
    CompileProfile& prof,
    CompiledObjResult& out,
    host_asm::MiniGasWavePack& mini_pack,
    std::vector<host_asm::TuAsmInput>& full_asm_inputs,
    std::shared_ptr<std::vector<char>>& lazy_pch_src,
    std::shared_ptr<arch_d::PreAssembledMiniWave> pre_asm,
    BackendOpts* bopt,
    cudaEvent_t ev_mini_d2h_pending = nullptr,
    bool* keep_elf_buf_in_vram = nullptr)
{
    const bool views_on     = gpucc_exp_views_enabled();
    const bool verify_views = gpucc_views_verify_enabled();
    const bool is_klink_vram = (bopt && bopt->vram_link_arena && bopt->vram_link_arena->skip_hybrid_h2d);
    const bool use_views_d4 = is_klink_vram && !cf_has_debug(S.compile_flags) && (views_on || verify_views);

    ElfOutputDesc* d_elf_out  = S.P.elf_out.ensure<ElfOutputDesc>(S.num_tus);
    uint32_t*      d_elf_szs  = S.P.elf_szs.ensure<uint32_t>(S.num_tus + 1);
    uint32_t*      d_elf_offs = S.P.elf_offs.ensure<uint32_t>(S.num_tus + 1);
    CUDA_CHECK(cudaMemsetAsync(d_elf_szs, 0, sizeof(uint32_t) * (S.num_tus + 1)));

    cudaEvent_t ee_0 = nullptr, ee_1 = nullptr, ee_2 = nullptr, ee_3 = nullptr, ee_4 = nullptr;
    if (S.tr) {
        cudaEventCreate(&ee_0); cudaEventCreate(&ee_1);
        cudaEventCreate(&ee_2); cudaEventCreate(&ee_3); cudaEventCreate(&ee_4);
    }
    CUDA_CHECK(cudaEventRecord(S.P.ev0));
    if (S.tr) CUDA_CHECK(cudaEventRecord(ee_0));
    arch_d::launch_elf_layout_tus(S.num_tus, S.d_tus, S.d_envs, S.d_jobs, S.total_funcs, S.d_reloc_arena, S.ts.d_src, d_elf_out, d_elf_szs, S.d_sym_map, S.max_syms_tu);
    arch_d::GpuViewTuLayout* d_vlayouts_pre = nullptr;
    if (use_views_d4) {
        // Compute view layouts for all TUs in ~0.015ms immediately after elf_layout_tus
        // (overlapped with ev_mini_d2h_pending; skips unused exclusive_sum & 2nd GPU sync!).
        d_vlayouts_pre = s_view_layouts_buf.ensure<arch_d::GpuViewTuLayout>(S.num_tus);
        arch_d::launch_view_layout_tus(S.num_tus, S.d_envs, d_elf_out, nullptr, d_vlayouts_pre);
    } else {
        if (S.tr) CUDA_CHECK(cudaEventRecord(ee_1));
        gpu_prim::exclusive_sum(S.P.cub_tmp, d_elf_szs, d_elf_offs, S.num_tus + 1);
    }
    if (use_views_d4 && S.tr) CUDA_CHECK(cudaEventRecord(ee_1));

    // While stream 0 executes elf_layout_tus + exclusive_sum/view_layout (~1-4 ms), finish async MiniPack D2H
    // and launch CPU Mini-GAS cache lookup / pre-assembly concurrently!
    if (ev_mini_d2h_pending) {
        CUDA_CHECK(cudaEventSynchronize(ev_mini_d2h_pending));
        if (!mini_pack.tus.empty()) {
            pre_asm = arch_d::start_preassemble_mini_pack(std::move(mini_pack));
        }
    }

    // -------------------------------------------------------------------------
    // Task G: Direct Compiler-to-Linker VramObjView Path (GPUCC_EXPERIMENTS=views
    // or GPUCC_VIEWS_VERIFY=1 on integrated --gpu-ld kernel links)
    // -------------------------------------------------------------------------
    const bool poison_views = gpucc_views_poison_scratch_enabled();
    const bool tr_g         = (getenv("GPUCC_TRACE_G") != nullptr);
    if (use_views_d4) {
        VramLinkArena* arena = bopt->vram_link_arena;
        const auto& mp_ref = pre_asm ? arch_d::get_preassembled_mini_pack(*pre_asm) : mini_pack;
        std::vector<uint8_t> tu_mode(S.num_tus, 0u);
        for (const auto& sl : mp_ref.tus) tu_mode[sl.tu_id] = 1u;
        for (const auto& fi : full_asm_inputs) tu_mode[fi.tu_id] = 2u;

        const bool tu_cache_active =
            gpucc::cache::is_cache_enabled() && !gpucc::cache::is_cold_cache() &&
            (getenv("GPUCC_NO_TU_CACHE") == nullptr);
        const bool elide_pure_elf = views_on && !verify_views && !bopt->verify_elf && !tu_cache_active;
        const bool emit_views_now = elide_pure_elf || verify_views;

        std::vector<ElfOutputDesc> h_elf_out(S.num_tus);
        std::vector<arch_d::GpuViewTuLayout> h_vlayouts;
        CUDA_CHECK(cudaMemcpyAsync(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * S.num_tus, cudaMemcpyDeviceToHost));
        if (emit_views_now) {
            h_vlayouts.resize(S.num_tus);
            CUDA_CHECK(cudaMemcpyAsync(h_vlayouts.data(), d_vlayouts_pre, sizeof(arch_d::GpuViewTuLayout) * S.num_tus, cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaStreamSynchronize(0));

        std::vector<uint8_t> h_is_pure(S.num_tus, 0u);
        uint32_t n_pure = 0u;
        uint64_t pure_elf_bytes = 0u;
        uint64_t mini_elf_bytes = 0u;
        uint64_t code_sum = 0u;
        for (uint32_t i = 0; i < S.num_tus; i++) {
            code_sum += h_elf_out[i].text_size;
            if (tu_mode[i] == 0u && h_elf_out[i].out_size > 0u) {
                h_is_pure[i] = 1u;
                n_pure++;
                pure_elf_bytes += h_elf_out[i].out_size;
            } else if (tu_mode[i] == 1u) {
                mini_elf_bytes += h_elf_out[i].out_size;
            }
        }
        prof.total_code_bytes = code_sum;

        // Pack offsets contiguously:
        // - elide_pure_elf: d_elf_buf holds ONLY Mini-GAS TUs contiguously [0 .. mini_elf_bytes)!
        // - dual mode: d_elf_buf holds pure-GPU TUs contiguously [0 .. pure_elf_bytes)
        //              followed by Mini-GAS TUs contiguously [pure_elf_bytes .. pure+mini)!
        std::vector<uint32_t> h_packed_offs(S.num_tus + 1, 0u);
        std::vector<uint32_t> h_mini_local_offs(S.num_tus, 0u);
        uint32_t cur_off = 0u;
        if (!elide_pure_elf) {
            for (uint32_t i = 0; i < S.num_tus; i++) {
                if (tu_mode[i] == 0u && h_elf_out[i].out_size > 0u) {
                    h_packed_offs[i] = cur_off;
                    cur_off += h_elf_out[i].out_size;
                }
            }
        }
        uint32_t mini_base_in_elf = cur_off;
        for (uint32_t i = 0; i < S.num_tus; i++) {
            if (tu_mode[i] == 1u && h_elf_out[i].out_size > 0u) {
                h_packed_offs[i] = cur_off;
                h_mini_local_offs[i] = cur_off - mini_base_in_elf;
                cur_off += h_elf_out[i].out_size;
            }
        }
        uint32_t total_elf_bytes = cur_off;
        h_packed_offs[S.num_tus] = total_elf_bytes;
        if (total_elf_bytes > 0u) {
            CUDA_CHECK(cudaMemcpyAsync(d_elf_offs, h_packed_offs.data(), sizeof(uint32_t) * (S.num_tus + 1), cudaMemcpyHostToDevice));
        }

        uint8_t* d_is_pure = nullptr;
        arch_d::GpuViewTuLayout* d_vlayouts = d_vlayouts_pre;
        uint32_t tot_secs = 0u, tot_syms = 0u, tot_relas = 0u, tot_shstr = 0u, tot_str = 0u, tot_payload = 0u;
        size_t off_secs = 0, off_syms = 0, off_relas = 0, off_shstr = 0, off_str = 0, tot_meta_bytes = 0;
        uint8_t* d_pure_payload = nullptr;
        uint8_t* d_view_meta = nullptr;

        if (emit_views_now && n_pure > 0u) {
            d_is_pure = s_view_is_pure_buf.ensure<uint8_t>(S.num_tus);
            CUDA_CHECK(cudaMemcpyAsync(d_is_pure, h_is_pure.data(), S.num_tus, cudaMemcpyHostToDevice));

            auto a16 = [](size_t v) -> size_t { return (v + 15ULL) & ~size_t(15ULL); };
            for (uint32_t i = 0; i < S.num_tus; i++) {
                auto& vl = h_vlayouts[i];
                if (!h_is_pure[i] || !vl.active) {
                    vl.active = 0u;
                    continue;
                }
                vl.sec_base     = tot_secs;    tot_secs    += vl.num_secs;
                vl.sym_base     = tot_syms;    tot_syms    += vl.num_syms;
                vl.rela_base    = tot_relas;   tot_relas   += vl.num_relas;
                vl.shstr_base   = tot_shstr;   tot_shstr   += vl.shstr_size;
                vl.str_base     = tot_str;     tot_str     += vl.strtab_size;
                vl.payload_base = tot_payload; tot_payload += vl.payload_size;
            }
            off_secs       = 0;
            off_syms       = a16(off_secs  + (size_t)tot_secs  * sizeof(VramViewSecDesc));
            off_relas      = a16(off_syms  + (size_t)tot_syms  * sizeof(VramViewSymDesc));
            off_shstr      = a16(off_relas + (size_t)tot_relas * sizeof(VramViewRelaDesc));
            off_str        = a16(off_shstr + (size_t)tot_shstr);
            tot_meta_bytes = a16(off_str   + (size_t)tot_str);

            CUDA_CHECK(cudaMemcpyAsync(d_vlayouts, h_vlayouts.data(), sizeof(arch_d::GpuViewTuLayout) * S.num_tus, cudaMemcpyHostToDevice));
            if (tot_payload > 0u) {
                d_pure_payload = arena->alloc_device(tot_payload, 16);
                CUDA_CHECK(cudaMemsetAsync(d_pure_payload, 0, tot_payload));
            }
            if (tot_meta_bytes > 0u) {
                d_view_meta = s_view_meta_buf.ensure<uint8_t>(tot_meta_bytes);
                CUDA_CHECK(cudaMemsetAsync(d_view_meta, 0, tot_meta_bytes));
            }
        }

        uint8_t* d_elf_buf = nullptr;
        if (total_elf_bytes > 0u) {
            d_elf_buf = ad_ensure_pooled<uint8_t>(S.P.elf_buf, total_elf_bytes + 64);
            CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0, total_elf_bytes));
        }

        if (S.tr) CUDA_CHECK(cudaEventRecord(ee_2));
        if (total_elf_bytes > 0u) {
            const uint8_t* skip_ptr = elide_pure_elf ? d_is_pure : nullptr;
            arch_d::launch_elf_emit_tus(S.num_tus, S.d_tus, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                                        S.ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, S.d_sym_map, S.max_syms_tu, 0u, skip_ptr);
        }
        if (emit_views_now && n_pure > 0u && d_view_meta) {
            arch_d::launch_view_emit_tus(
                S.num_tus, S.d_tus, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                S.ts.d_src, d_elf_out, d_vlayouts, d_pure_payload,
                reinterpret_cast<VramViewSecDesc*>(d_view_meta + off_secs),
                reinterpret_cast<VramViewSymDesc*>(d_view_meta + off_syms),
                reinterpret_cast<VramViewRelaDesc*>(d_view_meta + off_relas),
                reinterpret_cast<char*>(d_view_meta + off_shstr),
                reinterpret_cast<char*>(d_view_meta + off_str),
                S.d_sym_map, S.max_syms_tu,
                elide_pure_elf ? 1u : 0u);
        }
        if (S.tr) CUDA_CHECK(cudaEventRecord(ee_3));
        if (total_elf_bytes > 0u) {
            const uint8_t* skip_ptr = elide_pure_elf ? d_is_pure : nullptr;
            arch_d::launch_elf_emit_funcs(S.total_funcs, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                                          d_elf_out, d_elf_buf, S.d_sym_map, S.max_syms_tu, skip_ptr);
        }
        if (emit_views_now && n_pure > 0u && d_view_meta) {
            arch_d::launch_view_emit_funcs(
                S.total_funcs, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                d_vlayouts, d_pure_payload,
                reinterpret_cast<VramViewRelaDesc*>(d_view_meta + off_relas),
                S.d_sym_map, S.max_syms_tu);
        }
        void* ready_ev = (emit_views_now && n_pure > 0u) ? arena->record_view_ready_event() : nullptr;
        if (S.tr) CUDA_CHECK(cudaEventRecord(ee_4));
        CUDA_CHECK(cudaEventRecord(S.P.ev1));
        CUDA_CHECK(cudaEventSynchronize(S.P.ev1));
        float fms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
        prof.gpu_elf_build_ms = fms;
        if (s_ev_opt_pending) {
            float oms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&oms, s_ev_opt0, s_ev_opt1));
            prof.gpu_ir_opt_regalloc_ms = oms;
            s_ev_opt_pending = false;
        }
        if (S.tr) {
            float e1=0, e2=0, e3=0, e4=0;
            cudaEventElapsedTime(&e1, ee_0, ee_1);
            cudaEventElapsedTime(&e2, ee_1, ee_2);
            cudaEventElapsedTime(&e3, ee_2, ee_3);
            cudaEventElapsedTime(&e4, ee_3, ee_4);
            fprintf(stderr, "[TRACE] ELF/Views done (%.2fms [layout=%.2f scan+zero=%.2f emitMeta=%.2f emitFuncs=%.2f] elf_bytes=%.2fMB view_meta=%.2fMB view_pay=%.2fMB)\n",
                    fms, e1, e2, e3, e4, total_elf_bytes / (1024.0 * 1024.0),
                    tot_meta_bytes / (1024.0 * 1024.0), tot_payload / (1024.0 * 1024.0));
            fflush(stderr);
            cudaEventDestroy(ee_0); cudaEventDestroy(ee_1); cudaEventDestroy(ee_2);
            cudaEventDestroy(ee_3); cudaEventDestroy(ee_4);
        }

        auto td0 = std::chrono::high_resolution_clock::now();
        out.tu_off.resize(S.num_tus);
        out.tu_size.resize(S.num_tus);
        out.tu_text_size.resize(S.num_tus);
        out.total_bytes = total_elf_bytes;
        for (uint32_t i = 0; i < S.num_tus; i++) {
            out.tu_off[i]       = h_packed_offs[i];
            out.tu_size[i]      = h_elf_out[i].out_size;
            out.tu_text_size[i] = h_elf_out[i].text_size;
        }

        // 1) Pure-GPU TUs: compact single-DMA view metadata transfer (and D2D pure ELF only in dual mode!)
        double view_d2h_ms = 0.0;
        double pure_d2d_ms = 0.0;
        uint8_t* d_pure_elf_dst = nullptr;
        if (!elide_pure_elf && n_pure > 0u && pure_elf_bytes > 0u && d_elf_buf) {
            auto td2d0 = std::chrono::high_resolution_clock::now();
            d_pure_elf_dst = arena->append_d2d(d_elf_buf, (size_t)pure_elf_bytes, 16);
            auto td2d1 = std::chrono::high_resolution_clock::now();
            pure_d2d_ms = std::chrono::duration<double, std::milli>(td2d1 - td2d0).count();
            arena->vram_d2d_ms += pure_d2d_ms;
            arena->d2d_bytes += pure_elf_bytes;
        }

        VramViewWaveSlab* wslab_ptr = nullptr;
        if (emit_views_now && n_pure > 0u && tot_meta_bytes > 0u && d_view_meta) {
            auto tvd0 = std::chrono::high_resolution_clock::now();
            auto wslab = std::make_unique<VramViewWaveSlab>();
            uint8_t* h_meta = arena->alloc_view_pinned_host(tot_meta_bytes, 16);
            if (h_meta) {
                wslab->pinned_meta = h_meta;
                wslab->pinned_meta_sz = tot_meta_bytes;
            } else {
                wslab->meta_blob.resize(tot_meta_bytes);
                h_meta = wslab->meta_blob.data();
            }
            CUDA_CHECK(cudaMemcpy(h_meta, d_view_meta, tot_meta_bytes, cudaMemcpyDeviceToHost));
            auto tvd1 = std::chrono::high_resolution_clock::now();
            view_d2h_ms = std::chrono::duration<double, std::milli>(tvd1 - tvd0).count();

            wslab->d2h_meta_bytes     = tot_meta_bytes;
            wslab->vram_payload_bytes = tot_payload;
            wslab->elided_elf_bytes   = elide_pure_elf ? pure_elf_bytes : 0u;
            wslab->views.reserve(n_pure);

            const auto* base_secs  = reinterpret_cast<const VramViewSecDesc*>(h_meta + off_secs);
            const auto* base_syms  = reinterpret_cast<const VramViewSymDesc*>(h_meta + off_syms);
            const auto* base_relas = reinterpret_cast<const VramViewRelaDesc*>(h_meta + off_relas);
            const char* base_shstr = reinterpret_cast<const char*>(h_meta + off_shstr);
            const char* base_str   = reinterpret_cast<const char*>(h_meta + off_str);

            for (uint32_t i = 0; i < S.num_tus; i++) {
                if (!h_vlayouts[i].active) continue;
                const auto& vl = h_vlayouts[i];
                uint32_t orig_idx = bopt->wave_orig_indices ? bopt->wave_orig_indices[i] : i;
                VramObjView v{};
                v.version         = VRAM_OBJ_VIEW_VERSION;
                v.tu_index        = orig_idx;
                v.view_id         = s_next_vram_view_id.fetch_add(1u, std::memory_order_relaxed);
                v.slab_generation = arena->generation;
                v.num_secs        = vl.num_secs;
                v.num_syms        = vl.num_syms;
                v.sym_local_cnt   = vl.sym_local_cnt;
                v.num_relas       = vl.num_relas;
                v.shstrtab_sz     = vl.shstr_size;
                v.strtab_sz       = vl.strtab_size;
                v.elf_size        = h_elf_out[i].out_size;
                v.secs            = base_secs  + vl.sec_base;
                v.syms            = base_syms  + vl.sym_base;
                v.relas           = base_relas + vl.rela_base;
                v.shstrtab        = base_shstr + vl.shstr_base;
                v.strtab          = base_str   + vl.str_base;
                v.d_elf_base      = (!elide_pure_elf && d_pure_elf_dst) ? (d_pure_elf_dst + h_packed_offs[i]) : nullptr;
                v.ready_event     = ready_ev;
                v.valid           = true;
                wslab->views.push_back(v);
            }
            arena->view_meta_d2h_bytes   += tot_meta_bytes;
            arena->view_payload_bytes    += tot_payload;
            arena->view_elided_elf_bytes += wslab->elided_elf_bytes;
            arena->view_slabs.push_back(std::move(wslab));
            wslab_ptr = arena->view_slabs.back().get();
        }

        arena->pure_gpu_tus += n_pure;
        size_t view_cursor = 0;
        for (uint32_t i = 0; i < S.num_tus; i++) {
            if (tu_mode[i] != 0u) continue;
            uint32_t orig_idx = bopt->wave_orig_indices ? bopt->wave_orig_indices[i] : i;
            if (orig_idx >= arena->compiled_tu_objs.size()) {
                arena->compiled_tu_objs.resize(orig_idx + 1);
            }
            VramObjDesc& desc = arena->compiled_tu_objs[orig_idx];
            desc.tu_index = orig_idx;
            desc.origin   = 0u;
            desc.size     = h_elf_out[i].out_size;
            desc.h_ptr    = nullptr;
            desc.d_ptr    = (!elide_pure_elf && desc.size > 0u && d_pure_elf_dst)
                                ? (d_pure_elf_dst + h_packed_offs[i])
                                : nullptr;
            desc.view     = (wslab_ptr && h_is_pure[i] && view_cursor < wslab_ptr->views.size())
                                ? &wslab_ptr->views[view_cursor++]
                                : nullptr;
            if (bopt->input_names && orig_idx < bopt->input_names->size()) {
                desc.name = (*bopt->input_names)[orig_idx];
                desc.obj_basename = fast_stem(desc.name) + ".o";
            }
        }

        // 2) Hybrid Mini-GAS / Full-GAS TUs: 1 SINGLE contiguous D2H DMA for all Mini-GAS TUs!
        double mini_d2h_ms = 0.0;
        if (!mp_ref.tus.empty() || !full_asm_inputs.empty()) {
            auto tmd0 = std::chrono::high_resolution_clock::now();
            uint8_t* pin_mini = nullptr;
            std::vector<uint8_t> mini_base_buf;
            if (mini_elf_bytes > 0u && d_elf_buf) {
                uint32_t sl_idx = 0u;
                if (S.num_tus >= 1000u) {
                    sl_idx = 0u;
                    s_view_mini_slot = 1u; // Guarantee the next wave uses slot 1!
                } else {
                    sl_idx = (s_view_mini_slot++) & 1u;
                }
                pin_mini = ad_ensure_view_mini_pinned(sl_idx, (size_t)mini_elf_bytes);
                if (!pin_mini) mini_base_buf.resize((size_t)mini_elf_bytes);
                uint8_t* dst_base = pin_mini ? pin_mini : mini_base_buf.data();
                CUDA_CHECK(cudaMemcpy(dst_base, d_elf_buf + mini_base_in_elf, (size_t)mini_elf_bytes, cudaMemcpyDeviceToHost));
            }
            auto tmd1 = std::chrono::high_resolution_clock::now();
            mini_d2h_ms = std::chrono::duration<double, std::milli>(tmd1 - tmd0).count();
            arena->hybrid_d2h_bytes += mini_elf_bytes;
            arch_d::attach_hybrid_ram_finalizer(
                out, S.num_tus,
                pin_mini, std::move(mini_base_buf), std::move(h_mini_local_offs), out.tu_size,
                bopt->wave_orig_indices,
                std::move(mini_pack), std::move(full_asm_inputs), std::move(lazy_pch_src),
                std::move(pre_asm));
        }

        // Optional scratch poisoning test: prove ZERO VramObjView pointers dangle into wave-local buffers!
        if (poison_views) {
            if (d_elf_buf && total_elf_bytes > 0u) CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0xDE, total_elf_bytes));
            if (d_view_meta && tot_meta_bytes > 0u) CUDA_CHECK(cudaMemsetAsync(d_view_meta, 0xDE, tot_meta_bytes));
            if (S.d_code_arena && S.P.code_arena.cap > 0u) CUDA_CHECK(cudaMemsetAsync(S.d_code_arena, 0xDE, S.P.code_arena.cap));
            if (S.d_reloc_arena && S.P.reloc_arena.cap > 0u) CUDA_CHECK(cudaMemsetAsync(S.d_reloc_arena, 0xDE, S.P.reloc_arena.cap));
            CUDA_CHECK(cudaStreamSynchronize(0));
        }

        auto td1 = std::chrono::high_resolution_clock::now();
        prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (tr_g) {
            fprintf(stderr,
                "[TRACE-G-B1] mode=%s tus=%u pure=%u mini=%zu full=%zu | elf_gpu_ms=%.3f total_elf_B=%u pure_elf_B=%llu view_meta_B=%zu view_pay_B=%u mini_B=%llu | view_d2h_ms=%.3f mini_d2h_ms=%.3f d2d_ms=%.3f d4_d2h_ms=%.3f\n",
                elide_pure_elf ? "views_direct" : (verify_views ? "views_verify" : "views_cached_pack"),
                S.num_tus, n_pure, mp_ref.tus.size(), full_asm_inputs.size(),
                prof.gpu_elf_build_ms, total_elf_bytes, (unsigned long long)pure_elf_bytes,
                tot_meta_bytes, tot_payload, (unsigned long long)mini_elf_bytes,
                view_d2h_ms, mini_d2h_ms, pure_d2d_ms, prof.d2h_ms);
            fflush(stderr);
        }
        return;
    }

    uint32_t total_elf_bytes = 0;
    GPUCC_TIMED_SYNC("elf.total_bytes", 4, "D2H", CUDA_CHECK(cudaMemcpy(&total_elf_bytes, d_elf_offs + S.num_tus, sizeof(uint32_t), cudaMemcpyDeviceToHost)));
    uint8_t* d_elf_buf = ad_ensure_pooled<uint8_t>(S.P.elf_buf, total_elf_bytes + 64);
    if (total_elf_bytes > 0u) CUDA_CHECK(cudaMemsetAsync(d_elf_buf, 0, total_elf_bytes));
    if (S.tr) CUDA_CHECK(cudaEventRecord(ee_2));
    arch_d::launch_elf_emit_tus(S.num_tus, S.d_tus, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                                S.ts.d_src, d_elf_out, d_elf_offs, d_elf_buf, S.d_sym_map, S.max_syms_tu, 0u);
    if (S.tr) CUDA_CHECK(cudaEventRecord(ee_3));
    arch_d::launch_elf_emit_funcs(S.total_funcs, S.d_envs, S.d_jobs, S.d_code_arena, S.d_reloc_arena,
                                  d_elf_out, d_elf_buf, S.d_sym_map, S.max_syms_tu);
    if (S.tr) CUDA_CHECK(cudaEventRecord(ee_4));
    CUDA_CHECK(cudaEventRecord(S.P.ev1));
    GPUCC_TIMED_SYNC("elf.end_ev_sync", 0, "EvSync", CUDA_CHECK(cudaEventSynchronize(S.P.ev1)));
    float fms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&fms, S.P.ev0, S.P.ev1));
    prof.gpu_elf_build_ms = fms;
    if (s_ev_opt_pending) {
        float oms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&oms, s_ev_opt0, s_ev_opt1));
        prof.gpu_ir_opt_regalloc_ms = oms;
        s_ev_opt_pending = false;
    }
    if (S.tr) {
        float e1=0, e2=0, e3=0, e4=0;
        cudaEventElapsedTime(&e1, ee_0, ee_1);
        cudaEventElapsedTime(&e2, ee_1, ee_2);
        cudaEventElapsedTime(&e3, ee_2, ee_3);
        cudaEventElapsedTime(&e4, ee_3, ee_4);
        fprintf(stderr, "[TRACE] ELF done (%.2fms [layout=%.2f scan+zero=%.2f emitMeta=%.2f emitFuncs=%.2f] elf_bytes=%.2fMB)\n",
                fms, e1, e2, e3, e4, total_elf_bytes / (1024.0 * 1024.0));
        fflush(stderr);
        cudaEventDestroy(ee_0); cudaEventDestroy(ee_1); cudaEventDestroy(ee_2);
        cudaEventDestroy(ee_3); cudaEventDestroy(ee_4);
    }

    auto td0 = std::chrono::high_resolution_clock::now();
    std::vector<ElfOutputDesc> h_elf_out(S.num_tus);
    out.tu_off.resize(S.num_tus);
    out.tu_size.resize(S.num_tus);
    out.tu_text_size.resize(S.num_tus);
    out.total_bytes = total_elf_bytes;
    CUDA_CHECK(cudaMemcpy(h_elf_out.data(), d_elf_out, sizeof(ElfOutputDesc) * S.num_tus, cudaMemcpyDeviceToHost));

    uint64_t code_sum = 0;
    for (uint32_t i = 0; i < S.num_tus; i++) {
        out.tu_off[i] = h_elf_out[i].out_off;
        out.tu_size[i] = h_elf_out[i].out_size;
        out.tu_text_size[i] = h_elf_out[i].text_size;
        code_sum += h_elf_out[i].text_size;
    }
    prof.total_code_bytes = code_sum;

    // Zero-D2H In-VRAM Compile->Link fast path (used when !cf_has_debug(S.compile_flags)):
    // Pure-GPU TUs NEVER get copied D2H! Copy their d_elf_buf slice D2D into VramLinkArena,
    // and D2H ONLY the Mini-GAS TU slices (into reusable pinned host memory) for parallel RAM finalization.
    if (bopt && bopt->vram_link_arena && !cf_has_debug(S.compile_flags)) {
        const bool tr_g = (getenv("GPUCC_TRACE_G") != nullptr);
        VramLinkArena* arena = bopt->vram_link_arena;
        const auto& mp_ref = pre_asm ? arch_d::get_preassembled_mini_pack(*pre_asm) : mini_pack;
        std::vector<uint8_t> tu_mode(S.num_tus, 0u);
        for (const auto& sl : mp_ref.tus) tu_mode[sl.tu_id] = 1u;
        for (const auto& fi : full_asm_inputs) tu_mode[fi.tu_id] = 2u;

        // Direct single-DMA pinned host mirror fast path for single-wave kernel links:
        // Eliminates 64 MB VRAM slab cudaFree/cudaMalloc, D2D copy, 900+ scattered Mini-GAS
        // cudaMemcpyAsync calls, and the second D2H copy in run_gpu_kernel_link_impl.
        const bool single_wave_klink = arena->skip_hybrid_h2d &&
                                       bopt->input_names &&
                                       (S.num_tus == bopt->input_names->size());
        if (single_wave_klink) {
            auto tsw0 = std::chrono::high_resolution_clock::now();
            uint8_t* pin_all = nullptr;
            std::vector<uint8_t> fallback_all;
            if (total_elf_bytes > 0u) {
                pin_all = arena->ensure_pinned_host(total_elf_bytes);
                if (pin_all) {
                    CUDA_CHECK(cudaMemcpy(pin_all, d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
                } else {
                    fallback_all.resize(total_elf_bytes);
                    CUDA_CHECK(cudaMemcpy(fallback_all.data(), d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
                }
            }
            auto tsw1 = std::chrono::high_resolution_clock::now();
            const uint8_t* host_base = pin_all ? pin_all : (fallback_all.empty() ? nullptr : fallback_all.data());
            uint32_t n_pure = 0u;
            uint64_t pure_bytes = 0u;
            for (uint32_t i = 0; i < S.num_tus; i++) {
                if (tu_mode[i] != 0u) continue;
                n_pure++;
                pure_bytes += h_elf_out[i].out_size;
                uint32_t orig_idx = bopt->wave_orig_indices ? bopt->wave_orig_indices[i] : i;
                if (orig_idx >= arena->compiled_tu_objs.size()) {
                    arena->compiled_tu_objs.resize(orig_idx + 1);
                }
                VramObjDesc& desc = arena->compiled_tu_objs[orig_idx];
                desc.tu_index = orig_idx;
                desc.origin   = 0u;
                desc.size     = h_elf_out[i].out_size;
                // Keep VRAM pointer into d_elf_buf so gpu_kernel_link scatters pure-GPU TUs directly in VRAM (0 H2D!)
                desc.d_ptr    = (desc.size > 0u && d_elf_buf) ? (d_elf_buf + h_elf_out[i].out_off) : nullptr;
                desc.h_ptr    = (desc.size > 0u && host_base) ? (host_base + h_elf_out[i].out_off) : nullptr;
                if (orig_idx < bopt->input_names->size()) {
                    desc.name = (*bopt->input_names)[orig_idx];
                    desc.obj_basename = fast_stem(desc.name) + ".o";
                }
            }
            if (keep_elf_buf_in_vram && n_pure > 0u && total_elf_bytes > 0u) {
                *keep_elf_buf_in_vram = true;
            }
            arena->pure_gpu_tus += n_pure;
            if (!pin_all && !fallback_all.empty()) {
                arena->host_slabs.push_back(std::move(fallback_all));
            }
            size_t mini_bytes = 0;
            if (!mp_ref.tus.empty() || !full_asm_inputs.empty()) {
                for (const auto& sl : mp_ref.tus) mini_bytes += h_elf_out[sl.tu_id].out_size;
                arena->hybrid_d2h_bytes += mini_bytes;
                std::vector<uint8_t> empty_mini_buf;
                std::vector<uint32_t> tu_off_copy = out.tu_off;
                arch_d::attach_hybrid_ram_finalizer(
                    out, S.num_tus,
                    host_base, std::move(empty_mini_buf), std::move(tu_off_copy), out.tu_size,
                    bopt->wave_orig_indices,
                    std::move(mini_pack), std::move(full_asm_inputs), std::move(lazy_pch_src),
                    std::move(pre_asm));
            }
            auto td1 = std::chrono::high_resolution_clock::now();
            prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            if (tr_g) {
                double dma_ms = std::chrono::duration<double, std::milli>(tsw1 - tsw0).count();
                fprintf(stderr,
                    "[TRACE-G-B1] mode=single_wave tus=%u pure=%u mini=%zu full=%zu | elf_gpu_ms=%.3f total_elf_B=%u pure_B=%llu mini_B=%zu | full_d2h_B=%u full_d2h_ms=%.3f d2d_B=0 d2d_ms=0.000 d4_d2h_ms=%.3f\n",
                    S.num_tus, n_pure, mp_ref.tus.size(), full_asm_inputs.size(),
                    prof.gpu_elf_build_ms, total_elf_bytes, (unsigned long long)pure_bytes, mini_bytes,
                    total_elf_bytes, dma_ms, prof.d2h_ms);
                fflush(stderr);
            }
            return;
        }

        // 1) Pure-GPU TUs: single contiguous Device-to-Device copy into VramLinkArena (0 bytes D2H!)
        uint32_t min_pure_off = UINT32_MAX;
        uint32_t max_pure_end = 0u;
        uint32_t n_pure = 0u;
        uint64_t pure_bytes = 0u;
        for (uint32_t i = 0; i < S.num_tus; i++) {
            if (tu_mode[i] != 0u) continue;
            n_pure++;
            uint32_t sz = h_elf_out[i].out_size;
            pure_bytes += sz;
            if (sz > 0u) {
                if (h_elf_out[i].out_off < min_pure_off) min_pure_off = h_elf_out[i].out_off;
                uint32_t end = h_elf_out[i].out_off + sz;
                if (end > max_pure_end) max_pure_end = end;
            }
        }

        uint8_t* d_pure_dst = nullptr;
        size_t pure_span = 0;
        double this_d2d_ms = 0.0;
        if (n_pure > 0u && max_pure_end > min_pure_off) {
            auto td2d0 = std::chrono::high_resolution_clock::now();
            pure_span = (size_t)(max_pure_end - min_pure_off);
            d_pure_dst = arena->append_d2d(d_elf_buf + min_pure_off, pure_span, 16);
            auto td2d1 = std::chrono::high_resolution_clock::now();
            this_d2d_ms = std::chrono::duration<double, std::milli>(td2d1 - td2d0).count();
            arena->vram_d2d_ms += this_d2d_ms;
            arena->d2d_bytes += pure_span;
        }
        arena->pure_gpu_tus += n_pure;

        for (uint32_t i = 0; i < S.num_tus; i++) {
            if (tu_mode[i] != 0u) continue;
            uint32_t orig_idx = bopt->wave_orig_indices ? bopt->wave_orig_indices[i] : i;
            if (orig_idx >= arena->compiled_tu_objs.size()) {
                arena->compiled_tu_objs.resize(orig_idx + 1);
            }
            VramObjDesc& desc = arena->compiled_tu_objs[orig_idx];
            desc.tu_index = orig_idx;
            desc.origin   = 0u;
            desc.size     = h_elf_out[i].out_size;
            desc.d_ptr    = (desc.size > 0u && d_pure_dst)
                                ? (d_pure_dst + (h_elf_out[i].out_off - min_pure_off))
                                : nullptr;
            if (bopt->input_names && orig_idx < bopt->input_names->size()) {
                desc.name = (*bopt->input_names)[orig_idx];
                desc.obj_basename = fast_stem(desc.name) + ".o";
            }
        }

        // 2) Hybrid Mini-GAS / Full-GAS TUs: selective D2H ONLY for Mini-GAS slices into pinned memory!
        size_t mini_d2h_bytes = 0;
        double mini_d2h_ms = 0.0;
        if (!mp_ref.tus.empty() || !full_asm_inputs.empty()) {
            auto tmd0 = std::chrono::high_resolution_clock::now();
            std::vector<uint32_t> mini_local_off(S.num_tus, 0u);
            for (const auto& sl : mp_ref.tus) {
                mini_local_off[sl.tu_id] = (uint32_t)mini_d2h_bytes;
                mini_d2h_bytes += h_elf_out[sl.tu_id].out_size;
            }
            uint8_t* pin_mini = nullptr;
            std::vector<uint8_t> mini_base_buf;
            if (mini_d2h_bytes > 0) {
                uint32_t sl_idx = (S.num_tus >= 1000u) ? 0u : ((s_wide_pinned_slot++) & 1u);
                pin_mini = ensure_wide_pinned_slot(sl_idx, mini_d2h_bytes, 8ULL << 20);
                if (!pin_mini) {
                    mini_base_buf.resize(mini_d2h_bytes);
                }
                uint8_t* dst_base = pin_mini ? pin_mini : mini_base_buf.data();
                for (const auto& sl : mp_ref.tus) {
                    uint32_t sz = h_elf_out[sl.tu_id].out_size;
                    if (sz > 0u) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            dst_base + mini_local_off[sl.tu_id],
                            d_elf_buf + h_elf_out[sl.tu_id].out_off,
                            sz, cudaMemcpyDeviceToHost));
                    }
                }
                CUDA_CHECK(cudaStreamSynchronize(0));
            }
            auto tmd1 = std::chrono::high_resolution_clock::now();
            mini_d2h_ms = std::chrono::duration<double, std::milli>(tmd1 - tmd0).count();
            arena->hybrid_d2h_bytes += mini_d2h_bytes;
            arch_d::attach_hybrid_ram_finalizer(
                out, S.num_tus,
                pin_mini, std::move(mini_base_buf), std::move(mini_local_off), out.tu_size,
                bopt->wave_orig_indices,
                std::move(mini_pack), std::move(full_asm_inputs), std::move(lazy_pch_src),
                std::move(pre_asm));
        }

        auto td1 = std::chrono::high_resolution_clock::now();
        prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        if (tr_g) {
            fprintf(stderr,
                "[TRACE-G-B1] mode=multi_wave tus=%u pure=%u mini=%zu full=%zu | elf_gpu_ms=%.3f total_elf_B=%u pure_B=%llu pure_span_B=%zu mini_B=%zu | mini_d2h_ms=%.3f d2d_ms=%.3f d4_d2h_ms=%.3f\n",
                S.num_tus, n_pure, mp_ref.tus.size(), full_asm_inputs.size(),
                prof.gpu_elf_build_ms, total_elf_bytes, (unsigned long long)pure_bytes, pure_span, mini_d2h_bytes,
                mini_d2h_ms, this_d2d_ms, prof.d2h_ms);
            fflush(stderr);
        }
        return;
    }

    if (out.ensure_pinned_ready) out.ensure_pinned_ready(out.pinned_buf, out.pinned_cap);
    if (out.pinned_buf && total_elf_bytes > out.pinned_cap) {
        uint32_t sl = (S.num_tus >= 1000u) ? 0u : ((s_wide_pinned_slot++) & 1u);
        uint8_t* wp = ensure_wide_pinned_slot(sl, total_elf_bytes, 16ULL << 20);
        if (wp && total_elf_bytes <= s_wide_pinned_cap[sl]) {
            out.pinned_buf = wp;
            out.pinned_cap = s_wide_pinned_cap[sl];
        }
    }
    bool used_pinned = (out.pinned_buf && total_elf_bytes > 0 && total_elf_bytes <= out.pinned_cap);
    if (total_elf_bytes > 0) {
        if (used_pinned) {
            CUDA_CHECK(cudaMemcpy(out.pinned_buf, d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
        } else {
            out.elf_buf.resize(total_elf_bytes);
            CUDA_CHECK(cudaMemcpy(out.elf_buf.data(), d_elf_buf, total_elf_bytes, cudaMemcpyDeviceToHost));
        }
    }
    auto td1 = std::chrono::high_resolution_clock::now();
    prof.d2h_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();

    if (pre_asm || !mini_pack.tus.empty() || !full_asm_inputs.empty()) {
        if (cf_has_debug(S.compile_flags)) {
            const uint8_t* host_base = used_pinned ? out.pinned_buf
                                                   : (out.elf_buf.empty() ? nullptr : out.elf_buf.data());
            std::vector<uint8_t> empty_mini_buf;
            std::vector<uint32_t> tu_off_copy = out.tu_off;
            arch_d::attach_hybrid_ram_finalizer(
                out, S.num_tus,
                host_base, std::move(empty_mini_buf), std::move(tu_off_copy), out.tu_size,
                bopt ? bopt->wave_orig_indices : nullptr,
                std::move(mini_pack), std::move(full_asm_inputs), std::move(lazy_pch_src),
                std::move(pre_asm));
        } else {
            arch_d::attach_hybrid_finalizer(
                out, S.num_tus, used_pinned,
                std::move(mini_pack), std::move(full_asm_inputs), std::move(lazy_pch_src), std::move(pre_asm));
        }
    }
}

static void populate_wave_debug_snapshot(
    ArchDWaveState& S,
    const CompiledObjResult& out,
    BackendOpts* bopt)
{
    if (!bopt || !cf_has_debug(S.compile_flags)) return;
    const bool full_dbg = cf_has_full_debug(S.compile_flags);

    uint32_t h_ir_used = 0u;
    CUDA_CHECK(cudaMemcpy(&h_ir_used, S.d_bumps + 1, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (h_ir_used > S.ir_arena_cap) h_ir_used = S.ir_arena_cap;

    uint32_t line_cap = (h_ir_used > 0u) ? (h_ir_used + 64u) : 64u;
    GpuLineSample* d_line_samples = nullptr;
    if (S.total_funcs > 0u && S.d_ir_loc && S.d_ir_to_byte && S.d_code_arena && S.d_dbg_func_meta) {
        d_line_samples = ad_ensure_pooled<GpuLineSample>(S.P.line_samples, line_cap);
        CUDA_CHECK(cudaMemsetAsync(S.d_bumps + 41, 0, sizeof(uint32_t)));
        arch_d::launch_compact_func_line_samples(
            S.total_funcs, S.d_jobs, S.d_meta, S.d_ir_loc, S.d_ir_to_byte, S.d_code_arena,
            S.d_dbg_func_meta, d_line_samples, S.d_bumps + 41, line_cap);
    }

    uint32_t h_dbg_cnts[2] = {0u, 0u};
    CUDA_CHECK(cudaMemcpy(h_dbg_cnts, S.d_bumps + 40, sizeof(uint32_t) * 2u, cudaMemcpyDeviceToHost));
    uint32_t var_cnt  = (full_dbg && S.d_dbg_vars) ? std::min(h_dbg_cnts[0], S.dbg_var_cap) : 0u;
    uint32_t line_cnt = d_line_samples ? std::min(h_dbg_cnts[1], line_cap) : 0u;

    std::vector<GpuLineSample> h_all_lines(line_cnt);
    if (line_cnt > 0u) {
        CUDA_CHECK(cudaMemcpy(h_all_lines.data(), d_line_samples, sizeof(GpuLineSample) * line_cnt, cudaMemcpyDeviceToHost));
    }
    std::vector<DbgLocalVar> h_all_vars(var_cnt);
    if (var_cnt > 0u) {
        CUDA_CHECK(cudaMemcpy(h_all_vars.data(), S.d_dbg_vars, sizeof(DbgLocalVar) * var_cnt, cudaMemcpyDeviceToHost));
    }

    std::vector<TuDesc> h_tus(S.num_tus);
    std::vector<TuEnv>  h_envs_post(S.num_tus);
    CUDA_CHECK(cudaMemcpy(h_tus.data(), S.d_tus, sizeof(TuDesc) * S.num_tus, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_envs_post.data(), S.d_envs, sizeof(TuEnv) * S.num_tus, cudaMemcpyDeviceToHost));

    std::vector<FuncJob>        h_jobs(S.total_funcs);
    std::vector<DbgFuncMetaGPU> h_dbg_fmeta(S.total_funcs);
    if (S.total_funcs > 0u) {
        CUDA_CHECK(cudaMemcpy(h_jobs.data(), S.d_jobs, sizeof(FuncJob) * S.total_funcs, cudaMemcpyDeviceToHost));
        if (S.d_dbg_func_meta) {
            CUDA_CHECK(cudaMemcpy(h_dbg_fmeta.data(), S.d_dbg_func_meta,
                                  sizeof(DbgFuncMetaGPU) * S.total_funcs, cudaMemcpyDeviceToHost));
        }
    }

    auto snap = std::make_shared<WaveDebugSnapshot>();
    if (S.ts.d_src && S.ts.src_size > 0u) {
        snap->wave_src.resize(S.ts.src_size);
        CUDA_CHECK(cudaMemcpy(snap->wave_src.data(), S.ts.d_src, S.ts.src_size, cudaMemcpyDeviceToHost));
    }
    if (S.use_pch && S.pch_ts.d_src && S.pch_ts.src_size > 0u) {
        snap->pch_src.resize(S.pch_ts.src_size);
        CUDA_CHECK(cudaMemcpy(snap->pch_src.data(), S.pch_ts.d_src, S.pch_ts.src_size, cudaMemcpyDeviceToHost));
    }

    char cwd_buf[4096] = {};
    std::string comp_dir = (::getcwd(cwd_buf, sizeof(cwd_buf) - 1) != nullptr) ? std::string(cwd_buf) : std::string(".");

    snap->tus.resize(S.num_tus);
    for (uint32_t t = 0u; t < S.num_tus; t++) {
        const TuDesc& td = h_tus[t];
        const TuEnv&  e  = h_envs_post[t];
        TuDebugSnapshot& tu = snap->tus[t];
        tu.tu_id         = t;
        tu.vfs_file_id   = td.vfs_file_id;
        tu.compile_flags = e.compile_flags;
        tu.pp_off        = td.pp_off;
        tu.pp_len        = td.pp_len;
        tu.text_size     = (t < out.tu_text_size.size()) ? out.tu_text_size[t] : 0u;
        tu.comp_dir      = comp_dir;
        uint32_t orig_idx = bopt->wave_orig_indices ? bopt->wave_orig_indices[t] : t;
        if (bopt->input_names && orig_idx < bopt->input_names->size()) {
            tu.primary_file = (*bopt->input_names)[orig_idx];
        }

        uint32_t nsyms = (e.num_syms <= e.max_syms) ? e.num_syms : e.max_syms;
        tu.syms.resize(nsyms);
        if (nsyms > 0u && e.syms) {
            CUDA_CHECK(cudaMemcpy(tu.syms.data(), e.syms, sizeof(SymRec) * nsyms, cudaMemcpyDeviceToHost));
        }
        uint32_t ssz = (e.synth_used <= e.synth_cap) ? e.synth_used : e.synth_cap;
        tu.synth_names.resize(ssz);
        if (ssz > 0u && e.synth_names) {
            CUDA_CHECK(cudaMemcpy(tu.synth_names.data(), e.synth_names, ssz, cudaMemcpyDeviceToHost));
        }
        if (full_dbg) {
            uint32_t nty = (e.num_types <= e.max_types) ? e.num_types : e.max_types;
            tu.types.resize(nty);
            if (nty > 0u && e.types) {
                CUDA_CHECK(cudaMemcpy(tu.types.data(), e.types, sizeof(TypeRec) * nty, cudaMemcpyDeviceToHost));
            }
            uint32_t nfi = (e.num_fields <= e.max_fields) ? e.num_fields : e.max_fields;
            tu.fields.resize(nfi);
            if (nfi > 0u && e.fields) {
                CUDA_CHECK(cudaMemcpy(tu.fields.data(), e.fields, sizeof(FieldRec) * nfi, cudaMemcpyDeviceToHost));
            }
            uint32_t npa = (e.num_params <= e.max_params) ? e.num_params : e.max_params;
            tu.params.resize(npa);
            if (npa > 0u && e.params) {
                CUDA_CHECK(cudaMemcpy(tu.params.data(), e.params, sizeof(FuncParamRec) * npa, cudaMemcpyDeviceToHost));
            }
        }

        tu.funcs.reserve(td.func_count);
        for (uint32_t j = 0u; j < td.func_count; j++) {
            uint32_t jid = td.func_start + j;
            if (jid >= S.total_funcs) break;
            const FuncJob& fj = h_jobs[jid];
            if ((fj.func_flags & (16u | 64u)) != 0u || fj.code_len == 0u) continue;
            const DbgFuncMetaGPU& dm = h_dbg_fmeta[jid];

            DbgFuncRec fr{};
            fr.sym_id        = fj.sym_id;
            fr.code_off      = fj.text_sec_off;
            fr.code_len      = fj.code_len;
            fr.decl_loc      = dm.decl_loc;
            fr.has_frame_ptr = dm.has_frame_ptr;
            fr.line_start    = (uint32_t)tu.line_samples.size();
            if (dm.line_count > 0u && dm.line_start <= line_cnt && dm.line_count <= line_cnt - dm.line_start) {
                tu.line_samples.insert(tu.line_samples.end(),
                                       h_all_lines.begin() + dm.line_start,
                                       h_all_lines.begin() + dm.line_start + dm.line_count);
                fr.line_count = dm.line_count;
            }
            fr.var_start = (uint32_t)tu.local_vars.size();
            if (full_dbg && dm.var_count > 0u && dm.var_start <= var_cnt && dm.var_count <= var_cnt - dm.var_start) {
                tu.local_vars.insert(tu.local_vars.end(),
                                     h_all_vars.begin() + dm.var_start,
                                     h_all_vars.begin() + dm.var_start + dm.var_count);
                fr.var_count = dm.var_count;
            }
            tu.funcs.push_back(fr);
        }
    }

    bopt->debug_snap = std::move(snap);
}

} // namespace

void gpu_run_backend_arch_d(
    const TokenStreamSoA& ts,
    TuDesc* d_tus, uint32_t num_tus,
    CompileProfile& prof,
    CompiledObjResult& out,
    uint32_t compile_flags,
    const GpuPchContext* pch,
    const int8_t* d_tu_pch_id,
    BackendOpts* bopt)
{
    auto st_t0 = gpucc::strace::Clock::now();
    ensure_cuda_stack_size(GPUCC_DECL_STACK_SIZE);
    arch_d::g_arch_d_pool.init_events();
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.stack20k_and_events",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_t0).count());
    }

    ArchDWaveState S{
        ts, {}, d_tus, num_tus, compile_flags, pch, d_tu_pch_id,
        bopt ? bopt->diag : GpuDiagArena{},
        (pch && pch->num_pchs > 0 && d_tu_pch_id != nullptr),
        (getenv("GPUCC_TRACE") != nullptr),
        (uint32_t)gpu_dev_info().sm_count,
        arch_d::g_arch_d_pool
    };
    if (S.use_pch) S.pch_ts = pch->pch_ts;

    auto st_init0 = gpucc::strace::Clock::now();
    init_tu_envs(S, bopt ? bopt->wave_pch_ids : nullptr);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.init_tu_envs",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_init0).count(),
            "tus=%u", num_tus);
    }
    auto st_decl0 = gpucc::strace::Clock::now();
    run_d0_decl_pass(S, prof, out);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.run_d0_decl_pass",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_decl0).count(),
            "gpu_ms=%.2f", prof.gpu_decl_pass_ms);
    }
    auto st_bfs0 = gpucc::strace::Clock::now();
    run_d0_bfs_classify_sort(S, prof);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.run_d0_bfs_sort",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_bfs0).count(),
            "gpu_ms=%.2f", prof.gpu_func_sort_ms);
    }
    if (S.num_tus >= 256u) {
        ad_release_pooled(S.P.raw_jobs);
        ad_release_pooled(S.P.deferred_decls);
        ad_release_pooled(S.P.deferred_structs);
        ad_release_pooled(S.P.slow_structs);
        ad_release_pooled(S.P.pend_a);
        ad_release_pooled(S.P.pend_b);
        ad_release_pooled(S.P.decl_scratches);
        ad_release_pooled(S.P.pre_items);
        ad_release_pooled(S.P.pre_cnts);
    }
    auto st_p0 = gpucc::strace::Clock::now();
    run_d1_parse_to_ir(S, prof);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.run_d1_parse_to_ir",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_p0).count(),
            "gpu_ms=%.2f", prof.gpu_func_parse_ir_ms);
    }

    if (bopt && bopt->diag.d_cnt) {
        uint32_t h_dcnt = 0;
        CUDA_CHECK(cudaMemcpy(&h_dcnt, bopt->diag.d_cnt, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bopt->diag_cnt_out   = h_dcnt;
        bopt->diag_cnt_valid = true;
        if (h_dcnt > 0u && bopt->diag.d_recs && bopt->diag.cap > 0u) {
            uint32_t n = (h_dcnt < bopt->diag.cap) ? h_dcnt : bopt->diag.cap;
            std::vector<GpuDiagRec> h_recs(n);
            CUDA_CHECK(cudaMemcpy(h_recs.data(), bopt->diag.d_recs, sizeof(GpuDiagRec) * n, cudaMemcpyDeviceToHost));
            for (uint32_t i = 0; i < n; i++) {
                if (h_recs[i].severity == DIAG_ERROR) {
                    bopt->has_errors = true;
                    break;
                }
            }
        }
    }
    if ((bopt && bopt->has_errors) || (compile_flags & CF_SYNTAX_ONLY)) {
        out.total_bytes = 0;
        out.tu_off.assign(num_tus, 0);
        out.tu_size.assign(num_tus, 0);
        out.tu_text_size.assign(num_tus, 0);
        return;
    }

    if (S.num_tus >= 256u) {
        if (cf_opt_level(S.compile_flags) < 2u && !cf_has_full_debug(S.compile_flags)) {
            ad_release_pooled(S.P.fields);
            ad_release_pooled(S.P.params);
        }
        ad_release_pooled(S.P.scratches);
        ad_release_pooled(S.P.raw_flat_jobs);
        ad_release_pooled(S.P.par_funcs);
        ad_release_pooled(S.P.par_chunks);
        ad_release_pooled(S.P.icf_ht);
    }
    auto st_opt0 = gpucc::strace::Clock::now();
    run_d2_opt_regalloc(S, prof);
    if (gpucc::strace::enabled()) {
        gpucc::strace::log("arch_d.run_d2_opt_regalloc_launch",
            std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_opt0).count());
    }
    if (S.num_tus >= 256u && cf_opt_level(S.compile_flags) >= 2u) {
        if (!cf_has_full_debug(S.compile_flags)) {
            ad_release_pooled(S.P.fields);
            ad_release_pooled(S.P.params);
        }
        S.P.opt_scratch.release();
    }

    bool keep_elf_buf_in_vram = false;
    if (bopt && (bopt->dump_ir || bopt->verify_ir)) {
        run_d3_lower_x86(S, prof);
        run_ir_dump_and_verify(S, *bopt);
        if (bopt->verify_failed || bopt->skip_elf) return;
        host_asm::MiniGasWavePack mini_pack;
        std::vector<host_asm::TuAsmInput> full_asm_inputs;
        std::shared_ptr<std::vector<char>> lazy_pch_src;
        collect_asm_fallback_packs(S, mini_pack, full_asm_inputs, lazy_pch_src, false);
        run_d4_emit_elf_and_d2h(S, prof, out, mini_pack, full_asm_inputs, lazy_pch_src, nullptr, bopt, nullptr, &keep_elf_buf_in_vram);
    } else {
        // Async Non-Blocking MiniPack on dedicated CUDA stream concurrently with GPU x86 Lowering on stream 0!
        // Zero-copy pinned MiniGasWavePack + CPU Mini-GAS cache/assembly overlaps ELF Emission + D2H!
        auto st_d34 = gpucc::strace::Clock::now();
        auto& mp_st = MiniPackAsyncState::instance();
        mp_st.ensure_init(S.num_tus);

        launch_d3_lower_x86_async(S, mp_st.ev_low0, mp_st.ev_low1);
        // Formally order MiniPack reads after OptRA on stream 0 (zero CPU stall; overlaps Lowering!)
        CUDA_CHECK(cudaStreamWaitEvent(mp_st.stream, mp_st.ev_low0, 0));

        host_asm::MiniGasWavePack mini_pack;
        std::vector<host_asm::TuAsmInput> full_asm_inputs;
        std::shared_ptr<std::vector<char>> lazy_pch_src;
        collect_asm_fallback_packs(S, mini_pack, full_asm_inputs, lazy_pch_src, true);

        // GPU-side stream wait (0 CPU stall!): ensure k_mini_gas_pack finished reading d_envs & asm_text
        // before elf_layout_tus resets env.syms[sym_id].section or asm_text is freed on stream 0.
        CUDA_CHECK(cudaStreamWaitEvent(0, mp_st.ev_pack_done, 0));
        if (S.num_tus >= 256u) ad_release_pooled(S.P.asm_text);

        run_d4_emit_elf_and_d2h(S, prof, out, mini_pack, full_asm_inputs, lazy_pch_src,
                                nullptr, bopt, mp_st.ev_d2h_done, &keep_elf_buf_in_vram);
        finish_d3_lower_x86(S, prof, mp_st.ev_low0, mp_st.ev_low1, true);
        if (gpucc::strace::enabled()) {
            gpucc::strace::log("arch_d.d3_minipack_d4_d2h",
                std::chrono::duration<double, std::milli>(gpucc::strace::Clock::now() - st_d34).count(),
                "opt=%.2f low=%.2f elf=%.2f d2h=%.2f",
                prof.gpu_ir_opt_regalloc_ms, prof.gpu_x86_lower_ms, prof.gpu_elf_build_ms, prof.d2h_ms);
        }
    }

    if (cf_has_debug(S.compile_flags) && bopt) {
        populate_wave_debug_snapshot(S, out, bopt);
    }

    // On wide single/dual waves (>= 650 TUs), release large ephemeral codegen/ELF arenas after D2H
    // so the next warm-daemon wave's PP transient scratch fits cleanly without OOM on 24 GB GPUs.
    if (S.num_tus >= 256u) {
        ad_release_pooled(S.P.ir_arena);
        ad_release_pooled(S.P.ir_to_byte);
        ad_release_pooled(S.P.code_arena);
        ad_release_pooled(S.P.reloc_arena);
        if (cf_has_debug(S.compile_flags)) {
            ad_release_pooled(S.P.ir_loc);
            ad_release_pooled(S.P.dbg_vars);
            ad_release_pooled(S.P.line_samples);
            if (cf_has_full_debug(S.compile_flags)) {
                ad_release_pooled(S.P.fields);
                ad_release_pooled(S.P.params);
            }
        }
        if (!keep_elf_buf_in_vram) ad_release_pooled(S.P.elf_buf);
    }
}
